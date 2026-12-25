//! The model lane's line: the job running now and the jobs queued behind it.
//!
//! A queued model job gets no events of its own until it starts, and the host gives up on a
//! request it hears nothing about (its timeout is the longest silence). So the worker's ticker
//! ([`Queue::spawn_ticker`]) sends every queued job a heartbeat, a `progress` event with
//! `fraction` −1, the message "Waiting for <what runs>" and its place in line
//! ([`effectcraft_ml_protocol::Queued`]), every [`HEARTBEAT`]. The heartbeat has its own event
//! path (not [`crate::engine::Job::progress`]'s rate limit).
//!
//! A job enters the line when the reader queues it ([`Queue::push`]) and leaves it when it
//! starts ([`Queue::next`]), when it is cancelled while queued ([`Queue::remove`]: it ends at
//! once, without running) or when the worker stops ([`Queue::close`]).
//!
//! The line is a priority queue, not first come, first served. The next job is the
//! one [`pick`] chooses: the lowest (class, rank, arrival), classes in the order `viewer`,
//! `export`, `user`, `prefetch` (a request without `sched`, or with a class this worker doesn't
//! know, is `user` with rank 0, so such requests keep their arrival order). **Aging:** a `user`
//! or `prefetch` job that has waited [`AGING`] moves up one class (`user` to `export`, `prefetch`
//! to `user`) and counts as rank 0 there: it goes before every job of its new class with a higher
//! rank (an aged `user` job before every export, which the host sends with rank 1) and, among
//! rank 0, by arrival (an aged `prefetch` job before the `user` jobs that came after it). One step
//! only: look-ahead work never passes an export or the frame on screen. A running job always
//! finishes before the next starts. Heartbeat positions follow this order.
//!
//! A running job may pause at a checkpoint ([`crate::engine::Job::checkpoint`])
//! for a queued job of a strictly higher **base** class (aging ignored), which
//! [`Queue::take_higher`] hands out: the paused job becomes the line's `outer` job (it gets a
//! [`PAUSED`] heartbeat every [`HEARTBEAT`]) and the nested one runs until
//! [`Queue::end_nested`]. One level only.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use effectcraft_ml_protocol::{Class, Command, Event, JobId, Progress, QueueEntry, QueueReply, Queued, Sched};

use crate::engine::{Job, Sink};

/// How often queued jobs hear from the worker.
pub const HEARTBEAT: Duration = Duration::from_secs(5);

/// The heartbeat message of a job paused at a checkpoint.
pub const PAUSED: &str = "Paused for a higher-priority job";

/// How long a `user` or `prefetch` job waits before it moves up one class.
pub const AGING: Duration = Duration::from_secs(60);

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// What [`pick`] orders a queued job by.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Key {
    /// As the request sent it (`None`: `user`, rank 0).
    pub sched: Option<Sched>,
    /// When it was queued.
    pub at: Instant,
    /// Its place in arrival order.
    pub seq: u64,
}

/// A class's place in the order (`Unknown` is `user`).
fn level(class: Class) -> u8 {
    match class {
        Class::Viewer => 0,
        Class::Export => 1,
        Class::User | Class::Unknown => 2,
        Class::Prefetch => 3,
    }
}

const LEVELS: [Class; 4] = [Class::Viewer, Class::Export, Class::User, Class::Prefetch];

impl Key {
    /// The class it was sent with (`Unknown` and none read as `user`) and its rank.
    pub fn declared(&self) -> (Class, u64) {
        match self.sched {
            Some(Sched { class: Class::Unknown, rank, .. }) => (Class::User, rank),
            Some(s) => (s.class, s.rank),
            None => (Class::User, 0),
        }
    }

    /// (class after aging, rank, arrival) at `now`: the lowest runs first. An aged job counts as
    /// rank 0 in its new class (it has waited its turn).
    pub fn order(&self, now: Instant) -> (u8, u64, u64) {
        let (class, rank) = self.declared();
        let l = level(class);
        if l >= 2 && now.saturating_duration_since(self.at) >= AGING { (l - 1, 0, self.seq) } else { (l, rank, self.seq) }
    }

    /// The class it competes in at `now` (after aging).
    pub fn class(&self, now: Instant) -> Class {
        LEVELS.get(usize::from(self.order(now).0)).copied().unwrap_or(Class::User)
    }
}

/// The index of the job to run next among `keys` at `now` (see the module docs);
/// `None` when there are none.
pub fn pick<'a>(keys: impl IntoIterator<Item = &'a Key>, now: Instant) -> Option<usize> {
    keys.into_iter().enumerate().min_by_key(|(_, k)| k.order(now)).map(|(i, _)| i)
}

/// The indices of `keys` in the order they would run at `now`.
fn run_order<'a>(keys: impl IntoIterator<Item = &'a Key>, now: Instant) -> Vec<usize> {
    let mut idx: Vec<(usize, (u8, u64, u64))> = keys.into_iter().map(|k| k.order(now)).enumerate().collect();
    idx.sort_by_key(|(_, o)| *o);
    idx.into_iter().map(|(i, _)| i).collect()
}

struct Entry {
    job: Arc<Job>,
    cmd: Command,
    key: Key,
}

/// The job running now, for `queue`.
struct Running {
    job: Arc<Job>,
    name: &'static str,
    /// The class and rank it was sent with.
    class: Class,
    rank: u64,
    /// When it left the line.
    since: Instant,
}

#[derive(Default)]
struct Line {
    /// The job running now.
    running: Option<Running>,
    /// The job paused at a checkpoint while `running` runs nested inside it.
    outer: Option<Running>,
    /// Queued jobs, in arrival order.
    queued: Vec<Entry>,
    /// The next arrival number.
    seq: u64,
    /// The worker stops: nothing joins any more.
    closed: bool,
}

/// What [`Queue::next`] found.
#[allow(clippy::large_enum_variant, reason = "returned once per job; boxing gains nothing")]
pub enum Next {
    /// The job to run now (it left the line).
    Job(Arc<Job>, Command),
    /// Nothing queued within the timeout (time to look for idle models).
    Idle,
    /// The queue was closed.
    Stopped,
}

/// One queued job as [`Queue::snapshot`] shows it.
#[derive(Clone, Debug, PartialEq)]
pub struct Waiting {
    pub id: JobId,
    pub command: &'static str,
    /// The class it was sent with (none or unknown: `user`).
    pub class: Class,
    /// The class it competes in now (after aging).
    pub now: Class,
    pub rank: u64,
    pub waited: Duration,
}

/// The running job as [`Queue::snapshot`] shows it.
#[derive(Clone, Debug, PartialEq)]
pub struct RunningNow {
    pub id: JobId,
    pub command: &'static str,
    /// The class and rank it was sent with.
    pub class: Class,
    pub rank: u64,
    /// How long it has run.
    pub elapsed: Duration,
    /// Its last progress event: (fraction, message). A fraction below 0 is "no fraction".
    pub progress: Option<(f64, String)>,
}

/// The line at one moment: what runs and what waits, the next to run first.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Snapshot {
    pub running: Option<RunningNow>,
    pub queued: Vec<Waiting>,
    /// The job paused for `running` (see [`Queue::take_higher`]).
    pub outer: Option<RunningNow>,
}

/// The model lane's line (see the module docs).
pub struct Queue {
    line: Mutex<Line>,
    /// Signalled when a job joins or the queue closes.
    ready: Condvar,
    /// Milliseconds between heartbeats.
    every: AtomicU64,
    /// A queued job's base class is strictly higher than the running job's and
    /// nothing is nested yet: a checkpoint has something to run (the fast path's one load).
    preempt: AtomicBool,
}

impl Default for Queue {
    fn default() -> Queue {
        Queue { line: Mutex::new(Line::default()), ready: Condvar::new(), every: AtomicU64::new(HEARTBEAT.as_millis() as u64), preempt: AtomicBool::new(false) }
    }
}

/// Whether `line` has a queued job a checkpoint of its running job could run.
fn preemptible(line: &Line) -> bool {
    match (&line.running, &line.outer) {
        (Some(r), None) if !line.closed => {
            let outer = level(r.class);
            line.queued.iter().any(|e| level(e.key.declared().0) < outer)
        }
        _ => false,
    }
}

impl Queue {
    /// Heartbeats every `every` instead of [`HEARTBEAT`] (tests).
    pub fn set_heartbeat(&self, every: Duration) {
        self.every.store((every.as_millis() as u64).max(1), Ordering::SeqCst);
    }

    pub fn heartbeat(&self) -> Duration {
        Duration::from_millis(self.every.load(Ordering::SeqCst))
    }

    /// `job` (to run `cmd`, ordered by `sched`) joins the line at `now`. `Err(job)`: the queue
    /// is closed (the worker stops); the caller answers it.
    pub fn push(&self, job: Arc<Job>, cmd: Command, sched: Option<Sched>, now: Instant) -> Result<(), Arc<Job>> {
        let mut line = lock(&self.line);
        if line.closed {
            return Err(job);
        }
        let seq = line.seq;
        line.seq += 1;
        line.queued.push(Entry { job, cmd, key: Key { sched, at: now, seq } });
        self.refresh(&line);
        drop(line);
        self.ready.notify_all();
        Ok(())
    }

    /// The next job to run (it leaves the line and counts as running until [`Self::finish`]),
    /// waiting up to `timeout` for one.
    pub fn next(&self, timeout: Duration) -> Next {
        let deadline = Instant::now() + timeout;
        let mut line = lock(&self.line);
        loop {
            if line.closed {
                return Next::Stopped;
            }
            let now = Instant::now();
            if let Some(i) = pick(line.queued.iter().map(|e| &e.key), now) {
                let e = line.queued.remove(i);
                let (class, rank) = e.key.declared();
                line.running = Some(Running { job: e.job.clone(), name: e.cmd.name(), class, rank, since: now });
                self.refresh(&line);
                return Next::Job(e.job, e.cmd);
            }
            let left = deadline.saturating_duration_since(now);
            if left.is_zero() {
                return Next::Idle;
            }
            line = match self.ready.wait_timeout(line, left) {
                Ok((g, _)) => g,
                Err(p) => p.into_inner().0,
            };
        }
    }

    /// The running job ended.
    pub fn finish(&self) {
        let mut line = lock(&self.line);
        line.running = None;
        self.refresh(&line);
    }

    /// Job `id` leaves the line if it is queued; returns it (the caller answers it).
    pub fn remove(&self, id: JobId) -> Option<Arc<Job>> {
        let mut line = lock(&self.line);
        let i = line.queued.iter().position(|e| e.job.id == id)?;
        let job = line.queued.remove(i).job;
        self.refresh(&line);
        Some(job)
    }

    /// Every queued job leaves the line; returns them (the caller answers each). The queue
    /// stays open.
    pub fn remove_all(&self) -> Vec<Arc<Job>> {
        let mut line = lock(&self.line);
        let gone = line.queued.drain(..).map(|e| e.job).collect();
        self.refresh(&line);
        gone
    }

    /// [`Self::close`] was called (the worker stops).
    pub fn is_closed(&self) -> bool {
        lock(&self.line).closed
    }

    /// The worker stops: nothing joins any more, [`Self::next`] returns [`Next::Stopped`], and
    /// the jobs still queued are returned (each once; the caller answers them).
    pub fn close(&self) -> Vec<Arc<Job>> {
        let mut line = lock(&self.line);
        line.closed = true;
        let gone = line.queued.drain(..).map(|e| e.job).collect();
        self.refresh(&line);
        drop(line);
        self.ready.notify_all();
        gone
    }

    fn refresh(&self, line: &Line) {
        self.preempt.store(preemptible(line), Ordering::SeqCst);
    }

    /// Whether a queued job's base class is strictly higher than the running
    /// job's (and nothing is nested yet): one load, for checkpoints with nothing to do.
    pub fn preempt_waiting(&self) -> bool {
        self.preempt.load(Ordering::SeqCst)
    }

    /// The running job's id and the class it was sent with (`Unknown` and none
    /// read as `user`); `None` when nothing runs.
    pub fn running_job(&self) -> Option<(JobId, Class)> {
        lock(&self.line).running.as_ref().map(|r| (r.job.id, r.class))
    }

    /// The queued job to run nested inside the running one, which pauses at a
    /// checkpoint: the first in run order at `now` whose **base** class (as sent; aging ignored,
    /// so an aged `user` job never nests inside a `user` job) is strictly higher than `class`
    /// and that `fits` admits. It leaves the line and becomes the running job; the paused one is
    /// the line's `outer` job until [`Self::end_nested`]. `None`: none qualifies, a job is nested
    /// already (one level only), nothing runs, or the queue is closed.
    ///
    /// `fits` is called with the line locked: it must not touch the queue.
    pub fn take_higher(&self, class: Class, now: Instant, fits: impl Fn(&Command) -> bool) -> Option<(Arc<Job>, Command)> {
        let mut line = lock(&self.line);
        if line.closed || line.outer.is_some() || line.running.is_none() {
            return None;
        }
        let outer = level(class);
        let i = run_order(line.queued.iter().map(|e| &e.key), now)
            .into_iter()
            .find(|&i| line.queued.get(i).is_some_and(|e| level(e.key.declared().0) < outer && fits(&e.cmd)))?;
        let e = line.queued.remove(i);
        let (c, rank) = e.key.declared();
        let nested = Running { job: e.job.clone(), name: e.cmd.name(), class: c, rank, since: now };
        line.outer = line.running.replace(nested);
        self.refresh(&line);
        Some((e.job, e.cmd))
    }

    /// Whether [`Self::take_higher`] would take a job now (none is taken).
    pub fn has_higher(&self, class: Class, now: Instant, fits: impl Fn(&Command) -> bool) -> bool {
        let line = lock(&self.line);
        if line.closed || line.outer.is_some() || line.running.is_none() {
            return false;
        }
        let outer = level(class);
        run_order(line.queued.iter().map(|e| &e.key), now)
            .into_iter()
            .any(|i| line.queued.get(i).is_some_and(|e| level(e.key.declared().0) < outer && fits(&e.cmd)))
    }

    /// The nested job ended: the paused job is the running one again.
    pub fn end_nested(&self) {
        let mut line = lock(&self.line);
        if let Some(outer) = line.outer.take() {
            line.running = Some(outer);
        }
        self.refresh(&line);
    }

    /// Ids of the queued jobs, the next to run first.
    pub fn queued(&self) -> Vec<JobId> {
        self.snapshot(Instant::now()).queued.into_iter().map(|w| w.id).collect()
    }

    /// The line at `now` (what runs; what waits, the next to run first).
    pub fn snapshot(&self, now: Instant) -> Snapshot {
        let line = lock(&self.line);
        let queued = run_order(line.queued.iter().map(|e| &e.key), now)
            .into_iter()
            .filter_map(|i| line.queued.get(i))
            .map(|e| {
                let (class, rank) = e.key.declared();
                Waiting { id: e.job.id, command: e.cmd.name(), class, now: e.key.class(now), rank, waited: now.saturating_duration_since(e.key.at) }
            })
            .collect();
        let now_of = |r: &Running| RunningNow {
            id: r.job.id,
            command: r.name,
            class: r.class,
            rank: r.rank,
            elapsed: now.saturating_duration_since(r.since),
            progress: r.job.latest(),
        };
        Snapshot { running: line.running.as_ref().map(now_of), queued, outer: line.outer.as_ref().map(now_of) }
    }

    /// The answer to `queue` at `now`: the running job with its last progress and
    /// the waiting ones in the order they would run.
    pub fn reply(&self, now: Instant) -> QueueReply {
        let s = self.snapshot(now);
        let ms = |d: Duration| u64::try_from(d.as_millis()).unwrap_or(u64::MAX);
        let entry = |r: RunningNow| {
            let (fraction, message) = match r.progress {
                Some((f, m)) => (Some(f).filter(|f| f.is_finite() && *f >= 0.0), Some(m).filter(|m| !m.is_empty())),
                None => (None, None),
            };
            QueueEntry { id: r.id, cmd: r.command.to_string(), class: r.class, rank: r.rank, waited_ms: 0, elapsed_ms: Some(ms(r.elapsed)), fraction, message }
        };
        let running = s.running.map(entry);
        let outer = s.outer.map(entry);
        let waiting = s
            .queued
            .into_iter()
            .map(|w| QueueEntry { id: w.id, cmd: w.command.to_string(), class: w.class, rank: w.rank, waited_ms: ms(w.waited), ..QueueEntry::default() })
            .collect();
        QueueReply { running, waiting, outer }
    }

    /// One heartbeat for every queued job, sent through `sink` while the line is locked (so
    /// none goes out after its job started). Positions follow [`pick`]'s order.
    ///
    /// And one for a job paused at a checkpoint ([`PAUSED`], fraction −1, no
    /// `queued`): the host's silence timeouts must not fire while a nested job loads its model.
    pub fn beat(&self, sink: &Sink) {
        let line = lock(&self.line);
        if let Some(o) = &line.outer {
            sink.send(&Event::Progress(Progress {
                id: o.job.id,
                fraction: -1.0,
                message: PAUSED.to_string(),
                bytes: None,
                total: None,
                queued: None,
                cutout: None,
            }));
        }
        let busy = u32::from(line.running.is_some());
        let message = match line.running.as_ref().map(|r| r.name) {
            Some(name) => format!("Waiting for {}", label(name)),
            None => "Waiting to start".to_string(),
        };
        for (k, i) in run_order(line.queued.iter().map(|e| &e.key), Instant::now()).into_iter().enumerate() {
            let Some(e) = line.queued.get(i) else { continue };
            let position = u32::try_from(k).unwrap_or(u32::MAX).saturating_add(1);
            let queued = Some(Queued { position, ahead: (position - 1).saturating_add(busy) });
            sink.send(&Event::Progress(Progress { id: e.job.id, fraction: -1.0, message: message.clone(), bytes: None, total: None, queued, cutout: None }));
        }
    }

    /// The ticker: [`Self::beat`] every [`Self::heartbeat`] until `stop` disconnects (its
    /// sender is dropped) or receives.
    pub fn spawn_ticker(self: &Arc<Self>, sink: Sink, stop: Receiver<()>) -> std::io::Result<JoinHandle<()>> {
        let sched = self.clone();
        std::thread::Builder::new().name("ml-heartbeat".into()).spawn(move || {
            loop {
                match stop.recv_timeout(sched.heartbeat()) {
                    Err(RecvTimeoutError::Timeout) => sched.beat(&sink),
                    Ok(()) | Err(RecvTimeoutError::Disconnected) => return,
                }
            }
        })
    }
}

/// What a command is called in a heartbeat ("Waiting for speech recognition").
pub fn label(cmd: &str) -> &str {
    match cmd {
        "recognise" | "transcribe" => "speech recognition",
        "align" => "word alignment",
        "similarity" | "speakerEmbed" => "voice matching",
        "interp" => "AI frames",
        "upscale" => "AI upscaling",
        "restore" => "AI restoration",
        "cuts" => "scene-cut detection",
        "dedup" => "duplicate-frame detection",
        "segment" => "an AI matte",
        "detect" => "object detection",
        "preload" => "model preloading",
        "enhance" => "speech enhancement",
        "inpaint" | "inpaintFit" => "Generative Fill",
        // The names the heartbeat text showed raw.
        "separate" => "stem separation",
        "flow" => "optical flow",
        "moblur" => "motion blur",
        "cutoutEmbed" | "cutoutDecode" | "cutoutPropagate" => "Remove Background",
        "matteRefine" => "matte refinement",
        "synthesise" => "English voice",
        other => other,
    }
}

#[cfg(test)]
mod tests {
    /// The commands that never wait in the model lane keep their wire names; every
    /// other command reads as words in the "Waiting for ..." heartbeat.
    #[test]
    fn every_model_lane_command_has_a_readable_label() {
        const CONTROL: &[&str] = &["hello", "unload", "keep", "queue", "memory", "pin", "unpin", "check", "download"];
        for name in effectcraft_ml_protocol::Command::NAMES {
            if CONTROL.contains(name) {
                continue;
            }
            assert_ne!(super::label(name), *name, "{name} has no label");
        }
    }

    use super::*;
    use crate::config::Config;
    use crate::testutil::engine;
    use effectcraft_ml_protocol::Message;

    fn beats(ev: &[Event], id: JobId) -> Vec<Queued> {
        ev.iter().filter_map(|e| if let Event::Progress(p) = e { p.queued.filter(|_| p.id == id) } else { None }).collect()
    }

    /// The command of a request line.
    fn cmd(line: &str) -> Command {
        match Message::parse(line) {
            Ok(Message::Request(r)) => r.command,
            other => panic!("{other:?}"),
        }
    }

    fn sched(class: Class, rank: u64) -> Option<Sched> {
        Some(Sched { class, rank, editor_cap: None })
    }

    /// Keys queued `at` seconds after `t0`, in arrival order.
    fn keys(t0: Instant, ks: &[(Option<Sched>, u64)]) -> Vec<Key> {
        ks.iter().enumerate().map(|(i, (s, at))| Key { sched: *s, at: t0 + Duration::from_secs(*at), seq: i as u64 }).collect()
    }

    fn order(ks: &[Key], now: Instant) -> Vec<usize> {
        run_order(ks, now)
    }

    #[test]
    fn jobs_run_by_class_then_rank_then_arrival() {
        let t0 = Instant::now();
        let ks = keys(
            t0,
            &[
                (sched(Class::Prefetch, 5), 0),
                (sched(Class::User, 0), 0),
                (sched(Class::Export, 1), 0),
                (sched(Class::Viewer, 3), 0),
                (sched(Class::Viewer, 0), 0),
                (sched(Class::Prefetch, 2), 0),
                (None, 0),
                (sched(Class::Unknown, 0), 0),
            ],
        );
        assert_eq!(order(&ks, t0), [4, 3, 2, 1, 6, 7, 5, 0]);
        assert_eq!(pick(&ks, t0), Some(4));
        assert_eq!(pick(&[], t0), None);
    }

    #[test]
    fn requests_without_sched_stay_first_come_first_served() {
        let t0 = Instant::now();
        let ks = keys(t0, &[(None, 0), (None, 10), (None, 70), (None, 71), (None, 300)]);
        // Some aged, some not: arrival order all the same.
        for later in [70, 100, 131, 400, 1000] {
            assert_eq!(order(&ks, t0 + Duration::from_secs(later)), [0, 1, 2, 3, 4], "{later} s");
        }
    }

    #[test]
    fn a_minute_old_prefetch_outranks_a_fresh_user_job() {
        let t0 = Instant::now();
        let ks = keys(t0, &[(sched(Class::Prefetch, 40), 0), (sched(Class::User, 0), 60)]);
        assert_eq!(pick(&ks, t0 + AGING - Duration::from_millis(1)), Some(1));
        assert_eq!(pick(&ks, t0 + AGING), Some(0));
        assert_eq!(ks[0].class(t0 + AGING), Class::User);
    }

    /// Review 1 A21: a user job queued behind a steady stream of exports (each job 5 s, two
    /// new exports per job) starts within a minute plus one job.
    #[test]
    fn a_user_job_behind_a_steady_stream_of_exports_runs_within_aging_plus_one_job() {
        const JOB: Duration = Duration::from_secs(5);
        let t0 = Instant::now();
        let mut queue = vec![Key { sched: sched(Class::Export, 1), at: t0, seq: 0 }, Key { sched: sched(Class::User, 0), at: t0, seq: 1 }];
        let mut seq = 2;
        let mut t = t0;
        let started = loop {
            let i = pick(&queue, t).unwrap();
            let k = queue.remove(i);
            if k.sched == sched(Class::User, 0) {
                break t;
            }
            assert!(t - t0 <= AGING + JOB, "the user job is still waiting");
            t += JOB;
            for _ in 0..2 {
                queue.push(Key { sched: sched(Class::Export, 1), at: t, seq });
                seq += 1;
            }
        };
        assert!(started - t0 <= AGING + JOB, "{:?}", started - t0);
        assert!(started - t0 >= AGING, "exports first while it is young: {:?}", started - t0);
    }

    #[test]
    fn an_old_prefetch_never_passes_a_viewer_or_export_job() {
        let t0 = Instant::now();
        let ks = keys(t0, &[(sched(Class::Prefetch, 2), 0), (sched(Class::Export, 1), 199), (sched(Class::Viewer, 0), 199), (sched(Class::User, 0), 199)]);
        let now = t0 + Duration::from_secs(200);
        assert_eq!(order(&ks, now), [2, 1, 0, 3]);
        assert_eq!(ks[0].class(now), Class::User);
        // An aged user job reaches `export`, never `viewer`.
        let ks = keys(t0, &[(sched(Class::User, 0), 0), (sched(Class::Viewer, 9), 500)]);
        assert_eq!(order(&ks, t0 + Duration::from_secs(500)), [1, 0]);
        assert_eq!(ks[0].class(t0 + Duration::from_secs(500)), Class::Export);
    }

    /// An aged job counts as rank 0 in its new class: an aged user job goes
    /// before an export queued earlier (rank 1); an aged prefetch goes before the user jobs that
    /// came after it.
    #[test]
    fn an_aged_job_counts_as_rank_zero_in_its_new_class() {
        let t0 = Instant::now();
        let ks = keys(t0, &[(sched(Class::Export, 1), 0), (sched(Class::User, 0), 1)]);
        assert_eq!(order(&ks, t0 + Duration::from_secs(60)), [0, 1], "not yet aged");
        assert_eq!(order(&ks, t0 + Duration::from_secs(61)), [1, 0], "aged: before the older export");
        let ks = keys(t0, &[(sched(Class::User, 0), 0), (sched(Class::Prefetch, 9), 1), (sched(Class::User, 0), 2)]);
        assert_eq!(order(&ks, t0 + Duration::from_millis(60_500)), [0, 2, 1], "the prefetch is not aged yet");
        assert_eq!(order(&ks, t0 + Duration::from_secs(61)), [0, 1, 2], "aged: before the later user job");
    }

    #[test]
    fn close_returns_every_queued_entry_once() {
        let (e, _buf) = engine(Config::default(), vec![]);
        let q = Queue::default();
        let now = Instant::now();
        for id in 1..=3 {
            assert!(q.push(e.register(id).unwrap(), cmd(&format!(r#"{{"id":{id},"cmd":"hello"}}"#)), None, now).is_ok());
        }
        let Next::Job(first, _) = q.next(Duration::ZERO) else { panic!("a job") };
        assert_eq!(first.id, 1);
        let mut gone: Vec<JobId> = q.close().iter().map(|j| j.id).collect();
        gone.sort_unstable();
        assert_eq!(gone, [2, 3]);
        assert!(q.close().is_empty());
        assert!(q.push(e.register(4).unwrap(), cmd(r#"{"id":4,"cmd":"hello"}"#), None, now).is_err(), "closed: nothing joins");
        assert!(matches!(q.next(Duration::from_secs(5)), Next::Stopped));
    }

    #[test]
    fn next_waits_for_a_job_or_reports_idle() {
        let (e, _buf) = engine(Config::default(), vec![]);
        let q = Arc::new(Queue::default());
        assert!(matches!(q.next(Duration::from_millis(20)), Next::Idle));
        let job = e.register(1).unwrap();
        let pusher = {
            let q = q.clone();
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(50));
                assert!(q.push(job, cmd(r#"{"id":1,"cmd":"hello"}"#), None, Instant::now()).is_ok());
            })
        };
        assert!(matches!(q.next(Duration::from_secs(20)), Next::Job(j, _) if j.id == 1));
        pusher.join().unwrap();
    }

    #[test]
    fn heartbeats_name_the_running_command_and_each_place_in_line() {
        let (e, buf) = engine(Config::default(), vec![]);
        let q = Queue::default();
        let now = Instant::now();
        assert!(q.push(e.register(1).unwrap(), cmd(r#"{"id":1,"cmd":"recognise","audio":"a.wav"}"#), None, now).is_ok());
        assert!(matches!(q.next(Duration::ZERO), Next::Job(j, _) if j.id == 1));
        // A user job, then a viewer frame: the frame is first in line.
        assert!(q.push(e.register(2).unwrap(), cmd(r#"{"id":2,"cmd":"recognise","audio":"b.wav"}"#), sched(Class::User, 0), now).is_ok());
        assert!(
            q.push(e.register(3).unwrap(), cmd(r#"{"id":3,"cmd":"upscale","input":"f.bin","width":4,"height":4,"out":"o.bin"}"#), sched(Class::Viewer, 0), now)
                .is_ok()
        );
        assert_eq!(q.queued(), [3, 2]);
        q.beat(e.sink());
        let ev = buf.events();
        assert_eq!(beats(&ev, 3), [Queued { position: 1, ahead: 1 }]);
        assert_eq!(beats(&ev, 2), [Queued { position: 2, ahead: 2 }]);
        assert!(beats(&ev, 1).is_empty(), "the running job gets none");
        let Some(Event::Progress(p)) = ev.iter().find(|x| x.id() == Some(2)) else { panic!("{ev:?}") };
        assert_eq!((p.fraction, p.message.as_str()), (-1.0, "Waiting for speech recognition"));
        // A removed job is out of the line: no more heartbeats, it never runs.
        assert_eq!(q.remove(3).map(|j| j.id), Some(3));
        assert!(q.remove(3).is_none());
        q.beat(e.sink());
        assert_eq!(beats(&buf.events(), 3).len(), 1);
        q.finish();
        assert!(matches!(q.next(Duration::ZERO), Next::Job(j, _) if j.id == 2));
        assert!(q.close().is_empty());
    }

    #[test]
    fn the_snapshot_shows_classes_aging_and_the_order() {
        let (e, _buf) = engine(Config::default(), vec![]);
        let q = Queue::default();
        let t0 = Instant::now();
        assert!(q.push(e.register(1).unwrap(), cmd(r#"{"id":1,"cmd":"recognise","audio":"a.wav"}"#), None, t0).is_ok());
        assert!(
            q.push(e.register(2).unwrap(), cmd(r#"{"id":2,"cmd":"cuts","input":"f.bin","width":4,"height":4,"count":2}"#), sched(Class::Prefetch, 7), t0)
                .is_ok()
        );
        assert!(
            q.push(e.register(3).unwrap(), cmd(r#"{"id":3,"cmd":"upscale","input":"f.bin","width":4,"height":4,"out":"o.bin"}"#), sched(Class::Export, 1), t0)
                .is_ok()
        );
        let s = q.snapshot(t0);
        assert_eq!(s.running, None);
        assert_eq!(
            s.queued.iter().map(|w| (w.id, w.command, w.class, w.now, w.rank)).collect::<Vec<_>>(),
            [(3, "upscale", Class::Export, Class::Export, 1), (1, "recognise", Class::User, Class::User, 0), (2, "cuts", Class::Prefetch, Class::Prefetch, 7),]
        );
        let later = q.snapshot(t0 + AGING);
        assert_eq!(later.queued.iter().map(|w| (w.id, w.now)).collect::<Vec<_>>(), [(1, Class::Export), (3, Class::Export), (2, Class::User)]);
        assert_eq!(later.queued[0].waited, AGING);
    }

    /// The reply names the running job with its last progress and how long it ran,
    /// and the waiting ones in run order with the class they were sent with; an idle line is empty.
    #[test]
    fn the_reply_shows_the_running_jobs_progress_and_the_waiting_order() {
        let (e, _buf) = engine(Config::default(), vec![]);
        let q = Queue::default();
        let t0 = Instant::now();
        assert_eq!(q.reply(t0), QueueReply::default(), "an idle line");
        assert!(q.push(e.register(1).unwrap(), cmd(r#"{"id":1,"cmd":"recognise","audio":"a.wav"}"#), sched(Class::User, 0), t0).is_ok());
        let Next::Job(running, _) = q.next(Duration::ZERO) else { panic!("a job") };
        // No progress yet: no fraction, no message.
        let r = q.reply(Instant::now()).running.expect("running");
        assert_eq!((r.id, r.fraction, r.message), (1, None, None));
        running.progress(0.4, "Transcribing");
        assert!(
            q.push(e.register(2).unwrap(), cmd(r#"{"id":2,"cmd":"cuts","input":"f.bin","width":4,"height":4,"count":2}"#), sched(Class::Prefetch, 3), t0)
                .is_ok()
        );
        assert!(q.push(e.register(3).unwrap(), cmd(r#"{"id":3,"cmd":"recognise","audio":"b.wav"}"#), sched(Class::Viewer, 0), t0).is_ok());
        let now = t0 + Duration::from_secs(5);
        let reply = q.reply(now);
        let r = reply.running.expect("running");
        assert_eq!((r.id, r.cmd.as_str(), r.class, r.fraction, r.message.as_deref()), (1, "recognise", Class::User, Some(0.4), Some("Transcribing")));
        assert!(r.elapsed_ms.is_some() && r.waited_ms == 0, "{r:?}");
        assert_eq!(
            reply.waiting.iter().map(|w| (w.id, w.class, w.rank, w.waited_ms)).collect::<Vec<_>>(),
            [(3, Class::Viewer, 0, 5000), (2, Class::Prefetch, 3, 5000)]
        );
        // A progress without a fraction (-1) is "no fraction" (progress events are rate limited: wait one out).
        std::thread::sleep(Duration::from_millis(150));
        running.progress(-1.0, "Loading");
        let r = q.reply(Instant::now()).running.expect("running");
        assert_eq!((r.fraction, r.message.as_deref()), (None, Some("Loading")));
    }

    /// Only a strictly higher **base** class nests: an aged `user` job (it now
    /// competes as `export`) never nests in a `user` job, a viewer frame does; one level only,
    /// and the fast-path flag follows the line.
    #[test]
    fn a_user_job_never_nests_in_a_user_job() {
        let (e, _buf) = engine(Config::default(), vec![]);
        let q = Queue::default();
        let now = Instant::now();
        let long_ago = now.checked_sub(AGING * 2).unwrap_or(now);
        assert!(q.push(e.register(1).unwrap(), cmd(r#"{"id":1,"cmd":"recognise","audio":"a.wav"}"#), sched(Class::User, 0), now).is_ok());
        assert!(matches!(q.next(Duration::ZERO), Next::Job(j, _) if j.id == 1));
        assert!(!q.preempt_waiting());
        assert!(q.push(e.register(2).unwrap(), cmd(r#"{"id":2,"cmd":"recognise","audio":"b.wav"}"#), sched(Class::User, 0), long_ago).is_ok());
        assert_eq!(q.snapshot(now).queued[0].now, Class::Export, "aged");
        assert!(!q.preempt_waiting());
        assert!(q.take_higher(Class::User, now, |_| true).is_none());
        // A prefetch never nests in a user job either; a viewer frame does.
        assert!(
            q.push(e.register(3).unwrap(), cmd(r#"{"id":3,"cmd":"cuts","input":"f.bin","width":4,"height":4,"count":2}"#), sched(Class::Prefetch, 2), now)
                .is_ok()
        );
        assert!(q.take_higher(Class::User, now, |_| true).is_none());
        let frame = r#"{"id":4,"cmd":"upscale","input":"f.bin","width":4,"height":4,"out":"o.bin"}"#;
        assert!(q.push(e.register(4).unwrap(), cmd(frame), sched(Class::Viewer, 0), now).is_ok());
        assert!(q.preempt_waiting());
        // Refused by the memory guard: it stays queued.
        assert!(q.take_higher(Class::User, now, |_| false).is_none());
        assert_eq!(q.queued().len(), 3);
        let Some((nested, c)) = q.take_higher(Class::User, now, |_| true) else { panic!("the frame nests") };
        assert_eq!((nested.id, c.name()), (4, "upscale"));
        let s = q.snapshot(now);
        assert_eq!((s.running.map(|r| r.id), s.outer.map(|r| r.id)), (Some(4), Some(1)));
        assert_eq!(q.running_job(), Some((4, Class::Viewer)));
        // One level: nothing nests in a nested job, and the flag says so.
        assert!(q.push(e.register(5).unwrap(), cmd(&frame.replace(":4,", ":5,")), sched(Class::Viewer, 0), now).is_ok());
        assert!(!q.preempt_waiting());
        assert!(q.take_higher(Class::User, now, |_| true).is_none());
        q.end_nested();
        assert_eq!(q.running_job(), Some((1, Class::User)));
        assert!(q.preempt_waiting(), "frame 5 waits");
        assert_eq!(q.reply(now).outer, None);
    }

    /// The job paused at a checkpoint gets a "Paused" heartbeat (no place in
    /// line); the queued ones wait for the nested job.
    #[test]
    fn a_paused_job_gets_heartbeats() {
        let (e, buf) = engine(Config::default(), vec![]);
        let q = Queue::default();
        let now = Instant::now();
        assert!(q.push(e.register(1).unwrap(), cmd(r#"{"id":1,"cmd":"recognise","audio":"a.wav"}"#), None, now).is_ok());
        assert!(matches!(q.next(Duration::ZERO), Next::Job(j, _) if j.id == 1));
        let frame = |id: JobId| cmd(&format!(r#"{{"id":{id},"cmd":"upscale","input":"f.bin","width":4,"height":4,"out":"o.bin"}}"#));
        assert!(q.push(e.register(2).unwrap(), frame(2), sched(Class::Viewer, 0), now).is_ok());
        assert!(q.push(e.register(3).unwrap(), frame(3), sched(Class::Export, 1), now).is_ok());
        assert!(q.take_higher(Class::User, now, |_| true).is_some());
        q.beat(e.sink());
        let ev = buf.events();
        let paused: Vec<&Progress> = ev.iter().filter_map(|x| if let Event::Progress(p) = x { (p.id == 1).then_some(p) } else { None }).collect();
        assert_eq!(paused.len(), 1, "{ev:?}");
        assert_eq!((paused[0].fraction, paused[0].message.as_str(), paused[0].queued), (-1.0, PAUSED, None));
        assert_eq!(beats(&ev, 3), [Queued { position: 1, ahead: 1 }]);
        let Some(Event::Progress(p)) = ev.iter().find(|x| x.id() == Some(3)) else { panic!("{ev:?}") };
        assert_eq!(p.message, "Waiting for AI upscaling");
        q.end_nested();
        q.beat(e.sink());
        assert_eq!(buf.events().iter().filter(|x| matches!(x, Event::Progress(p) if p.id == 1)).count(), 1, "no more once it runs again");
    }
}
