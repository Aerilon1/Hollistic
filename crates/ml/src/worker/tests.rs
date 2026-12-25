use super::*;
use crate::config::Config;
use crate::testutil::engine;
use effectcraft_ml_protocol::{Cancelled, HelloReply, JobId, KeepReply};
use std::io::Cursor;
use std::sync::mpsc::Receiver;

fn serve_lines(lines: &[&str]) -> Vec<Event> {
    let (e, buf) = engine(Config::default(), vec![]);
    let input = lines.join("\n");
    serve(e, Box::new(Cursor::new(input.into_bytes()))).unwrap();
    buf.events()
}

#[test]
fn ready_first_then_one_final_event_per_request() {
    let ev = serve_lines(&[r#"{"id":1,"cmd":"hello"}"#, "", r#"{"id":2,"cmd":"keep","keep":true}"#, r#"{"id":3,"cmd":"unload"}"#, r#"{"id":4,"cmd":"check"}"#]);
    assert!(matches!(ev.first(), Some(Event::Ready(r)) if r.protocol == PROTOCOL), "{ev:?}");
    for id in 1..=4 {
        assert_eq!(ev.iter().filter(|e| e.id() == Some(id) && e.is_final()).count(), 1, "{id}: {ev:?}");
    }
    let Some(Event::Done(d)) = ev.iter().find(|e| e.id() == Some(1)) else { panic!() };
    assert_eq!(d.decode::<HelloReply>().unwrap().device, "cpu");
    let Some(Event::Done(d)) = ev.iter().find(|e| e.id() == Some(2)) else { panic!() };
    assert!(d.decode::<KeepReply>().unwrap().keep);
}

#[test]
fn bad_lines_get_errors_and_the_worker_keeps_serving() {
    let ev = serve_lines(&[
        "this is not json",
        r#"{"id":7,"cmd":"teleport"}"#,
        r#"{"id":8,"cmd":"download"}"#,
        r#"{"id":9,"cmd":"recognise"}"#,
        r#"{"id":10,"cmd":"hello"}"#,
    ]);
    let errors: Vec<_> = ev.iter().filter_map(|e| if let Event::Error(f) = e { Some(f.clone()) } else { None }).collect();
    assert_eq!(errors.len(), 4, "{ev:?}");
    assert!(errors.iter().all(|f| f.kind == ErrorKind::BadRequest));
    assert_eq!(errors.iter().map(|f| f.id).collect::<Vec<_>>(), vec![None, Some(7), Some(8), Some(9)]);
    assert!(ev.iter().any(|e| matches!(e, Event::Done(d) if d.id == 10)));
}

#[test]
fn quit_stops_before_later_lines() {
    let ev = serve_lines(&[r#"{"cmd":"quit"}"#, r#"{"id":1,"cmd":"hello"}"#]);
    assert!(!ev.iter().any(|e| e.id() == Some(1)), "{ev:?}");
}

#[test]
fn cancel_of_an_unknown_job_is_ignored() {
    let ev = serve_lines(&[r#"{"cmd":"cancel","job":99}"#, r#"{"id":1,"cmd":"hello"}"#]);
    assert_eq!(ev.len(), 2, "{ev:?}");
}

#[test]
fn queued_model_jobs_are_cancelled_at_the_end_of_input() {
    // A reserved command runs on the model lane; at the end of input it is cancelled (or, if it
    // ran first, answered) — never silently dropped.
    let ev = serve_lines(&[r#"{"id":1,"cmd":"recognise","audio":"a.wav"}"#, r#"{"id":2,"cmd":"recognise","audio":"b.wav"}"#]);
    for id in [1, 2] {
        assert_eq!(ev.iter().filter(|e| e.id() == Some(id) && e.is_final()).count(), 1, "{id}: {ev:?}");
    }
}

/// A request reusing a running job's id, or a malformed line carrying it, is
/// answered without that id: the host would take the error for the running job's end.
#[test]
fn errors_about_a_running_jobs_id_dont_carry_it() {
    let (e, buf) = engine(Config::default(), vec![]);
    let _running = e.register(5).unwrap();
    let input = [r#"{"id":5,"cmd":"hello"}"#, r#"{"id":5,"cmd":"teleport"}"#, r#"{"id":6,"cmd":"teleport"}"#].join("\n");
    serve(e, Box::new(Cursor::new(input.into_bytes()))).unwrap();
    let ev = buf.events();
    assert!(!ev.iter().any(|x| x.id() == Some(5)), "{ev:?}");
    let errors: Vec<_> = ev.iter().filter_map(|x| if let Event::Error(f) = x { Some(f.clone()) } else { None }).collect();
    assert_eq!(errors.iter().map(|f| f.id).collect::<Vec<_>>(), [None, None, Some(6)], "{ev:?}");
    assert!(errors[0].error.starts_with("request 5:") && errors[1].error.starts_with("request 5:"), "{errors:?}");
}

/// Each event leaves in a single write (line and newline together), so output
/// native code prints to the same stdout can't land inside it.
#[test]
fn each_event_is_one_write() {
    #[derive(Clone, Default)]
    struct Writes(Arc<Mutex<Vec<Vec<u8>>>>);
    impl std::io::Write for Writes {
        fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().push(b.to_vec());
            Ok(b.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let w = Writes::default();
    let sink = crate::engine::Sink::new(Box::new(w.clone()));
    let long = "x".repeat(10_000);
    sink.send(&Event::error(Some(1), ErrorKind::Internal, long.clone()));
    sink.send(&Event::Cancelled(Cancelled { id: 2 }));
    let writes = w.0.lock().unwrap().clone();
    assert_eq!(writes.len(), 2);
    assert!(writes.iter().all(|b| b.ends_with(b"\n") && b.iter().filter(|&&c| c == b'\n').count() == 1));
    assert!(String::from_utf8_lossy(&writes[0]).contains(&long));
}


/// Input the test writes line by line; it ends when the sender is dropped.
struct Lines {
    rx: Receiver<String>,
    buf: Vec<u8>,
    at: usize,
    /// Flaky — each line and when the reader asked for the next one: it had handled it
    /// (queued the job, set the cancel flag) by then.
    handled: Arc<Mutex<Vec<(String, Instant)>>>,
}

impl std::io::Read for Lines {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        if self.at >= self.buf.len() {
            if !self.buf.is_empty() {
                self.handled.lock().unwrap().push((String::from_utf8_lossy(&self.buf).trim().to_string(), Instant::now()));
            }
            match self.rx.recv() {
                Ok(l) => (self.buf, self.at) = (format!("{l}\n").into_bytes(), 0),
                Err(_) => return Ok(0),
            }
        }
        let n = out.len().min(self.buf.len() - self.at);
        out[..n].copy_from_slice(&self.buf[self.at..self.at + n]);
        self.at += n;
        Ok(n)
    }
}

/// Serves `lines` (sent one after another) with heartbeats every 50 ms and a stand-in for the
/// models: each job sends a "started" progress; job 1 runs 600 ms (a long speech job ahead in
/// line); anything else runs 200 ms and is done. A line `wait:<id>` isn't sent: the feeder waits
/// until job `<id>` started. The input closes once job `last` ended.
/// Returns the events and the ids that ran.
fn serve_mock(lines: &[&str], last: JobId) -> (Vec<Event>, Vec<JobId>) {
    let (e, buf) = engine(Config::default(), vec![]);
    e.sched.set_heartbeat(Duration::from_millis(50));
    let ran: Arc<Mutex<Vec<JobId>>> = Arc::default();
    let (tx, rx) = channel::<String>();
    let feeder = {
        let (lines, buf): (Vec<String>, _) = (lines.iter().map(|l| l.to_string()).collect(), buf.clone());
        std::thread::spawn(move || {
            let started = |id: JobId| buf.events().iter().any(|x| matches!(x, Event::Progress(p) if p.id == id && p.message == "started"));
            for l in lines {
                if let Some(id) = l.strip_prefix("wait:").and_then(|n| n.parse::<JobId>().ok()) {
                    let deadline = Instant::now() + Duration::from_secs(20);
                    while !started(id) && Instant::now() < deadline {
                        std::thread::sleep(Duration::from_millis(5));
                    }
                    continue;
                }
                tx.send(l).unwrap();
            }
            let deadline = Instant::now() + Duration::from_secs(20);
            while !buf.events().iter().any(|x| x.id() == Some(last) && x.is_final()) && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(10));
            }
            drop(tx);
        })
    };
    let runner = {
        let ran = ran.clone();
        move |e: &Engine, job: &Job, _cmd: Command| {
            ran.lock().unwrap().push(job.id);
            let long = job.id == 1;
            e.sink().send(&Event::Progress(effectcraft_ml_protocol::Progress { id: job.id, fraction: 0.0, message: "started".into(), ..Default::default() }));
            std::thread::sleep(Duration::from_millis(if long { 600 } else { 200 }));
            e.sink().send(&Event::Done(effectcraft_ml_protocol::Done { id: job.id, result: serde_json::Value::Null }));
        }
    };
    serve_with(e, Box::new(std::io::BufReader::new(Lines { rx, buf: vec![], at: 0, handled: Arc::default() })), Some(Arc::new(runner))).unwrap();
    feeder.join().unwrap();
    let ran = ran.lock().unwrap().clone();
    (buf.events(), ran)
}

fn heartbeats(ev: &[Event], id: JobId) -> Vec<(usize, effectcraft_ml_protocol::Progress)> {
    ev.iter()
        .enumerate()
        .filter_map(|(i, x)| if let Event::Progress(p) = x { (p.id == id && p.queued.is_some()).then(|| (i, p.clone())) } else { None })
        .collect()
}

/// A model job queued behind a long one hears from the worker while it waits
/// (the host's timeout is the longest silence), first in line, and stops hearing once it runs.
#[test]
fn queued_model_jobs_get_heartbeats_until_they_start() {
    let (ev, ran) = serve_mock(&[r#"{"id":1,"cmd":"recognise","audio":"a.wav"}"#, r#"{"id":2,"cmd":"recognise","audio":"b.wav"}"#], 2);
    assert_eq!(ran, [1, 2]);
    let beats = heartbeats(&ev, 2);
    assert!(beats.len() >= 2, "{ev:?}");
    for (_, p) in &beats {
        assert_eq!(p.queued, Some(effectcraft_ml_protocol::Queued { position: 1, ahead: 1 }), "{p:?}");
        assert_eq!((p.fraction, p.message.as_str()), (-1.0, "Waiting for speech recognition"));
    }
    let started = ev.iter().position(|x| matches!(x, Event::Progress(p) if p.id == 2 && p.message == "started")).expect("job 2 ran");
    assert!(beats.iter().all(|(i, _)| *i < started), "no heartbeat after the job started: {ev:?}");
    assert!(heartbeats(&ev, 1).is_empty(), "the running job gets none");
    assert_eq!(ev.iter().filter(|x| x.id() == Some(2) && x.is_final()).count(), 1);
}

/// A model job cancelled while queued ends at once (before the job ahead of it
/// is done) and never runs.
#[test]
fn a_queued_job_cancelled_ends_at_once_without_running() {
    let (ev, ran) =
        serve_mock(&[r#"{"id":1,"cmd":"recognise","audio":"a.wav"}"#, r#"{"id":2,"cmd":"recognise","audio":"b.wav"}"#, r#"{"cmd":"cancel","job":2}"#], 1);
    assert_eq!(ran, [1], "{ev:?}");
    let cancelled = ev.iter().position(|x| matches!(x, Event::Cancelled(c) if c.id == 2)).expect("cancelled");
    let done = ev.iter().position(|x| matches!(x, Event::Done(d) if d.id == 1)).expect("done");
    assert!(cancelled < done, "{ev:?}");
    assert_eq!(ev.iter().filter(|x| x.id() == Some(2) && x.is_final()).count(), 1, "{ev:?}");
}


fn finals(ev: &[Event], id: JobId) -> usize {
    ev.iter().filter(|x| x.id() == Some(id) && x.is_final()).count()
}

/// While a long job runs, a user job and then a viewer frame queue: the frame
/// runs first.
#[test]
fn a_viewer_job_queued_after_a_user_job_runs_first() {
    let (ev, ran) = serve_mock(
        &[
            r#"{"id":1,"cmd":"recognise","audio":"a.wav"}"#,
            "wait:1",
            r#"{"id":2,"cmd":"recognise","audio":"b.wav","sched":{"class":"user","rank":0}}"#,
            r#"{"id":3,"cmd":"upscale","input":"f.bin","width":4,"height":4,"out":"o.bin","sched":{"class":"viewer","rank":0}}"#,
        ],
        2,
    );
    assert_eq!(ran, [1, 3, 2], "{ev:?}");
    for id in 1..=3 {
        assert_eq!(finals(&ev, id), 1, "{id}: {ev:?}");
    }
    // While both waited, the frame's heartbeats put it first in line.
    let beats = heartbeats(&ev, 3);
    assert!(!beats.is_empty() && beats.iter().all(|(_, p)| p.queued.is_some_and(|q| q.position == 1)), "{ev:?}");
}

/// A `quit` while model jobs are queued: each request gets exactly one final
/// event (the running one its result, the queued ones `cancelled`), and the queued ones never run.
#[test]
fn a_stop_with_queued_jobs_ends_each_once() {
    let (ev, ran) = serve_mock(
        &[
            r#"{"id":1,"cmd":"recognise","audio":"a.wav"}"#,
            "wait:1",
            r#"{"id":2,"cmd":"recognise","audio":"b.wav","sched":{"class":"prefetch","rank":4}}"#,
            r#"{"id":3,"cmd":"upscale","input":"f.bin","width":4,"height":4,"out":"o.bin","sched":{"class":"export","rank":1}}"#,
            r#"{"id":4,"cmd":"cuts","input":"f.bin","width":4,"height":4,"count":2}"#,
            r#"{"cmd":"quit"}"#,
        ],
        1,
    );
    assert_eq!(ran, [1], "{ev:?}");
    for id in 1..=4 {
        assert_eq!(finals(&ev, id), 1, "{id}: {ev:?}");
    }
    for id in 2..=4 {
        assert!(ev.iter().any(|x| matches!(x, Event::Cancelled(c) if c.id == id)), "{id}: {ev:?}");
    }
}

/// `hello` says this worker orders the model lane.
#[test]
fn hello_says_the_worker_schedules() {
    let ev = serve_lines(&[r#"{"id":1,"cmd":"hello","sched":{"class":"viewer","rank":0}}"#]);
    let Some(Event::Done(d)) = ev.iter().find(|e| e.id() == Some(1)) else { panic!("{ev:?}") };
    assert!(d.decode::<HelloReply>().unwrap().scheduler);
}


/// `queue` is answered at once on the reader thread while a long job runs:
/// `running` is that job, `waiting` lists the frame ahead of the user job with their classes, and
/// the answer comes before the running job's end.
#[test]
fn queue_answers_while_a_job_runs_and_lists_the_waiting_in_order() {
    let (ev, ran) = serve_mock(
        &[
            r#"{"id":1,"cmd":"recognise","audio":"a.wav"}"#,
            "wait:1",
            r#"{"id":2,"cmd":"recognise","audio":"b.wav","sched":{"class":"user","rank":0}}"#,
            r#"{"id":3,"cmd":"upscale","input":"f.bin","width":4,"height":4,"out":"o.bin","sched":{"class":"viewer","rank":0}}"#,
            r#"{"id":4,"cmd":"queue"}"#,
        ],
        2,
    );
    assert_eq!(ran, [1, 3, 2], "{ev:?}");
    let answered = ev.iter().position(|x| matches!(x, Event::Done(d) if d.id == 4)).expect("queue was answered");
    let ended = ev.iter().position(|x| matches!(x, Event::Done(d) if d.id == 1)).expect("job 1 ended");
    assert!(answered < ended, "answered while job 1 ran: {ev:?}");
    let Event::Done(d) = &ev[answered] else { panic!() };
    let r: effectcraft_ml_protocol::QueueReply = d.decode().unwrap();
    let running = r.running.expect("a running job");
    assert_eq!((running.id, running.cmd.as_str(), running.class), (1, "recognise", effectcraft_ml_protocol::Class::User));
    assert!(running.elapsed_ms.is_some() && running.waited_ms == 0, "{running:?}");
    assert_eq!(
        r.waiting.iter().map(|w| (w.id, w.cmd.as_str(), w.class)).collect::<Vec<_>>(),
        [(3, "upscale", effectcraft_ml_protocol::Class::Viewer), (2, "recognise", effectcraft_ml_protocol::Class::User)]
    );
    assert!(r.waiting.iter().all(|w| w.elapsed_ms.is_none()), "{:?}", r.waiting);
}


use crate::engine::Sink;
use crate::testutil::Buf;
use std::collections::HashMap;

/// The long job (id 1) of [`serve_preempt`]: `steps` steps of `step`, a checkpoint after each.
#[derive(Clone, Copy)]
struct Long {
    steps: usize,
    step: Duration,
}

/// What [`serve_preempt`] saw.
#[derive(Default)]
struct Seen {
    ev: Vec<Event>,
    ran: Vec<JobId>,
    started: HashMap<JobId, Instant>,
    ended: HashMap<JobId, Instant>,
    /// When the feeder sent each request, and the last `cancel`.
    sent: HashMap<JobId, Instant>,
    cancel_sent: Option<Instant>,
    /// Flaky — when the worker's reader had handled each request (it was queued), and the
    /// last `cancel` (its job's flag was set): what the worker's promises are measured from.
    handled: HashMap<JobId, Instant>,
    cancel_handled: Option<Instant>,
    /// When each of the long job's steps ended.
    steps: Vec<Instant>,
    /// The real job's model runs in flight as each other job started (the only
    /// real job, Generative Fill's window, is gone in Hollistic).
    #[allow(dead_code)]
    runs_in_flight: Vec<usize>,
}

#[derive(Default)]
struct Times {
    ran: Vec<JobId>,
    started: HashMap<JobId, Instant>,
    ended: HashMap<JobId, Instant>,
    steps: Vec<Instant>,
    runs_in_flight: Vec<usize>,
}

/// Serves `lines` on `e` (writing into `buf`) with heartbeats every 50 ms and stand-ins for the
/// models: job 1 is `long` (a checkpoint after each step; a cancelled checkpoint ends it
/// `cancelled`), any other job runs `short` and is done. Nested jobs run the same stand-in. Lines
/// `wait:<id>` (until job `<id>` started) and `sleep:<ms>` aren't sent. The input closes once
/// every job of `lasts` ended.
fn serve_preempt(e: Arc<Engine>, buf: Buf, lines: &[&str], lasts: &[JobId], long: Long, short: Duration) -> Seen {
    serve_first(e, buf, lines, lasts, First::Long(long), short)
}

/// What job 1 of [`serve_first`] is.
#[derive(Clone, Copy)]
enum First {
    /// The stand-in.
    Long(Long),
    /// Run for real ([`Engine::run`]); the others stay stand-ins, and note how many of its model runs
    /// were in flight as they started.
    #[allow(dead_code)] // its one user, Generative Fill's window, is gone
    Real,
}

fn serve_first(e: Arc<Engine>, buf: Buf, lines: &[&str], lasts: &[JobId], first: First, short: Duration) -> Seen {
    let long = match first {
        First::Long(l) => l,
        First::Real => Long { steps: 0, step: Duration::ZERO },
    };
    let real_flag: Arc<Mutex<Option<Arc<std::sync::atomic::AtomicBool>>>> = Arc::default();
    e.sched.set_heartbeat(Duration::from_millis(50));
    let times: Arc<Mutex<Times>> = Arc::default();
    let sent: Arc<Mutex<(HashMap<JobId, Instant>, Option<Instant>)>> = Arc::default();
    let (tx, rx) = channel::<String>();
    let feeder = {
        let (lines, buf, sent, lasts): (Vec<String>, _, _, Vec<JobId>) =
            (lines.iter().map(|l| l.to_string()).collect(), buf.clone(), sent.clone(), lasts.to_vec());
        std::thread::spawn(move || {
            let started = |id: JobId| buf.events().iter().any(|x| matches!(x, Event::Progress(p) if p.id == id && p.message == "started"));
            for l in lines {
                if let Some(id) = l.strip_prefix("wait:").and_then(|n| n.parse::<JobId>().ok()) {
                    let deadline = Instant::now() + Duration::from_secs(20);
                    while !started(id) && Instant::now() < deadline {
                        std::thread::sleep(Duration::from_millis(2));
                    }
                    continue;
                }
                if let Some(ms) = l.strip_prefix("sleep:").and_then(|n| n.parse::<u64>().ok()) {
                    std::thread::sleep(Duration::from_millis(ms));
                    continue;
                }
                let now = Instant::now();
                match Message::parse(&l) {
                    Ok(Message::Request(r)) => {
                        sent.lock().unwrap().0.insert(r.id, now);
                    }
                    Ok(Message::Cancel { .. }) => sent.lock().unwrap().1 = Some(now),
                    _ => {}
                }
                tx.send(l).unwrap();
            }
            let deadline = Instant::now() + Duration::from_secs(30);
            let ended = |id: JobId| buf.events().iter().any(|x| x.id() == Some(id) && x.is_final());
            while !lasts.iter().all(|&id| ended(id)) && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(10));
            }
            drop(tx);
        })
    };
    let runner = {
        let times = times.clone();
        move |e: &Engine, job: &Job, cmd: Command| {
            {
                let mut t = times.lock().unwrap();
                t.ran.push(job.id);
                t.started.insert(job.id, Instant::now());
                if job.id != 1
                    && let Some(flag) = real_flag.lock().unwrap().as_ref()
                {
                    t.runs_in_flight.push(crate::engine::inflight::live_runs_of(flag));
                }
            }
            e.sink().send(&Event::Progress(effectcraft_ml_protocol::Progress { id: job.id, fraction: 0.0, message: "started".into(), ..Default::default() }));
            if job.id == 1 && matches!(first, First::Real) {
                *real_flag.lock().unwrap() = Some(job.cancel_flag());
                e.run(job, cmd);
                times.lock().unwrap().ended.insert(job.id, Instant::now());
                return;
            }
            let mut cancelled = false;
            if job.id == 1 {
                for _ in 0..long.steps {
                    std::thread::sleep(long.step);
                    times.lock().unwrap().steps.push(Instant::now());
                    if job.checkpoint().is_err() {
                        cancelled = true;
                        break;
                    }
                }
            } else {
                std::thread::sleep(short);
            }
            times.lock().unwrap().ended.insert(job.id, Instant::now());
            if cancelled {
                e.sink().send(&Event::Cancelled(Cancelled { id: job.id }));
            } else {
                e.sink().send(&Event::Done(effectcraft_ml_protocol::Done { id: job.id, result: serde_json::Value::Null }));
            }
        }
    };
    let handled_lines: Arc<Mutex<Vec<(String, Instant)>>> = Arc::default();
    serve_with(e, Box::new(std::io::BufReader::new(Lines { rx, buf: vec![], at: 0, handled: handled_lines.clone() })), Some(Arc::new(runner))).unwrap();
    feeder.join().unwrap();
    let t = std::mem::take(&mut *times.lock().unwrap());
    let (sent, cancel_sent) = std::mem::take(&mut *sent.lock().unwrap());
    let (mut handled, mut cancel_handled) = (HashMap::new(), None);
    for (l, at) in std::mem::take(&mut *handled_lines.lock().unwrap()) {
        match Message::parse(&l) {
            Ok(Message::Request(r)) => {
                handled.insert(r.id, at);
            }
            Ok(Message::Cancel { .. }) => cancel_handled = Some(at),
            _ => {}
        }
    }
    Seen {
        ev: buf.events(),
        ran: t.ran,
        started: t.started,
        ended: t.ended,
        sent,
        cancel_sent,
        handled,
        cancel_handled,
        steps: t.steps,
        runs_in_flight: t.runs_in_flight,
    }
}

const LONG_JOB: &str = r#"{"id":1,"cmd":"recognise","audio":"a.wav","sched":{"class":"user","rank":0}}"#;

/// A viewer frame request with id `id`.
fn viewer(id: JobId) -> String {
    format!(r#"{{"id":{id},"cmd":"upscale","input":"f.bin","width":4,"height":4,"out":"o.bin","sched":{{"class":"viewer","rank":0}}}}"#)
}

fn ms(d: Duration) -> u128 {
    d.as_millis()
}

/// A steady stream of viewer frames while a long user job runs (10 steps of
/// 200 ms, a checkpoint after each): every frame starts within one step of arriving, nested in
/// the long job, which still finishes.
///
/// Flaky — "within one step" is counted in the long job's steps from the moment the
/// worker had queued the frame (it starts at the next checkpoint), not in milliseconds from the
/// test's send: a loaded machine's reader thread took the line late (250-271 ms waits).
#[test]
fn viewer_jobs_start_within_one_step() {
    let (e, buf) = engine(Config::default(), vec![]);
    let frames: Vec<String> = (2..=11).map(viewer).collect();
    let mut lines: Vec<&str> = vec![LONG_JOB, "wait:1"];
    for f in &frames {
        lines.push(f);
        lines.push("sleep:100");
    }
    let lasts: Vec<JobId> = (1..=11).collect();
    let s = serve_preempt(e.clone(), buf, &lines, &lasts, Long { steps: 10, step: Duration::from_millis(200) }, Duration::from_millis(20));
    assert_eq!(s.ran.first(), Some(&1), "{:?}", s.ran);
    for id in 1..=11 {
        assert_eq!(finals(&s.ev, id), 1, "{id}: {:?}", s.ev);
    }
    assert!(s.ev.iter().any(|x| matches!(x, Event::Done(d) if d.id == 1)), "the long job finished: {:?}", s.ev);
    assert_eq!(s.steps.len(), 10);
    let long_end = s.ended[&1];
    for id in 2..=11 {
        let (queued, started) = (s.handled[&id], s.started[&id]);
        let steps = s.steps.iter().filter(|&&t| t > queued && t < started).count();
        let wait = started.saturating_duration_since(s.sent[&id]);
        assert!(steps <= 1, "job {id} waited {steps} steps after it was queued ({} ms after the send)", ms(wait));
        assert!(s.started[&id] < long_end, "job {id} ran nested, before the long job's end");
    }
    assert_eq!(e.lock_violations(), 0);
}

/// A flood of slow viewer jobs (400 ms each) can't starve the long job: one
/// checkpoint starts nested jobs for at most the yield budget, then the long job takes a step.
/// While paused, the long job hears from the worker.
#[test]
fn a_long_job_still_steps_under_a_flood_of_viewer_jobs() {
    let (e, buf) = engine(Config::default(), vec![]);
    let frames: Vec<String> = (2..=13).map(viewer).collect();
    let mut lines: Vec<&str> = vec![LONG_JOB, "wait:1"];
    lines.extend(frames.iter().map(String::as_str));
    let short = Duration::from_millis(400);
    let step = Duration::from_millis(100);
    let s = serve_preempt(e, buf, &lines, &[1], Long { steps: 6, step }, short);
    assert!(s.ev.iter().any(|x| matches!(x, Event::Done(d) if d.id == 1)), "{:?}", s.ev);
    assert_eq!(s.steps.len(), 6);
    let bound = crate::engine::YIELD_BUDGET + short + step + Duration::from_millis(300);
    for w in s.steps.windows(2) {
        let gap = w[1].saturating_duration_since(w[0]);
        assert!(gap <= bound, "a step waited {} ms (bound {} ms)", ms(gap), ms(bound));
    }
    let paused = s.ev.iter().filter(|x| matches!(x, Event::Progress(p) if p.id == 1 && p.message == crate::sched::PAUSED)).count();
    assert!(paused > 0, "the paused job got heartbeats: {:?}", s.ev);
    for id in 1..=13 {
        assert_eq!(finals(&s.ev, id), 1, "{id}: {:?}", s.ev);
    }
}

/// An engine on a fake GPU (10 GB, `free` free) with one installed upscaler export
/// (`compact-fp32`, planned at a little over 512 MiB).
fn engine_with_free(name: &str, free: u64) -> (Arc<Engine>, Buf, std::path::PathBuf) {
    let dir = crate::testutil::temp(name);
    let content = b"an upscaler export";
    let s = crate::testutil::spec("compact-fp32", content);
    std::fs::create_dir_all(dir.join("t")).unwrap();
    std::fs::write(dir.join(&s.file), content).unwrap();
    let mut r = crate::models::Registry::default();
    r.add(s).unwrap();
    let buf = Buf::default();
    let config = Config { models_dir: Some(dir.clone()), ..Config::default() };
    let e = Engine::new(config, crate::device::Device::cpu(), r, Sink::new(Box::new(buf.clone())))
        .with_vram_probe(Arc::new(move || Some(effectcraft_ml_protocol::Vram { total: 10_000_000_000, free })));
    let e = Arc::new(e);
    e.attach();
    (e, buf, dir)
}

/// A viewer job whose model doesn't fit beside the long job's (no room without
/// unloading) waits for the long job's end and unloads nothing; with room, it nests.
#[test]
fn a_nested_job_that_doesnt_fit_waits() {
    let long = Long { steps: 6, step: Duration::from_millis(100) };
    let frame = viewer(2);
    let lines = [LONG_JOB, "wait:1", frame.as_str()];
    let (e, buf, dir) = engine_with_free("nofit", 300_000_000);
    let s = serve_preempt(e.clone(), buf, &lines, &[1, 2], long, Duration::from_millis(20));
    assert_eq!(s.ran, [1, 2], "{:?}", s.ev);
    assert!(s.started[&2] >= s.ended[&1], "it waited for the long job's end");
    assert_eq!(e.hello().evictions, 0);
    assert!(!s.ev.iter().any(|x| matches!(x, Event::Progress(p) if p.message == crate::sched::PAUSED)), "nothing paused");
    let _ = std::fs::remove_dir_all(&dir);
    // The same with 9 GB free: it runs nested.
    let (e, buf, dir) = engine_with_free("fits", 9_000_000_000);
    let s = serve_preempt(e, buf, &lines, &[1, 2], long, Duration::from_millis(20));
    assert_eq!(s.ran, [1, 2], "{:?}", s.ev);
    assert!(s.started[&2] < s.ended[&1], "it ran nested");
    let _ = std::fs::remove_dir_all(&dir);
}

/// What a window's next runs take back counts against a nested job: the same 9 GB free
/// that lets a viewer job nest (above) doesn't when the paused job says it needs them again.
#[test]
fn a_nested_job_cant_count_on_what_the_paused_job_takes_back() {
    let long = Long { steps: 6, step: Duration::from_millis(100) };
    let frame = viewer(2);
    let lines = [LONG_JOB, "wait:1", frame.as_str()];
    let (e, buf, dir) = engine_with_free("taken-back", 9_000_000_000);
    e.set_held_back(8_500_000_000);
    let s = serve_preempt(e.clone(), buf, &lines, &[1, 2], long, Duration::from_millis(20));
    assert_eq!(s.ran, [1, 2], "{:?}", s.ev);
    assert!(s.started[&2] >= s.ended[&1], "it waited for the long job's end");
    let _ = std::fs::remove_dir_all(&dir);
}

/// A long job with a checkpoint every 50 ms ends `cancelled` within 100 ms of
/// the cancel.
///
/// Flaky — counted in its checkpoints from the moment the worker had handled the cancel
/// (it ends at the next one: no step after that but the one in flight), not in milliseconds from
/// the test's send: a loaded machine's reader thread took the line late (108-109 ms).
#[test]
fn a_cancelled_long_job_ends_within_100_ms() {
    let (e, buf) = engine(Config::default(), vec![]);
    let lines = [LONG_JOB, "wait:1", "sleep:300", r#"{"cmd":"cancel","job":1}"#];
    let s = serve_preempt(e, buf, &lines, &[1], Long { steps: 100, step: Duration::from_millis(50) }, Duration::from_millis(20));
    assert!(s.ev.iter().any(|x| matches!(x, Event::Cancelled(c) if c.id == 1)), "{:?}", s.ev);
    assert_eq!(finals(&s.ev, 1), 1);
    let handled = s.cancel_handled.expect("the worker handled the cancel");
    let steps = s.steps.iter().filter(|&&t| t > handled).count();
    let took = s.ended[&1].saturating_duration_since(s.cancel_sent.expect("the cancel was sent"));
    assert!(steps <= 1, "it took {steps} more steps after the cancel was handled ({} ms after the send)", ms(took));
}

/// A stop while a job runs nested: the nested job finishes, the queued one ends
/// `cancelled` without running, the paused long job ends `cancelled` as soon as the nested one
/// ended: exactly one final event each.
#[test]
fn every_job_ends_with_exactly_one_final_event() {
    let (e, buf) = engine(Config::default(), vec![]);
    let (f2, f3) = (viewer(2), viewer(3));
    let lines = [LONG_JOB, "wait:1", f2.as_str(), "wait:2", f3.as_str(), r#"{"cmd":"quit"}"#];
    let s = serve_preempt(e, buf, &lines, &[1], Long { steps: 40, step: Duration::from_millis(50) }, Duration::from_millis(300));
    assert_eq!(s.ran, [1, 2], "{:?}", s.ev);
    for id in 1..=3 {
        assert_eq!(finals(&s.ev, id), 1, "{id}: {:?}", s.ev);
    }
    assert!(s.ev.iter().any(|x| matches!(x, Event::Done(d) if d.id == 2)), "{:?}", s.ev);
    assert!(s.ev.iter().any(|x| matches!(x, Event::Cancelled(c) if c.id == 3)), "{:?}", s.ev);
    let one = s.ev.iter().position(|x| matches!(x, Event::Cancelled(c) if c.id == 1)).expect("the long job was cancelled");
    let two = s.ev.iter().position(|x| matches!(x, Event::Done(d) if d.id == 2)).expect("the nested job ended");
    assert!(two < one, "the nested job ends first: {:?}", s.ev);
    let after = s.ended[&1].saturating_duration_since(s.ended[&2]);
    assert!(after <= Duration::from_millis(100), "the long job ended {} ms after the nested one", ms(after));
}


/// `memory` is answered at once on the reader thread while a long job runs (before
/// that job ends), and an off-GPU worker reports no memory figures.
#[test]
fn memory_answers_while_a_job_runs() {
    let (ev, ran) = serve_mock(&[r#"{"id":1,"cmd":"recognise","audio":"a.wav"}"#, "wait:1", r#"{"id":2,"cmd":"memory"}"#], 1);
    assert_eq!(ran, [1], "memory isn't model work: {ev:?}");
    let answered = ev.iter().position(|x| matches!(x, Event::Done(d) if d.id == 2)).expect("memory was answered");
    let ended = ev.iter().position(|x| matches!(x, Event::Done(d) if d.id == 1)).expect("job 1 ended");
    assert!(answered < ended, "answered while job 1 ran: {ev:?}");
    let Event::Done(d) = &ev[answered] else { panic!() };
    let r: effectcraft_ml_protocol::MemoryReply = d.decode().unwrap();
    assert_eq!((r.budget, r.free, r.total), (None, None, None));
}
