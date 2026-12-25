//! The preview queue's frames count against the in-flight frame budget
//! ([`effectcraft_engine::render::frame_budget`]).
//!
//! Every place that starts frames goes through here: `Queue::start_next` takes the most
//! important job that fits the room left ([`Admission::choose`]) and holds its [`Permit`] until
//! `Worker::release`; `Queue::startable`, which bounds the turns `Worker::resume_parked` hands
//! out, counts only the jobs that fit ([`Admission::startable`]). The floor: with no frame of
//! this queue rendering, the next one always starts, so a parked turn always has a running
//! frame whose drain hands the turns on, and nothing strands. An urgent (viewer) frame that
//! doesn't fit holds the background frames back: it starts when the next running frame is done,
//! never beside it.
//!
//! Every job is charged the CPU estimate ([`job_bytes`]), GPU frames too: a GPU frame that fails
//! renders again on the CPU in the same job.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError, Weak};

use effectcraft_engine::project::{ItemId, Project};
use effectcraft_engine::render::frame_budget::{FrameBudget, Permit, effect_overhead_bytes_at, frame_bytes, global, nested_bytes};
use effectcraft_engine::time::Tick;

use super::{FrameKey, Job};

/// Entries of [`Reach`] before it starts again (projects × comps × scales × frame ticks).
const REACH_ENTRIES: usize = 256;

/// [`nested_bytes`] / time-aware [`effect_overhead_bytes_at`] by project snapshot,
/// comp, scale and tick: [`Admission::job_bytes`] runs for every queued job under the queue lock.
/// The `Weak` keeps the snapshot's address from being reused while its entry lives.
#[derive(Default)]
struct Reach(Mutex<HashMap<(usize, ItemId, u64, Option<i64>), (Weak<Project>, u64)>>);

impl Reach {
    fn of(&self, project: &Arc<Project>, comp: ItemId, scale: f64, time: Option<Tick>) -> u64 {
        let key = (Arc::as_ptr(project) as usize, comp, scale.to_bits(), time.map(|t| t.0));
        let mut m = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some((_, bytes)) = m.get(&key) {
            return *bytes;
        }
        if m.len() >= REACH_ENTRIES {
            m.clear();
        }
        let bytes = nested_bytes(project, comp, scale).max(effect_overhead_bytes_at(project, comp, scale, time));
        m.insert(key, (Arc::downgrade(project), bytes));
        bytes
    }
}

/// The queue's ledger and the permits of its running frames.
pub(crate) struct Admission {
    pub(crate) ledger: &'static FrameBudget,
    permits: HashMap<FrameKey, Permit>,
    reach: Reach,
    /// Calls of [`Admission::startable`] (each `Worker::resume_parked`; tests: turns don't spin).
    #[cfg(test)]
    pub(crate) asked: std::sync::atomic::AtomicUsize,
}

impl Default for Admission {
    fn default() -> Admission {
        Admission {
            ledger: global(),
            permits: HashMap::new(),
            reach: Reach::default(),
            #[cfg(test)]
            asked: Default::default(),
        }
    }
}

impl Admission {
    /// The estimated memory of `job`'s frame: its comp at its scale (stand-ins and proxies are
    /// smaller), or a bigger precomp's ([`nested_bytes`]); 0 when the comp is gone
    /// (it renders nothing).
    pub(crate) fn job_bytes(&self, job: &Job) -> u64 {
        let Some(c) = job.src.project.comp(job.comp) else { return 0 };
        frame_bytes(c.width, c.height, job.opts.scale).max(self.reach.of(&job.src.project, job.comp, job.opts.scale, Some(job.t)))
    }

    /// The job to start among `jobs` with `running` frames of this queue rendering: `best` (the
    /// queue's pick) when it fits, else (a background frame not at the immediate frontier) the most
    /// important that fits by `pick_fitting`; `None` when the best is urgent, on the immediate
    /// frontier (`rank <= rank_ahead(2)` with another job running), or nothing fits.
    pub(crate) fn choose(&self, jobs: &[Job], best: usize, running: usize, pick_fitting: impl Fn(&dyn Fn(&Job) -> bool) -> Option<usize>) -> Option<usize> {
        let room = self.ledger.room();
        let fits = |j: &Job| running == 0 || self.job_bytes(j) <= room;
        let b = jobs.get(best)?;
        if fits(b) {
            return Some(best);
        }
        if b.urgent || (running > 0 && b.ticket.rank() <= effectcraft_engine::render::ai::rank_ahead(2)) {
            return None;
        }
        pick_fitting(&fits)
    }

    /// Admit `job` (chosen by [`Admission::choose`]) with `running` frames of this queue
    /// rendering; `None` when another consumer took the room meanwhile.
    pub(crate) fn admit(&mut self, job: &Job, running: usize) -> Option<()> {
        let permit = self.ledger.try_admit(self.job_bytes(job), running)?;
        self.permits.insert(job.key, permit);
        Some(())
    }

    /// The job of `key` stopped rendering: its bytes go back.
    pub(crate) fn release(&mut self, key: &FrameKey) {
        self.permits.remove(key);
    }

    /// How many of `jobs` may start now within the budget, at most `max`: as many as
    /// [`Admission::choose`] would start one after the other, each taking its room. The first
    /// is exact (a turn handed out for it starts it), so `Worker::resume_parked` never hands out
    /// a turn that parks again at once (the turns would spin).
    pub(crate) fn startable(&self, jobs: &[Job], running: usize, max: usize, pick: impl Fn(&dyn Fn(&Job) -> bool) -> Option<usize>) -> usize {
        #[cfg(test)]
        self.asked.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let mut room = self.ledger.room();
        // When the biggest job fits `max` times over, every start fits and the
        // simulation would answer `max`: answered at once. It held the queue's lock for
        // `max × jobs` picks (each scanning `taken`) at every `resume_parked`, with hundreds of
        // jobs queued (Cache Frames When Idle) and as many parked turns, where the budget
        // never bites (1080p, 4K).
        let biggest = jobs.iter().map(|j| self.job_bytes(j)).max().unwrap_or(0);
        if biggest.saturating_mul(max as u64) <= room {
            return max;
        }
        let mut taken: Vec<FrameKey> = Vec::new();
        let mut n = 0;
        while n < max {
            let free = |j: &Job| !taken.contains(&j.key);
            let Some(best) = pick(&free) else { break };
            let i = {
                let r = running + n;
                let fits = |j: &Job| free(j) && (r == 0 || self.job_bytes(j) <= room);
                match jobs.get(best) {
                    Some(b) if fits(b) => Some(best),
                    Some(b) if !b.urgent && !(r > 0 && b.ticket.rank() <= effectcraft_engine::render::ai::rank_ahead(2)) => pick(&fits),
                    _ => None,
                }
            };
            let Some(j) = i.and_then(|i| jobs.get(i)) else { break };
            room = room.saturating_sub(self.job_bytes(j));
            taken.push(j.key);
            n += 1;
        }
        n
    }
}
