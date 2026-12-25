//! The export's decode-ahead planner. When a frame worker takes output frame `k`,
//! the movie frames of the next [`AHEAD`] output frames (the plain footage layers the renders
//! will read, [`effectcraft_render::decode_plan`]) are sent to the footage source, one request
//! per movie in display order ([`FootageSource::decode_ahead`]), so they are decoded on the
//! source's side threads while the renders draw. When the stream ends (done, failed or
//! cancelled) every movie's queue is dropped.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, MutexGuard};

use effectcraft_project::render_queue::FrameSample;
use effectcraft_project::{Comp, Footage, ItemId};
use effectcraft_render::{FloatCurve, FootageSource};
use effectcraft_time::Tick;

use crate::Cx;

/// Output frames planned ahead of the one a worker takes (the frames a GPU render, one at a
/// time, needs next; the CPU's many workers take the frames after that themselves).
pub(crate) const AHEAD: u64 = 2;

/// `EFFECTCRAFT_DECODE_AHEAD=0` (or `off`) turns the planner off for the process (measurements).
pub const DECODE_AHEAD_ENV: &str = "EFFECTCRAFT_DECODE_AHEAD";

static OFF: AtomicBool = AtomicBool::new(false);

/// Turn the export's decode-ahead off or back on for the whole process (default on): tests and
/// before / after measurements compare the two (the files are identical).
#[doc(hidden)]
pub fn set_decode_ahead(on: bool) {
    OFF.store(!on, Ordering::Relaxed);
}

/// Whether the planner runs: [`set_decode_ahead`] and [`DECODE_AHEAD_ENV`].
fn enabled() -> bool {
    !OFF.load(Ordering::Relaxed) && !std::env::var(DECODE_AHEAD_ENV).is_ok_and(|v| matches!(v.trim(), "0" | "off"))
}

/// The movies a stream asked to decode ahead (dropped at its end).
#[derive(Default)]
pub(crate) struct Planned(Mutex<BTreeMap<(ItemId, String, u8), Footage>>);

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// One movie's frames of a plan.
type Requests = BTreeMap<(ItemId, String, u8), (Footage, Vec<Tick>)>;

impl Cx<'_> {
    /// The movie frames the renders of output frames `ks` read, per (item, file, level), in
    /// display order.
    pub(crate) fn ahead_requests(&self, comp: &Comp, ks: &[u64]) -> Requests {
        let r = self.renderer();
        let mut out = Requests::new();
        for &k in ks {
            let times = match self.job.settings.sample(comp, k) {
                FrameSample::Progressive(t) => vec![t],
                FrameSample::Fields { first, second, .. } if first == second => vec![first],
                FrameSample::Fields { first, second, .. } => vec![first, second],
            };
            for t in times {
                for (item, f, st, level) in effectcraft_render::decode_plan::movie_frames_ahead(&r, self.job.comp, t) {
                    let e = out.entry((item, f.path.clone(), level)).or_insert_with(|| (f.clone(), vec![]));
                    if e.1.last() != Some(&st) {
                        e.1.push(st);
                    }
                }
            }
        }
        out
    }

    /// A worker takes output frame `ks[0]`: ask the footage source to decode the frames of
    /// `ks[1..]` ahead.
    pub(crate) fn plan_ahead(&self, comp: &Comp, ks: &[u64], planned: &Planned) {
        let Some(next) = ks.get(1..).filter(|n| !n.is_empty() && enabled()) else { return };
        for ((item, path, level), (f, times)) in self.ahead_requests(comp, next) {
            self.watch.decode_ahead(item, &f, &times, level, None, FloatCurve::Srgb);
            lock(&planned.0).entry((item, path, level)).or_insert(f);
        }
    }

    /// The stream ended: drop every movie's queue.
    pub(crate) fn end_ahead(&self, planned: &Planned) {
        for ((item, _, level), f) in std::mem::take(&mut *lock(&planned.0)) {
            self.watch.decode_ahead(item, &f, &[], level, None, FloatCurve::Srgb);
        }
    }
}
