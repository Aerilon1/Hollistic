//! The frames the disk cache's trimmer takes last (`DiskCache::set_protected`):
//! the active comp's frames from the playhead through the play / loop range, or through the work
//! area the idle pre-render fills, and those around the playhead; at the viewer's scale first,
//! then the comp's other disk series (proxies, stand-ins at other scales). Plain LRU took a
//! pre-rendered stretch ahead of the playhead first when it was written long ago, as the RAM
//! cache did in older versions ([`super::PreviewPlayhead`]).
//!
//! Taken again when the series, its content, the range or the disk series change, or the
//! playhead moved [`MOVE`] frames from where it was taken: not on every frame.

use std::sync::{Arc, PoisonError};

use effectcraft_engine::project::Project;
use effectcraft_engine::render::RenderOpts;
use effectcraft_engine::render::disk_cache::{self, DiskCache};

use super::{FrameKey, Frames, opts_hash};

/// Frames on each side of the playhead kept outside the range too.
pub const AROUND: i64 = 120;
/// The set is taken again once the playhead is this far from where it was taken.
const MOVE: i64 = AROUND / 2;

/// What the last set was taken for (and the playhead then).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct Taken {
    cache: usize,
    content: u128,
    scale: u32,
    view: u64,
    others: usize,
    range: (i64, i64),
    step: i64,
}

/// The frames in the order they matter: from the playhead to the end of `range` (every `step`),
/// then from its start (a loop comes round; the work area's rest), then the ones around the
/// playhead outside it.
pub fn protected_order(cur: i64, range: (i64, i64), step: i64) -> impl Iterator<Item = i64> {
    let (a, b) = (range.0.min(range.1), range.0.max(range.1));
    let step = usize::try_from(step.max(1)).unwrap_or(1);
    let at = cur.clamp(a, b);
    let ahead = (at..=b).step_by(step);
    let wrap = (a..at).step_by(step);
    let around = (cur.saturating_sub(AROUND)..=cur.saturating_add(AROUND)).filter(move |f| *f < a || *f > b);
    ahead.chain(wrap).chain(around)
}

impl Frames {
    /// Hand `disk` the keys of the frames playback and the idle pre-render need next (see the
    /// module doc): `series` as the viewer shows it with `opts`, the playhead `cur`, the preview's
    /// range (the work area when paused) and its skip `step`. A comp whose content key isn't
    /// known yet is keyed on the frame pool first (the next call hands them over).
    #[allow(clippy::too_many_arguments)]
    pub fn protect_disk(
        &self,
        disk: Option<&Arc<DiskCache>>,
        project: &Arc<Project>,
        series: &FrameKey,
        opts: &RenderOpts,
        cur: i64,
        range: (i64, i64),
        step: i64,
    ) {
        let Some(dc) = disk else { return };
        let known = self.content_keys.lock().unwrap_or_else(PoisonError::into_inner).get(&(series.revision, series.comp)).copied();
        let Some(content) = known else {
            self.request_content_key(project.clone(), series.revision, series.comp);
            return;
        };
        let view = series.view ^ opts_hash(opts);
        let others: Vec<(u32, u64)> = self
            .disk_series
            .lock()
            .map(|m| m.get(&series.comp).map(|v| v.iter().copied().filter(|s| *s != (series.scale, view)).collect()).unwrap_or_default())
            .unwrap_or_default();
        let now = Taken { cache: Arc::as_ptr(dc) as usize, content, scale: series.scale, view, others: others.len(), range, step };
        {
            let mut last = self.disk_protect.lock().unwrap_or_else(PoisonError::into_inner);
            if last.0 == Some(now) && last.1.abs_diff(cur) < MOVE.unsigned_abs() {
                return;
            }
            *last = (Some(now), cur);
        }
        let scale = series.scale;
        let mine = protected_order(cur, range, step).map(move |f| disk_cache::frame_key(content, f, scale, view));
        let rest = others.into_iter().flat_map(move |(s, v)| protected_order(cur, range, step).map(move |f| disk_cache::frame_key(content, f, s, v)));
        dc.set_protected(mine.chain(rest));
    }
}
