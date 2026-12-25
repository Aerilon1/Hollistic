//! What Preview Resolution ▸ Adaptive reads from the frame cache
//! The measured render time of a frame at
//! each scale, how many frames rendered, the finest cached scale of a frame, and dropping the
//! look-ahead's queued frames at a scale the playback no longer renders at. The chooser itself is
//! [`crate::playback_adaptive`].

use std::collections::HashMap;

use super::{Cache, FrameKey, Frames};

/// The (comp, scale ‰) render times kept at most: a few comps at a few scales.
const MAX_SERIES: usize = 64;

/// Weight of a new frame in a running average: a few frames follow a change of content or load.
const WEIGHT: f64 = 0.3;

/// The running render time of frames at one scale of one comp.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cost {
    /// Mean ms per frame (running average).
    pub ms: f64,
    /// Frames measured.
    pub samples: u32,
    /// When the last one finished ([`Times::clock`] seconds).
    pub at: f64,
}

/// Render times by (comp, scale ‰), and the frames rendered: a field of the frame cache, written
/// by the frame workers ([`Frames::note_render`]). Frames read from the disk cache aren't renders
/// and don't count.
#[derive(Debug)]
pub(super) struct Times {
    by: HashMap<(u64, u32), Cost>,
    rendered: u64,
    started: web_time::Instant,
    /// GPU frames submitted and not finished yet: (frame, its render's start, the
    /// GPU's finish). Their time counts once the GPU finished them ([`Times::settle`]).
    pending: Vec<(FrameKey, web_time::Instant, effectcraft_gpu::FrameDone)>,
}

/// GPU frames waiting for their finish at most (the oldest goes first).
const MAX_PENDING: usize = 64;

/// A GPU frame not finished after this long (a lost device) never counts.
const PENDING_MAX: std::time::Duration = std::time::Duration::from_secs(10);

impl Default for Times {
    fn default() -> Self {
        Times { by: HashMap::new(), rendered: 0, started: web_time::Instant::now(), pending: vec![] }
    }
}

impl Times {
    fn clock(&self) -> f64 {
        self.started.elapsed().as_secs_f64()
    }

    /// A frame started at `t0` rendered: on the CPU (or a GPU frame already done,
    /// `done` set) it counts now, up to its GPU finish; a GPU frame still running counts when it
    /// finishes. A GPU display frame is published once its commands are
    /// submitted, so timing it there measured its recording and a GPU-bound comp never stepped
    /// down.
    pub(super) fn note_from(&mut self, k: &FrameKey, t0: web_time::Instant, done: Option<effectcraft_gpu::FrameDone>) {
        match done {
            Some(d) if d.at().is_none() => {
                if self.pending.len() >= MAX_PENDING {
                    self.pending.remove(0);
                }
                self.pending.push((*k, t0, d));
            }
            Some(d) => self.note_finished(k, t0, d.at().unwrap_or_else(web_time::Instant::now)),
            None => self.note_finished(k, t0, web_time::Instant::now()),
        }
    }

    fn note_finished(&mut self, k: &FrameKey, t0: web_time::Instant, at: web_time::Instant) {
        let ms = at.saturating_duration_since(t0).as_secs_f64() * 1000.0;
        self.note(k, ms, at.saturating_duration_since(self.started).as_secs_f64());
    }

    /// Count the GPU frames that finished since; drop those past [`PENDING_MAX`].
    pub(super) fn settle(&mut self) {
        if self.pending.is_empty() {
            return;
        }
        for (k, t0, d) in std::mem::take(&mut self.pending) {
            match d.at() {
                Some(at) => self.note_finished(&k, t0, at),
                None if t0.elapsed() < PENDING_MAX => self.pending.push((k, t0, d)),
                None => {}
            }
        }
    }

    /// Frame `k` rendered in `ms`, `at` seconds on this clock.
    pub(super) fn note(&mut self, k: &FrameKey, ms: f64, at: f64) {
        if !ms.is_finite() || ms < 0.0 {
            return;
        }
        self.rendered += 1;
        if self.by.len() >= MAX_SERIES && !self.by.contains_key(&(k.comp, k.scale)) {
            // The oldest series goes.
            if let Some(old) = self.by.iter().min_by(|a, b| a.1.at.total_cmp(&b.1.at)).map(|(k, _)| *k) {
                self.by.remove(&old);
            }
        }
        let c = self.by.entry((k.comp, k.scale)).or_insert(Cost { ms, samples: 0, at });
        c.ms = if c.samples == 0 { ms } else { c.ms * (1.0 - WEIGHT) + ms * WEIGHT };
        c.samples = c.samples.saturating_add(1);
        c.at = at;
    }
}

impl Cache {
    /// The finest scale (‰) of frame `k`'s spot cached above `k.scale` and at most
    /// `up_to`.
    fn finer_cached(&self, k: &FrameKey, up_to: u32) -> Option<u32> {
        self.scales.others(k).filter(|s| *s > k.scale && *s <= up_to).filter(|s| self.map.contains_key(&FrameKey { scale: *s, ..*k })).max()
    }
}

impl Frames {
    /// A frame of `k` rendered (not read from the disk cache) in `ms` ([`Times`]).
    #[cfg(test)]
    pub(super) fn note_render_into(cache: &std::sync::Mutex<Cache>, k: &FrameKey, ms: f64) {
        if let Ok(mut c) = cache.lock() {
            let at = c.times.clock();
            c.times.note(k, ms, at);
        }
    }

    /// Frame `k`, started at `t0`, rendered (not read from the disk cache) into
    /// `img`: timed up to the GPU's finish for a GPU frame ([`Times::note_from`]).
    pub(super) fn note_render_of(cache: &std::sync::Mutex<Cache>, k: &FrameKey, img: &super::FrameImage, t0: web_time::Instant) {
        let done = match img {
            super::FrameImage::Gpu(f) => f.done(),
            super::FrameImage::Cpu(_) | super::FrameImage::CpuF16(_) => None,
        };
        if let Ok(mut c) = cache.lock() {
            c.times.settle();
            c.times.note_from(k, t0, done);
        }
    }

    /// The measured render time of comp `comp`'s frames at `scale` ‰ (`None`: none rendered yet).
    pub fn render_cost(&self, comp: u64, scale: u32) -> Option<Cost> {
        let mut c = self.cache.lock().ok()?;
        c.times.settle();
        c.times.by.get(&(comp, scale)).copied()
    }

    /// Frames rendered so far (any comp and scale; disk-cache reads left out) and the clock the
    /// costs' `at` is on (seconds).
    pub fn rendered(&self) -> (u64, f64) {
        self.cache
            .lock()
            .map(|mut c| {
                c.times.settle();
                (c.times.rendered, c.times.clock())
            })
            .unwrap_or((0, 0.0))
    }

    /// The finest scale (‰) above `k.scale` and at most `up_to` that frame `k` is cached at.
    pub fn cached_finer(&self, k: &FrameKey, up_to: u32) -> Option<u32> {
        self.cache.lock().ok()?.finer_cached(k, up_to)
    }

    /// Frame `k` is cached, or cached at a finer scale up to `up_to` ‰ (a cached finer frame is
    /// shown instead of rendering this one).
    pub fn covered(&self, k: &FrameKey, up_to: u32) -> bool {
        self.cache.lock().is_ok_and(|c| c.map.contains_key(k) || c.finer_cached(k, up_to).is_some())
    }

    /// Drop the queued (not yet rendering) background frames of `series`' comp content, view and
    /// options at any other scale: the playback renders at `series`' scale from now on. Running
    /// frames finish into the cache (a CPU frame can't stop part way) and still stand in.
    pub fn drop_queued_other_scales(&self, series: &FrameKey) {
        let Ok(mut q) = self.queue.lock() else { return };
        let Ok(mut inf) = self.inflight.lock() else { return };
        let before = q.jobs.len();
        q.jobs.retain(|j| {
            let other = !j.urgent && j.key.scale != series.scale && FrameKey { scale: series.scale, ..j.key }.same_series(series);
            if other {
                inf.remove(&j.key);
            }
            !other
        });
        if q.jobs.len() < before {
            q.parked = q.parked.min(q.jobs.len());
        }
    }
}

#[cfg(test)]
impl Frames {
    /// Cache `img` as frame `k` (tests).
    pub(crate) fn insert_for_test(&self, k: FrameKey, img: super::FrameImage) {
        if let Ok(mut c) = self.cache.lock() {
            c.insert(k, img);
        }
    }

    /// The provisional frame `k`'s wait is over (tests).
    pub(crate) fn age_provisional_for_test(&self, k: &FrameKey) {
        if let Ok(mut c) = self.cache.lock() {
            c.provisional.age(k);
        }
    }

    /// A render of `k` that took `ms` (tests).
    pub(crate) fn note_render_for_test(&self, k: &FrameKey, ms: f64) {
        Frames::note_render_into(&self.cache, k, ms);
    }

    /// A GPU frame of `k` started at `t0` whose GPU work finishes at `done` (tests).
    pub(crate) fn note_gpu_render_for_test(&self, k: &FrameKey, t0: web_time::Instant, done: effectcraft_gpu::FrameDone) {
        if let Ok(mut c) = self.cache.lock() {
            c.times.note_from(k, t0, Some(done));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(comp: u64, scale: u32, frame: i64) -> FrameKey {
        FrameKey { revision: 1, content: 7, comp, frame, scale, view: 0, opts: 3 }
    }

    #[test]
    fn render_times_average_per_comp_and_scale() {
        let mut t = Times::default();
        t.note(&key(1, 1000, 0), 100.0, 1.0);
        t.note(&key(1, 1000, 1), 200.0, 2.0);
        t.note(&key(1, 500, 1), 40.0, 2.5);
        t.note(&key(2, 1000, 1), 7.0, 3.0);
        let full = t.by[&(1, 1000)];
        assert!((full.ms - 130.0).abs() < 1e-9, "{full:?}");
        assert_eq!((full.samples, full.at), (2, 2.0));
        assert_eq!(t.by[&(1, 500)].ms, 40.0);
        assert_eq!(t.by[&(2, 1000)].ms, 7.0);
        assert_eq!(t.rendered, 4);
        t.note(&key(1, 1000, 2), f64::NAN, 4.0);
        assert_eq!(t.rendered, 4, "a bad time isn't a render");
    }

    #[test]
    fn render_times_keep_a_bounded_number_of_series() {
        let mut t = Times::default();
        for c in 0..(MAX_SERIES as u64 + 10) {
            t.note(&key(c, 1000, 0), 1.0, c as f64);
        }
        assert_eq!(t.by.len(), MAX_SERIES);
        assert!(!t.by.contains_key(&(0, 1000)), "the oldest went first");
        assert!(t.by.contains_key(&(MAX_SERIES as u64 + 9, 1000)));
    }

    /// A GPU frame's time runs to the GPU's finish, not to its submission (1920
    /// follow-up 9): one finishing 100 ms after it started counts 100 ms, once it finished.
    #[test]
    fn a_gpu_frame_counts_until_the_gpu_finished_it() {
        use std::time::Duration;
        let f = Frames::default();
        let t0 = web_time::Instant::now();
        let done = effectcraft_gpu::FrameDone::default();
        f.note_gpu_render_for_test(&key(1, 1000, 0), t0, done.clone());
        assert_eq!(f.render_cost(1, 1000), None, "submitted, not finished: not counted yet");
        assert_eq!(f.rendered().0, 0);
        done.set(t0 + Duration::from_millis(100));
        let c = f.render_cost(1, 1000).expect("counted once the GPU finished");
        assert!((c.ms - 100.0).abs() < 1e-6, "{c:?}");
        assert_eq!((c.samples, f.rendered().0), (1, 1));
        // Finished before it was noted (a measured frame waited for it): counted at once.
        let done = effectcraft_gpu::FrameDone::default();
        done.set(t0 + Duration::from_millis(40));
        f.note_gpu_render_for_test(&key(1, 500, 0), t0, done);
        assert!(f.render_cost(1, 500).is_some_and(|c| (c.ms - 40.0).abs() < 1e-6));
        // One that never finishes (a lost device) is dropped after a while, never counted.
        let mut t = Times::default();
        t.note_from(&key(2, 1000, 0), web_time::Instant::now() - PENDING_MAX - Duration::from_secs(1), Some(effectcraft_gpu::FrameDone::default()));
        t.settle();
        assert!(t.pending.is_empty() && t.rendered == 0);
        // At most `MAX_PENDING` wait.
        for i in 0..(MAX_PENDING as i64 + 5) {
            t.note_from(&key(2, 1000, i), web_time::Instant::now(), Some(effectcraft_gpu::FrameDone::default()));
        }
        assert_eq!(t.pending.len(), MAX_PENDING);
    }

    /// A frame whose footage reads were called off finishes fast and says nothing
    /// about the comp: it isn't timed; the same frame with its reads kept is.
    #[test]
    fn a_called_off_frame_is_not_timed() {
        use effectcraft_engine::Session;
        use effectcraft_engine::project::{Footage, FootageKind};
        use effectcraft_engine::render::{FootageSource, Image, RenderOpts};
        use effectcraft_engine::time::Tick;
        use serde_json::json;
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, Ordering};
        struct Source(AtomicBool);
        impl FootageSource for Source {
            fn frame(&self, _: effectcraft_engine::project::ItemId, _: &Footage, _: Tick) -> Option<Arc<Image>> {
                Some(Arc::new(Image::new(8, 8)))
            }
            fn called_off(&self) -> bool {
                self.0.load(Ordering::SeqCst)
            }
        }
        for called_off in [true, false] {
            let mut s = Session::default();
            let cid = s.execute("comp.new", json!({"name": "A", "width": 8, "height": 8, "duration": 1})).unwrap()["comp"].as_u64().unwrap();
            let cid = effectcraft_engine::project::ItemId(cid);
            let clip = Footage { kind: FootageKind::Still, width: 8, height: 8, has_video: true, ..Default::default() };
            let item = Arc::make_mut(&mut s.project).add_item("clip.png", Default::default(), None, effectcraft_engine::project::ItemKind::Footage(clip));
            s.execute("layer.addItem", json!({"item": item.0})).unwrap();
            let src = super::super::RenderSource {
                project: s.project.clone(),
                footage: Arc::new(Source(AtomicBool::new(called_off))),
                expr: None,
                layer_cache: Arc::default(),
                gpu: None,
                gpu_display: false,
                disk: None,
            };
            let f = Frames::default();
            let k = FrameKey { revision: s.revision, content: f.content_of(&s.project, s.revision, cid), comp: cid.0, frame: 0, scale: 1000, view: 0, opts: 0 };
            f.request(&src, k, cid, Tick::ZERO, RenderOpts::default());
            for _ in 0..2000 {
                if f.inflight() == 0 {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            assert_eq!(f.inflight(), 0);
            assert_eq!(f.render_cost(cid.0, 1000).is_some(), !called_off, "called off: {called_off}");
            assert_eq!(f.rendered().0, u64::from(!called_off));
        }
    }
}
