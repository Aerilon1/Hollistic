//! An export's view of its footage source that counts the reads that failed.
//!
//! The media pool is shared with the viewer, so a failed decode is counted here, per export:
//! [`DecodeWatch`] forwards every [`FootageSource`] call to the job's source and remembers which
//! footage frames came back `None` (and which audio reads), so the Render Queue item can say
//! "12 frames of … failed to decode" instead of a plain Done (handoff ruling 6: a warning and a
//! note, never a stop). Missing footage keeps its own, visible state and is not counted; a read
//! that was called off isn't a failure.
//!
//! **A merge that adds a `FootageSource` method must forward it here** (no method is left to the
//! trait's default, so a pool override is never bypassed; `watch_forwards_every_method` lists
//! them).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use effectcraft_project::{Footage, ItemId};
use effectcraft_raster::Image;
use effectcraft_render::{DecodeCounters, FloatCurve, FootageSource};
use effectcraft_time::Tick;

/// Failed reads of one footage file.
struct Failed<K> {
    /// The footage as the first failed read saw it (for [`FootageSource::problem`]).
    footage: Footage,
    keys: BTreeSet<K>,
}

/// A [`FootageSource`] that forwards to `inner` and counts its failed reads.
pub(crate) struct DecodeWatch<'a> {
    inner: &'a dyn FootageSource,
    /// Footage path → the source times (ticks) whose frame failed.
    video: Mutex<BTreeMap<String, Failed<i64>>>,
    /// Footage path → the audio reads that failed (track, start tick, sample frames, rate).
    audio: Mutex<BTreeMap<String, Failed<(u32, i64, usize, u32)>>>,
    /// Microseconds the callers spent inside the frame reads (summed over
    /// threads): the time the renders waited for decoded frames, cache hits included.
    wait_us: AtomicU64,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

fn record<K: Ord>(map: &Mutex<BTreeMap<String, Failed<K>>>, footage: &Footage, key: K) {
    let mut m = lock(map);
    match m.get_mut(&footage.path) {
        Some(f) => {
            f.keys.insert(key);
        }
        None => {
            m.insert(footage.path.clone(), Failed { footage: footage.clone(), keys: BTreeSet::from([key]) });
        }
    }
}

/// `3 s`, `1.5 s`.
fn seconds(s: f64) -> String {
    let r = (s * 10.0).round() / 10.0;
    if r.fract() == 0.0 { format!("{r:.0} s") } else { format!("{r:.1} s") }
}

impl<'a> DecodeWatch<'a> {
    pub(crate) fn new(inner: &'a dyn FootageSource) -> DecodeWatch<'a> {
        DecodeWatch { inner, video: Mutex::new(BTreeMap::new()), audio: Mutex::new(BTreeMap::new()), wait_us: AtomicU64::new(0) }
    }

    /// Seconds the callers spent inside the frame reads so far (summed).
    pub(crate) fn wait_seconds(&self) -> f64 {
        self.wait_us.load(Ordering::Relaxed) as f64 / 1e6
    }

    /// `read` timed into [`DecodeWatch::wait_seconds`], then counted.
    fn timed_read(&self, footage: &Footage, t: Tick, read: impl FnOnce() -> Option<Arc<Image>>) -> Option<Arc<Image>> {
        let t0 = web_time::Instant::now();
        let img = read();
        let us = u64::try_from(t0.elapsed().as_micros()).unwrap_or(u64::MAX);
        self.wait_us.fetch_add(us, Ordering::Relaxed);
        self.frame_read(footage, t, img)
    }

    fn frame_read(&self, footage: &Footage, t: Tick, img: Option<Arc<Image>>) -> Option<Arc<Image>> {
        if img.is_none() && !footage.missing && footage.has_video && !self.inner.called_off() {
            record(&self.video, footage, t.0);
        }
        img
    }

    fn audio_read(&self, footage: &Footage, key: (u32, i64, usize, u32), buf: Option<Vec<f32>>) -> Option<Vec<f32>> {
        if buf.is_none() && footage.has_audio && !footage.missing && key.2 > 0 && key.3 > 0 {
            record(&self.audio, footage, key);
        }
        buf
    }

    /// One note per file whose reads failed, sorted by path (pictures first, then sound):
    /// `"12 frames of D:\clips\a.mp4 failed to decode and rendered without it"`, with the
    /// source's [`FootageSource::problem`] appended when it knows why.
    pub(crate) fn notes(&self) -> Vec<String> {
        let mut out = vec![];
        for (path, f) in lock(&self.video).iter() {
            let n = f.keys.len();
            let mut s = format!("{n} frame{} of {path} failed to decode and rendered without it", if n == 1 { "" } else { "s" });
            if let Some(why) = self.inner.problem(&f.footage) {
                s.push_str(&format!(": {why}"));
            }
            out.push(s);
        }
        for (path, f) in lock(&self.audio).iter() {
            let secs: f64 = f.keys.iter().map(|(_, _, n, rate)| *n as f64 / f64::from(*rate)).sum();
            out.push(format!("{} of audio of {path} failed to decode and is silent", seconds(secs)));
        }
        out
    }
}

impl FootageSource for DecodeWatch<'_> {
    fn frame(&self, item: ItemId, footage: &Footage, t: Tick) -> Option<Arc<Image>> {
        self.timed_read(footage, t, || self.inner.frame(item, footage, t))
    }
    // upstream's 8-bit levels and read files go through too (a forgotten
    // `recording` marks every render through this source incomplete: never kept on disk).
    fn frame8(&self, item: ItemId, footage: &Footage, t: Tick, float: FloatCurve) -> Option<Arc<effectcraft_render::disk_cache::Frame8>> {
        // (timed; `None` is no failed read: the renderer then takes the float frame)
        let t0 = web_time::Instant::now();
        let fr = self.inner.frame8(item, footage, t, float);
        self.wait_us.fetch_add(u64::try_from(t0.elapsed().as_micros()).unwrap_or(u64::MAX), Ordering::Relaxed);
        fr
    }
    fn recording(&self, reads: &effectcraft_render::reads::ReadLog, f: &mut dyn FnMut()) {
        self.inner.recording(reads, f)
    }
    fn frame_reduced(&self, item: ItemId, footage: &Footage, t: Tick, level: u8) -> Option<Arc<Image>> {
        self.timed_read(footage, t, || self.inner.frame_reduced(item, footage, t, level))
    }
    fn frame_at_size(&self, item: ItemId, footage: &Footage, t: Tick, width: u32, height: u32) -> Option<Arc<Image>> {
        self.timed_read(footage, t, || self.inner.frame_at_size(item, footage, t, width, height))
    }
    fn frame_with(&self, item: ItemId, footage: &Footage, t: Tick, size: Option<(u32, u32)>, float: FloatCurve) -> Option<Arc<Image>> {
        self.timed_read(footage, t, || self.inner.frame_with(item, footage, t, size, float))
    }
    fn audio(&self, item: ItemId, footage: &Footage, t: Tick, frames: usize, rate: u32) -> Option<Vec<f32>> {
        self.audio_read(footage, (0, t.0, frames, rate), self.inner.audio(item, footage, t, frames, rate))
    }
    fn audio_track(&self, item: ItemId, footage: &Footage, track: u32, t: Tick, frames: usize, rate: u32) -> Option<Vec<f32>> {
        self.audio_read(footage, (track, t.0, frames, rate), self.inner.audio_track(item, footage, track, t, frames, rate))
    }
    fn model(&self, item: ItemId, footage: &Footage) -> Option<Arc<effectcraft_model::Model>> {
        self.inner.model(item, footage)
    }
    fn set_cache_budget(&self, bytes: usize) {
        self.inner.set_cache_budget(bytes)
    }
    fn purge(&self) {
        self.inner.purge()
    }
    fn forget(&self, path: &str) {
        self.inner.forget(path)
    }
    fn set_conform_folder(&self, folder: Option<std::path::PathBuf>) {
        self.inner.set_conform_folder(folder)
    }
    fn conformed_path(&self, path: &str, rate: u32) -> Option<std::path::PathBuf> {
        self.inner.conformed_path(path, rate)
    }
    fn set_hardware_decode(&self, on: effectcraft_render::HardwareDecode) {
        self.inner.set_hardware_decode(on)
    }
    fn cache_budget(&self) -> Option<usize> {
        self.inner.cache_budget()
    }
    fn vector_frame(&self, item: ItemId, footage: &Footage, scale: f64) -> Option<Arc<Image>> {
        self.inner.vector_frame(item, footage, scale)
    }
    fn cancellable(&self, cancel: &Arc<AtomicBool>, f: &mut dyn FnMut()) {
        self.inner.cancellable(cancel, f)
    }
    fn called_off(&self) -> bool {
        self.inner.called_off()
    }
    fn problem(&self, footage: &Footage) -> Option<String> {
        self.inner.problem(footage)
    }
    fn decode_counters(&self) -> Option<DecodeCounters> {
        self.inner.decode_counters()
    }
    // Not an export's frames: forwarded, not counted.
    fn thumbnail_at(&self, item: ItemId, footage: &Footage, t: Tick, max_side: u32) -> Option<Arc<Image>> {
        self.inner.thumbnail_at(item, footage, t, max_side)
    }
    // Speech at the file's own rate goes through too.
    fn audio_native(&self, item: ItemId, footage: &Footage, track: u32, t: Tick, seconds: f64) -> Option<(u32, Vec<f32>)> {
        self.inner.audio_native(item, footage, track, t, seconds)
    }
    fn warm(&self, item: ItemId, footage: &Footage, t: Tick, level: u8, float: FloatCurve) -> bool {
        self.inner.warm(item, footage, t, level, float)
    }
    fn decode_ahead(&self, item: ItemId, footage: &Footage, times: &[Tick], level: u8, size: Option<(u32, u32)>, float: FloatCurve) {
        self.inner.decode_ahead(item, footage, times, level, size, float)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;
    use effectcraft_project::FootageKind;

    /// Records the name of every method called on it; frames and audio fail on request.
    #[derive(Default)]
    struct Recorder {
        calls: Mutex<Vec<&'static str>>,
        fail: bool,
    }

    impl Recorder {
        fn hit(&self, name: &'static str) {
            lock(&self.calls).push(name);
        }
        fn img(&self) -> Option<Arc<Image>> {
            (!self.fail).then(|| Arc::new(Image::new(2, 2)))
        }
        fn pcm(&self, frames: usize) -> Option<Vec<f32>> {
            (!self.fail).then(|| vec![0.0; frames * 2])
        }
    }

    impl FootageSource for Recorder {
        fn frame(&self, _: ItemId, _: &Footage, _: Tick) -> Option<Arc<Image>> {
            self.hit("frame");
            self.img()
        }
        fn frame_reduced(&self, _: ItemId, _: &Footage, _: Tick, _: u8) -> Option<Arc<Image>> {
            self.hit("frame_reduced");
            self.img()
        }
        fn frame_at_size(&self, _: ItemId, _: &Footage, _: Tick, _: u32, _: u32) -> Option<Arc<Image>> {
            self.hit("frame_at_size");
            self.img()
        }
        fn frame_with(&self, _: ItemId, _: &Footage, _: Tick, _: Option<(u32, u32)>, _: FloatCurve) -> Option<Arc<Image>> {
            self.hit("frame_with");
            self.img()
        }
        fn audio(&self, _: ItemId, _: &Footage, _: Tick, frames: usize, _: u32) -> Option<Vec<f32>> {
            self.hit("audio");
            self.pcm(frames)
        }
        fn audio_track(&self, _: ItemId, _: &Footage, _: u32, _: Tick, frames: usize, _: u32) -> Option<Vec<f32>> {
            self.hit("audio_track");
            self.pcm(frames)
        }
        fn model(&self, _: ItemId, _: &Footage) -> Option<Arc<effectcraft_model::Model>> {
            self.hit("model");
            None
        }
        fn set_cache_budget(&self, _: usize) {
            self.hit("set_cache_budget")
        }
        fn purge(&self) {
            self.hit("purge")
        }
        fn forget(&self, _: &str) {
            self.hit("forget")
        }
        fn set_conform_folder(&self, _: Option<std::path::PathBuf>) {
            self.hit("set_conform_folder")
        }
        fn conformed_path(&self, _: &str, _: u32) -> Option<std::path::PathBuf> {
            self.hit("conformed_path");
            None
        }
        fn set_hardware_decode(&self, _: effectcraft_render::HardwareDecode) {
            self.hit("set_hardware_decode")
        }
        fn cache_budget(&self) -> Option<usize> {
            self.hit("cache_budget");
            None
        }
        fn vector_frame(&self, _: ItemId, _: &Footage, _: f64) -> Option<Arc<Image>> {
            self.hit("vector_frame");
            None
        }
        fn cancellable(&self, _: &Arc<AtomicBool>, f: &mut dyn FnMut()) {
            self.hit("cancellable");
            f()
        }
        fn called_off(&self) -> bool {
            self.hit("called_off");
            false
        }
        fn problem(&self, _: &Footage) -> Option<String> {
            self.hit("problem");
            None
        }
        fn decode_counters(&self) -> Option<DecodeCounters> {
            self.hit("decode_counters");
            None
        }
        fn thumbnail_at(&self, _: ItemId, _: &Footage, _: Tick, _: u32) -> Option<Arc<Image>> {
            self.hit("thumbnail_at");
            self.img()
        }
        fn warm(&self, _: ItemId, _: &Footage, _: Tick, _: u8, _: FloatCurve) -> bool {
            self.hit("warm");
            true
        }
        fn decode_ahead(&self, _: ItemId, _: &Footage, _: &[Tick], _: u8, _: Option<(u32, u32)>, _: FloatCurve) {
            self.hit("decode_ahead");
        }
    }

    fn movie(path: &str) -> Footage {
        Footage { path: path.into(), kind: FootageKind::Video, has_video: true, has_audio: true, width: 2, height: 2, ..Default::default() }
    }

    /// The shared check (`footage_forward::METHODS` follows the trait, so a method a
    /// merge adds fails here until it is forwarded; `set_aux_footage` once fell to the default).
    #[test]
    fn watch_forwards_every_trait_method() {
        let rec = effectcraft_render::footage_forward::Recorder::default();
        effectcraft_render::footage_forward::call_every_method(&DecodeWatch::new(&rec));
        assert!(rec.missed().is_empty(), "not forwarded: {:?}", rec.missed());
    }

    #[test]
    fn watch_forwards_every_method() {
        let rec = Recorder::default();
        let w = DecodeWatch::new(&rec);
        let (id, f, t) = (ItemId(1), movie("a.mp4"), Tick::ZERO);
        assert!(w.frame(id, &f, t).is_some());
        assert!(w.frame_reduced(id, &f, t, 1).is_some());
        assert!(w.frame_at_size(id, &f, t, 1, 1).is_some());
        assert!(w.frame_with(id, &f, t, None, FloatCurve::Linear).is_some());
        assert!(w.audio(id, &f, t, 4, 48_000).is_some());
        assert!(w.audio_track(id, &f, 1, t, 4, 48_000).is_some());
        let _ = w.model(id, &f);
        w.set_cache_budget(1);
        w.purge();
        w.forget("a.mp4");
        w.set_conform_folder(None);
        let _ = w.conformed_path("a.mp4", 48_000);
        w.set_hardware_decode(effectcraft_render::HardwareDecode::Auto);
        let _ = w.cache_budget();
        let _ = w.vector_frame(id, &f, 1.0);
        let mut ran = false;
        w.cancellable(&Arc::new(AtomicBool::new(false)), &mut || ran = true);
        assert!(ran, "cancellable runs the work");
        let _ = w.called_off();
        let _ = w.problem(&f);
        let _ = w.decode_counters();
        assert!(w.thumbnail_at(id, &f, t, 16).is_some());
        w.warm(id, &f, t, 1, FloatCurve::Srgb);
        w.decode_ahead(id, &f, &[t], 0, None, FloatCurve::Srgb);
        let calls = lock(&rec.calls).clone();
        let every = [
            "frame",
            "frame_reduced",
            "frame_at_size",
            "frame_with",
            "audio",
            "audio_track",
            "model",
            "set_cache_budget",
            "purge",
            "forget",
            "set_conform_folder",
            "conformed_path",
            "set_hardware_decode",
            "cache_budget",
            "vector_frame",
            "cancellable",
            "called_off",
            "problem",
            "decode_counters",
            "thumbnail_at",
            "warm",
            "decode_ahead",
        ];
        assert_eq!(calls, every, "each call reaches the wrapped source exactly once, and nothing else does");
        assert!(w.notes().is_empty(), "nothing failed");
    }

    #[test]
    fn watch_counts_failed_frames_not_missing_ones() {
        let rec = Recorder { fail: true, ..Default::default() };
        let w = DecodeWatch::new(&rec);
        let f = movie("b.mp4");
        let missing = Footage { missing: true, ..movie("gone.mp4") };
        let silent = Footage { has_audio: false, ..movie("c.mp4") };
        for k in 0..3 {
            let t = Tick(k);
            let _ = w.frame_with(ItemId(1), &f, t, None, FloatCurve::Srgb);
            // the same source frame read twice (two layers, frame blending) counts once
            let _ = w.frame(ItemId(1), &f, t);
            let _ = w.frame(ItemId(2), &missing, t);
        }
        let _ = w.frame_at_size(ItemId(1), &f, Tick(3), 1, 1);
        let _ = w.audio_track(ItemId(1), &f, 0, Tick::ZERO, 48_000, 48_000);
        let _ = w.audio_track(ItemId(1), &f, 0, Tick::ZERO, 48_000, 48_000);
        let _ = w.audio(ItemId(1), &f, Tick::from_seconds_f64(1.0), 24_000, 48_000);
        let _ = w.audio(ItemId(2), &missing, Tick::ZERO, 48_000, 48_000);
        let _ = w.audio(ItemId(3), &silent, Tick::ZERO, 48_000, 48_000);
        // A thumbnail isn't an export's frame.
        assert!(w.thumbnail_at(ItemId(1), &f, Tick(9), 16).is_none());
        assert_eq!(w.notes(), ["4 frames of b.mp4 failed to decode and rendered without it", "1.5 s of audio of b.mp4 failed to decode and is silent"]);
    }

    #[test]
    fn the_sources_reason_is_appended() {
        struct Broken;
        impl FootageSource for Broken {
            fn frame(&self, _: ItemId, _: &Footage, _: Tick) -> Option<Arc<Image>> {
                None
            }
            fn problem(&self, _: &Footage) -> Option<String> {
                Some("H.264 (High 4:2:2) isn't supported by the built-in decoder".into())
            }
        }
        let w = DecodeWatch::new(&Broken);
        let _ = w.frame(ItemId(1), &movie("d.mp4"), Tick::ZERO);
        assert_eq!(w.notes(), ["1 frame of d.mp4 failed to decode and rendered without it: H.264 (High 4:2:2) isn't supported by the built-in decoder"]);
    }
}
