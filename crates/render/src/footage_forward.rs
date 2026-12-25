//! Checks that a [`FootageSource`] wrapper forwards every method. A forgotten
//! forward silently answers with the trait's default (`None`, a no-op), bypassing the wrapped
//! source's own: the viewer's wrappers once answered `conformed_path` and `decode_counters` that
//! way. A wrapper's test wraps a [`Recorder`], calls [`call_every_method`] on the wrapper and
//! asserts [`Recorder::missed`] is empty. A method added to the trait goes into [`METHODS`],
//! [`Recorder`] and [`call_every_method`].

use std::collections::BTreeSet;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex, PoisonError};

use effectcraft_project::{Footage, FootageKind, ItemId};
use effectcraft_time::Tick;

use crate::{DecodeCounters, FloatCurve, FootageSource, Image};

/// Every [`FootageSource`] method (`methods_cover_the_trait` checks it against the trait).
pub const METHODS: &[&str] = &[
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
    "audio_native",
    "decode_ahead",
    "frame8",    // upstream's 8-bit frames
    "recording", // upstream's read files
];

/// Trait methods left out of [`METHODS`] on purpose: provided methods that only
/// call forwarded ones, so a wrapper never overrides them.
pub const PROVIDED_ON_PURPOSE: &[&str] = &["item_problem"];

/// A footage source that notes which of its methods were called (every frame read succeeds).
#[doc(hidden)]
#[derive(Default)]
pub struct Recorder(Mutex<BTreeSet<&'static str>>);

impl Recorder {
    fn hit(&self, m: &'static str) {
        self.0.lock().unwrap_or_else(PoisonError::into_inner).insert(m);
    }

    fn img() -> Option<Arc<Image>> {
        Some(Arc::new(Image::new(2, 2)))
    }

    /// The methods of [`METHODS`] that never reached this source.
    pub fn missed(&self) -> Vec<&'static str> {
        let hit = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        METHODS.iter().copied().filter(|m| !hit.contains(m)).collect()
    }
}

impl FootageSource for Recorder {
    fn frame(&self, _: ItemId, _: &Footage, _: Tick) -> Option<Arc<Image>> {
        self.hit("frame");
        Self::img()
    }
    fn frame_reduced(&self, _: ItemId, _: &Footage, _: Tick, _: u8) -> Option<Arc<Image>> {
        self.hit("frame_reduced");
        Self::img()
    }
    fn frame_at_size(&self, _: ItemId, _: &Footage, _: Tick, _: u32, _: u32) -> Option<Arc<Image>> {
        self.hit("frame_at_size");
        Self::img()
    }
    fn frame_with(&self, _: ItemId, _: &Footage, _: Tick, _: Option<(u32, u32)>, _: FloatCurve) -> Option<Arc<Image>> {
        self.hit("frame_with");
        Self::img()
    }
    fn audio(&self, _: ItemId, _: &Footage, _: Tick, frames: usize, _: u32) -> Option<Vec<f32>> {
        self.hit("audio");
        Some(vec![0.0; frames * 2])
    }
    fn audio_track(&self, _: ItemId, _: &Footage, _: u32, _: Tick, frames: usize, _: u32) -> Option<Vec<f32>> {
        self.hit("audio_track");
        Some(vec![0.0; frames * 2])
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
    fn set_hardware_decode(&self, _: crate::HardwareDecode) {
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
        Self::img()
    }
    fn warm(&self, _: ItemId, _: &Footage, _: Tick, _: u8, _: FloatCurve) -> bool {
        self.hit("warm");
        true
    }
    fn audio_native(&self, _: ItemId, _: &Footage, _: u32, _: Tick, _: f64) -> Option<(u32, Vec<f32>)> {
        self.hit("audio_native");
        Some((44_100, vec![0.0; 2]))
    }
    fn decode_ahead(&self, _: ItemId, _: &Footage, _: &[Tick], _: u8, _: Option<(u32, u32)>, _: FloatCurve) {
        self.hit("decode_ahead");
    }
    fn frame8(&self, _: ItemId, _: &Footage, _: Tick, _: FloatCurve) -> Option<Arc<crate::disk_cache::Frame8>> {
        self.hit("frame8");
        None
    }
    fn recording(&self, _: &crate::reads::ReadLog, f: &mut dyn FnMut()) {
        self.hit("recording");
        f()
    }
}

/// Call every [`FootageSource`] method of `src` once.
#[doc(hidden)]
pub fn call_every_method(src: &dyn FootageSource) {
    let (id, t) = (ItemId(1), Tick::ZERO);
    let f = Footage { path: "a.mp4".into(), kind: FootageKind::Video, has_video: true, has_audio: true, width: 2, height: 2, ..Default::default() };
    let _ = src.frame(id, &f, t);
    let _ = src.frame_reduced(id, &f, t, 1);
    let _ = src.frame_at_size(id, &f, t, 1, 1);
    let _ = src.frame_with(id, &f, t, None, FloatCurve::Srgb);
    let _ = src.audio(id, &f, t, 4, 48_000);
    let _ = src.audio_track(id, &f, 1, t, 4, 48_000);
    let _ = src.model(id, &f);
    src.set_cache_budget(1);
    src.purge();
    src.forget("a.mp4");
    src.set_conform_folder(None);
    let _ = src.conformed_path("a.mp4", 48_000);
    src.set_hardware_decode(crate::HardwareDecode::Off);
    let _ = src.cache_budget();
    let _ = src.vector_frame(id, &f, 1.0);
    src.cancellable(&Arc::default(), &mut || {});
    let _ = src.called_off();
    let _ = src.problem(&f);
    let _ = src.decode_counters();
    let _ = src.thumbnail_at(id, &f, t, 2);
    let _ = src.audio_native(id, &f, 0, t, 0.001);
    let _ = src.warm(id, &f, t, 0, FloatCurve::Srgb);
    src.decode_ahead(id, &f, &[t], 0, None, FloatCurve::Srgb);
    let _ = src.frame8(id, &f, t, FloatCurve::Srgb);
    src.recording(&crate::reads::ReadLog::new(), &mut || {});
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CancellableFootage;

    #[test]
    fn the_recorder_sees_every_method() {
        let rec = Recorder::default();
        call_every_method(&rec);
        assert!(rec.missed().is_empty(), "{:?}", rec.missed());
    }

    /// Every `fn` of `trait FootageSource` is in [`METHODS`] or
    /// [`PROVIDED_ON_PURPOSE`], so a method an upstream merge adds fails here until the wrappers
    /// forward it (a merge added `set_aux_footage` and every wrapper check still passed).
    #[test]
    fn methods_cover_the_trait() {
        let src = include_str!("footage.rs");
        let start = src.find("pub trait FootageSource").expect("the trait in footage.rs");
        let names: Vec<&str> = src[start..]
            .lines()
            .skip(1)
            .take_while(|l| l.trim_end() != "}")
            .filter_map(|l| l.trim_start().strip_prefix("fn "))
            .filter_map(|l| l.split(['(', '<']).next())
            .collect();
        assert!(names.len() >= METHODS.len(), "the scan found too few trait methods: {names:?}");
        let missing: Vec<&str> = names.iter().copied().filter(|n| !METHODS.contains(n) && !PROVIDED_ON_PURPOSE.contains(n)).collect();
        assert!(missing.is_empty(), "trait methods missing from footage_forward::METHODS (forward them in every wrapper): {missing:?}");
        let stale: Vec<&str> = METHODS.iter().chain(PROVIDED_ON_PURPOSE).copied().filter(|m| !names.contains(m)).collect();
        assert!(stale.is_empty(), "listed but not trait methods: {stale:?}");
    }

    #[test]
    fn cancellable_footage_forwards_every_method() {
        let rec = Recorder::default();
        call_every_method(&CancellableFootage { inner: &rec, cancel: Arc::default() });
        assert!(rec.missed().is_empty(), "not forwarded: {:?}", rec.missed());
    }
}
