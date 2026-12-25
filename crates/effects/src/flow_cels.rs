//! The cel library: a drawing's
//! line map, palette and segments (`effectcraft_flow::cel`) for Flow Retime's Show ▸ Lines /
//! Segments and, later, segment matching, the line-aware solve and Warp Fix.
//!
//! Per drawing, in a RAM LRU ([`RAM_BYTES`]) keyed by the source and the drawing's identity (the
//! frames' file identity for footage, else the layer's source identity and the virtual frame:
//! [`PairFrames::pair`] of the drawing with itself), the working size and the settings
//! (`CelOpts::hash`, which holds `LINE_MAP_VERSION`). Not a disk kind: recomputing (≈ 30 ms at
//! 1080p) is cheaper than reading ≈ 8 MB back; `cachestore` can gain one if 1330 needs it.
//! Computed on the frame's full-resolution pixels resampled to `effectcraft_flow::working_size`
//! (the flow's grid), never on the preview buffer: every preview size shares an entry.
//!
//! And Cel Synth's per-drawing preparation ([`synth_prep`]: strokes and
//! quantisation, `effectcraft_flow::DrawingPrep`) at the **render's** size (the synthesis's grid),
//! in a second RAM LRU ([`PREP_BYTES`]) keyed by the drawing's identity, the buffer's size and
//! placement, a digest of its pixels (a proxy or another resolution of the same drawing is
//! another entry) and the synthesis's version.

use std::cell::Cell;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use effectcraft_flow::Cel;
/// The settings a cel is keyed by (re-exported for hosts).
pub use effectcraft_flow::CelOpts;

use crate::flow_lib::{Key, KeyHasher};
use crate::flow_retime::classic::PairFrames;

/// The RAM tier's budget.
pub const RAM_BYTES: usize = 256 << 20;

/// Bumps every key (a change of what an entry holds).
const KEY_VERSION: u64 = 1;

thread_local! {
    static COMPUTED: Cell<u64> = const { Cell::new(0) };
}

/// Cels this thread has computed so far (tests count them; parallel tests don't disturb it).
pub fn computed() -> u64 {
    COMPUTED.with(Cell::get)
}

#[derive(Default)]
struct Lru {
    map: HashMap<Key, (Arc<Cel>, u64)>,
    bytes: usize,
    tick: u64,
}

fn ram() -> &'static Mutex<Lru> {
    static RAM: OnceLock<Mutex<Lru>> = OnceLock::new();
    RAM.get_or_init(Mutex::default)
}

/// Drop every cel kept in RAM (and every synthesis preparation).
pub fn purge() {
    *ram().lock().unwrap_or_else(PoisonError::into_inner) = Lru::default();
    *preps().lock().unwrap_or_else(PoisonError::into_inner) = PrepLru::default();
}

// ---------------------------------------------------------------- synthesis preparations

/// The synthesis preparations' budget.
pub const PREP_BYTES: usize = 128 << 20;

#[derive(Default)]
struct PrepLru {
    map: HashMap<Key, (Arc<effectcraft_flow::DrawingPrep>, u64)>,
    bytes: usize,
    tick: u64,
}

fn preps() -> &'static Mutex<PrepLru> {
    static RAM: OnceLock<Mutex<PrepLru>> = OnceLock::new();
    RAM.get_or_init(Mutex::default)
}

thread_local! {
    static PREPPED: Cell<u64> = const { Cell::new(0) };
}

/// Synthesis preparations this thread has computed (tests).
pub fn prepped() -> u64 {
    PREPPED.with(Cell::get)
}

/// What tells two buffers of one drawing apart: a digest of every value and the
/// size (`ai_filters::digest`, one parallel pass). it was every 97th pixel,
/// so a small edit (a stroke painted by an effect before Flow Retime) kept the old preparation.
fn sample(img: &crate::Image) -> u64 {
    crate::ai_filters::digest(img)
}

/// Cel Synth's preparation of (virtual) drawing `k` of `src` as `buf` shows it:
/// cached, else made (`effectcraft_flow::drawing_prep`) and kept.
pub fn synth_prep(src: &dyn PairFrames, k: i64, buf: &crate::Buf) -> Arc<effectcraft_flow::DrawingPrep> {
    let (pair, _) = src.pair(k, k);
    let mut h = KeyHasher::new();
    h.write_str("ec.flow.synthPrep");
    h.write_u64(KEY_VERSION);
    h.write_u64(effectcraft_flow::synth::cel_synth_identity()); // Every part
    h.write_u64(pair.source);
    h.write_u64(pair.a);
    h.write_u64(buf.offset[0].to_bits());
    h.write_u64(buf.offset[1].to_bits());
    h.write_u64(buf.scale.to_bits());
    h.write_u64(sample(&buf.img));
    let key = h.finish();
    {
        let mut lru = preps().lock().unwrap_or_else(PoisonError::into_inner);
        lru.tick += 1;
        let tick = lru.tick;
        if let Some((c, t)) = lru.map.get_mut(&key) {
            *t = tick;
            return c.clone();
        }
    }
    let c = Arc::new(effectcraft_flow::drawing_prep(&buf.img));
    PREPPED.with(|n| n.set(n.get() + 1));
    let mut lru = preps().lock().unwrap_or_else(PoisonError::into_inner);
    lru.tick += 1;
    let tick = lru.tick;
    if let Some((old, _)) = lru.map.insert(key, (c.clone(), tick)) {
        lru.bytes = lru.bytes.saturating_sub(old.bytes());
    }
    lru.bytes += c.bytes();
    while lru.bytes > PREP_BYTES && lru.map.len() > 1 {
        let Some(oldest) = lru.map.iter().filter(|(k, _)| **k != key).min_by_key(|(_, (_, t))| *t).map(|(k, _)| *k) else { break };
        if let Some((gone, _)) = lru.map.remove(&oldest) {
            lru.bytes = lru.bytes.saturating_sub(gone.bytes());
        }
    }
    c
}

/// The key of drawing `k` of `src` with `opts` at the working size of frames of `size`.
fn key(src: &dyn PairFrames, k: i64, opts: &CelOpts) -> Key {
    let (pair, size) = src.pair(k, k);
    let key_size = src.preview_size().or(size);
    let working = key_size.map_or((0, 0), |(w, h)| effectcraft_flow::working_size(w, h));
    let mut h = KeyHasher::new();
    h.write_str("ec.flow.cel");
    h.write_u64(KEY_VERSION);
    h.write_u64(pair.source);
    h.write_u64(pair.a);
    h.write_u64(u64::from(working.0));
    h.write_u64(u64::from(working.1));
    h.write_u64(opts.hash());
    h.finish()
}

/// The cel of (virtual) drawing `k` of `src`: cached, else computed on its full-resolution pixels
/// at the working size and kept. `None`: no pixels.
pub fn cel(src: &dyn PairFrames, k: i64, opts: &CelOpts) -> Option<Arc<Cel>> {
    let key = key(src, k, opts);
    {
        let mut lru = ram().lock().unwrap_or_else(PoisonError::into_inner);
        lru.tick += 1;
        let tick = lru.tick;
        if let Some((c, t)) = lru.map.get_mut(&key) {
            *t = tick;
            return Some(c.clone());
        }
    }
    let px = src.pixels(k)?;
    if px.width == 0 || px.height == 0 {
        return None;
    }
    let working = effectcraft_flow::to_working(&px, px.width, px.height);
    let c = Arc::new(effectcraft_flow::cel(&working, opts));
    COMPUTED.with(|n| n.set(n.get() + 1));
    let mut lru = ram().lock().unwrap_or_else(PoisonError::into_inner);
    lru.tick += 1;
    let tick = lru.tick;
    let bytes = c.bytes();
    if let Some((old, _)) = lru.map.insert(key, (c.clone(), tick)) {
        lru.bytes = lru.bytes.saturating_sub(old.bytes());
    }
    lru.bytes += bytes;
    while lru.bytes > RAM_BYTES && lru.map.len() > 1 {
        let Some(oldest) = lru.map.iter().filter(|(k, _)| **k != key).min_by_key(|(_, (_, t))| *t).map(|(k, _)| *k) else { break };
        if let Some((gone, _)) = lru.map.remove(&oldest) {
            lru.bytes = lru.bytes.saturating_sub(gone.bytes());
        }
    }
    Some(c)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Image;
    use crate::flow_lib::PairId;

    struct Frames {
        source: u64,
        img: Arc<Image>,
    }

    impl PairFrames for Frames {
        fn pair(&self, a: i64, b: i64) -> (PairId, Option<(u32, u32)>) {
            (PairId { source: self.source, a: a as u64, b: b as u64, disk: false }, Some((self.img.width, self.img.height)))
        }
        fn pixels(&self, _k: i64) -> Option<Arc<Image>> {
            Some(self.img.clone())
        }
    }

    #[test]
    fn the_second_request_of_a_drawing_computes_nothing() {
        let mut img = Image::filled(64, 48, [0.9, 0.8, 0.7, 1.0]);
        for y in 0..48 {
            for x in 30..32 {
                img.set(x, y, [0.05, 0.05, 0.05, 1.0]);
            }
        }
        let f = Frames { source: 0x1250_0001, img: Arc::new(img) };
        let o = CelOpts::default();
        let a = cel(&f, 3, &o).unwrap();
        let n = computed();
        let b = cel(&f, 3, &o).unwrap();
        assert!(Arc::ptr_eq(&a, &b));
        assert_eq!(computed(), n, "served from RAM");
        assert_eq!(a.segments.segments.len(), 2, "split by the line");
        // Another drawing, other settings: computed.
        let _ = cel(&f, 4, &o).unwrap();
        let _ = cel(&f, 3, &CelOpts { min_area: 4, ..o }).unwrap();
        assert!(computed() >= n + 2);
    }

    /// A drawing edited in a few pixels (a small stroke painted by an effect
    /// before Flow Retime: same source frame, same placement) gets a new synthesis preparation.
    /// The key sampled every 97th pixel and served the old drawing's strokes and palette.
    #[test]
    fn an_edit_outside_the_sampled_pixels_makes_a_new_synthesis_prep() {
        let base = Image::filled(64, 48, [0.9, 0.8, 0.7, 1.0]);
        let mut edited = base.clone();
        // A 3 × 3 dark dot at (20..23, 10..13): pixel indices 660-662, 724-726, 788-790, none a
        // multiple of 97.
        for y in 10..13 {
            for x in 20..23 {
                assert_ne!((y * 64 + x) % 97, 0);
                edited.set(x, y, [0.05, 0.05, 0.05, 1.0]);
            }
        }
        let f = Frames { source: 0x1270_0d07, img: Arc::new(base.clone()) };
        let buf = |img: &Image| crate::Buf { img: img.clone(), offset: [0.0, 0.0], scale: 1.0, draw_scale: 1.0 };
        let p1 = synth_prep(&f, 7, &buf(&base));
        let p2 = synth_prep(&f, 7, &buf(&edited));
        assert_ne!(*p1, *p2, "the edited drawing's preparation");
        assert_eq!(*p2, effectcraft_flow::drawing_prep(&edited));
        // The same pixels again: served from RAM.
        let n = prepped();
        assert!(Arc::ptr_eq(&p2, &synth_prep(&f, 7, &buf(&edited))));
        assert_eq!(prepped(), n);
    }
}
