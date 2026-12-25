//! A Roto Brush chain computed while the store gate says no (a viewer frame
//! whose AI step failed or is pending) keeps nothing in the memory cache, yet the next render that
//! keeps nothing either reuses it instead of walking the whole chain from the base again; a
//! render that keeps what it computes never sees it.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::cell::Cell;
use std::sync::Arc;

use effectcraft_effects::Params;
use effectcraft_effects::roto::{self, Chain};
use effectcraft_raster::Image;
use effectcraft_track::roto::{RotoData, Stroke, StrokeKind};

thread_local! {
    /// This thread renders "without a failed AI step" (the gate says no).
    pub(crate) static DEGRADED: Cell<bool> = const { Cell::new(false) };
}

/// The store gate: per thread, so the other tests of this binary keep storing.
pub(crate) fn gate() -> bool {
    !DEGRADED.with(Cell::get)
}

/// A red disk moving right over a textured blue background (96 × 64).
fn frame(g: i64) -> Image {
    let c = [30.0 + 2.0 * g as f64, 32.0];
    let mut img = Image::new(96, 64);
    for y in 0..64u32 {
        for x in 0..96u32 {
            let d = (x as f64 + 0.5 - c[0]).hypot(y as f64 + 0.5 - c[1]) - 12.0;
            let a = (0.5 - d).clamp(0.0, 1.0) as f32;
            let tex = ((x * 7 + y * 13) % 9) as f32 / 60.0;
            let (fg, bg) = ([0.85 + tex, 0.2, 0.1], [0.1, 0.4 + tex, 0.7]);
            img.set(x, y, [fg[0] * a + bg[0] * (1.0 - a), fg[1] * a + bg[1] * (1.0 - a), fg[2] * a + bg[2] * (1.0 - a), 1.0]);
        }
    }
    img
}

#[test]
fn a_render_that_keeps_nothing_reuses_what_such_renders_computed() {
    let _slot = crate::autocutout_animation::ENGINE_SLOT.lock().unwrap_or_else(|p| p.into_inner()); // The default version reads the installed model
    roto::set_store_gate(Some(gate));
    let mut d = RotoData::default();
    d.add(Stroke { kind: StrokeKind::Fg, frame: 0, radius: 3.0, points: vec![[25.0, 32.0], [35.0, 32.0]], object: 0 }, 20, [0, 24]);
    d.add(Stroke { kind: StrokeKind::Bg, frame: 0, radius: 3.0, points: vec![[4.0, 4.0], [92.0, 4.0], [92.0, 60.0]], object: 0 }, 20, [0, 24]);
    let spec = &roto::specs()[0];
    let mut params = Params { values: spec.params.iter().map(|p| (p.id.to_string(), p.default.clone())).collect() };
    params.values.insert(roto::STROKES.into(), effectcraft_keyframe::Value::Str(d.to_json()));
    let chain = Chain::new(&params, [96.0, 64.0], 25.0, 1.0, false);
    let k4 = *chain.keys.get(&4).unwrap();
    let reads = Cell::new(0usize);
    let mut get = |g: i64| {
        reads.set(reads.get() + 1);
        Some(Arc::new(frame(g)))
    };

    DEGRADED.set(true);
    let first = chain.ensure(4, &mut get, &|| false).unwrap();
    assert!(reads.get() >= 5, "frames 0-4 read: {}", reads.get());
    assert!(roto::cached(k4, 1.0).is_none(), "not kept");
    // The next degraded render: no chain walk (before: frames 0-4 again, every render).
    reads.set(0);
    let again = chain.ensure(4, &mut get, &|| false).unwrap();
    assert!(Arc::ptr_eq(&first, &again) && reads.get() == 0, "reused: {} reads", reads.get());
    reads.set(0);
    chain.ensure(5, &mut get, &|| false).unwrap();
    assert!(reads.get() <= 2, "frame 5 from frame 4: {} reads", reads.get());

    // A render that keeps what it computes doesn't see them: it computes and keeps.
    DEGRADED.set(false);
    assert!(roto::unkept_cached(k4, 1.0).is_none());
    reads.set(0);
    chain.ensure(4, &mut get, &|| false).unwrap();
    assert!(reads.get() >= 5 && roto::cached(k4, 1.0).is_some(), "recomputed and kept: {} reads", reads.get());

    // `forget` drops both.
    roto::forget(chain.keys.values().copied());
    DEGRADED.set(true);
    assert!(roto::unkept_cached(k4, 1.0).is_none() && roto::cached(k4, 1.0).is_none());
    DEGRADED.set(false);
}
