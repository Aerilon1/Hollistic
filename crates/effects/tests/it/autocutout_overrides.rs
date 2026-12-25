//! Remove Background's paint overrides in the render (after the model, the most recent
//! winning, hidden objects untouched) and Follow subject (carried by the block flow; flow
//! pairs read under a failed AI step aren't kept).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::sync::Arc;

use effectcraft_effects::autocutout::{self as ac, Anchor, CutoutData, CutoutFrame, CutoutReq, Mask, Object, Override, OverrideKind, Prompt};
use effectcraft_effects::source_frame::SourceFrame;
use effectcraft_effects::{Buf, EffectCtx, EffectEnv, EffectHost, LayerPixels, Params};
use effectcraft_keyframe::Value;
use effectcraft_raster::Image;
use effectcraft_track::cutout::overrides::Duration;

const W: u32 = 160;
const H: u32 = 96;
const SIDE: i64 = 40;

/// The square's top left on source frame `k` (it moves 3 px right and 1 px down a frame).
fn at(k: i64) -> (i64, i64) {
    (20 + 3 * k, 24 + k)
}

/// A textured square on grey.
fn square(k: i64) -> Image {
    let (x, y) = at(k);
    let mut img = Image::new(W, H);
    for py in 0..H as i64 {
        for px in 0..W as i64 {
            let (u, v) = (px - x, py - y);
            let c = if (0..SIDE).contains(&u) && (0..SIDE).contains(&v) {
                let n = (u.wrapping_mul(73_856_093) ^ v.wrapping_mul(19_349_663)) as u64;
                0.2 + 0.6 * ((n.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 40) % 1000) as f32 / 1000.0
            } else {
                0.5
            };
            img.data[(py * W as i64 + px) as usize] = [c, c, c, 1.0];
        }
    }
    img
}

/// A host on source frame `index` of a 160 × 96 clip whose masks are all `full` (or none).
struct Host {
    index: i64,
    full: bool,
    stamp: u64,
}

impl EffectHost for Host {
    fn layer(&self, _: u64, _: bool) -> Option<LayerPixels> {
        None
    }
    fn audio(&self, _: u64, _: f64, _: usize, _: u32) -> Option<Vec<f32>> {
        None
    }
    fn source_frame(&self) -> Option<SourceFrame> {
        self.source_frame_at(self.index)
    }
    fn source_frame_at(&self, index: i64) -> Option<SourceFrame> {
        Some(SourceFrame {
            source: self.stamp,
            index,
            frame: self.stamp ^ (index as u64).wrapping_mul(0x9e37),
            size: (W, H),
            comp: false,
            frames: 100,
            linear: false,
            space: None,
        })
    }
    fn source_pixels(&self, index: i64) -> Option<Arc<Image>> {
        Some(Arc::new(square(index)))
    }
    fn cutout_mask(&self, _: &CutoutReq) -> CutoutFrame {
        let (w, h) = (W as usize / 2, H as usize / 2);
        CutoutFrame::Ready(Arc::new(Mask { w, h, matte: vec![if self.full { 255 } else { 0 }; w * h], refine: vec![0; w * h], ..Default::default() }))
    }
}

fn data(visible: bool, overrides: Vec<Override>) -> String {
    CutoutData {
        objects: vec![Object { id: 1, visible, ..Default::default() }],
        anchors: vec![Anchor { frame: 0, object: 1, points: vec![Prompt { x: 1.0, y: 1.0, positive: true }], ..Default::default() }],
        overrides,
        ..Default::default()
    }
    .to_json()
}

fn ov(id: u32, kind: OverrideKind, points: Vec<[f32; 2]>) -> Override {
    Override { id, object: 1, kind, frame: 0, duration: Duration::UntilNextAnchor, follow: false, radius: 6.0, points }
}

fn render(host: &Host, json: String) -> Image {
    let spec = effectcraft_effects::find(ac::ID).unwrap();
    let mut p = Params { values: spec.params.iter().map(|p| (p.id.to_string(), effectcraft_effects::default_value(p, [W as f64, H as f64]))).collect() };
    p.values.insert(ac::DATA.into(), Value::Str(json));
    let mut input = Image::new(W, H);
    input.data.iter_mut().for_each(|px| *px = [0.5, 0.5, 0.5, 1.0]);
    let ctx = EffectCtx {
        params: &p,
        time: 0.0,
        layer_size: [W as f64, H as f64],
        seed: 1520,
        adjustment: false,
        env: EffectEnv { host: Some(host), frame_rate: 25.0, ..Default::default() },
    };
    effectcraft_effects::apply(spec, &ctx, Buf { img: input, offset: [0.0; 2], scale: 1.0, draw_scale: 1.0 }).img
}

fn alpha(img: &Image, x: i64, y: i64) -> f32 {
    img.data[(y * W as i64 + x) as usize][3]
}

#[test]
fn autocutout_force_out_and_in_apply_after_the_model_the_latest_winning() {
    let host = Host { index: 3, full: true, stamp: 15_201 };
    // Force Out on a full mask removes the stroke (and only it).
    let out = render(&host, data(true, vec![ov(1, OverrideKind::Out, vec![[40.0, 40.0], [80.0, 40.0]])]));
    assert!(alpha(&out, 60, 40) < 0.01, "removed: {}", alpha(&out, 60, 40));
    assert!(alpha(&out, 60, 70) > 0.99, "the rest stays");
    // Force In over it later wins where the two overlap.
    let both = render(&host, data(true, vec![ov(1, OverrideKind::Out, vec![[40.0, 40.0], [80.0, 40.0]]), ov(2, OverrideKind::In, vec![[60.0, 40.0]])]));
    assert!(alpha(&both, 60, 40) > 0.99 && alpha(&both, 45, 40) < 0.01);
    // Force In on an empty model mask.
    let empty = Host { full: false, ..host };
    let fin = render(&empty, data(true, vec![ov(1, OverrideKind::In, vec![[60.0, 40.0]])]));
    assert!(alpha(&fin, 60, 40) > 0.99 && alpha(&fin, 10, 10) < 0.01);
    // An override on a hidden object does nothing (the object isn't drawn at all).
    let hidden = render(&empty, data(false, vec![ov(1, OverrideKind::In, vec![[60.0, 40.0]])]));
    assert!(alpha(&hidden, 60, 40) > 0.99, "a hidden object leaves the layer as it is");
    let hidden_out = render(&Host { full: true, ..empty }, data(false, vec![ov(1, OverrideKind::Out, vec![[60.0, 40.0]])]));
    assert!(alpha(&hidden_out, 60, 40) > 0.99);
    // Outside its duration: nothing.
    let mut once = ov(1, OverrideKind::Out, vec![[60.0, 40.0]]);
    once.duration = Duration::Frame;
    let later = render(&Host { index: 3, full: true, stamp: 15_201 }, data(true, vec![once]));
    assert!(alpha(&later, 60, 40) > 0.99);
}

#[test]
fn autocutout_follow_subject_carries_an_override_with_the_square() {
    let host = Host { index: 10, full: false, stamp: 15_202 };
    let c0 = [(at(0).0 + SIDE / 2) as f32, (at(0).1 + SIDE / 2) as f32];
    let mut o = ov(1, OverrideKind::In, vec![c0]);
    o.follow = true;
    let img = render(&host, data(true, vec![o.clone()]));
    let c10 = (at(10).0 + SIDE / 2, at(10).1 + SIDE / 2);
    assert!(alpha(&img, c10.0, c10.1) > 0.99, "on the square's centre at frame 10");
    assert!(alpha(&img, c0[0] as i64, c0[1] as i64) < 0.01, "not where it was painted");
    // The drift on the working grid (≤ 1 px): the carried point itself.
    let sf = host.source_frame().unwrap();
    let q = effectcraft_effects::autocutout_follow::carried(&host, &sf, &o)[0];
    let div = effectcraft_effects::autocutout_follow::divisor((W, H)) as f32;
    assert!(((q[0] - c10.0 as f32) / div).hypot((q[1] - c10.1 as f32) / div) <= 1.0, "{q:?} vs {c10:?}");
    // Without follow it stays put.
    o.follow = false;
    let img = render(&host, data(true, vec![o]));
    assert!(alpha(&img, c0[0] as i64, c0[1] as i64) > 0.99 && alpha(&img, c10.0, c10.1) < 0.01);
}

/// Flow pairs read while the frame's AI step failed are used, never kept.
#[test]
fn autocutout_follow_keeps_no_flow_read_under_a_failed_ai_step() {
    use effectcraft_effects::autocutout_follow::{carried, divisor, is_kept};
    effectcraft_effects::roto::set_store_gate(Some(crate::roto_unkept::gate));
    let host = Host { index: 4, full: false, stamp: 15_203 };
    let sf = host.source_frame().unwrap();
    let ids = |i: i64| host.source_frame_at(i).unwrap().frame;
    let div = divisor((W, H));
    let mut o = ov(1, OverrideKind::In, vec![[40.0, 44.0]]);
    o.follow = true;
    crate::roto_unkept::DEGRADED.with(|d| d.set(true));
    let degraded = carried(&host, &sf, &o);
    crate::roto_unkept::DEGRADED.with(|d| d.set(false));
    assert!((0..4).all(|i| !is_kept(ids(i), ids(i + 1), div)), "nothing kept under a failed AI step");
    let kept = carried(&host, &sf, &o);
    assert_eq!(degraded, kept, "the same motion either way");
    assert!((0..4).all(|i| is_kept(ids(i), ids(i + 1), div)), "kept once every step ran");
}
