//! Stable points: the points follow a pan, any frame order gives the same
//! frames, and off (or Hold 1) is the output exactly.
#![allow(clippy::expect_used, clippy::panic)] // Test assertions.

use effectcraft_keyframe::Value;
use effectcraft_raster::Image;

use super::*;
use crate::facet::{ID, STYLE_TRIANGLES};
use crate::{Buf, EffectEnv, EffectHost, LayerPixels, Params};

/// A textured plate shifted right by `dx` pixels (clamped at the left edge).
fn panned(w: u32, h: u32, dx: f64) -> Image {
    let mut img = Image::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let u = (f64::from(x) - dx).max(0.0);
            let v = f64::from(y);
            let a = ((u * 0.11).sin() * (v * 0.07).cos() + (u * 0.031 + v * 0.05).sin()) * 0.25 + 0.5;
            let b = if ((u / 23.0).floor() as i64 + (v / 19.0).floor() as i64) % 3 == 0 { 0.3 } else { 0.0 };
            let c = (a + b).clamp(0.0, 1.0) as f32;
            img.set(x, y, [c, c * 0.8, 1.0 - c, 1.0]);
        }
    }
    img
}

/// Frames of a pan of `PAN` pixels per frame at 24 fps.
struct Pan {
    w: u32,
    h: u32,
}

const PAN: f64 = 4.0;
const FPS: f64 = 24.0;

impl EffectHost for Pan {
    fn layer(&self, _: u64, _: bool) -> Option<LayerPixels> {
        None
    }
    fn audio(&self, _: u64, _: f64, _: usize, _: u32) -> Option<Vec<f32>> {
        None
    }
    fn self_at(&self, t: f64, _: usize) -> Option<Buf> {
        Some(Buf { img: panned(self.w, self.h, (t * FPS).round() * PAN), offset: [0.0; 2], scale: 1.0, draw_scale: 1.0 })
    }
}

fn params(vals: &[(&str, Value)]) -> Params {
    let spec = crate::find(ID).expect("registered");
    let mut p = Params { values: spec.params.iter().map(|ps| (ps.id.to_string(), ps.default.clone())).collect() };
    for (k, v) in vals {
        p.values.insert(k.to_string(), v.clone());
    }
    p
}

#[test]
fn facet_stable_points_move_with_the_pan() {
    let host = Pan { w: 256, h: 160 };
    let pr = params(&[("motion/hold", Value::Scalar(4.0)), ("motion/stablePoints", Value::Bool(true)), ("detail", Value::Scalar(8000.0))]);
    let g = Geom { w: 256, h: 160, offset: [0.0; 2], scale: 1.0 };
    let at = |f: u32| {
        let env = EffectEnv { frame_rate: FPS, host: Some(&host), ..Default::default() };
        let ctx = EffectCtx { params: &pr, time: f64::from(f) / FPS, layer_size: [256.0, 160.0], seed: 4, adjustment: false, env };
        let s = Settings::of(&ctx, 256, 160, 1.0);
        assert_eq!(s.plan.style, STYLE_TRIANGLES);
        (points_at(&ctx, &s, &g, 4, &s.plan), s)
    };
    let (none, s0) = at(8);
    assert!(none.is_none(), "the hold frame uses its own points");
    let l0 = plan::luma_of(&host.self_at(8.0 / FPS, 0).expect("frame").img, 4);
    let (hold, _) = plan::points_of(&l0, 256, 160, &s0.plan);
    for k in 1..4u32 {
        let (pts, _) = at(8 + k).0.expect("carried points");
        assert_eq!(pts.len(), hold.len());
        // Inner points well inside the frame (away from the clamped left edge and the border).
        let moved: Vec<f64> =
            hold.iter().zip(&pts).filter(|(p, _)| p[0] > 40 && p[0] < 200 && p[1] > 24 && p[1] < 136).map(|(p, q)| f64::from(q[0] - p[0])).collect();
        assert!(moved.len() > 60, "{} inner points", moved.len());
        let mean = moved.iter().sum::<f64>() / moved.len() as f64;
        let want = PAN * f64::from(k);
        assert!((mean - want).abs() <= f64::from(k), "step {k}: mean x displacement {mean:.2}, the pan is {want}");
        // Border points stay.
        for (p, q) in hold.iter().zip(&pts) {
            if p[0] == 0 || p[1] == 0 || p[0] == 256 || p[1] == 160 {
                assert_eq!(p, q);
            }
        }
    }
}

#[test]
fn facet_stable_points_render_alike_in_any_frame_order() {
    let host = Pan { w: 96, h: 64 };
    let pr = params(&[("motion/hold", Value::Scalar(4.0)), ("motion/stablePoints", Value::Bool(true)), ("stroke/width", Value::Scalar(1.0))]);
    let spec = crate::find(ID).expect("registered");
    let run = |f: u32| {
        let t = f64::from(f) / FPS;
        let env = EffectEnv { frame_rate: FPS, host: Some(&host), ..Default::default() };
        let ctx = EffectCtx { params: &pr, time: t, layer_size: [96.0, 64.0], seed: 2, adjustment: false, env };
        (spec.render)(&ctx, host.self_at(t, 0).expect("frame")).img
    };
    let forward: Vec<Image> = (0..8).map(run).collect();
    for f in [7u32, 3, 5, 1, 6, 0, 2, 4] {
        assert_eq!(run(f), forward[f as usize], "frame {f} out of order");
    }
    assert_ne!(forward[1], forward[0], "each frame renders its own source");
}

#[test]
fn facet_stable_points_off_or_hold_one_is_the_plain_output() {
    let host = Pan { w: 64, h: 48 };
    let spec = crate::find(ID).expect("registered");
    let run = |vals: &[(&str, Value)], f: u32| {
        let pr = params(vals);
        let t = f64::from(f) / FPS;
        let env = EffectEnv { frame_rate: FPS, host: Some(&host), ..Default::default() };
        let ctx = EffectCtx { params: &pr, time: t, layer_size: [64.0, 48.0], seed: 2, adjustment: false, env };
        (spec.render)(&ctx, host.self_at(t, 0).expect("frame")).img
    };
    for f in 0..5 {
        let hold = [("motion/hold", Value::Scalar(4.0))];
        let off = run(&hold, f);
        assert_eq!(run(&[("motion/hold", Value::Scalar(4.0)), ("motion/stablePoints", Value::Bool(false))], f), off);
        let one = run(&[], f);
        assert_eq!(run(&[("motion/stablePoints", Value::Bool(true))], f), one, "Hold 1 ignores Stable points");
    }
}

/// A still plate whose Importance Layer is a disc moving `MOVE` pixels per frame;
/// `now` is the comp time the host renders (comp time = layer time).
struct Plate {
    w: u32,
    h: u32,
    now: f64,
}

const MOVE: f64 = 12.0;

fn disc_matte(w: u32, h: u32, t: f64) -> LayerPixels {
    let mut img = Image::new(w, h);
    let (cx, cy, r) = (40.0 + (t * FPS).round() * MOVE, f64::from(h) / 2.0, f64::from(h) / 3.0);
    for y in 0..h {
        for x in 0..w {
            let a = if (f64::from(x) - cx).hypot(f64::from(y) - cy) < r { 1.0 } else { 0.0 };
            img.set(x, y, [a, a, a, a]);
        }
    }
    LayerPixels { buf: Buf { img, offset: [0.0; 2], scale: 1.0, draw_scale: 1.0 }, size: [f64::from(w), f64::from(h)] }
}

impl EffectHost for Plate {
    fn layer(&self, _: u64, _: bool) -> Option<LayerPixels> {
        Some(disc_matte(self.w, self.h, self.now))
    }
    fn audio(&self, _: u64, _: f64, _: usize, _: u32) -> Option<Vec<f32>> {
        None
    }
    fn self_at(&self, _: f64, _: usize) -> Option<Buf> {
        Some(Buf { img: panned(self.w, self.h, 0.0), offset: [0.0; 2], scale: 1.0, draw_scale: 1.0 })
    }
    fn comp_time_of(&self, layer_time: f64) -> Option<f64> {
        Some(layer_time)
    }
    fn layer_param_at(&self, _: u64, comp_time: f64, _: u32) -> Option<LayerPixels> {
        Some(disc_matte(self.w, self.h, comp_time))
    }
}

/// Frame `f` of [`Plate`] as `frame_plan` asks for it: Stable points' answer and the frame's own
/// plan parameters (its matte sampled).
fn plate_at(pr: &Params, f: u32, g: &Geom) -> (Option<(Vec<[i32; 2]>, f64)>, plan::PlanParams) {
    let t = f64::from(f) / FPS;
    let host = Plate { w: g.w, h: g.h, now: t };
    let env = EffectEnv { frame_rate: FPS, comp_time: t, host: Some(&host), ..Default::default() };
    let ctx = EffectCtx { params: pr, time: t, layer_size: [f64::from(g.w), f64::from(g.h)], seed: 6, adjustment: false, env };
    let s = Settings::of(&ctx, g.w, g.h, 1.0);
    let l = plan::luma_of(&host.self_at(t, 0).expect("frame").img, 4);
    let mut pp = s.plan.clone();
    pp.matte = crate::facet::matte(&ctx, g, &l);
    (points_at(&ctx, &s, g, 4, &pp), pp)
}

/// With a moving Importance Layer the frames after a hold frame start from the
/// hold frame's own points (its matte, not theirs), and each carries one step from its
/// predecessor's (before: every frame re-seeded with its own matte and, its key never matching,
/// redid every flow from the hold frame).
#[test]
fn facet_stable_points_keep_the_hold_frames_matte_and_reuse_the_previous_step() {
    let g = Geom { w: 192, h: 128, offset: [0.0; 2], scale: 1.0 };
    let pr = params(&[
        ("motion/hold", Value::Scalar(4.0)),
        ("motion/stablePoints", Value::Bool(true)),
        ("detail", Value::Scalar(6000.0)),
        ("importanceLayer", Value::Layer(Some(9))),
    ]);
    let (none, hold_pp) = plate_at(&pr, 8, &g);
    assert!(none.is_none(), "the hold frame uses its own points");
    assert!(hold_pp.matte.is_some(), "the importance matte is sampled");
    let l0 = plan::luma_of(&panned(g.w, g.h, 0.0), 4);
    let (want, _) = plan::points_of(&l0, g.w, g.h, &hold_pp);
    let before = flows();
    for k in 1..4u32 {
        let (pts, pp) = plate_at(&pr, 8 + k, &g);
        assert_ne!(plan::points_of(&l0, g.w, g.h, &pp).0, want, "frame {}'s own matte seeds other points", 8 + k);
        let (pts, _) = pts.expect("carried points");
        assert_eq!(pts, want, "frame {}: the hold frame's points (a still plate doesn't move them)", 8 + k);
    }
    assert_eq!(flows() - before, 3, "each frame carries one step on from its predecessor's");
}

/// The carried steps a test counts aren't evicted by other tests' Stable
/// points on other threads (the shared 32-step cache made the count above flake on a loaded
/// gate): a 39-step pan carried on another thread between this test's frames.
#[test]
fn facet_stable_points_steps_of_other_threads_dont_evict_this_ones() {
    let g = Geom { w: 192, h: 128, offset: [0.0; 2], scale: 1.0 };
    let pr = params(&[
        ("motion/hold", Value::Scalar(4.0)),
        ("motion/stablePoints", Value::Bool(true)),
        ("detail", Value::Scalar(6000.0)),
        ("importanceLayer", Value::Layer(Some(9))),
    ]);
    let before = flows();
    let _ = plate_at(&pr, 9, &g);
    std::thread::scope(|sc| {
        sc.spawn(|| {
            let host = Pan { w: 32, h: 32 };
            let pr = params(&[("motion/hold", Value::Scalar(40.0)), ("motion/stablePoints", Value::Bool(true))]);
            let env = EffectEnv { frame_rate: FPS, host: Some(&host), ..Default::default() };
            let ctx = EffectCtx { params: &pr, time: 39.0 / FPS, layer_size: [32.0, 32.0], seed: 1, adjustment: false, env };
            let s = Settings::of(&ctx, 32, 32, 1.0);
            let gg = Geom { w: 32, h: 32, offset: [0.0; 2], scale: 1.0 };
            assert!(points_at(&ctx, &s, &gg, 4, &s.plan).is_some(), "the other thread carries its pan");
        });
    });
    for f in [10, 11] {
        let _ = plate_at(&pr, f, &g);
    }
    assert_eq!(flows() - before, 3, "frames 9-11 carry one step each from their predecessor's");
}

/// [`Pan`] with an input identity; `still` from the hold frame (frame 8) on: frame 8 is the same
/// picture, the frames after it don't move.
struct Edited {
    still: bool,
}

impl EffectHost for Edited {
    fn layer(&self, _: u64, _: bool) -> Option<LayerPixels> {
        None
    }
    fn audio(&self, _: u64, _: f64, _: usize, _: u32) -> Option<Vec<f32>> {
        None
    }
    fn self_at(&self, t: f64, _: usize) -> Option<Buf> {
        let f = if self.still { 8.0 } else { (t * FPS).round() };
        Some(Buf { img: panned(96, 64, f * PAN), offset: [0.0; 2], scale: 1.0, draw_scale: 1.0 })
    }
    fn input_identity(&self, _: Option<u64>) -> Option<u64> {
        Some(u64::from(self.still))
    }
}

/// An edit that changes the frames after a hold frame but not the hold frame
/// itself (an effect before Facet keyframed later, say) carries the points through the new frames:
/// the carried steps are keyed by the layer's input too. Regression test: the steps
/// the old frames carried were found again (the key was the hold frame's luma and parameters).
#[test]
fn facet_stable_points_after_an_edit_past_the_hold_frame_carry_the_new_frames() {
    let pr = params(&[("motion/hold", Value::Scalar(4.0)), ("motion/stablePoints", Value::Bool(true)), ("detail", Value::Scalar(3000.0))]);
    let g = Geom { w: 96, h: 64, offset: [0.0; 2], scale: 1.0 };
    let at = |host: &Edited, f: u32| {
        let env = EffectEnv { frame_rate: FPS, host: Some(host), ..Default::default() };
        let ctx = EffectCtx { params: &pr, time: f64::from(f) / FPS, layer_size: [96.0, 64.0], seed: 11, adjustment: false, env };
        let s = Settings::of(&ctx, 96, 64, 1.0);
        points_at(&ctx, &s, &g, 4, &s.plan).expect("carried points").0
    };
    let moved = at(&Edited { still: false }, 9);
    let still = Edited { still: true };
    let before = flows();
    let edited = at(&still, 9);
    assert_eq!(flows() - before, 1, "the edited frames carry their own step");
    assert_ne!(edited, moved, "not the pan's step");
}
