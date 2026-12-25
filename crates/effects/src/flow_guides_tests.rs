//! Flow Retime's guides: the parameters and their reading.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use super::*;

fn with(vals: &[(&str, Value)]) -> Params {
    let mut pr = Params::default();
    for (k, v) in vals {
        pr.values.insert((*k).to_string(), v.clone());
    }
    pr
}

/// The group's parameters are on the effect, every guide off by default, in a group of its own.
#[test]
fn the_guides_are_parameters_of_flow_retime() {
    let spec = crate::find(crate::flow_retime::ID).unwrap();
    for ps in params() {
        let got = spec.params.iter().find(|q| q.id == ps.id).unwrap_or_else(|| panic!("{} missing", ps.id));
        assert!(got.id.starts_with("guides/"), "{}", got.id);
        if matches!(got.ui, ParamUi::Checkbox) {
            assert_eq!(got.default, Value::Bool(false), "{}", got.id);
        }
    }
    assert_eq!(params().len(), 2 * POINTS + 2 * PATHS + 1);
    assert_eq!(crate::group_name("guides"), "Guides");
    // An instance's defaults have no guide on.
    let mut pr = Params::default();
    for ps in &spec.params {
        pr.values.insert(ps.id.to_string(), ps.default.clone());
    }
    assert_eq!(spec_of(&pr), None);
}

fn spec_of(pr: &Params) -> Option<Spec> {
    spec(pr)
}

/// An instance saved in earlier versions (no guide parameters) loads with every guide off.
#[test]
fn an_old_instance_has_no_guides() {
    assert_eq!(spec(&Params::default()), None);
    assert_eq!(spec(&with(&[("interp", Value::Enum(4))])), None);
}

#[test]
fn the_spec_lists_what_is_on() {
    let pr = with(&[
        ("guides/point3On", Value::Bool(true)),
        ("guides/point12On", Value::Bool(true)),
        ("guides/path2On", Value::Bool(true)),
        ("guides/path2", Value::Scalar(1.0)),
        // On without a mask: nothing to follow.
        ("guides/path4On", Value::Bool(true)),
        ("guides/strength", Value::Scalar(50.0)),
    ]);
    assert_eq!(spec(&pr), Some(Spec { points: vec![2, 11], paths: vec![(1, 1)], strength: 0.5 }));
    // Strength 0: no guides.
    let mut off = pr.clone();
    off.values.insert(STRENGTH_ID.into(), Value::Scalar(0.0));
    assert_eq!(spec(&off), None);
    // Out of range or not a number: clamped, or the default.
    let mut big = pr.clone();
    big.values.insert(STRENGTH_ID.into(), Value::Scalar(1e9));
    assert_eq!(spec(&big).map(|s| s.strength), Some(1.0));
    big.values.insert(STRENGTH_ID.into(), Value::Scalar(f64::NAN));
    assert_eq!(spec(&big).map(|s| s.strength), Some(1.0));
}

// ---------------------------------------------------------------- per pair, through a host

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use crate::flow_lib::{self, CpuEstimator};
use crate::flow_retime::classic::{self, HostFrames};
use crate::flow_retime::{Quality, SourcePos};
use crate::{Buf, EffectHost, LayerPixels};

/// A smooth texture (features of 6-40 px).
fn texture(x: f64, y: f64) -> f32 {
    (0.5 + 0.2 * (x * 0.21 + y * 0.07).sin() + 0.15 * (x * 0.05 - y * 0.19).cos() + 0.1 * (x * 0.11 + y * 0.13).sin()) as f32
}

/// Source frame `k`: the texture panned 3 px per frame (64 × 48).
fn frame(k: i64) -> Image {
    let mut img = Image::new(64, 48);
    for y in 0..48 {
        for x in 0..64 {
            let v = texture(x as f64 + 0.5 - 3.0 * k as f64, y as f64 + 0.5);
            img.set(x, y, [v, v, v, 1.0]);
        }
    }
    img
}

/// A 24 fps source in a 48 fps comp (every drawing shows on two comp frames), Layer timing;
/// guide point 1 keyed per drawing (`keys`; between keys: linear, outside them: held).
struct GuideHost {
    /// The layer time rendered.
    now: Mutex<f64>,
    keys: Mutex<HashMap<i64, [f64; 2]>>,
    id: u64,
}

impl GuideHost {
    fn new(id: u64) -> GuideHost {
        let keys = (0..48).map(|d| (d, [20.0 + 3.0 * d as f64, 24.0])).collect();
        GuideHost { now: Mutex::new(0.0), keys: Mutex::new(keys), id }
    }
    /// Render between drawings `a` and `a + 1`.
    fn between(&self, a: i64) {
        *self.now.lock().unwrap() = (2 * a + 1) as f64 / 48.0;
    }
    fn value(&self, p: f64) -> [f64; 2] {
        let k = self.keys.lock().unwrap();
        let (lo, hi) = (p.floor() as i64, p.ceil() as i64);
        let (Some(a), Some(b)) = (k.get(&lo), k.get(&hi)) else { return [0.0; 2] };
        let t = p - p.floor();
        [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]
    }
    fn params(&self) -> Params {
        with(&[("interp", Value::Enum(crate::flow_retime::CEL_SYNTH)), ("guides/point1On", Value::Bool(true))])
    }
}

impl EffectHost for GuideHost {
    fn layer(&self, _: u64, _: bool) -> Option<LayerPixels> {
        None
    }
    fn audio(&self, _: u64, _: f64, _: usize, _: u32) -> Option<Vec<f32>> {
        None
    }
    fn source_position(&self, lt: f64) -> Option<SourcePos> {
        Some(SourcePos { frame: lt * 24.0, rate: 24.0, frames: 48, id: self.id, precomp: false })
    }
    fn layer_time(&self) -> Option<(f64, f64)> {
        Some((*self.now.lock().unwrap(), 48.0))
    }
    fn params_at(&self, lt: f64) -> Option<Params> {
        let mut pr = self.params();
        pr.values.insert("guides/point1".into(), Value::Vec2(self.value(lt * 24.0)));
        Some(pr)
    }
    fn self_frame(&self, k: i64, _: usize) -> Option<Buf> {
        Some(Buf { img: frame(k), offset: [0.0; 2], scale: 1.0, draw_scale: 1.0 })
    }
    fn flow_pixels(&self, k: i64) -> Option<Arc<Image>> {
        Some(Arc::new(frame(k)))
    }
}

/// The first comp time showing a drawing: back from an in-between, forward to the next one.
#[test]
fn drawing_times_are_the_first_frames_showing_them() {
    let pos = |lt: f64| Some(lt * 24.0);
    let t = 11.5 / 24.0;
    assert!((drawing_time(&pos, 11, t, 48.0).unwrap() - 11.0 / 24.0).abs() < 1e-9);
    assert!((drawing_time(&pos, 12, t, 48.0).unwrap() - 12.0 / 24.0).abs() < 1e-9);
    // Never before layer time 0 (a hold before the start).
    let held = |lt: f64| Some((lt * 24.0).max(0.0));
    assert_eq!(drawing_time(&held, 0, 0.25, 48.0), Some(0.0));
    // Never reached, or no rate: none.
    assert_eq!(drawing_time(&|_| Some(1.0), 5, 0.0, 48.0), None);
    assert_eq!(drawing_time(&pos, 1, 0.0, 0.0), None);
}

/// A sub-frame time (Pixel Motion Blur's shutter samples render Flow Retime
/// between comp frames) finds its frame's drawing times, not times on a grid through itself.
#[test]
fn a_sub_frame_finds_its_frames_drawing_times() {
    let pos = |lt: f64| Some(lt * 24.0);
    let frame = 23.0 / 48.0;
    for sub in [frame, frame + 0.2 / 48.0, frame + 0.9 / 48.0] {
        assert!((drawing_time(&pos, 11, sub, 48.0).unwrap() - 11.0 / 24.0).abs() < 1e-9, "{sub}");
        assert!((drawing_time(&pos, 12, sub, 48.0).unwrap() - 12.0 / 24.0).abs() < 1e-9, "{sub}");
    }
}

/// Playing backwards (Speed −100 %) a drawing shows where the position
/// comes down to it: both drawings of the pair are found (before the fix: the earlier drawing at
/// layer time 0, the later one never), and a held stretch stays the first frame showing it.
#[test]
fn reverse_playback_finds_both_drawings() {
    // 24 fps, source frame 40 at layer time 0, one frame back per comp frame.
    let pos = |lt: f64| Some(40.0 - lt * 24.0);
    let t = 10.5 / 24.0; // between source frames 30 and 29
    assert!((drawing_time(&pos, 30, t, 24.0).unwrap() - 10.0 / 24.0).abs() < 1e-9);
    assert!((drawing_time(&pos, 29, t, 24.0).unwrap() - 11.0 / 24.0).abs() < 1e-9);
    // Forward, then back again: each pass shows the drawing; the nearer crossing wins.
    let tri = |lt: f64| Some(if lt <= 1.0 { lt * 24.0 } else { 48.0 - lt * 24.0 });
    assert!((drawing_time(&tri, 20, 20.5 / 24.0, 24.0).unwrap() - 20.0 / 24.0).abs() < 1e-9);
    assert!((drawing_time(&tri, 20, 27.5 / 24.0, 24.0).unwrap() - 28.0 / 24.0).abs() < 1e-9);
}

/// Rendered at a shutter sample between comp frames, a pair has the guides
/// (and so the flow entry) it has at its frame.
#[test]
fn a_pairs_guides_dont_move_between_frames() {
    let h = GuideHost::new(1352);
    let s = crate::flow_retime::settings(&h.params());
    h.between(11);
    let at_frame = pair(&h, &s, 11, 12).unwrap();
    *h.now.lock().unwrap() += 0.4 / 48.0;
    assert_eq!(pair(&h, &s, 11, 12), Some(at_frame));
}

#[test]
fn a_pairs_guides_are_its_values_at_its_drawings() {
    let h = GuideHost::new(1350);
    let s = crate::flow_retime::settings(&h.params());
    h.between(11);
    let g = pair(&h, &s, 11, 12).unwrap();
    assert_eq!(g.guides.list, vec![Guide { a: [53.0, 24.0], b: [56.0, 24.0] }]);
    assert!(!g.resampled);
    // An unkeyed guide (the same value at both drawings) gives nothing.
    h.keys.lock().unwrap().iter_mut().for_each(|(_, v)| *v = [10.0, 10.0]);
    assert_eq!(pair(&h, &s, 11, 12), None);
    // No guide on, or no host time: none.
    assert_eq!(pair(&h, &crate::flow_retime::settings(&Params::default()), 11, 12), None);
}

/// Moving the key at drawing 12 re-solves only pairs (11, 12) and (12, 13); the other pairs keep
/// their entries, and a guide off keys a pair as in earlier versions.
#[test]
fn a_key_change_resolves_only_its_pairs() {
    let _turn = flow_lib::tests::turn();
    let h = GuideHost::new(1351);
    let s = crate::flow_retime::settings(&h.params());
    let frames = HostFrames { h: &h, source: h.id };
    let solve = |a: i64| {
        h.between(a);
        let g = pair(&h, &s, a, a + 1);
        assert!(g.is_some(), "pair {a}");
        classic::pair_flow_guided(&frames, a, a + 1, Quality::Good, effectcraft_flow::Prep::None, &CpuEstimator, false, None, g.as_ref()).unwrap()
    };
    let before = flow_lib::computed();
    let first: Vec<_> = (10..14).map(solve).collect();
    assert_eq!(flow_lib::computed() - before, 4);
    let again = flow_lib::computed();
    let _: Vec<_> = (10..14).map(solve).collect();
    assert_eq!(flow_lib::computed(), again, "all cached");
    h.keys.lock().unwrap().insert(12, [60.0, 25.0]);
    let moved: Vec<_> = (10..14).map(solve).collect();
    assert_eq!(flow_lib::computed() - again, 2, "(11, 12) and (12, 13)");
    for (i, (f, m)) in first.iter().zip(&moved).enumerate() {
        assert_eq!(Arc::ptr_eq(&f.0, &m.0), i == 0 || i == 3, "pair {}", 10 + i);
    }
    // The guided field honours the moved key: drawing 11's point (53, 24) lands on (60, 25).
    let f = &moved[1].0.field;
    let v = effectcraft_flow::pins::sample(&f.fw, f.w, f.h, [53.0, 24.0]).unwrap();
    assert!((v[0] - 7.0).abs() < 0.25 && (v[1] - 1.0).abs() < 0.25, "{v:?}");
    // No guides: the key of an unguided pair (what a project without guides computed).
    let plain = classic::pair_flow_guided(&frames, 10, 11, Quality::Good, effectcraft_flow::Prep::None, &CpuEstimator, false, None, None).unwrap();
    let old = classic::pair_flow_prep(&frames, 10, 11, Quality::Good, effectcraft_flow::Prep::None, &CpuEstimator, false).unwrap();
    assert!(Arc::ptr_eq(&plain.0, &old.0));
    assert!(!Arc::ptr_eq(&plain.0, &first[0].0), "the guided pair has its own entry");
}

// ---------------------------------------------------------------- Track Guide

/// Frames of a bright square on a dark ground whose top-left corner moves (2.5, 1.5) px a frame
/// from (30, 20); from `gone` on the square is gone.
struct Corner {
    gone: Option<i64>,
}

impl Corner {
    fn corner(k: i64) -> [f64; 2] {
        [30.0 + 2.5 * k as f64, 20.0 + 1.5 * k as f64]
    }
}

impl PairFrames for Corner {
    fn pair(&self, a: i64, b: i64) -> (flow_lib::PairId, Option<(u32, u32)>) {
        (flow_lib::PairId { source: 1350, a: a as u64, b: b as u64, disk: false }, None)
    }
    fn pixels(&self, k: i64) -> Option<Arc<Image>> {
        let c = Corner::corner(k);
        let mut img = Image::new(128, 96);
        for y in 0..96 {
            for x in 0..128 {
                // Anti-aliased coverage of the square [c, c + 40).
                let cov = |p: f64, lo: f64| ((p + 1.0 - lo).clamp(0.0, 1.0) - (p - lo - 40.0).clamp(0.0, 1.0)).clamp(0.0, 1.0);
                let inside = cov(x as f64, c[0]) * cov(y as f64, c[1]);
                let v = if self.gone.is_some_and(|g| k >= g) { 0.1 } else { (0.1 + 0.8 * inside) as f32 };
                img.set(x, y, [v, v, v, 1.0]);
            }
        }
        Some(Arc::new(img))
    }
}

/// Track Guide on a moving corner: every drawing's point within 0.5 px of the truth, both ways.
#[test]
fn track_guide_follows_a_moving_corner() {
    let src = Corner { gone: None };
    let drawings: Vec<i64> = (0..8).collect();
    let t = track(&src, &drawings, 3, Corner::corner(3), &|_, _| true).unwrap();
    assert_eq!(t.points.iter().map(|(d, _)| *d).collect::<Vec<_>>(), drawings);
    for (d, p) in &t.points {
        let c = Corner::corner(*d);
        assert!((p[0] - c[0]).hypot(p[1] - c[1]) < 0.5, "drawing {d}: {p:?} vs {c:?}");
    }
    assert_eq!((t.lost_forward, t.lost_backward), (None, None));
    // Only the drawings given (on 2's: every other frame).
    let twos: Vec<i64> = (0..8).step_by(2).collect();
    let t = track(&src, &twos, 0, Corner::corner(0), &|_, _| true).unwrap();
    assert_eq!(t.points.len(), 4);
    let p = t.points[3].1;
    assert!((p[0] - Corner::corner(6)[0]).hypot(p[1] - Corner::corner(6)[1]) < 0.5, "{p:?}");
}

/// A lost track stops there and says which drawing lost it; a stop request ends it.
#[test]
fn a_lost_track_stops_and_reports_the_drawing() {
    let src = Corner { gone: Some(5) };
    let drawings: Vec<i64> = (0..8).collect();
    let t = track(&src, &drawings, 1, Corner::corner(1), &|_, _| true).unwrap();
    assert_eq!(t.lost_forward, Some(5));
    assert_eq!(t.points.iter().map(|(d, _)| *d).collect::<Vec<_>>(), vec![0, 1, 2, 3, 4]);
    assert_eq!(track(&src, &drawings, 1, Corner::corner(1), &|_, _| false), None);
    assert_eq!(track(&src, &drawings, 9, [0.0; 2], &|_, _| true), None, "no such start");
}

/// Show ▸ Confidence shows the confidence of the guided flow its in-between
/// is made on: one flow for the pair (before the fix it also solved the unguided one).
#[test]
fn show_confidence_reads_the_guided_flow() {
    let _turn = flow_lib::tests::turn();
    let h = GuideHost::new(1353);
    let s = crate::flow_retime::settings(&h.params());
    h.between(20);
    let sp = h.source_position(*h.now.lock().unwrap()).unwrap();
    let plan = crate::flow_retime::Plan::Pair { a: 20, b: 21, w: 0.5, near: [None, None] };
    let before = flow_lib::computed();
    assert!(crate::flow_layers::confidence_view(&h, &s, &sp, plan).is_some());
    assert_eq!(flow_lib::computed() - before, 1, "the guided pair only");
    // Its entry is the guided one.
    let g = pair(&h, &s, 20, 21);
    let frames = HostFrames { h: &h, source: h.id };
    let n = flow_lib::computed();
    classic::pair_flow_guided(&frames, 20, 21, Quality::Good, effectcraft_flow::Prep::None, &CpuEstimator, true, None, g.as_ref()).unwrap();
    assert_eq!(flow_lib::computed(), n);
}
