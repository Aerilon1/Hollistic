//! Flow Retime's motion, Motion Blur, Show ▸ Flow and Pixel Motion Blur's fast
//! path through a host stub: a constant pan's velocity (sped up, held, reversed), the params'
//! keys, the vectors image read back by Vectors In.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use effectcraft_keyframe::Value;

use super::*;
use crate::flow_retime::{DrawingsState, ID, settings};
use crate::{EffectEnv, LayerPixels, run_fx};

const W: u32 = 128;
const H: u32 = 96;
const FPS: f64 = 24.0;
const FLOW_OUT: u64 = 11;
/// The pan's speed (px per source frame).
const PAN: f32 = 3.0;

fn texture(x: f64, y: f64) -> f32 {
    (0.5 + 0.2 * (x * 0.21 + y * 0.07).sin() + 0.15 * (x * 0.05 - y * 0.19).cos() + 0.1 * (x * 0.11 + y * 0.13).sin()) as f32
}

/// Source frame `k`: a pan of [`PAN`] px per frame to the right.
fn frame(k: i64) -> Image {
    frame_cut(k, None)
}

/// [`frame`], with another shot (another picture, the same pan) from frame `cut` on.
fn frame_cut(k: i64, cut: Option<i64>) -> Image {
    let other = cut.is_some_and(|c| k >= c);
    let mut img = Image::new(W, H);
    for y in 0..H {
        for x in 0..W {
            let (px, py) = (x as f64 + 0.5 - f64::from(PAN) * k as f64, y as f64 + 0.5);
            if other {
                // Another place: dark green, its own texture.
                let v = texture(py * 2.3 + 40.0, px * 1.7 + 11.0);
                img.set(x, y, [0.05 + 0.1 * v, 0.2 + 0.4 * v, 0.05, 1.0]);
            } else {
                let v = texture(px, py);
                img.set(x, y, [v, v * 0.8, 1.0 - v, 1.0]);
            }
        }
    }
    img
}

/// Source frame `k` of a shot whose left half pans [`PAN`] px per frame and whose
/// right half is a character drawn on 2's: it moves 2 × [`PAN`] px on the even frames only.
fn frame_split(k: i64) -> Image {
    let mut img = Image::new(W, H);
    for y in 0..H {
        for x in 0..W {
            let right = x >= W / 2;
            let step = if right { 2.0 * (k.div_euclid(2) as f64) } else { k as f64 };
            let (px, py) = (x as f64 + 0.5 - f64::from(PAN) * step, y as f64 + 0.5);
            let v = if right { texture(px * 1.3 + 50.0, py * 0.9 + 7.0) } else { texture(px, py) };
            img.set(x, y, [v, v * 0.8, 1.0 - v, 1.0]);
        }
    }
    img
}

/// A 48-frame layer at layer time `t` (its source position `t · 24`); `motion`: what
/// `flow_motion` answers; `flow_out`: Flow Retime's Show ▸ Flow of this source as a layer.
struct Host {
    t: f64,
    motion: Option<Arc<MotionField>>,
    self_at: AtomicUsize,
    /// The layer plays its source backwards (frame 47 at time 0).
    reverse: bool,
    /// A cut before this source frame ([`frame_cut`]).
    cut: Option<i64>,
    /// The frames are [`frame_split`]'s and these the drawings (with regions).
    split: Option<DrawingsState>,
}

impl Host {
    fn at(t: f64) -> Host {
        Host { t, motion: None, self_at: AtomicUsize::new(0), reverse: false, cut: None, split: None }
    }
    fn frame(&self, k: i64) -> Image {
        if self.split.is_some() { frame_split(k) } else { frame_cut(k, self.cut) }
    }
}

impl EffectHost for Host {
    fn layer(&self, _: u64, _: bool) -> Option<LayerPixels> {
        None
    }
    fn audio(&self, _: u64, _: f64, _: usize, _: u32) -> Option<Vec<f32>> {
        None
    }
    fn self_at(&self, t: f64, _: usize) -> Option<Buf> {
        self.self_at.fetch_add(1, Ordering::SeqCst);
        Some(Buf { img: self.frame((t * FPS).floor() as i64), offset: [0.0; 2], scale: 1.0, draw_scale: 1.0 })
    }
    fn source_position(&self, lt: f64) -> Option<SourcePos> {
        let frame = if self.reverse { 47.0 - lt * FPS } else { lt * FPS };
        Some(SourcePos { frame, rate: FPS, frames: 48, id: 0x1370, precomp: false })
    }
    fn self_frame(&self, k: i64, _: usize) -> Option<Buf> {
        Some(Buf { img: self.frame(k), offset: [0.0; 2], scale: 1.0, draw_scale: 1.0 })
    }
    fn drawings(&self) -> DrawingsState {
        self.split.clone().unwrap_or(DrawingsState::EveryFrame)
    }
    fn flow_pixels(&self, k: i64) -> Option<Arc<Image>> {
        Some(Arc::new(self.frame(k)))
    }
    fn layer_time(&self) -> Option<(f64, f64)> {
        Some((self.t, FPS))
    }
    fn flow_layer(&self, id: u64, lt: f64, w: u32, h: u32) -> Option<(Arc<Image>, [f64; 2])> {
        assert_eq!((w, h), (W, H), "the working size");
        if id != FLOW_OUT {
            return None;
        }
        // The other layer: this source under a Flow Retime showing its flow.
        let out = run(&Host::at(lt), &[("show", Value::Enum(crate::flow_retime::SHOW_FLOW))]);
        Some((Arc::new(out.img), [W as f64, H as f64]))
    }
    fn flow_motion(&self) -> Option<Arc<MotionField>> {
        self.motion.clone()
    }
}

fn params_with(vals: &[(&str, Value)]) -> Params {
    let spec = crate::find(ID).unwrap();
    let mut pr = Params { values: spec.params.iter().map(|p| (p.id.to_string(), p.default.clone())).collect() };
    pr.values.insert("drawings".into(), Value::Enum(0));
    pr.values.insert("interp".into(), Value::Enum(crate::flow_retime::CEL_SYNTH));
    for (k, v) in vals {
        assert!(pr.values.contains_key(*k), "unknown param {k}");
        pr.values.insert(k.to_string(), v.clone());
    }
    pr
}

fn run(h: &Host, vals: &[(&str, Value)]) -> Buf {
    let mut all: Vec<(&str, Value)> = vec![("drawings", Value::Enum(0)), ("interp", Value::Enum(crate::flow_retime::CEL_SYNTH))];
    all.extend(vals.iter().cloned());
    run_fx(ID, &all, Image::filled(W, H, [0.0; 4]), h.t, EffectEnv { host: Some(h), frame_rate: FPS, ..Default::default() })
}

fn motion_at(t: f64, vals: &[(&str, Value)]) -> Option<MotionField> {
    motion_of(&Host::at(t), vals)
}

fn motion_of(h: &Host, vals: &[(&str, Value)]) -> Option<MotionField> {
    let t = h.t;
    let s = settings(&params_with(vals));
    motion_field(h, &s, &DrawingsState::EveryFrame, t, FPS, &*flow_lib::estimator())
}

/// The mean vector over the grid's interior (16 px in from the edges).
fn interior_mean(m: &Motion) -> [f32; 2] {
    let (mut s, mut n) = ([0.0f32; 2], 0.0f32);
    for y in 16..m.h - 16 {
        for x in 16..m.w - 16 {
            let v = m.v[y * m.w + x];
            s = [s[0] + v[0], s[1] + v[1]];
            n += 1.0;
        }
    }
    [s[0] / n, s[1] / n]
}

fn near(v: [f32; 2], want: [f32; 2], tol: f32) -> bool {
    (v[0] - want[0]).abs() <= tol && (v[1] - want[1]).abs() <= tol
}

const MID: f64 = 10.5 / FPS;

/// Item 1: a constant-speed pan's motion is its velocity per comp frame, between drawings and on
/// a whole frame; Speed 50 % halves it, playing backwards reverses it; a hold (past the end, Speed 0) has
/// none; Hold / Neural have none.
#[test]
fn the_motion_of_a_pan_is_its_velocity_per_comp_frame() {
    let _t = crate::flow_lib::tests::turn();
    for t in [MID, 10.0 / FPS, 10.25 / FPS] {
        let m = motion_at(t, &[]).unwrap();
        assert_eq!((m.grid.w, m.grid.h, m.layer), (W as usize, H as usize, [W as f64, H as f64]));
        let v = interior_mean(&m.grid);
        assert!(near(v, [PAN, 0.0], 0.15), "at {t}: {v:?}");
    }
    let speed = |pct: f64| [("time", Value::Enum(1)), ("speed", Value::Scalar(pct))];
    let half = interior_mean(&motion_at(MID, &speed(50.0)).unwrap().grid);
    assert!(near(half, [PAN / 2.0, 0.0], 0.1), "Speed 50 %: {half:?}");
    let back = interior_mean(&motion_of(&Host { reverse: true, ..Host::at(MID) }, &[]).unwrap().grid);
    assert!(near(back, [-PAN, 0.0], 0.15), "played backwards: {back:?}");
    assert!(motion_at(MID, &speed(0.0)).is_none(), "Speed 0 holds");
    assert!(motion_at(60.0 / FPS, &[]).is_none(), "past the end the last frame holds");
    assert!(motion_at(MID, &[("interp", Value::Enum(0))]).is_none());
    assert!(motion_at(MID, &[("interp", Value::Enum(crate::flow_retime::NEURAL))]).is_none());
}

/// A drawing whose next pair is a cut (Hold at Cuts) moves as it came in,
/// instead of standing sharp between blurred frames; the cut pair's in-between holds (no motion),
/// and the new shot's first drawing moves into its next pair.
#[test]
fn a_drawing_before_a_cut_moves_as_it_came_in() {
    let _t = crate::flow_lib::tests::turn();
    let cut = |t: f64| Host { cut: Some(11), ..Host::at(t) };
    let guard = [("holdAtCuts", Value::Enum(1))];
    let before = motion_of(&cut(10.0 / FPS), &guard).expect("the drawing before the cut moves");
    let v = interior_mean(&before.grid);
    assert!(near(v, [PAN, 0.0], 0.15), "the last drawing of the shot: {v:?}");
    assert!(motion_of(&cut(MID), &guard).is_none(), "the cut pair holds");
    let after = interior_mean(&motion_of(&cut(11.0 / FPS), &guard).expect("the new shot moves").grid);
    assert!(near(after, [PAN, 0.0], 0.15), "the first drawing of the next shot: {after:?}");
}

/// Item 3: Motion Blur's params change the settings (and so every key made from them) only when
/// it is on; an instance saved before them renders as one with it off; on, the frame blurs.
#[test]
fn the_motion_blur_params_move_the_keys_only_when_on() {
    let _t = crate::flow_lib::tests::turn();
    let spec = crate::find(ID).unwrap();
    for id in [ON, SHUTTER, PHASE, MAX_SAMPLES] {
        assert!(spec.params.iter().any(|p| p.id == id), "{id}");
    }
    let off = |sh: f64| settings(&params_with(&[(SHUTTER, Value::Scalar(sh)), (PHASE, Value::Scalar(sh / 3.0)), (MAX_SAMPLES, Value::Scalar(4.0))]));
    assert_eq!(off(90.0), off(300.0));
    assert_eq!(off(90.0).motion_blur, None);
    let mut old = params_with(&[]);
    for id in [ON, SHUTTER, PHASE, MAX_SAMPLES] {
        old.values.remove(id);
    }
    assert_eq!(settings(&old), off(45.0));
    let on = |sh: f64| settings(&params_with(&[(ON, Value::Bool(true)), (SHUTTER, Value::Scalar(sh))]));
    assert_ne!(on(90.0), on(300.0));
    assert_eq!(on(180.0).motion_blur, Some(effectcraft_flow::VblurOpts { shutter: 180.0, phase: -90.0, max_samples: 32 }));
    assert!(blurs(&on(180.0)) && !blurs(&off(180.0)));
    // Neural / Hold never blur (the header notes it).
    assert!(!blurs(&settings(&params_with(&[(ON, Value::Bool(true)), ("interp", Value::Enum(crate::flow_retime::NEURAL))]))));
    assert!(crate::flow_retime::NOTES.iter().any(|n| n.id == NEEDS_FLOW_NOTE));
    // Off: the frame as before; on: blurred along the pan.
    let h = Host::at(MID);
    let plain = run(&h, &[]);
    assert_eq!(run(&h, &[(SHUTTER, Value::Scalar(300.0))]).img, plain.img);
    let blurred = run(&h, &[(ON, Value::Bool(true)), (SHUTTER, Value::Scalar(360.0))]);
    assert_ne!(blurred.img, plain.img);
    // Exactly the shown frame blurred along its motion (the CPU estimator here).
    let m = motion_at(MID, &[]).unwrap();
    let want = effectcraft_flow::vblur(&plain.img, &m.on(&plain), &effectcraft_flow::VblurOpts { shutter: 360.0, phase: -90.0, max_samples: 32 });
    assert_eq!(blurred.img, want);
}

/// Item 5: Show ▸ Flow of a pan gives its velocity in R / G (layer pixels per comp frame), the
/// confidence in B, A = 1; a layer whose Vectors In reads that image renders the same Cel Synth
/// as with the computed flow.
#[test]
fn show_flow_gives_the_velocity_and_vectors_in_reads_it_back() {
    let _t = crate::flow_lib::tests::turn();
    let h = Host::at(MID);
    let out = run(&h, &[("show", Value::Enum(crate::flow_retime::SHOW_FLOW))]);
    assert_eq!((out.img.width, out.img.height), (W, H));
    let (mut s, mut n) = ([0.0f32; 4], 0.0f32);
    for y in 16..(H as i64 - 16) {
        for x in 16..(W as i64 - 16) {
            let p = out.img.get(x, y);
            for c in 0..4 {
                s[c] += p[c];
            }
            n += 1.0;
        }
    }
    let mean = s.map(|v| v / n);
    assert!(near([mean[0], mean[1]], [PAN, 0.0], 0.15), "{mean:?}");
    assert!(mean[2] > 0.5 && mean[2] <= 1.0 && mean[3] == 1.0, "{mean:?}");
    // Read back through Vectors In.
    let computed = run(&h, &[]);
    let read = run(&h, &[(crate::flow_layers::VECTORS_IN, Value::Layer(Some(FLOW_OUT)))]);
    let mut worst = 0.0f32;
    for y in 16..(H as i64 - 16) {
        for x in 16..(W as i64 - 16) {
            let (a, b) = (computed.img.get(x, y), read.img.get(x, y));
            worst = (0..4).map(|c| (a[c] - b[c]).abs()).fold(worst, f32::max);
        }
    }
    assert!(worst <= 1.0 / 255.0, "Vectors In from Show ▸ Flow vs the computed flow: {worst}");
}

/// Item 6: Pixel Motion Blur after a flow-mode Flow Retime blurs its input along the host's
/// motion in one pass (no frame read at another time); without it, upstream's synthesis reads
/// its neighbours.
#[test]
fn pixel_motion_blur_takes_the_flow_motion_fast_path() {
    let _t = crate::flow_lib::tests::turn();
    let mut m = Motion::zero(W as usize, H as usize);
    m.v.iter_mut().for_each(|v| *v = [8.0, 0.0]);
    let field = MotionField { grid: m, layer: [W as f64, H as f64] };
    let h = Host { motion: Some(Arc::new(field.clone())), ..Host::at(MID) };
    let input = frame(10);
    let before = fast_paths();
    let pmb = |h: &Host| {
        run_fx(
            "ec.time.pixelmotionblur",
            &[("shutterControl", Value::Enum(1)), ("shutterAngle", Value::Scalar(180.0))],
            input.clone(),
            h.t,
            EffectEnv { host: Some(h), frame_rate: FPS, ..Default::default() },
        )
    };
    let got = pmb(&h);
    assert_eq!(fast_paths(), before + 1);
    assert_eq!(h.self_at.load(Ordering::SeqCst), 0, "no other time read");
    let want = effectcraft_flow::vblur(&input, &field.grid, &effectcraft_flow::VblurOpts { shutter: 180.0, phase: -90.0, max_samples: 16 });
    assert_eq!(got.img, want);
    // A held frame: sharp.
    let held = Host { motion: Some(Arc::new(MotionField::none())), ..Host::at(MID) };
    assert_eq!(pmb(&held).img, input);
    // No Flow Retime in a flow mode: the neighbours are read.
    let plain = Host::at(MID);
    pmb(&plain);
    assert!(plain.self_at.load(Ordering::SeqCst) > 0);
    assert_eq!(fast_paths(), before + 2);
}

/// [`frame_split`]'s regions: the left half (the background, on 1's, a Camera
/// region) and the right half (the character on 2's; `keep`: a Drawn region whose camera stands
/// still, so Keep drawn feel holds its drawing in place), feathered over the middle quarter.
fn split_drawings(keep: bool) -> DrawingsState {
    use effectcraft_flow::{Region, RegionMask, Role};
    let mask = |w: [u8; 4]| RegionMask { cols: 4, rows: 1, weights: w.to_vec() };
    let still = if keep { vec![[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]; 48] } else { vec![] };
    let regions = vec![
        Region { from: 0, to: 47, mask: mask([255, 255, 0, 0]), kept: (0..48).collect(), role: Role::Camera, ..Region::default() },
        Region { from: 0, to: 47, mask: mask([0, 0, 255, 255]), kept: (0..48).step_by(2).collect(), role: Role::Drawn, camera: still },
    ];
    let d = crate::flow_retime::Drawings::new((0..48).collect(), 1).with_regions(regions);
    assert!(d.regions.iter().all(effectcraft_flow::Region::valid));
    DrawingsState::Ready(Arc::new(d))
}

fn split_host(frame: f64, keep: bool) -> Host {
    Host { split: Some(split_drawings(keep)), ..Host::at(frame / FPS) }
}

const PER_REGION: (&str, Value) = ("drawings", Value::Enum(crate::flow_retime::DRAWINGS_PER_REGION));
const KEEP: (&str, Value) = ("timing", Value::Enum(crate::flow_retime::TIMING_KEEP));
const BLUR: [(&str, Value); 2] = [(ON, Value::Bool(true)), (SHUTTER, Value::Scalar(360.0))];

/// The right half's interior: wholly the character's region (its mask is 1 from x = 80 on).
fn right_interior() -> impl Iterator<Item = (i64, i64)> {
    (16..(H as i64 - 16)).flat_map(|y| (88..(W as i64 - 6)).map(move |x| (x, y)))
}

/// The mean absolute difference of `a` and `b` (colour) over `px`.
fn mean_diff(a: &Image, b: &Image, px: impl Iterator<Item = (i64, i64)>) -> f32 {
    let (mut s, mut n) = (0.0f32, 0.0f32);
    for (x, y) in px {
        let (p, q) = (a.get(x, y), b.get(x, y));
        s += (0..3).map(|c| (p[c] - q[c]).abs()).sum::<f32>();
        n += 3.0;
    }
    s / n
}

/// Keep drawn feel with Motion Blur: the held character (on 2's, its camera
/// still) is the held drawing as Keep shows it without blur, the same on the frame before its next
/// drawing as after the one before (no smear by the whole frame's pair where its pose changes);
/// the background (a Camera region) is blurred along its own pair.
#[test]
fn keep_motion_blur_leaves_the_held_drawing_sharp() {
    let _t = crate::flow_lib::tests::turn();
    let mut on = vec![PER_REGION, KEEP];
    on.extend(BLUR);
    let mut held = vec![];
    for f in [10.5, 11.5] {
        let h = split_host(f, true);
        let plain = run(&h, &[PER_REGION, KEEP]);
        let blurred = run(&h, &on);
        for (x, y) in right_interior() {
            assert_eq!(blurred.img.get(x, y), plain.img.get(x, y), "at {f}: the held character at ({x}, {y})");
        }
        let left = (16..(H as i64 - 16)).flat_map(|y| (8..40).map(move |x| (x, y)));
        assert!(mean_diff(&blurred.img, &plain.img, left) > 0.005, "at {f}: the background is blurred");
        held.push(right_interior().map(|(x, y)| blurred.img.get(x, y)).collect::<Vec<_>>());
    }
    assert_eq!(held[0], held[1], "the held drawing on both sides of the pose change");
}

/// Per region with Motion Blur: each region's in-between is blurred along
/// its own pair. Along its pair of drawings the character on 2's moves [`PAN`] px per comp frame
/// on every frame, while the whole frame's pairs see it still and then jump 2 × [`PAN`]: its blur
/// is about the same on both frames, not none and then a smear.
#[test]
fn per_region_motion_blur_follows_each_regions_own_pairs() {
    let _t = crate::flow_lib::tests::turn();
    let est = flow_lib::estimator();
    let s = settings(&params_with(&[PER_REGION, (ON, Value::Bool(true))]));
    let right_mean = |m: &MotionField| {
        let g = &m.grid;
        let (mut v, mut n) = ([0.0f32; 2], 0.0f32);
        for (x, y) in right_interior() {
            let q = g.v[y as usize * g.w + x as usize];
            v = [v[0] + q[0], v[1] + q[1]];
            n += 1.0;
        }
        [v[0] / n, v[1] / n]
    };
    let mut amount = vec![];
    for (f, whole) in [(10.5, 0.0), (11.5, 2.0 * PAN)] {
        let h = split_host(f, false);
        let d = h.drawings();
        let own = right_mean(&region_motion(&h, &s, &d, 1, h.t, FPS, &*est).expect("the character moves"));
        assert!(near(own, [PAN, 0.0], 0.5), "at {f}: the character along its own pair: {own:?}");
        let back = interior_mean(&region_motion(&h, &s, &d, 0, h.t, FPS, &*est).expect("the background moves").grid);
        assert!(back[0] > 0.0, "at {f}: the background: {back:?}");
        let frame = right_mean(&motion_field(&h, &s, &d, h.t, FPS, &*est).expect("the whole frame's pair"));
        assert!(near(frame, [whole, 0.0], 0.75), "at {f}: the whole frame's pair: {frame:?}");
        let mut on = vec![PER_REGION];
        on.extend(BLUR);
        let (plain, blurred) = (run(&h, &[PER_REGION]), run(&h, &on));
        amount.push(mean_diff(&blurred.img, &plain.img, right_interior()));
    }
    assert!(amount[0] > 0.002 && amount[1] > 0.002, "both frames blurred: {amount:?}");
    let ratio = amount[0] / amount[1];
    assert!((0.5..2.0).contains(&ratio), "the same blur on both frames: {amount:?}");
}

/// The mean of `f`'s vector over `px` (a W × H grid or image).
fn mean_over(px: impl Iterator<Item = (i64, i64)>, f: impl Fn(usize) -> [f32; 2]) -> [f32; 2] {
    let (mut v, mut n) = ([0.0f32; 2], 0.0f32);
    for (x, y) in px {
        let q = f(y as usize * W as usize + x as usize);
        v = [v[0] + q[0], v[1] + q[1]];
        n += 1.0;
    }
    [v[0] / n, v[1] / n]
}

/// The left half's interior: wholly the background's region (its mask is 1 up to x = 48).
fn left_interior() -> impl Iterator<Item = (i64, i64)> {
    (16..(H as i64 - 16)).flat_map(|y| (8..40).map(move |x| (x, y)))
}

/// Pixel Motion Blur's fast path (`flow_motion` answers [`frame_motion`])
/// and Show ▸ Flow follow each region's drawings. Keep drawn feel: the held character has no
/// motion, also at 11.5 where the whole frame's pair is its pose change (2 × [`PAN`] there), and
/// the background moves along its own pair; Per region: the character moves along its own pair of
/// drawings ([`PAN`] per comp frame) on both frames, not none and then 2 × [`PAN`].
#[test]
fn the_fast_path_and_show_flow_follow_each_regions_drawings() {
    let _t = crate::flow_lib::tests::turn();
    let est = flow_lib::estimator();
    let show = ("show", Value::Enum(crate::flow_retime::SHOW_FLOW));
    for f in [10.5, 11.5] {
        for (keep, want) in [(true, 0.0), (false, PAN)] {
            let h = split_host(f, keep);
            let mut vals = vec![PER_REGION];
            if keep {
                vals.push(KEEP);
            }
            let s = settings(&params_with(&vals));
            let m = frame_motion(&h, &s, &h.drawings(), h.t, FPS, &*est).expect("the background moves");
            assert_eq!((m.grid.w, m.grid.h), (W as usize, H as usize));
            let (right, left) = (mean_over(right_interior(), |i| m.grid.v[i]), mean_over(left_interior(), |i| m.grid.v[i]));
            assert!(near(right, [want, 0.0], if keep { 1e-6 } else { 0.5 }), "keep {keep} at {f}: the character {right:?}");
            assert!(near(left, [PAN, 0.0], 0.5), "keep {keep} at {f}: the background {left:?}");
            vals.push(show.clone());
            let view = run(&h, &vals).img;
            let rgb = |i: usize| [view.data[i][0], view.data[i][1]];
            let (right, left) = (mean_over(right_interior(), rgb), mean_over(left_interior(), rgb));
            assert!(near(right, [want, 0.0], if keep { 1e-6 } else { 0.5 }), "keep {keep} at {f}: Show ▸ Flow of the character {right:?}");
            assert!(near(left, [PAN, 0.0], 0.5), "keep {keep} at {f}: Show ▸ Flow of the background {left:?}");
        }
    }
    // Smooth / no regions: the whole frame's field, as before.
    let h = Host::at(MID);
    let s = settings(&params_with(&[]));
    assert_eq!(frame_motion(&h, &s, &DrawingsState::EveryFrame, h.t, FPS, &*est), motion_field(&h, &s, &DrawingsState::EveryFrame, h.t, FPS, &*est));
}
