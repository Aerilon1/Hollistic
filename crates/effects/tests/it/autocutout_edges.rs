//! Remove Background's Edge Mode in the render:
//! the per-shot detector, Hard edges on the drawn line, the soft alphas (only in the band, made
//! by a final render, missing ones stopping it), Reduce Chatter, the Refine Edge strokes.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use effectcraft_effects::autocutout::edges::{self as ed, Mode, SoftAlpha, SoftReq, Why};
use effectcraft_effects::autocutout::{self as ac, Anchor, CutoutData, CutoutFrame, CutoutReq, Mask, Object, Override, OverrideKind, Prompt, Status};
use effectcraft_effects::source_frame::SourceFrame;
use effectcraft_effects::{Buf, EffectCtx, EffectEnv, EffectHost, LayerPixels, Params};
use effectcraft_keyframe::Value;
use effectcraft_raster::Image;
use effectcraft_track::cutout::overrides::Duration;

const W: u32 = 160;
const H: u32 = 120;
const R: f64 = 35.0;
const C: [f64; 2] = [80.0, 60.0];

/// A cel (the animation_twos style): a skin disc with a 3 px ink outline centred on radius [`R`] over
/// sky, antialiased.
fn cel() -> Image {
    let (line, skin, sky) = ([0.13f32, 0.11, 0.18], [0.96f32, 0.84, 0.73], [0.59f32, 0.78, 0.94]);
    let mut img = Image::new(W, H);
    for y in 0..H as usize {
        for x in 0..W as usize {
            let mut acc = [0.0f32; 3];
            for sy in 0..4 {
                for sx in 0..4 {
                    let (px, py) = (x as f64 + (sx as f64 + 0.5) / 4.0, y as f64 + (sy as f64 + 0.5) / 4.0);
                    let r = (px - C[0]).hypot(py - C[1]);
                    let c = if (r - R).abs() <= 1.5 {
                        line
                    } else if r < R {
                        skin
                    } else {
                        sky
                    };
                    for k in 0..3 {
                        acc[k] += c[k] / 16.0;
                    }
                }
            }
            img.data[y * W as usize + x] = [acc[0], acc[1], acc[2], 1.0];
        }
    }
    img
}

/// Live action stand-in: a soft gradient with film-grain-like noise.
fn noisy() -> Image {
    let mut img = Image::new(W, H);
    for (i, px) in img.data.iter_mut().enumerate() {
        let (x, y) = (i % W as usize, i / W as usize);
        let n = ((i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 40) as f32 / (1u64 << 24) as f32 - 0.5;
        let g = 0.3 + 0.4 * x as f32 / W as f32 + 0.1 * y as f32 / H as f32;
        *px = [(g + 0.15 * n).clamp(0.0, 1.0), (g * 0.9 + 0.12 * n).clamp(0.0, 1.0), (g * 0.7 + 0.1 * n).clamp(0.0, 1.0), 1.0];
    }
    img
}

/// The model's mask (half resolution): the disc `off` px (layer) too large, with a soft edge.
fn disc_mask(off: f64) -> Arc<Mask> {
    let (w, h) = (W as usize / 2, H as usize / 2);
    let matte = (0..w * h)
        .map(|i| {
            let (x, y) = ((i % w) as f64 * 2.0 + 1.0, (i / w) as f64 * 2.0 + 1.0);
            let r = (x - C[0]).hypot(y - C[1]);
            (((R + off - r) / 3.0 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8
        })
        .collect();
    Arc::new(Mask { w, h, matte, refine: vec![0; w * h], ..Default::default() })
}

struct Host {
    index: i64,
    stamp: u64,
    pixels: Image,
    mask: Arc<Mask>,
    matting: bool,
    final_render: bool,
    soft: Mutex<HashMap<u64, Arc<SoftAlpha>>>,
    refined: AtomicUsize,
    failed: Mutex<Vec<String>>,
    provisional: AtomicUsize,
    /// The working space is linear.
    linear: bool,
    /// The working space (`None`: unmanaged).
    space: Option<effectcraft_color::ColorSpace>,
    /// What the matting network was given: the frame and the trimap.
    refine_input: Mutex<Vec<(Vec<[f32; 4]>, Vec<u8>)>>,
    /// What the stand-in matting model gives the unknown band: `None` fails.
    model: Option<fn(usize, usize) -> u8>,
}

impl Host {
    fn new(stamp: u64, pixels: Image) -> Host {
        Host {
            index: 5,
            stamp,
            pixels,
            mask: disc_mask(2.5),
            matting: true,
            final_render: false,
            soft: Mutex::default(),
            refined: AtomicUsize::new(0),
            failed: Mutex::default(),
            provisional: AtomicUsize::new(0),
            linear: false,
            space: None,
            refine_input: Mutex::default(),
            model: Some(hair),
        }
    }
}

/// A hair-like fractional pattern.
fn hair(x: usize, y: usize) -> u8 {
    (40 + (x * 37 + y * 11) % 170) as u8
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
            frame: self.stamp ^ (index as u64),
            size: (W, H),
            comp: false,
            frames: 100,
            linear: self.linear,
            space: self.space,
        })
    }
    fn source_pixels(&self, _: i64) -> Option<Arc<Image>> {
        Some(Arc::new(self.pixels.clone()))
    }
    fn cutout_mask(&self, _: &CutoutReq) -> CutoutFrame {
        CutoutFrame::Ready(self.mask.clone())
    }
    fn final_render(&self) -> bool {
        self.final_render
    }
    fn ai_step_failed(&self, why: &str) {
        self.failed.lock().unwrap().push(why.to_string());
    }
    fn provisional(&self) {
        self.provisional.fetch_add(1, Ordering::SeqCst);
    }
    fn matte_installed(&self, _: &str) -> bool {
        self.matting
    }
    fn cutout_soft(&self, key: u64) -> Option<Arc<SoftAlpha>> {
        self.soft.lock().unwrap().get(&key).cloned()
    }
    fn cutout_refine(&self, r: &SoftReq) -> Result<Arc<SoftAlpha>, String> {
        let model = self.model.ok_or("the matting model isn't installed")?;
        self.refine_input.lock().unwrap().push((r.frame.data.clone(), r.trimap.to_vec()));
        assert_eq!((r.w, r.h, r.frame.width as usize), (W as usize, H as usize, W as usize), "full resolution");
        let data = r.trimap.iter().enumerate().map(|(i, t)| if *t == 128 { model(i % r.w, i / r.w) } else { *t }).collect();
        let a = Arc::new(SoftAlpha { w: r.w, h: r.h, data });
        self.soft.lock().unwrap().insert(r.key, a.clone());
        self.refined.fetch_add(1, Ordering::SeqCst);
        Ok(a)
    }
}

fn data(overrides: Vec<Override>) -> String {
    CutoutData {
        objects: vec![Object { id: 1, ..Default::default() }],
        anchors: vec![Anchor { frame: 0, object: 1, points: vec![Prompt { x: 80.0, y: 60.0, positive: true }], ..Default::default() }],
        overrides,
        span: Some([0, 20]),
        ..Default::default()
    }
    .to_json()
}

fn params(mode: u32, json: String, more: &[(&str, Value)]) -> Params {
    let spec = effectcraft_effects::find(ac::ID).unwrap();
    let mut p = Params { values: spec.params.iter().map(|p| (p.id.to_string(), effectcraft_effects::default_value(p, [W as f64, H as f64]))).collect() };
    p.values.insert(ac::DATA.into(), Value::Str(json));
    p.values.insert("edgeMode".into(), Value::Enum(mode));
    for (k, v) in more {
        p.values.insert((*k).into(), v.clone());
    }
    p
}

fn render_at(host: &Host, p: &Params, seed: u32, scale: f64) -> Image {
    let spec = effectcraft_effects::find(ac::ID).unwrap();
    let (bw, bh) = ((W as f64 * scale) as u32, (H as f64 * scale) as u32);
    let mut input = Image::new(bw, bh);
    for (i, px) in input.data.iter_mut().enumerate() {
        let (x, y) = ((i % bw as usize) as f64 / scale, (i / bw as usize) as f64 / scale);
        *px = host.pixels.data[(y as usize).min(H as usize - 1) * W as usize + (x as usize).min(W as usize - 1)];
    }
    let ctx = EffectCtx {
        params: p,
        time: 0.0,
        layer_size: [W as f64, H as f64],
        seed,
        adjustment: false,
        env: EffectEnv { host: Some(host), frame_rate: 24.0, ..Default::default() },
    };
    effectcraft_effects::apply(spec, &ctx, Buf { img: input, offset: [0.0; 2], scale, draw_scale: 1.0 }).img
}

fn render(host: &Host, p: &Params, seed: u32) -> Image {
    render_at(host, p, seed, 1.0)
}

fn alpha(img: &Image) -> Vec<f32> {
    img.data.iter().map(|p| p[3]).collect()
}

/// The mean distance of the alpha's 0.5 edge (along rows) from the line's centre circle.
fn edge_distance(a: &[f32]) -> f64 {
    let (w, h) = (W as usize, H as usize);
    let (mut s, mut n) = (0.0, 0.0);
    for y in 0..h {
        for x in 0..w - 1 {
            let (p, q) = (a[y * w + x], a[y * w + x + 1]);
            if (p >= 0.5) != (q >= 0.5) {
                let t = f64::from((0.5 - p) / (q - p)).clamp(0.0, 1.0);
                s += ((x as f64 + 0.5 + t - C[0]).hypot(y as f64 + 0.5 - C[1]) - R).abs();
                n += 1.0;
            }
        }
    }
    assert!(n > 10.0);
    s / n
}

fn band_dist(i: usize) -> f64 {
    let (x, y) = ((i % W as usize) as f64 + 0.5, (i / W as usize) as f64 + 0.5);
    ((x - C[0]).hypot(y - C[1]) - R).abs()
}

/// Item 1: the popups are append-only and the edge params are the spec's.
#[test]
fn autocutout_edge_mode_popup_is_append_only() {
    assert_eq!(ed::EDGE_MODES, ["Auto", "Hard", "Soft", "Plain"]);
    assert_eq!(ac::QUALITIES, ["Best (Base+)", "Fast (Tiny)"]);
    let spec = effectcraft_effects::find(ac::ID).unwrap();
    for id in ["edgeMode", "edgeWidth", "chatter", "motionBlur", "decontaminate"] {
        assert!(spec.params.iter().any(|p| p.id == id), "{id}");
    }
    let s = ed::settings(&params(0, String::new(), &[]));
    assert_eq!((s.pick, s.width, s.chatter, s.motion_blur, s.decontaminate), (None, 6.0, 30.0, false, true));
}

/// Item 2: a cel shot is Hard, a live-action-like one Soft (Plain without the matting model);
/// the verdict comes from the source frames, so the preview resolution doesn't change it.
#[test]
fn autocutout_auto_picks_hard_for_animation_and_soft_for_live_action() {
    let v = ed::verdict_of(&[Arc::new(cel())]).unwrap();
    assert!(v.animation(), "{v:?}");
    let n = ed::verdict_of(&[Arc::new(noisy())]).unwrap();
    assert!(!n.animation(), "{n:?}");
    assert_eq!(ed::detect_frames([0, 20]), vec![0, 5, 10, 15, 20]);
    assert_eq!(ed::detect_frames([7, 7]), vec![7]);
    // Through the render, at two preview resolutions.
    let animation = Host::new(15_501, cel());
    render(&animation, &params(0, data(vec![]), &[]), 15_501);
    let full = ac::edges::last_resolved(15_501).unwrap();
    assert_eq!((full.mode, full.auto), (Mode::Hard, true));
    assert!(matches!(full.why, Why::Animation(_)));
    assert_eq!(full.line(), "Edges: Hard — looks like animation");
    assert_eq!(full.auto_text(), "Auto: Hard (animation)");
    ed::purge_verdicts();
    render_at(&animation, &params(0, data(vec![]), &[]), 15_501, 0.5);
    assert_eq!(ac::edges::last_resolved(15_501), Some(full), "the same at half resolution");
    let mut live = Host::new(15_502, noisy());
    render(&live, &params(0, data(vec![]), &[]), 15_502);
    assert_eq!(ac::edges::last_resolved(15_502).map(|r| r.mode), Some(Mode::Soft));
    live.matting = false;
    ed::purge_verdicts();
    render(&live, &params(0, data(vec![]), &[]), 15_502);
    let r = ac::edges::last_resolved(15_502).unwrap();
    assert_eq!(r.mode, Mode::Plain);
    assert!(r.line().contains("isn't installed"), "{}", r.line());
    // Chosen by hand: no detector.
    render(&live, &params(1, data(vec![]), &[]), 15_502);
    assert_eq!(ac::edges::last_resolved(15_502).map(|r| (r.mode, r.auto)), Some((Mode::Hard, false)));
}

/// Item 3: through the effect (the real line map), the Hard edge lies on the drawn line where the
/// plain guided upsample is off by ≥ 2 px.
#[test]
fn autocutout_hard_edges_land_on_the_ink_line() {
    let host = Host::new(15_503, cel());
    let plain = alpha(&render(&host, &params(3, data(vec![]), &[("chatter", Value::Scalar(0.0))]), 15_503));
    let hard = alpha(&render(&host, &params(1, data(vec![]), &[("chatter", Value::Scalar(0.0))]), 15_503));
    let (dp, dh) = (edge_distance(&plain), edge_distance(&hard));
    assert!(dp >= 2.0, "plain {dp}");
    assert!(dh <= 1.0, "hard {dh} (plain {dp})");
}

/// Item 5: a final render refines the hair-like edge: fractional alpha in the band, none outside;
/// the preview shows the Hard edge with "Refining edges…" until it is made; Reduce Chatter 0 vs
/// 100 changes only the band; a soft alpha that can't be made stops a final render naming the step.
#[test]
fn autocutout_soft_edges_are_fractional_only_in_the_band() {
    let mut host = Host::new(15_504, noisy());
    host.mask = disc_mask(0.0);
    let p = params(2, data(vec![]), &[("decontaminate", Value::Bool(false))]);
    // Preview first: the Hard edge, provisional, Refining.
    render(&host, &p, 15_504);
    assert_eq!(ac::last_status(15_504), Some(Status::RefiningEdges));
    assert!(host.provisional.load(Ordering::SeqCst) > 0);
    assert_eq!(host.refined.load(Ordering::SeqCst), 0, "a preview never runs the model");
    // A final render makes it.
    host.final_render = true;
    let a = alpha(&render(&host, &p, 15_504));
    assert_eq!(host.refined.load(Ordering::SeqCst), 1);
    assert_eq!(ac::last_status(15_504), Some(Status::Ready));
    let width = 6.0;
    let mut fractional = 0;
    for (i, v) in a.iter().enumerate() {
        if band_dist(i) > width + 1.5 {
            assert!(*v == 0.0 || *v == 1.0, "pixel {i} outside the band: {v}");
        } else if *v > 0.02 && *v < 0.98 {
            fractional += 1;
        }
    }
    assert!(fractional > 200, "fractional pixels in the band: {fractional}");
    // Now kept: a preview takes it.
    host.final_render = false;
    let again = alpha(&render(&host, &p, 15_504));
    assert_eq!(again, a);
    // Chatter: the neighbours' soft alphas (another stand-in) pull only the band.
    let p0 = params(2, data(vec![]), &[("decontaminate", Value::Bool(false)), ("chatter", Value::Scalar(0.0))]);
    let p100 = params(2, data(vec![]), &[("decontaminate", Value::Bool(false)), ("chatter", Value::Scalar(100.0))]);
    host.final_render = true;
    for f in [4, 6] {
        let mut h2 = Host::new(15_504, noisy());
        h2.index = f;
        h2.mask = disc_mask(0.0);
        h2.final_render = true;
        h2.model = Some(|_, _| 255);
        h2.soft = Mutex::new(std::mem::take(&mut *host.soft.lock().unwrap()));
        render(&h2, &p0, 15_505);
        render(&h2, &p100, 15_505);
        *host.soft.lock().unwrap() = std::mem::take(&mut *h2.soft.lock().unwrap());
    }
    let a0 = alpha(&render(&host, &p0, 15_505));
    let a100 = alpha(&render(&host, &p100, 15_505));
    let mut moved = 0;
    for i in 0..a0.len() {
        if band_dist(i) > width + 1.5 {
            assert_eq!(a0[i], a100[i], "outside the band");
        } else if (a0[i] - a100[i]).abs() > 0.01 {
            moved += 1;
        }
    }
    assert!(moved > 50, "chatter moved the band: {moved}");
    // No model: a final render reports the step.
    let mut none = Host::new(15_506, noisy());
    none.final_render = true;
    none.model = None;
    render(&none, &p, 15_506);
    let failed = none.failed.lock().unwrap().clone();
    assert!(failed.iter().any(|f| f.contains("refining the edges of source frame 5") && f.contains("matting model")), "{failed:?}");
    // And a preview without the model installed says so.
    let mut no_model = Host::new(15_507, noisy());
    no_model.matting = false;
    render(&no_model, &p, 15_507);
    assert_eq!(ac::last_status(15_507), Some(Status::NeedsMattingModel));
}

/// Item 6: a Refine Edge stroke on a Hard shot gives fractional alpha only inside the stroke.
#[test]
fn autocutout_a_refine_stroke_on_a_hard_shot_is_soft_only_inside_it() {
    let mut host = Host::new(15_508, cel());
    host.final_render = true;
    let stroke = Override {
        id: 1,
        object: 1,
        kind: OverrideKind::Refine,
        frame: 0,
        duration: Duration::UntilNextAnchor,
        radius: 8.0,
        points: vec![[(C[0] + R) as f32, C[1] as f32]],
        ..Default::default()
    };
    let p = params(1, data(vec![stroke]), &[("decontaminate", Value::Bool(false)), ("chatter", Value::Scalar(0.0))]);
    let a = alpha(&render(&host, &p, 15_508));
    let mut inside = 0;
    for (i, v) in a.iter().enumerate() {
        let (x, y) = ((i % W as usize) as f64 + 0.5, (i / W as usize) as f64 + 0.5);
        let d = (x - (C[0] + R)).hypot(y - C[1]);
        if d > 8.0 + 1.5 {
            assert!(*v == 0.0 || *v == 1.0, "outside the stroke at {i}: {v}");
        } else if *v > 0.02 && *v < 0.98 {
            inside += 1;
        }
    }
    assert!(inside > 50, "fractional inside the stroke: {inside}");
    assert_eq!(host.refined.load(Ordering::SeqCst), 1);
    // The refine job's capture names the key it made.
    let host2 = Host::new(15_509, cel());
    let (_, keys) = ed::refining(|| render(&host2, &p, 15_509));
    assert_eq!(keys.len(), 1);
    assert!(host2.soft.lock().unwrap().contains_key(&keys[0]));
}

/// A host whose frames are `pixels(index)`.
struct Frames {
    comp: bool,
    content: AtomicUsize,
    pixels: Box<dyn Fn(i64) -> Image + Send + Sync>,
    read: AtomicUsize,
}

impl EffectHost for Frames {
    fn layer(&self, _: u64, _: bool) -> Option<LayerPixels> {
        None
    }
    fn audio(&self, _: u64, _: f64, _: usize, _: u32) -> Option<Vec<f32>> {
        None
    }
    fn source_frame_at(&self, index: i64) -> Option<SourceFrame> {
        Some(SourceFrame { source: 0x2950, index, frame: index as u64, size: (W, H), comp: self.comp, frames: 200, linear: false, space: None })
    }
    fn source_pixels(&self, index: i64) -> Option<Arc<Image>> {
        self.read.fetch_add(1, Ordering::SeqCst);
        Some(Arc::new((self.pixels)(index)))
    }
    fn source_content(&self) -> u64 {
        self.content.load(Ordering::SeqCst) as u64
    }
}

fn anchors_at(frames: &[i64]) -> CutoutData {
    CutoutData {
        objects: vec![Object { id: 1, name: "Object 1".into(), visible: true, ..Default::default() }],
        anchors: frames
            .iter()
            .map(|f| Anchor { frame: *f, object: 1, points: vec![Prompt { x: 2.0, y: 2.0, positive: true }], ..Default::default() })
            .collect(),
        ..Default::default()
    }
}

/// Edge Mode Auto on a precomp layer: redrawing the nested comp makes the
/// detector look again; nothing else does.
#[test]
fn autocutout_a_redrawn_precomp_gets_a_new_edge_verdict() {
    let drawn = Arc::new(AtomicUsize::new(0));
    let d2 = drawn.clone();
    let host = Frames {
        comp: true,
        content: AtomicUsize::new(7),
        pixels: Box::new(move |_| if d2.load(Ordering::SeqCst) == 0 { cel() } else { noisy() }),
        read: AtomicUsize::new(0),
    };
    let d = anchors_at(&[3, 9]);
    let sf = host.source_frame_at(3).unwrap();
    assert!(ed::shot_verdict(&host, &d, &sf).unwrap().animation());
    let reads = host.read.load(Ordering::SeqCst);
    assert!(ed::shot_verdict(&host, &d, &sf).unwrap().animation());
    assert_eq!(host.read.load(Ordering::SeqCst), reads, "kept while the comp stays the same");
    drawn.store(1, Ordering::SeqCst);
    host.content.store(8, Ordering::SeqCst);
    assert!(!ed::shot_verdict(&host, &d, &sf).unwrap().animation(), "the nested comp was redrawn");
}

/// Animation Assist Auto on a clip mixing animation and live action: each anchor
/// gets its own shot's answer.
#[test]
fn autocutout_animation_assist_auto_answers_per_anchor() {
    let host = Frames { comp: false, content: AtomicUsize::new(0), pixels: Box::new(|f| if f < 50 { cel() } else { noisy() }), read: AtomicUsize::new(0) };
    assert!(ac::animation::assisted(None, &host, 10).on, "the cel shot");
    assert!(!ac::animation::assisted(None, &host, 90).on, "the live action shot");
}

/// The clip in linear light (`Image` is premultiplied: the colour changes space).
fn in_linear_light(clip: &Image) -> Image {
    let mut lin = clip.clone();
    lin.data.iter_mut().for_each(|p| {
        let a = p[3];
        p.iter_mut().take(3).for_each(|c| *c = effectcraft_color::srgb_to_linear(*c / a) * a);
    });
    lin
}

/// The clip with soft alpha (a precomp's or keyed footage's edges), premultiplied.
fn faded(clip: Image) -> Image {
    let mut out = clip;
    out.data.iter_mut().enumerate().for_each(|(i, p)| {
        let a = 0.2 + 0.8 * (i % W as usize) as f32 / W as f32;
        p.iter_mut().for_each(|c| *c *= a);
    });
    out
}

/// The same clip in an sRGB and a linear working space gets the same verdict:
/// the detector's colour distances assume encoded colour.
#[test]
fn a_linear_working_space_gets_the_same_verdict() {
    for (i, clip) in [cel(), noisy(), faded(cel()), faded(noisy())].into_iter().enumerate() {
        let srgb = Host::new(0x2954_0100 + i as u64, clip.clone());
        let mut linear = Host::new(0x2954_0200 + i as u64, in_linear_light(&clip));
        linear.linear = true;
        let a = ed::verdict_near(&srgb, &srgb.source_frame().unwrap()).unwrap();
        let b = ed::verdict_near(&linear, &linear.source_frame().unwrap()).unwrap();
        assert!((a.flat - b.flat).abs() < 0.01 && (a.lines - b.lines).abs() < 0.002, "clip {i}: {a:?} / {b:?}");
    }
}

/// And the matting network the same frame and trimap (an earlier version encoded the
/// propagation job's frames only).
#[test]
fn a_linear_working_space_gets_the_same_refine_input() {
    for (i, clip) in [cel(), noisy(), faded(cel()), faded(noisy())].into_iter().enumerate() {
        let mut srgb = Host::new(0x2954_0300 + i as u64, clip.clone());
        let mut linear = Host::new(0x2954_0400 + i as u64, in_linear_light(&clip));
        linear.linear = true;
        let p = params(2, data(vec![]), &[]);
        let mut seen = vec![];
        for (k, h) in [&mut srgb, &mut linear].into_iter().enumerate() {
            h.final_render = true;
            render(h, &p, 29_540 + (i * 2 + k) as u32);
            assert_eq!(h.failed.lock().unwrap().len(), 0);
            seen.push(h.refine_input.lock().unwrap().first().cloned().expect("the matting model ran"));
        }
        let worst = seen[0].0.iter().zip(&seen[1].0).flat_map(|(x, y)| x.iter().zip(y).map(|(u, v)| (u - v).abs())).fold(0.0f32, f32::max);
        assert!(worst < 2e-3, "clip {i}: the frame differs by {worst}");
        let off = seen[0].1.iter().zip(&seen[1].1).filter(|(x, y)| x != y).count();
        assert!(off == 0, "clip {i}: {off} trimap pixels differ");
    }
}

/// The same cel in an sRGB and a linear working space gets the same Hard edge
/// (and the same guided upsample): the snap, the line map and Reduce Chatter assume encoded colour.
#[test]
fn a_linear_working_space_gets_the_same_hard_alpha() {
    for (i, clip) in [cel(), noisy(), faded(cel())].into_iter().enumerate() {
        for mode in [1u32, 3] {
            let seed = 29_580 + (i as u32) * 10 + mode;
            let srgb = Host::new(0x2958_0100 + u64::from(seed), clip.clone());
            let mut linear = Host::new(0x2958_0200 + u64::from(seed), in_linear_light(&clip));
            linear.linear = true;
            let p = params(mode, data(vec![]), &[]);
            let (a, b) = (alpha(&render(&srgb, &p, seed)), alpha(&render(&linear, &p, seed + 5)));
            let worst = a.iter().zip(&b).map(|(u, v)| (u - v).abs()).fold(0.0f32, f32::max);
            assert!(worst < 0.02, "clip {i}, mode {mode}: the alpha differs by {worst}");
        }
    }
}

/// Decontaminate keeps the working space: the edges read encoded colour, the
/// picture's colours stay linear (premultiplied by the same alpha away from the soft band).
#[test]
fn decontaminate_writes_working_space_colour_in_a_linear_project() {
    let clip = in_linear_light(&noisy());
    let mut host = Host::new(0x2958_0300, clip.clone());
    host.linear = true;
    host.mask = disc_mask(0.0);
    host.final_render = true;
    let plain = render(&host, &params(2, data(vec![]), &[("decontaminate", Value::Bool(false))]), 29_590);
    let out = render(&host, &params(2, data(vec![]), &[("decontaminate", Value::Bool(true))]), 29_591);
    assert!(out.data.iter().zip(&plain.data).any(|(a, b)| (a[0] - b[0]).abs() > 1e-4), "Decontaminate ran");
    for (i, (o, c)) in out.data.iter().zip(&clip.data).enumerate() {
        if band_dist(i) > 12.0 {
            for k in 0..3 {
                assert!((o[k] - c[k] * o[3]).abs() < 1e-4, "pixel {i}: {o:?} from {c:?}");
            }
        }
    }
}

/// A frame's mask made again (a Propagate pass replaces it) under the
/// same request: the soft alpha refined from the old mask isn't laid over the new one. A preview
/// shows the Hard edge again until it is refined; a final render asks the matting model again.
#[test]
fn autocutout_a_replaced_mask_gets_its_own_soft_alpha() {
    let mut old = Host::new(15_510, noisy());
    old.mask = disc_mask(0.0);
    old.final_render = true;
    let p = params(2, data(vec![]), &[("decontaminate", Value::Bool(false)), ("chatter", Value::Scalar(0.0))]);
    render(&old, &p, 15_510);
    assert_eq!(old.refined.load(Ordering::SeqCst), 1);
    let mut new = Host::new(15_510, noisy());
    new.mask = disc_mask(6.0);
    new.soft = Mutex::new(std::mem::take(&mut *old.soft.lock().unwrap()));
    render(&new, &p, 15_510);
    assert_eq!(ac::last_status(15_510), Some(Status::RefiningEdges), "the old mask's soft alpha isn't the new one's");
    new.final_render = true;
    render(&new, &p, 15_510);
    assert_eq!(new.refined.load(Ordering::SeqCst), 1, "refined for the new mask");
    // The same mask again: its soft alpha is found.
    let mut same = Host::new(15_510, noisy());
    same.mask = disc_mask(6.0);
    same.final_render = true;
    same.soft = Mutex::new(std::mem::take(&mut *new.soft.lock().unwrap()));
    render(&same, &p, 15_510);
    assert_eq!(same.refined.load(Ordering::SeqCst), 0, "kept");
}

/// The wide-gamut and non-sRGB working spaces a project can have.
fn wide_spaces() -> Vec<(effectcraft_color::ColorSpace, bool)> {
    use effectcraft_color::ColorSpace as S;
    vec![(S::Rec709, false), (S::Rec2020, false), (S::Rec2020, true), (S::DisplayP3, false), (S::DisplayP3, true), (S::AcesCg, true), (S::Aces2065, true)]
}

/// The sRGB clip in working space `ws` (`linear`), premultiplied as the renderer has it.
fn in_space(clip: &Image, ws: effectcraft_color::ColorSpace, linear: bool) -> Image {
    let c = effectcraft_color::Conversion::new(effectcraft_color::ColorSpace::Srgb, false, ws, linear).unwrap();
    let mut out = clip.clone();
    out.data.iter_mut().for_each(|p| {
        let a = p[3];
        let s = c.apply([p[0] / a, p[1] / a, p[2] / a]);
        p.iter_mut().zip(s).for_each(|(d, s)| *d = s * a);
    });
    out
}

/// A host on the clip in `ws`.
fn host_in(stamp: u64, clip: &Image, ws: effectcraft_color::ColorSpace, linear: bool) -> Host {
    let mut h = Host::new(stamp, in_space(clip, ws, linear));
    (h.linear, h.space) = (linear, Some(ws));
    h
}

/// The same clip in every working space gets the same verdict, the same frame and
/// trimap for the matting network, and the same Hard edge: the working space reaches the detector
/// and the edges converted to sRGB (primaries and curve).
#[test]
fn every_working_space_gets_the_same_verdict_refine_input_and_hard_alpha() {
    for (n, (ws, linear)) in wide_spaces().into_iter().enumerate() {
        let n = n as u64 * 64;
        for (i, clip) in [cel(), noisy(), faded(cel())].into_iter().enumerate() {
            let what = format!("{ws:?} linear {linear}, clip {i}");
            let srgb = Host::new(0x2964_0100 + n + i as u64, clip.clone());
            let wide = host_in(0x2964_0200 + n + i as u64, &clip, ws, linear);
            let a = ed::verdict_near(&srgb, &srgb.source_frame().unwrap()).unwrap();
            let b = ed::verdict_near(&wide, &wide.source_frame().unwrap()).unwrap();
            assert!((a.flat - b.flat).abs() < 0.01 && (a.lines - b.lines).abs() < 0.002, "{what}: {a:?} / {b:?}");

            let p = params(2, data(vec![]), &[]);
            let mut seen = vec![];
            for (k, mut h) in
                [Host::new(0x2964_0300 + n + i as u64, clip.clone()), host_in(0x2964_0400 + n + i as u64, &clip, ws, linear)].into_iter().enumerate()
            {
                h.final_render = true;
                render(&h, &p, 29_640 + (n as u32 + i as u32 * 2 + k as u32));
                assert_eq!(h.failed.lock().unwrap().len(), 0, "{what}");
                seen.push(h.refine_input.lock().unwrap().first().cloned().expect("the matting model ran"));
            }
            let worst = seen[0].0.iter().zip(&seen[1].0).flat_map(|(x, y)| x.iter().zip(y).map(|(u, v)| (u - v).abs())).fold(0.0f32, f32::max);
            assert!(worst < 3e-3, "{what}: the frame differs by {worst}");
            let off = seen[0].1.iter().zip(&seen[1].1).filter(|(x, y)| x != y).count();
            assert!(off == 0, "{what}: {off} trimap pixels differ");

            for mode in [1u32, 3] {
                let seed = 29_700 + (n as u32) + (i as u32) * 10 + mode;
                let srgb = Host::new(0x2964_0500 + u64::from(seed), clip.clone());
                let wide = host_in(0x2964_0600 + u64::from(seed), &clip, ws, linear);
                let p = params(mode, data(vec![]), &[]);
                let (a, b) = (alpha(&render(&srgb, &p, seed)), alpha(&render(&wide, &p, seed + 5)));
                let worst = a.iter().zip(&b).map(|(u, v)| (u - v).abs()).fold(0.0f32, f32::max);
                assert!(worst < 0.02, "{what}, mode {mode}: the alpha differs by {worst}");
            }
        }
    }
}
