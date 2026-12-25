//! The Flow Retime effect rendered: Neural
//! is Frame Blending ▸ AI's frames, Hold / Blend make no request, reverse play and retries reuse
//! the in-between cache, the layer's own Frame Blending is ignored, cadence-mapped footage, no
//! interpolator and drafts.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

use effectcraft_color::Label;
use effectcraft_effects::flow_retime;
use effectcraft_keyframe::{Keyframe, Value};
use effectcraft_project::build::{self, Ids};
use effectcraft_project::{AlphaMode, BitDepth, Comp, DedupMap, Footage, FootageKind, FrameBlend, ItemId, ItemKind, LayerId, LayerSource, Node, Project};
use effectcraft_time::{FrameRate, Tick};

use crate::ai::{FrameInterpolator, set_interpolator};
use crate::{FootageSource, Image, LayerCache, RenderOpts, Renderer};

/// Answers with a flat frame whose red channel is the requested fraction, counting requests.
/// `fail_once`: the next request fails (and moves the fingerprint, as the AI bridge's failures
/// do). `draft`: whether the model runs while scrubbing.
struct Mock {
    calls: AtomicUsize,
    print: AtomicU64,
    fail_once: AtomicBool,
    draft: bool,
}

impl Mock {
    fn new() -> Arc<Mock> {
        Mock::with_draft(true)
    }
    fn with_draft(draft: bool) -> Arc<Mock> {
        Arc::new(Mock { calls: AtomicUsize::new(0), print: AtomicU64::new(5), fail_once: AtomicBool::new(false), draft })
    }
    fn calls(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }
}

impl FrameInterpolator for Mock {
    fn fingerprint(&self) -> u64 {
        self.print.load(Ordering::SeqCst)
    }
    fn on_draft(&self) -> bool {
        self.draft
    }
    fn interpolate(&self, _pair: u64, a: &Image, _b: &Image, t: f32) -> Option<Image> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        if self.fail_once.swap(false, Ordering::SeqCst) {
            self.print.fetch_add(1, Ordering::SeqCst);
            return None;
        }
        Some(Image::filled(a.width, a.height, [t, 0.0, 0.0, 1.0]))
    }
}

/// The interpolator is process-wide: installed for one test (holding the AI tests' turn) and
/// removed afterwards.
struct Installed<'g>(#[allow(dead_code)] std::sync::MutexGuard<'g, ()>);

impl Drop for Installed<'_> {
    fn drop(&mut self) {
        set_interpolator(None);
    }
}

fn install(m: Option<Arc<Mock>>) -> Installed<'static> {
    let turn = crate::tests_ai::TURN.lock().unwrap_or_else(|p| p.into_inner());
    set_interpolator(m.map(|m| m as Arc<dyn FrameInterpolator>));
    Installed(turn)
}

/// File frame `i` is a flat grey of `i / 10` (any rate).
struct Greys;

impl FootageSource for Greys {
    fn frame(&self, _: ItemId, f: &Footage, t: Tick) -> Option<Arc<Image>> {
        let g = f.frame_rate.frame_at(t) as f32 / 10.0;
        Some(Arc::new(Image::filled(f.width, f.height, [g, g, g, 1.0])))
    }
}

fn s(x: f64) -> Tick {
    Tick::from_seconds_f64(x)
}

fn clip(path: &str) -> Footage {
    Footage {
        path: path.into(),
        kind: FootageKind::Video,
        width: 16,
        height: 8,
        pixel_aspect: 1.0,
        frame_rate: FrameRate::FPS_24,
        duration: s(2.0),
        has_video: true,
        alpha: AlphaMode::Ignore,
        loop_count: 1,
        ..Default::default()
    }
}

/// A 30 fps comp with a 24 fps footage layer (`blend` its Frame Blending switch).
fn setup(blend: FrameBlend) -> (Project, ItemId, ItemId, LayerId) {
    let mut p = Project::default();
    p.settings.bit_depth = BitDepth::Bpc32;
    let comp = Comp::new(16, 8, FrameRate::FPS_30, s(2.0));
    let cid = p.add_item("Comp", Label::Sandstone, None, ItemKind::Comp(comp.clone().into()));
    let fid = p.add_item("clip", Label::Aqua, None, ItemKind::Footage(clip("flow-retime-clip.mov")));
    let mut l = build::layer(&mut p, &comp, "clip", LayerSource::Footage { item: fid }, (16, 8), None);
    l.switches.frame_blend = blend;
    let id = l.id;
    p.comp_mut(cid).unwrap().layers.push(l);
    (p, cid, fid, id)
}

/// A Time Remap curve (as Stretch to Playhead leaves it): source `from` → `to` s over 1 s.
fn remap(p: &mut Project, cid: ItemId, id: LayerId, from: f64, to: f64) {
    let mut next = p.next_id;
    let mut tr = Ids(&mut next).prop("timeRemap", "Time Remap", Value::Scalar(0.0));
    p.next_id = next;
    tr.keys = vec![Keyframe::new(Tick::ZERO, Value::Scalar(from)), Keyframe::new(s(1.0), Value::Scalar(to))];
    p.comp_mut(cid).unwrap().layer_mut(id).unwrap().props.children.push(Node::Prop(tr));
}

/// Flow Retime first in the layer's stack, with `vals` over its defaults (and
/// Drawings ▸ Every frame: these tests compare frame by frame).
fn flow(p: &mut Project, cid: ItemId, id: LayerId, vals: &[(&str, Value)]) {
    let spec = flow_retime::spec().unwrap();
    let mut next = p.next_id;
    let mut g = effectcraft_effects::instantiate(spec, &mut Ids(&mut next), spec.name, [16.0, 8.0]);
    p.next_id = next;
    g.get_mut("drawings").unwrap().value = Value::Enum(0);
    for (k, v) in vals {
        g.get_mut(k).unwrap_or_else(|| panic!("no param {k}")).value = v.clone();
    }
    p.comp_mut(cid).unwrap().layer_mut(id).unwrap().props.sub_mut("effects").unwrap().children.insert(0, g.into());
}

const HOLD: (&str, Value) = ("interp", Value::Enum(0));
const BLEND: (&str, Value) = ("interp", Value::Enum(1));

/// Comp frames `ks` of `cid` (at `rate`) rendered with a cache at `scale`.
fn render(p: &Project, cid: ItemId, rate: FrameRate, ks: &[i64], scale: f64, cache: &LayerCache) -> Vec<Image> {
    let mut r = Renderer::new(p, &Greys, RenderOpts { scale, ..RenderOpts::default() });
    r.cache = Some(cache);
    ks.iter().map(|k| r.comp_frame(cid, rate.tick_of(*k))).collect()
}

fn red(img: &Image) -> f32 {
    img.get(8, 4)[0]
}

/// Twelve comp frames, most of them between source frames.
const TIMES: [i64; 12] = [1, 2, 3, 4, 6, 7, 9, 11, 13, 17, 23, 29];

/// One layer with Frame Blending ▸ AI and one with Flow Retime ▸ Neural (no masks) render the
/// same pixels: plain, remapped, Full and Half.
#[test]
fn neural_matches_frame_blend_ai() {
    let m = Mock::new();
    let _ai = install(Some(m.clone()));
    for remapped in [false, true] {
        let (mut pa, ca, _, la) = setup(FrameBlend::Ai);
        let (mut pf, cf, _, lf) = setup(FrameBlend::Off);
        if remapped {
            remap(&mut pa, ca, la, 0.0, 1.37);
            remap(&mut pf, cf, lf, 0.0, 1.37);
        }
        flow(&mut pf, cf, lf, &[]);
        for scale in [1.0, 0.5] {
            let a = render(&pa, ca, FrameRate::FPS_30, &TIMES, scale, &LayerCache::default());
            let f = render(&pf, cf, FrameRate::FPS_30, &TIMES, scale, &LayerCache::default());
            for (k, (a, f)) in TIMES.iter().zip(a.iter().zip(&f)) {
                assert!(a.width == f.width && a.data == f.data, "remapped {remapped}, scale {scale}, comp frame {k}: {} vs {}", red(a), red(f));
            }
        }
    }
    assert!(m.calls() > 0, "in-betweens were made");

    // A precomp: a 24 fps nested comp in a 48 fps comp.
    let precomp = |blend: FrameBlend, with_flow: bool| {
        let mut p = Project::default();
        p.settings.bit_depth = BitDepth::Bpc32;
        let mut inner = Comp::new(16, 8, FrameRate::FPS_24, s(2.0));
        let fid = p.add_item("clip", Label::Aqua, None, ItemKind::Footage(clip("flow-retime-nested.mov")));
        let fl = build::layer(&mut p, &inner, "clip", LayerSource::Footage { item: fid }, (16, 8), None);
        inner.layers.push(fl);
        let iid = p.add_item("Inner", Label::Sandstone, None, ItemKind::Comp(inner.into()));
        let mut outer = Comp::new(16, 8, FrameRate::new(48, 1), s(2.0));
        let mut pl = build::layer(&mut p, &outer, "Inner", LayerSource::Comp { item: iid }, (16, 8), None);
        pl.switches.frame_blend = blend;
        let pid = pl.id;
        outer.layers.push(pl);
        let oid = p.add_item("Outer", Label::Sandstone, None, ItemKind::Comp(outer.into()));
        if with_flow {
            flow(&mut p, oid, pid, &[]);
        }
        (p, oid)
    };
    let (pa, oa) = precomp(FrameBlend::Ai, false);
    let (pf, of) = precomp(FrameBlend::Off, true);
    let rate = FrameRate::new(48, 1);
    let a = render(&pa, oa, rate, &TIMES, 1.0, &LayerCache::default());
    let f = render(&pf, of, rate, &TIMES, 1.0, &LayerCache::default());
    for (k, (a, f)) in TIMES.iter().zip(a.iter().zip(&f)) {
        assert_eq!(a.data, f.data, "precomp, comp frame {k}: {} vs {}", red(a), red(f));
    }
}

/// Hold and Blend never ask the model; Hold shows the frame at or before the position, Blend
/// cross-fades it with the next.
#[test]
fn holds_make_no_request() {
    let m = Mock::new();
    let _ai = install(Some(m.clone()));
    for mode in [HOLD, BLEND] {
        let (mut p, cid, _, id) = setup(FrameBlend::Off);
        flow(&mut p, cid, id, std::slice::from_ref(&mode));
        let frames = render(&p, cid, FrameRate::FPS_30, &TIMES, 1.0, &LayerCache::default());
        for (k, img) in TIMES.iter().zip(&frames) {
            // Comp frame k shows source position 0.8 k.
            let pos = *k as f64 * 0.8;
            let (i, w) = (pos.floor(), pos - pos.floor());
            let want = if mode == HOLD { i / 10.0 } else { (i + w) / 10.0 };
            assert!((f64::from(red(img)) - want).abs() < 1e-5, "{mode:?}, comp frame {k}: {} vs {want}", red(img));
        }
    }
    assert_eq!(m.calls(), 0, "no request");
}

/// Playing the clip backwards (a reversed remap) asks for the pairs playing forwards made: every
/// in-between is a cache hit.
#[test]
fn reverse_play_reuses_forward_inbetweens() {
    let m = Mock::new();
    let _ai = install(Some(m.clone()));
    let cache = LayerCache::default();
    let (mut fwd, cid, _, id) = setup(FrameBlend::Off);
    remap(&mut fwd, cid, id, 0.0, 1.37);
    flow(&mut fwd, cid, id, &[]);
    let ks: Vec<i64> = (1..30).collect();
    render(&fwd, cid, FrameRate::FPS_30, &ks, 1.0, &cache);
    let made = m.calls();
    assert!(made > 0);
    let (mut back, cid, _, id) = setup(FrameBlend::Off);
    remap(&mut back, cid, id, 1.37, 0.0);
    flow(&mut back, cid, id, &[]);
    render(&back, cid, FrameRate::FPS_30, &ks, 1.0, &cache);
    assert_eq!(m.calls(), made, "backwards: the forward in-betweens, from the cache");
}

/// A failed in-between holds the nearer frame and isn't kept: the next render asks again and
/// then shows the in-between.
#[test]
fn a_failed_frame_is_retried() {
    let m = Mock::new();
    let _ai = install(Some(m.clone()));
    let (mut p, cid, _, id) = setup(FrameBlend::Off);
    flow(&mut p, cid, id, &[]);
    let cache = LayerCache::default();
    m.fail_once.store(true, Ordering::SeqCst);
    // Comp frame 1: source 0.8 (the in-between at 51/64, nearer to frame 1).
    let first = render(&p, cid, FrameRate::FPS_30, &[1], 1.0, &cache);
    assert!((red(&first[0]) - 0.1).abs() < 1e-5, "held: {}", red(&first[0]));
    assert_eq!(m.calls(), 1);
    let again = render(&p, cid, FrameRate::FPS_30, &[1], 1.0, &cache);
    assert_eq!(m.calls(), 2, "asked again");
    assert!((red(&again[0]) - 51.0 / 64.0).abs() < 1e-5, "{}", red(&again[0]));
    let cached = render(&p, cid, FrameRate::FPS_30, &[1], 1.0, &cache);
    assert_eq!((m.calls(), cached[0].data == again[0].data), (2, true), "then kept");
}

/// The layer's own Frame Blending switch (Pixel Motion, Frame Mix) doesn't touch Flow Retime's
/// frames: Hold shows exact source frames.
#[test]
fn the_layers_own_frame_blending_is_ignored() {
    let m = Mock::new();
    let _ai = install(Some(m.clone()));
    for blend in [FrameBlend::PixelMotion, FrameBlend::FrameMix] {
        let (mut p, cid, _, id) = setup(blend);
        flow(&mut p, cid, id, &[HOLD]);
        let frames = render(&p, cid, FrameRate::FPS_30, &TIMES, 1.0, &LayerCache::default());
        for (k, img) in TIMES.iter().zip(&frames) {
            let want = (*k as f64 * 0.8).floor() / 10.0;
            assert!((f64::from(red(img)) - want).abs() < 1e-5, "{blend:?}, comp frame {k}: {} vs {want}", red(img));
        }
    }
    assert_eq!(m.calls(), 0);
}

/// A layer with Flow Retime first and Frame Blending ▸ AI makes its input without
/// the model: the same pixels, no interpolator call for frames nobody sees. Flow Retime off (or not
/// first) keeps the switch.
#[test]
fn frame_blending_is_skipped_under_a_leading_flow_retime() {
    let m = Mock::new();
    let _ai = install(Some(m.clone()));
    let (mut with, cid, _, id) = setup(FrameBlend::Ai);
    flow(&mut with, cid, id, &[HOLD]);
    let (mut without, cid2, _, id2) = setup(FrameBlend::Off);
    flow(&mut without, cid2, id2, &[HOLD]);
    let a = render(&with, cid, FrameRate::FPS_30, &TIMES, 1.0, &LayerCache::default());
    assert_eq!(m.calls(), 0, "no in-between was made for the discarded input");
    let b = render(&without, cid2, FrameRate::FPS_30, &TIMES, 1.0, &LayerCache::default());
    assert!(a.iter().zip(&b).all(|(x, y)| x.data == y.data), "same pixels as Frame Blending Off");
    // A disabled Flow Retime does not replace the input: the switch applies again.
    let (mut p, cid, _, id) = setup(FrameBlend::Ai);
    flow(&mut p, cid, id, &[HOLD]);
    p.comp_mut(cid).unwrap().layer_mut(id).unwrap().props.sub_mut("effects").unwrap().children.iter_mut().for_each(|n| {
        if let Node::Group(g) = n {
            g.enabled = false;
        }
    });
    render(&p, cid, FrameRate::FPS_30, &TIMES, 1.0, &LayerCache::default());
    assert!(m.calls() > 0, "a disabled Flow Retime leaves Frame Blending ▸ AI running");
}

/// Footage with a Remove Dead Frames map: Flow Retime ▸ Neural interpolates between the kept
/// drawings exactly as Frame Blending ▸ AI does on it.
#[test]
fn cadence_maps_match_frame_blend_ai() {
    let m = Mock::new();
    let _ai = install(Some(m.clone()));
    for timed in [false, true] {
        let map = DedupMap { kept: vec![0, 2, 4, 7, 9, 12, 14, 16, 19, 21, 24, 26], total: 48, timed, ..Default::default() };
        let with_map = |blend: FrameBlend| {
            let (mut p, cid, fid, id) = setup(blend);
            let ItemKind::Footage(f) = &mut p.item_mut(fid).unwrap().kind else { panic!() };
            f.dedup = Some(map.clone());
            (p, cid, id)
        };
        let (pa, ca, _) = with_map(FrameBlend::Ai);
        let (mut pf, cf, lf) = with_map(FrameBlend::Off);
        flow(&mut pf, cf, lf, &[]);
        // Comp frames up to 13 (source frame 10.4): inside the 12 drawings.
        let ks = &TIMES[..9];
        let a = render(&pa, ca, FrameRate::FPS_30, ks, 1.0, &LayerCache::default());
        let f = render(&pf, cf, FrameRate::FPS_30, ks, 1.0, &LayerCache::default());
        for (k, (a, f)) in ks.iter().zip(a.iter().zip(&f)) {
            assert_eq!(a.data, f.data, "timed {timed}, comp frame {k}: {} vs {}", red(a), red(f));
        }
    }
}

/// Without an interpolator a Neural frame holds the nearer frame and counts as a failed AI step
/// in a final render (an export stops).
#[test]
fn no_interpolator_holds_and_stops_an_export() {
    let _ai = install(None);
    let (mut p, cid, _, id) = setup(FrameBlend::Off);
    flow(&mut p, cid, id, &[]);
    let before = crate::ai::failures();
    let img = render(&p, cid, FrameRate::FPS_30, &[1], 1.0, &LayerCache::default());
    assert!((red(&img[0]) - 0.1).abs() < 1e-5, "the nearer frame: {}", red(&img[0]));
    assert!(crate::ai::failures() > before, "counted");
    assert!(crate::ai::last_failure_is_step() && crate::ai::last_failure().contains("Flow Retime"), "{}", crate::ai::last_failure());
}

/// A draft render whose model doesn't run while scrubbing cross-fades, as Frame Blending ▸ AI
/// shows Frame Mix then.
#[test]
fn drafts_cross_fade_when_the_model_skips_scrubbing() {
    let m = Mock::with_draft(false);
    let _ai = install(Some(m.clone()));
    let (mut p, cid, _, id) = setup(FrameBlend::Off);
    flow(&mut p, cid, id, &[]);
    let mut r = Renderer::new(&p, &Greys, RenderOpts { draft: true, ..RenderOpts::default() });
    let cache = LayerCache::default();
    r.cache = Some(&cache);
    let img = r.comp_frame(cid, FrameRate::FPS_30.tick_of(1));
    assert!((red(&img) - 0.1 * 51.0 / 64.0).abs() < 1e-5, "{}", red(&img));
    assert_eq!(m.calls(), 0);
}

// ---------------------------------------------------------------- Pixel Motion Blur over Flow Retime

/// Like [`Mock`] (a flat frame whose red channel is the fraction) but counting the batched
/// requests (`interpolate_many_with`: one per source pair) apart from the single ones.
struct Batcher {
    singles: AtomicUsize,
    batches: AtomicUsize,
}

impl FrameInterpolator for Batcher {
    fn fingerprint(&self) -> u64 {
        9
    }
    fn interpolate(&self, _pair: u64, a: &Image, _b: &Image, t: f32) -> Option<Image> {
        self.singles.fetch_add(1, Ordering::SeqCst);
        Some(Image::filled(a.width, a.height, [t, 0.0, 0.0, 1.0]))
    }
    fn interpolate_many_with(
        &self,
        _pair: u64,
        _frames: [u64; 2],
        a: &Image,
        _b: &Image,
        ts: &[f32],
        _near: &crate::ai::Near<'_>,
        _opts: &crate::ai::InterpOpts,
    ) -> Vec<Option<Image>> {
        self.batches.fetch_add(1, Ordering::SeqCst);
        ts.iter().map(|t| Some(Image::filled(a.width, a.height, [*t, 0.0, 0.0, 1.0]))).collect()
    }
}

/// Pixel Motion Blur (`samples` over a shutter of `angle`°, equal weights) after the layer's Flow
/// Retime.
fn blur_after(p: &mut Project, cid: ItemId, id: LayerId, samples: f64, angle: f64) {
    let spec = effectcraft_effects::find("ec.time.pixelmotionblur").unwrap();
    let mut next = p.next_id;
    let mut g = effectcraft_effects::instantiate(spec, &mut Ids(&mut next), spec.name, [16.0, 8.0]);
    p.next_id = next;
    for (k, v) in [
        ("shutterControl", Value::Enum(1)),
        ("shutterAngle", Value::Scalar(angle)),
        ("shutterSamples", Value::Scalar(samples)),
        ("aiLinear", Value::Bool(false)),
    ] {
        g.get_mut(k).unwrap_or_else(|| panic!("no param {k}")).value = v;
    }
    p.comp_mut(cid).unwrap().layer_mut(id).unwrap().props.sub_mut("effects").unwrap().children.push(g.into());
}

/// Eight shutter samples over one source pair are one batched request, and the blurred frame is
/// the mean of the frames Flow Retime shows at those instants, made one at a time.
///
/// A 180° shutter keeps every sample inside one pair (a 360° one starts on
/// source frame 2.0, which the sampler's microsecond rounding puts a hair before it: a lone
/// in-between of the pair before, left to the render). The reference renders the instants as the
/// sampler rounds them; the one single request left in the blurred render is the layer's own
/// frame at the playhead, which Flow Retime makes before the blur reads its samples.
#[test]
fn pixel_motion_blur_over_flow_retime_asks_once_per_pair() {
    let b = Arc::new(Batcher { singles: AtomicUsize::new(0), batches: AtomicUsize::new(0) });
    let turn = crate::tests_ai::TURN.lock().unwrap_or_else(|p| p.into_inner());
    set_interpolator(Some(b.clone() as Arc<dyn FrameInterpolator>));
    let _ai = Installed(turn);
    let (mut p, cid, _, id) = setup(FrameBlend::Off);
    flow(&mut p, cid, id, &[]);
    // Reference: Flow Retime alone at the eight instants (comp frame 3 is 0.1 s: source frame 2.4,
    // a shutter of 1 / 60 s spans 2.2 … 2.6), each made by its own request.
    let at = |k: usize| Tick::from_seconds_f64(((0.1 - 1.0 / 120.0 + (1.0 / 60.0) * k as f64 / 7.0) * 1e6).round() / 1e6);
    let cache = LayerCache::default();
    let mut r = Renderer::new(&p, &Greys, RenderOpts::default());
    r.cache = Some(&cache);
    let want: f32 = (0..8).map(|k| red(&r.comp_frame(cid, at(k)))).sum::<f32>() / 8.0;
    assert_eq!(b.batches.load(Ordering::SeqCst), 0, "single instants: no batch");
    assert_eq!(b.singles.load(Ordering::SeqCst), 8, "the reference asked once per in-between");
    // The blur: a cold cache, one batch for the pair's eight weights.
    b.singles.store(0, Ordering::SeqCst);
    blur_after(&mut p, cid, id, 8.0, 180.0);
    let cache = LayerCache::default();
    let mut r = Renderer::new(&p, &Greys, RenderOpts::default());
    r.cache = Some(&cache);
    let got = red(&r.comp_frame(cid, FrameRate::FPS_30.tick_of(3)));
    assert_eq!(b.batches.load(Ordering::SeqCst), 1, "one request for the pair");
    assert_eq!(b.singles.load(Ordering::SeqCst), 1, "no request per sample (only the layer's own frame at 2.4)");
    assert!((got - want).abs() < 1e-4, "{got} vs the unbatched {want}");
}

// ---------------------------------------------------------------- Motion Weighted / Cel Synth

const CEL: (&str, Value) = ("interp", Value::Enum(4));
const MW: (&str, Value) = ("interp", Value::Enum(3));

/// The classic modes' flow cache and estimate counter are process-wide: one test at a time (the
/// AI tests' turn, so no interpolator is installed meanwhile), starting from an empty cache.
fn classic_turn() -> std::sync::MutexGuard<'static, ()> {
    let turn = crate::tests_ai::TURN.lock().unwrap_or_else(|p| p.into_inner());
    set_interpolator(None);
    flow_retime::classic::clear_cache();
    turn
}

fn estimates() -> u64 {
    flow_retime::classic::estimates()
}

/// A Half preview and the Full render of an in-between share the pair's flow.
#[test]
fn half_and_full_share_the_flow() {
    let _t = classic_turn();
    let (mut p, cid, _, id) = setup(FrameBlend::Off);
    flow(&mut p, cid, id, &[CEL]);
    let before = estimates();
    let full = render(&p, cid, FrameRate::FPS_30, &[1], 1.0, &LayerCache::default());
    let half = render(&p, cid, FrameRate::FPS_30, &[1], 0.5, &LayerCache::default());
    assert_eq!(estimates() - before, 1, "one estimate for both resolutions");
    assert_eq!((full[0].width, half[0].width), (16, 8));
}

/// A guide point keyed on two drawings gets the pair a guided flow of its own
/// (the renderer hands Flow Retime its time, its parameters at other times and the keys); an
/// unkeyed guide is the unguided pair's entry.
#[test]
fn a_keyed_guide_point_guides_its_pair() {
    let _t = classic_turn();
    let (mut p, cid, _, id) = setup(FrameBlend::Off);
    flow(&mut p, cid, id, &[CEL]);
    let set_guide = |p: &mut Project, keys: Vec<Keyframe>| {
        let g = p.comp_mut(cid).unwrap().layer_mut(id).unwrap().props.sub_mut("effects").unwrap().children[0].as_group_mut().unwrap();
        let sg = g.sub_mut("guides").unwrap();
        sg.get_mut("point1On").unwrap().value = Value::Bool(true);
        sg.get_mut("point1").unwrap().keys = keys;
    };
    let before = estimates();
    // Unkeyed: the unguided pair.
    set_guide(&mut p, vec![]);
    render(&p, cid, FrameRate::FPS_30, &[1], 1.0, &LayerCache::default());
    render(&p, cid, FrameRate::FPS_30, &[1], 1.0, &LayerCache::default());
    assert_eq!(estimates() - before, 1, "one pair, unguided");
    // Comp frame 1 (30 fps) is between source frames 0 and 1; drawing 1 first shows on comp frame 2.
    let k = |t: f64, v: [f64; 2]| Keyframe::new(s(t), Value::Vec2(v));
    set_guide(&mut p, vec![k(0.0, [6.0, 4.0]), k(2.0 / 30.0, [8.0, 4.0])]);
    render(&p, cid, FrameRate::FPS_30, &[1], 1.0, &LayerCache::default());
    assert_eq!(estimates() - before, 2, "the guided pair is its own entry");
    // A key elsewhere (drawing 5) moves the value between the pair's drawings, not at them.
    set_guide(&mut p, vec![k(0.0, [6.0, 4.0]), k(2.0 / 30.0, [8.0, 4.0]), k(7.0 / 30.0, [12.0, 4.0])]);
    render(&p, cid, FrameRate::FPS_30, &[1], 1.0, &LayerCache::default());
    assert_eq!(estimates() - before, 2, "the same guides on the pair: its entry");
}

/// A 2× slow motion (0.5 s of source over 1 s) measures one flow per source pair, and playing it
/// backwards measures none: the pairs are lower frame first.
#[test]
fn slow_motion_measures_one_flow_per_pair_and_reverse_play_reuses_them() {
    let _t = classic_turn();
    let (mut p, cid, _, id) = setup(FrameBlend::Off);
    remap(&mut p, cid, id, 0.0, 0.5);
    flow(&mut p, cid, id, &[CEL]);
    let before = estimates();
    // Comp frame k (30 fps) shows source frame 0.4 k: pairs (0, 1) … (11, 12).
    let ks: Vec<i64> = (0..=30).collect();
    render(&p, cid, FrameRate::FPS_30, &ks, 1.0, &LayerCache::default());
    assert_eq!(estimates() - before, 12, "one flow per pair");
    let (mut back, cid, _, id) = setup(FrameBlend::Off);
    remap(&mut back, cid, id, 0.5, 0.0);
    flow(&mut back, cid, id, &[MW]);
    render(&back, cid, FrameRate::FPS_30, &ks, 1.0, &LayerCache::default());
    assert_eq!(estimates() - before, 12, "backwards: the same pairs (Motion Weighted shares Cel Synth's flow)");
}

/// File frame `i`: a black frame with a white bar at column `4 + i` (so an in-between made from
/// a flow differs from a cross-fade).
struct Bars;

impl FootageSource for Bars {
    fn frame(&self, _: ItemId, f: &Footage, t: Tick) -> Option<Arc<Image>> {
        let i = f.frame_rate.frame_at(t);
        let mut img = Image::filled(f.width, f.height, [0.0, 0.0, 0.0, 1.0]);
        for (k, px) in img.data.iter_mut().enumerate() {
            if (k % f.width as usize) as i64 == 4 + i {
                *px = [1.0, 1.0, 1.0, 1.0];
            }
        }
        Some(Arc::new(img))
    }
}

/// A draft only looks the pair's flow up (a miss cross-fades): once a render has measured it, a
/// draft from the same layer cache (the layer input after Flow Retime, which a Time effect after it
/// reads) shows the in-between a fresh cache shows, not the cached cross-fade. Regression test:
/// the draft keys ignored the flow cache.
#[test]
fn a_draft_shows_a_flow_that_arrived_later() {
    let _t = classic_turn();
    let (mut p, cid, _, id) = setup(FrameBlend::Off);
    flow(&mut p, cid, id, &[CEL]);
    let at = FrameRate::FPS_30.tick_of(1);
    let comp = p.comp(cid).unwrap();
    let layer = comp.layer(id).unwrap();
    let ctx = crate::EvalCtx::new(&p, cid, comp, at);
    let draft = |cache: &LayerCache| {
        let mut r = Renderer::new(&p, &Bars, RenderOpts { draft: true, ..RenderOpts::default() });
        r.cache = Some(cache);
        r.layer_input(&ctx, layer, 1).unwrap().img.data.clone()
    };
    let cache = LayerCache::default();
    let crossfade = draft(&cache);
    let before = estimates();
    Renderer::new(&p, &Bars, RenderOpts::default()).comp_frame(cid, at);
    assert_eq!(estimates() - before, 1, "the full render measures the pair");
    let fresh = draft(&LayerCache::default());
    assert_ne!(fresh, crossfade, "the fixture's in-between differs from the cross-fade");
    assert_eq!(draft(&cache), fresh, "the cached cross-fade isn't served");
}

/// Frames that land on a source frame, and Hold / Blend, measure no flow.
#[test]
fn holds_compute_no_flow() {
    let _t = classic_turn();
    let before = estimates();
    let (mut p, cid, _, id) = setup(FrameBlend::Off);
    remap(&mut p, cid, id, 0.0, 0.5);
    flow(&mut p, cid, id, &[CEL]);
    // Comp frames 0, 5, 10 … show source frames 0, 2, 4 …
    let frames = render(&p, cid, FrameRate::FPS_30, &[0, 5, 10, 25], 1.0, &LayerCache::default());
    for (img, want) in frames.iter().zip([0.0, 0.2, 0.4, 1.0]) {
        assert!((red(img) - want).abs() < 1e-5, "{} vs {want}", red(img));
    }
    for mode in [HOLD, BLEND] {
        let (mut p, cid, _, id) = setup(FrameBlend::Off);
        flow(&mut p, cid, id, &[mode]);
        render(&p, cid, FrameRate::FPS_30, &TIMES, 1.0, &LayerCache::default());
    }
    assert_eq!(estimates(), before);
}

/// An old instance (no Quality / Hold Below, Interp index 2) still renders Neural: the AI frames.
#[test]
fn an_old_neural_instance_still_renders_neural() {
    let m = Mock::new();
    let _ai = install(Some(m.clone()));
    let (mut p, cid, _, id) = setup(FrameBlend::Off);
    flow(&mut p, cid, id, &[("interp", Value::Enum(2))]);
    if let Some(Node::Group(g)) = p.comp_mut(cid).unwrap().layer_mut(id).unwrap().props.sub_mut("effects").unwrap().children.first_mut() {
        g.children.retain(|c| !matches!(c, Node::Prop(pr) if pr.match_id == "quality" || pr.match_id == "holdBelow"));
        assert!(g.get("quality").is_none());
    }
    let frames = render(&p, cid, FrameRate::FPS_30, &[1], 1.0, &LayerCache::default());
    // Comp frame 1: source 0.8, the Mock's in-between of weight 0.8.
    assert!((red(&frames[0]) - 0.8).abs() < 1.0 / 64.0, "{}", red(&frames[0]));
    assert_eq!(m.calls(), 1);
}

/// Pixel Motion Blur over a Cel Synth Flow Retime blurs Cel Synth's frames, not a
/// warp between whole frames. in one pass along the frame's motion (no in-between
/// renders, `classic::inbetweens`), within PSNR 35 dB of the mean of Cel Synth's frames at 64
/// shutter instants; over a Blend one it still averages.
#[test]
fn pixel_motion_blur_over_cel_synth_takes_the_motion_fast_path() {
    let _t = classic_turn();
    let mut p = Project::default();
    p.settings.bit_depth = BitDepth::Bpc32;
    let (w, h) = (96u32, 48u32);
    let comp = Comp::new(w, h, FrameRate::FPS_30, s(2.0));
    let cid = p.add_item("Comp", Label::Sandstone, None, ItemKind::Comp(comp.clone().into()));
    let fid = p.add_item("pan", Label::Aqua, None, ItemKind::Footage(Footage { width: w, height: h, ..clip("flow-retime-pmb-pan.mov") }));
    let l = build::layer(&mut p, &comp, "pan", LayerSource::Footage { item: fid }, (w, h), None);
    let id = l.id;
    p.comp_mut(cid).unwrap().layers.push(l);
    flow(&mut p, cid, id, &[CEL]);
    let frame = |p: &Project, t: Tick| {
        let cache = LayerCache::default();
        let mut r = Renderer::new(p, &Pan, RenderOpts::default());
        r.cache = Some(&cache);
        r.comp_frame(cid, t)
    };
    // The mean of Cel Synth's frames at 64 instants of a 360° shutter around comp frame 3.
    let at = |k: usize| Tick::from_seconds_f64(((0.1 - 1.0 / 60.0 + (1.0 / 30.0) * k as f64 / 63.0) * 1e6).round() / 1e6);
    let shots: Vec<Image> = (0..64).map(|k| frame(&p, at(k))).collect();
    let mut want = Image::new(w, h);
    for (i, px) in want.data.iter_mut().enumerate() {
        *px = std::array::from_fn(|c| shots.iter().map(|f| f.data[i][c]).sum::<f32>() / 64.0);
    }
    blur_after(&mut p, cid, id, 32.0, 360.0);
    let (before, fast) = (flow_retime::classic::inbetweens(), flow_retime::motion::fast_paths());
    let got = frame(&p, FrameRate::FPS_30.tick_of(3));
    assert_eq!(flow_retime::classic::inbetweens() - before, 1, "only the layer's own frame: no in-between per sample");
    assert_eq!(flow_retime::motion::fast_paths() - fast, 1);
    let plain = shots[32].clone();
    let psnr = |a: &Image, b: &Image| {
        let mut se = 0.0f64;
        let mut n = 0.0f64;
        for y in 8..h - 8 {
            for x in 8..w - 8 {
                let (p, q) = (a.get(x as i64, y as i64), b.get(x as i64, y as i64));
                for c in 0..3 {
                    se += f64::from(p[c] - q[c]).powi(2);
                    n += 1.0;
                }
            }
        }
        10.0 * (1.0 / (se / n).max(1e-20)).log10()
    };
    let (blur_db, plain_db) = (psnr(&got, &want), psnr(&plain, &want));
    eprintln!("fast path vs the 64-sample mean: {blur_db:.1} dB (the unblurred frame: {plain_db:.1} dB)");
    assert!(blur_db >= 35.0 && blur_db > plain_db, "{blur_db} dB vs the unblurred {plain_db} dB");
    // Blend isn't a flow mode: the mean of its frames, as before.
    let mut q = p.clone();
    if let Some(Node::Group(g)) = q.comp_mut(cid).unwrap().layer_mut(id).unwrap().props.sub_mut("effects").unwrap().children.first_mut() {
        g.get_mut("interp").unwrap().value = Value::Enum(1);
    }
    let fast = flow_retime::motion::fast_paths();
    frame(&q, FrameRate::FPS_30.tick_of(3));
    assert_eq!(flow_retime::motion::fast_paths(), fast, "Blend averages its frames");
}

// ---------------------------------------------------------------- the flow cache, Fill frames ▸ Good

/// A clip panning 2 px a frame over a smooth texture (the flow has something to measure).
struct Pan;

impl FootageSource for Pan {
    fn frame(&self, _: ItemId, f: &Footage, t: Tick) -> Option<Arc<Image>> {
        let k = f.frame_rate.frame_at(t) as f64;
        // The earlier Track Layer clip pans the other way (a layer's own pixels
        // are what a Track Layer measures: its transform isn't applied).
        let k = if f.path.contains("track-2442") { -k } else { k };
        let mut img = Image::new(f.width, f.height);
        for y in 0..f.height {
            for x in 0..f.width {
                let (u, v) = (x as f64 + 0.5 - 2.0 * k, y as f64 + 0.5);
                let g = (0.5 + 0.2 * (u * 0.41 + v * 0.17).sin() + 0.15 * (u * 0.13 - v * 0.37).cos()) as f32;
                img.set(x, y, [g, g * 0.8, 1.0 - g, 1.0]);
            }
        }
        Some(Arc::new(img))
    }
}

/// Comp frames `ks` of `cid` from the panning clip at `scale` (`draft`: a scrub's render).
fn render_pan(p: &Project, cid: ItemId, rate: FrameRate, ks: &[i64], scale: f64, draft: bool) -> Vec<Image> {
    let cache = LayerCache::default();
    let mut r = Renderer::new(p, &Pan, RenderOpts { scale, draft, ..RenderOpts::default() });
    r.cache = Some(&cache);
    ks.iter().map(|k| r.comp_frame(cid, rate.tick_of(*k))).collect()
}

fn hashes(frames: &[Image]) -> Vec<u64> {
    use std::hash::{Hash, Hasher};
    frames
        .iter()
        .map(|img| {
            let mut h = std::collections::hash_map::DefaultHasher::new();
            for p in &img.data {
                p.map(f32::to_bits).hash(&mut h);
            }
            h.finish()
        })
        .collect()
}

/// An export after scrubbing in a random order (drafts, Half previews, the flows they measured
/// left in the cache) equals a fresh export frame for frame: a miss computes the same pixels as a
/// hit (handoff ruling 5).
#[test]
fn export_equals_after_scrub() {
    let _t = classic_turn();
    let (mut p, cid, _, id) = setup(FrameBlend::Off);
    flow(&mut p, cid, id, &[CEL]);
    for k in [17, 3, 29, 9, 1, 23, 6] {
        render_pan(&p, cid, FrameRate::FPS_30, &[k], 1.0, true);
        render_pan(&p, cid, FrameRate::FPS_30, &[k], 0.5, false);
    }
    let after = hashes(&render_pan(&p, cid, FrameRate::FPS_30, &TIMES, 1.0, false));
    flow_retime::classic::clear_cache();
    let fresh = hashes(&render_pan(&p, cid, FrameRate::FPS_30, &TIMES, 1.0, false));
    assert_eq!(after, fresh);
}

/// Half and Full renders of three in-betweens share one flow per pair (three computations).
#[test]
fn half_and_full_share_entries() {
    let _t = classic_turn();
    let (mut p, cid, _, id) = setup(FrameBlend::Off);
    flow(&mut p, cid, id, &[CEL]);
    let before = effectcraft_effects::flow_lib::computed();
    let full = render_pan(&p, cid, FrameRate::FPS_30, &[1, 2, 3], 1.0, false);
    let half = render_pan(&p, cid, FrameRate::FPS_30, &[1, 2, 3], 0.5, false);
    assert_eq!(effectcraft_effects::flow_lib::computed() - before, 3, "pairs (0, 1), (1, 2), (2, 3), once each");
    assert_eq!((full[0].width, half[0].width), (16, 8));
}

/// A 60 fps comp with the 24 fps clip and Frame Blending on; Fill frames ▸ Auto at `quality` when
/// given, else Flow Retime with `vals`.
fn fill_setup(quality: Option<effectcraft_project::comp_ai::FillQuality>, vals: &[(&str, Value)]) -> (Project, ItemId) {
    let mut p = Project::default();
    p.settings.bit_depth = BitDepth::Bpc32;
    let mut comp = Comp::new(16, 8, FrameRate::new(60, 1), s(2.0));
    comp.enable_frame_blending = true;
    comp.ai = quality.map(|q| effectcraft_project::comp_ai::CompAi { fill: effectcraft_project::comp_ai::Fill::Auto, fill_quality: q, ..Default::default() });
    let cid = p.add_item("Comp", Label::Sandstone, None, ItemKind::Comp(comp.clone().into()));
    let fid = p.add_item("clip", Label::Aqua, None, ItemKind::Footage(clip("flow-retime-fill-good.mov")));
    let l = build::layer(&mut p, &comp, "clip", LayerSource::Footage { item: fid }, (16, 8), None);
    let id = l.id;
    p.comp_mut(cid).unwrap().layers.push(l);
    if quality.is_none() {
        flow(&mut p, cid, id, vals);
    }
    (p, cid)
}

/// Fill frames ▸ Auto with Good renders a 24 fps layer in a 60 fps comp exactly like the same
/// layer with an explicit Flow Retime (Cel Synth, Good, Drawings Auto): bit for bit, Full and
/// Half; Neural still renders Frame Blending ▸ AI (no interpolator here: Pixel Motion), not the
/// implicit instance.
#[test]
fn fill_good_equals_an_explicit_cel_synth() {
    let _t = classic_turn();
    let (good, cg) = fill_setup(Some(effectcraft_project::comp_ai::FillQuality::Good), &[]);
    // The implicit instance has Segment Anchors off (and
    // Tracking Prep None).
    let (explicit, ce) = fill_setup(
        None,
        &[CEL, ("quality", Value::Enum(1)), ("drawings", Value::Enum(1)), (flow_retime::SEGMENT_ANCHORS, Value::Bool(false)), ("trackingPrep", Value::Enum(0))],
    );
    let ks: Vec<i64> = (0..12).collect();
    for scale in [1.0, 0.5] {
        let a = render_pan(&good, cg, FrameRate::new(60, 1), &ks, scale, false);
        let b = render_pan(&explicit, ce, FrameRate::new(60, 1), &ks, scale, false);
        assert_eq!(hashes(&a), hashes(&b), "scale {scale}");
        // Comp frames 0 and 1 show source 0 and 0.4: an in-between, not the held frame.
        assert_ne!(hashes(&a[..1]), hashes(&a[1..2]), "Fill Good makes in-betweens");
    }
    let layer = good.comp(cg).unwrap().layers[0].clone();
    assert!(crate::comp_ai::fill_good(&good, good.comp(cg).unwrap(), &layer));
    assert!(!crate::comp_ai::fill_auto(&good, good.comp(cg).unwrap(), &layer), "Good is not Frame Blending ▸ AI");
    let (neural, cn) = fill_setup(Some(effectcraft_project::comp_ai::FillQuality::Neural), &[]);
    let nl = neural.comp(cn).unwrap().layers[0].clone();
    assert!(!crate::comp_ai::fill_good(&neural, neural.comp(cn).unwrap(), &nl));
    assert!(crate::comp_ai::fill_auto(&neural, neural.comp(cn).unwrap(), &nl));
    assert_ne!(crate::comp_ai::fill_key(&good, good.comp(cg).unwrap(), &layer), crate::comp_ai::fill_key(&neural, neural.comp(cn).unwrap(), &nl));
}

// ---------------------------------------------------------------- Best and Neural Flow ▸ Fused

/// An AI frame engine with a flow model (identity 1240, a zero flow) and `model` as the AI
/// Engine's interpolation model; it records whether each in-between request carried our flow,
/// and keys a request with a flow apart.
struct FlowMock {
    model: &'static str,
    flows: AtomicUsize,
    with_flow: std::sync::Mutex<Vec<bool>>,
    /// The flow model isn't installed (`flow_identity` None).
    no_model: AtomicBool,
    /// The frame ids of each flow request and of each in-between request.
    flow_ids: std::sync::Mutex<Vec<[u64; 2]>>,
    interp_ids: std::sync::Mutex<Vec<[u64; 2]>>,
    /// Each frame id with a digest of the pixels sent under it.
    sent: std::sync::Mutex<Vec<(u64, u64)>>,
    /// The engine's `flow_min_side`.
    min_side: std::sync::atomic::AtomicU32,
}

impl FlowMock {
    fn new(model: &'static str) -> Arc<FlowMock> {
        Arc::new(FlowMock {
            model,
            flows: AtomicUsize::new(0),
            with_flow: Default::default(),
            no_model: AtomicBool::new(false),
            flow_ids: Default::default(),
            interp_ids: Default::default(),
            sent: Default::default(),
            min_side: Default::default(),
        })
    }

    /// Notes the pixels each frame id of a request names.
    fn note(&self, ids: [u64; 2], a: &Image, b: &Image) {
        self.sent.lock().unwrap().extend([(ids[0], pixels_digest(a)), (ids[1], pixels_digest(b))]);
    }
}

/// A digest of `img`'s size and every value.
fn pixels_digest(img: &Image) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    (img.width, img.height).hash(&mut h);
    img.data.iter().flatten().for_each(|v| v.to_bits().hash(&mut h));
    h.finish()
}

impl FrameInterpolator for FlowMock {
    fn fingerprint(&self) -> u64 {
        9
    }
    fn model(&self) -> Option<String> {
        Some(self.model.to_string())
    }
    fn interpolate(&self, _: u64, a: &Image, _: &Image, t: f32) -> Option<Image> {
        Some(Image::filled(a.width, a.height, [t, 0.0, 0.0, 1.0]))
    }
    fn identity_with(&self, opts: &crate::ai::InterpOpts) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        (&opts.model, opts.flow.as_ref().map(|f| f.key)).hash(&mut h);
        if opts.model.is_none() && opts.flow.is_none() { self.identity() } else { h.finish() }
    }
    fn interpolate_with(
        &self,
        _: u64,
        ids: [u64; 2],
        a: &Image,
        b: &Image,
        t: f32,
        _: Option<&crate::ai::Near<'_>>,
        opts: &crate::ai::InterpOpts,
    ) -> Option<Image> {
        self.note(ids, a, b);
        self.interp_ids.lock().unwrap().push(ids);
        self.with_flow.lock().unwrap().push(opts.flow.is_some());
        Some(Image::filled(a.width, a.height, [t, if opts.flow.is_some() { 1.0 } else { 0.0 }, 0.0, 1.0]))
    }
    fn flow(&self, ids: [u64; 2], a: &Image, b: &Image) -> Option<crate::ai::NeuralFlow> {
        self.note(ids, a, b);
        self.flow_ids.lock().unwrap().push(ids);
        self.flows.fetch_add(1, Ordering::SeqCst);
        let (w, h) = (a.width as usize, a.height as usize);
        Some(crate::ai::NeuralFlow {
            field: effectcraft_flow::FlowField::zero(w, h),
            metric: [vec![0.0; w * h], vec![0.0; w * h]],
            model: "gmfss-union-flow".into(),
        })
    }
    fn flow_identity(&self) -> Option<u64> {
        (!self.no_model.load(Ordering::SeqCst)).then_some(1240)
    }
    fn flow_min_side(&self) -> u32 {
        self.min_side.load(Ordering::SeqCst)
    }
}

/// Removes the interpolator when a test ends (the caller holds the AI tests' turn).
struct Uninstall;

impl Drop for Uninstall {
    fn drop(&mut self) {
        set_interpolator(None);
    }
}

/// Fill frames ▸ Best renders exactly like an explicit Flow Retime (Cel Synth,
/// Best, Drawings Auto), Full and Half, and runs on the engine's neural flow; its cache key
/// differs from Good's.
#[test]
fn fill_best_equals_an_explicit_cel_synth_best() {
    use effectcraft_project::comp_ai::FillQuality;
    let _t = classic_turn();
    let m = FlowMock::new("gmfss-union");
    set_interpolator(Some(m.clone() as Arc<dyn FrameInterpolator>));
    let _u = Uninstall;
    let (best, cb) = fill_setup(Some(FillQuality::Best), &[]);
    // The implicit instance has Segment Anchors off (and
    // Tracking Prep None).
    let (explicit, ce) = fill_setup(
        None,
        &[CEL, ("quality", Value::Enum(2)), ("drawings", Value::Enum(1)), (flow_retime::SEGMENT_ANCHORS, Value::Bool(false)), ("trackingPrep", Value::Enum(0))],
    );
    let ks: Vec<i64> = (0..12).collect();
    for scale in [1.0, 0.5] {
        let a = render_pan(&best, cb, FrameRate::new(60, 1), &ks, scale, false);
        let b = render_pan(&explicit, ce, FrameRate::new(60, 1), &ks, scale, false);
        assert_eq!(hashes(&a), hashes(&b), "scale {scale}");
    }
    assert!(m.flows.load(Ordering::SeqCst) > 0, "Best asked the engine's flow model");
    let layer = best.comp(cb).unwrap().layers[0].clone();
    assert!(crate::comp_ai::fill_good(&best, best.comp(cb).unwrap(), &layer));
    let (good, cg) = fill_setup(Some(FillQuality::Good), &[]);
    let gl = good.comp(cg).unwrap().layers[0].clone();
    assert_ne!(crate::comp_ai::fill_key(&best, best.comp(cb).unwrap(), &layer), crate::comp_ai::fill_key(&good, good.comp(cg).unwrap(), &gl));
}

/// Best without a flow model: an export stops naming the step; a draft and
/// a viewer frame job show Good and stop nothing.
#[test]
fn best_without_a_flow_model_stops_an_export() {
    let _t = classic_turn();
    let (p, cid) = fill_setup(None, &[CEL, ("quality", Value::Enum(2)), ("drawings", Value::Enum(0))]);
    let (g, cg) = fill_setup(None, &[CEL, ("quality", Value::Enum(1)), ("drawings", Value::Enum(0))]);
    let n0 = crate::ai::failures();
    let draft = render_pan(&p, cid, FrameRate::new(60, 1), &[1], 1.0, true);
    assert_eq!(crate::ai::failures(), n0, "a draft doesn't count");
    let viewer = crate::ai::with_ticket(crate::ai::Ticket::new(crate::ai::RANK_VIEWER), || render_pan(&p, cid, FrameRate::new(60, 1), &[1], 1.0, false));
    assert_eq!(crate::ai::failures(), n0, "a viewer frame doesn't count");
    assert_eq!(hashes(&viewer), hashes(&render_pan(&g, cg, FrameRate::new(60, 1), &[1], 1.0, false)), "the viewer shows Good");
    let _ = draft;
    render_pan(&p, cid, FrameRate::new(60, 1), &[1], 1.0, false);
    assert!(crate::ai::failures() > n0, "an export counts the failure");
    assert!(crate::ai::last_failure().starts_with("An AI step failed: neural flow ("), "{}", crate::ai::last_failure());
    assert!(crate::ai::last_failure_is_step());
}

/// Neural Flow ▸ Fused hands a GMFSS model the pair's fused flow (its in-betweens
/// keyed apart from Model's own); RIFE gets no flow and keeps its key.
#[test]
fn fused_neural_flow_goes_to_gmfss_only() {
    let _t = classic_turn();
    for (model, popup, sent) in [("gmfss-union", 3u32, true), ("rife4.25", 2, false)] {
        let m = FlowMock::new(model);
        set_interpolator(Some(m.clone() as Arc<dyn FrameInterpolator>));
        let _u = Uninstall;
        let (mut p, cid, _, id) = setup(FrameBlend::Off);
        flow(&mut p, cid, id, &[("neuralModel", Value::Enum(popup)), ("neuralFlow", Value::Enum(1))]);
        let cache = LayerCache::default();
        let fused = render(&p, cid, FrameRate::FPS_30, &TIMES[..3], 1.0, &cache);
        assert!(!m.with_flow.lock().unwrap().is_empty(), "{model}: in-betweens were asked");
        assert!(m.with_flow.lock().unwrap().iter().all(|f| *f == sent), "{model}: {:?}", m.with_flow.lock().unwrap());
        // Model's own: a new request when the flow keyed the fused ones apart, none for RIFE.
        let n = m.with_flow.lock().unwrap().len();
        let (mut q, cq, _, iq) = setup(FrameBlend::Off);
        flow(&mut q, cq, iq, &[("neuralModel", Value::Enum(popup))]);
        let own = render(&q, cq, FrameRate::FPS_30, &TIMES[..3], 1.0, &cache);
        assert_eq!(m.with_flow.lock().unwrap().len() > n, sent, "{model}: Model's own asked again");
        assert_eq!(fused.iter().zip(&own).all(|(a, b)| a.data == b.data), !sent, "{model}");
    }
}

/// The neural flow of a pair that Neural Flow ▸ Fused asks for and the in-between
/// made on it name the pair's frames by the same ids (the AI frames' ids: footage and file frame),
/// so the worker keeps the frames for the second request. (The flow's order is the flow
/// library's key order, which is arbitrary for footage; the worker's kept flow serves an
/// in-between of the same order only, so only some pairs share it.)
#[test]
fn a_fused_neural_flow_names_the_pairs_frames_as_the_in_between_does() {
    let _t = classic_turn();
    let m = FlowMock::new("gmfss-union");
    set_interpolator(Some(m.clone() as Arc<dyn FrameInterpolator>));
    let _u = Uninstall;
    let (mut p, cid, _, id) = setup(FrameBlend::Off);
    flow(&mut p, cid, id, &[("neuralModel", Value::Enum(3)), ("neuralFlow", Value::Enum(1))]);
    render(&p, cid, FrameRate::FPS_30, &TIMES[..3], 1.0, &LayerCache::default());
    let (flows, interps) = (m.flow_ids.lock().unwrap().clone(), m.interp_ids.lock().unwrap().clone());
    assert!(!flows.is_empty() && !interps.is_empty(), "{flows:?} / {interps:?}");
    for ids in &flows {
        assert!(ids.iter().all(|k| *k != 0), "the flow request names its frames: {ids:?}");
        assert!(interps.iter().any(|i| i == ids || [i[1], i[0]] == *ids), "{ids:?} is not one of the in-between requests' pairs {interps:?}");
    }
    // The worker keys a frame by its id and its pixels (`frame_key`), so an
    // id must name the same pixels in both requests (the flow's working frames are the decoded
    // frames the in-between is made from), or nothing is shared.
    let sent = m.sent.lock().unwrap().clone();
    for (id, digest) in &sent {
        assert!(sent.iter().all(|(i, d)| i != id || d == digest), "frame id {id} names other pixels in another request");
    }
}

/// Best on a pair under the engine's floor doesn't ask its flow model and is no
/// failure (the fusion has the Good flow and the camera); an engine without a floor is asked.
#[test]
fn best_on_small_frames_skips_the_engines_flow_model() {
    let _t = classic_turn();
    let (p, cid) = fill_setup(None, &[CEL, ("quality", Value::Enum(2)), ("drawings", Value::Enum(0))]);
    for (floor, asked) in [(effectcraft_effects::flow_lib::NEURAL_MIN_SIDE, false), (0, true)] {
        effectcraft_effects::flow_lib::purge(); // no neural flow kept from the other case
        let m = FlowMock::new("gmfss-union");
        m.min_side.store(floor, Ordering::SeqCst);
        set_interpolator(Some(m.clone() as Arc<dyn FrameInterpolator>));
        let _u = Uninstall;
        let n0 = crate::ai::failures();
        let out = render_pan(&p, cid, FrameRate::new(60, 1), &[1, 2, 3], 1.0, false);
        assert_eq!(m.flows.load(Ordering::SeqCst) > 0, asked, "floor {floor}");
        assert_eq!(crate::ai::failures(), n0, "floor {floor}: no failure");
        assert_eq!(out.len(), 3);
    }
}

/// A Best layer (explicit, or Fill frames ▸ Best) rendered as Good while the
/// flow model was missing isn't served from the layer cache once the model is installed (the
/// interpolator stays the same, so its fingerprint doesn't move): the layer key folds the flow
/// model in.
#[test]
fn installing_the_flow_model_moves_a_best_layers_key() {
    use effectcraft_project::comp_ai::FillQuality;
    let _t = classic_turn();
    let (explicit, ce) = fill_setup(None, &[CEL, ("quality", Value::Enum(2)), ("drawings", Value::Enum(0))]);
    let (fused, cu) = fill_setup(None, &[("interp", Value::Enum(2)), ("neuralFlow", Value::Enum(1)), ("drawings", Value::Enum(0))]);
    let (fill, cf) = fill_setup(Some(FillQuality::Best), &[]);
    for (p, cid, what) in [(&explicit, ce, "Flow Retime at Best"), (&fused, cu, "Neural Flow ▸ Fused"), (&fill, cf, "Fill frames ▸ Best")] {
        effectcraft_effects::flow_lib::purge(); // no neural flow kept from an earlier case
        let m = FlowMock::new("gmfss-union");
        m.no_model.store(true, Ordering::SeqCst);
        set_interpolator(Some(m.clone() as Arc<dyn FrameInterpolator>));
        let _u = Uninstall;
        let cache = LayerCache::default();
        let run = || {
            let mut r = Renderer::new(p, &Pan, RenderOpts { scale: 1.0, ..RenderOpts::default() });
            r.cache = Some(&cache);
            crate::ai::with_ticket(crate::ai::Ticket::new(crate::ai::RANK_VIEWER), || {
                (0..6).map(|k| r.comp_frame(cid, FrameRate::new(60, 1).tick_of(k))).collect::<Vec<_>>()
            })
        };
        run();
        assert_eq!(m.flows.load(Ordering::SeqCst), 0, "{what}: no flow model, no neural flow");
        let before = cache.stats();
        run();
        assert_eq!(cache.stats().misses, before.misses, "{what}: the same state hits the layer cache");
        m.no_model.store(false, Ordering::SeqCst);
        let before = cache.stats();
        run();
        let after = cache.stats();
        assert!(after.misses > before.misses, "{what}: the frames made without the flow model were served from the layer cache ({before:?} → {after:?})");
        // The disk cache's comp key (as the viewer's) moves with the model too.
        let with = crate::disk_cache::comp_content_key(p, cid);
        m.no_model.store(true, Ordering::SeqCst);
        assert_ne!(crate::disk_cache::comp_content_key(p, cid), with, "{what}: the disk key");
    }
}

/// Cel Synth layers (explicit, Fill frames ▸ Good) carry the synthesis version in
/// their keys; Line Layer and Palette Snap each move the layer key and the disk cache's comp key.
#[test]
fn cel_synth_params_and_version_move_the_keys() {
    use effectcraft_project::comp_ai::FillQuality;
    let _t = classic_turn();
    let version = Some(effectcraft_flow::synth::cel_synth_identity());
    let key_of = |p: &Project, cid: ItemId| {
        let comp = p.comp(cid).unwrap();
        crate::ai::cel_synth_key(p, comp, &comp.layers[0])
    };
    let (cel, cc) = fill_setup(None, &[CEL, ("drawings", Value::Enum(0))]);
    let (fill, cf) = fill_setup(Some(FillQuality::Good), &[]);
    let (neural, cn) = fill_setup(None, &[("interp", Value::Enum(2))]);
    assert_eq!(key_of(&cel, cc), version);
    assert_eq!(key_of(&fill, cf), version);
    assert_eq!(key_of(&neural, cn), None);
    let base = crate::disk_cache::comp_content_key(&cel, cc);
    let layer_key = |p: &Project, cid: ItemId| {
        let comp = p.comp(cid).unwrap();
        let ctx = crate::EvalCtx::new(p, cid, comp, effectcraft_time::Tick(0));
        // A footage layer's processed frame is cached under its input key (its first effect: Flow
        // Retime).
        crate::cache::input_key(&ctx, &comp.layers[0], 1.0, false, false, 1)
    };
    let lk = layer_key(&cel, cc);
    assert!(lk.is_some());
    for (param, v) in [("lineLayer", Value::Bool(false)), ("paletteSnap", Value::Scalar(3.0))] {
        let (q, cq) = fill_setup(None, &[CEL, ("drawings", Value::Enum(0)), (param, v)]);
        assert_ne!(crate::disk_cache::comp_content_key(&q, cq), base, "{param}: the disk key");
        assert_ne!(layer_key(&q, cq), lk, "{param}: the layer key");
    }
}

/// Every Flow Retime layer's keys (layer, disk comp) hold its Tracking Prep's flow
/// options: a change of the occlusion term (`OccOpts::on()`, through the test hook) moves them for
/// Cel Synth and Motion Weighted with Tracking Prep ▸ Lines (in earlier versions neither moved: Motion
/// Weighted had no flow key at all), leaves Tracking Prep ▸ None alone (not any
/// more: None has the strict round trip too), and unchanged options keep every key bit-identical.
#[test]
fn flow_options_move_the_keys_of_flow_retime_layers() {
    use crate::ai::tests_flow_opts::OCC;
    let _t = classic_turn();
    let lines = ("trackingPrep", Value::Enum(2));
    let keys = |p: &Project, cid: ItemId| {
        let comp = p.comp(cid).unwrap();
        let ctx = crate::EvalCtx::new(p, cid, comp, effectcraft_time::Tick(0));
        (
            crate::ai::flow_opts_key(p, comp, &comp.layers[0]),
            crate::cache::input_key(&ctx, &comp.layers[0], 1.0, false, false, 1),
            crate::disk_cache::comp_content_key(p, cid),
        )
    };
    let cases = [
        ("cel synth, lines", fill_setup(None, &[CEL, ("drawings", Value::Enum(0)), lines.clone()]), true),
        ("motion weighted, lines", fill_setup(None, &[MW, ("drawings", Value::Enum(0)), lines.clone()]), true),
        // The strict round trip is on for every prep now (`flow::Tuning`), so
        // Tracking Prep ▸ None moves too (new instances are Lines: None is set).
        ("motion weighted, none", fill_setup(None, &[MW, ("drawings", Value::Enum(0)), ("trackingPrep", Value::Enum(0))]), true),
        ("fill frames good", fill_setup(Some(effectcraft_project::comp_ai::FillQuality::Good), &[]), true),
    ];
    for (what, (p, cid), moves) in &cases {
        let before = keys(p, *cid);
        assert!(before.0.is_some() && before.1.is_some(), "{what}: {before:?}");
        assert_eq!(keys(p, *cid), before, "{what}: unchanged options keep the keys");
        OCC.with(|c| c.set(Some(effectcraft_flow::OccOpts { round_trip_scale: 21.0, ..effectcraft_flow::OccOpts::on() })));
        let after = keys(p, *cid);
        OCC.with(|c| c.set(None));
        if *moves {
            assert_ne!(after.0, before.0, "{what}: the flow options key");
            assert_ne!(after.1, before.1, "{what}: the layer key");
            assert_ne!(after.2, before.2, "{what}: the disk key");
        } else {
            assert_eq!(after, before, "{what}: another prep's options");
        }
        assert_eq!(keys(p, *cid), before, "{what}: back");
    }
}

/// A Cel Synth render measures its pair's warp: `warp_rows` (what
/// `layer.flowRetimeInfo` reports) lists the pair afterwards, and only then.
#[test]
fn a_cel_synth_render_lists_its_pair_s_warp() {
    let _t = classic_turn();
    let (mut p, cid, _, id) = setup(FrameBlend::Off);
    flow(&mut p, cid, id, &[CEL]);
    let mut st = flow_retime::settings(&effectcraft_effects::Params::default());
    st.interp = flow_retime::Interp::CelSynth;
    // The new instance's Segment Anchors; and its Tracking Prep (Lines).
    st.prep = effectcraft_flow::Tuning::DEFAULT.tracking_prep.with_anchors(true);
    let rows = |p: &Project, st: &flow_retime::Settings| crate::flow_drawings::motion::warp_rows(p, &Greys, cid, id, st);
    let before = rows(&p, &st);
    render(&p, cid, FrameRate::FPS_30, &[1], 1.0, &LayerCache::default());
    let after = rows(&p, &st);
    assert!(after.len() > before.len(), "{before:?} → {after:?}");
    let r = after.iter().find(|r| (r.a, r.b) == (0, 1)).copied().unwrap_or_else(|| panic!("{after:?}"));
    assert!(r.score < 0.5 && r.fixed == Some(0), "grey frames don't warp: {r:?}");
    st.interp = flow_retime::Interp::Neural;
    assert!(rows(&p, &st).is_empty(), "Neural has no flow");
}

/// Every Flow Retime layer's keys (layer, disk comp) hold
/// `flow_warp::identity` (the warp detector's, the cels', the matching's and Auto Rigidity's
/// settings): Motion Weighted with Tracking Prep ▸ None, whose keys held no `CelOpts` /
/// `MatchOpts` before the review, moves with it too.
#[test]
fn the_warp_identity_moves_the_keys_of_flow_retime_layers() {
    use crate::ai::tests_flow_opts::WARP;
    let _t = classic_turn();
    let keys = |p: &Project, cid: ItemId| {
        let comp = p.comp(cid).unwrap();
        let ctx = crate::EvalCtx::new(p, cid, comp, effectcraft_time::Tick(0));
        (
            crate::ai::flow_opts_key(p, comp, &comp.layers[0]),
            crate::cache::input_key(&ctx, &comp.layers[0], 1.0, false, false, 1),
            crate::disk_cache::comp_content_key(p, cid),
        )
    };
    let cases = [
        ("motion weighted, none", fill_setup(None, &[MW, ("drawings", Value::Enum(0))])),
        ("cel synth, none", fill_setup(None, &[CEL, ("drawings", Value::Enum(0))])),
        ("fill frames good", fill_setup(Some(effectcraft_project::comp_ai::FillQuality::Good), &[])),
    ];
    for (what, (p, cid)) in &cases {
        let before = keys(p, *cid);
        WARP.with(|c| c.set(Some(effectcraft_effects::flow_warp::identity() ^ 1)));
        let after = keys(p, *cid);
        WARP.with(|c| c.set(None));
        assert_ne!(after.0, before.0, "{what}: the flow options key");
        assert_ne!(after.1, before.1, "{what}: the layer key");
        assert_ne!(after.2, before.2, "{what}: the disk key");
        assert_eq!(keys(p, *cid), before, "{what}: back");
    }
}

/// A footage Flow Retime layer's keys (layer, disk comp) moved when its
/// pairs began to run from their earlier file frame (`classic::pair_of`) instead of their lower
/// identity: the disk cache kept frames from before that measured some pairs the other way, so a
/// shot could mix both. A precomp's pairs (no file frames) keep their keys. Regression test: the
/// keys didn't move.
#[test]
fn file_order_pairs_move_the_keys_of_footage_flow_retime_layers() {
    use crate::ai::tests_flow_opts::BEFORE_FILE_ORDER;
    let _t = classic_turn();
    let keys = |p: &Project, cid: ItemId| {
        let comp = p.comp(cid).unwrap();
        let ctx = crate::EvalCtx::new(p, cid, comp, effectcraft_time::Tick(0));
        (
            crate::ai::flow_opts_key(p, comp, &comp.layers[0]),
            crate::cache::input_key(&ctx, &comp.layers[0], 1.0, false, false, 1),
            crate::disk_cache::comp_content_key(p, cid),
        )
    };
    let before = |p: &Project, cid: ItemId| {
        BEFORE_FILE_ORDER.with(|c| c.set(true));
        let k = keys(p, cid);
        BEFORE_FILE_ORDER.with(|c| c.set(false));
        k
    };
    let cases = [
        ("motion weighted", fill_setup(None, &[MW, ("drawings", Value::Enum(0))])),
        ("cel synth", fill_setup(None, &[CEL, ("drawings", Value::Enum(0))])),
        ("fill frames good", fill_setup(Some(effectcraft_project::comp_ai::FillQuality::Good), &[])),
    ];
    for (what, (p, cid)) in &cases {
        let (now, old) = (keys(p, *cid), before(p, *cid));
        assert!(now.0.is_some() && now.1.is_some(), "{what}: {now:?}");
        assert_ne!(now.0, old.0, "{what}: the flow options key");
        assert_ne!(now.1, old.1, "{what}: the layer key");
        assert_ne!(now.2, old.2, "{what}: the disk key");
        assert_eq!(keys(p, *cid), now, "{what}: back");
    }
    // A precomp layer's Flow Retime.
    let mut p = Project::default();
    p.settings.bit_depth = BitDepth::Bpc32;
    let comp = Comp::new(16, 8, FrameRate::FPS_30, s(2.0));
    let inner = p.add_item("inner", Label::Sandstone, None, ItemKind::Comp(comp.clone().into()));
    let cid = p.add_item("Comp", Label::Sandstone, None, ItemKind::Comp(comp.clone().into()));
    let l = build::layer(&mut p, &comp, "pre", LayerSource::Comp { item: inner }, (16, 8), None);
    let id = l.id;
    p.comp_mut(cid).unwrap().layers.push(l);
    flow(&mut p, cid, id, &[MW]);
    let now = keys(&p, cid);
    assert!(now.0.is_some(), "the precomp layer has a Flow Retime: {now:?}");
    assert_eq!(before(&p, cid), now, "a precomp's keys stay");
}

/// Fill frames' implicit Flow Retime keeps Segment Anchors off (Good and Best):
/// a comp's Fill frames renders as in earlier versions, and `flow_opts_key`'s plain None prep is the one
/// it runs.
#[test]
fn fill_frames_has_no_segment_anchors() {
    use effectcraft_project::comp_ai::FillQuality;
    for q in [FillQuality::Good, FillQuality::Best] {
        let g = crate::comp_ai::implicit_group_at(q).unwrap();
        assert_eq!(g.get(flow_retime::SEGMENT_ANCHORS).map(|p| p.value.clone()), Some(Value::Bool(false)), "{q:?}");
        let params =
            effectcraft_effects::Params { values: g.children.iter().filter_map(|c| c.as_prop().map(|p| (p.match_id.clone(), p.value.clone()))).collect() };
        assert!(!flow_retime::settings(&params).prep.anchored(), "{q:?}");
        // And no Tracking Prep (a new instance's is Lines): the flow
        // `ai::flow_opts_key` keys Fill frames with (`FlowOpts::prepped(Prep::None)`).
        assert_eq!(flow_retime::settings(&params).prep, effectcraft_flow::Prep::None, "{q:?}");
    }
}

/// Segment Anchors move a Flow Retime layer's flow options key (and its layer and
/// disk keys): on (a new instance) and off differ; an instance saved in earlier versions (the parameter
/// missing) keys exactly as with it off, so an old project's renders keep their keys.
#[test]
fn segment_anchors_move_the_flow_options_key() {
    let _t = classic_turn();
    let key = |p: &Project, cid: ItemId| {
        let comp = p.comp(cid).unwrap();
        let ctx = crate::EvalCtx::new(p, cid, comp, effectcraft_time::Tick(0));
        (
            crate::ai::flow_opts_key(p, comp, &comp.layers[0]),
            crate::cache::input_key(&ctx, &comp.layers[0], 1.0, false, false, 1),
            crate::disk_cache::comp_content_key(p, cid),
        )
    };
    let anchors = flow_retime::SEGMENT_ANCHORS;
    for interp in [CEL, MW] {
        let (on, c1) = fill_setup(None, &[interp.clone(), ("drawings", Value::Enum(0))]);
        let (off, c2) = fill_setup(None, &[interp.clone(), ("drawings", Value::Enum(0)), (anchors, Value::Bool(false))]);
        let (mut old, c3) = fill_setup(None, &[interp.clone(), ("drawings", Value::Enum(0))]);
        let lid = old.comp(c3).unwrap().layers[0].id;
        let fx = old.comp_mut(c3).unwrap().layer_mut(lid).unwrap().props.sub_mut("effects").unwrap();
        let Some(Node::Group(g)) = fx.children.get_mut(0) else { panic!("no instance") };
        g.children.retain(|c| c.match_id() != anchors);
        let (k_on, k_off, k_old) = (key(&on, c1), key(&off, c2), key(&old, c3));
        assert!(k_on.0.is_some());
        assert_ne!(k_on.0, k_off.0, "the flow options key");
        assert_ne!(k_on.1, k_off.1, "the layer key");
        assert_ne!(k_on.2, k_off.2, "the disk key");
        assert_eq!(k_old.0, k_off.0, "missing reads off");
    }
}

// ---------------------------------------------------------------- FG mattes

/// An FG Matte layer is rendered once per drawing at the working size (the pair's
/// in-betweens and a second pass reuse it), and the layered in-between differs from nothing but
/// stays a frame of the pan.
#[test]
fn an_fg_matte_layer_renders_once_per_drawing() {
    let _t = classic_turn();
    let (mut p, cid, _, id) = setup(FrameBlend::Off);
    let comp = p.comp(cid).unwrap().clone();
    let mid = p.add_item("matte", Label::Aqua, None, ItemKind::Footage(clip("flow-retime-fg-matte.mov")));
    let m = build::layer(&mut p, &comp, "matte", LayerSource::Footage { item: mid }, (16, 8), None);
    let matte = m.id;
    p.comp_mut(cid).unwrap().layers.push(m);
    flow(&mut p, cid, id, &[CEL, ("fgMatte1", Value::Layer(Some(matte.0)))]);
    let before = crate::flow_host::flow_layer_renders();
    let rate = FrameRate::new(60, 1);
    let a = render_pan(&p, cid, rate, &[1, 2], 1.0, false);
    assert_eq!(crate::flow_host::flow_layer_renders() - before, 2, "drawings 0 and 1");
    let b = render_pan(&p, cid, rate, &[1, 2], 1.0, false);
    assert_eq!(crate::flow_host::flow_layer_renders() - before, 2, "kept");
    assert_eq!(hashes(&a), hashes(&b));
}

// ---------------------------------------------------------------- a draft's flow miss is provisional

/// A draft viewer frame (a frame job's ticket) of Fill frames ▸ Good whose pair has
/// no flow yet shows the cross-fade and is provisional: no cache keeps it (the viewer's disk tier
/// doesn't fold the flow library's generation, and Good has no session-salted AI fingerprint).
/// Once a render measured the pair, the draft shows the in-between and may be kept. Regression
/// test: the cross-fade was kept as final.
#[test]
fn a_draft_viewer_frame_without_its_flow_is_provisional() {
    use crate::ai::{RANK_VIEWER, Ticket, with_ticket};
    let _t = classic_turn();
    let (p, cid) = fill_setup(Some(effectcraft_project::comp_ai::FillQuality::Good), &[]);
    let rate = FrameRate::new(60, 1);
    let viewer = || {
        let t = Ticket::new(RANK_VIEWER);
        let img = with_ticket(t.clone(), || render_pan(&p, cid, rate, &[1], 1.0, true));
        (t.is_provisional(), hashes(&img))
    };
    let (provisional, crossfade) = viewer();
    assert!(provisional, "the cross-fade of a missing flow is provisional");
    let before = estimates();
    render_pan(&p, cid, rate, &[1], 1.0, false);
    assert!(estimates() > before, "the full render measures the pair");
    let (provisional, drafted) = viewer();
    assert!(!provisional, "the pair's flow is there: the draft is final");
    assert_ne!(drafted, crossfade, "the draft shows the in-between");
}

/// Neural Flow ▸ Fused's draft viewer frame before the pair's fused flow exists
/// (the model's own flow then) is provisional; once a render fused it, the draft hands the model
/// that flow and is final.
#[test]
fn a_fused_draft_viewer_frame_without_its_flow_is_provisional() {
    use crate::ai::{RANK_VIEWER, Ticket, with_ticket};
    let _t = classic_turn();
    let m = FlowMock::new("gmfss-union");
    set_interpolator(Some(m.clone() as Arc<dyn FrameInterpolator>));
    let _u = Uninstall;
    let (mut p, cid, _, id) = setup(FrameBlend::Off);
    flow(&mut p, cid, id, &[("neuralModel", Value::Enum(3)), ("neuralFlow", Value::Enum(1))]);
    let at = FrameRate::FPS_30.tick_of(1);
    let viewer = || {
        let t = Ticket::new(RANK_VIEWER);
        let r = Renderer::new(&p, &Greys, RenderOpts { draft: true, ..RenderOpts::default() });
        with_ticket(t.clone(), || r.comp_frame(cid, at));
        (t.is_provisional(), m.with_flow.lock().unwrap().last().copied())
    };
    assert_eq!(viewer(), (true, Some(false)), "the model's own flow, provisional");
    Renderer::new(&p, &Greys, RenderOpts::default()).comp_frame(cid, at);
    assert_eq!(viewer(), (false, Some(true)), "the fused flow, final");
}

// ---------------------------------------------------------------- a draft's layered-flow miss is provisional

/// A draft viewer frame of a Flow Retime with a Track Layer (here a clip
/// panning the other way, `Pan`; it was the clip mirrored by its scale, which
/// a Track Layer doesn't see) before the Track Layer's field is measured shows a
/// stand-in (the pair's own flow, measured before the Track Layer was set) and is provisional;
/// once a full render made the field, the draft shows the full render's in-between and is final.
/// Regression test: the layered miss was kept as final.
#[test]
fn a_draft_viewer_frame_without_its_track_layer_field_is_provisional() {
    use crate::ai::{RANK_VIEWER, Ticket, with_ticket};
    let _t = classic_turn();
    let (mut p, cid, _, id) = setup(FrameBlend::Off);
    let comp = p.comp(cid).unwrap().clone();
    let tid = p.add_item("track", Label::Aqua, None, ItemKind::Footage(clip("flow-retime-track-2442.mov")));
    let tl = build::layer(&mut p, &comp, "track", LayerSource::Footage { item: tid }, (16, 8), None);
    let track = tl.id;
    p.comp_mut(cid).unwrap().layers.push(tl);
    flow(&mut p, cid, id, &[CEL]);
    let rate = FrameRate::new(60, 1);
    // The pair's own flow is measured: without a Track Layer the draft is final.
    render_pan(&p, cid, rate, &[1], 1.0, false);
    let viewer = |p: &Project| {
        let t = Ticket::new(RANK_VIEWER);
        let img = with_ticket(t.clone(), || render_pan(p, cid, rate, &[1], 1.0, true));
        (t.is_provisional(), hashes(&img))
    };
    assert!(!viewer(&p).0, "the pair's flow is there");
    let fx = p.comp_mut(cid).unwrap().layer_mut(id).unwrap().props.sub_mut("effects").unwrap();
    let Some(Node::Group(g)) = fx.children.get_mut(0) else { panic!("no Flow Retime") };
    g.get_mut(effectcraft_effects::flow_layers::TRACK_LAYER).unwrap().value = Value::Layer(Some(track.0));
    let (provisional, stand_in) = viewer(&p);
    assert!(provisional, "the stand-in for a Track Layer field not made yet is provisional");
    let full = hashes(&render_pan(&p, cid, rate, &[1], 1.0, false));
    let (provisional, drafted) = viewer(&p);
    assert!(!provisional, "the Track Layer field is there: the draft is final");
    assert_eq!(drafted, full, "the draft shows the Track Layer's in-between");
    assert_ne!(drafted, stand_in, "which isn't the stand-in");
}

// ---------------------------------------------------------------- a self_at source under Fill frames ▸ Good

/// The retimed frame `self_at` gives an effect first under Fill frames ▸
/// Good is kept in the layer cache under a key of its own (neither the source's nor the input
/// through the first effect), so an effect reading it again finds it.
/// Regression test: every copy ran the implicit retime again, uncached.
#[test]
fn the_retimed_frame_self_at_reads_is_kept_under_its_own_key() {
    use effectcraft_effects::EffectHost;
    let _t = classic_turn();
    let (mut p, cid) = fill_setup(Some(effectcraft_project::comp_ai::FillQuality::Good), &[]);
    let spec = effectcraft_effects::find(effectcraft_effects::facet::ID).unwrap();
    let mut next = p.next_id;
    let g = effectcraft_effects::instantiate(spec, &mut Ids(&mut next), spec.name, [16.0, 8.0]);
    p.next_id = next;
    p.comp_mut(cid).unwrap().layers[0].props.sub_mut("effects").unwrap().children.insert(0, g.into());
    let rate = FrameRate::new(60, 1);
    let at = rate.tick_of(3);
    let comp = p.comp(cid).unwrap();
    let ctx = crate::EvalCtx::new(&p, cid, comp, at);
    let layer = &comp.layers[0];
    let cache = LayerCache::default();
    let mut r = Renderer::new(&p, &Pan, RenderOpts::default());
    r.cache = Some(&cache);
    let host =
        crate::FxHost { r: &r, ctx: &ctx, layer, origin: ctx.effect_bounds(layer).1, index: Default::default(), stash: Default::default(), original: None };
    let got = host.self_at(layer.layer_time(at).seconds(), usize::MAX).expect("the stack before the effect");
    let key = crate::comp_ai::retimed_key(&r, &ctx, layer).expect("a key");
    let kept = cache.get(key).expect("the retimed frame is kept");
    assert!(kept.0.img.data == got.img.data, "the kept frame is the one read");
    let input = |n| r.content_key(&ctx, layer, crate::cache::input_key(&ctx, layer, r.raster_scale(&ctx, layer), false, false, n));
    assert_ne!(Some(key), input(0), "not the source's key");
    assert_ne!(Some(key), input(1), "not the key of the input through the effect");
    let raw = r.layer_input(&ctx, layer, 0).expect("the source");
    assert!(raw.img.data != got.img.data, "an in-between");
}

/// Viewer preview of a precomp Flow Retime renders nested frames at preview scale and stores the
/// flow under that working size, while Full / Export keeps `scale = 1.0` and never reuses it.
#[test]
fn precomp_flow_retime_scales_preview_and_keeps_export_full() {
    use effectcraft_effects::{EffectHost, flow_lib, flow_retime::classic};
    let _t = classic_turn();
    flow_lib::purge();
    let mut p = Project::default();
    p.settings.bit_depth = BitDepth::Bpc32;
    let inner = Comp::new(64, 32, FrameRate::FPS_24, s(2.0));
    let nid = p.add_item("Inner", Label::Sandstone, None, ItemKind::Comp(inner.clone().into()));
    let fid = p.add_item("clip", Label::Aqua, None, ItemKind::Footage(Footage { width: 64, height: 32, ..clip("precomp-flow-clip.mov") }));
    let fl = build::layer(&mut p, &inner, "clip", LayerSource::Footage { item: fid }, (64, 32), None);
    p.comp_mut(nid).unwrap().layers.push(fl);
    let outer = Comp::new(64, 32, FrameRate::FPS_30, s(2.0));
    let cid = p.add_item("Outer", Label::Sandstone, None, ItemKind::Comp(outer.clone().into()));
    let pl = build::layer(&mut p, &outer, "Inner", LayerSource::Comp { item: nid }, (64, 32), None);
    let lid = pl.id;
    p.comp_mut(cid).unwrap().layers.push(pl);
    flow(&mut p, cid, lid, &[("interp", Value::Enum(3))]);

    let viewer_ticket = crate::ai::Ticket::new(crate::ai::RANK_VIEWER);
    let comp = p.comp(cid).unwrap();
    let layer = &comp.layers[0];
    let at = FrameRate::FPS_30.tick_of(1);

    // Quarter viewer preview: `flow_preview_size` is (16, 8) and `flow_pixels` returns a 16x8 image.
    let c0 = flow_lib::computed();
    crate::ai::with_ticket(viewer_ticket, || {
        let r = Renderer::new(&p, &Greys, RenderOpts { scale: 0.25, ..RenderOpts::default() });
        let ctx = crate::EvalCtx::new(&p, cid, comp, at);
        let host = crate::FxHost { r: &r, ctx: &ctx, layer, origin: [0.0; 2], index: Default::default(), stash: Default::default(), original: None };
        assert_eq!(host.flow_preview_size(), Some((16, 8)));
        assert_eq!(host.flow_nominal_size(), Some((64, 32)));
        let px = host.flow_pixels(0).expect("quarter precomp pixels");
        assert_eq!((px.width, px.height), (16, 8));
        let out = r.comp_frame(cid, at);
        assert_eq!((out.width, out.height), (16, 8));
    });
    let c1 = flow_lib::computed();
    assert!(c1 > c0, "quarter preview computed its flow");

    // Export (no ticket) at scale 1.0: `flow_preview_size` is None, and export does NOT reuse quarter flow.
    let r_full = Renderer::new(&p, &Greys, RenderOpts::default());
    let ctx_full = crate::EvalCtx::new(&p, cid, comp, at);
    let host_full = crate::FxHost { r: &r_full, ctx: &ctx_full, layer, origin: [0.0; 2], index: Default::default(), stash: Default::default(), original: None };
    assert_eq!(host_full.flow_preview_size(), None);
    let px_full = host_full.flow_pixels(0).expect("full precomp pixels");
    assert_eq!((px_full.width, px_full.height), (64, 32));
    let out_full = r_full.comp_frame(cid, at);
    assert_eq!((out_full.width, out_full.height), (64, 32));
    let c2 = flow_lib::computed();
    assert!(c2 > c1, "export computed its own full-resolution flow rather than reusing quarter preview");
    let _ = classic::estimates();
}

#[test]
fn footage_flow_retime_scales_preview_and_keeps_export_full() {
    use effectcraft_effects::EffectHost;
    let _t = classic_turn();
    let mut p = Project::default();
    let c = Comp::new(64, 32, FrameRate::FPS_30, s(2.0));
    let cid = p.add_item("C", Label::Sandstone, None, ItemKind::Comp(c.clone().into()));
    let fid = p.add_item("clip", Label::Aqua, None, ItemKind::Footage(Footage { width: 64, height: 32, ..clip("footage-scale.mov") }));
    let fl = build::layer(&mut p, &c, "clip", LayerSource::Footage { item: fid }, (64, 32), None);
    let lid = fl.id;
    p.comp_mut(cid).unwrap().layers.push(fl);
    flow(&mut p, cid, lid, &[("interp", Value::Enum(3))]);

    let comp = p.comp(cid).unwrap();
    let layer = &comp.layers[0];
    let at = FrameRate::FPS_30.tick_of(1);
    let viewer_ticket = crate::ai::Ticket::new(crate::ai::RANK_VIEWER);
    crate::ai::with_ticket(viewer_ticket, || {
        let r = Renderer::new(&p, &Greys, RenderOpts { scale: 0.25, ..RenderOpts::default() });
        let ctx = crate::EvalCtx::new(&p, cid, comp, at);
        let host = crate::FxHost { r: &r, ctx: &ctx, layer, origin: [0.0; 2], index: Default::default(), stash: Default::default(), original: None };
        assert_eq!(host.flow_preview_size(), Some((16, 8)));
        assert_eq!(host.flow_nominal_size(), Some((64, 32)));
        let px = host.flow_pixels(0).expect("quarter footage pixels");
        assert_eq!((px.width, px.height), (16, 8));
    });
    let r_full = Renderer::new(&p, &Greys, RenderOpts::default());
    let ctx_full = crate::EvalCtx::new(&p, cid, comp, at);
    let host_full = crate::FxHost { r: &r_full, ctx: &ctx_full, layer, origin: [0.0; 2], index: Default::default(), stash: Default::default(), original: None };
    assert_eq!(host_full.flow_preview_size(), None);
    assert_eq!(host_full.flow_nominal_size(), None);
    let px_full = host_full.flow_pixels(0).expect("full footage pixels");
    assert_eq!((px_full.width, px_full.height), (64, 32));
}

/// Multi-slot `COMP_MEMO` keeps recent precomp frames across `(a, b)` pair lookups on the same thread.
#[test]
fn comp_memo_lru_keeps_recent_pair_frames() {
    use effectcraft_effects::EffectHost;
    let _t = classic_turn();
    let mut p = Project::default();
    let inner = Comp::new(32, 16, FrameRate::FPS_30, s(2.0));
    let nid = p.add_item("Inner", Label::Sandstone, None, ItemKind::Comp(inner.clone().into()));
    let fid = p.add_item("clip", Label::Aqua, None, ItemKind::Footage(Footage { width: 32, height: 16, ..clip("memo-lru.mov") }));
    let fl = build::layer(&mut p, &inner, "clip", LayerSource::Footage { item: fid }, (32, 16), None);
    p.comp_mut(nid).unwrap().layers.push(fl);
    let outer = Comp::new(32, 16, FrameRate::FPS_30, s(2.0));
    let cid = p.add_item("Outer", Label::Sandstone, None, ItemKind::Comp(outer.clone().into()));
    let pl = build::layer(&mut p, &outer, "Inner", LayerSource::Comp { item: nid }, (32, 16), None);
    p.comp_mut(cid).unwrap().layers.push(pl);

    let ticket = crate::ai::Ticket::new(crate::ai::RANK_VIEWER);
    crate::ai::with_ticket(ticket, || {
        let r = Renderer::new(&p, &Greys, RenderOpts { scale: 0.5, ..RenderOpts::default() });
        let comp = p.comp(cid).unwrap();
        let ctx = crate::EvalCtx::new(&p, cid, comp, Tick::ZERO);
        let layer = &comp.layers[0];
        let host = crate::FxHost { r: &r, ctx: &ctx, layer, origin: [0.0; 2], index: Default::default(), stash: Default::default(), original: None };
        let n0 = crate::ai_fx_host::comp_renders_here();
        assert!(host.flow_pixels(0).is_some());
        assert!(host.flow_pixels(1).is_some());
        assert_eq!(crate::ai_fx_host::comp_renders_here() - n0, 2);
        // Re-fetching frame 0 after frame 1 must hit the LRU without re-rendering.
        assert!(host.flow_pixels(0).is_some());
        assert_eq!(crate::ai_fx_host::comp_renders_here() - n0, 2);
    });
}

/// A cancelled frame ticket aborts Flow Retime source fetching and pair computation cooperatively.
#[test]
fn cancelled_ticket_aborts_flow_pixels_and_pair_flow() {
    use effectcraft_effects::{EffectHost, flow_lib, flow_retime::classic};
    let _t = classic_turn();
    flow_lib::purge();
    let (mut p, cid, _, lid) = setup(FrameBlend::Off);
    flow(&mut p, cid, lid, &[("interp", Value::Enum(3))]);
    let ticket = crate::ai::Ticket::new(crate::ai::RANK_VIEWER);
    ticket.cancel();
    let before = flow_lib::computed();
    crate::ai::with_ticket(ticket, || {
        let r = Renderer::new(&p, &Greys, RenderOpts::default());
        let comp = p.comp(cid).unwrap();
        let ctx = crate::EvalCtx::new(&p, cid, comp, FrameRate::FPS_30.tick_of(1));
        let layer = &comp.layers[0];
        let host = crate::FxHost { r: &r, ctx: &ctx, layer, origin: [0.0; 2], index: Default::default(), stash: Default::default(), original: None };
        assert!(host.cancelled());
        assert!(host.flow_pixels(0).is_none());
        let frames = classic::HostFrames { h: &host, source: 0xDEAD_BEEF };
        assert!(classic::pair_flow(&frames, 0, 1, flow_retime::Quality::Good, &*flow_lib::estimator(), false).is_none());
    });
    assert_eq!(flow_lib::computed(), before);
}
