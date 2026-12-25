//! Motion Weighted / Cel Synth through a host stub: the flow per pair, its cache,
//! holds, the cut guard, drafts (the renderer's side: `effectcraft-render` `tests_flow_retime`).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, MutexGuard};

use effectcraft_keyframe::Value;

use super::*;
use crate::flow_retime::{DrawingsState, ID, SourcePos};
use crate::{EffectEnv, LayerPixels, run_fx};

/// The tests share the process-wide cache and counter: one at a time.
fn turn() -> MutexGuard<'static, ()> {
    // The flow library's turn (its tests share the tiers too).
    crate::flow_lib::tests::turn()
}

/// A smooth texture (features of 6-40 px).
fn texture(x: f64, y: f64) -> f32 {
    (0.5 + 0.2 * (x * 0.21 + y * 0.07).sin() + 0.15 * (x * 0.05 - y * 0.19).cos() + 0.1 * (x * 0.11 + y * 0.13).sin()) as f32
}

/// Source frame `k` at `scale` (1: the full 128 × 96 source) of a pan of 3 px per frame; frames
/// from `cut` on are another picture.
fn frame(k: i64, scale: f64, cut: Option<i64>) -> Image {
    let (w, h) = ((128.0 * scale) as u32, (96.0 * scale) as u32);
    let mut img = Image::new(w, h);
    let other = cut.is_some_and(|c| k >= c);
    for y in 0..h {
        for x in 0..w {
            let (sx, sy) = ((x as f64 + 0.5) / scale, (y as f64 + 0.5) / scale);
            if other {
                let v = texture(sy * 1.7, sx * 0.6);
                img.set(x, y, [1.0 - v, 0.1, 0.4 * v, 1.0]);
            } else {
                let v = texture(sx - 3.0 * k as f64, sy);
                img.set(x, y, [v, v * 0.8, 1.0 - v, 1.0]);
            }
        }
    }
    img
}

/// A layer of 48 frames whose timing lands at `at`; `scale` is the preview resolution.
struct Host {
    at: f64,
    id: u64,
    scale: f64,
    cut: Option<i64>,
    threshold: Option<f32>,
    draft: bool,
    pixels: AtomicUsize,
    /// The flow model's identity (`None`: no model) and its neural flows asked.
    model: Option<u64>,
    neural: AtomicUsize,
    failed: std::sync::Mutex<Vec<String>>,
}

impl Host {
    fn new(at: f64, id: u64) -> Host {
        Host {
            at,
            id,
            scale: 1.0,
            cut: None,
            threshold: None,
            draft: false,
            pixels: AtomicUsize::new(0),
            model: None,
            neural: AtomicUsize::new(0),
            failed: Default::default(),
        }
    }
}

/// A neural flow model that answers the pan's exact motion (3 px per frame).
struct Pan;

impl crate::flow_lib::NeuralSource for Pan {
    fn identity(&self) -> Option<u64> {
        Some(77)
    }
    fn flow(&self, _: [i64; 2], a: &Image, _: &Image) -> Option<effectcraft_flow::FlowField> {
        let (w, h) = (a.width as usize, a.height as usize);
        let mut f = effectcraft_flow::FlowField::zero(w, h);
        f.fw = vec![[3.0, 0.0]; w * h];
        f.bw = vec![[-3.0, 0.0]; w * h];
        Some(f)
    }
}

impl EffectHost for Host {
    fn layer(&self, _: u64, _: bool) -> Option<LayerPixels> {
        None
    }
    fn audio(&self, _: u64, _: f64, _: usize, _: u32) -> Option<Vec<f32>> {
        None
    }
    fn source_position(&self, _: f64) -> Option<SourcePos> {
        Some(SourcePos { frame: self.at, rate: 24.0, frames: 48, id: self.id, precomp: false })
    }
    fn self_frame(&self, k: i64, _: usize) -> Option<Buf> {
        Some(Buf { img: frame(k, self.scale, self.cut), offset: [0.0; 2], scale: self.scale, draw_scale: 1.0 })
    }
    fn drawings(&self) -> DrawingsState {
        DrawingsState::EveryFrame
    }
    fn draft(&self) -> bool {
        self.draft
    }
    fn cut_threshold(&self) -> Option<f32> {
        self.threshold
    }
    fn flow_pixels(&self, k: i64) -> Option<Arc<Image>> {
        self.pixels.fetch_add(1, Ordering::SeqCst);
        Some(Arc::new(frame(k, 1.0, self.cut)))
    }
    fn flow_model(&self) -> Option<u64> {
        self.model
    }
    fn neural_flow(&self, source: u64, a: i64, b: i64) -> Option<(Arc<PairFlow>, bool)> {
        self.model?;
        self.neural.fetch_add(1, Ordering::SeqCst);
        crate::flow_lib::neural(&Pan, &HostFrames { h: self, source }, a, b)
    }
    fn ai_step_failed(&self, why: &str) {
        self.failed.lock().unwrap().push(why.to_string());
    }
}

/// Flow Retime with `vals` (Drawings ▸ Every frame) over `h`.
fn run(h: &Host, vals: &[(&str, Value)]) -> Buf {
    let mut all = vec![("drawings", Value::Enum(0))];
    all.extend(vals.iter().cloned());
    let blank = Image::filled((128.0 * h.scale) as u32, (96.0 * h.scale) as u32, [0.0; 4]);
    run_fx(ID, &all, blank, 0.5, EffectEnv { host: Some(h), ..Default::default() })
}

const CEL: (&str, Value) = ("interp", Value::Enum(4));
const MW: (&str, Value) = ("interp", Value::Enum(3));

/// Mean absolute difference inside a 16 px border.
fn mad(a: &Image, b: &Image) -> f32 {
    let (w, h) = (a.width, a.height);
    let (mut s, mut n) = (0.0f32, 0.0f32);
    for y in 16..h - 16 {
        for x in 16..w - 16 {
            let (p, q) = (a.get(x as i64, y as i64), b.get(x as i64, y as i64));
            s += (0..3).map(|k| (p[k] - q[k]).abs()).sum::<f32>();
            n += 3.0;
        }
    }
    s / n
}

/// Both modes make the pan's in-between (close to the truth, far from either drawing), and
/// every frame of one pair shares one flow.
#[test]
fn both_modes_interpolate_a_pan_with_one_flow_per_pair() {
    let _t = turn();
    let before = estimates();
    let truth = |at: f64| {
        let mut img = Image::new(128, 96);
        for y in 0..96 {
            for x in 0..128 {
                let v = texture(x as f64 + 0.5 - 3.0 * at, y as f64 + 0.5);
                img.set(x, y, [v, v * 0.8, 1.0 - v, 1.0]);
            }
        }
        img
    };
    for (i, at) in [5.25, 5.5, 5.75].into_iter().enumerate() {
        let h = Host::new(at, 0x1200_0001);
        let cel = run(&h, &[CEL]);
        let mw = run(&h, &[MW]);
        let gt = truth(at);
        for (name, out) in [("cel synth", &cel), ("motion weighted", &mw)] {
            let e = mad(&out.img, &gt);
            assert!(e < 0.01, "{name} at {at}: {e}");
            assert!(mad(&out.img, &frame(5, 1.0, None)) > 3.0 * e && mad(&out.img, &frame(6, 1.0, None)) > 3.0 * e, "{name} at {at} moves");
        }
        assert_eq!(estimates() - before, 1, "one flow for the pair (frame {i})");
    }
    // Good and Draft are separate flows.
    run(&Host::new(5.5, 0x1200_0001), &[CEL, ("quality", Value::Enum(0))]);
    assert_eq!(estimates() - before, 2);
}

/// A Half preview and a Full render of one pair share its flow (the flow is measured on the
/// full-resolution source at the working size, whatever the buffer).
#[test]
fn half_and_full_share_the_flow() {
    let _t = turn();
    let before = estimates();
    let full = Host::new(7.5, 0x1200_0002);
    let half = Host { scale: 0.5, ..Host::new(7.5, 0x1200_0002) };
    let a = run(&full, &[CEL]);
    let b = run(&half, &[CEL]);
    assert_eq!(estimates() - before, 1);
    assert_eq!(half.pixels.load(Ordering::SeqCst), 0, "the Half render reused the Full one's flow");
    assert_eq!((b.img.width, b.img.height, b.scale), (64, 48, 0.5));
    assert_eq!((a.img.width, a.img.height, a.scale), (128, 96, 1.0));
}

/// Holds never measure a flow: a whole frame, and Hold / Blend.
#[test]
fn holds_compute_no_flow() {
    let _t = turn();
    let before = estimates();
    for at in [0.0, 9.0, 47.0] {
        let h = Host::new(at, 0x1200_0003);
        for interp in [CEL, MW] {
            let out = run(&h, &[interp]);
            assert_eq!(out.img, frame(at as i64, 1.0, None));
        }
        assert_eq!(h.pixels.load(Ordering::SeqCst), 0);
    }
    run(&Host::new(9.5, 0x1200_0003), &[("interp", Value::Enum(1))]);
    assert_eq!(estimates(), before);
}

/// A cut between two drawings holds the nearer one with Hold at Cuts ▸ Auto and the AI Engine's
/// threshold, and with On; Off (and Auto without a threshold: no AI engine) interpolates.
#[test]
fn a_cut_is_held_unless_the_guard_is_off() {
    let _t = turn();
    let at = |frame: f64, threshold: Option<f32>| Host { cut: Some(11), threshold, ..Host::new(frame, 0x1200_0004) };
    let held = |b: &Buf, k: i64| b.img == frame(k, 1.0, Some(11));
    // The fail-safe off throughout, so only the cut guard can hold (an unmatchable pair would
    // otherwise hold tile by tile).
    let free = ("holdBelow", Value::Scalar(0.0));
    // Auto with a threshold.
    assert!(held(&run(&at(10.25, Some(0.35)), &[CEL, free.clone()]), 10));
    assert!(held(&run(&at(10.75, Some(0.35)), &[MW, free.clone()]), 11));
    // On without the engine's threshold: 0.35.
    assert!(held(&run(&at(10.25, None), &[CEL, ("holdAtCuts", Value::Enum(1)), free.clone()]), 10));
    // Off, and Auto without a threshold: in-betweens.
    let off = run(&at(10.25, Some(0.35)), &[CEL, ("holdAtCuts", Value::Enum(2)), free.clone()]);
    assert!(!held(&off, 10) && !held(&off, 11));
    let none = run(&at(10.25, None), &[CEL, free]);
    assert!(!held(&none, 10) && !held(&none, 11));
    // The pair really is a cut, and the pan pair isn't. a new instance's Good
    // pair is keyed with its Segment Anchors.
    let pair_key = |s: u64, a: u64, b: u64| {
        let req = crate::flow_lib::FlowReq::prepped(Quality::Good, effectcraft_flow::Prep::LinesAnchored, None); // Lines
        crate::flow_lib::pair_key(s, a, b, &req, Backend::Cpu)
    };
    let k = pair_key(0x1200_0004, 10, 11);
    let d = cached(&k).unwrap().dissimilarity;
    assert!(d > 0.35, "{d}");
    run(&at(5.5, Some(0.35)), &[CEL]);
    assert!(cached(&pair_key(0x1200_0004, 5, 6)).unwrap().dissimilarity < 0.35);
}

#[test]
fn cut_thresholds() {
    assert_eq!(cut_threshold(None, Some(0.5)), Some(0.5));
    assert_eq!(cut_threshold(None, None), None);
    assert_eq!(cut_threshold(None, Some(0.0)), None, "0 is off");
    assert_eq!(cut_threshold(Some(true), None), Some(CUT_GUARD_ON));
    assert_eq!(cut_threshold(Some(true), Some(0.2)), Some(0.2));
    assert_eq!(cut_threshold(Some(false), Some(0.2)), None);
}

/// Scrubbing doesn't measure flows: a pair without one cross-fades; once measured it is used.
#[test]
fn drafts_cross_fade_until_the_pair_has_a_flow() {
    let _t = turn();
    let before = estimates();
    let draft = Host { draft: true, ..Host::new(12.5, 0x1200_0005) };
    let out = run(&draft, &[CEL]);
    let mixed = effectcraft_raster::flow::mix(&frame(12, 1.0, None), &frame(13, 1.0, None), 0.5);
    assert_eq!(out.img, mixed);
    assert_eq!(estimates(), before);
    let full = run(&Host::new(12.5, 0x1200_0005), &[CEL]);
    assert_eq!(run(&draft, &[CEL]).img, full.img, "the draft uses the flow once it exists");
    assert_eq!(estimates() - before, 1);
}

/// Deterministic: the same in-between twice is the same bits, cached or not.
#[test]
fn cel_synth_is_deterministic() {
    let _t = turn();
    let h = Host::new(20.4, 0x1200_0006);
    let a = run(&h, &[CEL]);
    clear_cache();
    let b = run(&h, &[CEL]);
    assert_eq!(a.img, b.img);
}

// ---------------------------------------------------------------- Quality ▸ Best

const BEST: (&str, Value) = ("quality", Value::Enum(2));

/// Best fuses the pair's Good flow with the (mock) neural flow and the camera's motion: the pan's
/// in-between, one fused entry per pair (the second frame of the pair computes nothing and asks
/// the model nothing), keyed apart from Good.
#[test]
fn best_fuses_the_neural_flow_and_caches_it() {
    let _t = turn();
    crate::flow_lib::purge();
    let before = estimates();
    let mut h = Host::new(5.5, 0x1240_0001);
    h.model = Some(77);
    let out = run(&h, &[CEL, BEST]);
    assert!(h.failed.lock().unwrap().is_empty());
    assert_eq!(h.neural.load(Ordering::SeqCst), 1);
    assert_eq!(estimates() - before, 2, "the Good flow and the fused one");
    let good = run(&Host::new(5.5, 0x1240_0001), &[CEL]);
    assert_eq!(estimates() - before, 2, "Good is the cached input");
    // Both close to the pan's in-between (the truth: frame 5 moved 1.5 px).
    let mut truth = Image::new(128, 96);
    for y in 0..96 {
        for x in 0..128 {
            let v = texture(x as f64 + 0.5 - 16.5, y as f64 + 0.5);
            truth.set(x, y, [v, v * 0.8, 1.0 - v, 1.0]);
        }
    }
    assert!(mad(&out.img, &truth) < 0.01 && mad(&good.img, &truth) < 0.01);
    let mut h2 = Host::new(5.25, 0x1240_0001);
    h2.model = Some(77);
    run(&h2, &[CEL, BEST]);
    assert_eq!((estimates() - before, h2.neural.load(Ordering::SeqCst)), (2, 0), "cached: no fusion, no model");
    // Another flow model is another entry.
    let mut h3 = Host::new(5.5, 0x1240_0001);
    h3.model = Some(78);
    run(&h3, &[CEL, BEST]);
    assert_eq!(estimates() - before, 3);
}

/// Without the flow model Best shows Good: a viewer frame as Good's, and a final render names the
/// missing step (`ai_step_failed`); a draft says nothing.
#[test]
fn best_without_a_model_shows_good_and_names_the_step() {
    let _t = turn();
    let h = Host::new(5.5, 0x1240_0002);
    let best = run(&h, &[CEL, BEST]);
    let good = run(&Host::new(5.5, 0x1240_0002), &[CEL]);
    assert_eq!(best.img.data, good.img.data);
    let failed = h.failed.lock().unwrap().clone();
    assert_eq!(failed.len(), 1);
    assert!(failed[0].starts_with("An AI step failed: neural flow ("), "{failed:?}");
    let mut d = Host::new(5.5, 0x1240_0002);
    d.draft = true;
    run(&d, &[CEL, BEST]);
    assert!(d.failed.lock().unwrap().is_empty(), "drafts never stop anything");
}

/// A failing neural flow (the model is there, its answer isn't) names the step too.
#[test]
fn a_failing_neural_flow_names_the_step() {
    struct NoAnswer;
    impl NeuralPairs for NoAnswer {
        fn model(&self) -> Option<u64> {
            Some(5)
        }
        fn neural(&self, _: i64, _: i64) -> Option<(Arc<PairFlow>, bool)> {
            None
        }
    }
    let _t = turn();
    let h = Host::new(5.5, 0x1240_0003);
    let est = crate::flow_lib::CpuEstimator;
    match best_flow(&HostFrames { h: &h, source: 0x1240_0003 }, 5, 6, &est, false, &NoAnswer) {
        Best::Failed(why) => assert!(why.contains("ML worker"), "{why}"),
        other => panic!("{other:?}"),
    }
    assert!(matches!(best_flow(&HostFrames { h: &h, source: 0x1240_0003 }, 5, 6, &est, true, &NoAnswer), Best::Miss));
}

/// A neural source over the pan that counts its questions and reports a floor.
struct Floor<'a> {
    h: &'a Host,
    source: u64,
    floor: u32,
    asked: AtomicUsize,
}

impl NeuralPairs for Floor<'_> {
    fn model(&self) -> Option<u64> {
        Some(77)
    }
    fn neural(&self, a: i64, b: i64) -> Option<(Arc<PairFlow>, bool)> {
        self.asked.fetch_add(1, Ordering::SeqCst);
        crate::flow_lib::neural(&Pan, &HostFrames { h: self.h, source: self.source }, a, b)
    }
    fn min_side(&self) -> u32 {
        self.floor
    }
}

// The 128 × 96 pair of these tests is a small one.
const _: () = assert!(crate::flow_lib::NEURAL_MIN_SIDE > 96);

/// GMFlow's field is noise on small frames: a pair whose short side is under the
/// engine's floor ([`crate::flow_lib::NEURAL_MIN_SIDE`]) is fused from the Good flow and the
/// camera's motion, and the model isn't asked; a pair at the floor asks it.
#[test]
fn a_pair_under_the_floor_is_fused_without_the_neural_flow() {
    let _t = turn();
    let h = Host::new(5.5, 0x2100_0001);
    let est = crate::flow_lib::CpuEstimator;
    let small = Floor { h: &h, source: 0x2100_0001, floor: crate::flow_lib::NEURAL_MIN_SIDE, asked: AtomicUsize::new(0) };
    let Best::Flow(pf, _) = best_flow(&HostFrames { h: &h, source: 0x2100_0001 }, 5, 6, &est, false, &small) else { panic!("a fused flow") };
    assert_eq!(small.asked.load(Ordering::SeqCst), 0, "the model isn't asked for a small pair");
    assert_eq!((pf.field.w, pf.field.h), (128, 96));
    let mid = pf.field.fw[48 * 128 + 64];
    assert!((mid[0] - 3.0).abs() < 0.5 && mid[1].abs() < 0.5, "the pan, from the Good flow and the camera: {mid:?}");
    // The same pair with a floor it reaches (its short side): the model is asked.
    let at = Floor { h: &h, source: 0x2100_0002, floor: 96, asked: AtomicUsize::new(0) };
    assert!(matches!(best_flow(&HostFrames { h: &h, source: 0x2100_0002 }, 5, 6, &est, false, &at), Best::Flow(..)));
    assert_eq!(at.asked.load(Ordering::SeqCst), 1);
    // And one under a floor of one pixel more than its short side is not.
    let under = Floor { h: &h, source: 0x2100_0003, floor: 97, asked: AtomicUsize::new(0) };
    assert!(matches!(best_flow(&HostFrames { h: &h, source: 0x2100_0003 }, 5, 6, &est, false, &under), Best::Flow(..)));
    assert_eq!(under.asked.load(Ordering::SeqCst), 0);
}

/// Best with Segment Anchors (`Prep::NoneAnchored`): the fusion gets the anchor
/// field (from the drawings' cels) as a fourth candidate, `Anchored`, beside the anchored Good
/// field; without them it doesn't; the fused key moves with the matching options.
#[test]
fn best_with_segment_anchors_fuses_the_anchored_candidate() {
    use effectcraft_flow::{CandidateKind, Prep};
    struct Kinds(std::sync::Mutex<Vec<Vec<CandidateKind>>>);
    impl Estimator for Kinds {
        fn backend(&self) -> Backend {
            Backend::Cpu
        }
        fn good(&self, a: &Image, b: &Image) -> Option<(FlowField, Backend)> {
            crate::flow_lib::CpuEstimator.good(a, b)
        }
        fn fuse_with(&self, a: &Image, b: &Image, c: &[effectcraft_flow::Candidate], o: &effectcraft_flow::FuseOpts) -> Option<(FlowField, Backend)> {
            self.0.lock().unwrap().push(c.iter().map(|c| c.kind).collect());
            effectcraft_flow::fuse(a, b, c, o).ok().map(|f| (f, Backend::Cpu))
        }
    }
    let _t = turn();
    let h = Host::new(5.5, 0x2120_0001);
    let est = Kinds(Default::default());
    let floor = crate::flow_lib::NEURAL_MIN_SIDE;
    let nn = Floor { h: &h, source: 0x2120_0001, floor, asked: AtomicUsize::new(0) };
    let src = HostFrames { h: &h, source: 0x2120_0001 };
    assert!(matches!(best_flow_prep(&src, 5, 6, Prep::NoneAnchored, &est, false, &nn), Best::Flow(..)));
    assert_eq!(est.0.lock().unwrap().pop(), Some(vec![CandidateKind::Dis, CandidateKind::Homography, CandidateKind::Anchored]));
    let plain = HostFrames { h: &h, source: 0x2120_0002 };
    assert!(matches!(best_flow_prep(&plain, 5, 6, Prep::None, &est, false, &nn), Best::Flow(..)));
    assert_eq!(est.0.lock().unwrap().pop(), Some(vec![CandidateKind::Dis, CandidateKind::Homography]));
    let size = Some((1920, 1080));
    assert_ne!(crate::flow_lib::fused_req_prep(3, Backend::Cpu, Prep::NoneAnchored, size), crate::flow_lib::fused_req_prep(3, Backend::Cpu, Prep::None, size));
    assert_ne!(
        crate::flow_lib::fused_req_prep(3, Backend::Cpu, Prep::LinesAnchored, size),
        crate::flow_lib::fused_req_prep(3, Backend::Cpu, Prep::Lines, size)
    );
}

/// A Good pair with Segment Anchors reads its anchor field from the drawings'
/// cached cels (`pair_anchors`: the same field `flow::segment_anchors` makes from the frames) and
/// the estimator gets it (`good_anchored`): the field is the CPU's anchored estimate.
#[test]
fn a_good_pair_with_anchors_reuses_the_cels() {
    use effectcraft_flow::Prep;
    struct Seen(std::sync::Mutex<Vec<bool>>);
    impl Estimator for Seen {
        fn backend(&self) -> Backend {
            Backend::Cpu
        }
        fn good(&self, a: &Image, b: &Image) -> Option<(FlowField, Backend)> {
            crate::flow_lib::CpuEstimator.good(a, b)
        }
        fn good_anchored(
            &self,
            a: &Image,
            b: &Image,
            opts: &FlowOpts,
            seed: Option<effectcraft_flow::Seed>,
            anchors: Option<&FlowField>,
            guides: &effectcraft_flow::Guides,
        ) -> Option<(FlowField, Backend)> {
            self.0.lock().unwrap().push(anchors.is_some());
            effectcraft_flow::estimate_guided(a, b, opts, seed, anchors, guides).ok().map(|f| (f, Backend::Cpu))
        }
    }
    let _t = turn();
    let h = Host::new(5.5, 0x2120_0003);
    let src = HostFrames { h: &h, source: 0x2120_0003 };
    let est = Seen(Default::default());
    let (pf, _) = pair_flow_prep(&src, 5, 6, Quality::Good, Prep::NoneAnchored, &est, false).unwrap();
    assert_eq!(*est.0.lock().unwrap(), vec![true], "the anchors came from the cels");
    let (wa, wb) = working_pair(&src, 5, 6).unwrap();
    let opts = FlowOpts::prepped(Prep::NoneAnchored);
    let made = effectcraft_flow::segment_anchors(&wa, &wb, effectcraft_flow::seed(&wa, &wb, &opts).motion.as_ref(), &opts.matching).field;
    let cached = pair_anchors(&src, 5, 6, (wa.width, wa.height), effectcraft_flow::seed(&wa, &wb, &opts).motion.as_ref()).unwrap();
    assert_eq!(cached, made, "the cels' anchor field is segment_anchors'");
    assert_eq!(pf.field, effectcraft_flow::estimate(&wa, &wb, &opts).unwrap().pack().unpack(), "the anchored Good field");
}

// ---------------------------------------------------------------- Line Layer, Palette Snap

/// Line Layer off and Palette Snap 0 is the earlier synthesis bit for bit; with the defaults (on, 6)
/// each drawing's preparation is made once per pair, not per frame.
#[test]
fn line_layer_off_and_no_snap_is_the_plain_synthesis() {
    let _t = turn();
    let h = Host::new(5.5, 0x1270_0001);
    let off = run(&h, &[CEL, ("lineLayer", Value::Bool(false)), ("paletteSnap", Value::Scalar(0.0))]);
    let pr = crate::Params {
        values: crate::find(ID).unwrap().params.iter().map(|p| (p.id.to_string(), p.default.clone())).chain([("interp".to_string(), Value::Enum(4))]).collect(),
    };
    let s = crate::flow_retime::settings(&pr);
    let sp = h.source_position(0.0).unwrap();
    let Some(Prepared::Synth { lo, hi, flow, t, drawings, .. }) = prepare(&h, &s, &sp, 5, 6, 0.5, &*flow_lib::estimator()) else { panic!("a synthesis") };
    assert_eq!(drawings, [5, 6]);
    assert_eq!(off.img, synthesize(&lo.img, &hi.img, &flow.field, t, Interp::CelSynth, s.hold_below));
    // The defaults: the line layer and the snap, each drawing prepared once for the pair.
    assert!(s.line_layer && s.palette_snap == 12.0); // ΔE 12
    let before = crate::flow_cels::prepped();
    let a = run(&Host::new(5.25, 0x1270_0001), &[CEL]);
    assert_eq!(crate::flow_cels::prepped() - before, 2);
    let b = run(&Host::new(5.75, 0x1270_0001), &[CEL]);
    assert_eq!(crate::flow_cels::prepped() - before, 2, "the pair's second frame prepares nothing");
    assert_ne!(a.img, b.img);
}

#[test]
fn pair_field_skips_inline_warp_analysis_when_auto_rigidity_is_zero() {
    let _t = turn();
    let h = Host::new(5.5, 0xae94_0002);
    let est = crate::flow_lib::CpuEstimator;
    let before = crate::flow_warp::analysed();
    let _ = run(&h, &[MW, ("autoRigidity", Value::Scalar(0.0))]);
    assert_eq!(crate::flow_warp::analysed(), before, "Auto Rigidity 0 without Show Warp skips inline cel/matching analysis");
    let _ = run(&h, &[MW, ("autoRigidity", Value::Scalar(0.0)), ("show", Value::Enum(crate::flow_retime::SHOW_WARP))]);
    assert_eq!(crate::flow_warp::analysed(), before + 1, "Show Warp runs warp analysis even at Auto Rigidity 0");
    let h2 = Host::new(7.5, 0xae94_0003);
    let sp = h2.source_position(0.0).unwrap();
    let mut pr = crate::Params { values: crate::find(ID).unwrap().params.iter().map(|p| (p.id.to_string(), p.default.clone())).collect() };
    pr.values.insert("interp".to_string(), Value::Enum(3));
    pr.values.insert("autoRigidity".to_string(), Value::Scalar(50.0));
    let s = crate::flow_retime::settings(&pr);
    let _ = pair_field(&h2, &s, &sp, 7, 8, &est);
    assert_eq!(crate::flow_warp::analysed(), before + 2, "Auto Rigidity > 0 runs warp analysis");
}
