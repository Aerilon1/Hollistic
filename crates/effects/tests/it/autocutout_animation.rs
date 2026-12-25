//! Remove Background's Animation Assist (Auto follows the shot's verdict; the matte is
//! cached only when kept) and Roto Brush 4.0 (the versions are append-only; 4.0 takes the Auto
//! Cutout engine's model, 3.0 keeps its chain seed).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use effectcraft_effects::Params;
use effectcraft_effects::ai_matte::{self, Matte, Matter};
use effectcraft_effects::autocutout::animation::{self, ANIMATION_ASSIST};
use effectcraft_effects::autocutout::edges::Verdict;
use effectcraft_effects::object_matte as om;
use effectcraft_effects::roto;
use effectcraft_keyframe::Value;
use effectcraft_raster::Image;

/// The process-wide matter slot: a test that fills it takes this turn.
static MATTER_TURN: std::sync::Mutex<()> = std::sync::Mutex::new(());
use effectcraft_segment::{MaskModel, ModelInfo, Prompt, Task};

fn params(pairs: &[(&str, Value)]) -> Params {
    Params { values: pairs.iter().map(|(k, v)| (k.to_string(), v.clone())).collect() }
}

#[test]
fn animation_assist_auto_is_on_for_animation_only() {
    assert_eq!(ANIMATION_ASSIST, ["Auto", "On", "Off"]);
    let cel = Verdict { flat: 0.9, lines: 0.02 };
    let film = Verdict { flat: 0.2, lines: 0.001 };
    assert_eq!(animation::assist_pick(&params(&[])), None, "Auto by default");
    assert_eq!(animation::assist_pick(&params(&[("animeAssist", Value::Enum(1))])), Some(true));
    assert_eq!(animation::assist_pick(&params(&[("animeAssist", Value::Enum(2))])), Some(false));
    let auto = |v| animation::resolve(None, v);
    assert!(auto(Some(cel)).on && auto(Some(cel)).auto);
    assert!(!auto(Some(film)).on);
    assert!(!auto(None).on, "no frame read yet: off");
    assert_eq!(auto(Some(cel)).auto_text(), "Auto: On (animation)");
    assert_eq!(auto(Some(film)).auto_text(), "Auto: Off (live action)");
    // Chosen: the verdict doesn't matter.
    assert!(animation::resolve(Some(true), Some(film)).on && !animation::resolve(Some(false), Some(cel)).on);
}

struct Red(AtomicUsize);

impl Matter for Red {
    fn fingerprint(&self) -> u64 {
        0x1560_0001
    }
    fn matte(&self, _: &str, frames: &[&Image]) -> Option<Vec<Matte>> {
        self.0.fetch_add(1, Ordering::SeqCst);
        Some(frames.iter().map(|f| Matte { width: f.width, height: f.height, data: f.data.iter().map(|p| p[0]).collect() }).collect())
    }
}

#[test]
fn a_matte_made_without_keep_is_not_cached() {
    let _turn = MATTER_TURN.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let m = Arc::new(Red(AtomicUsize::new(0)));
    ai_matte::set_matter(Some(m.clone()));
    let mut img = Image::new(8, 4);
    img.data.iter_mut().enumerate().for_each(|(i, p)| *p = [(i % 8) as f32 / 7.0, 0.3, 0.15601, 1.0]);
    animation::frame_matte(&img, false).unwrap();
    animation::frame_matte(&img, false).unwrap();
    assert_eq!(m.0.load(Ordering::SeqCst), 2, "a degraded read keeps nothing (3388)");
    animation::frame_matte(&img, true).unwrap();
    animation::frame_matte(&img, false).unwrap();
    assert_eq!(m.0.load(Ordering::SeqCst), 3, "a kept one answers later reads");
    ai_matte::set_matter(None);
    assert!(animation::frame_matte(&img, true).is_err(), "no AI runtime: an error, not a crash");
}

/// A model that counts its calls.
struct Counting(AtomicUsize);

const INFO: ModelInfo = ModelInfo {
    id: "autocutout-sam2.1-tiny",
    task: Task::Mask,
    name: "test",
    description: "",
    authors: "",
    licence: "",
    licence_url: "",
    homepage: "",
    url: "",
    source: "",
    file_name: "",
    size: 0,
    sha256: "",
};

impl MaskModel for Counting {
    fn info(&self) -> &'static ModelInfo {
        &INFO
    }
    fn segment(&self, _: &[[f32; 3]], w: usize, h: usize, _: &Prompt) -> effectcraft_segment::Result<Vec<f32>> {
        self.0.fetch_add(1, Ordering::SeqCst);
        Ok(vec![1.0; w * h])
    }
}

fn engine(quality: u32) -> Option<Arc<dyn MaskModel>> {
    static M: std::sync::OnceLock<Arc<Counting>> = std::sync::OnceLock::new();
    (quality == 0).then(|| M.get_or_init(|| Arc::new(Counting(AtomicUsize::new(0)))).clone() as Arc<dyn MaskModel>)
}

#[test]
fn roto_brush_4_is_appended_and_takes_the_auto_cutout_engine() {
    let _slot = ENGINE_SLOT.lock().unwrap_or_else(|p| p.into_inner());
    // Append-only: existing projects keep their index, 3.0 stays the default.
    assert_eq!(roto::VERSIONS[..3], ["1.0", "2.0", "3.0"]);
    assert_eq!(roto::VERSIONS[3], "4.0 (Remove Background engine)");
    let spec = effectcraft_effects::find(roto::ID).unwrap();
    assert_eq!(spec.params.iter().find(|p| p.id == "version").map(|p| p.default.clone()), Some(Value::Enum(2)));
    let v = |i: u32, q: u32| params(&[("version", Value::Enum(i)), ("quality", Value::Enum(q))]);
    let seed3 = roto::seed(&v(2, 0), [64.0, 32.0], 24.0);
    animation::set_roto_engine(Some(engine));
    assert_eq!(roto::model_for(&v(3, 0)).map(|m| m.info().id), Some("autocutout-sam2.1-tiny"));
    // A linear working space's 4.0 frames are its own; an sRGB space and 3.0 without a model keep theirs.
    assert_ne!(roto::seed_in(&v(3, 0), [64.0, 32.0], 24.0, true), roto::seed_in(&v(3, 0), [64.0, 32.0], 24.0, false));
    assert_eq!(roto::seed_in(&v(3, 0), [64.0, 32.0], 24.0, false), roto::seed(&v(3, 0), [64.0, 32.0], 24.0));
    assert_eq!(roto::seed_in(&v(2, 0), [64.0, 32.0], 24.0, true), seed3);
    assert!(roto::model_for(&v(3, 1)).is_none(), "no model for that size: the classic engine");
    // 3.0 is untouched by the engine: the same model and the same chain seed.
    assert_eq!(roto::seed(&v(2, 0), [64.0, 32.0], 24.0), seed3);
    let with = roto::seed(&v(3, 0), [64.0, 32.0], 24.0);
    animation::set_roto_engine(None);
    assert!(roto::model_for(&v(3, 0)).is_none(), "no engine installed: the classic engine");
    // 4.0's seed names its model: the classic fallback's frames never answer for the model's.
    assert_ne!(roto::seed(&v(3, 0), [64.0, 32.0], 24.0), with);
}

/// A model whose calls fail while `down` is set.
struct Flaky {
    down: std::sync::atomic::AtomicBool,
    calls: AtomicUsize,
}

impl MaskModel for Flaky {
    fn info(&self) -> &'static ModelInfo {
        &INFO
    }
    fn segment(&self, _: &[[f32; 3]], w: usize, h: usize, _: &Prompt) -> effectcraft_segment::Result<Vec<f32>> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        if self.down.load(Ordering::SeqCst) {
            return Err("the worker is down".into());
        }
        Ok(vec![1.0; w * h])
    }
}

/// Roto Brush 4.0: a frame whose model call failed is the classic engine's,
/// so it isn't kept under the model's chain key: once the worker recovers the frame is the
/// model's, and a frame carried on from the failed one isn't kept either.
#[test]
fn roto_brush_4_keeps_no_classic_frame_under_the_models_key() {
    use effectcraft_track::roto::{RotoData, SegOpts, Stroke, StrokeKind};
    let mut img = Image::new(64, 48);
    img.data.iter_mut().enumerate().for_each(|(i, p)| {
        let (x, y) = ((i % 64) as f32 - 32.0, (i / 64) as f32 - 24.0);
        *p = if x.hypot(y) < 12.0 { [0.9, 0.2, 0.1, 1.0] } else { [0.1, 0.4, 0.7, 1.0] };
    });
    let img = Arc::new(img);
    let mut d = RotoData::default();
    d.add(Stroke { kind: StrokeKind::Fg, frame: 0, radius: 3.0, points: vec![[28.0, 24.0], [36.0, 24.0]], object: 0 }, 2, [0, 2]);
    let m = Arc::new(Flaky { down: true.into(), calls: AtomicUsize::new(0) });
    let keys = d.chain_keys(0x2950_0006);
    let chain = roto::Chain::from_parts(d, keys, SegOpts::default(), Some(m.clone()), Default::default());
    let ensure = |f: i64| chain.ensure(f, &mut |_| Some(img.clone()), &|| false).unwrap();
    let classic = ensure(1);
    assert_eq!(m.calls.load(Ordering::SeqCst), 1, "the first failure ends the walk's calls");
    m.down.store(false, Ordering::SeqCst);
    let calls = m.calls.load(Ordering::SeqCst);
    let recovered = ensure(1);
    assert!(m.calls.load(Ordering::SeqCst) >= calls + 2, "the failed frame and the one carried on from it are made again");
    assert_ne!(recovered.matte, classic.matte, "the model's result");
    let calls = m.calls.load(Ordering::SeqCst);
    assert_eq!(ensure(1).matte, recovered.matte);
    assert_eq!(m.calls.load(Ordering::SeqCst), calls, "the model's frames are kept");
}

/// Roto Brush 4.0 on a worker that stays down: playback isn't quadratic. Each
/// frame costs one model call (the retry) and reads a few frames, not the whole chain from the
/// last kept frame on every frame; once the worker is back the frames are the model's.
#[test]
fn roto_brush_4_with_a_dead_worker_costs_each_frame_one_call() {
    use effectcraft_track::roto::{RotoData, SegOpts, Stroke, StrokeKind};
    const LAST: i64 = 30;
    let mut img = Image::new(64, 48);
    img.data.iter_mut().enumerate().for_each(|(i, p)| {
        let (x, y) = ((i % 64) as f32 - 32.0, (i / 64) as f32 - 24.0);
        *p = if x.hypot(y) < 12.0 { [0.9, 0.2, 0.1, 1.0] } else { [0.1, 0.4, 0.7, 1.0] };
    });
    let img = Arc::new(img);
    let mut d = RotoData::default();
    d.add(Stroke { kind: StrokeKind::Fg, frame: 0, radius: 3.0, points: vec![[28.0, 24.0], [36.0, 24.0]], object: 0 }, LAST as _, [0, LAST]);
    let m = Arc::new(Flaky { down: true.into(), calls: AtomicUsize::new(0) });
    let keys = d.chain_keys(0x2950_1006);
    let chain = roto::Chain::from_parts(d, keys, SegOpts::default(), Some(m.clone()), Default::default());
    let reads = AtomicUsize::new(0);
    let ensure = |f: i64| {
        chain
            .ensure(
                f,
                &mut |_| {
                    reads.fetch_add(1, Ordering::SeqCst);
                    Some(img.clone())
                },
                &|| false,
            )
            .unwrap()
    };
    let mut classic = None;
    for f in 1..=LAST {
        classic = Some(ensure(f));
    }
    assert_eq!(m.calls.load(Ordering::SeqCst), LAST as usize, "one retry a frame");
    assert!(reads.load(Ordering::SeqCst) <= 4 * LAST as usize, "{} frames read", reads.load(Ordering::SeqCst));
    m.down.store(false, Ordering::SeqCst);
    assert_ne!(ensure(LAST).matte, classic.unwrap().matte, "the worker is back: the model's frame");
    assert!(chain.is_cached(LAST, 1.0), "and it's kept");
}

/// The process-wide Roto Brush 4.0 engine slot: one test at a time.
pub(crate) static ENGINE_SLOT: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// A model that reads its frame the way one trained on encoded colour does:
/// the subject is what's brighter than 0.3 there (of a grey picture; of a coloured one,
/// what's as saturated a red as sRGB's, [`subject`]).
struct ReadsEncoded;

impl MaskModel for ReadsEncoded {
    fn info(&self) -> &'static ModelInfo {
        &INFO
    }
    fn segment(&self, rgb: &[[f32; 3]], _: usize, _: usize, _: &Prompt) -> effectcraft_segment::Result<Vec<f32>> {
        Ok(rgb.iter().map(|p| if subject(p) { 1.0 } else { 0.0 }).collect())
    }
}

/// A square subject (0.45 encoded) over a dark ground (0.2); in `linear`, the same picture
/// in linear light.
fn encoded_subject(linear: bool) -> Arc<Image> {
    let mut img = Image::new(64, 48);
    img.data.iter_mut().enumerate().for_each(|(i, p)| {
        let (x, y) = ((i % 64) as i32, (i / 64) as i32);
        let c: f32 = if (20..44).contains(&x) && (12..36).contains(&y) { 0.45 } else { 0.2 };
        let c = if linear { effectcraft_color::srgb_to_linear(c) } else { c };
        *p = [c, c, c, 1.0];
    });
    Arc::new(img)
}

/// Roto Brush 4.0 on the same clip in both working spaces: the model reads
/// the same colours, so the base frame and the frame carried on from it are the same within a bound.
#[test]
fn roto_brush_4_gives_the_same_matte_in_a_linear_working_space() {
    use effectcraft_track::roto::{RotoData, SegOpts, Stroke, StrokeKind};
    let run = |linear: bool, seed: u64| {
        let img = encoded_subject(linear);
        let mut d = RotoData::default();
        d.add(Stroke { kind: StrokeKind::Fg, frame: 0, radius: 2.0, points: vec![[30.0, 24.0], [34.0, 24.0]], object: 0 }, 2, [0, 2]);
        let keys = d.chain_keys(seed);
        let chain = roto::Chain::from_parts(d, keys, SegOpts::default(), Some(Arc::new(ReadsEncoded)), linear.into());
        [0, 1].map(|f| chain.ensure(f, &mut |_| Some(img.clone()), &|| false).unwrap().matte.clone())
    };
    let (srgb, lin) = (run(false, 0x2954_0002), run(true, 0x2954_1002));
    for f in 0..2 {
        let inside = srgb[f].iter().filter(|m| **m != 0).count();
        assert!((500..=700).contains(&inside), "frame {f}: the model's square, {inside} pixels");
        let off = srgb[f].iter().zip(&lin[f]).filter(|(a, b)| (**a != 0) != (**b != 0)).count();
        assert!(off * 100 <= srgb[f].len(), "frame {f}: {off} pixels of {} differ", srgb[f].len());
    }
}

/// The engine's model for the render and Freeze test, down or up.
static WORKER: Flaky = Flaky { down: std::sync::atomic::AtomicBool::new(true), calls: AtomicUsize::new(0) };

struct OnWorker;

impl MaskModel for OnWorker {
    fn info(&self) -> &'static ModelInfo {
        &INFO
    }
    fn segment(&self, rgb: &[[f32; 3]], w: usize, h: usize, p: &Prompt) -> effectcraft_segment::Result<Vec<f32>> {
        WORKER.segment(rgb, w, h, p)
    }
}

fn on_worker(_: u32) -> Option<Arc<dyn MaskModel>> {
    Some(Arc::new(OnWorker))
}

/// A host that notes what the render reports.
#[derive(Default)]
struct Reports {
    failed: std::sync::Mutex<Vec<String>>,
    provisional: AtomicUsize,
}

impl effectcraft_effects::EffectHost for Reports {
    fn layer(&self, _: u64, _: bool) -> Option<effectcraft_effects::LayerPixels> {
        None
    }
    fn audio(&self, _: u64, _: f64, _: usize, _: u32) -> Option<Vec<f32>> {
        None
    }
    fn self_at(&self, _: f64, _: usize) -> Option<effectcraft_effects::Buf> {
        Some(effectcraft_effects::Buf { img: (*encoded_subject(false)).clone(), offset: [0.0; 2], scale: 1.0, draw_scale: 1.0 })
    }
    fn ai_step_failed(&self, why: &str) {
        self.failed.lock().unwrap().push(why.to_string());
    }
    fn provisional(&self) {
        self.provisional.fetch_add(1, Ordering::SeqCst);
    }
}

/// A failed Roto Brush 4.0 call: a render reports the step (an export
/// stops on that) and keeps the frame out of the caches; Freeze's `frame_matte` gives no matte.
/// Once the worker is back both go through.
#[test]
fn roto_brush_4_reports_a_failed_model_call_to_the_render_and_freeze() {
    use effectcraft_track::roto::{RotoData, Stroke, StrokeKind};
    let _slot = ENGINE_SLOT.lock().unwrap_or_else(|p| p.into_inner());
    animation::set_roto_engine(Some(on_worker));
    WORKER.down.store(true, Ordering::SeqCst);
    let spec = effectcraft_effects::find(roto::ID).unwrap();
    let mut d = RotoData::default();
    d.add(Stroke { kind: StrokeKind::Fg, frame: 0, radius: 2.0, points: vec![[30.0, 24.0], [34.0, 24.0]], object: 0 }, 2, [0, 2]);
    let mut p = Params { values: spec.params.iter().map(|p| (p.id.to_string(), effectcraft_effects::default_value(p, [64.0, 48.0]))).collect() };
    p.values.insert(roto::STROKES.into(), Value::Str(d.to_json()));
    p.values.insert("version".into(), Value::Enum(3));
    p.values.insert(roto::INPUT_KEY.into(), Value::Str("2954-item-3".into()));
    let img = encoded_subject(false);
    let matte = |host: &Reports| {
        let ctx = effectcraft_effects::EffectCtx {
            params: &p,
            time: 1.0 / 25.0,
            layer_size: [64.0, 48.0],
            seed: 29_543,
            adjustment: false,
            env: effectcraft_effects::EffectEnv { host: Some(host), frame_rate: 25.0, ..Default::default() },
        };
        effectcraft_effects::apply(spec, &ctx, effectcraft_effects::Buf { img: (*img).clone(), offset: [0.0; 2], scale: 1.0, draw_scale: 1.0 })
    };
    let frozen = || roto::frame_matte(&p, [64.0, 48.0], 25.0, false, 1, None, &mut |_| Some(img.clone()), &|| false);

    let host = Reports::default();
    matte(&host);
    let failed = host.failed.lock().unwrap().clone();
    assert!(failed.iter().any(|w| w.contains("Roto Brush 4.0") && w.contains("the worker is down")), "{failed:?}");
    assert!(host.provisional.load(Ordering::SeqCst) > 0, "a preview's frame stays out of the caches an export reads");
    let err = frozen().expect_err("Freeze refuses the classic matte");
    assert!(err.contains("the worker is down"), "{err}");

    WORKER.down.store(false, Ordering::SeqCst);
    assert!(frozen().unwrap().is_some(), "the worker is back: Freeze gets the model's matte");
    let host = Reports::default();
    matte(&host);
    assert!(host.failed.lock().unwrap().is_empty());
    assert_eq!(host.provisional.load(Ordering::SeqCst), 0);
    animation::set_roto_engine(None);
}

/// A trained model as Settings ▸ Roto Brush installs it (not Remove Background's):
/// reads its frame like [`ReadsEncoded`], and counts its calls.
struct InstalledModel(AtomicUsize);

impl MaskModel for InstalledModel {
    fn info(&self) -> &'static ModelInfo {
        &effectcraft_segment::MOBILE_SAM
    }
    fn segment(&self, rgb: &[[f32; 3]], w: usize, h: usize, p: &Prompt) -> effectcraft_segment::Result<Vec<f32>> {
        self.0.fetch_add(1, Ordering::SeqCst);
        ReadsEncoded.segment(rgb, w, h, p)
    }
}

/// The model slot, emptied when this goes (with [`ENGINE_SLOT`]: the slot is process-wide).
struct Installed(#[allow(dead_code)] std::sync::MutexGuard<'static, ()>, Arc<InstalledModel>);

impl Installed {
    fn new() -> Installed {
        let guard = ENGINE_SLOT.lock().unwrap_or_else(|p| p.into_inner());
        let m = Arc::new(InstalledModel(AtomicUsize::new(0)));
        roto::set_model(Some(m.clone()));
        Installed(guard, m)
    }
}

impl Drop for Installed {
    fn drop(&mut self) {
        roto::set_model(None);
    }
}

/// A Roto Brush & Refine Edge of `version` on [`encoded_subject`], painted on frame 0, spanning 0-2.
fn roto_params(version: u32, input: &str) -> Params {
    use effectcraft_track::roto::{RotoData, Stroke, StrokeKind};
    let spec = effectcraft_effects::find(roto::ID).unwrap();
    let mut d = RotoData::default();
    d.add(Stroke { kind: StrokeKind::Fg, frame: 0, radius: 2.0, points: vec![[30.0, 24.0], [34.0, 24.0]], object: 0 }, 2, [0, 2]);
    let mut p = Params { values: spec.params.iter().map(|p| (p.id.to_string(), effectcraft_effects::default_value(p, [64.0, 48.0]))).collect() };
    p.values.insert(roto::STROKES.into(), Value::Str(d.to_json()));
    p.values.insert("version".into(), Value::Enum(version));
    p.values.insert(roto::INPUT_KEY.into(), Value::Str(input.into()));
    p
}

/// An Object Matte on [`encoded_subject`]: the point on the subject, carried over frames 0-2.
fn object_params(input: &str) -> Params {
    let spec = effectcraft_effects::find(om::ID).unwrap();
    let mut p = Params { values: spec.params.iter().map(|p| (p.id.to_string(), effectcraft_effects::default_value(p, [64.0, 48.0]))).collect() };
    p.values.insert("objectPoint".into(), Value::Vec2([32.0, 24.0]));
    p.values.insert("objectTracking/framesBefore".into(), Value::Scalar(0.0));
    p.values.insert("objectTracking/framesAfter".into(), Value::Scalar(2.0));
    p.values.insert(roto::INPUT_KEY.into(), Value::Str(input.into()));
    p
}

/// The frame number `f` at 25 fps as the effect's context in a working space.
fn effect_ctx<'a>(p: &'a Params, f: i64, linear: bool, host: &'a Reports) -> effectcraft_effects::EffectCtx<'a> {
    effectcraft_effects::EffectCtx {
        params: p,
        time: (f as f64 + 0.25) / 25.0,
        layer_size: [64.0, 48.0],
        seed: 29_582,
        adjustment: false,
        env: effectcraft_effects::EffectEnv { host: Some(host), frame_rate: 25.0, working_linear: linear, ..Default::default() },
    }
}

/// Pixels that are in one matte and not in the other, checked against the model's square.
fn close(a: &[u8], b: &[u8], what: &str) {
    let inside = a.iter().filter(|m| **m != 0).count();
    assert!((500..=700).contains(&inside), "{what}: the model's square, {inside} pixels");
    let off = a.iter().zip(b).filter(|(x, y)| (**x != 0) != (**y != 0)).count();
    assert!(off * 100 <= a.len(), "{what}: {off} pixels of {} differ", a.len());
}

/// Roto Brush 2.0 / 3.0 and Object Matte on the same clip in both working
/// spaces: the model reads the same colours, so the base frame and the frame carried on from it
/// are the same within a bound (the 4.0 test above, for the model they install).
#[test]
fn roto_brush_2_3_and_object_matte_give_the_same_matte_in_a_linear_working_space() {
    let m = Installed::new();
    for version in [1, 2] {
        let run = |linear: bool| {
            let p = roto_params(version, &format!("2958-same-{version}-{linear}"));
            let img = encoded_subject(linear);
            let chain = roto::Chain::new(&p, [64.0, 48.0], 25.0, 1.0, linear);
            [0, 1].map(|f| chain.ensure(f, &mut |_| Some(img.clone()), &|| false).unwrap().matte.clone())
        };
        let (srgb, lin) = (run(false), run(true));
        for f in 0..2 {
            close(&srgb[f], &lin[f], &format!("Roto Brush version index {version}, frame {f}"));
        }
    }
    // Object Matte: the job's step (`ensure`).
    let run = |linear: bool| {
        let p = object_params(&format!("2958-same-om-{linear}"));
        let img = encoded_subject(linear);
        [0, 1].map(|f| om::ensure(&p, [64.0, 48.0], 25.0, f, Some(m.1.clone()), linear, &mut |_| Some(img.clone()), &|| false).unwrap().matte.clone())
    };
    let (srgb, lin) = (run(false), run(true));
    for f in 0..2 {
        close(&srgb[f], &lin[f], &format!("Object Matte, frame {f}"));
    }
    // And its render, which takes the working space from the effect's environment.
    let spec = effectcraft_effects::find(om::ID).unwrap();
    let render = |linear: bool| {
        let p = object_params(&format!("2958-render-om-{linear}"));
        let host = Reports::default();
        let buf = effectcraft_effects::Buf { img: (*encoded_subject(linear)).clone(), offset: [0.0; 2], scale: 1.0, draw_scale: 1.0 };
        let out = effectcraft_effects::apply(spec, &effect_ctx(&p, 0, linear, &host), buf).img;
        out.data.iter().map(|px| u8::from(px[3] > 0.5)).collect::<Vec<u8>>()
    };
    close(&render(false), &render(true), "Object Matte's render");
}

/// The keys. A linear space's frames made by a trained model are its own;
/// sRGB keep theirs, and so does the classic engine, which reads no encoded frame. The literals were
/// printed by the build before this package: they are what projects and caches hold.
#[test]
fn encoded_frames_change_only_the_linear_model_keys() {
    let (s, f) = ([64.0, 48.0], 25.0);
    let classic = |v| roto_params(v, "2958-pinned");
    assert_eq!(roto::seed_in(&classic(0), s, f, true), roto::seed_in(&classic(0), s, f, false), "1.0 is the classic engine");
    let no_model = object_params("2958-pinned");
    assert_eq!(om::seed(&no_model, s, f, None, true), om::seed(&no_model, s, f, None, false), "no model: the classic engine");
    let m = Installed::new();
    for (v, srgb) in [(1, 0x3220_c0d2_e49a_5f47u64), (2, 0xaf77_86f4_65a9_ec7c)] {
        let p = roto_params(v, "2958-pinned");
        assert_eq!(roto::seed_in(&p, s, f, false), srgb, "version index {v}: sRGB keeps its key");
        assert_eq!(roto::seed(&p, s, f), srgb);
        assert_ne!(roto::seed_in(&p, s, f, true), srgb, "version index {v}: linear doesn't");
    }
    let model = Some(m.1.as_ref() as &dyn MaskModel);
    assert_eq!(om::seed(&no_model, s, f, model, false), 0xe612_3c21_47bd_e638, "Object Matte: sRGB keeps its key");
    assert_ne!(om::seed(&no_model, s, f, model, true), 0xe612_3c21_47bd_e638, "Object Matte: linear doesn't");
    // The job's keys and the render's are the same chain.
    let keys = |linear| om::frame_keys(&no_model, s, f, &[0, 1], Some(m.1.clone()), linear);
    assert_ne!(keys(true), keys(false));
}

/// A frozen matte is the user's picture. What a project froze before this
/// package (the literal keys: the old build's, in a linear project) keeps matching, and its render
/// shows and exports the stored matte with no model call; a Freeze made now stores the same key.
#[test]
fn a_matte_frozen_before_encoded_frames_stays_frozen_in_a_linear_project() {
    let m = Installed::new();
    let (s, f) = ([64.0, 48.0], 25.0);
    // Left half opaque: a pattern the model (the square) can't produce.
    let alpha: Vec<f32> = (0..64 * 48).map(|i| ((i % 64) < 32) as u8 as f32).collect();
    let frozen = |key: &str| {
        let mut fc = roto::FrozenCache { key: key.into(), size: [64, 48], ..Default::default() };
        fc.frames.insert(1, roto::freeze_frame(&alpha, &vec![0; alpha.len()]));
        Value::Str(fc.to_json())
    };
    let shows_it = |id: &str, p: &Params, what: &str| {
        let spec = effectcraft_effects::find(id).unwrap();
        let host = Reports::default();
        let buf = effectcraft_effects::Buf { img: (*encoded_subject(true)).clone(), offset: [0.0; 2], scale: 1.0, draw_scale: 1.0 };
        let out = effectcraft_effects::apply(spec, &effect_ctx(p, 1, true, &host), buf).img;
        assert!(out.data[24 * 64 + 4][3] > 0.99 && out.data[24 * 64 + 60][3] < 0.01, "{what}: the stored matte is shown");
        assert_eq!(host.provisional.load(Ordering::SeqCst), 0, "{what}: an export takes it");
    };
    for (v, key) in [(1, "7d427677806fd456"), (2, "448ec1b17b03b639")] {
        let mut p = roto_params(v, "2958-pinned");
        // A Freeze stores a key without the model since; the old one is still accepted.
        assert_eq!(roto::old_frozen_key(&p, s, f, true), key, "version index {v}: the key a Freeze stored then");
        assert_ne!(roto::frozen_key(&p, s, f), key, "version index {v}: a Freeze stores 2966's key");
        p.values.insert(roto::FROZEN.into(), frozen(key));
        shows_it(roto::ID, &p, &format!("Roto Brush version index {v}"));
    }
    let key = "1c325ab92f3ddc64";
    let mut p = object_params("2958-pinned");
    assert_eq!(om::old_frozen_key(&p, s, f, Some(m.1.as_ref())), key, "Object Matte: the key a Freeze stored then");
    assert_ne!(om::frozen_key(&p, s, f), key, "Object Matte: a Freeze stores 2966's key");
    p.values.insert(roto::FROZEN.into(), frozen(key));
    shows_it(om::ID, &p, "Object Matte");
    assert_eq!(m.1.0.load(Ordering::SeqCst), 0, "no model call for a frozen frame");
}

/// 2954 folded "encoded frames" into 4.0's frozen key too, so what a linear
/// project froze in earlier versions (the literal: that build's key) stopped matching and re-cut live while
/// the panel still said frozen. Either working space's key holds now; a key that is neither re-cuts.
#[test]
fn an_old_frozen_roto_brush_4_stays_frozen_in_a_linear_project() {
    let _slot = ENGINE_SLOT.lock().unwrap_or_else(|p| p.into_inner());
    animation::set_roto_engine(Some(on_worker));
    WORKER.down.store(false, Ordering::SeqCst);
    let (s, f) = ([64.0, 48.0], 25.0);
    let alpha: Vec<f32> = (0..64 * 48).map(|i| ((i % 64) < 32) as u8 as f32).collect();
    let with_key = |key: &str| {
        let mut p = roto_params(3, "2958-pinned-4");
        let mut fc = roto::FrozenCache { key: key.into(), size: [64, 48], ..Default::default() };
        fc.frames.insert(1, roto::freeze_frame(&alpha, &vec![0; alpha.len()]));
        p.values.insert(roto::FROZEN.into(), Value::Str(fc.to_json()));
        p
    };
    let spec = effectcraft_effects::find(roto::ID).unwrap();
    let render = |p: &Params, linear: bool| {
        let host = Reports::default();
        let buf = effectcraft_effects::Buf { img: (*encoded_subject(linear)).clone(), offset: [0.0; 2], scale: 1.0, draw_scale: 1.0 };
        effectcraft_effects::apply(spec, &effect_ctx(p, 1, linear, &host), buf).img
    };
    let (before, since) = ("d2ff1665e818196c", roto::old_frozen_key(&roto_params(3, "2958-pinned-4"), s, f, true));
    assert_eq!(roto::old_frozen_key(&roto_params(3, "2958-pinned-4"), s, f, false), before, "the key before 2954: the unfolded one");
    let now = roto::frozen_key(&roto_params(3, "2958-pinned-4"), s, f);
    let calls = WORKER.calls.load(Ordering::SeqCst);
    for (key, linear, what) in [
        (before, true, "frozen before 2954"),
        (since.as_str(), true, "frozen since"),
        (since.as_str(), false, "the project went sRGB"),
        (now.as_str(), true, "frozen since 2966"),
        (now.as_str(), false, "frozen since 2966, sRGB"),
    ] {
        let out = render(&with_key(key), linear);
        assert!(out.data[24 * 64 + 4][3] > 0.99 && out.data[24 * 64 + 60][3] < 0.01, "{what}: the stored matte is shown");
    }
    assert_eq!(WORKER.calls.load(Ordering::SeqCst), calls, "no model call for a frozen frame");
    // Neither key: the matte is cut again, though the instance still counts as frozen.
    let stale = with_key("1234");
    assert!(roto::is_frozen(&stale));
    let _ = render(&stale, true);
    assert!(WORKER.calls.load(Ordering::SeqCst) > calls, "a key that doesn't match re-cuts");
    animation::set_roto_engine(None);
}

/// A render over a walk where layer frame `unreadable` gives no input. As the
/// renderer's host: every report goes through, only a final render counts it.
struct Walk {
    unreadable: Option<i64>,
    /// This layer frame comes at half the scale (a text or shape layer's on-screen scale).
    half: Option<i64>,
    /// The layer is a precomp whose nested comp has this many frames.
    nested: Option<i64>,
    reads: AtomicUsize,
    final_render: bool,
    stops: std::sync::Mutex<Vec<String>>,
    provisional: AtomicUsize,
}

impl Walk {
    fn new(unreadable: Option<i64>, final_render: bool) -> Walk {
        Walk { unreadable, half: None, nested: None, reads: AtomicUsize::new(0), final_render, stops: Default::default(), provisional: AtomicUsize::new(0) }
    }
    fn stops(&self) -> Vec<String> {
        self.stops.lock().unwrap().clone()
    }
}

impl effectcraft_effects::EffectHost for Walk {
    fn layer(&self, _: u64, _: bool) -> Option<effectcraft_effects::LayerPixels> {
        None
    }
    fn audio(&self, _: u64, _: f64, _: usize, _: u32) -> Option<Vec<f32>> {
        None
    }
    fn self_at(&self, t: f64, _: usize) -> Option<effectcraft_effects::Buf> {
        self.reads.fetch_add(1, Ordering::SeqCst);
        let f = (t * 25.0).round() as i64;
        if self.unreadable == Some(f) {
            return None;
        }
        let img = (*encoded_subject(false)).clone();
        Some(if self.half == Some(f) {
            effectcraft_effects::Buf { img: effectcraft_raster::resample(&img, img.width / 2, img.height / 2), offset: [0.0; 2], scale: 0.5, draw_scale: 1.0 }
        } else {
            effectcraft_effects::Buf { img, offset: [0.0; 2], scale: 1.0, draw_scale: 1.0 }
        })
    }
    fn final_render(&self) -> bool {
        self.final_render
    }
    fn ai_step_failed(&self, why: &str) {
        if self.final_render {
            self.stops.lock().unwrap().push(why.to_string());
        }
    }
    fn provisional(&self) {
        self.provisional.fetch_add(1, Ordering::SeqCst);
    }
    fn layer_name(&self) -> Option<String> {
        Some("Clip".into())
    }
    fn source_position(&self, t: f64) -> Option<effectcraft_effects::flow_retime::SourcePos> {
        let frames = self.nested?;
        Some(effectcraft_effects::flow_retime::SourcePos { frame: (t * 25.0 + 1e-6).floor(), rate: 25.0, frames, id: 0x2966, precomp: true })
    }
}

/// Roto Brush painted on frame 0 of frames 0-6, its own chain per `key`.
fn walk_params(key: &str, extra: &[(&str, Value)]) -> Params {
    use effectcraft_track::roto::{RotoData, Stroke, StrokeKind};
    let spec = effectcraft_effects::find(roto::ID).unwrap();
    let mut d = RotoData::default();
    d.add(Stroke { kind: StrokeKind::Fg, frame: 0, radius: 2.0, points: vec![[30.0, 24.0], [34.0, 24.0]], object: 0 }, 6, [0, 6]);
    let mut p = Params { values: spec.params.iter().map(|p| (p.id.to_string(), effectcraft_effects::default_value(p, [64.0, 48.0]))).collect() };
    p.values.insert(roto::STROKES.into(), Value::Str(d.to_json()));
    p.values.insert("version".into(), Value::Enum(0));
    p.values.insert(roto::INPUT_KEY.into(), Value::Str(key.into()));
    for (k, v) in extra {
        p.values.insert((*k).into(), v.clone());
    }
    p
}

/// Frame `f`'s output alpha, summed.
fn walk_render(p: &Params, f: i64, host: &Walk) -> f32 {
    let spec = effectcraft_effects::find(roto::ID).unwrap();
    let ctx = effectcraft_effects::EffectCtx {
        params: p,
        time: f as f64 / 25.0 + 0.001,
        layer_size: [64.0, 48.0],
        seed: 29_600,
        adjustment: false,
        env: effectcraft_effects::EffectEnv { host: Some(host), frame_rate: 25.0, ..Default::default() },
    };
    let out = effectcraft_effects::apply(
        spec,
        &ctx,
        effectcraft_effects::Buf { img: (*encoded_subject(false)).clone(), offset: [0.0; 2], scale: 1.0, draw_scale: 1.0 },
    );
    out.img.data.iter().map(|p| p[3]).sum()
}

/// The frame walk can't read a frame: a final render stops on it (once), a
/// preview keeps the blank frame out of the caches, and a walk that reads every frame says nothing.
#[test]
fn roto_brush_reports_a_frame_its_walk_cannot_read_to_a_final_render() {
    let export = Walk::new(Some(2), true);
    let blank = walk_render(&walk_params("2960-export", &[]), 4, &export);
    assert_eq!(blank, 0.0, "no matte: the buffer is blank");
    let stops = export.stops();
    assert_eq!(stops.len(), 1, "{stops:?}");
    assert!(stops[0].contains("Roto Brush on “Clip”: layer frame 4 needs layer frame 2, which can't be read"), "{stops:?}");
    assert!(export.provisional.load(Ordering::SeqCst) > 0);

    let preview = Walk::new(Some(2), false);
    assert_eq!(walk_render(&walk_params("2960-preview", &[]), 4, &preview), 0.0, "a preview keeps the blank frame");
    assert!(preview.stops().is_empty());
    assert!(preview.provisional.load(Ordering::SeqCst) > 0, "and keeps it out of the caches");

    let readable = Walk::new(None, true);
    assert!(walk_render(&walk_params("2960-readable", &[]), 4, &readable) > 0.0, "the matte");
    assert!(readable.stops().is_empty());
    assert_eq!(readable.provisional.load(Ordering::SeqCst), 0);
}

/// A neighbour the matte only softens with stays optional, and a frame outside the
/// span was never going to have a matte.
#[test]
fn roto_brush_reports_nothing_for_a_neighbour_or_a_frame_outside_its_span() {
    let chatter = [("refineEdgeMatte/reduceChatter", Value::Scalar(50.0)), ("rotoBrushMatte/reduceChatter", Value::Scalar(50.0))];
    let neighbour = Walk::new(Some(5), true);
    assert!(walk_render(&walk_params("2960-neighbour", &chatter), 4, &neighbour) > 0.0, "the matte, without the neighbour");
    assert!(neighbour.stops().is_empty(), "{:?}", neighbour.stops());
    assert_eq!(neighbour.provisional.load(Ordering::SeqCst), 0);

    let outside = Walk::new(Some(2), true);
    assert_eq!(walk_render(&walk_params("2960-outside", &[]), 9, &outside), 0.0);
    assert!(outside.stops().is_empty(), "{:?}", outside.stops());
    assert_eq!(outside.provisional.load(Ordering::SeqCst), 0);
}

/// Roto Brush 4.0's model failed earlier in the walk that then can't read a frame:
/// the report came after the walk and was never reached. One report, with the model's reason.
#[test]
fn roto_brush_reports_the_models_reason_with_an_unreadable_frame() {
    let _slot = ENGINE_SLOT.lock().unwrap_or_else(|p| p.into_inner());
    animation::set_roto_engine(Some(on_worker));
    WORKER.down.store(true, Ordering::SeqCst);
    let export = Walk::new(Some(2), true);
    let blank = walk_render(&walk_params("2960-model", &[("version", Value::Enum(3))]), 4, &export);
    animation::set_roto_engine(None);
    assert_eq!(blank, 0.0);
    let stops = export.stops();
    assert_eq!(stops.len(), 1, "{stops:?}");
    assert!(stops[0].contains("layer frame 2, which can't be read") && stops[0].contains("the worker is down"), "{stops:?}");
}

/// A buffer of another scale is the same frame (a text or shape layer is
/// drawn at its on-screen scale): the walk reads it on this frame's grid, and nothing is reported.
#[test]
fn roto_brush_reads_a_frame_of_another_scale_on_its_own_grid() {
    let export = Walk { half: Some(2), ..Walk::new(None, true) };
    assert!(walk_render(&walk_params("2960-half", &[]), 4, &export) > 0.0, "the matte");
    assert!(export.stops().is_empty(), "{:?}", export.stops());
    assert_eq!(export.provisional.load(Ordering::SeqCst), 0);
}

/// The viewer draws a frame again (it isn't in the layer and disk caches):
/// the frames before the unreadable one are kept, so a redraw asks the model nothing and tries
/// one read.
#[test]
fn roto_brush_redraw_over_an_unreadable_frame_costs_one_read_and_no_model_call() {
    let _slot = ENGINE_SLOT.lock().unwrap_or_else(|p| p.into_inner());
    animation::set_roto_engine(Some(on_worker));
    WORKER.down.store(false, Ordering::SeqCst);
    let params = walk_params("2960-redraw", &[("version", Value::Enum(3))]);
    let preview = Walk::new(Some(2), false);
    assert_eq!(walk_render(&params, 4, &preview), 0.0);
    let calls = WORKER.calls.load(Ordering::SeqCst);
    let reads = preview.reads.load(Ordering::SeqCst);
    assert_eq!(walk_render(&params, 4, &preview), 0.0);
    let (more_calls, more_reads) = (WORKER.calls.load(Ordering::SeqCst) - calls, preview.reads.load(Ordering::SeqCst) - reads);
    animation::set_roto_engine(None);
    assert_eq!(more_calls, 0, "no model call per draw");
    assert_eq!(more_reads, 1, "the frame that doesn't read");
    assert!(preview.stops().is_empty());
}

use effectcraft_color::{ColorSpace, Conversion};
use effectcraft_effects::ai_matte::ModelSpace;

/// What [`ReadsEncoded`] cuts: in a grey picture what's brighter than 0.3, in a
/// coloured one a red as saturated as [`red_subject`]'s in sRGB (0.8 apart; a wide-gamut space's
/// read as if it were sRGB is under 0.65).
fn subject(p: &[f32; 3]) -> bool {
    if p[0] - p[1] > 0.05 { p[0] - p[1] > 0.7 } else { p[0] > 0.3 }
}

/// Every working space a project can have, linear or not, but sRGB (the reference).
fn other_spaces() -> Vec<ModelSpace> {
    let mut v = vec![ModelSpace { space: Some(ColorSpace::Srgb), linear: true }];
    for ws in [ColorSpace::Rec709, ColorSpace::Rec2020, ColorSpace::DisplayP3] {
        v.extend([false, true].map(|linear| ModelSpace { space: Some(ws), linear }));
    }
    v.extend([ColorSpace::AcesCg, ColorSpace::Aces2065].map(|ws| ModelSpace { space: Some(ws), linear: true }));
    v
}

/// The sRGB picture `img` in working space `ms` (premultiplied: the straight colour changes space),
/// as the renderer's footage conversion makes it.
fn in_space(img: &Image, ms: ModelSpace) -> Image {
    let Some(c) = Conversion::new(ColorSpace::Srgb, false, ms.space.unwrap_or(ColorSpace::Srgb), ms.linear) else { return img.clone() };
    let mut o = img.clone();
    o.data.iter_mut().for_each(|p| {
        let a = p[3];
        let k = if a > 1e-6 { a } else { 1.0 };
        let s = c.apply([p[0] / k, p[1] / k, p[2] / k]);
        p[..3].iter_mut().zip(s).for_each(|(d, s)| *d = s * k);
    });
    o
}

/// A saturated red square (sRGB 0.95, 0.15, 0.15) over a dark grey ground, in `ms`.
fn red_subject(ms: ModelSpace) -> Arc<Image> {
    let mut img = Image::new(64, 48);
    img.data.iter_mut().enumerate().for_each(|(i, p)| {
        let (x, y) = ((i % 64) as i32, (i / 64) as i32);
        *p = if (20..44).contains(&x) && (12..36).contains(&y) { [0.95, 0.15, 0.15, 1.0] } else { [0.2, 0.2, 0.2, 1.0] };
    });
    Arc::new(in_space(&img, ms))
}

/// The effect's context in working space `ms` (as [`effect_ctx`]).
fn effect_ctx_in<'a>(p: &'a Params, f: i64, ms: ModelSpace, host: &'a Reports) -> effectcraft_effects::EffectCtx<'a> {
    let mut ctx = effect_ctx(p, f, ms.linear, host);
    ctx.env.working_space = ms.space;
    ctx
}

/// The frame a model sees is the same in every working space: the working space
/// converted to encoded sRGB, primaries and curve (soft alpha included). sRGB and unmanaged
/// projects' frames pass untouched.
#[test]
fn model_frame_is_the_same_in_every_working_space() {
    let mut pic = Image::new(16, 8);
    pic.data.iter_mut().enumerate().for_each(|(i, p)| {
        let (x, y) = ((i % 16) as f32 / 15.0, (i / 16) as f32 / 7.0);
        let a = if y > 0.5 { 0.25 + 0.75 * x } else { 1.0 };
        *p = [(0.05 + 0.9 * x) * a, (0.9 - 0.8 * y) * a, (0.15 + 0.7 * x * y) * a, a];
    });
    pic.data[0] = [0.95, 0.15, 0.15, 1.0];
    pic.data[1] = [0.1, 0.85, 0.2, 1.0];
    for ms in [ModelSpace::default(), ModelSpace { space: Some(ColorSpace::Srgb), linear: false }] {
        assert_eq!(ai_matte::model_frame(&pic, ms).data, pic.data, "{ms:?}: untouched");
    }
    for ms in other_spaces() {
        let seen = ai_matte::model_frame(&in_space(&pic, ms), ms);
        let worst = seen.data.iter().zip(&pic.data).flat_map(|(a, b)| a.iter().zip(b).map(|(u, v)| (u - v).abs())).fold(0.0f32, f32::max);
        assert!(worst < 3e-3, "{ms:?}: the model's frame differs by {worst}");
    }
}

/// One pixel per working space computed by hand (published matrices, not
/// `Conversion`): sRGB (0.8, 0.4, 0.2) as each space holds it reaches the model as that sRGB colour,
/// opaque and at half alpha (premultiplied). Out of sRGB's gamut, Rec. 2020's linear green: the
/// negative channels are clipped to 0, the over-range one stays (as a 32 bpc sRGB project's does).
#[test]
fn model_frame_matches_hand_computed_pixels() {
    let s = |ws, linear| ModelSpace { space: Some(ws), linear };
    let cases = [
        // sRGB linear: the sRGB curve decoded.
        (s(ColorSpace::Srgb, true), [0.603_827, 0.132_868, 0.033_105]),
        // Rec. 709 (pure 2.4 power curve), sRGB's primaries.
        (s(ColorSpace::Rec709, false), [0.810_427, 0.431_280, 0.241_706]),
        (s(ColorSpace::Rec709, true), [0.603_827, 0.132_868, 0.033_105]),
        // BT.2087's 709 → 2020 matrix, then the 2.4 curve.
        (s(ColorSpace::Rec2020, false), [0.699_436, 0.471_144, 0.289_968]),
        (s(ColorSpace::Rec2020, true), [0.424_028, 0.164_274, 0.051_244]),
        // sRGB → Display P3 (D65), the sRGB curve.
        (s(ColorSpace::DisplayP3, false), [0.748_520, 0.421_606, 0.248_045]),
        (s(ColorSpace::DisplayP3, true), [0.520_219, 0.148_517, 0.050_097]),
        // sRGB → AP1 / AP0, Bradford D65 → ACES white (ACES's published matrices); linear by definition.
        (s(ColorSpace::AcesCg, true), [0.416_885, 0.164_585, 0.055_802]),
        (s(ColorSpace::Aces2065, true), [0.322_260, 0.165_500, 0.054_239]),
    ];
    let want = [0.8f32, 0.4, 0.2];
    for (ms, px) in cases {
        for a in [1.0f32, 0.5] {
            let mut img = Image::new(1, 1);
            img.data[0] = [px[0] * a, px[1] * a, px[2] * a, a];
            let got = ai_matte::model_frame(&img, ms).data[0];
            for c in 0..3 {
                assert!((got[c] / a - want[c]).abs() < 2e-3, "{ms:?} alpha {a}: channel {c} is {} for {}", got[c] / a, want[c]);
            }
            assert_eq!(got[3], a, "{ms:?}: alpha untouched");
        }
    }
    let mut green = Image::new(1, 1);
    green.data[0] = [0.0, 1.0, 0.0, 1.0];
    let got = ai_matte::model_frame(&green, s(ColorSpace::Rec2020, true)).data[0];
    assert!(got[0] == 0.0 && got[2] == 0.0 && (got[1] - 1.0563).abs() < 2e-3, "{got:?}");
}

/// Roto Brush 2.0 / 3.0 / 4.0 and Object Matte on the same red clip in every working
/// space: the model reads the same colours, so the mattes agree within the bound the frozen keys use.
#[test]
fn roto_brush_and_object_matte_give_the_same_matte_in_every_working_space() {
    let m = Installed::new();
    let roto_run = |version: u32, ms: ModelSpace| {
        let p = roto_params(version, &format!("2964-same-{version}-{ms:?}"));
        let img = red_subject(ms);
        let chain = roto::Chain::new(&p, [64.0, 48.0], 25.0, 1.0, ms);
        [0, 1].map(|f| chain.ensure(f, &mut |_| Some(img.clone()), &|| false).unwrap().matte.clone())
    };
    let four_run = |ms: ModelSpace| {
        use effectcraft_track::roto::{RotoData, SegOpts, Stroke, StrokeKind};
        let mut d = RotoData::default();
        d.add(Stroke { kind: StrokeKind::Fg, frame: 0, radius: 2.0, points: vec![[30.0, 24.0], [34.0, 24.0]], object: 0 }, 2, [0, 2]);
        let keys = d.chain_keys(0x2964_0004 ^ ms.salt() ^ u64::from(ms.linear) ^ (ms.space.map_or(9, |s| s as u64) << 8));
        let chain = roto::Chain::from_parts(d, keys, SegOpts::default(), Some(Arc::new(ReadsEncoded)), ms);
        let img = red_subject(ms);
        [0, 1].map(|f| chain.ensure(f, &mut |_| Some(img.clone()), &|| false).unwrap().matte.clone())
    };
    let om_run = |ms: ModelSpace| {
        let p = object_params(&format!("2964-same-om-{ms:?}"));
        let img = red_subject(ms);
        [0, 1].map(|f| om::ensure(&p, [64.0, 48.0], 25.0, f, Some(m.1.clone()), ms, &mut |_| Some(img.clone()), &|| false).unwrap().matte.clone())
    };
    let spec = effectcraft_effects::find(om::ID).unwrap();
    let om_render = |ms: ModelSpace| {
        let p = object_params(&format!("2964-render-om-{ms:?}"));
        let host = Reports::default();
        let buf = effectcraft_effects::Buf { img: (*red_subject(ms)).clone(), offset: [0.0; 2], scale: 1.0, draw_scale: 1.0 };
        let out = effectcraft_effects::apply(spec, &effect_ctx_in(&p, 0, ms, &host), buf).img;
        out.data.iter().map(|px| u8::from(px[3] > 0.5)).collect::<Vec<u8>>()
    };
    let srgb = ModelSpace::default();
    let base = ([roto_run(1, srgb), roto_run(2, srgb)], four_run(srgb), om_run(srgb), om_render(srgb));
    for ms in other_spaces() {
        for (k, version) in [1, 2].into_iter().enumerate() {
            let got = roto_run(version, ms);
            for f in 0..2 {
                close(&base.0[k][f], &got[f], &format!("{ms:?}: Roto Brush version index {version}, frame {f}"));
            }
        }
        let (four, omm) = (four_run(ms), om_run(ms));
        for f in 0..2 {
            close(&base.1[f], &four[f], &format!("{ms:?}: Roto Brush 4.0, frame {f}"));
            close(&base.2[f], &omm[f], &format!("{ms:?}: Object Matte, frame {f}"));
        }
        close(&base.3, &om_render(ms), &format!("{ms:?}: Object Matte's render"));
    }
}

/// The keys. sRGB, unmanaged, linear sRGB and linear Rec. 709 (sRGB's primaries,
/// the same frames as before) keep every seed and stamp; a wide-gamut space's model segmentations
/// and Remove Background stores are its own; the classic engine's keys don't move.
#[test]
fn only_wide_gamut_spaces_get_new_model_keys() {
    use effectcraft_effects::source_frame::SourceFrame;
    let (s, f) = ([64.0, 48.0], 25.0);
    let srgb = |linear| ModelSpace { space: Some(ColorSpace::Srgb), linear };
    let same_as_srgb = [ModelSpace::default(), srgb(false), srgb(true), ModelSpace { space: Some(ColorSpace::Rec709), linear: true }];
    let wide: Vec<ModelSpace> = other_spaces().into_iter().filter(|ms| !same_as_srgb.contains(ms)).collect();
    assert_eq!(wide.len(), 7);
    let classic = roto_params(0, "2964-pinned");
    for ms in &wide {
        assert_eq!(roto::seed_in(&classic, s, f, *ms), roto::seed_in(&classic, s, f, ms.linear), "{ms:?}: 1.0 is the classic engine");
    }
    let m = Installed::new();
    for (v, pinned) in [(1, 0x3220_c0d2_e49a_5f47u64), (2, 0xaf77_86f4_65a9_ec7c)] {
        let p = roto_params(v, "2958-pinned");
        for ms in same_as_srgb {
            assert_eq!(roto::seed_in(&p, s, f, ms), roto::seed_in(&p, s, f, ms.linear), "version index {v}, {ms:?}: keeps its key");
        }
        assert_eq!(roto::seed_in(&p, s, f, srgb(false)), pinned, "version index {v}: sRGB keeps its key");
        let mut seen = std::collections::BTreeSet::new();
        for ms in &wide {
            let k = roto::seed_in(&p, s, f, *ms);
            assert_ne!(k, roto::seed_in(&p, s, f, ms.linear), "version index {v}, {ms:?}: its own key");
            assert!(seen.insert(k), "version index {v}, {ms:?}: not another space's");
        }
    }
    let no_model = object_params("2958-pinned");
    let model = Some(m.1.as_ref() as &dyn MaskModel);
    assert_eq!(om::seed(&no_model, s, f, model, srgb(false)), 0xe612_3c21_47bd_e638, "Object Matte: sRGB keeps its key");
    for ms in &wide {
        assert_eq!(om::seed(&no_model, s, f, None, *ms), om::seed(&no_model, s, f, None, false), "{ms:?}: no model, the classic engine");
        assert_ne!(om::seed(&no_model, s, f, model, *ms), om::seed(&no_model, s, f, model, ms.linear), "Object Matte, {ms:?}: its own key");
        let keys = |space: ModelSpace| om::frame_keys(&no_model, s, f, &[0, 1], Some(m.1.clone()), space);
        assert_ne!(keys(*ms), keys(ms.linear.into()), "Object Matte, {ms:?}: the job's and the render's keys");
    }
    // Remove Background's stamp (its embeddings, masks, soft alphas and verdicts).
    let sf = |ms: ModelSpace| SourceFrame { source: 0x2964, index: 0, frame: 0, size: (64, 48), comp: false, frames: 1, linear: ms.linear, space: ms.space };
    let stamp = |ms: ModelSpace| effectcraft_effects::autocutout::stamp_of(&sf(ms));
    for ms in same_as_srgb {
        assert_eq!(stamp(ms), stamp(ms.linear.into()), "{ms:?}");
    }
    assert_eq!(stamp(srgb(false)), 0x2964, "sRGB keeps its stamp");
    for ms in &wide {
        assert_ne!(stamp(*ms), stamp(ms.linear.into()), "{ms:?}");
    }
}

/// A frozen matte is the user's picture: a Roto Brush 2.0 / 3.0 or Object Matte
/// frozen in a wide-gamut project (the key the build before this package wrote: its keys didn't
/// hold the space) keeps showing and exporting the stored matte with no model call.
#[test]
fn a_matte_frozen_in_a_wide_gamut_project_stays_frozen() {
    let m = Installed::new();
    let alpha: Vec<f32> = (0..64 * 48).map(|i| ((i % 64) < 32) as u8 as f32).collect();
    let frozen = |key: String| {
        let mut fc = roto::FrozenCache { key, size: [64, 48], ..Default::default() };
        fc.frames.insert(1, roto::freeze_frame(&alpha, &vec![0; alpha.len()]));
        Value::Str(fc.to_json())
    };
    let (s, f) = ([64.0, 48.0], 25.0);
    for ms in other_spaces() {
        let shows_it = |id: &str, p: &Params, what: &str| {
            let spec = effectcraft_effects::find(id).unwrap();
            let host = Reports::default();
            let buf = effectcraft_effects::Buf { img: (*red_subject(ms)).clone(), offset: [0.0; 2], scale: 1.0, draw_scale: 1.0 };
            let out = effectcraft_effects::apply(spec, &effect_ctx_in(p, 1, ms, &host), buf).img;
            assert!(out.data[24 * 64 + 4][3] > 0.99 && out.data[24 * 64 + 60][3] < 0.01, "{ms:?}, {what}: the stored matte is shown");
            assert_eq!(host.provisional.load(Ordering::SeqCst), 0, "{ms:?}, {what}: an export takes it");
        };
        for v in [1, 2] {
            let mut p = roto_params(v, "2964-frozen");
            let key = roto::old_frozen_key(&p, s, f, ms.linear);
            p.values.insert(roto::FROZEN.into(), frozen(key));
            shows_it(roto::ID, &p, &format!("Roto Brush version index {v}"));
        }
        let mut p = object_params("2964-frozen");
        let key = om::old_frozen_key(&p, s, f, Some(m.1.as_ref()));
        p.values.insert(roto::FROZEN.into(), frozen(key));
        shows_it(om::ID, &p, "Object Matte");
    }
    assert_eq!(m.1.0.load(Ordering::SeqCst), 0, "no model call for a frozen frame");
}

/// Another trained model (Settings ▸ Roto Brush changed), counting its calls.
struct OtherModel(AtomicUsize);

const OTHER_INFO: ModelInfo = ModelInfo { id: "test-2966-other", ..INFO };

impl MaskModel for OtherModel {
    fn info(&self) -> &'static ModelInfo {
        &OTHER_INFO
    }
    fn segment(&self, rgb: &[[f32; 3]], w: usize, h: usize, p: &Prompt) -> effectcraft_segment::Result<Vec<f32>> {
        self.0.fetch_add(1, Ordering::SeqCst);
        ReadsEncoded.segment(rgb, w, h, p)
    }
}

/// A Frozen parameter holding, on layer frame 1, a pattern no model here makes:
/// the left half opaque.
fn frozen_pattern(key: &str) -> Value {
    let alpha: Vec<f32> = (0..64 * 48).map(|i| ((i % 64) < 32) as u8 as f32).collect();
    let mut fc = roto::FrozenCache { key: key.into(), size: [64, 48], ..Default::default() };
    fc.frames.insert(1, roto::freeze_frame(&alpha, &vec![0; alpha.len()]));
    Value::Str(fc.to_json())
}

/// Whether effect `id` on layer frame 1 shows [`frozen_pattern`], and whether an
/// export takes the frame.
fn shows_the_pattern(id: &str, p: &Params) -> bool {
    let spec = effectcraft_effects::find(id).unwrap();
    let host = Reports::default();
    let buf = effectcraft_effects::Buf { img: (*encoded_subject(false)).clone(), offset: [0.0; 2], scale: 1.0, draw_scale: 1.0 };
    let out = effectcraft_effects::apply(spec, &effect_ctx(p, 1, false, &host), buf).img;
    out.data[24 * 64 + 4][3] > 0.99 && out.data[24 * 64 + 60][3] < 0.01 && host.provisional.load(Ordering::SeqCst) == 0
}

/// A frozen matte is the user's picture: the model that made it changing in
/// Settings ▸ Roto Brush, or not being loaded yet (the slot empty), doesn't unfreeze it, and no
/// model is asked. A changed prompt or matte setting still does.
/// The keys (c) are literals: what the build in earlier versions stored with MobileSAM installed.
#[test]
fn a_frozen_matte_stays_frozen_when_the_model_changes() {
    let m = Installed::new();
    let other = Arc::new(OtherModel(AtomicUsize::new(0)));
    let (s, f) = ([64.0, 48.0], 25.0);
    let cases = [
        ("Roto Brush 2.0", roto::ID, roto_params(1, "2966-model"), "9f699acda382d54a"),
        ("Roto Brush 3.0", roto::ID, roto_params(2, "2966-model"), "cb2b3e90ae1049c1"),
        ("Object Matte", om::ID, object_params("2966-model"), "b82f57940d0642d8"),
    ];
    let mut frozen = vec![];
    for (what, id, p, old) in &cases {
        // A Freeze now (the model installed), and (c) one in earlier versions.
        let now = if *id == om::ID { om::frozen_key(p, s, f) } else { roto::frozen_key(p, s, f) };
        assert_ne!(now, *old, "{what}: a Freeze stores 2966's key");
        for key in [now.as_str(), *old] {
            let mut p = p.clone();
            p.values.insert(roto::FROZEN.into(), frozen_pattern(key));
            assert!(shows_the_pattern(id, &p), "{what}, {key}: frozen");
            // (a) another model chosen, (b) no model loaded (yet), or its file missing.
            // A key a Freeze stored in earlier versions too: it holds MobileSAM's id, and a
            // project opened with another model, or before MobileSAM loads, keeps its matte.
            roto::set_model(Some(other.clone()));
            assert!(shows_the_pattern(id, &p), "{what}, {key}: another model chosen");
            roto::set_model(None);
            assert!(shows_the_pattern(id, &p), "{what}, {key}: no model loaded");
            roto::set_model(Some(m.1.clone()));
            if key == now {
                frozen.push((*what, *id, p));
            }
        }
    }
    assert_eq!(m.1.0.load(Ordering::SeqCst), 0, "no model call for a frozen frame");
    assert_eq!(other.0.load(Ordering::SeqCst), 0, "no model call for a frozen frame");
    // A changed prompt or matte setting unfreezes: the model cuts again.
    let moved_stroke = {
        use effectcraft_track::roto::{RotoData, Stroke, StrokeKind};
        let mut d = RotoData::default();
        d.add(Stroke { kind: StrokeKind::Fg, frame: 0, radius: 2.0, points: vec![[30.0, 26.0], [34.0, 26.0]], object: 0 }, 2, [0, 2]);
        Value::Str(d.to_json())
    };
    for (what, id, p) in &frozen {
        let edits: [(&str, Value); 2] = if *id == om::ID {
            [("objectPoint", Value::Vec2([33.0, 25.0])), ("objectMatte/feather", Value::Scalar(4.0))]
        } else {
            [(roto::STROKES, moved_stroke.clone()), ("rotoBrushMatte/feather", Value::Scalar(4.0))]
        };
        for (k, v) in edits {
            let mut p = p.clone();
            p.values.insert(k.into(), v);
            let calls = m.1.0.load(Ordering::SeqCst);
            assert!(!shows_the_pattern(id, &p), "{what}: {k} changed, the matte is cut again");
            assert!(m.1.0.load(Ordering::SeqCst) > calls, "{what}: {k} changed, the model is asked");
        }
    }
}

/// Roto Brush 4.0 frozen with the Remove Background engine loaded keeps its matte
/// while the engine isn't loaded (yet), or its files are missing.
#[test]
fn a_roto_brush_4_stays_frozen_without_its_engine() {
    let _slot = ENGINE_SLOT.lock().unwrap_or_else(|p| p.into_inner());
    animation::set_roto_engine(Some(on_worker));
    WORKER.down.store(false, Ordering::SeqCst);
    let (s, f) = ([64.0, 48.0], 25.0);
    let base = roto_params(3, "2966-four");
    // And the keys a Freeze stored in earlier versions with the engine loaded (an
    // sRGB and a linear project's): they hold the engine's id.
    let keys = [roto::frozen_key(&base, s, f), roto::old_frozen_key(&base, s, f, false), roto::old_frozen_key(&base, s, f, true)];
    for key in keys {
        animation::set_roto_engine(Some(on_worker));
        let mut p = base.clone();
        p.values.insert(roto::FROZEN.into(), frozen_pattern(&key));
        let calls = WORKER.calls.load(Ordering::SeqCst);
        let loaded = shows_the_pattern(roto::ID, &p);
        animation::set_roto_engine(None);
        let unloaded = shows_the_pattern(roto::ID, &p);
        assert!(loaded && unloaded, "{key}: frozen with the engine {loaded}, without {unloaded}");
        assert_eq!(WORKER.calls.load(Ordering::SeqCst), calls, "{key}: no model call for a frozen frame");
    }
}

/// Object Matte on [`encoded_subject`], its point on frame 0, carried over frames
/// 0-6, its own chain per `key`.
fn om_walk_params(key: &str) -> Params {
    let mut p = object_params(key);
    p.values.insert("objectTracking/framesAfter".into(), Value::Scalar(6.0));
    p
}

/// Object Matte's frame `f` over `host`: the output alpha, summed.
fn om_walk_render(p: &Params, f: i64, host: &Walk) -> f32 {
    let spec = effectcraft_effects::find(om::ID).unwrap();
    let ctx = effectcraft_effects::EffectCtx {
        params: p,
        time: f as f64 / 25.0 + 0.001,
        layer_size: [64.0, 48.0],
        seed: 29_660,
        adjustment: false,
        env: effectcraft_effects::EffectEnv { host: Some(host), frame_rate: 25.0, ..Default::default() },
    };
    let out = effectcraft_effects::apply(
        spec,
        &ctx,
        effectcraft_effects::Buf { img: (*encoded_subject(false)).clone(), offset: [0.0; 2], scale: 1.0, draw_scale: 1.0 },
    );
    out.img.data.iter().map(|p| p[3]).sum()
}

/// Object Matte's walk can't read a frame: a final render stops on it
/// (once) instead of writing a blank layer, a preview keeps the blank frame out of the caches, a
/// frame outside the tracked span was never going to have a matte, and a walk that reads every
/// frame says nothing.
#[test]
fn object_matte_reports_a_frame_its_walk_cannot_read_to_a_final_render() {
    let _slot = ENGINE_SLOT.lock().unwrap_or_else(|p| p.into_inner()); // Object Matte reads the installed model
    let export = Walk::new(Some(2), true);
    assert_eq!(om_walk_render(&om_walk_params("2966-export"), 4, &export), 0.0, "no matte: the buffer is blank");
    let stops = export.stops();
    assert_eq!(stops.len(), 1, "{stops:?}");
    assert!(stops[0].contains("Object Matte on “Clip”: layer frame 4 needs layer frame 2, which can't be read"), "{stops:?}");
    assert!(export.provisional.load(Ordering::SeqCst) > 0);

    let preview = Walk::new(Some(2), false);
    assert_eq!(om_walk_render(&om_walk_params("2966-preview"), 4, &preview), 0.0, "a preview keeps the blank frame");
    assert!(preview.stops().is_empty());
    assert!(preview.provisional.load(Ordering::SeqCst) > 0, "and keeps it out of the caches");

    let outside = Walk::new(Some(2), true);
    assert_eq!(om_walk_render(&om_walk_params("2966-outside"), 9, &outside), 0.0);
    assert!(outside.stops().is_empty(), "{:?}", outside.stops());
    assert_eq!(outside.provisional.load(Ordering::SeqCst), 0);

    let readable = Walk::new(None, true);
    assert!(om_walk_render(&om_walk_params("2966-readable"), 4, &readable) > 0.0, "the matte");
    assert!(readable.stops().is_empty());
    assert_eq!(readable.provisional.load(Ordering::SeqCst), 0);
}

/// A precomp shows nothing past its nested comp (by the project's timing):
/// the frames that can't reach the reference frame stay blank and unreported, and the export goes
/// on. A frame inside the nested comp that doesn't read is still a failure.
#[test]
fn object_matte_on_a_precomp_goes_on_past_its_nested_comp() {
    let _slot = ENGINE_SLOT.lock().unwrap_or_else(|p| p.into_inner()); // Object Matte reads the installed model
    let past = Walk { nested: Some(2), ..Walk::new(Some(2), true) };
    assert_eq!(om_walk_render(&om_walk_params("2966-past"), 4, &past), 0.0);
    assert!(past.stops().is_empty(), "{:?}", past.stops());
    assert_eq!(past.provisional.load(Ordering::SeqCst), 0, "the same frame every time: it may be kept");

    let inside = Walk { nested: Some(10), ..Walk::new(Some(2), true) };
    assert_eq!(om_walk_render(&om_walk_params("2966-inside"), 4, &inside), 0.0);
    assert_eq!(inside.stops().len(), 1, "{:?}", inside.stops());
}

/// A buffer of another scale is the same frame (a text or shape layer whose
/// Scale animates is drawn at its on-screen scale): the walk reads it on this frame's grid, and
/// nothing is reported.
#[test]
fn object_matte_reads_a_frame_of_another_scale_on_its_own_grid() {
    let _slot = ENGINE_SLOT.lock().unwrap_or_else(|p| p.into_inner()); // Object Matte reads the installed model
    let export = Walk { half: Some(2), ..Walk::new(None, true) };
    assert!(om_walk_render(&om_walk_params("2966-half"), 4, &export) > 0.0, "the matte");
    assert!(export.stops().is_empty(), "{:?}", export.stops());
    assert_eq!(export.provisional.load(Ordering::SeqCst), 0);
}

/// A damaged Frozen frame on layer frame 4 (hand-edited or damaged
/// project): `size` and the `a` plane as stored.
fn damaged_frozen(key: String, size: [usize; 2], a: String) -> Value {
    let band = roto::freeze_frame(&[], &vec![0; 64 * 48]).b;
    let mut fc = roto::FrozenCache { key, size, ..Default::default() };
    fc.frames.insert(4, roto::FrozenFrame { a, b: band, ..Default::default() });
    Value::Str(fc.to_json())
}

/// The damaged forms item 4 names: a truncated `a` plane, a zero size, an
/// oversized and an overflowing size, and (as before) a plane of the wrong length.
fn damaged_forms() -> Vec<(&'static str, [usize; 2], String)> {
    let full = roto::freeze_frame(&vec![1.0; 64 * 48], &[]).a;
    let half: Vec<f32> = (0..64 * 48).map(|i| ((i % 64) < 32) as u8 as f32).collect();
    let cut = roto::freeze_frame(&half, &[]).a;
    vec![
        ("a truncated plane", [64, 48], cut[..cut.len() / 2].to_string()),
        ("a zero size", [0, 48], full.clone()),
        ("an oversized height", [64, 1 << 40], full.clone()),
        ("an overflowing size", [usize::MAX, 2], full.clone()),
        ("a plane of the wrong length", [64, 48], roto::freeze_frame(&[1.0; 10], &[]).a),
    ]
}

/// A damaged Frozen frame is unreadable: the live cut (the best picture
/// left) instead of a blank layer. but it isn't what the user froze: a final
/// render stops on it with the frame named, once; a preview shows the live cut.
#[test]
fn a_damaged_frozen_frame_renders_the_live_cut() {
    let _slot = ENGINE_SLOT.lock().unwrap_or_else(|p| p.into_inner()); // Object Matte reads the installed model
    let (s, fps) = ([64.0, 48.0], 25.0);
    let live = walk_render(&walk_params("2966-damaged", &[]), 4, &Walk::new(None, true));
    let om_live = om_walk_render(&om_walk_params("2966-damaged"), 4, &Walk::new(None, true));
    assert!(live > 0.0 && om_live > 0.0, "the live cuts: {live}, {om_live}");
    for (what, size, a) in damaged_forms() {
        for final_render in [false, true] {
            let mut p = walk_params("2966-damaged", &[]);
            let key = roto::frozen_key(&p, s, fps);
            p.values.insert(roto::FROZEN.into(), damaged_frozen(key, size, a.clone()));
            let host = Walk::new(None, final_render);
            assert_eq!(walk_render(&p, 4, &host), live, "Roto Brush, {what}: the live cut");
            let stops = host.stops();
            assert_eq!(stops.len(), final_render as usize, "Roto Brush, {what}: {stops:?}");
            assert!(stops.iter().all(|s| s.contains("Roto Brush on “Clip”: the frozen matte of layer frame 4 is damaged")), "{stops:?}");

            let mut p = om_walk_params("2966-damaged");
            let key = om::frozen_key(&p, s, fps);
            p.values.insert(roto::FROZEN.into(), damaged_frozen(key, size, a.clone()));
            let host = Walk::new(None, final_render);
            assert_eq!(om_walk_render(&p, 4, &host), om_live, "Object Matte, {what}: the live cut");
            let stops = host.stops();
            assert_eq!(stops.len(), final_render as usize, "Object Matte, {what}: {stops:?}");
            assert!(stops.iter().all(|s| s.contains("Object Matte on “Clip”: the frozen matte of layer frame 4 is damaged")), "{stops:?}");
        }
    }
    // A frame the Freeze didn't keep (outside the frozen frames) is the live cut, unreported.
    let mut p = walk_params("2966-damaged", &[]);
    let key = roto::frozen_key(&p, s, fps);
    p.values.insert(roto::FROZEN.into(), damaged_frozen(key, [64, 48], String::new()));
    let host = Walk::new(None, true);
    walk_render(&p, 5, &host);
    assert!(host.stops().is_empty(), "{:?}", host.stops());
}

/// A Freeze made with the Animation matte in earlier versions folded a per-session fingerprint
/// into its key: no later session matches it (here: a key no form gives). Its frames cover the
/// span at the layer's size, so it is stale: the render cuts live and the panel offers Keep; after
/// Keep its frames are used. A matching cache isn't stale; one short of the span, or of another
/// size, isn't offered.
#[test]
fn a_matte_frozen_with_a_key_no_session_can_rebuild_is_stale_until_kept() {
    let m = Installed::new();
    let (s, f) = ([64.0, 48.0], 25.0);
    let limits = [0, 100];
    // Left half opaque: a pattern the model (the square) can't produce.
    let alpha: Vec<f32> = (0..64 * 48).map(|i| ((i % 64) < 32) as u8 as f32).collect();
    let with = |mut p: Params, key: &str, frames: std::ops::RangeInclusive<i64>, size: [usize; 2]| {
        let mut fc = roto::FrozenCache { key: key.into(), size, ..Default::default() };
        for g in frames {
            fc.frames.insert(g, roto::freeze_frame(&alpha, &vec![0; alpha.len()]));
        }
        p.values.insert(roto::FROZEN.into(), Value::Str(fc.to_json()));
        p
    };
    let kept = |mut p: Params, json: String| {
        p.values.insert(roto::FROZEN.into(), Value::Str(json));
        p
    };
    // The stored matte on the base / reference frame, and the model calls the render made.
    let shown = |id: &str, p: &Params| {
        let spec = effectcraft_effects::find(id).unwrap();
        let host = Reports::default();
        let calls = m.1.0.load(Ordering::SeqCst);
        let buf = effectcraft_effects::Buf { img: (*encoded_subject(false)).clone(), offset: [0.0; 2], scale: 1.0, draw_scale: 1.0 };
        let out = effectcraft_effects::apply(spec, &effect_ctx(p, 0, false, &host), buf).img;
        (out.data[24 * 64 + 4][3] > 0.99 && out.data[24 * 64 + 60][3] < 0.01, m.1.0.load(Ordering::SeqCst) - calls)
    };
    let unknowable = "0123456789abcdef";

    // Roto Brush 2.0, span 0-2.
    let base = roto_params(1, "2970-stale");
    assert_eq!(roto::data(&base).span, [0, 2]);
    let stale = with(base.clone(), unknowable, 0..=2, [64, 48]);
    assert!(roto::is_frozen(&stale) && roto::frozen_stale(&stale, s, f), "Roto Brush: frozen in an older session is stale");
    let (stored, calls) = shown(roto::ID, &stale);
    assert!(!stored && calls > 0, "Roto Brush: until Keep the render cuts live");
    let k = kept(stale.clone(), roto::kept_frozen(&stale, s, f).expect("Roto Brush: Keep"));
    assert!(!roto::frozen_stale(&k, s, f), "Roto Brush: kept, not stale");
    assert_eq!(shown(roto::ID, &k), (true, 0), "Roto Brush: kept frames are used, no model call");
    let now = with(base.clone(), &roto::frozen_key(&base, s, f), 0..=2, [64, 48]);
    assert!(!roto::frozen_stale(&now, s, f) && roto::kept_frozen(&now, s, f).is_none(), "Roto Brush: a matching key isn't stale");
    // A Freeze written now (its key form set) misses only because
    // its settings changed: not stale, Keep would lay the old matte over the new settings.
    let marked = |p: &Params| {
        let Some(Value::Str(j)) = p.values.get(roto::FROZEN) else { panic!("frozen") };
        let mut fc = roto::FrozenCache::from_json(j).unwrap();
        fc.form = roto::KEY_FORM;
        kept(p.clone(), fc.to_json())
    };
    let changed = marked(&stale);
    assert!(roto::is_frozen(&changed) && !roto::frozen_stale(&changed, s, f), "Roto Brush: a Freeze from 2970 on whose settings changed isn't stale");
    assert!(roto::kept_frozen(&changed, s, f).is_none(), "Roto Brush: nothing to keep");
    for (p, what) in [(with(base.clone(), unknowable, 0..=1, [64, 48]), "short of the span"), (with(base.clone(), unknowable, 0..=2, [32, 24]), "another size")]
    {
        assert!(!roto::frozen_stale(&p, s, f) && roto::kept_frozen(&p, s, f).is_none(), "Roto Brush: {what} isn't offered");
    }

    // Object Matte, reference frame 0, frames after 2.
    let model = Some(m.1.as_ref() as &dyn MaskModel);
    let base = object_params("2970-stale");
    let stale = with(base.clone(), unknowable, 0..=2, [64, 48]);
    assert!(om::is_frozen(&stale) && om::frozen_stale(&stale, s, f, limits, model), "Object Matte: frozen in an older session is stale");
    let (stored, calls) = shown(om::ID, &stale);
    assert!(!stored && calls > 0, "Object Matte: until Keep the render cuts live");
    let k = kept(stale.clone(), om::kept_frozen(&stale, s, f, limits, model).expect("Object Matte: Keep"));
    assert!(!om::frozen_stale(&k, s, f, limits, model), "Object Matte: kept, not stale");
    assert_eq!(shown(om::ID, &k), (true, 0), "Object Matte: kept frames are used, no model call");
    let now = with(base.clone(), &om::frozen_key(&base, s, f), 0..=2, [64, 48]);
    assert!(!om::frozen_stale(&now, s, f, limits, model) && om::kept_frozen(&now, s, f, limits, model).is_none(), "Object Matte: a matching key isn't stale");
    assert!(!om::frozen_stale(&with(base.clone(), unknowable, 0..=1, [64, 48]), s, f, limits, model), "Object Matte: short of the span isn't offered");
    let changed = marked(&stale);
    assert!(
        !om::frozen_stale(&changed, s, f, limits, model) && om::kept_frozen(&changed, s, f, limits, model).is_none(),
        "Object Matte: a Freeze from 2970 on isn't stale"
    );
    assert_eq!(
        roto::FrozenCache::from_json(&om::kept_frozen(&stale, s, f, limits, model).unwrap()).unwrap().form,
        roto::KEY_FORM,
        "Object Matte: Keep sets the key form"
    );
    // The layer ends at frame 1: the Freeze took 0-1, which is then the whole span.
    assert!(om::frozen_stale(&with(base.clone(), unknowable, 0..=1, [64, 48]), s, f, [0, 1], model), "Object Matte: the span inside the layer");
}

/// The host of a render at a time inside a frame of an animated setting: the
/// instance's parameters at the frame's start are `.1`.
struct ParamsAt<'a>(&'a Reports, Params);

impl effectcraft_effects::EffectHost for ParamsAt<'_> {
    fn layer(&self, _: u64, _: bool) -> Option<effectcraft_effects::LayerPixels> {
        None
    }
    fn audio(&self, _: u64, _: f64, _: usize, _: u32) -> Option<Vec<f32>> {
        None
    }
    fn self_at(&self, t: f64, effects: usize) -> Option<effectcraft_effects::Buf> {
        effectcraft_effects::EffectHost::self_at(self.0, t, effects)
    }
    fn ai_step_failed(&self, why: &str) {
        effectcraft_effects::EffectHost::ai_step_failed(self.0, why)
    }
    fn provisional(&self) {
        effectcraft_effects::EffectHost::provisional(self.0)
    }
    fn params_at(&self, _: f64) -> Option<Params> {
        Some(self.1.clone())
    }
}

/// A Freeze now keys each frame with its own parameters (an animated
/// Feather: 3 per frame here): frame 1 shows its stored matte with its Feather, also at a time inside
/// the frame where the Feather has moved on (the frame's start through the host), and is cut live
/// once its Feather is edited. A Freeze made before (no frame keys) still goes by the whole Freeze's
/// key. Roto Brush 2.0 and Object Matte.
#[test]
fn a_frozen_frame_is_used_by_its_own_key_and_an_older_one_by_the_whole_freezes() {
    let m = Installed::new();
    let (s, fps) = ([64.0, 48.0], 25.0);
    // Left half opaque: a pattern the model (the square) can't produce.
    let alpha: Vec<f32> = (0..64 * 48).map(|i| ((i % 64) < 32) as u8 as f32).collect();
    for (id, base, feather) in [(roto::ID, roto_params(1, "2972-own"), "rotoBrushMatte/feather"), (om::ID, object_params("2972-own"), "objectMatte/feather")] {
        let key = |p: &Params| if id == om::ID { om::frozen_key(p, s, fps) } else { roto::frozen_key(p, s, fps) };
        let feathered = |v: f64| {
            let mut p = base.clone();
            p.values.insert(feather.into(), Value::Scalar(v));
            p
        };
        let frozen = |p: Params, own: bool| {
            let mut fc = roto::FrozenCache { key: key(&base), size: [64, 48], form: roto::KEY_FORM, ..Default::default() };
            for g in 0..=2 {
                let k = if own { key(&feathered(3.0 * g as f64)) } else { String::new() };
                fc.frames.insert(g, roto::FrozenFrame { k, ..roto::freeze_frame(&alpha, &vec![0; alpha.len()]) });
            }
            let mut p = p;
            p.values.insert(roto::FROZEN.into(), Value::Str(fc.to_json()));
            p
        };
        // Frame 1's stored matte shown, and the model calls the render made.
        let shown = |p: &Params, at: Option<Params>| {
            roto::purge();
            let spec = effectcraft_effects::find(id).unwrap();
            let host = Reports::default();
            let inside = at.map(|a| ParamsAt(&host, a));
            let mut ctx = effect_ctx(p, 1, false, &host);
            if let Some(h) = &inside {
                ctx.env.host = Some(h);
            }
            let calls = m.1.0.load(Ordering::SeqCst);
            let buf = effectcraft_effects::Buf { img: (*encoded_subject(false)).clone(), offset: [0.0; 2], scale: 1.0, draw_scale: 1.0 };
            let out = effectcraft_effects::apply(spec, &ctx, buf).img;
            (out.data[24 * 64 + 4][3] > 0.99 && out.data[24 * 64 + 60][3] < 0.01, m.1.0.load(Ordering::SeqCst) - calls)
        };
        let own = |v: f64| frozen(feathered(v), true);
        assert_eq!(shown(&own(3.0), None), (true, 0), "{id}: frame 1 with its own Feather: the stored matte");
        let (stored, _) = shown(&own(4.0), None);
        assert!(!stored, "{id}: frame 1's Feather edited: cut live");
        assert_eq!(shown(&own(3.75), Some(feathered(3.0))), (true, 0), "{id}: inside frame 1 (its start's Feather): the stored matte");
        let (stored, _) = shown(&own(3.75), Some(feathered(4.0)));
        assert!(!stored, "{id}: inside frame 1, its start's Feather edited: cut live");
        let older = |v: f64| frozen(feathered(v), false);
        assert_eq!(shown(&older(0.0), None), (true, 0), "{id}: a Freeze before 2972 with the base frame's settings: the stored matte");
        let (stored, _) = shown(&older(3.0), None);
        assert!(!stored, "{id}: a Freeze before 2972, another Feather: cut live, as before");
    }
}
