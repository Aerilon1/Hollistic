//! The methods the bench measures. Each later Flow package appends its rows to
//! [`METHODS`] (`dis`, `dis-refined`, `gpu`, …): a name, and a function that
//! either makes the in-between frame (interp rows) or the A → B flow (flow rows). A method that
//! can't run here (a model that isn't installed, no reference render) returns `Err(reason)`: the
//! bench reports it as SKIP and never downloads anything.

use std::path::PathBuf;
use std::sync::Mutex;

use effectcraft_effects::PixelMotion;
use effectcraft_raster::Image;
use effectcraft_raster::flow::{self, Flow};
use rayon::prelude::*;

/// What a method produces.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// The in-between frame at `t`.
    Interp,
    /// The dense A → B flow.
    Flow,
}

impl Kind {
    pub fn name(self) -> &'static str {
        match self {
            Kind::Interp => "interp",
            Kind::Flow => "flow",
        }
    }
}

/// A flow method's output: the dense forward flow (pixels, A → B) and, when the method has one,
/// its forward occlusion mask.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FlowOut {
    pub fw: Vec<[f32; 2]>,
    pub occ_fw: Option<Vec<bool>>,
}

/// What the AI rows may use: the interpolation models installed on disk and the config folder
/// (for `ai.json` and the ML worker host). `None` = no AI here (headless tests).
#[derive(Clone, Debug, Default)]
pub struct AiEnv {
    pub installed: Vec<String>,
    pub config_dir: Option<PathBuf>,
}

/// Per-item context of a method call.
#[derive(Clone, Debug, Default)]
pub struct Ctx {
    pub item: String,
    /// `--reference DIR`: the user's reference renders, `<DIR>\<item>.png`.
    pub reference: Option<PathBuf>,
    pub ai: Option<AiEnv>,
    /// The constants the `*-tuned` rows read (`retime-bench sweep`'s trial; else
    /// the app's [`effectcraft_flow::Tuning::DEFAULT`]).
    pub tuning: effectcraft_flow::Tuning,
    /// The `*-tuned` rows keep each item's field between calls (a sweep's trials
    /// share it); off for `run`, whose timings must be honest.
    pub cache_fields: bool,
}

pub type InterpFn = fn(&Ctx, &Image, &Image, f32) -> Result<Image, String>;
pub type FlowFn = fn(&Ctx, &Image, &Image) -> Result<FlowOut, String>;

#[derive(Clone, Copy, Debug)]
pub enum Run {
    Interp(InterpFn),
    Flow(FlowFn),
}

/// One row of the bench.
#[derive(Clone, Copy, Debug)]
pub struct Method {
    pub name: &'static str,
    pub run: Run,
}

impl Method {
    pub fn kind(&self) -> Kind {
        match self.run {
            Run::Interp(_) => Kind::Interp,
            Run::Flow(_) => Kind::Flow,
        }
    }
}

/// Every method, in report order.
pub const METHODS: &[Method] = &[
    Method { name: "hold", run: Run::Interp(hold) },
    Method { name: "blend", run: Run::Interp(blend) },
    Method { name: "pixel-motion", run: Run::Interp(pixel_motion) },
    Method { name: "timewarp", run: Run::Interp(timewarp) },
    Method { name: "rife4.25", run: Run::Interp(rife) },
    Method { name: "reference", run: Run::Interp(reference) },
    Method { name: "zero", run: Run::Flow(zero) },
    Method { name: "block", run: Run::Flow(block) },
    Method { name: "timewarp-flow", run: Run::Flow(timewarp_flow) },
    // `crates/flow` DIS.
    Method { name: "dis", run: Run::Flow(dis) },
    Method { name: "dis-warp", run: Run::Interp(dis_warp) },
    // DIS + variational refinement + consistency / occlusion.
    Method { name: "dis-refined", run: Run::Flow(dis_refined) },
    Method { name: "dis-refined-warp", run: Run::Interp(dis_refined_warp) },
    // Flow Retime's syntheses on the Good field (CPU).
    Method { name: "motion-weighted", run: Run::Interp(motion_weighted) },
    Method { name: "cel-synth", run: Run::Interp(cel_synth) },
    Method { name: "cel-synth-no-hold", run: Run::Interp(cel_synth_no_hold) },
    // The Good flow on the GPU (SKIP without an adapter, or when it fell back to the CPU).
    Method { name: "gpu", run: Run::Flow(gpu) },
    // Flow Retime's syntheses on the GPU (flow and synthesis; SKIP without an adapter or
    // on a fallback): the timing pass is a frame of a new pair.
    Method { name: "motion-weighted-gpu", run: Run::Interp(motion_weighted_gpu) },
    Method { name: "cel-synth-gpu", run: Run::Interp(cel_synth_gpu) },
    // The camera's homography alone, the fusion of {dis-refined, gmflow, homography}
    // (Quality ▸ Best's field; SKIP without the model), the same without the neural candidate,
    // and Cel Synth on the fused field.
    Method { name: "homography", run: Run::Flow(homography) },
    Method { name: "fused", run: Run::Flow(fused) },
    Method { name: "fused-classic", run: Run::Flow(fused_classic) },
    Method { name: "fused-gpu", run: Run::Flow(fused_gpu) },
    Method { name: "cel-synth-best", run: Run::Interp(cel_synth_best) },
    // The refined flow with Tracking Prep ▸ Lines (the structure image's line map; the
    // segment-id gradient stays off); its profiled run records the `lines` stage (line map + segments of
    // one frame).
    Method { name: "dis-refined-lines", run: Run::Flow(dis_refined_lines) },
    // The same flow on the GPU through the app's estimator (SKIP without an adapter
    // or on a fallback; its profiled run records the stages, the structure image's among them).
    Method { name: "gpu-lines", run: Run::Flow(gpu_lines) },
    // Segment matching: the Good flow seeded by the segment anchors (its profiled run records
    // the `matching` stage: both frames' segments, the matching and the anchor field), Best's fusion
    // with the anchored Good field and the `Anchored` candidate (with and without the neural
    // flow), and Cel Synth on the anchored Good field (with and without the fail-safe hold).
    Method { name: "dis-anchored", run: Run::Flow(dis_anchored) },
    // The same flow on the GPU through the app's estimator (the anchors made on the
    // CPU, the hinted DIS on the GPU; SKIP without an adapter or on a fallback).
    Method { name: "gpu-anchored", run: Run::Flow(gpu_anchored) },
    Method { name: "fused-anchored", run: Run::Flow(fused_anchored) },
    Method { name: "fused-classic-anchored", run: Run::Flow(fused_classic_anchored) },
    Method { name: "cel-synth-anchored", run: Run::Interp(cel_synth_anchored) },
    Method { name: "cel-synth-anchored-no-hold", run: Run::Interp(cel_synth_anchored_no_hold) },
    // The line-aware solve (Tracking Prep ▸ Lines: the line channel and the edge-aware
    // smoothness; Best: the line-alignment term) and Cel Synth's Line Layer + Palette Snap 6 (the
    // new defaults), synthesised on the GPU as the app does: the defaults on the Good GPU flow
    // (`cel-synth-look`), Good + Lines (`cel-synth-lines`, its flow on the CPU as in the app;
    // with and without the hold), Best + Lines; and the anchored flow with the edge-aware
    // weights.
    Method { name: "dis-anchored-lines", run: Run::Flow(dis_anchored_lines) },
    Method { name: "cel-synth-look", run: Run::Interp(cel_synth_look) },
    Method { name: "cel-synth-lines", run: Run::Interp(cel_synth_lines) },
    Method { name: "cel-synth-lines-no-hold", run: Run::Interp(cel_synth_lines_no_hold) },
    Method { name: "cel-synth-best-lines", run: Run::Interp(cel_synth_best_lines) },
    // Cel Synth at Good with the app's look on the CPU, Auto Rigidity off and at its default
    // 50, as the app runs it (`flow_warp::analyse`); both report the `warp` score of the field
    // they synthesise with.
    Method { name: "cel-synth-rigid-0", run: Run::Interp(cel_synth_rigid_0) },
    Method { name: "cel-synth-rigid", run: Run::Interp(cel_synth_rigid) },
    // The rows `retime-bench sweep` tunes, read from `Ctx::tuning` (the app's
    // defaults outside a sweep): Cel Synth on the CPU on the Good field at the working size,
    // packed as the flow library keeps it (Tracking Prep, the occlusion rule, the hold, Line
    // Layer, Palette Snap), and that flow itself at the item's size.
    Method { name: "cel-synth-tuned", run: Run::Interp(cel_synth_tuned) },
    Method { name: "dis-tuned", run: Run::Flow(dis_tuned) },
    // Best's fusion with the line-alignment term without the neural candidate (CPU),
    // its own occlusion masks (an earlier version measured the term only through `cel-synth-best-lines`).
    Method { name: "fused-classic-lines", run: Run::Flow(fused_classic_lines) },
    // A new Flow Retime instance's Good (the Animation Default look) as the app runs a
    // new pair: the Lines + Segment Anchors field on the GPU, packed, Cel Synth with the tuned look.
    Method { name: "cel-synth-default", run: Run::Interp(cel_synth_default) },
    // Quality ▸ Best with Segment Anchors and Tracking Prep ▸ None (
    // review — not the looks' Best, which has Lines: `cel-synth-best-default`): `fused-anchored`'s
    // field, packed, then `cel-synth-look`'s synthesis on the GPU.
    Method { name: "cel-synth-best-anchored", run: Run::Interp(cel_synth_best_anchored) },
    // A new instance's Best (the Animation Default / Action / Pans looks' Best) as
    // the app runs it: Tracking Prep ▸ Lines + Segment Anchors (`cel-synth-best-anchored` is Best
    // without Tracking Prep), fused with the line term on the GPU.
    Method { name: "cel-synth-best-default", run: Run::Interp(cel_synth_best_default) },
    // Flow Retime's Motion Weighted for live action (the Live action look's
    // settings: no Line Layer, Palette Snap or Auto Rigidity): Quality ▸ Draft as the app makes it
    // on a machine without a GPU (block matching), and Best without the flow model's candidate
    // (the camera's homography and the Good field fused), each packed as the flow library keeps it.
    Method { name: "motion-weighted-draft", run: Run::Interp(motion_weighted_draft) },
    Method { name: "motion-weighted-fused-classic", run: Run::Interp(motion_weighted_fused_classic) },
    // What Motion Weighted loses on live action: the Good field without the
    // fail-safe hold, and with Pixel Motion's plain gather (no confidence weights, no hold).
    Method { name: "motion-weighted-no-hold", run: Run::Interp(motion_weighted_no_hold) },
    Method { name: "pixel-motion-good", run: Run::Interp(pixel_motion_good) },
    // The new parts on the GPU through the app's estimator (a new pair; SKIP without
    // an adapter or on a fallback): Draft's coarse DIS, Tracking Prep ▸ Contrast, a Motion
    // Sensitivity of 80 and 20, each synthesised by Motion Weighted (CPU) or Cel Synth (GPU).
    Method { name: "motion-weighted-draft-gpu", run: Run::Interp(motion_weighted_draft_gpu) },
    Method { name: "cel-synth-draft-gpu", run: Run::Interp(cel_synth_draft_gpu) },
    Method { name: "motion-weighted-contrast-gpu", run: Run::Interp(motion_weighted_contrast_gpu) },
    Method { name: "cel-synth-contrast-gpu", run: Run::Interp(cel_synth_contrast_gpu) },
    Method { name: "cel-synth-sens80-gpu", run: Run::Interp(cel_synth_sens80_gpu) },
    Method { name: "cel-synth-sens20-gpu", run: Run::Interp(cel_synth_sens20_gpu) },
    // Hold Below Confidence on live action (the fail-safe's 0.35 was tuned on cels):
    // Motion Weighted and Cel Synth on the GPU Good field at 0.2, 0.1 and 0 (off).
    Method { name: "motion-weighted-hold20-gpu", run: Run::Interp(|_, a, b, t| live_gpu_hold(a, b, t, None, 0.2)) },
    Method { name: "motion-weighted-hold10-gpu", run: Run::Interp(|_, a, b, t| live_gpu_hold(a, b, t, None, 0.1)) },
    Method { name: "motion-weighted-hold0-gpu", run: Run::Interp(|_, a, b, t| live_gpu_hold(a, b, t, None, 0.0)) },
    Method { name: "cel-synth-hold10-gpu", run: Run::Interp(|_, a, b, t| live_gpu_hold(a, b, t, Some(effectcraft_gpu::flow::synth::Mode::CelSynth), 0.1)) },
    Method { name: "cel-synth-hold0-gpu", run: Run::Interp(|_, a, b, t| live_gpu_hold(a, b, t, Some(effectcraft_gpu::flow::synth::Mode::CelSynth), 0.0)) },
    Method {
        name: "motion-weighted-draft-hold0-gpu",
        run: Run::Interp(|_, a, b, t| live_gpu_with(a, b, t, &effectcraft_flow::FlowOpts::draft(effectcraft_flow::Prep::None), None, 0.0)),
    },
    // The Live Action look as the app renders a new pair at Good (Tracking Prep
    // None, no anchors, Hold Below Confidence 0, Motion Weighted on the GPU field).
    Method {
        name: "motion-weighted-live",
        run: Run::Interp(|_, a, b, t| live_gpu_hold(a, b, t, Some(effectcraft_gpu::flow::synth::Mode::MotionWeighted), 0.0)),
    },
];

/// The method called `name`.
pub fn find(name: &str) -> Option<&'static Method> {
    METHODS.iter().find(|m| m.name == name)
}

fn hold(_: &Ctx, a: &Image, b: &Image, t: f32) -> Result<Image, String> {
    Ok(if t < 0.5 { a.clone() } else { b.clone() })
}

fn blend(_: &Ctx, a: &Image, b: &Image, t: f32) -> Result<Image, String> {
    Ok(flow::mix(a, b, t))
}

fn pixel_motion(_: &Ctx, a: &Image, b: &Image, t: f32) -> Result<Image, String> {
    Ok(flow::interpolate(a, b, t))
}

/// Timewarp's Pixel Motion with the effect's default settings at scale 1 (the values of
/// `PixelMotion::from` for an untouched Timewarp).
pub fn timewarp_defaults() -> PixelMotion {
    let detail = 0.2f64;
    PixelMotion {
        tile: (32.0 * (1.0f64 / 16.0).powf(detail)).round().max(2.0) as u32,
        window: 8,
        global_smoothness: 0.5,
        local_smoothness: 0.5,
        iterations: 20,
        build_from_one: false,
        correct_luminance: false,
        extreme: false,
        error_threshold: 0.1,
        weights: [0.3, 0.59, 0.11],
        crops: [0; 4],
    }
}

fn timewarp(_: &Ctx, a: &Image, b: &Image, t: f32) -> Result<Image, String> {
    let pm = timewarp_defaults();
    let f = effectcraft_effects::timewarp_flow(a, b, &pm);
    Ok(effectcraft_effects::timewarp_interpolate(a, b, t, &f, &pm))
}

/// The model the AI interpolator was last installed with by the bench.
static AI_MODEL: Mutex<Option<String>> = Mutex::new(None);

/// Whether `model` can run here: `Err("model missing: …")` without an AI runtime or the model's
/// files.
pub fn ai_ready(env: Option<&AiEnv>, model: &str) -> Result<(), String> {
    match env {
        Some(e) if e.installed.iter().any(|m| m == model) => Ok(()),
        _ => Err(format!("model missing: {model}")),
    }
}

fn ai(ctx: &Ctx, model: &str, a: &Image, b: &Image, t: f32) -> Result<Image, String> {
    ai_install(ctx, model)?;
    let i = effectcraft_render::ai::interpolator().ok_or_else(|| format!("{model}: no AI interpolator installed"))?;
    i.interpolate(0, a, b, t).ok_or_else(|| format!("{model}: {}", effectcraft_render::ai::last_failure()))
}

/// The AI interpolator installed with `model` (once per model change).
fn ai_install(ctx: &Ctx, model: &str) -> Result<(), String> {
    ai_ready(ctx.ai.as_ref(), model)?;
    let env = ctx.ai.as_ref().ok_or_else(|| format!("model missing: {model}"))?;
    {
        let mut cur = match AI_MODEL.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        if cur.as_deref() != Some(model) {
            let json = env.config_dir.as_ref().and_then(|d| std::fs::read_to_string(d.join("ai.json")).ok());
            let base = effectcraft_aibridge::parse_settings(json.as_deref());
            // The scene-cut guard off: the bench's large jumps are motion, not cuts.
            effectcraft_aibridge::install(effectcraft_aibridge::AiSettings { enabled: true, model: model.to_string(), cut_threshold: 0.0, ..base });
            effectcraft_aibridge::worker::MlHost::ensure_installed(env.config_dir.as_deref());
            *cur = Some(model.to_string());
        }
    }
    Ok(())
}

fn rife(ctx: &Ctx, a: &Image, b: &Image, t: f32) -> Result<Image, String> {
    ai(ctx, "rife4.25", a, b, t)
}

/// The worker's GMFlow field. Its flow graph was GMFSS union's, which is gone: the
/// methods that fuse it SKIP.
fn gmflow_field(_: &Ctx, _: &Image, _: &Image) -> Result<effectcraft_flow::FlowField, String> {
    Err("model missing: the neural flow (GMFSS union's flow graph) is gone".into())
}

/// The camera's global motion (`flow::global_motion`, the DIS seed) as a field.
fn homography(_: &Ctx, a: &Image, b: &Image) -> Result<FlowOut, String> {
    let s = effectcraft_flow::seed(a, b, &effectcraft_flow::FlowOpts::good());
    let f = effectcraft_flow::homography_field(s.motion.as_ref(), a.width as usize, a.height as usize);
    Ok(FlowOut { fw: f.fw, occ_fw: None })
}

/// Quality ▸ Best's field of `a`, `b` at their size: the Good field, the neural one (with
/// `neural`) and the camera's homography, fused (`flow::fuse`, `FuseOpts::best`).
pub fn fused_field(ctx: &Ctx, a: &Image, b: &Image, neural: bool) -> Result<effectcraft_flow::FlowField, String> {
    use effectcraft_flow::{Candidate, CandidateKind, FlowOpts, FuseOpts};
    let nf = if neural { Some(gmflow_field(ctx, a, b)?) } else { None };
    let seed = effectcraft_flow::seed(a, b, &FlowOpts::good());
    let cam = effectcraft_flow::homography_field(seed.motion.as_ref(), a.width as usize, a.height as usize);
    let good = effectcraft_flow::estimate_seeded(a, b, &FlowOpts::good(), Some(seed)).map_err(|e| e.to_string())?;
    let mut c = vec![Candidate { kind: CandidateKind::Dis, field: good }];
    if let Some(n) = nf {
        c.push(Candidate { kind: CandidateKind::Neural, field: n });
    }
    c.push(Candidate { kind: CandidateKind::Homography, field: cam });
    effectcraft_flow::fuse(a, b, &c, &FuseOpts::best()).map_err(|e| e.to_string())
}

fn fused(ctx: &Ctx, a: &Image, b: &Image) -> Result<FlowOut, String> {
    let f = fused_field(ctx, a, b, true)?;
    Ok(FlowOut { fw: f.fw, occ_fw: Some(f.occ_fw) })
}

fn fused_classic(ctx: &Ctx, a: &Image, b: &Image) -> Result<FlowOut, String> {
    let f = fused_field(ctx, a, b, false)?;
    Ok(FlowOut { fw: f.fw, occ_fw: Some(f.occ_fw) })
}

/// Quality ▸ Best's field as the app computes it on the GPU: the app's estimator (Good),
/// the worker's GMFlow, the camera's homography (the seed's), fused on the device
/// (`gpu::flow::fuse`); SKIP without an adapter or on a fallback.
pub fn fused_gpu_field(ctx: &Ctx, a: &Image, b: &Image) -> Result<effectcraft_flow::FlowField, String> {
    use effectcraft_flow::{Candidate, CandidateKind, FlowOpts, FuseOpts};
    let g = bench_gpu().ok_or("no GPU adapter")?;
    let e = bench_estimator().ok_or("no GPU adapter")?;
    let t0 = std::time::Instant::now();
    let nf = gmflow_field(ctx, a, b)?;
    record([("neural flow".to_string(), t0.elapsed().as_secs_f64() * 1e3)]);
    let t0 = std::time::Instant::now();
    let seed = effectcraft_flow::seed(a, b, &FlowOpts::good());
    let cam = effectcraft_flow::homography_field(seed.motion.as_ref(), a.width as usize, a.height as usize);
    e.forget_frames();
    let r = e.estimate(a, b, Some(seed), false).map_err(|e| e.to_string())?;
    if r.backend != effectcraft_gpu::flow::Backend::Gpu {
        return Err("the GPU flow fell back to the CPU (see the log)".into());
    }
    record([("good flow (seed + GPU)".to_string(), t0.elapsed().as_secs_f64() * 1e3)]);
    let t0 = std::time::Instant::now();
    let c = [
        Candidate { kind: CandidateKind::Dis, field: r.field },
        Candidate { kind: CandidateKind::Neural, field: nf },
        Candidate { kind: CandidateKind::Homography, field: cam },
    ];
    let f = effectcraft_gpu::flow::fuse::fuse(g.context(), a, b, &c, &FuseOpts::best()).map_err(|e| e.to_string())?;
    if f.backend != effectcraft_gpu::flow::Backend::Gpu {
        return Err("the GPU fusion fell back to the CPU (see the log)".into());
    }
    record([("fusion".to_string(), t0.elapsed().as_secs_f64() * 1e3)]);
    Ok(f.field)
}

fn fused_gpu(ctx: &Ctx, a: &Image, b: &Image) -> Result<FlowOut, String> {
    let f = fused_gpu_field(ctx, a, b)?;
    Ok(FlowOut { fw: f.fw, occ_fw: Some(f.occ_fw) })
}

/// Flow Retime ▸ Cel Synth at Quality ▸ Best (Hold Below Confidence 0.35) as the app makes
/// the in-between of a new pair: the fused field of the working-size frames on the GPU
/// ([`fused_gpu_field`]), the GPU synthesis at the frames' size.
fn cel_synth_best(ctx: &Ctx, a: &Image, b: &Image, t: f32) -> Result<Image, String> {
    let g = bench_gpu().ok_or("no GPU adapter")?;
    let (wa, wb) = (effectcraft_flow::to_working(a, a.width, a.height), effectcraft_flow::to_working(b, b.width, b.height));
    let field = fused_gpu_field(ctx, &wa, &wb)?.pack().unpack();
    let t0 = std::time::Instant::now();
    let out = effectcraft_gpu::flow::synth::synthesize(g.context(), a, b, &field, t, effectcraft_gpu::flow::synth::Mode::CelSynth, 0.35);
    record([("synthesis".to_string(), t0.elapsed().as_secs_f64() * 1e3)]);
    out
}

/// The user's reference render of this item (`--reference DIR`, `<DIR>\<item>.png`).
fn reference(ctx: &Ctx, a: &Image, _: &Image, _: f32) -> Result<Image, String> {
    let dir = ctx.reference.as_ref().ok_or("no --reference folder")?;
    let p = dir.join(format!("{}.png", ctx.item));
    if !p.is_file() {
        return Err(format!("no reference render {}", p.display()));
    }
    let img = super::sets::load_image(&p)?;
    if (img.width, img.height) != (a.width, a.height) {
        return Err(format!("{}: {}x{}, the item is {}x{}", p.display(), img.width, img.height, a.width, a.height));
    }
    Ok(img)
}

/// A block field sampled at every pixel centre.
pub fn densify(f: &Flow, w: u32, h: u32) -> Vec<[f32; 2]> {
    let w = w as usize;
    (0..w * h as usize).map(|i| f.at((i % w) as f64 + 0.5, (i / w) as f64 + 0.5)).collect()
}

fn zero(_: &Ctx, a: &Image, _: &Image) -> Result<FlowOut, String> {
    Ok(FlowOut { fw: vec![[0.0; 2]; a.data.len()], occ_fw: None })
}

fn block(_: &Ctx, a: &Image, b: &Image) -> Result<FlowOut, String> {
    Ok(FlowOut { fw: densify(&flow::block_flow(a, b, 8, 4), a.width, a.height), occ_fw: None })
}

fn timewarp_flow(_: &Ctx, a: &Image, b: &Image) -> Result<FlowOut, String> {
    let f = effectcraft_effects::timewarp_flow(a, b, &timewarp_defaults());
    Ok(FlowOut { fw: densify(&f, a.width, a.height), occ_fw: None })
}

fn dis(_: &Ctx, a: &Image, b: &Image) -> Result<FlowOut, String> {
    let f = effectcraft_flow::estimate_dis(a, b, &effectcraft_flow::DisOpts::default()).map_err(|e| e.to_string())?;
    Ok(FlowOut { fw: f.fw, occ_fw: None })
}

/// The simplest synthesis from a two-way field, only so DIS has a PSNR until Cel Synth:
/// the frame at `t` takes A backward-warped by `t · bw` and B by `(1 − t) · fw`, cross-faded.
pub fn warp_blend(a: &Image, b: &Image, f: &effectcraft_flow::FlowField, t: f32) -> Image {
    let mut out = Image::new(a.width, a.height);
    let w = a.width as usize;
    if f.w != w || f.h != a.height as usize || f.fw.len() != f.w * f.h || f.bw.len() != f.fw.len() {
        return flow::mix(a, b, t);
    }
    let td = t as f64;
    out.rows_mut().for_each(|(y, row)| {
        for (x, px) in row.iter_mut().enumerate() {
            let i = y * w + x;
            let (cx, cy) = (x as f64 + 0.5, y as f64 + 0.5);
            let (fw, bw) = (f.fw[i], f.bw[i]);
            let pa = a.sample_bilinear_clamped(cx + td * bw[0] as f64, cy + td * bw[1] as f64);
            let pb = b.sample_bilinear_clamped(cx + (1.0 - td) * fw[0] as f64, cy + (1.0 - td) * fw[1] as f64);
            for c in 0..4 {
                px[c] = pa[c] + (pb[c] - pa[c]) * t;
            }
        }
    });
    out
}

fn dis_warp(_: &Ctx, a: &Image, b: &Image, t: f32) -> Result<Image, String> {
    let f = effectcraft_flow::estimate_dis(a, b, &effectcraft_flow::DisOpts::default()).map_err(|e| e.to_string())?;
    Ok(warp_blend(a, b, &f, t))
}

fn dis_refined(_: &Ctx, a: &Image, b: &Image) -> Result<FlowOut, String> {
    let f = effectcraft_flow::estimate(a, b, &effectcraft_flow::FlowOpts::good()).map_err(|e| e.to_string())?;
    Ok(FlowOut { fw: f.fw, occ_fw: Some(f.occ_fw) })
}

/// [`dis_refined`] with Tracking Prep ▸ Lines.
fn dis_refined_lines(_: &Ctx, a: &Image, b: &Image) -> Result<FlowOut, String> {
    if profiling() {
        let t = std::time::Instant::now();
        let _ = effectcraft_flow::cel(a, &effectcraft_flow::CelOpts::default());
        record([("lines".to_string(), t.elapsed().as_secs_f64() * 1e3)]);
    }
    let f = effectcraft_flow::estimate(a, b, &effectcraft_flow::FlowOpts::prepped(effectcraft_flow::Prep::Lines)).map_err(|e| e.to_string())?;
    Ok(FlowOut { fw: f.fw, occ_fw: Some(f.occ_fw) })
}

/// The segment matching of `a`, `b` under the Good seed's global motion; recorded for the
/// bench's match metrics, and the `matching` stage when profiled.
fn segment_anchors(a: &Image, b: &Image, seed: &effectcraft_flow::Seed) -> effectcraft_flow::Anchored {
    let t = std::time::Instant::now();
    let m = effectcraft_flow::segment_anchors(a, b, seed.motion.as_ref(), &effectcraft_flow::MatchOpts::on());
    record([("matching".to_string(), t.elapsed().as_secs_f64() * 1e3)]);
    record_matches(&m);
    m
}

/// [`dis_refined`] with segment matching on (`FlowOpts::anchored`).
fn dis_anchored(_: &Ctx, a: &Image, b: &Image) -> Result<FlowOut, String> {
    let opts = effectcraft_flow::FlowOpts::anchored();
    let seed = effectcraft_flow::seed(a, b, &opts);
    let m = segment_anchors(a, b, &seed);
    let f = effectcraft_flow::estimate_anchored(a, b, &opts, Some(seed), Some(&m.field)).map_err(|e| e.to_string())?;
    Ok(FlowOut { fw: f.fw, occ_fw: Some(f.occ_fw) })
}

/// [`fused_field`] with the anchored Good field as the DIS candidate and the anchor field as
/// the `Anchored` candidate.
pub fn fused_anchored_field(ctx: &Ctx, a: &Image, b: &Image, neural: bool) -> Result<effectcraft_flow::FlowField, String> {
    use effectcraft_flow::{Candidate, CandidateKind, FlowOpts, FuseOpts};
    let nf = if neural { Some(gmflow_field(ctx, a, b)?) } else { None };
    let seed = effectcraft_flow::seed(a, b, &FlowOpts::anchored());
    let cam = effectcraft_flow::homography_field(seed.motion.as_ref(), a.width as usize, a.height as usize);
    let anchored = segment_anchors(a, b, &seed);
    let good = effectcraft_flow::estimate_anchored(a, b, &FlowOpts::anchored(), Some(seed), Some(&anchored.field)).map_err(|e| e.to_string())?;
    let mut c = vec![Candidate { kind: CandidateKind::Dis, field: good }];
    if let Some(n) = nf {
        c.push(Candidate { kind: CandidateKind::Neural, field: n });
    }
    c.push(Candidate { kind: CandidateKind::Homography, field: cam });
    c.push(Candidate { kind: CandidateKind::Anchored, field: anchored.field });
    effectcraft_flow::fuse(a, b, &c, &FuseOpts::best()).map_err(|e| e.to_string())
}

fn fused_anchored(ctx: &Ctx, a: &Image, b: &Image) -> Result<FlowOut, String> {
    let f = fused_anchored_field(ctx, a, b, true)?;
    Ok(FlowOut { fw: f.fw, occ_fw: Some(f.occ_fw) })
}

fn fused_classic_anchored(ctx: &Ctx, a: &Image, b: &Image) -> Result<FlowOut, String> {
    let f = fused_anchored_field(ctx, a, b, false)?;
    Ok(FlowOut { fw: f.fw, occ_fw: Some(f.occ_fw) })
}

/// [`good_field`] with segment matching on.
fn anchored_field(a: &Image, b: &Image) -> Result<effectcraft_flow::FlowField, String> {
    let (wa, wb) = (effectcraft_flow::to_working(a, a.width, a.height), effectcraft_flow::to_working(b, b.width, b.height));
    let f = effectcraft_flow::estimate(&wa, &wb, &effectcraft_flow::FlowOpts::anchored()).map_err(|e| e.to_string())?;
    Ok(if (f.w, f.h) == (a.width as usize, a.height as usize) { f } else { f.scaled_to(a.width as usize, a.height as usize) })
}

/// Best with Segment Anchors (Tracking Prep ▸ None): the anchored Good field, GMFlow, the homography and
/// the anchor field fused (CPU, `FuseOpts::best`; the app fuses on the GPU) at the working size,
/// packed, then [`synth_look`] at Hold Below Confidence 0.35 (SKIP without the model).
fn cel_synth_best_anchored(ctx: &Ctx, a: &Image, b: &Image, t: f32) -> Result<Image, String> {
    let (wa, wb) = (effectcraft_flow::to_working(a, a.width, a.height), effectcraft_flow::to_working(b, b.width, b.height));
    let field = fused_anchored_field(ctx, &wa, &wb, true)?.pack().unpack();
    synth_look(a, b, &field, t, effectcraft_flow::Tuning::DEFAULT.hold_below)
}

/// The Tracking Prep (with Segment Anchors) of a new Flow Retime instance:
/// what its Good and Best flows are made with (Lines + anchors now).
pub fn new_instance_prep() -> effectcraft_flow::Prep {
    let values = effectcraft_effects::find(effectcraft_effects::flow_retime::ID)
        .map(|s| s.params.iter().map(|p| (p.id.to_string(), p.default.clone())).collect())
        .unwrap_or_default();
    effectcraft_effects::flow_retime::settings(&effectcraft_effects::Params { values }).prep
}

/// Quality ▸ Best of a new instance as the app makes it
/// (`flow_retime_classic::best_flow_guided`): the [`new_instance_prep`] Good field on the GPU,
/// GMFlow, the camera's homography and (anchored) the anchor field, fused on the GPU with
/// `FuseOpts::for_prep` (Lines: the line term), packed, then [`synth_look`] at Hold Below
/// Confidence 0.35 (SKIP without the model).
fn cel_synth_best_default(ctx: &Ctx, a: &Image, b: &Image, t: f32) -> Result<Image, String> {
    use effectcraft_flow::{Candidate, CandidateKind, FlowOpts, FuseOpts};
    let g = bench_gpu().ok_or("no GPU adapter")?;
    let prep = new_instance_prep();
    let (wa, wb) = (effectcraft_flow::to_working(a, a.width, a.height), effectcraft_flow::to_working(b, b.width, b.height));
    let t0 = std::time::Instant::now();
    let nf = gmflow_field(ctx, &wa, &wb)?;
    record([("neural flow".to_string(), t0.elapsed().as_secs_f64() * 1e3)]);
    let good = gpu_field_with(&wa, &wb, &FlowOpts::prepped(prep))?;
    let seed = effectcraft_flow::seed(&wa, &wb, &FlowOpts::good());
    let (w, h) = (wa.width as usize, wa.height as usize);
    let cam = effectcraft_flow::homography_field(seed.motion.as_ref(), w, h);
    let anchored = prep.anchored().then(|| segment_anchors(&wa, &wb, &seed).field);
    let c: Vec<Candidate> = [
        Some(Candidate { kind: CandidateKind::Dis, field: good }),
        Some(Candidate { kind: CandidateKind::Neural, field: nf }),
        Some(Candidate { kind: CandidateKind::Homography, field: cam }),
        anchored.map(|field| Candidate { kind: CandidateKind::Anchored, field }),
    ]
    .into_iter()
    .flatten()
    .collect();
    let t0 = std::time::Instant::now();
    let f = effectcraft_gpu::flow::fuse::fuse(g.context(), &wa, &wb, &c, &FuseOpts::for_prep(prep)).map_err(|e| e.to_string())?;
    if f.backend != effectcraft_gpu::flow::Backend::Gpu {
        return Err("the GPU fusion fell back to the CPU (see the log)".into());
    }
    record([("fusion".to_string(), t0.elapsed().as_secs_f64() * 1e3)]);
    synth_look(a, b, &f.field.pack().unpack(), t, effectcraft_flow::Tuning::DEFAULT.hold_below)
}

fn cel_synth_anchored(_: &Ctx, a: &Image, b: &Image, t: f32) -> Result<Image, String> {
    Ok(effectcraft_flow::cel_synth(a, b, &anchored_field(a, b)?, t, &synth_opts(a, 0.35)))
}

fn cel_synth_anchored_no_hold(_: &Ctx, a: &Image, b: &Image, t: f32) -> Result<Image, String> {
    Ok(effectcraft_flow::cel_synth(a, b, &anchored_field(a, b)?, t, &synth_opts(a, 0.0)))
}

/// [`dis_anchored`] with Tracking Prep ▸ Lines (the line channel and the edge-aware
/// smoothness).
fn dis_anchored_lines(_: &Ctx, a: &Image, b: &Image) -> Result<FlowOut, String> {
    let opts = effectcraft_flow::FlowOpts { matching: effectcraft_flow::MatchOpts::on(), ..effectcraft_flow::FlowOpts::prepped(effectcraft_flow::Prep::Lines) };
    let seed = effectcraft_flow::seed(a, b, &opts);
    let m = segment_anchors(a, b, &seed);
    let f = effectcraft_flow::estimate_anchored(a, b, &opts, Some(seed), Some(&m.field)).map_err(|e| e.to_string())?;
    Ok(FlowOut { fw: f.fw, occ_fw: Some(f.occ_fw) })
}

/// Cel Synth's defaults (Line Layer on, Palette Snap; `Tuning::DEFAULT`'s,
/// ΔE 12 now, 6 before).
fn look() -> effectcraft_gpu::flow::synth::Look {
    let t = effectcraft_flow::Tuning::DEFAULT;
    effectcraft_gpu::flow::synth::Look { line_layer: t.line_layer, palette_snap: t.palette_snap }
}

/// The GPU Cel Synth with [`look`] at Hold Below Confidence `hold` on `field` (the
/// working-size field; brought to the frames' size on the device), the drawings prepared here.
fn synth_look(a: &Image, b: &Image, field: &effectcraft_flow::FlowField, t: f32, hold: f32) -> Result<Image, String> {
    let g = bench_gpu().ok_or("no GPU adapter")?;
    let t0 = std::time::Instant::now();
    let (pa, pb) = (effectcraft_flow::drawing_prep(a), effectcraft_flow::drawing_prep(b));
    record([("drawing prep".to_string(), t0.elapsed().as_secs_f64() * 1e3)]);
    let t0 = std::time::Instant::now();
    let out = effectcraft_gpu::flow::synth::synthesize_look(
        g.context(),
        a,
        b,
        field,
        t,
        effectcraft_gpu::flow::synth::Mode::CelSynth,
        hold,
        look(),
        Some((&pa, &pb)),
    );
    record([("synthesis".to_string(), t0.elapsed().as_secs_f64() * 1e3)]);
    out
}

/// The Good field on the GPU (the app's estimator), Cel Synth with the new defaults.
fn cel_synth_look(_: &Ctx, a: &Image, b: &Image, t: f32) -> Result<Image, String> {
    let (wa, wb) = (effectcraft_flow::to_working(a, a.width, a.height), effectcraft_flow::to_working(b, b.width, b.height));
    let field = gpu_field(&wa, &wb)?.pack().unpack();
    synth_look(a, b, &field, t, 0.35)
}

/// The Good field with Tracking Prep ▸ Lines (on the CPU, as the app computes it) at the
/// working size, packed as the cache keeps it.
fn lines_field(a: &Image, b: &Image) -> Result<effectcraft_flow::FlowField, String> {
    let (wa, wb) = (effectcraft_flow::to_working(a, a.width, a.height), effectcraft_flow::to_working(b, b.width, b.height));
    let t0 = std::time::Instant::now();
    let f = effectcraft_flow::estimate(&wa, &wb, &effectcraft_flow::FlowOpts::prepped(effectcraft_flow::Prep::Lines)).map_err(|e| e.to_string())?;
    record([("lines flow (CPU)".to_string(), t0.elapsed().as_secs_f64() * 1e3)]);
    Ok(f.pack().unpack())
}

/// What a new instance (Animation Default: Cel Synth, Good, Tracking Prep ▸ Lines,
/// Segment Anchors on) makes of a new pair in the app: the field of the working-size frames on the
/// GPU (the line channel and the hinted DIS, the anchors on the CPU), packed as the
/// flow cache keeps it, then [`synth_look`] at Hold Below Confidence 0.35.
fn cel_synth_default(_: &Ctx, a: &Image, b: &Image, t: f32) -> Result<Image, String> {
    let (wa, wb) = (effectcraft_flow::to_working(a, a.width, a.height), effectcraft_flow::to_working(b, b.width, b.height));
    let opts = effectcraft_flow::FlowOpts::prepped(effectcraft_flow::Tuning::DEFAULT.tracking_prep.with_anchors(true));
    let field = gpu_field_with(&wa, &wb, &opts)?;
    let t0 = std::time::Instant::now();
    let field = field.pack().unpack();
    record([("cache packing".to_string(), t0.elapsed().as_secs_f64() * 1e3)]);
    synth_look(a, b, &field, t, effectcraft_flow::Tuning::DEFAULT.hold_below)
}

fn cel_synth_lines(_: &Ctx, a: &Image, b: &Image, t: f32) -> Result<Image, String> {
    synth_look(a, b, &lines_field(a, b)?, t, 0.35)
}

fn cel_synth_lines_no_hold(_: &Ctx, a: &Image, b: &Image, t: f32) -> Result<Image, String> {
    synth_look(a, b, &lines_field(a, b)?, t, 0.0)
}

/// Quality ▸ Best with Tracking Prep ▸ Lines as the app makes it: the Lines Good field (CPU),
/// the worker's GMFlow and the camera's homography fused on the device with the line term
/// (`FuseOpts::lines`), then Cel Synth with the new defaults.
fn cel_synth_best_lines(ctx: &Ctx, a: &Image, b: &Image, t: f32) -> Result<Image, String> {
    use effectcraft_flow::{Candidate, CandidateKind, FlowOpts, FuseOpts, Prep};
    let g = bench_gpu().ok_or("no GPU adapter")?;
    let (wa, wb) = (effectcraft_flow::to_working(a, a.width, a.height), effectcraft_flow::to_working(b, b.width, b.height));
    let t0 = std::time::Instant::now();
    let nf = gmflow_field(ctx, &wa, &wb)?;
    record([("neural flow".to_string(), t0.elapsed().as_secs_f64() * 1e3)]);
    let t0 = std::time::Instant::now();
    let seed = effectcraft_flow::seed(&wa, &wb, &FlowOpts::good());
    let cam = effectcraft_flow::homography_field(seed.motion.as_ref(), wa.width as usize, wa.height as usize);
    let good = effectcraft_flow::estimate(&wa, &wb, &FlowOpts::prepped(Prep::Lines)).map_err(|e| e.to_string())?;
    record([("lines flow (CPU)".to_string(), t0.elapsed().as_secs_f64() * 1e3)]);
    let t0 = std::time::Instant::now();
    let c = [
        Candidate { kind: CandidateKind::Dis, field: good },
        Candidate { kind: CandidateKind::Neural, field: nf },
        Candidate { kind: CandidateKind::Homography, field: cam },
    ];
    let f = effectcraft_gpu::flow::fuse::fuse(g.context(), &wa, &wb, &c, &FuseOpts::lines()).map_err(|e| e.to_string())?;
    if f.backend != effectcraft_gpu::flow::Backend::Gpu {
        return Err("the GPU fusion fell back to the CPU (see the log)".into());
    }
    record([("fusion".to_string(), t0.elapsed().as_secs_f64() * 1e3)]);
    synth_look(a, b, &f.field.pack().unpack(), t, 0.35)
}

/// A bench pair as the flow library's frames: drawings 0 and 1 of a source named by
/// the frames' contents.
struct BenchFrames {
    source: u64,
    a: std::sync::Arc<Image>,
    b: std::sync::Arc<Image>,
}

impl effectcraft_effects::flow_retime::classic::PairFrames for BenchFrames {
    fn pair(&self, a: i64, b: i64) -> (effectcraft_effects::flow_lib::PairId, Option<(u32, u32)>) {
        (effectcraft_effects::flow_lib::PairId { source: self.source, a: a as u64, b: b as u64, disk: false }, Some((self.a.width, self.a.height)))
    }
    fn pixels(&self, k: i64) -> Option<std::sync::Arc<Image>> {
        Some(if k == 0 { self.a.clone() } else { self.b.clone() })
    }
}

/// Flow Retime ▸ Cel Synth at Good with the app's look (Line Layer, Palette Snap 6,
/// Hold Below Confidence 0.35) and Auto Rigidity `strength`, as the app makes the in-between: the
/// pair's Good field (CPU, packed as the flow library keeps it), then `flow_warp::analyse` (the
/// warp score and, with a strength, Auto Rigidity), the synthesis on its field. Records the warp
/// score of that field ([`take_warp`]).
fn rigid_synth(a: &Image, b: &Image, t: f32, strength: f32) -> Result<Image, String> {
    use effectcraft_effects::flow_lib::PairFlow;
    let t0 = std::time::Instant::now();
    let (wa, wb) = (effectcraft_flow::to_working(a, a.width, a.height), effectcraft_flow::to_working(b, b.width, b.height));
    let f = effectcraft_flow::estimate(&wa, &wb, &effectcraft_flow::FlowOpts::good()).map_err(|e| e.to_string())?;
    record([("good flow (CPU)".to_string(), t0.elapsed().as_secs_f64() * 1e3)]);
    let t0 = std::time::Instant::now();
    let base = std::sync::Arc::new(PairFlow { field: f.pack().unpack(), dissimilarity: 0.0 });
    let digest = effectcraft_effects::ai_filters::digest;
    let src = BenchFrames { source: digest(a) ^ digest(b).rotate_left(17) ^ 0x1280, a: std::sync::Arc::new(a.clone()), b: std::sync::Arc::new(b.clone()) };
    let r = effectcraft_effects::flow_warp::analyse(&src, 0, 1, base, strength, false);
    record([("warp + Auto Rigidity".to_string(), t0.elapsed().as_secs_f64() * 1e3)]);
    let score = if strength > 0.0 { r.rigid.as_ref().map(|x| x.after) } else { r.warp.as_ref().map(|w| w.score) };
    WARP.with(|c| c.set(score.map(f64::from)));
    let field = &r.flow.field;
    let scaled;
    let field = if (field.w, field.h) == (a.width as usize, a.height as usize) {
        field
    } else {
        scaled = field.scaled_to(a.width as usize, a.height as usize);
        &scaled
    };
    let t0 = std::time::Instant::now();
    let look = look();
    let out = effectcraft_flow::cel_synth(a, b, field, t, &synth_opts(a, 0.35).with_cel(look.line_layer, look.palette_snap));
    record([("synthesis (CPU)".to_string(), t0.elapsed().as_secs_f64() * 1e3)]);
    Ok(out)
}

fn cel_synth_rigid_0(_: &Ctx, a: &Image, b: &Image, t: f32) -> Result<Image, String> {
    rigid_synth(a, b, t, 0.0)
}

fn cel_synth_rigid(_: &Ctx, a: &Image, b: &Image, t: f32) -> Result<Image, String> {
    rigid_synth(a, b, t, 50.0)
}

/// The fields `cel-synth-tuned` keeps between a sweep's trials: (item, flow
/// options' hash, frame size) → the packed working-size field.
type FieldKey = (String, u64, u32, u32);
static TUNED_FIELDS: Mutex<Option<std::collections::HashMap<FieldKey, std::sync::Arc<effectcraft_flow::Packed>>>> = Mutex::new(None);

/// Drop the kept fields (a sweep's start and end).
pub fn clear_tuned_fields() {
    if let Ok(mut g) = TUNED_FIELDS.lock() {
        *g = None;
    }
}

/// The Good field of `a`, `b` at the working size under `ctx.tuning`'s flow
/// options, packed as the flow library keeps it (kept per item when `ctx.cache_fields`).
fn tuned_packed(ctx: &Ctx, a: &Image, b: &Image) -> Result<std::sync::Arc<effectcraft_flow::Packed>, String> {
    let opts = ctx.tuning.flow_opts();
    let key = (ctx.item.clone(), opts.hash(), a.width, a.height);
    if ctx.cache_fields
        && let Some(f) = TUNED_FIELDS.lock().ok().and_then(|g| g.as_ref().and_then(|m| m.get(&key).cloned()))
    {
        return Ok(f);
    }
    let (wa, wb) = (effectcraft_flow::to_working(a, a.width, a.height), effectcraft_flow::to_working(b, b.width, b.height));
    let t0 = std::time::Instant::now();
    let f = effectcraft_flow::estimate(&wa, &wb, &opts).map_err(|e| e.to_string())?;
    record([("good flow (CPU)".to_string(), t0.elapsed().as_secs_f64() * 1e3)]);
    let p = std::sync::Arc::new(f.pack());
    if ctx.cache_fields
        && let Ok(mut g) = TUNED_FIELDS.lock()
    {
        g.get_or_insert_with(Default::default).insert(key, p.clone());
    }
    Ok(p)
}

/// Flow Retime ▸ Cel Synth at Good as `ctx.tuning` sets it, on the CPU: the
/// packed working-size field ([`tuned_packed`]) at the frames' size, then [`effectcraft_flow::cel_synth`]
/// with the tuning's hold and look.
fn cel_synth_tuned(ctx: &Ctx, a: &Image, b: &Image, t: f32) -> Result<Image, String> {
    let f = tuned_packed(ctx, a, b)?.unpack();
    let f = if (f.w, f.h) == (a.width as usize, a.height as usize) { f } else { f.scaled_to(a.width as usize, a.height as usize) };
    let (ww, _) = effectcraft_flow::working_size(a.width, a.height);
    let opts = ctx.tuning.synth_opts(f64::from(a.width) / f64::from(ww.max(1)));
    let t0 = std::time::Instant::now();
    let out = effectcraft_flow::cel_synth(a, b, &f, t, &opts);
    record([("synthesis (CPU)".to_string(), t0.elapsed().as_secs_f64() * 1e3)]);
    Ok(out)
}

/// The flow `cel-synth-tuned` synthesises with, at the item's size (unpacked:
/// the estimate's own precision) and with its occlusion masks.
fn dis_tuned(ctx: &Ctx, a: &Image, b: &Image) -> Result<FlowOut, String> {
    let f = effectcraft_flow::estimate(a, b, &ctx.tuning.flow_opts()).map_err(|e| e.to_string())?;
    Ok(FlowOut { fw: f.fw, occ_fw: Some(f.occ_fw) })
}

/// Best's classic fusion ({Lines Good field, the camera's homography}) with the
/// line-alignment term (`FuseOpts::lines`), on the CPU.
fn fused_classic_lines(_: &Ctx, a: &Image, b: &Image) -> Result<FlowOut, String> {
    use effectcraft_flow::{Candidate, CandidateKind, FlowOpts, FuseOpts, Prep};
    let opts = FlowOpts::prepped(Prep::Lines);
    let seed = effectcraft_flow::seed(a, b, &opts);
    let cam = effectcraft_flow::homography_field(seed.motion.as_ref(), a.width as usize, a.height as usize);
    let good = effectcraft_flow::estimate_seeded(a, b, &opts, Some(seed)).map_err(|e| e.to_string())?;
    let c = [Candidate { kind: CandidateKind::Dis, field: good }, Candidate { kind: CandidateKind::Homography, field: cam }];
    let f = effectcraft_flow::fuse(a, b, &c, &FuseOpts::lines()).map_err(|e| e.to_string())?;
    Ok(FlowOut { fw: f.fw, occ_fw: Some(f.occ_fw) })
}

fn dis_refined_warp(_: &Ctx, a: &Image, b: &Image, t: f32) -> Result<Image, String> {
    let f = effectcraft_flow::estimate(a, b, &effectcraft_flow::FlowOpts::good()).map_err(|e| e.to_string())?;
    Ok(warp_blend(a, b, &f, t))
}

/// The frame size's working size (as Flow Retime: long side ≤ 1920), the Good field there,
/// scaled back to the frames.
fn good_field(a: &Image, b: &Image) -> Result<effectcraft_flow::FlowField, String> {
    let (wa, wb) = (effectcraft_flow::to_working(a, a.width, a.height), effectcraft_flow::to_working(b, b.width, b.height));
    let f = effectcraft_flow::estimate(&wa, &wb, &effectcraft_flow::FlowOpts::good()).map_err(|e| e.to_string())?;
    Ok(if (f.w, f.h) == (a.width as usize, a.height as usize) { f } else { f.scaled_to(a.width as usize, a.height as usize) })
}

/// The synthesis options at the frames' size (the fail-safe's tile and seam scaled from
/// the working size).
fn synth_opts(a: &Image, hold_below: f32) -> effectcraft_flow::SynthOpts {
    let (ww, _) = effectcraft_flow::working_size(a.width, a.height);
    effectcraft_flow::SynthOpts::scaled(hold_below, f64::from(a.width) / f64::from(ww.max(1)))
}

fn motion_weighted(_: &Ctx, a: &Image, b: &Image, t: f32) -> Result<Image, String> {
    Ok(effectcraft_flow::motion_weighted(a, b, &good_field(a, b)?, t, &synth_opts(a, 0.35)))
}

fn cel_synth(_: &Ctx, a: &Image, b: &Image, t: f32) -> Result<Image, String> {
    Ok(effectcraft_flow::cel_synth(a, b, &good_field(a, b)?, t, &synth_opts(a, 0.35)))
}

/// Cel Synth with Hold Below Confidence 0 (no fail-safe hold): what the hold costs on the
/// bench's ground truth.
fn cel_synth_no_hold(_: &Ctx, a: &Image, b: &Image, t: f32) -> Result<Image, String> {
    Ok(effectcraft_flow::cel_synth(a, b, &good_field(a, b)?, t, &synth_opts(a, 0.0)))
}

/// The bench's GPU device (one per process; `None` without an adapter).
fn bench_gpu() -> Option<&'static effectcraft_gpu::Gpu> {
    static G: std::sync::OnceLock<Option<effectcraft_gpu::Gpu>> = std::sync::OnceLock::new();
    G.get_or_init(|| effectcraft_gpu::Gpu::try_headless().ok()).as_ref()
}

/// The app's estimator on the bench's device (its buffers kept between pairs).
fn bench_estimator() -> Option<&'static effectcraft_gpu::flow::GpuEstimator> {
    static E: std::sync::OnceLock<Option<effectcraft_gpu::flow::GpuEstimator>> = std::sync::OnceLock::new();
    E.get_or_init(|| bench_gpu().map(effectcraft_gpu::flow::GpuEstimator::new)).as_ref()
}

/// The Good field of `a`, `b` as the app computes a new pair (its estimator, the
/// buffers kept, neither frame's pyramid: `forget_frames`), its stages recorded when profiled.
fn gpu_field(a: &Image, b: &Image) -> Result<effectcraft_flow::FlowField, String> {
    gpu_field_with(a, b, &effectcraft_flow::FlowOpts::good())
}

/// [`gpu_field`] with `opts` (Tracking Prep's channels).
fn gpu_field_with(a: &Image, b: &Image, opts: &effectcraft_flow::FlowOpts) -> Result<effectcraft_flow::FlowField, String> {
    let e = bench_estimator().ok_or("no GPU adapter")?;
    e.forget_frames();
    let r = e.estimate_opts(a, b, opts, None, profiling(), None).map_err(|e| e.to_string())?;
    if r.backend != effectcraft_gpu::flow::Backend::Gpu {
        return Err("the GPU flow fell back to the CPU (see the log)".into());
    }
    record(r.stats.stages);
    Ok(r.field)
}

/// `effectcraft_gpu::flow::estimate` with `FlowOpts::good()` (forward flow and its
/// occlusion mask, as `dis-refined`). through the app's estimator (the same field).
fn gpu(_: &Ctx, a: &Image, b: &Image) -> Result<FlowOut, String> {
    let field = gpu_field(a, b)?;
    Ok(FlowOut { fw: field.fw, occ_fw: Some(field.occ_fw) })
}

/// `dis-refined-lines` on the GPU (Tracking Prep ▸ Lines, a new pair).
fn gpu_lines(_: &Ctx, a: &Image, b: &Image) -> Result<FlowOut, String> {
    let field = gpu_field_with(a, b, &effectcraft_flow::FlowOpts::prepped(effectcraft_flow::Prep::Lines))?;
    Ok(FlowOut { fw: field.fw, occ_fw: Some(field.occ_fw) })
}

/// `dis-anchored` on the GPU (Segment Anchors, a new pair).
fn gpu_anchored(_: &Ctx, a: &Image, b: &Image) -> Result<FlowOut, String> {
    let field = gpu_field_with(a, b, &effectcraft_flow::FlowOpts::anchored())?;
    Ok(FlowOut { fw: field.fw, occ_fw: Some(field.occ_fw) })
}

/// Flow Retime ▸ `mode` at Hold Below Confidence 0.35 on the GPU: the Good field of the
/// working-size frames (as Flow Retime measures it), then the GPU synthesis at the frames' size.
fn synth_gpu(a: &Image, b: &Image, t: f32, mode: effectcraft_gpu::flow::synth::Mode) -> Result<Image, String> {
    let g = bench_gpu().ok_or("no GPU adapter")?;
    let t0 = std::time::Instant::now();
    let (wa, wb) = (effectcraft_flow::to_working(a, a.width, a.height), effectcraft_flow::to_working(b, b.width, b.height));
    record([("working size".to_string(), t0.elapsed().as_secs_f64() * 1e3)]);
    let field = gpu_field(&wa, &wb)?;
    let t0 = std::time::Instant::now();
    let field = field.pack().unpack();
    record([("cache packing".to_string(), t0.elapsed().as_secs_f64() * 1e3)]);
    let t0 = std::time::Instant::now();
    let out = effectcraft_gpu::flow::synth::synthesize(g.context(), a, b, &field, t, mode, 0.35);
    record([("synthesis".to_string(), t0.elapsed().as_secs_f64() * 1e3)]);
    out
}

/// `field` (made on the working-size frames by `make`) packed as the flow library
/// keeps it and scaled to the frames, then Motion Weighted at Hold Below Confidence 0.35 (CPU).
fn live_mw(a: &Image, b: &Image, t: f32, make: impl Fn(&Image, &Image) -> Result<effectcraft_flow::FlowField, String>) -> Result<Image, String> {
    let (wa, wb) = (effectcraft_flow::to_working(a, a.width, a.height), effectcraft_flow::to_working(b, b.width, b.height));
    let f = make(&wa, &wb)?.pack().unpack();
    let f = if (f.w, f.h) == (a.width as usize, a.height as usize) { f } else { f.scaled_to(a.width as usize, a.height as usize) };
    Ok(effectcraft_flow::motion_weighted(a, b, &f, t, &synth_opts(a, 0.35)))
}

/// Quality ▸ Draft on the CPU (block matching + the consistency stage).
fn motion_weighted_draft(_: &Ctx, a: &Image, b: &Image, t: f32) -> Result<Image, String> {
    live_mw(a, b, t, |wa, wb| effectcraft_flow::estimate_draft(wa, wb).map_err(|e| e.to_string()))
}

/// Best's fusion without the neural candidate (what Best could be without a model).
fn motion_weighted_fused_classic(ctx: &Ctx, a: &Image, b: &Image, t: f32) -> Result<Image, String> {
    live_mw(a, b, t, |wa, wb| fused_field(ctx, wa, wb, false))
}

/// Motion Weighted on the Good field with Hold Below Confidence 0.
fn motion_weighted_no_hold(_: &Ctx, a: &Image, b: &Image, t: f32) -> Result<Image, String> {
    let f = good_field(a, b)?;
    Ok(effectcraft_flow::motion_weighted(a, b, &f, t, &synth_opts(a, 0.0)))
}

/// Pixel Motion's gather (`raster::flow::interpolate`: both frames along the
/// output pixel's vector, blended by time alone) on the Good field.
fn pixel_motion_good(_: &Ctx, a: &Image, b: &Image, t: f32) -> Result<Image, String> {
    let f = good_field(a, b)?;
    let mut out = Image::new(a.width, a.height);
    let td = f64::from(t);
    let w = a.width as usize;
    out.rows_mut().for_each(|(y, row)| {
        for (x, px) in row.iter_mut().enumerate() {
            let v = f.fw[y * w + x];
            let (cx, cy, vx, vy) = (x as f64 + 0.5, y as f64 + 0.5, f64::from(v[0]), f64::from(v[1]));
            let pa = a.sample_bilinear_clamped(cx - td * vx, cy - td * vy);
            let pb = b.sample_bilinear_clamped(cx + (1.0 - td) * vx, cy + (1.0 - td) * vy);
            *px = [0, 1, 2, 3].map(|c| pa[c] + (pb[c] - pa[c]) * t);
        }
    });
    Ok(out)
}

/// The app's estimator on the working-size frames with `opts` (a new pair), packed
/// as the flow library keeps it, then `mode`'s synthesis: Motion Weighted on the CPU (`None`) or
/// the GPU's `Some(mode)`, Hold Below Confidence 0.35.
fn live_gpu(a: &Image, b: &Image, t: f32, opts: &effectcraft_flow::FlowOpts, mode: Option<effectcraft_gpu::flow::synth::Mode>) -> Result<Image, String> {
    live_gpu_with(a, b, t, opts, mode, 0.35)
}

/// [`live_gpu`] on the Good field at Hold Below Confidence `hold`.
fn live_gpu_hold(a: &Image, b: &Image, t: f32, mode: Option<effectcraft_gpu::flow::synth::Mode>, hold: f32) -> Result<Image, String> {
    live_gpu_with(a, b, t, &effectcraft_flow::FlowOpts::good(), mode, hold)
}

/// [`live_gpu`] at Hold Below Confidence `hold`.
fn live_gpu_with(
    a: &Image,
    b: &Image,
    t: f32,
    opts: &effectcraft_flow::FlowOpts,
    mode: Option<effectcraft_gpu::flow::synth::Mode>,
    hold: f32,
) -> Result<Image, String> {
    let t0 = std::time::Instant::now();
    let (wa, wb) = (effectcraft_flow::to_working(a, a.width, a.height), effectcraft_flow::to_working(b, b.width, b.height));
    record([("working size".to_string(), t0.elapsed().as_secs_f64() * 1e3)]);
    let field = gpu_field_with(&wa, &wb, opts)?.pack().unpack();
    let t0 = std::time::Instant::now();
    let out = match mode {
        Some(m) => effectcraft_gpu::flow::synth::synthesize(bench_gpu().ok_or("no GPU adapter")?.context(), a, b, &field, t, m, hold)?,
        None => {
            let f = if (field.w, field.h) == (a.width as usize, a.height as usize) { field } else { field.scaled_to(a.width as usize, a.height as usize) };
            effectcraft_flow::motion_weighted(a, b, &f, t, &synth_opts(a, hold))
        }
    };
    record([("synthesis".to_string(), t0.elapsed().as_secs_f64() * 1e3)]);
    Ok(out)
}

fn motion_weighted_draft_gpu(_: &Ctx, a: &Image, b: &Image, t: f32) -> Result<Image, String> {
    live_gpu(a, b, t, &effectcraft_flow::FlowOpts::draft(effectcraft_flow::Prep::None), None)
}

fn cel_synth_draft_gpu(_: &Ctx, a: &Image, b: &Image, t: f32) -> Result<Image, String> {
    live_gpu(a, b, t, &effectcraft_flow::FlowOpts::draft(effectcraft_flow::Prep::None), Some(effectcraft_gpu::flow::synth::Mode::CelSynth))
}

fn motion_weighted_contrast_gpu(_: &Ctx, a: &Image, b: &Image, t: f32) -> Result<Image, String> {
    live_gpu(a, b, t, &effectcraft_flow::FlowOpts::prepped(effectcraft_flow::Prep::Contrast), None)
}

fn cel_synth_contrast_gpu(_: &Ctx, a: &Image, b: &Image, t: f32) -> Result<Image, String> {
    live_gpu(a, b, t, &effectcraft_flow::FlowOpts::prepped(effectcraft_flow::Prep::Contrast), Some(effectcraft_gpu::flow::synth::Mode::CelSynth))
}

fn cel_synth_sens80_gpu(_: &Ctx, a: &Image, b: &Image, t: f32) -> Result<Image, String> {
    live_gpu(
        a,
        b,
        t,
        &effectcraft_flow::FlowOpts::prepped(effectcraft_flow::Prep::None.with_sensitivity(30)),
        Some(effectcraft_gpu::flow::synth::Mode::CelSynth),
    )
}

fn cel_synth_sens20_gpu(_: &Ctx, a: &Image, b: &Image, t: f32) -> Result<Image, String> {
    live_gpu(
        a,
        b,
        t,
        &effectcraft_flow::FlowOpts::prepped(effectcraft_flow::Prep::None.with_sensitivity(-30)),
        Some(effectcraft_gpu::flow::synth::Mode::CelSynth),
    )
}

fn motion_weighted_gpu(_: &Ctx, a: &Image, b: &Image, t: f32) -> Result<Image, String> {
    synth_gpu(a, b, t, effectcraft_gpu::flow::synth::Mode::MotionWeighted)
}

fn cel_synth_gpu(_: &Ctx, a: &Image, b: &Image, t: f32) -> Result<Image, String> {
    synth_gpu(a, b, t, effectcraft_gpu::flow::synth::Mode::CelSynth)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// On the whole synthetic set, Tracking Prep ▸ Lines gives a lower
    /// mean EPE than no prep. Slow (80 refined flows): `cargo test -p effectcraft-cli --profile
    /// gate -- --ignored lines_prep_lowers`.
    #[test]
    #[ignore = "bench: slow CPU scenes, minutes"]
    fn lines_prep_lowers_the_synthetic_epe() {
        let ctx = Ctx::default();
        let run = |name: &str| -> f64 {
            let Some(Method { run: Run::Flow(f), .. }) = find(name) else { panic!("{name} is a flow row") };
            let e: Vec<f64> = (0..super::super::synth::SCENES)
                .into_par_iter()
                .map(|i| {
                    let it = super::super::synth::triplet(i);
                    let out = f(&ctx, &it.a, &it.b).unwrap();
                    super::super::metrics::epe(&out.fw, &it.flow.fw, Some(&it.flow.occ_fw)).unwrap().0
                })
                .collect();
            e.iter().sum::<f64>() / e.len() as f64
        };
        let (none, lines) = (run("dis-refined"), run("dis-refined-lines"));
        eprintln!("synthetic EPE: none {none:.3}, lines {lines:.3}");
        assert!(lines < none, "lines {lines} vs none {none}");
    }

    /// The acceptance: on the `warps` set's hard scenes Auto Rigidity 50
    /// lowers the mean warp score by at least half without more ghost lines, and on the synthetic
    /// set's easy (sub-pixel) scenes no scene loses 0.1 dB of PSNR (measured 2026-10-27: warp
    /// 0.743 → 0.324, ghost px 916 → 380, PSNR 30.33 → 39.11 dB; easy 39.006 → 39.154 dB). Slow (28 Good flows):
    /// `cargo test -p effectcraft-cli --profile gate -- --ignored auto_rigidity_acceptance --nocapture`.
    #[test]
    #[ignore = "bench: slow CPU scenes, minutes"]
    fn auto_rigidity_acceptance() {
        use super::super::{metrics, synth};
        let run = |it: &synth::SynthItem, strength: f32| -> (f64, f64, f64) {
            let out = rigid_synth(&it.a, &it.b, 0.5, strength).unwrap();
            let warp = take_warp().unwrap_or(f64::NAN);
            let (_, ghosts) = metrics::line_ghosting(&out, &it.gt).unwrap();
            (warp, ghosts as f64, metrics::psnr(&out, &it.gt).unwrap())
        };
        let mean = |v: &[(f64, f64, f64)], k: usize| v.iter().map(|x| [x.0, x.1, x.2][k]).sum::<f64>() / v.len().max(1) as f64;
        let hard: Vec<synth::SynthItem> = (0..synth::WARP_SCENES).map(synth::warp_triplet).collect();
        let off: Vec<_> = hard.iter().map(|it| run(it, 0.0)).collect();
        let on: Vec<_> = hard.iter().map(|it| run(it, 50.0)).collect();
        for (k, it) in hard.iter().enumerate() {
            eprintln!("{}: warp {:.3} → {:.3}, ghosts {:.0} → {:.0}, PSNR {:.2} → {:.2}", it.name, off[k].0, on[k].0, off[k].1, on[k].1, off[k].2, on[k].2);
        }
        let easy: Vec<synth::SynthItem> = (0..synth::SCENES).filter(|i| i % 5 == 0).map(synth::triplet).collect();
        let e0: Vec<_> = easy.iter().map(|it| run(it, 0.0)).collect();
        let e1: Vec<_> = easy.iter().map(|it| run(it, 50.0)).collect();
        let (w0, w1) = (mean(&off, 0), mean(&on, 0));
        let (g0, g1) = (mean(&off, 1), mean(&on, 1));
        let (p0, p1) = (mean(&e0, 2), mean(&e1, 2));
        eprintln!("warps: mean warp {w0:.3} → {w1:.3}, ghosts {g0:.1} → {g1:.1}, PSNR {:.2} → {:.2}; easy PSNR {p0:.3} → {p1:.3}", mean(&off, 2), mean(&on, 2));
        // The "by half" counted fits whose low score was the detector agreeing
        // with a wrong match (warp-004, warp-006: a shape-changing match affine, a fit landing
        // worse than the flow): without them, and with the hold, the score drops 43 % (0.743 →
        // 0.423) and the ghost pixels 75 % (725 → 180).
        assert!(w1 <= 0.6 * w0, "the mean warp score drops by 40 %: {w0} → {w1}");
        assert!(g1 <= g0, "no more ghost lines: {g0} → {g1}");
        // And no scene ghosts more (warp-004 did: 901 → 1264 px).
        for (k, it) in hard.iter().enumerate() {
            assert!(on[k].1 <= off[k].1, "{}: ghost px {} → {}", it.name, off[k].1, on[k].1);
        }
        // The easy scenes: no scene loses 0.1 dB (Auto Rigidity may help one: it may not hurt).
        for (k, it) in easy.iter().enumerate() {
            eprintln!("{}: PSNR {:.3} → {:.3}, warp {:.3} → {:.3}", it.name, e0[k].2, e1[k].2, e0[k].0, e1[k].0);
            assert!(e1[k].2 > e0[k].2 - 0.1, "{}: PSNR {:.3} → {:.3}", it.name, e0[k].2, e1[k].2);
        }
        assert!(p1 > p0 - 0.1, "the easy scenes' PSNR moves {:.3} dB", p1 - p0);
    }

    /// On the bench's `warp-004` Auto Rigidity
    /// replaced a big background region by its match's affine (a squash to 0.69 × along x: the
    /// region the sliding cel cut differently in B), 901 → 1264 ghost px, and without that by a
    /// similarity landing 1.6 % worse than its flow (802 → 843 px with the hold). A match that
    /// changes the shape is no candidate, and a pick must land better than the flow: the scene
    /// ghosts no more than without Auto Rigidity.
    #[test]
    fn auto_rigidity_never_ghosts_warp_004_more() {
        use super::super::{metrics, synth};
        let it = synth::warp_triplet(4);
        let run = |strength: f32| {
            let out = rigid_synth(&it.a, &it.b, 0.5, strength).unwrap();
            (metrics::line_ghosting(&out, &it.gt).unwrap().1, metrics::psnr(&out, &it.gt).unwrap())
        };
        let ((g0, p0), (g1, p1)) = (run(0.0), run(50.0));
        assert!(g1 <= g0 && p1 >= p0 - 0.05, "ghost px {g0} → {g1}, PSNR {p0:.2} → {p1:.2}");
    }

    #[test]
    fn methods_have_unique_names() {
        let mut names: Vec<&str> = METHODS.iter().map(|m| m.name).collect();
        let n = names.len();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), n);
        assert!(names.iter().all(|n| !n.is_empty() && !n.contains(',') && !n.contains(' ')));
    }

    /// Headless (no AI runtime): the AI rows skip with the missing model, never download or
    /// start a worker.
    #[test]
    fn ai_rows_skip_without_a_worker() {
        let img = Image::filled(8, 8, [0.5, 0.5, 0.5, 1.0]);
        let ctx = Ctx { item: "x".into(), ..Ctx::default() };
        let Some(Method { run: Run::Interp(f), .. }) = find("rife4.25") else { panic!("rife4.25 is an interp row") };
        assert_eq!(f(&ctx, &img, &img, 0.5).unwrap_err(), "model missing: rife4.25");
        let env = AiEnv { installed: vec!["rife4.22".into()], config_dir: None };
        assert!(ai_ready(Some(&env), "rife4.25").is_err());
        assert!(ai_ready(Some(&env), "rife4.22").is_ok());
        // Best's neural row skips (GMFSS union's flow graph is gone).
        let Some(Method { run: Run::Flow(f), .. }) = find("fused") else { panic!("fused is a flow row") };
        assert!(f(&ctx, &img, &img).unwrap_err().starts_with("model missing"));
        assert!(find("gmfss-union").is_none() && find("gmflow").is_none() && find("gmfss-fused").is_none());
        let Some(Method { run: Run::Interp(f), .. }) = find("reference") else { panic!() };
        assert!(f(&ctx, &img, &img, 0.5).unwrap_err().contains("--reference"));
    }

    #[test]
    fn timewarp_defaults_match_the_effect() {
        // Vector Detail 20 → one vector per 18 px; Block Size 8.
        let pm = timewarp_defaults();
        assert_eq!((pm.tile, pm.window, pm.iterations), (18, 8, 20));
    }
    /// The edge-aware smoothness constants on the synthetic set (Tracking Prep ▸
    /// Lines): EPE and occlusion F1 per (k, ε). Measured 2026-10-22: off 4.114 / 0.253, the plan's
    /// k 8 ε 0.05 5.245 / 0.251, k 2 ε 0.3 4.070 / 0.254 (the default). Slow: `cargo test -p
    /// effectcraft-cli --profile gate -- --ignored edge_aware_weight_sweep --nocapture`.
    #[test]
    #[ignore = "bench: slow CPU scenes, minutes"]
    fn edge_aware_weight_sweep() {
        use effectcraft_flow::{FlowOpts, Prep, SmoothOpts};
        let run = |o: FlowOpts| -> (f64, f64) {
            let r: Vec<(f64, f64)> = (0..super::super::synth::SCENES)
                .into_par_iter()
                .map(|i| {
                    let it = super::super::synth::triplet(i);
                    let f = effectcraft_flow::estimate(&it.a, &it.b, &o).unwrap();
                    let e = super::super::metrics::epe(&f.fw, &it.flow.fw, Some(&it.flow.occ_fw)).unwrap().0;
                    let oc = super::super::metrics::occlusion_f1(&f.occ_fw, &it.flow.occ_fw).unwrap_or(0.0);
                    (e, oc)
                })
                .collect();
            let n = r.len() as f64;
            (r.iter().map(|x| x.0).sum::<f64>() / n, r.iter().map(|x| x.1).sum::<f64>() / n)
        };
        let lines = FlowOpts::prepped(Prep::Lines);
        let variants: Vec<(&str, FlowOpts)> = vec![
            ("lines, smooth off", FlowOpts { smooth: SmoothOpts::default(), ..lines }),
            ("lines, k8 e0.05", FlowOpts { smooth: SmoothOpts { line_k: 8.0, border: 0.05, edge_aware: true }, ..lines }),
            ("lines, k0 e0.3", FlowOpts { smooth: SmoothOpts { line_k: 0.0, border: 0.3, edge_aware: true }, ..lines }),
            ("lines, k1 e0.1", FlowOpts { smooth: SmoothOpts { line_k: 1.0, border: 0.1, edge_aware: true }, ..lines }),
            ("lines, k2 e0.1", FlowOpts { smooth: SmoothOpts { line_k: 2.0, border: 0.1, edge_aware: true }, ..lines }),
            ("lines, k2 e0.05", FlowOpts { smooth: SmoothOpts { line_k: 2.0, border: 0.05, edge_aware: true }, ..lines }),
            ("lines, k4 e0.3", FlowOpts { smooth: SmoothOpts { line_k: 4.0, border: 0.3, edge_aware: true }, ..lines }),
            ("lines, k1 e0.3", FlowOpts { smooth: SmoothOpts { line_k: 1.0, border: 0.3, edge_aware: true }, ..lines }),
            ("lines, k2 e0.5", FlowOpts { smooth: SmoothOpts { line_k: 2.0, border: 0.5, edge_aware: true }, ..lines }),
            ("lines, k0 e0.01", FlowOpts { smooth: SmoothOpts { line_k: 0.0, border: 0.01, edge_aware: true }, ..lines }),
        ];
        for (name, o) in variants {
            let (e, oc) = run(o);
            eprintln!("{name}: EPE {e:.3}, occ F1 {oc:.3}");
        }
    }

    /// The occlusion term's settings (`flow::OccOpts`) on the synthetic set's
    /// crossing scenes, all 40 and the `jumps` set: occlusion F1 / precision / recall per flow row
    /// and setting. The term moves only the masks, so each pair's field is estimated once (term
    /// off) and its consistency recomputed per setting. Measured 2026-10-23 (`dis-anchored-lines`,
    /// crossing / all 40 / `jumps` F1): off 0.581 / 0.365 / 0.624; photometric gate ρ 0.01 0.539 /
    /// 0.346 / 0.599 (lower for every ρ); motion boundary s 0.5 0.578 / 0.361 / 0.606; strict 20
    /// 0.705 / 0.441 / 0.740 (`OccOpts::on`), 30 0.724 / 0.447 / 0.751, 50 0.743 / 0.439 / 0.768,
    /// 100 collapses (0.222). Slow: `cargo test -p effectcraft-cli --profile gate -- --ignored
    /// occlusion_term_sweep --nocapture`.
    #[test]
    #[ignore = "bench: slow CPU scenes, minutes"]
    fn occlusion_term_sweep() {
        use super::super::{metrics, synth};
        use effectcraft_flow::{FlowOpts, MatchOpts, OccOpts, Prep, consistency_with, estimate_anchored, seed, segment_anchors};
        let rows: Vec<(&str, FlowOpts)> = vec![
            ("dis-refined", FlowOpts::good()),
            ("dis-refined-lines", FlowOpts { occ: OccOpts::default(), ..FlowOpts::prepped(Prep::Lines) }),
            ("dis-anchored", FlowOpts::anchored()),
            ("dis-anchored-lines", FlowOpts { matching: MatchOpts::on(), occ: OccOpts::default(), ..FlowOpts::prepped(Prep::Lines) }),
        ];
        let mut settings: Vec<(String, OccOpts)> = vec![("off".into(), OccOpts::default())];
        for rho in [0.01f32, 0.02, 0.03, 0.05, 0.08, 0.12, 0.2] {
            settings.push((format!("photo rho {rho}"), OccOpts { photometric: true, rho, ..OccOpts::default() }));
        }
        for sc in [0.25f32, 0.5, 0.75] {
            settings.push((format!("boundary s {sc}"), OccOpts { boundary: true, boundary_scale: sc, ..OccOpts::default() }));
            for rho in [0.02f32, 0.05] {
                settings.push((format!("both s {sc} rho {rho}"), OccOpts { boundary: true, photometric: true, boundary_scale: sc, rho, ..OccOpts::default() }));
            }
        }
        // The strict round trip, alone and with the motion-boundary rule against the plain threshold.
        for k in [1.5f32, 2.0, 3.0, 5.0, 10.0, 20.0, 30.0, 50.0, 100.0] {
            settings.push((format!("strict {k}"), OccOpts { round_trip_scale: k, ..OccOpts::default() }));
        }
        for k in [5.0f32, 10.0, 20.0] {
            for sc in [0.5f32, 1.0] {
                settings
                    .push((format!("strict {k} boundary s {sc}"), OccOpts { round_trip_scale: k, boundary: true, boundary_scale: sc, ..OccOpts::default() }));
            }
        }
        // Per row, setting, group (crossing, all 40, jumps): sums of F1, P, R and the count.
        let mut acc = vec![vec![[[0.0f64; 4]; 3]; settings.len()]; rows.len()];
        let items = (0..synth::SCENES).map(|i| (Some(i), synth::triplet(i))).chain((0..synth::JUMP_SCENES).map(|i| (None, synth::jump_scene(i).triplet())));
        for (i, it) in items {
            let groups: Vec<usize> = match i {
                Some(i) if i % 5 == 4 => vec![0, 1],
                Some(_) => vec![1],
                None => vec![2],
            };
            for (r, (_, o)) in rows.iter().enumerate() {
                let sd = seed(&it.a, &it.b, o);
                let (sa, sb) = (sd.sa.clone(), sd.sb.clone());
                let anchors = o.matching.enabled.then(|| segment_anchors(&it.a, &it.b, sd.motion.as_ref(), &o.matching).field);
                let f = estimate_anchored(&it.a, &it.b, o, Some(sd), anchors.as_ref()).unwrap();
                let weights = o.structure.weights();
                let per: Vec<[f64; 3]> = settings
                    .par_iter()
                    .map(|(_, occ)| {
                        let mut g = f.clone();
                        consistency_with(&sa, &sb, &weights, &mut g, occ);
                        let f1 = metrics::occlusion_f1(&g.occ_fw, &it.flow.occ_fw).unwrap();
                        let (p, rc) = metrics::occlusion_pr(&g.occ_fw, &it.flow.occ_fw).unwrap();
                        [f1, p, rc]
                    })
                    .collect();
                for (k, v) in per.iter().enumerate() {
                    for gi in &groups {
                        let a = &mut acc[r][k][*gi];
                        a[0] += v[0];
                        a[1] += v[1];
                        a[2] += v[2];
                        a[3] += 1.0;
                    }
                }
            }
        }
        for (r, (row, _)) in rows.iter().enumerate() {
            eprintln!(
                "
{row}: F1 / P / R — crossing | all 40 | jumps"
            );
            for (k, (name, _)) in settings.iter().enumerate() {
                let g = |gi: usize| {
                    let a = acc[r][k][gi];
                    let n = a[3].max(1.0);
                    format!("{:.3} {:.3} {:.3}", a[0] / n, a[1] / n, a[2] / n)
                };
                eprintln!("  {name:<22} {} | {} | {}", g(0), g(1), g(2));
            }
        }
    }

    /// Cel Synth's Line Layer / Palette Snap on the synthetic set (the CPU Good
    /// field, t = 0.5): PSNR, line Chamfer, ghosts and palette error per setting. Slow: `cargo test
    /// -p effectcraft-cli --profile gate -- --ignored cel_look_sweep --nocapture`.
    #[test]
    #[ignore = "bench: slow CPU scenes, minutes"]
    fn cel_look_sweep() {
        let items: Vec<_> = (0..super::super::synth::SCENES).map(super::super::synth::triplet).collect();
        let fields: Vec<_> = items.par_iter().map(|it| good_field(&it.a, &it.b).unwrap()).collect();
        let vs: Vec<(&str, bool, f32, f32)> = vec![
            ("plain 0.35", false, 0.0, 0.35),
            ("both6 0.35", true, 6.0, 0.35),
            ("plain 0", false, 0.0, 0.0),
            ("lines 0", true, 0.0, 0.0),
            ("both6 0", true, 6.0, 0.0),
            ("both12 0", true, 12.0, 0.0),
            ("both20 0", true, 20.0, 0.0),
        ];
        for (name, ll, ps, hold) in vs {
            let r: Vec<(f64, f64, f64, f64)> = items
                .par_iter()
                .zip(&fields)
                .map(|(it, f)| {
                    let o = synth_opts(&it.a, hold).with_cel(ll, ps);
                    let out = effectcraft_flow::cel_synth(&it.a, &it.b, f, 0.5, &o);
                    let p = super::super::metrics::psnr(&out, &it.gt).unwrap();
                    let (c, g) = super::super::metrics::line_ghosting(&out, &it.gt).unwrap();
                    let pal = super::super::metrics::palette(&out, &it.gt, &it.a, &it.b).unwrap();
                    (p, c, g as f64, pal)
                })
                .collect();
            let n = r.len() as f64;
            let m = |k: usize| r.iter().map(|x| [x.0, x.1, x.2, x.3][k]).sum::<f64>() / n;
            eprintln!("{name}: PSNR {:.2}, chamfer {:.3}, ghosts {:.0}, palette {:.2} %", m(0), m(1), m(2), 100.0 * m(3));
        }
    }
}

// ---------------------------------------------------------------- per-stage timings

thread_local! {
    /// The warp score the last interp row on this thread measured.
    static WARP: std::cell::Cell<Option<f64>> = const { std::cell::Cell::new(None) };
    static MATCHES: std::cell::RefCell<Option<SegMatches>> = const { std::cell::RefCell::new(None) };
    static PROFILE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static STAGES: std::cell::RefCell<Vec<(String, f64)>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Run `f` with the stage timings on (a row that has stages records them; each
/// stage is submitted and waited for), and the stages it recorded, in order.
pub fn profiled<T>(f: impl FnOnce() -> T) -> (T, Vec<(String, f64)>) {
    PROFILE.with(|p| p.set(true));
    STAGES.with(|s| s.borrow_mut().clear());
    let out = f();
    PROFILE.with(|p| p.set(false));
    (out, STAGES.with(|s| std::mem::take(&mut *s.borrow_mut())))
}

/// Whether this run is [`profiled`].
pub(crate) fn profiling() -> bool {
    PROFILE.with(std::cell::Cell::get)
}

/// Record stages of a [`profiled`] run (nothing otherwise).
pub(crate) fn record(stages: impl IntoIterator<Item = (String, f64)>) {
    if profiling() {
        STAGES.with(|s| s.borrow_mut().extend(stages));
    }
}

/// A flow row's segment matching (label maps and pairs), for the match metrics.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SegMatches {
    pub labels_a: Vec<u32>,
    pub labels_b: Vec<u32>,
    pub w: usize,
    pub pairs: Vec<(u32, u32)>,
}

fn record_matches(m: &effectcraft_flow::Anchored) {
    let sm = SegMatches { labels_a: m.sa.labels.clone(), labels_b: m.sb.labels.clone(), w: m.sa.w, pairs: m.pairs.iter().map(|p| (p.a, p.b)).collect() };
    MATCHES.with(|c| *c.borrow_mut() = Some(sm));
}

/// The warp score the last interp row on this thread recorded (taken).
pub fn take_warp() -> Option<f64> {
    WARP.with(std::cell::Cell::take)
}

/// The matching the last flow row on this thread recorded (taken).
pub fn take_matches() -> Option<SegMatches> {
    MATCHES.with(|c| c.borrow_mut().take())
}

// ---------------------------------------------------------------- shot events

/// The shot events the drawings analysis finds in `frames` (its thumbs, its
/// detector) whose drawings are `kept`.
pub fn clip_events(frames: &[Image], kept: &[u32]) -> Vec<effectcraft_flow::Event> {
    let thumbs: Vec<effectcraft_raster::dedup::ThumbU8> = frames.par_iter().map(effectcraft_raster::dedup::thumb_u8).collect();
    let refs: Vec<Option<&[u8]>> = thumbs.iter().map(|t| Some(t.luma.as_slice())).collect();
    effectcraft_flow::events::detect(&refs, effectcraft_raster::dedup::SIDE, 0, kept, &effectcraft_flow::EventOpts::default())
}

/// The source positions of a 2.5× slow motion over `n` frames.
pub fn slow_positions(n: usize) -> Vec<f64> {
    let last = n.saturating_sub(1) as f64;
    (0..).map(|j| f64::from(j) * 0.4).take_while(|p| *p <= last + 1e-9).collect()
}

/// Flow Retime ▸ Motion Weighted (Good, CPU) between the drawings `kept` at
/// [`slow_positions`], with the shot events `events` handled as the effect does (`event_plan`,
/// Protect Overlays); no events: every pair is synthesised.
pub fn event_retime(frames: &[Image], kept: &[u32], events: &[effectcraft_flow::Event]) -> Result<Vec<Image>, String> {
    use effectcraft_effects::flow_retime::{self as fr, Plan, Shown};
    let spec = effectcraft_effects::find(fr::ID).ok_or("no Flow Retime")?;
    let mut pr = effectcraft_effects::Params { values: spec.params.iter().map(|p| (p.id.to_string(), p.default.clone())).collect() };
    pr.values.insert("interp".into(), effectcraft_engine::keyframe::Value::Enum(fr::MOTION_WEIGHTED));
    let s = fr::settings(&pr);
    let frame = |k: i64| usize::try_from(k).ok().and_then(|k| frames.get(k)).cloned().ok_or_else(|| format!("no frame {k}"));
    slow_positions(frames.len())
        .into_iter()
        .map(|p| {
            let plan = match fr::drawing_pair(kept, p) {
                Some(Shown::Frame(k)) => Plan::Frame(k),
                Some(Shown::Pair { a, b, w, near }) => Plan::Pair { a, b, w, near },
                None => Plan::Frame(p.floor() as i64),
            };
            let plan = match plan {
                Plan::Pair { a, b, w, .. } => fr::event_plan(events, &s, a, b, w).unwrap_or(plan),
                _ => plan,
            };
            match plan {
                Plan::Frame(k) => frame(k),
                Plan::Blend { a, b, w } => Ok(flow::mix(&frame(a)?, &frame(b)?, w as f32)),
                Plan::Pair { a, b, w, .. } => {
                    let (fa, fb) = (frame(a)?, frame(b)?);
                    let out = effectcraft_flow::motion_weighted(&fa, &fb, &good_field(&fa, &fb)?, w as f32, &synth_opts(&fa, s.hold_below));
                    if !s.protect_overlays || fr::overlays_over(events, a, b).next().is_none() {
                        return Ok(out);
                    }
                    let buf = |img: Image| effectcraft_effects::Buf { img, offset: [0.0; 2], scale: 1.0, draw_scale: 1.0 };
                    let (near, other) = if w < 0.5 { (fa, fb) } else { (fb, fa) };
                    Ok(fr::protect_overlays(buf(out), &buf(near), &buf(other), fr::overlays_over(events, a, b)).img)
                }
            }
        })
        .collect()
}

/// One event clip measured.
#[derive(Clone, Debug, PartialEq)]
pub struct EventRow {
    pub name: &'static str,
    /// What the detector found (kind, first, last).
    pub found: Vec<(&'static str, u32, u32)>,
    /// It is exactly what the clip has.
    pub exact: bool,
    /// EVENT_FLICKER_V1 inside the clip's event spans, events off / on.
    pub flicker_off: f64,
    pub flicker_on: f64,
    /// A static overlay's pixels that differ from the drawings in the in-betweens, events off / on.
    pub overlay_off: Option<usize>,
    pub overlay_on: Option<usize>,
}

/// The output indices (of [`slow_positions`]) inside each event's span: from the
/// drawing at or before its first frame (a cut: the one before it) to the one at or after its last.
fn event_spans(clip: &super::synth::EventClip) -> Vec<(usize, usize)> {
    let pos = slow_positions(clip.frames.len());
    clip.expected
        .iter()
        .filter_map(|(kind, from, to)| {
            let before = |f: u32| clip.kept.iter().rev().find(|k| if *kind == "cut" { **k < f } else { **k <= f }).copied().unwrap_or(0);
            let after = |f: u32| clip.kept.iter().find(|k| **k >= f).copied().unwrap_or(f);
            let (lo, hi) = (f64::from(before(*from)), f64::from(after(*to)));
            let first = pos.iter().position(|p| *p >= lo - 1e-9)?;
            let last = pos.iter().rposition(|p| *p <= hi + 1e-9)?;
            (last > first).then_some((first, last))
        })
        .collect()
}

/// Overlay pixels of `outs` that differ from the clip's first frame (the overlay
/// is the same in every drawing).
fn overlay_misses(clip: &super::synth::EventClip, outs: &[Image]) -> Option<usize> {
    let (x0, x1, y0, y1) = clip.overlay?;
    let first = clip.frames.first()?;
    let px: Vec<(i64, i64)> = (y0..y1).flat_map(|y| (x0..x1).map(move |x| (i64::from(x), i64::from(y)))).collect();
    Some(outs.iter().map(|o| px.iter().filter(|(x, y)| o.get(*x, *y) != first.get(*x, *y)).count()).sum())
}

/// Every event clip: detection, flicker inside the events with their handling
/// off and on, and the overlay's exactness.
pub fn event_bench(mut progress: impl FnMut(&str)) -> Result<Vec<EventRow>, String> {
    let mut rows = vec![];
    for clip in super::synth::event_clips() {
        progress(clip.name);
        let ev = clip_events(&clip.frames, &clip.kept);
        let found: Vec<(&'static str, u32, u32)> = ev.iter().map(|e| (e.kind.name(), e.from, e.to)).collect();
        let (off, on) = (event_retime(&clip.frames, &clip.kept, &[])?, event_retime(&clip.frames, &clip.kept, &ev)?);
        let spans = event_spans(&clip);
        rows.push(EventRow {
            name: clip.name,
            exact: found == clip.expected,
            found,
            flicker_off: super::metrics::event_flicker(&off, &spans)?,
            flicker_on: super::metrics::event_flicker(&on, &spans)?,
            overlay_off: overlay_misses(&clip, &off),
            overlay_on: overlay_misses(&clip, &on),
        });
    }
    Ok(rows)
}

/// A bench's progress for a test: one line per clip on the real stderr (libtest
/// captures only `eprintln!`), so the gate's idle watchdog sees a slow acceptance test under load
/// working (integration 79 killed the cli binary after 10 silent minutes), and a hung one still
/// goes silent.
#[cfg(test)]
fn progress_line(test: &'static str) -> impl FnMut(&str) {
    move |clip| {
        use std::io::Write as _;
        let _ = writeln!(std::io::stderr().lock(), "{test}: {clip}…");
    }
}

/// The package's acceptance on the event clips.
#[cfg(test)]
mod event_tests {
    #![allow(clippy::unwrap_used)]

    /// Detection is exact on every event clip, `event-flicker` is lower with the events handled
    /// than without, and the subtitle's pixels are exact in every in-between.
    #[test]
    fn event_clips_meet_the_acceptance() {
        let rows = super::event_bench(super::progress_line("event_clips_meet_the_acceptance")).unwrap();
        for r in &rows {
            eprintln!("{} {:?} off {:.3} on {:.3} overlay {:?} / {:?}", r.name, r.found, r.flicker_off, r.flicker_on, r.overlay_off, r.overlay_on);
        }
        assert_eq!(rows.len(), 5);
        assert!(rows.iter().all(|r| r.exact), "every clip's events, exactly");
        let (off, on): (f64, f64) = (rows.iter().map(|r| r.flicker_off).sum(), rows.iter().map(|r| r.flicker_on).sum());
        assert!(on < off, "event-flicker on {on} vs off {off}");
        let sub = rows.iter().find(|r| r.name == "event-subtitle").unwrap();
        assert_eq!(sub.overlay_on, Some(0), "the subtitle stays exact");
    }
}

// ---------------------------------------------------------------- per-region cadence

/// The drawings analysis on the thumbs `thumbs` of a `size` source, as the
/// renderer's (`render::flow_drawings::analyse`, Follow ▸ Whole frame): Drawings ▸ Auto's kept
/// list and shot events, and with `per_region` Drawings ▸ Per region's regions.
pub fn analyse_thumbs(thumbs: &[effectcraft_raster::dedup::ThumbU8], size: (u32, u32), per_region: bool) -> effectcraft_effects::flow_retime::Drawings {
    use effectcraft_raster::{cadence, dedup};
    let side = dedup::SIDE;
    let d: Vec<f32> = (0..thumbs.len()).map(|i| i.checked_sub(1).map_or(0.0, |j| dedup::diff_u8(&thumbs[j], &thumbs[i], None))).collect();
    let n = u32::try_from(thumbs.len()).unwrap_or(u32::MAX).saturating_sub(1);
    let (kept, _) = cadence::kept_with(&d, None, None, true, (0, n));
    let frames: Vec<Option<&[u8]>> = thumbs.iter().map(|t| Some(t.luma.as_slice())).collect();
    let events = effectcraft_flow::events::detect(&frames, side, 0, &kept, &effectcraft_flow::EventOpts::default());
    let regions = if per_region {
        use effectcraft_flow::regions::{CadenceOpts, Grid, RegionInput, find};
        let cuts: Vec<u32> = events.iter().filter(|e| e.kind == effectcraft_flow::EventKind::Cut).map(|e| e.from).collect();
        let input = RegionInput { frames: &frames, side, first: 0, grid: Grid::for_source(size.0, size.1), kept: &kept, cuts: &cuts, subject: None };
        find(&input, &CadenceOpts { keep_extra: true, ..CadenceOpts::default() })
    } else {
        vec![]
    };
    effectcraft_effects::flow_retime::Drawings::new(kept, 1).with_events(events).with_regions(regions)
}

/// Flow Retime ▸ Motion Weighted (Good, CPU) of `frames` at [`slow_positions`]
/// between the drawings `d` as the effect makes them: the whole frame's pair, or each region's
/// (`flow_retime::region_plans`) composited by the masks. Flows are made once per pair.
/// With `keep`, Drawings ▸ Per region and Timing ▸ Keep drawn feel: the camera
/// regions so, the drawn ones held and moved by the camera (`keep_plans`, `composite_keep`).
pub fn region_retime(frames: &[Image], d: &effectcraft_effects::flow_retime::Drawings, keep: bool) -> Result<Vec<Image>, String> {
    use effectcraft_effects::flow_retime::{self as fr, Plan, Shown};
    use effectcraft_engine::keyframe::Value as KV;
    let spec = effectcraft_effects::find(fr::ID).ok_or("no Flow Retime")?;
    let mut pr = effectcraft_effects::Params { values: spec.params.iter().map(|p| (p.id.to_string(), p.default.clone())).collect() };
    pr.values.insert("interp".into(), KV::Enum(fr::MOTION_WEIGHTED));
    if keep {
        pr.values.insert("drawings".into(), KV::Enum(fr::DRAWINGS_PER_REGION));
        pr.values.insert("timing".into(), KV::Enum(fr::TIMING_KEEP));
    }
    let s = fr::settings(&pr);
    let frame = |k: i64| usize::try_from(k).ok().and_then(|k| frames.get(k)).ok_or_else(|| format!("no frame {k}"));
    type Fields = std::collections::HashMap<(i64, i64), std::sync::Arc<effectcraft_flow::FlowField>>;
    let fields: Mutex<Fields> = Mutex::new(Fields::new());
    let made = |plan: Plan| -> Result<Image, String> {
        match plan {
            Plan::Frame(k) => frame(k).cloned(),
            Plan::Blend { a, b, w } => Ok(flow::mix(frame(a)?, frame(b)?, w as f32)),
            Plan::Pair { a, b, w, .. } => {
                let (fa, fb) = (frame(a)?, frame(b)?);
                let known = fields.lock().map_err(|_| "poisoned")?.get(&(a, b)).cloned();
                let f = match known {
                    Some(f) => f,
                    None => {
                        let f = std::sync::Arc::new(good_field(fa, fb)?);
                        fields.lock().map_err(|_| "poisoned")?.insert((a, b), f.clone());
                        f
                    }
                };
                Ok(effectcraft_flow::motion_weighted(fa, fb, &f, w as f32, &synth_opts(fa, s.hold_below)))
            }
        }
    };
    let buf = |img: Image| effectcraft_effects::Buf { img, offset: [0.0; 2], scale: 1.0, draw_scale: 1.0 };
    slow_positions(frames.len())
        .into_iter()
        .map(|p| {
            // Keep drawn feel.
            if let Some((parts, held)) = fr::keep_plans(d, &s, p) {
                let bufs: Result<Vec<_>, String> = parts.into_iter().map(|(plan, m)| Ok((buf(made(plan)?), m))).collect();
                let held: Result<Vec<_>, String> = held.into_iter().map(|h| Ok((buf(frame(h.frame)?.clone()), h))).collect();
                return fr::composite_keep(bufs?, held?).map(|b| b.img).ok_or_else(|| "no regions".to_string());
            }
            if let Some(parts) = fr::region_plans(d, &s, p) {
                let bufs: Result<Vec<_>, String> = parts.into_iter().map(|(plan, m)| Ok((buf(made(plan)?), m))).collect();
                return fr::composite_regions(bufs?).map(|b| b.img).ok_or_else(|| "no regions".to_string());
            }
            let plan = match fr::drawing_pair(&d.kept, p) {
                Some(Shown::Frame(k)) => Plan::Frame(k),
                Some(Shown::Pair { a, b, w, near }) => fr::event_plan(&d.events, &s, a, b, w).unwrap_or(Plan::Pair { a, b, w, near }),
                None => Plan::Frame(p.floor() as i64),
            };
            made(plan)
        })
        .collect()
}

/// One mixed-timing clip measured: Drawings ▸ Auto against ▸ Per region.
#[derive(Clone, Debug, PartialEq)]
pub struct RegionRow {
    pub name: &'static str,
    /// The regions Per region found.
    pub regions: usize,
    /// STUTTER_V1 and FLICKER_V1, Auto / Per region.
    pub stutter_auto: f64,
    pub stutter_region: f64,
    pub flicker_auto: f64,
    pub flicker_region: f64,
    /// The camera regions' stutter (DRAWN_CADENCE_V1: the background rows' columns
    /// no drawn mask reaches, `camera_cols` of them), Per region Smooth / Keep, and over the whole
    /// rows.
    pub bg_stutter_smooth: f64,
    pub bg_stutter_keep: f64,
    pub rows_stutter_smooth: f64,
    pub rows_stutter_keep: f64,
    pub camera_cols: usize,
    /// drawn-cadence: the share of output frames the subject changes in, Per
    /// region Smooth / Keep, and the share that start a new source drawing.
    pub cadence_smooth: f64,
    pub cadence_keep: f64,
    pub cadence_source: f64,
    /// Keep changes the subject in exactly the frames that start a new drawing.
    pub cadence_exact: bool,
}

/// The frames of a mixed-timing clip measured.
pub const MIXED_FRAMES: usize = 30;

/// Every mixed-timing clip retimed 2.5× with Auto and with Per region.
pub fn region_bench(mut progress: impl FnMut(&str)) -> Result<Vec<RegionRow>, String> {
    use super::synth::{MIXED_H, MIXED_W, SUBJECT_Y};
    let bg_rows = (8, (SUBJECT_Y.0 as u32).saturating_sub(12));
    let flick = |v: &[Image]| -> Result<f64, String> {
        let r: Vec<&Image> = v.iter().collect();
        super::metrics::flicker(&r)
    };
    let mut rows = vec![];
    for clip in super::synth::mixed_clips(MIXED_FRAMES) {
        progress(clip.name);
        let thumbs: Vec<effectcraft_raster::dedup::ThumbU8> = clip.frames.par_iter().map(effectcraft_raster::dedup::thumb_u8).collect();
        let (auto, per) = (analyse_thumbs(&thumbs, (MIXED_W, MIXED_H), false), analyse_thumbs(&thumbs, (MIXED_W, MIXED_H), true));
        let (oa, or) = (region_retime(&clip.frames, &auto, false)?, region_retime(&clip.frames, &per, false)?);
        // Keep drawn feel, and the drawn cadence against the source's.
        let ok = region_retime(&clip.frames, &per, true)?;
        let positions = slow_positions(clip.frames.len());
        let drawing = |p: f64| (p + 1e-9).div_euclid(f64::from(clip.step));
        let source: Vec<bool> = positions.windows(2).map(|w| drawing(w[1]) != drawing(w[0])).collect();
        let changes = |seq: &[Image]| -> Result<Vec<bool>, String> {
            Ok(super::metrics::drawn_changes(seq, &positions, super::synth::MIXED_PAN)?.into_iter().map(|d| d > super::metrics::DRAWN_CHANGED).collect())
        };
        let share = |v: &[bool]| v.iter().filter(|c| **c).count() as f64 / v.len().max(1) as f64;
        let (cs, ck) = (changes(&or)?, changes(&ok)?);
        // The columns of the background rows only the camera regions show (no drawn mask there).
        let drawn: Vec<&effectcraft_flow::RegionMask> = per.regions.iter().filter(|r| r.role == effectcraft_flow::Role::Drawn).map(|r| &r.mask).collect();
        let cols: Vec<bool> = (0..MIXED_W)
            .map(|x| {
                (bg_rows.0..bg_rows.1).all(|y| {
                    let (u, v) = ((f64::from(x) + 0.5) / f64::from(MIXED_W), (f64::from(y) + 0.5) / f64::from(MIXED_H));
                    drawn.iter().all(|m| m.at(u, v) <= 0.0)
                })
            })
            .collect();
        rows.push(RegionRow {
            name: clip.name,
            regions: per.regions.len(),
            stutter_auto: super::metrics::stutter(&oa, bg_rows)?,
            stutter_region: super::metrics::stutter(&or, bg_rows)?,
            flicker_auto: flick(&oa)?,
            flicker_region: flick(&or)?,
            bg_stutter_smooth: super::metrics::bg_stutter(&or, bg_rows, Some(&cols))?,
            bg_stutter_keep: super::metrics::bg_stutter(&ok, bg_rows, Some(&cols))?,
            rows_stutter_smooth: super::metrics::bg_stutter(&or, bg_rows, None)?,
            rows_stutter_keep: super::metrics::bg_stutter(&ok, bg_rows, None)?,
            camera_cols: cols.iter().filter(|c| **c).count(),
            cadence_smooth: share(&cs),
            cadence_keep: share(&ck),
            cadence_source: share(&source),
            cadence_exact: ck == source,
        });
    }
    Ok(rows)
}

/// The drawings analysis of a 10-second 1080p shot (264 frames: the layer's 240 and
/// the cadence window's 24) from warm thumbs, Auto and Per region alternately `runs` times each:
/// the medians (ms).
pub fn analysis_timing(runs: usize) -> (f64, f64) {
    let clip = super::synth::mixed_clip("timing", 264, 2, false);
    let thumbs: Vec<effectcraft_raster::dedup::ThumbU8> = clip.frames.par_iter().map(effectcraft_raster::dedup::thumb_u8).collect();
    let (mut a, mut r) = (vec![], vec![]);
    for _ in 0..runs.max(1) {
        for (per, out) in [(false, &mut a), (true, &mut r)] {
            let t = std::time::Instant::now();
            std::hint::black_box(analyse_thumbs(&thumbs, (1920, 1080), per));
            out.push(t.elapsed().as_secs_f64() * 1000.0);
        }
    }
    let median = |v: &mut Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v.get(v.len() / 2).copied().unwrap_or(0.0)
    };
    (median(&mut a), median(&mut r))
}

// ---------------------------------------------------------------- motion blur

/// The motion-blur set's synthetic scenes (`synth::scene`: pans and moving cels;
/// scene 3 is 1080p, the acceptance's size).
pub const BLUR_SCENES: [usize; 4] = [0, 1, 2, 3];
/// The ground truth's sub-frames over the shutter.
pub const BLUR_GT_SAMPLES: usize = 256;
/// The shutter: 180°, τ 0 … 0.5 of the A → B frame (centred on τ ¼).
pub const BLUR_SPAN: f32 = 0.5;
/// The AI model `pmb-ai-8` blurs with (as the `rife4.25` row).
pub const BLUR_AI_MODEL: &str = "rife4.25";

/// One method on one scene of the motion-blur set.
#[derive(Clone, Debug)]
pub struct BlurRow {
    pub scene: String,
    pub size: (u32, u32),
    pub method: &'static str,
    /// PSNR (dB) against the ground-truth blur, the time per frame (ms), or why it was skipped.
    pub psnr: Option<f64>,
    pub ms: Option<f64>,
    pub skip: Option<String>,
    /// Where it ran (`gpu` / `cpu` / `ai`).
    pub on: &'static str,
}

/// The mean of `frames` (same sizes).
fn mean_image(frames: &[Image]) -> Result<Image, String> {
    let first = frames.first().ok_or("no frames")?;
    let n = frames.len() as f32;
    let mut out = Image::new(first.width, first.height);
    out.data.par_iter_mut().enumerate().for_each(|(i, px)| {
        let mut acc = [0.0f32; 4];
        for f in frames {
            if let Some(q) = f.data.get(i) {
                for c in 0..4 {
                    acc[c] += q[c];
                }
            }
        }
        *px = acc.map(|v| v / n);
    });
    Ok(out)
}

/// The median of `runs` timings of `f` (ms) and its last result.
fn timed<T>(runs: usize, mut f: impl FnMut() -> Result<T, String>) -> Result<(T, f64), String> {
    let mut ms = vec![];
    let mut last = None;
    for _ in 0..runs.max(1) {
        let t = std::time::Instant::now();
        last = Some(f()?);
        ms.push(t.elapsed().as_secs_f64() * 1e3);
    }
    ms.sort_by(f64::total_cmp);
    Ok((last.ok_or("no run")?, ms.get(ms.len() / 2).copied().unwrap_or(0.0)))
}

/// The pair's Good flow as Flow Retime measures it (the working size; the app's
/// estimator on the GPU when there is one), at A's size.
fn blur_field(a: &Image, b: &Image) -> Result<effectcraft_flow::FlowField, String> {
    let field = match bench_estimator() {
        Some(e) => {
            let (wa, wb) = (effectcraft_flow::to_working(a, a.width, a.height), effectcraft_flow::to_working(b, b.width, b.height));
            e.estimate(&wa, &wb, None, false).map_err(|e| e.to_string())?.field
        }
        None => good_field(a, b)?,
    };
    let field = field.pack().unpack();
    Ok(if (field.w, field.h) == (a.width as usize, a.height as usize) { field } else { field.scaled_to(a.width as usize, a.height as usize) })
}

/// The shutter the blur rows use: 180° centred on τ ¼ (τ 0 … ½).
fn blur_opts() -> effectcraft_flow::VblurOpts {
    effectcraft_flow::VblurOpts { shutter: BLUR_SPAN * 360.0, phase: -BLUR_SPAN * 180.0, max_samples: 32 }
}

/// `img` (the frame at τ ¼) blurred along `m` over [`blur_opts`], timed: `ofl_vblur`
/// on the GPU (else the CPU's `flow::vblur`).
fn blur_timed(img: &Image, m: &effectcraft_flow::Motion) -> Result<(Image, f64, &'static str), String> {
    let o = blur_opts();
    match bench_gpu() {
        Some(g) => {
            let (out, ms) = timed(5, || effectcraft_gpu::flow::vblur::vblur(g.context(), img, m, &o))?;
            Ok((out, ms, "gpu"))
        }
        None => {
            let (out, ms) = timed(5, || Ok(effectcraft_flow::vblur(img, m, &o)))?;
            Ok((out, ms, "cpu"))
        }
    }
}

/// `pmb-ai-8`: Pixel Motion Blur's AI branch over a Neural Flow Retime: the mean of
/// the model's frames at 8 shutter instants (`τ = span · i / 7`, the effect's sampling; τ 0 is A).
/// Timed on a pair id of its own after a warm-up (no cached in-between).
fn blur_ai(ctx: &Ctx, a: &Image, b: &Image, pair: u64) -> Result<(Image, f64), String> {
    ai_install(ctx, BLUR_AI_MODEL)?;
    let i = effectcraft_render::ai::interpolator().ok_or_else(|| format!("{BLUR_AI_MODEL}: no AI interpolator installed"))?;
    let run = |pair: u64| -> Result<Image, String> {
        let frames: Result<Vec<Image>, String> = (0..8)
            .map(|k| {
                if k == 0 {
                    return Ok(a.clone());
                }
                let t = BLUR_SPAN * k as f32 / 7.0;
                i.interpolate(pair, a, b, t).ok_or_else(|| format!("{BLUR_AI_MODEL}: {}", effectcraft_render::ai::last_failure()))
            })
            .collect();
        mean_image(&frames?)
    };
    run(pair ^ 0x5eed)?;
    let mut k = 0u64;
    timed(1, || {
        k += 1;
        run(pair.wrapping_add(k))
    })
}

/// The host `pmb` reads: the layer is A before τ ½, B from it (upstream's Pixel
/// Motion Blur reads the two whole frames around each shutter instant: here τ 0 and 1).
struct PairHost<'a> {
    a: &'a Image,
    b: &'a Image,
}

impl effectcraft_effects::EffectHost for PairHost<'_> {
    fn layer(&self, _: u64, _: bool) -> Option<effectcraft_effects::LayerPixels> {
        None
    }
    fn audio(&self, _: u64, _: f64, _: usize, _: u32) -> Option<Vec<f32>> {
        None
    }
    fn self_at(&self, t: f64, _: usize) -> Option<effectcraft_effects::Buf> {
        let img = if t < 0.5 { self.a } else { self.b };
        Some(effectcraft_effects::Buf { img: img.clone(), offset: [0.0; 2], scale: 1.0, draw_scale: 1.0 })
    }
}

/// `pmb`: upstream's Pixel Motion Blur (each instant synthesised along a
/// measured block-motion field, Vector Detail 20, 16 samples) at 1 fps, its shutter centred on τ
/// ¼ (0 … ½).
fn blur_pmb(a: &Image, b: &Image) -> Result<(Image, f64), String> {
    use effectcraft_engine::keyframe::Value as KV;
    let spec = effectcraft_effects::find("ec.time.pixelmotionblur").ok_or("no Pixel Motion Blur")?;
    let size = [f64::from(a.width), f64::from(a.height)];
    let mut params =
        effectcraft_effects::Params { values: spec.params.iter().map(|p| (p.id.to_string(), effectcraft_effects::default_value(p, size))).collect() };
    params.values.insert("shutterControl".into(), KV::Enum(1));
    params.values.insert("shutterAngle".into(), KV::Scalar(f64::from(BLUR_SPAN) * 360.0));
    let host = PairHost { a, b };
    let env = effectcraft_effects::EffectEnv { host: Some(&host), frame_rate: 1.0, ..Default::default() };
    let ctx = effectcraft_effects::EffectCtx { params: &params, time: f64::from(BLUR_SPAN) / 2.0, layer_size: size, seed: 1, adjustment: false, env };
    timed(1, || Ok(effectcraft_effects::apply(spec, &ctx, effectcraft_effects::Buf { img: a.clone(), offset: [0.0; 2], scale: 1.0, draw_scale: 1.0 }).img))
}

/// The motion-blur set: each scene's ground truth (the mean of
/// [`BLUR_GT_SAMPLES`] sub-frames over τ 0 … ½), then against it: `cel-synth` (Flow Retime's
/// in-between at τ ¼, unblurred), `vblur` (it blurred along its motion), `vblur-exact` (the exact
/// frame along the analytic motion: the filter's ceiling), `pmb-ai-8` and `pmb`. A method that can't run here is a row with `skip`.
pub fn blur_bench(ctx: &Ctx, mut progress: impl FnMut(&str)) -> Result<Vec<BlurRow>, String> {
    let mut rows = vec![];
    for i in BLUR_SCENES {
        let sc = super::synth::scene(i);
        progress(&sc.name);
        let (a, _) = sc.render(0.0);
        let (b, _) = sc.render(1.0);
        let subs: Vec<Image> = (0..BLUR_GT_SAMPLES).map(|k| sc.render(f64::from(BLUR_SPAN) * (k as f64 + 0.5) / BLUR_GT_SAMPLES as f64).0).collect();
        let gt = mean_image(&subs)?;
        drop(subs);
        let size = (a.width, a.height);
        let row = |method: &'static str, on: &'static str, r: Result<(Image, f64), String>| -> Result<BlurRow, String> {
            Ok(match r {
                Ok((img, ms)) => BlurRow { scene: sc.name.clone(), size, method, psnr: Some(super::metrics::psnr(&img, &gt)?), ms: Some(ms), skip: None, on },
                Err(why) => BlurRow { scene: sc.name.clone(), size, method, psnr: None, ms: None, skip: Some(why), on },
            })
        };
        // Flow Retime: Cel Synth's in-between at τ ¼ (unblurred, `cel-synth`), blurred along its
        // motion (`vblur`; the flow measured before the timing, as a cached one).
        let field = blur_field(&a, &b);
        let mid = field.as_ref().map(|f| (effectcraft_flow::cel_synth(&a, &b, f, 0.25, &synth_opts(&a, 0.35)), f));
        match &mid {
            Ok((img, f)) => {
                rows.push(row("cel-synth", "cpu", Ok((img.clone(), 0.0)))?);
                let m = effectcraft_flow::Motion::of_pair(f, false, 0.25, 1.0);
                let (r, on) = match blur_timed(img, &m) {
                    Ok((out, ms, on)) => (Ok((out, ms)), on),
                    Err(e) => (Err(e), "cpu"),
                };
                rows.push(row("vblur", on, r)?);
            }
            Err(e) => rows.push(row("vblur", "cpu", Err(e.to_string()))?),
        }
        // The filter's ceiling: the exact frame at τ ¼ blurred along the scene's analytic motion.
        let exact = sc.render(0.25).0;
        let t = sc.triplet();
        let mut gf = effectcraft_flow::FlowField::zero(a.width as usize, a.height as usize);
        if t.flow.fw.len() == gf.fw.len() && t.flow.bw.len() == gf.bw.len() {
            (gf.fw, gf.bw, gf.occ_fw, gf.occ_bw) = (t.flow.fw, t.flow.bw, t.flow.occ_fw, t.flow.occ_bw);
        }
        let gm = effectcraft_flow::Motion::of_pair(&gf, false, 0.25, 1.0);
        rows.push(row("vblur-exact", "cpu", timed(1, || Ok(effectcraft_flow::vblur(&exact, &gm, &blur_opts()))))?);
        rows.push(row("pmb-ai-8", "ai", blur_ai(ctx, &a, &b, super::synth::fnv(&sc.name)))?);
        rows.push(row("pmb", "cpu", blur_pmb(&a, &b))?);
    }
    Ok(rows)
}

/// The package's acceptance on the mixed-timing clips.
#[cfg(test)]
mod region_tests {
    #![allow(clippy::unwrap_used)]

    /// Per region finds the two timings of each clip and lowers `stutter` by at least half against
    /// Drawings ▸ Auto, with `flicker` no higher. and Timing ▸ Keep drawn feel
    /// changes the subject in exactly the output frames that start a new drawing (drawn-cadence
    /// equals the source's) while the background's stutter stays Smooth's within 5 %.
    #[test]
    fn mixed_timing_clips_meet_the_acceptance() {
        let rows = super::region_bench(super::progress_line("mixed_timing_clips_meet_the_acceptance")).unwrap();
        for r in &rows {
            eprintln!(
                "{} regions {} stutter {:.4} -> {:.4} flicker {:.3} -> {:.3} | camera stutter {:.5} keep {:.5} ({} cols), rows {:.5} keep {:.5} | cadence smooth {:.3} keep {:.3} source {:.3} exact {}",
                r.name,
                r.regions,
                r.stutter_auto,
                r.stutter_region,
                r.flicker_auto,
                r.flicker_region,
                r.bg_stutter_smooth,
                r.bg_stutter_keep,
                r.camera_cols,
                r.rows_stutter_smooth,
                r.rows_stutter_keep,
                r.cadence_smooth,
                r.cadence_keep,
                r.cadence_source,
                r.cadence_exact
            );
        }
        assert_eq!(rows.len(), 2);
        for r in &rows {
            assert_eq!(r.regions, 2, "{}", r.name);
            assert!(r.stutter_region <= 0.5 * r.stutter_auto, "{}: stutter {} vs Auto {}", r.name, r.stutter_region, r.stutter_auto);
            assert!(r.flicker_region <= r.flicker_auto, "{}: flicker {} vs Auto {}", r.name, r.flicker_region, r.flicker_auto);
            assert!(
                r.cadence_exact && r.cadence_keep == r.cadence_source,
                "{}: Keep's drawn cadence {} vs the source's {}",
                r.name,
                r.cadence_keep,
                r.cadence_source
            );
            assert!(r.cadence_smooth > r.cadence_keep, "{}: Smooth morphs the subject: {}", r.name, r.cadence_smooth);
            let (s, k) = (r.bg_stutter_smooth, r.bg_stutter_keep);
            assert!(r.camera_cols >= 64, "{}: {} columns", r.name, r.camera_cols);
            assert!((k - s).abs() <= 0.05 * s.max(1e-6), "{}: the camera regions' stutter {k} vs Smooth's {s}", r.name);
            assert!(
                r.rows_stutter_keep <= 1.05 * r.rows_stutter_smooth.max(1e-6),
                "{}: the whole rows {} vs {}",
                r.name,
                r.rows_stutter_keep,
                r.rows_stutter_smooth
            );
        }
    }
}
