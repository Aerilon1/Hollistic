//! **AI Upscale** (`ec.ai.upscale`): one
//! layer upscaled 2× or 4× by an AI model at the point of its effect stack where the effect sits
//! (Flow Retime → AI Upscale → AI Depth Blur interpolates at the source size).
//! Scale ▸ Auto and the f16 memory and disk caches.
//!
//! - **Where the model runs:** the AI Restore slot ([`crate::ai_filters::Restorer::upscale`]; the
//!   desktop app and the CLI install the ML worker's processor through `effectcraft-aibridge`).
//! - **Size in the comp:** the effect returns a buffer `ratio` times larger with its scale and
//!   offset multiplied by `ratio` (a [`Buf`] maps layer point `p` to pixel `p × scale + offset`),
//!   so the layer keeps its size in the comp and the renderer places the sharper pixels at 1:1.
//!   Effects after it see the larger buffer and already convert their pixel-size parameters with
//!   `Buf::scale` (Gaussian Blur 10 stays a 10-pixel blur in the layer): no parameter scaling
//!   anywhere. A text or shape layer arrives grown to its whole layer rectangle (`Buf::cover`), so
//!   that rectangle is what gets upscaled; nothing here assumes content bounds.
//! - **Scale:** 2× and 4× run that model factor (`ratio` = the factor). **Auto** (the
//!   default of new instances) asks the host how large the layer is drawn at most over its span
//!   ([`crate::EffectHost::output_scale`]): `need = output_scale / buf.scale`, rounded up to an
//!   eighth ([`need_step`]). Nothing to cover (≤ 1) passes the layer through; up to 2 runs the
//!   2× model, more the 4× one (2× when 4× would pass [`MAX_SIDE`]); the model's result is then
//!   resampled down to the need when that is smaller (no 8K buffer for a 250 % layer). Without a
//!   host answer Auto is 2×.
//! - **Caches:** results (after the resample) are kept as f16: in memory ([`CACHE_BYTES`], least
//!   recently used first) and in the `upscale` disk kind of `effectcraft-cachestore` (another
//!   session reads them; no root, as headless, means memory only). Keyed by the exact input
//!   pixels ([`crate::ai_filters::digest`]), the model, the factor and the ratio, so a held
//!   drawing (animation on twos, a Flow Retime hold) runs the model once. A miss returns the same
//!   f16-rounded pixels a hit does.
//! - **Model:** Auto (the default, popup index 0) asks [`crate::ai_auto::resolve`] for
//!   [`AutoKind::Upscale`] (AI Engine ▸ Defaults ▸ Default upscaler when installed, else the first
//!   installed one), else [`FALLBACK_MODEL`]; the other entries are [`MODELS`] in their order.
//! - **Failures:** when the model can't run (no AI runtime, the model isn't installed, an answer of
//!   the wrong size) the layer passes through and the effect tells the host
//!   ([`crate::EffectHost::ai_step_failed`]): an export stops instead of writing un-upscaled
//!   frames; the viewer just shows the layer as it is.
//! - **Adjustment layers:** the effect passes the comp below through (an adjustment layer's
//!   result stays the comp's size).
//! - **Show ▸ Compare:** the left half the input resampled bilinearly, the right half the model's,
//!   a 1-pixel line between them.
//! - **Model ▸ Classic (no AI)** ([`CLASSIC`], popup index [`CLASSIC_INDEX`]):
//!   classic upscaling on the CPU ([`crate::upscale_classic::upscale`]; Sharpness and Anti-ring
//!   shown only for it, [`shown`]), at the plan's exact ratio (no model factor, no resample down).
//!   No model file and no runtime: it never fails, so an export never stops on it (a result past
//!   [`MAX_SIDE`] gets the largest ratio that fits). Its results are kept in the memory cache
//!   under their own keys; not on disk (it recomputes about as fast as a disk read, and the disk
//!   budget stays for the models' results).
//! - **Auto means Classic** when no upscaler is installed (no AI runtime, nothing
//!   installed, or Classic made AI Engine ▸ Defaults ▸ Default upscaler: [`auto_model_of`]), so Auto
//!   never fails for lack of a model. Classic also runs on the GPU (`effectcraft-gpu`'s
//!   `fx_sig::upscale_classic`, the same taps: [`classic_run`], `upscale_classic::lanczos3_taps`);
//!   a model, and Show ▸ Compare, render here on the CPU.

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use effectcraft_cachestore::{Codec, FileStore, Key, KeyHasher, Kind, Stored};
use effectcraft_geom::{Mat3, vec2};
use effectcraft_keyframe::Value;
use effectcraft_raster::{Image, WarpOpts, composite_warp};
use rayon::prelude::*;

use crate::ai_auto::AutoKind;
use crate::ai_filters::{Restorer, digest, restorer};
use crate::upscale_classic;
use crate::{Buf, EffectCtx, EffectSpec, Params, num, p, popup, slider};

pub const ID: &str = "ec.ai.upscale";

/// The upscalers (wire name, label), the ML worker's offered `upscale` models in their order
/// (`effectcraft_ml_protocol::OFFERED_UPSCALE_MODELS`; `effectcraft-aibridge` checks they agree).
/// The popup lists Auto first, then these: append only (saved instances store the index).
/// SPAN, CUGAN, RTMoSR and AnimeSR left (hidden entries: no usable weights); a saved
/// instance on one opens on Auto ([`label_alias`], [`old_model_index`]). The Best / Fast
/// picks appended.
pub const MODELS: &[(&str, &str)] = &[
    ("compact", "Compact"),
    ("public_realplksr", "Live action 2× · Best (RealPLKSR)"),
    ("bhi_realplksr", "Live action 4× · Best (RealPLKSR 4×)"),
    ("animesharp4", "Animation HD 2× · Best (AnimeSharpV4)"),
    ("anisd_realplksr", "Animation SD 2× · Best (AniSD RealPLKSR)"),
    ("vhs2hd", "VHS 2× (VHS2HD)"),
    ("liveaction_span", "Live action 2× · Fast (LiveAction SPAN)"),
    ("anisd_span", "Animation SD 2× · Fast (AniSD SPAN)"),
    // After Classic in the popup ([`model_options`]).
    ("realviformer", "Live action 4× · Temporal (RealViformer)"),
];

/// The Model popup in earlier versions (Auto first). A look stores the index without its
/// label, so `effectcraft-looks` reads a look made then through this list.
pub const OLD_MODEL_OPTIONS: [&str; 6] = ["Auto", "Compact", "SPAN", "CUGAN", "RTMoSR", "AnimeSR"];

/// The new label of a saved Model option `label` of effect `fx`'s parameter `pid`:
/// a retired upscaler's label opens on Auto, with one log line; `None`: unchanged.
pub fn label_alias(fx: &str, pid: &str, label: &str) -> Option<&'static str> {
    if fx != ID || pid != "model" || label == "Auto" || !OLD_MODEL_OPTIONS.contains(&label) || MODELS.iter().any(|m| m.1 == label) {
        return None;
    }
    log::info!("AI Upscale: the model \"{label}\" is no longer offered; the instance uses Auto");
    Some("Auto")
}

/// The Model index today of index `i` of [`OLD_MODEL_OPTIONS`]: Auto and a
/// kept model keep theirs; a retired one or an index past the old list: 0 (Auto).
pub fn old_model_index(i: u32) -> u32 {
    let Some(label) = usize::try_from(i).ok().and_then(|i| OLD_MODEL_OPTIONS.get(i)) else { return 0 };
    MODELS.iter().position(|m| m.1 == *label).and_then(|k| u32::try_from(k + 1).ok()).unwrap_or(0)
}

/// The classic (no-AI) entry (id, label). Not one of [`MODELS`]: the ML worker
/// doesn't offer it (`effectcraft-aibridge` checks [`MODELS`] against the worker's list).
pub const CLASSIC: (&str, &str) = ("classic", "Classic (no AI)");

/// Classic's Model popup index, fixed: after Auto and the first
/// [`MODELS_BEFORE_CLASSIC`] models; a model appended to [`MODELS`] later goes after it
/// ([`model_options`]), so every saved index keeps its entry.
pub const CLASSIC_INDEX: u32 = 9;

/// How many of [`MODELS`] the popup lists before Classic.
pub const MODELS_BEFORE_CLASSIC: usize = 8;

/// The cache identity of Classic's results (no restorer runs them).
const CLASSIC_IDENTITY: u64 = 0x2470_c1a5_51c0_0001;

/// The Model popup: Auto, the first [`MODELS_BEFORE_CLASSIC`] models, Classic, then
/// any model appended after it.
pub fn model_options() -> Vec<&'static str> {
    let mut v = vec!["Auto"];
    let split = MODELS_BEFORE_CLASSIC.min(MODELS.len());
    v.extend(MODELS.iter().take(split).map(|(_, l)| *l));
    v.push(CLASSIC.1);
    v.extend(MODELS.iter().skip(split).map(|(_, l)| *l));
    v
}

/// The Model popup's entries after Auto, by id, in its order (Effect Controls draws
/// the popup from this list; it agrees with [`model_options`], checked by a test).
pub const POPUP_IDS: &[&str] =
    &["compact", "public_realplksr", "bhi_realplksr", "animesharp4", "anisd_realplksr", "vhs2hd", "liveaction_span", "anisd_span", CLASSIC.0, "realviformer"];

/// The model id at Model popup index `i` (`None`: Auto; an index past the list:
/// [`FALLBACK_MODEL`]).
pub fn model_at(i: u32) -> Option<&'static str> {
    if i == 0 {
        return None;
    }
    if i == CLASSIC_INDEX {
        return Some(CLASSIC.0);
    }
    let k = i as usize - 1 - usize::from(i > CLASSIC_INDEX);
    Some(MODELS.get(k).map_or(FALLBACK_MODEL, |m| m.0))
}

/// Effect Controls shows Classic's controls only while Model is Classic
/// (`catalog::param_shown`).
pub fn shown(param: &str, e: &dyn Fn(&str) -> u32) -> bool {
    match param {
        "classicSharpness" | "classicAntiRing" => e("model") == CLASSIC_INDEX,
        _ => true,
    }
}

/// Classic's controls from an instance's parameters (0..100 → 0..1).
pub fn classic_opts(pr: &Params) -> upscale_classic::Opts {
    let unit = |id: &str, d: f32| {
        let v = pr.get(id).map_or(f64::from(d) * 100.0, |v| v.as_f64()) / 100.0;
        if v.is_finite() { v.clamp(0.0, 1.0) as f32 } else { d }
    };
    upscale_classic::Opts { sharpness: unit("classicSharpness", upscale_classic::DEFAULT_SHARPNESS), anti_ring: unit("classicAntiRing", 1.0) }
}

/// The model of a Model popup index past the list (a newer version's entry), and the worker's
/// default upscaler. no longer what Auto means without an installed upscaler: that
/// is Classic ([`auto_model_of`]).
pub const FALLBACK_MODEL: &str = "compact";

/// What Auto runs given the resolver's answer `r` (AI Engine ▸ Defaults ▸ Default
/// upscaler, else the first installed one): that upscaler while one is installed, else Classic
/// (no AI): no AI runtime (no answer), nothing installed, or Classic made the default. So Auto
/// never fails, and never stops an export, for lack of a model.
pub fn auto_model_of(r: Option<crate::ai_auto::Resolved>) -> String {
    match r {
        Some(r) if r.why != crate::ai_auto::Why::NothingInstalled => r.id,
        _ => CLASSIC.0.to_string(),
    }
}

/// The Model popup index of upscaler `id` (the inverse of [`model_at`]): Classic
/// at [`CLASSIC_INDEX`], a model of [`MODELS`] at its entry, anything else (Auto, an unknown or
/// retired id) at 0, Auto.
pub fn popup_index_of(id: &str) -> u32 {
    if id.eq_ignore_ascii_case(CLASSIC.0) {
        return CLASSIC_INDEX;
    }
    MODELS.iter().position(|(m, _)| m.eq_ignore_ascii_case(id)).map_or(0, |k| k as u32 + 1 + u32::from(k >= MODELS_BEFORE_CLASSIC))
}

/// Whether the GPU (`effectcraft-gpu`'s `upscale_classic`) declines an
/// instance with `pr`: a model (Auto meaning one included) and Show ▸ Compare render on the CPU.
pub fn gpu_declines(pr: &Params) -> bool {
    let s = settings(pr);
    s.compare || !s.is_classic()
}

/// Whether an instance's result depends on the layer time (`value` by spec id;
/// [`crate::instance_time_dependent`]): a temporal upscaler (RealViformer) reads its input at the
/// earlier frames of its chunk, so one input at two layer times gives two results. Auto counts by
/// the upscaler it runs now.
pub fn time_dependent(value: &dyn Fn(&str) -> Option<Value>) -> bool {
    let model = Settings { model: model_at(value("model").map_or(0, |v| v.as_enum())), factor: None, compare: false }.model_id();
    crate::ai_upscale_seq::is_temporal(&model)
}

/// Whether `id` is Classic (no AI)'s id.
pub fn is_classic_id(id: &str) -> bool {
    id == CLASSIC.0
}

/// The Scale popup's model factors, in its order (Auto follows them, [`SCALE_AUTO`]).
pub const FACTORS: &[u8] = &[2, 4];

/// The Scale popup: append only (saved instances store the index).
pub const SCALES: &[&str] = &["2×", "4×", "Auto"];

/// Scale ▸ Auto's index, the default of new instances.
pub const SCALE_AUTO: u32 = 2;

/// Placement ▸ Keep size. The buffer grows and `scale` / `offset` grow with it, so the layer
/// stays the same size on screen.
pub const PLACEMENT_KEEP: u32 = 0;

/// Placement ▸ Expand. Same buffer as Keep size, then the layer is drawn `draw_scale` times
/// larger about its anchor.
pub const PLACEMENT_EXPAND: u32 = 1;

/// The one line Effect Controls shows for Placement. It does not read the live scale.
pub const PLACEMENT_HINT: &str = "Keep size sharpens the layer in place. Expand draws it at the upscale factor (set Scale to 2× or 4×; Scale Auto only upscales when the layer is already scaled up).";

/// Hover text for Placement. Other parameters have none.
pub fn param_help(path: &str) -> Option<&'static str> {
    (path == "placement").then_some(PLACEMENT_HINT)
}

/// Effect Controls warning when Placement is Expand while Scale is Auto (which passes a 100% layer through).
pub fn warning(pr: &Params) -> Option<String> {
    (expands(pr) && settings(pr).factor.is_none()).then(|| "Placement: Expand needs Scale 2× or 4× (Scale Auto passes a 100% layer through).".to_string())
}

/// Expand when the instance's Placement is Expand. A missing property is Keep size.
pub fn expands(pr: &Params) -> bool {
    pr.e("placement") == PLACEMENT_EXPAND
}

/// The largest result side (the renderer's buffer limit, as `Buf::cover` keeps it; the worker
/// refuses larger frames too).
pub const MAX_SIDE: u32 = 16384;

/// The memory cache's budget (f16 entries: a 4K result is about 66 MB).
pub const CACHE_BYTES: usize = 1 << 30;

/// The version of the cache keys and of the disk entries' layout (moving it
/// orphans every older entry; the budget evicts them by age).
const CACHE_VERSION: u64 = 1;

pub fn specs() -> Vec<EffectSpec> {
    // Classic (no AI) at its fixed index.
    let models = model_options();
    vec![EffectSpec {
        id: ID,
        name: "AI Upscale",
        category: "AI",
        params: vec![
            p("model", "Model", Value::Enum(0), popup(&models)),
            // Auto appended, the default.
            p("scale", "Scale", Value::Enum(SCALE_AUTO), popup(SCALES)),
            p("show", "Show", Value::Enum(0), popup(&["Result", "Compare"])),
            // Classic's controls (shown only for it).
            p("classicSharpness", "Sharpness", num(f64::from(upscale_classic::DEFAULT_SHARPNESS) * 100.0), slider(0.0, 100.0, 0.0, 100.0, 1)),
            p("classicAntiRing", "Anti-ring", num(100.0), slider(0.0, 100.0, 0.0, 100.0, 1)),
            // Placement is stored by id. A missing property reads as Keep size (`Params::e` is 0).
            p("placement", "Placement", Value::Enum(PLACEMENT_KEEP), popup(&["Keep size", "Expand"])),
        ],
        render,
        gpu: false,
        float: true,
    }]
}

/// AI Upscale's settings from its parameters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Settings {
    /// The model chosen in the popup; `None` = Auto.
    pub model: Option<&'static str>,
    /// 2 or 4; `None` = Scale ▸ Auto.
    pub factor: Option<u8>,
    /// Show ▸ Compare.
    pub compare: bool,
}

impl Settings {
    /// The model that runs: the popup's, or what Auto resolves to now.
    pub fn model_id(&self) -> String {
        match self.model {
            Some(m) => m.to_string(),
            // Classic when no upscaler is installed.
            None => auto_model_of(crate::ai_auto::resolve(AutoKind::Upscale)),
        }
    }

    /// Model ▸ Classic (no AI). or Auto meaning it.
    pub fn is_classic(&self) -> bool {
        self.model == Some(CLASSIC.0) || (self.model.is_none() && self.model_id() == CLASSIC.0)
    }
}

/// [`Settings`] from an instance's parameters (an index past a list takes its first entry).
pub fn settings(pr: &Params) -> Settings {
    // Through the popup's layout (Classic at its fixed index).
    let model = model_at(pr.e("model"));
    let factor = match pr.e("scale") {
        SCALE_AUTO => None,
        i => Some(FACTORS.get(i as usize).copied().unwrap_or(2)),
    };
    Settings { model, factor, compare: pr.e("show") == 1 }
}

/// What one run makes: the model's factor and the result's size relative to the
/// input (`ratio` ≤ `factor`; smaller: the model's result resampled down to it).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Plan {
    pub factor: u8,
    pub ratio: f64,
}

/// A need rounded up to an eighth (rounding noise doesn't move it up a step: an
/// unscaled layer at a fractional position must stay at 1). The renderer folds this step of an
/// Auto layer into its cache key.
pub fn need_step(need: f64) -> f64 {
    if !need.is_finite() || need <= 0.0 {
        return 0.0;
    }
    (need * 8.0 - 1e-6).ceil() / 8.0
}

/// Scale ▸ Auto's plan for a `w × h` buffer that must cover `need` times its own
/// pixels (`None`: unknown, 2×). `None` back: nothing to cover, the layer passes through.
pub fn auto_plan(need: Option<f64>, w: u32, h: u32) -> Option<Plan> {
    let Some(need) = need.filter(|n| n.is_finite() && *n > 0.0) else {
        return Some(Plan { factor: 2, ratio: 2.0 });
    };
    let step = need_step(need);
    if step <= 1.0 {
        return None;
    }
    let fits = |f: u32| w.saturating_mul(f) <= MAX_SIDE && h.saturating_mul(f) <= MAX_SIDE;
    let factor: u8 = if step <= 2.0 || !fits(4) { 2 } else { 4 };
    Some(Plan { factor, ratio: step.min(f64::from(factor)) })
}

fn render(ctx: &EffectCtx, b: Buf) -> Buf {
    let r = restorer();
    upscale_with(r.as_deref(), ctx, b)
}

/// The effect with restorer `r` (the installed one in a render; tests hand theirs in), with the
/// process-wide caches.
pub(crate) fn upscale_with(r: Option<&dyn Restorer>, ctx: &EffectCtx, b: Buf) -> Buf {
    let disk = effectcraft_cachestore::store(Kind::Upscale);
    upscale_in(r, ctx, b, &Tiers { ram: ram(), disk: disk.as_deref() })
}

/// Where results are kept: memory, and the `upscale` disk kind (none without a
/// cache root).
pub(crate) struct Tiers<'a> {
    pub ram: &'a RamCache,
    pub disk: Option<&'a FileStore>,
}

pub(crate) fn upscale_in(r: Option<&dyn Restorer>, ctx: &EffectCtx, b: Buf, tiers: &Tiers) -> Buf {
    // An adjustment layer's result must stay the comp's size (the renderer drops another size):
    // nothing to upscale there.
    if b.img.is_empty() || ctx.adjustment {
        return b;
    }
    let s = settings(ctx.params);
    // Auto: what the layer needs where it's drawn largest; nothing passes through.
    let Some(plan) = plan_of(ctx, &s, b.img.width, b.img.height, b.scale) else { return b };
    // Classic needs no restorer and never fails. Auto too, when
    // no upscaler is installed.
    if s.is_classic() {
        return classic_in(ctx, b, plan, s.compare, tiers);
    }
    let failed = |why: String| {
        if let Some(h) = ctx.env.host {
            h.ai_step_failed(&why);
        }
    };
    let Some(r) = r else {
        failed("AI Upscale: the AI runtime isn't set up (Help ▸ AI Add-ons)".to_string());
        return b;
    };
    if crate::ai_draft_skip(ctx, r.on_draft()) {
        return b;
    }
    let model = s.model_id();
    let f = u32::from(plan.factor);
    let (w, h) = (b.img.width.saturating_mul(f), b.img.height.saturating_mul(f));
    if w > MAX_SIDE || h > MAX_SIDE {
        failed(format!("AI Upscale: {model} {}× would make a {w}×{h} layer, larger than {MAX_SIDE} pixels", plan.factor));
        return b;
    }
    let d = digest(&b.img);
    // A temporal upscaler's result is keyed by its chunk (every frame it depends on).
    let chunk = crate::ai_upscale_seq::is_temporal(&model).then(|| crate::ai_upscale_seq::chunk_of(ctx, &b, d));
    let d = chunk.as_ref().map_or(d, |c| c.tag());
    let ram_key = entry_key(r.identity(), &model, plan, d);
    let disk_key = |r: &dyn Restorer| r.store_identity().map(|i| entry_key(i, &model, plan, d));
    let hit = tiers.ram.get(ram_key).and_then(|e| e.image()).or_else(|| {
        let disk = tiers.disk?;
        let e = read_entry(disk, disk_key(r)?)?;
        let img = e.image()?;
        tiers.ram.put(ram_key, Arc::new(e));
        Some(img)
    });
    let out = match hit {
        Some(img) => img,
        None => match crate::ai_upscale_seq::run(r, &model, plan.factor, &b.img, chunk.as_ref()) {
            Some(out) if out.width == w && out.height == h => {
                let mut out = if plan.ratio < f64::from(plan.factor) { shrink(&out, plan.ratio / f64::from(plan.factor), &b.img, plan.ratio) } else { out };
                let e = Entry::of_and_round(&mut out);
                // The worker's identity may be known only now (its first request said hello).
                if let (Some(disk), Some(k)) = (tiers.disk, disk_key(r)) {
                    write_entry(disk, k, &e);
                }
                tiers.ram.put(ram_key, Arc::new(e));
                out
            }
            // The same size: every step was skipped (the processor's "not upscaled").
            Some(out) if out.width == b.img.width && out.height == b.img.height => {
                failed(format!("AI Upscale: {model} did not run (Help ▸ AI Add-ons)"));
                return b;
            }
            Some(out) => {
                failed(format!("AI Upscale: {model} answered {}×{} for {w}×{h}", out.width, out.height));
                return b;
            }
            None => {
                failed(format!("AI Upscale: {model} not installed or not running (Help ▸ AI Add-ons)"));
                return b;
            }
        },
    };
    let img = if s.compare { compare_into(&b.img, out, plan.ratio) } else { out };
    grown(&b, img, plan.ratio, expands(ctx.params))
}

/// Model ▸ Classic: `b` upscaled by the plan's ratio (the largest that fits
/// [`MAX_SIDE`] when it wouldn't; ≤ 1: passed through), from the memory cache when it has it.
fn classic_in(ctx: &EffectCtx, b: Buf, plan: Plan, compare_halves: bool, tiers: &Tiers) -> Buf {
    let o = classic_opts(ctx.params);
    let Some((ratio, w, h)) = classic_fit(b.img.width, b.img.height, plan.ratio) else { return b };
    let model = format!("{}/v{}/s{}/r{}", CLASSIC.0, upscale_classic::VERSION, o.sharpness.to_bits(), o.anti_ring.to_bits());
    let key = entry_key(CLASSIC_IDENTITY, &model, Plan { factor: plan.factor, ratio }, digest(&b.img));
    let out = match tiers.ram.get(key).and_then(|e| e.image()) {
        Some(img) => img,
        None => {
            let mut out = upscale_classic::upscale(&b.img, w, h, ratio, &o);
            let e = Entry::of_and_round(&mut out);
            tiers.ram.put(key, Arc::new(e));
            out
        }
    };
    let img = if compare_halves { compare_into(&b.img, out, ratio) } else { out };
    grown(&b, img, ratio, expands(ctx.params))
}

/// The upscaled buffer. `scale` and `offset` always grow by `k`. Expand also multiplies
/// `draw_scale` by `k`; Keep size leaves it.
fn grown(b: &Buf, img: Image, k: f64, expand: bool) -> Buf {
    Buf { img, offset: [b.offset[0] * k, b.offset[1] * k], scale: b.scale * k, draw_scale: if expand { b.draw_scale * k } else { b.draw_scale } }
}

/// The plan of instance settings `s` for a `w × h` buffer at `scale`: the Scale
/// popup's factor, or Auto's need ([`auto_plan`]; `None`: nothing to cover, pass through).
fn plan_of(ctx: &EffectCtx, s: &Settings, w: u32, h: u32, scale: f64) -> Option<Plan> {
    match s.factor {
        Some(f) => Some(Plan { factor: f, ratio: f64::from(f) }),
        None => {
            let need = ctx.env.host.and_then(|h| h.output_scale()).filter(|_| scale > 0.0).map(|o| o / scale);
            auto_plan(need, w, h)
        }
    }
}

/// Classic's ratio for a `w × h` buffer and a plan's `ratio` (the largest that
/// fits [`MAX_SIDE`] when it wouldn't), with the result's size; `None`: ≤ 1, pass through.
fn classic_fit(w: u32, h: u32, ratio: f64) -> Option<(f64, u32, u32)> {
    let fit = f64::from(MAX_SIDE) / f64::from(w.max(h).max(1));
    let ratio = ratio.min(fit);
    if !(ratio.is_finite() && ratio > 1.0) {
        return None;
    }
    let side = |n: u32| ((f64::from(n) * ratio - 1e-9).ceil().max(1.0)) as u32;
    Some((ratio, side(w), side(h)))
}

/// One Classic run, as the CPU makes it ([`classic_run`]; the GPU kernels follow it).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClassicRun {
    /// Result pixels per input pixel (the result's scale and offset × this).
    pub ratio: f64,
    /// The result's size.
    pub width: u32,
    pub height: u32,
    pub opts: upscale_classic::Opts,
    /// Show ▸ Compare.
    pub compare: bool,
}

/// What an AI Upscale instance does with a `w × h` buffer at `scale`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Classic {
    /// It runs a model (the restorer, on the CPU path).
    Model,
    /// The buffer passes through (an adjustment layer, nothing to cover, an empty buffer).
    PassThrough,
    /// Classic (no AI), explicitly or as Auto's fallback.
    Run(ClassicRun),
}

/// Parameters for running Classic (no AI) at `factor` (2 or 4) with Keep size and default look.
pub fn classic_params(factor: u8) -> Params {
    let mut values = HashMap::new();
    values.insert("model".into(), Value::Enum(CLASSIC_INDEX));
    values.insert("scale".into(), Value::Enum(if factor == 4 { 1 } else { 0 }));
    values.insert("show".into(), Value::Enum(0));
    values.insert("placement".into(), Value::Enum(PLACEMENT_KEEP));
    Params { values }
}

/// [`Classic`] for instance `ctx` on a `w × h` buffer at `scale`: the CPU render's
/// own decisions (Auto's plan and fallback, the [`MAX_SIDE`] fit), shared with the GPU kernels.
pub fn classic_run(ctx: &EffectCtx, w: u32, h: u32, scale: f64) -> Classic {
    if w == 0 || h == 0 || ctx.adjustment {
        return Classic::PassThrough;
    }
    let s = settings(ctx.params);
    if !s.is_classic() {
        return Classic::Model;
    }
    let Some(plan) = plan_of(ctx, &s, w, h, scale) else { return Classic::PassThrough };
    match classic_fit(w, h, plan.ratio) {
        Some((ratio, width, height)) => Classic::Run(ClassicRun { ratio, width, height, opts: classic_opts(ctx.params), compare: s.compare }),
        None => Classic::PassThrough,
    }
}

/// The size of `input` × `ratio` (a partly covered last row or column counts).
fn sized(input: &Image, ratio: f64) -> (u32, u32) {
    let side = |n: u32| ((f64::from(n) * ratio - 1e-9).ceil().max(1.0)) as u32;
    (side(input.width), side(input.height))
}

/// The model's result `out` resampled by `k` (< 1; bilinear with a box pre-filter)
/// to `input` × `ratio`: result pixel `x` is model pixel `x / k`, so the layer's points keep their
/// place exactly (`Buf::scale` × `ratio`).
fn shrink(out: &Image, k: f64, input: &Image, ratio: f64) -> Image {
    let (w, h) = sized(input, ratio);
    let mut img = Image::new(w, h);
    composite_warp(&mut img, out, &Mat3::scale(vec2(k, k)), &WarpOpts::default());
    img
}

/// Show ▸ Compare: `out` (`ratio ×` `input`) with its left half replaced by `input` resampled
/// bilinearly and a 1-pixel white line at the middle column.
pub fn compare(input: &Image, out: &Image, ratio: f64) -> Image {
    compare_into(input, out.clone(), ratio)
}

/// In-place [`compare`] mutating the left half + divider of `out` directly.
fn compare_into(input: &Image, mut out: Image, ratio: f64) -> Image {
    let mid = out.width / 2;
    let end = mid.min(out.width.saturating_sub(1));
    let w = out.width as usize;
    let k = if ratio > 0.0 { ratio } else { 1.0 };
    if w > 0 {
        out.data.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
            let fy = (f64::from(y as u32) + 0.5) / k;
            for x in 0..=end {
                row[x as usize] = if x == mid { [1.0; 4] } else { input.sample_bilinear_clamped((f64::from(x) + 0.5) / k, fy) };
            }
        });
    }
    out
}

// ---------------------------------------------------------------- the caches

/// The key of a result: the restorer's (store) identity, the resolved model, the plan and the
/// input's digest. FNV-1a 128 ([`KeyHasher`]): the same in every process and build.
pub(crate) fn entry_key(identity: u64, model: &str, plan: Plan, digest: u64) -> Key {
    let mut h = KeyHasher::new();
    h.write_str(ID);
    h.write_u64(CACHE_VERSION);
    h.write_u64(identity);
    h.write_str(model);
    h.write_u64(u64::from(plan.factor));
    h.write_u64(plan.ratio.to_bits());
    h.write_u64(digest);
    h.finish()
}

/// A result as f16 samples (RGBA, premultiplied, little-endian).
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Entry {
    pub width: u32,
    pub height: u32,
    pub samples: Vec<u8>,
}

impl Entry {
    #[cfg(test)]
    pub fn of(img: &Image) -> Entry {
        const CHUNK_PX: usize = 16_384;
        let mut samples = vec![0u8; img.data.len() * 8];
        img.data.par_chunks(CHUNK_PX).zip(samples.par_chunks_mut(CHUNK_PX * 8)).for_each(|(px, dst)| {
            let _ = effectcraft_cachestore::quant::f16_encode_into(px.as_flattened(), dst);
        });
        Entry { width: img.width, height: img.height, samples }
    }

    /// Encode `img` to f16 while rounding `img` in place to the encoded f16 values.
    pub fn of_and_round(img: &mut Image) -> Entry {
        const CHUNK_PX: usize = 16_384;
        let mut samples = vec![0u8; img.data.len() * 8];
        img.data.par_chunks_mut(CHUNK_PX).zip(samples.par_chunks_mut(CHUNK_PX * 8)).for_each(|(px, dst)| {
            let _ = effectcraft_cachestore::quant::f16_encode_round_into(px.as_flattened_mut(), dst);
        });
        Entry { width: img.width, height: img.height, samples }
    }

    /// The image (`None` when the samples don't fill `width × height`).
    pub fn image(&self) -> Option<Image> {
        const CHUNK_PX: usize = 16_384;
        let n = (self.width as usize).checked_mul(self.height as usize)?;
        if self.samples.len() != n.checked_mul(8)? {
            return None;
        }
        let mut img = Image::new(self.width, self.height);
        img.data.par_chunks_mut(CHUNK_PX).zip(self.samples.par_chunks(CHUNK_PX * 8)).for_each(|(px, src)| {
            let _ = effectcraft_cachestore::quant::f16_decode_into(src, px.as_flattened_mut());
        });
        Some(img)
    }

    fn bytes(&self) -> usize {
        self.samples.len()
    }

    /// The disk payload: version, width, height (u32, little-endian), then the samples.
    fn payload(&self) -> Vec<u8> {
        let mut v = Vec::with_capacity(12 + self.samples.len());
        v.extend_from_slice(&(CACHE_VERSION as u32).to_le_bytes());
        v.extend_from_slice(&self.width.to_le_bytes());
        v.extend_from_slice(&self.height.to_le_bytes());
        v.extend_from_slice(&self.samples);
        v
    }

    fn from_payload(raw: &[u8]) -> Option<Entry> {
        let word = |i: usize| raw.get(i..i + 4).and_then(|b| b.try_into().ok()).map(u32::from_le_bytes);
        if u64::from(word(0)?) != CACHE_VERSION {
            return None;
        }
        let e = Entry { width: word(4)?, height: word(8)?, samples: raw.get(12..)?.to_vec() };
        let n = (e.width as usize).checked_mul(e.height as usize)?.checked_mul(8)?;
        (e.samples.len() == n).then_some(e)
    }
}

/// An entry from the disk tier (`None`: missing, damaged or of another layout; a damaged file is
/// deleted by the store, one of another layout here).
fn read_entry(disk: &FileStore, key: Key) -> Option<Entry> {
    let raw = disk.get(key)?;
    let e = Entry::from_payload(&raw);
    if e.is_none() {
        log::warn!("AI Upscale: unreadable cache entry removed: {}", disk.path(key).display());
        disk.remove(key);
    }
    e
}

fn write_entry(disk: &FileStore, key: Key, e: &Entry) {
    let codec = Codec::for_precision(Kind::Upscale.info().precision);
    if let Stored::Skipped(why) = disk.put(key, codec, &e.payload()) {
        log::debug!("AI Upscale: result not kept on disk ({why:?})");
    }
}

/// The memory tier: least recently used entries go first once the budget is passed; an entry
/// over a quarter of it is never kept.
pub(crate) struct RamCache {
    budget: usize,
    inner: Mutex<Ram>,
}

#[derive(Default)]
struct Ram {
    map: HashMap<Key, Arc<Entry>>,
    order: VecDeque<Key>,
    bytes: usize,
}

impl RamCache {
    pub fn new(budget: usize) -> RamCache {
        RamCache { budget, inner: Mutex::new(Ram::default()) }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Ram> {
        self.inner.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub fn get(&self, key: Key) -> Option<Arc<Entry>> {
        let mut c = self.lock();
        let e = c.map.get(&key).cloned()?;
        c.order.retain(|k| *k != key);
        c.order.push_back(key);
        Some(e)
    }

    pub fn put(&self, key: Key, e: Arc<Entry>) {
        let n = e.bytes();
        if n > self.budget / 4 {
            return;
        }
        let mut c = self.lock();
        if let Some(old) = c.map.insert(key, e) {
            c.bytes = c.bytes.saturating_sub(old.bytes());
            c.order.retain(|k| *k != key);
        }
        c.bytes += n;
        c.order.push_back(key);
        while c.bytes > self.budget {
            let Some(k) = c.order.pop_front() else { break };
            if let Some(old) = c.map.remove(&k) {
                c.bytes = c.bytes.saturating_sub(old.bytes());
            }
        }
    }

    #[cfg(test)]
    pub fn contains(&self, key: Key) -> bool {
        self.lock().map.contains_key(&key)
    }

    pub fn clear(&self) {
        let mut c = self.lock();
        c.map.clear();
        c.order.clear();
        c.bytes = 0;
    }
}

fn ram() -> &'static RamCache {
    static C: OnceLock<RamCache> = OnceLock::new();
    C.get_or_init(|| RamCache::new(CACHE_BYTES))
}

/// Drop every upscaled frame kept in memory (Edit ▸ Purge; the disk tier is
/// purged with the other AI caches).
pub fn purge() {
    ram().clear();
}

#[cfg(test)]
#[path = "ai_upscale_tests.rs"]
mod tests;
