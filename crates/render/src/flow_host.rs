//! Flow Retime's host frame access.
//!
//! - [`footage_inbetween`] and [`comp_inbetween`]: the one AI in-between code path. Frame
//!   Blending ▸ AI (`Renderer::footage_frame_raw` and the precomp branch of `Renderer::source`)
//!   and Flow Retime's Neural mode ([`ai_inbetween`]) both go through it, so a frame made by one
//!   is the other's cache hit: stash, blend cache, the scene-cut guard's neighbours, the cache
//!   insert and Protected Regions.
//! - [`SourceAt`]: a source position forced for one render of one layer (`Renderer::source_at`):
//!   a (virtual) source frame, or an AI in-between of two. Everything after the decode (footage
//!   AI Processing, interpretation, colour, masks, effects) is the normal path; the layer input's
//!   cache key folds the forced position in ([`forced_key`]).
//! - The effect host's [`source_position`], [`self_frame`] and [`ai_inbetween`]
//!   (`effectcraft_effects::EffectHost`).

use std::hash::{Hash, Hasher};
use std::sync::Arc;

use effectcraft_effects::Buf;
use effectcraft_effects::flow_retime::{InbetweenOpts, SourcePos};
use effectcraft_project::{Comp, FieldOrder, Footage, FootageKind, ItemId, ItemKind, Layer, LayerId, LayerSource};
use effectcraft_time::Tick;

use crate::ai::{self, InterpOpts};
use crate::{EvalCtx, FloatCurve, FxHost, Image, RenderOpts, Renderer};

/// The options Frame Blending ▸ AI asks with (the AI Engine's model and cut guard).
pub(crate) static DEFAULT_OPTS: InterpOpts = InterpOpts { model: None, cut_guard: None, flow: None };

/// A source position forced for one render (`Renderer::source_at`).
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum SourceAt {
    /// (Virtual) source frame `k`: through the duplicate-frame map, no frame blending.
    Frame(i64),
    /// The AI in-between `w` of the way from (virtual) frame `a` to `b` ([`footage_inbetween`]),
    /// the nearer frame when it fails. `near`: the cut guard's neighbours (`None`: `a − 1`,
    /// `b + 1`).
    Pair { a: i64, b: i64, w: f32, opts: InterpOpts, near: [Option<i64>; 2] },
}

/// [`SourceAt`] for one layer: nested renders (a precomp's own layers, other layers an effect
/// reads, the protect mask) never see it.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Forced {
    pub layer: LayerId,
    pub at: SourceAt,
}

impl Forced {
    /// What the forced position adds to a cache key.
    fn key(&self) -> u64 {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        (0x00f1_0e46_u64, self.layer).hash(&mut h);
        match &self.at {
            SourceAt::Frame(k) => (0u8, *k).hash(&mut h),
            SourceAt::Pair { a, b, w, opts, near } => (1u8, *a, *b, w.to_bits(), opts, near).hash(&mut h),
        }
        h.finish()
    }
}

/// The position `r` forces on `layer`, if any.
pub(crate) fn forced<'a>(r: &Renderer<'a>, layer: &Layer) -> Option<&'a SourceAt> {
    r.source_at.filter(|s| s.layer == layer.id).map(|s| &s.at)
}

/// `Renderer::layer_input`'s key while a position is forced on `layer`: never the plain key.
pub(crate) fn forced_key(r: &Renderer, layer: &Layer, key: Option<u64>) -> Option<u64> {
    match r.source_at.filter(|s| s.layer == layer.id) {
        Some(s) => key.map(|k| crate::cache::derive(k, s.key())),
        None => key,
    }
}

/// One AI in-between request: (virtual) frames `a` → `b`, weight `w` (already rounded, see
/// [`crate::ai_weight`]), the cut guard's neighbours and the options.
pub(crate) struct PairReq<'o> {
    pub a: i64,
    pub b: i64,
    pub w: f64,
    pub near: [Option<i64>; 2],
    pub opts: &'o InterpOpts,
}

impl PairReq<'static> {
    /// What Frame Blending ▸ AI asks at virtual frame `i` and weight `w`.
    pub(crate) fn frame_blend(i: i64, w: f64) -> PairReq<'static> {
        PairReq { a: i, b: i.saturating_add(1), w, near: [None, None], opts: &DEFAULT_OPTS }
    }
}

/// What [`footage_inbetween`] made.
pub(crate) enum Inbetween {
    /// The in-between (protected regions applied).
    Made(Arc<Image>),
    /// The model failed: the two source frames, for the caller to hold the nearer one, uncached
    /// (the next render tries the model again; `ai::note_failure` was called by the
    /// interpolator).
    Failed { a: Arc<Image>, b: Arc<Image> },
}

/// File frame of virtual frame `k` of `f` (after duplicate removal).
fn real_frame(f: &Footage, k: i64) -> i64 {
    let dedup = f.dedup.as_ref().filter(|d| !d.kept.is_empty() && matches!(f.kind, FootageKind::Video | FootageKind::Sequence));
    dedup.map_or(k, |d| d.real_frame(k, f.loop_count))
}

/// The frame-blend cache key of an AI in-between of file frames `ia`, `ib` with `opts`:
/// `blend_key`'s for the AI Engine's options, so the frames Frame Blending ▸ AI cached keep their
/// keys; with other options that change the interpolator's output, a key of their own.
pub(crate) fn ai_key(item: ItemId, ia: i64, ib: i64, w: f64, f: &Footage, float: FloatCurve, opts: &InterpOpts) -> u64 {
    let key = crate::blend_key(item, ia, ib, w, effectcraft_project::FrameBlend::Ai, f, float);
    let with = ai::identity_with(opts);
    if with == ai::identity() { key } else { crate::cache::derive(key, with) }
}

/// The AI in-between of `req` of footage `f` (item `item`, the proxy when one is used) as
/// `layer` shows it: from the effect's prefetch stash or the blend cache, else decoded and asked
/// of the interpolator (with the frames on each side for the scene-cut guard) and cached;
/// Protected Regions applied after the cache (which keeps the plain in-between). `None`: a
/// source frame couldn't be decoded.
pub(crate) fn footage_inbetween(r: &Renderer, ctx: &EvalCtx, layer: &Layer, item: ItemId, f: &Footage, req: &PairReq, float: FloatCurve) -> Option<Inbetween> {
    let (ia, ib, w) = (real_frame(f, req.a), real_frame(f, req.b), req.w);
    let key = r.cache.map(|_| ai_key(item, ia, ib, w, f, float, req.opts));
    // AI frames protect the regions of the layer's protect mask (after the blend
    // cache, which keeps the plain in-between).
    let decode = |i: i64| r.read(|| r.footage.frame_with(item, f, f.frame_rate.tick_of(i), None, float));
    let protect = |img: Image| {
        if crate::ai_protect::mask_layer(ctx, layer).is_some() { r.ai_protected(ctx, layer, img, (ia, ib, w), &decode) } else { img }
    };
    // An in-between prefetched for this effect's samples comes first.
    let stashed = r.ai_stash.zip(key).and_then(|(s, k)| s.lock().ok()?.get(&k).cloned()).inspect(|(_, files)| r.note_files(files));
    if let Some((b, _)) = stashed.or_else(|| r.cached(key)) {
        return Some(Inbetween::Made(Arc::new(protect(b.img.clone()))));
    }
    // What the pair reads (its frames, the cut guard's) are the in-between's files.
    let (made, files) = r.recorded(key, |r| {
        let decode = |i: i64| r.read(|| r.footage.frame_with(item, f, f.frame_rate.tick_of(i), None, float));
        let (Some(a), Some(b)) = (decode(ia), decode(ib)) else { return None };
        let pair = crate::ai_pair_id(item, ia, ib, f);
        // An id per source frame (consecutive pairs share one).
        let frame_id = |i: i64| crate::ai_frame_id(item, i, f);
        // The frames on each side, for the scene-cut guard.
        let [before_k, after_k] = near_frames(req.a, req.b, req.near);
        let (before, after) = (|| side_frame(item, f, [ia, ib], before_k, &decode), || side_frame(item, f, [ia, ib], after_k, &decode));
        let near = ai::Near { before: &before, after: &after };
        let made = ai::interpolator().and_then(|ip| ip.interpolate_with(pair, [frame_id(ia), frame_id(ib)], &a, &b, w as f32, Some(&near), req.opts));
        Some((made, a, b))
    });
    let (made, a, b) = made?;
    let Some(img) = made else { return Some(Inbetween::Failed { a, b }) };
    let _kept = r.keep_kept(key, Arc::new(Buf { img: img.clone(), offset: [0.0; 2], scale: 1.0, draw_scale: 1.0 }), &files);
    Some(Inbetween::Made(Arc::new(protect(img))))
}

/// The (virtual) frames the scene-cut guard compares pair `a` → `b` with: `near`'s,
/// else `a − 1` and `b + 1` ([`footage_inbetween`]'s request and [`ai_cut`]'s judgement).
fn near_frames(a: i64, b: i64, near: [Option<i64>; 2]) -> [i64; 2] {
    [near[0].unwrap_or(a.saturating_sub(1)), near[1].unwrap_or(b.saturating_add(1))]
}

/// The scene-cut guard's neighbour (virtual) frame `k` of the pair of file frames
/// `pair` of footage `f` (item `item`), decoded by `decode` with its AI frame id; none when it is
/// one of the pair's own file frames.
fn side_frame(item: ItemId, f: &Footage, pair: [i64; 2], k: i64, decode: &dyn Fn(i64) -> Option<Arc<Image>>) -> ai::NearFrame {
    let fr = real_frame(f, k);
    if pair.contains(&fr) {
        return None;
    }
    decode(fr).map(|img| (crate::ai_frame_id(item, fr, f), img))
}

/// A precomp's AI in-between of two nested comp frames (no pair id, cut guard or cache: the
/// nested frames have no stable identity). `None`: no interpolator, or it failed.
pub(crate) fn comp_inbetween(a: &Image, b: &Image, w: f32, opts: &InterpOpts) -> Option<Image> {
    ai::interpolator()?.interpolate_with(0, [0, 0], a, b, w, None, opts)
}

/// What a forced position shows once holds are resolved: a frame, or a true in-between.
enum Shown<'o> {
    Frame(i64),
    Pair(PairReq<'o>),
}

/// [`Shown`] of `at`; `real` maps a virtual frame to the frame decoded (a weight of 0 or 1, or
/// two virtual frames showing one drawing, is that frame).
fn shown(at: &SourceAt, real: impl Fn(i64) -> i64) -> Shown<'_> {
    match at {
        SourceAt::Frame(k) => Shown::Frame(*k),
        SourceAt::Pair { a, b, w, opts, near } => {
            let w = f64::from(*w);
            if w <= 1e-6 || real(*a) == real(*b) {
                Shown::Frame(*a)
            } else if w >= 1.0 - 1e-6 {
                Shown::Frame(*b)
            } else {
                Shown::Pair(PairReq { a: *a, b: *b, w, near: *near, opts })
            }
        }
    }
}

/// Footage whose frames Flow Retime can address: video or a sequence, fields not separated.
fn plays_frames(f: &Footage) -> bool {
    matches!(f.kind, FootageKind::Video | FootageKind::Sequence) && f.fields == FieldOrder::Off
}

/// `Renderer::source` with a position forced on `layer`: the footage branch (the proxy when one
/// is used, AI Processing, interpretation, colour) or the precomp branch (composition proxy,
/// Essential Properties overrides, Preserve Resolution) at that position.
pub(crate) fn forced_source(r: &Renderer, ctx: &EvalCtx, layer: &Layer, at: &SourceAt) -> Option<Buf> {
    match &layer.source {
        LayerSource::Footage { item } => {
            let ItemKind::Footage(f) = &r.project.item(*item)?.kind else { return None };
            let proxy = r.proxy_for(*item);
            let pf = proxy.unwrap_or(f);
            if !f.has_video || !plays_frames(pf) {
                return None;
            }
            let float = r.pipe.float_curve(pf);
            let plan = r.ai_plan(*item, pf, raw_id_at(r, ctx, layer, pf, at), float);
            // As `Renderer::footage_frame`: interpretation and AI processing run on the full frame.
            let size = r.reduced_size(f.width, f.height).filter(|_| proxy.is_none() && !(pf.invert_alpha || pf.linear_light_applies()) && plan.is_none());
            let img = match r.ai_cached(&plan) {
                Some(hit) => hit,
                None => {
                    // The frame's reads are the processed frame's files.
                    let (raw, files) = r.recorded(plan.as_ref().and_then(|p| p.key), |r| raw_at(r, &r.with_reads(ctx), layer, *item, pf, at, size, float));
                    let (img, cacheable) = raw?;
                    let plan = if cacheable { plan } else { plan.map(|p| crate::AiPlan { key: None, ..p }) };
                    r.ai_run(&plan, img, &files)
                }
            };
            let img =
                if pf.invert_alpha || pf.linear_light_applies() { Arc::new(crate::interpret_pixels(&img, pf, r.pipe.linear_footage_space(pf))) } else { img };
            Some(r.footage_buf_arc(img, pf, f.width, f.height, false))
        }
        LayerSource::Comp { item } => forced_comp(r, ctx, layer, *item, at),
        _ => None,
    }
}

/// [`crate::raw_id`] of what a forced position shows of `f` (Frame Blending ▸ AI's id for the
/// same in-between with the AI Engine's options, so processed frames are shared).
fn raw_id_at(r: &Renderer, ctx: &EvalCtx, layer: &Layer, f: &Footage, at: &SourceAt) -> u64 {
    match shown(at, |k| real_frame(f, k)) {
        Shown::Frame(k) => crate::raw_id(0, real_frame(f, k), 0, 0.0),
        Shown::Pair(req) => {
            let by = (ai::identity_with(req.opts) ^ crate::AI_WEIGHT_TAG).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            let protect = crate::ai_protect::protect_key(ctx, layer, r.opts.scale, r.opts.draft).unwrap_or(0);
            crate::raw_id(2, real_frame(f, req.a), real_frame(f, req.b), req.w) ^ by ^ protect.rotate_left(17)
        }
    }
}

/// The frame of `f` a forced position shows, and whether it may be cached (`false`: a failed
/// in-between holding the nearer frame).
#[allow(clippy::too_many_arguments)]
fn raw_at(
    r: &Renderer,
    ctx: &EvalCtx,
    layer: &Layer,
    item: ItemId,
    f: &Footage,
    at: &SourceAt,
    size: Option<(u32, u32)>,
    float: FloatCurve,
) -> Option<(Arc<Image>, bool)> {
    let frame = |k: i64| r.read(|| r.footage.frame_with(item, f, f.frame_rate.tick_of(real_frame(f, k)), size, float));
    match shown(at, |k| real_frame(f, k)) {
        Shown::Frame(k) => frame(k).map(|img| (img, true)),
        Shown::Pair(req) => {
            let nearer = if req.w < 0.5 { req.a } else { req.b };
            match footage_inbetween(r, ctx, layer, item, f, &req, float) {
                Some(Inbetween::Made(img)) => Some((img, true)),
                Some(Inbetween::Failed { a, b }) => Some((if req.w < 0.5 { a } else { b }, false)),
                None => frame(nearer).map(|img| (img, false)),
            }
        }
    }
}

/// [`comp_inbetween`] of nested frames `fa`, `fb`, the nearer one when it fails.
fn between(fa: Image, fb: Image, req: &PairReq) -> Image {
    comp_inbetween(&fa, &fb, req.w as f32, req.opts).unwrap_or(if req.w < 0.5 { fa } else { fb })
}

/// The precomp branch of `Renderer::source` at a forced nested frame or in-between.
fn forced_comp(r: &Renderer, ctx: &EvalCtx, layer: &Layer, item: ItemId, at: &SourceAt) -> Option<Buf> {
    if r.project.comp_contains(item, ctx.comp_id) {
        return None;
    }
    let nc = r.project.comp(item)?;
    // A composition proxy stands in for the comp.
    if let Some(pf) = r.proxy_for(item) {
        let decode = |k: i64| r.read(|| r.footage.frame_with(item, pf, nc.frame_rate.tick_of(k), None, r.pipe.float_encoding_of(pf))).map(|i| (*i).clone());
        let img = match shown(at, |k| k) {
            Shown::Frame(k) => decode(k)?,
            Shown::Pair(req) => between(decode(req.a)?, decode(req.b)?, &req),
        };
        return Some(r.footage_buf_arc(Arc::new(img), pf, nc.width, nc.height, false));
    }
    let ov = crate::essential_overrides(ctx, layer);
    let tmp = if ov.is_empty() { None } else { effectcraft_project::essential::with_overrides(r.project, item, &ov) };
    let s = r.opts.scale;
    let bs = if s < 1.0 && nc.preserve_resolution { 1.0 } else { s };
    let base = r.nested_through(layer);
    let base = Renderer { opts: RenderOpts { scale: bs, ..base.opts }, ..base };
    let sub = match &tmp {
        Some(p) => Renderer { project: p, ..base },
        None => base,
    };
    let frame = |k: i64| sub.comp_frame(item, nc.frame_rate.tick_of(k));
    let img = match shown(at, |k| k) {
        Shown::Frame(k) => frame(k),
        Shown::Pair(req) => between(frame(req.a), frame(req.b), &req),
    };
    Some(Buf { img, offset: [0.0; 2], scale: bs, draw_scale: 1.0 })
}

// ---------------------------------------------------------------- the effect host's side

/// What Flow Retime can address of a layer: its footage (and the footage decoded: the proxy when
/// one is used) or its precomp.
enum Src<'a> {
    Footage { item: ItemId, pf: &'a Footage },
    Comp { item: ItemId, nc: &'a Comp },
}

/// [`Src`] of `layer` in `ctx`'s comp: `None` for solids, text, shapes, adjustment layers,
/// stills, separated fields, a recursive precomp.
fn src<'a>(r: &Renderer<'a>, ctx: &EvalCtx, layer: &Layer) -> Option<Src<'a>> {
    if layer.switches.adjustment {
        return None;
    }
    match &layer.source {
        LayerSource::Footage { item } => {
            let ItemKind::Footage(f) = &r.project.item(*item)?.kind else { return None };
            let pf = r.proxy_for(*item).unwrap_or(f);
            (f.has_video && plays_frames(pf)).then_some(Src::Footage { item: *item, pf })
        }
        LayerSource::Comp { item } if !r.project.comp_contains(*item, ctx.comp_id) => r.project.comp(*item).map(|nc| Src::Comp { item: *item, nc }),
        _ => None,
    }
}

/// `layer`'s input is replaced by Flow Retime's own frames: its first enabled
/// effect is a Flow Retime that has frames to read ([`src`]'s cases, judged without a proxy), so
/// the Frame Blending the input would be made with (a model or flow run for frames nobody sees) is
/// skipped (`frame_blend_mode`). Pixels don't change.
pub(crate) fn replaces_input(ctx: &EvalCtx, layer: &Layer) -> bool {
    if !layer.switches.effects || layer.switches.adjustment {
        return false;
    }
    let first = layer.effects().and_then(|fx| fx.groups().find(|g| g.enabled));
    if !first.is_some_and(|g| g.match_id == effectcraft_effects::flow_retime::ID) {
        return false;
    }
    match &layer.source {
        LayerSource::Footage { item } => {
            matches!(ctx.project.item(*item).map(|i| &i.kind), Some(ItemKind::Footage(f)) if f.has_video && plays_frames(f))
        }
        LayerSource::Comp { item } => !ctx.project.comp_contains(*item, ctx.comp_id) && ctx.project.comp(*item).is_some(),
        _ => false,
    }
}

/// Virtual frames of `f`: the duplicate-frame map's kept drawings, else the file's frames
/// (times its loops).
pub(crate) fn virtual_frames(f: &Footage) -> i64 {
    let n = match f.dedup.as_ref().filter(|d| !d.kept.is_empty()) {
        Some(d) => i64::try_from(d.kept.len()).unwrap_or(i64::MAX),
        None => crate::ai_fx_host::file_frames(f),
    };
    n.saturating_mul(i64::from(f.loop_count.max(1)))
}

/// [`SourcePos::id`] of footage `f` (item `item`): the item and the file identity (path, size
/// and time, interpretation, working space).
pub(crate) fn footage_id(r: &Renderer, item: ItemId, f: &Footage) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    (0x00f1_0e1d_u64, item, crate::ai_fx_host::footage_source(r, f)).hash(&mut h);
    h.finish()
}

/// [`effectcraft_effects::EffectHost::source_position`].
pub(crate) fn source_position(r: &Renderer, ctx: &EvalCtx, layer: &Layer, layer_time: f64) -> Option<SourcePos> {
    if !layer_time.is_finite() {
        return None;
    }
    let c = ctx.at(layer.comp_time(Tick::from_seconds_f64(layer_time)));
    match src(r, &c, layer)? {
        Src::Footage { item, pf } => {
            let (i, w) = crate::footage_position(pf, c.source_time(layer));
            // The identity stats the file: once per project revision.
            let id = crate::key_memo::footage_identity(r.project, item, pf, || footage_id(r, item, pf));
            Some(SourcePos { frame: i as f64 + w, rate: pf.frame_rate.as_f64(), frames: virtual_frames(pf), id, precomp: false })
        }
        Src::Comp { item, nc } => {
            let (i, w) = crate::frame_position(c.nested_time(layer), nc.frame_rate);
            let key = crate::key_memo::comp_content_key(r.project, item); // Once per project revision
            let id = (key as u64) ^ ((key >> 64) as u64);
            // And its Essential Properties overrides (as the detector's source
            // content): two instances of a template comp shared cached flow and in-betweens.
            let id = id ^ crate::ai_fx_host::overrides_key(layer).rotate_left(29);
            Some(SourcePos { frame: i as f64 + w, rate: nc.frame_rate.as_f64(), frames: crate::ai_fx_host::comp_frames(nc), id, precomp: true })
        }
    }
}

/// The layer input of `h`'s layer with `at` forced and its first `effects` effects (bounded by
/// the running effect, as `self_at`), with the prefetched AI in-betweens.
fn read(h: &FxHost, at: SourceAt, effects: usize) -> Option<Buf> {
    if h.r.depth > crate::MAX_FX_DEPTH || src(h.r, h.ctx, h.layer).is_none() {
        return None;
    }
    let n = effects.min(h.index.load(std::sync::atomic::Ordering::Relaxed));
    let forced = Forced { layer: h.layer.id, at };
    // The stash of an outer Pixel Motion Blur ([`prefetch_flow`]) first: this render runs inside its `self_at`.
    let sub = Renderer { source_at: Some(&forced), ai_stash: h.r.ai_stash.or(Some(&h.stash)), ..h.r.nested() };
    sub.layer_input(h.ctx, h.layer, n).map(|b| (*b).clone())
}

/// [`effectcraft_effects::EffectHost::self_frame`].
pub(crate) fn self_frame(h: &FxHost, frame: i64, effects: usize) -> Option<Buf> {
    read(h, SourceAt::Frame(frame), effects)
}

/// [`effectcraft_effects::EffectHost::ai_inbetween`]: `w` rounded as Frame Blending ▸ AI rounds
/// it ([`crate::ai_weight`]); a hold (0 or 1) is that frame, no request.
pub(crate) fn ai_inbetween(h: &FxHost, a: i64, b: i64, w: f32, opts: &InbetweenOpts) -> Option<Buf> {
    if !w.is_finite() {
        return None;
    }
    let w = crate::ai_weight(f64::from(w));
    if w <= 0.0 {
        return self_frame(h, a, 0);
    }
    if w >= 1.0 {
        return self_frame(h, b, 0);
    }
    // As Frame Blending ▸ AI: without an interpolator nothing can make the frame
    // (the nearer one holds, and an export stops on it); a draft whose model doesn't
    // run while scrubbing cross-fades (Frame Mix).
    src(h.r, h.ctx, h.layer)?;
    match ai::interpolator() {
        None => {
            effectcraft_effects::EffectHost::ai_step_failed(h, "Flow Retime: no AI frame engine is installed (Help > AI Add-ons)");
            return self_frame(h, if w < 0.5 { a } else { b }, 0);
        }
        Some(ip) if h.r.opts.draft && !ip.on_draft() => {
            let (fa, fb) = (self_frame(h, a, 0)?, self_frame(h, b, 0)?);
            return Some(effectcraft_effects::flow_retime::blend(fa, fb, w));
        }
        Some(_) => {}
    }
    // Neural Flow ▸ Fused: a two-graph model synthesises on the pair's fused flow.
    // Guided by the pair's guides, as Motion Weighted / Cel Synth's flow.
    let guides = opts.guides.as_deref();
    let flow = if opts.fused { fused_for_interp(h, a, b, opts.model.as_deref(), guides) } else { None };
    // Warp Fix steers a two-graph model: the pair's fixed flow, whatever Neural Flow says.
    let running = h.layer.effects().and_then(|fx| fx.groups().nth(h.index.load(std::sync::atomic::Ordering::Relaxed)));
    let fixed = running.and_then(|g| fixed_for_interp(h, g, a, b, opts.model.as_deref(), opts.fused, guides));
    let flow = fixed.or(flow);
    let interp = InterpOpts { model: opts.model.clone(), cut_guard: opts.cut_guard, flow };
    read(h, SourceAt::Pair { a, b, w: w as f32, opts: interp, near: opts.near }, 0)
}

/// [`effectcraft_effects::EffectHost::ai_cut`]: the interpolator's kept scene-cut
/// verdict for the pair [`footage_inbetween`] asks for (virtual) drawings `a` → `b` with `opts`
/// (the same pair and frame ids, the frames on each side passed). No request is made. `None`: a
/// precomp (its in-betweens have no cut guard), no interpolator, or no verdict.
///
/// A pair with no verdict yet (its in-between came from the stash, the blend cache
/// or the disk tier, so no request ran) is judged on the CPU from the frames the request sends
/// ([`ai::FrameInterpolator::judge_cut`]: the request's own scene-cut test, kept for the pair's
/// next frames); the model is never asked.
pub(crate) fn ai_cut(h: &FxHost, a: i64, b: i64, opts: &InbetweenOpts) -> Option<bool> {
    let Src::Footage { item, pf } = src(h.r, h.ctx, h.layer)? else { return None };
    let (ia, ib) = (real_frame(pf, a), real_frame(pf, b));
    if ia == ib {
        // One file frame: shown as it is (`shown`), never judged.
        return Some(false);
    }
    let interp = InterpOpts { model: opts.model.clone(), cut_guard: opts.cut_guard, flow: None };
    let frames = [crate::ai_frame_id(item, ia, pf), crate::ai_frame_id(item, ib, pf)];
    let (ip, pair) = (ai::interpolator()?, crate::ai_pair_id(item, ia, ib, pf));
    if let Some(kept) = ip.cut_verdict(pair, frames, true, &interp) {
        return Some(kept);
    }
    // As `footage_inbetween` decodes them for the request (the decoder's cache keeps them).
    let float = h.r.pipe.float_curve(pf);
    let decode = |i: i64| h.r.read(|| h.r.footage.frame_with(item, pf, pf.frame_rate.tick_of(i), None, float));
    let (fa, fb) = (decode(ia)?, decode(ib)?);
    let [before_k, after_k] = near_frames(a, b, opts.near);
    let (before, after) = (|| side_frame(item, pf, [ia, ib], before_k, &decode), || side_frame(item, pf, [ia, ib], after_k, &decode));
    ip.judge_cut(pair, frames, &fa, &fb, Some(&ai::Near { before: &before, after: &after }), &interp)
}

/// Neural Flow ▸ Fused's flow for (virtual) drawings `a` → `b` with interpolation
/// model `model` (`None`: the AI Engine's): Quality ▸ Best's fused flow
/// (`classic::best_flow`, cached), oriented from `a` to `b`. `None` for a model that runs its own
/// flow only (RIFE: the header says Fused is ignored), and without the flow model or a fused flow
/// (the model's own flow then; a final render stops); a draft uses a cached fused flow only.
pub(crate) fn fused_for_interp(
    h: &FxHost,
    a: i64,
    b: i64,
    model: Option<&str>,
    guides: Option<&effectcraft_effects::flow_guides::PairGuides>,
) -> Option<ai::OwnFlow> {
    use effectcraft_effects::flow_retime::{self, classic};
    let ip = ai::interpolator()?;
    let m = model.map(str::to_string).or_else(|| ip.model())?;
    if !flow_retime::two_graph(&m) {
        return None;
    }
    let sp = source_position(h.r, h.ctx, h.layer, h.layer.layer_time(h.ctx.time).seconds())?;
    let est = effectcraft_effects::flow_lib::estimator();
    let frames = classic::HostFrames { h, source: sp.id };
    let draft = h.r.opts.draft;
    // The pair's guides (`classic::best_flow_guided`; none: exactly `best_flow`).
    let guides = guides.filter(|g| !g.guides.is_empty());
    match classic::best_flow_guided(&frames, a, b, effectcraft_flow::Prep::None, &*est, draft, &classic::HostNeural { h, source: sp.id }, guides) {
        classic::Best::Flow(pf, swapped) => {
            let key = classic::best_key(&frames, a, b, &*est, ip.flow_identity().unwrap_or(0)) ^ guides.map_or(0, |g| g.guides.hash().rotate_left(13));
            let field = if swapped { swap_dirs(&pf.field) } else { pf.field.clone() };
            Some(ai::OwnFlow { key: key ^ u64::from(swapped), field: Arc::new(field) })
        }
        // A draft before the pair is fused (the model's own flow meanwhile) changes when
        // the flow arrives: shown, kept by no cache (the viewer's keys don't fold the flow library).
        classic::Best::Miss => {
            crate::ai::mark_provisional();
            None
        }
        classic::Best::NoModel => {
            effectcraft_effects::EffectHost::ai_step_failed(h, &classic::best_failure(classic::NO_FLOW_MODEL));
            None
        }
        classic::Best::Failed(why) => {
            effectcraft_effects::EffectHost::ai_step_failed(h, &classic::best_failure(&why));
            None
        }
    }
}

/// Warp Fix ▸ the Neural feed: for a pair of drawings `a` → `b` that a flow fix of
/// Flow Retime instance `g` covers, with a two-graph interpolation model (`model`, `None`: the AI
/// Engine's), the flow the model synthesises on: its own flow (or, `fused`, Quality ▸ Best's fused
/// one) with the fixes applied (`flow_fix::fixed_flow`, cached like the classic modes' fixed
/// fields), oriented from `a` to `b` and keyed by its content. `None`: no such fix, another model
/// (the header says so), or no flow to fix: the request is what it was.
pub(crate) fn fixed_for_interp(
    h: &FxHost,
    g: &effectcraft_project::PropGroup,
    a: i64,
    b: i64,
    model: Option<&str>,
    fused: bool,
    guides: Option<&effectcraft_effects::flow_guides::PairGuides>,
) -> Option<ai::OwnFlow> {
    use effectcraft_effects::flow_fix;
    use effectcraft_effects::flow_retime::{self, classic};
    if g.match_id != flow_retime::ID {
        return None;
    }
    let ip = ai::interpolator()?;
    let m = model.map(str::to_string).or_else(|| ip.model())?;
    if !flow_retime::two_graph(&m) {
        return None;
    }
    let s = flow_retime::settings(&h.r.effect_params(h.ctx, h.layer, g));
    let set = flow_fix::active(&s, h)?;
    let sp = source_position(h.r, h.ctx, h.layer, h.layer.layer_time(h.ctx.time).seconds())?;
    let frames = classic::HostFrames { h, source: sp.id };
    let shot = flow_fix::Shot::of(&crate::flow_drawings::host_state(h.r, h.ctx, h.layer, g), sp.frames);
    if !flow_fix::steers(&frames, &shot, set, a, b) {
        return None;
    }
    let draft = h.r.opts.draft;
    let (base, swapped) = if fused {
        let est = effectcraft_effects::flow_lib::estimator();
        // The guided fused flow, as `fused_for_interp`.
        match classic::best_flow_guided(&frames, a, b, effectcraft_flow::Prep::None, &*est, draft, &classic::HostNeural { h, source: sp.id }, guides) {
            classic::Best::Flow(pf, swapped) => (pf, swapped),
            _ => return None,
        }
    } else {
        neural_flow(h, sp.id, a, b)?
    };
    let fixed = flow_fix::fixed_flow(&frames, &shot, set, a, b, base.clone(), draft);
    if Arc::ptr_eq(&fixed, &base) {
        return None;
    }
    let key = effectcraft_effects::flow_warp::digest_key(&fixed) ^ 0x1325_f1ed ^ u64::from(swapped);
    let field = if swapped { swap_dirs(&fixed.field) } else { fixed.field.clone() };
    Some(ai::OwnFlow { key, field: Arc::new(field) })
}

/// `f` with its two directions swapped (the flow from B to A).
fn swap_dirs(f: &effectcraft_flow::FlowField) -> effectcraft_flow::FlowField {
    effectcraft_flow::FlowField {
        w: f.w,
        h: f.h,
        fw: f.bw.clone(),
        bw: f.fw.clone(),
        conf: f.conf_bw.clone(),
        conf_bw: f.conf.clone(),
        occ_fw: f.occ_bw.clone(),
        occ_bw: f.occ_fw.clone(),
    }
}

// ---------------------------------------------------------------- Drawings

/// [`effectcraft_effects::EffectHost::drawings`]: the running effect's own instance
/// ([`crate::flow_drawings::host_state`]); `EveryFrame` for anything but a Flow Retime.
pub(crate) fn drawings(h: &FxHost) -> effectcraft_effects::flow_retime::DrawingsState {
    let i = h.index.load(std::sync::atomic::Ordering::Relaxed);
    // Fill frames ▸ Good's implicit instance.
    if i == crate::comp_ai::IMPLICIT_INDEX {
        return match crate::comp_ai::implicit_of(h.ctx.project, h.ctx.comp, h.layer) {
            Some(g) => crate::flow_drawings::host_state(h.r, h.ctx, h.layer, &g),
            None => effectcraft_effects::flow_retime::DrawingsState::EveryFrame,
        };
    }
    match h.layer.effects().and_then(|fx| fx.groups().nth(i)) {
        Some(g) if g.match_id == effectcraft_effects::flow_retime::ID => crate::flow_drawings::host_state(h.r, h.ctx, h.layer, g),
        _ => effectcraft_effects::flow_retime::DrawingsState::EveryFrame,
    }
}

/// [`effectcraft_effects::EffectHost::source_frame_at_seconds`]: footage through its timed
/// duplicate-frame map ([`crate::footage_position`]), so Speed / Source Frame count in Layer
/// timing's (virtual) frames; `None` for a precomp (seconds × its rate already are its frames).
pub(crate) fn frame_at_seconds(r: &Renderer, ctx: &EvalCtx, layer: &Layer, seconds: f64) -> Option<f64> {
    if !seconds.is_finite() {
        return None;
    }
    match src(r, ctx, layer)? {
        Src::Footage { pf, .. } => {
            let (i, w) = crate::footage_position(pf, Tick::from_seconds_f64(seconds));
            Some(i as f64 + w)
        }
        Src::Comp { .. } => None,
    }
}

// ---------------------------------------------------------------- Pixel Motion Blur over Flow Retime

/// [`effectcraft_effects::EffectHost::ai_frames_through`]: 1 + the stack index of the last enabled
/// Flow Retime in an interpolating mode before the running effect, on a layer Flow Retime has
/// frames for (0: none). A flag: Pixel Motion Blur averages the retimed frames at its shutter
/// times. every mode that makes in-betweens (Blend, Neural, Motion Weighted, Cel
/// Synth; not Hold); [`neural_through`] is the Neural one (AI Frames Weights, the prefetch).
pub(crate) fn ai_frames_through(h: &FxHost) -> usize {
    use effectcraft_effects::flow_retime::Interp;
    through(h, |i| i != Interp::Hold)
}

/// [`ai_frames_through`] counting only Neural Flow Retimes: Pixel Motion Blur
/// weights their in-betweens (`ai_frames()`) and the prefetch below batches them.
pub(crate) fn neural_through(h: &FxHost) -> usize {
    use effectcraft_effects::flow_retime::Interp;
    through(h, |i| i == Interp::Neural)
}

/// 1 + the stack index of the last enabled Flow Retime before the running effect whose Interp
/// `counts` (0: none, or a layer without frames for it).
fn through(h: &FxHost, counts: impl Fn(effectcraft_effects::flow_retime::Interp) -> bool) -> usize {
    use effectcraft_effects::flow_retime::{ID, settings};
    if h.layer.switches.adjustment {
        return 0;
    }
    let Some(fx) = h.layer.effects() else { return 0 };
    let before = h.index.load(std::sync::atomic::Ordering::Relaxed);
    let mode = |g: &effectcraft_project::PropGroup| counts(settings(&h.r.effect_params(h.ctx, h.layer, g)).interp);
    let at = fx.groups().enumerate().take(before).filter(|(_, g)| g.enabled && g.match_id == ID && mode(g)).map(|(i, _)| i + 1).last();
    // A solid or a still has no frames for Flow Retime to retime.
    at.filter(|_| src(h.r, h.ctx, h.layer).is_some()).unwrap_or(0)
}

/// [`effectcraft_effects::EffectHost::flow_pixels`]: (virtual) source frame `frame`
/// at full resolution, the file frame behind it (the duplicate-frame map and loops resolved)
/// through the `source_pixels` (never the proxy); a precomp's nested frame rendered at Full.
pub(crate) fn flow_pixels(h: &FxHost, frame: i64) -> Option<Arc<Image>> {
    flow_pixels_of(h.r, h.ctx, h.layer, frame)
}

/// [`effectcraft_effects::EffectHost::flow_inbetween`]: the in-between the first
/// enabled Flow Retime **before** the running effect shows now (Fill frames ▸ Good's implicit
/// instance runs before every effect), from its own host's position math
/// (`flow_retime::inbetween_for`: the same pair and weight it renders with). `None` on an
/// adjustment layer, with the Effects switch off, or without one before the running effect.
pub(crate) fn flow_inbetween(h: &FxHost) -> Option<effectcraft_effects::flow_retime::Inbetween> {
    use effectcraft_effects::flow_retime::{self, ID};
    if h.layer.switches.adjustment {
        return None;
    }
    let before = h.index.load(std::sync::atomic::Ordering::Relaxed);
    let implicit = if before == crate::comp_ai::IMPLICIT_INDEX { None } else { crate::comp_ai::implicit_of(h.ctx.project, h.ctx.comp, h.layer) };
    let (index, params) = match &implicit {
        Some(g) => (crate::comp_ai::IMPLICIT_INDEX, effectcraft_effects::flatten_params(g, &mut |pr| h.ctx.value(h.layer, pr))),
        None if h.layer.switches.effects => {
            let (i, g) = h.layer.effects()?.groups().enumerate().take(before).find(|(_, g)| g.enabled && g.match_id == ID)?;
            (i, h.r.effect_params(h.ctx, h.layer, g))
        }
        None => return None,
    };
    let host = FxHost { r: h.r, ctx: h.ctx, layer: h.layer, origin: h.origin, index: index.into(), stash: Default::default(), original: None };
    flow_retime::inbetween_for(&host, &params, h.layer.layer_time(h.ctx.time).seconds(), h.ctx.comp.frame_rate.as_f64())
}

/// [`effectcraft_effects::EffectHost::flow_motion`]: the motion of the frame the
/// last enabled Flow Retime **before** the running effect shows now (`flow_retime::motion`, with
/// that instance's own host and parameters), when it is in a flow mode; its held frames answer
/// no motion (`MotionField::none`). `None` on an adjustment layer, with the Effects switch off,
/// without such a Flow Retime or a source for it.
pub(crate) fn flow_motion(h: &FxHost) -> Option<Arc<effectcraft_effects::flow_retime::motion::MotionField>> {
    use effectcraft_effects::flow_retime::{self, ID, motion};
    if h.layer.switches.adjustment || !h.layer.switches.effects {
        return None;
    }
    let before = h.index.load(std::sync::atomic::Ordering::Relaxed);
    let (i, g) = h.layer.effects()?.groups().enumerate().take(before).filter(|(_, g)| g.enabled && g.match_id == ID).last()?;
    let params = h.r.effect_params(h.ctx, h.layer, g);
    let s = flow_retime::settings(&params);
    if !s.interp.classic() {
        return None;
    }
    src(h.r, h.ctx, h.layer)?;
    let host = FxHost { r: h.r, ctx: h.ctx, layer: h.layer, origin: h.origin, index: i.into(), stash: Default::default(), original: None };
    let d = flow_retime::drawings_state(&host, &params);
    let (t, fps) = (h.layer.layer_time(h.ctx.time).seconds(), h.ctx.comp.frame_rate.as_f64());
    // Under Per region / Keep drawn feel each region's own motion.
    let m = motion::frame_motion(&host, &s, &d, t, fps, &*effectcraft_effects::flow_lib::estimator());
    Some(Arc::new(m.unwrap_or_else(motion::MotionField::none)))
}

/// Scale at which Flow Retime renders a nested comp's source frames: Full (`1.0`) for exports,
/// unticketed renders, and `preserve_resolution` comps; viewer preview scale (clamped) otherwise.
fn flow_comp_scale(r: &Renderer, nc: &Comp) -> f64 {
    if crate::ai::exporting() || nc.preserve_resolution || !r.opts.scale.is_finite() || r.opts.scale >= 1.0 { 1.0 } else { r.opts.scale.clamp(0.0625, 1.0) }
}

/// Scale at which Flow Retime reads unfielded footage frames for viewer preview (`1.0` for
/// exports or fielded footage).
fn flow_footage_scale(r: &Renderer, f: &effectcraft_project::Footage) -> f64 {
    if crate::ai::exporting() || crate::ai_fx_host::fields(f) || !r.opts.scale.is_finite() || r.opts.scale >= 1.0 {
        1.0
    } else {
        r.opts.scale.clamp(0.0625, 1.0)
    }
}

/// Preview-scaled source dimensions when `flow_pixels_of` renders/decodes below Full (`None` for
/// Full preview, Export, `preserve_resolution` precomps, or fielded footage).
pub(crate) fn flow_preview_size(r: &Renderer, ctx: &EvalCtx, layer: &Layer) -> Option<(u32, u32)> {
    let scaled = |w: u32, h: u32, s: f64| (s < 1.0).then(|| (((f64::from(w) * s).ceil() as u32).max(1), ((f64::from(h) * s).ceil() as u32).max(1)));
    match src(r, ctx, layer)? {
        Src::Comp { nc, .. } => scaled(nc.width, nc.height, flow_comp_scale(r, nc)),
        Src::Footage { item, .. } => {
            let effectcraft_project::ItemKind::Footage(f) = &r.project.item(item)?.kind else { return None };
            scaled(f.width, f.height, flow_footage_scale(r, f))
        }
    }
}

/// Nominal source dimensions `(width, height)` when [`flow_preview_size`] is `Some(...)`.
pub(crate) fn flow_nominal_size(r: &Renderer, ctx: &EvalCtx, layer: &Layer) -> Option<(u32, u32)> {
    match src(r, ctx, layer)? {
        Src::Comp { nc, .. } => (flow_comp_scale(r, nc) < 1.0).then_some((nc.width, nc.height)),
        Src::Footage { item, .. } => {
            let effectcraft_project::ItemKind::Footage(f) = &r.project.item(item)?.kind else { return None };
            (flow_footage_scale(r, f) < 1.0).then_some((f.width, f.height))
        }
    }
}

/// [`flow_pixels`] without an effect host (the Analyze Motion job, `flow_motion`).
pub(crate) fn flow_pixels_of(r: &Renderer, ctx: &EvalCtx, layer: &Layer, frame: i64) -> Option<Arc<Image>> {
    if crate::ai::cancelled() {
        return None;
    }
    match src(r, ctx, layer)? {
        Src::Footage { item, .. } => {
            let effectcraft_project::ItemKind::Footage(f) = &r.project.item(item)?.kind else { return None };
            let scale = flow_footage_scale(r, f);
            crate::ai_fx_host::source_pixels_scaled(r, ctx, layer, file_frame_of(r, item, frame)?, scale)
        }
        Src::Comp { item, nc } => {
            let scale = flow_comp_scale(r, nc);
            if scale >= 1.0 {
                crate::ai_fx_host::source_pixels(r, ctx, layer, frame)
            } else if (0..crate::ai_fx_host::comp_frames(nc)).contains(&frame) {
                crate::ai_fx_host::comp_scaled(r, ctx, layer, item, nc, frame, scale)
            } else {
                None
            }
        }
    }
}

/// The file frame behind (virtual) frame `frame` of footage `item`: through the
/// duplicate-frame map, and wrapped by its loops.
fn file_frame_of(r: &Renderer, item: ItemId, frame: i64) -> Option<i64> {
    let ItemKind::Footage(f) = &r.project.item(item)?.kind else { return None };
    let real = real_frame(f, frame);
    let n = crate::ai_fx_host::file_frames(f);
    Some(if f.loop_count > 1 && n > 0 { real.rem_euclid(n) } else { real })
}

/// [`effectcraft_effects::EffectHost::flow_source`]: the file frame behind (virtual)
/// frame `frame` of a footage layer (the `source_frame`, the identities the depth library keys
/// by); `None` for a precomp (its pairs stay in RAM).
pub(crate) fn flow_source(r: &Renderer, ctx: &EvalCtx, layer: &Layer, frame: i64) -> Option<effectcraft_effects::source_frame::SourceFrame> {
    match src(r, ctx, layer)? {
        Src::Footage { item, .. } => crate::ai_fx_host::source_frame(r, ctx, layer, Some(file_frame_of(r, item, frame)?)),
        Src::Comp { .. } => None,
    }
}

/// The AI in-betweens the Flow Retime before the running effect makes at `layer_times` (layer
/// seconds, the samples a Pixel Motion Blur is about to read with `self_at`): one request per
/// source pair for all its weights (`interpolate_many_with`), cached like Frame Blending ▸ AI's
/// and returned by cache key for `FxHost::stash`, where [`footage_inbetween`] finds them (the
/// inner render `self_at` starts reads the outer stash, see `read`). The pair, the rounded weight
/// and the options are the ones the effect asks with, for every Time mode. Other cases (a
/// precomp, a draft that cross-fades, no interpolator) ask nothing: the samples are made one at a
/// time, correct and slower.
pub(crate) fn prefetch_flow(h: &FxHost, layer_times: &[f64]) -> crate::AiMade {
    use effectcraft_effects::flow_retime::{self, Interp};
    let mut got = std::collections::HashMap::new();
    let through = neural_through(h); // The Neural one
    let Some(g) = through.checked_sub(1).and_then(|i| h.layer.effects()?.groups().nth(i)) else { return got };
    let Some(Src::Footage { item, pf }) = src(h.r, h.ctx, h.layer) else { return got };
    let (Some(_), Some(ip)) = (h.r.cache, ai::interpolator()) else { return got };
    if h.r.opts.draft && !ip.on_draft() {
        return got;
    }
    let float = h.r.pipe.float_curve(pf);
    let fps = h.ctx.comp.frame_rate.as_f64();
    // Between the kept drawings when they are ready (the pairs the effect asks).
    let kept = match crate::flow_drawings::host_state(h.r, h.ctx, h.layer, g) {
        flow_retime::DrawingsState::Ready(d) => Some(d),
        _ => None,
    };
    // (pair, virtual frames a and b, the cut guard's neighbours, options) → the weights still to make.
    type Pending = ((i64, i64), (i64, i64), [Option<i64>; 2], InterpOpts, Vec<f32>);
    let mut pairs: Vec<Pending> = vec![];
    // The Flow Retime's host (its parameters at its drawings' times: the guides).
    let fr_host =
        FxHost { r: h.r, ctx: h.ctx, layer: h.layer, origin: h.origin, index: through.saturating_sub(1).into(), stash: Default::default(), original: None };
    for t in layer_times {
        let comp_t = h.layer.comp_time(Tick::from_seconds_f64(*t));
        let s = flow_retime::settings(&h.r.effect_params(&h.ctx.at(comp_t), h.layer, g));
        // Show ▸ Drawings Only makes no in-betweens (nor ▸ Lines /
        // Segments).
        if s.interp != Interp::Neural || s.drawings_only || s.cel_view.is_some() {
            continue;
        }
        let Some(sp) = source_position(h.r, h.ctx, h.layer, *t) else { continue };
        let Some((i, frac)) = flow_retime::position_at(*t, &s, &sp, fps, |secs| frame_at_seconds(h.r, h.ctx, h.layer, secs)) else { continue };
        let (a, b, frac, near) = match kept.as_ref().and_then(|d| flow_retime::drawing_pair(&d.kept, i as f64 + frac)) {
            Some(flow_retime::Shown::Frame(_)) => continue,
            Some(flow_retime::Shown::Pair { a, b, w, near }) => (a, b, w, near),
            None => (i, i.saturating_add(1), frac, [None, None]),
        };
        // A pair a shot event holds or cross-fades asks the model nothing.
        if kept.as_ref().is_some_and(|d| flow_retime::event_plan(&d.events, &s, a, b, frac).is_some()) {
            continue;
        }
        let w = crate::ai_weight(f64::from(frac as f32));
        let (ia, ib) = (real_frame(pf, a), real_frame(pf, b));
        if w <= 1e-6 || w >= 1.0 - 1e-6 || ia == ib {
            continue;
        }
        // Neural Flow ▸ Fused: the request the effect makes (its fused flow).
        // With the pair's guides, resolved through the Flow Retime's own host.
        let guides = flow_retime::neural_guides(&fr_host, &s, a, b);
        let flow = if s.fused_flow { fused_for_interp(h, a, b, s.model, guides.as_deref()) } else { None };
        let flow = fixed_for_interp(h, g, a, b, s.model, s.fused_flow, guides.as_deref()).or(flow); // As the effect asks
        let opts = InterpOpts { model: s.model.map(str::to_string), cut_guard: s.cut_guard, flow };
        let key = ai_key(item, ia, ib, w, pf, float, &opts);
        if got.contains_key(&key) {
            continue;
        }
        if let Some(hit) = h.r.cached(Some(key)) {
            got.insert(key, hit);
            continue;
        }
        let w = w as f32;
        match pairs.iter_mut().find(|(p, _, n, o, _)| *p == (ia, ib) && *n == near && *o == opts) {
            Some((.., ws)) if !ws.contains(&w) => ws.push(w),
            Some(_) => {}
            None => pairs.push(((ia, ib), (a, b), near, opts, vec![w])),
        }
    }
    // A pair with one new in-between is left to the render (it asks once, as it would here).
    for ((ia, ib), (va, vb), near, opts, ws) in pairs.into_iter().filter(|(.., ws)| ws.len() > 1) {
        // The pair's reads (its frames, the cut guard's) are its in-betweens' files.
        let first = ws.first().map(|w| ai_key(item, ia, ib, f64::from(*w), pf, float, &opts));
        let (outs, files) = h.r.recorded(first, |r| {
            let decode = |k: i64| r.read(|| r.footage.frame_with(item, pf, pf.frame_rate.tick_of(k), None, float));
            let (Some(a), Some(b)) = (decode(ia), decode(ib)) else { return None };
            // The frames on each side, for the scene-cut guard (what `footage_inbetween` passes).
            let side = |k: i64| -> ai::NearFrame {
                let fr = real_frame(pf, k);
                if fr == ia || fr == ib {
                    return None;
                }
                decode(fr).map(|img| (crate::ai_frame_id(item, fr, pf), img))
            };
            let (before, after) = (|| side(near[0].unwrap_or(va.saturating_sub(1))), || side(near[1].unwrap_or(vb.saturating_add(1))));
            let near = ai::Near { before: &before, after: &after };
            Some(ip.interpolate_many_with(
                crate::ai_pair_id(item, ia, ib, pf),
                [crate::ai_frame_id(item, ia, pf), crate::ai_frame_id(item, ib, pf)],
                &a,
                &b,
                &ws,
                &near,
                &opts,
            ))
        });
        let Some(outs) = outs else { continue };
        for (w, out) in ws.iter().zip(outs) {
            let Some(img) = out else { continue };
            let key = ai_key(item, ia, ib, f64::from(*w), pf, float, &opts);
            let buf = Arc::new(Buf { img, offset: [0.0; 2], scale: 1.0, draw_scale: 1.0 });
            got.insert(key, h.r.keep_kept(Some(key), buf, &files));
        }
    }
    got
}

// ---------------------------------------------------------------- neural flows

/// [`effectcraft_effects::flow_lib::NeuralSource`] over an AI frame engine: its
/// flow model's identity and [`ai::FrameInterpolator::flow`]. `.1` gives a
/// drawing's AI frame id (`ai_frame_id` of its file frame: what an `interp` of the pair names it
/// by; 0: unknown), so the engine keeps the frames and the pair's flow for it and a Neural
/// in-between of the pair doesn't run the flow graph again.
pub(crate) struct EngineFlow<'a>(pub Arc<dyn ai::FrameInterpolator>, pub &'a dyn Fn(i64) -> u64);

impl effectcraft_effects::flow_lib::NeuralSource for EngineFlow<'_> {
    fn identity(&self) -> Option<u64> {
        self.0.flow_identity()
    }
    fn flow(&self, drawings: [i64; 2], a: &Image, b: &Image) -> Option<effectcraft_flow::FlowField> {
        self.0.flow(drawings.map(self.1), a, b).map(|n| n.field)
    }
}

/// The neural flow of drawings `a`, `b` of `src` through `ip`
/// ([`effectcraft_effects::flow_lib::neural`]); `None` without an AI frame engine. 2100 —
/// `ids`: a drawing's AI frame id ([`EngineFlow`]).
pub(crate) fn neural_pair(
    src: &dyn effectcraft_effects::flow_retime::classic::PairFrames,
    a: i64,
    b: i64,
    ip: Option<Arc<dyn ai::FrameInterpolator>>,
    ids: &dyn Fn(i64) -> u64,
) -> Option<(Arc<effectcraft_effects::flow_lib::PairFlow>, bool)> {
    effectcraft_effects::flow_lib::neural(&EngineFlow(ip?, ids), src, a, b)
}

/// [`effectcraft_effects::EffectHost::neural_flow`]: through the installed AI frame
/// engine, the frames as Flow Retime's Motion Weighted reads them ([`flow_pixels`], keyed by
/// [`flow_source`]).
pub(crate) fn neural_flow(h: &FxHost, source: u64, a: i64, b: i64) -> Option<(Arc<effectcraft_effects::flow_lib::PairFlow>, bool)> {
    // The ids Neural mode's `interp` names the same drawings' frames by.
    let ids = |k: i64| match src(h.r, h.ctx, h.layer) {
        Some(Src::Footage { item, pf }) => crate::ai_frame_id(item, real_frame(pf, k), pf),
        _ => 0,
    };
    neural_pair(&effectcraft_effects::flow_retime::classic::HostFrames { h, source }, a, b, ai::interpolator(), &ids)
}

// Neural flows over a mock AI frame engine.
#[cfg(test)]
#[path = "tests_neural_flow.rs"]
mod tests_neural_flow;
// Warp Fix rendered.
#[cfg(test)]
#[path = "tests_flow_fix.rs"]
mod tests_flow_fix;

// ---------------------------------------------------------------- Flow Retime's layers

/// The layers [`flow_layer`] rendered (RAM), by the layer's content, the time and
/// the size.
type LayerImages = std::collections::HashMap<u64, (Arc<Image>, [f64; 2])>;

static FLOW_LAYERS: std::sync::LazyLock<std::sync::Mutex<(LayerImages, std::collections::VecDeque<u64>, usize)>> =
    std::sync::LazyLock::new(|| std::sync::Mutex::new((LayerImages::new(), std::collections::VecDeque::new(), 0)));

/// [`FLOW_LAYERS`]' budget.
const FLOW_LAYER_BYTES: usize = 256 << 20;

static FLOW_LAYER_RENDERS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Layers [`flow_layer`] rendered so far (not found in its cache): what the tests count.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn flow_layer_renders() -> u64 {
    FLOW_LAYER_RENDERS.load(std::sync::atomic::Ordering::SeqCst)
}

/// [`effectcraft_effects::EffectHost::flow_layer`]: layer `id` of the comp at the
/// comp time showing layer time `layer_time` of the running effect's layer, rendered as a layer
/// (its source, masks and effects; draft off, no proxies, no motion blur; one level deeper, so a
/// cycle of layers stops at the nesting limit) at the scale that fits the comp in `w × h`, then
/// stretched from its bounds over `w × h` (bilinear). Kept in RAM by the layer's content
/// (`flow_drawings::matte_identity`), the time and the size, so a drawing's matte renders once.
pub(crate) fn flow_layer(h: &FxHost, id: u64, layer_time: f64, w: u32, hh: u32) -> Option<(Arc<Image>, [f64; 2])> {
    let other = h.ctx.layer(LayerId(id))?;
    if other.id == h.layer.id || h.r.depth > crate::MAX_FX_DEPTH || w == 0 || hh == 0 || !layer_time.is_finite() {
        return None;
    }
    let comp = h.ctx.comp;
    let t = h.layer.comp_time(Tick::from_seconds_f64(layer_time));
    let ident = crate::flow_drawings::matte_identity(h.r.project, comp, other);
    let mut k = std::collections::hash_map::DefaultHasher::new();
    ("ec.flow.layer", ident, t.0, w, hh, h.r.pipe.key()).hash(&mut k);
    let key = k.finish();
    let lock = || FLOW_LAYERS.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(hit) = lock().0.get(&key).cloned() {
        return Some(hit);
    }
    let scale = f64::from(w.max(hh)) / f64::from(comp.width.max(comp.height).max(1));
    let opts = RenderOpts { scale, motion_blur: false, draft: false, proxy: effectcraft_project::render_queue::ProxyUse::UseNone, ..h.r.nested().opts };
    let r = Renderer { opts, ..h.r.nested() };
    let ctx = h.ctx.at(t);
    let buf = r.content_buf(&ctx, other)?;
    let (size, origin) = ctx.effect_bounds(other);
    let mut img = Image::new(w, hh);
    for y in 0..hh {
        for x in 0..w {
            let at = [origin[0] + (f64::from(x) + 0.5) / f64::from(w) * size[0], origin[1] + (f64::from(y) + 0.5) / f64::from(hh) * size[1]];
            let (px, py) = buf.to_px(at);
            img.set(x, y, buf.img.sample_bilinear_clamped(px, py));
        }
    }
    FLOW_LAYER_RENDERS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    let out = (Arc::new(img), size);
    let bytes = (w as usize) * (hh as usize) * 16;
    let mut c = lock();
    if c.0.insert(key, out.clone()).is_none() {
        c.1.push_back(key);
        c.2 += bytes;
    }
    while c.2 > FLOW_LAYER_BYTES {
        let Some(old) = c.1.pop_front() else { break };
        if let Some((im, _)) = c.0.remove(&old) {
            c.2 = c.2.saturating_sub(im.data.len() * 16);
        }
    }
    Some(out)
}
