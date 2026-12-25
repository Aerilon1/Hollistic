//! Flow Retime's **layers and vectors**,
//! for Motion Weighted and Cel Synth:
//!
//! - **FG Matte 1 / 2** (layers, alpha = foreground) or **Auto FG** (the animation matte model on each
//!   drawing when FG Matte 1 is empty): the pair's flow and in-between are made per layer
//!   (`effectcraft_flow::layers`): the background never smears with the character. The mattes are
//!   the layers rendered at each drawing's time at the working size ([`EffectHost::flow_layer`]);
//!   the layered fields are kept in RAM under the frames' and the mattes' digests. A draft (scrub)
//!   whose layered flow isn't made yet shows the unseparated result; one whose Auto FG matte isn't
//!   made yet also notes "matte pending" ([`matte_pending`]). A final render whose Auto FG matte
//!   fails stops naming the step ([`matte_failure`]); a viewer frame shows the unseparated
//!   result.
//! - **Track Layer**: the flow is measured on another layer (a cleaned-up or high-contrast copy)
//!   at the drawings' times and applied to this layer's pixels.
//! - **Vectors In**: the flow is read from a layer holding motion vectors: R = x, G = y offset in
//!   that layer's pixels (float pixels; a layer whose R and G all lie in 0..1 is read as 8-bit,
//!   0.5 grey = 0, ±128 px), × **Vectors Scale**, forward from drawing A's time, backward from
//!   drawing B's negated; confidence 1, nothing occluded. **Vectors Encoding**
//!   (Auto / Float / 8-bit) forces the decode: Auto guesses as above, which reads a float layer of
//!   slow motion (all R and G in 0..1, no pixel at R = G = 0) as 8-bit.
//! - **Show ▸ Confidence**: the pair's confidence (grey) and occlusion (red) over the in-between.
//!
//! Precedence: Vectors In, then Track Layer, then the mattes. Track Layer and Vectors In fields
//! skip Auto Rigidity and Warp Fix (they are the user's motion); the layered in-between has no
//! fail-safe hold, line layer or palette snap.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use effectcraft_flow::{FlowField, FlowOpts, LayerMatte, LayeredFlow, SynthOpts};
use effectcraft_keyframe::Value;
use effectcraft_project::ParamUi;

use crate::flow_lib::{Estimator, KeyHasher, PairFlow};
use crate::flow_retime::classic::{self, Prepared};
use crate::flow_retime::{Plan, Settings, SourcePos};
use crate::{Buf, EffectHost, Image, ParamSpec, Params, p, slider};

pub const FG_MATTE_1: &str = "fgMatte1";
pub const FG_MATTE_2: &str = "fgMatte2";
pub const AUTO_FG: &str = "autoFg";
pub const TRACK_LAYER: &str = "trackLayer";
pub const VECTORS_IN: &str = "vectorsIn";
pub const VECTORS_SCALE: &str = "vectorsScale";
/// Vectors In's decode ([`ENCODINGS`]; missing in older instances: Auto).
pub const VECTORS_ENCODING: &str = "vectorsEncoding";

/// Vectors Encoding's choices, in [`Encoding`]'s order.
pub const ENCODINGS: &[&str] = &["Auto", "Float", "8-bit"];

/// How Vectors In's pixels are read.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Encoding {
    /// 8-bit when every R and G lies in 0..1 and no visible pixel is at R = G = 0 ([`eight_bit`]).
    #[default]
    Auto,
    Float,
    EightBit,
}

/// The animation matte model Auto FG runs (`ai_matte::MODELS`).
pub const AUTO_FG_MODEL: &str = "isnet-anime";

/// The parameters, in their order in Effect Controls (after the guides).
pub fn params() -> Vec<ParamSpec> {
    vec![
        p(FG_MATTE_1, "FG Matte 1", Value::Layer(None), ParamUi::Layer),
        p(FG_MATTE_2, "FG Matte 2", Value::Layer(None), ParamUi::Layer),
        p(AUTO_FG, "Auto FG", Value::Bool(false), ParamUi::Checkbox),
        p(TRACK_LAYER, "Track Layer", Value::Layer(None), ParamUi::Layer),
        p(VECTORS_IN, "Vectors In", Value::Layer(None), ParamUi::Layer),
        p(VECTORS_SCALE, "Vectors Scale", Value::Scalar(1.0), slider(-100.0, 100.0, 0.0, 4.0, 2)),
        // appended: the indices before it stay.
        p(VECTORS_ENCODING, "Vectors Encoding", Value::Enum(0), crate::popup(ENCODINGS)),
    ]
}

/// The layers group's settings (missing in older instances: none set).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LayerSettings {
    pub fg: [Option<u64>; 2],
    pub auto_fg: bool,
    pub track: Option<u64>,
    pub vectors: Option<u64>,
    pub vectors_scale: f32,
    pub vectors_encoding: Encoding,
}

impl Default for LayerSettings {
    fn default() -> Self {
        LayerSettings { fg: [None, None], auto_fg: false, track: None, vectors: None, vectors_scale: 1.0, vectors_encoding: Encoding::Auto }
    }
}

impl LayerSettings {
    /// Anything of this group is on.
    pub fn any(&self) -> bool {
        self.fg.iter().any(Option::is_some) || self.auto_fg || self.track.is_some() || self.vectors.is_some()
    }
}

/// [`LayerSettings`] from an instance's parameters.
pub fn settings(pr: &Params) -> LayerSettings {
    let layer = |k: &str| pr.get(k).and_then(Value::as_layer);
    let scale = pr.get(VECTORS_SCALE).map_or(1.0, Value::as_f64);
    LayerSettings {
        fg: [layer(FG_MATTE_1), layer(FG_MATTE_2)],
        auto_fg: pr.get(AUTO_FG).is_some_and(Value::as_bool),
        track: layer(TRACK_LAYER),
        vectors: layer(VECTORS_IN),
        vectors_scale: if scale.is_finite() { scale as f32 } else { 1.0 },
        // An unknown choice reads Auto (as the instances saved before it).
        vectors_encoding: match pr.get(VECTORS_ENCODING).map(Value::as_enum) {
            Some(1) => Encoding::Float,
            Some(2) => Encoding::EightBit,
            _ => Encoding::Auto,
        },
    }
}

/// Flow Retime instance `g` may run Auto FG's matter (on, keyed on or driven by an
/// expression): what the render's disk salt asks.
pub fn uses_matter(g: &effectcraft_project::PropGroup) -> bool {
    let on = Value::Bool(true);
    g.prop(AUTO_FG).is_some_and(|p| p.expr.is_some() || p.value == on || p.keys.iter().any(|k| k.value == on))
}

/// The step a final render names when Auto FG's matte fails ([`EffectHost::ai_step_failed`]).
pub fn matte_failure(why: &str) -> String {
    format!("An AI step failed: Auto FG matte ({why})")
}

/// The header's note while a draft waits for an Auto FG matte.
pub const PENDING_NOTE: &str = "fgMattePending";

/// Why Auto FG has no matte without the matte model.
pub const NO_MATTE_MODEL: &str = "the animation matte model isn't available: Help > AI Add-ons";

// ---------------------------------------------------------------- caches

/// The layered fields' RAM budget.
pub const CACHE_BYTES: usize = 384 << 20;

struct Cache {
    map: HashMap<u64, Arc<LayeredFlow>>,
    order: VecDeque<u64>,
    bytes: usize,
}

fn cache() -> &'static Mutex<Cache> {
    static C: OnceLock<Mutex<Cache>> = OnceLock::new();
    C.get_or_init(|| Mutex::new(Cache { map: HashMap::new(), order: VecDeque::new(), bytes: 0 }))
}

fn cached(key: u64) -> Option<Arc<LayeredFlow>> {
    cache().lock().unwrap_or_else(PoisonError::into_inner).map.get(&key).cloned()
}

fn insert(key: u64, lf: LayeredFlow) -> Arc<LayeredFlow> {
    let lf = Arc::new(lf);
    let n = lf.bytes();
    if n > CACHE_BYTES / 4 {
        return lf;
    }
    let mut c = cache().lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(old) = c.map.insert(key, lf.clone()) {
        c.bytes = c.bytes.saturating_sub(old.bytes());
        c.order.retain(|k| *k != key);
    }
    c.bytes += n;
    c.order.push_back(key);
    while c.bytes > CACHE_BYTES {
        let Some(k) = c.order.pop_front() else { break };
        if let Some(old) = c.map.remove(&k) {
            c.bytes = c.bytes.saturating_sub(old.bytes());
        }
    }
    lf
}

/// Drop every layered field and the pending notes (Edit ▸ Purge, `classic::clear_cache`).
pub fn purge() {
    let mut c = cache().lock().unwrap_or_else(PoisonError::into_inner);
    c.map.clear();
    c.order.clear();
    c.bytes = 0;
    drop(c);
    pending().lock().unwrap_or_else(PoisonError::into_inner).clear();
}

fn pending() -> &'static Mutex<HashSet<u64>> {
    static P: OnceLock<Mutex<HashSet<u64>>> = OnceLock::new();
    P.get_or_init(|| Mutex::new(HashSet::new()))
}

fn set_pending(source: u64, on: bool) {
    let mut p = pending().lock().unwrap_or_else(PoisonError::into_inner);
    if on {
        p.insert(source);
    } else {
        p.remove(&source);
    }
}

/// A draft of the layer whose source is `source` (`flow_fix::source_identity`, else
/// [`SourcePos::id`]) showed the unseparated result because an Auto FG matte isn't made yet (the
/// header's [`PENDING_NOTE`]).
pub fn matte_pending(source: u64) -> bool {
    pending().lock().unwrap_or_else(PoisonError::into_inner).contains(&source)
}

// ---------------------------------------------------------------- the drawings' layers

/// The first layer time showing drawing `d` (Flow Retime's position at the comp frames, the
/// guides' rule: `flow_guides::drawing_time`, from the comp frame at or before the time rendered),
/// or `None`.
fn time_of(h: &dyn EffectHost, s: &Settings, d: i64) -> Option<f64> {
    let (t, fps) = h.layer_time()?;
    // On the comp frame grid (a sub-frame sample finds the same times as its frame).
    let t = if fps > 0.0 && fps.is_finite() && t.is_finite() { (t * fps + 1e-6).floor() / fps } else { t };
    let pos = |lt: f64| {
        let sp = h.source_position(lt)?;
        crate::flow_retime::position_at(lt, s, &sp, fps, |secs| h.source_frame_at_seconds(secs)).map(|(i, w)| i as f64 + w)
    };
    crate::flow_guides::drawing_time(&pos, d, t, fps)
}

/// Layer `id` at drawing `d`'s time, `w × h`, and its size in layer pixels.
fn layer_at_drawing(h: &dyn EffectHost, s: &Settings, id: u64, d: i64, (w, hh): (u32, u32)) -> Option<(Arc<Image>, [f64; 2])> {
    h.flow_layer(id, time_of(h, s, d)?, w, hh)
}

fn alpha(img: &Image) -> Vec<f32> {
    img.data.iter().map(|p| if p[3].is_finite() { p[3].clamp(0.0, 1.0) } else { 0.0 }).collect()
}

fn digest_plane(v: &[f32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for b in v.iter().flat_map(|x| x.to_bits().to_le_bytes()) {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// What an Auto FG matte of a working frame is.
enum Auto {
    Got(Vec<f32>),
    /// A draft without it in the cache.
    Pending,
    /// No model, or it failed (why).
    Failed(String),
}

/// The matter reads `img` (working space `ms`) as encoded sRGB
/// ([`crate::ai_matte::model_frame`]); the draft's key is that frame's digest too.
fn auto_matte(img: &Image, draft: bool, ms: crate::ai_matte::ModelSpace) -> Auto {
    let Some(m) = crate::ai_matte::matter() else { return Auto::Failed(NO_MATTE_MODEL.to_string()) };
    let frame = ms.conversion().map(|_| crate::ai_matte::model_frame(img, ms));
    let img = frame.as_ref().unwrap_or(img);
    if draft {
        let key = crate::ai_matte::matte_key(m.identity(), AUTO_FG_MODEL, crate::ai_filters::digest(img));
        return match crate::ai_matte::cached(key) {
            Some(x) => Auto::Got(x.data.clone()),
            None => Auto::Pending,
        };
    }
    match crate::ai_matte::matte_map(AUTO_FG_MODEL, img) {
        Some(x) if x.data.len() == img.data.len() => Auto::Got(x.data.clone()),
        _ => Auto::Failed("the animation matte failed (Help > AI Add-ons > Details for experts shows why)".to_string()),
    }
}

/// Drawings `a`, `b`'s frames at the working size (in the drawings' order).
fn working(h: &dyn EffectHost, a: i64, b: i64) -> Option<(Image, Image)> {
    let (pa, pb) = (h.flow_pixels(a)?, h.flow_pixels(b)?);
    if (pa.width, pa.height) != (pb.width, pb.height) || pa.width == 0 || pa.height == 0 {
        return None;
    }
    Some((effectcraft_flow::to_working(&pa, pa.width, pa.height), effectcraft_flow::to_working(&pb, pb.width, pb.height)))
}

/// The FG mattes of drawings `a`, `b` at the working size `size` (FG Matte 1, or Auto FG's, then
/// FG Matte 2). `Err`: a final render must stop (why); a draft's pending Auto FG notes it.
fn mattes(h: &dyn EffectHost, s: &Settings, sp: &SourcePos, a: i64, b: i64, wa: &Image, wb: &Image) -> Result<Vec<LayerMatte>, Option<String>> {
    let ls = &s.layers;
    let size = (wa.width, wa.height);
    let n = wa.data.len();
    let mut out = vec![];
    let from_layer = |id: u64| -> Option<LayerMatte> {
        let (ia, _) = layer_at_drawing(h, s, id, a, size)?;
        let (ib, _) = layer_at_drawing(h, s, id, b, size)?;
        let m = LayerMatte { a: alpha(&ia), b: alpha(&ib) };
        (m.a.len() == n && m.b.len() == n).then_some(m)
    };
    match ls.fg[0] {
        Some(id) => out.extend(from_layer(id)),
        None if ls.auto_fg => {
            let draft = h.draft();
            let key = h.fix_source().unwrap_or(sp.id);
            let ms = h.model_space();
            match (auto_matte(wa, draft, ms), auto_matte(wb, draft, ms)) {
                (Auto::Got(ma), Auto::Got(mb)) => {
                    set_pending(key, false);
                    out.push(LayerMatte { a: ma, b: mb });
                }
                (Auto::Failed(why), _) | (_, Auto::Failed(why)) => return Err(Some(why)),
                _ => {
                    set_pending(key, true);
                    return Err(None);
                }
            }
        }
        None => {}
    }
    if let Some(id) = ls.fg[1] {
        out.extend(from_layer(id));
    }
    Ok(out)
}

fn key_of(parts: &[u64]) -> u64 {
    let mut k = KeyHasher::new();
    k.write_str("ec.flow.layers");
    k.write_u64(u64::from(effectcraft_flow::LAYERS_VERSION));
    parts.iter().for_each(|p| k.write_u64(*p));
    let v = k.finish().0;
    (v as u64) ^ ((v >> 64) as u64)
}

/// The cached field of `key`, else (not in a draft) `make`'s, kept.
fn get_or_make(key: u64, h: &dyn EffectHost, make: impl FnOnce() -> Option<LayeredFlow>) -> Option<Arc<LayeredFlow>> {
    if let Some(hit) = cached(key) {
        return Some(hit);
    }
    if h.draft() {
        // A draft's miss (the pair's own flow or the cross-fade stands in until a
        // render makes the field) is provisional, as `classic::pair_field`'s.
        h.provisional();
        return None;
    }
    Some(insert(key, make()?))
}

// ---------------------------------------------------------------- the in-between

/// The in-between `w` of the way from drawing `a` (`fa`, as the layer shows it) to `b` (`fb`) with
/// this group's settings: Vectors In, Track Layer or the layered synthesis (module docs). `None`:
/// none of them applies here (the caller's unlayered path runs).
#[allow(clippy::too_many_arguments)]
pub fn prepare(h: &dyn EffectHost, s: &Settings, sp: &SourcePos, a: i64, b: i64, w: f64, fa: &Buf, fb: &Buf, est: &dyn Estimator) -> Option<Prepared> {
    // The fields (`fields`) shared with the in-between's motion.
    Some(match fields(h, s, sp, a, b, est)? {
        LayerFields::One(field) => Prepared::Synth {
            lo: fa.clone(),
            hi: fb.clone(),
            flow: Arc::new(PairFlow { field, dissimilarity: 0.0 }),
            t: w as f32,
            drawings: [a, b],
            source: sp.id,
            depth: None,
        },
        LayerFields::Layered(lf) => {
            let (rw, rh) = (fa.img.width as usize, fa.img.height as usize);
            let scaled = lf.scaled_to(rw, rh);
            let k = if lf.w > 0 { rw as f64 / lf.w as f64 } else { 1.0 };
            let img = effectcraft_flow::synth_layered(&fa.img, &fb.img, &scaled, w as f32, &SynthOpts::scaled(s.hold_below, k));
            Prepared::Done(Buf { img, offset: fa.offset, scale: fa.scale, draw_scale: fa.draw_scale })
        }
    })
}

/// What this group gives drawing pair `a` → `b` (the drawings' order, the working
/// size).
#[derive(Debug, PartialEq)] // Carried in `flow_retime::Inbetween`
pub enum LayerFields {
    /// Vectors In's or Track Layer's field: the in-between is synthesised on it.
    One(FlowField),
    /// The FG mattes' layered field: the in-between is the layers' composite.
    Layered(Arc<LayeredFlow>),
}

impl LayerFields {
    /// A content digest of the fields (and the layered mattes): what a cache of
    /// things made on them (Flow-warped depth) is keyed by.
    pub fn digest(&self) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut k = std::collections::hash_map::DefaultHasher::new();
        let field = |f: &FlowField, k: &mut std::collections::hash_map::DefaultHasher| {
            (f.w, f.h).hash(k);
            f.fw.iter().chain(&f.bw).flatten().for_each(|v| v.to_bits().hash(k));
        };
        match self {
            LayerFields::One(f) => field(f, &mut k),
            LayerFields::Layered(lf) => {
                (1u8, lf.w, lf.h).hash(&mut k);
                std::iter::once(&lf.bg).chain(&lf.fg).for_each(|f| field(f, &mut k));
                lf.mattes.iter().for_each(|m| (digest_plane(&m.a), digest_plane(&m.b)).hash(&mut k));
            }
        }
        k.finish()
    }
}

/// [`prepare`]'s field of drawings `a`, `b` (module docs; precedence Vectors In,
/// Track Layer, the mattes). `None`: none of them applies here.
pub fn fields(h: &dyn EffectHost, s: &Settings, sp: &SourcePos, a: i64, b: i64, est: &dyn Estimator) -> Option<LayerFields> {
    let ls = s.layers;
    if !ls.any() || !s.interp.classic() {
        return None;
    }
    let (wa, wb) = working(h, a, b)?;
    let size = (wa.width, wa.height);
    if let Some(id) = ls.vectors {
        return vectors_field(h, s, id, a, b, size).map(LayerFields::One);
    }
    let opts = FlowOpts::prepped(s.prep);
    if let Some(id) = ls.track {
        let (ta, _) = layer_at_drawing(h, s, id, a, size)?;
        let (tb, _) = layer_at_drawing(h, s, id, b, size)?;
        let key = key_of(&[1, opts.hash(), crate::ai_filters::digest(&ta), crate::ai_filters::digest(&tb)]);
        let lf = get_or_make(key, h, || {
            let (field, _) = est.good_with(&ta, &tb, &opts, None)?;
            // Packed as the flow library keeps a pair's field (1/16 px): the same field as the
            // layer's own flow on an identical copy.
            let field = field.pack().unpack();
            Some(LayeredFlow { w: field.w, h: field.h, bg: field, fg: vec![], mattes: vec![] })
        })?;
        return Some(LayerFields::One(lf.bg.clone()));
    }
    let ms = match mattes(h, s, sp, a, b, &wa, &wb) {
        Ok(m) if !m.is_empty() => m,
        Ok(_) => return None,
        Err(why) => {
            if let Some(why) = why.filter(|_| !h.draft()) {
                h.ai_step_failed(&matte_failure(&why));
            }
            return None;
        }
    };
    let mut parts = vec![2, opts.hash(), crate::ai_filters::digest(&wa), crate::ai_filters::digest(&wb)];
    parts.extend(ms.iter().flat_map(|m| [digest_plane(&m.a), digest_plane(&m.b)]));
    let lf = get_or_make(key_of(&parts), h, || effectcraft_flow::estimate_layered(&wa, &wb, &ms, &opts).ok())?;
    Some(LayerFields::Layered(lf))
}

/// One vector of a Vectors In pixel: float, or 8-bit (0.5 grey = 0, ±128 px) when `eight`.
fn vector(p: [f32; 4], eight: bool) -> [f32; 2] {
    let c = |v: f32| {
        if !v.is_finite() {
            0.0
        } else if eight {
            (v - 0.5) * 256.0
        } else {
            v
        }
    };
    [c(p[0]), c(p[1])]
}

/// The Vectors In layer read as 8-bit: every R and G in 0..1, and no
/// visible pixel at exactly R = G = 0: that is a float layer's "no motion" (8-bit's is 0.5 grey,
/// its 0 −128 px), so a still float layer isn't read as −128 px everywhere.
fn eight_bit(img: &Image) -> bool {
    img.data.iter().all(|p| (0.0..=1.0).contains(&p[0]) && (0.0..=1.0).contains(&p[1])) && !img.data.iter().any(|p| p[3] > 0.0 && p[0] == 0.0 && p[1] == 0.0)
}

/// Vectors In's field of drawings `a` → `b` at the working size `size` (module docs).
pub fn vectors_field(h: &dyn EffectHost, s: &Settings, id: u64, a: i64, b: i64, size: (u32, u32)) -> Option<FlowField> {
    let (va, la) = layer_at_drawing(h, s, id, a, size)?;
    let (vb, lb) = layer_at_drawing(h, s, id, b, size)?;
    Some(vectors_from_as(&va, la, &vb, lb, s.layers.vectors_scale, s.layers.vectors_encoding))
}

/// The field from vector images `va` (drawing A's time, its layer `la` px) and `vb` (B's), both
/// at the working size, × `scale`.
pub fn vectors_from(va: &Image, la: [f64; 2], vb: &Image, lb: [f64; 2], scale: f32) -> FlowField {
    vectors_from_as(va, la, vb, lb, scale, Encoding::Auto)
}

/// [`vectors_from`] with the pixels read as `enc` says.
pub fn vectors_from_as(va: &Image, la: [f64; 2], vb: &Image, lb: [f64; 2], scale: f32, enc: Encoding) -> FlowField {
    let (w, h) = (va.width as usize, va.height as usize);
    let mut f = FlowField::zero(w, h);
    if (vb.width, vb.height) != (va.width, va.height) {
        return f;
    }
    let k = |l: [f64; 2]| {
        let kk = |n: usize, s: f64| if s > 0.0 && s.is_finite() { (n as f64 / s) as f32 } else { 1.0 };
        [kk(w, l[0]) * scale, kk(h, l[1]) * scale]
    };
    let (ka, kb) = (k(la), k(lb));
    let eight = |img: &Image| match enc {
        Encoding::Auto => eight_bit(img),
        Encoding::Float => false,
        Encoding::EightBit => true,
    };
    let (ea, eb) = (eight(va), eight(vb));
    for i in 0..w * h {
        let (u, v) = (vector(va.data[i], ea), vector(vb.data[i], eb));
        f.fw[i] = [u[0] * ka[0], u[1] * ka[1]];
        f.bw[i] = [-v[0] * kb[0], -v[1] * kb[1]];
    }
    f
}

// ---------------------------------------------------------------- Show ▸ Confidence

/// Show ▸ Confidence: the in-between (Motion Weighted / Cel Synth; other modes: the nearer
/// drawing, no model request) with the pair's confidence moved to it (grey, dark = unsure) and its
/// occluded pixels in red. A drawing, or a pair without a flow (a draft before it is measured):
/// the frame as it is.
pub fn confidence_view(h: &dyn EffectHost, s: &Settings, sp: &SourcePos, plan: Plan) -> Option<Buf> {
    let (a, b, w) = match plan {
        Plan::Frame(k) => return h.self_frame(k, 0),
        Plan::Blend { a, b, w } => return h.self_frame(if w < 0.5 { a } else { b }, 0),
        Plan::Pair { a, b, w, .. } => (a, b, w),
    };
    let frame = if s.interp.classic() { classic::inbetween(h, s, sp, a, b, w) } else { None };
    let frame = frame.or_else(|| h.self_frame(if w < 0.5 { a } else { b }, 0))?;
    let (quality, prep) = if s.interp.classic() { (s.quality, s.prep) } else { (crate::flow_retime::Quality::Good, effectcraft_flow::Prep::None) };
    let est = crate::flow_lib::estimator();
    // The guided flow the in-between was made on (as Show ▸ Warp's).
    let guides = if s.interp.classic() { crate::flow_guides::pair(h, s, a, b) } else { None };
    // Vectors In's, Track Layer's or the layered field when the in-between
    // was made on one (not the pair's own flow, which it didn't use).
    match if s.interp.classic() { fields(h, s, sp, a, b, &*est) } else { None } {
        Some(LayerFields::One(f)) => return Some(confidence_over(frame, &f, w as f32)),
        Some(LayerFields::Layered(lf)) => return Some(confidence_over(frame, &layered_view(&lf), w as f32)),
        None => {}
    }
    let Some((pf, swapped)) = classic::host_flow_guided(h, sp.id, a, b, quality, prep, &*est, h.draft(), guides.as_ref()) else { return Some(frame) };
    let t = (if swapped { 1.0 - w } else { w }) as f32;
    Some(confidence_over(frame, &pf.field, t))
}

/// Show ▸ Confidence's field of a layered pair: each pixel's vector,
/// confidence and occlusion from the topmost layer owning it on drawing A (FG 1, FG 2, else the
/// background; `flow::layers::layer_weights`).
fn layered_view(lf: &LayeredFlow) -> FlowField {
    let n = lf.w * lf.h;
    let lw = effectcraft_flow::layers::layer_weights(&lf.mattes, n);
    let all: Vec<&FlowField> = std::iter::once(&lf.bg).chain(lf.fg.iter()).collect();
    let mut out = lf.bg.clone();
    if lw.len() != all.len() || all.iter().any(|f| f.fw.len() != n || f.conf.len() != n || f.occ_fw.len() != n) {
        return out;
    }
    for i in 0..n {
        if let Some(f) = (1..all.len()).find(|k| lw[*k].0.get(i).is_some_and(|v| *v >= effectcraft_flow::layers::LAYER_MIN)).map(|k| all[k]) {
            (out.fw[i], out.conf[i], out.occ_fw[i]) = (f.fw[i], f.conf[i], f.occ_fw[i]);
        }
    }
    out
}

/// `frame` with the confidence of `f` moved `t` of the way along `fw` (a nearest splat; an
/// occluded source pixel wins its cell) as a grey tint, occlusion in red.
pub fn confidence_over(frame: Buf, f: &FlowField, t: f32) -> Buf {
    let Buf { mut img, offset, scale, draw_scale } = frame;
    let (fw, fh) = (f.w, f.h);
    let n = fw * fh;
    let (w, h) = (img.width as usize, img.height as usize);
    if n == 0 || w == 0 || h == 0 || f.fw.len() != n || f.conf.len() != n || f.occ_fw.len() != n || !t.is_finite() {
        return Buf { img, offset, scale, draw_scale };
    }
    // -1 nothing landed, 0..1 confidence, 2 occluded.
    let mut grid = vec![-1.0f32; n];
    for i in 0..n {
        let v = f.fw[i];
        let (qx, qy) = ((i % fw) as f32 + 0.5 + t * v[0], (i / fw) as f32 + 0.5 + t * v[1]);
        if !(qx >= 0.0 && qy >= 0.0 && qx < fw as f32 && qy < fh as f32) {
            continue;
        }
        let c = (qy as usize).min(fh - 1) * fw + (qx as usize).min(fw - 1);
        let val = if f.occ_fw[i] {
            2.0
        } else if f.conf[i].is_finite() {
            f.conf[i].clamp(0.0, 1.0)
        } else {
            0.0
        };
        if val > grid[c] {
            grid[c] = val;
        }
    }
    for y in 0..h {
        let sy = (((y as f64 + 0.5) * fh as f64 / h as f64) as usize).min(fh - 1);
        for x in 0..w {
            let sx = (((x as f64 + 0.5) * fw as f64 / w as f64) as usize).min(fw - 1);
            let g = grid[sy * fw + sx];
            let Some(p) = img.data.get_mut(y * w + x) else { continue };
            if g < 0.0 {
                continue;
            }
            let a = if p[3].is_finite() { p[3].clamp(0.0, 1.0) } else { 0.0 };
            let (c, k) = if g > 1.5 { ([1.0, 0.0, 0.0], 0.6) } else { ([g, g, g], 0.5) };
            *p = [p[0] * (1.0 - k) + c[0] * a * k, p[1] * (1.0 - k) + c[1] * a * k, p[2] * (1.0 - k) + c[2] * a * k, p[3]];
        }
    }
    Buf { img, offset, scale, draw_scale }
}

#[cfg(test)]
#[path = "flow_layers_tests.rs"]
mod tests;
