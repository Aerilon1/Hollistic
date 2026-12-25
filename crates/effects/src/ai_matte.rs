//! AI mattes (background removal).
//!
//! - **AI Matte** (`ec.ai.matte`, Keying): a matte model's foreground probability of the layer
//!   (ISNet trained for animation characters) becomes its alpha: **Replace Alpha** (the matte is the
//!   new alpha; colour kept), **Multiply Alpha** (the layer's own transparency stays: alpha ×
//!   matte), or **Show Matte** (the matte as an opaque grey picture, to check it). Threshold (0 =
//!   the soft matte; above, a hard cut at that level), Choke (layer pixels: positive shrinks,
//!   negative spreads), Feather (a blur of the matte, layer pixels) and Invert refine it. The
//!   layer's alpha leaves the comp, so an RGBA output module (PNG sequence, ProRes 4444) renders
//!   the cut-out.
//! - **The matte slot** ([`set_matter`]): what runs the models (the desktop app and the CLI
//!   install the ML worker's through `effectcraft-aibridge`). Results are kept in a process-wide
//!   content cache ([`matte_map`]): the same frame with the same model never runs the model twice
//!   (footage layers aren't in the renderer's layer cache), and the sliders re-refine instantly.
//!   A failure is never cached: the effect passes the layer through.
//! - **Roto Brush's "Animation matte" model** ([`AnimationMatteMask`], an
//!   `effectcraft_segment::MaskModel`): the same matte, prompted by the strokes: the matte's
//!   connected parts touched by a foreground stroke are kept (others dropped), so stroking one of
//!   two characters selects that one.

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex, OnceLock, PoisonError, RwLock};

use effectcraft_keyframe::Value;
use effectcraft_raster::Image;
use effectcraft_segment::{MaskModel, ModelInfo, Prompt, Task};
use rayon::prelude::*;

use crate::util::{Plane, gauss_plane};
use crate::{Buf, EffectCtx, EffectSpec, ParamUi, Params, num, p, popup, slider};

pub const MATTE_ID: &str = "ec.ai.matte";

/// The matte models (wire name, label): the ML worker's `segment` models in its order
/// (`effectcraft_ml_protocol::SEGMENT_MODELS`).
pub const MODELS: &[(&str, &str)] = &[("isnet-anime", "Animation Segmentation (ISNet)")];

/// What the matte does to the layer.
pub const OUTPUTS: [&str; 3] = ["Replace Alpha", "Multiply Alpha", "Show Matte"];

/// A matte: `width × height` foreground probabilities 0..1.
#[derive(Clone, Debug, PartialEq)]
pub struct Matte {
    pub width: u32,
    pub height: u32,
    pub data: Vec<f32>,
}

impl Matte {
    /// Bilinear sample at `(x, y)` in matte pixels (centres at +0.5), clamped to the edge.
    pub fn sample(&self, x: f64, y: f64) -> f32 {
        let (w, h) = (self.width as i64, self.height as i64);
        if w == 0 || h == 0 {
            return 0.0;
        }
        let at = |xi: i64, yi: i64| self.data.get((yi.clamp(0, h - 1) * w + xi.clamp(0, w - 1)) as usize).copied().unwrap_or(0.0);
        let (fx, fy) = (x - 0.5, y - 0.5);
        let (x0, y0) = (fx.floor(), fy.floor());
        let (tx, ty) = ((fx - x0) as f32, (fy - y0) as f32);
        let (xi, yi) = (x0 as i64, y0 as i64);
        let top = at(xi, yi) * (1.0 - tx) + at(xi.saturating_add(1), yi) * tx;
        let bot = at(xi, yi.saturating_add(1)) * (1.0 - tx) + at(xi.saturating_add(1), yi.saturating_add(1)) * tx;
        top * (1.0 - ty) + bot * ty
    }

    /// The matte resampled to `w × h` (bilinear).
    pub fn resized(&self, w: u32, h: u32) -> Matte {
        if w == self.width && h == self.height {
            return self.clone();
        }
        let (kx, ky) = (self.width as f64 / w.max(1) as f64, self.height as f64 / h.max(1) as f64);
        let mut data = vec![0f32; w as usize * h as usize];
        data.par_chunks_mut((w as usize).max(1)).enumerate().for_each(|(y, row)| {
            for (x, o) in row.iter_mut().enumerate() {
                *o = self.sample((x as f64 + 0.5) * kx, (y as f64 + 0.5) * ky);
            }
        });
        Matte { width: w, height: h, data }
    }
}

/// What runs the matte models (the app installs one; see the module docs).
pub trait Matter: Send + Sync {
    /// Identity of the matter's output, its state included (a fallback moves it), for the keys
    /// of composites holding its results.
    fn fingerprint(&self) -> u64;
    /// Identity of what a successful [`matte`](Self::matte) returns (the content cache's key).
    fn identity(&self) -> u64 {
        self.fingerprint()
    }
    /// The matte of each of `frames` (premultiplied RGBA, the model sees their colour,
    /// transparent pixels as black) at the frames' size with model `model` ([`MODELS`] wire
    /// name), or `None` (not cached).
    fn matte(&self, model: &str, frames: &[&Image]) -> Option<Vec<Matte>>;
    /// Whether `model`'s files are on this PC (no worker is started).
    fn installed(&self, _model: &str) -> bool {
        true
    }
    /// Draft renders (scrubbing) matte too; off = the layer passes through while
    /// scrubbing.
    fn on_draft(&self) -> bool {
        true
    }
}

fn slot() -> &'static RwLock<Option<Arc<dyn Matter>>> {
    static S: OnceLock<RwLock<Option<Arc<dyn Matter>>>> = OnceLock::new();
    S.get_or_init(|| RwLock::new(None))
}

/// Install (or remove) the process-wide matter.
pub fn set_matter(m: Option<Arc<dyn Matter>>) {
    match slot().write() {
        Ok(mut g) => *g = m,
        Err(p) => *p.into_inner() = m,
    }
}

/// The installed matter.
pub fn matter() -> Option<Arc<dyn Matter>> {
    match slot().read() {
        Ok(g) => g.clone(),
        Err(p) => p.into_inner().clone(),
    }
}

/// [`Matter::fingerprint`] of the installed matter (0 without one): the renderer folds it into
/// the keys of layers that use the AI Matte effect.
pub fn matter_fingerprint() -> u64 {
    matter().map_or(0, |m| m.fingerprint())
}

/// The content cache's budget.
pub const CACHE_BYTES: usize = 256 << 20;

struct Cache {
    map: HashMap<u64, Arc<Matte>>,
    order: VecDeque<u64>,
    bytes: usize,
}

fn cache() -> &'static Mutex<Cache> {
    static C: OnceLock<Mutex<Cache>> = OnceLock::new();
    C.get_or_init(|| Mutex::new(Cache { map: HashMap::new(), order: VecDeque::new(), bytes: 0 }))
}

fn bytes_of(m: &Matte) -> usize {
    m.data.len().saturating_mul(4)
}

/// A cached matte by its key ([`matte_key`]).
pub fn cached(key: u64) -> Option<Arc<Matte>> {
    cache().lock().unwrap_or_else(PoisonError::into_inner).map.get(&key).cloned()
}

fn insert(key: u64, m: Arc<Matte>) {
    let n = bytes_of(&m);
    if n > CACHE_BYTES / 4 {
        return;
    }
    let mut c = cache().lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(old) = c.map.insert(key, m) {
        c.bytes = c.bytes.saturating_sub(bytes_of(&old));
        c.order.retain(|k| *k != key);
    }
    c.bytes += n;
    c.order.push_back(key);
    while c.bytes > CACHE_BYTES {
        let Some(k) = c.order.pop_front() else { break };
        if let Some(old) = c.map.remove(&k) {
            c.bytes = c.bytes.saturating_sub(bytes_of(&old));
        }
    }
}

/// Drop every cached matte (Edit ▸ Purge).
pub fn purge() {
    let mut c = cache().lock().unwrap_or_else(PoisonError::into_inner);
    c.map.clear();
    c.order.clear();
    c.bytes = 0;
}

/// The content cache key of `model` on a frame with `digest` ([`crate::ai_filters::digest`]) by
/// matter `identity`.
pub fn matte_key(identity: u64, model: &str, digest: u64) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    (0x0a1_3a77e_u64, identity, model, digest).hash(&mut h);
    h.finish()
}

/// The matte of `frame`, from the cache or the installed matter (cached when it succeeds).
/// `None` without a matter, for an empty frame, or when it fails.
pub fn matte_map(model: &str, frame: &Image) -> Option<Arc<Matte>> {
    matte_map_kept(model, frame, true)
}

/// [`matte_map`] that caches a new matte only with `keep` (Remove Background's animation
/// assist: a frame read without a failed AI step keeps nothing); a cached one still answers.
pub fn matte_map_kept(model: &str, frame: &Image, keep: bool) -> Option<Arc<Matte>> {
    let m = matter()?;
    if frame.is_empty() {
        return None;
    }
    let key = matte_key(m.identity(), model, crate::ai_filters::digest(frame));
    if let Some(hit) = cached(key) {
        return Some(hit);
    }
    let out =
        m.matte(model, &[frame])?.into_iter().next().filter(|x| x.width == frame.width && x.height == frame.height && x.data.len() == frame.data.len())?;
    let out = Arc::new(out);
    if keep {
        insert(key, out.clone());
    }
    Some(out)
}

// ---------------------------------------------------------------- refining

/// How the matte is refined and applied.
#[derive(Clone, Debug, PartialEq)]
pub struct Settings {
    pub model: &'static str,
    /// 0 Replace Alpha, 1 Multiply Alpha, 2 Show Matte.
    pub output: u32,
    /// 0..1; 0 keeps the soft matte.
    pub threshold: f32,
    /// Buffer pixels: positive shrinks, negative spreads.
    pub choke: f64,
    /// Buffer pixels of blur.
    pub feather: f64,
    pub invert: bool,
}

/// AI Matte's settings from its parameters (`scale`: buffer pixels per layer pixel).
pub fn settings(pr: &Params, scale: f64) -> Settings {
    let model = MODELS.get(pr.e("model") as usize).or(MODELS.first()).map_or("isnet-anime", |m| m.0);
    let scale = if scale.is_finite() && scale > 0.0 { scale } else { 1.0 };
    Settings {
        model,
        output: pr.e("output").min(OUTPUTS.len() as u32 - 1),
        threshold: (pr.f("threshold") / 100.0).clamp(0.0, 1.0) as f32,
        choke: pr.f("choke").clamp(-100.0, 100.0) * scale,
        feather: pr.f("feather").clamp(0.0, 200.0) * scale,
        invert: pr.b("invert"),
    }
}

/// Erode (`r > 0`) or dilate (`r < 0`) a plane with a square window of radius `|r|` (rounded),
/// separably.
pub fn choke(p: &Plane, r: f64) -> Plane {
    let k = r.abs().round() as usize;
    if k == 0 || p.w == 0 || p.h == 0 {
        return p.clone();
    }
    let erode = r > 0.0;
    let pick = |a: f32, b: f32| if erode { a.min(b) } else { a.max(b) };
    let pass = |src: &Plane| -> Plane {
        let mut out = Plane::new(src.w, src.h);
        out.data.par_chunks_mut(src.w).zip(src.data.par_chunks(src.w)).for_each(|(o, s)| {
            for (x, d) in o.iter_mut().enumerate() {
                let (lo, hi) = (x.saturating_sub(k), (x + k).min(s.len() - 1));
                *d = s[lo..=hi].iter().copied().fold(if erode { f32::INFINITY } else { f32::NEG_INFINITY }, pick);
            }
        });
        out
    };
    let rows = pass(p);
    pass(&rows.transpose()).transpose()
}

/// The refined matte (threshold, choke, feather, invert) at the matte's size.
pub fn refine(m: &Matte, s: &Settings) -> Vec<f32> {
    let (w, h) = (m.width as usize, m.height as usize);
    let mut p = Plane { w, h, data: m.data.iter().map(|v| if v.is_nan() { 0.0 } else { v.clamp(0.0, 1.0) }).collect() };
    if s.threshold > 0.0 {
        p.data.par_iter_mut().for_each(|v| *v = if *v >= s.threshold { 1.0 } else { 0.0 });
    }
    if s.choke.abs() >= 0.5 {
        p = choke(&p, s.choke);
    }
    if s.feather > 0.05 {
        p = gauss_plane(&p, s.feather / 2.0, s.feather / 2.0);
    }
    if s.invert {
        p.data.par_iter_mut().for_each(|v| *v = 1.0 - *v);
    }
    p.data.into_iter().map(|v| v.clamp(0.0, 1.0)).collect()
}

/// `img` with matte `m` (same size) applied by `output` (see [`Settings::output`]).
pub fn apply(img: &mut Image, m: &[f32], output: u32) {
    img.data.par_iter_mut().zip(m.par_iter()).for_each(|(px, a)| {
        let a = *a;
        match output {
            // Show Matte: an opaque grey picture.
            2 => *px = [a, a, a, 1.0],
            // Multiply Alpha: premultiplied colour and alpha scale together.
            1 => *px = [px[0] * a, px[1] * a, px[2] * a, px[3] * a],
            // Replace Alpha: the straight colour under the new alpha.
            _ => {
                let old = px[3];
                let k = if old > 1e-6 { a / old } else { 0.0 };
                *px = [px[0] * k, px[1] * k, px[2] * k, a];
            }
        }
    });
}

// ---------------------------------------------------------------- the effect

pub fn specs() -> Vec<EffectSpec> {
    let models: Vec<&str> = MODELS.iter().map(|(_, l)| *l).collect();
    vec![EffectSpec {
        id: MATTE_ID,
        name: "AI Matte",
        category: "AI",
        params: vec![
            p("model", "Model", Value::Enum(0), popup(&models)),
            p("output", "Output", Value::Enum(0), popup(&OUTPUTS)),
            p("threshold", "Threshold", num(0.0), slider(0.0, 100.0, 0.0, 100.0, 1)),
            p("choke", "Choke", num(0.0), slider(-100.0, 100.0, -20.0, 20.0, 1)),
            p("feather", "Feather", num(0.0), slider(0.0, 200.0, 0.0, 50.0, 1)),
            p("invert", "Invert Matte", Value::Bool(false), ParamUi::Checkbox),
        ],
        render,
        gpu: false,
        float: true,
    }]
}

/// The working space a model's frames come from. The models were trained on 8-bit
/// sRGB images, so [`model_frame`] converts the working space to encoded sRGB (primaries and
/// curve) with the colour pipeline's [`Conversion`](effectcraft_color::Conversion).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct ModelSpace {
    /// The managed working space (`None`: unmanaged, sRGB).
    pub space: Option<effectcraft_color::ColorSpace>,
    /// Working-space pixels are linear light.
    pub linear: bool,
}

impl ModelSpace {
    /// The working space an effect renders in.
    pub fn of(env: &crate::EffectEnv) -> ModelSpace {
        ModelSpace { space: env.working_space, linear: env.working_linear }
    }

    /// Working space → encoded sRGB, on straight colour; `None`: the frames are sRGB already.
    pub fn conversion(self) -> Option<effectcraft_color::Conversion> {
        use effectcraft_color::{ColorSpace, Conversion};
        Conversion::new(self.space.unwrap_or(ColorSpace::Srgb), self.linear, ColorSpace::Srgb, false)
    }

    /// The working space when the models read its frames other than an sRGB one's (the sRGB
    /// curve alone when linear, in earlier versions): what cache keys made from model frames fold in.
    /// `None` for sRGB, unmanaged and linear Rec. 709 (sRGB's primaries), whose keys stay.
    pub fn wide(self) -> Option<effectcraft_color::ColorSpace> {
        let ws = self.space?;
        (self.conversion() != ModelSpace { space: None, linear: self.linear }.conversion()).then_some(ws)
    }

    /// What a key made from model frames folds in for [`ModelSpace::wide`]'s space (0: nothing).
    pub fn salt(self) -> u64 {
        self.wide().map_or(0, |ws| {
            let mut h: u64 = 0xcbf2_9ce4_8422_2325;
            for b in b"2964 model space ".iter().chain(ws.id().as_bytes()) {
                h = (h ^ u64::from(*b)).wrapping_mul(0x0100_0000_01b3);
            }
            h
        })
    }
}

impl From<bool> for ModelSpace {
    /// An sRGB working space, linear or not (what a `linear` flag said in earlier versions).
    fn from(linear: bool) -> ModelSpace {
        ModelSpace { space: None, linear }
    }
}

/// Straight colour through [`ModelSpace::conversion`]: negative input is clipped
/// first (as the sRGB curve did before), and so is what a wider gamut leaves outside sRGB's.
#[inline]
pub fn to_model_rgb(conv: &effectcraft_color::Conversion, c: [f32; 3]) -> [f32; 3] {
    let o = conv.apply(c.map(|v| v.max(0.0)));
    if conv.matrix.is_some() { o.map(|v| v.max(0.0)) } else { o }
}

/// The frame the model sees: the working space as encoded sRGB (the model was trained on 8-bit
/// images; [`ModelSpace`]). (public).
pub fn model_frame(img: &Image, ms: ModelSpace) -> Image {
    let Some(conv) = ms.conversion() else {
        return img.clone();
    };
    let mut o = img.clone();
    o.data.par_iter_mut().for_each(|p| {
        // `Image` is premultiplied: the curve applies to the colour, not to
        // colour × alpha (soft edges would reach the model too bright).
        let a = p[3];
        let k = if a > 1e-6 && a < 0.999 { a } else { 1.0 };
        let c = to_model_rgb(&conv, [p[0] / k, p[1] / k, p[2] / k]);
        for (d, c) in p.iter_mut().zip(c) {
            *d = c * k;
        }
    });
    o
}

/// [`model_frame`] for a shared frame (an sRGB working space's is passed on).
pub fn model_pixels(img: std::sync::Arc<Image>, ms: ModelSpace) -> std::sync::Arc<Image> {
    if ms.conversion().is_some() { std::sync::Arc::new(model_frame(&img, ms)) } else { img }
}

fn render(ctx: &EffectCtx, mut b: Buf) -> Buf {
    let Some(m) = matter() else { return b };
    if b.img.is_empty() || crate::ai_draft_skip(ctx, m.on_draft()) {
        return b;
    }
    let s = settings(ctx.params, b.scale);
    let frame = model_frame(&b.img, ModelSpace::of(&ctx.env));
    let Some(m) = matte_map(s.model, &frame) else { return b };
    let refined = refine(&m, &s);
    apply(&mut b.img, &refined, s.output);
    b
}

// ---------------------------------------------------------------- Roto Brush

/// Roto Brush's "Animation matte" model (Settings ▸ Roto Brush): it runs in the AI runtime, so it
/// has no weights file of its own here (Window ▸ AI Engine downloads the model).
pub const ANIMATION_MATTE: ModelInfo = ModelInfo {
    id: "anime-matte",
    task: Task::Mask,
    name: "Animation matte (AI runtime)",
    description: "ISNet trained for animation characters (SkyTNT's anime-segmentation), run by the AI runtime. Finds whole characters; your strokes pick which one. Its model is the AI matte add-on (Help ▸ AI Add-ons).",
    authors: "SkyTNT (anime-segmentation), building on ISNet by Xuebin Qin et al.",
    licence: "Apache-2.0",
    licence_url: "https://huggingface.co/skytnt/anime-seg",
    homepage: "https://github.com/SkyTNT/anime-segmentation",
    url: "https://huggingface.co/skytnt/anime-seg/resolve/main/isnetis.onnx",
    source: "", // No checkpoint source of its own (the AI runtime downloads it)
    file_name: "isnetis.onnx",
    size: 176_069_933,
    sha256: "f15622d853e8260172812b657053460e20806f04b9e05147d49af7bed31a6e99",
};

/// [`ANIMATION_MATTE`] over the installed [`Matter`].
pub struct AnimationMatteMask;

impl MaskModel for AnimationMatteMask {
    fn info(&self) -> &'static ModelInfo {
        &ANIMATION_MATTE
    }

    fn segment(&self, rgb: &[[f32; 3]], w: usize, h: usize, prompt: &Prompt) -> effectcraft_segment::Result<Vec<f32>> {
        if w == 0 || h == 0 || rgb.len() != w * h {
            return Err("the frame is empty".into());
        }
        if matter().is_none() {
            return Err("the animation matte needs the AI runtime (Help ▸ AI Add-ons)".into());
        }
        let mut img = Image::new(w as u32, h as u32);
        img.data.par_iter_mut().zip(rgb.par_iter()).for_each(|(p, c)| *p = [c[0], c[1], c[2], 1.0]);
        let m = matte_map(MODELS[0].0, &img).ok_or("the animation matte failed (Help > AI Add-ons > Details for experts shows why)")?;
        Ok(pick_parts(&m.data, w, h, prompt))
    }
}

/// The matte's connected parts (≥ 0.5, 4-connected) under a foreground point of `prompt`, the
/// others' pixels dropped; the soft edge (< 0.5) stays. A prompt whose foreground points touch
/// no part leaves the matte as it is.
pub fn pick_parts(m: &[f32], w: usize, h: usize, prompt: &Prompt) -> Vec<f32> {
    let n = w * h;
    let on = |i: usize| m.get(i).is_some_and(|v| *v >= 0.5);
    let mut label = vec![u32::MAX; n];
    let mut next = 0u32;
    let mut stack = Vec::new();
    for start in 0..n {
        if label[start] != u32::MAX || !on(start) {
            continue;
        }
        label[start] = next;
        stack.push(start);
        while let Some(i) = stack.pop() {
            let (x, y) = (i % w, i / w);
            let mut visit = |j: usize| {
                if label[j] == u32::MAX && on(j) {
                    label[j] = next;
                    stack.push(j);
                }
            };
            if x > 0 {
                visit(i - 1);
            }
            if x + 1 < w {
                visit(i + 1);
            }
            if y > 0 {
                visit(i - w);
            }
            if y + 1 < h {
                visit(i + w);
            }
        }
        next += 1;
    }
    let at = |p: &[f32; 2]| -> Option<u32> {
        let (x, y) = (p[0].floor(), p[1].floor());
        if !(x >= 0.0 && y >= 0.0 && (x as usize) < w && (y as usize) < h) {
            return None;
        }
        label.get(y as usize * w + x as usize).copied().filter(|l| *l != u32::MAX)
    };
    let keep: Vec<u32> = prompt.points.iter().filter(|(_, fg)| *fg).filter_map(|(p, _)| at(p)).collect();
    if keep.is_empty() {
        return m.to_vec();
    }
    m.iter().zip(&label).map(|(v, l)| if *l == u32::MAX || keep.contains(l) { *v } else { 0.0 }).collect()
}

#[cfg(test)]
pub(crate) mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Matte = the frame's red channel; counts calls; fails on frames whose first pixel's green
    /// is 1.
    struct Fake {
        calls: AtomicUsize,
    }

    impl Matter for Fake {
        fn fingerprint(&self) -> u64 {
            0x0a77e
        }
        fn matte(&self, _model: &str, frames: &[&Image]) -> Option<Vec<Matte>> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            if frames.iter().any(|f| f.data.first().is_some_and(|p| p[1] == 1.0)) {
                return None;
            }
            Some(frames.iter().map(|f| Matte { width: f.width, height: f.height, data: f.data.iter().map(|p| p[0]).collect() }).collect())
        }
    }

    /// The slot is process-wide: tests that install a matter run one at a time.
    pub(crate) fn serial() -> std::sync::MutexGuard<'static, ()> {
        static L: Mutex<()> = Mutex::new(());
        L.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn ramp(w: u32, h: u32, g: f32) -> Image {
        let mut img = Image::new(w, h);
        for (i, p) in img.data.iter_mut().enumerate() {
            let x = (i as u32 % w) as f32 / (w - 1).max(1) as f32;
            *p = [x, g, 0.5, 1.0];
        }
        img
    }

    fn run(vals: &[(&str, Value)], img: Image) -> Image {
        crate::run_fx(MATTE_ID, vals, img, 0.5, crate::EffectEnv::default()).img
    }

    /// Without a matter the layer passes through; with one the matte becomes the alpha (Replace
    /// keeps the straight colour), Multiply keeps the layer's own transparency, Show Matte draws
    /// it; the same frame is matted once; a failure passes through and isn't cached.
    #[test]
    fn outputs_and_the_cache() {
        let _g = serial();
        purge();
        let img = ramp(5, 1, 0.25);
        set_matter(None);
        assert_eq!(run(&[], img.clone()).data, img.data);
        let f = Arc::new(Fake { calls: AtomicUsize::new(0) });
        set_matter(Some(f.clone()));
        let out = run(&[], img.clone());
        assert_eq!(out.data[0], [0.0, 0.0, 0.0, 0.0]);
        assert_eq!(out.data[4], [1.0, 0.25, 0.5, 1.0]);
        assert!((out.data[2][3] - 0.5).abs() < 1e-6 && (out.data[2][2] - 0.25).abs() < 1e-6, "premultiplied by the new alpha");
        let show = run(&[("output", Value::Enum(2))], img.clone());
        assert_eq!(show.data[2], [0.5, 0.5, 0.5, 1.0]);
        let inv = run(&[("output", Value::Enum(2)), ("invert", Value::Bool(true))], img.clone());
        assert_eq!(inv.data[0], [1.0, 1.0, 1.0, 1.0]);
        let hard = run(&[("output", Value::Enum(2)), ("threshold", num(60.0))], img.clone());
        assert_eq!(hard.data.iter().map(|p| p[0]).collect::<Vec<_>>(), [0.0, 0.0, 0.0, 1.0, 1.0]);
        assert_eq!(f.calls.load(Ordering::SeqCst), 1, "the sliders re-refine the cached matte");
        // Multiply keeps the layer's transparency.
        let mut half = img.clone();
        for p in &mut half.data {
            *p = [p[0] * 0.5, p[1] * 0.5, p[2] * 0.5, 0.5];
        }
        let mul = run(&[("output", Value::Enum(1))], half.clone());
        // The fake's matte is the premultiplied red (x · 0.5); at x = 1 the matte is 0.5.
        assert_eq!(mul.data[4], [0.25, 0.0625, 0.125, 0.25]);
        // A failure passes the layer through, uncached.
        let bad = ramp(5, 1, 1.0);
        assert_eq!(run(&[], bad.clone()).data, bad.data);
        assert_eq!(run(&[], bad.clone()).data, bad.data);
        assert_eq!(f.calls.load(Ordering::SeqCst), 4);
        set_matter(None);
    }

    #[test]
    fn choke_and_feather() {
        // A 7-wide bar of ones in a 15-wide row (3 rows).
        let w = 15;
        let data: Vec<f32> = (0..w * 3).map(|i| if (4..11).contains(&(i % w)) { 1.0 } else { 0.0 }).collect();
        let m = Matte { width: w as u32, height: 3, data };
        let base = Settings { model: "isnet-anime", output: 2, threshold: 0.0, choke: 0.0, feather: 0.0, invert: false };
        let count = |v: &[f32]| v[..w].iter().filter(|x| **x >= 0.5).count();
        assert_eq!(count(&refine(&m, &base)), 7);
        assert_eq!(count(&refine(&m, &Settings { choke: 2.0, ..base.clone() })), 3, "choke shrinks");
        assert_eq!(count(&refine(&m, &Settings { choke: -2.0, ..base.clone() })), 11, "a negative choke spreads");
        let f = refine(&m, &Settings { feather: 4.0, ..base.clone() });
        assert!(f[4] > 0.0 && f[4] < 1.0 && f[3] > 0.0, "the edge softens: {:?}", &f[..w]);
        assert!(f.iter().all(|v| (0.0..=1.0).contains(v)));
    }

    /// The Roto Brush model keeps the parts the foreground strokes touch.
    #[test]
    fn strokes_pick_the_parts() {
        // Two blobs in a 10 × 3 matte, a soft pixel between.
        let mut m = vec![0.0f32; 30];
        for y in 0..3 {
            for x in [1, 2, 7, 8] {
                m[y * 10 + x] = 1.0;
            }
            m[y * 10 + 5] = 0.3;
        }
        let p = |pts: &[([f32; 2], bool)]| Prompt { points: pts.to_vec(), ..Prompt::default() };
        let left = pick_parts(&m, 10, 3, &p(&[([1.5, 1.5], true), ([7.5, 1.5], false)]));
        assert_eq!((left[11], left[17], left[15]), (1.0, 0.0, 0.3));
        let both = pick_parts(&m, 10, 3, &p(&[([1.5, 1.5], true), ([8.5, 0.5], true)]));
        assert_eq!(both, m);
        assert_eq!(pick_parts(&m, 10, 3, &p(&[([5.5, 1.5], true)])), m, "no part touched: the matte as it is");
        assert_eq!(pick_parts(&m, 10, 3, &p(&[([-3.0, 99.0], true)])), m);
    }

    /// The Roto Brush model runs through the installed matter (errors without one).
    #[test]
    fn the_roto_model_uses_the_matter() {
        let _g = serial();
        purge();
        set_matter(None);
        let rgb = vec![[0.5f32, 0.0, 0.0]; 6];
        assert!(AnimationMatteMask.segment(&rgb, 3, 2, &Prompt::default()).is_err());
        let f = Arc::new(Fake { calls: AtomicUsize::new(0) });
        set_matter(Some(f.clone()));
        let m = AnimationMatteMask.segment(&rgb, 3, 2, &Prompt::default()).unwrap();
        assert_eq!(m, vec![0.5; 6]);
        assert_eq!(AnimationMatteMask.info().id, "anime-matte");
        assert!(AnimationMatteMask.segment(&rgb, 4, 2, &Prompt::default()).is_err(), "size mismatch");
        set_matter(None);
    }
}
