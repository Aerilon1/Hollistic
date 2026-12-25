//! What makes Remove Background's masks:
//! the [`CutoutModel`] slot (the desktop app installs the ML worker's, `aibridge::cutout`; tests a
//! mock), the embedding cache in front of it ([`embedding_for`]: a second click on a frame runs
//! no encoder) and [`decode_anchor`], which turns an anchor's prompts into the frame's mask in
//! [`crate::cutout_store`] (with the previous low-resolution logits as the mask prompt when the
//! anchor is being corrected).

use std::collections::VecDeque;
use std::sync::{Arc, Mutex, PoisonError, RwLock};

use effectcraft_effects::autocutout::{CutoutData, CutoutReq, Mask, Stroke, requests};

use crate::Image;
use effectcraft_cachestore::FileStore;

use crate::cutout_store::{self, Embedding};

/// A point prompt in the frame's pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Point {
    pub x: f32,
    pub y: f32,
    pub positive: bool,
}

/// What a decode asks for.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Decode {
    pub points: Vec<Point>,
    pub boxes: Vec<[f32; 4]>,
    /// The previous decode's `256 × 256` logits.
    pub mask_input: Option<Vec<f32>>,
    pub multimask: Option<bool>,
}

/// A decode's answer.
#[derive(Clone, Debug, PartialEq)]
pub struct Decoded {
    /// 0-255 at the frame's aspect, long side 1024.
    pub mask: Mask,
    /// The chosen token's `256 × 256` logits (the next correction's mask prompt).
    pub logits: Vec<f32>,
    pub iou: f32,
}

/// The model behind Remove Background. `key` names the embedding for the model's own memory; `viewer`:
/// the click is on the frame under the playhead (the worker's `viewer` class).
pub trait CutoutModel: Send + Sync {
    fn embed(&self, model: &str, frame: &Image, key: u64, viewer: bool) -> Result<Embedding, String>;
    fn decode(&self, model: &str, emb: &Embedding, key: u64, size: (u32, u32), d: &Decode, viewer: bool) -> Result<Decoded, String>;
    /// Carry `pass`'s object from its seed through its frames with the model's
    /// memory, handing each tracked frame to `out` as it is made (`false`: stop). The default:
    /// the model can't, and the pass runs on the prompt-carried fallback.
    fn propagate(
        &self,
        pass: &crate::cutout_prop::PassReq,
        src: &crate::cutout_prop::PassSource,
        out: &mut dyn FnMut(crate::cutout_prop::PassFrame) -> bool,
    ) -> Result<(), crate::cutout_prop::PassError> {
        let _ = (pass, src, out);
        Err(crate::cutout_prop::PassError::Unsupported("this model has no memory".into()))
    }
    /// Whether `model`'s memory graphs are installed, so its passes run on the
    /// model ([`CutoutModel::propagate`]) and a mask the prompt-carried fallback made is redone.
    /// The default: no (the fallback's masks count as done).
    fn can_propagate(&self, model: &str) -> bool {
        let _ = model;
        false
    }
    /// Run a propagation's units (segments; `weights`: their frames) across two
    /// cards when that wins: `work(range, tick)` runs the units of one share (on its card's lane,
    /// `tick(fraction)` false: stop), `progress` (on the caller's thread) false cancels both.
    /// `None`: one card runs them as before (the default: no second card).
    fn split_passes(
        &self,
        weights: &[f64],
        progress: &dyn Fn(f64) -> bool,
        work: &(dyn Fn(std::ops::Range<usize>, &dyn Fn(f64) -> bool) -> Result<(), String> + Sync),
    ) -> Option<Result<(), String>> {
        let _ = (weights, progress, work);
        None
    }
    /// The matting network `model` on `frame` (straight RGB, full resolution) with
    /// `trimap` (0 / 128 / 255, the frame's size): the alpha (0-255, the same size). The default:
    /// no matting model.
    fn matte_refine(&self, model: &str, frame: &Image, trimap: &[u8]) -> Result<Vec<u8>, String> {
        let _ = (frame, trimap);
        Err(format!("the matting model {model} isn't available (no AI runtime)"))
    }
    /// Whether `model`'s files are installed (a quick look; Auto picks Soft only
    /// then). The default: no.
    fn matte_installed(&self, model: &str) -> bool {
        let _ = model;
        false
    }
    /// Whether `model`'s encoder and decoder are installed (a quick look: Roto
    /// Brush 4.0 runs on the classic engine without them, so no classic result is kept under the
    /// model's keys). The default: yes.
    fn installed(&self, model: &str) -> bool {
        let _ = model;
        true
    }
    /// A refine pass ended: the matting model may go (pins kept; B37).
    fn matte_release(&self, model: &str) {
        let _ = model;
    }
}

/// Remove Background's soft alpha for `req` made now by the installed model and kept
/// (kept only when the frame was read with every AI step under it).
pub fn refine_soft(req: &effectcraft_effects::autocutout::edges::SoftReq) -> Result<Arc<effectcraft_effects::autocutout::edges::SoftAlpha>, String> {
    use effectcraft_effects::autocutout::edges::SoftAlpha;
    let m = model().ok_or_else(|| format!("the matting model {} isn't available (no AI runtime)", req.model))?;
    let n = req.w.checked_mul(req.h).filter(|n| *n > 0).ok_or("an empty frame")?;
    if req.trimap.len() != n || (req.frame.width as usize, req.frame.height as usize) != (req.w, req.h) {
        return Err(format!("the trimap isn't {}×{}", req.w, req.h));
    }
    let data = m.matte_refine(req.model, req.frame, req.trimap)?;
    MATTED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if data.len() != n {
        return Err(format!("the matting model answered {} values for a {}×{} frame", data.len(), req.w, req.h));
    }
    let a = SoftAlpha { w: req.w, h: req.h, data };
    if effectcraft_effects::roto::keeps_segmentations() {
        cutout_store::put_soft(req.key, a).ok_or_else(|| "a damaged alpha".to_string())
    } else {
        Ok(Arc::new(a))
    }
}

static SLOT: RwLock<Option<Arc<dyn CutoutModel>>> = RwLock::new(None);

/// Soft alphas made by the matting model so far (this process). A render job that
/// sees it move has used the network inline and releases it when it ends ([`matte_release_since`]).
static MATTED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The count to hand [`matte_release_since`] when a job starts.
pub fn matted() -> u64 {
    MATTED.load(std::sync::atomic::Ordering::Relaxed)
}

/// A job that started when [`matted`] read `before` ended: if soft alphas were made
/// meanwhile, the matting network goes (pins kept; B37), as `cutout.refineEdges` does at its end.
/// Returns whether it asked for the release.
pub fn matte_release_since(before: u64, model_id: &str) -> bool {
    if matted() == before {
        return false;
    }
    match model() {
        Some(m) => {
            m.matte_release(model_id);
            true
        }
        None => false,
    }
}

/// Install the model (`None`: none; Remove Background's clicks then say so).
pub fn set_model(m: Option<Arc<dyn CutoutModel>>) {
    // Which model files are here (Quality: Best without them works with Fast).
    effectcraft_effects::autocutout::installed_by(|id| model().is_none_or(|m| m.installed(id)));
    *SLOT.write().unwrap_or_else(PoisonError::into_inner) = m;
}

pub fn model() -> Option<Arc<dyn CutoutModel>> {
    SLOT.read().unwrap_or_else(PoisonError::into_inner).clone()
}

/// The key the model keeps an embedding of `(stamp, frame, model)` under.
pub fn embedding_key(stamp: u64, frame: i64, model: &str) -> u64 {
    effectcraft_effects::source_frame::fold(cutout_store::embedding_key(stamp, frame, model))
}

/// The embedding of source frame `frame` of `stamp`: from the store, else computed from
/// `pixels()` and stored. The second value: whether the encoder ran.
pub fn embedding_for(
    m: &dyn CutoutModel,
    model: &str,
    stamp: u64,
    frame: i64,
    pixels: &dyn Fn() -> Option<Arc<Image>>,
    viewer: bool,
) -> Result<(Arc<Embedding>, bool), String> {
    if let Some(e) = cutout_store::embedding(stamp, frame, model) {
        return Ok((e, false));
    }
    let img = pixels().ok_or_else(|| format!("source frame {frame} couldn't be read"))?;
    let e = m.embed(model, &img, embedding_key(stamp, frame, model), viewer)?;
    Ok((cutout_store::put_embedding(stamp, frame, model, e), true))
}

/// The prompts of `object`'s anchor on `frame` as a decode (strokes become points along them,
/// one every stroke radius, at most 16 a stroke).
pub fn prompts(d: &CutoutData, object: u32, frame: i64) -> Option<Decode> {
    let a = d.anchors.get(d.anchor_at(object, frame)?)?;
    let mut points: Vec<Point> = a.points.iter().map(|p| Point { x: p.x, y: p.y, positive: p.positive }).collect();
    for s in &a.strokes {
        let step = s.radius.max(4.0);
        let mut out = vec![];
        for w in s.points.windows(2) {
            let (p, q) = (w[0], w[1]);
            let n = (((q[0] - p[0]).hypot(q[1] - p[1]) / step).ceil() as usize).clamp(1, 64);
            out.extend((0..n).map(|i| [p[0] + (q[0] - p[0]) * i as f32 / n as f32, p[1] + (q[1] - p[1]) * i as f32 / n as f32]));
        }
        out.extend(s.points.last().copied());
        let keep = out.len().div_ceil(16).max(1);
        points.extend(out.iter().step_by(keep).map(|p| Point { x: p[0], y: p[1], positive: s.positive }));
    }
    let d = Decode { points, boxes: a.boxes.clone(), mask_input: None, multimask: None };
    (!d.points.is_empty() || !d.boxes.is_empty()).then_some(d)
}

/// Previous logits, by `(stamp, object, frame, model)` and the anchor's
/// [`Anchor::prompt_hash`](effectcraft_effects::autocutout::Anchor::prompt_hash) when they were
/// made (RAM, the last few): an undone prompt's decode never steers the next refine.
static LOGITS: Mutex<VecDeque<((u64, u32, i64, String, u64), Arc<Vec<f32>>)>> = Mutex::new(VecDeque::new());
const LOGITS_KEPT: usize = 64;

/// The logits the decode of `object`'s anchor on `frame` made with the prompts hashing to
/// `prompts` (else the ones kept on disk, a restart's).
pub fn logits(stamp: u64, object: u32, frame: i64, model: &str, prompts: u64) -> Option<Arc<Vec<f32>>> {
    logits_in(cutout_store::score_store().as_deref(), stamp, object, frame, model, prompts)
}

/// [`logits`] with the disk store `disk`.
pub fn logits_in(disk: Option<&FileStore>, stamp: u64, object: u32, frame: i64, model: &str, prompts: u64) -> Option<Arc<Vec<f32>>> {
    let ram = {
        let l = LOGITS.lock().unwrap_or_else(PoisonError::into_inner);
        l.iter().find(|(k, _)| k.0 == stamp && k.1 == object && k.2 == frame && k.3 == model && k.4 == prompts).map(|(_, v)| v.clone())
    };
    if ram.is_some() {
        return ram;
    }
    let v = Arc::new(cutout_store::logits_in(disk, stamp, object, frame, model, prompts)?);
    ram_logits(stamp, object, frame, model, prompts, v.clone());
    Some(v)
}

/// Drop only the logits made with the prompts hashing to `prompts` (a degraded
/// decode: 3388; the anchor's earlier logits stay). and the disk entry, when it is
/// those.
pub fn forget_logits_of(stamp: u64, object: u32, frame: i64, model: &str, prompts: u64) {
    LOGITS.lock().unwrap_or_else(PoisonError::into_inner).retain(|(k, _)| !(k.0 == stamp && k.1 == object && k.2 == frame && k.3 == model && k.4 == prompts));
    cutout_store::forget_logits_in(cutout_store::score_store().as_deref(), stamp, object, frame, model, Some(prompts));
}

/// Drop the previous logits of `(stamp, object, frame, model)` (a decode of
/// a frame read without a failed AI step), and the disk entry.
pub fn forget_logits(stamp: u64, object: u32, frame: i64, model: &str) {
    LOGITS.lock().unwrap_or_else(PoisonError::into_inner).retain(|(k, _)| !(k.0 == stamp && k.1 == object && k.2 == frame && k.3 == model));
    cutout_store::forget_logits_in(cutout_store::score_store().as_deref(), stamp, object, frame, model, None);
}

fn ram_logits(stamp: u64, object: u32, frame: i64, model: &str, prompts: u64, v: Arc<Vec<f32>>) {
    let mut l = LOGITS.lock().unwrap_or_else(PoisonError::into_inner);
    l.retain(|(k, _)| !(k.0 == stamp && k.1 == object && k.2 == frame && k.3 == model && k.4 == prompts));
    l.push_back(((stamp, object, frame, model.to_string(), prompts), v));
    while l.len() > LOGITS_KEPT {
        l.pop_front();
    }
}

/// Keep the logits in RAM and, with the mask prompt `from` they were made from, in
/// `disk`.
#[allow(clippy::too_many_arguments)]
fn put_logits(disk: Option<&FileStore>, stamp: u64, object: u32, frame: i64, model: &str, prompts: u64, v: Vec<f32>, from: Option<&[f32]>) {
    cutout_store::put_logits_in(disk, stamp, object, frame, model, prompts, &v, from);
    ram_logits(stamp, object, frame, model, prompts, Arc::new(v));
}

/// Drop the logits `stamp` kept in RAM only (tests: a restart; other tests run alongside).
#[cfg(test)]
pub(crate) fn forget_logits_in_ram(stamp: u64) {
    LOGITS.lock().unwrap_or_else(PoisonError::into_inner).retain(|(k, _)| k.0 != stamp);
}

/// What [`decode_anchor`] did.
#[derive(Clone, Debug, PartialEq)]
pub struct Done {
    pub req: CutoutReq,
    /// The encoder ran (the frame's first click).
    pub embedded: bool,
    pub iou: f32,
    /// The anchor's prompt hash the decode's logits are kept under.
    pub prompts: u64,
}

/// Decode `object`'s anchor on source frame `frame` of `stamp` (a `size` frame) and store the
/// mask as that frame's ([`cutout_store::put_mask`]). `refine`: the anchor already had prompts,
/// so the previous logits are the mask prompt (the ones its decode made with the
/// prompts hashing to `refine`, the anchor's before this edit: an undone prompt's never count).
#[allow(clippy::too_many_arguments)]
pub fn decode_anchor(
    m: &dyn CutoutModel,
    d: &CutoutData,
    model: &'static str,
    object: u32,
    frame: i64,
    stamp: u64,
    size: (u32, u32),
    pixels: &dyn Fn() -> Option<Arc<Image>>,
    refine: Option<u64>,
    viewer: bool,
) -> Result<Done, String> {
    decode_anchor_assisted(m, d, model, object, frame, stamp, size, pixels, refine, viewer, false)
}

/// [`decode_anchor`] with Animation Assist: with `animation` and no earlier logits or
/// base, the animation matte's foreground inside the object's box is the mask prompt ([`animation_prior`]).
#[allow(clippy::too_many_arguments)]
pub fn decode_anchor_assisted(
    m: &dyn CutoutModel,
    d: &CutoutData,
    model: &'static str,
    object: u32,
    frame: i64,
    stamp: u64,
    size: (u32, u32),
    pixels: &dyn Fn() -> Option<Arc<Image>>,
    refine: Option<u64>,
    viewer: bool,
    animation: bool,
) -> Result<Done, String> {
    let disk = cutout_store::score_store();
    decode_anchor_assisted_in(disk.as_deref(), m, d, model, object, frame, stamp, size, pixels, refine, viewer, animation)
}

/// [`decode_anchor_assisted`] keeping the anchor's logits in the disk store `disk`.
#[allow(clippy::too_many_arguments)]
pub fn decode_anchor_assisted_in(
    disk: Option<&FileStore>,
    m: &dyn CutoutModel,
    d: &CutoutData,
    model: &'static str,
    object: u32,
    frame: i64,
    stamp: u64,
    size: (u32, u32),
    pixels: &dyn Fn() -> Option<Arc<Image>>,
    refine: Option<u64>,
    viewer: bool,
    animation: bool,
) -> Result<Done, String> {
    // The animation matte when nothing else guides the decode.
    let hint = || if animation { animation_prior(d, object, frame, size, pixels) } else { None };
    let seed = || seed_prior_with_in(disk, d, object, frame, stamp, model, size, refine, &hint);
    decode_from(disk, m, d, model, object, frame, stamp, size, pixels, viewer, &seed)
}

/// A run needs the anchor's mask again (evicted, or a restart with the disk
/// cache off): decode from the mask prompt its kept logits were made from, so the same prompts give
/// the same mask and the same logits; prompts with no entry decode as a first click does.
#[allow(clippy::too_many_arguments)]
pub fn redo_anchor(
    m: &dyn CutoutModel,
    d: &CutoutData,
    model: &'static str,
    object: u32,
    frame: i64,
    stamp: u64,
    size: (u32, u32),
    pixels: &dyn Fn() -> Option<Arc<Image>>,
    viewer: bool,
    animation: bool,
) -> Result<Done, String> {
    let store = cutout_store::score_store();
    let disk = store.as_deref();
    match prompt_hash(d, object, frame).and_then(|h| cutout_store::logits_from_in(disk, stamp, object, frame, model, h)) {
        Some(from) => decode_from(disk, m, d, model, object, frame, stamp, size, pixels, viewer, &|| from.clone()),
        None => decode_anchor_assisted_in(disk, m, d, model, object, frame, stamp, size, pixels, None, viewer, animation),
    }
}

/// The decode of `object`'s anchor from the mask prompt `seed()` (asked once the anchor is known).
#[allow(clippy::too_many_arguments)]
fn decode_from(
    disk: Option<&FileStore>,
    m: &dyn CutoutModel,
    d: &CutoutData,
    model: &'static str,
    object: u32,
    frame: i64,
    stamp: u64,
    size: (u32, u32),
    pixels: &dyn Fn() -> Option<Arc<Image>>,
    viewer: bool,
    seed: &dyn Fn() -> Option<Vec<f32>>,
) -> Result<Done, String> {
    let req =
        requests(d, stamp, frame, model).into_iter().find(|r| r.object == object).ok_or_else(|| format!("object {object} has no prompt on frame {frame}"))?;
    let mut dec = prompts(d, object, frame).ok_or_else(|| format!("object {object} has no prompt on frame {frame}"))?;
    dec.mask_input = seed();
    let (emb, embedded) = embedding_for(m, model, stamp, frame, pixels, viewer)?;
    let out = m.decode(model, &emb, embedding_key(stamp, frame, model), size, &dec, viewer)?;
    let prompts = prompt_hash(d, object, frame).unwrap_or_default();
    put_logits(disk, stamp, object, frame, model, prompts, out.logits, dec.mask_input.as_deref());
    cutout_store::put_mask(&req, out.mask).ok_or("the model's mask was damaged")?;
    cutout_store::note_iou(&req, out.iou); // The problem frames' estimate
    Ok(Done { req, embedded, iou: out.iou, prompts })
}

/// The prompt hash of `object`'s anchor on `frame` (`None`: no anchor there).
pub fn prompt_hash(d: &CutoutData, object: u32, frame: i64) -> Option<u64> {
    d.anchors.get(d.anchor_at(object, frame)?).map(|a| a.prompt_hash())
}

// ---------------------------------------------------------------- corrections

/// How far a brush stroke moves the logits inside it (a + stroke lifts them to at least this, a
/// − stroke lowers them to at most minus this).
pub const STROKE_LOGIT: f32 = 12.0;
/// The logit range kept.
const LOGIT_CLAMP: f32 = 20.0;
/// The side of SAM's mask prompt (it covers the whole frame, stretched).
const LOW: usize = 256;

/// `strokes` (source pixels of a `size` frame) rasterised into the mask prompt
/// `base` (`256 × 256` logits; `None`: neutral): inside a + stroke the logits rise to at least
/// [`STROKE_LOGIT`], inside a − stroke they fall to at most minus it, with a soft edge one cell
/// wide (idempotent). A prompt, not a paint: the model still shapes the edge. No strokes: `base` as it is.
pub fn stroke_prior(base: Option<Vec<f32>>, strokes: &[Stroke], size: (u32, u32)) -> Option<Vec<f32>> {
    let strokes: Vec<&Stroke> = strokes.iter().filter(|s| !s.points.is_empty() && s.radius.is_finite() && s.radius > 0.0).collect();
    if strokes.is_empty() || size.0 == 0 || size.1 == 0 {
        return base;
    }
    let mut v = base.filter(|b| b.len() == LOW * LOW).unwrap_or_else(|| vec![0.0; LOW * LOW]);
    let (sx, sy) = (size.0 as f32 / LOW as f32, size.1 as f32 / LOW as f32);
    let soft = sx.max(sy);
    for s in strokes {
        let target = if s.positive { STROKE_LOGIT } else { -STROKE_LOGIT };
        // The cells the stroke can reach.
        let (mut x0, mut y0, mut x1, mut y1) = (f32::INFINITY, f32::INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY);
        for p in &s.points {
            (x0, y0, x1, y1) = (x0.min(p[0]), y0.min(p[1]), x1.max(p[0]), y1.max(p[1]));
        }
        let reach = s.radius + soft;
        let cx = |x: f32| ((x / sx).floor().max(0.0) as usize).min(LOW);
        let cy = |y: f32| ((y / sy).floor().max(0.0) as usize).min(LOW);
        for gy in cy(y0 - reach)..(cy(y1 + reach) + 1).min(LOW) {
            for gx in cx(x0 - reach)..(cx(x1 + reach) + 1).min(LOW) {
                let (px, py) = ((gx as f32 + 0.5) * sx, (gy as f32 + 0.5) * sy);
                let d = effectcraft_track::cutout::overrides::distance(&s.points, px, py);
                let c = ((s.radius + soft / 2.0 - d) / soft).clamp(0.0, 1.0);
                if c <= 0.0 {
                    continue;
                }
                // A cap (a floor for +) that is the target inside and nothing outside: running
                // it again over its own output changes nothing.
                if let Some(l) = v.get_mut(gy * LOW + gx) {
                    let bound = if s.positive { target * c - LOGIT_CLAMP * (1.0 - c) } else { target * c + LOGIT_CLAMP * (1.0 - c) };
                    *l = if s.positive { l.max(bound) } else { l.min(bound) }.clamp(-LOGIT_CLAMP, LOGIT_CLAMP);
                }
            }
        }
    }
    Some(v)
}

/// A mask as SAM's `256 × 256` mask prompt (logits).
pub fn mask_logits(m: &Mask) -> Option<Vec<f32>> {
    let n = m.w.checked_mul(m.h)?;
    if n == 0 || m.matte.len() != n {
        return None;
    }
    let p: Vec<f32> = m.matte.iter().map(|v| f32::from(*v) / 255.0).collect();
    Some(crate::cutout_fallback::logits_of(&p, m.w, m.h))
}

/// `m`, the mask a frame showed when a correction made it an anchor, as the anchor's
/// [`Anchor::base`](effectcraft_effects::autocutout::Anchor::base).
pub fn base_text(m: &Mask) -> Option<String> {
    mask_logits(m).map(|l| effectcraft_track::cutout::model::encode_base(&l))
}

/// Hollistic: a refine's mask prompt (the logits the anchor's earlier prompts made) as the
/// anchor's [`Anchor::base`](effectcraft_effects::autocutout::Anchor::base): kept with the project
/// (`cutout.point`, `cutout.stroke`, `cutout.fixFrame`), so the anchor decodes the same after its
/// cached logits are gone. The anchor's decodes read it back ([`seed_prior_with_in`]): the
/// viewer's decode starts from this same rounded copy.
pub fn logits_text(logits: &[f32]) -> String {
    effectcraft_track::cutout::model::encode_base(logits)
}

/// The key a correction anchor's base mask was kept under in earlier versions (Roto Brush's segmentation
/// cache; an older project's anchors still read it while it lasts).
fn base_key(stamp: u64, object: u32, frame: i64, model: &str) -> u64 {
    let mut h = effectcraft_cachestore::KeyHasher::new();
    h.write_str("ec.cutout.base");
    h.write_u64(1);
    h.write_u64(stamp);
    h.write_str(model);
    h.write_u64(u64::from(object));
    h.write_u64(frame as u64);
    effectcraft_effects::source_frame::fold(h.finish())
}

/// A correction made `frame` an anchor of `object`: keep the mask it showed then
/// (memory and the disk cache) as the anchor's base, the mask prompt its decodes start from when
/// its own last logits are gone. the commands keep it in the anchor ([`base_text`]).
pub fn put_base(stamp: u64, object: u32, frame: i64, model: &str, m: &Mask) {
    let key = base_key(stamp, object, frame, model);
    effectcraft_effects::roto::forget_through([key]);
    let mut m = m.clone();
    m.refine = vec![0; m.matte.len()];
    effectcraft_effects::roto::store_through(key, 1.0, Arc::new(m));
}

/// The base of `object`'s anchor on `frame` ([`put_base`]).
pub fn base(stamp: u64, object: u32, frame: i64, model: &str) -> Option<Arc<Mask>> {
    effectcraft_effects::roto::cached_through(base_key(stamp, object, frame, model), 1.0)
}

/// Drop the base of `object`'s anchor on `frame` (a pick starts it over).
pub fn forget_base(stamp: u64, object: u32, frame: i64, model: &str) {
    effectcraft_effects::roto::forget_through([base_key(stamp, object, frame, model)]);
}

/// The mask prompt a decode of `object`'s anchor on `frame` (and the passes seeded
/// from it) starts from: the last logits (`refine`; the ones made with the prompts
/// hashing to it), else the correction's base, with the anchor's brush strokes rasterised into it
/// ([`stroke_prior`]).
pub fn seed_prior(d: &CutoutData, object: u32, frame: i64, stamp: u64, model: &str, size: (u32, u32), refine: Option<u64>) -> Option<Vec<f32>> {
    seed_prior_with(d, object, frame, stamp, model, size, refine, &|| None)
}

/// [`seed_prior`] that falls back to `hint` (Animation Assist's prompt) when there
/// are no logits and no base.
#[allow(clippy::too_many_arguments)]
pub fn seed_prior_with(
    d: &CutoutData,
    object: u32,
    frame: i64,
    stamp: u64,
    model: &str,
    size: (u32, u32),
    refine: Option<u64>,
    hint: &dyn Fn() -> Option<Vec<f32>>,
) -> Option<Vec<f32>> {
    let disk = cutout_store::score_store();
    seed_prior_with_in(disk.as_deref(), d, object, frame, stamp, model, size, refine, hint)
}

/// [`seed_prior_with`] reading the anchor's logits from the disk store `disk` too.
#[allow(clippy::too_many_arguments)]
pub fn seed_prior_with_in(
    disk: Option<&FileStore>,
    d: &CutoutData,
    object: u32,
    frame: i64,
    stamp: u64,
    model: &str,
    size: (u32, u32),
    refine: Option<u64>,
    hint: &dyn Fn() -> Option<Vec<f32>>,
) -> Option<Vec<f32>> {
    let a = d.anchors.get(d.anchor_at(object, frame)?)?;
    let prior = refine
        .and_then(|h| logits_in(disk, stamp, object, frame, model, h).map(|v| v.as_ref().clone()))
        .or_else(|| a.base.as_deref().and_then(effectcraft_track::cutout::model::decode_base))
        .or_else(|| base(stamp, object, frame, model).and_then(|m| mask_logits(&m)))
        .or_else(hint);
    stroke_prior(prior, &a.strokes, size)
}

/// Animation Assist's mask prompt for `object`'s anchor on `frame` (a `size` source
/// frame read by `pixels`): the animation matte inside the anchor's box, else its parts under the
/// positive points (`autocutout::animation::prior_for`). The matte is cached (`ai_matte`'s content
/// cache) only while the store gate keeps what this thread makes. `None`: no matter, no
/// frame, or the anchor points at no part of the matte (the decode then goes without a hint).
pub fn animation_prior(d: &CutoutData, object: u32, frame: i64, size: (u32, u32), pixels: &dyn Fn() -> Option<Arc<Image>>) -> Option<Vec<f32>> {
    let a = d.anchors.get(d.anchor_at(object, frame)?)?;
    let img = pixels()?;
    let keep = effectcraft_effects::roto::keeps_segmentations();
    match effectcraft_effects::autocutout::animation::frame_matte(&img, keep) {
        Ok(m) => effectcraft_effects::autocutout::animation::prior_for(a, &m, size),
        Err(e) => {
            log::info!("Remove Background: Animation Assist skipped on source frame {frame}: {e}");
            None
        }
    }
}

#[cfg(test)]
#[path = "cutout_model_tests.rs"]
mod tests;
