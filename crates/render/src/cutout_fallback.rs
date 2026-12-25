//! Remove Background's prompt-carried fallback (the Partial-go plan; used when the
//! model can't propagate, e.g. the memory graphs aren't installed): upstream's
//! Roto Brush chain carries the anchor's mask frame to frame with its flow and has it
//! re-segmented by SAM 2.1 prompted with the carried mask, the way Object Matte drives it with a
//! trained model. [`SamMaskModel`] is the `MaskModel` adaptor over `cutout_embed` /
//! `cutout_decode` (Roto Brush 4.0 reuses it); its id is in the chain's seed, so another
//! model re-keys every frame.
//!
//! The chain runs on the source frames brought to the masks' size (1024 long side, or the
//! source's own when smaller: [`grid_of`]), so its segmentations are the masks directly. Its own segmentations stay in Roto Brush's cache under
//! the chain keys; the masks go to the Remove Background store as the propagation's do.
//! (unverified, a later step measures it: that this matches the plan's "low-res logits as `mask_input` +
//! box + 4 points" quality.)

use std::collections::VecDeque;
use std::sync::{Arc, Mutex, PoisonError};

use effectcraft_effects::autocutout::Mask;
use effectcraft_effects::roto as fx;
use effectcraft_segment::{MaskModel, ModelInfo, Prompt, Task};
use effectcraft_track::roto::{RotoData, SegOpts, Stroke, StrokeKind};

use crate::Image;
use crate::cutout_model::{CutoutModel, Decode, Point};
use crate::cutout_prop::{PassError, PassFrame, PassReq, PassSource};
use crate::cutout_store::Embedding;

const INFO_BASE: ModelInfo = ModelInfo {
    id: "autocutout-sam2.1-base-plus",
    task: Task::Mask,
    name: "SAM 2.1 Base+ (Remove Background)",
    description: "Segment Anything 2.1 (Meta AI), prompted with the carried mask: Remove Background's fallback carrier.",
    authors: "Meta AI (Segment Anything 2)",
    licence: "Apache-2.0",
    licence_url: "https://github.com/facebookresearch/sam2/blob/main/LICENSE",
    homepage: "https://github.com/facebookresearch/sam2",
    url: "",
    source: "",
    file_name: "sam2/base_plus-encoder-fp16.onnx",
    size: 0,
    sha256: "",
};

const INFO_TINY: ModelInfo =
    ModelInfo { id: "autocutout-sam2.1-tiny", name: "SAM 2.1 Tiny (Remove Background)", file_name: "sam2/tiny-encoder-fp16.onnx", ..INFO_BASE };

static INFOS: [ModelInfo; 2] = [INFO_BASE, INFO_TINY];

/// The adaptor's info for SAM 2.1 model `model` (`sam2.1-base-plus` / `sam2.1-tiny`).
pub fn info_of(model: &str) -> &'static ModelInfo {
    if model.ends_with("tiny") { &INFOS[1] } else { &INFOS[0] }
}

/// Roto Brush's `MaskModel` over Remove Background's model (see the module docs).
pub struct SamMaskModel {
    model: Arc<dyn CutoutModel>,
    name: &'static str,
    info: &'static ModelInfo,
    /// The last embeddings, by a hash of the frame (the chain asks a frame twice).
    kept: Mutex<VecDeque<(u64, Arc<Embedding>)>>,
}

impl SamMaskModel {
    pub fn new(model: Arc<dyn CutoutModel>, name: &'static str) -> SamMaskModel {
        SamMaskModel { model, name, info: info_of(name), kept: Mutex::new(VecDeque::new()) }
    }
}

/// A frame's content key (a sparse sample of its pixels and its size).
fn content_key(rgb: &[[f32; 3]], w: usize, h: usize) -> u64 {
    let mut k = 0xcbf2_9ce4_8422_2325u64;
    let mut mix = |v: u64| {
        k ^= v;
        k = k.wrapping_mul(0x0100_0000_01b3);
    };
    mix(w as u64);
    mix(h as u64);
    let step = (rgb.len() / 4096).max(1);
    for p in rgb.iter().step_by(step) {
        for c in p {
            mix(u64::from(c.to_bits()));
        }
    }
    k
}

/// A `w × h` probability plane as `256 × 256` logits (SAM's mask prompt), bilinear.
pub(crate) fn logits_of(p: &[f32], w: usize, h: usize) -> Vec<f32> {
    let n = 256usize;
    let at = |x: usize, y: usize| p.get(y.min(h.saturating_sub(1)) * w + x.min(w.saturating_sub(1))).copied().unwrap_or(0.0);
    (0..n * n)
        .map(|i| {
            let (x, y) = (((i % n) as f32 + 0.5) * w as f32 / n as f32 - 0.5, ((i / n) as f32 + 0.5) * h as f32 / n as f32 - 0.5);
            let (x0, y0) = (x.floor().max(0.0), y.floor().max(0.0));
            let (fx, fy) = ((x - x0).clamp(0.0, 1.0), (y - y0).clamp(0.0, 1.0));
            let (xi, yi) = (x0 as usize, y0 as usize);
            let v = at(xi, yi) * (1.0 - fx) * (1.0 - fy) + at(xi + 1, yi) * fx * (1.0 - fy) + at(xi, yi + 1) * (1.0 - fx) * fy + at(xi + 1, yi + 1) * fx * fy;
            let v = v.clamp(1e-4, 1.0 - 1e-4);
            (v / (1.0 - v)).ln().clamp(-20.0, 20.0)
        })
        .collect()
}

impl MaskModel for SamMaskModel {
    fn info(&self) -> &'static ModelInfo {
        self.info
    }

    fn segment(&self, rgb: &[[f32; 3]], w: usize, h: usize, prompt: &Prompt) -> effectcraft_segment::Result<Vec<f32>> {
        // The caller answers the classic engine's result: this frame job's caches
        // keep nothing it makes, so the frame is the model's once the worker recovers.
        self.answer(rgb, w, h, prompt).inspect_err(|_| crate::ai::note_unkept_step_failure())
    }
}

impl SamMaskModel {
    fn answer(&self, rgb: &[[f32; 3]], w: usize, h: usize, prompt: &Prompt) -> effectcraft_segment::Result<Vec<f32>> {
        if w == 0 || h == 0 || rgb.len() != w * h {
            return Err("an empty frame".into());
        }
        let key = content_key(rgb, w, h) ^ crate::cutout_model::embedding_key(0, 0, self.name);
        let kept = self.kept.lock().unwrap_or_else(PoisonError::into_inner).iter().find(|(k, _)| *k == key).map(|(_, e)| e.clone());
        let emb = match kept {
            Some(e) => e,
            None => {
                let img = Image { width: w as u32, height: h as u32, data: rgb.iter().map(|c| [c[0], c[1], c[2], 1.0]).collect() };
                let e = Arc::new(self.model.embed(self.name, &img, key, false)?);
                let mut k = self.kept.lock().unwrap_or_else(PoisonError::into_inner);
                k.push_back((key, e.clone()));
                while k.len() > 2 {
                    k.pop_front();
                }
                e
            }
        };
        let d = Decode {
            points: prompt.points.iter().map(|(p, fg)| Point { x: p[0], y: p[1], positive: *fg }).collect(),
            boxes: prompt.bbox.into_iter().collect(),
            mask_input: prompt.mask.as_ref().filter(|m| m.len() == w * h).map(|m| logits_of(m, w, h)),
            multimask: None,
        };
        if d.points.is_empty() && d.boxes.is_empty() && d.mask_input.is_none() {
            return Err("no prompt".into());
        }
        let out = self.model.decode(self.name, &emb, key, (w as u32, h as u32), &d, false)?;
        let m = &out.mask;
        if m.w == 0 || m.h == 0 || m.matte.len() != m.w * m.h {
            return Err("the model's mask was damaged".into());
        }
        Ok((0..w * h)
            .map(|i| {
                let (x, y) = (i % w, i / w);
                f32::from(m.matte.get((y * m.h / h) * m.w + x * m.w / w).copied().unwrap_or(0)) / 255.0
            })
            .collect())
    }
}

/// The chain carrying `req`'s anchor through its frames on `w × h` frames (the masks' grid,
/// `scale` mask pixels per source pixel), seeded with the adaptor's id.
pub fn chain_for(req: &PassReq, model: Arc<dyn MaskModel>, (w, h): (usize, usize), scale: f64) -> fx::Chain {
    let pt = |x: f32, y: f32| [f64::from(x) * scale, f64::from(y) * scale];
    let mut strokes: Vec<Stroke> = req
        .prompt
        .points
        .iter()
        .map(|p| Stroke { kind: if p.positive { StrokeKind::Fg } else { StrokeKind::Bg }, frame: req.seed, radius: 3.0, points: vec![pt(p.x, p.y)], object: 0 })
        .collect();
    if let Some(b) = req.prompt.boxes.first() {
        strokes.push(Stroke { kind: StrokeKind::Box, frame: req.seed, radius: 0.0, points: vec![pt(b[0], b[1]), pt(b[2], b[3])], object: 0 });
    }
    let lo = req.frames.iter().copied().chain([req.seed]).min().unwrap_or(req.seed);
    let hi = req.frames.iter().copied().chain([req.seed]).max().unwrap_or(req.seed);
    let data = RotoData { base: Some(req.seed), span: [lo, hi], strokes };
    let mut seed = 0xcbf2_9ce4_8422_2325u64;
    for b in ["ec.cutout.fallback", model.info().id]
        .iter()
        .flat_map(|s| s.bytes())
        .chain(req.stamp.to_le_bytes())
        .chain(req.object.to_le_bytes())
        .chain((w as u64).to_le_bytes())
        .chain((h as u64).to_le_bytes())
    {
        seed ^= u64::from(b);
        seed = seed.wrapping_mul(0x0100_0000_01b3);
    }
    let keys = data.chain_keys(seed);
    fx::Chain::from_parts(data, keys, SegOpts::default(), Some(model), Default::default())
    // sRGB: the pass's frames are converted already
}

/// The keys [`run_pass`]'s chain keeps `req`'s segmentations under (every
/// frame of its span), for forgetting them.
pub fn chain_keys(m: &Arc<dyn CutoutModel>, req: &PassReq) -> Vec<u64> {
    let (mw, mh) = grid_of(req.size);
    let scale = mw as f64 / f64::from(req.size.0.max(1));
    let adaptor: Arc<dyn MaskModel> = Arc::new(SamMaskModel::new(m.clone(), req.model));
    chain_for(req, adaptor, (mw, mh), scale).keys.into_values().collect()
}

/// Run `req` on the fallback (see the module docs), handing each frame's mask to `out`.
pub fn run_pass(
    m: &Arc<dyn CutoutModel>,
    req: &PassReq,
    src: &PassSource,
    cancel: &dyn Fn() -> bool,
    out: &mut dyn FnMut(PassFrame) -> bool,
) -> Result<(), PassError> {
    let (mw, mh) = grid_of(req.size);
    let scale = mw as f64 / f64::from(req.size.0.max(1));
    let adaptor: Arc<dyn MaskModel> = Arc::new(SamMaskModel::new(m.clone(), req.model));
    let chain = chain_for(req, adaptor, (mw, mh), scale);
    let mut frame = |f: i64| -> Option<Arc<Image>> {
        let img = (src.pixels)(f)?;
        if img.width as usize == mw && img.height as usize == mh {
            return Some(img);
        }
        Some(Arc::new(effectcraft_raster::resample(&img, mw as u32, mh as u32)))
    };
    for f in &req.frames {
        if cancel() {
            return Err(PassError::Cancelled);
        }
        let Some(seg) = chain.ensure(*f, &mut frame, cancel) else {
            return Err(if cancel() { PassError::Cancelled } else { PassError::Failed(format!("Remove Background couldn't carry the mask to frame {f}")) });
        };
        // The model failed: `seg` is the classic engine's. As a mask it
        // would be kept and exported as the model's (a job's thread has no ticket to note it on).
        if let Some(why) = chain.model_failure() {
            return Err(if cancel() {
                PassError::Cancelled
            } else {
                PassError::Failed(format!("Remove Background couldn't carry the mask to frame {f}: {why}"))
            });
        }
        // Roto Brush's matte is binary (0 / 1); Remove Background's masks are 0-255.
        let mask = Mask { w: seg.w, h: seg.h, matte: seg.matte.iter().map(|v| if *v != 0 { 255 } else { 0 }).collect(), ..Default::default() };
        // No IoU estimate (`NaN`: not noted, so not judged; 0.0 listed every frame).
        if !out(PassFrame { index: *f, mask, iou: f32::NAN, occluded: false, embedding: None }) {
            return Err(PassError::Cancelled);
        }
    }
    Ok(())
}

/// The fallback's grid for a source frame: the decoder's masks' (1024 long side), or the source's
/// own size when smaller (the chain's flow and graph cut run at it).
pub fn grid_of((w, h): (u32, u32)) -> (usize, usize) {
    let (w, h) = (f64::from(w.max(1)), f64::from(h.max(1)));
    let k = (f64::from(effectcraft_effects::autocutout::MODEL_SIDE) / w.max(h)).min(1.0);
    (((w * k).round() as usize).max(1), ((h * k).round() as usize).max(1))
}

#[cfg(test)]
#[path = "cutout_fallback_tests.rs"]
mod tests;

// ---------------------------------------------------------------- Roto Brush 4.0

/// The SAM 2.1 size Roto Brush 4.0 runs for Roto Brush's Quality index (Best:
/// Base+, Standard: Tiny).
pub fn roto_size(quality: u32) -> &'static str {
    let m = effectcraft_effects::autocutout::MODELS;
    if quality == 1 { m[0] } else { m[1] }
}

/// The adaptors made (by the model's address and the size; the last few): the chain asks for the
/// model on every frame, and an adaptor keeps its last embeddings.
static ROTO: Mutex<Vec<(usize, &'static str, Arc<SamMaskModel>)>> = Mutex::new(Vec::new());

/// Roto Brush 4.0's `MaskModel` over `m` for Quality `quality` (see
/// [`roto_size`]); `None` without a model or without its encoder / decoder files (the classic
/// engine then runs, as Roto Brush 2.0 / 3.0 without a trained model).
pub fn roto_engine_with(m: Option<Arc<dyn CutoutModel>>, quality: u32) -> Option<Arc<dyn MaskModel>> {
    let m = m?;
    let name = roto_size(quality);
    if !m.installed(name) {
        return None;
    }
    // The cached adaptor holds its model, so the address can't be reused while it is cached.
    let id = Arc::as_ptr(&m) as *const () as usize;
    let mut kept = ROTO.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some((_, _, a)) = kept.iter().find(|(i, n, _)| *i == id && *n == name) {
        return Some(a.clone());
    }
    let a = Arc::new(SamMaskModel::new(m, name));
    kept.push((id, name, a.clone()));
    if kept.len() > 4 {
        kept.remove(0);
    }
    Some(a)
}

/// Roto Brush 4.0's engine (`autocutout::animation::set_roto_engine`; the engine
/// installs it): [`roto_engine_with`] over the installed model.
pub fn roto_engine(quality: u32) -> Option<Arc<dyn MaskModel>> {
    roto_engine_with(crate::cutout_model::model(), quality)
}
