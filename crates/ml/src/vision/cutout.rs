//! Remove Background's worker commands: `cutoutEmbed` (SAM 2.1's image encoder) and
//! `cutoutDecode` (prompt encoder + mask decoder), `effectcraft_ml_protocol::cutout`.
//!
//! The frame is stretched to 1024² (SAM 2's predictor does the same; the decoder's masks are
//! stretched back), the encoder runs as its float16 export (Base+ fp16 holds every parity
//! bar), the decoder in float32. Embeddings are kept by the host's key ([`Kept`]), so the clicks
//! on one frame that follow its first one run the decoder only (~8 ms).

use std::collections::VecDeque;
use std::path::Path;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Instant;

use effectcraft_ml_protocol::{
    CUTOUT_LOW_SIDE, CUTOUT_MODELS, CutoutDecodeParams, CutoutDecodeReply, CutoutEmbedParams, CutoutEmbedReply, DEFAULT_CUTOUT_MODEL, EMBEDDING_VALUES,
    HIGH_RES_VALUES, cutout::mask_size,
};

use super::onnx;
use super::resize::resize_bilinear;
use super::sam2::{self, Features, IMAGE, LOW, Prompt};
use crate::engine::{Engine, Job, JobError};

/// Embeddings kept between requests.
const KEEP: usize = 4;

/// The last few embeddings, by the host's key and model.
#[derive(Default)]
pub struct Kept(Mutex<VecDeque<(u64, String, Arc<Features>)>>);

impl Kept {
    pub fn get(&self, key: u64, model: &str) -> Option<Arc<Features>> {
        let k = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        k.iter().find(|(kk, m, _)| *kk == key && m == model).map(|(_, _, f)| f.clone())
    }

    pub fn put(&self, key: u64, model: &str, f: Arc<Features>) {
        let mut k = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        k.retain(|(kk, m, _)| !(*kk == key && m == model));
        k.push_back((key, model.to_string(), f));
        while k.len() > KEEP {
            k.pop_front();
        }
    }
}

/// The registry ids of a model's encoder (its float16 export) and decoder.
pub fn graph_ids(model: &str) -> (String, String) {
    (format!("{model}-encoder"), format!("{model}-decoder"))
}

/// The model `m` names (absent: [`DEFAULT_CUTOUT_MODEL`]), if it is one of [`CUTOUT_MODELS`].
pub fn known(m: Option<&str>) -> Option<&'static str> {
    let m = m.map(str::trim).filter(|m| !m.is_empty()).unwrap_or(DEFAULT_CUTOUT_MODEL);
    CUTOUT_MODELS.iter().copied().find(|c| *c == m)
}

pub(crate) fn model_of(m: Option<&str>) -> Result<&'static str, JobError> {
    known(m).ok_or_else(|| JobError::bad_request(format!("unknown cutout model \"{}\" (known: {})", m.unwrap_or_default(), CUTOUT_MODELS.join(", "))))
}

pub(crate) fn check_size(w: u32, h: u32) -> Result<(), JobError> {
    if w == 0 || h == 0 || w > onnx::MAX_SIDE || h > onnx::MAX_SIDE {
        return Err(JobError::bad_request(format!("frame size {w}×{h} out of range")));
    }
    Ok(())
}

/// A packed float16 RGB frame as the encoder's planar input (`3 × 1024²`, 0..1).
pub fn encoder_input(frame: &[half::f16], (w, h): (usize, usize)) -> Vec<f32> {
    (0..3)
        .flat_map(|c| {
            let plane: Vec<f32> = (0..w * h).map(|i| frame.get(i * 3 + c).map_or(0.0, |v| super::resize::unit(v.to_f32()))).collect();
            resize_bilinear(&plane, (w, h), (IMAGE, IMAGE), |v| v)
        })
        .collect()
}

pub(crate) fn write_f32(path: &str, v: &[f32]) -> Result<(), JobError> {
    let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    std::fs::write(Path::new(path), bytes).map_err(|e| JobError::internal(format!("{path}: {e}")))
}

pub(crate) fn read_f32(path: &str, n: usize) -> Result<Vec<f32>, JobError> {
    let b = std::fs::read(Path::new(path)).map_err(|e| JobError::bad_request(format!("{path}: {e}")))?;
    if b.len() != n * 4 {
        return Err(JobError::bad_request(format!("{path}: {} bytes, expected {} float32 values", b.len(), n)));
    }
    let v: Vec<f32> = b.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
    if v.iter().any(|x| !x.is_finite()) {
        return Err(JobError::bad_request(format!("{path}: values that aren't finite")));
    }
    Ok(v)
}

/// `cutoutEmbed`: see the module docs.
pub fn embed(engine: &Engine, job: &Job, p: &CutoutEmbedParams) -> Result<CutoutEmbedReply, JobError> {
    let t0 = Instant::now();
    let model = model_of(p.model.as_deref())?;
    check_size(p.width, p.height)?;
    if p.size.is_some_and(|s| s as usize != IMAGE) {
        return Err(JobError::bad_request(format!("the SAM 2.1 exports take {IMAGE}² frames only")));
    }
    if p.frame.trim().is_empty() || p.embedding.trim().is_empty() || p.high_res.trim().is_empty() {
        return Err(JobError::bad_request("cutoutEmbed needs a frame and two output files"));
    }
    let (w, h) = (p.width as usize, p.height as usize);
    let frame = onnx::read_frame(Path::new(&p.frame), w, h, 3)?;
    let (enc, _) = graph_ids(model);
    let encoder = onnx::load_with(engine, &enc, onnx::FRAME_ARENA)?;
    job.check()?;
    let f = sam2::encode_with(&encoder, &encoder_input(&frame, (w, h)))?;
    write_f32(&p.embedding, &f.top)?;
    let high: Vec<f32> = f.high_res_0.iter().chain(&f.high_res_1).copied().collect();
    write_f32(&p.high_res, &high)?;
    if let Some(k) = p.key {
        engine.vision.cutout.put(k, model, Arc::new(f));
    }
    Ok(CutoutEmbedReply {
        embedding: p.embedding.clone(),
        high_res: p.high_res.clone(),
        width: p.width,
        height: p.height,
        model: enc,
        provider: encoder.provider.into(),
        ms: t0.elapsed().as_secs_f64() * 1000.0,
    })
}

/// The decoder's prompt: points (labels 1 / 0) and the first box (corners, labels 2 / 3) in the
/// 1024² input's pixels; the previous logits as the mask prompt.
pub fn prompt_of(p: &CutoutDecodeParams, mask: Option<Vec<f32>>) -> Prompt {
    let (sx, sy) = (IMAGE as f32 / p.width.max(1) as f32, IMAGE as f32 / p.height.max(1) as f32);
    let mut points: Vec<([f32; 2], f32)> =
        p.points.iter().filter(|q| q.x.is_finite() && q.y.is_finite()).map(|q| ([q.x * sx, q.y * sy], if q.positive { 1.0 } else { 0.0 })).collect();
    if let Some(b) = p.boxes.iter().find(|b| b.iter().all(|v| v.is_finite())) {
        points.push(([b[0].min(b[2]) * sx, b[1].min(b[3]) * sy], 2.0));
        points.push(([b[0].max(b[2]) * sx, b[1].max(b[3]) * sy], 3.0));
    }
    Prompt { points, mask }
}

/// Whether the decode picks the best of the three multimask tokens: `multimask` when given, else
/// SAM 2's rule (`_use_multimask`) on the decoder's prompt points, where a box is two (its
/// corners) and dropped points don't count: a box alone decodes a single mask.
/// It counted a box as one click.
pub fn multimask_of(p: &CutoutDecodeParams, prompt: &Prompt) -> bool {
    p.multimask.unwrap_or(sam2::multimask(prompt.points.len()))
}

/// Low-resolution logits as the mask: stretched to `mask_size`, the object's probability in 0-255.
pub fn mask_bytes(low: &[f32], (mw, mh): (usize, usize)) -> Vec<u8> {
    resize_bilinear(low, (LOW, LOW), (mw, mh), |v| v).iter().map(|l| (255.0 / (1.0 + (-l).exp())).round().clamp(0.0, 255.0) as u8).collect()
}

/// `cutoutDecode`: see the module docs.
pub fn decode(engine: &Engine, job: &Job, p: &CutoutDecodeParams) -> Result<CutoutDecodeReply, JobError> {
    let t0 = Instant::now();
    let model = model_of(p.model.as_deref())?;
    check_size(p.width, p.height)?;
    if p.mask.trim().is_empty() || p.logits.trim().is_empty() {
        return Err(JobError::bad_request("cutoutDecode needs a mask and a logits file"));
    }
    if p.points.is_empty() && p.boxes.is_empty() {
        return Err(JobError::bad_request("cutoutDecode needs a point or a box"));
    }
    let kept = p.key.and_then(|k| engine.vision.cutout.get(k, model));
    let f = match (kept, &p.embedding, &p.high_res) {
        (Some(f), ..) => f,
        (None, Some(e), Some(hr)) => {
            let top = read_f32(e, EMBEDDING_VALUES)?;
            let mut high = read_f32(hr, HIGH_RES_VALUES)?;
            let high_res_1 = high.split_off(32 * 256 * 256);
            let f = Arc::new(Features { top, high_res_0: high, high_res_1 });
            if let Some(k) = p.key {
                engine.vision.cutout.put(k, model, f.clone());
            }
            f
        }
        _ => return Ok(CutoutDecodeReply { miss: true, model: model.into(), ..CutoutDecodeReply::default() }),
    };
    let mask_in = match &p.mask_input {
        Some(m) => Some(read_f32(m, (CUTOUT_LOW_SIDE * CUTOUT_LOW_SIDE) as usize)?),
        None => None,
    };
    let (_, dec) = graph_ids(model);
    let decoder = onnx::load_with(engine, &dec, onnx::FRAME_ARENA)?;
    job.check()?;
    let prompt = prompt_of(p, mask_in);
    let d = sam2::decode_with(&decoder, &f, &f.top, &prompt, true)?;
    let (token, _) = d.pick(multimask_of(p, &prompt));
    let low = d.mask(token).to_vec();
    let (mw, mh) = mask_size(p.width, p.height);
    std::fs::write(Path::new(&p.mask), mask_bytes(&low, (mw as usize, mh as usize))).map_err(|e| JobError::internal(format!("{}: {e}", p.mask)))?;
    write_f32(&p.logits, &low)?;
    Ok(CutoutDecodeReply {
        mask: p.mask.clone(),
        mask_width: mw,
        mask_height: mh,
        logits: p.logits.clone(),
        iou: d.iou.get(token).copied().unwrap_or(0.0),
        object_score: d.object_score,
        miss: false,
        model: dec,
        provider: decoder.provider.into(),
        ms: t0.elapsed().as_secs_f64() * 1000.0,
    })
}

#[cfg(test)]
#[path = "tests_cutout.rs"]
mod tests;
