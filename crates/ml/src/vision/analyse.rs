//! Frame analysis: the worker's `cuts` command (Edit ▸ Clean Up ▸ Auto Clip's
//! "accurate" method). A scene-change classifier scores each consecutive pair of frames.
//!
//! The classifier (`maxxvit`): MaxxViT-v2 (rmlp base, 224 px) fine-tuned by styler00dollar to tell
//! a cut from a continuing shot, published as ONNX in the VSGAN-tensorrt-docker "models" release
//! (BSD-3-Clause). Input `input`: `6 × 224 × 224` (the two frames' RGB 0..1, squashed to 224 ×
//! 224 bilinearly, stacked); output `1 × 2` softmax whose first value is the probability that
//! the second frame starts a new shot. Static shape: one pair per run.
//!
//! The app sends the frames packed in one file ([`effectcraft_ml_protocol::CutsParams`]): any
//! size; they are resized here (bilinear, pixel centres aligned as `align_corners = false`).

use std::path::Path;
use std::time::Instant;

use effectcraft_ml_protocol::{CUT_MODELS, CutsParams, CutsReply, DEFAULT_CUT_MODEL};

use super::onnx::{self, Elem, Planes};
use super::upscale::export_id;
use crate::engine::{Engine, Job, JobError};

/// The classifiers' square input side when the model's shape doesn't say.
pub const SIDE: usize = 224;

/// `n` frames of `frame_bytes` each from the packed file at `path`.
pub fn read_packed(path: &Path, frame_bytes: usize, n: usize) -> Result<Vec<u8>, JobError> {
    let want = frame_bytes.checked_mul(n).ok_or_else(|| JobError::bad_request("too many frames"))?;
    if want > (4usize << 30) {
        return Err(JobError::bad_request("the packed frames pass 4 GB: send fewer per request"));
    }
    let bad = |e: std::io::Error| JobError::bad_request(format!("{}: {e}", path.display()));
    let len = std::fs::metadata(path).map_err(bad)?.len();
    if len != want as u64 {
        return Err(JobError::bad_request(format!("{}: {len} bytes, expected {want} for {n} frames", path.display())));
    }
    let mut v = vec![0u8; want];
    effectcraft_ml_protocol::exchange::read_into(path, &mut v).map_err(bad)?;
    Ok(v)
}

/// One packed frame (`w × h × 3` float16) resized to `side × side` (bilinear), as three planes
/// 0..1.
pub fn resize_planes(bytes: &[u8], (w, h): (usize, usize), side: usize) -> Vec<f32> {
    let px = |x: usize, y: usize, c: usize| -> f32 {
        let i = ((y.min(h.saturating_sub(1)) * w + x.min(w.saturating_sub(1))) * 3 + c) * 2;
        bytes.get(i..i + 2).map_or(0.0, |b| half::f16::from_le_bytes([b[0], b[1]]).to_f32())
    };
    let mut out = vec![0f32; 3 * side * side];
    if w == 0 || h == 0 {
        return out;
    }
    let (sx, sy) = (w as f32 / side as f32, h as f32 / side as f32);
    for y in 0..side {
        let fy = ((y as f32 + 0.5) * sy - 0.5).max(0.0);
        let (y0, ty) = (fy.floor() as usize, fy - fy.floor());
        for x in 0..side {
            let fx = ((x as f32 + 0.5) * sx - 0.5).max(0.0);
            let (x0, tx) = (fx.floor() as usize, fx - fx.floor());
            for c in 0..3 {
                let top = px(x0, y0, c) * (1.0 - tx) + px(x0 + 1, y0, c) * tx;
                let bot = px(x0, y0 + 1, c) * (1.0 - tx) + px(x0 + 1, y0 + 1, c) * tx;
                out[(c * side + y) * side + x] = (top * (1.0 - ty) + bot * ty).clamp(0.0, 1.0);
            }
        }
    }
    out
}

/// The export of classifier `name` to run: the requested precision, else the other, whichever
/// is installed first; `missing_model` naming the preferred one.
pub fn choose(engine: &Engine, name: &str, half: bool) -> Result<String, JobError> {
    let cands = [export_id(name, half), export_id(name, !half)];
    let known: Vec<&String> = cands.iter().filter(|id| engine.registry.get(id).is_some()).collect();
    if let Some(id) = known.iter().find(|id| engine.registry.get(id).is_some_and(|s| engine.dirs.locate(s).is_some())) {
        return Ok((*id).clone());
    }
    match known.first() {
        Some(id) => {
            engine.require(id)?;
            Ok((*id).clone())
        }
        None => Err(JobError::missing_model(format!("{name}: no export of this scene-change model is registered"))),
    }
}

/// `cuts`: see the module docs.
pub fn cuts(engine: &Engine, job: &Job, p: &CutsParams) -> Result<CutsReply, JobError> {
    let t0 = Instant::now();
    let name = p.model.as_deref().map(str::trim).filter(|m| !m.is_empty()).unwrap_or(DEFAULT_CUT_MODEL);
    if !CUT_MODELS.contains(&name) {
        return Err(JobError::bad_request(format!("unknown scene-change model \"{name}\" (known: {})", CUT_MODELS.join(", "))));
    }
    let (w, h, n) = (p.width as usize, p.height as usize, p.count as usize);
    if w == 0 || h == 0 || p.width > onnx::MAX_SIDE || p.height > onnx::MAX_SIDE {
        return Err(JobError::bad_request(format!("frame size {w}×{h} out of range")));
    }
    if n < 2 {
        return Err(JobError::bad_request("cuts needs at least two frames"));
    }
    let frame_bytes = w * h * 3 * 2;
    let bytes = read_packed(Path::new(&p.input), frame_bytes, n)?;
    let id = choose(engine, name, p.half)?;
    let model = onnx::load(engine, &id)?;
    let input = model.inputs.first().cloned().ok_or_else(|| JobError::internal(format!("{id} has no input")))?;
    // `6 × S × S` or `1 × 6 × S × S`; a dynamic side takes the default.
    let side = input.dims.last().copied().filter(|d| *d > 0).map_or(SIDE, |d| d as usize);
    let shape: Vec<usize> = if input.dims.len() == 4 { vec![1, 6, side, side] } else { vec![6, side, side] };
    let plane = |i: usize| bytes.get(i * frame_bytes..(i + 1) * frame_bytes).map(|b| resize_planes(b, (w, h), side));
    let mut prev = plane(0).ok_or_else(|| JobError::internal("frame index"))?;
    let mut scores = Vec::with_capacity(n - 1);
    for i in 1..n {
        // A safe point per pair (no session lock held).
        job.checkpoint()?;
        job.progress(i as f64 / n as f64, "Finding scene cuts");
        let cur = plane(i).ok_or_else(|| JobError::internal("frame index"))?;
        let pair: Vec<f32> = prev.iter().chain(&cur).copied().collect();
        let t = match model.elem {
            Elem::F16 => Planes::F16(pair.iter().map(|v| half::f16::from_f32(*v)).collect()),
            Elem::F32 => Planes::F32(pair),
        };
        let (_, out) = model.run(&[(input.name.as_str(), &t, shape.clone())])?;
        scores.push(out.at(0).clamp(0.0, 1.0));
        prev = cur;
    }
    Ok(CutsReply { scores, model: id, provider: model.provider.into(), ms: t0.elapsed().as_secs_f64() * 1000.0 })
}
