//! Object detection (`detect`): Layer ▸ Detect Objects, Auto Reframe's
//! detected-object subject, markers per class.
//!
//! The model (`yolov9-s`; `-m` and `-c` are gone): YOLOv9 (Wang, Yeh, Liao, "YOLOv9: Learning
//! What You Want to Learn Using Programmable Gradient Information", 2024) trained on COCO's 80
//! classes, as ONNX exports of the authors' converted weights published on Hugging Face by
//! Mobilint (`mobilint/YOLOv9s`, `YOLOv9m`, `YOLOv9c`). **The weights are GPL-3.0** (the
//! authors' licence): fine for personal use, which is what this fork is for. Input `input`
//! `N × 3 × 640 × 640` RGB 0..1; output `N × 84 × 8400`: per anchor the box centre, width and
//! height (input pixels) then 80 class scores (already through a sigmoid). No suppression in the
//! graph: it is done here.
//!
//! A request:
//! 1. Letterboxes each frame into the 640 square ([`super::segment::Letterbox`], bilinear, the
//!    border grey 114/255 as the models were trained).
//! 2. Runs the model; per anchor the best class (of `classes`, when given) with its score; scores
//!    under `confidence` are dropped, the rest become boxes in frame pixels (clamped to the frame).
//! 3. **Non-maximum suppression** per class ([`nms`]): best first, a box overlapping a kept box
//!    of its class by more than `iou` (intersection over union) is dropped; at most
//!    `maxDetections` boxes per frame, best first.

use std::path::Path;
use std::time::Instant;

use effectcraft_ml_protocol::{DEFAULT_DETECT_MODEL, DETECT_MODELS, DetectParams, DetectReply, Detection, MAX_DETECTIONS};

use super::analyse::read_packed;
use super::onnx::{self, OnnxModel};
use super::segment::{Letterbox, choose, model_side, tensor};
use crate::engine::{Engine, Job, JobError};

/// Most frames in one request.
pub const MAX_COUNT: u32 = 256;

/// The models' input side when their shape doesn't say.
pub const SIDE: usize = 640;

/// COCO's classes.
pub const CLASSES: usize = 80;

/// The letterbox border (YOLO's grey).
pub const FILL: f32 = 114.0 / 255.0;

/// Candidates kept for suppression (the best), as YOLO's own post-processing caps them.
pub const MAX_CANDIDATES: usize = 30_000;

/// The registry stems of the models, in [`DETECT_MODELS`] order.
pub fn known(name: &str) -> bool {
    DETECT_MODELS.contains(&name)
}

/// `preload` of detection export `id` (`<model>-fp16|fp32`), opened as `detect`
/// opens it.
pub(crate) fn preload_id(engine: &Engine, _: &Job, id: &str) -> Option<Result<(), JobError>> {
    use super::upscale::export_id;
    DETECT_MODELS.iter().any(|m| export_id(m, true) == id || export_id(m, false) == id).then(|| onnx::load(engine, id).map(|_| ()))
}

/// Intersection over union of two `[x0, y0, x1, y1]` boxes (0 when either is empty).
pub fn iou(a: &[f32; 4], b: &[f32; 4]) -> f32 {
    let ix = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0);
    let iy = (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
    let i = ix * iy;
    let area = |r: &[f32; 4]| (r[2] - r[0]).max(0.0) * (r[3] - r[1]).max(0.0);
    let u = area(a) + area(b) - i;
    if u > 0.0 { i / u } else { 0.0 }
}

/// Greedy non-maximum suppression per class: `boxes` best first; each box is kept unless a kept
/// box of its class overlaps it by more than `threshold`; at most `max` kept (best first).
pub fn nms(mut boxes: Vec<Detection>, threshold: f32, max: usize) -> Vec<Detection> {
    boxes.retain(|d| d.score.is_finite() && d.bbox.iter().all(|v| v.is_finite()));
    boxes.sort_by(|a, b| b.score.total_cmp(&a.score));
    boxes.truncate(MAX_CANDIDATES);
    let mut kept: Vec<Detection> = Vec::new();
    for d in boxes {
        if kept.len() >= max {
            break;
        }
        if kept.iter().any(|k| k.class == d.class && iou(&k.bbox, &d.bbox) > threshold) {
            continue;
        }
        kept.push(d);
    }
    kept
}

/// The candidates of one frame from the model's output `out` (shape `[1, 4 + nc, anchors]` or
/// `[1, anchors, 4 + nc]` for `nc` classes): per anchor the best allowed class, scores of at
/// least `confidence`, boxes mapped to frame pixels through `lb` and clamped to the frame.
pub fn decode(shape: &[usize], out: &dyn Fn(usize) -> f32, nc: usize, lb: &Letterbox, confidence: f32, classes: &[u16]) -> Result<Vec<Detection>, String> {
    let (a, b) = match shape {
        [1, a, b] | [a, b] => (*a, *b),
        _ => return Err(format!("unexpected output shape {shape:?}")),
    };
    let fields = nc + 4;
    let (anchors, channel_major) = if a == fields {
        (b, true)
    } else if b == fields {
        (a, false)
    } else {
        return Err(format!("unexpected output shape {shape:?} for {nc} classes"));
    };
    let at = |field: usize, anchor: usize| if channel_major { out(field * anchors + anchor) } else { out(anchor * fields + field) };
    let allowed = |c: usize| classes.is_empty() || classes.iter().any(|k| *k as usize == c);
    let (fw, fh) = (lb.w as f32, lb.h as f32);
    let mut v = Vec::new();
    for i in 0..anchors {
        let mut best = (usize::MAX, f32::NEG_INFINITY);
        for c in 0..nc {
            if !allowed(c) {
                continue;
            }
            let s = at(4 + c, i);
            if s > best.1 {
                best = (c, s);
            }
        }
        if best.0 == usize::MAX || best.1.is_nan() || best.1 < confidence {
            continue;
        }
        let (cx, cy, w, h) = (at(0, i), at(1, i), at(2, i), at(3, i));
        let (x0, y0) = lb.to_frame(cx - w / 2.0, cy - h / 2.0);
        let (x1, y1) = lb.to_frame(cx + w / 2.0, cy + h / 2.0);
        let bbox = [x0.clamp(0.0, fw), y0.clamp(0.0, fh), x1.clamp(0.0, fw), y1.clamp(0.0, fh)];
        if !(bbox[2] > bbox[0] && bbox[3] > bbox[1]) {
            continue;
        }
        v.push(Detection { class: best.0.min(u16::MAX as usize) as u16, score: best.1.min(1.0), bbox });
    }
    Ok(v)
}

/// One frame's boxes (letterboxed planes in).
pub fn run_one(model: &OnnxModel, lb: &Letterbox, planes: Vec<f32>, p: &DetectParams) -> Result<Vec<Detection>, JobError> {
    let inp = model.inputs.first().ok_or_else(|| JobError::internal(format!("{} has no input", model.id)))?;
    let s = lb.side;
    let t = tensor(model.elem, planes);
    let found = model.run_view(&[(inp.name.as_str(), &t, vec![1, 3, s, s])], |shape, out| {
        decode(shape, &|i| out.at(i), CLASSES, lb, p.confidence, &p.classes).map_err(|e| JobError::internal(format!("{}: {e}", model.id)))
    })??;
    Ok(nms(found, p.iou, p.max_detections.clamp(1, MAX_DETECTIONS) as usize))
}

/// `detect`: see the module docs.
pub fn detect(engine: &Engine, job: &Job, p: &DetectParams) -> Result<DetectReply, JobError> {
    let t0 = Instant::now();
    let name = p.model.as_deref().map(str::trim).filter(|m| !m.is_empty()).unwrap_or(DEFAULT_DETECT_MODEL);
    if !known(name) {
        return Err(JobError::bad_request(format!("unknown detection model \"{name}\" (known: {})", DETECT_MODELS.join(", "))));
    }
    let (w, h, n) = (p.width as usize, p.height as usize, p.count as usize);
    if w == 0 || h == 0 || p.width > onnx::MAX_SIDE || p.height > onnx::MAX_SIDE {
        return Err(JobError::bad_request(format!("frame size {w}×{h} out of range")));
    }
    if p.count == 0 || p.count > MAX_COUNT {
        return Err(JobError::bad_request(format!("count {} out of range (1..{MAX_COUNT})", p.count)));
    }
    if !(0.0..=1.0).contains(&p.confidence) || !(0.0..=1.0).contains(&p.iou) {
        return Err(JobError::bad_request("confidence and iou are 0..1"));
    }
    if p.classes.iter().any(|c| *c >= 80) {
        return Err(JobError::bad_request("classes are COCO indices 0..79"));
    }
    if p.input.is_empty() {
        return Err(JobError::bad_request("detect needs an input file"));
    }
    let frame_bytes = w * h * 3 * 2;
    let id = choose(engine, name, p.half, "detection model")?;
    let bytes = read_packed(Path::new(&p.input), frame_bytes, n)?;
    let model = onnx::load(engine, &id)?;
    let lb = Letterbox::new((w, h), model_side(&model, SIDE));
    let tr = Instant::now();
    let mut frames = Vec::with_capacity(n);
    for i in 0..n {
        job.check()?;
        if n > 1 {
            job.progress(i as f64 / n as f64, "Detecting objects");
        }
        let frame = bytes.get(i * frame_bytes..(i + 1) * frame_bytes).ok_or_else(|| JobError::internal("frame index"))?;
        frames.push(run_one(&model, &lb, lb.planes(frame, FILL), p)?);
    }
    Ok(DetectReply {
        frames,
        model: id,
        input_size: lb.side as u32,
        provider: model.provider.into(),
        ms: t0.elapsed().as_secs_f64() * 1000.0,
        run_ms: tr.elapsed().as_secs_f64() * 1000.0,
    })
}
