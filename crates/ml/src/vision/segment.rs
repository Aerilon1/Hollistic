//! Foreground mattes (`segment`): the AI Matte effect and Roto Brush's "Animation
//! matte" model.
//!
//! The model (`isnet-anime`): ISNet (Qin et al., "Highly Accurate Dichotomous Image
//! Segmentation") trained on animation characters by SkyTNT's anime-segmentation, published as ONNX
//! on Hugging Face (`skytnt/anime-seg`, `isnetis.onnx`, Apache-2.0). Input `img` `1 × 3 × 1024 ×
//! 1024` RGB 0..1 (no mean or deviation), output `mask` `1 × 1 × 1024 × 1024`, the foreground
//! probability.
//!
//! A request:
//! 1. Reads the packed frames (float16 RGB, [`super::analyse::read_packed`]).
//! 2. **Letterboxes** each frame into the model's square ([`Letterbox`]): scaled by
//!    `min(side / w, side / h)` with a bilinear filter (pixel centres aligned, edges clamped:
//!    OpenCV's `INTER_LINEAR` and PyTorch's `align_corners = False`, what the model's own
//!    preprocessing uses), centred, the border zero (the model's training padding).
//! 3. Runs the model, crops the letterboxed part of the mask and resizes it back to the frame
//!    (bilinear), clamped to 0..1.
//! 4. Writes `count` single-channel planes as unsigned 16-bit (default) or float16.
//!
//! [`Letterbox`] is shared with object detection (`super::detect`), whose border is grey.

use std::path::Path;
use std::time::Instant;

use effectcraft_ml_protocol::{DEFAULT_SEGMENT_MODEL, FrameFormat, SEGMENT_MODELS, SegmentParams, SegmentReply};
use half::f16;
use rayon::prelude::*;

use super::analyse::read_packed;
use super::onnx::{self, Elem, OnnxModel, Planes};
use super::resize::{resize_bilinear, unit};
use super::upscale::export_id;
use crate::engine::{Engine, Job, JobError};

/// Most frames in one request.
pub const MAX_COUNT: u32 = 64;

/// A matte model: its registry stem and square input side (when the model's shape doesn't say).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Family {
    pub name: &'static str,
    pub side: usize,
}

/// The models, in [`SEGMENT_MODELS`] order.
pub const FAMILIES: &[Family] = &[Family { name: "isnet-anime", side: 1024 }];

/// `preload` of matte export `id` (`<model>-fp16|fp32`), opened as `segment`
/// opens it.
pub(crate) fn preload_id(engine: &Engine, _: &Job, id: &str) -> Option<Result<(), JobError>> {
    FAMILIES.iter().any(|f| export_id(f.name, true) == id || export_id(f.name, false) == id).then(|| onnx::load(engine, id).map(|_| ()))
}

pub fn family(name: &str) -> Option<&'static Family> {
    FAMILIES.iter().find(|f| f.name == name)
}

/// The export of `stem` to run: the requested precision, else the other, whichever is installed
/// first; `missing_model` naming the preferred one (`what`: the kind of model, for the message
/// when none is registered).
pub fn choose(engine: &Engine, stem: &str, half: bool, what: &str) -> Result<String, JobError> {
    let cands = [export_id(stem, half), export_id(stem, !half)];
    let known: Vec<&String> = cands.iter().filter(|id| engine.registry.get(id).is_some()).collect();
    if let Some(id) = known.iter().find(|id| engine.registry.get(id).is_some_and(|s| engine.dirs.locate(s).is_some())) {
        return Ok((*id).clone());
    }
    match known.first() {
        Some(id) => {
            engine.require(id)?;
            Ok((*id).clone())
        }
        None => Err(JobError::missing_model(format!("{stem}: no export of this {what} is registered"))),
    }
}

/// Where a `w × h` frame lies in a `side × side` letterboxed input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Letterbox {
    pub side: usize,
    /// The frame's scaled size and its top-left corner in the square.
    pub nw: usize,
    pub nh: usize,
    pub px: usize,
    pub py: usize,
    /// The frame's size.
    pub w: usize,
    pub h: usize,
}

impl Letterbox {
    /// The frame scaled by `min(side / w, side / h)` (sides rounded, at least 1), centred.
    pub fn new((w, h): (usize, usize), side: usize) -> Letterbox {
        let (w, h, side) = (w.max(1), h.max(1), side.max(1));
        let k = (side as f64 / w as f64).min(side as f64 / h as f64);
        let nw = ((w as f64 * k).round() as usize).clamp(1, side);
        let nh = ((h as f64 * k).round() as usize).clamp(1, side);
        Letterbox { side, nw, nh, px: (side - nw) / 2, py: (side - nh) / 2, w, h }
    }

    /// A point of the square (model pixels) in frame pixels (unclamped).
    pub fn to_frame(&self, x: f32, y: f32) -> (f32, f32) {
        ((x - self.px as f32) * self.w as f32 / self.nw as f32, (y - self.py as f32) * self.h as f32 / self.nh as f32)
    }

    /// One packed frame (`w × h × 3` float16, values clamped by [`unit`]) as three `side × side`
    /// planes, the border `fill`.
    pub fn planes(&self, frame: &[u8], fill: f32) -> Vec<f32> {
        let (w, h, s) = (self.w, self.h, self.side);
        let px = |x: usize, y: usize, c: usize| -> f32 {
            let i = ((y.min(h - 1) * w + x.min(w - 1)) * 3 + c) * 2;
            frame.get(i..i + 2).map_or(0.0, |b| unit(f16::from_le_bytes([b[0], b[1]]).to_f32()))
        };
        let (sx, sy) = (w as f32 / self.nw as f32, h as f32 / self.nh as f32);
        let mut out = vec![fill; 3 * s * s];
        let (p0, rest) = out.split_at_mut(s * s);
        let (p1, p2) = rest.split_at_mut(s * s);
        let rows = p0.par_chunks_mut(s).zip(p1.par_chunks_mut(s)).zip(p2.par_chunks_mut(s));
        rows.enumerate().for_each(|(y, ((r0, r1), r2))| {
            if y < self.py || y >= self.py + self.nh {
                return;
            }
            let fy = ((y - self.py) as f32 + 0.5) * sy - 0.5;
            let fy = fy.max(0.0);
            let (y0, ty) = (fy.floor() as usize, fy - fy.floor());
            for x in self.px..self.px + self.nw {
                let fx = (((x - self.px) as f32 + 0.5) * sx - 0.5).max(0.0);
                let (x0, tx) = (fx.floor() as usize, fx - fx.floor());
                for (c, r) in [&mut *r0, &mut *r1, &mut *r2].into_iter().enumerate() {
                    let top = px(x0, y0, c) * (1.0 - tx) + px(x0 + 1, y0, c) * tx;
                    let bot = px(x0, y0 + 1, c) * (1.0 - tx) + px(x0 + 1, y0 + 1, c) * tx;
                    if let Some(o) = r.get_mut(x) {
                        *o = top * (1.0 - ty) + bot * ty;
                    }
                }
            }
        });
        out
    }

    /// The frame's part of a `side × side` plane, resized back to the frame (bilinear) and
    /// clamped to 0..1.
    pub fn uncrop(&self, plane: &[f32]) -> Vec<f32> {
        let s = self.side;
        let mut crop = Vec::with_capacity(self.nw * self.nh);
        for y in self.py..self.py + self.nh {
            let row = y * s + self.px;
            match plane.get(row..row + self.nw) {
                Some(r) => crop.extend_from_slice(r),
                None => crop.extend(std::iter::repeat_n(0.0, self.nw)),
            }
        }
        resize_bilinear(&crop, (self.nw, self.nh), (self.w, self.h), |v| if v.is_nan() { 0.0 } else { v.clamp(0.0, 1.0) })
    }
}

/// `planes` in the model's precision.
pub fn tensor(elem: Elem, planes: Vec<f32>) -> Planes {
    match elem {
        Elem::F16 => Planes::F16(planes.iter().map(|v| f16::from_f32(*v)).collect()),
        Elem::F32 => Planes::F32(planes),
    }
}

/// The square side of `model`'s image input (`default` when dynamic).
pub fn model_side(model: &OnnxModel, default: usize) -> usize {
    model.inputs.first().and_then(|i| i.dims.last().copied()).filter(|d| *d > 0).map_or(default, |d| d as usize)
}

/// One frame's matte at the frame's size (letterboxed planes in, the mask cropped and resized).
pub fn run_one(model: &OnnxModel, lb: &Letterbox, planes: Vec<f32>) -> Result<Vec<f32>, JobError> {
    let inp = model.inputs.first().ok_or_else(|| JobError::internal(format!("{} has no input", model.id)))?;
    let s = lb.side;
    let t = tensor(model.elem, planes);
    model.run_view(&[(inp.name.as_str(), &t, vec![1, 3, s, s])], |shape, out| {
        let n = s * s;
        if out.len() < n || shape.iter().rev().take(2).product::<usize>() != n {
            return Err(JobError::internal(format!("{}: output {shape:?} isn't {s}×{s}", model.id)));
        }
        let plane: Vec<f32> = (0..n).map(|i| out.at(i)).collect();
        Ok(lb.uncrop(&plane))
    })?
}

/// `segment`: see the module docs.
pub fn segment(engine: &Engine, job: &Job, p: &SegmentParams) -> Result<SegmentReply, JobError> {
    let t0 = Instant::now();
    let name = p.model.as_deref().map(str::trim).filter(|m| !m.is_empty()).unwrap_or(DEFAULT_SEGMENT_MODEL);
    let fam = family(name).ok_or_else(|| JobError::bad_request(format!("unknown matte model \"{name}\" (known: {})", SEGMENT_MODELS.join(", "))))?;
    let (w, h, n) = (p.width as usize, p.height as usize, p.count as usize);
    if w == 0 || h == 0 || p.width > onnx::MAX_SIDE || p.height > onnx::MAX_SIDE {
        return Err(JobError::bad_request(format!("frame size {w}×{h} out of range")));
    }
    if p.count == 0 || p.count > MAX_COUNT {
        return Err(JobError::bad_request(format!("count {} out of range (1..{MAX_COUNT})", p.count)));
    }
    if p.input.is_empty() || p.out.is_empty() {
        return Err(JobError::bad_request("segment needs an input and an output file"));
    }
    let frame_bytes = w * h * 3 * 2;
    let id = choose(engine, fam.name, p.half, "matte model")?;
    let bytes = read_packed(Path::new(&p.input), frame_bytes, n)?;
    let model = onnx::load(engine, &id)?;
    let lb = Letterbox::new((w, h), model_side(&model, fam.side));
    let tr = Instant::now();
    let mut out_u16: Vec<u16> = vec![];
    let mut out_f16: Vec<f16> = vec![];
    for i in 0..n {
        job.check()?;
        if n > 1 {
            job.progress(i as f64 / n as f64, "Matting");
        }
        let frame = bytes.get(i * frame_bytes..(i + 1) * frame_bytes).ok_or_else(|| JobError::internal("frame index"))?;
        let m = run_one(&model, &lb, lb.planes(frame, 0.0))?;
        match p.format {
            FrameFormat::U16 => out_u16.extend(m.iter().map(|v| (v * 65535.0 + 0.5) as u16)),
            FrameFormat::F16 => out_f16.extend(m.iter().map(|v| f16::from_f32(*v))),
        }
    }
    let run_ms = tr.elapsed().as_secs_f64() * 1000.0;
    match p.format {
        FrameFormat::U16 => onnx::write_frame_u16(Path::new(&p.out), &out_u16)?,
        FrameFormat::F16 => onnx::write_frame(Path::new(&p.out), &out_f16)?,
    }
    Ok(SegmentReply {
        output: p.out.clone(),
        width: p.width,
        height: p.height,
        count: p.count,
        format: p.format,
        model: id,
        input_size: lb.side as u32,
        provider: model.provider.into(),
        ms: t0.elapsed().as_secs_f64() * 1000.0,
        run_ms,
    })
}
