//! YuNet (Shiqi Yu et al., OpenCV Zoo, MIT) in plain Rust: the face detector Blur Faces
//! and Auto Reframe find faces with. The official `face_detection_yunet_2023mar.onnx` is read by a
//! small ONNX reader that takes only what this network is made of (convolutions, plain, 1×1 and
//! depthwise; ReLU; 2×2 max pooling; nearest ×2 resizing; addition; and the heads' transpose,
//! reshape and sigmoid) and runs it channels-last on the [`nn`](crate::nn) kernels, on the
//! processor: no AI runtime and no graphics card needed.
//!
//! The network is fully convolutional: a frame is fed at its own size padded to a multiple of 32.
//! Faces are decoded as OpenCV's `FaceDetectorYN` does (score `√(cls·obj)`, box centre
//! `(cell + offset)·stride`, size `exp(·)·stride`).

use std::collections::HashMap;

use crate::Result;
use crate::nn::{Conv, Depthwise, Linear};

/// The export's file.
pub const FILE: &str = "face_detection_yunet_2023mar.onnx";
/// Its size and SHA-256 (opencv_zoo commit f12e12798e8314f7c074a6656816c048dcc95b7a).
pub const SIZE: u64 = 232_589;
pub const SHA256: &str = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4";
/// Where it comes from.
pub const URL: &str = "https://media.githubusercontent.com/media/opencv/opencv_zoo/f12e12798e8314f7c074a6656816c048dcc95b7a/models/face_detection_yunet/face_detection_yunet_2023mar.onnx";
/// The strides of its three output levels.
pub const STRIDES: [usize; 3] = [8, 16, 32];
/// The input's sides are multiples of this.
pub const ALIGN: usize = 32;
/// The largest input side run (pixels).
pub const MAX_SIDE: usize = 4096;
/// Overlapping faces: a face overlapping a better one by more than this is dropped.
pub const NMS_IOU: f32 = 0.3;

/// The most bytes of a model file read.
const MAX_FILE: usize = 64 << 20;
/// The most nodes and constants a graph may have.
const MAX_NODES: usize = 4096;
/// The most values in one constant.
const MAX_CONST: usize = 1 << 24;

// ---------------------------------------------------------------- protocol buffers

/// A field of a protocol-buffer message: number and value.
enum Field<'a> {
    Int(u64),
    Bytes(&'a [u8]),
    Fixed32([u8; 4]),
}

fn varint(b: &[u8], i: &mut usize) -> Result<u64> {
    let mut v = 0u64;
    for shift in (0..64).step_by(7) {
        let c = *b.get(*i).ok_or("truncated model")?;
        *i += 1;
        v |= u64::from(c & 0x7f) << shift;
        if c < 0x80 {
            return Ok(v);
        }
    }
    Err("bad model (varint)".into())
}

/// The fields of message `b`, in order.
fn fields(b: &[u8]) -> Result<Vec<(u64, Field<'_>)>> {
    let mut out = vec![];
    let mut i = 0usize;
    while i < b.len() {
        let key = varint(b, &mut i)?;
        let (num, wire) = (key >> 3, key & 7);
        let f = match wire {
            0 => Field::Int(varint(b, &mut i)?),
            1 => {
                i = i.checked_add(8).filter(|e| *e <= b.len()).ok_or("truncated model")?;
                continue;
            }
            2 => {
                let n = usize::try_from(varint(b, &mut i)?).map_err(|_| "bad model (length)")?;
                let end = i.checked_add(n).filter(|e| *e <= b.len()).ok_or("truncated model")?;
                let s = b.get(i..end).ok_or("truncated model")?;
                i = end;
                Field::Bytes(s)
            }
            5 => {
                let s = b.get(i..i + 4).ok_or("truncated model")?;
                i += 4;
                Field::Fixed32([s[0], s[1], s[2], s[3]])
            }
            _ => return Err("bad model (wire type)".into()),
        };
        out.push((num, f));
    }
    Ok(out)
}

fn text(f: &Field<'_>) -> Option<String> {
    match f {
        Field::Bytes(b) => Some(String::from_utf8_lossy(b).into_owned()),
        _ => None,
    }
}

/// Repeated integers: packed or one per field.
fn ints(fs: &[(u64, Field<'_>)], num: u64) -> Result<Vec<i64>> {
    let mut v = vec![];
    for (n, f) in fs {
        if *n != num {
            continue;
        }
        match f {
            Field::Int(x) => v.push(*x as i64),
            Field::Bytes(b) => {
                let mut i = 0;
                while i < b.len() {
                    v.push(varint(b, &mut i)? as i64);
                }
            }
            Field::Fixed32(_) => return Err("bad model (integers)".into()),
        }
        if v.len() > MAX_NODES {
            return Err("bad model (too many integers)".into());
        }
    }
    Ok(v)
}

/// A graph constant (`TensorProto`): name, dims and float values (int64 ones converted).
fn tensor(b: &[u8]) -> Result<(String, Vec<usize>, Vec<f32>)> {
    let fs = fields(b)?;
    let name = fs.iter().find(|f| f.0 == 8).and_then(|f| text(&f.1)).unwrap_or_default();
    let dims: Vec<usize> = ints(&fs, 1)?.into_iter().map(|d| usize::try_from(d).map_err(|_| "bad model (dims)")).collect::<std::result::Result<_, _>>()?;
    let count = dims.iter().try_fold(1usize, |a, &d| a.checked_mul(d)).filter(|n| *n <= MAX_CONST).ok_or("bad model (constant too large)")?;
    let kind = fs.iter().find_map(|f| if let (2, Field::Int(k)) = (f.0, &f.1) { Some(*k) } else { None }).unwrap_or(0);
    let raw = fs.iter().find_map(|f| if let (9, Field::Bytes(b)) = (f.0, &f.1) { Some(*b) } else { None });
    let values: Vec<f32> = match (kind, raw) {
        (1, Some(r)) => r.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect(),
        (7, Some(r)) => r.as_chunks::<8>().0.iter().map(|c| i64::from_le_bytes(*c) as f32).collect(),
        (7, None) => ints(&fs, 7)?.into_iter().map(|v| v as f32).collect(),
        (1, None) => {
            let mut v = vec![];
            for (n, f) in &fs {
                match (n, f) {
                    (4, Field::Bytes(b)) => v.extend(b.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c))),
                    (4, Field::Fixed32(c)) => v.push(f32::from_le_bytes(*c)),
                    _ => {}
                }
            }
            v
        }
        _ => return Err(format!("{name}: unsupported constant type {kind}")),
    };
    if values.len() != count {
        return Err(format!("{name}: {} values for dims {dims:?}", values.len()));
    }
    Ok((name, dims, values))
}

// ---------------------------------------------------------------- the network

#[derive(Debug)]
enum Op {
    /// A 1×1 convolution, a 3×3 (or other square) dense one, a depthwise one; padding (top, left); ReLU fused later.
    Pointwise(Linear),
    Conv(Conv, usize),
    Depthwise(Depthwise, usize),
    Relu,
    /// 2×2 max pooling, stride 2.
    MaxPool,
    /// Nearest resizing by a whole factor.
    Upsample(usize),
    Add,
    Sigmoid,
    /// Transpose to channels-last, reshape: the data stays as it is (it is channels-last already).
    Keep,
}

#[derive(Debug)]
struct Step {
    op: Op,
    inputs: Vec<usize>,
    output: usize,
}

/// The loaded network.
pub struct YuNet {
    steps: Vec<Step>,
    input: usize,
    /// Value ids of `cls_8 … kps_32` by name.
    outputs: HashMap<String, usize>,
    values: usize,
}

/// A face: box `[x0, y0, x1, y1]` (frame pixels) and score.
pub type Found = ([f32; 4], f32);

impl YuNet {
    /// From the official export's bytes (checked against [`SHA256`]).
    pub fn from_onnx(bytes: &[u8]) -> Result<YuNet> {
        let got = crate::sha256::hex(bytes);
        if got != SHA256 {
            return Err(format!("{FILE}: the file does not match (SHA-256 {got}, expected {SHA256})"));
        }
        Self::read(bytes)
    }

    fn read(bytes: &[u8]) -> Result<YuNet> {
        if bytes.len() > MAX_FILE {
            return Err("face detector: the file is too large".into());
        }
        let model = fields(bytes)?;
        let graph = model.iter().find_map(|f| if let (7, Field::Bytes(b)) = (f.0, &f.1) { Some(*b) } else { None }).ok_or("face detector: no graph")?;
        let g = fields(graph)?;
        let mut ids: HashMap<String, usize> = HashMap::new();
        let mut consts: HashMap<String, (Vec<usize>, Vec<f32>)> = HashMap::new();
        for (n, f) in &g {
            if let (5, Field::Bytes(b)) = (n, f) {
                let (name, dims, v) = tensor(b)?;
                consts.insert(name, (dims, v));
                if consts.len() > MAX_NODES {
                    return Err("face detector: too many constants".into());
                }
            }
        }
        let input_name = g
            .iter()
            .find_map(|f| if let (11, Field::Bytes(b)) = (f.0, &f.1) { fields(b).ok()?.iter().find(|x| x.0 == 1).and_then(|x| text(&x.1)) } else { None })
            .ok_or("face detector: no input")?;
        let input = id_of(&input_name, &mut ids);
        let mut steps = vec![];
        for (n, f) in &g {
            let (1, Field::Bytes(node)) = (n, f) else { continue };
            if steps.len() >= MAX_NODES {
                return Err("face detector: too many nodes".into());
            }
            let nf = fields(node)?;
            let ins: Vec<String> = nf.iter().filter(|x| x.0 == 1).filter_map(|x| text(&x.1)).collect();
            let out = nf.iter().find(|x| x.0 == 2).and_then(|x| text(&x.1)).ok_or("face detector: a node has no output")?;
            let op_type = nf.iter().find(|x| x.0 == 4).and_then(|x| text(&x.1)).unwrap_or_default();
            let mut attr: HashMap<String, Vec<i64>> = HashMap::new();
            let mut sattr: HashMap<String, String> = HashMap::new();
            for (k, a) in &nf {
                let (5, Field::Bytes(a)) = (k, a) else { continue };
                let af = fields(a)?;
                let name = af.iter().find(|x| x.0 == 1).and_then(|x| text(&x.1)).unwrap_or_default();
                let mut v = ints(&af, 8)?;
                if let Some((_, Field::Int(i))) = af.iter().find(|x| x.0 == 3) {
                    v.push(*i as i64);
                }
                if let Some(s) = af.iter().find(|x| x.0 == 4).and_then(|x| text(&x.1)) {
                    sattr.insert(name.clone(), s);
                }
                attr.insert(name, v);
            }
            let first = ins.first().ok_or_else(|| format!("{out}: no input"))?;
            let get = |k: &str| attr.get(k).cloned().unwrap_or_default();
            let weight = |k: usize| ins.get(k).and_then(|n| consts.get(n)).ok_or_else(|| format!("{out}: input {k} is not a constant"));
            let op = match op_type.as_str() {
                "Conv" => {
                    let (wd, w) = weight(1)?;
                    let b = match ins.get(2) {
                        Some(n) => consts.get(n).map(|c| c.1.clone()).ok_or_else(|| format!("{out}: bias is not a constant"))?,
                        None => vec![0.0; wd.first().copied().unwrap_or(0)],
                    };
                    let &[o, i, kh, kw] = wd.as_slice() else { return Err(format!("{out}: unexpected filter shape")) };
                    let (group, strides, pads) = (get("group").first().copied().unwrap_or(1), get("strides"), get("pads"));
                    let stride = strides.first().copied().unwrap_or(1);
                    let pad = pads.first().copied().unwrap_or(0);
                    let dil = get("dilations");
                    if kh != kw || kh > 7 || strides.iter().any(|s| *s != stride) || pads.iter().any(|p| *p != pad) || dil.iter().any(|d| *d != 1) {
                        return Err(format!("{out}: unsupported convolution"));
                    }
                    let (stride, pad) = (usize::try_from(stride).map_err(|_| "bad stride")?, usize::try_from(pad).map_err(|_| "bad pad")?);
                    if !(1..=4).contains(&stride) || pad >= kh || b.len() != o {
                        return Err(format!("{out}: unsupported convolution"));
                    }
                    let taps = kh * kw;
                    if group == 1 {
                        if kh == 1 && stride == 1 && pad == 0 {
                            // [o][i] → [i × o].
                            let mut wt = vec![0.0f32; i * o];
                            for oo in 0..o {
                                for ii in 0..i {
                                    wt[ii * o + oo] = *w.get(oo * i + ii).ok_or("bad filter")?;
                                }
                            }
                            Op::Pointwise(Linear { wt, b, inp: i, out: o })
                        } else {
                            // [o][i][ky][kx] → [(ky·ks + kx)·i + ci] × o.
                            let mut wt = vec![0.0f32; taps * i * o];
                            for oo in 0..o {
                                for ii in 0..i {
                                    for t in 0..taps {
                                        wt[(t * i + ii) * o + oo] = *w.get((oo * i + ii) * taps + t).ok_or("bad filter")?;
                                    }
                                }
                            }
                            Op::Conv(Conv { wt, b, inp: i, out: o, ks: kh, stride, pad: 0 }, pad)
                        }
                    } else if group as usize == o && i == 1 {
                        // [c][1][ky][kx] → [tap × c].
                        let mut dw = vec![0.0f32; taps * o];
                        for c in 0..o {
                            for t in 0..taps {
                                dw[t * o + c] = *w.get(c * taps + t).ok_or("bad filter")?;
                            }
                        }
                        Op::Depthwise(Depthwise { w: dw, b, c: o, ks: kh, stride }, pad)
                    } else {
                        return Err(format!("{out}: grouped convolutions are not supported"));
                    }
                }
                "Relu" => Op::Relu,
                "MaxPool" => {
                    if get("kernel_shape") != [2, 2]
                        || get("strides") != [2, 2]
                        || get("pads").iter().any(|p| *p != 0)
                        || get("ceil_mode").first().is_some_and(|c| *c != 0)
                    {
                        return Err(format!("{out}: only 2×2 max pooling is supported"));
                    }
                    Op::MaxPool
                }
                "Resize" => {
                    let scales = ins.get(2).and_then(|n| consts.get(n)).map(|c| c.1.clone()).unwrap_or_default();
                    let mode = sattr.get("mode").map(String::as_str).unwrap_or("nearest");
                    let k = scales.get(2).copied().unwrap_or(0.0);
                    if mode != "nearest" || scales.len() != 4 || scales.get(3) != Some(&k) || !(k == 2.0 || k == 4.0) {
                        return Err(format!("{out}: only nearest ×2 resizing is supported"));
                    }
                    Op::Upsample(k as usize)
                }
                "Add" => Op::Add,
                "Sigmoid" => Op::Sigmoid,
                "Transpose" => {
                    if get("perm") != [0, 2, 3, 1] {
                        return Err(format!("{out}: unsupported transpose"));
                    }
                    Op::Keep
                }
                "Reshape" => Op::Keep,
                other => return Err(format!("face detector: operator {other} is not supported")),
            };
            let runtime: Vec<&String> = match op {
                Op::Add => ins.iter().take(2).collect(),
                _ => vec![first],
            };
            let inputs = runtime.iter().map(|n| id_of(n, &mut ids)).collect();
            let output = id_of(&out, &mut ids);
            steps.push(Step { op, inputs, output });
        }
        let names = ["cls", "obj", "bbox", "kps"];
        let mut outputs = HashMap::new();
        for n in names {
            for s in STRIDES {
                let name = format!("{n}_{s}");
                let id = *ids.get(&name).ok_or_else(|| format!("face detector: no output {name}"))?;
                outputs.insert(name, id);
            }
        }
        // Every step's inputs come before it (the graph is in order).
        let mut known = vec![false; ids.len()];
        known[input] = true;
        for s in &steps {
            if s.inputs.iter().any(|i| !known[*i]) {
                return Err("face detector: the graph is not in order".into());
            }
            known[s.output] = true;
        }
        Ok(YuNet { steps, input, outputs, values: ids.len() })
    }

    /// The network's outputs (channels-last, by name) for `rgb` (straight 0–1, `w` × `h`; both
    /// multiples of [`ALIGN`], at most [`MAX_SIDE`]).
    fn run(&self, rgb: &[[f32; 3]], w: usize, h: usize) -> Result<HashMap<String, (Vec<f32>, [usize; 3])>> {
        if w == 0 || h == 0 || !w.is_multiple_of(ALIGN) || !h.is_multiple_of(ALIGN) || w > MAX_SIDE || h > MAX_SIDE || rgb.len() < w * h {
            return Err("face detector: bad input size".into());
        }
        // BGR, 0–255, channels-last.
        let x: Vec<f32> = rgb.iter().take(w * h).flat_map(|p| [p[2] * 255.0, p[1] * 255.0, p[0] * 255.0]).collect();
        let mut vals: Vec<Option<(Vec<f32>, [usize; 3])>> = (0..self.values).map(|_| None).collect();
        vals[self.input] = Some((x, [h, w, 3]));
        for s in &self.steps {
            let get = |k: usize| s.inputs.get(k).and_then(|i| vals.get(*i)).and_then(Option::as_ref).ok_or("face detector: an input was not computed");
            let (x, [hh, ww, c]) = get(0)?;
            let (x, hh, ww, c) = (x.as_slice(), *hh, *ww, *c);
            let y = match &s.op {
                Op::Pointwise(l) => {
                    if c != l.inp {
                        return Err("face detector: channel mismatch".into());
                    }
                    (l.forward(x, hh * ww), [hh, ww, l.out])
                }
                Op::Conv(cv, pad) => {
                    if c != cv.inp {
                        return Err("face detector: channel mismatch".into());
                    }
                    let (oh, ow) = ((hh + 2 * pad).saturating_sub(cv.ks) / cv.stride + 1, (ww + 2 * pad).saturating_sub(cv.ks) / cv.stride + 1);
                    (cv.forward_sized(x, hh, ww, oh, ow, [*pad, *pad]), [oh, ow, cv.out])
                }
                Op::Depthwise(d, pad) => {
                    if c != d.c {
                        return Err("face detector: channel mismatch".into());
                    }
                    let (oh, ow) = ((hh + 2 * pad).saturating_sub(d.ks) / d.stride + 1, (ww + 2 * pad).saturating_sub(d.ks) / d.stride + 1);
                    (d.forward_sized(x, hh, ww, oh, ow, [*pad, *pad]), [oh, ow, c])
                }
                Op::Relu => (x.iter().map(|v| v.max(0.0)).collect(), [hh, ww, c]),
                Op::Sigmoid => (x.iter().map(|v| 1.0 / (1.0 + (-v).exp())).collect(), [hh, ww, c]),
                Op::Keep => (x.to_vec(), [hh, ww, c]),
                Op::MaxPool => {
                    let (oh, ow) = (hh / 2, ww / 2);
                    let mut y = vec![0.0f32; oh * ow * c];
                    for oy in 0..oh {
                        for ox in 0..ow {
                            for k in 0..c {
                                let at = |yy: usize, xx: usize| x.get((yy * ww + xx) * c + k).copied().unwrap_or(f32::NEG_INFINITY);
                                y[(oy * ow + ox) * c + k] =
                                    at(2 * oy, 2 * ox).max(at(2 * oy, 2 * ox + 1)).max(at(2 * oy + 1, 2 * ox)).max(at(2 * oy + 1, 2 * ox + 1));
                            }
                        }
                    }
                    (y, [oh, ow, c])
                }
                Op::Upsample(f) => {
                    let (oh, ow) = (hh * f, ww * f);
                    let mut y = vec![0.0f32; oh * ow * c];
                    for oy in 0..oh {
                        for ox in 0..ow {
                            let src = ((oy / f) * ww + ox / f) * c;
                            if let (Some(d), Some(sv)) = (y.get_mut((oy * ow + ox) * c..(oy * ow + ox + 1) * c), x.get(src..src + c)) {
                                d.copy_from_slice(sv);
                            }
                        }
                    }
                    (y, [oh, ow, c])
                }
                Op::Add => {
                    let (b, bs) = get(1)?;
                    if *bs != [hh, ww, c] {
                        return Err("face detector: added tensors differ in size".into());
                    }
                    (x.iter().zip(b).map(|(p, q)| p + q).collect(), [hh, ww, c])
                }
            };
            vals[s.output] = Some(y);
        }
        let mut out = HashMap::new();
        for (name, id) in &self.outputs {
            out.insert(name.clone(), vals.get(*id).and_then(Option::as_ref).cloned().ok_or("face detector: an output was not computed")?);
        }
        Ok(out)
    }

    /// The faces in `rgb` (`w` × `h`, straight RGB 0–1) scoring `min_score` or more, merged
    /// ([`NMS_IOU`]), best first. The frame is padded to multiples of [`ALIGN`] (black).
    pub fn detect(&self, rgb: &[[f32; 3]], w: usize, h: usize, min_score: f32) -> Result<Vec<Found>> {
        let (pw, ph) = (w.div_ceil(ALIGN) * ALIGN, h.div_ceil(ALIGN) * ALIGN);
        if w == 0 || h == 0 || pw > MAX_SIDE || ph > MAX_SIDE || w.checked_mul(h).is_none_or(|n| rgb.len() < n) {
            return Err("face detector: bad frame size".into());
        }
        let mut padded = vec![[0.0f32; 3]; pw * ph];
        for y in 0..h {
            if let (Some(d), Some(s)) = (padded.get_mut(y * pw..y * pw + w), rgb.get(y * w..y * w + w)) {
                d.copy_from_slice(s);
            }
        }
        let out = self.run(&padded, pw, ph)?;
        Ok(decode(&out, pw, min_score))
    }
}

/// The id of value `name` (a new one the first time).
fn id_of(name: &str, ids: &mut HashMap<String, usize>) -> usize {
    let n = ids.len();
    *ids.entry(name.to_string()).or_insert(n)
}

fn iou(a: &[f32; 4], b: &[f32; 4]) -> f32 {
    let iw = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0);
    let ih = (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
    let u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - iw * ih;
    if u > 0.0 { iw * ih / u } else { 0.0 }
}

/// OpenCV's decoding of YuNet's outputs (input `pw` wide) and plain non-maximum suppression.
fn decode(out: &HashMap<String, (Vec<f32>, [usize; 3])>, pw: usize, min_score: f32) -> Vec<Found> {
    let mut dets: Vec<Found> = vec![];
    for s in STRIDES {
        let (Some(cls), Some(obj), Some(bbox)) = (out.get(&format!("cls_{s}")), out.get(&format!("obj_{s}")), out.get(&format!("bbox_{s}"))) else { continue };
        let cols = (pw / s).max(1);
        for (i, (c, o)) in cls.0.iter().zip(&obj.0).enumerate() {
            let score = (c.clamp(0.0, 1.0) * o.clamp(0.0, 1.0)).sqrt();
            if score.is_nan() || score < min_score {
                continue;
            }
            let Some(b) = bbox.0.get(i * 4..i * 4 + 4) else { break };
            let (r, col) = ((i / cols) as f32, (i % cols) as f32);
            let (cx, cy) = ((col + b[0]) * s as f32, (r + b[1]) * s as f32);
            let (bw, bh) = (b[2].clamp(-20.0, 20.0).exp() * s as f32, b[3].clamp(-20.0, 20.0).exp() * s as f32);
            let bx = [cx - bw / 2.0, cy - bh / 2.0, cx + bw / 2.0, cy + bh / 2.0];
            if bx.iter().all(|v| v.is_finite()) {
                dets.push((bx, score));
            }
        }
    }
    nms(dets)
}

/// Plain non-maximum suppression, best first.
pub fn nms(mut dets: Vec<Found>) -> Vec<Found> {
    dets.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut keep: Vec<Found> = vec![];
    for d in dets {
        if keep.iter().all(|k| iou(&k.0, &d.0) <= NMS_IOU) {
            keep.push(d);
        }
    }
    keep
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A varint, a key and a length-delimited field.
    fn enc(v: u64) -> Vec<u8> {
        let mut out = vec![];
        let mut v = v;
        loop {
            let b = (v & 0x7f) as u8;
            v >>= 7;
            if v == 0 {
                out.push(b);
                return out;
            }
            out.push(b | 0x80);
        }
    }
    fn bytes_field(num: u64, b: &[u8]) -> Vec<u8> {
        let mut out = enc(num << 3 | 2);
        out.extend(enc(b.len() as u64));
        out.extend_from_slice(b);
        out
    }

    #[test]
    fn hostile_files_are_errors_not_crashes() {
        for bad in [&b""[..], &[0xff; 12][..], &[0x0a, 0x80][..], &[0x3a, 0xff, 0xff, 0xff, 0xff, 0x0f][..], &[0x0f][..]] {
            assert!(YuNet::read(bad).is_err(), "{bad:?}");
        }
        // A graph with an unknown operator, then one with no outputs.
        let node = [bytes_field(1, b"input"), bytes_field(2, b"y"), bytes_field(4, b"Softmax")].concat();
        let graph = [bytes_field(1, &node), bytes_field(11, &bytes_field(1, b"input"))].concat();
        let e = YuNet::read(&bytes_field(7, &graph)).err().unwrap_or_default();
        assert!(e.contains("Softmax"), "{e}");
        let node = [bytes_field(1, b"input"), bytes_field(2, b"y"), bytes_field(4, b"Relu")].concat();
        let graph = [bytes_field(1, &node), bytes_field(11, &bytes_field(1, b"input"))].concat();
        assert!(YuNet::read(&bytes_field(7, &graph)).err().unwrap_or_default().contains("no output"));
        // The official file is checked against its SHA-256.
        assert!(YuNet::from_onnx(b"not the export").err().unwrap_or_default().contains("SHA-256"));
    }

    #[test]
    fn decoding_follows_opencv() {
        // One stride-8 cell (row 1, column 2 of a 32 px wide input) scoring √(0.9·0.9).
        let mut out = HashMap::new();
        let cells = (32 / 8) * 2;
        let mut cls = vec![0.0; cells];
        let mut obj = vec![0.0; cells];
        let mut bbox = vec![0.0; cells * 4];
        let i = 4 + 2;
        cls[i] = 0.9;
        obj[i] = 0.9;
        bbox[i * 4..i * 4 + 4].copy_from_slice(&[0.5, 0.25, 0.0, (2.0f32).ln()]);
        out.insert("cls_8".to_string(), (cls, [2, 4, 1]));
        out.insert("obj_8".to_string(), (obj, [2, 4, 1]));
        out.insert("bbox_8".to_string(), (bbox, [2, 4, 4]));
        let d = decode(&out, 32, 0.5);
        assert_eq!(d.len(), 1);
        let (b, s) = d[0];
        assert!((s - 0.9).abs() < 1e-6);
        // Centre (2.5·8, 1.25·8) = (20, 10); 8 wide, 16 tall.
        assert!((b[0] - 16.0).abs() < 1e-4 && (b[1] - 2.0).abs() < 1e-4 && (b[2] - 24.0).abs() < 1e-4 && (b[3] - 18.0).abs() < 1e-4, "{b:?}");
        assert!(decode(&out, 32, 0.95).is_empty());
        // Overlapping boxes: the better one stays.
        let kept = nms(vec![([0.0, 0.0, 10.0, 10.0], 0.8), ([1.0, 0.0, 11.0, 10.0], 0.9), ([50.0, 0.0, 60.0, 10.0], 0.7)]);
        assert_eq!(kept.iter().map(|k| k.1).collect::<Vec<_>>(), [0.9, 0.7]);
    }

    /// `EFFECTCRAFT_YUNET` = the official export: it loads, and a frame of noise runs at an
    /// unaligned size without error.
    #[test]
    fn the_official_export_runs() {
        let Some(path) = std::env::var_os("EFFECTCRAFT_YUNET") else { return };
        let m = YuNet::from_onnx(&std::fs::read(path).unwrap()).unwrap();
        let (w, h) = (100, 70);
        let rgb: Vec<[f32; 3]> = (0..w * h).map(|i| [((i * 7) % 255) as f32 / 255.0, 0.5, 0.2]).collect();
        let d = m.detect(&rgb, w, h, 0.5).unwrap();
        assert!(d.iter().all(|(b, s)| b.iter().all(|v| v.is_finite()) && (0.0..=1.0).contains(s)));
        assert!(m.detect(&rgb, 0, 0, 0.5).is_err() && m.detect(&rgb, 9000, 2, 0.5).is_err());
    }
}
