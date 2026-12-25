//! FlowNetS optical flow in Candle, and the worker's `dedup` command (Remove Dead
//! Frames ▸ FlowNetS: a frame whose flow against the last kept frame is small is a duplicate).
//!
//! **The network** (Dosovitskiy et al., "FlowNet: Learning Optical Flow with Convolutional
//! Networks", 2015; the layer layout of Clément Pinard's MIT-licensed PyTorch implementation,
//! whose pretrained `flownets_EPE1.951.pth` is the registry's [`MODEL_ID`]): two RGB frames minus
//! the training mean `[0.411, 0.432, 0.45]`, stacked as six channels; ten strided/plain 2-D
//! convolutions (each with a bias and a leaky ReLU 0.1) down to 1/64; then four refinement steps
//! up to 1/4, each concatenating the encoder's features, a transposed-convolution "deconv" of the
//! coarser features (leaky ReLU) and the coarser flow upsampled by a transposed convolution, and
//! predicting a 2-channel flow with a 3 × 3 convolution. The output is the finest prediction
//! (`flow2`, 1/4 size), in pixels ÷ 20 (the training's `div_flow`).
//!
//! **The weights** are a pre-2019 PyTorch checkpoint ("legacy" format: consecutive pickles and
//! raw storages, not the zip layout `candle_core::pickle` reads), read by [`read_legacy`] with
//! Candle's pickle interpreter.
//!
//! **`dedup`** pads each frame to a multiple of 64 (edges repeated), runs the network on (the
//! current reference, the frame) and averages |flow| over both channels of the frame's part of
//! the output: below `threshold` → a duplicate, else kept (and the new reference).

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read};
use std::path::Path;
use std::time::Instant;

use candle_core::pickle::{Object, Stack};
use candle_core::{DType, Device, Tensor};
use effectcraft_ml_protocol::{DEDUP_MODELS, DEFAULT_DEDUP_MODEL, DedupParams, DedupReply};

use crate::engine::{Engine, Job, JobError};

/// The registry id of the FlowNetS weights.
pub const MODEL_ID: &str = "flownets";

/// The training mean subtracted from each RGB frame.
pub const MEAN: [f32; 3] = [0.411, 0.432, 0.45];

/// Input sides are padded to a multiple of this (six stride-2 levels).
pub const MULTIPLE: usize = 64;

// ---------------------------------------------------------------- the legacy checkpoint format

/// The magic number pickle that starts a legacy PyTorch file: protocol 2, `LONG1` of 10 bytes
/// (0x1950a86a20f9469cfc6c), `STOP`.
const LEGACY_MAGIC: [u8; 15] = [0x80, 0x02, 0x8a, 0x0a, 0x6c, 0xfc, 0x9c, 0x46, 0xf9, 0x20, 0x6a, 0xa8, 0x50, 0x19, 0x2e];

fn err(m: impl Into<String>) -> candle_core::Error {
    candle_core::Error::Msg(m.into())
}

fn pickle<R: BufRead>(r: &mut R) -> candle_core::Result<Object> {
    let mut s = Stack::empty();
    s.read_loop(r)?;
    s.finalize()
}

/// One tensor of the object pickle: storage key, element offset, shape, strides.
struct TensorRef {
    key: String,
    offset: usize,
    shape: Vec<usize>,
    stride: Vec<usize>,
}

fn usizes(o: Object) -> candle_core::Result<Vec<usize>> {
    match o {
        Object::Tuple(v) => v.into_iter().map(|x| x.int_or_long().map(|n| n.max(0) as usize).map_err(|o| err(format!("not an int: {o:?}")))).collect(),
        o => Err(err(format!("not a tuple of ints: {o:?}"))),
    }
}

/// `torch._utils._rebuild_tensor(storage, offset, size, stride)` or `_rebuild_tensor_v2(…,
/// requires_grad, backward_hooks)` with a persistent storage id `('storage', FloatStorage, key,
/// location, numel, view_metadata)`.
fn tensor_ref(o: Object) -> candle_core::Result<Option<TensorRef>> {
    let Ok((callable, args)) = o.reduce() else { return Ok(None) };
    match callable {
        Object::Class { module_name, class_name }
            if module_name == "torch._utils" && (class_name == "_rebuild_tensor" || class_name == "_rebuild_tensor_v2") => {}
        _ => return Ok(None),
    }
    let mut args = args.tuple().map_err(|o| err(format!("tensor arguments: {o:?}")))?.into_iter();
    let (Some(storage), Some(offset), Some(size), Some(stride)) = (args.next(), args.next(), args.next(), args.next()) else {
        return Err(err("tensor arguments: too few"));
    };
    let mut st = storage.persistent_load().map_err(|o| err(format!("storage: {o:?}")))?.tuple().map_err(|o| err(format!("storage: {o:?}")))?.into_iter();
    let (_tag, class, key) = (st.next(), st.next(), st.next());
    match class {
        Some(Object::Class { class_name, .. }) if class_name == "FloatStorage" => {}
        other => return Err(err(format!("only float32 storages are supported, not {other:?}"))),
    }
    let key = key.and_then(|k| k.unicode().ok()).ok_or_else(|| err("storage key"))?;
    let offset = offset.int_or_long().map_err(|o| err(format!("offset: {o:?}")))?.max(0) as usize;
    Ok(Some(TensorRef { key, offset, shape: usizes(size)?, stride: usizes(stride)? }))
}

/// The `state_dict` (or the top-level dict) of a legacy-format PyTorch checkpoint at `path`,
/// float32 tensors on the CPU.
pub fn read_legacy(path: &Path) -> candle_core::Result<HashMap<String, Tensor>> {
    let mut r = BufReader::new(std::fs::File::open(path)?);
    let mut magic = [0u8; 15];
    r.read_exact(&mut magic)?;
    if magic != LEGACY_MAGIC {
        return Err(err(format!("{}: not a legacy PyTorch checkpoint", path.display())));
    }
    let _protocol = pickle(&mut r)?;
    let _sys_info = pickle(&mut r)?;
    let obj = pickle(&mut r)?;
    let keys: Vec<String> = match pickle(&mut r)? {
        Object::List(v) => v.into_iter().filter_map(|k| k.unicode().ok()).collect(),
        o => return Err(err(format!("storage keys: {o:?}"))),
    };
    // The storages, in the keys' order: an int64 element count, then the float32 data.
    let mut storages: HashMap<String, Vec<f32>> = HashMap::new();
    for k in keys {
        let mut n = [0u8; 8];
        r.read_exact(&mut n)?;
        let n = u64::from_le_bytes(n);
        if n > (1u64 << 31) {
            return Err(err(format!("storage {k}: {n} elements")));
        }
        // Read what is there (a damaged count can't allocate gigabytes).
        let want = n * 4;
        let mut bytes = Vec::new();
        (&mut r).take(want).read_to_end(&mut bytes)?;
        if bytes.len() as u64 != want {
            return Err(err(format!("storage {k}: the file ends early")));
        }
        storages.insert(k, bytes.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect());
    }
    let dict = match obj {
        Object::Dict(d) => d,
        o => return Err(err(format!("the checkpoint is not a dict: {o:?}"))),
    };
    // The weights are under "state_dict" in training checkpoints, else the dict itself.
    let mut entries = dict.clone();
    if let Some((_, Object::Dict(sd))) = dict.into_iter().find(|(k, _)| matches!(k, Object::Unicode(s) if s == "state_dict")) {
        entries = sd;
    }
    let mut out = HashMap::new();
    for (k, v) in entries {
        let Ok(name) = k.unicode() else { continue };
        let Some(t) = tensor_ref(v)? else { continue };
        let data = storages.get(&t.key).ok_or_else(|| err(format!("{name}: storage {} missing", t.key)))?;
        let numel = t.shape.iter().try_fold(1usize, |a, d| a.checked_mul(*d)).ok_or_else(|| err(format!("{name}: shape {:?} too large", t.shape)))?;
        // Contiguous (row-major) tensors only: what `state_dict` holds.
        let mut expect = 1usize;
        for (d, s) in t.shape.iter().zip(&t.stride).rev() {
            if *d > 1 && *s != expect {
                return Err(err(format!("{name}: non-contiguous tensor (shape {:?}, stride {:?})", t.shape, t.stride)));
            }
            expect = expect.saturating_mul(*d);
        }
        let slice = data.get(t.offset..t.offset.saturating_add(numel)).ok_or_else(|| err(format!("{name}: outside its storage")))?;
        out.insert(name, Tensor::from_vec(slice.to_vec(), t.shape.clone(), &Device::Cpu)?);
    }
    Ok(out)
}

// ---------------------------------------------------------------- the network

struct Conv {
    w: Tensor,
    b: Option<Tensor>,
    stride: usize,
    pad: usize,
}

impl Conv {
    fn load(map: &HashMap<String, Tensor>, prefix: &str, bias: bool, stride: usize, dev: &Device) -> candle_core::Result<Conv> {
        let get = |n: &str| map.get(n).ok_or_else(|| err(format!("FlowNetS weights: no tensor \"{n}\""))).and_then(|t| t.to_device(dev));
        let w = get(&format!("{prefix}.weight"))?;
        let k = w.dims4()?.2;
        let b = if bias { Some(get(&format!("{prefix}.bias"))?.reshape((1, (), 1, 1))?) } else { None };
        Ok(Conv { w, b, stride, pad: (k - 1) / 2 })
    }

    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let y = x.conv2d(&self.w, self.pad, self.stride, 1, 1)?;
        match &self.b {
            Some(b) => y.broadcast_add(b),
            None => Ok(y),
        }
    }
}

fn leaky(x: &Tensor) -> candle_core::Result<Tensor> {
    candle_nn::ops::leaky_relu(x, 0.1)
}

/// `x` cropped to `like`'s height and width (the transposed convolutions overshoot odd sizes).
fn crop_like(x: &Tensor, like: &Tensor) -> candle_core::Result<Tensor> {
    let (_, _, h, w) = like.dims4()?;
    let (_, _, xh, xw) = x.dims4()?;
    if (xh, xw) == (h, w) {
        return Ok(x.clone());
    }
    x.narrow(2, 0, h.min(xh))?.narrow(3, 0, w.min(xw))
}

/// The loaded FlowNetS (inference only).
pub struct FlowNetS {
    enc: Vec<Conv>,
    /// deconv5, deconv4, deconv3, deconv2 (transposed 4 × 4, stride 2, padding 1).
    deconv: Vec<Tensor>,
    /// predict_flow6 … predict_flow2.
    predict: Vec<Conv>,
    /// upsampled_flow6_to_5 … 3_to_2.
    up: Vec<Tensor>,
    pub device: Device,
}

impl FlowNetS {
    /// The network from a state dict (`conv1.0.weight`, …, `upsampled_flow3_to_2.weight`).
    pub fn from_map(map: &HashMap<String, Tensor>, dev: &Device) -> candle_core::Result<FlowNetS> {
        let enc_layers = [
            ("conv1", 2),
            ("conv2", 2),
            ("conv3", 2),
            ("conv3_1", 1),
            ("conv4", 2),
            ("conv4_1", 1),
            ("conv5", 2),
            ("conv5_1", 1),
            ("conv6", 2),
            ("conv6_1", 1),
        ];
        let enc = enc_layers.iter().map(|(n, s)| Conv::load(map, &format!("{n}.0"), true, *s, dev)).collect::<candle_core::Result<Vec<_>>>()?;
        let get = |n: String| map.get(&n).ok_or_else(|| err(format!("FlowNetS weights: no tensor \"{n}\""))).and_then(|t| t.to_device(dev));
        let deconv = (2..=5).rev().map(|k| get(format!("deconv{k}.0.weight"))).collect::<candle_core::Result<Vec<_>>>()?;
        let predict = (2..=6).rev().map(|k| Conv::load(map, &format!("predict_flow{k}"), false, 1, dev)).collect::<candle_core::Result<Vec<_>>>()?;
        let up = (3..=6).rev().map(|k| get(format!("upsampled_flow{k}_to_{}.weight", k - 1))).collect::<candle_core::Result<Vec<_>>>()?;
        Ok(FlowNetS { enc, deconv, predict, up, device: dev.clone() })
    }

    /// Read the legacy checkpoint at `path` onto `dev`.
    pub fn load(path: &Path, dev: &Device) -> Result<FlowNetS, JobError> {
        let map = read_legacy(path).map_err(|e| JobError::from_message(format!("loading {}: {e}", path.display())))?;
        Ok(FlowNetS::from_map(&map, dev)?)
    }

    /// `flow2` (`1 × 2 × H/4 × W/4`) of a `1 × 6 × H × W` input.
    pub fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let e = |i: usize, x: &Tensor| -> candle_core::Result<Tensor> {
            let c = self.enc.get(i).ok_or_else(|| err("FlowNetS: layer index"))?;
            leaky(&c.forward(x)?)
        };
        let c2 = e(1, &e(0, x)?)?;
        let c3 = e(3, &e(2, &c2)?)?;
        let c4 = e(5, &e(4, &c3)?)?;
        let c5 = e(7, &e(6, &c4)?)?;
        let c6 = e(9, &e(8, &c5)?)?;
        let pick = |v: &Vec<Tensor>, i: usize| v.get(i).cloned().ok_or_else(|| err("FlowNetS: layer index"));
        let pred = |i: usize, x: &Tensor| self.predict.get(i).ok_or_else(|| err("FlowNetS: layer index")).and_then(|c| c.forward(x));
        // Coarse to fine: (features at this level, the finer encoder features).
        let mut feat = c6;
        let mut flow = pred(0, &feat)?;
        for (k, skip) in [&c5, &c4, &c3, &c2].into_iter().enumerate() {
            let flow_up = crop_like(&flow.conv_transpose2d(&pick(&self.up, k)?, 1, 0, 2, 1)?, skip)?;
            let deconv = crop_like(&leaky(&feat.conv_transpose2d(&pick(&self.deconv, k)?, 1, 0, 2, 1)?)?, skip)?;
            feat = Tensor::cat(&[skip, &deconv, &flow_up], 1)?;
            flow = pred(k + 1, &feat)?;
        }
        Ok(flow)
    }
}

// ---------------------------------------------------------------- `dedup`

/// One packed frame (`w × h × 3` float16 values from `bytes`) as a `3 × ph × pw` float32 tensor
/// minus [`MEAN`], edges repeated into the padding.
pub fn frame_tensor(bytes: &[u8], (w, h): (usize, usize), (pw, ph): (usize, usize), dev: &Device) -> candle_core::Result<Tensor> {
    let mut v = vec![0f32; 3 * pw * ph];
    for y in 0..ph {
        let sy = y.min(h.saturating_sub(1));
        for x in 0..pw {
            let sx = x.min(w.saturating_sub(1));
            let i = (sy * w + sx) * 3;
            for c in 0..3 {
                let b = bytes.get((i + c) * 2..(i + c) * 2 + 2).map_or(0.0, |b| half::f16::from_le_bytes([b[0], b[1]]).to_f32());
                v[(c * ph + y) * pw + x] = b - MEAN[c];
            }
        }
    }
    Tensor::from_vec(v, (3, ph, pw), dev)
}

/// Mean |flow| over both channels of the `fw × fh` top-left part of `flow` (`1 × 2 × H × W`).
pub fn mean_abs(flow: &Tensor, (fw, fh): (usize, usize)) -> candle_core::Result<f32> {
    let (_, _, h, w) = flow.dims4()?;
    let f = flow.narrow(2, 0, fh.clamp(1, h))?.narrow(3, 0, fw.clamp(1, w))?;
    f.abs()?.mean_all()?.to_dtype(DType::F32)?.to_scalar::<f32>()
}

/// `dedup`: see the module docs and [`DedupParams`].
pub fn dedup(engine: &Engine, job: &Job, p: &DedupParams) -> Result<DedupReply, JobError> {
    let t0 = Instant::now();
    let name = p.model.as_deref().map(str::trim).filter(|m| !m.is_empty()).unwrap_or(DEFAULT_DEDUP_MODEL);
    if !DEDUP_MODELS.contains(&name) {
        return Err(JobError::bad_request(format!("unknown dedup model \"{name}\" (known: {})", DEDUP_MODELS.join(", "))));
    }
    let (w, h, n) = (p.width as usize, p.height as usize, p.count as usize);
    if w < 8 || h < 8 || p.width > 4096 || p.height > 4096 {
        return Err(JobError::bad_request(format!("frame size {w}×{h} out of range (8…4096 a side)")));
    }
    if n < 2 {
        return Err(JobError::bad_request("dedup needs the reference and at least one frame"));
    }
    if !p.threshold.is_finite() || p.threshold < 0.0 {
        return Err(JobError::bad_request("threshold must be a number ≥ 0"));
    }
    let frame_bytes = w * h * 3 * 2;
    let bytes = super::analyse::read_packed(Path::new(&p.input), frame_bytes, n)?;
    let (spec, path) = engine.require(MODEL_ID)?;
    let size = spec.size;
    let dev = engine.device.candle.clone();
    let net = engine.model(MODEL_ID, || Ok((FlowNetS::load(&path, &dev)?, size)))?;
    job.check()?;
    let (pw, ph) = (super::onnx::pad_to(w, MULTIPLE), super::onnx::pad_to(h, MULTIPLE));
    let frame = |i: usize| -> Result<Tensor, JobError> {
        let b = bytes.get(i * frame_bytes..(i + 1) * frame_bytes).ok_or_else(|| JobError::internal("frame index"))?;
        Ok(frame_tensor(b, (w, h), (pw, ph), &net.device)?)
    };
    let mut reference = frame(0)?;
    let mut kept = vec![];
    let mut scores = Vec::with_capacity(n - 1);
    for i in 1..n {
        // A safe point per pair (FlowNetS has no lock).
        job.checkpoint()?;
        job.progress(i as f64 / n as f64, "Measuring motion");
        let cur = frame(i)?;
        let x = Tensor::cat(&[&reference, &cur], 0)?.unsqueeze(0)?;
        let flow = net.forward(&x).map_err(|e| JobError::from_message(format!("FlowNetS: {e}")))?;
        let m = mean_abs(&flow, (w.div_ceil(4), h.div_ceil(4)))?;
        scores.push(m);
        if f64::from(m) >= p.threshold {
            kept.push(i as u32);
            reference = cur;
        }
    }
    Ok(DedupReply {
        kept,
        scores,
        model: MODEL_ID.into(),
        provider: if net.device.is_cuda() { "cuda".into() } else { "cpu".into() },
        ms: t0.elapsed().as_secs_f64() * 1000.0,
    })
}
