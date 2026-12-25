//! The MMS forced-alignment network: wav2vec2 "large" with a CTC head, as torchaudio's
//! `wav2vec2_model` builds it for the `MMS_FA` bundle (`extractor_mode = "layer_norm"`).
//!
//! - Feature extractor: seven 1-D convolutions (512 channels, kernels 10/3/3/3/3/2/2, strides
//!   5/2/2/2/2/2/2, bias), each followed by a LayerNorm over channels and an exact GELU: one
//!   frame per 320 samples (20 ms) with a 400-sample receptive field.
//! - Feature projection: LayerNorm(512) → Linear(512 → 1024).
//! - Convolutional positional embedding: a grouped convolution (kernel 128, 16 groups, padding
//!   64, the last frame dropped, GELU) added to the input. Its weight is stored weight-normalised
//!   (`weight_g`, `weight_v`, norm over everything but the kernel axis) and folded at load.
//! - 24 pre-norm transformer layers (16 heads, feed-forward 4096, exact GELU), then a final
//!   LayerNorm (the transformer's `layer_norm_first` is false for these models).
//! - CTC head (`aux`): the checkpoint's rows minus the unused ones ([`super::REMOVE_AUX`]),
//!   log-softmax over the labels ([`super::LABELS`]).
//!
//! Layer and label counts, the width and the head count's group size are read from the
//! checkpoint; the kernel sizes are checked against it. One utterance at a time: tensors are
//! `frames × channels`. Everything runs in f32 (the reference does; about 1.3 GB of weights).
//! [`Wav2Vec2::forward_batch`] runs several windows at once (padded, masked),
//! and [`Weights::with_dtype`] can run it in f16 / bf16 on CUDA (behind a parity trial).

use std::collections::HashMap;

use candle_core::{DType, Device, Tensor};

/// LayerNorm ε (PyTorch's default).
const LN_EPS: f32 = 1e-5;
/// Kernel and stride of each feature-extractor convolution (wav2vec2's fixed layout).
pub const CONVS: [(usize, usize); 7] = [(10, 5), (3, 2), (3, 2), (3, 2), (3, 2), (2, 2), (2, 2)];
/// Attention heads of wav2vec2-large (not stored in the checkpoint).
const HEADS: usize = 16;

/// Frames the feature extractor makes from `samples` samples (0 when too short).
pub fn frames(samples: usize) -> usize {
    let mut n = samples;
    for (k, s) in CONVS {
        if n < k {
            return 0;
        }
        n = (n - k) / s + 1;
    }
    n
}

/// Samples per frame (the product of the strides).
pub const HOP: usize = 320;
/// Samples one frame sees (the receptive field).
pub const FIELD: usize = 400;

/// The checkpoint's tensors by name.
pub struct Weights {
    map: HashMap<String, Tensor>,
    device: Device,
    /// The type the network runs in (f32 unless [`Self::with_dtype`]).
    dtype: DType,
}

impl Weights {
    /// The tensors of a `torch.save`d state dict.
    pub fn read(path: &std::path::Path, device: &Device) -> candle_core::Result<Weights> {
        let map = candle_core::pickle::read_all(path)?.into_iter().collect();
        Ok(Weights { map, device: device.clone(), dtype: DType::F32 })
    }

    pub fn from_map(map: HashMap<String, Tensor>, device: &Device) -> Weights {
        Weights { map, device: device.clone(), dtype: DType::F32 }
    }

    /// Run the network in `dtype` (f16 / bf16 on CUDA; f32 is the reference).
    pub fn with_dtype(mut self, dtype: DType) -> Weights {
        self.dtype = dtype;
        self
    }

    fn raw(&self, name: &str) -> candle_core::Result<&Tensor> {
        self.map.get(name).ok_or_else(|| candle_core::Error::Msg(format!("MMS checkpoint: no tensor \"{name}\"")))
    }

    fn dims(&self, name: &str) -> candle_core::Result<Vec<usize>> {
        Ok(self.raw(name)?.dims().to_vec())
    }

    fn has(&self, name: &str) -> bool {
        self.map.contains_key(name)
    }

    fn get(&self, name: &str, shape: &[usize]) -> candle_core::Result<Tensor> {
        self.get_f32(name, shape)?.to_dtype(self.dtype)
    }

    /// [`Self::get`] in f32 whatever the network runs in (the weight-norm fold).
    fn get_f32(&self, name: &str, shape: &[usize]) -> candle_core::Result<Tensor> {
        let t = self.raw(name)?;
        if t.dims() != shape {
            candle_core::bail!("MMS checkpoint: \"{name}\" is {:?}, expected {shape:?}", t.dims());
        }
        t.to_dtype(DType::F32)?.to_device(&self.device)
    }
}

/// `x · Wᵀ + b` with `Wᵀ` stored (`in × out`).
struct Linear {
    wt: Tensor,
    b: Tensor,
}

impl Linear {
    fn load(w: &Weights, prefix: &str, out: usize, inp: usize) -> candle_core::Result<Linear> {
        Ok(Linear { wt: w.get(&format!("{prefix}.weight"), &[out, inp])?.t()?.contiguous()?, b: w.get(&format!("{prefix}.bias"), &[out])? })
    }

    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        x.matmul(&self.wt)?.broadcast_add(&self.b)
    }

    /// [`Self::forward`] of `B × T × in` (as `B·T` rows).
    fn forward3(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let (b, t, i) = x.dims3()?;
        let out = self.wt.dim(1)?;
        self.forward(&x.reshape((b * t, i))?)?.reshape((b, t, out))
    }
}

/// LayerNorm over the last axis.
struct Norm {
    w: Tensor,
    b: Tensor,
}

impl Norm {
    fn load(w: &Weights, prefix: &str, c: usize) -> candle_core::Result<Norm> {
        Ok(Norm { w: w.get(&format!("{prefix}.weight"), &[c])?, b: w.get(&format!("{prefix}.bias"), &[c])? })
    }

    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        candle_nn::ops::layer_norm(&x.contiguous()?, &self.w, &self.b, LN_EPS)
    }
}

/// conv → LayerNorm over channels → GELU.
struct ConvBlock {
    /// `out × in × k`.
    w: Tensor,
    /// `1 × out × 1`.
    b: Tensor,
    norm: Norm,
    stride: usize,
}

/// Self-attention + feed-forward, pre-norm.
struct Layer {
    norm: Norm,
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
    final_norm: Norm,
    ff1: Linear,
    ff2: Linear,
}

impl Layer {
    fn load(w: &Weights, prefix: &str, dim: usize, ff: usize) -> candle_core::Result<Layer> {
        let a = format!("{prefix}.attention");
        Ok(Layer {
            norm: Norm::load(w, &format!("{prefix}.layer_norm"), dim)?,
            q: Linear::load(w, &format!("{a}.q_proj"), dim, dim)?,
            k: Linear::load(w, &format!("{a}.k_proj"), dim, dim)?,
            v: Linear::load(w, &format!("{a}.v_proj"), dim, dim)?,
            out: Linear::load(w, &format!("{a}.out_proj"), dim, dim)?,
            final_norm: Norm::load(w, &format!("{prefix}.final_layer_norm"), dim)?,
            ff1: Linear::load(w, &format!("{prefix}.feed_forward.intermediate_dense"), ff, dim)?,
            ff2: Linear::load(w, &format!("{prefix}.feed_forward.output_dense"), dim, ff)?,
        })
    }

    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let (t, dim) = x.dims2()?;
        let hd = dim / HEADS;
        let h = self.norm.forward(x)?;
        let split = |y: Tensor| -> candle_core::Result<Tensor> { y.reshape((t, HEADS, hd))?.transpose(0, 1)?.contiguous() };
        let q = split(self.q.forward(&h)?)?;
        let k = split(self.k.forward(&h)?)?;
        let v = split(self.v.forward(&h)?)?;
        let scores = (q.matmul(&k.t()?)? * (hd as f64).powf(-0.5))?;
        let a = candle_nn::ops::softmax_last_dim(&scores)?.matmul(&v)?;
        let a = a.transpose(0, 1)?.reshape((t, dim))?;
        let x = (x + self.out.forward(&a)?)?;
        let f = self.ff2.forward(&self.ff1.forward(&self.final_norm.forward(&x)?)?.gelu_erf()?)?;
        x + f
    }

    /// [`Self::forward`] of `B × T × dim`; `bias` (`B × 1 × 1 × T`: 0, or −∞
    /// for a padded frame) keeps the padding out of every frame's attention.
    fn forward_batch(&self, x: &Tensor, bias: &Tensor) -> candle_core::Result<Tensor> {
        let (b, t, dim) = x.dims3()?;
        let hd = dim / HEADS;
        let h = self.norm.forward(x)?;
        let split = |y: Tensor| -> candle_core::Result<Tensor> { y.reshape((b, t, HEADS, hd))?.transpose(1, 2)?.contiguous() };
        let q = split(self.q.forward3(&h)?)?;
        let k = split(self.k.forward3(&h)?)?;
        let v = split(self.v.forward3(&h)?)?;
        let scores = (q.matmul(&k.t()?.contiguous()?)? * (hd as f64).powf(-0.5))?.broadcast_add(bias)?;
        let a = candle_nn::ops::softmax_last_dim(&scores)?.matmul(&v)?;
        let a = a.transpose(1, 2)?.reshape((b, t, dim))?;
        let x = (x + self.out.forward3(&a)?)?;
        let f = self.ff2.forward3(&self.ff1.forward3(&self.final_norm.forward(&x)?)?.gelu_erf()?)?;
        x + f
    }
}

/// The network.
pub struct Wav2Vec2 {
    convs: Vec<ConvBlock>,
    proj_norm: Norm,
    proj: Linear,
    /// The folded positional-convolution weight (`dim × dim/groups × k`) and bias (`1 × dim × 1`).
    pos_w: Tensor,
    pos_b: Tensor,
    pos_groups: usize,
    layers: Vec<Layer>,
    final_norm: Norm,
    /// The CTC head with the unused rows removed.
    head: Linear,
    /// Output labels.
    pub labels: usize,
    device: Device,
    /// What it runs in (the log-probabilities are always f32).
    dtype: DType,
}

impl Wav2Vec2 {
    /// Build the network from `w`; `remove` are the head rows to drop.
    pub fn load(w: &Weights, remove: &[usize]) -> candle_core::Result<Wav2Vec2> {
        let mut convs = Vec::new();
        let mut inp = 1;
        for (i, (k, stride)) in CONVS.iter().copied().enumerate() {
            let p = format!("feature_extractor.conv_layers.{i}");
            let d = w.dims(&format!("{p}.conv.weight"))?;
            let out = d.first().copied().unwrap_or(0);
            if d != [out, inp, k] {
                candle_core::bail!("MMS checkpoint: {p}.conv.weight is {d:?}, expected [_, {inp}, {k}]");
            }
            convs.push(ConvBlock {
                w: w.get(&format!("{p}.conv.weight"), &[out, inp, k])?,
                b: w.get(&format!("{p}.conv.bias"), &[out])?.reshape((1, out, 1))?,
                norm: Norm::load(w, &format!("{p}.layer_norm"), out)?,
                stride,
            });
            inp = out;
        }
        if w.has(&format!("feature_extractor.conv_layers.{}.conv.weight", CONVS.len())) {
            candle_core::bail!("MMS checkpoint: more than {} feature-extractor layers", CONVS.len());
        }
        let pd = w.dims("encoder.feature_projection.projection.weight")?;
        let dim = pd.first().copied().unwrap_or(0);
        if dim == 0 || dim % HEADS != 0 {
            candle_core::bail!("MMS checkpoint: projection weight {pd:?}");
        }
        let proj_norm = Norm::load(w, "encoder.feature_projection.layer_norm", inp)?;
        let proj = Linear::load(w, "encoder.feature_projection.projection", dim, inp)?;
        // Weight norm (dim = 2): weight[:, :, k] = g[k] · v[:, :, k] / ‖v[:, :, k]‖.
        let pv = "encoder.transformer.pos_conv_embed.conv.weight_v";
        let vd = w.dims(pv)?;
        let (per_group, k) = match vd.as_slice() {
            [o, g, k] if *o == dim && *g > 0 && dim % g == 0 => (*g, *k),
            _ => candle_core::bail!("MMS checkpoint: {pv} is {vd:?}"),
        };
        // Folded in f32 whatever the network runs in.
        let v = w.get_f32(pv, &[dim, per_group, k])?;
        let g = w.get_f32("encoder.transformer.pos_conv_embed.conv.weight_g", &[1, 1, k])?;
        let norm = v.sqr()?.sum_keepdim(0)?.sum_keepdim(1)?.sqrt()?;
        let pos_w = v.broadcast_mul(&g.broadcast_div(&norm)?)?.to_dtype(w.dtype)?;
        let pos_b = w.get("encoder.transformer.pos_conv_embed.conv.bias", &[dim])?.reshape((1, dim, 1))?;
        let ff = w.dims("encoder.transformer.layers.0.feed_forward.intermediate_dense.weight")?.first().copied().unwrap_or(0);
        let mut layers = Vec::new();
        while w.has(&format!("encoder.transformer.layers.{}.layer_norm.weight", layers.len())) {
            layers.push(Layer::load(w, &format!("encoder.transformer.layers.{}", layers.len()), dim, ff)?);
        }
        if layers.is_empty() {
            candle_core::bail!("MMS checkpoint: no transformer layers");
        }
        let final_norm = Norm::load(w, "encoder.transformer.layer_norm", dim)?;
        let rows = w.dims("aux.weight")?.first().copied().unwrap_or(0);
        let keep: Vec<u32> = (0..rows).filter(|r| !remove.contains(r)).map(|r| r as u32).collect();
        let idx = Tensor::from_vec(keep.clone(), keep.len(), &w.device)?;
        let hw = w.get("aux.weight", &[rows, dim])?.index_select(&idx, 0)?;
        let hb = w.get("aux.bias", &[rows])?.index_select(&idx, 0)?;
        let head = Linear { wt: hw.t()?.contiguous()?, b: hb };
        Ok(Wav2Vec2 {
            convs,
            proj_norm,
            proj,
            pos_w,
            pos_b,
            pos_groups: dim / per_group,
            layers,
            final_norm,
            head,
            labels: keep.len(),
            device: w.device.clone(),
            dtype: w.dtype,
        })
    }

    pub fn layers(&self) -> usize {
        self.layers.len()
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Log-probabilities (`frames × labels`) of already normalised 16 kHz samples (at least
    /// [`FIELD`] of them).
    pub fn forward(&self, x: &[f32]) -> candle_core::Result<Tensor> {
        if x.len() < FIELD {
            candle_core::bail!("{} samples is less than one frame", x.len());
        }
        let mut h = Tensor::from_slice(x, (1, 1, x.len()), &self.device)?.to_dtype(self.dtype)?;
        let mut feats = None;
        for c in &self.convs {
            let y = h.conv1d(&c.w, 0, c.stride, 1, 1)?.broadcast_add(&c.b)?;
            // LayerNorm over channels: frames × channels.
            let y = c.norm.forward(&y.squeeze(0)?.t()?)?.gelu_erf()?;
            h = y.t()?.unsqueeze(0)?;
            feats = Some(y);
        }
        let feats = feats.ok_or_else(|| candle_core::Error::Msg("no feature layers".into()))?;
        let x = self.proj.forward(&self.proj_norm.forward(&feats)?)?;
        let t = x.dim(0)?;
        let k = self.pos_w.dim(2)?;
        let pos = x.t()?.unsqueeze(0)?.contiguous()?.conv1d(&self.pos_w, k / 2, 1, 1, self.pos_groups)?.broadcast_add(&self.pos_b)?;
        let pos = pos.narrow(2, 0, t)?.gelu_erf()?.squeeze(0)?.t()?;
        let mut x = (x + pos)?;
        for l in &self.layers {
            x = l.forward(&x)?;
        }
        let logits = self.head.forward(&self.final_norm.forward(&x)?)?.to_dtype(DType::F32)?;
        candle_nn::ops::log_softmax(&logits, 1)
    }

    /// What the network runs in.
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// [`Self::forward`] of several windows in one pass: `B × frames ×
    /// labels`, `frames` of the longest window; window `i`'s first [`frames`]`(xs[i].len())` rows
    /// are its own, the rest padding. A shorter window is zero-padded at its end: its padded
    /// frames are zeroed before the positional convolution (which pads with zeros anyway) and
    /// masked out of attention, so its frames are those of its own [`Self::forward`] (to
    /// rounding).
    pub fn forward_batch(&self, xs: &[&[f32]]) -> candle_core::Result<Tensor> {
        let n = xs.iter().map(|x| x.len()).max().unwrap_or(0);
        if xs.is_empty() || xs.iter().any(|x| x.len() < FIELD) {
            candle_core::bail!("a window is less than one frame");
        }
        let b = xs.len();
        let mut flat = Vec::with_capacity(b * n);
        for x in xs {
            flat.extend_from_slice(x);
            flat.resize(flat.len() + (n - x.len()), 0.0);
        }
        let mut h = Tensor::from_vec(flat, (b, 1, n), &self.device)?.to_dtype(self.dtype)?;
        let mut feats = None;
        for c in &self.convs {
            let y = h.conv1d(&c.w, 0, c.stride, 1, 1)?.broadcast_add(&c.b)?;
            // LayerNorm over channels: B × frames × channels.
            let y = c.norm.forward(&y.transpose(1, 2)?)?.gelu_erf()?;
            h = y.transpose(1, 2)?.contiguous()?;
            feats = Some(y);
        }
        let feats = feats.ok_or_else(|| candle_core::Error::Msg("no feature layers".into()))?;
        let t = feats.dim(1)?;
        let valid: Vec<usize> = xs.iter().map(|x| frames(x.len()).min(t)).collect();
        let keep: Vec<f32> = valid.iter().flat_map(|&v| (0..t).map(move |f| if f < v { 1.0 } else { 0.0 })).collect();
        let keep = Tensor::from_vec(keep, (b, t, 1), &self.device)?.to_dtype(self.dtype)?;
        let bias: Vec<f32> = valid.iter().flat_map(|&v| (0..t).map(move |f| if f < v { 0.0 } else { f32::NEG_INFINITY })).collect();
        let bias = Tensor::from_vec(bias, (b, 1, 1, t), &self.device)?.to_dtype(self.dtype)?;
        let x = self.proj.forward3(&self.proj_norm.forward(&feats)?)?.broadcast_mul(&keep)?;
        let k = self.pos_w.dim(2)?;
        let pos = x.transpose(1, 2)?.contiguous()?.conv1d(&self.pos_w, k / 2, 1, 1, self.pos_groups)?.broadcast_add(&self.pos_b)?;
        let pos = pos.narrow(2, 0, t)?.gelu_erf()?.transpose(1, 2)?;
        let mut x = (x + pos)?;
        for l in &self.layers {
            x = l.forward_batch(&x, &bias)?;
        }
        let logits = self.head.forward3(&self.final_norm.forward(&x)?)?.to_dtype(DType::F32)?;
        candle_nn::ops::log_softmax(&logits, 2)
    }
}
