//! ECAPA-TDNN (Desplanques et al., 2020) as speechbrain's `ECAPA_TDNN` with the
//! `spkrec-ecapa-voxceleb` configuration: channels 1024 ×4 + 3072, kernels 5/3/3/3/1, dilations
//! 1/2/3/4/1, Res2Net scale 8, squeeze-excitation 128, attentive statistics pooling with
//! global context (128 attention channels), a 192-d embedding.
//!
//! One utterance at a time, so tensors are `channels × frames` (no batch axis). Convolutions pad
//! "same" by reflection (speechbrain's `Conv1d` default). Every TDNN block is conv → ReLU →
//! BatchNorm; the BatchNorms (eval mode, ε = 1e-5) are folded at load into one per-channel
//! scale and shift. The attention TDNN's input `[x; mean; std]` is never built: its weight is
//! split at load, and the mean/std columns are applied once and broadcast over time.

use std::collections::HashMap;

use candle_core::{DType, Device, Tensor};

const BN_EPS: f64 = 1e-5;
const STATS_EPS: f64 = 1e-12;
pub const EMBEDDING: usize = 192;
const C: usize = 1024;
const MFA: usize = 3072;
const ATTN: usize = 128;
const SCALE: usize = 8;
const SE: usize = 128;

/// The checkpoint's tensors by name.
pub struct Weights {
    map: HashMap<String, Tensor>,
    device: Device,
}

impl Weights {
    /// The tensors of a speechbrain checkpoint (a `torch.save`d state dict).
    pub fn read(path: &std::path::Path, device: &Device) -> candle_core::Result<Weights> {
        let map = candle_core::pickle::read_all(path)?.into_iter().collect();
        Ok(Weights { map, device: device.clone() })
    }

    pub fn from_map(map: HashMap<String, Tensor>, device: &Device) -> Weights {
        Weights { map, device: device.clone() }
    }

    fn get(&self, name: &str, shape: &[usize]) -> candle_core::Result<Tensor> {
        let t = self.map.get(name).ok_or_else(|| candle_core::Error::Msg(format!("ECAPA checkpoint: no tensor \"{name}\"")))?;
        if t.dims() != shape {
            candle_core::bail!("ECAPA checkpoint: \"{name}\" is {:?}, expected {shape:?}", t.dims());
        }
        t.to_dtype(DType::F32)?.to_device(&self.device)
    }
}

/// A 1-D convolution with bias and reflect "same" padding.
struct Conv {
    /// `out × in × k` (`out × in` for k = 1).
    w: Tensor,
    /// `out × 1`.
    b: Tensor,
    k: usize,
    dilation: usize,
}

impl Conv {
    fn load(w: &Weights, prefix: &str, out: usize, inp: usize, k: usize, dilation: usize) -> candle_core::Result<Conv> {
        let weight = w.get(&format!("{prefix}.weight"), &[out, inp, k])?;
        let weight = if k == 1 { weight.squeeze(2)? } else { weight };
        let b = w.get(&format!("{prefix}.bias"), &[out])?.unsqueeze(1)?;
        Ok(Conv { w: weight, b, k, dilation })
    }

    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        if self.k == 1 {
            return self.w.matmul(x)?.broadcast_add(&self.b);
        }
        let pad = self.dilation * (self.k - 1) / 2;
        let x = reflect_pad(x, pad)?.unsqueeze(0)?;
        x.conv1d(&self.w, 0, 1, self.dilation, 1)?.squeeze(0)?.broadcast_add(&self.b)
    }
}

/// `x` (`C × T`) extended by `pad` mirrored frames at both ends.
fn reflect_pad(x: &Tensor, pad: usize) -> candle_core::Result<Tensor> {
    if pad == 0 {
        return Ok(x.clone());
    }
    let t = x.dim(1)?;
    let idx: Vec<u32> = (-(pad as i64)..(t + pad) as i64).map(|i| crate::speech::dsp::reflect_index(i, t) as u32).collect();
    let n = idx.len();
    x.index_select(&Tensor::from_vec(idx, n, x.device())?, 1)
}

/// Eval-mode BatchNorm as `x · scale + shift` (per channel, `C × 1`).
struct Affine {
    scale: Tensor,
    shift: Tensor,
}

impl Affine {
    fn load(w: &Weights, prefix: &str, c: usize) -> candle_core::Result<Affine> {
        let gamma = w.get(&format!("{prefix}.weight"), &[c])?;
        let beta = w.get(&format!("{prefix}.bias"), &[c])?;
        let mean = w.get(&format!("{prefix}.running_mean"), &[c])?;
        let var = w.get(&format!("{prefix}.running_var"), &[c])?;
        let scale = (gamma / (var + BN_EPS)?.sqrt()?)?;
        let shift = (beta - (mean * &scale)?)?;
        Ok(Affine { scale: scale.unsqueeze(1)?, shift: shift.unsqueeze(1)? })
    }

    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        x.broadcast_mul(&self.scale)?.broadcast_add(&self.shift)
    }
}

/// conv → ReLU → BatchNorm.
struct Tdnn {
    conv: Conv,
    bn: Affine,
}

impl Tdnn {
    fn load(w: &Weights, prefix: &str, out: usize, inp: usize, k: usize, dilation: usize) -> candle_core::Result<Tdnn> {
        Ok(Tdnn { conv: Conv::load(w, &format!("{prefix}.conv.conv"), out, inp, k, dilation)?, bn: Affine::load(w, &format!("{prefix}.norm.norm"), out)? })
    }

    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        self.bn.forward(&self.conv.forward(x)?.relu()?)
    }
}

/// SE-Res2Net block: 1×1 TDNN → Res2Net (scale 8) → 1×1 TDNN → squeeze-excitation, plus the
/// input (same width, no shortcut conv).
struct SeRes2 {
    tdnn1: Tdnn,
    res: Vec<Tdnn>,
    tdnn2: Tdnn,
    se1: Conv,
    se2: Conv,
}

impl SeRes2 {
    fn load(w: &Weights, prefix: &str, k: usize, dilation: usize) -> candle_core::Result<SeRes2> {
        let width = C / SCALE;
        Ok(SeRes2 {
            tdnn1: Tdnn::load(w, &format!("{prefix}.tdnn1"), C, C, 1, 1)?,
            res: (0..SCALE - 1).map(|i| Tdnn::load(w, &format!("{prefix}.res2net_block.blocks.{i}"), width, width, k, dilation)).collect::<Result<_, _>>()?,
            tdnn2: Tdnn::load(w, &format!("{prefix}.tdnn2"), C, C, 1, 1)?,
            se1: Conv::load(w, &format!("{prefix}.se_block.conv1.conv"), SE, C, 1, 1)?,
            se2: Conv::load(w, &format!("{prefix}.se_block.conv2.conv"), C, SE, 1, 1)?,
        })
    }

    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let h = self.tdnn1.forward(x)?;
        let width = C / SCALE;
        let mut parts = Vec::with_capacity(SCALE);
        let mut prev: Option<Tensor> = None;
        for i in 0..SCALE {
            let xi = h.narrow(0, i * width, width)?;
            let yi = match (i, &prev) {
                (0, _) => xi,
                (_, None) => self.block(i)?.forward(&xi)?,
                (_, Some(p)) => self.block(i)?.forward(&(xi + p)?)?,
            };
            if i > 0 {
                prev = Some(yi.clone());
            }
            parts.push(yi);
        }
        let h = self.tdnn2.forward(&Tensor::cat(&parts, 0)?)?;
        // Squeeze-excitation: channel gates from the utterance mean.
        let s = self.se1.forward(&h.mean_keepdim(1)?)?.relu()?;
        let s = candle_nn::ops::sigmoid(&self.se2.forward(&s)?)?;
        h.broadcast_mul(&s)? + x
    }

    fn block(&self, i: usize) -> candle_core::Result<&Tdnn> {
        self.res.get(i - 1).ok_or_else(|| candle_core::Error::Msg("Res2Net block index".into()))
    }
}

/// Attentive statistics pooling with global context.
struct Asp {
    /// The attention TDNN's weight split by input: frames, mean, std (`128 × 3072` each).
    wx: Tensor,
    wm: Tensor,
    ws: Tensor,
    b: Tensor,
    bn: Affine,
    conv: Conv,
}

/// Weighted mean and standard deviation over time (`w` sums to 1 along time).
fn stats(x: &Tensor, w: &Tensor) -> candle_core::Result<(Tensor, Tensor)> {
    let mean = (x * w)?.sum_keepdim(1)?;
    let var = (x.broadcast_sub(&mean)?.sqr()? * w)?.sum_keepdim(1)?;
    Ok((mean, var.clamp(STATS_EPS, f64::INFINITY)?.sqrt()?))
}

impl Asp {
    fn load(w: &Weights) -> candle_core::Result<Asp> {
        let full = w.get("asp.tdnn.conv.conv.weight", &[ATTN, 3 * MFA, 1])?.squeeze(2)?;
        Ok(Asp {
            wx: full.narrow(1, 0, MFA)?.contiguous()?,
            wm: full.narrow(1, MFA, MFA)?.contiguous()?,
            ws: full.narrow(1, 2 * MFA, MFA)?.contiguous()?,
            b: w.get("asp.tdnn.conv.conv.bias", &[ATTN])?.unsqueeze(1)?,
            bn: Affine::load(w, "asp.tdnn.norm.norm", ATTN)?,
            conv: Conv::load(w, "asp.conv.conv", MFA, ATTN, 1, 1)?,
        })
    }

    /// `3072 × T` → `6144 × 1` (weighted mean then weighted std).
    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        // Global context: the plain mean and std over time.
        let mean = x.mean_keepdim(1)?;
        let std = x.broadcast_sub(&mean)?.sqr()?.mean_keepdim(1)?.clamp(STATS_EPS, f64::INFINITY)?.sqrt()?;
        let global = (self.wm.matmul(&mean)? + self.ws.matmul(&std)?)?.broadcast_add(&self.b)?;
        let a = self.wx.matmul(x)?.broadcast_add(&global)?.relu()?;
        let a = self.bn.forward(&a)?.tanh()?;
        let a = candle_nn::ops::softmax_last_dim(&self.conv.forward(&a)?)?;
        let (mean, std) = stats(x, &a)?;
        Tensor::cat(&[mean, std], 0)
    }
}

/// The embedding network.
pub struct EcapaTdnn {
    block0: Tdnn,
    blocks: Vec<SeRes2>,
    mfa: Tdnn,
    asp: Asp,
    asp_bn: Affine,
    fc: Conv,
}

impl EcapaTdnn {
    pub fn load(w: &Weights) -> candle_core::Result<EcapaTdnn> {
        Ok(EcapaTdnn {
            block0: Tdnn::load(w, "blocks.0", C, super::fbank::N_MELS, 5, 1)?,
            blocks: [(1, 2), (2, 3), (3, 4)].iter().map(|&(i, d)| SeRes2::load(w, &format!("blocks.{i}"), 3, d)).collect::<Result<_, _>>()?,
            mfa: Tdnn::load(w, "mfa", MFA, 3 * C, 1, 1)?,
            asp: Asp::load(w)?,
            asp_bn: Affine::load(w, "asp_bn.norm", 2 * MFA)?,
            fc: Conv::load(w, "fc.conv", EMBEDDING, 2 * MFA, 1, 1)?,
        })
    }

    /// `80 × T` normalised features → the 192-d embedding.
    pub fn forward(&self, feats: &Tensor) -> candle_core::Result<Tensor> {
        let mut x = self.block0.forward(feats)?;
        let mut outs = Vec::with_capacity(self.blocks.len());
        for b in &self.blocks {
            x = b.forward(&x)?;
            outs.push(x.clone());
        }
        let x = self.mfa.forward(&Tensor::cat(&outs, 0)?)?;
        let pooled = self.asp_bn.forward(&self.asp.forward(&x)?)?;
        self.fc.forward(&pooled)?.flatten_all()
    }

    /// Intermediate outputs (block 0, the three SE-Res2Net blocks, MFA, pooling, pooling BN) for
    /// parity tests.
    pub fn taps(&self, feats: &Tensor) -> candle_core::Result<Vec<(String, Tensor)>> {
        let mut out = Vec::new();
        let mut x = self.block0.forward(feats)?;
        out.push(("blocks.0".to_string(), x.clone()));
        let mut outs = Vec::new();
        for (i, b) in self.blocks.iter().enumerate() {
            x = b.forward(&x)?;
            out.push((format!("blocks.{}", i + 1), x.clone()));
            outs.push(x.clone());
        }
        let x = self.mfa.forward(&Tensor::cat(&outs, 0)?)?;
        out.push(("mfa".to_string(), x.clone()));
        let p = self.asp.forward(&x)?;
        out.push(("asp".to_string(), p.clone()));
        out.push(("asp_bn".to_string(), self.asp_bn.forward(&p)?));
        Ok(out)
    }
}
