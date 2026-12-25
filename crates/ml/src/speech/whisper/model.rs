//! The Whisper network (Radford et al., 2022), adapted from candle-transformers' `whisper::model`
//! (MIT/Apache-2.0) for this worker:
//!
//! - the model is immutable (it is shared through `Engine::model`); the decoder's key/value
//!   caches live in a [`Cache`] per decode, and the cross-attention keys and values of a 30 s
//!   window ([`CrossKv`]) are computed once and reused by every temperature and by the
//!   alignment pass;
//! - the decoder caches its self-attention too (candle's re-runs the whole prefix every token);
//! - the cross-attention scores of chosen heads can be returned ([`TextDecoder::forward`]'s
//!   `capture`), which the word timing (DTW over the alignment heads) needs;
//! - GELU is the exact (erf) one, as in the reference;
//! - the dimensions come from the checkpoint's tensor shapes (Hugging Face `openai/whisper-*`
//!   `model.safetensors`), so one loader serves tiny … large-v3 and turbo.
//!
//! Tensors carry no batch axis: one window at a time. except the `*_batch`
//! paths ([`AudioEncoder::forward_batch`], [`TextDecoder::forward_batch`]), which run several
//! windows side by side for the batched rounds (`rounds.rs`).

use candle_core::{D, DType, Device, Tensor};

use crate::weights::SafeTensors;

/// Per-head width of every Whisper model.
pub const HEAD_DIM: usize = 64;

/// The network's dimensions, read from the checkpoint.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Dims {
    pub n_mels: usize,
    pub d_model: usize,
    pub n_heads: usize,
    pub encoder_layers: usize,
    pub decoder_layers: usize,
    pub vocab: usize,
    /// Encoder positions (1500 = 30 s).
    pub audio_ctx: usize,
    /// Decoder positions (448).
    pub text_ctx: usize,
}

impl Dims {
    pub fn read(st: &SafeTensors) -> Result<Dims, String> {
        let shape = |n: &str| st.shape(n).map(<[usize]>::to_vec).ok_or_else(|| format!("{}: not a Whisper checkpoint (no {n})", st.path().display()));
        let conv1 = shape("model.encoder.conv1.weight")?;
        let enc_pos = shape("model.encoder.embed_positions.weight")?;
        let tok = shape("model.decoder.embed_tokens.weight")?;
        let dec_pos = shape("model.decoder.embed_positions.weight")?;
        let (Some(&d_model), Some(&n_mels)) = (conv1.first(), conv1.get(1)) else { return Err("bad conv1 shape".into()) };
        let layers = |prefix: &str| (0..).take_while(|i| st.contains(&format!("{prefix}.layers.{i}.fc1.weight"))).count();
        let dims = Dims {
            n_mels,
            d_model,
            n_heads: d_model / HEAD_DIM,
            encoder_layers: layers("model.encoder"),
            decoder_layers: layers("model.decoder"),
            vocab: tok.first().copied().unwrap_or(0),
            audio_ctx: enc_pos.first().copied().unwrap_or(0),
            text_ctx: dec_pos.first().copied().unwrap_or(0),
        };
        if d_model % HEAD_DIM != 0 || dims.encoder_layers == 0 || dims.decoder_layers == 0 || dims.vocab == 0 || dims.audio_ctx == 0 || dims.text_ctx == 0 {
            return Err(format!("{}: unexpected Whisper dimensions {dims:?}", st.path().display()));
        }
        Ok(dims)
    }
}

struct Loader<'a> {
    st: &'a mut SafeTensors,
    dtype: DType,
    device: &'a Device,
}

impl Loader<'_> {
    fn get(&mut self, name: &str, shape: &[usize]) -> candle_core::Result<Tensor> {
        self.st.load_shaped(name, shape, self.dtype, self.device)
    }

    fn linear(&mut self, prefix: &str, out: usize, inp: usize, bias: bool) -> candle_core::Result<Linear> {
        let w = self.get(&format!("{prefix}.weight"), &[out, inp])?;
        let b = if bias { Some(self.get(&format!("{prefix}.bias"), &[out])?) } else { None };
        Ok(Linear { w, b })
    }

    fn norm(&mut self, prefix: &str, n: usize) -> candle_core::Result<Norm> {
        Ok(Norm { w: self.get(&format!("{prefix}.weight"), &[n])?, b: self.get(&format!("{prefix}.bias"), &[n])? })
    }
}

struct Linear {
    /// `out × in`.
    w: Tensor,
    b: Option<Tensor>,
}

impl Linear {
    /// `x`: `T × in` → `T × out`.
    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let y = x.matmul(&self.w.t()?)?;
        match &self.b {
            Some(b) => y.broadcast_add(b),
            None => Ok(y),
        }
    }
}

struct Norm {
    w: Tensor,
    b: Tensor,
}

impl Norm {
    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        candle_nn::ops::layer_norm(&x.contiguous()?, &self.w, &self.b, 1e-5)
    }
}

struct Attention {
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
    heads: usize,
}

impl Attention {
    fn load(l: &mut Loader, prefix: &str, d: usize, heads: usize) -> candle_core::Result<Attention> {
        Ok(Attention {
            q: l.linear(&format!("{prefix}.q_proj"), d, d, true)?,
            k: l.linear(&format!("{prefix}.k_proj"), d, d, false)?,
            v: l.linear(&format!("{prefix}.v_proj"), d, d, true)?,
            out: l.linear(&format!("{prefix}.out_proj"), d, d, true)?,
            heads,
        })
    }

    /// `T × d` → `H × T × 64`.
    fn split(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let (t, d) = x.dims2()?;
        x.reshape((t, self.heads, d / self.heads))?.transpose(0, 1)?.contiguous()
    }

    /// Keys and values of `x` (`H × T × 64` each).
    fn kv(&self, x: &Tensor) -> candle_core::Result<(Tensor, Tensor)> {
        Ok((self.split(&self.k.forward(x)?)?, self.split(&self.v.forward(x)?)?))
    }

    /// Attend from `x` (`T × d`) to `k`, `v`; `mask` is added to the scores. Returns the output
    /// (`T × d`) and, when `capture`, the scaled scores before the softmax (`H × T × S`, f32).
    fn attend(&self, x: &Tensor, k: &Tensor, v: &Tensor, mask: Option<&Tensor>, capture: bool) -> candle_core::Result<(Tensor, Option<Tensor>)> {
        let (t, d) = x.dims2()?;
        let q = (self.split(&self.q.forward(x)?)? * (1.0 / (HEAD_DIM as f64).sqrt()))?;
        let mut qk = q.matmul(&k.t()?)?;
        if let Some(m) = mask {
            qk = qk.broadcast_add(m)?;
        }
        let scores = if capture { Some(qk.to_dtype(DType::F32)?) } else { None };
        let w = candle_nn::ops::softmax_last_dim(&qk)?;
        let o = w.matmul(v)?.transpose(0, 1)?.reshape((t, d))?;
        Ok((self.out.forward(&o)?, scores))
    }

    /// `b` sequences' rows (`b·T × d`, sequence after sequence) → `b × H × T × 64`.
    fn split_b(&self, x: &Tensor, b: usize) -> candle_core::Result<Tensor> {
        let (bt, d) = x.dims2()?;
        x.reshape((b, bt / b.max(1), self.heads, d / self.heads))?.transpose(1, 2)?.contiguous()
    }

    /// Keys and values of `b` sequences' rows (`b × H × T × 64` each).
    fn kv_b(&self, x: &Tensor, b: usize) -> candle_core::Result<(Tensor, Tensor)> {
        Ok((self.split_b(&self.k.forward(x)?, b)?, self.split_b(&self.v.forward(x)?, b)?))
    }

    /// [`Self::attend`] for `b` sequences: `x` is `b·T × d`, `k` and `v`
    /// `b × H × S × 64`, `mask` (`T × S`) is added to every sequence's scores. Returns `b·T × d`.
    fn attend_b(&self, x: &Tensor, b: usize, k: &Tensor, v: &Tensor, mask: Option<&Tensor>) -> candle_core::Result<Tensor> {
        let (bt, d) = x.dims2()?;
        let q = (self.split_b(&self.q.forward(x)?, b)? * (1.0 / (HEAD_DIM as f64).sqrt()))?;
        let mut qk = q.matmul(&k.t()?)?;
        if let Some(m) = mask {
            qk = qk.broadcast_add(m)?;
        }
        let w = candle_nn::ops::softmax_last_dim(&qk)?;
        let o = w.matmul(v)?.transpose(1, 2)?.reshape((bt, d))?;
        self.out.forward(&o)
    }
}

struct Block {
    attn: Attention,
    attn_ln: Norm,
    cross: Option<(Attention, Norm)>,
    fc1: Linear,
    fc2: Linear,
    mlp_ln: Norm,
}

impl Block {
    fn load(l: &mut Loader, prefix: &str, d: usize, heads: usize, cross: bool) -> candle_core::Result<Block> {
        let cross = if cross {
            Some((Attention::load(l, &format!("{prefix}.encoder_attn"), d, heads)?, l.norm(&format!("{prefix}.encoder_attn_layer_norm"), d)?))
        } else {
            None
        };
        Ok(Block {
            attn: Attention::load(l, &format!("{prefix}.self_attn"), d, heads)?,
            attn_ln: l.norm(&format!("{prefix}.self_attn_layer_norm"), d)?,
            cross,
            fc1: l.linear(&format!("{prefix}.fc1"), 4 * d, d, true)?,
            fc2: l.linear(&format!("{prefix}.fc2"), d, 4 * d, true)?,
            mlp_ln: l.norm(&format!("{prefix}.final_layer_norm"), d)?,
        })
    }

    fn mlp(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        x + self.fc2.forward(&self.fc1.forward(&self.mlp_ln.forward(x)?)?.gelu_erf()?)?
    }
}

/// The audio encoder.
pub struct AudioEncoder {
    conv1_w: Tensor,
    conv1_b: Tensor,
    conv2_w: Tensor,
    conv2_b: Tensor,
    pos: Tensor,
    blocks: Vec<Block>,
    ln_post: Norm,
}

impl AudioEncoder {
    /// `mel`: `n_mels × 3000` → `1500 × d`.
    pub fn forward(&self, mel: &Tensor) -> candle_core::Result<Tensor> {
        let x = mel.to_dtype(self.pos.dtype())?.unsqueeze(0)?;
        let x = x.conv1d(&self.conv1_w, 1, 1, 1, 1)?.broadcast_add(&self.conv1_b)?.gelu_erf()?;
        let x = x.conv1d(&self.conv2_w, 1, 2, 1, 1)?.broadcast_add(&self.conv2_b)?.gelu_erf()?;
        let x = x.squeeze(0)?.t()?;
        let t = x.dim(0)?;
        let mut x = x.broadcast_add(&self.pos.narrow(0, 0, t)?)?;
        for b in &self.blocks {
            let h = b.attn_ln.forward(&x)?;
            let (k, v) = b.attn.kv(&h)?;
            x = (&x + b.attn.attend(&h, &k, &v, None, false)?.0)?;
            x = b.mlp(&x)?;
        }
        self.ln_post.forward(&x)
    }

    /// `mels`: `B × n_mels × 3000` → `B × 1500 × d` (the windows side by side; the
    /// attention stays within each window).
    pub fn forward_batch(&self, mels: &Tensor) -> candle_core::Result<Tensor> {
        let b = mels.dim(0)?;
        let x = mels.to_dtype(self.pos.dtype())?;
        let x = x.conv1d(&self.conv1_w, 1, 1, 1, 1)?.broadcast_add(&self.conv1_b)?.gelu_erf()?;
        let x = x.conv1d(&self.conv2_w, 1, 2, 1, 1)?.broadcast_add(&self.conv2_b)?.gelu_erf()?;
        let x = x.transpose(1, 2)?;
        let (t, d) = (x.dim(1)?, x.dim(2)?);
        let mut x = x.broadcast_add(&self.pos.narrow(0, 0, t)?)?.reshape((b * t, d))?;
        for blk in &self.blocks {
            let h = blk.attn_ln.forward(&x)?;
            let (k, v) = blk.attn.kv_b(&h, b)?;
            x = (&x + blk.attn.attend_b(&h, b, &k, &v, None)?)?;
            x = blk.mlp(&x)?;
        }
        self.ln_post.forward(&x)?.reshape((b, t, d))
    }
}

/// The cross-attention keys and values of one window's encoder output, per decoder layer.
pub struct CrossKv {
    kv: Vec<(Tensor, Tensor)>,
}

impl CrossKv {
    /// This window as a batch of one (views, no copy), for a beam search.
    pub fn as_batch(&self) -> candle_core::Result<CrossKvBatch> {
        let kv = self.kv.iter().map(|(k, v)| Ok((k.unsqueeze(0)?, v.unsqueeze(0)?))).collect::<candle_core::Result<Vec<_>>>()?;
        Ok(CrossKvBatch { kv, rows: 1 })
    }
}

/// The cross-attention keys and values of `B` windows (`B × H × 1500 × 64` per
/// decoder layer), for a batched decode; [`Self::row`] is one window's [`CrossKv`] (for its word
/// timing and a fallback decode on its own).
pub struct CrossKvBatch {
    kv: Vec<(Tensor, Tensor)>,
    rows: usize,
}

impl CrossKvBatch {
    /// How many windows.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Window `i`'s keys and values (views, no copy).
    pub fn row(&self, i: usize) -> candle_core::Result<CrossKv> {
        if i >= self.rows {
            candle_core::bail!("cross-attention: no window {i} of {}", self.rows);
        }
        let kv = self.kv.iter().map(|(k, v)| Ok((k.get(i)?, v.get(i)?))).collect::<candle_core::Result<Vec<_>>>()?;
        Ok(CrossKv { kv })
    }
}

/// A batched decode's self-attention cache: as [`Cache`] with the batch axis in
/// front (`B × H × text_ctx × 64` buffers, sequence axis [`BatchCache::SEQ_AXIS`]). Every row
/// holds the same number of tokens (`len`).
#[derive(Default)]
pub struct BatchCache {
    layers: Vec<candle_nn::kv_cache::KvCache>,
    /// Tokens already in the cache, per row.
    pub len: usize,
}

impl BatchCache {
    pub const SEQ_AXIS: usize = 2;

    /// The rows continue other rows (a beam search's step): new row `r` holds
    /// what old row `from[r]` held. The row count may change (the first step's one row per
    /// window becomes the beams); an unchanged count is written back into the same buffers.
    pub fn reorder(&mut self, from: &[usize]) -> candle_core::Result<()> {
        let Some(device) = self.layers.iter().find_map(|kv| kv.k_cache().all_data().as_ref().map(|t| t.device().clone())) else { return Ok(()) };
        let ids: Vec<u32> = from.iter().map(|r| u32::try_from(*r).unwrap_or(u32::MAX)).collect();
        let idx = Tensor::from_vec(ids, from.len(), &device)?;
        for kv in &mut self.layers {
            let (Some(k), Some(v)) = (kv.k()?, kv.v()?) else { continue };
            let have = k.dim(0)?;
            if let Some(r) = from.iter().find(|r| **r >= have) {
                candle_core::bail!("decoder cache: no row {r} of {have}");
            }
            let k2 = k.contiguous()?.index_select(&idx, 0)?;
            let v2 = v.contiguous()?.index_select(&idx, 0)?;
            match (kv.k_cache().all_data(), kv.v_cache().all_data()) {
                (Some(ka), Some(va)) if k2.dim(0)? == ka.dim(0)? => {
                    ka.slice_set(&k2, Self::SEQ_AXIS, 0)?;
                    va.slice_set(&v2, Self::SEQ_AXIS, 0)?;
                }
                _ => {
                    kv.reset();
                    kv.append(&k2, &v2)?;
                }
            }
        }
        Ok(())
    }
}

/// A decode's self-attention cache.
///
/// Per decoder layer one key and one value buffer of the whole context
/// (`H × text_ctx × 64`, allocated on the first token, written in place with `slice_set`), read
/// as views of the first `len` positions: a token no longer copies the past. The layout is
/// candle's `KvCache` along the sequence axis ([`Cache::SEQ_AXIS`]); a batched decode puts its
/// batch axis in front and moves that axis, the callers keep `Cache::default()` and `len`.
#[derive(Default)]
pub struct Cache {
    layers: Vec<candle_nn::kv_cache::KvCache>,
    /// Tokens already in the cache.
    pub len: usize,
}

impl Cache {
    /// The sequence axis of the cached keys and values (`H × T × 64`).
    pub const SEQ_AXIS: usize = 1;
}

/// What [`TextDecoder::forward`] returns.
pub struct DecoderOut {
    /// Hidden states after the final norm, `n × d` (one row per new token).
    pub hidden: Tensor,
    /// Captured cross-attention scores per requested `(layer, head)`: `n × 1500` (f32).
    pub scores: Vec<Tensor>,
}

/// The text decoder.
pub struct TextDecoder {
    embed: Tensor,
    pos: Tensor,
    blocks: Vec<Block>,
    ln: Norm,
}

impl TextDecoder {
    pub fn cross_kv(&self, audio: &Tensor) -> candle_core::Result<CrossKv> {
        let kv = self.blocks.iter().filter_map(|b| b.cross.as_ref()).map(|(a, _)| a.kv(audio)).collect::<candle_core::Result<Vec<_>>>()?;
        Ok(CrossKv { kv })
    }

    /// The cross-attention keys and values of `B` windows' encoder outputs
    /// (`B × 1500 × d`).
    pub fn cross_kv_batch(&self, audio: &Tensor) -> candle_core::Result<CrossKvBatch> {
        let (b, t, d) = audio.dims3()?;
        let flat = audio.reshape((b * t, d))?;
        let kv = self.blocks.iter().filter_map(|blk| blk.cross.as_ref()).map(|(a, _)| a.kv_b(&flat, b)).collect::<candle_core::Result<Vec<_>>>()?;
        Ok(CrossKvBatch { kv, rows: b })
    }

    /// [`Self::forward`] for `cross.rows()` sequences at once: `tokens` holds `n`
    /// tokens per row, row after row (every row the same `n`), appended after what `cache` holds.
    /// Returns the hidden states after the final norm, `B·n × d` (row after row). No attention
    /// is captured (word timing runs per window, [`CrossKvBatch::row`]).
    pub fn forward_batch(&self, tokens: &[u32], cross: &CrossKvBatch, cache: &mut BatchCache) -> candle_core::Result<Tensor> {
        self.forward_rows(tokens, cross.rows, cross, cache)
    }

    /// [`Self::forward_batch`] for `rows` sequences over `cross.rows()` windows:
    /// window `i`'s `rows / windows` sequences come one after another (a beam search's beams),
    /// and all of them attend to that window's keys and values (shared, not copied).
    pub fn forward_rows(&self, tokens: &[u32], rows: usize, cross: &CrossKvBatch, cache: &mut BatchCache) -> candle_core::Result<Tensor> {
        let b = rows.max(1);
        let windows = cross.rows.max(1);
        let n = tokens.len() / b;
        let device = self.embed.device();
        let dtype = self.embed.dtype();
        if !b.is_multiple_of(windows) {
            candle_core::bail!("decoder: {b} rows don't share {windows} windows evenly");
        }
        if n == 0 || n * b != tokens.len() || cache.len + n > self.pos.dim(0)? {
            candle_core::bail!("decoder: {} tokens for {b} rows after {} exceed the context of {}", tokens.len(), cache.len, self.pos.dim(0)?);
        }
        let d = self.embed.dim(1)?;
        let ids = Tensor::new(tokens, device)?;
        let x = self.embed.embedding(&ids)?.reshape((b, n, d))?;
        let mut x = x.broadcast_add(&self.pos.narrow(0, cache.len, n)?)?.reshape((b * n, d))?;
        let mask = if n > 1 {
            let total = cache.len + n;
            let past = cache.len;
            let m: Vec<f32> = (0..n).flat_map(|i| (0..total).map(move |j| if j > past + i { f32::NEG_INFINITY } else { 0.0 })).collect();
            Some(Tensor::from_vec(m, (n, total), device)?.to_dtype(dtype)?)
        } else {
            None
        };
        if cache.layers.is_empty() {
            let ctx = self.pos.dim(0)?;
            cache.layers = (0..self.blocks.len()).map(|_| candle_nn::kv_cache::KvCache::new(BatchCache::SEQ_AXIS, ctx)).collect();
        }
        for (layer, blk) in self.blocks.iter().enumerate() {
            let h = blk.attn_ln.forward(&x)?;
            let (k, v) = blk.attn.kv_b(&h, b)?;
            let Some(kv) = cache.layers.get_mut(layer) else { candle_core::bail!("decoder: the cache has no layer {layer}") };
            let (k, v) = kv.append(&k, &v)?;
            x = (&x + blk.attn.attend_b(&h, b, &k, &v, mask.as_ref())?)?;
            if let (Some((ca, cln)), Some((ck, cv))) = (&blk.cross, cross.kv.get(layer)) {
                // A window's rows are its queries (`windows`, not `b`, sequences).
                x = (&x + ca.attend_b(&cln.forward(&x)?, windows, ck, cv, None)?)?;
            }
            x = blk.mlp(&x)?;
        }
        cache.len += n;
        self.ln.forward(&x)
    }

    /// Run `tokens` (appended after what `cache` holds) through the decoder. `capture` lists
    /// `(layer, head)` pairs whose cross-attention scores to return.
    pub fn forward(&self, tokens: &[u32], cross: &CrossKv, cache: &mut Cache, capture: &[(usize, usize)]) -> candle_core::Result<DecoderOut> {
        let n = tokens.len();
        let device = self.embed.device();
        let dtype = self.embed.dtype();
        if n == 0 || cache.len + n > self.pos.dim(0)? {
            candle_core::bail!("decoder: {n} tokens after {} exceed the context of {}", cache.len, self.pos.dim(0)?);
        }
        let ids = Tensor::new(tokens, device)?;
        let mut x = self.embed.embedding(&ids)?.broadcast_add(&self.pos.narrow(0, cache.len, n)?)?;
        let mask = if n > 1 {
            let total = cache.len + n;
            let past = cache.len;
            let m: Vec<f32> = (0..n).flat_map(|i| (0..total).map(move |j| if j > past + i { f32::NEG_INFINITY } else { 0.0 })).collect();
            Some(Tensor::from_vec(m, (n, total), device)?.to_dtype(dtype)?)
        } else {
            None
        };
        let mut scores = Vec::new();
        if cache.layers.is_empty() {
            let ctx = self.pos.dim(0)?;
            cache.layers = (0..self.blocks.len()).map(|_| candle_nn::kv_cache::KvCache::new(Cache::SEQ_AXIS, ctx)).collect();
        }
        for (layer, b) in self.blocks.iter().enumerate() {
            let h = b.attn_ln.forward(&x)?;
            let (k, v) = b.attn.kv(&h)?;
            let Some(kv) = cache.layers.get_mut(layer) else { candle_core::bail!("decoder: the cache has no layer {layer}") };
            // The first `len + n` positions, as views of the preallocated buffers.
            let (k, v) = kv.append(&k, &v)?;
            x = (&x + b.attn.attend(&h, &k, &v, mask.as_ref(), false)?.0)?;
            if let (Some((ca, cln)), Some((ck, cv))) = (&b.cross, cross.kv.get(layer)) {
                let want: Vec<usize> = capture.iter().filter(|(l, _)| *l == layer).map(|(_, h)| *h).collect();
                let (o, s) = ca.attend(&cln.forward(&x)?, ck, cv, None, !want.is_empty())?;
                if let Some(s) = s {
                    for h in want {
                        scores.push(s.get(h)?);
                    }
                }
                x = (&x + o)?;
            }
            x = b.mlp(&x)?;
        }
        cache.len += n;
        Ok(DecoderOut { hidden: self.ln.forward(&x)?, scores })
    }

    /// Logits (`n × vocab`, f32) of hidden states.
    pub fn logits(&self, hidden: &Tensor) -> candle_core::Result<Tensor> {
        let l = hidden.matmul(&self.embed.t()?)?.to_dtype(DType::F32)?;
        // An f16 run that overflowed fails instead of decoding garbage (bf16 has
        // f32's range: its path is unchanged).
        if self.embed.dtype() == DType::F16 {
            return crate::speech::precision::finite_or_fail(l, "Whisper's logits", "f16");
        }
        Ok(l)
    }

    /// The device the weights live on.
    pub fn device(&self) -> &Device {
        self.embed.device()
    }
}

/// The whole network.
pub struct Whisper {
    pub dims: Dims,
    pub encoder: AudioEncoder,
    pub decoder: TextDecoder,
}

impl Whisper {
    /// Load a Hugging Face Whisper checkpoint as `dtype` on `device`.
    pub fn load(st: &mut SafeTensors, dtype: DType, device: &Device) -> Result<Whisper, String> {
        let dims = Dims::read(st)?;
        let wrap = |e: candle_core::Error| e.to_string();
        let mut l = Loader { st, dtype, device };
        let d = dims.d_model;
        let encoder = AudioEncoder {
            conv1_w: l.get("model.encoder.conv1.weight", &[d, dims.n_mels, 3]).map_err(wrap)?,
            conv1_b: l.get("model.encoder.conv1.bias", &[d]).map_err(wrap)?.unsqueeze(1).map_err(wrap)?,
            conv2_w: l.get("model.encoder.conv2.weight", &[d, d, 3]).map_err(wrap)?,
            conv2_b: l.get("model.encoder.conv2.bias", &[d]).map_err(wrap)?.unsqueeze(1).map_err(wrap)?,
            pos: l.get("model.encoder.embed_positions.weight", &[dims.audio_ctx, d]).map_err(wrap)?,
            blocks: (0..dims.encoder_layers)
                .map(|i| Block::load(&mut l, &format!("model.encoder.layers.{i}"), d, dims.n_heads, false))
                .collect::<candle_core::Result<_>>()
                .map_err(wrap)?,
            ln_post: l.norm("model.encoder.layer_norm", d).map_err(wrap)?,
        };
        let decoder = TextDecoder {
            embed: l.get("model.decoder.embed_tokens.weight", &[dims.vocab, d]).map_err(wrap)?,
            pos: l.get("model.decoder.embed_positions.weight", &[dims.text_ctx, d]).map_err(wrap)?,
            blocks: (0..dims.decoder_layers)
                .map(|i| Block::load(&mut l, &format!("model.decoder.layers.{i}"), d, dims.n_heads, true))
                .collect::<candle_core::Result<_>>()
                .map_err(wrap)?,
            ln: l.norm("model.decoder.layer_norm", d).map_err(wrap)?,
        };
        Ok(Whisper { dims, encoder, decoder })
    }
}

/// Seeded random weights (f32), for the CPU tests of the decoder.
#[cfg(test)]
struct RandomWeights<'a> {
    rng: super::decode::Rng,
    device: &'a Device,
}

#[cfg(test)]
impl RandomWeights<'_> {
    /// Uniform in `[−scale, scale)`, plus `offset`.
    fn t(&mut self, shape: &[usize], scale: f32, offset: f32) -> candle_core::Result<Tensor> {
        let n: usize = shape.iter().product();
        let v: Vec<f32> = (0..n).map(|_| offset + scale * (2.0 * self.rng.next_f64() as f32 - 1.0)).collect();
        Tensor::from_vec(v, shape, self.device)
    }

    fn linear(&mut self, out: usize, inp: usize, bias: bool) -> candle_core::Result<Linear> {
        let w = self.t(&[out, inp], 1.0 / (inp as f32).sqrt(), 0.0)?;
        let b = if bias { Some(self.t(&[out], 0.05, 0.0)?) } else { None };
        Ok(Linear { w, b })
    }

    fn norm(&mut self, n: usize) -> candle_core::Result<Norm> {
        Ok(Norm { w: self.t(&[n], 0.1, 1.0)?, b: self.t(&[n], 0.05, 0.0)? })
    }

    fn attention(&mut self, d: usize, heads: usize) -> candle_core::Result<Attention> {
        Ok(Attention { q: self.linear(d, d, true)?, k: self.linear(d, d, false)?, v: self.linear(d, d, true)?, out: self.linear(d, d, true)?, heads })
    }

    fn block(&mut self, d: usize, heads: usize, cross: bool) -> candle_core::Result<Block> {
        let cross = if cross { Some((self.attention(d, heads)?, self.norm(d)?)) } else { None };
        Ok(Block {
            attn: self.attention(d, heads)?,
            attn_ln: self.norm(d)?,
            cross,
            fc1: self.linear(4 * d, d, true)?,
            fc2: self.linear(d, 4 * d, true)?,
            mlp_ln: self.norm(d)?,
        })
    }
}

#[cfg(test)]
impl Whisper {
    /// A network of `dims` with weights drawn from `seed` (f32 on `device`).
    pub(crate) fn random(dims: Dims, seed: u64, device: &Device) -> candle_core::Result<Whisper> {
        let mut r = RandomWeights { rng: super::decode::Rng::new(seed), device };
        let d = dims.d_model;
        let encoder = AudioEncoder {
            conv1_w: r.t(&[d, dims.n_mels, 3], 0.2, 0.0)?,
            conv1_b: r.t(&[d], 0.05, 0.0)?.unsqueeze(1)?,
            conv2_w: r.t(&[d, d, 3], 0.1, 0.0)?,
            conv2_b: r.t(&[d], 0.05, 0.0)?.unsqueeze(1)?,
            pos: r.t(&[dims.audio_ctx, d], 0.5, 0.0)?,
            blocks: (0..dims.encoder_layers).map(|_| r.block(d, dims.n_heads, false)).collect::<candle_core::Result<_>>()?,
            ln_post: r.norm(d)?,
        };
        let decoder = TextDecoder {
            embed: r.t(&[dims.vocab, d], 1.0, 0.0)?,
            pos: r.t(&[dims.text_ctx, d], 0.5, 0.0)?,
            blocks: (0..dims.decoder_layers).map(|_| r.block(d, dims.n_heads, true)).collect::<candle_core::Result<_>>()?,
            ln: r.norm(d)?,
        };
        Ok(Whisper { dims, encoder, decoder })
    }
}

/// Softmax of a row of logits, in f64.
pub fn softmax(row: &[f32]) -> Vec<f64> {
    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if !max.is_finite() {
        return vec![0.0; row.len()];
    }
    let e: Vec<f64> = row.iter().map(|v| f64::from(v - max).exp()).collect();
    let s: f64 = e.iter().sum();
    e.into_iter().map(|v| v / s).collect()
}

/// `log_softmax` of a row, in f64.
pub fn log_softmax(row: &[f32]) -> Vec<f64> {
    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if !max.is_finite() {
        return vec![f64::NEG_INFINITY; row.len()];
    }
    let lse = row.iter().map(|v| f64::from(v - max).exp()).sum::<f64>().ln() + f64::from(max);
    row.iter().map(|v| f64::from(*v) - lse).collect()
}

/// Row `i` of a 2-D f32 tensor.
pub fn row(t: &Tensor, i: usize) -> candle_core::Result<Vec<f32>> {
    t.get(i)?.to_dtype(DType::F32)?.to_vec1::<f32>()
}

/// The last dimension's size.
pub fn last_dim(t: &Tensor) -> candle_core::Result<usize> {
    t.dim(D::Minus1)
}
