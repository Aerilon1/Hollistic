//! SAM 2.1 spike: draft wrappers of the four exported graphs and the video memory
//! bank. Test-only and reachable from no worker command in earlier versions (no registry rows yet).
//!
//! The graphs come from `model-export/sam2/export_sam2.py` (outside git; contract in its
//! docstring): the image encoder (1024² RGB → features and two high-resolution maps), the decoder
//! (prompt encoder + mask decoder + object pointers, all four mask tokens), the memory encoder
//! (mask + features → memory features) and the memory attention (features + N memory frames +
//! M object pointers → conditioned features). [`MemoryBank`] reproduces SAM 2's memory schedule
//! for forward tracking (`SAM2Base._prepare_memory_conditioned_features` with
//! `memory_temporal_stride_for_eval` 1): every conditioning frame plus the last
//! [`NUM_MASKMEM`] − 1 frames' spatial memories, and the pointers of the conditioning frames in
//! the past plus up to [`MAX_PTRS`] − 1 previous frames. Memory features are kept as bfloat16, as
//! the reference video predictor stores them.
//!
//! The encoder and decoder wrappers ([`encode_with`], [`decode_with`]) run
//! `cutoutEmbed` / `cutoutDecode` (`vision::cutout`); the memory graphs stay the spike's until
//! propagation.
//!
//! The memory bank and the memory graphs ([`encode_memory_with`], [`attend_with`])
//! run `cutoutPropagate` (`vision::cutout_prop`); [`Graphs`] and [`Tracker`] stay the spike's
//! (its parity tests).
#![cfg_attr(not(test), allow(dead_code))]

use std::collections::BTreeMap;
use std::path::Path;

use half::bf16;

use super::onnx::{self, OnnxModel, Tuning};
use crate::engine::JobError;

/// The square input size of the image encoder.
pub const IMAGE: usize = 1024;
/// The side of the top-level feature map (stride 16).
pub const FEAT: usize = 64;
/// The side of the low-resolution masks the decoder returns (stride 4).
pub const LOW: usize = 256;
/// Channels of the features and of an object pointer.
pub const HIDDEN: usize = 256;
/// Channels of a memory frame.
pub const MEM_DIM: usize = 64;
/// Memory frames: the conditioning frame's slot plus the previous six frames.
pub const NUM_MASKMEM: usize = 7;
/// The most object pointers the memory attention sees.
pub const MAX_PTRS: usize = 16;
/// The decoder's mask tokens (token 0: single mask; 1-3: multimask).
pub const TOKENS: usize = 4;
/// `dynamic_multimask_stability_delta` / `_thresh` of the release's post-processing settings.
const STABILITY_DELTA: f32 = 0.05;
const STABILITY_THRESH: f32 = 0.98;

/// The image encoder's outputs, flattened NCHW.
pub struct Features {
    /// [256, 64, 64]
    pub top: Vec<f32>,
    /// [32, 256, 256]
    pub high_res_0: Vec<f32>,
    /// [64, 128, 128]
    pub high_res_1: Vec<f32>,
}

/// A click prompt: points in the 1024² input's pixels with SAM's labels (1 foreground,
/// 0 background, 2 / 3 box corners), and an optional low-resolution mask prompt (logits).
#[derive(Default)]
pub struct Prompt {
    pub points: Vec<([f32; 2], f32)>,
    pub mask: Option<Vec<f32>>,
}

/// The decoder's outputs for all four tokens.
pub struct Decoded {
    /// [4, 256, 256] logits (−1024 everywhere when no object appears).
    pub masks: Vec<f32>,
    pub iou: [f32; TOKENS],
    /// [4, 256]
    pub pointers: Vec<f32>,
    /// > 0: the object appears.
    pub object_score: f32,
}

impl Decoded {
    pub fn mask(&self, token: usize) -> &[f32] {
        self.masks.get(token * LOW * LOW..(token + 1) * LOW * LOW).unwrap_or(&[])
    }

    pub fn pointer(&self, token: usize) -> &[f32] {
        self.pointers.get(token * HIDDEN..(token + 1) * HIDDEN).unwrap_or(&[])
    }

    /// The token SAM 2 uses: with multimask output the best predicted IoU of tokens 1-3 (its
    /// pointer too); otherwise token 0's mask unless it is unstable, then the best multimask
    /// one (`MaskDecoder._dynamic_multimask_via_stability`). Returns (mask token, pointer token).
    pub fn pick(&self, multimask: bool) -> (usize, usize) {
        let best = (1..TOKENS).fold(1, |b, i| if self.iou[i] > self.iou[b] { i } else { b });
        if multimask {
            (best, best)
        } else if stability(self.mask(0)) >= STABILITY_THRESH {
            (0, 0)
        } else {
            (best, 0)
        }
    }
}

/// SAM 2's multimask rule for tracking (`_use_multimask`: 0 or 1 point → three masks).
pub fn multimask(points: usize) -> bool {
    points <= 1
}

/// The IoU of a mask's area above +delta and above −delta (1 when both are empty).
pub fn stability(logits: &[f32]) -> f32 {
    let inner = logits.iter().filter(|v| **v > STABILITY_DELTA).count();
    let outer = logits.iter().filter(|v| **v > -STABILITY_DELTA).count();
    if outer == 0 { 1.0 } else { inner as f32 / outer as f32 }
}

/// What the memory attention reads for one frame (flattened, in the graph's order).
#[derive(Debug, Default, PartialEq)]
pub struct MemoryInputs {
    /// [N, 64, 64, 64]
    pub feats: Vec<f32>,
    /// [N]: 0 for a conditioning frame, else `NUM_MASKMEM` − frames back.
    pub tpos: Vec<f32>,
    /// [M, 256]
    pub pointers: Vec<f32>,
    /// [M]: signed frame distance / (max pointers − 1).
    pub ptr_tpos: Vec<f32>,
}

impl MemoryInputs {
    pub fn frames(&self) -> usize {
        self.tpos.len()
    }

    pub fn pointer_count(&self) -> usize {
        self.ptr_tpos.len()
    }
}

/// One frame's memory: its spatial memory features (bfloat16, as stored by the reference) and
/// its object pointer.
pub struct Memory {
    pub features: Vec<bf16>,
    pub pointer: Vec<f32>,
}

impl Memory {
    pub fn new(features: &[f32], pointer: &[f32]) -> Memory {
        Memory { features: features.iter().map(|v| bf16::from_f32(*v)).collect(), pointer: pointer.to_vec() }
    }
}

/// The memory of one tracked object (forward tracking).
pub struct MemoryBank {
    /// The clip's length: the pointer positions are normalised by `min(frames, 16) − 1`.
    pub num_frames: usize,
    /// How many of the frames just before are read in full (at most [`NUM_MASKMEM`] − 1).
    pub back: usize,
    cond: BTreeMap<i64, Memory>,
    recent: BTreeMap<i64, Memory>,
}

impl MemoryBank {
    pub fn new(num_frames: usize) -> MemoryBank {
        MemoryBank { num_frames, back: NUM_MASKMEM - 1, cond: BTreeMap::new(), recent: BTreeMap::new() }
    }

    /// A frame the user prompted (a conditioning frame).
    pub fn add_conditioning(&mut self, frame: i64, m: Memory) {
        self.recent.remove(&frame);
        self.cond.insert(frame, m);
    }

    /// A tracked frame; frames too old to be read again are dropped.
    pub fn add(&mut self, frame: i64, m: Memory) {
        if self.cond.contains_key(&frame) {
            return;
        }
        self.recent.insert(frame, m);
        let keep = (NUM_MASKMEM - 1).max(MAX_PTRS - 1) as i64;
        self.recent.retain(|f, _| *f >= frame - keep);
    }

    pub fn len(&self) -> usize {
        self.cond.len() + self.recent.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The memory attention's inputs for `frame` (tracked after the frames in the bank).
    pub fn inputs(&self, frame: i64) -> MemoryInputs {
        let mut out = MemoryInputs::default();
        let mut push_mem = |m: &Memory, t_pos: usize| {
            out.feats.extend(m.features.iter().map(|v| v.to_f32()));
            out.tpos.push(t_pos as f32);
        };
        for m in self.cond.values() {
            push_mem(m, 0);
        }
        for t_pos in 1..NUM_MASKMEM {
            let back = NUM_MASKMEM - t_pos;
            if back <= self.back
                && let Some(m) = self.recent.get(&(frame - back as i64))
            {
                push_mem(m, t_pos);
            }
        }
        let max_ptrs = self.num_frames.clamp(1, MAX_PTRS);
        let t_max = max_ptrs.saturating_sub(1).max(1) as f32;
        for (t, m) in self.cond.iter().filter(|(t, _)| **t <= frame) {
            out.pointers.extend_from_slice(&m.pointer);
            out.ptr_tpos.push((frame - t) as f32 / t_max);
        }
        for diff in 1..max_ptrs as i64 {
            let t = frame - diff;
            if t < 0 {
                break;
            }
            if let Some(m) = self.recent.get(&t) {
                out.pointers.extend_from_slice(&m.pointer);
                out.ptr_tpos.push(diff as f32 / t_max);
            }
        }
        out
    }
}

/// Which graphs run in float16 (the decoder and the memory encoder always run in float32).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Precision {
    Fp32,
    /// The image encoder in float16.
    Fp16Encoder,
    /// The image encoder and the memory attention in float16.
    Fp16,
}

/// [`Graphs::encode`] on an encoder session (`cutoutEmbed` loads it alone).
pub fn encode_with(encoder: &OnnxModel, image: &[f32]) -> Result<Features, JobError> {
    let mut o = encoder.run_outputs(&[("image", image, vec![1, 3, IMAGE, IMAGE])], &[])?;
    Ok(Features { top: take(&mut o, "features")?, high_res_0: take(&mut o, "high_res_0")?, high_res_1: take(&mut o, "high_res_1")? })
}

/// [`Graphs::decode`] on a decoder session.
pub fn decode_with(decoder: &OnnxModel, f: &Features, pix_feat: &[f32], prompt: &Prompt, first: bool) -> Result<Decoded, JobError> {
    let mut coords: Vec<f32> = prompt.points.iter().flat_map(|(p, _)| *p).collect();
    let mut labels: Vec<f32> = prompt.points.iter().map(|(_, l)| *l).collect();
    if labels.is_empty() {
        // No clicks: one padding point, as SAM 2 does.
        coords = vec![0.0, 0.0];
        labels = vec![-1.0];
    }
    let n = labels.len();
    let zeros;
    let mask = match &prompt.mask {
        Some(m) => m.as_slice(),
        None => {
            zeros = vec![0f32; LOW * LOW];
            &zeros
        }
    };
    let has_mask = [if prompt.mask.is_some() { 1f32 } else { 0.0 }];
    let add_no_mem = [if first { 1f32 } else { 0.0 }];
    let mut o = decoder.run_outputs(
        &[
            ("pix_feat", pix_feat, vec![1, HIDDEN, FEAT, FEAT]),
            ("high_res_0", &f.high_res_0, vec![1, 32, LOW, LOW]),
            ("high_res_1", &f.high_res_1, vec![1, 64, LOW / 2, LOW / 2]),
            ("point_coords", &coords, vec![1, n, 2]),
            ("point_labels", &labels, vec![1, n]),
            ("mask_input", mask, vec![1, 1, LOW, LOW]),
            ("has_mask", &has_mask, vec![1]),
            ("add_no_mem", &add_no_mem, vec![1]),
        ],
        &[],
    )?;
    let iou_v = take(&mut o, "iou")?;
    let mut iou = [0f32; TOKENS];
    for (d, s) in iou.iter_mut().zip(&iou_v) {
        *d = *s;
    }
    Ok(Decoded {
        masks: take(&mut o, "masks")?,
        iou,
        pointers: take(&mut o, "obj_ptr")?,
        object_score: take(&mut o, "object_score")?.first().copied().unwrap_or(-1.0),
    })
}

/// The four sessions.
pub struct Graphs {
    pub encoder: OnnxModel,
    pub decoder: OnnxModel,
    pub memory_encoder: OnnxModel,
    pub memory_attention: OnnxModel,
}

/// The output `name` of a [`OnnxModel::run_outputs`] result.
fn take(outs: &mut Vec<(String, Vec<usize>, Vec<f32>)>, name: &str) -> Result<Vec<f32>, JobError> {
    let i = outs.iter().position(|(n, _, _)| n == name).ok_or_else(|| JobError::internal(format!("sam2: no output {name}")))?;
    Ok(outs.swap_remove(i).2)
}

impl Graphs {
    /// The four graphs of `size` in `dir` (`<size>-<graph>.onnx`); the encoder and the memory
    /// attention as their float16 exports (`<size>-<graph>-fp16.onnx`) when `fp16` says so;
    /// every session with `tuning`.
    pub fn open(dir: &Path, size: &str, fp16: Precision, cuda: bool, tuning: Tuning) -> Result<Graphs, JobError> {
        let o = |name: &str, half: bool| {
            let file = if half { format!("{size}-{name}-fp16") } else { format!("{size}-{name}") };
            onnx::open_with(&format!("sam2-{file}"), &dir.join(format!("{file}.onnx")), cuda, tuning)
        };
        Ok(Graphs {
            encoder: o("encoder", fp16 != Precision::Fp32)?,
            decoder: o("decoder", false)?,
            memory_encoder: o("memory_encoder", false)?,
            memory_attention: o("memory_attention", fp16 == Precision::Fp16)?,
        })
    }

    /// `image`: planar RGB [3, 1024, 1024] in 0..1.
    pub fn encode(&self, image: &[f32]) -> Result<Features, JobError> {
        encode_with(&self.encoder, image)
    }

    /// The decoder on `pix_feat` (the features on a first conditioning frame with
    /// `first` set, else the memory attention's output).
    pub fn decode(&self, f: &Features, pix_feat: &[f32], prompt: &Prompt, first: bool) -> Result<Decoded, JobError> {
        decode_with(&self.decoder, f, pix_feat, prompt, first)
    }

    /// A frame's memory features from its raw features and chosen low-res mask (`binarize` for
    /// a mask made from clicks).
    pub fn encode_memory(&self, features: &[f32], mask: &[f32], object_score: f32, binarize: bool) -> Result<Vec<f32>, JobError> {
        encode_memory_with(&self.memory_encoder, features, mask, object_score, binarize)
    }

    /// The features conditioned on the memory.
    pub fn attend(&self, features: &[f32], m: &MemoryInputs) -> Result<Vec<f32>, JobError> {
        attend_with(&self.memory_attention, features, m)
    }
}

/// [`Graphs::encode_memory`] on a memory encoder session (`cutoutPropagate`).
pub fn encode_memory_with(memory_encoder: &OnnxModel, features: &[f32], mask: &[f32], object_score: f32, binarize: bool) -> Result<Vec<f32>, JobError> {
    let score = [object_score];
    let bin = [if binarize { 1f32 } else { 0.0 }];
    let mut o = memory_encoder.run_outputs(
        &[
            ("pix_feat", features, vec![1, HIDDEN, FEAT, FEAT]),
            ("mask_logits", mask, vec![1, 1, LOW, LOW]),
            ("object_score", &score, vec![1, 1]),
            ("binarize", &bin, vec![1]),
        ],
        &[],
    )?;
    take(&mut o, "maskmem_features")
}

/// [`Graphs::attend`] on a memory attention session (`cutoutPropagate`).
pub fn attend_with(memory_attention: &OnnxModel, features: &[f32], m: &MemoryInputs) -> Result<Vec<f32>, JobError> {
    let (n, p) = (m.frames(), m.pointer_count());
    if n == 0 || p == 0 {
        return Err(JobError::internal("sam2: the memory attention needs a memory frame and a pointer"));
    }
    let mut o = memory_attention.run_outputs(
        &[
            ("features", features, vec![1, HIDDEN, FEAT, FEAT]),
            ("mem_feats", &m.feats, vec![n, MEM_DIM, FEAT, FEAT]),
            ("mem_tpos", &m.tpos, vec![n]),
            ("obj_ptrs", &m.pointers, vec![p, HIDDEN]),
            ("ptr_tpos", &m.ptr_tpos, vec![p]),
        ],
        &[],
    )?;
    take(&mut o, "pix_feat")
}

/// One object tracked forward from a click on its first frame.
pub struct Tracker<'a> {
    pub graphs: &'a Graphs,
    pub bank: MemoryBank,
}

impl<'a> Tracker<'a> {
    pub fn new(graphs: &'a Graphs, num_frames: usize) -> Tracker<'a> {
        Tracker { graphs, bank: MemoryBank::new(num_frames) }
    }

    /// The click on `frame` (a conditioning frame): its low-res mask logits.
    pub fn click(&mut self, frame: i64, f: &Features, prompt: &Prompt) -> Result<Vec<f32>, JobError> {
        let d = self.graphs.decode(f, &f.top, prompt, true)?;
        let (mt, pt) = d.pick(multimask(prompt.points.len()));
        let mask = d.mask(mt).to_vec();
        let mem = self.graphs.encode_memory(&f.top, &mask, d.object_score, true)?;
        self.bank.add_conditioning(frame, Memory::new(&mem, d.pointer(pt)));
        Ok(mask)
    }

    /// The next frame, tracked from the memory: its low-res mask logits.
    pub fn track(&mut self, frame: i64, f: &Features) -> Result<Vec<f32>, JobError> {
        let pix = self.graphs.attend(&f.top, &self.bank.inputs(frame))?;
        let d = self.graphs.decode(f, &pix, &Prompt::default(), false)?;
        let (mt, pt) = d.pick(multimask(0));
        let mask = d.mask(mt).to_vec();
        let mem = self.graphs.encode_memory(&f.top, &mask, d.object_score, false)?;
        self.bank.add(frame, Memory::new(&mem, d.pointer(pt)));
        Ok(mask)
    }
}

#[cfg(test)]
#[path = "tests_sam2.rs"]
mod tests;
