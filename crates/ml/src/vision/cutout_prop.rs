//! Remove Background propagation: `cutoutPropagate` (`effectcraft_ml_protocol::cutout`)
//! carries one object from an anchor frame through the frames after it (or before it) with SAM
//! 2.1's video memory, as the spike measured it (`sam2::Tracker`): the anchor is decoded from
//! its prompts and becomes the conditioning memory; every tracked frame runs the memory attention
//! over the bank (the anchor plus the last six frames, up to 16 object pointers: [`MemoryBank`]),
//! the decoder without prompts and the memory encoder, and its mask is written and streamed as a
//! `progress` event at once.
//!
//! - The bank is kept per pass ([`Banks`], by the host's `pass` key), so the host sends a long
//!   pass in chunks; a continuation the worker no longer holds (it restarted) answers `miss`.
//! - Frames are counted in steps from the seed, so a backward pass uses the forward schedule
//!   unchanged (SAM 2's reverse tracking is the same with the time axis flipped).
//! - Embeddings come from the worker's kept ones (`key`), the host's files, or the encoder (then
//!   written back to the named files for the host's cache); the encoder loads only when a frame
//!   needs it.
//! - Between frames the job takes a checkpoint: a viewer click (`cutoutDecode`) runs
//!   nested, and a cancel stops it within one frame.

use std::collections::VecDeque;
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};
use std::time::Instant;

use effectcraft_ml_protocol::{
    CUTOUT_LOW_SIDE, CutoutDecodeParams, CutoutDirection, CutoutFrameIn, CutoutFrameOut, CutoutPropagateParams, CutoutPropagateReply, CutoutSeed,
    EMBEDDING_VALUES, HIGH_RES_VALUES, cutout::mask_size,
};

use super::cutout::{self, check_size, model_of, read_f32, write_f32};
use super::onnx::{self, OnnxModel};
use super::sam2::{self, Decoded, Features, MAX_PTRS, Memory, MemoryBank, MemoryInputs, Prompt};
use crate::engine::{Engine, Job, JobError};

/// Passes kept between requests.
const BANKS: usize = 4;

/// Without a graphics card a pass reads this many of the frames just before in full, in place of
/// six: every frame takes about 15 % less time, and the outlines cover the same area within 0.5 %
/// (38 frames of two moving drawn shots).
const PROCESSOR_BACK: usize = 3;

/// The graphs a pass runs (a trait: the tests run the loop on stand-ins).
pub trait Sam2 {
    /// The graphs run on the processor, not on a graphics card.
    fn on_processor(&self) -> bool {
        false
    }
    fn encode(&self, image: &[f32]) -> Result<Features, JobError>;
    fn decode(&self, f: &Features, pix_feat: &[f32], prompt: &Prompt, first: bool) -> Result<Decoded, JobError>;
    fn encode_memory(&self, features: &[f32], mask: &[f32], object_score: f32, binarize: bool) -> Result<Vec<f32>, JobError>;
    fn attend(&self, features: &[f32], m: &MemoryInputs) -> Result<Vec<f32>, JobError>;
}

/// The memory of one pass in progress.
pub struct Bank {
    pub pass: u64,
    pub model: String,
    pub seed: i64,
    pub direction: CutoutDirection,
    /// The last step tracked (0: the seed).
    pub last: i64,
    pub bank: MemoryBank,
}

/// The passes in progress, by the host's key (the last [`BANKS`]).
#[derive(Default)]
pub struct Banks(Mutex<VecDeque<Bank>>);

impl Banks {
    /// Take the pass `pass` of `model` out (a running pass is never shared).
    pub fn take(&self, pass: u64, model: &str) -> Option<Bank> {
        let mut b = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        let i = b.iter().position(|x| x.pass == pass && x.model == model)?;
        b.remove(i)
    }

    pub fn has(&self, pass: u64, model: &str) -> bool {
        self.0.lock().unwrap_or_else(PoisonError::into_inner).iter().any(|x| x.pass == pass && x.model == model)
    }

    pub fn put(&self, bank: Bank) {
        let mut b = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        b.retain(|x| x.pass != bank.pass);
        b.push_back(bank);
        while b.len() > BANKS {
            b.pop_front();
        }
    }
}

/// The registry ids of a model's memory encoder and (float16) memory attention.
pub fn memory_ids(model: &str) -> (String, String) {
    (format!("{model}-memory-encoder"), format!("{model}-memory-attention"))
}

/// What one tracked frame gave (before its mask file is written).
pub struct Tracked<'a> {
    pub frame: &'a CutoutFrameIn,
    /// The chosen token's `256 × 256` logits.
    pub low: Vec<f32>,
    pub iou: f32,
    pub object_score: f32,
    pub embedded: bool,
}

/// How a pass gets its frames' features (the second value: the encoder ran).
pub type Fetch<'a> = dyn FnMut(&CutoutFrameIn) -> Result<(Arc<Features>, bool), JobError> + 'a;

/// The seed's decoder prompt (frame pixels → the 1024² input; a box is two corner points).
fn seed_prompt(p: &CutoutPropagateParams, seed: &CutoutSeed, mask: Option<Vec<f32>>) -> (Prompt, bool) {
    let dp = CutoutDecodeParams { width: p.width, height: p.height, points: seed.points.clone(), boxes: seed.boxes.clone(), ..Default::default() };
    let prompt = cutout::prompt_of(&dp, mask);
    let multi = cutout::multimask_of(&dp, &prompt);
    (prompt, multi)
}

/// Run a pass (see the module docs): the seed when `p.seed` is set, else the kept bank; then
/// `p.frames` in order, each handed to `done` as it is tracked. `Ok(None)`: a continuation whose
/// bank isn't kept (`miss`). `checkpoint` runs before every frame.
pub fn run(
    g: &dyn Sam2,
    p: &CutoutPropagateParams,
    model: &str,
    banks: &Banks,
    mask_input: Option<Vec<f32>>,
    checkpoint: &dyn Fn() -> Result<(), JobError>,
    fetch: &mut Fetch<'_>,
    done: &mut dyn FnMut(Tracked<'_>) -> Result<(), JobError>,
) -> Result<Option<usize>, JobError> {
    let sign = if p.direction == CutoutDirection::Backward { -1 } else { 1 };
    let mut bank = match &p.seed {
        Some(seed) => {
            let (prompt, multi) = seed_prompt(p, seed, mask_input);
            if prompt.points.is_empty() && prompt.mask.is_none() {
                return Err(JobError::bad_request("cutoutPropagate's seed needs a point, a box or a mask"));
            }
            let (f, _) = fetch(&seed.frame)?;
            let d = g.decode(&f, &f.top, &prompt, true)?;
            let (mt, pt) = d.pick(multi);
            let mem = g.encode_memory(&f.top, d.mask(mt), d.object_score, true)?;
            let mut b = MemoryBank::new(p.num_frames.map_or(MAX_PTRS, |n| n.max(1) as usize));
            if g.on_processor() {
                b.back = b.back.min(PROCESSOR_BACK);
            }
            b.add_conditioning(0, Memory::new(&mem, d.pointer(pt)));
            Bank { pass: p.pass, model: model.to_string(), seed: seed.frame.index, direction: p.direction, last: 0, bank: b }
        }
        None => match banks.take(p.pass, model) {
            Some(b) if b.direction == p.direction => b,
            Some(b) => {
                banks.put(b);
                return Ok(None);
            }
            None => return Ok(None),
        },
    };
    let mut n = 0;
    for f in &p.frames {
        checkpoint()?;
        let step = f.index.saturating_sub(bank.seed).saturating_mul(sign);
        if step <= bank.last {
            return Err(JobError::bad_request(format!("cutoutPropagate: frame {} doesn't move away from the seed (frame {})", f.index, bank.seed)));
        }
        let (feat, embedded) = fetch(f)?;
        let pix = g.attend(&feat.top, &bank.bank.inputs(step))?;
        let d = g.decode(&feat, &pix, &Prompt::default(), false)?;
        let (mt, pt) = d.pick(sam2::multimask(0));
        let low = d.mask(mt).to_vec();
        let mem = g.encode_memory(&feat.top, &low, d.object_score, false)?;
        bank.bank.add(step, Memory::new(&mem, d.pointer(pt)));
        bank.last = step;
        done(Tracked { frame: f, low, iou: d.iou.get(mt).copied().unwrap_or(0.0), object_score: d.object_score, embedded })?;
        n += 1;
    }
    banks.put(bank);
    Ok(Some(n))
}

/// The worker's graphs of one model: the decoder and the memory graphs loaded, the encoder when
/// a frame first needs it.
struct Loaded<'e> {
    engine: &'e Engine,
    encoder_id: String,
    encoder: OnceLock<Arc<OnnxModel>>,
    decoder: Arc<OnnxModel>,
    memory_encoder: Arc<OnnxModel>,
    memory_attention: Arc<OnnxModel>,
}

impl Sam2 for Loaded<'_> {
    fn on_processor(&self) -> bool {
        !self.engine.device.ort.cuda
    }

    fn encode(&self, image: &[f32]) -> Result<Features, JobError> {
        let enc = match self.encoder.get() {
            Some(e) => e.clone(),
            None => {
                let e = onnx::load_with(self.engine, &self.encoder_id, onnx::FRAME_ARENA)?;
                let _ = self.encoder.set(e.clone());
                e
            }
        };
        sam2::encode_with(&enc, image)
    }

    fn decode(&self, f: &Features, pix_feat: &[f32], prompt: &Prompt, first: bool) -> Result<Decoded, JobError> {
        sam2::decode_with(&self.decoder, f, pix_feat, prompt, first)
    }

    fn encode_memory(&self, features: &[f32], mask: &[f32], object_score: f32, binarize: bool) -> Result<Vec<f32>, JobError> {
        sam2::encode_memory_with(&self.memory_encoder, features, mask, object_score, binarize)
    }

    fn attend(&self, features: &[f32], m: &MemoryInputs) -> Result<Vec<f32>, JobError> {
        sam2::attend_with(&self.memory_attention, features, m)
    }
}

/// A frame's features for the worker (see [`CutoutFrameIn`]).
fn features(engine: &Engine, g: &dyn Sam2, model: &str, f: &CutoutFrameIn, (w, h): (u32, u32)) -> Result<(Arc<Features>, bool), JobError> {
    let sent = f.frame.as_deref().filter(|s| !s.trim().is_empty());
    // A frame sent as its pixels is encoded: the host sends them only when
    // it keeps no embedding of the frame, e.g. the one made here before was of a frame read
    // without a failed AI step, which the kept copy under the same key still is.
    if sent.is_none()
        && let Some(k) = f.key
        && let Some(x) = engine.vision.cutout.get(k, model)
    {
        return Ok((x, false));
    }
    let (x, embedded) = match sent {
        None => {
            if f.embedding.trim().is_empty() || f.high_res.trim().is_empty() {
                return Err(JobError::bad_request(format!("cutoutPropagate: frame {} has no frame file, embedding or kept key", f.index)));
            }
            let top = read_f32(&f.embedding, EMBEDDING_VALUES)?;
            let mut high = read_f32(&f.high_res, HIGH_RES_VALUES)?;
            let high_res_1 = high.split_off(32 * 256 * 256);
            (Features { top, high_res_0: high, high_res_1 }, false)
        }
        Some(path) => {
            let frame = onnx::read_frame(Path::new(path), w as usize, h as usize, 3)?;
            let x = g.encode(&cutout::encoder_input(&frame, (w as usize, h as usize)))?;
            if !f.embedding.trim().is_empty() && !f.high_res.trim().is_empty() {
                write_f32(&f.embedding, &x.top)?;
                let high: Vec<f32> = x.high_res_0.iter().chain(&x.high_res_1).copied().collect();
                write_f32(&f.high_res, &high)?;
            }
            (x, true)
        }
    };
    let x = Arc::new(x);
    if let Some(k) = f.key {
        engine.vision.cutout.put(k, model, x.clone());
    }
    Ok((x, embedded))
}

/// `cutoutPropagate`: see the module docs.
pub fn propagate(engine: &Engine, job: &Job, p: &CutoutPropagateParams) -> Result<CutoutPropagateReply, JobError> {
    let t0 = Instant::now();
    let model = model_of(p.model.as_deref())?;
    check_size(p.width, p.height)?;
    if p.frames.iter().any(|f| f.mask.trim().is_empty()) {
        return Err(JobError::bad_request("cutoutPropagate needs a mask file for every frame"));
    }
    if p.seed.is_none() && !engine.vision.cutout_banks.has(p.pass, model) {
        return Ok(CutoutPropagateReply { miss: true, model: model.into(), ..CutoutPropagateReply::default() });
    }
    let mask_input = match p.seed.as_ref().and_then(|s| s.mask_input.as_deref()) {
        Some(m) => Some(read_f32(m, (CUTOUT_LOW_SIDE * CUTOUT_LOW_SIDE) as usize)?),
        None => None,
    };
    let (enc, dec) = cutout::graph_ids(model);
    let (menc, matt) = memory_ids(model);
    let g = Loaded {
        engine,
        encoder_id: enc,
        encoder: OnceLock::new(),
        decoder: onnx::load_with(engine, &dec, onnx::FRAME_ARENA)?,
        memory_encoder: onnx::load_with(engine, &menc, onnx::FRAME_ARENA)?,
        // The memory attention's shapes change every frame; without shrinking, its arena grows by GBs.
        memory_attention: onnx::load_with(engine, &matt, onnx::FRAME_ARENA)?,
    };
    let provider = g.memory_attention.provider;
    let (mw, mh) = mask_size(p.width, p.height);
    let total = p.frames.len().max(1) as f64;
    let mut frames = vec![];
    let ran = run(
        &g,
        p,
        model,
        &engine.vision.cutout_banks,
        mask_input,
        &|| job.checkpoint(),
        &mut |f| features(engine, &g, model, f, (p.width, p.height)),
        &mut |t| {
            std::fs::write(Path::new(&t.frame.mask), cutout::mask_bytes(&t.low, (mw as usize, mh as usize)))
                .map_err(|e| JobError::internal(format!("{}: {e}", t.frame.mask)))?;
            let out = CutoutFrameOut {
                index: t.frame.index,
                mask: t.frame.mask.clone(),
                mask_width: mw,
                mask_height: mh,
                iou: t.iou,
                occluded: t.object_score <= 0.0,
                embedded: t.embedded,
            };
            job.progress_cutout((frames.len() + 1) as f64 / total, "Propagating", out.clone());
            frames.push(out);
            Ok(())
        },
    )?;
    Ok(CutoutPropagateReply { frames, miss: ran.is_none(), model: matt_id(model), provider: provider.into(), ms: t0.elapsed().as_secs_f64() * 1000.0 })
}

fn matt_id(model: &str) -> String {
    memory_ids(model).1
}

#[cfg(test)]
#[path = "tests_cutout_prop.rs"]
mod tests;
