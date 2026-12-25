//! AI Upscale's temporal upscalers (RealViformer, [`TEMPORAL`]): the frames a
//! frame's result depends on.
//!
//! A temporal upscaler carries a state from frame to frame. So a frame's result depends on a
//! fixed set of frames, and cached results stay valid, the state starts again at **fixed chunk
//! boundaries** (every [`CHUNK`] frames of layer time from the layer's first source frame:
//! [`chunk_start`]) and at **scene cuts**: [`chunk_of`] reads the effect's input at the chunk's
//! earlier frames ([`crate::EffectHost::self_at`], the effects before this one applied) back to
//! the chunk start, stopping after a cut (the AI Engine's scene-cut threshold, else Hold at
//! Cuts' 0.35: [`effectcraft_raster::cuts`]) or a frame of another size or placement.
//!
//! The frames' contents, hashed in order ([`tags_of`]), key the result in AI Upscale's caches and
//! tell the ML worker which carried state a frame needs: a frame in order steps on from the
//! previous one; a seek replays the chunk's earlier frames ([`crate::ai_filters::Restorer::upscale_seq`]).
//! Without a host (or where it can't read other times) a frame is its own chunk: the
//! first-frame step.

use effectcraft_raster::Image;
use effectcraft_raster::cuts::{dissimilarity, signature};

use crate::ai_filters::{Restorer, digest};
use crate::{Buf, EffectCtx};

/// The temporal upscalers (worker model ids).
pub const TEMPORAL: &[&str] = &["realviformer"];

/// Frames per chunk: a seek replays at most `CHUNK − 1` earlier frames.
pub const CHUNK: i64 = 8;

/// Whether upscaler `model` carries a state between frames.
pub fn is_temporal(model: &str) -> bool {
    TEMPORAL.contains(&model)
}

/// The first frame of the chunk holding frame `i` (layer frames), not before `first` (the
/// source's first frame, when known).
pub fn chunk_start(i: i64, first: Option<i64>) -> i64 {
    let s = i.saturating_sub(i.rem_euclid(CHUNK));
    match first {
        Some(f) if f > s && f <= i => f,
        _ => s,
    }
}

/// FNV-1a 64 of `words` (the same in every process and build).
fn fnv(words: &[u64]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for w in words {
        for b in w.to_le_bytes() {
            h = (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

/// The tags of a chunk's frames from their digests: tag `k` names frames `0..=k` in order (never
/// 0, which means "no frame before" to the worker).
pub fn tags_of(digests: &[u64]) -> Vec<u64> {
    let mut prev = 0x2478_u64;
    digests
        .iter()
        .map(|d| {
            prev = fnv(&[prev, *d]).max(1);
            prev
        })
        .collect()
}

/// A frame's chunk: the earlier frames it depends on and the tags of all of them.
#[derive(Clone, Debug, Default)]
pub struct Chunk {
    /// The sequence's name for the worker (the effect instance).
    pub key: String,
    /// The chunk's frames before this one, oldest first.
    pub earlier: Vec<Image>,
    /// One tag per frame, `earlier` first, this frame's last.
    pub tags: Vec<u64>,
}

impl Chunk {
    /// This frame's tag: its result's cache key.
    pub fn tag(&self) -> u64 {
        self.tags.last().copied().unwrap_or(1)
    }
}

/// The chunk of the frame `b` (digest `d`) the effect renders now: see the module docs.
pub fn chunk_of(ctx: &EffectCtx, b: &Buf, d: u64) -> Chunk {
    let fps = ctx.fps();
    let key = format!("ai-upscale-{:08x}-{}", ctx.seed, ctx.env.effect_index);
    let frame = |t: f64| (t * fps).round().clamp(-1e15, 1e15) as i64;
    let i = frame(ctx.time);
    let first = ctx.env.layer_span.map(|(f, _)| (f * fps - 1e-6).ceil().clamp(-1e15, 1e15) as i64);
    let start = chunk_start(i, first);
    let mut earlier: Vec<Image> = Vec::new();
    if let Some(host) = ctx.env.host.filter(|_| start < i) {
        let threshold = host.cut_threshold().filter(|t| t.is_finite() && *t > 0.0).unwrap_or(crate::flow_retime::classic::CUT_GUARD_ON);
        let mut later = signature(&b.img);
        let mut j = i;
        while j > start {
            j -= 1;
            let Some(p) = host.self_at(j as f64 / fps, ctx.env.effect_index) else { break };
            if (p.img.width, p.img.height) != (b.img.width, b.img.height) || p.offset != b.offset || p.scale != b.scale {
                break;
            }
            let sig = signature(&p.img);
            if dissimilarity(&sig, &later) > threshold {
                break;
            }
            later = sig;
            earlier.push(p.img);
        }
        earlier.reverse();
    }
    let mut digests: Vec<u64> = earlier.iter().map(digest).collect();
    digests.push(d);
    Chunk { key, tags: tags_of(&digests), earlier }
}

/// Model `model` upscaling `img` `factor` times through `r`: a temporal model with its chunk, any
/// other the frame alone.
pub fn run(r: &dyn Restorer, model: &str, factor: u8, img: &Image, chunk: Option<&Chunk>) -> Option<Image> {
    match chunk {
        Some(c) => {
            let frames: Vec<&Image> = c.earlier.iter().chain(std::iter::once(img)).collect();
            r.upscale_seq(model, factor, &c.key, &frames, &c.tags)
        }
        None => r.upscale(model, factor, img),
    }
}
