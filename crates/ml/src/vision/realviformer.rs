//! RealViformer ×4 (`upscale`'s `realviformer`): a temporal live-action upscaler
//! with a carried state.
//!
//! The network (MIT, the authors' source at `bd5f88d0`) is forward-only recurrent: each frame's
//! features merge with the previous frame's, warped by SPyNet's flow from the previous frame to
//! this one. The export (`model-export\restore\scripts\export_realviformer.py`) is **one step**:
//! inputs `cur` and `prev` (1×3×H×W, RGB 0..1) and `feat` (1×[`FEAT`]×H×W), outputs `out`
//! (1×3×4H×4W) and `feat_out` (the features the next frame carries), float32, H and W multiples
//! of [`MULTIPLE`] with W ≥ [`MIN_WIDTH`] (SPyNet's five-level pyramid). With zero features and
//! `prev = cur` it is the network's first frame.
//!
//! A request ([`upscale`]):
//! 1. Where the frame's state comes from ([`start_of`]): no `sequence` or `after = 0`: the
//!    first-frame step (a frame alone, playback without neighbours, a chunk or scene start); the
//!    kept state of `sequence.key` when its tag is `after` (the next frame in order); else the
//!    `history` replayed from its first frame; with no history the request is refused (the client
//!    resends with it).
//! 2. The step on the whole frame, or tile by tile at a retry level (the cores of
//!    [`upscale::tile_rects`], each run on its input with [`upscale::TILE_MARGIN`] px of context;
//!    the carried features are cropped and pasted the same way). Each run's input is padded at the
//!    right and bottom by reflection to the sizes the export takes; the features too.
//! 3. The state kept for the key ([`Kept`]: at most [`KEPT`] keys, the oldest goes first): this
//!    frame and its features (float32, 48 planes: ~400 MB at 1080p), tagged `sequence.tag`.
//! 4. The 4× result as 2× (factor 2) averaged over 2 × 2 blocks, alpha resized bilinearly, written
//!    as `upscale` writes.

use std::collections::VecDeque;
use std::path::Path;
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::Instant;

use effectcraft_ml_protocol::{ErrorKind, FrameFormat, UpscaleParams, UpscaleReply, UpscaleSequence};
use half::f16;
use rayon::prelude::*;

use super::onnx::{self, Elem, Layout, OnnxModel, Pad, Planes, View};
use super::upscale::{self, Method, Rect, TILE_MARGIN};
use crate::engine::{Engine, Job, JobError};

/// Channels of the carried features.
pub const FEAT: usize = 48;
/// The export's input sides are multiples of this.
pub const MULTIPLE: usize = 32;
/// The export's narrowest input (SPyNet's coarsest level needs two columns).
pub const MIN_WIDTH: usize = 64;
/// Sequences whose state the worker keeps at once.
pub const KEPT: usize = 2;
/// The method's name ([`upscale::METHODS`]).
pub const NAME: &str = "realviformer";

/// Whether registry id `id` is a RealViformer export (`realviformer-fp32`).
pub fn is_export(id: &str) -> bool {
    id.strip_prefix(NAME).is_some_and(|rest| rest.starts_with('-'))
}

/// One sequence's carried state.
#[derive(Clone, Debug, PartialEq)]
pub struct Carried {
    pub key: String,
    /// The export that made it (another model's state is never used).
    pub model: String,
    /// The tag of the frames it has seen (the request's `sequence.tag`).
    pub tag: u64,
    /// The frame's width, height and channels.
    pub size: (usize, usize, usize),
    /// The last frame (`w × h × c` float16, as read).
    pub prev: Vec<f16>,
    /// Its features: [`FEAT`] planes of `w × h`.
    pub feat: Vec<f32>,
}

/// The kept states, oldest first.
#[derive(Default)]
pub struct Kept(Mutex<VecDeque<Carried>>);

impl Kept {
    fn lock(&self) -> MutexGuard<'_, VecDeque<Carried>> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Key `key`'s state when it is model `model`'s at `size` with tag `tag`; the key's entry
    /// leaves either way (the step that follows keeps a new one).
    pub fn take(&self, key: &str, model: &str, size: (usize, usize, usize), tag: u64) -> Option<Carried> {
        let mut q = self.lock();
        let i = q.iter().position(|c| c.key == key)?;
        let c = q.remove(i)?;
        (c.model == model && c.size == size && c.tag == tag).then_some(c)
    }

    /// Keep `c` (replacing its key's entry), dropping the oldest beyond [`KEPT`].
    pub fn put(&self, c: Carried) {
        let mut q = self.lock();
        q.retain(|k| k.key != c.key);
        q.push_back(c);
        while q.len() > KEPT {
            q.pop_front();
        }
    }

    /// The kept keys, oldest first.
    pub fn keys(&self) -> Vec<String> {
        self.lock().iter().map(|c| c.key.clone()).collect()
    }

    /// Forget every state.
    pub fn clear(&self) {
        self.lock().clear();
    }
}

/// Where a frame's state comes from.
#[derive(Debug, PartialEq)]
pub enum Start<'a> {
    /// The first-frame step (no carried state).
    Fresh,
    /// The kept state of the sequence.
    Kept(Carried),
    /// These input files replayed first (from the first-frame step).
    Replay(&'a [String]),
}

/// Where the frame of a request with `seq` starts from (export `model`, frames `size`), taking
/// the key's kept state when it is `after`'s; an error when it isn't and there is no history.
pub fn start_of<'a>(kept: &Kept, seq: Option<&'a UpscaleSequence>, model: &str, size: (usize, usize, usize)) -> Result<Start<'a>, JobError> {
    let Some(s) = seq.filter(|s| s.after != 0) else { return Ok(Start::Fresh) };
    if let Some(c) = kept.take(&s.key, model, size, s.after) {
        return Ok(Start::Kept(c));
    }
    if s.history.is_empty() {
        return Err(JobError::bad_request(format!(
            "{NAME}: the carried state of \"{}\" is not kept here (a new worker, another sequence ran, or a seek); resend with its history",
            s.key
        )));
    }
    Ok(Start::Replay(&s.history))
}

/// The index `i` of a padded row or column mapped into `0..n` (mirrored, no repeated edge).
fn reflect(i: usize, n: usize) -> usize {
    if n <= 1 {
        return 0;
    }
    let period = 2 * (n - 1);
    let m = i % period;
    if m < n { m } else { period - m }
}

/// The export's input size for a `w × h` frame or tile.
pub fn padded((w, h): (usize, usize)) -> (usize, usize) {
    (onnx::pad_to(w, MULTIPLE).max(MIN_WIDTH), onnx::pad_to(h, MULTIPLE).max(MULTIPLE))
}

/// Rectangle `r` of `planes` planes of `w` wide planar data, padded by reflection to `pw × ph`.
pub fn crop_planes(src: &[f32], planes: usize, (w, h): (usize, usize), r: Rect, (pw, ph): (usize, usize)) -> Vec<f32> {
    let mut out = vec![0f32; planes.saturating_mul(pw).saturating_mul(ph)];
    out.par_chunks_mut(pw.max(1)).enumerate().for_each(|(row, o)| {
        let (p, y) = (row / ph.max(1), row % ph.max(1));
        let sy = r.y.saturating_add(reflect(y, r.h)).min(h.saturating_sub(1));
        let base = p.saturating_mul(h).saturating_add(sy).saturating_mul(w);
        for (x, v) in o.iter_mut().enumerate() {
            let sx = r.x.saturating_add(reflect(x, r.w)).min(w.saturating_sub(1));
            *v = src.get(base.saturating_add(sx)).copied().unwrap_or(0.0);
        }
    });
    out
}

/// The `size` at `at` of `planes` planes of a `pw × ph` tensor into `dst` (`w` wide, planar) at
/// `to`.
fn paste_planes(
    dst: &mut [f32],
    (w, h): (usize, usize),
    src: &[f32],
    planes: usize,
    (pw, ph): (usize, usize),
    at: (usize, usize),
    to: (usize, usize),
    size: (usize, usize),
) {
    for p in 0..planes {
        for y in 0..size.1 {
            let from = (p * ph + at.1 + y) * pw + at.0;
            let into = (p * h + to.1 + y) * w + to.0;
            if let (Some(s), Some(d)) = (src.get(from..from + size.0), dst.get_mut(into..into + size.0)) {
                d.copy_from_slice(s);
            }
        }
    }
}

/// What one step made of a `w × h` frame: the 4× colour (`4w × 4h × 3` float16, clamped at 0),
/// the features it carries on, and the tiles it ran in.
pub struct Stepped {
    pub out: Vec<f16>,
    pub feat: Vec<f32>,
    pub tiles: usize,
}

/// One step of `model` on `frame` (`w × h × c`) after `prev` with features `feat`: the whole
/// frame, or in tiles of `tile` px. A cancel stops between tiles; an out-of-memory unloads the
/// model before answering `oom`.
#[allow(clippy::too_many_arguments)]
pub fn step(
    engine: &Engine,
    job: &Job,
    model: &OnnxModel,
    frame: &[f16],
    prev: &[f16],
    feat: &[f32],
    (w, h, c): (usize, usize, usize),
    tile: Option<usize>,
) -> Result<Stepped, JobError> {
    let rects = match tile {
        Some(t) => upscale::tile_rects((w, h), t, TILE_MARGIN),
        None => upscale::tile_rects((w, h), usize::MAX, 0),
    };
    let (ow, oh) = (w * 4, h * 4);
    let mut out = vec![f16::ZERO; ow.saturating_mul(oh).saturating_mul(3)];
    let mut next = vec![0f32; FEAT.saturating_mul(w).saturating_mul(h)];
    let n = rects.len().max(1);
    for (i, t) in rects.iter().enumerate() {
        job.check()?;
        if n > 1 {
            job.progress(i as f64 / n as f64, "Upscaling");
        }
        let r = t.input;
        let (pw, ph) = padded((r.w, r.h));
        let tensor =
            |f: &[f16]| match onnx::to_tensor(&upscale::crop_frame(f, (w, c), r), (r.w, r.h, c), &[0, 1, 2], (pw, ph), Pad::Reflect, Elem::F32, Layout::Nchw) {
                Planes::F32(v) => v,
                Planes::F16(v) => v.iter().map(|x| x.to_f32()).collect(),
            };
        let (cur, before) = (tensor(frame), tensor(prev));
        let carried = crop_planes(feat, FEAT, (w, h), r, (pw, ph));
        if !model.seen((ph, pw)) {
            log::info!("{}: first run at {pw}×{ph} (picks the convolution algorithms)", model.id);
        }
        let img = vec![1, 3, ph, pw];
        let ran = model
            .run_outputs(&[("cur", cur.as_slice(), img.clone()), ("prev", before.as_slice(), img), ("feat", carried.as_slice(), vec![1, FEAT, ph, pw])], &[]);
        let outs = match ran {
            Ok(o) => o,
            Err(JobError::Failed(ErrorKind::Oom, msg)) => {
                engine.unload(Some(std::slice::from_ref(&model.id)));
                return Err(JobError::Failed(ErrorKind::Oom, msg));
            }
            Err(e) => return Err(e),
        };
        let get = |name: &str| outs.iter().find(|(n, _, _)| n == name);
        let (Some((_, so, vo)), Some((_, sf, vf))) = (get("out"), get("feat_out")) else {
            return Err(JobError::internal(format!("{}: the step has no out / feat_out output", model.id)));
        };
        if so.as_slice() != [1, 3, ph * 4, pw * 4] || sf.as_slice() != [1, FEAT, ph, pw] {
            return Err(JobError::internal(format!("{}: unexpected outputs {so:?} / {sf:?} for a {pw}×{ph} input", model.id)));
        }
        let at = (t.core.x.saturating_sub(r.x), t.core.y.saturating_sub(r.y));
        let size = (t.core.w, t.core.h);
        let part = upscale::core_of(View::F32(vo), Layout::Nchw, 3, (pw * 4, ph * 4), (at.0 * 4, at.1 * 4), (size.0 * 4, size.1 * 4));
        upscale::paste(&mut out, ow, &part, (t.core.x * 4, t.core.y * 4), (size.0 * 4, size.1 * 4));
        paste_planes(&mut next, (w, h), vf, FEAT, (pw, ph), at, (t.core.x, t.core.y), size);
    }
    Ok(Stepped { out, feat: next, tiles: rects.len() })
}

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.0
}

/// `upscale` of RealViformer (method `m`, export `id`; `p` checked by [`upscale::upscale`]): see
/// the module docs. A request that fails (out of memory before a retry in tiles, a cancel) leaves
/// the kept state it started from in place.
pub fn upscale(engine: &Engine, job: &Job, p: &UpscaleParams, m: &Method, id: &str) -> Result<UpscaleReply, JobError> {
    let size = (p.width as usize, p.height as usize, p.channels as usize);
    let kept = &engine.vision.realviformer;
    // 1. The state (before anything loads: a refused request costs nothing).
    let (held, history) = match start_of(kept, p.sequence.as_ref(), id, size)? {
        Start::Fresh => (None, None),
        Start::Kept(k) => (Some(k), None),
        Start::Replay(files) => (None, Some(files)),
    };
    match run(engine, job, p, m, id, held.as_ref(), history) {
        Ok((reply, frame, feat)) => {
            // 3. The state kept.
            if let Some(q) = &p.sequence {
                kept.put(Carried { key: q.key.clone(), model: id.to_string(), tag: q.tag, size, prev: frame, feat });
            }
            Ok(reply)
        }
        Err(e) => {
            if let Some(k) = held {
                kept.put(k);
            }
            Err(e)
        }
    }
}

/// [`upscale`] from `held` (the kept state) or after replaying `history` (neither: the first
/// frame): the reply, the frame and its features.
#[allow(clippy::type_complexity)]
fn run(
    engine: &Engine,
    job: &Job,
    p: &UpscaleParams,
    m: &Method,
    id: &str,
    held: Option<&Carried>,
    history: Option<&[String]>,
) -> Result<(UpscaleReply, Vec<f16>, Vec<f32>), JobError> {
    let t0 = Instant::now();
    let (w, h, c) = (p.width as usize, p.height as usize, p.channels as usize);
    let size = (w, h, c);
    let tr = Instant::now();
    let frame = onnx::read_frame(Path::new(&p.input), w, h, c)?;
    let mut read_ms = ms(tr);
    job.check()?;
    let tn = Instant::now();
    let model = onnx::load_with(engine, id, upscale::tuning(engine, id))?;
    let tile = upscale::tile_of(job.level(), m);
    let zeros = || vec![0f32; FEAT.saturating_mul(w).saturating_mul(h)];
    let mut replayed = 0u32;
    let mut tiles = 1usize;
    let mut replay: Option<(Vec<f16>, Vec<f32>)> = None;
    for (i, f) in history.unwrap_or_default().iter().enumerate() {
        job.check()?;
        job.progress(i as f64 / (history.map_or(0, <[String]>::len) + 1) as f64, "Catching up on earlier frames");
        let tr = Instant::now();
        let past = onnx::read_frame(Path::new(f), w, h, c)?;
        read_ms += ms(tr);
        let (pv, ft) = replay.take().unwrap_or_else(|| (past.clone(), zeros()));
        let s = step(engine, job, &model, &past, &pv, &ft, size, tile)?;
        tiles = tiles.max(s.tiles);
        replay = Some((past, s.feat));
        replayed += 1;
    }
    // 2. The step.
    let fresh = held.is_none() && replay.is_none();
    let first = fresh.then(zeros);
    let (prev, feat): (&[f16], &[f32]) = match (held, &replay, &first) {
        (Some(k), _, _) => (&k.prev, &k.feat),
        (None, Some((pv, ft)), _) => (pv, ft),
        (None, None, Some(z)) => (&frame, z),
        (None, None, None) => return Err(JobError::internal("no state to step from")),
    };
    let s = step(engine, job, &model, &frame, prev, feat, size, tile)?;
    drop((replay, first));
    tiles = tiles.max(s.tiles);
    let (ow, oh) = (w * usize::from(p.factor), h * usize::from(p.factor));
    let alpha = (c == 4).then(|| upscale::resize_alpha(&frame, (w, h), (ow, oh)));
    // 4. The asked size.
    let shrink = upscale::shrink_of(m.native, 1, p.factor);
    let small = (shrink > 1).then(|| upscale::shrink_frame(&s.out, (w * 4, h * 4), shrink));
    let img = small.as_deref().unwrap_or(&s.out);
    let run_ms = ms(tn);
    let tw = Instant::now();
    match p.format {
        FrameFormat::U16 => onnx::write_frame_u16(Path::new(&p.out), &upscale::to_u16(View::F16(img), Layout::Nhwc, 3, (ow, oh), (ow, oh), alpha.as_deref()))?,
        FrameFormat::F16 => onnx::write_frame(Path::new(&p.out), &upscale::to_f16(View::F16(img), Layout::Nhwc, 3, (ow, oh), (ow, oh), alpha.as_deref()))?,
    }
    let write_ms = ms(tw);
    let reply = UpscaleReply {
        output: p.out.clone(),
        width: ow as u32,
        height: oh as u32,
        channels: c as u8,
        format: p.format,
        model: id.to_string(),
        passes: 1,
        tiles: u32::try_from(tiles).unwrap_or(u32::MAX),
        provider: model.provider.into(),
        ms: ms(t0),
        read_ms,
        run_ms,
        write_ms,
        replayed,
    };
    Ok((reply, frame, s.feat))
}
