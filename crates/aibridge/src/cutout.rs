//! Remove Background over the ML worker: `cutoutEmbed` / `cutoutDecode`
//! (`effectcraft_ml_protocol::cutout`) as [`MlHost`] calls, and the installed processor as the
//! renderer's [`CutoutModel`] (`render::cutout_store`, which keeps the embeddings and masks).
//!
//! The frame sent is the layer's source frame at full resolution (`source_pixels`), straight RGB
//! float16, so an embedding never depends on the preview resolution. A click on the frame under
//! the playhead goes in the worker's `viewer` class, other work as `user`.
//!
//! `cutoutPropagate` ([`MlHost::cutout_propagate`]): a propagation pass in chunks,
//! each tracked frame's mask handed back as its `progress` event arrives.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use effectcraft_ml_protocol::{
    CUTOUT_LOW_SIDE, Command, CutoutDecodeParams, CutoutDecodeReply, CutoutEmbedParams, CutoutEmbedReply, CutoutPoint, EMBEDDING_VALUES, ErrorKind,
    HIGH_RES_VALUES, exchange,
};
use effectcraft_ml_protocol::{CutoutDirection, CutoutFrameIn, CutoutFrameOut, CutoutPropagateParams, CutoutPropagateReply, CutoutSeed};
use effectcraft_ml_protocol::{MatteRefineParams, MatteRefineReply};
use effectcraft_raster::Image;
use effectcraft_render::ai::RANK_VIEWER;
use effectcraft_render::cutout_model::{CutoutModel, Decode, Decoded};
use effectcraft_render::cutout_prop::{PassClass, PassError, PassFrame, PassReq, PassSource};
use effectcraft_render::cutout_store::Embedding;

use crate::pixels;
use crate::sched::{Class, Sched};
use crate::worker::{MlError, MlHost};

/// The longest silence a cutout request accepts (the first may start the worker and load SAM 2.1).
pub const CUTOUT_TIMEOUT: Duration = Duration::from_secs(180);

static NEXT: AtomicU64 = AtomicU64::new(0);

fn sched(viewer: bool) -> Sched {
    if viewer { Sched { class: Class::Viewer, rank: RANK_VIEWER, label: "Remove Background".into() } } else { Sched::user("Remove Background") }
}

fn message(e: MlError) -> String {
    match e {
        MlError::Failed { kind: ErrorKind::MissingModel, message } => format!("{message} (install the SAM 2.1 exports: Help > AI Add-ons)"),
        e => e.to_string(),
    }
}

fn floats(path: &std::path::Path, n: usize) -> Result<Vec<f32>, String> {
    let b = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if b.len() != n * 4 {
        return Err(format!("{}: {} bytes, expected {n} float32 values", path.display(), b.len()));
    }
    Ok(b.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect())
}

fn write_floats(path: &std::path::Path, v: &[f32]) -> Result<(), String> {
    let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    exchange::write(path, &bytes).map_err(|e| format!("{}: {e}", path.display()))
}

impl MlHost {
    /// SAM 2.1's image encoder on `frame` (model `model`), kept in the worker by
    /// `key` for the decodes that follow. Never on the UI thread.
    pub fn cutout_embed(&self, model: &str, frame: &Image, key: u64, viewer: bool) -> Result<Embedding, String> {
        if frame.width == 0 || frame.height == 0 {
            return Err("an empty frame".into());
        }
        if let Some(p) = self.problem() {
            return Err(p);
        }
        let dir = self.scratch_dir()?;
        let tag = format!("{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed));
        let (fin, emb, high) = (dir.join(format!("cut-in-{tag}.bin")), dir.join(format!("cut-emb-{tag}.bin")), dir.join(format!("cut-high-{tag}.bin")));
        let result = (|| {
            exchange::write(&fin, &pixels::encode(frame, 3)).map_err(|e| format!("{}: {e}", fin.display()))?;
            let cmd = Command::CutoutEmbed(CutoutEmbedParams {
                model: Some(model.into()),
                width: frame.width,
                height: frame.height,
                frame: fin.display().to_string(),
                embedding: emb.display().to_string(),
                high_res: high.display().to_string(),
                key: Some(key),
                size: None,
            });
            let _: CutoutEmbedReply = self
                .call_sched(&cmd, &sched(viewer), &mut |_| true, CUTOUT_TIMEOUT)
                .map_err(message)?
                .decode()
                .map_err(|e| format!("unexpected answer from the ML worker: {e}"))?;
            let top = floats(&emb, EMBEDDING_VALUES)?;
            let mut h = floats(&high, HIGH_RES_VALUES)?;
            let high_res_1 = h.split_off(32 * 256 * 256);
            Ok(Embedding { top, high_res_0: h, high_res_1 })
        })();
        for f in [&fin, &emb, &high] {
            let _ = std::fs::remove_file(f);
        }
        result
    }

    /// SAM 2.1's mask decoder on the embedding kept as `key` (sent along when
    /// the worker no longer holds it), for a `size` frame.
    pub fn cutout_decode(&self, model: &str, emb: &Embedding, key: u64, size: (u32, u32), d: &Decode, viewer: bool) -> Result<Decoded, String> {
        if let Some(p) = self.problem() {
            return Err(p);
        }
        let dir = self.scratch_dir()?;
        let tag = format!("{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed));
        let (mask, logits, prior, ef, hf) = (
            dir.join(format!("cut-mask-{tag}.bin")),
            dir.join(format!("cut-logits-{tag}.bin")),
            dir.join(format!("cut-prior-{tag}.bin")),
            dir.join(format!("cut-emb-{tag}.bin")),
            dir.join(format!("cut-high-{tag}.bin")),
        );
        let result = (|| {
            let mask_input = match &d.mask_input {
                Some(m) if m.len() == (CUTOUT_LOW_SIDE * CUTOUT_LOW_SIDE) as usize => {
                    write_floats(&prior, m)?;
                    Some(prior.display().to_string())
                }
                _ => None,
            };
            let mut p = CutoutDecodeParams {
                model: Some(model.into()),
                width: size.0,
                height: size.1,
                key: Some(key),
                embedding: None,
                high_res: None,
                points: d.points.iter().map(|q| CutoutPoint { x: q.x, y: q.y, positive: q.positive }).collect(),
                boxes: d.boxes.clone(),
                mask_input,
                multimask: d.multimask,
                mask: mask.display().to_string(),
                logits: logits.display().to_string(),
            };
            let ask = |p: &CutoutDecodeParams| -> Result<CutoutDecodeReply, String> {
                self.call_sched(&Command::CutoutDecode(p.clone()), &sched(viewer), &mut |_| true, CUTOUT_TIMEOUT)
                    .map_err(message)?
                    .decode()
                    .map_err(|e| format!("unexpected answer from the ML worker: {e}"))
            };
            let mut r = ask(&p)?;
            if r.miss {
                // The worker no longer holds the embedding: send it.
                write_floats(&ef, &emb.top)?;
                write_floats(&hf, &emb.high_res_0.iter().chain(&emb.high_res_1).copied().collect::<Vec<f32>>())?;
                p.embedding = Some(ef.display().to_string());
                p.high_res = Some(hf.display().to_string());
                r = ask(&p)?;
                if r.miss {
                    return Err("the ML worker didn't take the embedding".into());
                }
            }
            let (w, h) = (r.mask_width as usize, r.mask_height as usize);
            let bytes = std::fs::read(&mask).map_err(|e| format!("{}: {e}", mask.display()))?;
            if bytes.len() != w * h || w == 0 {
                return Err(format!("{}: not a {w}×{h} mask", mask.display()));
            }
            let low = floats(&logits, (CUTOUT_LOW_SIDE * CUTOUT_LOW_SIDE) as usize)?;
            Ok(Decoded {
                mask: effectcraft_effects::autocutout::Mask { w, h, matte: bytes, refine: vec![0; w * h], ..Default::default() },
                logits: low,
                iou: r.iou,
            })
        })();
        for f in [&mask, &logits, &prior, &ef, &hf] {
            let _ = std::fs::remove_file(f);
        }
        result
    }
}

// ---------------------------------------------------------------- propagation

/// Frames a `cutoutPropagate` request carries (the worker keeps the pass's memory between them).
pub const PROPAGATE_CHUNK: usize = 8;

/// How often a pass starts again from its seed after the worker lost it (a restart, B32).
const PROPAGATE_RESTARTS: usize = 2;

fn pass_error(e: MlError) -> PassError {
    match e {
        MlError::Cancelled => PassError::Cancelled,
        // The memory graphs aren't installed: the fallback carries the mask.
        MlError::Failed { kind: ErrorKind::MissingModel, message } if message.contains("memory") => PassError::Unsupported(message),
        e => PassError::Failed(message(e)),
    }
}

/// A request's files (removed when dropped).
struct Files(Vec<std::path::PathBuf>);

impl Drop for Files {
    fn drop(&mut self) {
        for f in &self.0 {
            let _ = std::fs::remove_file(f);
        }
    }
}

impl MlHost {
    /// Carry `pass` through its frames with SAM 2.1's memory (`cutoutPropagate`),
    /// [`PROPAGATE_CHUNK`] frames a request, each tracked frame handed to `out` as its `progress`
    /// event arrives (`false` cancels). A frame whose embedding is cached goes as its files,
    /// else as its pixels (the worker writes the embedding back: it comes with the frame). A
    /// continuation the worker no longer holds starts the pass again from its seed, on the
    /// embeddings cached meanwhile.
    pub fn cutout_propagate(&self, pass: &PassReq, src: &PassSource, out: &mut dyn FnMut(PassFrame) -> bool) -> Result<(), PassError> {
        if let Some(p) = self.problem() {
            return Err(PassError::Failed(p));
        }
        let dir = self.scratch_dir().map_err(PassError::Failed)?;
        let sched = match pass.class {
            PassClass::User => Sched::user("Remove Background"),
            PassClass::Export => Sched { class: Class::Export, rank: effectcraft_render::ai::RANK_UNTAGGED, label: "Remove Background".into() },
        };
        let (w, h) = pass.size;
        // The worker's bank of this call: the same pass run by two jobs at
        // once (the editor's and an export's pre-stage, nested at a checkpoint) never continues
        // the other's memory ("doesn't move away from the seed").
        let bank = pass.key.rotate_left(29) ^ NEXT.fetch_add(1, Ordering::Relaxed).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let mut done = std::collections::HashSet::new();
        let mut restarts = 0;
        let mut start = 0usize;
        while start < pass.frames.len() {
            if (src.cancel)() {
                return Err(PassError::Cancelled);
            }
            let mut files = Files(vec![]);
            let frame_in = |index: i64, files: &mut Files| -> Result<CutoutFrameIn, PassError> {
                let tag = format!("{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed));
                let (emb, high, mask) =
                    (dir.join(format!("prop-emb-{tag}.bin")), dir.join(format!("prop-high-{tag}.bin")), dir.join(format!("prop-mask-{tag}.bin")));
                files.0.extend([emb.clone(), high.clone(), mask.clone()]);
                let key = Some(effectcraft_render::cutout_model::embedding_key(pass.stamp, index, pass.model));
                let frame = match (src.embedding)(index) {
                    Some(e) => {
                        write_floats(&emb, &e.top).map_err(PassError::Failed)?;
                        write_floats(&high, &e.high_res_0.iter().chain(&e.high_res_1).copied().collect::<Vec<f32>>()).map_err(PassError::Failed)?;
                        None
                    }
                    None => {
                        let img = (src.pixels)(index).ok_or_else(|| PassError::Failed(format!("source frame {index} couldn't be read")))?;
                        if img.width != w || img.height != h {
                            return Err(PassError::Failed(format!("source frame {index} is {}×{}, not {w}×{h}", img.width, img.height)));
                        }
                        let fin = dir.join(format!("prop-in-{tag}.bin"));
                        files.0.push(fin.clone());
                        exchange::write(&fin, &pixels::encode(&img, 3)).map_err(|e| PassError::Failed(format!("{}: {e}", fin.display())))?;
                        Some(fin.display().to_string())
                    }
                };
                Ok(CutoutFrameIn {
                    index,
                    key,
                    frame,
                    embedding: emb.display().to_string(),
                    high_res: high.display().to_string(),
                    mask: mask.display().to_string(),
                })
            };
            let seed = if start == 0 {
                let mut f = frame_in(pass.seed, &mut files)?;
                f.mask.clear();
                let mask_input = match &pass.prompt.mask_input {
                    Some(m) if m.len() == (CUTOUT_LOW_SIDE * CUTOUT_LOW_SIDE) as usize => {
                        let prior = dir.join(format!("prop-prior-{}-{}.bin", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
                        files.0.push(prior.clone());
                        write_floats(&prior, m).map_err(PassError::Failed)?;
                        Some(prior.display().to_string())
                    }
                    _ => None,
                };
                Some(CutoutSeed {
                    frame: f,
                    points: pass.prompt.points.iter().map(|q| CutoutPoint { x: q.x, y: q.y, positive: q.positive }).collect(),
                    boxes: pass.prompt.boxes.clone(),
                    mask_input,
                })
            } else {
                None
            };
            let end = (start + PROPAGATE_CHUNK).min(pass.frames.len());
            let mut frames = vec![];
            for f in pass.frames.get(start..end).unwrap_or_default() {
                frames.push(frame_in(*f, &mut files)?);
            }
            let cmd = Command::CutoutPropagate(CutoutPropagateParams {
                model: Some(pass.model.into()),
                width: w,
                height: h,
                pass: bank,
                direction: if pass.backward { CutoutDirection::Backward } else { CutoutDirection::Forward },
                num_frames: None,
                seed,
                frames: frames.clone(),
            });
            let mut stopped = false;
            // A damaged mask file fails the pass (it isn't a cancel).
            let mut damaged: Option<String> = None;
            let mut deliver = |o: &CutoutFrameOut, done: &mut std::collections::HashSet<i64>, damaged: &mut Option<String>| -> bool {
                if !done.insert(o.index) {
                    return true;
                }
                match read_frame_out(o, &frames) {
                    Ok(f) => out(f),
                    Err(e) => {
                        log::warn!("Remove Background: {e}");
                        *damaged = Some(e);
                        false
                    }
                }
            };
            let r = self.call_sched(
                &cmd,
                &sched,
                &mut |p| match p.and_then(|p| p.cutout.as_ref()) {
                    Some(o) => {
                        let go = deliver(o, &mut done, &mut damaged);
                        stopped |= !go;
                        go
                    }
                    // Queued, or a frame still running: a stop is heard
                    // within one tick (250 ms), not when the next frame arrives.
                    None => {
                        let go = !(src.cancel)();
                        stopped |= !go;
                        go
                    }
                },
                CUTOUT_TIMEOUT,
            );
            if let Some(e) = damaged.take() {
                return Err(PassError::Failed(e));
            }
            if stopped {
                return Err(PassError::Cancelled);
            }
            // The worker died mid-pass (it restarts on the next request): start again from the seed.
            if let Err(MlError::Stopped(why)) = &r
                && restarts < PROPAGATE_RESTARTS
            {
                restarts += 1;
                log::warn!("Remove Background: the ML worker stopped ({why}); starting pass {:x} again from frame {}", pass.key, pass.seed);
                start = 0;
                continue;
            }
            let reply: CutoutPropagateReply =
                r.map_err(pass_error)?.decode().map_err(|e| PassError::Failed(format!("unexpected answer from the ML worker: {e}")))?;
            if reply.miss {
                restarts += 1;
                if restarts > PROPAGATE_RESTARTS {
                    return Err(PassError::Failed("the ML worker keeps losing Remove Background's pass".into()));
                }
                log::info!("Remove Background: the worker lost pass {:x}; starting it again from frame {}", pass.key, pass.seed);
                start = 0;
                continue;
            }
            for o in &reply.frames {
                if !deliver(o, &mut done, &mut damaged) {
                    return Err(damaged.take().map_or(PassError::Cancelled, PassError::Failed));
                }
            }
            drop(files);
            start = end;
        }
        Ok(())
    }
}

/// A streamed frame's mask (and its embedding, when the worker computed it) from its files.
fn read_frame_out(o: &CutoutFrameOut, sent: &[CutoutFrameIn]) -> Result<PassFrame, String> {
    let (w, h) = (o.mask_width as usize, o.mask_height as usize);
    let bytes = std::fs::read(&o.mask).map_err(|e| format!("{}: {e}", o.mask))?;
    if bytes.len() != w * h || w == 0 {
        return Err(format!("{}: not a {w}×{h} mask", o.mask));
    }
    let embedding = match (o.embedded, sent.iter().find(|f| f.index == o.index)) {
        (true, Some(f)) => {
            let top = floats(std::path::Path::new(&f.embedding), EMBEDDING_VALUES)?;
            let mut hr = floats(std::path::Path::new(&f.high_res), HIGH_RES_VALUES)?;
            let high_res_1 = hr.split_off(32 * 256 * 256);
            Some(Embedding { top, high_res_0: hr, high_res_1 })
        }
        _ => None,
    };
    Ok(PassFrame {
        index: o.index,
        mask: effectcraft_effects::autocutout::Mask { w, h, matte: bytes, refine: vec![0; w * h], ..Default::default() },
        iou: o.iou,
        occluded: o.occluded,
        embedding,
    })
}

/// The installed processor makes Remove Background's masks through its worker.
impl CutoutModel for crate::process::Processor {
    fn embed(&self, model: &str, frame: &Image, key: u64, viewer: bool) -> Result<Embedding, String> {
        self.worker()?.cutout_embed(model, frame, key, viewer)
    }

    fn decode(&self, model: &str, emb: &Embedding, key: u64, size: (u32, u32), d: &Decode, viewer: bool) -> Result<Decoded, String> {
        self.worker()?.cutout_decode(model, emb, key, size, d, viewer)
    }

    fn propagate(&self, pass: &PassReq, src: &PassSource, out: &mut dyn FnMut(PassFrame) -> bool) -> Result<(), PassError> {
        self.worker().map_err(PassError::Failed)?.cutout_propagate(pass, src, out)
    }

    // The memory graphs' files are there (no worker started).
    fn can_propagate(&self, model: &str) -> bool {
        crate::runtime::cutout_memory_installed(self.host().runtime(), model)
    }

    // The segments across both cards when that wins (`split`).
    fn split_passes(
        &self,
        weights: &[f64],
        progress: &dyn Fn(f64) -> bool,
        work: &(dyn Fn(std::ops::Range<usize>, &dyn Fn(f64) -> bool) -> Result<(), String> + Sync),
    ) -> Option<Result<(), String>> {
        use crate::split::{SplitKind, plan, run_shares};
        let lease = self.host().router()?.split(SplitKind::Cutout, "Remove Background")?;
        let cuts: Vec<usize> = (1..weights.len()).collect();
        let (p, s) = lease.lanes(0.0);
        let shares = plan(weights, &cuts, p, s, lease.single);
        if shares.len() < 2 {
            return None;
        }
        Some(run_shares(&lease, weights, &shares, progress, &|_, range, tick| work(range, tick)).map(|_| ()))
    }

    // The encoder's and decoder's files are there (Roto Brush 4.0; no worker started).
    fn installed(&self, model: &str) -> bool {
        crate::runtime::cutout_installed(self.host().runtime(), model)
    }

    // The soft edges' matting network.
    fn matte_refine(&self, model: &str, frame: &Image, trimap: &[u8]) -> Result<Vec<u8>, String> {
        self.worker()?.matte_refine(model, frame, trimap)
    }

    fn matte_installed(&self, model: &str) -> bool {
        crate::runtime::matte_installed(self.host().runtime(), model)
    }

    fn matte_release(&self, model: &str) {
        if let Ok(w) = self.worker() {
            w.matte_release(model);
        }
    }
}

impl MlHost {
    /// `matteRefine`: the matting network `model` on `frame` (full resolution, sent
    /// as straight RGB float16) with `trimap` (0 / 128 / 255): the alpha (0-255, the frame's size).
    /// Never on the UI thread.
    pub fn matte_refine(&self, model: &str, frame: &Image, trimap: &[u8]) -> Result<Vec<u8>, String> {
        let n = (frame.width as usize).checked_mul(frame.height as usize).filter(|n| *n > 0).ok_or("an empty frame")?;
        if trimap.len() != n {
            return Err(format!("the trimap isn't {}×{}", frame.width, frame.height));
        }
        if let Some(p) = self.problem() {
            return Err(p);
        }
        let dir = self.scratch_dir()?;
        let tag = format!("{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed));
        let (fin, tri, out) = (dir.join(format!("matte-in-{tag}.bin")), dir.join(format!("matte-tri-{tag}.bin")), dir.join(format!("matte-out-{tag}.bin")));
        let result = (|| {
            exchange::write(&fin, &pixels::encode(frame, 3)).map_err(|e| format!("{}: {e}", fin.display()))?;
            exchange::write(&tri, trimap).map_err(|e| format!("{}: {e}", tri.display()))?;
            let cmd = Command::MatteRefine(MatteRefineParams {
                model: Some(model.into()),
                width: frame.width,
                height: frame.height,
                frame: fin.display().to_string(),
                trimap: tri.display().to_string(),
                alpha: out.display().to_string(),
                tile: None,
            });
            let _: MatteRefineReply = self
                .call_sched(&cmd, &Sched::user("Remove Background edges"), &mut |_| true, CUTOUT_TIMEOUT)
                .map_err(matte_message)?
                .decode()
                .map_err(|e| format!("unexpected answer from the ML worker: {e}"))?;
            let a = std::fs::read(&out).map_err(|e| format!("{}: {e}", out.display()))?;
            if a.len() != n {
                return Err(format!("{}: not a {}×{} alpha", out.display(), frame.width, frame.height));
            }
            Ok(a)
        })();
        for f in [&fin, &tri, &out] {
            let _ = std::fs::remove_file(f);
        }
        result
    }

    /// A refine pass ended: unload the matting network unless pinned (B37).
    /// From a running worker only: none is started to unload from.
    pub fn matte_release(&self, model: &str) {
        let _ = self.unload_models(vec![model.to_string()], Duration::from_secs(10));
    }
}

/// What a failed `matteRefine` says (the worker names the missing file).
fn matte_message(e: MlError) -> String {
    match e {
        MlError::Failed { kind: ErrorKind::MissingModel, message } => message,
        e => e.to_string(),
    }
}

#[cfg(test)]
#[path = "cutout_tests.rs"]
mod tests;
