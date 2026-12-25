//! The frame analyser over the ML worker ([`effectcraft_render::ai::FrameAnalyser`]):
//! scene-change probabilities (`cuts`, Edit ▸ Clean Up ▸ Auto Clip's accurate method) and optical
//! flow duplicates (`dedup`, Remove Dead Frames ▸ FlowNetS).
//!
//! Background jobs call it (never the UI thread). Frames go to the worker packed in one file per
//! request ([`effectcraft_ml_protocol::CutsParams`]) in the folder the app and the worker share;
//! runs longer than [`CHUNK`] frames are sent in chunks (consecutive chunks share a frame, so every
//! pair is scored once). Every wait is bounded by the longest silence accepted
//! ([`FIRST_TIMEOUT`] for the first request: the worker may start and load the model), and the
//! job's cancel stops the request.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use effectcraft_ml_protocol::{Command, CutsParams, CutsReply, DedupParams, DedupReply, ErrorKind, exchange};
use effectcraft_raster::Image;
use effectcraft_render::ai::{FrameAnalyser, set_analyser};

use crate::pixels;
use crate::sched::Sched;
use crate::worker::{MlError, MlHost};

/// Frames per request.
pub const CHUNK: usize = 64;
/// The longest silence accepted for the first request (the worker starts, the model loads).
pub const FIRST_TIMEOUT: Duration = Duration::from_secs(180);
/// Later requests (the worker reports progress per pair).
pub const TIMEOUT: Duration = Duration::from_secs(60);

static NEXT: AtomicU64 = AtomicU64::new(0);

/// Install the analyser for every caller in the process (over the process-wide worker host).
pub fn install() {
    set_analyser(Some(Arc::new(Analyser { host: None })));
}

pub fn uninstall() {
    set_analyser(None);
}

/// The analyser.
pub struct Analyser {
    /// `None`: the process-wide worker host.
    pub host: Option<Arc<MlHost>>,
}

fn message(e: MlError) -> String {
    match e {
        MlError::Failed { kind: ErrorKind::MissingModel, message } => format!("{message} (Help ▸ AI Add-ons)"),
        e => e.to_string(),
    }
}

impl Analyser {
    fn host(&self) -> Result<Arc<MlHost>, String> {
        let host = match &self.host {
            Some(h) => h.clone(),
            None => MlHost::global().unwrap_or_else(|| MlHost::ensure_installed(None)),
        };
        match host.problem() {
            Some(p) => Err(p),
            None => Ok(host),
        }
    }

    /// `frames` (all the same size) packed into one exchange file; its path and the size.
    fn pack(&self, host: &MlHost, tag: &str, frames: &[&Image]) -> Result<(std::path::PathBuf, u32, u32), String> {
        let first = frames.first().ok_or("no frames")?;
        let (w, h) = (first.width, first.height);
        if frames.iter().any(|f| f.width != w || f.height != h) {
            return Err("the frames differ in size".into());
        }
        let dir = host.scratch_dir()?;
        let path = dir.join(format!("{tag}-{}-{}.bin", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
        let mut bytes = Vec::with_capacity(frames.len() * w as usize * h as usize * 6);
        for f in frames {
            bytes.extend(pixels::encode(f, 3));
        }
        exchange::write(&path, &bytes).map_err(|e| format!("{}: {e}", path.display()))?;
        Ok((path, w, h))
    }
}

/// The pairs of a `cuts` chunk scored so far from its progress events: a
/// negative fraction (a queued heartbeat: the request waits behind another job) and silence
/// (`None`) keep the last count instead of reading as none done.
struct PairsDone {
    pairs: usize,
    last: std::cell::Cell<usize>,
}

impl PairsDone {
    fn new(pairs: usize) -> PairsDone {
        PairsDone { pairs, last: std::cell::Cell::new(0) }
    }

    fn on(&self, p: Option<&effectcraft_ml_protocol::Progress>) -> usize {
        if let Some(p) = p.filter(|p| p.fraction >= 0.0) {
            self.last.set((p.fraction.min(1.0) * self.pairs as f64) as usize);
        }
        self.last.get()
    }
}

impl FrameAnalyser for Analyser {
    fn cut_scores(&self, model: Option<&str>, frames: &[Image], progress: &dyn Fn(usize, usize) -> bool) -> Result<Vec<f32>, String> {
        if frames.len() < 2 {
            return Ok(vec![]);
        }
        let host = self.host()?;
        let n = frames.len();
        let mut scores = Vec::with_capacity(n - 1);
        let mut start = 0;
        let mut first = true;
        while start + 1 < n {
            let end = (start + CHUNK).min(n);
            let chunk: Vec<&Image> = frames[start..end].iter().collect();
            let (path, w, h) = self.pack(&host, "cuts", &chunk)?;
            let cmd = Command::Cuts(CutsParams {
                model: model.map(str::to_string),
                input: path.display().to_string(),
                width: w,
                height: h,
                count: chunk.len() as u32,
                half: true,
            });
            let base = start;
            let total = n - 1;
            // A heartbeat (fraction −1) or silence keeps the last count.
            let pairs = PairsDone::new(chunk.len() - 1);
            let mut on = |p: Option<&effectcraft_ml_protocol::Progress>| progress(base + pairs.on(p), total);
            // Work the user started: the worker's `user` class.
            let r = host.call_sched(&cmd, &Sched::user("Auto Clip"), &mut on, if first { FIRST_TIMEOUT } else { TIMEOUT });
            let _ = std::fs::remove_file(&path);
            let reply: CutsReply = r.map_err(message)?.decode().map_err(|e| format!("unexpected answer from the ML worker: {e}"))?;
            if reply.scores.len() != chunk.len() - 1 {
                return Err(format!("the ML worker scored {} pairs of {}", reply.scores.len(), chunk.len() - 1));
            }
            scores.extend(reply.scores);
            if !progress(end - 1, total) {
                return Err("cancelled".into());
            }
            first = false;
            start = end - 1;
        }
        Ok(scores)
    }

    fn motion_dedup(&self, model: Option<&str>, frames: &[Image], threshold: f32) -> Result<(Vec<usize>, Vec<f32>), String> {
        if frames.len() < 2 {
            return Ok((vec![], vec![]));
        }
        let host = self.host()?;
        let refs: Vec<&Image> = frames.iter().collect();
        let (path, w, h) = self.pack(&host, "dd", &refs)?;
        let cmd = Command::Dedup(DedupParams {
            model: model.map(str::to_string),
            input: path.display().to_string(),
            width: w,
            height: h,
            count: frames.len() as u32,
            threshold: f64::from(threshold),
        });
        let r = host.call_sched(&cmd, &Sched::user("Remove Dead Frames"), &mut |_| true, FIRST_TIMEOUT);
        let _ = std::fs::remove_file(&path);
        let reply: DedupReply = r.map_err(message)?.decode().map_err(|e| format!("unexpected answer from the ML worker: {e}"))?;
        Ok((reply.kept.into_iter().map(|k| k as usize).filter(|k| *k >= 1 && *k < frames.len()).collect(), reply.scores))
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

    use std::path::PathBuf;
    use std::time::Instant;

    use super::*;
    use crate::runtime::Runtime;
    use crate::worker::tests::{runtime, scratch, worker_exe};

    /// Progress 0.4, a queued heartbeat (−1), silence, then 0.5: the count
    /// reported stays at 0.4's until 0.5 arrives.
    #[test]
    fn heartbeats_keep_the_last_count() {
        let ev = |fraction: f64| effectcraft_ml_protocol::Progress { id: 1, fraction, ..Default::default() };
        let pairs = PairsDone::new(10);
        let seen: Vec<usize> = [Some(ev(0.4)), Some(ev(-1.0)), None, Some(ev(0.5)), Some(ev(2.0))].iter().map(|p| pairs.on(p.as_ref())).collect();
        assert_eq!(seen, [4, 4, 4, 5, 10]);
    }

    /// A frame of shot `kind` panned by `dx`.
    fn shot(kind: u32, dx: f32, w: u32, h: u32) -> Image {
        let mut img = Image::new(w, h);
        for y in 0..h {
            for x in 0..w {
                let fx = x as f32 + dx;
                let c = match kind {
                    0 => [0.5 + 0.4 * (fx * 0.1).sin(), 0.4 + 0.3 * (y as f32 * 0.08).cos(), 0.2],
                    _ => [0.1, 0.3 + 0.5 * (((fx / 16.0).floor() + (y as f32 / 16.0).floor()) % 2.0), 0.8 - 0.3 * (fx * 0.03).sin()],
                };
                img.set(x, y, [c[0], c[1], c[2], 1.0]);
            }
        }
        img
    }

    #[test]
    fn missing_models_say_where_to_download_them() {
        let d = scratch("analyse-missing");
        let a = Analyser { host: Some(Arc::new(MlHost::new(runtime(&d, 30), Ok(worker_exe())))) };
        let frames = vec![shot(0, 0.0, 32, 18), shot(1, 0.0, 32, 18)];
        let e = a.cut_scores(None, &frames, &|_, _| true).unwrap_err();
        assert!(e.contains("maxxvit") && e.contains("AI Add-ons"), "{e}");
        let e = a.motion_dedup(None, &frames, 0.1).unwrap_err();
        assert!(e.contains("flownets") && e.contains("AI Add-ons"), "{e}");
        // Nothing to compare: no request.
        assert_eq!(a.cut_scores(None, &frames[..1], &|_, _| true).unwrap(), Vec::<f32>::new());
        let _ = std::fs::remove_dir_all(d);
    }

    /// The real worker and models (`EFFECTCRAFT_ML_WORKER`, `%APPDATA%\Hollistic\runtime.json`):
    /// a run longer than one chunk is scored pair by pair, the cut found where it is.
    #[test]
    #[ignore = "needs the AI runtime, the maxxvit export and the FlowNetS weights"]
    fn live_cut_scores_across_chunks_and_motion_dedup() {
        let config = std::env::var_os("APPDATA").map(|a| PathBuf::from(a).join("Hollistic"));
        let exe = std::env::var_os("EFFECTCRAFT_ML_WORKER").map_or_else(worker_exe, PathBuf::from);
        let a = Analyser { host: Some(Arc::new(MlHost::new(Runtime::locate(config.as_deref()), Ok(exe)))) };
        let frames: Vec<Image> = (0..CHUNK + 6).map(|i| if i < CHUNK + 2 { shot(0, i as f32, 160, 90) } else { shot(1, i as f32, 160, 90) }).collect();
        let t0 = Instant::now();
        let s = a.cut_scores(None, &frames, &|_, _| true).unwrap();
        eprintln!("{} pairs in {} ms", s.len(), t0.elapsed().as_millis());
        assert_eq!(s.len(), frames.len() - 1);
        let best = s.iter().enumerate().max_by(|x, y| x.1.total_cmp(y.1)).map(|(i, _)| i).unwrap();
        assert_eq!(best + 1, CHUNK + 2, "{s:?}");
        let (kept, flow) = a.motion_dedup(None, &[shot(0, 0.0, 192, 128), shot(0, 0.0, 192, 128), shot(0, 6.0, 192, 128)], 0.05).unwrap();
        eprintln!("kept {kept:?}, flow {flow:?}");
        assert_eq!(kept, [2]);
    }

    /// The analyses run in the worker's `user` class.
    #[test]
    fn analyses_are_user_work() {
        let name = "analyse-sched";
        let d = scratch(name);
        let (host, rec) = crate::worker::tests::recording_host(name, &d, 0);
        let a = Analyser { host: Some(Arc::new(host)) };
        let frames = vec![shot(0, 0.0, 16, 8), shot(1, 0.0, 16, 8)];
        // The fake worker doesn't know these commands: only what was sent matters.
        assert!(a.cut_scores(None, &frames, &|_, _| true).is_err());
        assert!(a.motion_dedup(None, &frames, 0.1).is_err());
        for cmd in ["cuts", "dedup"] {
            let lines = crate::worker::tests::recorded(&rec, cmd);
            assert_eq!(lines.len(), 1, "{cmd}: {lines:?}");
            assert_eq!(lines[0]["sched"], serde_json::json!({"class": "user", "rank": 0}), "{cmd}");
        }
        let _ = std::fs::remove_dir_all(d);
    }
}
