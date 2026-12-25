//! Speech enhancement over the ML worker:
//! [`MlHost::enhance`] (the worker's `enhance`: Sidon and ClearVoice) and [`SidonRestorer`], the
//! [`Restorer`] Voice Isolation's Restore calls
//! (`effectcraft_effects::audio_rack::cached::set_restorer`). Speech Studio's Enhancer sends the
//! same request through its own worker handle (`ui-egui/src/tts`). They replaced the Python
//! bridge (`python/bridges/enhance.py`, 1470 / P3), so nothing here starts a process of its own:
//! the networks load in the worker, in its video-memory plan.
//!
//! A chunk goes to the worker as a float32 mono WAV in this process's exchange folder
//! ([`MlHost::scratch_dir`]) and comes back as a 48 kHz one; Restore resamples it to the request's
//! rate and length and matches the voice's level. Both files are removed afterwards. Missing
//! models never download here: the error says where they go.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use effectcraft_effects::audio_rack::cached::{RestoreReq, Restorer, set_restorer};
use effectcraft_ml_protocol::{Command, EnhanceParams, EnhanceReply, ErrorKind, Progress};

use crate::sched::Sched;
use crate::worker::{MlError, MlHost};

/// What Speech Studio says when the AI runtime isn't there.
pub const NOT_SET_UP: &str = "The AI runtime isn't set up: copy an AI runtime folder to %LOCALAPPDATA%\\Hollistic\\runtime and restart Hollistic";
/// The rate the enhancers write.
pub const SIDON_RATE: u32 = 48_000;
/// What the AI queue view calls Restore's requests.
pub const LABEL: &str = "Voice Isolation";
/// The longest silence from the worker on one request (it reports progress per window / chunk; a
/// queue in front of it reports `queued` heartbeats).
pub const QUIET_TIMEOUT: Duration = Duration::from_secs(30 * 60);

impl MlHost {
    /// The worker's `enhance` with `p` in class `sched`. `progress` gets each progress event (and
    /// `None` every 250 ms of silence); false cancels.
    pub fn enhance(&self, p: &EnhanceParams, sched: &Sched, progress: &mut dyn FnMut(Option<&Progress>) -> bool) -> Result<EnhanceReply, String> {
        let done = match self.call_sched(&Command::Enhance(p.clone()), sched, progress, QUIET_TIMEOUT) {
            Ok(d) => d,
            Err(MlError::Cancelled) => return Err("cancelled".into()),
            Err(e) => return Err(error_text(&e)),
        };
        done.decode().map_err(|e| format!("unexpected answer from the ML worker: {e}"))
    }
}

/// What a failed `enhance` says to the user: the worker's own text (a missing model names where
/// to put it), and for a full GPU what to do about it.
pub fn error_text(e: &MlError) -> String {
    match e {
        MlError::Failed { kind: ErrorKind::Oom, message } => format!("{message}: close other AI work and retry"),
        e => e.to_string(),
    }
}

/// `x` (mono at `from` Hz) at `to` Hz, `len` samples (cut or padded with silence), band-limited.
/// The shared resampler (`effectcraft_resample`: Kaiser-windowed sinc, exact
/// phase) instead of a windowed sinc of its own.
pub fn resample(x: &[f32], from: u32, to: u32, len: usize) -> Vec<f32> {
    let mut y = effectcraft_resample::resample(x, from, to);
    y.resize(len, 0.0);
    y
}

/// `y` scaled to `reference`'s RMS level (at most ±40 dB; a silent `y` stays
/// as it is). Sidon normalises its input and its features, so its output level has nothing to do
/// with the voice's: unmatched, every cache chunk came back at its own loudness.
pub fn match_level(y: &mut [f32], reference: &[f32]) {
    let rms = |x: &[f32]| if x.is_empty() { 0.0 } else { (x.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / x.len() as f64).sqrt() };
    let (ry, rr) = (rms(y), rms(reference));
    if !ry.is_finite() || ry <= 1e-9 || !rr.is_finite() {
        return;
    }
    let g = (rr / ry).clamp(0.0, 100.0) as f32;
    y.iter_mut().for_each(|v| *v *= g);
}

/// [`Restorer`] over Sidon in the ML worker (the process-wide host unless
/// [`SidonRestorer::with_host`]): the voice (mono, its channels' mean) through the worker's
/// `enhance`, back at the request's rate, length and level ([`match_level`]) on both channels.
#[derive(Default)]
pub struct SidonRestorer {
    host: Option<Arc<MlHost>>,
}

impl SidonRestorer {
    pub fn with_host(host: Arc<MlHost>) -> SidonRestorer {
        SidonRestorer { host: Some(host) }
    }
}

static NEXT: AtomicU64 = AtomicU64::new(0);

impl Restorer for SidonRestorer {
    fn restore(&self, req: &RestoreReq, cancelled: &dyn Fn() -> bool) -> Result<Vec<f32>, String> {
        let host = self.host.clone().or_else(MlHost::global).ok_or("no AI runtime in this session")?;
        let dir = host.scratch_dir()?.join("restore");
        std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let (input, output) = (dir.join(format!("voice-{n}.wav")), dir.join(format!("restored-{n}.wav")));
        let frames = req.audio.len() / 2;
        let result = (|| {
            let mono: Vec<f32> = req.audio.chunks(2).map(|f| f.iter().sum::<f32>() / f.len().max(1) as f32).collect();
            crate::separate::write_wav(&input, &mono, req.rate, 1)?;
            // Across both cards when that wins (`split_sidon`), else as before.
            // A split that failed (out of memory on a share's grid, say) runs as before.
            let split = match crate::split_sidon::restore(&host, &mono, req.rate, &input, &dir, n, cancelled) {
                Some(Err(e)) if !cancelled() && e != crate::split::CANCELLED => {
                    log::warn!("Voice Isolation: the split across both cards failed ({e}); it runs on one card");
                    None
                }
                other => other,
            };
            let (rate, y) = match split {
                Some(y) => (SIDON_RATE, y?),
                None => {
                    let p = EnhanceParams {
                        input: input.display().to_string(),
                        output: output.display().to_string(),
                        engine: Some("sidon".into()),
                        denoise: None,
                        restore: None,
                        chunks: None,
                        chunk: None,
                    };
                    host.enhance(&p, &Sched::user(LABEL), &mut |_| !cancelled())?;
                    let (rate, channels, y) = crate::separate::read_wav(&output)?;
                    (rate, if channels > 1 { y.chunks(usize::from(channels)).map(|f| f.iter().sum::<f32>() / f.len() as f32).collect() } else { y })
                }
            };
            let mut y = resample(&y, rate, req.rate, frames);
            match_level(&mut y, &mono);
            Ok(y.iter().flat_map(|v| [*v, *v]).collect())
        })();
        let _ = std::fs::remove_file(&input);
        let _ = std::fs::remove_file(&output);
        result
    }
}

/// Install Sidon as the process-wide restorer (Voice Isolation's Restore).
pub fn install() {
    set_restorer(Some(Arc::new(SidonRestorer::default())));
}

pub fn uninstall() {
    set_restorer(None);
}

#[cfg(test)]
#[path = "enhance_tests.rs"]
mod tests;
