//! Voice isolation over the ML worker:
//! [`MlHost::separate`] (the worker's `separate`) and [`WorkerSeparator`], the
//! [`Separator`] Voice Isolation's cached render calls
//! (`effectcraft_effects::audio_rack::cached::set_separator`).
//!
//! A chunk goes to the worker as a float32 stereo WAV at the mix rate in this process's exchange
//! folder ([`MlHost::scratch_dir`]) and comes back as one; the worker resamples to the model's
//! rate and back, so what returns has the request's rate and length. Both files are removed
//! afterwards. Missing models never download here: the error says where to get them.

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use effectcraft_effects::audio_rack::cached::{SeparateReq, Separator, set_separator};
use effectcraft_ml_protocol::{Command, ErrorKind, Progress, SeparateParams, SeparateReply};

use crate::sched::Sched;
use crate::worker::{MlError, MlHost};

/// The longest silence from the worker on one request (it loads three small graphs, then runs
/// a chunk in seconds; a queue in front of it reports `queued` heartbeats).
pub const QUIET_TIMEOUT: Duration = Duration::from_secs(30 * 60);
/// What the AI queue view calls the requests.
pub const LABEL: &str = "Voice Isolation";
/// What a missing model's error says.
pub const MISSING: &str = "Voice Isolation needs the Voice isolation add-on (Help ▸ AI Add-ons)";

impl MlHost {
    /// The worker's `separate` with `p` in class `sched`. `progress` gets each progress event
    /// (and `None` every 250 ms of silence); false cancels.
    pub fn separate(&self, p: &SeparateParams, sched: &Sched, progress: &mut dyn FnMut(Option<&Progress>) -> bool) -> Result<SeparateReply, String> {
        let done = match self.call_sched(&Command::Separate(p.clone()), sched, progress, QUIET_TIMEOUT) {
            Ok(d) => d,
            Err(MlError::Failed { kind: ErrorKind::MissingModel, message }) => return Err(missing_message(message)),
            Err(MlError::Cancelled) => return Err("cancelled".into()),
            Err(e) => return Err(e.to_string()),
        };
        done.decode().map_err(|e| format!("unexpected answer from the ML worker: {e}"))
    }
}

impl MlHost {
    /// The ECAPA speaker similarity (−1 … 1) of each of `inputs` to `reference`
    /// (WAV files), through the worker's `similarity` (`effectcraft-cli audio-isolate eval`). The
    /// model is never downloaded here.
    pub fn voice_similarity(&self, reference: &Path, inputs: &[std::path::PathBuf]) -> Result<Vec<f32>, String> {
        use effectcraft_ml_protocol::{AudioRef, SimilarityParams, SimilarityReply};
        let p = SimilarityParams {
            reference: AudioRef::Path(reference.display().to_string()),
            inputs: inputs.iter().map(|i| AudioRef::Path(i.display().to_string())).collect(),
        };
        let done = match self.call_sched(&Command::Similarity(p), &Sched::user("Voice matching"), &mut |_| true, QUIET_TIMEOUT) {
            Ok(d) => d,
            Err(MlError::Failed { kind: ErrorKind::MissingModel, message }) => {
                return Err(format!("Speaker finder needs a download first (Help ▸ AI Add-ons; {message})"));
            }
            Err(e) => return Err(e.to_string()),
        };
        let r: SimilarityReply = done.decode().map_err(|e| format!("unexpected answer from the ML worker: {e}"))?;
        if r.scores.len() != inputs.len() {
            return Err(format!("the ML worker answered {} scores for {} inputs", r.scores.len(), inputs.len()));
        }
        Ok(r.scores)
    }
}

/// What a `missing_model` answer says to the user. Best's export says where to
/// install it itself (it has no download source), so it isn't wrapped in DFN3's hint.
/// Nor is the worker's own Voice Isolation hint (Fast's starts with it
/// already: wrapping it said it twice); only a bare answer (an older worker's) gets the hint.
pub fn missing_message(message: String) -> String {
    let ours = message.contains("install the model file") || message.to_ascii_lowercase().starts_with("voice isolation");
    if ours { message } else { format!("{MISSING} ({message})") }
}

/// [`Separator`] over the ML worker (the process-wide one unless [`WorkerSeparator::with_host`]).
#[derive(Default)]
pub struct WorkerSeparator {
    host: Option<Arc<MlHost>>,
}

impl WorkerSeparator {
    pub fn with_host(host: Arc<MlHost>) -> WorkerSeparator {
        WorkerSeparator { host: Some(host) }
    }
}

static NEXT: AtomicU64 = AtomicU64::new(0);

impl Separator for WorkerSeparator {
    fn separate(&self, req: &SeparateReq, cancelled: &dyn Fn() -> bool) -> Result<Vec<f32>, String> {
        let host = self.host.clone().or_else(MlHost::global).ok_or("no AI worker in this session")?;
        let dir = host.scratch_dir()?.join("separate");
        std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let (input, output) = (dir.join(format!("in-{n}.wav")), dir.join(format!("voice-{n}.wav")));
        let result = (|| {
            write_wav(&input, req.audio, req.rate, 2)?;
            let p = SeparateParams {
                input: input.display().to_string(),
                output: output.display().to_string(),
                model: req.model.to_string(),
                mode: Some(req.mode.to_string()),
                atten_limit_db: None,
            };
            let reply = host.separate(&p, &Sched::user(LABEL), &mut |_| !cancelled())?;
            // The worker names the separator that ran (`dfn3` when Best had no room).
            if reply.model != req.model {
                effectcraft_effects::audio_rack::cached::note_fell_back();
            } else if req.model != "dfn3" {
                effectcraft_effects::audio_rack::cached::note_ran_as_asked();
            }
            let (rate, channels, voice) = read_wav(&output)?;
            if rate != req.rate || channels != 2 || voice.len() != req.audio.len() || reply.rate != req.rate {
                return Err(format!(
                    "the ML worker's voice is {channels} channel(s) at {rate} Hz, {} samples, for {} samples at {} Hz",
                    voice.len(),
                    req.audio.len(),
                    req.rate
                ));
            }
            Ok(voice)
        })();
        let _ = std::fs::remove_file(&input);
        let _ = std::fs::remove_file(&output);
        result
    }
}

/// Install the worker separator for every render in the process.
pub fn install() {
    set_separator(Some(Arc::new(WorkerSeparator::default())));
}

pub fn uninstall() {
    set_separator(None);
}

/// Interleaved `x` (`channels` channels at `rate`) as a float32 WAV.
pub fn write_wav(path: &Path, x: &[f32], rate: u32, channels: u16) -> Result<(), String> {
    let channels = channels.max(1);
    let data = u32::try_from(x.len().saturating_mul(4)).map_err(|_| format!("{}: too long for a WAV file", path.display()))?;
    let mut b = Vec::with_capacity(x.len() * 4 + 44);
    b.extend_from_slice(b"RIFF");
    b.extend_from_slice(&36u32.saturating_add(data).to_le_bytes());
    b.extend_from_slice(b"WAVEfmt ");
    b.extend_from_slice(&16u32.to_le_bytes());
    b.extend_from_slice(&3u16.to_le_bytes()); // IEEE float
    b.extend_from_slice(&channels.to_le_bytes());
    b.extend_from_slice(&rate.to_le_bytes());
    b.extend_from_slice(&rate.saturating_mul(4 * u32::from(channels)).to_le_bytes());
    b.extend_from_slice(&(4 * channels).to_le_bytes());
    b.extend_from_slice(&32u16.to_le_bytes());
    b.extend_from_slice(b"data");
    b.extend_from_slice(&data.to_le_bytes());
    for v in x {
        b.extend_from_slice(&v.to_le_bytes());
    }
    std::fs::write(path, &b).map_err(|e| format!("{}: {e}", path.display()))
}

/// A float32 WAV's (rate, channels, interleaved samples) (what the worker writes).
pub fn read_wav(path: &Path) -> Result<(u32, u16, Vec<f32>), String> {
    let b = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let bad = || format!("{}: not a float32 WAV file", path.display());
    if b.get(0..4) != Some(b"RIFF") || b.get(8..12) != Some(b"WAVE") {
        return Err(bad());
    }
    let u16_at = |i: usize| b.get(i..i + 2).and_then(|s| s.try_into().ok()).map(u16::from_le_bytes);
    let u32_at = |i: usize| b.get(i..i + 4).and_then(|s| s.try_into().ok()).map(u32::from_le_bytes);
    let (mut fmt, mut i) = (None, 12usize);
    while let (Some(id), Some(len)) = (b.get(i..i + 4), u32_at(i + 4)) {
        let (start, len) = (i + 8, usize::try_from(len).unwrap_or(usize::MAX));
        let end = start.saturating_add(len).min(b.len());
        match id {
            b"fmt " => {
                fmt = Some((
                    u16_at(start).ok_or_else(bad)?,
                    u16_at(start + 2).ok_or_else(bad)?,
                    u32_at(start + 4).ok_or_else(bad)?,
                    u16_at(start + 14).ok_or_else(bad)?,
                ))
            }
            b"data" => {
                let (tag, channels, rate, bits) = fmt.ok_or_else(bad)?;
                // WAVE_FORMAT_EXTENSIBLE carries the float subformat; the worker writes plain 3.
                if !(tag == 3 || tag == 0xFFFE) || bits != 32 {
                    return Err(bad());
                }
                let data = b.get(start..end).ok_or_else(bad)?;
                return Ok((rate, channels, data.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect()));
            }
            _ => {}
        }
        i = start.saturating_add(len).saturating_add(len & 1);
    }
    Err(bad())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn separate_wav_files_round_trip() {
        let dir = std::env::temp_dir().join(format!("ec-aibridge-separate-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("x.wav");
        let x = vec![0.5f32, -0.25, 1.0, 0.0, -1.0, 0.125];
        write_wav(&p, &x, 44_100, 2).unwrap();
        assert_eq!(read_wav(&p).unwrap(), (44_100, 2, x));
        std::fs::write(&p, b"RIFF\0\0\0\0WAVEjunk").unwrap();
        assert!(read_wav(&p).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn without_a_worker_the_separator_says_so() {
        let host = Arc::new(MlHost::new(crate::runtime::Runtime::default(), Err("no worker exe here".into())));
        let s = WorkerSeparator::with_host(host);
        let audio = vec![0.0f32; 96];
        let e = s.separate(&SeparateReq { audio: &audio, rate: 44_100, model: "dfn3", mode: "fast" }, &|| false).unwrap_err();
        assert!(e.contains("no worker exe here"), "{e}");
    }

    /// Best's "install the model file at …" reaches the user as the worker said it;
    /// DFN3's missing graphs keep their AI Engine hint.
    #[test]
    fn a_missing_best_export_keeps_its_install_hint() {
        let best = "Voice Isolation Best needs its separation model: install the model file at D:/m/audio/htdemucs/htdemucs_vocals.onnx".to_string();
        assert_eq!(missing_message(best.clone()), best);
        assert_eq!(missing_message("dfn3-enc is not downloaded".into()), format!("{MISSING} (dfn3-enc is not downloaded)"));
        // The worker's Fast answer (`ml::audio::separate::MISSING (why)`)
        // reaches the user once, not wrapped in the same hint again.
        let fast = "Voice isolation needs its models (DeepFilterNet3): Help > AI Add-ons (unknown model \"dfn3-enc\")".to_string();
        assert_eq!(missing_message(fast.clone()), fast);
    }
}
