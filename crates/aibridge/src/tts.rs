//! The English voice in the AI helper (`synthesise`, Kokoro-82M on the helper's graphics
//! card): the [`RemoteVoice`] Dub to English speaks through
//! (`effectcraft_captions::voice::set_remote_voice`). The voice's styles go to the helper as a raw
//! float32 file in this process's exchange folder; the lines come back as one float32 file. Both
//! are removed afterwards. Any failure (no helper, an older one without `synthesise`, a missing
//! model) is returned, and the dub speaks on the processor instead.

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use effectcraft_captions::voice::{Part, RemoteLine, RemoteVoice, Spoken, set_remote_voice};
use effectcraft_ml_protocol::{Command, SynthLine, SynthPart, SynthesiseParams, SynthesiseReply};

use crate::sched::Sched;
use crate::worker::MlHost;

/// The longest silence from the helper on one request (loading the model, then a batch of lines).
pub const QUIET_TIMEOUT: Duration = Duration::from_secs(10 * 60);
/// What the AI queue view calls the requests.
pub const LABEL: &str = "Dub to English";

/// [`RemoteVoice`] over the AI helper (the process-wide one unless [`WorkerVoice::with_host`]).
#[derive(Default)]
pub struct WorkerVoice {
    host: Option<Arc<MlHost>>,
}

impl WorkerVoice {
    pub fn with_host(host: Arc<MlHost>) -> WorkerVoice {
        WorkerVoice { host: Some(host) }
    }
}

static NEXT: AtomicU64 = AtomicU64::new(0);

/// The request's lines.
pub fn lines_of(lines: &[RemoteLine]) -> Vec<SynthLine> {
    lines
        .iter()
        .map(|l| SynthLine {
            parts: l
                .parts
                .iter()
                .map(|p| match p {
                    Part::Phonemes(s) => SynthPart::Phonemes(s.clone()),
                    Part::Pause { millis } => SynthPart::Pause { millis: *millis },
                })
                .collect(),
            speed: l.speed,
            room: l.room,
            max_speedup: l.max_speedup,
        })
        .collect()
}

/// The lines of `samples` (float32 little-endian, one after another) as `lengths` says.
pub fn split_lines(bytes: &[u8], lengths: &[usize]) -> Result<Vec<Vec<f32>>, String> {
    let all: Vec<f32> = bytes.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
    let total = lengths.iter().try_fold(0usize, |a, n| a.checked_add(*n)).ok_or("the AI helper's line lengths don't add up")?;
    if total != all.len() || !bytes.len().is_multiple_of(4) {
        return Err(format!("the AI helper wrote {} samples for {total}", all.len()));
    }
    let mut out = Vec::with_capacity(lengths.len());
    let mut at = 0usize;
    for n in lengths {
        out.push(all.get(at..at + n).map(<[f32]>::to_vec).unwrap_or_default());
        at += n;
    }
    Ok(out)
}

impl RemoteVoice for WorkerVoice {
    fn speak(&self, dir: &Path, styles: &[f32], lines: &[RemoteLine], cancelled: &dyn Fn() -> bool) -> Result<Spoken, String> {
        let host = self.host.clone().or_else(MlHost::global).ok_or("no AI helper in this session")?;
        let scratch = host.scratch_dir()?.join("synthesise");
        std::fs::create_dir_all(&scratch).map_err(|e| format!("{}: {e}", scratch.display()))?;
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let (voice, output) = (scratch.join(format!("voice-{n}.f32")), scratch.join(format!("lines-{n}.f32")));
        let result = (|| {
            let bytes: Vec<u8> = styles.iter().flat_map(|x| x.to_le_bytes()).collect();
            std::fs::write(&voice, bytes).map_err(|e| format!("{}: {e}", voice.display()))?;
            let p = SynthesiseParams {
                dir: dir.display().to_string(),
                voice: voice.display().to_string(),
                lines: lines_of(lines),
                output: output.display().to_string(),
            };
            let done = host.call_sched(&Command::Synthesise(p), &Sched::user(LABEL), &mut |_| !cancelled(), QUIET_TIMEOUT).map_err(|e| e.to_string())?;
            let reply: SynthesiseReply = done.decode().map_err(|e| format!("unexpected answer from the AI helper: {e}"))?;
            if reply.samples.len() != lines.len() || reply.speeds.len() != lines.len() {
                return Err(format!("the AI helper spoke {} lines of {}", reply.samples.len(), lines.len()));
            }
            let bytes = std::fs::read(&output).map_err(|e| format!("{}: {e}", output.display()))?;
            let audio = split_lines(&bytes, &reply.samples)?;
            Ok(Spoken { lines: audio.into_iter().zip(reply.speeds).collect(), device: reply.device })
        })();
        let _ = std::fs::remove_file(&voice);
        let _ = std::fs::remove_file(&output);
        result
    }
}

/// Install the helper's voice for Dub to English.
pub fn install() {
    set_remote_voice(Some(Arc::new(WorkerVoice::default())));
}

pub fn uninstall() {
    set_remote_voice(None);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lines_go_as_the_protocol_has_them_and_come_back_split() {
        let l = RemoteLine { parts: vec![Part::Phonemes("hˈɛlO".into()), Part::Pause { millis: 300 }], speed: 1.1, room: Some(2.0), max_speedup: 1.35 };
        let got = lines_of(&[l]);
        assert_eq!(got[0].parts, vec![SynthPart::Phonemes("hˈɛlO".into()), SynthPart::Pause { millis: 300 }]);
        assert_eq!((got[0].speed, got[0].room, got[0].max_speedup), (1.1, Some(2.0), 1.35));
        let bytes: Vec<u8> = [0.5f32, -0.5, 0.25].iter().flat_map(|x| x.to_le_bytes()).collect();
        assert_eq!(split_lines(&bytes, &[2, 1]).unwrap(), vec![vec![0.5, -0.5], vec![0.25]]);
        assert!(split_lines(&bytes, &[2, 2]).is_err(), "too few samples");
        assert!(split_lines(&bytes, &[usize::MAX, 2]).is_err(), "lengths that overflow");
        assert!(split_lines(&bytes[..5], &[1]).is_err());
    }
}
