//! The decoded audio of the last file the speech commands read, kept as
//! 16 kHz mono so `align` doesn't read and resample the piece `recognise` just read (Auto
//! Captions sends both for every piece).
//!
//! One entry, keyed by (path, file length, modification time): a rewritten file is read again.
//! It is dropped when another file is read, after [`IDLE`] unused (the worker's idle tick calls
//! [`AudioCache::expire`]) and on `unload {force}`. Files longer than [`MAX_SECONDS`] aren't
//! kept (only their span is resampled, as before). Spans are cut from the whole file's samples
//! (`audio::span`), which equals resampling the span alone (`audio::to_16k_span`).

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};
use std::time::{Duration, Instant, SystemTime};

use effectcraft_ml_protocol::AudioRef;

use crate::audio::{self, RATE};
use crate::engine::JobError;

/// An entry unused this long is dropped.
pub const IDLE: Duration = Duration::from_secs(120);
/// Longer files (seconds) aren't kept: the host's pieces are at most 10 minutes.
pub const MAX_SECONDS: f64 = 30.0 * 60.0;

struct Entry {
    path: PathBuf,
    len: u64,
    modified: Option<SystemTime>,
    pcm: Arc<Vec<f32>>,
    used: Instant,
}

/// The cache (one per worker: [`global`]; tests make their own).
#[derive(Default)]
pub struct AudioCache {
    entry: Mutex<Option<Entry>>,
    /// Files decoded (WAV read and resampled) so far.
    decodes: AtomicU64,
}

impl AudioCache {
    /// `r` as 16 kHz mono (`bad_request` when it can't be read), from the cache when the file is
    /// the one read last and hasn't changed.
    pub fn read(&self, r: &AudioRef) -> Result<Vec<f32>, JobError> {
        let path = Path::new(r.path());
        let (start, end) = r.span();
        let named = |e: String| JobError::bad_request(format!("{}: {e}", path.display()));
        let meta = std::fs::metadata(path).map_err(|e| named(e.to_string()))?;
        let (len, modified) = (meta.len(), meta.modified().ok());
        let cached = {
            let mut entry = self.entry.lock().unwrap_or_else(PoisonError::into_inner);
            match entry.as_mut() {
                Some(e) if e.path == path && e.len == len && e.modified == modified => {
                    e.used = Instant::now();
                    Some(e.pcm.clone())
                }
                // Another file (or this one rewritten): the old samples go now.
                _ => {
                    *entry = None;
                    None
                }
            }
        };
        if let Some(pcm) = cached {
            return audio::span(&pcm, RATE, start, end).map(<[f32]>::to_vec).map_err(named);
        }
        self.decodes.fetch_add(1, Ordering::SeqCst);
        let decoded = audio::read_wav(path).map_err(JobError::bad_request)?;
        let mono = decoded.mono();
        if mono.len() as f64 > MAX_SECONDS * f64::from(decoded.rate.max(1)) {
            return audio::to_16k_span(&mono, decoded.rate, start, end).map_err(named);
        }
        let pcm = Arc::new(audio::to_16k_span(&mono, decoded.rate, None, None).map_err(named)?);
        let out = audio::span(&pcm, RATE, start, end).map(<[f32]>::to_vec).map_err(named)?;
        *self.entry.lock().unwrap_or_else(PoisonError::into_inner) = Some(Entry { path: path.to_path_buf(), len, modified, pcm, used: Instant::now() });
        Ok(out)
    }

    /// Drop the entry when it has been unused for [`IDLE`] at `now`.
    pub fn expire(&self, now: Instant) {
        let mut entry = self.entry.lock().unwrap_or_else(PoisonError::into_inner);
        if entry.as_ref().is_some_and(|e| now.saturating_duration_since(e.used) >= IDLE) {
            *entry = None;
        }
    }

    /// Drop the entry.
    pub fn clear(&self) {
        *self.entry.lock().unwrap_or_else(PoisonError::into_inner) = None;
    }

    /// Files decoded so far (a cache miss each).
    pub fn decodes(&self) -> u64 {
        self.decodes.load(Ordering::SeqCst)
    }

    /// Whether an entry is kept.
    pub fn holds(&self) -> bool {
        self.entry.lock().unwrap_or_else(PoisonError::into_inner).is_some()
    }
}

/// The worker's cache.
pub fn global() -> &'static AudioCache {
    static CACHE: OnceLock<AudioCache> = OnceLock::new();
    CACHE.get_or_init(AudioCache::default)
}

/// `r` as 16 kHz mono through the worker's cache (what `recognise` and `align` read).
pub fn read(r: &AudioRef) -> Result<Vec<f32>, JobError> {
    global().read(r)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

    use super::*;

    fn tone(n: usize, k: f32) -> Vec<f32> {
        (0..n).map(|i| 0.4 * (i as f32 * k).sin()).collect()
    }

    /// `recognise` and then `align` of the same piece read and resample it once; the samples are
    /// what `audio::load` gives, for the whole file and for a span.
    #[test]
    fn align_reuses_the_recognised_pcm() {
        let dir = crate::testutil::temp("audio-cache-reuse");
        let p = dir.join("piece.wav");
        audio::write_wav_f32(&p, &tone(48_000 * 3, 0.05), 48_000).unwrap();
        let cache = AudioCache::default();
        let whole = AudioRef::Path(p.display().to_string());
        let recognised = cache.read(&whole).unwrap();
        let aligned = cache.read(&whole).unwrap();
        assert_eq!(cache.decodes(), 1, "one read for recognise + align");
        assert_eq!(recognised, aligned);
        assert_eq!(recognised, audio::load(&p, None, None).unwrap());
        let span = AudioRef::Span { path: p.display().to_string(), start: Some(0.7), end: Some(2.1) };
        let part = cache.read(&span).unwrap();
        assert_eq!(cache.decodes(), 1);
        let want = audio::load(&p, Some(0.7), Some(2.1)).unwrap();
        assert_eq!(part.len(), want.len());
        let diff = part.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(diff < 1e-6, "{diff}");
        // Unused for two minutes: gone.
        cache.expire(Instant::now());
        assert!(cache.holds());
        cache.expire(Instant::now() + IDLE);
        assert!(!cache.holds());
        cache.read(&whole).unwrap();
        assert_eq!(cache.decodes(), 2);
        cache.clear();
        assert!(!cache.holds());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A file rewritten (another length) or another file is read again; a missing one is a
    /// bad request naming it.
    #[test]
    fn a_rewritten_file_is_read_again() {
        let dir = crate::testutil::temp("audio-cache-rewrite");
        let p = dir.join("piece.wav");
        let q = dir.join("other.wav");
        audio::write_wav_f32(&p, &tone(16_000, 0.05), 16_000).unwrap();
        audio::write_wav_f32(&q, &tone(8_000, 0.02), 16_000).unwrap();
        let cache = AudioCache::default();
        let r = AudioRef::Path(p.display().to_string());
        assert_eq!(cache.read(&r).unwrap().len(), 16_000);
        audio::write_wav_f32(&p, &tone(24_000, 0.05), 16_000).unwrap();
        assert_eq!(cache.read(&r).unwrap().len(), 24_000, "the new contents");
        assert_eq!(cache.decodes(), 2);
        assert_eq!(cache.read(&AudioRef::Path(q.display().to_string())).unwrap().len(), 8_000);
        assert_eq!(cache.read(&r).unwrap().len(), 24_000);
        assert_eq!(cache.decodes(), 4, "another file replaced the entry");
        let missing = cache.read(&AudioRef::Path(dir.join("gone.wav").display().to_string())).unwrap_err();
        assert!(matches!(missing, JobError::Failed(effectcraft_ml_protocol::ErrorKind::BadRequest, ref m) if m.contains("gone.wav")), "{missing:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
