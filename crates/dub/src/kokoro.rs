//! The Kokoro-82M voices (native builds): FilmCraft's pure-Rust Kokoro on candle, run on the CPU.
//! It reads the official PyTorch release as it is: `config.json`, `kokoro-v1_0.pth` and the
//! voice packs (`af_heart.pt`, ...). The CMUdict pronunciation dictionary (`cmudict.dict`) is
//! used when it is there; without it words are spelled out by letter-to-sound rules.
//!
//! Where the model is looked for, under the models folder (`runtime.json`'s `modelsDir`):
//! 1. `kokoro-82m/` — FilmCraft's package layout, everything in one folder (what
//!    [`package_files`] downloads, each file checked against its SHA-256);
//! 2. `tts/kokoro/Kokoro-82M/` — the Hugging Face repository layout (voice packs in `voices/`).
//!
//! Weights: Apache-2.0 (Kokoro-82M by hexgrad); CMUdict: BSD-style (Carnegie Mellon University).
//! Nothing is bundled or downloaded here.

use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use filmcraft_tts::catalog;
use filmcraft_tts::kokoro::{KOKORO_RATE, Kokoro, VoicePack};
use filmcraft_tts_text::{Chunk, Lang, Lexicon, Overrides};

use crate::render::{LineReq, Synth, speak_fitted};
use crate::{RATE, Voice};

pub use filmcraft_tts::catalog::ModelFile;

/// The model's file.
pub const WEIGHTS: &str = "kokoro-v1_0.pth";
/// Its size in bytes (the official release).
pub const WEIGHTS_SIZE: u64 = 327_212_226;
pub const CONFIG: &str = "config.json";
pub const DICTIONARY: &str = "cmudict.dict";
pub const LICENSE: &str = catalog::LICENSE;
pub const SOURCE: &str = catalog::SOURCE;
/// Silence between two sentences of a line (ms).
const SENTENCE_GAP_MS: u64 = 120;
/// The longest pause kept inside a line (ms).
const MAX_PAUSE_MS: u64 = 2_000;

/// The folders the model is looked for in, best first.
pub fn candidates(models_root: &Path) -> Vec<PathBuf> {
    vec![catalog::package_dir(models_root), models_root.join("tts").join("kokoro").join("Kokoro-82M")]
}

/// Where `file` (a voice pack) is in `dir`: beside the model or in `voices/`.
fn voice_path(dir: &Path, file: &str) -> Option<PathBuf> {
    [dir.join(file), dir.join("voices").join(file)].into_iter().find(|p| std::fs::metadata(p).is_ok_and(|m| m.is_file() && m.len() > 0))
}

/// Whether `dir` holds the model (the weights at their published size and the config).
fn has_model(dir: &Path) -> bool {
    std::fs::metadata(dir.join(WEIGHTS)).is_ok_and(|m| m.len() == WEIGHTS_SIZE) && std::fs::metadata(dir.join(CONFIG)).is_ok_and(|m| m.is_file())
}

/// The folder holding the model and `voice`'s pack under `models_root`, if any.
pub fn find(models_root: &Path, voice: &Voice) -> Option<PathBuf> {
    candidates(models_root).into_iter().find(|d| has_model(d) && voice_path(d, voice.file).is_some())
}

/// What is missing for `voice` under `models_root`, in words (`None`: nothing).
pub fn missing(models_root: &Path, voice: &Voice) -> Option<String> {
    if find(models_root, voice).is_some() {
        return None;
    }
    if let Some(d) = candidates(models_root).into_iter().find(|d| has_model(d)) {
        return Some(format!("the voice file {} is not in {}", voice.file, d.display()));
    }
    Some(format!("{WEIGHTS} ({} MB) and {CONFIG} are not in the models folder", WEIGHTS_SIZE / 1_000_000))
}

/// The files of FilmCraft's package (name, URL, SHA-256, size), downloaded into
/// `kokoro-82m/` by the app when asked.
pub fn package_files() -> &'static [ModelFile] {
    catalog::FILES
}

/// The package folder the download writes into.
pub fn package_dir(models_root: &Path) -> PathBuf {
    catalog::package_dir(models_root)
}

struct Loaded {
    dir: PathBuf,
    model: Arc<Kokoro>,
    lexicon: Arc<Lexicon>,
    packs: HashMap<&'static str, Arc<VoicePack>>,
}

fn cache() -> &'static Mutex<Option<Loaded>> {
    static C: OnceLock<Mutex<Option<Loaded>>> = OnceLock::new();
    C.get_or_init(Default::default)
}

/// Free the loaded model (about 330 MB of memory); the next line loads it again.
pub fn unload() {
    *cache().lock().unwrap_or_else(PoisonError::into_inner) = None;
}

/// The lines spoken lately, newest last: reading a script again after changing one line speaks
/// only that line.
#[derive(Default)]
struct Spoken {
    lines: VecDeque<(LineKey, Arc<Vec<f32>>)>,
    samples: usize,
}

/// What a line's sound depends on: the model's folder, the voice's file, the text, the pace.
type LineKey = (PathBuf, &'static str, String, u64);

/// The most samples [`Spoken`] keeps (20 minutes of speech, about 115 MB).
const SPOKEN_SAMPLES: usize = 20 * 60 * RATE as usize;

impl Spoken {
    fn get(&self, k: &LineKey) -> Option<Arc<Vec<f32>>> {
        self.lines.iter().find(|(x, _)| x == k).map(|(_, v)| v.clone())
    }

    fn put(&mut self, k: LineKey, v: Arc<Vec<f32>>) {
        if v.len() > SPOKEN_SAMPLES || self.get(&k).is_some() {
            return;
        }
        self.samples += v.len();
        self.lines.push_back((k, v));
        while self.samples > SPOKEN_SAMPLES {
            let Some((_, old)) = self.lines.pop_front() else { break };
            self.samples -= old.len();
        }
    }
}

fn spoken() -> &'static Mutex<Spoken> {
    static C: OnceLock<Mutex<Spoken>> = OnceLock::new();
    C.get_or_init(Default::default)
}

/// Kokoro speaking from the model in one folder.
pub struct KokoroSynth {
    dir: PathBuf,
}

impl KokoroSynth {
    /// The model in `dir` (see [`find`]); loaded on the first line.
    pub fn new(dir: PathBuf) -> KokoroSynth {
        KokoroSynth { dir }
    }

    fn load(&self, voice: &Voice) -> Result<(Arc<Kokoro>, Arc<Lexicon>, Arc<VoicePack>), String> {
        if KOKORO_RATE != RATE {
            return Err(format!("the voice model speaks at {KOKORO_RATE} Hz, not {RATE} Hz"));
        }
        let mut guard = cache().lock().unwrap_or_else(PoisonError::into_inner);
        if guard.as_ref().is_none_or(|l| l.dir != self.dir) {
            *guard = None; // the old one's memory first
            let model = Arc::new(Kokoro::load(&self.dir).map_err(|e| format!("the voice model can't be loaded: {e}"))?);
            let lexicon = match std::fs::read(self.dir.join(DICTIONARY)) {
                Ok(bytes) => Lexicon::parse_cmudict(&bytes).unwrap_or_else(|_| Lexicon::empty()),
                Err(_) => Lexicon::empty(),
            };
            *guard = Some(Loaded { dir: self.dir.clone(), model, lexicon: Arc::new(lexicon), packs: HashMap::new() });
        }
        let loaded = guard.as_mut().ok_or("the voice model isn't loaded")?;
        let pack = match loaded.packs.get(voice.file) {
            Some(p) => p.clone(),
            None => {
                let path = voice_path(&self.dir, voice.file).ok_or_else(|| format!("the voice file {} is missing", voice.file))?;
                let p = Arc::new(VoicePack::load(&path).map_err(|e| format!("the voice {} can't be loaded: {e}", voice.name))?);
                loaded.packs.insert(voice.file, p.clone());
                p
            }
        };
        Ok((loaded.model.clone(), loaded.lexicon.clone(), pack))
    }
}

impl Synth for KokoroSynth {
    fn speak(&self, text: &str, voice: &Voice, speed: f64) -> Result<Vec<f32>, String> {
        let speed = if speed.is_finite() { speed.clamp(0.5, 2.0) } else { 1.0 };
        let key: LineKey = (self.dir.clone(), voice.file, text.to_string(), speed.to_bits());
        let kept = spoken().lock().unwrap_or_else(PoisonError::into_inner).get(&key);
        if let Some(s) = kept {
            return Ok(s.to_vec());
        }
        let (model, lexicon, pack) = self.load(voice)?;
        let chunks = filmcraft_tts_text::phonemize(text, Lang::EnUs, &lexicon, &Overrides::default()).map_err(|e| e.to_string())?;
        let mut out: Vec<f32> = vec![];
        let mut spoke = false;
        for (i, c) in chunks.iter().enumerate() {
            match c {
                Chunk::Pause { millis } => {
                    let n = u64::from(*millis).min(MAX_PAUSE_MS) * u64::from(RATE) / 1000;
                    out.resize(out.len().saturating_add(n as usize), 0.0);
                }
                Chunk::Phonemes(p) => {
                    if model.ids(p).is_empty() {
                        continue;
                    }
                    if spoke {
                        out.resize(out.len().saturating_add((SENTENCE_GAP_MS * u64::from(RATE) / 1000) as usize), 0.0);
                    }
                    let s = model.speak(p, &pack, speed, i as u64 + 1).map_err(|e| format!("the voice failed: {e}"))?;
                    out.extend(s.into_iter().map(|x| if x.is_finite() { x } else { 0.0 }));
                    spoke = true;
                }
            }
        }
        if !spoke {
            return Ok(vec![]);
        }
        let out = Arc::new(crate::render::without_silence(out));
        spoken().lock().unwrap_or_else(PoisonError::into_inner).put(key, out.clone());
        Ok(Arc::unwrap_or_clone(out))
    }

    /// Hollistic: several lines side by side. One line keeps only a few of the processor's cores
    /// busy (much of the model runs step by step), so a script was read slower than it is spoken.
    fn speak_lines(&self, lines: &[LineReq], voice: &Voice) -> Result<Vec<(Vec<f32>, f64)>, String> {
        let n = self.side_by_side().min(lines.len());
        if n < 2 {
            return lines.iter().map(|l| speak_fitted(self, l, voice)).collect();
        }
        self.load(voice)?; // once, before the threads ask for it
        let next = AtomicUsize::new(0);
        let work = || {
            let mut mine = vec![];
            while let Some((i, l)) = Some(next.fetch_add(1, Ordering::Relaxed)).and_then(|i| Some((i, lines.get(i)?))) {
                let r = speak_fitted(self, l, voice);
                let failed = r.is_err();
                mine.push((i, r));
                if failed {
                    next.store(lines.len(), Ordering::Relaxed); // no more lines after an error
                }
            }
            mine
        };
        let mut got = std::thread::scope(|s| {
            let others: Vec<_> = (1..n).map(|_| s.spawn(work)).collect();
            let mut got = work();
            for t in others {
                got.extend(t.join().map_err(|_| "the voice stopped unexpectedly".to_string())?);
            }
            Ok::<_, String>(got)
        })?;
        got.sort_by_key(|(i, _)| *i);
        got.into_iter().map(|(_, r)| r).collect()
    }

    fn batch(&self) -> usize {
        self.side_by_side()
    }

    fn side_by_side(&self) -> usize {
        // More than four at once gain nothing and take more memory (0.9 GB for four).
        std::thread::available_parallelism().map_or(1, |c| c.get() / 4).clamp(1, 4)
    }
}

// ---------------------------------------------------------------- the graphics-card voice

/// A part of a line as the graphics-card voice gets it: Kokoro phonemes, or a pause.
#[derive(Clone, Debug, PartialEq)]
pub enum Part {
    Phonemes(String),
    Pause { millis: u32 },
}

fn lexicons() -> &'static Mutex<Option<(PathBuf, Arc<Lexicon>)>> {
    static C: OnceLock<Mutex<Option<(PathBuf, Arc<Lexicon>)>>> = OnceLock::new();
    C.get_or_init(Default::default)
}

/// The pronunciation dictionary of `dir` (loaded once; letter-to-sound rules without it).
fn lexicon(dir: &Path) -> Arc<Lexicon> {
    let mut g = lexicons().lock().unwrap_or_else(PoisonError::into_inner);
    if let Some((d, l)) = g.as_ref()
        && d == dir
    {
        return l.clone();
    }
    let l = Arc::new(match std::fs::read(dir.join(DICTIONARY)) {
        Ok(bytes) => Lexicon::parse_cmudict(&bytes).unwrap_or_else(|_| Lexicon::empty()),
        Err(_) => Lexicon::empty(),
    });
    *g = Some((dir.to_path_buf(), l.clone()));
    l
}

/// `text` as the parts the graphics-card voice speaks (what [`KokoroSynth::speak`] speaks).
pub fn line_parts(dir: &Path, text: &str) -> Result<Vec<Part>, String> {
    let lexicon = lexicon(dir);
    let chunks = filmcraft_tts_text::phonemize(text, Lang::EnUs, &lexicon, &Overrides::default()).map_err(|e| e.to_string())?;
    Ok(chunks
        .into_iter()
        .map(|c| match c {
            Chunk::Pause { millis } => Part::Pause { millis },
            Chunk::Phonemes(p) => Part::Phonemes(p),
        })
        .collect())
}

/// The styles of `voice`'s pack in `dir`, `[510 × 256]` float32 (a zip whose `…/data/0`
/// holds them little-endian), for the graphics-card voice.
pub fn voice_styles(dir: &Path, voice: &Voice) -> Result<Vec<f32>, String> {
    use std::io::Read;
    const WANT: usize = 510 * 256 * 4;
    let path = voice_path(dir, voice.file).ok_or_else(|| format!("the voice file {} is missing", voice.file))?;
    let f = std::fs::File::open(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut z = zip::ZipArchive::new(f).map_err(|e| format!("{}: {e}", path.display()))?;
    let names: Vec<String> = (0..z.len()).filter_map(|i| z.by_index(i).ok().and_then(|e| e.name().ok().map(|n| n.to_string()))).collect();
    if let Some(o) = names.iter().find(|n| n.ends_with("/byteorder")) {
        let mut s = String::new();
        z.by_name(o).map_err(|e| e.to_string())?.take(16).read_to_string(&mut s).map_err(|e| e.to_string())?;
        if s.trim() != "little" {
            return Err(format!("{}: unsupported byte order", path.display()));
        }
    }
    let name = names.iter().find(|n| n.ends_with("/data/0")).ok_or_else(|| format!("{}: not a voice pack", path.display()))?;
    let mut e = z.by_name(name).map_err(|e| e.to_string())?;
    if e.size() != WANT as u64 {
        return Err(format!("{}: the voice data is {} bytes, not {WANT}", path.display(), e.size()));
    }
    let mut buf = Vec::with_capacity(WANT);
    e.by_ref().take(WANT as u64).read_to_end(&mut buf).map_err(|e| e.to_string())?;
    let v: Vec<f32> = buf.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
    if v.len() * 4 != WANT || v.iter().any(|x| !x.is_finite()) {
        return Err(format!("{}: the voice data isn't usable", path.display()));
    }
    Ok(v)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::VOICES;

    /// The graphics-card voice's parts are what the processor voice speaks (phonemes and
    /// pauses, in order), and a pack that isn't one is an error, not a panic.
    #[test]
    fn a_line_spoken_before_is_kept_until_there_are_too_many() {
        let key = |t: &str| -> LineKey { (PathBuf::from("m"), "af_heart", t.to_string(), 1f64.to_bits()) };
        let mut s = Spoken::default();
        s.put(key("a"), Arc::new(vec![0.5; 3]));
        assert_eq!(s.get(&key("a")).as_deref(), Some(&vec![0.5; 3]));
        assert!(s.get(&(PathBuf::from("m"), "af_heart", "a".into(), 1.1f64.to_bits())).is_none(), "another pace is another sound");
        s.put(key("b"), Arc::new(vec![0.0; SPOKEN_SAMPLES - 1]));
        assert!(s.get(&key("a")).is_none(), "the oldest goes first");
        assert!(s.get(&key("b")).is_some());
        assert_eq!(s.samples, SPOKEN_SAMPLES - 1);
        s.put(key("c"), Arc::new(vec![0.0; SPOKEN_SAMPLES + 1]));
        assert!(s.get(&key("b")).is_some() && s.get(&key("c")).is_none(), "a line too long to keep pushes nothing out");
    }

    #[test]
    fn line_parts_and_voice_styles_without_the_model() {
        let dir = std::env::temp_dir().join(format!("ec-dub-parts-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let parts = line_parts(&dir, "Hello there. [pause 500] Goodbye.").unwrap();
        assert!(parts.iter().any(|p| matches!(p, Part::Phonemes(s) if !s.is_empty())), "{parts:?}");
        std::fs::write(dir.join(VOICES[0].file), b"PK\x03\x04 nope").unwrap();
        assert!(voice_styles(&dir, &VOICES[0]).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_voices_are_in_the_package_and_nothing_is_found_in_an_empty_folder() {
        for v in VOICES {
            assert!(package_files().iter().any(|f| f.name == v.file), "{} is not in the package", v.file);
        }
        assert!(package_files().iter().any(|f| f.name == WEIGHTS && f.size == WEIGHTS_SIZE));
        let dir = std::env::temp_dir().join(format!("ec-dub-empty-{}", std::process::id()));
        assert_eq!(find(&dir, &VOICES[0]), None);
        assert!(missing(&dir, &VOICES[0]).unwrap().contains(WEIGHTS));
        assert_eq!(KOKORO_RATE, RATE);
    }

    /// Real synthesis, when `EFFECTCRAFT_KOKORO_DIR` names a folder holding the model (as
    /// released: `config.json`, `kokoro-v1_0.pth`, `voices/af_heart.pt`). Skipped otherwise.
    #[test]
    fn speaks_with_the_real_model_when_there() {
        let Some(dir) = std::env::var_os("EFFECTCRAFT_KOKORO_DIR").map(PathBuf::from) else { return };
        let k = KokoroSynth::new(dir);
        let v = &VOICES[0];
        let t0 = std::time::Instant::now();
        let a = k.speak("Hello, and welcome to the show. Today we talk about rice.", v, 1.0).unwrap();
        let first = t0.elapsed();
        let t1 = std::time::Instant::now();
        let b = k.speak("Hello, and welcome to the show. Today we talk about rice.", v, 1.35).unwrap();
        let second = t1.elapsed();
        let secs = a.len() as f64 / f64::from(RATE);
        eprintln!(
            "kokoro: {secs:.2} s of speech; first call (with loading) {:.2} s, at 1.35x {:.2} s for {:.2} s of speech",
            first.as_secs_f64(),
            second.as_secs_f64(),
            b.len() as f64 / f64::from(RATE)
        );
        assert!((2.0..10.0).contains(&secs), "{secs}");
        assert!(b.len() < a.len(), "faster is shorter");
        let peak = a.iter().fold(0f32, |m, x| m.max(x.abs()));
        assert!(peak > 0.05, "{peak}");
        if let Some(out) = std::env::var_os("EFFECTCRAFT_KOKORO_WAV") {
            std::fs::write(out, crate::wav_bytes(&a, RATE).unwrap()).unwrap();
        }
        unload();
    }
}
