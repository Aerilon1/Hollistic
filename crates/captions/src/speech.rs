//! The speech recogniser seam: the engine asks for words, a recogniser installed by the app and
//! the CLI answers (`effectcraft-aibridge`'s `WorkerRecognizer`: Whisper and the MMS forced
//! aligner in Hollistic's ML worker). Nothing is installed on wasm32 or in tests unless a test
//! installs one.

use std::path::PathBuf;
use std::sync::{Arc, OnceLock, RwLock};

use serde::{Deserialize, Serialize};

/// What to recognise.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Request {
    /// A 16 kHz mono WAV.
    pub wav: PathBuf,
    /// Whisper model name ([`MODELS`]: `large-v3-turbo`, `small`…).
    pub model: String,
    /// ISO 639-1 code; `None` detects.
    pub language: Option<String>,
    /// Names and terms to prefer.
    pub hotwords: Vec<String>,
    /// Coax the recogniser into keeping fillers ("um", "uh") and repetitions.
    pub verbatim: bool,
    /// Refine word boundaries with the forced aligner.
    pub align: bool,
    /// `fast` (greedy) or `accurate` (beam search); empty: the recogniser's
    /// default (accurate on the GPU, fast on the CPU).
    #[serde(default)]
    pub quality: String,
    /// English words of any speech (Whisper's translate task, large-v3 or
    /// medium); never aligned.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub translate: bool,
    /// The precision the worker's Whisper runs in when it isn't bf16 on CUDA
    /// (`f16`; empty: bf16, the CPU, unknown). It names the transcript cache only: a read guesses
    /// it from the running worker's `ready`, a write takes the recognition's own ([`crate::cache`]).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub precision: String,
}

/// The recognition qualities a request may name ([`Request::quality`]).
pub const QUALITIES: [&str; 2] = ["fast", "accurate"];

/// One recognised word (seconds from the start of the WAV).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RWord {
    pub text: String,
    pub start: f64,
    pub end: f64,
    #[serde(default)]
    pub conf: f32,
}

/// One recogniser segment (for the hallucination filter).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RSegment {
    pub start: f64,
    pub end: f64,
    #[serde(default)]
    pub no_speech: f32,
    #[serde(default)]
    pub avg_logprob: f32,
    #[serde(default)]
    pub compression: f32,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct Recognised {
    pub language: String,
    pub engine: String,
    pub words: Vec<RWord>,
    pub segments: Vec<RSegment>,
    /// The aligner refined the word times.
    pub aligned: bool,
    /// Why alignment didn't run, when it didn't.
    pub note: String,
}

/// A speech recogniser.
pub trait Recognizer: Send + Sync {
    /// Why it can't run now (`Ok` when it can).
    fn check(&self) -> Result<(), String>;
    /// Recognise `req`. `progress(fraction, message)` returns false to cancel; a negative
    /// fraction only asks whether to go on.
    fn recognise(&self, req: &Request, progress: &dyn Fn(f64, &str) -> bool) -> Result<Recognised, String>;
    /// Word boundaries of `words` (in order) in a 16 kHz mono WAV: (start, end, confidence)
    /// seconds, one per word (`None` where the aligner couldn't place it).
    fn align(&self, wav: &std::path::Path, words: &[String], language: &str) -> Result<Vec<Option<(f64, f64, f32)>>, String>;
    /// Models the host knows: (name, downloaded, approximate size in MB).
    fn models(&self) -> Vec<(String, bool, u32)> {
        vec![]
    }
    /// Whether the forced aligner's weights are on disk (`None`: the host can't say).
    fn aligner_downloaded(&self) -> Option<bool> {
        None
    }
    /// The language spoken in `req.wav` (ISO 639-1; `""` when there's no
    /// speech). The default recognises it all; the ML worker's only detects.
    fn detect(&self, req: &Request, progress: &dyn Fn(f64, &str) -> bool) -> Result<String, String> {
        self.recognise(req, progress).map(|r| r.language)
    }
    /// Load model `model`'s weights (and the aligner) in the background so the
    /// next [`recognise`](Self::recognise) starts at once. Never waits; nothing to do by default.
    fn prewarm(&self, _model: &str) {}
    /// The speaker embedding (192-d, L2-normalised) of each of `spans`
    /// (`[start, end]` seconds from the start of `wav`, a 16 kHz mono WAV), in order. Find
    /// Speakers clusters them. `progress` as in [`recognise`](Self::recognise).
    fn speaker_embed(&self, _wav: &std::path::Path, _spans: &[[f64; 2]], _progress: &dyn Fn(f64, &str) -> bool) -> Result<Vec<Vec<f32>>, String> {
        Err("this recogniser can't tell speakers apart".into())
    }
}

/// The language most `answers` agree on (empty answers don't count); a tie goes
/// to the one heard first.
pub fn vote(answers: &[String]) -> Option<String> {
    let mut best: Option<(&str, usize)> = None;
    for a in answers.iter().filter(|a| !a.is_empty()) {
        let n = answers.iter().filter(|b| *b == a).count();
        if best.is_none_or(|(_, m)| n > m) {
            best = Some((a, n));
        }
    }
    best.map(|(a, _)| a.to_string())
}

fn slot() -> &'static RwLock<Option<Arc<dyn Recognizer>>> {
    static S: OnceLock<RwLock<Option<Arc<dyn Recognizer>>>> = OnceLock::new();
    S.get_or_init(|| RwLock::new(None))
}

/// Install (or remove) the process's recogniser.
pub fn install(r: Option<Arc<dyn Recognizer>>) {
    match slot().write() {
        Ok(mut g) => *g = r,
        Err(e) => *e.into_inner() = r,
    }
}

/// The installed recogniser.
pub fn recognizer() -> Option<Arc<dyn Recognizer>> {
    match slot().read() {
        Ok(g) => g.clone(),
        Err(e) => e.into_inner().clone(),
    }
}

/// The default model.
pub const DEFAULT_MODEL: &str = "large-v3-turbo";
/// Models offered, with their download size (MB): the Whisper models of the ML worker's registry
/// (`whisper-<name>`, Hugging Face `openai/whisper-<name>` safetensors; `aibridge`'s tests check
/// the two lists agree).
pub const MODELS: &[(&str, u32)] = &[("large-v3-turbo", 1618), ("large-v3", 3087), ("medium", 3056), ("small", 967), ("base", 290), ("tiny", 151)];

#[cfg(test)]
mod tests {
    use super::*;

    /// The language most windows heard; a tie goes to the first heard.
    #[test]
    fn the_language_vote_takes_the_majority() {
        let v = |a: &[&str]| vote(&a.iter().map(|s| s.to_string()).collect::<Vec<_>>());
        assert_eq!(v(&["en", "de", "en"]).as_deref(), Some("en"));
        assert_eq!(v(&["de", "en", "en"]).as_deref(), Some("en"));
        assert_eq!(v(&["", "de", "en"]).as_deref(), Some("de"));
        assert_eq!(v(&["", ""]), None);
        assert_eq!(v(&[]), None);
    }
}
