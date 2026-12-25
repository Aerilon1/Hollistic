//! The wire contract between Hollistic and its ML worker (`effectcraft-ml-worker`).
//!
//! JSON lines both ways, the same envelope the earlier model bridges used (`docs/ml-protocol.md`):
//!
//! - **in** (the worker's stdin): `{"id": n, "cmd": "...", ...params}` ([`Request`]),
//!   `{"cmd": "cancel", "job": n}` and `{"cmd": "quit"}` ([`Message`]).
//! - **out** (its stdout): `{"event": "ready", ...}` once, then per request any number of
//!   `{"id": n, "event": "progress", ...}` and exactly one of `done` (with `result`), `error`
//!   (with an [`ErrorKind`]) or `cancelled` ([`Event`]).
//!
//! Only serde and serde_json: `aibridge` (layer 4, built for wasm32) and the worker library
//! (`crates/ml`) both depend on this crate. Unknown fields are ignored on both sides, so new
//! optional fields never break an older peer; [`PROTOCOL`] changes only when a field changes
//! meaning or a reply loses one.

#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unimplemented, clippy::todo, clippy::unreachable)]

use serde::de::DeserializeOwned;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::{Map, Value};
use std::collections::BTreeMap;

// The frame files the app and the worker exchange.
pub mod exchange;
// The Whisper languages by name (the Auto Captions popover).
pub mod languages;
// The hardware allowance (`hello.allowance`).
pub mod allowance;
pub mod emulate;
pub use allowance::Allowance;
// `flow` and `interp`'s flow file.
pub mod flow;
pub use flow::{FLOW_UNITS, FlowFormat, FlowParams, FlowReplace, FlowReply};
// Remove Background's `cutoutEmbed` / `cutoutDecode` (SAM 2.1).
pub mod cutout;
pub use cutout::{
    CUTOUT_FILES, CUTOUT_LOW_SIDE, CUTOUT_MASK_SIDE, CUTOUT_MEMORY_FILES, CUTOUT_MODELS, CutoutDecodeParams, CutoutDecodeReply, CutoutDirection,
    CutoutEmbedParams, CutoutEmbedReply, CutoutFrameIn, CutoutFrameOut, CutoutPoint, CutoutPropagateParams, CutoutPropagateReply, CutoutSeed,
    DEFAULT_CUTOUT_MODEL, EMBEDDING_VALUES, HIGH_RES_VALUES,
};
// Remove Background's soft edges (`matteRefine`).
pub mod matte;
// The kernel facts of `ready` / `hello`.
pub mod kernels;
pub use kernels::{GpuKernels, KernelProbe, ProbeKind};
// The speech models' precision per card.
pub mod precision;
pub use matte::{
    DEFAULT_MATTE_MODEL, MATTE_FILES, MATTE_MODELS, MATTE_OVERLAP, MATTE_TILE, MATTE_TILE_ABOVE, MATTE_UNKNOWN, MatteRefineParams, MatteRefineReply,
};

/// The MMS forced aligner (`mms-fa`) in the models folder; the worker also uses a
/// copy in PyTorch's hub cache ([`torch_hub_dir`]) named [`ALIGNER_HUB_FILE`], either only at
/// exactly [`ALIGNER_BYTES`]. The app reads these to tell whether "Exact word timing" downloads.
pub const ALIGNER_FILE: &str = "mms/model.pt";
/// See [`ALIGNER_FILE`].
pub const ALIGNER_HUB_FILE: &str = "model.pt";
/// See [`ALIGNER_FILE`].
pub const ALIGNER_BYTES: u64 = 1_262_047_414;

/// PyTorch's hub checkpoints folder: `$TORCH_HOME/hub/checkpoints`, else
/// `$XDG_CACHE_HOME/torch/hub/checkpoints`, else `~/.cache/torch/hub/checkpoints` (as
/// `torch.hub.get_dir()` finds it). `var` reads the environment. (Moved here from the
/// worker's `models` so the app finds the same folder.)
pub fn torch_hub_dir(var: &dyn Fn(&str) -> Option<std::ffi::OsString>) -> Option<std::path::PathBuf> {
    let var = |k: &str| var(k).filter(|v| !v.is_empty()).map(std::path::PathBuf::from);
    let home = var("TORCH_HOME")
        .or_else(|| var("XDG_CACHE_HOME").map(|c| c.join("torch")))
        .or_else(|| var("USERPROFILE").or_else(|| var("HOME")).map(|h| h.join(".cache").join("torch")))?;
    Some(home.join("hub").join("checkpoints"))
}

/// The protocol version the worker reports in `ready` and `hello`. The host refuses a worker
/// whose version differs (an old exe next to a new app).
pub const PROTOCOL: u32 = 1;

/// The non-system DLLs a `cuda`-built `effectcraft-ml-worker.exe` needs before `main` runs,
/// measured with `dumpbin /dependents` on a `CUDA_COMPUTE_CAP=120` build against CUDA 13.0
/// (2026-10-10): the exe imports `cublas64_13.dll` and `curand64_10.dll`, and `cublas64_13.dll`
/// imports `cublasLt64_13.dll` (the others import only `KERNEL32.dll`). Windows refuses to start
/// the exe when one is missing (`STATUS_DLL_NOT_FOUND`). The host (`aibridge`) reads the exe's
/// real import table before spawning it and reports what is missing; this list is what its
/// runtime check expects in the runtime's CUDA `bin` folder. The linker drops unused import
/// libraries, so `cudart`, `nvrtc` and `cufft` are not needed by Candle's kernels as built today;
/// re-measure after a Candle upgrade or when a model needs cuDNN. The CPU build imports only
/// system DLLs.
/// The exe now delay-loads its two ([`CUDA_DELAY_LOADED`]): it starts without them
/// and runs the models on the CPU, and the worker checks they're there before Candle opens the GPU
/// (a delay-loaded DLL missing at its first call is a crash, not an error).
pub const CUDA_WORKER_IMPORTS: &[&str] = &["cublas64_13.dll", "cublasLt64_13.dll", "curand64_10.dll"];

/// The CUDA DLLs a `cuda`-built worker exe imports itself, delay-loaded
/// (`apps/effectcraft-ml-worker/build.rs` holds the same list; a test keeps them equal). The rest of
/// [`CUDA_WORKER_IMPORTS`] comes with them (cuBLAS imports `cublasLt64_13.dll`).
pub const CUDA_DELAY_LOADED: &[&str] = &["cublas64_13.dll", "curand64_10.dll"];

/// Why a CUDA build runs the models on the CPU when CUDA DLLs are `missing` (the
/// worker's `deviceError` and kernel-probe reason, and the host's report).
/// Plain words, and the add-on that brings the files.
pub fn cuda_dlls_missing_reason(missing: &[String]) -> String {
    format!("{CUDA_FILES_MISSING} ({}): {GET_AI_LIBRARIES}", missing.join(", "))
}

/// How [`cuda_dlls_missing_reason`] starts.
pub const CUDA_FILES_MISSING: &str = "the graphics card's AI files are missing";

/// The fix both CPU reasons end with.
pub const GET_AI_LIBRARIES: &str = "get the AI libraries again in Help ▸ AI Add-ons";

/// Why the worker is started on the CPU after a CUDA DLL in `dir` was found but
/// didn't load (the worker died with a delay-load exception).
pub fn cuda_dll_unloadable_reason(dir: &str) -> String {
    format!("an AI file for the graphics card in {dir} won't load (damaged or the wrong version): {GET_AI_LIBRARIES}")
}

/// The CUDA driver: not imported, but loaded by Candle (`cudarc`) when the worker opens the
/// device; missing → the worker starts and reports `device: "cpu"` with a reason.
pub const CUDA_DRIVER_DLL: &str = "nvcuda.dll";

/// What the user can do when command `cmd` ran out of video memory (the worker
/// puts it in front of an `oom` error's message, so every feature's error line says it).
pub fn oom_hint(cmd: &str) -> &'static str {
    match cmd {
        "interp" => {
            "Out of video memory: these frames hold the nearest frame (a render using them stops); free GPU memory (Help > AI Add-ons > Details for experts) or pick a lighter interpolation model"
        }
        "upscale" => "Out of video memory: pick a lighter upscale model or the 2x factor (File > Interpret Footage > AI Processing)",
        "restore" => "Out of video memory: use fewer or lighter restoration models in the chain",
        "segment" | "detect" | "cuts" | "dedup" | "flow" | "cutoutEmbed" | "cutoutDecode" | "cutoutPropagate" => {
            "Out of video memory: pick a smaller model, or free GPU memory (Help > AI Add-ons > Details for experts)"
        }
        "recognise" | "transcribe" | "align" | "similarity" | "speakerEmbed" => {
            "Out of video memory: pick a smaller speech model, or close other programs using the GPU"
        }
        _ => "Out of video memory: free GPU memory (Help > AI Add-ons > Details for experts) or close other programs using the GPU",
    }
}

/// A request's id, chosen by the host; events about it carry the same id. `cancel` names it.
pub type JobId = u64;

/// Why a request failed. The host picks its fallback from it: `oom` → a smaller model or fewer
/// takes, `missing_model` → offer the download, `bad_request` → a bug in the caller, `internal`
/// → show the message and the log.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ErrorKind {
    /// The GPU (or the host) ran out of memory.
    Oom,
    /// A model's weights are not in the models folder.
    MissingModel,
    /// Unknown command, missing or invalid parameters, a duplicate job id.
    BadRequest,
    /// Anything else: I/O, a failed download or checksum, a model error, a caught panic.
    #[default]
    Internal,
}

impl ErrorKind {
    pub fn as_str(self) -> &'static str {
        match self {
            ErrorKind::Oom => "oom",
            ErrorKind::MissingModel => "missing_model",
            ErrorKind::BadRequest => "bad_request",
            ErrorKind::Internal => "internal",
        }
    }

    /// Lenient: an unknown kind (from a newer worker) reads as `internal`.
    pub fn parse(s: &str) -> ErrorKind {
        match s {
            "oom" => ErrorKind::Oom,
            "missing_model" => ErrorKind::MissingModel,
            "bad_request" => ErrorKind::BadRequest,
            _ => ErrorKind::Internal,
        }
    }
}

impl std::fmt::Display for ErrorKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl Serialize for ErrorKind {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(self.as_str())
    }
}

impl<'de> Deserialize<'de> for ErrorKind {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let s = String::deserialize(d)?;
        Ok(ErrorKind::parse(&s))
    }
}

/// The parameters of a command a later version of the worker defines (the reserved commands
/// below): any JSON object, kept as is. Each command gets a typed struct when it is implemented.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Params(pub Map<String, Value>);

/// `hello`: the worker's identity, device and versions ([`HelloReply`]).
///
/// `aiMemory` (optional; `"automatic"`, `"conservative"` or `"generous"`): the AI
/// memory setting the worker's [`ProfileSummary`] follows from now on (absent: unchanged).
/// `allowance` (optional, [`Allowance`]): the hardware allowance.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HelloParams {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ai_memory: Option<String>,
    /// The hardware allowance the worker keeps to from now on (absent: unchanged;
    /// `{}`: nothing limited).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub allowance: Option<Allowance>,
}

/// `unload`: drop loaded models and give their memory back ([`UnloadReply`]).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct UnloadParams {
    /// Model ids to unload; absent: all of them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub models: Option<Vec<String>>,
    /// Unload pinned models too (Free GPU Memory: the user asked for everything to
    /// go; the pins stay recorded and hold again once the models load). Without it a pinned
    /// model stays loaded. An older worker ignores it (it has no pins).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub force: bool,
}

/// `keep`: while `keep` is true, idle unloading is off (Speech Studio's preload) ([`KeepReply`]).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct KeepParams {
    pub keep: bool,
}

/// `queue`: the model lane's line, what runs and what waits ([`QueueReply`]).
/// Takes no parameters; answered at once, and not counted as activity.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct QueueParams {}

/// `memory`: the worker's video-memory plan, what its loaded models hold and the
/// measured cost table ([`MemoryReply`]). Takes no parameters; answered at once, and not counted
/// as activity. A worker from before it answers `bad_request`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct MemoryParams {}

/// `pin`: keep `models` loaded for a feature in use ([`PinReply`]): a pinned model
/// is never unloaded to make room for another job, nor when the worker idles; only `unload` with
/// `force` drops it (the pin stays and holds again once it loads). A pin may name a model that
/// isn't loaded yet. Pins whose costs would pass half the worker's budget are refused. Answered
/// at once. A worker from before it answers `bad_request`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PinParams {
    #[serde(default)]
    pub models: Vec<String>,
    /// Who pins them (`"Speech Studio"`, `"Auto Captions"`, `"AI frames"`): one pin per model and
    /// reason; `unpin` with the same reason releases it.
    #[serde(default)]
    pub reason: String,
}

/// `unpin`: release the pins `reason` holds on `models` (absent: on every model;
/// `reason` absent: every reason's) ([`UnpinReply`]). Answered at once.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct UnpinParams {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub models: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

/// `preload`: load `models` (registry or load ids, as `hello.loaded` names them)
/// ahead of time, each with the options its own command loads it with ([`PreloadReply`]). A model
/// lane command, sent at the `prefetch` class: it never unloads a model used in the last minute
/// or a pinned one to make room (a model that doesn't fit fails with "no room").
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PreloadParams {
    #[serde(default)]
    pub models: Vec<String>,
}

/// `check`: which registry models are present ([`CheckReply`]).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CheckParams {
    /// Model ids to report; absent: the whole registry.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub models: Option<Vec<String>>,
    /// Also hash present files against the registry's SHA-256 (slow for big weights; reports
    /// progress and can be cancelled).
    #[serde(default, skip_serializing_if = "is_false")]
    pub verify: bool,
}

/// `download`: fetch a registry model into its folder, verified ([`DownloadReply`]).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DownloadParams {
    /// The registry id.
    pub model: String,
    /// URL prefix for entries whose source is a relative path; absent: the worker's
    /// `--weights-mirror`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mirror: Option<String>,
}

fn is_false(b: &bool) -> bool {
    !*b
}

// Speech recognition commands.

/// An audio file the worker reads, whole or one part of it: on the wire either a path
/// (`"C:\take.wav"`) or `{"path": …, "start": s, "end": s}` (seconds; either bound may be
/// absent). The worker reads WAV (PCM 8/16/24/32-bit, float 32/64, any rate and channel count) and
/// mixes it to 16 kHz mono.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum AudioRef {
    Path(String),
    Span {
        path: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        start: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        end: Option<f64>,
    },
}

impl AudioRef {
    pub fn path(&self) -> &str {
        match self {
            AudioRef::Path(p) | AudioRef::Span { path: p, .. } => p,
        }
    }

    /// The part to read in seconds (`None`: from the start / to the end).
    pub fn span(&self) -> (Option<f64>, Option<f64>) {
        match self {
            AudioRef::Path(_) => (None, None),
            AudioRef::Span { start, end, .. } => (*start, *end),
        }
    }
}

impl From<&str> for AudioRef {
    fn from(p: &str) -> AudioRef {
        AudioRef::Path(p.into())
    }
}

/// `similarity`: speaker-embedding cosine similarity of each input to a reference voice
/// ([`SimilarityReply`]). Speech Studio scores its takes with it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SimilarityParams {
    /// The reference voice (its embedding is cached by path, size, modification time and span).
    pub reference: AudioRef,
    /// The clips to score: one reference, or a list (scores come back in the same order).
    #[serde(deserialize_with = "one_or_many")]
    pub inputs: Vec<AudioRef>,
}

/// `speakerEmbed`: the speaker embedding of each span of one audio file
/// ([`SpeakerEmbedReply`]). Auto Captions' Find Speakers clusters them into speakers.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SpeakerEmbedParams {
    /// The audio (WAV; any rate and channel count), read once.
    pub audio: AudioRef,
    /// The spans to embed: `[start, end]` seconds from the start of `audio`, in any order.
    pub spans: Vec<[f64; 2]>,
}

/// `separate`: the voice of an audio file, apart from the noise, music and room
/// behind it ([`SeparateReply`]). Voice Isolation (the effect, Layer > Audio > Isolate Voice) and
/// Speech Studio's "Isolate voice first" use it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SeparateParams {
    /// The input: a WAV file (any rate and channel count; the host writes float32 at its mix rate).
    pub input: String,
    /// Where the voice goes: a float32 WAV at the input's rate, channel count and length.
    pub output: String,
    /// The separator: [`SEPARATE_MODELS`] (`dfn3`: DeepFilterNet3 speech enhancement.
    /// `htdemucs`: the hybrid transformer source separator's vocals stem).
    pub model: String,
    /// `fast` for `dfn3`; `best` for `htdemucs` (its voice through DFN3 too; absent or
    /// `music`: the stem
    /// alone).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mode: Option<String>,
    /// Keep the background at most this many dB down (absent or 0: no limit).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub atten_limit_db: Option<f32>,
}

/// `synthesise`: English speech from Kokoro-82M on the worker's device (Dub to English on
/// the graphics card), several lines per request ([`SynthesiseReply`]). The host turns the text
/// into Kokoro phonemes; the worker speaks them. Every field has a default so a bare request still
/// reads (and is refused with a reason).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct SynthesiseParams {
    /// The Kokoro package folder (`config.json`, `kokoro-v1_0.pth`, the voice packs).
    pub dir: String,
    /// The voice pack file (`af_heart.pt`), beside the model or in `voices/`.
    pub voice: String,
    pub lines: Vec<SynthLine>,
    /// Where the samples go: float32 little-endian, mono at [`SYNTH_RATE`], the lines one after
    /// another ([`SynthesiseReply::samples`] says how many each has).
    pub output: String,
}

/// One line of a [`SynthesiseParams`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct SynthLine {
    /// Its parts in order: phoneme strings and pauses.
    pub parts: Vec<SynthPart>,
    /// Its pace (1 = the voice's own; 0.5–2).
    pub speed: f64,
    /// The seconds it has before the next line: a line spoken longer than that is spoken faster
    /// (up to `max_speed`) in the same pass. `None`: as it comes.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub room: Option<f64>,
    /// The most it may be sped up to fit `room`, times `speed`.
    pub max_speedup: f64,
}

/// A part of a [`SynthLine`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum SynthPart {
    Phonemes(String),
    Pause { millis: u32 },
}

/// The sample rate of `synthesise`'s output.
pub const SYNTH_RATE: u32 = 24_000;

/// `synthesise`'s result.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct SynthesiseReply {
    pub output: String,
    /// Samples of each line, in order.
    pub samples: Vec<usize>,
    /// The pace each line was finally spoken at.
    pub speeds: Vec<f64>,
    /// Where it ran: `cuda` or `cpu`.
    pub device: String,
}

/// The separators `separate` knows.
pub const SEPARATE_MODELS: &[&str] = &["dfn3", "htdemucs"]; // htdemucs

/// `enhance`: speech enhancement of an audio file ([`EnhanceReply`]): Sidon
/// (restoration to 48 kHz) or ClearVoice (denoise and / or restore), Speech Studio's Enhancer and
/// Voice Isolation's Restore.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EnhanceParams {
    /// The input: a WAV file (any rate and channel count; the channels are averaged).
    pub input: String,
    /// Where the result goes: a float32 WAV, 48 kHz, mono.
    pub output: String,
    /// The enhancer: [`ENHANCE_ENGINES`]; absent: `sidon`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine: Option<String>,
    /// ClearVoice: remove background noise (absent: on). Sidon ignores it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub denoise: Option<bool>,
    /// ClearVoice: restore to studio quality (absent: on). Sidon ignores it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub restore: Option<bool>,
    /// Sidon only: chunks `[from, to)` of the whole input's grid (`to` past the last
    /// chunk: to the end), one card's share of a run split across two; the output holds those
    /// chunks' samples as the whole run has them before its length is fixed ([`EnhanceReply::n_out`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chunks: Option<[u32; 2]>,
    /// Sidon: the grid's chunk (samples at 16 kHz; absent: the retry level's).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chunk: Option<u32>,
}

/// The enhancers `enhance` knows.
pub const ENHANCE_ENGINES: &[&str] = &["sidon", "clearvoice"];

/// The registry ids each `enhance` engine loads (installed by hand; `check` lists
/// them, Speech Studio's status row reads that).
pub const ENHANCE_SIDON_MODELS: &[&str] = &["sidon-fe", "sidon-dec"];
pub const ENHANCE_CLEARVOICE_MODELS: &[&str] = &["clearvoice-se", "clearvoice-sr"];

/// The shortest clip `enhance` takes (seconds): shorter ones come back silent or
/// fail inside the networks.
pub const ENHANCE_MIN_SECONDS: f64 = 0.25;

/// `recognise`: words with times and confidence, segments and the language of a clip, with
/// Whisper ([`RecogniseReply`]). Auto Captions and Remove Filler Words use it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RecogniseParams {
    /// The audio (WAV; any rate and channel count).
    pub audio: AudioRef,
    /// Whisper model name (`large-v3-turbo`, `large-v3`, `medium`, `small`, `base`, `tiny`) or
    /// its registry id (`whisper-large-v3-turbo`); absent: `large-v3-turbo`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// ISO 639-1 code (`en`, `de`, …); absent, empty or `auto`: detected from the first 30 s of
    /// speech.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,
    /// Names and terms to prefer (the clip's vocabulary), sent with every 30 s window.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub hotwords: Vec<String>,
    /// Keep fillers ("um", "uh") and repetitions: a filler-style hint and no suppressed
    /// non-speech tokens.
    #[serde(default, skip_serializing_if = "is_false")]
    pub verbatim: bool,
    /// The style hint sent after the hotwords; absent: a punctuated English sentence for English,
    /// a filler-rich one in verbatim mode, nothing otherwise; `""`: none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hint: Option<String>,
    /// Cut silences out before recognising (300 ms minimum silence, 200 ms padding;
    /// — the detector is [`Self::vad_model`]). Default true.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vad: Option<bool>,
    /// Retry a window at higher temperatures when its decode looks wrong (low confidence or a
    /// repetition loop). Default true.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fallback: Option<bool>,
    /// Only detect the language (from the first 30 s of speech): the reply has
    /// `language` and `languageProbability`, no words or segments. Auto Captions detects once
    /// per job this way and hands every piece of a long file the same language.
    #[serde(default, skip_serializing_if = "is_false")]
    pub language_only: bool,
    /// Time the worker's stages and return them as `timings` in the reply.
    #[serde(default, skip_serializing_if = "is_false")]
    pub timings: bool,
    /// How the words get their times: `dtw` (absent: Whisper's own timing over
    /// its cross-attention) or `segment` (spread over their segment by characters, for a host
    /// that aligns the words afterwards anyway).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub word_times: Option<WordTimes>,
    /// `fast` (greedy decoding) or `accurate` (beam search, beam 5); absent:
    /// accurate on a CUDA worker, fast on the CPU ([`Quality::resolve`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quality: Option<Quality>,
    /// Which voice detector cuts the silences when `vad` is on: `neural` (the
    /// Silero VAD, registry id `silero-vad`; the energy detector when it isn't downloaded or
    /// fails) or `energy`. Absent: neural.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vad_model: Option<VadModel>,
    /// `transcribe` (absent) or `translate`: English words of foreign speech
    /// (Whisper's own translation task). Translate needs `large-v3` or `medium` (else
    /// `bad_request`; `large-v3-turbo` wasn't trained for it) and always times the words by
    /// `dtw` (an aligner can't align a translation).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub task: Option<Task>,
    /// Part of a recognition split across two cards ([`RecogniseSplit`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub split: Option<RecogniseSplit>,
}

/// A recognition split across two cards (the host's `aibridge::split`): first a
/// plan (the voice detection, the cut into pieces and the language; nothing decoded), then one
/// share of the pieces per card. Both answer a [`RecogniseReply`]; a share's segments and words are
/// its pieces' only.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RecogniseSplit {
    /// The plan: [`RecogniseReply::pieces`] and [`RecogniseReply::regions`], no words.
    #[serde(default, skip_serializing_if = "is_false")]
    pub plan: bool,
    /// The neural voice detector's speech regions (samples of the 16 kHz audio) the plan answered:
    /// a share uses them instead of detecting again. Empty: the request's own detection.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub regions: Vec<[u64; 2]>,
    /// The share's pieces `[from, to)` of the cut (absent: all).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub share: Option<[u32; 2]>,
    /// Whisper's precision for every request of the split (`f16`), whatever the card's own.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub precision: Option<String>,
}

/// [`RecogniseParams::task`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Task {
    /// Words in the language spoken.
    #[default]
    Transcribe,
    /// English words, whatever the language spoken.
    Translate,
}

/// [`RecogniseParams::vad_model`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum VadModel {
    /// The Silero VAD (music and noise aren't speech), else the energy detector.
    #[default]
    Neural,
    /// The energy detector (10 ms levels against an adaptive threshold).
    Energy,
}

/// [`RecogniseParams::quality`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Quality {
    /// Greedy decoding.
    Fast,
    /// Beam search (beam 5, patience 1).
    Accurate,
}

impl Quality {
    /// The quality a request gets: the one asked for, else accurate on a CUDA worker and fast
    /// on the CPU (whose beam search would take about five times as long).
    pub fn resolve(asked: Option<Quality>, cuda: bool) -> Quality {
        asked.unwrap_or(if cuda { Quality::Accurate } else { Quality::Fast })
    }

    /// The wire name (`fast`, `accurate`).
    pub fn name(self) -> &'static str {
        match self {
            Quality::Fast => "fast",
            Quality::Accurate => "accurate",
        }
    }

    /// The quality named `s` (the wire names).
    pub fn parse(s: &str) -> Option<Quality> {
        match s.trim().to_ascii_lowercase().as_str() {
            "fast" => Some(Quality::Fast),
            "accurate" => Some(Quality::Accurate),
            _ => None,
        }
    }
}

/// [`RecogniseParams::word_times`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum WordTimes {
    /// Dynamic time warping over the alignment heads' cross-attention (the default).
    #[default]
    Dtw,
    /// Provisional: each segment's span shared among its words by their length.
    Segment,
}

/// One recognised word. Times are seconds from the start of the audio reference (its `start`
/// when it is a span).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RWord {
    /// The word with its punctuation, without surrounding spaces.
    pub text: String,
    pub start: f64,
    pub end: f64,
    /// Mean token probability (0..1).
    #[serde(default)]
    pub conf: f32,
    /// Index of its segment in `segments`.
    #[serde(default)]
    pub seg: u32,
}

/// One recogniser segment (a stretch between two of Whisper's timestamps), with the statistics
/// the host's hallucination filter reads.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RSegment {
    pub start: f64,
    pub end: f64,
    /// Its text, trimmed.
    #[serde(default)]
    pub text: String,
    /// Probability that its window holds no speech.
    #[serde(default)]
    pub no_speech: f32,
    /// Average log-probability of its window's tokens.
    #[serde(default)]
    pub avg_logprob: f32,
    /// Compression ratio of its window's text (above 2.4: a repetition loop).
    #[serde(default)]
    pub compression: f32,
    /// Temperature of the decode that produced it (0 unless a fallback ran).
    #[serde(default)]
    pub temperature: f32,
}

/// `recognise`'s result.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct RecogniseReply {
    /// The language used (detected or given), ISO code.
    pub language: String,
    /// The detection's probability (1 when the language was given).
    pub language_probability: f32,
    /// Human-readable engine name (`whisper large-v3-turbo`).
    pub engine: String,
    /// The model's registry id.
    pub model: String,
    pub words: Vec<RWord>,
    pub segments: Vec<RSegment>,
    /// Seconds of audio read.
    pub duration: f64,
    /// Seconds of it the VAD kept as speech.
    pub speech: f64,
    /// Seconds per worker stage (`vad`, `mel`, `encoder`, `decode`, `dtw`), only
    /// when the request set `timings`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub timings: Option<BTreeMap<String, f64>>,
    /// A split's plan ([`RecogniseSplit::plan`]): the pieces (mel frames of the
    /// speech stream) and the neural detector's regions (samples; empty: the energy detector's).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pieces: Option<Vec<[u32; 2]>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub regions: Option<Vec<[u64; 2]>>,
}

/// `transcribe`: the plain text of a clip (Speech Studio checks its takes against the script)
/// ([`TranscribeReply`]). The same parameters as `recognise` (word timing is skipped).
pub type TranscribeParams = RecogniseParams;

/// `transcribe`'s result.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct TranscribeReply {
    /// The whole text, trimmed.
    pub text: String,
    pub language: String,
    pub language_probability: f32,
    pub model: String,
    /// The segments with their text and times (no words).
    pub segments: Vec<RSegment>,
    pub duration: f64,
}

// Forced alignment.

/// `align`: exact word boundaries of a known transcript in a clip, with the MMS forced aligner
/// (wav2vec2 CTC + Viterbi) ([`AlignReply`]). Auto Captions refines Whisper's word times with
/// it, one segment at a time.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AlignParams {
    /// The audio (WAV; any rate and channel count). A span limits what is read; segment times
    /// are still seconds from the start of the file.
    pub audio: AudioRef,
    /// ISO 639-1 code of the transcript. Informational: every script is romanised the same way.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,
    /// The pieces to align, each over its own stretch of the audio.
    pub segments: Vec<AlignSegment>,
    /// Time the worker's stages and return them as `timings` in the reply.
    #[serde(default, skip_serializing_if = "is_false")]
    pub timings: bool,
}

/// One stretch of audio and the words said in it, in order.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AlignSegment {
    /// Seconds from the start of the file; absent: the start of the audio read.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub start: Option<f64>,
    /// Seconds from the start of the file; absent: the end of the audio read.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub end: Option<f64>,
    /// The words as written (punctuation and case are ignored; other scripts are romanised).
    pub words: Vec<String>,
}

/// Where one word was placed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AlignedWord {
    /// Seconds from the start of the file.
    pub start: f64,
    pub end: f64,
    /// Mean probability of its letters on the aligned path (0..1).
    pub conf: f32,
}

/// `align`'s result.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct AlignReply {
    /// One entry per input word, the segments' words in order; `null` where the word has no
    /// letters the aligner knows (numbers, symbols) or its segment couldn't be aligned (more
    /// letters than the audio has frames, less than 0.1 s of audio).
    pub words: Vec<Option<AlignedWord>>,
    /// The aligner's registry id.
    pub model: String,
    /// Seconds per worker stage (`emission`, `viterbi`), only when the request
    /// set `timings`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub timings: Option<BTreeMap<String, f64>>,
}

// Frame interpolation.

/// `interp`: in-between frames of a pair of frames ([`InterpReply`]). Frames travel as files
/// in the shared temp folder: float16 little-endian, row-major `height × width × channels`,
/// straight (not premultiplied) colour, channel 4 = alpha (opaque frames travel as 3 channels).
/// One output file per timestep, in the same format and channel count.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct InterpParams {
    /// The interpolation model (`rife4.22`, `rife4.25`; see [`INTERP_MODELS`]). Absent:
    /// [`DEFAULT_INTERP_MODEL`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    pub width: u32,
    pub height: u32,
    /// 3 (RGB) or 4 (RGBA: the alpha plane is interpolated by a second pass). Absent: 3.
    #[serde(default = "three", skip_serializing_if = "is_three")]
    pub channels: u8,
    /// The first and second frame's files. A frame without a file is taken from the frames the
    /// worker keeps, by its key (`aKey`, `bKey`); when it no longer has it the reply says
    /// `miss`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub a: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub b: Option<String>,
    /// The host's ids for the two frames: the worker keeps the last few frames it was sent by
    /// key, so consecutive pairs of a sequence (which share a frame) and further timesteps of
    /// one pair skip the transfer. Absent: the frame isn't kept.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub a_key: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub b_key: Option<u64>,
    /// Timesteps (0..1 of the way from `a` to `b`): one number or a list.
    #[serde(deserialize_with = "one_or_many_f64")]
    pub t: Vec<f64>,
    /// Output files, one per timestep: one path or a list.
    #[serde(deserialize_with = "one_or_many_string")]
    pub out: Vec<String>,
    /// float16 model (default true). Frames larger than 1920×1080 always run float32 at scale 0.5.
    #[serde(default = "yes", skip_serializing_if = "is_true")]
    pub half: bool,
    /// Ensemble (both directions averaged) when the model has an ensemble export.
    #[serde(default, skip_serializing_if = "is_false")]
    pub ensemble: bool,
    /// Flow pyramid scale: 0.5 (large motion, 4K), 1 or 2 (small motion, low resolution).
    /// Absent: 0.5 above 1920×1080, else 1 (or the dynamic pick).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scale: Option<f64>,
    /// Pick the scale per pair from the pair's similarity (SSIM at ≤ 256 px): 0.5 for big
    /// changes, 2 for near-duplicates.
    #[serde(default, skip_serializing_if = "is_false")]
    pub dynamic_scale: bool,
    /// A flow file (`flow`'s layout, [`flow`]) for a two-graph model's synthesis
    /// instead of (part of) its flow graph's output; the grid must be the one the request pads to.
    /// Other models ignore it (the reply's `flowUsed` says).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub flow_file: Option<String>,
    /// `flow_file`'s format (absent: float32).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub flow_format: Option<FlowFormat>,
    /// What `flow_file` replaces (absent: all of it).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub flow_replace: Option<FlowReplace>,
}

/// `interp`'s result.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct InterpReply {
    /// The files written, in the order of `t`. Empty with `miss`.
    pub outputs: Vec<String>,
    /// A frame came without a file and the worker no longer holds its key: send both files.
    #[serde(skip_serializing_if = "is_false")]
    pub miss: bool,
    /// The registry id of the network that ran (it names the variant: scale, precision).
    pub model: String,
    pub scale: f64,
    pub half: bool,
    pub ensemble: bool,
    /// `cuda` or `cpu`: the ONNX Runtime execution provider.
    pub provider: String,
    /// Milliseconds of work (reading, the network, writing).
    pub ms: f64,
    /// How many of the two frames came from the worker's memory.
    pub reused: u8,
    /// The request's `flowFile` was used (false: none, or a model that ignores it).
    #[serde(skip_serializing_if = "is_false")]
    pub flow_used: bool,
}

/// The interpolation models the worker knows (`interp`'s `model`). ten
/// older RIFE versions are deleted: only 4.22 and 4.25 stay. GMFSS Fortuna
/// (`gmfss-union`) is gone too (it ran out of memory on 6 GB cards).
pub const INTERP_MODELS: &[&str] = &["rife4.22", "rife4.25"];

/// The files (relative to the frame weights folder) that make `model` installed at its
/// default precision: `<m>/<m>-fp16.onnx`.
pub fn interp_default_files(model: &str) -> Vec<String> {
    vec![format!("{model}/{model}-fp16.onnx")]
}

/// `interp`'s model when none is named (RIFE 4.25; RIFE 4.22 before 2026-10-11). The
/// worker runs RIFE 4.22 instead when no 4.25 export is installed and a 4.22 one is.
pub const DEFAULT_INTERP_MODEL: &str = "rife4.25";

// Upscaling (Interpret Footage ▸ AI Processing).

/// `upscale`: one frame 2× or 4× larger ([`UpscaleReply`]). The input travels like `interp`'s
/// frames (float16 little-endian, row-major `height × width × channels`, straight colour, 3 or 4
/// channels); the output is `factor ×` the size with the same channel count, in
/// [`FrameFormat`] `format` (default `u16`: 0..1 as 0..65535, the models clamp to 0..1 anyway).
/// Alpha (4 channels) is not run through the model: it is resized bilinearly.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct UpscaleParams {
    /// The upscaling model ([`UPSCALE_MODELS`]).
    /// Absent: [`DEFAULT_UPSCALE_MODEL`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// 2 or 4 (a 2× model runs twice for 4×; a 4× model runs once, and for 2× its
    /// result is halved). Absent: 2.
    #[serde(default = "two", skip_serializing_if = "is_two")]
    pub factor: u8,
    pub width: u32,
    pub height: u32,
    /// 3 (RGB) or 4 (RGBA). Absent: 3.
    #[serde(default = "three", skip_serializing_if = "is_three")]
    pub channels: u8,
    /// The frame's file.
    pub input: String,
    /// The output file (replaced).
    pub out: String,
    /// The output's sample format. Absent: `u16`.
    #[serde(default, skip_serializing_if = "is_default")]
    pub format: FrameFormat,
    /// float16 model when one is installed (default true), else float32.
    #[serde(default = "yes", skip_serializing_if = "is_true")]
    pub half: bool,
    /// A temporal upscaler's place in a sequence ([`UpscaleSequence`]; RealViformer).
    /// Absent: the frame alone (the sequence's first-frame step). Other models ignore it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sequence: Option<UpscaleSequence>,
}

/// Where a temporal upscaler's frame sits in its sequence. The worker keeps the
/// carried state (the previous frame and the recurrent features) per `key`, tagged with the
/// identity of the frames it has seen: the frame steps on from the kept state when its tag is
/// `after`; otherwise it replays `history` first (a seek, another sequence ran meanwhile, a new
/// worker), and with no history it is refused (`badRequest`: the client resends with it). The
/// client picks the tags (the frames' contents, hashed in order) and where a sequence restarts
/// (a chunk boundary, a scene cut).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct UpscaleSequence {
    /// The sequence's name (one carried state per key).
    pub key: String,
    /// The tag of the frames before this one, through the previous frame; 0: this frame starts the
    /// sequence (no carried state: the first-frame step).
    #[serde(default)]
    pub after: u64,
    /// The tag of the frames through this one (the kept state's new tag).
    pub tag: u64,
    /// The input files of the frames from the sequence's start up to the previous one, oldest
    /// first (the same size and channels as `input`): replayed when the kept state isn't `after`'s.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub history: Vec<String>,
}

/// A frame file's sample format.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum FrameFormat {
    /// Unsigned 16-bit little-endian, 0..1 as 0..65535 (values outside are clamped).
    #[default]
    U16,
    /// float16 little-endian (what `interp` reads and writes).
    F16,
}

/// `upscale`'s result.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct UpscaleReply {
    /// The file written.
    pub output: String,
    /// Its size and channel count.
    pub width: u32,
    pub height: u32,
    pub channels: u8,
    pub format: FrameFormat,
    /// The registry id of the network that ran (`compact-fp16`).
    pub model: String,
    /// Network passes (1 for 2× with a 2× model, 2 for 4×).
    pub passes: u8,
    /// Tiles per pass (1: the whole frame).
    pub tiles: u32,
    /// `cuda` or `cpu`.
    pub provider: String,
    /// Milliseconds of work: in total, reading the input, the network (with the tensor
    /// conversions), writing the output.
    pub ms: f64,
    pub read_ms: f64,
    pub run_ms: f64,
    pub write_ms: f64,
    /// Frames of `sequence.history` replayed before this one (0: it stepped on
    /// from the kept state, or started the sequence).
    #[serde(skip_serializing_if = "is_zero_u32")]
    pub replayed: u32,
}

/// The upscaling models the worker knows (`upscale`'s `model`). Append only (the
/// effect popups store an index). the Best / Fast picks appended
/// Live action 2xPublic RealPLKSR (Best ×2),
/// 4xBHI RealPLKSR (Best ×4, a native 4× model), animation AnimeSharpV4 RCAN (HD) and AniSD RealPLKSR
/// (SD), VHS2HD, LiveAction SPAN and AniSD SPAN (Fast). The models without weights stay here for
/// old requests but leave the menus ([`RETIRED_UPSCALE_MODELS`]).
pub const UPSCALE_MODELS: &[&str] = &[
    "compact",
    "span",
    "cugan",
    "rtmosr",
    "animesr",
    "public_realplksr",
    "bhi_realplksr",
    "animesharp4",
    "anisd_realplksr",
    "vhs2hd",
    "liveaction_span",
    "anisd_span",
    // RealViformer ×4 (live action, temporal: a carried state, [`UpscaleSequence`]).
    "realviformer",
];

/// Upscalers no menu offers any more (no usable weights, or replaced by the Best /
/// Fast picks): hidden entries. The worker still knows them; a saved instance on one opens on
/// the effect's default.
pub const RETIRED_UPSCALE_MODELS: &[&str] = &["span", "cugan", "rtmosr", "animesr"];

/// The upscalers the menus offer: [`UPSCALE_MODELS`] without the retired ones, in
/// their order (the AI Upscale popup after Auto).
pub const OFFERED_UPSCALE_MODELS: &[&str] =
    &["compact", "public_realplksr", "bhi_realplksr", "animesharp4", "anisd_realplksr", "vhs2hd", "liveaction_span", "anisd_span", "realviformer"];

/// `upscale`'s model when none is named.
pub const DEFAULT_UPSCALE_MODEL: &str = "compact";

/// The upscaling exports built into the worker's registry: (model, file under the
/// frame weights folder). Others are registered as `<model>/<model>-fp16.onnx` / `-fp32.onnx`.
pub const UPSCALE_FILES: &[(&str, &str)] = &[("compact", "compact-onnx/2x_AnimeJaNai_HD_V3_Sharp1_Compact_430k_clamp_fp16_op18_onnxslim.onnx")];

// Restoration (Interpret Footage ▸ AI Processing, the AI Restore effect).

/// `restore`: one frame through one or more same-size restoration models in order
/// ([`RestoreReply`]). Frames travel like `upscale`'s: the input as float16 (straight colour, 3 or
/// 4 channels), the output at the same size and channel count in [`FrameFormat`] `format`
/// (default `u16`). Alpha is not run through the models: it is copied.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RestoreParams {
    /// The restoration models, in order: one name or a list ([`RESTORE_MODELS`]).
    #[serde(rename = "model", deserialize_with = "one_or_many_string")]
    pub models: Vec<String>,
    pub width: u32,
    pub height: u32,
    /// 3 (RGB) or 4 (RGBA). Absent: 3.
    #[serde(default = "three", skip_serializing_if = "is_three")]
    pub channels: u8,
    /// The frame's file.
    pub input: String,
    /// The output file (replaced).
    pub out: String,
    /// The output's sample format. Absent: `u16`.
    #[serde(default, skip_serializing_if = "is_default")]
    pub format: FrameFormat,
    /// float16 models when installed (default true), else float32.
    #[serde(default = "yes", skip_serializing_if = "is_true")]
    pub half: bool,
    /// Strength (0..1) per model, in order, for models that take a strength map (`dpir`'s noise
    /// level); missing or negative entries: the model's default. Others ignore it.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub strength: Vec<f64>,
}

/// `restore`'s result.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct RestoreReply {
    /// The file written and its form (the input's size and channel count).
    pub output: String,
    pub width: u32,
    pub height: u32,
    pub channels: u8,
    pub format: FrameFormat,
    /// The registry ids of the exports that ran, in order.
    pub models: Vec<String>,
    /// Tiles per model (1: the whole frame; more after an out-of-memory retry; 0
    /// from a worker in earlier versions).
    pub tiles: u32,
    /// `cuda` or `cpu`.
    pub provider: String,
    /// Milliseconds of work: in total, reading the input, the networks (with the tensor
    /// conversions), writing the output.
    pub ms: f64,
    pub read_ms: f64,
    pub run_ms: f64,
    pub write_ms: f64,
}

/// The restoration models the worker knows (`restore`'s `model`), the frame
/// engine's restoration methods: denoise (`scunet`), deblock (`dpir`: DRUNet), deblur (`nafnet`,
/// `hurrdeblur`), JPEG/H.264 artefacts (`real-plksr`, `deh264_real`, `deh264_span`), animation
/// clean-up (`anime1080fixer`, `gater3`), deband (`deepdeband`), dehalo (`dehalo`). Exports are
/// registered as `<model>-fp16` / `<model>-fp32` under the frame weights folder.
/// `restormer_defocus` (Restormer, single-image defocus deblurring) appended.
pub const RESTORE_MODELS: &[&str] = &[
    "scunet",
    "dpir",
    "nafnet",
    "real-plksr",
    "anime1080fixer",
    "gater3",
    "deepdeband",
    "deh264_real",
    "deh264_span",
    "hurrdeblur",
    "dehalo",
    "restormer_defocus",
];

/// Restoration models no menu offers any more: hidden entries (v2 research:
/// NAFNet GoPro doesn't transfer to real blur, the classic deband beats deepDeband, DeH264
/// RealPLKSR and SCUNet cover the JPEG one, the animation upscalers cover the animation clean-ups; DRUNet
/// wasn't in the approved download). The worker still knows them. HurrDeblur
/// left this list (the user approved its 0.09 MB download, 2026-11-11).
pub const RETIRED_RESTORE_MODELS: &[&str] = &["dpir", "nafnet", "real-plksr", "anime1080fixer", "gater3", "deepdeband"];

/// The restoration models the menus offer: [`RESTORE_MODELS`] without the retired
/// ones (the AI Restore popup). append-only (the popup stores indices): HurrDeblur
/// is last, not in `RESTORE_MODELS` order, so Dehalo's and Restormer's saved indices stay.
pub const OFFERED_RESTORE_MODELS: &[&str] = &["scunet", "deh264_real", "deh264_span", "dehalo", "restormer_defocus", "hurrdeblur"];

/// `model` is a retired upscaler or restoration model (hidden from the menus).
pub fn retired_model(model: &str) -> bool {
    RETIRED_UPSCALE_MODELS.contains(&model) || RETIRED_RESTORE_MODELS.contains(&model)
}

// Frame analysis: scene cuts (Auto Clip) and motion-based duplicates (Remove Dead
// Frames ▸ FlowNetS).

/// `cuts`: scene-change probabilities of consecutive frames with a scene-change classifier
/// ([`CutsReply`]). `input` holds `count` frames back to back, each `width × height × 3` float16
/// (straight RGB 0..1, row-major, little-endian; `interp`'s values without alpha). The worker
/// resizes them to the model's input (bilinear) and scores each consecutive pair.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CutsParams {
    /// One of [`CUT_MODELS`]. Absent: [`DEFAULT_CUT_MODEL`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// The packed frames' file.
    #[serde(default)]
    pub input: String,
    #[serde(default)]
    pub width: u32,
    #[serde(default)]
    pub height: u32,
    /// Frames in the file (at least 2).
    #[serde(default)]
    pub count: u32,
    /// float16 exports when installed (default true), else float32.
    #[serde(default = "yes", skip_serializing_if = "is_true")]
    pub half: bool,
}

/// `cuts`'s result.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct CutsReply {
    /// `count − 1` probabilities (0..1): `scores[i]` = frame `i + 1` starts a new shot.
    pub scores: Vec<f32>,
    /// The registry id of the export that ran.
    pub model: String,
    /// `cuda` or `cpu`.
    pub provider: String,
    pub ms: f64,
}

/// The scene-change classifiers the worker knows (`cuts`'s `model`): `maxxvit`
/// (MaxxViT-v2 rmlp base, 224 px, two frames as six channels; softmax `[cut, same]`).
pub const CUT_MODELS: &[&str] = &["maxxvit"];

/// `cuts`'s model when none is named.
pub const DEFAULT_CUT_MODEL: &str = "maxxvit";

/// `dedup`: which frames are duplicates by optical flow ([`DedupReply`]). `input` holds `count`
/// packed frames as in [`CutsParams`]; frame 0 is the reference (the last frame kept so far).
/// Each later frame is compared with the current reference: when its mean absolute flow
/// (FlowNetS's units: pixels ÷ 20 at the sent size) is at least `threshold` it is kept and becomes the reference.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DedupParams {
    /// One of [`DEDUP_MODELS`]. Absent: [`DEFAULT_DEDUP_MODEL`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(default)]
    pub input: String,
    #[serde(default)]
    pub width: u32,
    #[serde(default)]
    pub height: u32,
    #[serde(default)]
    pub count: u32,
    /// Mean absolute flow (FlowNetS's units: pixels ÷ 20 at `width × height`) a frame needs to be kept.
    #[serde(default)]
    pub threshold: f64,
}

/// `dedup`'s result.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct DedupReply {
    /// Indices (1..count) of the frames kept, ascending (frame 0, the reference, is not listed).
    pub kept: Vec<u32>,
    /// `count − 1` values: each frame's mean absolute flow against the reference current then.
    pub scores: Vec<f32>,
    pub model: String,
    pub provider: String,
    pub ms: f64,
}

/// The optical-flow models `dedup` knows: `flownets` (FlowNetS).
pub const DEDUP_MODELS: &[&str] = &["flownets"];

/// `dedup`'s model when none is named.
pub const DEFAULT_DEDUP_MODEL: &str = "flownets";

// Foreground mattes (the AI Matte effect, Roto Brush's Animation matte model) and object
// detection (Layer ▸ Detect Objects, Auto Reframe's detected-object subject).

/// `segment`: a foreground matte of each frame ([`SegmentReply`]). `input` holds `count` frames
/// packed as in [`CutsParams`] (`width × height × 3` float16, straight RGB 0..1). The output file
/// holds `count` planes of `width × height` single values in [`FrameFormat`] `format` (default
/// `u16`): the foreground probability 0..1.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SegmentParams {
    /// One of [`SEGMENT_MODELS`]. Absent: [`DEFAULT_SEGMENT_MODEL`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(default)]
    pub input: String,
    #[serde(default)]
    pub width: u32,
    #[serde(default)]
    pub height: u32,
    /// Frames in the file. Absent: 1.
    #[serde(default = "one", skip_serializing_if = "is_one")]
    pub count: u32,
    /// The output file (replaced).
    #[serde(default)]
    pub out: String,
    /// The output's sample format. Absent: `u16`.
    #[serde(default, skip_serializing_if = "is_default")]
    pub format: FrameFormat,
    /// float16 exports when installed (default true), else float32.
    #[serde(default = "yes", skip_serializing_if = "is_true")]
    pub half: bool,
}

/// The wire defaults: one frame, u16 out, float16 exports.
impl Default for SegmentParams {
    fn default() -> Self {
        SegmentParams { model: None, input: String::new(), width: 0, height: 0, count: 1, out: String::new(), format: FrameFormat::default(), half: true }
    }
}

/// `segment`'s result.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct SegmentReply {
    /// The file written and its form (`count` planes of `width × height`).
    pub output: String,
    pub width: u32,
    pub height: u32,
    pub count: u32,
    pub format: FrameFormat,
    /// The registry id of the export that ran.
    pub model: String,
    /// The model's square input side (the frame is letterboxed into it).
    pub input_size: u32,
    /// `cuda` or `cpu`.
    pub provider: String,
    /// Milliseconds: in total, and the networks (with their tensor conversions).
    pub ms: f64,
    pub run_ms: f64,
}

/// The matte models the worker knows (`segment`'s `model`): `isnet-anime` (ISNet
/// trained for animation characters by SkyTNT's anime-segmentation, Apache-2.0).
pub const SEGMENT_MODELS: &[&str] = &["isnet-anime"];

/// `segment`'s model when none is named.
pub const DEFAULT_SEGMENT_MODEL: &str = "isnet-anime";

/// `detect`: object boxes in each frame ([`DetectReply`]). `input` holds `count` frames packed as
/// in [`CutsParams`]. Boxes are in the frames' pixels; classes are COCO's 80 (index 0 = person).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DetectParams {
    /// One of [`DETECT_MODELS`]. Absent: [`DEFAULT_DETECT_MODEL`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(default)]
    pub input: String,
    #[serde(default)]
    pub width: u32,
    #[serde(default)]
    pub height: u32,
    /// Frames in the file. Absent: 1.
    #[serde(default = "one", skip_serializing_if = "is_one")]
    pub count: u32,
    /// The lowest class score kept (0..1). Absent: [`DEFAULT_CONFIDENCE`].
    #[serde(default = "default_confidence", skip_serializing_if = "is_default_confidence")]
    pub confidence: f32,
    /// Non-maximum suppression: a box overlapping a better one of its class by more than this
    /// intersection over union is dropped. Absent: [`DEFAULT_IOU`].
    #[serde(default = "default_iou", skip_serializing_if = "is_default_iou")]
    pub iou: f32,
    /// Most boxes per frame (the best ones). Absent: [`DEFAULT_MAX_DETECTIONS`].
    #[serde(default = "default_max_detections", skip_serializing_if = "is_default_max_detections")]
    pub max_detections: u32,
    /// Only these classes (COCO indices). Absent or empty: all.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub classes: Vec<u16>,
    /// float16 exports when installed (default true), else float32.
    #[serde(default = "yes", skip_serializing_if = "is_true")]
    pub half: bool,
}

/// The wire defaults.
impl Default for DetectParams {
    fn default() -> Self {
        DetectParams {
            model: None,
            input: String::new(),
            width: 0,
            height: 0,
            count: 1,
            confidence: DEFAULT_CONFIDENCE,
            iou: DEFAULT_IOU,
            max_detections: DEFAULT_MAX_DETECTIONS,
            classes: vec![],
            half: true,
        }
    }
}

/// One detected object.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct Detection {
    /// COCO class index (0 = person).
    pub class: u16,
    /// The class score (0..1).
    pub score: f32,
    /// `[x0, y0, x1, y1]` in the frame's pixels.
    pub bbox: [f32; 4],
}

/// `detect`'s result.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct DetectReply {
    /// Per frame, its boxes (best first).
    pub frames: Vec<Vec<Detection>>,
    /// The registry id of the export that ran.
    pub model: String,
    /// The model's square input side.
    pub input_size: u32,
    pub provider: String,
    pub ms: f64,
    pub run_ms: f64,
}

/// The detectors the worker knows (`detect`'s `model`): YOLOv9 small, COCO-trained
/// (the medium and C models are gone; Auto Reframe and Remove Background use S). Its
/// weights are GPL-3.0 (personal use).
pub const DETECT_MODELS: &[&str] = &["yolov9-s"];

/// `detect`'s model when none is named.
pub const DEFAULT_DETECT_MODEL: &str = "yolov9-s";

/// `detect`'s defaults.
pub const DEFAULT_CONFIDENCE: f32 = 0.25;
pub const DEFAULT_IOU: f32 = 0.45;
pub const DEFAULT_MAX_DETECTIONS: u32 = 100;
/// The most boxes per frame `detect` returns.
pub const MAX_DETECTIONS: u32 = 300;

fn default_confidence() -> f32 {
    DEFAULT_CONFIDENCE
}

fn is_default_confidence(v: &f32) -> bool {
    *v == DEFAULT_CONFIDENCE
}

fn default_iou() -> f32 {
    DEFAULT_IOU
}

fn is_default_iou(v: &f32) -> bool {
    *v == DEFAULT_IOU
}

fn default_max_detections() -> u32 {
    DEFAULT_MAX_DETECTIONS
}

fn is_default_max_detections(v: &u32) -> bool {
    *v == DEFAULT_MAX_DETECTIONS
}

fn one() -> u32 {
    1
}

fn is_one(c: &u32) -> bool {
    *c == 1
}

fn two() -> u8 {
    2
}

fn is_two(c: &u8) -> bool {
    *c == 2
}

fn is_default<T: Default + PartialEq>(v: &T) -> bool {
    *v == T::default()
}

fn three() -> u8 {
    3
}

fn is_three(c: &u8) -> bool {
    *c == 3
}

fn yes() -> bool {
    true
}

fn is_true(b: &bool) -> bool {
    *b
}

fn one_or_many_f64<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<f64>, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum OneOrMany {
        One(f64),
        Many(Vec<f64>),
    }
    Ok(match OneOrMany::deserialize(d)? {
        OneOrMany::One(a) => vec![a],
        OneOrMany::Many(v) => v,
    })
}

fn one_or_many_string<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<String>, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum OneOrMany {
        One(String),
        Many(Vec<String>),
    }
    Ok(match OneOrMany::deserialize(d)? {
        OneOrMany::One(a) => vec![a],
        OneOrMany::Many(v) => v,
    })
}

fn one_or_many<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<AudioRef>, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum OneOrMany {
        One(AudioRef),
        Many(Vec<AudioRef>),
    }
    Ok(match OneOrMany::deserialize(d)? {
        OneOrMany::One(a) => vec![a],
        OneOrMany::Many(v) => v,
    })
}

/// A request's command and parameters (the `cmd` field plus the rest of the object).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "cmd", rename_all = "camelCase")]
pub enum Command {
    Hello(HelloParams),
    Unload(UnloadParams),
    Keep(KeepParams),
    // The model lane's line.
    Queue(QueueParams),
    // The video-memory plan and the cost table.
    Memory(MemoryParams),
    // Models kept loaded for a feature in use, and loaded ahead of time.
    Pin(PinParams),
    Unpin(UnpinParams),
    Preload(PreloadParams),
    Check(CheckParams),
    Download(DownloadParams),
    // (speech recognition).
    Recognise(RecogniseParams),
    Align(AlignParams),
    Transcribe(TranscribeParams),
    Similarity(SimilarityParams),
    // Speaker embeddings of spans of one file (an added command; protocol 1).
    SpeakerEmbed(SpeakerEmbedParams),
    // Frame interpolation, upscaling and restoration. The rest: reserved for P4 (frame engine core).
    Interp(InterpParams),
    Upscale(UpscaleParams),
    Restore(RestoreParams),
    Moblur(Params),
    // Frame analysis (`cuts`; the rest reserved for P5's later parts).
    Cuts(CutsParams),
    // Foreground mattes and object boxes.
    Segment(SegmentParams),
    Detect(DetectParams),
    // motion-based duplicates (Remove Dead Frames ▸ FlowNetS).
    Dedup(DedupParams),
    // Optical flow (GMFSS's flow graph).
    Flow(FlowParams),
    // Voice / background separation of an audio file (Voice Isolation).
    Separate(SeparateParams),
    // Speech enhancement of an audio file (Sidon, ClearVoice).
    Enhance(EnhanceParams),
    // Remove Background (SAM 2.1's encoder, and its decoder on a kept embedding).
    CutoutEmbed(CutoutEmbedParams),
    CutoutDecode(CutoutDecodeParams),
    // Remove Background propagation (SAM 2.1's memory).
    CutoutPropagate(CutoutPropagateParams),
    // Remove Background's soft edges (a matting network on a trimap).
    MatteRefine(MatteRefineParams),
    // English speech (Dub to English) on the worker's device.
    Synthesise(SynthesiseParams),
}

impl Command {
    /// Every command name, in protocol order (`cancel` and `quit` are [`Message`]s).
    pub const NAMES: &'static [&'static str] = &[
        "hello",
        "unload",
        "keep",
        "queue",
        "memory",
        "pin",
        "unpin",
        "preload",
        "check",
        "download",
        "recognise",
        "align",
        "transcribe",
        "similarity",
        "speakerEmbed",
        "interp",
        "upscale",
        "restore",
        "moblur",
        "cuts",
        "segment",
        "detect",
        "dedup",
        "flow",
        "separate",
        "enhance",
        "cutoutEmbed",
        "cutoutDecode",
        "cutoutPropagate",
        "matteRefine",
        "synthesise",
    ];

    /// The wire name (`cmd`).
    pub fn name(&self) -> &'static str {
        match self {
            Command::Hello(_) => "hello",
            Command::Unload(_) => "unload",
            Command::Keep(_) => "keep",
            Command::Queue(_) => "queue",
            Command::Memory(_) => "memory",
            Command::Pin(_) => "pin",
            Command::Unpin(_) => "unpin",
            Command::Preload(_) => "preload",
            Command::Check(_) => "check",
            Command::Download(_) => "download",
            Command::Recognise(_) => "recognise",
            Command::Align(_) => "align",
            Command::Transcribe(_) => "transcribe",
            Command::Similarity(_) => "similarity",
            Command::SpeakerEmbed(_) => "speakerEmbed",
            Command::Interp(_) => "interp",
            Command::Upscale(_) => "upscale",
            Command::Restore(_) => "restore",
            Command::Moblur(_) => "moblur",
            Command::Cuts(_) => "cuts",
            Command::Segment(_) => "segment",
            Command::Detect(_) => "detect",
            Command::Dedup(_) => "dedup",
            Command::Flow(_) => "flow",
            Command::Separate(_) => "separate",
            Command::Enhance(_) => "enhance",
            Command::CutoutEmbed(_) => "cutoutEmbed",
            Command::CutoutDecode(_) => "cutoutDecode",
            Command::CutoutPropagate(_) => "cutoutPropagate",
            Command::MatteRefine(_) => "matteRefine",
            Command::Synthesise(_) => "synthesise",
        }
    }

    /// What kind of work the command is (a job holding one family's model lock
    /// at a checkpoint lets only other families run nested inside it).
    pub fn family(&self) -> Family {
        match self {
            Command::Hello(_) | Command::Unload(_) | Command::Keep(_) | Command::Queue(_) | Command::Memory(_) | Command::Check(_) | Command::Download(_) => {
                Family::Control
            }
            // `preload` only loads (it never runs nested: it has no plan).
            Command::Pin(_) | Command::Unpin(_) | Command::Preload(_) => Family::Control,
            // It only reads the cards.
            Command::Recognise(_) | Command::Align(_) | Command::Transcribe(_) | Command::Similarity(_) | Command::SpeakerEmbed(_) => Family::Speech,
            // Speech enhancement.
            Command::Separate(_) => Family::Speech,
            Command::Enhance(_) => Family::Speech,
            Command::Synthesise(_) => Family::Speech,
            Command::Interp(_)
            | Command::Upscale(_)
            | Command::Restore(_)
            | Command::Moblur(_)
            | Command::Segment(_)
            | Command::Detect(_)
            // `flow` loads interp's flow graph.
            | Command::Flow(_)
            | Command::CutoutEmbed(_)
            | Command::CutoutDecode(_)
            | Command::CutoutPropagate(_)
            | Command::MatteRefine(_) => Family::Vision,
            Command::Cuts(_) | Command::Dedup(_) => Family::Analysis,
        }
    }
}

/// [`Command::family`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Family {
    /// Frame models: interpolation, upscaling, restoration, mattes, detection.
    Vision,
    /// Speech recognition, alignment, voice matching.
    Speech,
    /// Frame analyses (scene cuts, duplicate frames).
    Analysis,
    /// Status, settings and transfers.
    Control,
}

/// One request: `{"id": n, "cmd": "...", ...params}`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Request {
    pub id: JobId,
    /// The request's place in the model lane's order (absent: `user`, first come
    /// first served). Named fields are taken before the flattened command, so it never reaches
    /// one; a malformed value reads as `None` (the request still runs).
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "lenient_sched")]
    pub sched: Option<Sched>,
    #[serde(flatten)]
    pub command: Command,
}

impl Request {
    /// A request without a [`Sched`].
    pub fn new(id: JobId, command: Command) -> Request {
        Request { id, sched: None, command }
    }
}

/// How a model-lane request is ordered against the others queued
/// ([`Request::sched`]): by class, then by rank (lower first), then by arrival. The rank is the
/// host's snapshot when it sent the request (a viewer frame's distance from the playhead).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct Sched {
    pub class: Class,
    pub rank: u64,
    /// Hollistic: the editor shares the worker's card and has shrunk its GPU caches for this job:
    /// it holds at most this many more bytes until the job ends, so the worker plans with that
    /// instead of the editor's peak of the last minutes (one shared budget). Absent: the editor
    /// doesn't yield (an older host, a big card, the editor on another card); an older worker
    /// ignores it.
    #[serde(rename = "editorCap", skip_serializing_if = "Option::is_none")]
    pub editor_cap: Option<u64>,
}

/// A request's priority class, the first to run first.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Class {
    /// The frame on screen.
    Viewer,
    /// A render without a frame job: exports, the CLI, effects run outside a frame job.
    Export,
    /// Work the user started (Auto Captions, Speech Studio, analyses).
    #[default]
    User,
    /// Look-ahead work (frames ahead of the playhead, warming a model).
    Prefetch,
    /// A class this worker doesn't know (a newer host): treated as `user`.
    #[serde(other)]
    Unknown,
}

/// `sched` as sent, or `None` when it isn't a valid [`Sched`].
fn lenient_sched<'de, D: Deserializer<'de>>(d: D) -> Result<Option<Sched>, D::Error> {
    let v = Option::<Value>::deserialize(d)?;
    Ok(v.and_then(|v| serde_json::from_value::<Sched>(v).ok()))
}

/// Everything the host may send.
#[derive(Clone, Debug, PartialEq)]
#[allow(clippy::large_enum_variant, reason = "one message per protocol line, moved once; boxing gains nothing")]
pub enum Message {
    Request(Request),
    /// `{"cmd": "cancel", "job": n}`: stop job `n` at its next checkpoint (it then ends with
    /// `cancelled`, or with its result if it finished first). Unknown jobs are ignored.
    Cancel {
        job: JobId,
    },
    /// `{"cmd": "quit"}`: cancel everything and exit (as when stdin closes).
    Quit,
}

/// A line the worker could not take, with the id when the line had one (so the error event can
/// name the request).
#[derive(Clone, Debug, PartialEq)]
pub struct ParseError {
    pub id: Option<JobId>,
    pub message: String,
}

impl std::fmt::Display for ParseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for ParseError {}

impl Message {
    /// Read one line from the host.
    pub fn parse(line: &str) -> Result<Message, ParseError> {
        let v: Value = serde_json::from_str(line).map_err(|e| ParseError { id: None, message: format!("not JSON: {e}") })?;
        let id = v.get("id").and_then(Value::as_u64);
        let fail = |message: String| ParseError { id, message };
        let Some(cmd) = v.get("cmd").and_then(Value::as_str) else {
            return Err(fail("no \"cmd\"".into()));
        };
        match cmd {
            "cancel" => match v.get("job").and_then(Value::as_u64) {
                Some(job) => Ok(Message::Cancel { job }),
                None => Err(fail("cancel needs a numeric \"job\"".into())),
            },
            "quit" => Ok(Message::Quit),
            _ => {
                if id.is_none() {
                    return Err(fail(format!("{cmd}: no numeric \"id\"")));
                }
                if !Command::NAMES.contains(&cmd) {
                    return Err(fail(format!("unknown command \"{cmd}\"")));
                }
                serde_json::from_value::<Request>(v.clone()).map(Message::Request).map_err(|e| fail(format!("{cmd}: {e}")))
            }
        }
    }

    /// The line to send (without the newline).
    pub fn to_line(&self) -> Result<String, serde_json::Error> {
        match self {
            Message::Request(r) => serde_json::to_string(r),
            Message::Cancel { job } => serde_json::to_string(&serde_json::json!({"cmd": "cancel", "job": job})),
            Message::Quit => serde_json::to_string(&serde_json::json!({"cmd": "quit"})),
        }
    }
}

/// `ready`: sent once, when the worker has initialised its device and reads requests.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Ready {
    pub pid: u32,
    pub protocol: u32,
    /// The kernels against device 0 (the host picks the worker exe from them).
    #[serde(flatten)]
    pub kernels: GpuKernels,
}

/// `progress` of a running request.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Progress {
    pub id: JobId,
    /// 0..=1; negative: unknown (busy without a measure).
    pub fraction: f64,
    /// What is happening ("Downloading whisper-large-v3-turbo").
    #[serde(default)]
    pub message: String,
    /// Bytes done and expected, for transfers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total: Option<u64>,
    /// The request waits in the model lane (a heartbeat: `fraction` −1).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub queued: Option<Queued>,
    /// A `cutoutPropagate` frame just made (such events are never rate-limited).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cutout: Option<CutoutFrameOut>,
}

/// A queued request's place in the model lane ([`Progress::queued`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct Queued {
    /// 1: the next to run.
    pub position: u32,
    /// Jobs that run before it, the running one included.
    pub ahead: u32,
}

/// `done`: the request's result (a command-specific object; see the `*Reply` types).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Done {
    pub id: JobId,
    #[serde(default)]
    pub result: Value,
}

impl Done {
    /// The result as the command's reply type.
    pub fn decode<T: DeserializeOwned>(&self) -> Result<T, serde_json::Error> {
        T::deserialize(&self.result)
    }
}

/// `error`: the request failed (or a line could not be read: then `id` is absent when the line
/// had none).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Failed {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<JobId>,
    pub error: String,
    #[serde(default)]
    pub kind: ErrorKind,
}

/// `cancelled`: the request stopped because of a `cancel`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Cancelled {
    pub id: JobId,
}

/// `log`: free text (hosts also turn a non-JSON stdout line into one).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Log {
    pub text: String,
}

/// Everything the worker sends.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "camelCase")]
pub enum Event {
    Ready(Ready),
    Progress(Progress),
    Done(Done),
    Error(Failed),
    Cancelled(Cancelled),
    Log(Log),
}

impl Event {
    /// `done` with `reply` as the result.
    pub fn done<T: Serialize>(id: JobId, reply: &T) -> Result<Event, serde_json::Error> {
        Ok(Event::Done(Done { id, result: serde_json::to_value(reply)? }))
    }

    pub fn error(id: Option<JobId>, kind: ErrorKind, error: impl Into<String>) -> Event {
        Event::Error(Failed { id, error: error.into(), kind })
    }

    /// The request this event is about (`None`: `ready`, `log`, an unattributed error).
    pub fn id(&self) -> Option<JobId> {
        match self {
            Event::Progress(p) => Some(p.id),
            Event::Done(d) => Some(d.id),
            Event::Error(e) => e.id,
            Event::Cancelled(c) => Some(c.id),
            Event::Ready(_) | Event::Log(_) => None,
        }
    }

    /// Whether this ends its request (`done`, `error` with an id, `cancelled`).
    pub fn is_final(&self) -> bool {
        match self {
            Event::Done(_) | Event::Cancelled(_) => true,
            Event::Error(e) => e.id.is_some(),
            _ => false,
        }
    }

    /// Read one line from the worker; a line that is not an event becomes a [`Log`].
    pub fn parse(line: &str) -> Event {
        serde_json::from_str(line).unwrap_or_else(|_| Event::Log(Log { text: line.to_string() }))
    }

    /// The line to send (without the newline).
    pub fn to_line(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string(self)
    }
}

// ---------------------------------------------------------------------------------------------
// Replies (the `result` of `done`)
// ---------------------------------------------------------------------------------------------

/// Free and total video memory in bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Vram {
    pub total: u64,
    pub free: u64,
}

/// The ONNX Runtime side of the worker (vision models).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct OrtInfo {
    /// `onnxruntime.dll` loaded and an environment created.
    pub available: bool,
    /// ONNX Runtime's own version ("1.28.0"), when loaded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<String>,
    /// The CUDA execution provider is available (else ONNX models run on the CPU EP).
    #[serde(default)]
    pub cuda: bool,
    /// Why it is unavailable, or why CUDA is not used.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// Component versions.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Versions {
    /// The worker (Hollistic's version).
    pub worker: String,
    pub candle: String,
    /// The `ort` crate.
    pub ort: String,
    /// The loaded ONNX Runtime, when available.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub onnxruntime: Option<String>,
}

/// `hello`'s result.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HelloReply {
    pub protocol: u32,
    pub pid: u32,
    /// `"cuda:<GPU name>"` or `"cpu"`.
    pub device: String,
    /// Why the device is the CPU in a CUDA build (driver, DLLs, the test matmul).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub device_error: Option<String>,
    /// Built with the `cuda` feature.
    #[serde(default)]
    pub cuda_build: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vram: Option<Vram>,
    #[serde(default)]
    pub ort: OrtInfo,
    #[serde(default)]
    pub versions: Versions,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub models_dir: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frame_weights_dir: Option<String>,
    /// Seconds without work before loaded models are dropped (0: never).
    #[serde(default)]
    pub idle_secs: u64,
    /// The `keep` flag.
    #[serde(default)]
    pub keep: bool,
    /// Ids of the models in memory.
    #[serde(default)]
    pub loaded: Vec<String>,
    /// The video memory (bytes, every program on the GPU) the worker keeps use
    /// under by unloading idle models (`runtime.json` `vramBudget`); `None` off the GPU.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vram_budget: Option<u64>,
    /// Models unloaded so far to keep video memory free.
    #[serde(default)]
    pub evictions: u64,
    /// The last such unload, as logged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_eviction: Option<String>,
    /// The model lane orders requests by their `sched` (an older worker serves
    /// them first come, first served).
    #[serde(default)]
    pub scheduler: bool,
    /// The free video memory the worker keeps now (bytes; GPU only): the budget's
    /// reserve, or more while other programs (the editor's compositor) peaked higher lately.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reserve: Option<u64>,
    /// Why the reserve is what it is (`"editor peak 3.1 GB"`, `"budget 85 %"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reserve_why: Option<String>,
    /// Set while the GPU's memory looks overcommitted (a model ran several times
    /// slower than usual with little memory free): the warning line. Cleared after normal runs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spill: Option<String>,
    /// The pinned models and who pins them (empty: none, or a worker from before
    /// pins).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pins: Vec<PinEntry>,
    /// The memory profile the worker sized itself by (absent: an older worker).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub profile: Option<ProfileSummary>,
    /// The last job that planned more than the whole AI budget (small
    /// machines only; `memory` has it too, live): `"upscale plans 5.2 GB but this machine's AI
    /// budget is 3.2 GB (4 GB dedicated (CUDA))"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub over_budget: Option<String>,
    /// The kernels against device 0 (`computeCap`, `kernelArch`, `bf16`,
    /// `kernelProbe`, `gpuUuid`, …; absent: an older worker).
    #[serde(flatten)]
    pub kernels: GpuKernels,
}

/// The worker's memory profile (`hello.profile`, `memory.profile`): what it found
/// and the sizes it took from that.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ProfileSummary {
    /// `"16 GB dedicated (CUDA)"`, `"integrated graphics, AI on the CPU (16 GB RAM)"`.
    pub label: String,
    /// The AI memory setting in effect: `"automatic"`, `"conservative"` or `"generous"`.
    pub setting: String,
    /// `"cuda"` or `"cpu"`.
    pub device: String,
    /// The memory the worker plans with (bytes): video memory on CUDA, system RAM on the CPU.
    pub budget: u64,
    /// The upscale retry level a job of a size not yet measured starts at (0: whole frames).
    #[serde(default)]
    pub upscale_start: u8,
    /// The most Whisper windows decoded at a time.
    #[serde(default)]
    pub whisper_batch: u8,
    /// The most models kept loaded at once (absent: as many as fit).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_resident: Option<u32>,
    /// Whether `preload` loads ahead of time.
    #[serde(default)]
    pub preload: bool,
}

/// What a model with `file_bytes` of weights is expected to hold in (video)
/// memory before it was measured: ONNX models twice their file (session copies, cuDNN
/// workspaces) plus 512 MiB for a frame's activations; Candle models their weights plus a
/// quarter and 256 MiB. The worker's first guess, and the host's for the Auto model choice.
pub fn estimate_cost(onnx: bool, file_bytes: u64) -> u64 {
    const MIB: u64 = 1024 * 1024;
    if onnx { file_bytes.saturating_mul(2).saturating_add(512 * MIB) } else { file_bytes.saturating_add(file_bytes / 4).saturating_add(256 * MIB) }
}

/// A pinned model and the reasons that pin it (`hello.pins`, `memory.pins`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PinEntry {
    pub model: String,
    #[serde(default)]
    pub reasons: Vec<String>,
}

/// A model a request couldn't pin or load, and why.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelError {
    pub id: String,
    #[serde(default)]
    pub error: String,
}

/// `pin`'s result: the models pinned now (with this reason), and those refused.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PinReply {
    #[serde(default)]
    pub pinned: Vec<String>,
    #[serde(default)]
    pub refused: Vec<ModelError>,
}

/// `unpin`'s result: the models no reason pins any more.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct UnpinReply {
    #[serde(default)]
    pub unpinned: Vec<String>,
}

/// `preload`'s result: the models it loaded, those already loaded, and those that
/// failed (not a model this worker loads, not installed, no room).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PreloadReply {
    #[serde(default)]
    pub loaded: Vec<String>,
    #[serde(default)]
    pub already: Vec<String>,
    #[serde(default)]
    pub failed: Vec<ModelError>,
}

/// `unload`'s result.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct UnloadReply {
    /// The models that were in memory and are gone.
    pub unloaded: Vec<String>,
}

/// `keep`'s result.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct KeepReply {
    pub keep: bool,
}

/// One job in the model lane, as `queue` shows it.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct QueueEntry {
    pub id: JobId,
    /// The command (`recognise`, `interp`…).
    pub cmd: String,
    /// The class the request was sent with (none or an unknown one: `user`).
    pub class: Class,
    /// Its rank within that class (0 without a `sched`).
    pub rank: u64,
    /// How long it has waited in the line (0 for the running job: it left the line).
    pub waited_ms: u64,
    /// The running job: how long it has run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub elapsed_ms: Option<u64>,
    /// The running job: its last reported progress (0..1; absent: none yet, or it has no fraction).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fraction: Option<f64>,
    /// The running job: its last progress message.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
}

/// `queue`'s result: the model job running now and the jobs waiting, the next to
/// run first (the order class, rank and aging would pick them in).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct QueueReply {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub running: Option<QueueEntry>,
    #[serde(default)]
    pub waiting: Vec<QueueEntry>,
    /// The long job paused at a checkpoint while `running` (a job of a higher
    /// class) runs nested inside it; absent when nothing is paused.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub outer: Option<QueueEntry>,
}

/// A loaded model in `memory`'s reply.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MemoryModel {
    pub id: String,
    /// The video memory it is taken to hold (bytes).
    #[serde(default)]
    pub cost: u64,
}

/// A job's measured activation peak at one frame-size bucket.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MemoryPeak {
    /// `720p`, `1080p`, `1440p`, `2160p`, `larger` or `one` (commands without a frame size).
    pub bucket: String,
    #[serde(default)]
    pub bytes: u64,
    #[serde(default)]
    pub run_ms: u64,
    #[serde(default)]
    pub runs: u64,
    /// The retry level jobs of this size start at (0: whole frames; upscale 1-3:
    /// 1024, 512, 256 px tiles), raised once a job ran out of memory and finished smaller.
    #[serde(default, skip_serializing_if = "is_zero_u8")]
    pub level: u8,
}

fn is_zero_u8(n: &u8) -> bool {
    *n == 0
}

fn is_zero_u64(n: &u64) -> bool {
    *n == 0
}

fn is_zero_u32(n: &u32) -> bool {
    *n == 0
}

/// The last time a job ran out of video memory and was retried smaller.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct OomRetry {
    /// The command (`upscale`).
    pub cmd: String,
    /// The level it was retried at.
    #[serde(default)]
    pub level: u8,
    /// What that level means (`"512 px tiles"`).
    #[serde(default)]
    pub detail: String,
    /// Whether the retry finished.
    #[serde(default)]
    pub ok: bool,
    /// Seconds since (when the reply was made).
    #[serde(default)]
    pub ago_secs: u64,
}

/// One entry of the measured cost table: a model, or a multi-model job (its ids
/// joined by `+`, peaks only).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MemoryCost {
    pub id: String,
    /// What its last load took (0: not measured).
    #[serde(default)]
    pub weights: u64,
    #[serde(default)]
    pub load_ms: u64,
    /// What its last unload for room gave back in this worker process (0: not measured).
    #[serde(default)]
    pub resident: u64,
    #[serde(default)]
    pub peaks: Vec<MemoryPeak>,
}

/// `memory`'s result. The memory figures are bytes and absent off the GPU.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MemoryReply {
    /// What the worker keeps use under (every program on the GPU), `vramBudget`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub budget: Option<u64>,
    /// The free memory it keeps.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reserve: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub free: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total: Option<u64>,
    /// The models in memory, by id.
    #[serde(default)]
    pub loaded: Vec<MemoryModel>,
    /// The measured cost table, by id.
    #[serde(default)]
    pub costs: Vec<MemoryCost>,
    /// The table's file (absent: kept for this process only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub costs_file: Option<String>,
    /// Why `reserve` is what it is (as `hello`'s `reserveWhy`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reserve_why: Option<String>,
    /// The overcommit warning (as `hello`'s `spill`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spill: Option<String>,
    /// The most video memory other programs (the editor's compositor among them)
    /// used in the last 10 minutes, as measured between jobs (bytes).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub others_peak: Option<u64>,
    /// Jobs retried smaller after running out of memory, so far.
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub oom_retries: u64,
    /// The last such retry.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_oom_retry: Option<OomRetry>,
    /// The pinned models and who pins them.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pins: Vec<PinEntry>,
    /// The memory profile (as `hello`'s `profile`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub profile: Option<ProfileSummary>,
    /// The last job that planned more than the whole AI budget (small
    /// machines only; as `hello`'s `overBudget`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub over_budget: Option<String>,
}

/// How a model's weights are stored.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelKind {
    #[default]
    Safetensors,
    Onnx,
    /// A PyTorch checkpoint read through Candle's pickle loader.
    TorchPickle,
    /// A Hugging Face `tokenizer.json` (a model's companion file).
    Tokenizer,
    /// A model's configuration file (`config.json`).
    Config,
    /// A kind this version doesn't know (a newer worker's `check` reply, a newer
    /// registry file): read instead of failing the whole reply; the worker skips such entries.
    #[serde(other)]
    Other,
}

/// One registry model in `check`'s result.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelStatus {
    pub id: String,
    /// Path relative to its folder (`/`-separated).
    pub file: String,
    pub kind: ModelKind,
    pub licence: String,
    /// Expected size in bytes.
    pub size: u64,
    /// A file of the expected size is there.
    pub present: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    /// With `verify`: whether the present file matches the SHA-256.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verified: Option<bool>,
    /// `download` can fetch it (it has a source, and a mirror when the source is relative).
    pub downloadable: bool,
    /// In memory now.
    #[serde(default)]
    pub loaded: bool,
    /// The entry has no download source at all (an export made by hand): it is
    /// installed by putting its file in place. Optional (older workers leave it out).
    #[serde(default)]
    pub manual: bool,
    /// The registry's SHA-256 (lowercase hex); empty from an older worker.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub sha256: String,
    /// A frame-engine weight (looked up in the frame weights folder, then
    /// `<models>/frame-weights`), not a file of the models folder.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub frame_weights: bool,
}

/// `check`'s result.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CheckReply {
    pub device: String,
    #[serde(default)]
    pub ort: OrtInfo,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub models_dir: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frame_weights_dir: Option<String>,
    /// A weights mirror is configured.
    #[serde(default)]
    pub mirror: bool,
    pub models: Vec<ModelStatus>,
}

/// `download`'s result.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DownloadReply {
    pub model: String,
    pub path: String,
    pub bytes: u64,
    pub sha256: String,
    /// It was already there and verified: nothing was fetched.
    #[serde(default)]
    pub already: bool,
}

/// `similarity`'s result.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SimilarityReply {
    /// Cosine similarity (-1..1) of each input's speaker embedding to the reference's, in the
    /// order of `inputs`. The same voice scores about 0.6–1, different voices about -0.1–0.4.
    pub scores: Vec<f32>,
    /// The embedding model's registry id.
    pub model: String,
    /// The reference embedding came from the cache.
    #[serde(default)]
    pub cached: bool,
}

/// `speakerEmbed`'s result.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SpeakerEmbedReply {
    /// One 192-d, L2-normalised ECAPA embedding per span, in the order of `spans`.
    pub embeddings: Vec<Vec<f32>>,
}

/// `separate`'s result.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SeparateReply {
    /// The voice file written ([`SeparateParams::output`]).
    pub output: String,
    /// Seconds of audio separated.
    pub seconds: f64,
    /// The output's rate (the input's).
    pub rate: u32,
    /// The separator that ran.
    pub model: String,
}

/// `enhance`'s result.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EnhanceReply {
    /// The file written ([`EnhanceParams::output`]).
    pub output: String,
    /// Seconds of audio written.
    pub seconds: f64,
    /// The output's rate (48 000).
    pub rate: u32,
    /// The enhancer that ran.
    pub engine: String,
    /// The stages that ran (`sidon`; ClearVoice's `denoise` and / or `restore`).
    pub stages: Vec<String>,
    /// `cuda` or `cpu`.
    pub device: String,
    /// A share ([`EnhanceParams::chunks`]): the whole run's length (samples) the
    /// joined shares are cut or padded to, and its chunk count.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_out: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chunk_count: Option<u32>,
}

#[cfg(test)]
mod tests;
