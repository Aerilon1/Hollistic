//! The system check (`effectcraft-cli system-check [--json]`, Window ▸ AI Engine ▸
//! System's Check runtime; no first-run wizard): on a fresh or low-end PC, one table of the
//! NVIDIA card (compute capability, video memory, driver), NVDEC / NVENC per codec, the editor's
//! adapter, the CPU and RAM, the AI runtime (its source, the pack's DLL hashes, the VC++ runtime),
//! the ML worker's `hello` and the models folder, then one row per AI feature: GPU, CPU or
//! unavailable, and why.
//!
//! [`gather`] reads the machine (the driver through `effectcraft-nvcodec`, which needs no AI
//! runtime; the worker's `hello` and `check`); [`report`] turns [`Facts`] into rows and is pure, so
//! the tests give it fakes. The caller measures what only it knows ([`Machine`]: the CPU, RAM and
//! the Direct3D 12 / Vulkan adapter) and stops the worker afterwards if it started one for this.

use std::path::Path;
use std::time::Duration;

use effectcraft_ml_protocol::emulate::Emulation;
use effectcraft_ml_protocol::kernels::kernel_arch_fits;
use effectcraft_ml_protocol::{CheckParams, CheckReply, Command, HelloReply, ModelStatus, Vram, estimate_cost};
use serde_json::{Value, json};

use super::{Row, file_sha256};
use crate::runtime::RuntimeReport;
use crate::worker::MlHost;

/// The main worker build's PTX target (`effectcraft-ml-worker.exe`: the RTX 50 series, bf16).
pub const MAIN_ARCH: &str = "sm_120a";
/// The oldest CUDA version the AI runtime's DLLs (CUDA 13) run on: the driver must report it.
pub const MIN_CUDA: (u32, u32) = (13, 0);
/// The Whisper models Auto Captions can use, best first (`whisper-<name>` in the worker's registry).
pub const WHISPER_NAMES: &[&str] = &["large-v3-turbo", "large-v3", "medium", "small", "base", "tiny"];
const GIB: f64 = (1u64 << 30) as f64;
/// The row of the card the driver lists first (video decode and encode run there); the AI
/// helper's own card is in the "ML worker" row (with two cards they differ).
pub const VIDEO_CARD: &str = "Video card (decode, encode)";

/// The NVIDIA card as the driver reports it (the `device_facts`): the codecs' card, the one in
/// the lowest PCI slot.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Card {
    pub name: String,
    pub pci_bus_id: String,
    pub compute: Option<(u32, u32)>,
    /// Video memory in bytes (`EFFECTCRAFT_EMULATE`'s `vram` when emulated).
    pub vram: Option<u64>,
    /// The real total when `vram` is emulated.
    pub vram_real: Option<u64>,
    /// The CUDA version the driver supports (13020 = 13.2).
    pub cuda_driver: Option<u32>,
}

/// One NVDEC row: codec, chroma / depth, decodes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodeRow {
    pub codec: String,
    pub variant: String,
    pub ok: bool,
}

/// Hollistic: what Windows Media Foundation decodes on the GPU (any vendor).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WindowsDecode {
    /// The GPU it decodes on, e.g. "AMD Radeon RX 6600 (AMD)".
    pub adapter: String,
    /// One row per codec and depth (`variant` "8-bit" / "10-bit"), with the decoder's name
    /// (empty where it doesn't decode).
    pub rows: Vec<(DecodeRow, String)>,
}

/// What the caller measures (the CLI and the panel each have their own readings).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Machine {
    pub cpu: Option<String>,
    /// Logical cores (as the app sees them: emulated when `EFFECTCRAFT_EMULATE` says so).
    pub cores: usize,
    pub ram_total: Option<u64>,
    /// The Direct3D 12 / Vulkan adapter (wgpu): "NVIDIA GeForce RTX 5060 Ti (Dx12, DiscreteGpu)".
    pub adapter: Option<String>,
    /// `EFFECTCRAFT_EMULATE`'s description when it is set (`cores 12, RAM 8 GB, VRAM 6 GB`).
    pub emulation: Option<String>,
}

/// The runtime pack's `dlls.json` against the files.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Hashes {
    /// No runtime folder, or no `dlls.json` in it.
    NoRecord,
    /// A `dlls.json` without file hashes (made by `--sync`): the wheels it came from.
    PinsOnly(String),
    /// A pack's `dlls.json`: how many files match, and those that differ or are gone.
    Files { matching: usize, changed: Vec<String>, missing: Vec<String> },
}

/// Everything [`report`] reads.
#[derive(Clone, Debug)]
pub struct Facts {
    pub card: Result<Card, String>,
    pub decode: Result<Vec<DecodeRow>, String>,
    /// The codecs NVENC encodes (`h264`, `hevc`, `av1`).
    pub encode: Result<Vec<String>, String>,
    /// Hollistic: Media Foundation's hardware decoders.
    pub windows_decode: Result<WindowsDecode, String>,
    pub machine: Machine,
    pub runtime: RuntimeReport,
    pub hashes: Hashes,
    pub hello: Result<HelloReply, String>,
    /// The worker's `check`: every registry model and whether its file is there.
    pub models: Result<Vec<ModelStatus>, String>,
}

/// Where an AI feature runs on this machine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Place {
    Gpu,
    Cpu,
    Unavailable,
}

impl Place {
    pub fn label(self) -> &'static str {
        match self {
            Place::Gpu => "GPU",
            Place::Cpu => "CPU",
            Place::Unavailable => "unavailable",
        }
    }
}

/// One AI feature's row of the table.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FeatureRow {
    pub feature: String,
    pub place: Place,
    /// Fits the worker's video-memory budget (`None`: not on the GPU, or not known).
    pub fits: Option<bool>,
    pub reason: String,
}

/// The whole check.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SystemReport {
    pub rows: Vec<Row>,
    pub features: Vec<FeatureRow>,
}

impl SystemReport {
    pub fn fails(&self) -> usize {
        self.rows.iter().filter(|r| r.status == "FAIL").count()
    }

    pub fn row(&self, check: &str) -> Option<&Row> {
        self.rows.iter().find(|r| r.check == check)
    }

    pub fn feature(&self, name: &str) -> Option<&FeatureRow> {
        self.features.iter().find(|f| f.feature == name)
    }

    /// One line per row, then one per feature ("Depth: GPU — …").
    pub fn lines(&self) -> Vec<String> {
        let mut out: Vec<String> = self.rows.iter().map(|r| format!("{} [{}]: {}", r.check, r.status, r.detail)).collect();
        out.extend(self.features.iter().map(|f| format!("{}: {} — {}", f.feature, f.place.label(), f.reason)));
        out
    }

    /// The rows as `runtime --check`'s table, then the feature table.
    pub fn text(&self) -> String {
        let w0 = self.features.iter().map(|f| f.feature.chars().count()).chain([7]).max().unwrap_or(7);
        let w1 = self.features.iter().map(|f| f.place.label().len()).chain([4]).max().unwrap_or(4);
        let mut t = format!("{:<w0$} {:<w1$} Why\n{:<w0$} {:<w1$} ---\n", "Feature", "Runs", "-------", "----");
        for f in &self.features {
            t.push_str(&format!("{:<w0$} {:<w1$} {}\n", f.feature, f.place.label(), f.reason));
        }
        format!("{}\n\nAI features\n\n{}", super::table(&self.rows), t.trim_end())
    }

    pub fn to_json(&self) -> Value {
        json!({
            "ok": self.fails() == 0,
            "fails": self.fails(),
            "rows": self.rows.iter().map(|r| json!({"check": r.check, "status": r.status, "detail": r.detail})).collect::<Vec<_>>(),
            "features": self.features.iter().map(|f| json!({"feature": f.feature, "runs": f.place.label(), "fits": f.fits, "reason": f.reason})).collect::<Vec<_>>(),
        })
    }
}

fn gb(bytes: u64) -> String {
    format!("{:.1} GB", bytes as f64 / GIB)
}

// ---------------------------------------------------------------------------------------------
// the rows
// ---------------------------------------------------------------------------------------------

/// The rows and the feature table of `f`.
pub fn report(f: &Facts) -> SystemReport {
    let mut rows: Vec<Row> = Vec::new();
    let mut add = |check: &str, status: &str, detail: String| rows.push(Row { check: check.into(), status: status.into(), detail });
    match &f.card {
        Ok(c) => {
            let bus = if c.pci_bus_id.is_empty() { String::new() } else { format!(" ({})", c.pci_bus_id) };
            add(VIDEO_CARD, "PASS", format!("{}{bus}", c.name));
            let (st, d) = compute_row(c.compute);
            add("Compute capability", st, d);
            match (c.vram, c.vram_real) {
                (Some(v), Some(real)) if real != v => add("Video memory", "INFO", format!("{} (emulated; the card has {})", gb(v), gb(real))),
                (Some(v), _) => add("Video memory", "INFO", gb(v)),
                (None, _) => add("Video memory", "WARN", "the driver didn't say".into()),
            }
            let (st, d) = driver_row(c.cuda_driver);
            add("NVIDIA driver", st, d);
        }
        Err(e) => {
            add(VIDEO_CARD, "WARN", format!("no NVIDIA card the driver can open ({e}): AI features run on the CPU, video decodes and encodes in software"));
        }
    }
    match &f.decode {
        Ok(d) => {
            for codec in ["H.264", "HEVC", "VP9", "AV1"] {
                let mine: Vec<&DecodeRow> = d.iter().filter(|r| r.codec == codec).collect();
                let yes: Vec<&str> = mine.iter().filter(|r| r.ok).map(|r| r.variant.as_str()).collect();
                let no: Vec<&str> = mine.iter().filter(|r| !r.ok).map(|r| r.variant.as_str()).collect();
                let name = format!("NVDEC {codec}");
                if yes.is_empty() {
                    add(&name, "INFO", "no: decoded in software".into());
                } else if no.is_empty() {
                    add(&name, "PASS", format!("yes ({})", yes.join(", ")));
                } else {
                    add(&name, "PASS", format!("yes ({}); in software: {}", yes.join(", "), no.join(", ")));
                }
            }
        }
        Err(e) => add("NVDEC", "INFO", format!("unavailable ({e}): video decodes in software")),
    }
    match &f.encode {
        Ok(codecs) => {
            for (name, label) in [("h264", "H.264"), ("hevc", "HEVC"), ("av1", "AV1")] {
                if codecs.iter().any(|c| c == name) {
                    add(&format!("NVENC {label}"), "PASS", "yes".into());
                } else {
                    add(&format!("NVENC {label}"), "INFO", format!("no {label} encoder on this card: exports use the software encoder"));
                }
            }
        }
        Err(e) => add("NVENC", "INFO", format!("unavailable ({e}): exports use the software encoders")),
    }
    // Hollistic: the second hardware path, and which decoder Automatic picks per codec.
    match &f.windows_decode {
        Ok(w) => {
            for codec in ["H.264", "HEVC"] {
                let mine: Vec<&(DecodeRow, String)> = w.rows.iter().filter(|(r, _)| r.codec == codec).collect();
                let yes: Vec<&str> = mine.iter().filter(|(r, _)| r.ok).map(|(r, _)| r.variant.as_str()).collect();
                let name = format!("Windows decode {codec}");
                match mine.iter().find(|(r, _)| r.ok) {
                    Some((_, decoder)) => add(&name, "PASS", format!("yes ({}) on {}, {decoder}", yes.join(", "), w.adapter)),
                    None => add(&name, "INFO", format!("no hardware decoder on {}", w.adapter)),
                }
            }
        }
        Err(e) => add("Windows decode", "INFO", format!("unavailable ({e})")),
    }
    add("Hardware decoding (Automatic)", "INFO", automatic_choice(f));
    let m = &f.machine;
    match &m.adapter {
        Some(a) => add("Direct3D 12 / Vulkan adapter", "PASS", a.clone()),
        None => add("Direct3D 12 / Vulkan adapter", "WARN", "none found: the editor renders on the CPU".into()),
    }
    let cpu = m.cpu.clone().unwrap_or_else(|| "CPU".into());
    add("CPU", "INFO", format!("{cpu}, {} threads", m.cores));
    match m.ram_total {
        Some(r) => add("RAM", "INFO", gb(r)),
        None => add("RAM", "WARN", "not measured".into()),
    }
    if let Some(e) = &m.emulation {
        add("Emulation", "INFO", format!("EFFECTCRAFT_EMULATE: {e}"));
    }
    let r = &f.runtime;
    // The worker starts without its CUDA DLLs, on the CPU: a warning, not a pass.
    let st = match (r.ok(), r.cpu_only.is_empty()) {
        (false, _) => "FAIL",
        (true, false) => "WARN",
        (true, true) => "PASS",
    };
    add("AI runtime", st, r.summary());
    add("Runtime folder", "INFO", r.source.describe());
    match &f.hashes {
        Hashes::NoRecord => add("Runtime DLL hashes", "INFO", "no dlls.json in the runtime folder: nothing to compare".into()),
        Hashes::PinsOnly(p) => add("Runtime DLL hashes", "INFO", format!("dlls.json records the wheels only ({p})")),
        Hashes::Files { matching, changed, missing } if changed.is_empty() && missing.is_empty() => {
            add("Runtime DLL hashes", "PASS", format!("{matching} files match dlls.json"))
        }
        Hashes::Files { matching, changed, missing } => {
            let mut d = format!("{matching} match; ");
            if !changed.is_empty() {
                d.push_str(&format!("changed: {}", changed.join(", ")));
            }
            if !missing.is_empty() {
                d.push_str(&format!("{}missing: {}", if changed.is_empty() { "" } else { "; " }, missing.join(", ")));
            }
            add("Runtime DLL hashes", "FAIL", format!("{d} (copy the runtime pack again)"))
        }
    }
    match r.vcpp_line() {
        Some(l) => add("VC++ runtime", "FAIL", l),
        None if r.worker.is_ok() && r.ort.as_ref().is_some_and(|(_, ok)| *ok) => add("VC++ runtime", "PASS", "found (ONNX Runtime loads)".into()),
        None => add("VC++ runtime", "INFO", "not checked (no ONNX Runtime in the runtime folder)".into()),
    }
    match &f.hello {
        Ok(h) => {
            let worker = r.worker.as_ref().map(|p| p.display().to_string()).unwrap_or_default();
            let ort = match (&h.ort.version, h.ort.cuda) {
                (Some(v), true) => format!("ONNX Runtime {v} (CUDA)"),
                (Some(v), false) => format!("ONNX Runtime {v} (CPU{})", h.ort.error.as_deref().map(|e| format!(": {e}")).unwrap_or_default()),
                (None, _) => format!("ONNX Runtime not loaded{}", h.ort.error.as_deref().map(|e| format!(": {e}")).unwrap_or_default()),
            };
            match (&f.card, h.device.starts_with("cuda:")) {
                // An NVIDIA card is there but the AI runs on the CPU: say why,
                // never a clean pass (a CPU-only helper used to read "PASS cpu").
                (Ok(c), false) => add("ML worker", "WARN", format!("{}; {ort}; {worker}", card_unused(&c.name, h))),
                (_, on_card) => {
                    let cpu_why = h.device_error.as_deref().map(|e| format!(" ({e})")).unwrap_or_default();
                    let st = if h.cuda_build && !on_card { "WARN" } else { "PASS" };
                    add("ML worker", st, format!("{}{cpu_why}; {ort}; {worker}", h.device));
                }
            }
            add("Worker kernels", kernels_status(h), kernels_detail(h));
        }
        Err(e) => add("ML worker", "FAIL", format!("did not answer: {e}")),
    }
    for (label, dir) in [("Models folder", &r.models_dir), ("Frame weights folder", &r.frame_weights_dir)] {
        match dir {
            Some((p, true)) => add(label, "PASS", p.display().to_string()),
            Some((p, false)) => add(label, "WARN", format!("{} does not exist", p.display())),
            // Unset, the frame weights are the models folder's `frame-weights` (where the
            // bundled ones are): nothing to set.
            None if label != "Models folder" && matches!(r.models_dir, Some((_, true))) => {
                add(label, "PASS", "the models folder's frame-weights (default)".into())
            }
            None => add(label, "WARN", "not set (Help > AI Add-ons > Change folder…)".into()),
        }
    }
    SystemReport { rows, features: features(f) }
}

fn compute_row(cc: Option<(u32, u32)>) -> (&'static str, String) {
    match cc {
        None => ("WARN", "the driver didn't say".into()),
        Some(cc) if kernel_arch_fits(cc, MAIN_ARCH) => ("PASS", format!("{}.{} (sm_{}{}): the main ML worker (bf16)", cc.0, cc.1, cc.0, cc.1)),
        Some(cc) if kernel_arch_fits(cc, crate::worker_pick::SM75_ARCH) => {
            ("PASS", format!("{}.{} (sm_{}{}): the sm_75 ML worker (no bf16 kernels)", cc.0, cc.1, cc.0, cc.1))
        }
        Some(cc) => ("WARN", format!("{}.{}: older than Turing (7.5): the ML worker's GPU kernels can't run, AI runs on the CPU", cc.0, cc.1)),
    }
}

fn driver_row(v: Option<u32>) -> (&'static str, String) {
    match v {
        None => ("WARN", "the driver didn't say which CUDA it supports".into()),
        Some(v) => {
            let (ma, mi) = (v / 1000, (v % 1000) / 10);
            if (ma, mi) >= MIN_CUDA {
                ("PASS", format!("supports CUDA {ma}.{mi}"))
            } else {
                // Driver 580 (R580) is NVIDIA's documented CUDA 13.0 minimum; not verified on an old driver here.
                (
                    "FAIL",
                    format!("supports CUDA {ma}.{mi}, the AI runtime needs {}.{}: update the NVIDIA driver to version 580 or newer", MIN_CUDA.0, MIN_CUDA.1),
                )
            }
        }
    }
}

/// The "ML worker" row when the helper runs on the CPU although the NVIDIA card
/// `card` is there: why the card isn't used, in plain words.
pub fn card_unused(card: &str, h: &HelloReply) -> String {
    let why = h
        .device_error
        .clone()
        .or_else(|| h.kernels.kernel_probe.as_ref().filter(|p| !p.pass).map(|p| p.reason.clone().unwrap_or_else(|| "the graphics card test failed".into())))
        .unwrap_or_else(|| {
            if h.cuda_build {
                "the graphics card didn't start".into()
            } else {
                "this AI helper was built without graphics card support (a CPU-only build)".into()
            }
        });
    format!("the AI runs on the CPU (slow), not on the {card}: {why}")
}

fn kernels_status(h: &HelloReply) -> &'static str {
    match &h.kernels.kernel_probe {
        Some(p) if !p.pass => "FAIL",
        _ => "INFO",
    }
}

fn kernels_detail(h: &HelloReply) -> String {
    let k = &h.kernels;
    if !h.cuda_build {
        return "a CPU-only worker build (no GPU kernels)".into();
    }
    let probe = match &k.kernel_probe {
        Some(p) if p.pass => "kernelProbe: pass".to_string(),
        Some(p) => format!("kernelProbe: FAIL ({})", p.reason.as_deref().unwrap_or("no reason given")),
        None => "kernelProbe: not run".into(),
    };
    format!(
        "computeCap {}, kernelArch {}, bf16 {}, {probe}",
        k.compute_cap.as_deref().unwrap_or("?"),
        k.kernel_arch.as_deref().unwrap_or("?"),
        k.bf16.map_or("?".to_string(), |b| b.to_string())
    )
}

// ---------------------------------------------------------------------------------------------
// the feature table
// ---------------------------------------------------------------------------------------------

/// What runs a feature's models in the worker.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Engine {
    /// Candle (CUDA kernels, else the CPU).
    Candle,
    /// ONNX Runtime (its CUDA provider, else its CPU provider).
    Ort,
}

/// The features the table lists, their engine, and their model sets: each set is the registry
/// ids one way of running it needs (any one complete set will do).
pub fn feature_specs() -> Vec<(&'static str, Engine, Vec<Vec<String>>)> {
    use effectcraft_ml_protocol as p;
    let ids = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<String>>();
    let precisions = |models: &[&str]| models.iter().flat_map(|m| ["fp16", "fp32"].map(|q| vec![format!("{m}-{q}")])).collect::<Vec<_>>();
    let whisper = WHISPER_NAMES.iter().map(|n| crate::speech::whisper_ids(n).to_vec()).collect();
    let interp = p::INTERP_MODELS.iter().flat_map(|m| ["fp16", "fp32"].map(|q| vec![format!("{m}-{q}")])).collect();
    let isolation = vec![ids(&["dfn3-enc", "dfn3-erb-dec", "dfn3-df-dec", "dfn3-config"]), ids(&["htdemucs-vocals"])];
    let enhance = vec![ids(p::ENHANCE_SIDON_MODELS), ids(p::ENHANCE_CLEARVOICE_MODELS)];
    let cutout = p::CUTOUT_FILES.iter().map(|(_, files)| files.iter().map(|(id, _)| id.to_string()).collect()).collect();
    // (`UPSCALE_FILES`' built-in file is registered as `<model>-fp16` too.)
    let upscale = precisions(p::UPSCALE_MODELS);
    vec![
        ("Auto Captions", Engine::Candle, whisper),
        ("Voice Isolation", Engine::Ort, isolation),
        ("Speech Enhance", Engine::Ort, enhance),
        ("Interpolation", Engine::Ort, interp),
        ("Upscale", Engine::Ort, upscale),
        ("Cutout", Engine::Ort, cutout),
        ("Scene Cuts", Engine::Ort, precisions(p::CUT_MODELS)),
    ]
}

/// How complete a model set is on this machine.
#[derive(Clone, Debug, PartialEq, Eq)]
enum SetState {
    /// Every file is there: their bytes.
    Installed(u64),
    /// Some aren't, but the worker can download them: every file's bytes.
    Downloadable(u64),
    /// These ids are neither there nor downloadable.
    Missing(Vec<String>),
}

fn set_state(set: &[String], models: &[ModelStatus]) -> SetState {
    let mut bytes = 0u64;
    let mut downloads = false;
    let mut missing = Vec::new();
    for id in set {
        match models.iter().find(|m| &m.id == id) {
            Some(m) if m.present => bytes = bytes.saturating_add(m.size),
            Some(m) if m.downloadable => {
                bytes = bytes.saturating_add(m.size);
                downloads = true;
            }
            _ => missing.push(id.clone()),
        }
    }
    match (missing.is_empty(), downloads) {
        (true, false) => SetState::Installed(bytes),
        (true, true) => SetState::Downloadable(bytes),
        (false, _) => SetState::Missing(missing),
    }
}

/// The worker's video-memory budget for models (bytes): its memory profile's on CUDA, never more
/// than `runtime.json`'s `vramBudget`.
pub fn vram_budget(h: &HelloReply) -> Option<u64> {
    let profile = h.profile.as_ref().filter(|p| p.device == "cuda").map(|p| p.budget).filter(|b| *b > 0);
    match (profile, h.vram_budget.filter(|b| *b > 0)) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    }
}

fn features(f: &Facts) -> Vec<FeatureRow> {
    feature_specs().into_iter().map(|(name, engine, sets)| feature_row(name, engine, &sets, &f.hello, &f.models)).collect()
}

/// One feature's row (pure: the tests call it with fakes).
pub fn feature_row(
    name: &str,
    engine: Engine,
    sets: &[Vec<String>],
    hello: &Result<HelloReply, String>,
    models: &Result<Vec<ModelStatus>, String>,
) -> FeatureRow {
    let row = |place: Place, fits: Option<bool>, reason: String| FeatureRow { feature: name.to_string(), place, fits, reason };
    let h = match hello {
        Ok(h) => h,
        // (Its reason is the ML worker row's: not repeated ten times.)
        Err(_) => return row(Place::Unavailable, None, "the ML worker did not answer (see the ML worker row)".into()),
    };
    // Where it would run.
    let (place, mut why) = match engine {
        Engine::Candle if h.device.starts_with("cuda:") => (Place::Gpu, format!("Candle on {}", h.device.trim_start_matches("cuda:"))),
        Engine::Candle => {
            let why = h.device_error.clone().or_else(|| h.kernels.kernel_probe.as_ref().filter(|p| !p.pass).and_then(|p| p.reason.clone()));
            (Place::Cpu, format!("Candle on the CPU ({})", why.unwrap_or_else(|| "a CPU-only worker build".into())))
        }
        Engine::Ort if !h.ort.available => {
            return row(Place::Unavailable, None, format!("ONNX Runtime isn't loaded ({})", h.ort.error.as_deref().unwrap_or("no reason given")));
        }
        Engine::Ort if h.ort.cuda => (Place::Gpu, "ONNX Runtime CUDA".to_string()),
        Engine::Ort => (Place::Cpu, format!("ONNX Runtime on the CPU ({})", h.ort.error.as_deref().unwrap_or("no CUDA provider"))),
    };
    // Its models.
    let models = match models {
        Ok(m) => m,
        Err(e) => return row(place, None, format!("{why}; models not checked ({e})")),
    };
    let states: Vec<SetState> = sets.iter().map(|s| set_state(s, models)).collect();
    let installed = states.iter().filter_map(|s| if let SetState::Installed(b) = s { Some(*b) } else { None }).min();
    let downloadable = states.iter().filter_map(|s| if let SetState::Downloadable(b) = s { Some(*b) } else { None }).min();
    let bytes = match (installed, downloadable) {
        (Some(b), _) => b,
        (None, Some(b)) => {
            why.push_str("; downloads its model on first use");
            b
        }
        (None, None) => {
            let fewest = states.iter().filter_map(|s| if let SetState::Missing(m) = s { Some(m) } else { None }).min_by_key(|m| m.len());
            let ids = fewest.map(|m| m.join(", ")).unwrap_or_else(|| "no model known".into());
            return row(Place::Unavailable, None, format!("model not installed ({ids}): put its files in the models / frame weights folder"));
        }
    };
    // The worker's memory profile's fit (only meaningful on the card).
    let mut fits = None;
    if place == Place::Gpu
        && let Some(budget) = vram_budget(h)
    {
        let need = estimate_cost(engine == Engine::Ort, bytes);
        let ok = need <= budget;
        fits = Some(ok);
        if ok {
            why.push_str(&format!("; fits ({} of {} AI budget)", gb(need), gb(budget)));
        } else {
            why.push_str(&format!("; needs about {}, more than this card's {} AI budget: may run out of video memory", gb(need), gb(budget)));
        }
    }
    row(place, fits, why)
}

// ---------------------------------------------------------------------------------------------
// reading the machine
// ---------------------------------------------------------------------------------------------

/// `dlls.json` in `root` against the files beside it.
pub fn dll_hashes(root: Option<&Path>) -> Hashes {
    let Some(root) = root else { return Hashes::NoRecord };
    let Ok(text) = std::fs::read_to_string(root.join("dlls.json")) else { return Hashes::NoRecord };
    let Ok(v) = serde_json::from_str::<Value>(text.trim_start_matches('\u{feff}')) else {
        return Hashes::Files { matching: 0, changed: vec!["dlls.json (not JSON)".into()], missing: vec![] };
    };
    let Some(files) = v.get("files").and_then(Value::as_object) else {
        return Hashes::PinsOnly(v.get("pins").and_then(Value::as_str).unwrap_or("no pins").to_string());
    };
    let (mut matching, mut changed, mut missing) = (0, Vec::new(), Vec::new());
    for (rel, want) in files {
        // A relative path inside the folder only (`ort/x.dll`, `cuda/bin/y.dll`).
        let parts: Vec<&str> = rel.split(['/', '\\']).collect();
        if parts.iter().any(|p| p.is_empty() || *p == "." || *p == ".." || p.contains(':')) {
            changed.push(format!("{rel} (not a path inside the folder)"));
            continue;
        }
        let p = parts.iter().fold(root.to_path_buf(), |a, c| a.join(c));
        match cached_sha256(&p) {
            Ok(h) if want.as_str().is_some_and(|w| w.eq_ignore_ascii_case(&h)) => matching += 1,
            Ok(_) => changed.push(rel.clone()),
            Err(_) => missing.push(rel.clone()),
        }
    }
    changed.sort();
    missing.sort();
    Hashes::Files { matching, changed, missing }
}

/// [`file_sha256`] of a plain file only (a device name such as `CON` would
/// block on the console, `NUL` hashes as empty), and once per process while its size and modified
/// time stay the same: a pack's DLLs are gigabytes, and Check runtime may be pressed again.
fn cached_sha256(p: &Path) -> Result<String, String> {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock, PoisonError};
    type Key = (std::path::PathBuf, u64, Option<std::time::SystemTime>);
    static CACHE: OnceLock<Mutex<HashMap<Key, String>>> = OnceLock::new();
    let meta = std::fs::metadata(p).map_err(|e| format!("{}: {e}", p.display()))?;
    if !meta.is_file() {
        return Err(format!("{}: not a file", p.display()));
    }
    let key = (p.to_path_buf(), meta.len(), meta.modified().ok());
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(h) = cache.lock().unwrap_or_else(PoisonError::into_inner).get(&key) {
        return Ok(h.clone());
    }
    let h = file_sha256(p)?;
    let mut map = cache.lock().unwrap_or_else(PoisonError::into_inner);
    // (Bounded: a pack lists a few dozen DLLs; stale entries of replaced files go with a full map.)
    if map.len() >= 4096 {
        map.clear();
    }
    map.insert(key, h.clone());
    Ok(h)
}

/// Hollistic: the decoder Settings ▸ Import ▸ Hardware Decoding ▸ Automatic uses for 8-bit
/// 4:2:0 footage of each codec: NVDEC, then Windows Media Foundation, then software.
pub fn automatic_choice(f: &Facts) -> String {
    let nv = |codec: &str| f.decode.as_ref().is_ok_and(|d| d.iter().any(|r| r.codec == codec && r.variant == "4:2:0 8-bit" && r.ok));
    let win = |codec: &str| f.windows_decode.as_ref().is_ok_and(|w| w.rows.iter().any(|(r, _)| r.codec == codec && r.variant == "8-bit" && r.ok));
    let pick = |c: &str| match (nv(c), win(c)) {
        (true, _) => "NVIDIA NVDEC",
        (false, true) => "Windows Media Foundation",
        _ => "software",
    };
    ["H.264", "HEVC", "VP9", "AV1"].iter().map(|&c| format!("{c}: {}", pick(c))).collect::<Vec<_>>().join(" · ")
}

/// Hollistic: what Windows Media Foundation decodes on the GPU, from Direct3D 11 and the
/// installed decoders (no AI runtime needed).
pub fn read_windows_decode() -> Result<WindowsDecode, String> {
    use effectcraft_mfdecode as mf;
    let a = mf::adapter().map_err(|e| e.0)?;
    let rows = mf::decode_support()
        .into_iter()
        .map(|(c, bits, ok)| {
            let decoder = if ok { mf::decoder_name(c, bits).unwrap_or_else(|e| e.0) } else { String::new() };
            (DecodeRow { codec: c.label().into(), variant: format!("{bits}-bit"), ok }, decoder)
        })
        .collect();
    Ok(WindowsDecode { adapter: format!("{} ({})", a.name, a.vendor()), rows })
}

/// The card and its codecs, straight from the driver (no AI runtime needed).
pub fn read_card(e: &Emulation) -> (Result<Card, String>, Result<Vec<DecodeRow>, String>, Result<Vec<String>, String>) {
    let card = effectcraft_nvcodec::device_facts().map_err(|e| e.0).map(|d| {
        let vram = d.total_memory.map(|t| e.vram(Vram { total: t, free: t }).total);
        Card { name: d.name, pci_bus_id: d.pci_bus_id, compute: d.compute, vram, vram_real: d.total_memory, cuda_driver: d.driver_version }
    });
    #[cfg(all(windows, target_arch = "x86_64"))]
    let decode = if card.is_ok() {
        Ok(effectcraft_nvcodec::decode_support()
            .into_iter()
            .map(|(c, ch, bits, ok)| DecodeRow { codec: dec_name(c).into(), variant: format!("{} {bits}-bit", chroma_name(ch)), ok })
            .collect())
    } else {
        Err("no NVIDIA card".to_string())
    };
    #[cfg(all(windows, target_arch = "x86_64"))]
    let encode = effectcraft_nvcodec::encode_codecs().map(|v| v.into_iter().map(|c| c.name().to_string()).collect()).map_err(|e| e.0);
    #[cfg(not(all(windows, target_arch = "x86_64")))]
    let (decode, encode) = (Err("NVDEC is only wired up on Windows x64".to_string()), Err("NVENC is only wired up on Windows x64".to_string()));
    (card, decode, encode)
}

#[cfg(all(windows, target_arch = "x86_64"))]
fn dec_name(c: effectcraft_nvcodec::DecCodec) -> &'static str {
    use effectcraft_nvcodec::DecCodec::*;
    match c {
        H264 => "H.264",
        Hevc => "HEVC",
        Vp9 => "VP9",
        Av1 => "AV1",
    }
}

#[cfg(all(windows, target_arch = "x86_64"))]
fn chroma_name(c: effectcraft_nvcodec::Chroma) -> &'static str {
    use effectcraft_nvcodec::Chroma::*;
    match c {
        C420 => "4:2:0",
        C422 => "4:2:2",
        C444 => "4:4:4",
    }
}

/// Everything [`report`] reads: the card, the runtime, the worker's `hello` and `check` (`host`
/// starts the worker if it isn't running; the caller stops it when it started it for this).
pub fn gather(host: &MlHost, machine: Machine, timeout: Duration) -> Facts {
    let (card, decode, encode) = read_card(&Emulation::active());
    let hello = host.hello(timeout).map_err(|e| e.to_string());
    let models = match &hello {
        Ok(_) => host.call_as::<CheckReply>(&Command::Check(CheckParams { models: None, verify: false }), timeout).map(|r| r.models).map_err(|e| e.to_string()),
        Err(e) => Err(e.clone()),
    };
    let runtime = host.report();
    let hashes = dll_hashes(runtime.root.as_deref());
    let windows_decode = read_windows_decode();
    Facts { card, decode, encode, windows_decode, machine, runtime, hashes, hello, models }
}

/// The adapter line for [`Machine::adapter`] from wgpu's adapter info.
pub fn adapter_line(name: &str, backend: &str, kind: &str) -> String {
    format!("{name} ({backend}, {kind})")
}

/// `EFFECTCRAFT_EMULATE`'s description when it is set, for [`Machine::emulation`].
pub fn emulation_line() -> Option<String> {
    let e = Emulation::active();
    (!e.is_off()).then(|| e.describe())
}
