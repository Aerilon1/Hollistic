//! The AI runtime check that `effectcraft-regress runtime --check` prints (moved here
//! from `regress/src/runtime.rs`, so the app's own system check can share it; the repo tool
//! keeps `--sync` / `--pack`), and [`system`]: `effectcraft-cli system-check` and AI Engine ▸
//! System's Check runtime.
//!
//! * `<root>\ort` holds `onnxruntime*.dll`, `<root>\cuda\bin` the CUDA / cuDNN DLLs; `--sync` makes
//!   them from the pinned PyPI wheels below and records the pins in `<root>\dlls.json`.
//! * [`check`] is read-only: PASS / FAIL / INFO / WARN rows. Its two outside effects, the
//!   LoadLibrary probe (a child PowerShell: our code has no `unsafe`) and the worker's `hello`, go
//!   through [`Probes`], so the tests use temp folders and fixtures only.
//! * `<root>\python`, `env`, `tools` (left by the script in earlier versions) are only reported, never read
//!   or deleted.

use std::collections::{HashSet, VecDeque};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use serde_json::{Map, Value};
use sha2::{Digest, Sha256};

use crate::pe;

// The system check (item 2).
pub mod components; // The component manager's folders and hooks for the app and the CLI
pub mod models;
pub mod system;

/// The DLLs the ML worker needs when no worker build can be read (cudarc's dynamic-linking imports).
pub const DEFAULT_WORKER_IMPORTS: [&str; 3] = ["cublas64_13.dll", "cublasLt64_13.dll", "curand64_10.dll"];
pub const ORT_DLLS: [&str; 3] = ["onnxruntime.dll", "onnxruntime_providers_cuda.dll", "onnxruntime_providers_shared.dll"];
/// What ONNX Runtime's CUDA provider loads at run time (in no import table).
pub const ORT_CUDA_RUNTIME: [&str; 3] = ["cudart64_13.dll", "cudnn64_9.dll", "cufft64_12.dll"];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// Every DLL below a folder named `bin` goes to `cuda\bin`.
    Cuda,
    /// `onnxruntime\capi\<ORT_DLLS>` goes to `ort`.
    Ort,
}

/// A pinned PyPI wheel. `hashes`: every file of that release; the Windows wheel is the one whose
/// digest PyPI reports.
#[derive(Clone, Debug)]
pub struct Pin {
    pub name: &'static str,
    pub version: &'static str,
    pub kind: Kind,
    pub hashes: &'static [&'static str],
}

/// The script's own pins; nothing new.
pub const PINS: [Pin; 8] = [
    Pin {
        name: "nvidia-cublas",
        version: "13.4.0.1",
        kind: Kind::Cuda,
        hashes: &[
            "37a142e2643c928f498f12f4f61c2ecd1c6c6c9608e16f6a4d45ec8d5d057733",
            "53bf22e2ccbf644db74b6cc21cea7f5efb1a52aa64515438b430abbd05af4106",
            "705d7d214fbb20f134415ecadc488abf74f444c155a6555dec5687404afb18a9",
        ],
    },
    Pin {
        name: "nvidia-cuda-nvrtc",
        version: "13.2.86",
        kind: Kind::Cuda,
        hashes: &[
            "1e5d7b411a2eb83f5c71c98d58133a763fc9fa86a4241ee320c5c4782d9ad1fd",
            "8111c5130e967b78222ea2124145f8efe9ce201b752b2579a2513100a53be1c5",
            "bf070582c2d8b03f681cea8d34a9de900d808607deb813a826ecb3a585606f9a",
        ],
    },
    Pin {
        name: "nvidia-cuda-runtime",
        version: "13.2.86",
        kind: Kind::Cuda,
        hashes: &[
            "3498247680dfddce31bad102af7e3e26fc795342a3cac64722bb0fa95e7f60f0",
            "37844957894bfdecf90243568d21a2cb251b66106915b71459a23c8e6ef2da69",
            "b26f5dd86e67f0eb404ae679185e1c49fe546fa9a47b32dee31312f65ccfe764",
        ],
    },
    Pin {
        name: "nvidia-cudnn-cu13",
        version: "9.24.0.43",
        kind: Kind::Cuda,
        hashes: &[
            "67a7273b5cf062f9446fd76cf464351a1c0f66501e6cd78f6675c0d604d8ac87",
            "71f181cd810e90f9b6023b01186fe82d13d65f0ec098581ee201d39fad769e4b",
            "a6812a554a1ff0413e9c52b84c26c050380649ab9615f9c16bded368ce9f421f",
        ],
    },
    Pin {
        name: "nvidia-cufft",
        version: "12.2.0.57",
        kind: Kind::Cuda,
        hashes: &[
            "1ed438568ae1088ba2c25789d10205d4104b8b140b7bd942e39a787947a0fb74",
            "34da27fadf3979b0b042c43823f0530be8408b86df31ee0108e1ca0b621d4ef6",
            "89b78b2b60d6ca1fb7dab7d1a4af135d69d586d18a216ca84e51db5901cd41d0",
        ],
    },
    Pin {
        name: "nvidia-curand",
        version: "10.4.2.66",
        kind: Kind::Cuda,
        hashes: &[
            "9bb3796a2f6223454b2e326e3d7572c1500cfa4d629de827676b4eeecd30ab0c",
            "cb61a0bb7e7a7446b25bf5ff93aa560009dd738b48ed52f57ae764a4cae37381",
            "d74b0afb1da0d78c777b11141d2d539dc224126eb6f5b2fe9c1746aa45630460",
        ],
    },
    Pin {
        name: "nvidia-nvjitlink",
        version: "13.2.86",
        kind: Kind::Cuda,
        hashes: &[
            "285a9cead9924391588d794400bdd7e8f9d1a277a7d78ed79acfa0ea702a14dd",
            "4c90580631da1670c2cecfbdf8365247c4bfd9eabb4de63f2e3004223d1b7f5f",
            "a00bce228c75c569ba0be19c4adb1f463e2ba74e18d49f851803e02517c4b447",
        ],
    },
    Pin {
        name: "onnxruntime-gpu",
        version: "1.28.0",
        kind: Kind::Ort,
        hashes: &[
            "00445199a517ed8216a02480a2070386ba72ff519366b319ba78af8c3911a86d",
            "27011ca9f5f88ba09dfb3d1d83b877d61cabb9069d796136d69d83fe1018e6a4",
            "3ad3f1660488390def834fab93a70d76a5bec6b10df75e92eee38426fef57e81",
            "3b3a63cecd239d72432cd44569d047de8f4d69e471cd5f60f7ac7fc8769be5ec",
            "3befb47dabd2843bb606a50abd6f14b1eb1324eb235d5e5f3b01dd8b8034af1f",
            "4c89b8c192864582e04eb4b43574648f185bfd00fc754c3f085fd04d0cd81bc2",
            "774d4c307317f7a0fefc33930820b7ac2a62be2c595e6a1e63e318555f7176b8",
            "965f2cad344510bfe2a024ba5c485528caafcc3cf11b218dfb988b0f0e34057d",
            "c3717717c0c703bc7f4a35aa126737fe0dff00c49dc7a648690cf8cdcb2b667a",
            "d5004c1d38da77970d4534e2e20e34ade9c4fb167bfc685a9843d2863a58122a",
        ],
    },
];

// ---------------------------------------------------------------------------------------------
// configuration and the injected parts
// ---------------------------------------------------------------------------------------------

/// Where everything is. The `Option` strings are the values the user gave on the command line.
#[derive(Clone, Debug)]
pub struct Config {
    pub root: PathBuf,
    pub config_dir: PathBuf,
    pub repo: PathBuf,
    /// `--worker-exe`: this worker must exist and be a CUDA build (a CPU-only one FAILs).
    pub worker_exe: Option<PathBuf>,
    /// `EFFECTCRAFT_ML_WORKER`.
    pub worker_env: Option<PathBuf>,
    pub models_dir: Option<String>,
    pub frame_weights_dir: Option<String>,
    pub weights_mirror: Option<String>,
    pub system_root: PathBuf,
    /// `%APPDATA%` (where an existing frame engine install is looked for).
    pub appdata: Option<PathBuf>,
    pub pins: Vec<Pin>,
}

impl Config {
    /// `root`, `config_dir` and `repo` as given; the worker from `EFFECTCRAFT_ML_WORKER`, the
    /// Windows folder from `SystemRoot`, `%APPDATA%`, and the pins above.
    pub fn with_env(root: PathBuf, config_dir: PathBuf, repo: PathBuf) -> Config {
        Config {
            root,
            config_dir,
            repo,
            worker_exe: None,
            worker_env: std::env::var_os("EFFECTCRAFT_ML_WORKER").filter(|v| !v.is_empty()).map(PathBuf::from),
            models_dir: None,
            frame_weights_dir: None,
            weights_mirror: None,
            system_root: PathBuf::from(std::env::var_os("SystemRoot").unwrap_or_else(|| "C:\\Windows".into())),
            appdata: std::env::var_os("APPDATA").map(PathBuf::from),
            pins: PINS.to_vec(),
        }
    }
    pub fn ort(&self) -> PathBuf {
        self.root.join("ort")
    }
    pub fn cuda_bin(&self) -> PathBuf {
        self.root.join("cuda").join("bin")
    }
    pub fn logs(&self) -> PathBuf {
        self.root.join("logs")
    }
    pub fn runtime_json(&self) -> PathBuf {
        self.config_dir.join("runtime.json")
    }
    pub fn marker(&self) -> PathBuf {
        self.root.join("dlls.json")
    }
    pub fn system_dirs(&self) -> Vec<PathBuf> {
        vec![self.system_root.join("System32"), self.system_root.clone()]
    }
}

/// What the ML worker said to `hello` (the fields the check reads).
#[derive(Clone, Debug, Default)]
pub struct Hello {
    pub cuda_build: bool,
    pub device: String,
    pub device_error: String,
    pub ort_available: bool,
    pub ort_cuda: bool,
    pub ort_version: String,
    pub ort_error: String,
}

/// What [`check`] starts outside this process: the LoadLibrary probe (every DLL
/// with only the given PATH folders: (file name, error) of those that fail) and the worker's
/// `hello` (exe, PATH folders). [`Probes::REAL`] are the real ones.
pub struct Probes<'a> {
    pub probe: &'a dyn Fn(&Config, &[PathBuf], &[PathBuf]) -> Result<Vec<(String, String)>, String>,
    pub hello: &'a dyn Fn(&Config, &Path, &[PathBuf]) -> Option<(Option<Hello>, i32, String)>,
}

impl Probes<'static> {
    pub const REAL: Probes<'static> = Probes { probe: &probe_loads, hello: &ask_worker };
}

// ---------------------------------------------------------------------------------------------
// small helpers
// ---------------------------------------------------------------------------------------------

/// A path as text for comparing: backslashes, no trailing one, `.` / `..` folded, lower case.
fn norm(p: &str) -> String {
    let s = p.replace('/', "\\");
    let mut parts: Vec<&str> = Vec::new();
    for seg in s.split('\\') {
        match seg {
            "." => {}
            ".." => {
                if parts.len() > 1 {
                    parts.pop();
                }
            }
            _ => parts.push(seg),
        }
    }
    parts.join("\\").trim_end_matches('\\').to_lowercase()
}

pub fn same_path(a: &str, b: &str) -> bool {
    !a.is_empty() && !b.is_empty() && norm(a) == norm(b)
}

pub fn format_size(b: u64) -> String {
    const MB: u64 = 1 << 20;
    const GB: u64 = 1 << 30;
    if b >= GB {
        format!("{:.2} GB", b as f64 / GB as f64)
    } else if b >= MB {
        format!("{:.0} MB", b as f64 / MB as f64)
    } else {
        format!("{:.0} KB", b as f64 / 1024.0)
    }
}

pub fn dir_size(dir: &Path) -> u64 {
    let Ok(rd) = std::fs::read_dir(dir) else { return 0 };
    rd.flatten()
        .map(|e| match e.file_type() {
            Ok(t) if t.is_dir() => dir_size(&e.path()),
            Ok(t) if t.is_file() => e.metadata().map_or(0, |m| m.len()),
            _ => 0,
        })
        .sum()
}

/// The `.dll` files directly in `dir`, by name.
pub fn dlls_in(dir: &Path) -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir)
        .map(|rd| rd.flatten().map(|e| e.path()).filter(|p| p.is_file() && p.extension().is_some_and(|x| x.eq_ignore_ascii_case("dll"))).collect())
        .unwrap_or_default();
    v.sort_by_key(|p| p.file_name().map(|n| n.to_string_lossy().to_lowercase()));
    v
}

pub fn file_sha256(p: &Path) -> Result<String, String> {
    let mut f = std::fs::File::open(p).map_err(|e| format!("{}: {e}", p.display()))?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf).map_err(|e| format!("{}: {e}", p.display()))?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(h.finalize().iter().fold(String::new(), |mut s, b| {
        s.push_str(&format!("{b:02x}"));
        s
    }))
}

pub fn pin_text(pins: &[Pin]) -> String {
    pins.iter().map(|p| format!("{}=={}", p.name, p.version)).collect::<Vec<_>>().join(",")
}

/// `runtime.json`'s keys (none when there is no file). A file that can't be read
/// or isn't a JSON object is an error: it may hold the user's folders, so nothing overwrites it
/// (the old script rewrote it and lost them).
pub fn read_runtime_json(cfg: &Config) -> Result<Map<String, Value>, String> {
    let p = cfg.runtime_json();
    let bytes = match std::fs::read(&p) {
        Ok(b) => b,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Map::new()),
        Err(e) => return Err(format!("cannot read {}: {e}", p.display())),
    };
    let text = String::from_utf8(bytes).map_err(|_| format!("cannot read {}: not UTF-8; fix it or delete it", p.display()))?;
    match serde_json::from_str::<Value>(text.trim_start_matches('\u{feff}')) {
        Ok(Value::Object(m)) => Ok(m),
        Ok(_) => Err(format!("cannot read {}: not a JSON object; fix it or delete it", p.display())),
        Err(e) => Err(format!("cannot read {}: {e}; fix it or delete it", p.display())),
    }
}

pub fn json_str(m: &Map<String, Value>, k: &str) -> String {
    m.get(k).and_then(Value::as_str).unwrap_or("").to_string()
}

pub fn read_marker(cfg: &Config) -> Option<Value> {
    serde_json::from_str::<Value>(std::fs::read_to_string(cfg.marker()).ok()?.trim_start_matches('\u{feff}')).ok().filter(Value::is_object)
}

// ---------------------------------------------------------------------------------------------
// --check
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Row {
    pub check: String,
    pub status: String,
    pub detail: String,
}

/// One DLL the ORT CUDA provider needs, and where it is found.
#[derive(Clone, Debug)]
pub struct ImportRow {
    pub dll: String,
    pub imported_by: String,
    pub place: String,
    pub path: String,
}

pub struct Report {
    pub rows: Vec<Row>,
    pub provider_imports: Option<Vec<ImportRow>>,
}

impl Report {
    pub fn fails(&self) -> usize {
        self.rows.iter().filter(|r| r.status == "FAIL").count()
    }
    pub fn row(&self, check: &str) -> Option<&Row> {
        self.rows.iter().find(|r| r.check == check)
    }
}

fn find_dll(name: &str, dirs: &[PathBuf]) -> Option<PathBuf> {
    dirs.iter().map(|d| d.join(name)).find(|p| p.exists())
}

/// Every DLL `start` needs, followed through the DLLs found in the runtime folders.
fn resolve_imports(cfg: &Config, start: &Path, runtime_dirs: &[PathBuf]) -> Vec<ImportRow> {
    let mut rows = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    let mut queue: VecDeque<PathBuf> = VecDeque::new();
    queue.push_back(start.to_path_buf());
    seen.insert(start.file_name().map(|n| n.to_string_lossy().to_lowercase()).unwrap_or_default());
    let system = cfg.system_dirs();
    let cuda = cfg.cuda_bin().to_string_lossy().into_owned();
    while let Some(cur) = queue.pop_front() {
        let cur_name = cur.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        let imports = match pe::all_imports(&cur) {
            Ok(i) => i,
            Err(e) => {
                rows.push(ImportRow { dll: cur_name, imported_by: String::new(), place: "UNREADABLE".into(), path: e });
                continue;
            }
        };
        for imp in imports {
            let key = imp.name.to_lowercase();
            if !seen.insert(key.clone()) {
                continue;
            }
            let row = |place: &str, path: String| ImportRow { dll: imp.name.clone(), imported_by: cur_name.clone(), place: place.into(), path };
            if key.starts_with("api-ms-win-") || key.starts_with("ext-ms-win-") {
                rows.push(row("api-set", String::new()));
            } else if let Some(p) = find_dll(&imp.name, runtime_dirs) {
                let in_cuda = p.parent().is_some_and(|d| same_path(&d.to_string_lossy(), &cuda));
                rows.push(row(if in_cuda { "cuda\\bin" } else { "ort" }, p.to_string_lossy().into_owned()));
                queue.push_back(p);
            } else if let Some(p) = find_dll(&imp.name, &system) {
                rows.push(row("system", p.to_string_lossy().into_owned()));
            } else {
                rows.push(row("MISSING", String::new()));
            }
        }
    }
    rows
}

fn find_worker(cfg: &Config) -> Option<PathBuf> {
    if let Some(w) = cfg.worker_exe.as_ref().or(cfg.worker_env.as_ref()) {
        return Some(w.clone());
    }
    let name = "effectcraft-ml-worker.exe";
    let mut cands: Vec<(std::time::SystemTime, PathBuf)> =
        [cfg.repo.join("target").join("x86_64-pc-windows-msvc").join("release").join(name), cfg.repo.join("target").join("release").join(name)]
            .into_iter()
            .filter_map(|p| Some((p.metadata().ok()?.modified().ok()?, p)))
            .collect();
    cands.sort_by_key(|a| std::cmp::Reverse(a.0));
    cands.into_iter().next().map(|c| c.1)
}

/// Resolve a runtime.json folder value the way the app does: against the root; an absolute value stands alone.
fn resolve_against(base: &Path, value: &str) -> PathBuf {
    PathBuf::from(norm_keep_case(&base.join(value).to_string_lossy()))
}

fn norm_keep_case(p: &str) -> String {
    let s = p.replace('/', "\\");
    let mut parts: Vec<&str> = Vec::new();
    for seg in s.split('\\') {
        match seg {
            "." => {}
            ".." => {
                if parts.len() > 1 {
                    parts.pop();
                }
            }
            _ => parts.push(seg),
        }
    }
    parts.join("\\")
}

/// Run every check; prints nothing.
pub fn check(cfg: &Config, probes: &Probes) -> Report {
    let mut rows: Vec<Row> = Vec::new();
    let mut add = |check: &str, status: &str, detail: String| rows.push(Row { check: check.into(), status: status.into(), detail });
    let (root, ort, cuda) = (&cfg.root, cfg.ort(), cfg.cuda_bin());
    let (json, json_error) = match read_runtime_json(cfg) {
        Ok(m) => (m, None),
        Err(e) => (Map::new(), Some(e)),
    };
    let rj = cfg.runtime_json();
    if !rj.exists() {
        add("runtime.json", "FAIL", format!("missing: {} (run --sync)", rj.display()));
    } else if let Some(e) = json_error {
        add("runtime.json", "FAIL", e);
    } else if !same_path(&json_str(&json, "root"), &root.to_string_lossy()) {
        add("runtime.json", "FAIL", format!("root is '{}', expected {}", json_str(&json, "root"), root.display()));
    } else {
        add("runtime.json", "PASS", rj.display().to_string());
    }

    match read_marker(cfg) {
        None => add("DLL wheels", "INFO", "no dlls.json: --sync records where the DLLs came from".into()),
        Some(m) if m.get("pins").and_then(Value::as_str) == Some(pin_text(&cfg.pins).as_str()) => {
            let adopted = if m.get("adopted").and_then(Value::as_bool) == Some(true) { " (adopted from the earlier script)" } else { "" };
            add("DLL wheels", "PASS", format!("{} wheels match the pins{adopted}", cfg.pins.len()));
        }
        Some(_) => add("DLL wheels", "FAIL", "the DLLs were made from other pins than this tool has: run --sync".into()),
    }

    let old: Vec<PathBuf> = ["python", "env", "tools"].iter().map(|n| root.join(n)).filter(|p| p.exists()).collect();
    if !old.is_empty() {
        let names: Vec<String> = old.iter().filter_map(|p| p.file_name().map(|n| n.to_string_lossy().into_owned())).collect();
        let size: u64 = old.iter().map(|p| dir_size(p)).sum();
        add("Old Python folders", "INFO", format!("no longer used (nothing reads them): {} ({})", names.join(", "), format_size(size)));
    }

    let ort_missing: Vec<&str> = ORT_DLLS.iter().copied().filter(|n| !ort.join(n).exists()).collect();
    if ort_missing.is_empty() {
        add("ONNX Runtime DLLs", "PASS", format!("{} files in {}", ORT_DLLS.len(), ort.display()));
    } else {
        add("ONNX Runtime DLLs", "FAIL", format!("missing in {}: {}", ort.display(), ort_missing.join(", ")));
    }
    let cuda_count = dlls_in(&cuda).len();

    let worker = find_worker(cfg);
    let mut imports: Vec<String> = DEFAULT_WORKER_IMPORTS.iter().map(|s| s.to_string()).collect();
    let mut source = "the list this tool knows".to_string();
    if let Some(w) = worker.as_ref().filter(|w| w.exists())
        && let Ok(found) = pe::all_imports(w)
    {
        let found: Vec<String> = found
            .into_iter()
            .map(|i| i.name)
            .filter(|n| {
                let l = n.to_lowercase();
                (l.starts_with("cu") || l.starts_with("nv")) && l != "nvcuda.dll"
            })
            .collect();
        if !found.is_empty() {
            imports = found;
            source = format!("the import table of {}", w.display());
        }
    }
    let dirs = vec![cuda.clone(), ort.clone()];
    let missing: Vec<&String> = imports.iter().filter(|n| !cuda.join(n).exists()).collect();
    if missing.is_empty() {
        add("CUDA DLLs for the worker", "PASS", format!("{} in cuda\\bin ({cuda_count} DLLs there; from {source})", imports.join(", ")));
    } else {
        add("CUDA DLLs for the worker", "FAIL", format!("missing in cuda\\bin: {}", missing.iter().map(|s| s.as_str()).collect::<Vec<_>>().join(", ")));
    }
    let missing_rt: Vec<&str> = ORT_CUDA_RUNTIME.iter().copied().filter(|n| !cuda.join(n).exists()).collect();
    if missing_rt.is_empty() {
        add("CUDA DLLs for ONNX Runtime", "PASS", format!("{} in cuda\\bin (loaded at run time)", ORT_CUDA_RUNTIME.join(", ")));
    } else {
        add("CUDA DLLs for ONNX Runtime", "FAIL", format!("missing in cuda\\bin: {}", missing_rt.join(", ")));
    }
    if cfg.system_root.join("System32").join("nvcuda.dll").exists() {
        add("NVIDIA driver (nvcuda.dll)", "PASS", "System32\\nvcuda.dll".into());
    } else {
        add("NVIDIA driver (nvcuda.dll)", "FAIL", "no NVIDIA driver installed".into());
    }

    // The ortDir / cudaBin values of runtime.json as the app resolves them: a hand-edited value that
    // points elsewhere would pass the checks above and still break the app.
    if rj.exists() {
        let mut json_root = root.clone();
        let r = json_str(&json, "root");
        if !r.trim().is_empty() {
            json_root = resolve_against(&cfg.config_dir, r.trim());
        }
        let ort_names: Vec<String> = ORT_DLLS.iter().map(|s| s.to_string()).collect();
        for (key, default, need) in [("ortDir", "ort", &ort_names), ("cudaBin", "cuda/bin", &imports)] {
            let mut value = json_str(&json, key).trim().to_string();
            if value.is_empty() {
                value = default.into();
            }
            let resolved = resolve_against(&json_root, &value);
            let name = format!("runtime.json {key}");
            if !resolved.is_dir() {
                add(&name, "FAIL", format!("'{value}' resolves to {}, which is not a folder", resolved.display()));
                continue;
            }
            let lacking: Vec<&String> = need.iter().filter(|n| !resolved.join(n).is_file()).collect();
            if lacking.is_empty() {
                add(&name, "PASS", format!("{} has {} of the DLLs the worker needs", resolved.display(), need.len()));
            } else {
                add(
                    &name,
                    "FAIL",
                    format!("'{value}' resolves to {}, which lacks: {}", resolved.display(), lacking.iter().map(|s| s.as_str()).collect::<Vec<_>>().join(", ")),
                );
            }
        }
    }

    // Every import of the ORT CUDA provider resolves from cuda\bin / ort / the system.
    let prov = ort.join("onnxruntime_providers_cuda.dll");
    let mut provider_imports = None;
    if prov.exists() {
        let tree = resolve_imports(cfg, &prov, &dirs);
        let miss: Vec<String> =
            tree.iter().filter(|r| r.place == "MISSING" || r.place == "UNREADABLE").map(|r| format!("{} (needed by {})", r.dll, r.imported_by)).collect();
        if miss.is_empty() {
            add("ORT CUDA provider imports", "PASS", format!("{} DLLs, all found in cuda\\bin, ort or the system", tree.len()));
        } else {
            add("ORT CUDA provider imports", "FAIL", format!("unresolved: {}", miss.join(", ")));
        }
        provider_imports = Some(tree);
    } else {
        add("ORT CUDA provider imports", "FAIL", "onnxruntime_providers_cuda.dll is missing".into());
    }

    // LoadLibrary every DLL with only the runtime folders and the system on PATH. The ONNX Runtime
    // execution-provider DLLs refuse to initialise outside ONNX Runtime (error 1114): the import check
    // above and the worker below cover them.
    let mut to_load: Vec<PathBuf> = Vec::new();
    for d in &dirs {
        to_load.extend(dlls_in(d).into_iter().filter(|p| {
            let n = p.file_name().map(|n| n.to_string_lossy().to_lowercase()).unwrap_or_default();
            !(n.starts_with("onnxruntime_providers_cuda") || n.starts_with("onnxruntime_providers_tensorrt"))
        }));
    }
    if to_load.is_empty() {
        add("LoadLibrary probe", "FAIL", "no DLLs to probe".into());
    } else {
        match (probes.probe)(cfg, &to_load, &dirs) {
            Ok(f) if f.is_empty() => add("LoadLibrary probe", "PASS", format!("{} DLLs load with only cuda\\bin, ort and the system on PATH", to_load.len())),
            Ok(f) => add("LoadLibrary probe", "FAIL", f.iter().map(|(d, e)| format!("{d}: {e}")).collect::<Vec<_>>().join("; ")),
            Err(e) => add("LoadLibrary probe", "FAIL", format!("the probe could not run: {e}")),
        }
    }

    // The real thing: start the worker with only cuda\bin, ort and the system on PATH and ask it who it is.
    match worker.as_ref().filter(|w| w.exists()) {
        Some(w) => {
            let mut path_dirs = dirs.clone();
            path_dirs.extend(cfg.system_dirs());
            match (probes.hello)(cfg, w, &path_dirs) {
                None => add("ML worker hello", "FAIL", format!("{} did not start", w.display())),
                Some((None, code, out)) => {
                    add("ML worker hello", "FAIL", format!("{} gave no hello (exit code {code}); stdout: {}", w.display(), out.trim()));
                }
                Some((Some(h), _, _)) if !h.cuda_build => {
                    let st = if cfg.worker_exe.is_some() { "FAIL" } else { "INFO" };
                    add(
                        "ML worker hello",
                        st,
                        format!("a CPU-only build ({}); ONNX Runtime available: {}", h.device, if h.ort_available { "True" } else { "False" }),
                    );
                }
                Some((Some(h), _, _)) if h.device.starts_with("cuda:") && h.ort_available && h.ort_cuda => {
                    add("ML worker hello", "PASS", format!("{}; ONNX Runtime {} with CUDA", h.device, h.ort_version));
                }
                Some((Some(h), _, _)) => add(
                    "ML worker hello",
                    "FAIL",
                    format!("device {} {}; ort available={} cuda={} {}", h.device, h.device_error, h.ort_available, h.ort_cuda, h.ort_error),
                ),
            }
        }
        None if cfg.worker_exe.is_some() => add(
            "ML worker hello",
            "FAIL",
            format!("the ML worker given with --worker-exe does not exist: {}", cfg.worker_exe.as_ref().map_or(String::new(), |w| w.display().to_string())),
        ),
        None => add("ML worker hello", "INFO", "no worker build found to ask (--worker-exe)".into()),
    }

    for (label, key, hint) in [
        ("Models folder", "modelsDir", "runtime.json modelsDir / AI_MODELS_DIR (not in a portable copy)"),
        ("Frame weights folder", "frameWeightsDir", "runtime.json frameWeightsDir"),
    ] {
        let d = json_str(&json, key);
        if !d.is_empty() && Path::new(&d).exists() {
            add(label, "PASS", d);
        } else if !d.is_empty() {
            add(label, "WARN", format!("{d} does not exist yet"));
        } else {
            add(label, "WARN", format!("not set ({hint})"));
        }
    }
    let mirror = json_str(&json, "weightsMirror");
    if mirror.is_empty() {
        add("Weights mirror", "INFO", "not set (ONNX models with relative sources cannot download)".into());
    } else {
        add("Weights mirror", "INFO", mirror);
    }
    if root.exists() {
        add("Runtime folder", "INFO", format!("{} ({}, apparent size)", root.display(), format_size(dir_size(root))));
    }
    Report { rows, provider_imports }
}

/// The rows as an aligned table (header, rule, one line per row).
pub fn table(rows: &[Row]) -> String {
    let w0 = rows.iter().map(|r| r.check.chars().count()).chain([5]).max().unwrap_or(5);
    let w1 = rows.iter().map(|r| r.status.chars().count()).chain([6]).max().unwrap_or(6);
    let mut s = format!("{:<w0$} {:<w1$} Detail\n{:<w0$} {:<w1$} ------\n", "Check", "Status", "-----", "------");
    for r in rows {
        s.push_str(&format!("{:<w0$} {:<w1$} {}\n", r.check, r.status, r.detail));
    }
    s.trim_end().to_string()
}

pub fn imports_table(rows: &[ImportRow]) -> String {
    let w0 = rows.iter().map(|r| r.dll.len()).chain([3]).max().unwrap_or(3);
    let w1 = rows.iter().map(|r| r.imported_by.len()).chain([10]).max().unwrap_or(10);
    let mut s = format!("{:<w0$} {:<w1$} Where\n{:<w0$} {:<w1$} -----\n", "Dll", "ImportedBy", "---", "----------");
    for r in rows {
        s.push_str(&format!("{:<w0$} {:<w1$} {}\n", r.dll, r.imported_by, r.place));
    }
    s.trim_end().to_string()
}

// ---------------------------------------------------------------------------------------------
// the real probes: the LoadLibrary child and the worker
// ---------------------------------------------------------------------------------------------

pub fn hidden(mut c: Command) -> Command {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        c.creation_flags(0x0800_0000);
    }
    c.stdin(Stdio::null());
    c
}

const PROBE_SCRIPT: &str = r#"$ErrorActionPreference = 'Stop'
Add-Type -TypeDefinition @'
using System; using System.ComponentModel; using System.Runtime.InteropServices;
public static class EcProbe {
  [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)] static extern IntPtr LoadLibraryExW(string p, IntPtr f, uint fl);
  [DllImport("kernel32.dll")] static extern uint SetErrorMode(uint m);
  public static string TryLoad(string p) {
    SetErrorMode(1);
    IntPtr h = LoadLibraryExW(p, IntPtr.Zero, 0x8);
    if (h == IntPtr.Zero) { int e = Marshal.GetLastWin32Error(); return "error " + e + ": " + new Win32Exception(e).Message; }
    return null;
  }
}
'@
foreach ($p in ($env:EC_PROBE_PATHS -split '\|')) { if ($p) { $e = [EcProbe]::TryLoad($p); if ($e) { Write-Output ("{0}`t{1}" -f [IO.Path]::GetFileName($p), $e) } } }
"#;

/// LoadLibrary needs `unsafe`, which this project's code never has: a child PowerShell does the
/// calls (with only `path_dirs` and the system on its PATH, so a CUDA toolkit elsewhere on this
/// machine can't satisfy an import). Returns (file name, error) of every DLL that fails.
pub fn probe_loads(cfg: &Config, paths: &[PathBuf], runtime_dirs: &[PathBuf]) -> Result<Vec<(String, String)>, String> {
    let script = std::env::temp_dir().join(format!("ec-probe-{}.ps1", std::process::id()));
    std::fs::write(&script, PROBE_SCRIPT).map_err(|e| e.to_string())?;
    let mut path_dirs: Vec<PathBuf> = runtime_dirs.to_vec();
    path_dirs.extend(cfg.system_dirs());
    path_dirs.push(cfg.system_root.join("System32").join("Wbem"));
    let join = |v: &[PathBuf], sep: &str| v.iter().map(|p| p.to_string_lossy().into_owned()).collect::<Vec<_>>().join(sep);
    let exe = cfg.system_root.join("System32").join("WindowsPowerShell").join("v1.0").join("powershell.exe");
    let mut c = hidden(Command::new(exe));
    c.args(["-NoProfile", "-ExecutionPolicy", "Bypass", "-File"]).arg(&script).env("PATH", join(&path_dirs, ";")).env("EC_PROBE_PATHS", join(paths, "|"));
    let out = c.output();
    let _ = std::fs::remove_file(&script);
    let out = out.map_err(|e| e.to_string())?;
    if !out.status.success() {
        return Err(format!("powershell exited with {:?}: {}", out.status.code(), String::from_utf8_lossy(&out.stderr).trim()));
    }
    Ok(String::from_utf8_lossy(&out.stdout).lines().filter_map(|l| l.split_once('\t').map(|(a, b)| (a.trim().to_string(), b.trim().to_string()))).collect())
}

/// Parse the worker's output lines for the `done` event of the hello request.
pub fn parse_hello(stdout: &str) -> Option<Hello> {
    let mut hello = None;
    for l in stdout.lines() {
        let Ok(v) = serde_json::from_str::<Value>(l) else { continue };
        if v.get("event").and_then(Value::as_str) != Some("done") {
            continue;
        }
        let Some(r) = v.get("result") else { continue };
        let s = |p: &str| r.pointer(p).and_then(Value::as_str).unwrap_or("").to_string();
        let b = |p: &str| r.pointer(p).and_then(Value::as_bool).unwrap_or(false);
        hello = Some(Hello {
            cuda_build: b("/cudaBuild"),
            device: s("/device"),
            device_error: s("/deviceError"),
            ort_available: b("/ort/available"),
            ort_cuda: b("/ort/cuda"),
            ort_version: s("/ort/version"),
            ort_error: s("/ort/error"),
        });
    }
    hello
}

/// Start the worker, send `hello`, wait up to 60 seconds. (hello, exit code, stdout).
pub fn ask_worker(cfg: &Config, worker: &Path, path_dirs: &[PathBuf]) -> Option<(Option<Hello>, i32, String)> {
    let path = path_dirs.iter().map(|p| p.to_string_lossy().into_owned()).collect::<Vec<_>>().join(";");
    let mut c = hidden(Command::new(worker));
    c.args(["--log", "-", "--ort-dir"]).arg(cfg.ort()).env("PATH", path).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::null());
    let mut child = c.spawn().ok()?;
    if let Some(mut si) = child.stdin.take() {
        let _ = si.write_all(b"{\"id\":1,\"cmd\":\"hello\"}\n");
    }
    let mut so = child.stdout.take()?;
    let reader = std::thread::spawn(move || {
        // lossy: one non-UTF-8 byte must not throw the hello away.
        let mut s = Vec::new();
        let _ = so.read_to_end(&mut s);
        String::from_utf8_lossy(&s).into_owned()
    });
    let deadline = Instant::now() + Duration::from_secs(60);
    let code = loop {
        match child.try_wait() {
            Ok(Some(st)) => break st.code().unwrap_or(-1),
            Ok(None) if Instant::now() < deadline => std::thread::sleep(Duration::from_millis(50)),
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                break -1;
            }
        }
    };
    let out = reader.join().unwrap_or_default();
    Some((parse_hello(&out), code, out))
}
