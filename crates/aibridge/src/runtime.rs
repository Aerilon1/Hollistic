//! The AI runtime: where the ML worker's DLLs and the model weights live. One
//! `runtime.json` is the single source of these paths:
//!
//! ```json
//! {"root": "C:/…/runtime", "modelsDir": "…", "frameWeightsDir": "…", "weightsMirror": "https://…/",
//!  "ortDir": "ort", "cudaBin": "cuda/bin", "idleSecs": 300, "registry": "models.json"}
//! ```
//!
//! `registry`: extra model entries for the ML worker (its `--registry`, a
//! JSON array of registry entries): locally exported restoration or upscaling ONNX files.
//!
//! `vramBudget`: the video memory the worker keeps use under (every program on
//! the GPU) by unloading idle models: a fraction of the total (`0.85`, the default) or gigabytes
//! (`12`); the worker's `--vram-budget`.
//!
//! Every field is optional; relative paths are relative to `root`, and `root` itself (when
//! relative or absent) to the folder holding the file. Lookup, first hit wins:
//! `<config>/runtime.json` → `EFFECTCRAFT_RUNTIME` (a runtime folder or a `runtime.json`) →
//! `<exe dir>\runtime` → `%LOCALAPPDATA%\Hollistic\runtime`. A runtime folder without a
//! `runtime.json` uses the defaults (`ort`, `cuda\bin`). Without any runtime
//! everything still works that doesn't need it: the models folder falls back to `AI_MODELS_DIR`.

use std::ffi::OsString;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

/// The file name, in every location.
pub const FILE: &str = "runtime.json";
/// Unload / stop after this many idle seconds unless `idleSecs` says otherwise.
pub const DEFAULT_IDLE_SECS: u64 = 300;

/// `runtime.json` as written.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct RuntimeFile {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub root: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub models_dir: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub frame_weights_dir: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub weights_mirror: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ort_dir: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cuda_bin: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub idle_secs: Option<u64>,
    /// Extra model registry entries for the ML worker (a JSON array, the
    /// worker's `--registry`): locally exported restoration / upscaling models.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub registry: Option<String>,
    /// The worker's video-memory budget: `0.85` (of the total) or `12` (GB); a
    /// number or a string.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vram_budget: Option<serde_json::Value>,
}

/// Names the CUDA devices the ML worker sees (its `CUDA_VISIBLE_DEVICES`, e.g. a
/// card's `GPU-…` UUID), without changing what the app itself sees.
pub const WORKER_DEVICES_VAR: &str = "EFFECTCRAFT_ML_CUDA_VISIBLE_DEVICES";

/// The worker's `CUDA_VISIBLE_DEVICES` from [`WORKER_DEVICES_VAR`] (unset or empty:
/// none, the worker sees what the app sees).
pub fn worker_visible_devices(var: Option<OsString>) -> Option<OsString> {
    var.filter(|v| !v.is_empty())
}

/// Where the runtime was found.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum Source {
    /// `<config>/runtime.json`.
    Config(PathBuf),
    /// `EFFECTCRAFT_RUNTIME`.
    Env(PathBuf),
    /// `<exe dir>\runtime`.
    ExeDir(PathBuf),
    /// `%LOCALAPPDATA%\Hollistic\runtime`.
    LocalAppData(PathBuf),
    /// Nowhere: the AI runtime isn't set up.
    #[default]
    None,
}

impl Source {
    pub fn describe(&self) -> String {
        match self {
            Source::Config(p) => format!("{} (configuration)", p.display()),
            Source::Env(p) => format!("{} (EFFECTCRAFT_RUNTIME)", p.display()),
            Source::ExeDir(p) => format!("{} (next to Hollistic)", p.display()),
            Source::LocalAppData(p) => format!("{} (local app data)", p.display()),
            Source::None => "not set up".into(),
        }
    }
}

/// The located runtime: every path the AI features need.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Runtime {
    pub source: Source,
    /// The runtime folder (`cuda`, `ort`, `logs`).
    pub root: Option<PathBuf>,
    pub models_dir: Option<PathBuf>,
    pub frame_weights_dir: Option<PathBuf>,
    pub weights_mirror: Option<String>,
    pub ort_dir: Option<PathBuf>,
    pub cuda_bin: Option<PathBuf>,
    pub idle_secs: u64,
    /// `runtime.json`'s `registry`: extra model entries for the worker.
    pub registry: Option<PathBuf>,
    /// `runtime.json`'s `vramBudget`, checked (a positive number), as text.
    pub vram_budget: Option<String>,
    /// Process logs (`%LOCALAPPDATA%\Hollistic\logs`; a portable copy: `HollisticData\Logs`).
    pub logs_dir: PathBuf,
    /// Hollistic: the worker's cost table (`EFFECTCRAFT_ML_COSTS`) in a portable copy,
    /// `HollisticData\ml-costs.json`; `None` keeps the worker's default (`%LOCALAPPDATA%`) or a
    /// set `EFFECTCRAFT_ML_COSTS`.
    pub costs_file: Option<PathBuf>,
    /// Hollistic: the worker's optimised ONNX copies (`EFFECTCRAFT_ONNX_CACHE`) in a portable
    /// copy, `HollisticData\ml-cache\onnx`; `None` keeps the worker's default (`%LOCALAPPDATA%`) or
    /// a set `EFFECTCRAFT_ONNX_CACHE`.
    pub onnx_cache_dir: Option<PathBuf>,
    /// Problems found while locating (an unreadable `runtime.json`, a variable pointing nowhere).
    pub problems: Vec<String>,
    /// `models_dir` is the default folder (nothing configured it): never written to a file.
    pub models_dir_is_default: bool,
    /// Hollistic: a portable copy (settings in `HollisticData` beside the exe). It keeps every AI
    /// file in its own folders: `AI_MODELS_DIR` and PyTorch's hub cache (the user's other tools'
    /// copies) don't count, and the worker gets a `TORCH_HOME` inside the models folder.
    pub portable: bool,
}

fn non_empty(v: Option<OsString>) -> Option<OsString> {
    v.filter(|v| !v.is_empty())
}

/// `%LOCALAPPDATA%\Hollistic` (the temp folder when there is none).
fn local_dir(var: &dyn Fn(&str) -> Option<OsString>) -> PathBuf {
    non_empty(var("LOCALAPPDATA")).map(|d| PathBuf::from(d).join("Hollistic")).unwrap_or_else(|| std::env::temp_dir().join("Hollistic"))
}

impl Runtime {
    /// Locate the runtime for this process (`config_dir`: the app's configuration folder).
    pub fn locate(config_dir: Option<&Path>) -> Runtime {
        let exe_dir = std::env::current_exe().ok().and_then(|e| e.parent().map(Path::to_path_buf));
        Runtime::locate_with(config_dir, &|k| std::env::var_os(k), exe_dir.as_deref())
    }

    /// [`Runtime::locate`] with the environment and the exe folder given (tests).
    pub fn locate_with(config_dir: Option<&Path>, var: &dyn Fn(&str) -> Option<OsString>, exe_dir: Option<&Path>) -> Runtime {
        let mut problems = vec![];
        let mut found: Option<(Source, PathBuf, RuntimeFile)> = None;
        let mut settings_only: Option<(Source, PathBuf, RuntimeFile)> = None;
        // A runtime folder (with or without its runtime.json) or a runtime.json file.
        let try_at = |path: &Path, source: fn(PathBuf) -> Source, problems: &mut Vec<String>| -> Option<(Source, PathBuf, RuntimeFile)> {
            let (file, dir) = if path.is_file() {
                (Some(path.to_path_buf()), path.parent().map(Path::to_path_buf).unwrap_or_default())
            } else if path.is_dir() {
                let f = path.join(FILE);
                (f.is_file().then_some(f), path.to_path_buf())
            } else {
                return None;
            };
            let parsed = match &file {
                Some(f) => {
                    match std::fs::read_to_string(f).map_err(|e| e.to_string()).and_then(|s| serde_json::from_str::<RuntimeFile>(&s).map_err(|e| e.to_string()))
                    {
                        Ok(r) => r,
                        Err(e) => {
                            problems.push(format!("{}: {e}", f.display()));
                            RuntimeFile::default()
                        }
                    }
                }
                None => RuntimeFile::default(),
            };
            Some((source(file.unwrap_or_else(|| path.to_path_buf())), dir, parsed))
        };
        if let Some(c) = config_dir {
            let f = c.join(FILE);
            if f.is_file() {
                found = try_at(&f, Source::Config, &mut problems);
                // A file with no `root`, `ortDir` or `cudaBin` (what Browse writes on
                // a PC without a runtime) only holds settings: keep looking for the runtime folder.
                if found.as_ref().is_some_and(|(_, _, r)| r.root.is_none() && r.ort_dir.is_none() && r.cuda_bin.is_none()) {
                    settings_only = found.take();
                }
            }
        }
        if found.is_none()
            && let Some(e) = non_empty(var("EFFECTCRAFT_RUNTIME"))
        {
            let p = PathBuf::from(e);
            found = try_at(&p, Source::Env, &mut problems);
            if found.is_none() {
                problems.push(format!("EFFECTCRAFT_RUNTIME points at {}, which doesn't exist", p.display()));
            }
        }
        if found.is_none()
            && let Some(d) = exe_dir
        {
            found = try_at(&d.join("runtime"), Source::ExeDir, &mut problems);
        }
        let local = local_dir(var);
        if found.is_none() {
            found = try_at(&local.join("runtime"), Source::LocalAppData, &mut problems);
        }
        // The settings-only file's settings go on top of the runtime folder found
        // (its paths made absolute against the configuration folder); nothing found: it stands alone.
        let mut settings_alone = false;
        match (found.as_mut(), settings_only) {
            (Some((_, _, file)), Some((_, cfg_dir, s))) => {
                let put = |dst: &mut Option<String>, src: &Option<String>| {
                    if let Some(v) = src.as_deref().map(str::trim).filter(|v| !v.is_empty()) {
                        *dst = Some(cfg_dir.join(v).to_string_lossy().into_owned());
                    }
                };
                put(&mut file.models_dir, &s.models_dir);
                put(&mut file.frame_weights_dir, &s.frame_weights_dir);
                put(&mut file.registry, &s.registry);
                if s.weights_mirror.is_some() {
                    file.weights_mirror = s.weights_mirror;
                }
                if s.idle_secs.is_some() {
                    file.idle_secs = s.idle_secs;
                }
                if s.vram_budget.is_some() {
                    file.vram_budget = s.vram_budget;
                }
            }
            (None, Some(only)) => {
                found = Some(only);
                settings_alone = true;
            }
            _ => {}
        }
        // Hollistic: a portable copy keeps its models in its own folder. `AI_MODELS_DIR` is a
        // machine-wide variable other AI tools set; it used to win over the package's `models`
        // folder, so a portable copy read and downloaded into that tool's folder and counted its
        // files as installed. A `runtime.json` `modelsDir` (AI Add-ons ▸ Change folder…) still wins.
        let portable = config_dir.is_some_and(|c| effectcraft_components::folders::portable_exe_dir(c, exe_dir).is_some());
        let env_models = if portable { None } else { non_empty(var("AI_MODELS_DIR")).map(PathBuf::from) };
        // Hollistic: a portable copy keeps the worker's logs in its own Logs folder (beside the
        // app's), not in the user's profile.
        let portable_logs = config_dir.filter(|c| effectcraft_components::folders::portable_exe_dir(c, exe_dir).is_some()).map(|c| c.join("Logs"));
        let logs_dir = portable_logs.unwrap_or_else(|| local.join("logs"));
        // Hollistic: and its cost table there too, unless EFFECTCRAFT_ML_COSTS says otherwise.
        let emulated = !effectcraft_ml_protocol::emulate::Emulation::active().is_off();
        let costs_file = config_dir
            .filter(|_| non_empty(var("EFFECTCRAFT_ML_COSTS")).is_none())
            .and_then(|c| effectcraft_components::folders::portable_costs_file(c, exe_dir, emulated));
        // Hollistic: and its ONNX copies, unless EFFECTCRAFT_ONNX_CACHE says otherwise.
        let onnx_cache_dir = config_dir
            .filter(|_| non_empty(var("EFFECTCRAFT_ONNX_CACHE")).is_none())
            .and_then(|c| effectcraft_components::folders::portable_onnx_cache_dir(c, exe_dir));
        let mut rt = Runtime { idle_secs: DEFAULT_IDLE_SECS, logs_dir, costs_file, onnx_cache_dir, problems, portable, ..Runtime::default() };
        // No models folder configured: the default one (the package's own in portable mode).
        let default_models =
            config_dir.map(|c| effectcraft_components::folders::default_models_dir(c, effectcraft_components::folders::portable_exe_dir(c, exe_dir)));
        let Some((source, dir, file)) = found else {
            rt.models_dir = env_models;
            return with_default_models(rt, default_models);
        };
        let root = match file.root.as_deref().map(str::trim).filter(|r| !r.is_empty()) {
            Some(r) => dir.join(r),
            None => dir,
        };
        let at = |v: &Option<String>, default: Option<&str>| -> Option<PathBuf> {
            match v.as_deref().map(str::trim).filter(|v| !v.is_empty()) {
                Some(v) => Some(root.join(v)),
                None => default.map(|d| root.join(d)),
            }
        };
        rt.source = source;
        rt.models_dir = at(&file.models_dir, None).or_else(|| env_models.map(|m| if m.is_absolute() { m } else { root.join(m) }));
        rt.frame_weights_dir = at(&file.frame_weights_dir, None);
        rt.weights_mirror = file.weights_mirror.filter(|m| !m.trim().is_empty());
        rt.ort_dir = at(&file.ort_dir, Some("ort"));
        rt.cuda_bin = at(&file.cuda_bin, Some("cuda/bin"));
        rt.idle_secs = file.idle_secs.unwrap_or(DEFAULT_IDLE_SECS);
        rt.registry = at(&file.registry, None);
        // P8b
        rt.vram_budget = match &file.vram_budget {
            None => None,
            Some(v) => {
                let text = v.as_str().map_or_else(|| v.to_string(), |s| s.trim().to_string());
                match text.parse::<f64>() {
                    Ok(x) if x.is_finite() && x > 0.0 => Some(text),
                    _ => {
                        rt.problems.push(format!(
                            "runtime.json \"vramBudget\" {v}: use a fraction of the GPU's memory (0.85) or gigabytes (12); the default 0.85 applies"
                        ));
                        None
                    }
                }
            }
        };
        rt.root = Some(root);
        // A settings-only runtime.json with no runtime folder anywhere holds settings, not
        // a runtime: no root and no DLL folders (it used to make the settings folder the runtime
        // root, which a check then took for an installed runtime).
        if settings_alone {
            rt.root = None;
            rt.ort_dir = None;
            rt.cuda_bin = None;
        }
        with_default_models(rt, default_models)
    }

    pub fn cuda_bin(&self) -> Option<&Path> {
        self.cuda_bin.as_deref()
    }

    pub fn ort_dir(&self) -> Option<&Path> {
        self.ort_dir.as_deref()
    }

    pub fn models_dir(&self) -> Option<&Path> {
        self.models_dir.as_deref()
    }

    /// How to start the ML worker `exe`: `PATH` gets `cudaBin;ortDir` in front, the folders and
    /// settings go in the worker's variables, and its stderr goes next to its own log.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn worker_command(&self, exe: &Path) -> crate::proc::Spec {
        let mut dirs: Vec<&Path> = vec![];
        dirs.extend(self.cuda_bin());
        // No NVIDIA driver: ONNX Runtime without its CUDA part (see `processor_ort`).
        let ort = self.ort_dir.as_ref().filter(|d| d.is_dir()).map(|d| if nvidia_driver() { d.clone() } else { self.processor_ort(d) });
        dirs.extend(ort.as_deref().or(self.ort_dir()));
        let mut spec = crate::proc::Spec::new("the ML worker", exe, self.logs_dir.join("ml-worker.stderr.log"))
            .rotate(crate::proc::ROTATE_BYTES)
            .protocol(effectcraft_ml_protocol::PROTOCOL)
            .prepend_path(&dirs)
            .env("EFFECTCRAFT_ML_LOG", self.logs_dir.join("ml-worker.log"))
            .env("EFFECTCRAFT_ML_IDLE_SECS", self.idle_secs.to_string());
        if let Some(f) = &self.costs_file {
            spec = spec.env("EFFECTCRAFT_ML_COSTS", f);
        }
        if let Some(d) = &self.onnx_cache_dir {
            spec = spec.env("EFFECTCRAFT_ONNX_CACHE", d);
        }
        if let Some(d) = &self.models_dir {
            spec = spec.env("EFFECTCRAFT_MODELS_DIR", d);
            // Hollistic: a portable copy's worker doesn't fall back on the user's PyTorch hub cache.
            if self.portable {
                spec = spec.env("TORCH_HOME", d.join("torch"));
            }
        }
        if let Some(d) = &self.frame_weights_dir {
            spec = spec.env("EFFECTCRAFT_FRAME_WEIGHTS_DIR", d);
        }
        if let Some(d) = &ort {
            spec = spec.env("EFFECTCRAFT_ORT_DIR", d);
        }
        if let Some(m) = &self.weights_mirror {
            spec = spec.env("EFFECTCRAFT_WEIGHTS_MIRROR", m);
        }
        if let Some(r) = &self.registry {
            spec = spec.env("EFFECTCRAFT_ML_REGISTRY", r);
        }
        // P8b
        if let Some(b) = &self.vram_budget {
            spec = spec.env("EFFECTCRAFT_VRAM_BUDGET", b);
        }
        // The cards the worker alone sees (the regress `--lowend` row pins it).
        if let Some(v) = worker_visible_devices(std::env::var_os(WORKER_DEVICES_VAR)) {
            spec = spec.env("CUDA_VISIBLE_DEVICES", v);
        }
        spec
    }

    /// The folder with `ort`'s ONNX Runtime DLL alone, for a PC without an NVIDIA driver. The
    /// package's CUDA provider loads on any PC, so the worker took it for usable and every model
    /// failed on its first run ("CUDA failure 801"): Remove Background gave an empty picture on
    /// every AMD and Intel PC. Without the provider beside the DLL the models run on the processor.
    /// A link (else a copy) kept beside the worker's caches; `ort` itself when neither can be made.
    #[cfg(not(target_arch = "wasm32"))]
    fn processor_ort(&self, ort: &Path) -> PathBuf {
        let name = if cfg!(windows) { "onnxruntime.dll" } else { "libonnxruntime.so" };
        let from = ort.join(name);
        let dir = self.onnx_cache_dir.as_deref().and_then(Path::parent).unwrap_or(&self.logs_dir).join("onnxruntime-processor");
        let to = dir.join(name);
        let size = |p: &Path| std::fs::metadata(p).ok().filter(|m| m.is_file()).map(|m| m.len());
        let Some(want) = size(&from) else { return ort.to_path_buf() };
        if size(&to) == Some(want) && crate::worker::same_file(&from, &to) {
            return dir;
        }
        let made = std::fs::create_dir_all(&dir)
            .and_then(|()| if to.exists() { std::fs::remove_file(&to) } else { Ok(()) })
            .and_then(|()| std::fs::hard_link(&from, &to).or_else(|_| std::fs::copy(&from, &to).map(|_| ())));
        match made {
            Ok(()) => dir,
            Err(e) => {
                log::warn!("AI helper: could not set up ONNX Runtime for the processor in {}: {e}", dir.display());
                ort.to_path_buf()
            }
        }
    }

    /// What is there and what is missing (reads files only; nothing is started). The worker's
    /// device and versions come from [`crate::worker::MlHost::report`].
    #[cfg(not(target_arch = "wasm32"))]
    pub fn check(&self) -> RuntimeReport {
        let worker = crate::worker::locate_exe();
        let missing_dlls = match &worker {
            Ok(exe) => crate::worker::missing_dlls(exe, self).unwrap_or_else(|e| vec![format!("(unreadable: {e})")]),
            Err(_) => vec![],
        };
        // What the ONNX Runtime DLLs lack (the VC++ runtime above all).
        let ort_missing = match &worker {
            Ok(exe) => crate::worker::missing_ort_dlls(exe, self),
            Err(_) => vec![],
        };
        // The delay-loaded CUDA DLLs that are missing (the models run on the CPU).
        let cpu_only = match &worker {
            Ok(exe) => crate::worker::missing_delay_dlls(exe, self).unwrap_or_default(),
            Err(_) => vec![],
        };
        let cuda_dlls =
            effectcraft_ml_protocol::CUDA_WORKER_IMPORTS.iter().map(|d| (d.to_string(), self.cuda_bin().is_some_and(|b| b.join(d).is_file()))).collect();
        // And where the worker would really load each from (an older copy next to
        // the exe or in a system folder wins over the runtime's).
        let cuda_resolved = match &worker {
            Ok(exe) => effectcraft_ml_protocol::CUDA_WORKER_IMPORTS.iter().map(|d| (d.to_string(), crate::worker::resolve_dll(exe, self, d))).collect(),
            Err(_) => vec![],
        };
        let ort = self.ort_dir().map(|d| {
            let dll = d.join(if cfg!(windows) { "onnxruntime.dll" } else { "libonnxruntime.so" });
            let ok = dll.is_file();
            (dll, ok)
        });
        let dir = |d: &Option<PathBuf>| {
            d.as_ref().map(|d| {
                let ok = d.is_dir();
                (d.clone(), ok)
            })
        };
        RuntimeReport {
            source: self.source.clone(),
            root: self.root.clone(),
            worker,
            missing_dlls,
            ort_missing,
            cpu_only,
            cuda_dlls,
            cuda_resolved,
            cuda_bin: self.cuda_bin.clone(),
            ort,
            models_dir: dir(&self.models_dir),
            frame_weights_dir: dir(&self.frame_weights_dir),
            problems: self.problems.clone(),
            device: None,
            versions: None,
        }
    }
}

/// `rt` with `default` as its models folder when it has none.
fn with_default_models(mut rt: Runtime, default: Option<PathBuf>) -> Runtime {
    if rt.models_dir.is_none() && default.is_some() {
        rt.models_dir = default;
        rt.models_dir_is_default = true;
    }
    rt
}

/// [`Runtime::check`]'s findings. `(path, present)` pairs.
#[derive(Clone, Debug, PartialEq)]
pub struct RuntimeReport {
    pub source: Source,
    pub root: Option<PathBuf>,
    /// The worker exe, or why there is none.
    pub worker: Result<PathBuf, String>,
    /// DLLs the worker exe imports that aren't on its search path (it can't start).
    pub missing_dlls: Vec<String>,
    /// DLLs the runtime's ONNX Runtime DLLs import that aren't on the worker's
    /// search path: ONNX Runtime can't load (the worker still starts).
    pub ort_missing: Vec<String>,
    /// CUDA DLLs the worker delay-loads that aren't on its search path: it starts,
    /// and runs its models on the CPU.
    pub cpu_only: Vec<String>,
    /// The CUDA DLLs a CUDA worker needs, and whether the runtime's CUDA folder has them.
    pub cuda_dlls: Vec<(String, bool)>,
    /// The same DLLs and the file the worker would load (loader order), when found.
    pub cuda_resolved: Vec<(String, Option<PathBuf>)>,
    /// The runtime's CUDA folder.
    pub cuda_bin: Option<PathBuf>,
    pub ort: Option<(PathBuf, bool)>,
    pub models_dir: Option<(PathBuf, bool)>,
    pub frame_weights_dir: Option<(PathBuf, bool)>,
    pub problems: Vec<String>,
    /// From the running worker's `hello` (`"cuda:<GPU>"` / `"cpu"`).
    pub device: Option<String>,
    pub versions: Option<effectcraft_ml_protocol::Versions>,
}

impl RuntimeReport {
    /// The worker can start.
    pub fn ok(&self) -> bool {
        self.worker.is_ok() && self.missing_dlls.is_empty()
    }

    /// The Microsoft Visual C++ runtime DLLs ONNX Runtime needs and can't find.
    pub fn vcpp_missing(&self) -> Vec<&String> {
        self.ort_missing.iter().filter(|d| is_vcpp(d)).collect()
    }

    /// "Microsoft Visual C++ runtime missing: msvcp140.dll …" (`None`: it isn't).
    pub fn vcpp_line(&self) -> Option<String> {
        let v = self.vcpp_missing();
        (!v.is_empty()).then(|| {
            format!(
                "Microsoft Visual C++ runtime missing: {} (ONNX Runtime needs it): install the Microsoft Visual C++ Redistributable (x64), or copy the DLLs into the runtime folder's ort",
                v.iter().map(|s| s.as_str()).collect::<Vec<_>>().join(", ")
            )
        })
    }

    /// One line for a status row ("AI runtime: …").
    pub fn summary(&self) -> String {
        match (&self.worker, self.missing_dlls.is_empty(), &self.device) {
            (Err(e), _, _) => format!("AI runtime: {e}"),
            // No runtime folder: say where one goes, not "the runtime folder's".
            (Ok(_), false, _) if self.root.is_none() => {
                format!("AI runtime: not set up (DLLs missing: {}): {}", self.missing_dlls.join(", "), NO_RUNTIME_FIX)
            }
            (Ok(_), false, _) => missing_message(&self.missing_dlls),
            // The worker starts, but ONNX Runtime can't load without the VC++ runtime.
            (Ok(_), true, _) if !self.vcpp_missing().is_empty() => "AI runtime: ONNX Runtime can't load: the Microsoft Visual C++ runtime is missing".into(),
            // It starts without its CUDA DLLs; the models run on the CPU.
            (Ok(_), true, _) if !self.cpu_only.is_empty() && self.root.is_some() => {
                format!("AI runtime: the AI models run on the CPU (slow): {}", effectcraft_ml_protocol::cuda_dlls_missing_reason(&self.cpu_only))
            }
            (Ok(_), true, Some(d)) => format!("AI runtime: ready ({d})"),
            (Ok(_), true, None) if self.root.is_none() => {
                "AI runtime: not set up (copy an AI runtime folder to %LOCALAPPDATA%\\Hollistic\\runtime); the worker runs without GPU libraries".into()
            }
            (Ok(_), true, None) => "AI runtime: ready (the worker starts with the first AI task)".into(),
        }
    }

    /// Every finding, one per line.
    pub fn lines(&self) -> Vec<String> {
        let yes = |b: bool| if b { "ok" } else { "missing" };
        let mut out = vec![self.summary(), format!("Runtime folder: {}", self.source.describe())];
        match &self.worker {
            Ok(p) => out.push(format!("Worker: {}", p.display())),
            Err(e) => out.push(format!("Worker: {e}")),
        }
        if let Some(d) = &self.device {
            out.push(format!("Device: {d}"));
        }
        if let Some(v) = &self.versions {
            out.push(format!(
                "Versions: worker {}, candle {}, ort {}{}",
                v.worker,
                v.candle,
                v.ort,
                v.onnxruntime.as_deref().map(|o| format!(", ONNX Runtime {o}")).unwrap_or_default()
            ));
        }
        for (d, ok) in &self.cuda_dlls {
            // Say where it really loads from when that isn't the runtime's folder.
            let elsewhere = self.cuda_resolved.iter().find(|(n, _)| n == d).and_then(|(_, p)| p.as_ref());
            let from_runtime = |p: &PathBuf| self.cuda_bin.as_deref().is_some_and(|b| p.parent() == Some(b));
            match elsewhere {
                Some(p) if !*ok => out.push(format!("CUDA {d}: not in the runtime's CUDA folder; the worker would load {}", p.display())),
                Some(p) if !from_runtime(p) => out.push(format!("CUDA {d}: ok, but the worker would load {} first", p.display())),
                _ => out.push(format!("CUDA {d}: {}", yes(*ok))),
            }
        }
        if let Some((p, ok)) = &self.ort {
            out.push(format!("ONNX Runtime {}: {}", p.display(), yes(*ok)));
        }
        // Named as such, not as an anonymous load failure.
        out.extend(self.vcpp_line());
        let other: Vec<String> = self.ort_missing.iter().filter(|d| !is_vcpp(d)).cloned().collect();
        if !other.is_empty() {
            let fix = if other.iter().any(|m| is_cuda_name(m)) { MISSING_CUDA_FIX } else { MISSING_ORT_FIX };
            out.push(format!("ONNX Runtime DLLs missing ({}): {fix}", other.join(", ")));
        }
        if let Some((p, ok)) = &self.models_dir {
            out.push(format!("Models folder {}: {}", p.display(), yes(*ok)));
        }
        if let Some((p, ok)) = &self.frame_weights_dir {
            out.push(format!("Frame weights folder {}: {}", p.display(), yes(*ok)));
        }
        out.extend(self.problems.iter().cloned());
        out
    }
}

/// What to do about missing DLLs, without the repo.
const MISSING_CUDA_FIX: &str = "copy them into the runtime folder's cuda\\bin";
const MISSING_ORT_FIX: &str = "copy them into the runtime folder's ort";
/// No runtime folder at all.
const NO_RUNTIME_FIX: &str = "copy an AI runtime folder to %LOCALAPPDATA%\\Hollistic\\runtime and restart Hollistic";

/// A Microsoft Visual C++ runtime DLL (`msvcp140*.dll`, `vcruntime140*.dll`, `concrt140.dll`).
pub fn is_vcpp(dll: &str) -> bool {
    let l = dll.to_ascii_lowercase();
    l.starts_with("msvcp140") || l.starts_with("vcruntime140") || l.starts_with("concrt140")
}

pub(crate) fn is_cuda_name(m: &str) -> bool {
    let l = m.to_ascii_lowercase();
    effectcraft_ml_protocol::CUDA_WORKER_IMPORTS.iter().any(|c| c.eq_ignore_ascii_case(m)) || l.starts_with("cu") || l.starts_with("nv")
}

/// "AI runtime: CUDA DLLs missing (cublas64_13.dll): copy them into the runtime folder's cuda\\bin".
pub fn missing_message(missing: &[String]) -> String {
    let cuda = missing.iter().any(|m| is_cuda_name(m));
    format!("AI runtime: {}DLLs missing ({}): {}", if cuda { "CUDA " } else { "" }, missing.join(", "), if cuda { MISSING_CUDA_FIX } else { MISSING_ORT_FIX })
}

/// Point the models folder at `dir` (Speech Studio's Browse): `<config>/runtime.json`
/// gets `modelsDir`. When that file is where `rt` came from (or is there at all), only that field changes; otherwise it
/// is written with `rt`'s other folders as absolute paths, so the same runtime keeps being found
/// (the configuration folder is looked at first). Returns the file written. Reinstall the worker
/// host afterwards ([`crate::worker::MlHost::reinstall`]).
pub fn set_models_dir(config_dir: &Path, rt: &Runtime, dir: &Path) -> Result<PathBuf, String> {
    let file = config_dir.join(FILE);
    let path = |p: &Option<PathBuf>| p.as_ref().map(|p| serde_json::Value::String(p.to_string_lossy().into_owned()));
    // A settings-only file (or an unreadable one) beside a runtime found
    // elsewhere is edited in place too: the user's keys stay, it stays settings-only, and an
    // unreadable file is never overwritten.
    let in_place = matches!(&rt.source, Source::Config(f) if f == &file) || file.is_file();
    let mut v = match &rt.source {
        _ if in_place => match std::fs::read_to_string(&file) {
            Ok(text) => serde_json::from_str::<serde_json::Value>(&text).map_err(|e| format!("{}: {e}", file.display()))?,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => serde_json::json!({}),
            Err(e) => return Err(format!("{}: {e}", file.display())),
        },
        _ => {
            let mut m = serde_json::Map::new();
            for (k, val) in [
                ("root", path(&rt.root)),
                ("frameWeightsDir", path(&rt.frame_weights_dir)),
                ("ortDir", path(&rt.ort_dir)),
                ("cudaBin", path(&rt.cuda_bin)),
                ("registry", path(&rt.registry)),
            ] {
                if let Some(val) = val.filter(|_| rt.root.is_some()) {
                    m.insert(k.into(), val);
                }
            }
            if let Some(w) = &rt.weights_mirror {
                m.insert("weightsMirror".into(), w.clone().into());
            }
            if rt.root.is_some() {
                m.insert("idleSecs".into(), rt.idle_secs.into());
            }
            // P8b
            if let Some(b) = &rt.vram_budget {
                m.insert("vramBudget".into(), b.clone().into());
            }
            serde_json::Value::Object(m)
        }
    };
    let Some(obj) = v.as_object_mut() else { return Err(format!("{}: not a JSON object", file.display())) };
    obj.insert("modelsDir".into(), dir.to_string_lossy().into_owned().into());
    write_config(config_dir, &file, &v)?;
    Ok(file)
}

/// What `ai.chooseRuntimeFolder` / `ai.chooseModelsFolder` do: [`set_runtime_dir`]
/// or [`set_models_dir`] (`folder` must be a folder; a relative one is made full) over the
/// process-wide host's runtime, then the host is reinstalled with the new file. The file written.
#[cfg(not(target_arch = "wasm32"))]
pub fn set_folder(config_dir: &Path, which: effectcraft_render::ai::AiFolder, folder: &Path) -> Result<PathBuf, String> {
    use effectcraft_render::ai::AiFolder;
    let folder = std::path::absolute(folder).map_err(|e| format!("{}: {e}", folder.display()))?;
    if !folder.is_dir() {
        return Err(format!("{} is not a folder", folder.display()));
    }
    let rt = crate::worker::MlHost::global().map(|h| h.runtime().clone()).unwrap_or_else(|| Runtime::locate(Some(config_dir)));
    let file = match which {
        AiFolder::Runtime => set_runtime_dir(config_dir, &rt, &folder)?,
        AiFolder::Models => set_models_dir(config_dir, &rt, &folder)?,
    };
    crate::worker::MlHost::reinstall(Some(config_dir));
    Ok(file)
}

/// The atomic write [`set_models_dir`] and [`set_runtime_dir`] share (a temp file, then a rename).
fn write_config(config_dir: &Path, file: &Path, v: &serde_json::Value) -> Result<(), String> {
    let text = serde_json::to_string_pretty(v).map_err(|e| e.to_string())?;
    std::fs::create_dir_all(config_dir).map_err(|e| format!("{}: {e}", config_dir.display()))?;
    let tmp = file.with_extension("json.tmp");
    std::fs::write(&tmp, text).and_then(|_| std::fs::rename(&tmp, file)).map_err(|e| format!("{}: {e}", file.display()))
}

/// Point the AI runtime at `dir` (Window ▸ AI Engine ▸ System ▸ Choose runtime
/// folder…, the `ai.chooseRuntimeFolder` command): `<config>/runtime.json` gets `root` = `dir`, and
/// its `ortDir` / `cudaBin` become `dir`'s own `runtime.json`'s relative ones (a pack's) or go (the
/// defaults `ort`, `cuda/bin`): a value of the old runtime would keep pointing at it. The user's
/// other keys stay; a file made now keeps the models and frame weights folders `rt` found (they
/// may have come from the old runtime folder's file). A folder holding no runtime (no `ort`,
/// `cuda` or `runtime.json`) is refused, and an unreadable file is never overwritten. Returns the
/// file written. Reinstall the worker host afterwards ([`crate::worker::MlHost::reinstall`]).
pub fn set_runtime_dir(config_dir: &Path, rt: &Runtime, dir: &Path) -> Result<PathBuf, String> {
    let dir = std::path::absolute(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    if !dir.is_dir() {
        return Err(format!("{} is not a folder", dir.display()));
    }
    if !["ort", "cuda", FILE].iter().any(|n| dir.join(n).exists()) {
        return Err(format!("{} holds no AI runtime (no ort, cuda or {FILE} in it)", dir.display()));
    }
    let file = config_dir.join(FILE);
    let mut v = match std::fs::read_to_string(&file) {
        Ok(text) => serde_json::from_str::<serde_json::Value>(&text).map_err(|e| format!("{}: {e}", file.display()))?,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            let mut m = serde_json::Map::new();
            // A default models folder stays a default (a portable folder may move).
            let models = rt.models_dir.as_ref().filter(|_| !rt.models_dir_is_default).cloned();
            for (k, p) in [("modelsDir", &models), ("frameWeightsDir", &rt.frame_weights_dir)] {
                if let Some(p) = p {
                    m.insert(k.into(), p.to_string_lossy().into_owned().into());
                }
            }
            // And the found runtime's settings (this file hides its own now).
            if rt.root.is_some() {
                if let Some(w) = &rt.weights_mirror {
                    m.insert("weightsMirror".into(), w.clone().into());
                }
                if let Some(b) = &rt.vram_budget {
                    m.insert("vramBudget".into(), b.clone().into());
                }
                if rt.idle_secs != DEFAULT_IDLE_SECS {
                    m.insert("idleSecs".into(), rt.idle_secs.into());
                }
            }
            serde_json::Value::Object(m)
        }
        Err(e) => return Err(format!("{}: {e}", file.display())),
    };
    let Some(obj) = v.as_object_mut() else { return Err(format!("{}: not a JSON object", file.display())) };
    // Relative folders keep pointing where they did: they were relative to
    // the old `root` (or the configuration folder), which changes now.
    let old_base = match obj.get("root").and_then(serde_json::Value::as_str).map(str::trim).filter(|r| !r.is_empty()) {
        Some(r) => config_dir.join(r),
        None => config_dir.to_path_buf(),
    };
    for k in ["modelsDir", "frameWeightsDir", "registry"] {
        let full = obj
            .get(k)
            .and_then(serde_json::Value::as_str)
            .map(str::trim)
            .filter(|v| !v.is_empty() && Path::new(v).is_relative())
            .map(|v| old_base.join(v).to_string_lossy().into_owned());
        if let Some(full) = full {
            obj.insert(k.into(), full.into());
        }
    }
    // The chosen folder's own layout (only relative values: an absolute one is another PC's).
    let own: RuntimeFile = std::fs::read_to_string(dir.join(FILE)).ok().and_then(|s| serde_json::from_str(&s).ok()).unwrap_or_default();
    obj.insert("root".into(), dir.to_string_lossy().into_owned().into());
    for (k, own) in [("ortDir", own.ort_dir), ("cudaBin", own.cuda_bin)] {
        match own.map(|s| s.trim().to_string()).filter(|s| !s.is_empty() && Path::new(s).is_relative()) {
            Some(rel) => obj.insert(k.into(), rel.into()),
            None => obj.remove(k),
        };
    }
    write_config(config_dir, &file, &v)?;
    Ok(file)
}

// ---------------------------------------------------------------------------------------------
// frame-engine models on disk
// ---------------------------------------------------------------------------------------------

/// The interpolation models (`effectcraft_ml_protocol::INTERP_MODELS`) whose float16 export is
/// installed: `<method>/<method>-fp16.onnx` (the ML worker's registry layout) in the runtime's
/// frame weights folder or in `<models>/frame-weights` (`interp_default_files`). A quick look for the AI panel; the
/// worker's `check` is the authority (sizes, other precisions and scales).
pub fn interp_models_installed(rt: &Runtime) -> Vec<String> {
    let dirs: Vec<PathBuf> = rt.frame_weights_dir.iter().cloned().chain(rt.models_dir.iter().map(|m| m.join("frame-weights"))).collect();
    effectcraft_ml_protocol::INTERP_MODELS
        .iter()
        .filter(|m| effectcraft_ml_protocol::interp_default_files(m).iter().all(|f| dirs.iter().any(|d| d.join(f).is_file())))
        .map(|m| m.to_string())
        .collect()
}

/// The interpolation models with an ensemble export the worker runs: an entry of
/// `runtime.json`'s `registry` named `<method>-ens-fp16` or `-ens-fp32`
/// (`vision::interp::variant_id` at scale 1) whose file is there. The app asks for scale 1
/// (0.5 above 1920×1080), and the worker's candidates (`vision::interp::candidates`) fall back
/// to scale 1 in either precision, never to another scale: a scale-1 ensemble export is used
/// for every request, an `-ens-s0.5-` / `-ens-s2-` one alone not at 1080p and below. The
/// worker's built-in registry has no ensemble export, so without one Ensemble runs the plain
/// export (`vision::interp::choose`).
pub fn interp_ensemble_installed(rt: &Runtime) -> Vec<String> {
    let registered = registered_files(rt);
    let is_ens = |m: &str, id: &str| id.strip_prefix(m).and_then(|r| r.strip_prefix("-ens-")).is_some_and(|rest| matches!(rest, "fp16" | "fp32"));
    effectcraft_ml_protocol::INTERP_MODELS.iter().filter(|m| registered.iter().any(|(id, f)| is_ens(m, id) && f.is_file())).map(|m| m.to_string()).collect()
}

/// The upscaling models (`effectcraft_ml_protocol::UPSCALE_MODELS`) with an export
/// installed: the worker's built-in file (`UPSCALE_FILES`) or `<model>/<model>-fp16.onnx` /
/// `-fp32.onnx`, in the frame weights folder or `<models>/frame-weights`. A quick look for the
/// AI Processing dialog; the worker is the authority.
pub fn upscale_models_installed(rt: &Runtime) -> Vec<String> {
    let dirs: Vec<PathBuf> = rt.frame_weights_dir.iter().cloned().chain(rt.models_dir.iter().map(|m| m.join("frame-weights"))).collect();
    effectcraft_ml_protocol::UPSCALE_MODELS
        .iter()
        .filter(|m| {
            let mut files: Vec<String> = effectcraft_ml_protocol::UPSCALE_FILES.iter().filter(|(k, _)| k == *m).map(|(_, f)| f.to_string()).collect();
            files.extend(["fp16", "fp32"].map(|p| format!("{m}/{m}-{p}.onnx")));
            dirs.iter().any(|d| files.iter().any(|f| d.join(f).is_file()))
        })
        .map(|m| m.to_string())
        .collect()
}

/// The restoration models (`RESTORE_MODELS`) with an export installed:
/// `<model>/<model>-fp16.onnx` / `-fp32.onnx` in the frame weights folder or
/// `<models>/frame-weights` (the worker's registry ids; `--registry` adds the entries). A quick
/// look for the AI Processing dialog; the worker is the authority.
pub fn restore_models_installed(rt: &Runtime) -> Vec<String> {
    let dirs: Vec<PathBuf> = rt.frame_weights_dir.iter().cloned().chain(rt.models_dir.iter().map(|m| m.join("frame-weights"))).collect();
    // And the entries of `runtime.json`'s `registry` (an export registered
    // under another file name), whose file is there.
    let registered = registered_files(rt);
    effectcraft_ml_protocol::RESTORE_MODELS
        .iter()
        .filter(|m| {
            ["fp16", "fp32"].iter().any(|p| {
                let id = format!("{m}-{p}");
                dirs.iter().any(|d| d.join(m).join(format!("{id}.onnx")).is_file()) || registered.iter().any(|(i, f)| *i == id && f.is_file())
            })
        })
        .map(|m| m.to_string())
        .collect()
}

/// Remove Background model `model`'s memory graphs (`CUTOUT_MEMORY_FILES`) are
/// installed: their files in the frame weights folders, or registered under the same ids through
/// `runtime.json`'s `registry` with their files there. A quick look (no worker); the worker's
/// `cutoutPropagate` is the authority (it answers that the memory graphs are missing).
pub fn cutout_memory_installed(rt: &Runtime, model: &str) -> bool {
    cutout_files_installed(rt, effectcraft_ml_protocol::CUTOUT_MEMORY_FILES, model)
}

/// Remove Background model `model`'s encoder and decoder (`CUTOUT_FILES`) are installed
/// (as [`cutout_memory_installed`] looks): Roto Brush 4.0 runs on it only then.
pub fn cutout_installed(rt: &Runtime, model: &str) -> bool {
    cutout_files_installed(rt, effectcraft_ml_protocol::CUTOUT_FILES, model)
}

/// Every file `table` names for `model` is in the frame weights folders, or
/// registered under its id through `runtime.json` with its file there (the look, shared).
fn cutout_files_installed(rt: &Runtime, table: &[(&str, [(&str, &str); 2])], model: &str) -> bool {
    let dirs: Vec<PathBuf> = rt.frame_weights_dir.iter().cloned().chain(rt.models_dir.iter().map(|m| m.join("frame-weights"))).collect();
    let registered = registered_files(rt);
    let there = |id: &str, file: &str| {
        dirs.iter().any(|d| file.split('/').fold(d.clone(), |p, c| p.join(c)).is_file()) || registered.iter().any(|(i, f)| i == id && f.is_file())
    };
    table.iter().find(|(m, _)| *m == model).is_some_and(|(_, files)| files.iter().all(|(id, file)| there(id, file)))
}

/// The files of model `model`'s installed forms (an upscaler or a restoration method,
/// by the same rules as [`upscale_models_installed`] and
/// [`restore_models_installed`]): `None` when none is installed.
/// The footage processor's look at the models it found missing (only their files).
pub fn installed_files(rt: &Runtime, model: &str) -> Option<Vec<PathBuf>> {
    let dirs: Vec<PathBuf> = rt.frame_weights_dir.iter().cloned().chain(rt.models_dir.iter().map(|m| m.join("frame-weights"))).collect();
    let found = |file: &str| dirs.iter().map(|d| file.split('/').fold(d.clone(), |p, c| p.join(c))).find(|p| p.is_file());
    let mut out: Vec<PathBuf> = vec![];
    if effectcraft_ml_protocol::UPSCALE_MODELS.contains(&model) {
        let mut files: Vec<String> = effectcraft_ml_protocol::UPSCALE_FILES.iter().filter(|(k, _)| *k == model).map(|(_, f)| f.to_string()).collect();
        files.extend(["fp16", "fp32"].map(|p| format!("{model}/{model}-{p}.onnx")));
        out.extend(files.iter().filter_map(|f| found(f)));
    }
    if effectcraft_ml_protocol::RESTORE_MODELS.contains(&model) {
        let registered = registered_files(rt);
        let there = |id: &str, file: &str| found(file).or_else(|| registered.iter().find(|(i, f)| i == id && f.is_file()).map(|(_, f)| f.clone()));
        out.extend(["fp16", "fp32"].iter().filter_map(|p| {
            let id = format!("{model}-{p}");
            there(&id, &format!("{model}/{id}.onnx"))
        }));
    }
    out.sort();
    out.dedup();
    (!out.is_empty()).then_some(out)
}

/// Whether this PC has NVIDIA's driver ([`effectcraft_ml_protocol::CUDA_DRIVER_DLL`] in System32).
/// Off Windows always `true`: the worker finds out itself.
pub fn nvidia_driver() -> bool {
    if !cfg!(windows) {
        return true;
    }
    let root = std::env::var_os("SystemRoot").map_or_else(|| PathBuf::from(r"C:\Windows"), PathBuf::from);
    root.join("System32").join(effectcraft_ml_protocol::CUDA_DRIVER_DLL).is_file()
}

/// Whether the worker model `file` (its place under the weights folders, `segment/isnetis.onnx`)
/// is there, or registered as `id` in `runtime.json`.
pub fn weights_there(rt: &Runtime, id: &str, file: &str) -> bool {
    let dirs = rt.frame_weights_dir.iter().cloned().chain(rt.models_dir.iter().map(|m| m.join("frame-weights")));
    let on_disk = dirs.into_iter().any(|d| file.split('/').fold(d, |p, c| p.join(c)).is_file());
    on_disk || registered_files(rt).iter().any(|(i, f)| i == id && f.is_file())
}

/// Matting model `model` (`MATTE_FILES`) is installed: registered under its id
/// through `runtime.json`'s `registry` with its file there. A quick look (no worker); the
/// worker's `matteRefine` is the authority.
pub fn matte_installed(rt: &Runtime, model: &str) -> bool {
    // The worker runs only a registered model: it has no built-in row (no public export yet, so
    // no size or checksum to ship), so the export is registered through `runtime.json`.
    let registered = registered_files(rt);
    effectcraft_ml_protocol::MATTE_FILES.iter().filter(|(m, _)| *m == model).any(|(id, _)| registered.iter().any(|(i, f)| i == id && f.is_file()))
}

/// The entries of `runtime.json`'s `registry` (the worker's `--registry`, a
/// JSON array): (id, where its file would be: `file` under the frame weights folders for
/// `"base": "frameWeights"`, else under the models folder). An unreadable or malformed registry
/// is logged (the worker then runs the built-in entries only) and gives none.
fn registered_files(rt: &Runtime) -> Vec<(String, PathBuf)> {
    let Some(path) = &rt.registry else { return vec![] };
    let entries = match std::fs::read_to_string(path)
        .map_err(|e| e.to_string())
        .and_then(|s| serde_json::from_str::<Vec<serde_json::Value>>(&s).map_err(|e| e.to_string()))
    {
        Ok(v) => v,
        Err(e) => {
            log::warn!("model registry {} (runtime.json \"registry\"): {e}; only the built-in models are available", path.display());
            return vec![];
        }
    };
    let frame_dirs: Vec<PathBuf> = rt.frame_weights_dir.iter().cloned().chain(rt.models_dir.iter().map(|m| m.join("frame-weights"))).collect();
    let mut out = vec![];
    for e in &entries {
        let (Some(id), Some(file)) = (e.get("id").and_then(|v| v.as_str()), e.get("file").and_then(|v| v.as_str())) else { continue };
        // Relative, `/`-separated paths only (the worker rejects others).
        let rel = Path::new(file);
        if rel.is_absolute() || rel.components().any(|c| !matches!(c, std::path::Component::Normal(_))) {
            continue;
        }
        let dirs: Vec<&PathBuf> =
            if e.get("base").and_then(|v| v.as_str()) == Some("frameWeights") { frame_dirs.iter().collect() } else { rt.models_dir.iter().collect() };
        out.extend(dirs.into_iter().map(|d| (id.to_string(), d.join(rel))));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn scratch(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("effectcraft-runtime-test-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn env(vars: &[(&str, &Path)]) -> impl Fn(&str) -> Option<OsString> + use<> {
        let m: HashMap<String, OsString> = vars.iter().map(|(k, v)| (k.to_string(), v.as_os_str().to_owned())).collect();
        move |k| m.get(k).cloned()
    }

    /// Hollistic: a portable copy's worker keeps its cost table in `HollisticData`, not
    /// `%LOCALAPPDATA%`, and the second card's worker its `-2` sibling there; an installed copy and
    /// a set `EFFECTCRAFT_ML_COSTS` keep theirs.
    #[test]
    fn a_portable_copy_keeps_the_cost_table_beside_its_settings() {
        let d = scratch("portable-costs");
        let (exe, local) = (d.join("Hollistic"), d.join("local"));
        let portable = exe.join("HollisticData");
        std::fs::create_dir_all(&portable).unwrap();
        std::fs::write(exe.join("portable.txt"), b"").unwrap();
        let costs = |spec: &crate::proc::Spec| spec.env.iter().find(|(k, _)| k == "EFFECTCRAFT_ML_COSTS").map(|(_, v)| PathBuf::from(v));
        let rt = Runtime::locate_with(Some(&portable), &env(&[("LOCALAPPDATA", &local)]), Some(&exe));
        assert_eq!(rt.costs_file, Some(portable.join("ml-costs.json")));
        let spec = rt.worker_command(&exe.join("effectcraft-ml-worker.exe"));
        assert_eq!(costs(&spec), Some(portable.join("ml-costs.json")));
        // The second card's worker: beside it, not in the user's profile.
        let second = crate::worker::costs_table(None, &spec);
        assert_eq!(second.as_deref().map(PathBuf::from), Some(portable.join("ml-costs.json")));
        let card = crate::cards::Card { uuid: "GPU-2".into(), name: "Second".into(), ..Default::default() };
        let s2 = crate::worker::second_spec(spec, &rt.logs_dir, &card, second, Some(local.clone().into_os_string()), false);
        assert_eq!(costs(&s2), Some(portable.join("ml-costs-2.json")));
        // Installed (the platform folder): the worker's default stays.
        let installed = d.join("roaming").join("Hollistic");
        let rt = Runtime::locate_with(Some(&installed), &env(&[("LOCALAPPDATA", &local)]), Some(&exe));
        assert_eq!(rt.costs_file, None);
        assert_eq!(costs(&rt.worker_command(&exe.join("effectcraft-ml-worker.exe"))), None);
        // A set EFFECTCRAFT_ML_COSTS wins (the worker reads it from the environment).
        let set = d.join("mine.json");
        let rt = Runtime::locate_with(Some(&portable), &env(&[("LOCALAPPDATA", &local), ("EFFECTCRAFT_ML_COSTS", &set)]), Some(&exe));
        assert_eq!(rt.costs_file, None);
        let _ = std::fs::remove_dir_all(&d);
    }

    /// Hollistic: a portable copy's worker keeps its optimised ONNX copies in
    /// `HollisticData\ml-cache\onnx` (the second card's worker too), not `%LOCALAPPDATA%`; an
    /// installed copy and a set `EFFECTCRAFT_ONNX_CACHE` keep the worker's own choice.
    #[test]
    fn a_portable_copy_keeps_the_onnx_cache_beside_its_settings() {
        let d = scratch("portable-onnx");
        let (exe, local) = (d.join("Hollistic"), d.join("local"));
        let portable = exe.join("HollisticData");
        std::fs::create_dir_all(&portable).unwrap();
        std::fs::write(exe.join("portable.txt"), b"").unwrap();
        let cache = |spec: &crate::proc::Spec| spec.env.iter().find(|(k, _)| k == "EFFECTCRAFT_ONNX_CACHE").map(|(_, v)| PathBuf::from(v));
        let want = portable.join("ml-cache").join("onnx");
        let rt = Runtime::locate_with(Some(&portable), &env(&[("LOCALAPPDATA", &local)]), Some(&exe));
        assert_eq!(rt.onnx_cache_dir, Some(want.clone()));
        let spec = rt.worker_command(&exe.join("effectcraft-ml-worker.exe"));
        // (The worker reads it: effectcraft_ml's `the_onnx_copies_live_in_local_app_data`.)
        assert_eq!(cache(&spec), Some(want.clone()));
        // The second card's worker shares it.
        let card = crate::cards::Card { uuid: "GPU-2".into(), name: "Second".into(), ..Default::default() };
        let s2 = crate::worker::second_spec(spec, &rt.logs_dir, &card, None, Some(local.clone().into_os_string()), false);
        assert_eq!(cache(&s2), Some(want));
        // Installed (the platform folder): nothing set, the worker's default stays.
        let installed = d.join("roaming").join("Hollistic");
        let rt = Runtime::locate_with(Some(&installed), &env(&[("LOCALAPPDATA", &local)]), Some(&exe));
        assert_eq!(rt.onnx_cache_dir, None);
        assert_eq!(cache(&rt.worker_command(&exe.join("effectcraft-ml-worker.exe"))), None);
        // A set EFFECTCRAFT_ONNX_CACHE wins (the worker reads it from the environment).
        let set = d.join("mine");
        let rt = Runtime::locate_with(Some(&portable), &env(&[("LOCALAPPDATA", &local), ("EFFECTCRAFT_ONNX_CACHE", &set)]), Some(&exe));
        assert_eq!(rt.onnx_cache_dir, None);
        let _ = std::fs::remove_dir_all(&d);
    }

    /// Upscalers count as installed by the built-in file or the registry layout.
    #[test]
    fn upscale_models_are_found_by_their_files() {
        let d = scratch("upscalers");
        let rt = Runtime { frame_weights_dir: Some(d.join("fw")), models_dir: Some(d.join("models")), ..Runtime::default() };
        assert!(upscale_models_installed(&rt).is_empty());
        let (m, f) = effectcraft_ml_protocol::UPSCALE_FILES[0];
        let p = d.join("fw").join(f);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(&p, b"x").unwrap();
        let span = d.join("models").join("frame-weights").join("span");
        std::fs::create_dir_all(&span).unwrap();
        std::fs::write(span.join("span-fp32.onnx"), b"x").unwrap();
        assert_eq!(upscale_models_installed(&rt), [m, "span"]);
        let _ = std::fs::remove_dir_all(&d);
    }

    /// Restoration models count as installed by the registry layout, in
    /// either folder.
    #[test]
    fn restore_models_are_found_by_their_files() {
        let d = scratch("restorers");
        let rt = Runtime { frame_weights_dir: Some(d.join("fw")), models_dir: Some(d.join("models")), ..Runtime::default() };
        assert!(restore_models_installed(&rt).is_empty());
        for (dir, m, p) in [(d.join("fw"), "dehalo", "fp16"), (d.join("models").join("frame-weights"), "scunet", "fp32")] {
            std::fs::create_dir_all(dir.join(m)).unwrap();
            std::fs::write(dir.join(m).join(format!("{m}-{p}.onnx")), b"x").unwrap();
        }
        assert_eq!(restore_models_installed(&rt), ["scunet", "dehalo"]);
        let _ = std::fs::remove_dir_all(&d);
    }

    /// An export registered through `runtime.json`'s `registry` under its
    /// own file name counts as installed when its file is there; a malformed registry gives none
    /// (no panic).
    #[test]
    fn restore_models_registered_elsewhere_are_found() {
        let d = scratch("restorers-registry");
        std::fs::create_dir_all(d.join("fw")).unwrap();
        std::fs::create_dir_all(d.join("models")).unwrap();
        let reg = d.join("models.json");
        let entries = r#"[{"id": "dpir-fp32", "file": "dpir-export.onnx", "base": "frameWeights"},
            {"id": "nafnet-fp16", "file": "nafnet.onnx"},
            {"id": "gater3-fp16", "file": "../outside.onnx", "base": "frameWeights"},
            {"id": "scunet-fp32", "file": "absent.onnx", "base": "frameWeights"}]"#;
        std::fs::write(&reg, entries).unwrap();
        for f in [d.join("fw").join("dpir-export.onnx"), d.join("models").join("nafnet.onnx"), d.join("outside.onnx")] {
            std::fs::write(f, b"x").unwrap();
        }
        let rt = Runtime { frame_weights_dir: Some(d.join("fw")), models_dir: Some(d.join("models")), registry: Some(reg.clone()), ..Runtime::default() };
        assert_eq!(restore_models_installed(&rt), ["dpir", "nafnet"]);
        std::fs::write(&reg, b"{ not json").unwrap();
        assert!(restore_models_installed(&rt).is_empty());
        let rt = Runtime { registry: Some(d.join("missing.json")), ..rt };
        assert!(restore_models_installed(&rt).is_empty());
        let _ = std::fs::remove_dir_all(&d);
    }

    /// An ensemble export counts only when the registry names it and its file is there
    /// (`rife4.22-lite-ens-…` is a deleted model's, not `rife4.22`'s), at scale 1 (what the
    /// worker falls back to: an `-ens-s0.5-` export alone isn't used at 1080p); the plain export
    /// alone, even a stray `-ens` file the registry doesn't name, gives none.
    #[test]
    fn interp_ensemble_exports_are_found_through_the_registry() {
        let d = scratch("interp-ensemble");
        let fw = d.join("fw");
        std::fs::create_dir_all(fw.join("rife4.22")).unwrap();
        for f in ["rife4.22-fp16.onnx", "rife4.22-ens-fp16.onnx"] {
            std::fs::write(fw.join("rife4.22").join(f), b"x").unwrap();
        }
        let rt = Runtime { frame_weights_dir: Some(fw.clone()), ..Runtime::default() };
        assert!(interp_ensemble_installed(&rt).is_empty());
        let reg = d.join("models.json");
        let entries = r#"[{"id": "rife4.25-ens-fp32", "file": "r25.onnx", "base": "frameWeights"},
            {"id": "rife4.22-lite-ens-fp16", "file": "lite.onnx", "base": "frameWeights"},
            {"id": "rife4.22-ens-s0.5-fp32", "file": "half.onnx", "base": "frameWeights"},
            {"id": "rife4.22-ens-s2-fp16", "file": "double.onnx", "base": "frameWeights"},
            {"id": "rife4.6-ens-fp16", "file": "absent.onnx", "base": "frameWeights"}]"#;
        std::fs::write(&reg, entries).unwrap();
        for f in ["r25.onnx", "lite.onnx", "half.onnx", "double.onnx"] {
            std::fs::write(fw.join(f), b"x").unwrap();
        }
        let rt = Runtime { registry: Some(reg), ..rt };
        assert_eq!(interp_ensemble_installed(&rt), ["rife4.25"]); // A deleted version (the lite one) is no model
        let _ = std::fs::remove_dir_all(&d);
    }

    /// Browse on a PC without a runtime writes a models-only file; a runtime folder
    /// copied in later is still found, and the file's settings apply to it.
    #[test]
    fn a_models_only_config_does_not_hide_the_runtime_folder() {
        let d = scratch("models-only");
        let (config, local) = (d.join("config"), d.join("local"));
        let rt_dir = local.join("Hollistic").join("runtime");
        std::fs::create_dir_all(&config).unwrap();
        let models = d.join("models");
        std::fs::write(config.join(FILE), format!(r#"{{"modelsDir": {:?}, "idleSecs": 9}}"#, models.to_string_lossy())).unwrap();
        let vars = env(&[("LOCALAPPDATA", &local)]);
        // No runtime yet: the config file stands alone, as before.
        let rt = Runtime::locate_with(Some(&config), &vars, None);
        assert_eq!(rt.source, Source::Config(config.join(FILE)));
        assert_eq!(rt.models_dir, Some(models.clone()));
        // The runtime is copied in later.
        std::fs::create_dir_all(&rt_dir).unwrap();
        let rt = Runtime::locate_with(Some(&config), &vars, None);
        assert_eq!(rt.source, Source::LocalAppData(rt_dir.clone()));
        assert_eq!((rt.root.as_ref(), rt.models_dir.as_ref(), rt.idle_secs), (Some(&rt_dir), Some(&models), 9));
        assert_eq!(rt.ort_dir, Some(rt_dir.join("ort")));
        // Browse again: the file is edited in place (the user's keys stay, no
        // runtime folders are pinned into it), and an unreadable file is never overwritten.
        std::fs::write(config.join(FILE), format!(r#"{{"modelsDir": {:?}, "idleSecs": 9, "extra": 1}}"#, models.to_string_lossy())).unwrap();
        let other = d.join("other models");
        set_models_dir(&config, &rt, &other).unwrap();
        let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(config.join(FILE)).unwrap()).unwrap();
        assert_eq!((v.get("root"), v.get("ortDir"), v["extra"].as_u64(), v["idleSecs"].as_u64()), (None, None, Some(1), Some(9)), "{v}");
        let again = Runtime::locate_with(Some(&config), &vars, None);
        assert_eq!((again.source, again.models_dir), (Source::LocalAppData(rt_dir.clone()), Some(other.clone())));
        std::fs::write(config.join(FILE), "{ not json").unwrap();
        let broken = Runtime::locate_with(Some(&config), &vars, None);
        assert_eq!(broken.source, Source::LocalAppData(rt_dir.clone()));
        assert!(set_models_dir(&config, &broken, &other).is_err());
        assert_eq!(std::fs::read_to_string(config.join(FILE)).unwrap(), "{ not json");
        // A config file with a root still wins.
        std::fs::write(config.join(FILE), r#"{"root": "../cfgroot", "modelsDir": "m"}"#).unwrap();
        let rt = Runtime::locate_with(Some(&config), &vars, None);
        assert_eq!(rt.source, Source::Config(config.join(FILE)));
        assert_eq!(rt.root, Some(config.join("../cfgroot")));
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn set_models_dir_keeps_the_runtime_found() {
        let d = scratch("models-dir");
        let (config, local) = (d.join("config"), d.join("local"));
        let rt_dir = local.join("Hollistic").join("runtime");
        std::fs::create_dir_all(&rt_dir).unwrap();
        let vars = env(&[("LOCALAPPDATA", &local)]);
        // Found in local app data: the config file is written with its folders, absolute.
        let rt = Runtime::locate_with(Some(&config), &vars, None);
        assert_eq!(rt.source, Source::LocalAppData(rt_dir.clone()));
        let models = d.join("models");
        let f = set_models_dir(&config, &rt, &models).unwrap();
        assert_eq!(f, config.join(FILE));
        let again = Runtime::locate_with(Some(&config), &vars, None);
        assert_eq!(again.source, Source::Config(config.join(FILE)));
        assert_eq!((again.root.as_ref(), again.ort_dir.as_ref(), again.cuda_bin.as_ref()), (rt.root.as_ref(), rt.ort_dir.as_ref(), rt.cuda_bin.as_ref()));
        assert_eq!(again.models_dir, Some(models.clone()));
        // From the config file itself: only modelsDir changes, other fields stay as written.
        std::fs::write(config.join(FILE), r#"{"root": "../cfgroot", "modelsDir": "m", "idleSecs": 7, "extra": 1}"#).unwrap();
        let rt = Runtime::locate_with(Some(&config), &vars, None);
        let other = d.join("other models");
        set_models_dir(&config, &rt, &other).unwrap();
        let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(config.join(FILE)).unwrap()).unwrap();
        assert_eq!((v["root"].as_str(), v["idleSecs"].as_u64(), v["extra"].as_u64()), (Some("../cfgroot"), Some(7), Some(1)));
        assert_eq!(Runtime::locate_with(Some(&config), &vars, None).models_dir, Some(other));
        // No runtime anywhere: just the models folder.
        let bare = d.join("bare");
        let none = Runtime::locate_with(Some(&bare), &env(&[("LOCALAPPDATA", &d.join("nowhere"))]), None);
        set_models_dir(&bare, &none, &models).unwrap();
        let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(bare.join(FILE)).unwrap()).unwrap();
        assert_eq!(v.as_object().map(|o| o.len()), Some(1));
        let _ = std::fs::remove_dir_all(&d);
    }

    /// Choose runtime folder: `root` names the chosen folder (a pack, with its own
    /// relative `ortDir` / `cudaBin`), the user's keys stay, an old runtime's absolute folders go,
    /// and Choose models folder afterwards keeps the runtime. A folder without a runtime and an
    /// unreadable file are refused (the file is kept).
    #[test]
    fn set_runtime_dir_points_runtime_json_at_the_chosen_folder() {
        let d = scratch("runtime-dir");
        let (config, local, pack) = (d.join("config"), d.join("local"), d.join("pack"));
        std::fs::create_dir_all(pack.join("ort")).unwrap();
        std::fs::create_dir_all(pack.join("cuda").join("bin")).unwrap();
        std::fs::write(pack.join(FILE), r#"{"ortDir": "ort", "cudaBin": "cuda/bin"}"#).unwrap();
        let vars = env(&[("LOCALAPPDATA", &local)]);
        // A fresh PC: only Browse's settings so far (the settings-only file).
        std::fs::create_dir_all(&config).unwrap();
        let models = d.join("models");
        std::fs::write(config.join(FILE), format!(r#"{{"modelsDir": {:?}, "idleSecs": 9}}"#, models.to_string_lossy())).unwrap();
        let rt = Runtime::locate_with(Some(&config), &vars, None);
        // Settings alone are not a runtime: no root and no DLL folders.
        assert_eq!((rt.source.clone(), rt.ort_dir.clone(), rt.root.clone()), (Source::Config(config.join(FILE)), None, None));
        assert_eq!(set_runtime_dir(&config, &rt, &pack).unwrap(), config.join(FILE));
        let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(config.join(FILE)).unwrap()).unwrap();
        assert_eq!(v["root"].as_str(), Some(pack.to_string_lossy().as_ref()));
        assert_eq!((v["ortDir"].as_str(), v["cudaBin"].as_str(), v["idleSecs"].as_u64()), (Some("ort"), Some("cuda/bin"), Some(9)));
        let rt = Runtime::locate_with(Some(&config), &vars, None);
        assert_eq!((rt.source.clone(), rt.root.clone()), (Source::Config(config.join(FILE)), Some(pack.clone())));
        assert_eq!(
            (rt.ort_dir.clone(), rt.cuda_bin.clone(), rt.models_dir.clone()),
            (Some(pack.join("ort")), Some(pack.join("cuda/bin")), Some(models.clone()))
        );
        // Choose models folder afterwards: the runtime stays.
        let other = d.join("other models");
        set_models_dir(&config, &rt, &other).unwrap();
        let rt = Runtime::locate_with(Some(&config), &vars, None);
        assert_eq!((rt.root.clone(), rt.models_dir.clone()), (Some(pack.clone()), Some(other.clone())));
        // An old runtime's absolute folders (what Browse wrote on another PC) go with it.
        let old = d.join("old");
        std::fs::write(
            config.join(FILE),
            serde_json::json!({"root": old, "ortDir": old.join("ort"), "cudaBin": old.join("cuda/bin"), "modelsDir": models, "extra": 1}).to_string(),
        )
        .unwrap();
        let bare = d.join("bare");
        std::fs::create_dir_all(bare.join("ort")).unwrap();
        set_runtime_dir(&config, &rt, &bare).unwrap();
        let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(config.join(FILE)).unwrap()).unwrap();
        assert_eq!((v.get("ortDir"), v.get("cudaBin"), v["extra"].as_u64()), (None, None, Some(1)), "{v}");
        let rt = Runtime::locate_with(Some(&config), &vars, None);
        assert_eq!(
            (rt.ort_dir.clone(), rt.cuda_bin.clone(), rt.models_dir.clone()),
            (Some(bare.join("ort")), Some(bare.join("cuda/bin")), Some(models.clone()))
        );
        // No file yet, a runtime found in local app data with its own models folder: kept.
        let fresh = d.join("fresh");
        let lrt = local.join("Hollistic").join("runtime");
        std::fs::create_dir_all(&lrt).unwrap();
        std::fs::write(lrt.join(FILE), format!(r#"{{"modelsDir": {:?}}}"#, models.to_string_lossy())).unwrap();
        let rt = Runtime::locate_with(Some(&fresh), &vars, None);
        assert_eq!(rt.source, Source::LocalAppData(lrt.join(FILE)));
        set_runtime_dir(&fresh, &rt, &pack).unwrap();
        let rt = Runtime::locate_with(Some(&fresh), &vars, None);
        assert_eq!((rt.root.clone(), rt.models_dir.clone()), (Some(pack.clone()), Some(models.clone())));
        // Refused: not a runtime, not a folder, an unreadable file (kept as it is).
        let empty = d.join("empty");
        std::fs::create_dir_all(&empty).unwrap();
        assert!(set_runtime_dir(&config, &rt, &empty).unwrap_err().contains("holds no AI runtime"));
        assert!(set_runtime_dir(&config, &rt, &d.join("nope")).unwrap_err().contains("is not a folder"));
        std::fs::write(config.join(FILE), "{ not json").unwrap();
        assert!(set_runtime_dir(&config, &rt, &pack).is_err());
        assert_eq!(std::fs::read_to_string(config.join(FILE)).unwrap(), "{ not json");
        let _ = std::fs::remove_dir_all(&d);
    }

    /// Choose runtime folder keeps a relative `modelsDir` /
    /// `frameWeightsDir` / `registry` pointing where it did (relative to the configuration folder
    /// or the old `root`, which changes now), and a file made now keeps the found runtime's settings.
    #[test]
    fn set_runtime_dir_keeps_relative_folders_and_the_found_settings() {
        let d = scratch("runtime-dir-rel");
        let (config, local, pack) = (d.join("config"), d.join("local"), d.join("pack"));
        std::fs::create_dir_all(pack.join("ort")).unwrap();
        std::fs::create_dir_all(&config).unwrap();
        let vars = env(&[("LOCALAPPDATA", &local)]);
        // A settings-only file with relative folders (beside the configuration folder).
        std::fs::write(config.join(FILE), r#"{"modelsDir": "models", "frameWeightsDir": "fw"}"#).unwrap();
        let rt = Runtime::locate_with(Some(&config), &vars, None);
        assert_eq!(rt.models_dir, Some(config.join("models")));
        set_runtime_dir(&config, &rt, &pack).unwrap();
        let rt = Runtime::locate_with(Some(&config), &vars, None);
        assert_eq!(
            (rt.root.clone(), rt.models_dir.clone(), rt.frame_weights_dir.clone()),
            (Some(pack.clone()), Some(config.join("models")), Some(config.join("fw")))
        );
        // A file with an old root: its relative folders were the old root's.
        let old = d.join("old");
        std::fs::write(config.join(FILE), serde_json::json!({"root": old, "modelsDir": "m", "registry": "extra.json"}).to_string()).unwrap();
        let rt = Runtime::locate_with(Some(&config), &vars, None);
        set_runtime_dir(&config, &rt, &pack).unwrap();
        let rt = Runtime::locate_with(Some(&config), &vars, None);
        assert_eq!((rt.root.clone(), rt.models_dir.clone(), rt.registry.clone()), (Some(pack.clone()), Some(old.join("m")), Some(old.join("extra.json"))));
        // No file yet: the runtime found in local app data brings its settings along.
        let lrt = local.join("Hollistic").join("runtime");
        std::fs::create_dir_all(&lrt).unwrap();
        std::fs::write(lrt.join(FILE), r#"{"idleSecs": 7, "vramBudget": 0.5, "weightsMirror": "https://mirror.example/"}"#).unwrap();
        let fresh = d.join("fresh");
        let rt = Runtime::locate_with(Some(&fresh), &vars, None);
        set_runtime_dir(&fresh, &rt, &pack).unwrap();
        let rt = Runtime::locate_with(Some(&fresh), &vars, None);
        assert_eq!(
            (rt.root.clone(), rt.idle_secs, rt.vram_budget.clone(), rt.weights_mirror.clone()),
            (Some(pack.clone()), 7, Some("0.5".to_string()), Some("https://mirror.example/".to_string()))
        );
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn lookup_order_config_env_exe_dir_local_app_data() {
        let d = scratch("order");
        let (config, envd, exe, local) = (d.join("config"), d.join("envrt"), d.join("exe"), d.join("local"));
        for p in [&config, &envd, &exe.join("runtime"), &local.join("Hollistic").join("runtime")] {
            std::fs::create_dir_all(p).unwrap();
        }
        std::fs::write(config.join(FILE), r#"{"root": "../cfgroot", "modelsDir": "m", "idleSecs": 7}"#).unwrap();
        let vars = env(&[("EFFECTCRAFT_RUNTIME", &envd), ("LOCALAPPDATA", &local)]);
        let rt = Runtime::locate_with(Some(&config), &vars, Some(&exe));
        assert_eq!(rt.source, Source::Config(config.join(FILE)));
        assert_eq!(rt.root, Some(config.join("../cfgroot")));
        assert_eq!(rt.models_dir, Some(config.join("../cfgroot").join("m")));
        assert_eq!(rt.idle_secs, 7);
        assert_eq!(rt.ort_dir, Some(config.join("../cfgroot").join("ort")));
        assert_eq!(rt.cuda_bin, Some(config.join("../cfgroot").join("cuda/bin")));
        assert_eq!(rt.logs_dir, local.join("Hollistic").join("logs"));
        // Hollistic: a portable copy (its config folder is `<exe>\HollisticData`) keeps the
        // worker's logs there.
        let portable = exe.join("HollisticData");
        std::fs::create_dir_all(&portable).unwrap();
        assert_eq!(Runtime::locate_with(Some(&portable), &vars, Some(&exe)).logs_dir, portable.join("Logs"));
        // No config file: the variable's folder (no runtime.json there: defaults).
        let other_config = d.join("noconfig");
        let rt = Runtime::locate_with(Some(&other_config), &vars, Some(&exe));
        assert_eq!(rt.source, Source::Env(envd.clone()));
        assert_eq!(rt.root, Some(envd.clone()));
        assert_eq!(rt.idle_secs, DEFAULT_IDLE_SECS);
        // A variable naming a runtime.json file.
        std::fs::write(envd.join(FILE), r#"{"cudaBin": "C:/cuda/bin", "weightsMirror": "https://example.invalid/w/"}"#).unwrap();
        let vars_file = env(&[("EFFECTCRAFT_RUNTIME", &envd.join(FILE)), ("LOCALAPPDATA", &local)]);
        let rt = Runtime::locate_with(None, &vars_file, Some(&exe));
        assert_eq!(rt.source, Source::Env(envd.join(FILE)));
        assert_eq!(rt.cuda_bin, Some(PathBuf::from("C:/cuda/bin")));
        assert_eq!(rt.weights_mirror.as_deref(), Some("https://example.invalid/w/"));
        // Next: the exe's folder, then local app data.
        let vars = env(&[("LOCALAPPDATA", &local)]);
        assert_eq!(Runtime::locate_with(None, &vars, Some(&exe)).source, Source::ExeDir(exe.join("runtime")));
        assert_eq!(Runtime::locate_with(None, &vars, None).source, Source::LocalAppData(local.join("Hollistic").join("runtime")));
        // Nothing: not set up, models from AI_MODELS_DIR.
        let none = d.join("none");
        let vars = env(&[("LOCALAPPDATA", &none), ("AI_MODELS_DIR", &d.join("models"))]);
        let rt = Runtime::locate_with(None, &vars, None);
        assert_eq!(rt.source, Source::None);
        assert_eq!(rt.root, None);
        assert_eq!(rt.models_dir, Some(d.join("models")));
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_bad_variable_or_file_is_reported_and_skipped() {
        let d = scratch("bad");
        let config = d.join("config");
        std::fs::create_dir_all(&config).unwrap();
        std::fs::write(config.join(FILE), "{not json").unwrap();
        let vars = env(&[("EFFECTCRAFT_RUNTIME", &d.join("missing")), ("LOCALAPPDATA", &d.join("none"))]);
        let rt = Runtime::locate_with(Some(&config), &vars, None);
        // The unreadable file still names the runtime folder (its own folder), with defaults.
        assert_eq!(rt.source, Source::Config(config.join(FILE)));
        assert!(rt.problems.iter().any(|p| p.contains(FILE)), "{:?}", rt.problems);
        let rt = Runtime::locate_with(None, &vars, None);
        assert_eq!(rt.source, Source::None);
        assert!(rt.problems.iter().any(|p| p.contains("EFFECTCRAFT_RUNTIME")), "{:?}", rt.problems);
        let _ = std::fs::remove_dir_all(&d);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn worker_commands() {
        let d = scratch("commands");
        let root = d.join("rt");
        for p in ["cuda/bin", "ort", "models"] {
            std::fs::create_dir_all(root.join(p)).unwrap();
        }
        std::fs::write(root.join(FILE), r#"{"modelsDir": "models", "idleSecs": 30, "registry": "extra.json", "vramBudget": 0.75}"#).unwrap();
        let vars = env(&[("EFFECTCRAFT_RUNTIME", &root), ("LOCALAPPDATA", &d.join("local"))]);
        let rt = Runtime::locate_with(None, &vars, None);
        let spec = rt.worker_command(Path::new("worker.exe"));
        let get = |k: &str| spec.env.iter().find(|(n, _)| n.eq_ignore_ascii_case(k)).map(|(_, v)| PathBuf::from(v));
        let path = get("PATH").unwrap();
        let first: Vec<PathBuf> = std::env::split_paths(path.as_os_str()).take(2).collect();
        assert_eq!(first, [root.join("cuda/bin"), root.join("ort")]);
        assert_eq!(get("EFFECTCRAFT_MODELS_DIR"), Some(root.join("models")));
        assert_eq!(get("EFFECTCRAFT_ORT_DIR"), Some(root.join("ort")));
        assert_eq!(get("EFFECTCRAFT_ML_IDLE_SECS"), Some(PathBuf::from("30")));
        // The extra registry, relative to the root.
        assert_eq!(get("EFFECTCRAFT_ML_REGISTRY"), Some(root.join("extra.json")));
        // The budget; a bad one is a problem, not passed on.
        assert_eq!(get("EFFECTCRAFT_VRAM_BUDGET"), Some(PathBuf::from("0.75")));
        std::fs::write(root.join(FILE), r#"{"vramBudget": "lots"}"#).unwrap();
        let bad = Runtime::locate_with(None, &vars, None);
        assert_eq!(bad.vram_budget, None);
        assert!(bad.problems.iter().any(|p| p.contains("vramBudget")), "{:?}", bad.problems);
        assert!(!bad.worker_command(Path::new("worker.exe")).env.iter().any(|(k, _)| k == "EFFECTCRAFT_VRAM_BUDGET"));
        assert_eq!(spec.protocol, Some(effectcraft_ml_protocol::PROTOCOL));
        assert!(spec.log.ends_with("ml-worker.stderr.log"));
        let _ = std::fs::remove_dir_all(&d);
    }

    /// The report says where a CUDA DLL really loads from when it isn't the
    /// runtime's copy.
    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn the_report_names_cuda_dlls_found_outside_the_runtime() {
        let mut r = Runtime::default().check();
        r.cuda_bin = Some(PathBuf::from("C:/rt/cuda/bin"));
        r.cuda_dlls = vec![("a.dll".into(), true), ("b.dll".into(), false), ("c.dll".into(), true), ("d.dll".into(), false)];
        r.cuda_resolved = vec![
            ("a.dll".into(), Some(PathBuf::from("C:/rt/cuda/bin/a.dll"))),
            ("b.dll".into(), Some(PathBuf::from("C:/Windows/System32/b.dll"))),
            ("c.dll".into(), Some(PathBuf::from("C:/app/c.dll"))),
            ("d.dll".into(), None),
        ];
        let lines = r.lines();
        let line = |n: &str| lines.iter().find(|l| l.starts_with(&format!("CUDA {n}:"))).cloned().unwrap_or_default();
        assert_eq!(line("a.dll"), "CUDA a.dll: ok");
        assert!(line("b.dll").contains("not in the runtime's CUDA folder") && line("b.dll").contains("System32"), "{lines:?}");
        assert!(line("c.dll").contains("would load") && line("c.dll").contains("first"), "{lines:?}");
        assert_eq!(line("d.dll"), "CUDA d.dll: missing");
    }

    /// Installed interpolation models are found in either frame weights folder.
    #[test]
    fn installed_interp_models_are_found_in_both_folders() {
        let d = scratch("interp-models");
        let rt = Runtime { frame_weights_dir: Some(d.join("theirs")), models_dir: Some(d.join("models")), ..Runtime::default() };
        assert!(interp_models_installed(&rt).is_empty());
        let put = |dir: PathBuf, m: &str| {
            std::fs::create_dir_all(dir.join(m)).unwrap();
            std::fs::write(dir.join(m).join(format!("{m}-fp16.onnx")), b"x").unwrap();
        };
        put(d.join("models").join("frame-weights"), "rife4.22");
        // Only the float32 export: not listed (the default precision is float16).
        std::fs::create_dir_all(d.join("theirs").join("rife4.25")).unwrap();
        std::fs::write(d.join("theirs").join("rife4.25").join("rife4.25-fp32.onnx"), b"x").unwrap();
        assert_eq!(interp_models_installed(&rt), ["rife4.22"]);
        // A model of the other folder; a deleted version's export (4.6) is not a model.
        put(d.join("theirs"), "rife4.25");
        put(d.join("theirs"), "rife4.6");
        assert_eq!(interp_models_installed(&rt), ["rife4.22", "rife4.25"]);
        assert!(interp_models_installed(&Runtime::default()).is_empty());
        // GMFSS Fortuna's graphs are no model any more.
        std::fs::create_dir_all(d.join("theirs").join("gmfss-union")).unwrap();
        std::fs::write(d.join("theirs").join("gmfss-union").join("gmfss-union-fp16.onnx"), b"x").unwrap();
        assert_eq!(interp_models_installed(&rt), ["rife4.22", "rife4.25"]);
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn missing_dll_messages_name_the_files() {
        assert_eq!(
            missing_message(&["cublas64_13.dll".into()]),
            "AI runtime: CUDA DLLs missing (cublas64_13.dll): copy them into the runtime folder's cuda\\bin"
        );
        assert_eq!(missing_message(&["foo.dll".into()]), "AI runtime: DLLs missing (foo.dll): copy them into the runtime folder's ort");
    }

    /// A fresh PC (no runtime folder, the worker's CUDA DLLs missing) is told
    /// where a runtime folder goes; with a runtime folder the message is unchanged.
    #[test]
    fn the_summary_without_a_runtime_folder_says_where_one_goes() {
        let missing = vec!["cublas64_13.dll".to_string(), "curand64_10.dll".to_string()];
        let mut r = RuntimeReport {
            source: Source::None,
            root: None,
            worker: Ok(PathBuf::from("w.exe")),
            missing_dlls: missing.clone(),
            ort_missing: vec![],
            cpu_only: vec![],
            cuda_dlls: vec![],
            cuda_resolved: vec![],
            cuda_bin: None,
            ort: None,
            models_dir: None,
            frame_weights_dir: None,
            problems: vec![],
            device: None,
            versions: None,
        };
        assert_eq!(
            r.summary(),
            "AI runtime: not set up (DLLs missing: cublas64_13.dll, curand64_10.dll): copy an AI runtime folder to %LOCALAPPDATA%\\Hollistic\\runtime and restart Hollistic"
        );
        r.root = Some(PathBuf::from("rt"));
        assert_eq!(r.summary(), missing_message(&missing));
    }

    /// ONNX Runtime's missing VC++ runtime has its own line and leads the summary
    /// once the worker itself can start; other DLLs it lacks get a line of their own.
    #[test]
    fn a_missing_vcpp_runtime_is_named_as_such() {
        let mut r = RuntimeReport {
            source: Source::None,
            root: Some(PathBuf::from("rt")),
            worker: Ok(PathBuf::from("w.exe")),
            missing_dlls: vec![],
            ort_missing: vec!["cudnn64_9.dll".into(), "MSVCP140.dll".into(), "vcruntime140_1.dll".into()],
            cpu_only: vec![],
            cuda_dlls: vec![],
            cuda_resolved: vec![],
            cuda_bin: None,
            ort: None,
            models_dir: None,
            frame_weights_dir: None,
            problems: vec![],
            device: Some("cuda:Test".into()),
            versions: None,
        };
        assert!(r.ok(), "the worker still starts");
        assert_eq!(r.summary(), "AI runtime: ONNX Runtime can't load: the Microsoft Visual C++ runtime is missing");
        let lines = r.lines();
        assert!(
            lines.iter().any(|l| l.starts_with("Microsoft Visual C++ runtime missing: MSVCP140.dll, vcruntime140_1.dll (ONNX Runtime needs it)")),
            "{lines:?}"
        );
        assert!(lines.iter().any(|l| l == "ONNX Runtime DLLs missing (cudnn64_9.dll): copy them into the runtime folder's cuda\\bin"), "{lines:?}");
        // The worker's own missing DLLs still come first.
        r.missing_dlls = vec!["cublas64_13.dll".into()];
        assert_eq!(r.summary(), missing_message(&r.missing_dlls));
        r.missing_dlls.clear();
        r.ort_missing.retain(|d| !is_vcpp(d));
        assert_eq!((r.summary(), r.vcpp_line()), ("AI runtime: ready (cuda:Test)".to_string(), None));
        assert!(is_vcpp("concrt140.dll") && !is_vcpp("msvcrt.dll") && !is_vcpp("vcomp140.dll"));
    }

    /// The worker-only CUDA devices: set and non-empty, or nothing.
    #[test]
    fn the_workers_own_cuda_devices_come_from_their_variable() {
        assert_eq!(worker_visible_devices(None), None);
        assert_eq!(worker_visible_devices(Some(OsString::new())), None);
        assert_eq!(worker_visible_devices(Some(OsString::from("GPU-1234"))), Some(OsString::from("GPU-1234")));
        assert_eq!(WORKER_DEVICES_VAR, "EFFECTCRAFT_ML_CUDA_VISIBLE_DEVICES");
    }
}
