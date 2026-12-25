//! `effectcraft-regress runtime [--check | --sync] [...]`: creates, updates and checks
//! the AI runtime (the folder of DLLs the ML worker needs besides Hollistic itself). The old
//! `setup-runtime.ps1` is now a launcher for this.
//!
//! * `<root>\ort` holds `onnxruntime*.dll`, `<root>\cuda\bin` the CUDA / cuDNN DLLs; both come from
//!   pinned PyPI wheels (zip files). `--sync` downloads a wheel (the system `curl`, as the model
//!   downloader does), checks its SHA-256 against the pins below, extracts the DLLs and deletes
//!   the wheel. A folder that already holds every DLL and has no `dlls.json` is adopted as it is.
//! * `<config dir>\runtime.json` (default `%APPDATA%\Hollistic`) tells Hollistic where the
//!   runtime and the model weights are; a sync keeps the user's other keys and never moves weights.
//! * `--check` is read-only: a PASS / FAIL table and an exit code (1 on a FAIL).
//! * A sync changes nothing while Hollistic runs, when the process list can't be read, or when
//!   `runtime.json` exists and can't be read (it may hold the user's folders).
//! * `<root>\python`, `env`, `tools` (left by the script in earlier versions) are only reported, never read
//!   or deleted.
//!
//! Everything that touches the network, the process list, the registry or the worker goes through
//! [`Deps`], so the tests use temp folders and fixtures only.

//!
//! The check itself (its rows, the ORT provider's import walk, the LoadLibrary probe
//! and the worker's `hello`) lives in `effectcraft_aibridge::setup`, shared with the app's system
//! check; this module keeps `--sync`, `--pack` and the command line.

use std::collections::{BTreeSet, HashSet};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};

use serde_json::{Value, json};

use crate::proc;
use crate::prune;
use crate::runtime_wheel;

pub use effectcraft_aibridge::setup::{
    Config, DEFAULT_WORKER_IMPORTS, Hello, ImportRow, Kind, ORT_CUDA_RUNTIME, ORT_DLLS, PINS, Pin, Probes, Report, Row, ask_worker, dir_size, dlls_in,
    file_sha256, format_size, hidden, imports_table, json_str, parse_hello, pin_text, probe_loads, read_marker, read_runtime_json, same_path, table,
};

// `--pack DIR`: a portable copy of the runtime for a PC without the repo.
mod pack;
pub use pack::{Packed, VCPP_DLLS, pack, readme};

pub const USAGE: &str = "usage: effectcraft-regress runtime [--check | --sync | --pack DIR] [--root DIR] [--config-dir DIR] [--repo DIR] [--worker-exe EXE] [--models-dir DIR] [--frame-weights-dir DIR] [--weights-mirror URL]";
// And the sm_75 build of the worker (it uses the runtime's DLLs too).
const APP_PROCESSES: [&str; 3] = ["effectcraft.exe", "effectcraft-ml-worker.exe", "effectcraft-ml-worker-sm75.exe"];

/// The defaults of the old script: `<project>\runtime`, `<project>\effectcraft`, `%APPDATA%\Hollistic`.
pub fn here() -> Config {
    let appdata = std::env::var_os("APPDATA").map(PathBuf::from);
    Config::with_env(prune::project_dir().join("runtime"), appdata.unwrap_or_default().join("Hollistic"), proc::root())
}

/// Network access: the PyPI metadata and the wheels.
pub trait Fetcher {
    fn text(&self, url: &str) -> Result<String, String>;
    fn file(&self, url: &str, dest: &Path) -> Result<(), String>;
}

/// The system `curl` (Windows 10+ ships it); the options are the model downloader's (`-q`, a
/// stall limit, http(s) only) with https only.
pub struct Curl;

const CURL_ARGS: [&str; 15] = [
    "-q",
    "-g",
    "-fsSL",
    "--retry",
    "2",
    "--connect-timeout",
    "20",
    "--speed-limit",
    "1024",
    "--speed-time",
    "60",
    "--proto",
    "=https",
    "--proto-redir",
    "=https",
];

fn curl_cmd(url: &str, out: Option<&Path>) -> Command {
    let mut c = Command::new("curl");
    c.args(CURL_ARGS);
    if let Some(o) = out {
        c.arg("-o").arg(o);
    }
    c.arg(url).stdin(Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        c.creation_flags(0x0800_0000);
    }
    c
}

impl Fetcher for Curl {
    fn text(&self, url: &str) -> Result<String, String> {
        let out = curl_cmd(url, None).stderr(Stdio::piped()).output().map_err(|e| format!("downloading needs curl ({e})"))?;
        if !out.status.success() {
            return Err(format!("curl {url}: {}", String::from_utf8_lossy(&out.stderr).trim()));
        }
        Ok(String::from_utf8_lossy(&out.stdout).into_owned())
    }
    fn file(&self, url: &str, dest: &Path) -> Result<(), String> {
        let out = curl_cmd(url, Some(dest)).stderr(Stdio::piped()).output().map_err(|e| format!("downloading needs curl ({e})"))?;
        if !out.status.success() {
            let _ = std::fs::remove_file(dest);
            return Err(format!("curl {url}: {}", String::from_utf8_lossy(&out.stderr).trim()));
        }
        Ok(())
    }
}

pub struct Deps<'a> {
    pub fetcher: &'a dyn Fetcher,
    /// Names of Hollistic processes that run now; an error when the process list can't be read
    /// (`--sync` then refuses: it can't know that the DLLs are free).
    pub running: &'a dyn Fn() -> Result<Vec<String>, String>,
    /// `AI_MODELS_DIR` in the user or machine environment (the process one is read directly).
    pub env_models_dir: &'a dyn Fn() -> Option<String>,
    /// LoadLibrary every DLL with the given PATH folders only: (file name, error) of those that fail.
    pub probe: &'a dyn Fn(&Config, &[PathBuf], &[PathBuf]) -> Result<Vec<(String, String)>, String>,
    /// Start the worker (exe, ort dir, PATH folders) and ask it who it is.
    pub hello: &'a dyn Fn(&Config, &Path, &[PathBuf]) -> Option<(Option<Hello>, i32, String)>,
}

// ---------------------------------------------------------------------------------------------
// small helpers
// ---------------------------------------------------------------------------------------------

fn now_text() -> String {
    let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs() as i64);
    chrono::DateTime::from_timestamp(secs, 0).map(|t| t.format("%Y-%m-%dT%H:%M:%S").to_string()).unwrap_or_default()
}

/// Append to `setup.log` (when `logs\` exists) and print.
fn log(cfg: &Config, level: &str, msg: &str) {
    if cfg.logs().is_dir()
        && let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(cfg.logs().join("setup.log"))
    {
        let _ = writeln!(f, "{} {:<5} {msg}", now_text().replace('T', " "), level);
    }
    if level == "WARN" {
        println!("warning: {msg}");
    } else {
        println!("{msg}");
    }
}

/// Write through a temp name in the same folder, so a crash never leaves a cut file.
fn write_atomic(p: &Path, text: &str) -> Result<(), String> {
    let mut tmp = p.as_os_str().to_owned();
    tmp.push(".tmp");
    let tmp = PathBuf::from(tmp);
    std::fs::write(&tmp, text).map_err(|e| format!("{}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, p).map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        format!("{}: {e}", p.display())
    })
}

fn write_marker(cfg: &Config, adopted: bool) -> Result<(), String> {
    let v = json!({"pins": pin_text(&cfg.pins), "adopted": adopted, "at": now_text()});
    let text = serde_json::to_string_pretty(&v).map_err(|e| e.to_string())? + "\n";
    write_atomic(&cfg.marker(), &text)
}

/// Every DLL a folder needs to count as complete.
fn dlls_present(cfg: &Config) -> bool {
    ORT_DLLS.iter().all(|n| cfg.ort().join(n).exists()) && DEFAULT_WORKER_IMPORTS.iter().chain(ORT_CUDA_RUNTIME.iter()).all(|n| cfg.cuda_bin().join(n).exists())
}

// ---------------------------------------------------------------------------------------------
// --sync
// ---------------------------------------------------------------------------------------------

/// The Windows x64 wheel of a pin on PyPI: the one whose digest is among the pin's hashes (the cp311
/// one when there are several), served from files.pythonhosted.org. (url, file name, sha256).
fn find_wheel(f: &dyn Fetcher, pin: &Pin) -> Result<(String, String, String), String> {
    let meta = f.text(&format!("https://pypi.org/pypi/{}/{}/json", pin.name, pin.version))?;
    let v: Value = serde_json::from_str(&meta).map_err(|e| format!("{} {}: PyPI answered with no JSON ({e})", pin.name, pin.version))?;
    let mut cands = Vec::new();
    for u in v.get("urls").and_then(Value::as_array).map(Vec::as_slice).unwrap_or(&[]) {
        let s = |k: &str| u.get(k).and_then(Value::as_str).unwrap_or("");
        let digest = u.pointer("/digests/sha256").and_then(Value::as_str).unwrap_or("").to_lowercase();
        let url = s("url");
        if s("packagetype") == "bdist_wheel"
            && s("filename").contains("win_amd64")
            && pin.hashes.contains(&digest.as_str())
            && url.starts_with("https://files.pythonhosted.org/")
            // The name becomes a path in downloads\: a plain file name only.
            && runtime_wheel::leaf_of(s("filename")) == s("filename")
        {
            cands.push((url.to_string(), s("filename").to_string(), digest));
        }
    }
    let pick = cands.iter().find(|c| c.1.contains("-cp311-")).or(cands.first()).cloned();
    pick.ok_or_else(|| format!("{} {}: PyPI lists no Windows x64 wheel with a pinned SHA-256", pin.name, pin.version))
}

fn expand_wheel(cfg: &Config, pin: &Pin, wheel: &Path) -> Result<Vec<String>, String> {
    let (ort, cuda) = (cfg.ort(), cfg.cuda_bin());
    let kind = pin.kind;
    runtime_wheel::extract_dlls(wheel, &|name| {
        let leaf = runtime_wheel::leaf_of(name);
        match kind {
            Kind::Ort => (name.starts_with("onnxruntime/capi/") && ORT_DLLS.iter().any(|d| d.eq_ignore_ascii_case(leaf))).then(|| ort.join(leaf)),
            Kind::Cuda => name.contains("/bin/").then(|| cuda.join(leaf)),
        }
    })
}

fn sync_dlls(cfg: &Config, deps: &Deps) -> Result<(), String> {
    let want = pin_text(&cfg.pins);
    let marker = read_marker(cfg);
    let complete = dlls_present(cfg);
    if complete && marker.as_ref().and_then(|m| m.get("pins")).and_then(Value::as_str) == Some(want.as_str()) {
        log(cfg, "INFO", "  the DLLs match the pins in dlls.json: nothing to download");
        return Ok(());
    }
    if marker.is_none() && complete {
        write_marker(cfg, true)?;
        log(cfg, "INFO", "  ort and cuda\\bin already hold the DLLs (made by the earlier script): adopted, recorded in dlls.json");
        return Ok(());
    }
    let dl = cfg.root.join("downloads");
    std::fs::create_dir_all(&dl).map_err(|e| format!("{}: {e}", dl.display()))?;
    let mut wanted: HashSet<String> = HashSet::new();
    for pin in &cfg.pins {
        let (url, file_name, sha) = find_wheel(deps.fetcher, pin)?;
        let file = dl.join(&file_name);
        log(cfg, "INFO", &format!("  {} {}: downloading {file_name}", pin.name, pin.version));
        deps.fetcher.file(&url, &file)?;
        let actual = file_sha256(&file)?;
        if actual != sha || !pin.hashes.contains(&actual.as_str()) {
            let _ = std::fs::remove_file(&file);
            return Err(format!("{file_name}: SHA-256 {actual} is not the one this tool pins"));
        }
        let written = expand_wheel(cfg, pin, &file);
        let _ = std::fs::remove_file(&file);
        for n in written? {
            wanted.insert(n.to_lowercase());
        }
    }
    // The wheels themselves must have provided them, not the older copies in the
    // folder: otherwise the stale sweep below would remove DLLs nothing replaced (and dlls.json would say all is well).
    let lacking: Vec<&str> =
        ORT_DLLS.iter().chain(DEFAULT_WORKER_IMPORTS.iter()).chain(ORT_CUDA_RUNTIME.iter()).copied().filter(|n| !wanted.contains(&n.to_lowercase())).collect();
    if !lacking.is_empty() || !dlls_present(cfg) {
        return Err(format!("the wheels did not provide every DLL the worker needs (missing: {}); nothing was removed", lacking.join(", ")));
    }
    for p in dlls_in(&cfg.cuda_bin()) {
        let name = p.file_name().map(|n| n.to_string_lossy().to_lowercase()).unwrap_or_default();
        if !wanted.contains(&name) {
            std::fs::remove_file(&p).map_err(|e| format!("cannot remove the stale {}: {e}", p.display()))?;
            log(cfg, "INFO", &format!("  removed stale {name}"));
        }
    }
    write_marker(cfg, false)?;
    let _ = std::fs::remove_dir(&dl);
    log(cfg, "INFO", &format!("  {} DLLs in cuda\\bin, {} in ort", dlls_in(&cfg.cuda_bin()).len(), ORT_DLLS.len()));
    Ok(())
}

/// An existing frame engine install in `%APPDATA%` (a folder with `python.exe` and `src\interpolate`),
/// found by its layout, not by name: its `weights` folder. Read in place, never modified.
fn find_frame_weights(appdata: &Path) -> Option<PathBuf> {
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(appdata).ok()?.flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect();
    dirs.sort_by_key(|p| p.file_name().map(|n| n.to_string_lossy().to_lowercase()));
    dirs.into_iter()
        .find(|d| d.join("python.exe").exists() && d.join("src").join("interpolate").exists() && d.join("weights").exists())
        .map(|d| d.join("weights"))
}

/// Create or update the runtime, then the caller checks it.
pub fn sync(cfg: &Config, deps: &Deps) -> Result<(), String> {
    let running: Vec<String> = (deps.running)().map_err(|e| format!("cannot tell whether Hollistic is running, so nothing was changed: {e}"))?;
    if !running.is_empty() {
        return Err(format!("Hollistic is running ({}): close it before --sync (the runtime's DLLs are in use)", running.join(", ")));
    }
    // Before anything is changed or downloaded.
    if !cfg.config_dir.is_absolute() {
        return Err(format!("the config folder '{}' is not a full path (is %APPDATA% set?): nothing was changed", cfg.config_dir.display()));
    }
    let mut json = read_runtime_json(cfg)?;
    for d in [&cfg.root, &cfg.logs(), &cfg.ort(), &cfg.cuda_bin(), &cfg.config_dir] {
        std::fs::create_dir_all(d).map_err(|e| format!("{}: {e}", d.display()))?;
    }
    log(cfg, "INFO", &format!("==== runtime --sync {}  root={}", now_text(), cfg.root.display()));
    log(cfg, "INFO", "==> ONNX Runtime and CUDA / cuDNN DLLs (ort, cuda\\bin)");
    sync_dlls(cfg, deps)?;

    log(cfg, "INFO", &format!("==> {}", cfg.runtime_json().display()));
    json.insert("root".into(), json!(cfg.root.to_string_lossy()));
    json.insert("ortDir".into(), json!("ort"));
    json.insert("cudaBin".into(), json!("cuda/bin"));
    for (k, given) in [("modelsDir", &cfg.models_dir), ("frameWeightsDir", &cfg.frame_weights_dir), ("weightsMirror", &cfg.weights_mirror)] {
        if let Some(v) = given.as_ref().filter(|v| !v.is_empty()) {
            json.insert(k.into(), json!(v));
        }
    }
    if json_str(&json, "modelsDir").is_empty() {
        let m = std::env::var("AI_MODELS_DIR").ok().filter(|v| !v.is_empty()).or_else(|| (deps.env_models_dir)());
        if let Some(m) = m {
            json.insert("modelsDir".into(), json!(m));
        }
    }
    if json_str(&json, "frameWeightsDir").is_empty()
        && let Some(w) = cfg.appdata.as_deref().and_then(find_frame_weights)
    {
        json.insert("frameWeightsDir".into(), json!(w.to_string_lossy()));
    }
    let text = serde_json::to_string_pretty(&Value::Object(json.clone())).map_err(|e| e.to_string())? + "\n";
    write_atomic(&cfg.runtime_json(), &text)?;
    for (k, v) in &json {
        let shown = v.as_str().map_or_else(|| v.to_string(), str::to_string);
        log(cfg, "INFO", &format!("  {k} = {shown}"));
    }
    log(cfg, "INFO", &format!("==> runtime folder: {} (apparent size; the DLL copies are hard links)", format_size(dir_size(&cfg.root))));
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// --check (the rows are `effectcraft_aibridge::setup::check`'s)
// ---------------------------------------------------------------------------------------------

/// Run every check; prints nothing.
pub fn check(cfg: &Config, deps: &Deps) -> Report {
    effectcraft_aibridge::setup::check(cfg, &Probes { probe: deps.probe, hello: deps.hello })
}

/// Run the check, print the table (and `setup.log` gets a copy); `true` when nothing FAILs.
pub fn run_check(cfg: &Config, deps: &Deps) -> bool {
    let rep = check(cfg, deps);
    let text = table(&rep.rows);
    println!("\n{text}");
    if cfg.logs().is_dir()
        && let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(cfg.logs().join("setup.log"))
    {
        let _ = write!(f, "---- check {}\r\n{text}\r\n", now_text());
    }
    let fails = rep.fails();
    if fails == 0 {
        println!("AI runtime: PASS");
    } else {
        println!("AI runtime: FAIL ({fails} problem{}); run setup-runtime.ps1 -Sync", if fails == 1 { "" } else { "s" });
    }
    if let Some(p) = &rep.provider_imports {
        println!("onnxruntime_providers_cuda.dll imports (followed through the runtime folders):\n\n{}", imports_table(p));
    }
    fails == 0
}

/// `--pack DIR`: the pack, then what it wrote (the README's driver line names this
/// PC's NVIDIA driver, read the way the GPU tier stamps it).
pub fn run_pack(cfg: &Config, dest: &Path) -> bool {
    let driver = crate::machine::Machine::detect().driver;
    match pack(cfg, dest, driver.as_deref()) {
        Ok(p) => {
            println!("packed {} files ({}) from {} into {}", p.files, format_size(p.bytes), cfg.root.display(), dest.display());
            println!("on the other PC: copy it to %LOCALAPPDATA%\\Hollistic\\runtime, or choose it in Help > AI Add-ons > Details for experts (README.txt)");
            true
        }
        Err(e) => {
            eprintln!("{e}");
            false
        }
    }
}

/// `--sync` then the check.
pub fn run_sync(cfg: &Config, deps: &Deps) -> bool {
    match sync(cfg, deps) {
        Ok(()) => run_check(cfg, deps),
        Err(e) => {
            log(cfg, "ERROR", &e);
            false
        }
    }
}

// ---------------------------------------------------------------------------------------------
// the real Deps: processes and the registry (the probe and the hello: effectcraft_aibridge::setup)
// ---------------------------------------------------------------------------------------------

/// Which of `names` (lower case, with `.exe`) a `tasklist /FO CSV /NH` output
/// holds, without `.exe`. An output with no process row is an error: a list that says nothing must
/// not read as "nothing runs".
pub fn parse_tasklist(text: &str, names: &[&str]) -> Result<Vec<String>, String> {
    let mut found: BTreeSet<String> = BTreeSet::new();
    let mut rows = 0;
    for line in text.lines().filter(|l| l.starts_with('"')) {
        rows += 1;
        let name = line.trim_start_matches('"').split('"').next().unwrap_or("").to_lowercase();
        if names.contains(&name.as_str()) {
            found.insert(name.trim_end_matches(".exe").to_string());
        }
    }
    if rows == 0 {
        return Err("tasklist listed no processes".into());
    }
    Ok(found.into_iter().collect())
}

/// Which of `names` run now (the real `tasklist`); an error when it fails.
pub fn running_named(names: &[&str]) -> Result<Vec<String>, String> {
    let mut c = hidden(Command::new("tasklist"));
    c.args(["/FO", "CSV", "/NH"]);
    let text = proc::capture(c).ok_or("tasklist failed")?;
    parse_tasklist(&text, names)
}

/// Names (without `.exe`) of the Hollistic processes that run now.
pub fn running_processes() -> Result<Vec<String>, String> {
    running_named(&APP_PROCESSES)
}

/// `AI_MODELS_DIR` from the user's, then the machine's, environment (registry, through `reg query`).
fn registry_models_dir() -> Option<String> {
    for key in ["HKCU\\Environment", "HKLM\\SYSTEM\\CurrentControlSet\\Control\\Session Manager\\Environment"] {
        let mut c = hidden(Command::new("reg"));
        c.args(["query", key, "/v", "AI_MODELS_DIR"]);
        let Some(out) = proc::capture(c) else { continue };
        for line in out.lines() {
            let t = line.trim();
            if let Some(rest) = t.strip_prefix("AI_MODELS_DIR") {
                let v = rest.trim_start();
                let v = v.strip_prefix("REG_EXPAND_SZ").or_else(|| v.strip_prefix("REG_SZ")).unwrap_or(v).trim();
                if !v.is_empty() {
                    return Some(v.to_string());
                }
            }
        }
    }
    None
}

/// Run `f` with the real dependencies.
pub fn with_real<R>(f: impl FnOnce(&Deps) -> R) -> R {
    f(&Deps { fetcher: &Curl, running: &running_processes, env_models_dir: &registry_models_dir, probe: &probe_loads, hello: &ask_worker })
}

// ---------------------------------------------------------------------------------------------
// the command line
// ---------------------------------------------------------------------------------------------

#[derive(Debug, PartialEq, Eq)]
pub enum Mode {
    Check,
    Sync,
    /// `--pack DIR` (a full path).
    Pack(PathBuf),
}

fn full_path(p: &str) -> Result<PathBuf, String> {
    std::path::absolute(p).map_err(|e| format!("'{p}': {e}"))
}

/// Parse `args` over `cfg` (the defaults). `--check` is the default.
pub fn parse(args: &[String], mut cfg: Config) -> Result<(Mode, Config), String> {
    let mut mode = Mode::Check;
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        let mut value = || {
            i += 1;
            args.get(i).cloned().ok_or_else(|| format!("{a} needs a value\n{USAGE}"))
        };
        match a {
            "--check" => mode = Mode::Check,
            "--sync" => mode = Mode::Sync,
            "--pack" => mode = Mode::Pack(full_path(&value()?)?),
            // Full paths, as the script made them (`root` goes into runtime.json).
            "--root" => cfg.root = full_path(&value()?)?,
            "--config-dir" => cfg.config_dir = full_path(&value()?)?,
            "--repo" => cfg.repo = full_path(&value()?)?,
            "--worker-exe" => cfg.worker_exe = Some(PathBuf::from(value()?)),
            "--models-dir" => cfg.models_dir = Some(value()?),
            "--frame-weights-dir" => cfg.frame_weights_dir = Some(value()?),
            "--weights-mirror" => cfg.weights_mirror = Some(value()?),
            _ => return Err(format!("unknown argument {a}\n{USAGE}")),
        }
        i += 1;
    }
    Ok((mode, cfg))
}

pub fn runtime_cmd_main(args: &[String]) -> ExitCode {
    let (mode, cfg) = match parse(args, here()) {
        Ok(x) => x,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::from(2);
        }
    };
    let ok = with_real(|deps| match &mode {
        Mode::Check => run_check(&cfg, deps),
        Mode::Sync => run_sync(&cfg, deps),
        Mode::Pack(dest) => run_pack(&cfg, dest),
    });
    if ok { ExitCode::SUCCESS } else { ExitCode::from(1) }
}

#[cfg(test)]
mod tests;
