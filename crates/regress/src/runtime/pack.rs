//! `effectcraft-regress runtime --pack <dir>` (the offline route to a PC without
//! the repo): a portable copy of this PC's AI runtime. `<dir>\ort` and `<dir>\cuda\bin` get the
//! runtime's DLLs, `ort` also app-local copies of the Microsoft Visual C++ runtime ONNX Runtime
//! imports, from this PC's System32 (a copy, never a download or an install). `runtime.json`
//! holds relative keys only (no `root`, no `modelsDir`: the other PC's folders are its own),
//! `dlls.json` every file's SHA-256 and the pins, `README.txt` where the folder goes.
//!
//! Never packed: `python`, `env`, `tools` (they stay the user's), `logs`, anything from `%APPDATA%`
//! (an existing frame engine install found there is another program's) and this PC's
//! `runtime.json` (absolute paths that would hide the other PC's runtime).

use std::path::{Path, PathBuf};

use serde_json::{Map, Value, json};

use super::{Config, dlls_in, dlls_present, file_sha256, now_text, pin_text, read_marker, write_atomic};

/// The VC++ runtime DLLs ONNX Runtime's DLLs import (`onnxruntime.dll`: MSVCP140, VCRUNTIME140,
/// VCRUNTIME140_1; the CUDA provider also MSVCP140_1).
pub const VCPP_DLLS: [&str; 4] = ["msvcp140.dll", "msvcp140_1.dll", "vcruntime140.dll", "vcruntime140_1.dll"];

/// What a pack wrote.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Packed {
    pub files: usize,
    pub bytes: u64,
}

/// Write the pack into `dest` (a new or empty folder); `driver`: this PC's NVIDIA driver version,
/// for the README's driver line. Nothing is written when the runtime lacks a DLL, a VC++ DLL is
/// not in System32, or `dest` holds anything.
pub fn pack(cfg: &Config, dest: &Path, driver: Option<&str>) -> Result<Packed, String> {
    if !dlls_present(cfg) {
        return Err(format!("{} lacks some of the DLLs the worker needs: run --sync first; nothing was written", cfg.root.display()));
    }
    let system32 = cfg.system_root.join("System32");
    let vcpp: Vec<PathBuf> = VCPP_DLLS.iter().map(|n| system32.join(n)).collect();
    let lacking: Vec<&str> = VCPP_DLLS.iter().zip(&vcpp).filter(|(_, p)| !p.is_file()).map(|(n, _)| *n).collect();
    if !lacking.is_empty() {
        return Err(format!("{} lacks the Microsoft Visual C++ runtime ({}): nothing was written", system32.display(), lacking.join(", ")));
    }
    // Never into the runtime folder it copies (only --sync writes there).
    let lower = |p: &Path| PathBuf::from(std::path::absolute(p).unwrap_or_else(|_| p.to_path_buf()).to_string_lossy().to_lowercase());
    if lower(dest).starts_with(lower(&cfg.root)) {
        return Err(format!("{} is inside the runtime folder {}: pack into a folder outside it; nothing was written", dest.display(), cfg.root.display()));
    }
    if dest.exists() {
        let empty = std::fs::read_dir(dest).map_err(|e| format!("{}: {e}", dest.display()))?.next().is_none();
        if !empty {
            return Err(format!("{} is not empty: pack into a new or empty folder; nothing was written", dest.display()));
        }
    }
    let (ort, cuda) = (dest.join("ort"), dest.join("cuda").join("bin"));
    for d in [&ort, &cuda] {
        std::fs::create_dir_all(d).map_err(|e| format!("{}: {e}", d.display()))?;
    }
    let mut sources: Vec<(PathBuf, PathBuf, String)> = Vec::new();
    for (from_dir, to_dir, rel) in [(cfg.ort(), &ort, "ort"), (cfg.cuda_bin(), &cuda, "cuda/bin")] {
        for p in dlls_in(&from_dir) {
            let name = p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
            sources.push((p, to_dir.join(&name), format!("{rel}/{name}")));
        }
    }
    for p in &vcpp {
        let name = p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        sources.push((p.clone(), ort.join(&name), format!("ort/{name}")));
    }
    let mut files = Map::new();
    let mut bytes = 0u64;
    for (from, to, rel) in &sources {
        bytes += std::fs::copy(from, to).map_err(|e| format!("copying {} to {}: {e}", from.display(), to.display()))?;
        files.insert(rel.clone(), json!(file_sha256(to)?));
    }
    let rj = json!({"ortDir": "ort", "cudaBin": "cuda/bin"});
    write_atomic(&dest.join("runtime.json"), &(pretty(&rj)? + "\n"))?;
    // The pins the source folder records (a folder made before dlls.json is adopted, as --sync does).
    let marker = read_marker(cfg);
    let pins = marker.as_ref().and_then(|m| m.get("pins")).and_then(Value::as_str).map_or_else(|| pin_text(&cfg.pins), str::to_string);
    let adopted = marker.as_ref().is_none_or(|m| m.get("adopted").and_then(Value::as_bool) == Some(true));
    let at = now_text();
    let dlls = json!({
        "pins": pins,
        "adopted": adopted,
        "at": at,
        "packed": true,
        "vcpp": format!("{} copied from {} of the packing PC", VCPP_DLLS.join(", "), system32.display()),
        "files": Value::Object(files),
    });
    write_atomic(&dest.join("dlls.json"), &(pretty(&dlls)? + "\n"))?;
    write_atomic(&dest.join("README.txt"), &readme(&at, driver))?;
    Ok(Packed { files: sources.len(), bytes })
}

fn pretty(v: &Value) -> Result<String, String> {
    serde_json::to_string_pretty(v).map_err(|e| e.to_string())
}

/// The pack's `README.txt` (CRLF: it is read in Notepad on the other PC).
pub fn readme(at: &str, driver: Option<&str>) -> String {
    let day = at.split('T').next().unwrap_or(at);
    let driver_line = match driver.filter(|d| !d.trim().is_empty()) {
        Some(d) => format!("The NVIDIA driver must be at least the packing PC's ({} on {day}): an older driver", d.trim()),
        None => "The NVIDIA driver must be at least the packing PC's: an older driver".to_string(),
    };
    [
        format!("Hollistic AI runtime (a portable pack, made {day} by effectcraft-regress runtime --pack)"),
        String::new(),
        "The DLLs Hollistic's ML worker needs besides Hollistic itself, for a PC without the repo or".into(),
        "internet: ort\\ (ONNX Runtime, with app-local copies of the Microsoft Visual C++ runtime DLLs it".into(),
        "needs) and cuda\\bin\\ (CUDA / cuDNN). No models: they stay in the models folder.".into(),
        String::new(),
        "Where it goes (either):".into(),
        "  - copy this folder to %LOCALAPPDATA%\\Hollistic\\runtime (found without a setting), or".into(),
        "  - keep it anywhere and choose it in Hollistic: Help > AI Add-ons > Details for experts >".into(),
        "    Choose runtime folder...".into(),
        "Then choose the models folder there too (Choose models folder...), and press Check runtime.".into(),
        String::new(),
        "Don't copy another PC's %APPDATA%\\Hollistic or its runtime.json: they hold that PC's folders.".into(),
        String::new(),
        driver_line,
        "refuses the workers' GPU code, which the AI status reports as 'update the NVIDIA driver'.".into(),
        String::new(),
        "dlls.json lists every file's SHA-256 and the wheels the DLLs came from.".into(),
        String::new(),
    ]
    .join("\r\n")
}
