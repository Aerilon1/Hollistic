//! Where component files live.
//!
//! Defaults, used when nothing else is configured (`runtime.json`'s `modelsDir` still wins, and
//! `AI_MODELS_DIR` in an installed copy: a portable copy ignores it; the host decides that):
//! - **models**: in portable mode `<exe dir>\models`, the package's own folder: what the package
//!   ships there is simply installed, downloads land beside it, and it moves with the folder.
//!   Installed (no portable marker): `<config>\models` (`%APPDATA%\Hollistic\models`). The Roto
//!   Brush / Face Tracking models go to its `roto` subfolder, frame-engine weights to
//!   `frame-weights`, Dub's voice to `kokoro-82m`: one folder for every registry. Created when the
//!   first file arrives.
//! - **AI libraries**: the runtime folder the app already searches: portable `<exe dir>\runtime`,
//!   installed `%LOCALAPPDATA%\Hollistic\runtime` (`ort\`, `cuda\bin\`).
//! - **bundled**: when the models folder is elsewhere (an installed copy, or a portable folder on
//!   read-only media), the `models` folder beside the exe is read-only and laid out like the
//!   models folder (`frame-weights\…`, `roto\…`): its files count as available without a
//!   download and are copied (checked) into the models folder at start-up.
//! - **shipped** (lite): in portable mode the package's own `models` and `runtime` folders are the
//!   models and runtime folders, so a file the package shipped and one downloaded later sit side
//!   by side. The package's `package-manifest.json` (written by `make-portable.ps1`, every file's
//!   path and size) tells them apart: a component whose files are all listed there came with
//!   Hollistic ("Included", no Remove).

use std::path::{Path, PathBuf};

use crate::catalog::{Base, FileSpec};

/// The models folder's subfolder for frame-engine weights (the worker's `OWN_FRAME_WEIGHTS`).
pub const FRAME_WEIGHTS: &str = "frame-weights";
/// The models folder's subfolder for Roto Brush / Face Tracking models.
pub const ROTO: &str = "roto";
/// The read-only models folder beside the exe.
pub const BUNDLED: &str = "models";
/// The runtime folder beside the exe (portable) or under `%LOCALAPPDATA%\Hollistic`.
pub const RUNTIME: &str = "runtime";

/// Every folder a component file may be in or go to.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Folders {
    /// The models folder (downloads go here).
    pub models: Option<PathBuf>,
    /// A configured frame weights folder, searched read-only.
    pub frame_weights_extra: Option<PathBuf>,
    /// Older places Roto Brush / Face Tracking models are found (read-only).
    pub roto_extra: Vec<PathBuf>,
    /// The read-only folder shipped beside the app.
    pub bundled: Option<PathBuf>,
    /// The runtime's `ort` and `cuda\bin` folders (downloads go here).
    pub ort: Option<PathBuf>,
    pub cuda_bin: Option<PathBuf>,
    /// Where runtime archives are downloaded before unpacking (deleted afterwards).
    pub downloads: Option<PathBuf>,
    /// The distributor's weights mirror (`https://…/`), for files with a mirror path.
    pub mirror: Option<String>,
    /// The word-timing model's copy in PyTorch's hub cache, which the AI helper uses
    /// too: "Exact word timing" shows installed when it is there (one story for both).
    pub aligner_hub: Option<PathBuf>,
    /// The files the portable package shipped (full path, size), from its
    /// `package-manifest.json` ([`shipped_files`]); empty when it has none.
    pub shipped: Vec<(PathBuf, u64)>,
}

/// The portable package's list of its files, beside the exe.
pub const PACKAGE_MANIFEST: &str = "package-manifest.json";

/// The largest package manifest read (a package lists a few thousand files).
const MANIFEST_MAX: u64 = 32 << 20;

/// The files package folder `exe_dir` shipped under `models\` and `runtime\` (full path,
/// size), from its [`PACKAGE_MANIFEST`]: `{"entries": [{"path": "models/x/y.onnx", "size": n}, …]}`.
/// Empty without a manifest, or one that doesn't read; an entry whose path isn't a plain relative
/// path inside the package is skipped.
pub fn shipped_files(exe_dir: &Path) -> Vec<(PathBuf, u64)> {
    let file = exe_dir.join(PACKAGE_MANIFEST);
    if !std::fs::metadata(&file).is_ok_and(|m| m.is_file() && m.len() <= MANIFEST_MAX) {
        return vec![];
    }
    let Some(v) = std::fs::read(&file).ok().and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok()) else { return vec![] };
    let Some(entries) = v.get("entries").and_then(serde_json::Value::as_array) else { return vec![] };
    entries
        .iter()
        .filter_map(|e| {
            let path = e.get("path")?.as_str()?;
            let size = e.get("size")?.as_u64()?;
            let top = path.split(['/', '\\']).next()?;
            if !(top.eq_ignore_ascii_case(BUNDLED) || top.eq_ignore_ascii_case(RUNTIME)) {
                return None;
            }
            Some((exe_dir.join(relative(path)?), size))
        })
        .collect()
}

/// The word-timing model's file id (the AI helper also finds it in PyTorch's hub cache).
pub const ALIGNER_ID: &str = "mms-fa";

/// What the PC has.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Machine {
    /// An NVIDIA driver is installed (`None`: unknown, assume yes).
    pub nvidia: Option<bool>,
    /// Video memory of the graphics card, bytes.
    pub vram: Option<u64>,
}

impl Machine {
    /// This PC: NVIDIA's driver (`System32\nvcuda.dll`) on Windows; unknown elsewhere.
    pub fn detect() -> Machine {
        Machine { nvidia: nvidia_driver(std::env::var_os("SystemRoot").map(PathBuf::from).as_deref()), vram: None }
    }
}

/// Whether NVIDIA's driver is installed under `system_root` (Windows only; `None` elsewhere).
pub fn nvidia_driver(system_root: Option<&Path>) -> Option<bool> {
    if !cfg!(windows) {
        return None;
    }
    let root = system_root.map_or_else(|| PathBuf::from("C:\\Windows"), Path::to_path_buf);
    Some(root.join("System32").join("nvcuda.dll").is_file())
}

/// `path` (`/` or `\` separated) as a relative path that stays inside its folder.
pub fn relative(path: &str) -> Option<PathBuf> {
    let mut out = PathBuf::new();
    for part in path.split(['/', '\\']) {
        if part.is_empty() || part == "." || part == ".." || part.contains(':') || part.ends_with(' ') || part.ends_with('.') {
            return None;
        }
        out.push(part);
    }
    (!out.as_os_str().is_empty()).then_some(out)
}

/// The models folder when none is configured: `<exe dir>\models` in portable mode (`portable_exe_dir`),
/// else `<config>\models`.
pub fn default_models_dir(config_dir: &Path, portable_exe_dir: Option<&Path>) -> PathBuf {
    match portable_exe_dir {
        Some(exe) => bundled_dir(exe),
        None => config_dir.join("models"),
    }
}

/// Portable mode: the config folder is `<exe dir>\HollisticData` (the portable marker was found
/// and the folder is writable). Returns the exe folder then.
pub fn portable_exe_dir<'a>(config_dir: &Path, exe_dir: Option<&'a Path>) -> Option<&'a Path> {
    exe_dir.filter(|e| same_path(&e.join(PORTABLE_DATA_DIR), config_dir))
}

/// Hollistic: the ML worker's measured cost table (`ml-costs.json`) in a portable copy:
/// beside its settings in `HollisticData`, so a portable copy leaves nothing in `%LOCALAPPDATA%`
/// (`ml-costs-emulated.json` while `EFFECTCRAFT_EMULATE` is on, as beside the worker's default).
/// `None` when `config_dir` isn't a portable copy's data folder: the worker's default stays.
pub fn portable_costs_file(config_dir: &Path, exe_dir: Option<&Path>, emulated: bool) -> Option<PathBuf> {
    portable_exe_dir(config_dir, exe_dir)?;
    Some(config_dir.join(if emulated { "ml-costs-emulated.json" } else { "ml-costs.json" }))
}

/// Hollistic: the ML worker's optimised ONNX copies (`ml-cache\onnx`) in a portable copy:
/// `HollisticData\ml-cache\onnx`, so a portable copy leaves nothing in `%LOCALAPPDATA%`. `None`
/// when `config_dir` isn't a portable copy's data folder: the worker's default stays.
pub fn portable_onnx_cache_dir(config_dir: &Path, exe_dir: Option<&Path>) -> Option<PathBuf> {
    portable_exe_dir(config_dir, exe_dir)?;
    Some(config_dir.join("ml-cache").join("onnx"))
}

/// The portable data folder's name (`effectcraft-host`'s `PORTABLE_DATA_DIR`).
pub const PORTABLE_DATA_DIR: &str = "HollisticData";

fn same_path(a: &Path, b: &Path) -> bool {
    let norm = |p: &Path| {
        let s = std::path::absolute(p).unwrap_or_else(|_| p.to_path_buf()).to_string_lossy().replace('/', "\\");
        let s = s.trim_end_matches('\\').to_string();
        if cfg!(windows) { s.to_lowercase() } else { s }
    };
    norm(a) == norm(b)
}

/// The Roto Brush / Face Tracking folder inside a models folder.
pub fn roto_dir(models: &Path) -> PathBuf {
    models.join(ROTO)
}

/// The read-only models folder shipped beside the exe.
pub fn bundled_dir(exe_dir: &Path) -> PathBuf {
    exe_dir.join(BUNDLED)
}

/// Where the AI libraries go when none are set up: beside the exe in portable mode, else
/// `%LOCALAPPDATA%\Hollistic\runtime`.
pub fn default_runtime_root(portable: bool, exe_dir: Option<&Path>, local_app_data: Option<&Path>) -> Option<PathBuf> {
    if portable {
        return exe_dir.map(|d| d.join(RUNTIME));
    }
    local_app_data.map(|d| d.join("Hollistic").join(RUNTIME)).or_else(|| exe_dir.map(|d| d.join(RUNTIME)))
}

impl Folders {
    /// The folder `base`'s files are written to.
    pub fn dir(&self, base: Base) -> Option<PathBuf> {
        match base {
            Base::Models => self.models.clone(),
            Base::FrameWeights => self.models.as_ref().map(|m| m.join(FRAME_WEIGHTS)),
            Base::Roto => self.models.as_ref().map(|m| roto_dir(m)),
            Base::RuntimeOrt => self.ort.clone(),
            Base::RuntimeCuda => self.cuda_bin.clone(),
        }
    }

    /// Where `f` is written (whether or not it is there).
    pub fn dest(&self, f: &FileSpec) -> Option<PathBuf> {
        Some(self.dir(f.base)?.join(relative(f.path)?))
    }

    /// Where `f` is installed (its size matches), not counting the bundled folder.
    pub fn found(&self, f: &FileSpec) -> Option<PathBuf> {
        let rel = relative(f.path)?;
        let mut places: Vec<PathBuf> = self.dest(f).into_iter().collect();
        match f.base {
            Base::FrameWeights => places.extend(self.frame_weights_extra.as_ref().map(|d| d.join(&rel))),
            Base::Roto => places.extend(self.roto_extra.iter().map(|d| d.join(&rel))),
            _ => {}
        }
        if f.id == ALIGNER_ID {
            places.extend(self.aligner_hub.clone());
        }
        places.into_iter().find(|p| has_size(p, f.size))
    }

    /// Whether `f` is installed where the portable package put it, as the package shipped
    /// it (the path and size its manifest lists, and the file there has that size).
    pub fn shipped(&self, f: &FileSpec) -> bool {
        let Some(dest) = self.dest(f) else { return false };
        self.shipped.iter().any(|(p, size)| *size == f.size && same_path(p, &dest)) && has_size(&dest, f.size)
    }

    /// `f`'s copy in the bundled folder (its size matches).
    pub fn bundled(&self, f: &FileSpec) -> Option<PathBuf> {
        let b = self.bundled.as_ref()?;
        let rel = relative(f.path)?;
        let p = match f.base {
            Base::Models => b.join(rel),
            Base::FrameWeights => b.join(FRAME_WEIGHTS).join(rel),
            Base::Roto => b.join(ROTO).join(rel),
            Base::RuntimeOrt | Base::RuntimeCuda => return None,
        };
        has_size(&p, f.size).then_some(p)
    }
}

fn has_size(p: &Path, size: u64) -> bool {
    std::fs::metadata(p).is_ok_and(|m| m.is_file() && m.len() == size)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::catalog::Registry;

    #[test]
    fn default_folders_in_portable_and_installed_mode() {
        let exe = Path::new("X:/Hollistic");
        // Portable: the package's own models folder, beside the exe.
        let cfg = exe.join("HollisticData");
        assert_eq!(portable_exe_dir(&cfg, Some(exe)), Some(exe));
        assert_eq!(default_models_dir(&cfg, portable_exe_dir(&cfg, Some(exe))), exe.join("models"));
        assert_eq!(default_runtime_root(true, Some(exe), Some(Path::new("L:/local"))), Some(exe.join("runtime")));
        // Installed: the platform config folder; the runtime under local app data.
        let cfg = Path::new("A:/roaming/Hollistic");
        assert_eq!(portable_exe_dir(cfg, Some(exe)), None);
        assert_eq!(default_models_dir(cfg, portable_exe_dir(cfg, Some(exe))), cfg.join("models"));
        assert_eq!(default_runtime_root(false, Some(exe), Some(Path::new("L:/local"))), Some(Path::new("L:/local").join("Hollistic").join("runtime")));
        assert_eq!(default_runtime_root(false, Some(exe), None), Some(exe.join("runtime")));
        assert_eq!(default_runtime_root(true, None, None), None);
        assert_eq!(bundled_dir(exe), exe.join("models"));
    }

    #[test]
    fn files_are_found_where_each_registry_puts_them() {
        let root = std::env::temp_dir().join(format!("ec-components-folders-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let f = Folders {
            models: Some(root.join("m")),
            frame_weights_extra: Some(root.join("fw")),
            roto_extra: vec![root.join("old")],
            bundled: Some(root.join("b")),
            ort: Some(root.join("rt/ort")),
            cuda_bin: Some(root.join("rt/cuda/bin")),
            ..Folders::default()
        };
        let spec = |base, path| FileSpec { id: "x", registry: Registry::Worker, path, base, size: 3, sha256: None };
        let fw = spec(Base::FrameWeights, "a/b.onnx");
        assert_eq!(f.dest(&fw), Some(root.join("m/frame-weights/a/b.onnx")));
        assert_eq!(f.found(&fw), None);
        std::fs::create_dir_all(root.join("fw/a")).unwrap();
        std::fs::write(root.join("fw/a/b.onnx"), b"abc").unwrap();
        assert_eq!(f.found(&fw), Some(root.join("fw/a/b.onnx")), "the configured frame weights folder is searched");
        let roto = spec(Base::Roto, "mobile_sam.pt");
        assert_eq!(f.dest(&roto), Some(root.join("m/roto/mobile_sam.pt")));
        std::fs::create_dir_all(root.join("old")).unwrap();
        std::fs::write(root.join("old/mobile_sam.pt"), b"abcd").unwrap();
        assert_eq!(f.found(&roto), None, "wrong size");
        std::fs::write(root.join("old/mobile_sam.pt"), b"abc").unwrap();
        assert!(f.found(&roto).is_some());
        // regression: the AI helper used the word-timing model from PyTorch's hub
        // cache while the add-on showed it missing; it is found there too (only that model).
        let hub = root.join("hub/model.pt");
        std::fs::create_dir_all(root.join("hub")).unwrap();
        std::fs::write(&hub, b"abc").unwrap();
        let f = Folders { aligner_hub: Some(hub.clone()), ..f };
        let aligner = FileSpec { id: ALIGNER_ID, ..spec(Base::Models, "mms/model.pt") };
        assert_eq!(f.found(&aligner), Some(hub));
        assert_eq!(f.found(&spec(Base::Models, "mms/model.pt")), None, "another file isn't");
        let m = spec(Base::Models, "vad/x.onnx");
        std::fs::create_dir_all(root.join("b/vad")).unwrap();
        std::fs::write(root.join("b/vad/x.onnx"), b"abc").unwrap();
        assert_eq!(f.found(&m), None, "a bundled file is not installed");
        assert_eq!(f.bundled(&m), Some(root.join("b/vad/x.onnx")));
        assert_eq!(f.dest(&spec(Base::RuntimeCuda, "c.dll")), Some(root.join("rt/cuda/bin/c.dll")));
        assert_eq!(f.bundled(&spec(Base::RuntimeOrt, "o.dll")), None);
        assert_eq!(f.dest(&spec(Base::Models, "../evil")), None);
        assert_eq!(f.dest(&spec(Base::Models, "C:/evil")), None);
        let _ = std::fs::remove_dir_all(&root);
    }
}
