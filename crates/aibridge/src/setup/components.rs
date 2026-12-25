//! The AI component manager ([`effectcraft_components::Manager`]) set up the way the app
//! and the CLI need it: its folders from the located runtime ([`Runtime::locate`]: the models
//! folder, its default, the runtime's `ort` / `cuda\bin` or where they go by default), the app's
//! own "can the AI worker start" check for the AI libraries, and a hook that reinstalls the
//! worker host after the AI libraries arrive or go (so "unavailable" clears without a restart).

use std::path::{Path, PathBuf};
use std::sync::Arc;

use effectcraft_components::folders::{self, Folders};
use effectcraft_components::{Manager, RUNTIME_ID};

use crate::runtime::{Runtime, Source};

/// The folders for `config_dir` (the app's settings folder) and the exe's folder.
pub fn folders_for(rt: &Runtime, config_dir: Option<&Path>, exe_dir: Option<&Path>, local_app_data: Option<&Path>) -> Folders {
    let portable = config_dir.and_then(|c| folders::portable_exe_dir(c, exe_dir)).is_some();
    let models = rt.models_dir.clone();
    // The runtime's folders when one was found; else where a download puts them (which the
    // locator then finds: `<exe>\runtime` or `%LOCALAPPDATA%\Hollistic\runtime`).
    let (ort, cuda_bin, root) = match (&rt.source, &rt.root) {
        (Source::None, _) | (_, None) => {
            let root = folders::default_runtime_root(portable, exe_dir, local_app_data);
            (root.as_ref().map(|r| r.join("ort")), root.as_ref().map(|r| r.join("cuda").join("bin")), root)
        }
        (_, Some(r)) => (rt.ort_dir.clone(), rt.cuda_bin.clone(), Some(r.clone())),
    };
    let bundled = exe_dir.map(folders::bundled_dir).filter(|b| b.is_dir() && models.as_deref().is_none_or(|m| !same(m, b)));
    // Roto Brush / Face Tracking models installed before the models folder had a `roto` folder.
    let roto_extra: Vec<PathBuf> = config_dir.map(|c| c.join("models")).into_iter().collect();
    // In portable mode, what the package shipped (its manifest) shows as Included.
    let shipped = if portable { exe_dir.map(folders::shipped_files).unwrap_or_default() } else { vec![] };
    Folders {
        models,
        frame_weights_extra: rt.frame_weights_dir.clone(),
        roto_extra,
        bundled,
        ort,
        cuda_bin,
        downloads: root.map(|r| r.join("downloads")),
        mirror: rt.weights_mirror.clone(),
        // Where the AI helper also finds the word-timing model.
        // Hollistic: not for a portable copy, which keeps its files in its own folder.
        aligner_hub: if rt.portable {
            None
        } else {
            effectcraft_ml_protocol::torch_hub_dir(&|k| std::env::var_os(k)).map(|d| d.join(effectcraft_ml_protocol::ALIGNER_HUB_FILE))
        },
        shipped,
    }
}

fn same(a: &Path, b: &Path) -> bool {
    let n = |p: &Path| std::path::absolute(p).unwrap_or_else(|_| p.to_path_buf()).to_string_lossy().to_lowercase().replace('/', "\\");
    n(a).trim_end_matches('\\') == n(b).trim_end_matches('\\')
}

/// The app's own check that the AI worker can start with the runtime found for `config_dir`.
pub fn runtime_ready(config_dir: Option<&Path>) -> Result<(), String> {
    let rt = Runtime::locate(config_dir);
    let r = rt.check();
    if let Some((_, false)) | None = r.ort {
        return Err("the ONNX Runtime libraries are missing".into());
    }
    if !r.missing_dlls.is_empty() {
        return Err(format!("missing: {}", r.missing_dlls.join(", ")));
    }
    if let Some(v) = r.vcpp_line() {
        return Err(v);
    }
    if let Err(e) = &r.worker {
        return Err(e.clone());
    }
    Ok(())
}

/// A manager for this process: real folders, this PC, the real free-space reader, the runtime
/// check, and the worker host reinstalled after the AI libraries change.
pub fn manager(config_dir: Option<&Path>) -> Manager {
    let exe_dir = std::env::current_exe().ok().and_then(|e| e.parent().map(Path::to_path_buf));
    let local = std::env::var_os("LOCALAPPDATA").filter(|v| !v.is_empty()).map(PathBuf::from);
    let rt = Runtime::locate(config_dir);
    let m = Manager::system(folders_for(&rt, config_dir, exe_dir.as_deref(), local.as_deref()));
    let cfg = config_dir.map(Path::to_path_buf);
    let c2 = cfg.clone();
    m.set_runtime_check(Some(Arc::new(move || runtime_ready(c2.as_deref()))));
    let me = m.clone();
    m.on_change(move |change| {
        if change.id == RUNTIME_ID {
            // The new libraries are found by locating again; a running host keeps its worker
            // until its requests finish.
            if crate::worker::MlHost::global().is_some() {
                crate::worker::MlHost::reinstall(cfg.as_deref());
            }
            let rt = Runtime::locate(cfg.as_deref());
            me.set_folders(folders_for(&rt, cfg.as_deref(), exe_dir.as_deref(), local.as_deref()));
        } else if let Some(h) = crate::worker::MlHost::global() {
            // The Auto model choices look at what is installed.
            crate::defaults::refresh_with(Some(h.runtime()));
        }
    });
    m
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn portable_folders_stay_inside_the_package() {
        let root = std::env::temp_dir().join(format!("ec-aibridge-components-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let exe = root.join("Hollistic");
        let cfg = exe.join("HollisticData");
        std::fs::create_dir_all(exe.join("models")).unwrap();
        std::fs::create_dir_all(&cfg).unwrap();
        std::fs::write(exe.join("portable.txt"), b"").unwrap();
        let rt = Runtime::locate_with(Some(&cfg), &|_| None, Some(&exe));
        assert_eq!(rt.models_dir, Some(exe.join("models")), "portable: the package's models folder");
        assert!(rt.models_dir_is_default);
        // Hollistic: AI_MODELS_DIR (another tool's folder) doesn't pull a portable copy's models away.
        let rt = Runtime::locate_with(Some(&cfg), &|k| (k == "AI_MODELS_DIR").then(|| root.join("mine").into_os_string()), Some(&exe));
        assert_eq!((rt.models_dir.clone(), rt.models_dir_is_default), (Some(exe.join("models")), true), "portable ignores AI_MODELS_DIR");
        // Hollistic: nor the user's PyTorch hub cache: the word-timing model counts only in the
        // package, and the worker's TORCH_HOME is inside it.
        assert!(rt.portable);
        assert_eq!(folders_for(&rt, Some(&cfg), Some(&exe), Some(&root.join("local"))).aligner_hub, None);
        let spec = rt.worker_command(Path::new("worker.exe"));
        let torch = spec.env.iter().find(|(k, _)| k.eq_ignore_ascii_case("TORCH_HOME")).map(|(_, v)| std::path::PathBuf::from(v));
        assert_eq!(torch, Some(exe.join("models").join("torch")));
        let f = folders_for(&rt, Some(&cfg), Some(&exe), Some(&root.join("local")));
        assert_eq!(f.models, Some(exe.join("models")));
        assert_eq!(f.bundled, None, "the package's models folder is the models folder");
        assert!(f.shipped.is_empty(), "no package manifest: nothing counts as shipped");
        // The package's manifest lists what it shipped (Included in AI Add-ons).
        std::fs::write(exe.join("package-manifest.json"), r#"{"entries": [{"path": "models/vad/x.onnx", "size": 3}]}"#).unwrap();
        let f = folders_for(&rt, Some(&cfg), Some(&exe), Some(&root.join("local")));
        assert_eq!(f.shipped, [(exe.join("models").join("vad").join("x.onnx"), 3)]);
        assert_eq!((f.ort, f.cuda_bin), (Some(exe.join("runtime").join("ort")), Some(exe.join("runtime").join("cuda").join("bin"))));
        // Installed (config elsewhere): the settings folder's models; the exe's is read-only bundled.
        let other = root.join("appdata").join("Hollistic");
        std::fs::create_dir_all(&other).unwrap();
        let rt = Runtime::locate_with(Some(&other), &|_| None, Some(&exe));
        assert_eq!(rt.models_dir, Some(other.join("models")));
        assert!(!rt.portable, "an installed copy");
        let f = folders_for(&rt, Some(&other), Some(&exe), Some(&root.join("local")));
        assert_eq!(f.bundled, Some(exe.join("models")));
        assert!(f.shipped.is_empty(), "installed: the bundled folder says what came with it");
        assert_eq!(f.ort, Some(root.join("local").join("Hollistic").join("runtime").join("ort")));
        // A configured models folder still wins.
        let rt = Runtime::locate_with(Some(&other), &|k| (k == "AI_MODELS_DIR").then(|| root.join("mine").into_os_string()), Some(&exe));
        assert_eq!((rt.models_dir, rt.models_dir_is_default), (Some(root.join("mine")), false));
        let _ = std::fs::remove_dir_all(&root);
    }
}
