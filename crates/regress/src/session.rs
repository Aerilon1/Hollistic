//! The CPU tier's session.
//!
//! Built from `effectcraft_host::session()` (media, importer, expressions, scripting, export), then
//! made hermetic:
//! - NVDEC off (`set_hardware_decode(false)`), so an MP4 decoded back runs on the CPU decoder
//!   inside `cargo test` too;
//! - `models_dir` = an empty `<run dir>\models` (the host points it at
//!   `%APPDATA%\Hollistic\models`, the desktop's Roto Brush models);
//! - no settings store (`config: None`), so commands that save settings (`file.import` saves the
//!   recent-footage list) write nothing, and no disk cache;
//! - the CPU compositor (`accel: None`);
//! - no AI bridge and no `MlHost`: only the stand-ins ([`crate::standins`]) fill the AI slots.
//!
//! `config_dir()` callers a workflow command can reach (checked 2026-10-14): only
//! `effectcraft_host::session()` itself (`models_dir`, replaced here). The other readers of the
//! user's folders are outside this session: the CLI and the desktop app (`ai.json`, `MlHost`),
//! `effectcraft-aibridge` (not a dependency). `session_settings.rs` falls back to
//! `%LOCALAPPDATA%\Hollistic` for the disk cache, Media Cache and Conformed Audio folders, and
//! puts untitled auto-saves next to the settings store, only for a session with a settings store
//! (`config`), which this one doesn't have. Commands with a default output folder
//! (Content-Aware Fill) use `%TEMP%` unless a workflow passes
//! `outputDir` (`$run.work`).

use std::path::Path;

use effectcraft_engine::Session;

/// A hermetic CPU-tier session whose files stay under `run_dir`.
pub fn cpu_session(run_dir: &Path) -> Result<Session, String> {
    let mut s = effectcraft_host::session();
    effectcraft_media::set_hardware_decode(false);
    let models = run_dir.join("models");
    std::fs::create_dir_all(&models).map_err(|e| format!("{}: {e}", models.display()))?;
    s.models_dir = Some(models);
    s.config = None;
    s.disk_cache = None;
    s.accel = None;
    s.accel_note = Some("regress: CPU tier (CPU compositor, stand-ins in the AI slots)".into());
    Ok(s)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::path::PathBuf;
    use std::time::SystemTime;

    /// Every file and folder under `dir` with its size and modification time.
    fn snapshot(dir: &Path) -> BTreeMap<PathBuf, (u64, Option<SystemTime>)> {
        let mut out = BTreeMap::new();
        let mut stack = vec![dir.to_path_buf()];
        while let Some(d) = stack.pop() {
            let Ok(rd) = std::fs::read_dir(&d) else { continue };
            for e in rd.flatten() {
                let p = e.path();
                let Ok(m) = e.metadata() else { continue };
                out.insert(p.clone(), (if m.is_dir() { 0 } else { m.len() }, m.modified().ok()));
                if m.is_dir() {
                    stack.push(p);
                }
            }
        }
        out
    }

    fn app_running() -> bool {
        let mut c = std::process::Command::new("tasklist");
        c.args(["/FI", "IMAGENAME eq effectcraft.exe", "/NH"]);
        crate::proc::capture(c).is_some_and(|o| o.to_ascii_lowercase().contains("effectcraft.exe"))
    }

    use super::*;

    #[test]
    fn a_workflow_leaves_the_users_config_folder_untouched() {
        let Some(appdata) = std::env::var_os("APPDATA").map(|a| PathBuf::from(a).join("Hollistic")) else {
            eprintln!("SKIP: no %APPDATA%");
            return;
        };
        if !appdata.is_dir() {
            eprintln!("SKIP: {} doesn't exist", appdata.display());
            return;
        }
        let before = snapshot(&appdata);
        let wf = crate::workflow::Workflow::parse(
            "config-untouched",
            r#"{
              "media": [{"as": "animation", "generator": "animation_twos", "params": {"seconds": 0.5}}],
              "standins": {"words": [{"text": "hi", "start": 0.1, "end": 0.3}]},
              "steps": [
                {"cmd": "file.import", "params": {"paths": ["$animation.first"], "sequence": true, "frameRate": 24}, "as": "imp"},
                {"cmd": "comp.new", "params": {"name": "W", "width": 320, "height": 180, "frameRate": 60, "duration": 0.5}, "as": "comp"},
                {"cmd": "layer.addItem", "params": {"item": "$imp.items.0"}, "as": "layer"},
                {"cmd": "layer.fillGaps", "params": {"layers": ["$layer.layer"], "mode": "pixelMotion"}},
                {"tool": "get_comp", "params": {}, "as": "info"},
                {"checkpoint": "retime", "render": {"frames": [0, 1, 2]}, "checks": [{"size": [320, 180]}]}
              ]
            }"#,
        )
        .unwrap();
        let dirs = crate::refs::Dirs::scratch("config-untouched");
        let r = crate::workflow::Runner::new().run(&wf, &dirs);
        assert!(r.error.is_none(), "{:?}", r.error);
        assert!(r.checkpoints.iter().all(|c| c.structure_ok()), "{r:?}");
        let after = snapshot(&appdata);
        if before != after {
            let changed: Vec<_> = after
                .iter()
                .filter(|(k, v)| before.get(*k) != Some(*v))
                .map(|(k, _)| k.display().to_string())
                .chain(before.keys().filter(|k| !after.contains_key(*k)).map(|k| format!("{} (removed)", k.display())))
                .collect();
            if app_running() {
                eprintln!("SKIP: Hollistic is running and may have written {changed:?}");
                return;
            }
            panic!("the workflow changed the user's config folder: {changed:?}");
        }
    }
}
