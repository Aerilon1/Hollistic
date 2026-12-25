//! `setup.*` — the optional AI components (the AI libraries and the models), for the
//! first-run guide, the download buttons beside features, agents and the CLI.
//!
//! The host installs the process's [`Manager`] ([`install`]; the desktop app and the CLI build it
//! with `effectcraft_aibridge::setup::components::manager`). Without one (tests, the browser
//! build) the commands say downloads are a desktop feature. [`poll`] (run with the session's
//! model polling) turns finished installs into toasts and reloads the Roto Brush / Face Tracking
//! model choices, so nothing waits for a restart.

use std::sync::{Mutex, PoisonError, RwLock};

use effectcraft_components::{Change, Manager};
use serde_json::{Value, json};

use crate::commands::{CommandSpec, b_p, bad, str_p};
use crate::{Result, Session, cmd, query};

fn slot() -> &'static RwLock<Option<Manager>> {
    static S: RwLock<Option<Manager>> = RwLock::new(None);
    &S
}

fn changes() -> &'static Mutex<Vec<Change>> {
    static C: Mutex<Vec<Change>> = Mutex::new(Vec::new());
    &C
}

/// Install (or clear) the process's download manager.
pub fn install(m: Option<Manager>) {
    if let Some(m) = &m {
        m.on_change(|c| changes().lock().unwrap_or_else(PoisonError::into_inner).push(c.clone()));
    }
    *slot().write().unwrap_or_else(PoisonError::into_inner) = m;
}

/// The installed manager.
pub fn manager() -> Option<Manager> {
    slot().read().unwrap_or_else(PoisonError::into_inner).clone()
}

fn need(cmd: &str) -> Result<Manager> {
    manager().ok_or_else(|| bad(cmd, "AI downloads are available in the desktop app"))
}

/// Toasts for finished installs and removals, and the model choices reloaded.
pub fn poll(s: &mut Session) {
    let done: Vec<Change> = std::mem::take(&mut *changes().lock().unwrap_or_else(PoisonError::into_inner));
    if done.is_empty() {
        return;
    }
    let m = manager();
    for c in &done {
        let name = m.as_ref().and_then(|m| m.view(&c.id)).map_or_else(|| c.id.clone(), |v| v.name.to_string());
        if c.installed {
            s.events.push(crate::Event::Toast { message: format!("{name} is ready"), error: false });
        }
    }
    s.apply_models();
}

/// The machine's video memory into the manager (the small-card variants follow it).
fn with_vram(s: &mut Session, m: &Manager) {
    m.set_vram(crate::hardware::facts(s).vram_total);
}

fn components(s: &mut Session, _: &Value) -> Result<Value> {
    let m = need("setup.components")?;
    with_vram(s, &m);
    let f = m.folders();
    let st = m.status();
    Ok(json!({
        "components": m.list(),
        "folders": {
            "models": f.models.map(|p| p.display().to_string()),
            "aiLibraries": f.cuda_bin.as_ref().and_then(|c| c.parent()).and_then(|c| c.parent()).map(|p| p.display().to_string()),
            "bundled": f.bundled.map(|p| p.display().to_string()),
        },
        "nvidia": m.machine().nvidia,
        "generation": st.generation,
        "busy": st.busy,
        "firstRun": first_run_json(s),
    }))
}

fn status(_: &mut Session, p: &Value) -> Result<Value> {
    let m = need("setup.status")?;
    let st = m.status();
    let mut v = json!({
        "generation": st.generation,
        "active": st.active,
        "queue": st.queue,
        "busy": st.busy,
        "states": st.states.iter().map(|(id, s)| { let mut o = json!(s); o["id"] = json!(id); o }).collect::<Vec<_>>(),
    });
    if let Some(id) = str_p(p, "id") {
        v["component"] = json!(m.view(id).ok_or_else(|| bad("setup.status", format!("unknown component `{id}`")))?);
    }
    Ok(v)
}

fn ids_p(p: &Value) -> Vec<String> {
    let mut ids: Vec<String> =
        p.get("ids").and_then(Value::as_array).map(|a| a.iter().filter_map(Value::as_str).map(str::to_string).collect()).unwrap_or_default();
    if let Some(id) = str_p(p, "id") {
        ids.push(id.to_string());
    }
    ids
}

fn download(s: &mut Session, p: &Value) -> Result<Value> {
    const C: &str = "setup.download";
    let m = need(C)?;
    with_vram(s, &m);
    let ids = ids_p(p);
    if ids.is_empty() {
        return Err(bad(C, "missing `ids` (component ids, see setup.components)"));
    }
    let refs: Vec<&str> = ids.iter().map(String::as_str).collect();
    let queued = m.download(&refs, b_p(p, "withNeeds").unwrap_or(true)).map_err(|e| bad(C, e))?;
    if b_p(p, "wait").unwrap_or(false) {
        m.wait_idle(std::time::Duration::from_secs(24 * 3600));
        poll(s);
        let failed: Vec<String> = queued
            .iter()
            .filter_map(|id| match m.view(id).map(|v| v.state) {
                Some(effectcraft_components::State::Failed { message }) => Some(message),
                _ => None,
            })
            .collect();
        if let Some(e) = failed.first() {
            return Err(bad(C, e.clone()));
        }
    }
    Ok(json!({"queued": queued}))
}

fn cancel(_: &mut Session, p: &Value) -> Result<Value> {
    let m = need("setup.cancel")?;
    Ok(json!({"cancelled": m.cancel(str_p(p, "id"))}))
}

fn remove(s: &mut Session, p: &Value) -> Result<Value> {
    const C: &str = "setup.remove";
    let m = need(C)?;
    let id = str_p(p, "id").ok_or_else(|| bad(C, "missing `id`"))?;
    let r = m.remove(id).map_err(|e| bad(C, e))?;
    poll(s);
    Ok(json!(r))
}

fn first_run_json(s: &Session) -> Value {
    json!({"due": s.prefs.setup.guide_due(), "done": s.prefs.setup.guide_done, "version": crate::prefs_setup::GUIDE_VERSION})
}

fn auto_download(_: &mut Session, p: &Value) -> Result<Value> {
    if let Some(on) = b_p(p, "on") {
        effectcraft_components::set_auto_download(on);
    }
    Ok(json!({"on": effectcraft_components::auto_download()}))
}

fn first_run(s: &mut Session, p: &Value) -> Result<Value> {
    if let Some(done) = b_p(p, "done") {
        s.prefs.setup.guide_done = if done { crate::prefs_setup::GUIDE_VERSION } else { 0 };
        s.save_prefs();
        s.prefs_changed();
    }
    Ok(first_run_json(s))
}

pub fn specs() -> Vec<CommandSpec> {
    vec![
        query!(
            "setup.components",
            "AI Components",
            "{} → {components: [{id, name, whatFor, features, commands, tier: requiredForAi|recommended|later, licence, needs, state: notInstalled|queued|downloading|verifying|extracting|installed|failed|unavailable, done?, total?, file?, message?, reason?, downloadBytes, installedBytes, remainingBytes, neededBytes, freeBytes, fits, drive, fromBundle, variant}], folders: {models, aiLibraries, bundled}, nvidia, generation, busy, firstRun: {due, done, version}}",
            components
        ),
        query!("setup.status", "AI Component Downloads", "{id?} → {generation, active, queue, busy, states: [{id, state, ...}], component?}", status),
        cmd!(
            "setup.download",
            "Download AI Components",
            [],
            None,
            "{ids: [component id], withNeeds? (true: also what they need), wait?} → {queued}. Checks the free space first (the downloads already queued count too) and refuses with a plain message; downloads in the background, one at a time, every file checked against its SHA-256",
            crate::commands::always,
            download
        ),
        cmd!("setup.cancel", "Cancel AI Component Download", [], None, "{id?} (none: every one) → {cancelled}", crate::commands::always, cancel),
        cmd!(
            "setup.remove",
            "Remove AI Component",
            [],
            None,
            "{id} → {files, freedBytes, kept, problems}. Deletes its files from the models or AI libraries folder; files another installed component uses stay",
            crate::commands::always,
            remove
        ),
        cmd!(
            "setup.firstRun",
            "Setup Guide State",
            [],
            None,
            "{done?: true (finished or dismissed) | false (show it again)} → {due, done, version}",
            crate::commands::always,
            first_run
        ),
        cmd!(
            "setup.autoDownload",
            "Allow Automatic AI Downloads",
            [],
            None,
            "{on?: bool} → {on}. Off (the default): a feature whose component is missing fails with \"<Component> needs a <size> download first.\" and downloads nothing; on: it downloads what it needs (agents, scripts). For this run only",
            crate::commands::always,
            auto_download
        ),
        // The desktop app's dialogs (one dialog in two modes); headless sessions ignore them.
        cmd!(
            "setup.guide",
            "Set Up AI Features...",
            [],
            None,
            "{} — opens the setup guide: what AI features need to download, what is already included",
            crate::commands::always,
            |s, p| crate::commands::frontend(s, "setup.guide", p)
        ),
        cmd!(
            "setup.addons",
            "AI Add-ons...",
            [],
            None,
            "{} — opens AI Add-ons: every optional AI part with Download / Remove, the folder they are kept in and its free space",
            crate::commands::always,
            |s, p| crate::commands::frontend(s, "setup.addons", p)
        ),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The catalog's commands are real commands.
    #[test]
    fn catalog_commands_exist() {
        let mut missing = vec![];
        for c in effectcraft_components::CATALOG {
            for id in c.commands {
                if crate::commands::find(id).is_none() {
                    missing.push(format!("{}: {id}", c.id));
                }
            }
        }
        assert!(missing.is_empty(), "{missing:?}");
    }

    /// The catalog repeats the Roto Brush / Face Tracking and the Kokoro pins: they must agree.
    #[test]
    fn catalog_agrees_with_the_segment_and_kokoro_registries() {
        use effectcraft_components::catalog::{Item, Registry};
        let mut n = 0;
        for c in effectcraft_components::CATALOG {
            for item in c.items {
                let Item::File { file, source } = item else { continue };
                match file.registry {
                    // The face finder's YuNet is no model of its own (it serves the bundle's).
                    Registry::Segment if file.id == "yunet-face" => {
                        use effectcraft_segment::yunet;
                        assert_eq!((yunet::FILE, yunet::SIZE, Some(yunet::SHA256)), (file.path, file.size, file.sha256));
                        assert_eq!(*source, effectcraft_components::catalog::Source::Url(yunet::URL));
                        n += 1;
                    }
                    Registry::Segment => {
                        let m = effectcraft_segment::info(file.id).unwrap_or_else(|| panic!("{}", file.id));
                        assert_eq!((m.file_name, m.size, Some(m.sha256)), (file.path, file.size, file.sha256));
                        assert_eq!(*source, effectcraft_components::catalog::Source::Url(m.url));
                        n += 1;
                    }
                    #[cfg(not(target_arch = "wasm32"))]
                    Registry::Kokoro => {
                        let f = effectcraft_dub::kokoro::package_files().iter().find(|f| f.name == file.id).unwrap_or_else(|| panic!("{}", file.id));
                        assert_eq!((format!("kokoro-82m/{}", f.name), f.size, Some(f.sha256)), (file.path.to_string(), file.size, file.sha256));
                        assert_eq!(*source, effectcraft_components::catalog::Source::Url(f.url));
                        n += 1;
                    }
                    _ => {}
                }
            }
        }
        #[cfg(not(target_arch = "wasm32"))]
        assert_eq!(n, 3 + effectcraft_dub::kokoro::package_files().len());
    }

    #[test]
    fn without_a_manager_the_commands_say_so_and_first_run_is_kept() {
        let mut s = Session::default();
        assert!(s.execute("setup.components", json!({})).unwrap_err().to_string().contains("desktop app"));
        let v = s.execute("setup.firstRun", json!({})).unwrap();
        assert_eq!(v["due"], true);
        let v = s.execute("setup.firstRun", json!({"done": true})).unwrap();
        assert_eq!((v["due"].clone(), v["done"].clone()), (json!(false), json!(crate::prefs_setup::GUIDE_VERSION)));
        assert!(!s.prefs.setup.guide_due());
    }
}
