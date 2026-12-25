//! File menu.

use effectcraft_color::Label;
use effectcraft_project::{FootageKind, ItemId, ItemKind, LayerSource, Project};
use serde_json::{Value, json};

use super::{CommandSpec, always, b_p, bad, str_p};
use crate::sequence::{SequenceOptions, Source};
use crate::{EngineError, Result, Session, cmd};

fn has_path(s: &Session) -> std::result::Result<(), String> {
    if s.path.is_some() { Ok(()) } else { Err("the project has not been saved yet".into()) }
}

fn new_project(s: &mut Session, _: &Value) -> Result<Value> {
    // Settings ▸ Project ▸ New Project Loads Template: open the template as an untitled project.
    let tpl = s.prefs.project.template_path.trim().to_string();
    if s.prefs.project.use_template && !tpl.is_empty() {
        let bytes = s.services.read_file(&tpl).map_err(|e| EngineError::Other(format!("cannot read the new project template {tpl}: {e}")))?;
        let text = String::from_utf8(bytes).map_err(|_| EngineError::Other("the new project template is not a project file".into()))?;
        let mut proj = Project::from_json(&text)?;
        let read = proj.clone();
        crate::doc_path::resolve_footage(&mut proj, Some(&tpl));
        crate::analysis::warp_keep::migrate_analysis_keys(&read, &mut proj); // Keys an older build made
        s.replace_project(proj, None);
        s.stored_paths.add(&s.project, Some(&tpl));
        s.update_sentinel();
        super::my_assets::add_to_new_project(s); // Hollistic: My Assets' "Add to every new project"
        return Ok(json!({"template": tpl}));
    }
    s.replace_project(Project::default(), None);
    s.update_sentinel();
    super::my_assets::add_to_new_project(s); // Hollistic: My Assets' "Add to every new project"
    Ok(Value::Null)
}

fn demo(s: &mut Session, _: &Value) -> Result<Value> {
    let p = crate::demo::demo_project();
    s.replace_project(p, None);
    if let Some(id) = s.project.items.values().find(|i| i.name == crate::demo::MAIN_COMP).map(|i| i.id) {
        s.open_comp(id);
    }
    Ok(json!({"comp": s.state.active_comp.map(|c| c.0)}))
}

pub(crate) fn open(s: &mut Session, p: &Value) -> Result<Value> {
    let path = str_p(p, "path").ok_or_else(|| bad("file.open", "missing `path`"))?;
    if effectcraft_filmora::is_wfp_path(path) {
        return s.execute("file.importFilmora", json!({"path": path})); // A Filmora project opens as a new project
    }
    let bytes = s.services.read_file(path).map_err(|e| EngineError::Other(format!("cannot read {path}: {e}")))?;
    let text = String::from_utf8(bytes).map_err(|_| EngineError::Other("not a text project file".into()))?;
    // XML copies (File ▸ Save a Copy As XML…) open like the JSON project.
    let text = if crate::xml_project::is_xml(&text) { crate::xml_project::from_xml(&text).map_err(EngineError::Other)? } else { text };
    let (mut proj, repaired) =
        Project::from_json_repaired(&text).map_err(|e| EngineError::Other(format!("{path} is not a project Hollistic can open: {e}")))?;
    // Footage saved with a relative path (imported by the CLI or an agent as `clip.mp4`, or
    // written by hand) is found next to the project file, as After Effects looks for footage
    // relative to the project.
    let read = proj.clone();
    let refused = crate::doc_path::resolve_footage(&mut proj, Some(path));
    crate::analysis::warp_keep::migrate_analysis_keys(&read, &mut proj); // Keys an older build made
    s.replace_project(proj, Some(path.to_string()));
    s.stored_paths.add(&s.project, Some(path));
    s.restore_view(&effectcraft_project::saved_view(&text));
    s.note_project_path(path);
    // Values past the limits (a corrupt or hostile file) were brought within them.
    if !repaired.is_empty() {
        let more = repaired.len().saturating_sub(3);
        let shown = repaired.iter().take(3).cloned().collect::<Vec<_>>().join("; ");
        let more = if more > 0 { format!(" and {more} more") } else { String::new() };
        s.toast(format!("This project had values outside Hollistic's limits, corrected when it opened: {shown}{more}."));
    }
    if let Some((_, first, why)) = refused.first() {
        let n = refused.len();
        s.toast(format!("{n} footage item{} marked missing: {}.", if n == 1 { "" } else { "s" }, crate::doc_path::refusal(first, *why)));
    }
    // Written by a newer Hollistic: what this version doesn't know would be lost on saving.
    let saved_by = effectcraft_project::saved_by(&text);
    if let Some(v) = saved_by.as_deref().filter(|v| effectcraft_project::is_newer_version(v, effectcraft_project::APP_VERSION)) {
        s.toast(format!(
            "This project was saved by Hollistic {v}, newer than this version ({}). Settings this version doesn't know are lost if you save it.",
            effectcraft_project::APP_VERSION
        ));
    }
    // Lazy open: footage is checked in the background (Progress panel), not before the
    // project shows.
    if s.check_footage_on_open {
        crate::footage_check::start(s, None, false)?;
    }
    Ok(json!({"path": path, "savedBy": saved_by, "repaired": repaired}))
}

/// The project file's text for `path`: `.ecproj` JSON, or XML for `.ecprojx` / `.xml` (a
/// project opened from an XML copy saves as XML again). Fails, writing nothing, when the project
/// wouldn't read back.
pub(crate) fn file_text(s: &Session, path: &str) -> Result<String> {
    let compact = s.prefs.project.compact_project_files && !crate::xml_project::is_xml_path(path);
    let json = s.project.to_file_json_with_view(&s.saved_view(), compact)?;
    if crate::xml_project::is_xml_path(path) { crate::xml_project::to_xml(&json).map_err(EngineError::Other) } else { Ok(json) }
}

fn save_to(s: &mut Session, path: &str) -> Result<Value> {
    let json = file_text(s, path)?;
    s.services.write_file(path, json.as_bytes()).map_err(|e| save_error(path, &e))?;
    // What an upstream EffectCraft build couldn't open (or would drop) is listed in
    // the reply (`forkOnly`) and the log. Hollistic: never in the toast (users have no other
    // build; the note only confused them).
    let (blocking, dropped) = crate::fork_compat::features(&s.project);
    if let Some(n) = crate::fork_compat::save_note(&blocking, &dropped, s.path.as_deref() != Some(path)) {
        log::debug!("saved {path}: {n}");
    }
    s.path = Some(path.to_string());
    s.mark_saved();
    s.note_project_path(path);
    s.toast(format!("Saved {path}"));
    let fork_only = [blocking, dropped].concat();
    Ok(json!({"path": path, "bytes": json.len(), "forkOnly": fork_only}))
}

/// Why a project couldn't be written, in words the user can act on. Windows answers "not
/// found" (or "access denied") for a folder that exists when Controlled folder access keeps an
/// app out of Documents.
fn save_error(path: &str, e: &std::io::Error) -> EngineError {
    let dir = std::path::Path::new(path).parent().filter(|d| !d.as_os_str().is_empty());
    let msg = match (e.kind(), dir) {
        (std::io::ErrorKind::NotFound, Some(d)) if !d.is_dir() => format!("cannot save {path}: the folder {} doesn't exist", d.display()),
        (std::io::ErrorKind::NotFound | std::io::ErrorKind::PermissionDenied, _) if cfg!(windows) => format!(
            "cannot save {path}: Windows didn't let Hollistic write in this folder ({e}). If Controlled folder access is on (Windows Security, Ransomware protection), allow Hollistic, or save to another folder"
        ),
        _ => format!("cannot write {path}: {e}"),
    };
    EngineError::Other(msg)
}

fn save(s: &mut Session, p: &Value) -> Result<Value> {
    let path = str_p(p, "path").map(str::to_string).or_else(|| s.path.clone()).ok_or_else(|| bad("file.save", "no path: use file.saveAs {path}"))?;
    save_to(s, &path)
}

fn save_as(s: &mut Session, p: &Value) -> Result<Value> {
    let path = str_p(p, "path").ok_or_else(|| bad("file.saveAs", "missing `path`"))?;
    save_to(s, path)
}

fn increment_save(s: &mut Session, p: &Value) -> Result<Value> {
    // An untitled project asks for a path the same way Save does.
    let Some(cur) = s.path.clone() else { return save(s, p) };
    // After Effects: `Intro.aep` → `Intro 2.aep` → `Intro 3.aep`.
    let next = crate::autosave::increment_path(&cur, |p| s.file_ops().is_file(std::path::Path::new(p)));
    save_to(s, &next)
}

fn revert(s: &mut Session, _: &Value) -> Result<Value> {
    let path = s.path.clone().ok_or_else(|| bad("file.revert", "not saved"))?;
    open(s, &json!({"path": path}))
}

/// File ▸ Import; with `addToComp` (files dropped on the Timeline or the Composition viewer) they
/// also become layers of the active comp ([`add_to_comp`]); with `newComp` (the empty viewer's
/// New Composition From Footage) they become one new composition instead ([`new_comp`]).
///
/// With `background` (files dropped on the window or picked in the Import dialog) the files are
/// probed on a background thread, so decoding a slow video doesn't freeze the app: the job shows
/// the file being read and how many are left (Window ▸ Progress, `jobs.list`), then adds them in
/// one undo step, selects them and reports how many arrived ("Imported 3 items").
pub(super) fn import_cmd(s: &mut Session, p: &Value) -> Result<Value> {
    let target = s.active_comp_id();
    let mut pending = prepare_import(s, p)?;
    if b_p(p, "background").unwrap_or(false) && !pending.sources.is_empty() {
        let sources = std::mem::take(&mut pending.sources);
        let total = sources.len();
        let label = match sources.first() {
            Some(one) if total == 1 => format!("Importing {}", one.name()),
            _ => format!("Importing {total} files"),
        };
        let p = p.clone();
        return s.spawn_task("import", label, false, move |ctl| {
            // On a small pool, not one after another ([`probe_pool`]).
            let probed = probe_pool(&pending.prober, &sources, ctl)?;
            ctl.progress(total as u64, total as u64);
            let apply: crate::jobs::Apply = Box::new(move |s: &mut Session| {
                let made = pending.comps.len() + probed.iter().filter(|r| r.is_ok()).count();
                let mut r = add_footage(s, pending, probed)?;
                finish_import(s, &mut r, target, &p);
                let mut toast = format!("Imported {made} item{}", if made == 1 { "" } else { "s" });
                let errors: Vec<&str> = r["errors"].as_array().into_iter().flatten().filter_map(Value::as_str).collect();
                match errors.as_slice() {
                    [] => {}
                    [one] => toast = format!("{toast}. {one}"),
                    [first, rest @ ..] => toast = format!("{toast}. {first} (and {} more)", rest.len()),
                }
                r["toast"] = json!(toast);
                Ok(r)
            });
            Ok(apply)
        });
    }
    let probed = pending.sources.iter().map(|src| pending.prober.probe(src)).collect();
    let mut r = add_footage(s, pending, probed)?;
    finish_import(s, &mut r, target, p);
    Ok(r)
}

/// Files a background import probes at once.
pub(crate) const PROBE_THREADS: usize = 4;

/// Probe `sources` on up to [`PROBE_THREADS`] threads (a batch cost the sum of its
/// files' opens: 20 files probed one after another took 80 % of the import), the results in the
/// files' order. Each thread takes the next file; the job's message names the first file not
/// probed yet (as in order) and its progress counts those done. Cancelling stops every thread
/// before its next file.
fn probe_pool(prober: &Prober, sources: &[Source], ctl: &crate::jobs::TaskCtl) -> std::result::Result<Vec<std::result::Result<Probed, String>>, String> {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    let total = sources.len();
    // The job's row names the first file not probed yet, as when they were probed in order ("b.png
    // (2 of 3)" once a.png is through), and counts the files done.
    let finished = std::sync::Mutex::new(vec![false; total]);
    let say = |finished: &[bool]| {
        if let Some(k) = finished.iter().position(|f| !f)
            && let Some(src) = sources.get(k)
        {
            ctl.message(format!("{} ({} of {total})", src.name(), k + 1));
        }
    };
    say(&crate::render_queue::lock(&finished));
    let (next, stop) = (AtomicUsize::new(0), AtomicBool::new(!ctl.progress(0, total as u64)));
    let slots: Vec<std::sync::Mutex<Option<std::result::Result<Probed, String>>>> = sources.iter().map(|_| std::sync::Mutex::new(None)).collect();
    std::thread::scope(|scope| {
        for _ in 0..PROBE_THREADS.min(total) {
            scope.spawn(|| {
                while !stop.load(Ordering::Relaxed) && !ctl.cancelled() {
                    let k = next.fetch_add(1, Ordering::Relaxed);
                    let (Some(src), Some(slot)) = (sources.get(k), slots.get(k)) else { break };
                    let r = prober.probe(src);
                    *crate::render_queue::lock(slot) = Some(r);
                    let mut f = crate::render_queue::lock(&finished);
                    if let Some(x) = f.get_mut(k) {
                        *x = true;
                    }
                    say(&f);
                    let done = f.iter().filter(|x| **x).count();
                    if !ctl.progress(done as u64, total as u64) {
                        stop.store(true, Ordering::Relaxed);
                    }
                }
            });
        }
    });
    if stop.load(Ordering::Relaxed) || ctl.cancelled() {
        return Err(crate::render_queue::CANCELLED.into());
    }
    Ok(slots
        .into_iter()
        .zip(sources)
        .map(|(slot, src)| slot.into_inner().unwrap_or_else(std::sync::PoisonError::into_inner).unwrap_or_else(|| Err(format!("{}: not probed", src.path()))))
        .collect())
}

/// After an import (its result `r`): with `newComp`, the new items become one new composition;
/// otherwise with `addToComp`, layers of `target`. What couldn't be added joins the result's errors.
fn finish_import(s: &mut Session, r: &mut Value, target: Option<ItemId>, p: &Value) {
    let mut errors = if b_p(p, "newComp").unwrap_or(false) { new_comp(s, r) } else { add_to_comp(s, r, target, p) };
    errors.extend(new_sequence_from_import(s, r, p));
    if !errors.is_empty()
        && let Some(e) = r.get_mut("errors").and_then(Value::as_array_mut)
    {
        e.extend(errors.into_iter().map(Value::from));
    }
}

/// With `newSequence` (Home's Import Footage), what an import (its result `r`) made becomes
/// one sequence matching the first file's size, pixel aspect, rate and length, with the files end
/// to end, opened in Edit view (`sequence.fromFootage`, then `clip.add`; one undo step after the
/// import's). Data files and 3D models can't be clips. The sequence joins the result's `comps`.
/// Returns what couldn't be made.
fn new_sequence_from_import(s: &mut Session, r: &mut Value, p: &Value) -> Vec<String> {
    if !b_p(p, "newSequence").unwrap_or(false) || b_p(p, "addToComp").unwrap_or(false) {
        return vec![];
    }
    let ids = |k: &str| r.get(k).and_then(Value::as_array).into_iter().flatten().filter_map(Value::as_u64).map(ItemId).collect::<Vec<ItemId>>();
    let comps = ids("comps");
    let in_comps: std::collections::HashSet<ItemId> =
        comps.iter().filter_map(|c| s.project.comp(*c)).flat_map(|c| c.layers.iter()).filter_map(|l| l.source.item()).collect();
    let footage = ids("items")
        .into_iter()
        .filter(|i| !in_comps.contains(i))
        .filter(|i| matches!(s.project.item(*i).map(|x| &x.kind), Some(ItemKind::Footage(f)) if !matches!(f.kind, FootageKind::Data | FootageKind::Model)));
    let clips: Vec<ItemId> = comps.iter().copied().chain(footage).collect();
    let Some((first, rest)) = clips.split_first() else { return vec![] };
    let made = super::app_more::grouped(s, "New Timeline from Media", |s| {
        let seq = s.execute("sequence.fromFootage", json!({"item": first.0}))?;
        let cid = seq["comp"].as_u64().map(ItemId).ok_or(EngineError::NoComp)?;
        let end = |s: &Session, clip: &Value| {
            clip["layer"].as_u64().and_then(|l| s.project.comp(cid)?.layer(effectcraft_project::LayerId(l)).map(|l| l.out_point.seconds()))
        };
        let mut at = end(s, &seq).unwrap_or(0.0);
        for item in rest {
            let clip = s.execute("clip.add", json!({"comp": cid.0, "item": item.0, "lane": 0, "time": at, "mode": "overwrite"}))?;
            at = end(s, &clip).unwrap_or(at);
        }
        super::my_assets::add_to_first_sequence(s); // Hollistic: Home's Start from footage is a new project
        Ok(cid)
    });
    match made {
        Ok(cid) => {
            if let Some(c) = r.get_mut("comps").and_then(Value::as_array_mut) {
                c.push(json!(cid.0));
            }
            vec![]
        }
        Err(e) => vec![e.to_string()],
    }
}

/// With `addToComp`, put what an import (its result `r`) made into `target`, the comp that was
/// active before it, one layer under the other, at the drop's `time`, `index` and `position`
/// (as in `layer.addItem`): the comps of layered files (their layers' footage stays in the
/// Project panel) and the other footage. `target` stays open. Returns what couldn't be added.
pub(crate) fn add_to_comp(s: &mut Session, r: &Value, target: Option<ItemId>, p: &Value) -> Vec<String> {
    let Some(cid) = target.filter(|_| p.get("addToComp").and_then(Value::as_bool).unwrap_or(false)) else { return vec![] };
    let add = imported(s, r);
    let mut errors = vec![];
    for (k, item) in add.into_iter().enumerate() {
        let mut params = json!({"comp": cid.0, "item": item, "time": p.get("time"), "position": p.get("position")});
        if let Some(i) = p.get("index").and_then(Value::as_u64) {
            params["index"] = json!(i.saturating_add(k as u64));
        }
        if let Err(e) = s.execute("layer.addItem", params) {
            errors.push(e.to_string());
        }
    }
    if s.active_comp_id() != Some(cid) {
        s.open_comp(cid);
    }
    errors
}

/// What an import (its result `r`) made that belongs in a comp: the comps of layered files
/// (their layers' footage, in their precomps too, stays in the Project panel), then the other items,
/// without those comps again or the files' folders.
fn imported(s: &Session, r: &Value) -> Vec<u64> {
    let ids = |k: &str| r.get(k).and_then(Value::as_array).into_iter().flatten().filter_map(Value::as_u64).collect::<Vec<u64>>();
    let comps = ids("comps");
    let mut in_comps = std::collections::HashSet::new();
    let mut todo = comps.clone();
    while let Some(c) = todo.pop() {
        for l in s.project.comp(ItemId(c)).into_iter().flat_map(|c| c.layers.iter()) {
            match l.source {
                LayerSource::Comp { item } if in_comps.insert(item.0) => todo.push(item.0),
                LayerSource::Footage { item } | LayerSource::Solid { item } => {
                    in_comps.insert(item.0);
                }
                _ => {}
            }
        }
    }
    let rest = ids("items").into_iter().filter(|i| !in_comps.contains(i) && !comps.contains(i) && !s.project.item(ItemId(*i)).is_some_and(|it| it.is_folder()));
    comps.iter().copied().chain(rest).collect()
}

/// With `newComp`, make one composition of the footage and solids an import (its result `r`)
/// made, as New Comp from Selection does with `single` (first item on top, its settings). A comp
/// the import made (a layered file) already is the composition, so it stays out, as does data
/// footage; none left, no new comp. Returns what went wrong. the new comp joins the
/// result's `comps` (the empty viewer's New Composition From Footage, an agent, opens it from there).
fn new_comp(s: &mut Session, r: &mut Value) -> Vec<String> {
    let items: Vec<ItemId> = imported(s, r)
        .into_iter()
        .map(ItemId)
        .filter(|i| {
            s.project.item(*i).is_some_and(|it| match &it.kind {
                ItemKind::Footage(f) => f.kind != FootageKind::Data,
                ItemKind::Solid(_) => true,
                ItemKind::Comp(_) | ItemKind::Folder => false,
            })
        })
        .collect();
    if items.is_empty() {
        return vec![];
    }
    s.state.project_selection = items;
    match s.execute("file.newCompFromSelection", json!({"single": true})) {
        Ok(made) => {
            let made = made["comps"].as_array().cloned().unwrap_or_default();
            if let Some(c) = r.get_mut("comps").and_then(Value::as_array_mut) {
                c.extend(made);
            }
            vec![]
        }
        Err(e) => vec![e.to_string()],
    }
}

/// File ▸ Import, all in one go (scripts and commands built on it); see [`import_cmd`].
pub(crate) fn import(s: &mut Session, p: &Value) -> Result<Value> {
    let pending = prepare_import(s, p)?;
    let probed = pending.sources.iter().map(|src| pending.prober.probe(src)).collect();
    add_footage(s, pending, probed)
}

/// An import whose layered files are already compositions: the files and image sequences left
/// to probe as footage, how, and what the import made so far.
struct PendingImport {
    sources: Vec<Source>,
    prober: Prober,
    comps: Vec<u64>,
    items: Vec<u64>,
    errors: Vec<String>,
    /// Hollistic projects merged in (`file.importProject` results); never added to a comp.
    projects: Vec<Value>,
    /// The folders picked: their files import into one bin each, named after the folder.
    folders: Vec<String>,
    /// What the import has to say (nothing found in a folder, files it left out).
    warnings: Vec<String>,
    /// The Project folder the items and bins go into (`folder`); `None` = the root.
    target: Option<ItemId>,
}

/// The bin (a project folder) for a file that came out of a picked folder, made on
/// first use; `None` for files that were picked one by one.
/// A subfolder's bin sits in the bin of the nearest folder above it that has one.
fn folder_bin(
    proj: &mut effectcraft_project::Project,
    folders: &[String],
    file: &str,
    bins: &mut Vec<(String, ItemId)>,
    target: Option<ItemId>,
) -> Option<ItemId> {
    let dir = std::path::Path::new(file).parent()?;
    let from = folders.iter().find(|f| std::path::Path::new(f.as_str()) == dir)?;
    if let Some((_, id)) = bins.iter().find(|(f, _)| f == from) {
        return Some(*id);
    }
    let name = dir.file_name().map_or_else(|| from.clone(), |n| n.to_string_lossy().into_owned());
    let above = dir.ancestors().skip(1).find_map(|a| bins.iter().find(|(f, _)| std::path::Path::new(f.as_str()) == a).map(|(_, id)| *id));
    let id = proj.add_item(&name, Label::Yellow, above.or(target), ItemKind::Folder);
    bins.push((from.clone(), id));
    Some(id)
}

/// Everything probing a file needs, apart from the session (it can run on a background thread).
struct Prober {
    importer: Option<std::sync::Arc<dyn crate::Importer>>,
    services: std::sync::Arc<dyn crate::Services>,
    /// Settings ▸ Import ▸ Report Missing Frames.
    report_missing_frames: bool,
    /// Settings ▸ Import ▸ Interpret Unlabeled Alpha As, for stills and for movies.
    still_alpha: Option<effectcraft_project::AlphaMode>,
    movie_alpha: Option<effectcraft_project::AlphaMode>,
    /// Image sequences' frames per second: the import's `frameRate`, or Settings ▸ Import ▸
    /// Sequence Footage.
    sequence_rate: effectcraft_time::FrameRate,
    /// PDF / Illustrator page (0-based).
    page: u32,
    /// Choose Layer: one layer of a Photoshop document.
    psd_layer: Option<Value>,
}

/// A file (or image sequence) probed as footage.
struct Probed {
    /// The Project panel name.
    name: String,
    footage: effectcraft_project::Footage,
    /// Its alpha is unlabeled and Settings say Ask User: open Interpret Footage.
    ask_alpha: bool,
    warning: Option<String>,
}

impl Prober {
    /// Probe a file or image sequence as footage; the error names the file.
    fn probe(&self, src: &Source) -> std::result::Result<Probed, String> {
        let path = src.path();
        let name = src.name();
        let fail = |e: String| format!("{path}: {e}");
        // Data files (JSON, CSV, TSV) for data-driven animation: kept as text in the project.
        if let Source::File(_) = src
            && let Some(f) = data_footage(self.services.as_ref(), path)
        {
            return f.map(|footage| Probed { name, footage, ask_alpha: false, warning: None }).map_err(fail);
        }
        let importer = self.importer.as_ref().ok_or_else(|| fail("media import is not available in this build".into()))?;
        // What the file's own import left out (a model's textures over the limits) is a warning too.
        let (mut f, mut warning) = match src {
            Source::File(_) => importer.probe_noting(path).map_err(fail)?,
            _ => (crate::sequence::probe(importer.as_ref(), src, self.sequence_rate).map_err(fail)?, None),
        };
        // Settings ▸ Import ▸ Report Missing Frames (numbered sequences).
        if f.kind == FootageKind::Sequence
            && !f.alphabetical
            && self.report_missing_frames
            && let Some(gaps) = crate::sequence::missing_report(&f.sequence)
        {
            let gaps = format!("{name}: {gaps} (the previous frame is held)");
            warning = Some(warning.map_or(gaps.clone(), |w| format!("{w}; {gaps}")));
        }
        // Settings ▸ Import ▸ Interpret Unlabeled Alpha As: images only (a 3D model renders its
        // own alpha, and audio and data have none).
        let mut ask_alpha = false;
        if matches!(f.kind, FootageKind::Still | FootageKind::Sequence | FootageKind::Video)
            && f.alpha != effectcraft_project::AlphaMode::Ignore
            && !alpha_is_labeled(path, &f.codec)
        {
            let setting = if f.kind == FootageKind::Video { self.movie_alpha } else { self.still_alpha };
            match setting {
                Some(a) => f.alpha = a,
                None => ask_alpha = true,
            }
        }
        // Page: another page of a PDF / Illustrator file.
        if self.page > 0 && matches!(f.codec.as_str(), "PDF" | "AI") {
            let doc = self
                .services
                .read_file(path)
                .map_err(|e| e.to_string())
                .and_then(|b| effectcraft_pdf::parse_page(&b, self.page as usize).map_err(|e| e.to_string()))
                .map_err(fail)?;
            (f.width, f.height) = doc.pixel_size();
            f.page = self.page;
        }
        // Choose Layer: one layer of a Photoshop document (document-sized).
        if let Some(sel) = &self.psd_layer
            && f.codec == "PSD"
        {
            let (index, name) = self
                .services
                .read_file(path)
                .ok()
                .and_then(|b| effectcraft_psd::Psd::parse(b).ok())
                .and_then(|d| find_psd_layer(&d, sel))
                .ok_or_else(|| fail(format!("no layer {sel}")))?;
            f.layer = Some(effectcraft_project::SourceLayer { index: index as u32, name, layer_size: false, embedded: None, placed: false });
        }
        Ok(Probed { name, footage: f, ask_alpha, warning })
    }
}

/// The start of the image-sequence rate note (shown as an info toast, not an error).
const SEQUENCE_RATE_NOTE: &str = "Image sequence imported at ";

/// The first part of an import: read the parameters, note the files as recent footage, and
/// import layered files (Photoshop, PDF, Illustrator, EPS) as compositions when `importAs` (or,
/// for dropped files, Default Drag Import As) asks for that. The other files are left to probe.
fn prepare_import(s: &mut Session, p: &Value) -> Result<PendingImport> {
    // The Project folder to import into.
    let target = match p.get("folder") {
        None | Some(Value::Null) => None,
        Some(v) => match v.as_u64().map(ItemId).filter(|i| s.project.item(*i).is_some_and(|x| x.is_folder())) {
            Some(id) => Some(id),
            None => return Err(bad("file.import", "folder: the id of a Project folder")),
        },
    };
    let paths: Vec<String> = match p.get("paths").or(p.get("path")) {
        Some(Value::Array(a)) => a.iter().filter_map(|v| v.as_str().map(str::to_string)).collect(),
        Some(Value::String(x)) => vec![x.clone()],
        _ => return Err(bad("file.import", "missing `paths`")),
    };
    // Photoshop documents as compositions (Import As: Composition / – Retain Layer Sizes).
    // Files dragged in follow Settings ▸ Import ▸ Default Drag Import As.
    let drag = p.get("drag").and_then(Value::as_bool).unwrap_or(false);
    let import_as = str_p(p, "importAs").unwrap_or(if drag { s.prefs.drag_import_as() } else { "footage" });
    for path in &paths {
        s.prefs.push_recent_footage(path);
    }
    s.save_prefs();
    let retain = match import_as {
        "footage" => None,
        "composition" | "comp" => Some(false),
        "compositionLayerSizes" | "compositionRetainLayerSizes" | "layerSizes" => Some(true),
        other => return Err(bad("file.import", format!("importAs: footage|composition|compositionLayerSizes, not `{other}`"))),
    };
    // PDF / Illustrator: which page (1-based, as in the Import dialog).
    let page = match p.get("page") {
        None | Some(Value::Null) => 0,
        Some(v) => match v.as_u64().or_else(|| v.as_f64().filter(|x| x.fract() == 0.0 && *x >= 1.0).map(|x| x as u64)) {
            Some(n) if n >= 1 => (n - 1) as u32,
            _ => return Err(bad("file.import", "page: a page number from 1")),
        },
    };
    let mut comps = vec![];
    let mut items = vec![];
    let mut errors = vec![];
    // Hollistic projects import as projects.
    let (project_paths, mut paths): (Vec<String>, Vec<String>) = paths.into_iter().partition(|x| super::import_project::is_project_path(x));
    let mut projects = vec![];
    for path in project_paths {
        match s.execute("file.importProject", json!({"path": path})) {
            Ok(r) => projects.push(r),
            Err(e) => errors.push(format!("{path}: {e}")),
        }
    }
    if let Some(retain) = retain {
        let mut rest = vec![];
        for path in paths {
            let bytes = match s.services.read_file(&path) {
                Ok(b) if effectcraft_psd::is_psd(&b) => b,
                Ok(b) if crate::vector::is_svg(&path, &b) || effectcraft_pdf::sniff(&b).is_some() => {
                    // PDF / Illustrator / EPS: one layer per file layer; SVG: per top-level
                    // element.
                    match import_vector_comp(s, &path, &b, page, retain) {
                        Ok((comp, made)) => {
                            comps.push(comp);
                            items.extend(made);
                        }
                        Err(e) => errors.push(e.to_string()),
                    }
                    continue;
                }
                _ => {
                    rest.push(path);
                    continue;
                }
            };
            match import_psd_comp(s, &path, bytes, retain) {
                Ok((comp, made, warnings)) => {
                    comps.push(comp);
                    items.extend(made);
                    errors.extend(warnings);
                }
                Err(e) => errors.push(format!("{path}: {e}")),
            }
        }
        paths = rest;
        // Composition imports already made their sources, so they bypass add_footage's
        // probed-footage refresh. Refresh them before any background probe job starts.
        for id in &items {
            if let Some(ItemKind::Footage(f)) = s.project.item(ItemId(*id)).map(|it| &it.kind) {
                s.forget_decoded(f);
            }
        }
    }
    // Numbered stills as image sequences (the Import dialog's "<format> Sequence" and Force
    // Alphabetical Order), at `frameRate` or Settings ▸ Import ▸ Sequence Footage.
    let opts = SequenceOptions::for_import(p);
    let fps = match p.get("frameRate") {
        None | Some(Value::Null) => s.prefs.import.sequence_fps,
        Some(v) => v.as_f64().filter(|x| *x > 0.0 && *x <= 999.0).ok_or_else(|| bad("file.import", "frameRate: frames per second, up to 999"))?,
    };
    // A picked folder is walked: its subfolders import too, each into its own bin.
    let picked: Vec<String> = paths.iter().filter(|p| s.services.is_dir(p)).cloned().collect();
    let mut folders: Vec<String> = vec![];
    let mut walked_paths: Vec<String> = vec![];
    let mut warnings = vec![];
    for path in &paths {
        if picked.contains(path) {
            let mut walked = crate::sequence::walk_folders(s.services.as_ref(), path);
            // The walk stops at a cap; say so.
            let cap = crate::sequence::MAX_IMPORT_FOLDERS;
            if walked.len() > cap {
                walked.truncate(cap);
                warnings.push(format!("{path} has more than {cap} folders: only the first {cap} were imported"));
            }
            for dir in walked {
                if !folders.contains(&dir) {
                    folders.push(dir.clone());
                    walked_paths.push(dir);
                }
            }
        } else {
            walked_paths.push(path.clone());
        }
    }
    let sources = crate::sequence::group(s.services.as_ref(), &walked_paths, opts);
    for dir in &folders {
        let skipped = crate::sequence::skipped_in_dir(s.services.as_ref(), dir);
        if !skipped.is_empty() {
            let shown = skipped.iter().take(5).cloned().collect::<Vec<_>>().join(", ");
            let more = if skipped.len() > 5 { format!(" and {} more", skipped.len() - 5) } else { String::new() };
            warnings.push(format!(
                "Skipped {} file{} in {dir} that can't be imported: {shown}{more}",
                skipped.len(),
                if skipped.len() == 1 { "" } else { "s" }
            ));
        }
    }
    // An image sequence plays at Settings ▸ Import ▸ Sequence Footage's rate, not the
    // open comp's: say so when they differ (one warning, the rate is shown, not changed).
    if p.get("frameRate").is_none_or(Value::is_null)
        && sources.iter().any(|src| matches!(src, Source::Sequence { .. }))
        && let Some(open) = s.active_comp().map(|c| c.frame_rate.as_f64())
        && (open - fps).abs() > 0.01
    {
        warnings.push(format!(
            "{SEQUENCE_RATE_NOTE}{fps} fps, but the open timeline runs at {open:.3} fps (Settings ▸ Import ▸ Sequence Footage sets the rate, or use File ▸ Clip Properties ▸ Edit Clip Properties...)"
        ));
    }
    for root in &picked {
        let found = sources.iter().any(|src| match src {
            Source::File(f) => std::path::Path::new(f).starts_with(root),
            Source::Sequence { files, .. } => files.iter().any(|f| std::path::Path::new(f).starts_with(root)),
        });
        if !found {
            warnings.push(format!("No footage found in {root}"));
        }
    }
    let prober = Prober {
        importer: s.importer.clone(),
        services: s.services.clone(),
        report_missing_frames: s.prefs.import.report_missing_frames,
        still_alpha: s.prefs.unlabeled_alpha(false),
        movie_alpha: s.prefs.unlabeled_alpha(true),
        sequence_rate: effectcraft_time::FrameRate::from_f64(fps),
        page,
        psd_layer: p.get("layer").cloned(),
    };
    Ok(PendingImport { sources, prober, comps, items, errors, projects, folders, warnings, target })
}

/// The last part of an import: add the probed files to the project (one undo step) and select
/// everything the import made, so the Project panel shows it.
fn add_footage(s: &mut Session, pending: PendingImport, probed: Vec<std::result::Result<Probed, String>>) -> Result<Value> {
    let PendingImport { comps, mut items, mut errors, projects, folders, mut warnings, target, .. } = pending;
    // A background import lands after its probe: the folder may be gone by then
    // (deleted, or another project opened), and an item under a missing folder is never shown.
    let target = target.filter(|t| s.project.item(*t).is_some_and(|i| i.is_folder()));
    let mut found = vec![];
    for r in probed {
        match r {
            Ok(f) => {
                warnings.extend(f.warning.clone());
                found.push(f);
            }
            Err(e) => errors.push(e),
        }
    }
    let mut asked: Vec<u64> = vec![];
    let made: Vec<ItemId> = comps.iter().map(|c| ItemId(*c)).collect();
    if !found.is_empty() {
        // The file may have been overwritten since an earlier import or project decoded it (the
        // media layer keys frames by path): a fresh import reads it again.
        for f in &found {
            s.forget_decoded(&f.footage);
            s.stored_paths.allow(&f.footage);
        }
        s.edit("Import", None, |proj, st| {
            let mut selection = made;
            let mut bins = vec![];
            for f in found {
                let name = f.name;
                let footage = f.footage;
                let name = match &footage.layer {
                    Some(l) => format!("{}/{name}", l.name),
                    None if footage.page > 0 => format!("{name} (Page {})", footage.page + 1),
                    None => name,
                };
                let label = match footage.kind {
                    FootageKind::Still | FootageKind::Sequence => Label::Lavender,
                    FootageKind::Audio => Label::SeaFoam,
                    FootageKind::Video | FootageKind::Model => Label::Aqua,
                    FootageKind::Data => Label::Sandstone,
                };
                let parent = folder_bin(proj, &folders, &footage.path, &mut bins, target).or(target);
                let id = proj.add_item(&name, label, parent, ItemKind::Footage(footage));
                items.push(id.0);
                if f.ask_alpha {
                    asked.push(id.0);
                }
                selection.push(id);
            }
            st.project_selection = selection;
            Ok(())
        })?;
    }
    if let Some(c) = comps.first() {
        s.open_comp(ItemId(*c));
    }
    for w in &warnings {
        // The image-sequence rate note is information, not an error.
        s.events.push(crate::Event::Toast { message: w.clone(), error: !w.starts_with(SEQUENCE_RATE_NOTE) });
    }
    // Ask User: the frontend opens Interpret Footage for footage with unlabeled alpha.
    if let Some(first) = asked.first() {
        s.events.push(crate::Event::Frontend { command: "file.interpretFootage".into(), params: json!({"item": first, "reason": "unlabeledAlpha"}) });
    }
    // Hollistic: "the file wasn't found", not "(os error 2)" (the system's own text is logged).
    let errors: Vec<String> = errors
        .into_iter()
        .map(|e| {
            let plain = crate::render_queue::plain_file_error(&e, false);
            if plain != e {
                log::info!("file.import: {e}");
            }
            plain
        })
        .collect();
    super::footage_proxy::after_import(s, &items); // Hollistic: Settings ▸ Import ▸ Make proxies for heavy clips on import
    let mut out = json!({"items": items, "comps": comps, "errors": errors, "warnings": warnings, "unlabeledAlpha": asked});
    if !projects.is_empty() {
        out["projects"] = Value::Array(projects);
    }
    Ok(out)
}

/// Whether a file format states how its alpha is stored (PNG, GIF, WebP and PSD are straight by
/// definition, OpenEXR premultiplied); TGA, TIFF and movies with alpha don't.
fn alpha_is_labeled(path: &str, codec: &str) -> bool {
    let ext = std::path::Path::new(path).extension().map(|e| e.to_string_lossy().to_ascii_lowercase()).unwrap_or_default();
    matches!(ext.as_str(), "png" | "gif" | "webp" | "psd" | "psb" | "exr" | "svg" | "jpg" | "jpeg" | "ai" | "pdf" | "eps") || codec.eq_ignore_ascii_case("PSD")
}

/// A Photoshop layer by index or name (pixel layers only).
fn find_psd_layer(d: &effectcraft_psd::Psd, sel: &Value) -> Option<(usize, String)> {
    let l = match sel {
        Value::Number(n) => d.layers.get(n.as_u64()? as usize)?,
        Value::String(name) => d.layers.iter().find(|l| &l.name == name)?,
        _ => return None,
    };
    Some((l.index, l.name.clone()))
}

/// Import a Photoshop document as a composition (one undo step). Returns (comp, items, warnings).
pub(crate) fn import_psd_comp(s: &mut Session, path: &str, bytes: Vec<u8>, retain: bool) -> Result<(u64, Vec<u64>, Vec<String>)> {
    let psd = effectcraft_psd::Psd::parse(bytes).map_err(|e| EngineError::Other(e.to_string()))?;
    let name = std::path::Path::new(path).file_stem().map(|n| n.to_string_lossy().to_string()).unwrap_or_else(|| "Photoshop".into());
    let rate = effectcraft_time::FrameRate::FPS_29_97;
    let secs = if s.prefs.import.still_footage == "seconds" { s.prefs.import.still_seconds } else { 10.0 };
    let duration = rate.snap_nearest(effectcraft_time::Tick::from_seconds_f64(secs));
    let layout = s.prefs.editing.layout();
    let r = s.edit("Import", None, |proj, st| {
        let r = crate::psd_import::import(proj, &psd, path, &name, retain, rate, duration);
        effectcraft_project::edit_sequence::adopt_items(proj, &r.items, &layout); // sequences
        st.project_selection = vec![r.comp];
        Ok(r)
    })?;
    let mut items = vec![r.folder.0];
    items.extend(r.items.iter().map(|i| i.0));
    Ok((r.comp.0, items, r.warnings))
}

/// Import page `page` of a PDF / Illustrator / EPS file as a composition (one undo step).
/// Returns (comp, items).
fn import_vector_comp(s: &mut Session, path: &str, bytes: &[u8], page: u32, retain: bool) -> Result<(u64, Vec<u64>)> {
    let mut name = std::path::Path::new(path).file_stem().map(|n| n.to_string_lossy().to_string()).unwrap_or_else(|| "Vector".into());
    if page > 0 {
        name = format!("{name} (Page {})", page + 1);
    }
    let rate = effectcraft_time::FrameRate::FPS_29_97;
    let secs = if s.prefs.import.still_footage == "seconds" { s.prefs.import.still_seconds } else { 10.0 };
    let duration = rate.snap_nearest(effectcraft_time::Tick::from_seconds_f64(secs));
    let layout = s.prefs.editing.layout();
    let (comp, folder, items) = s.edit("Import", None, |proj, st| {
        let r = crate::vector::import_vector_comp(proj, path, bytes, &name, page, retain, (rate, duration)).map_err(EngineError::Other)?;
        effectcraft_project::edit_sequence::adopt_items(proj, &[r.0], &layout); // a sequence
        st.project_selection = vec![r.0];
        Ok(r)
    })?;
    let mut out = vec![folder.0];
    out.extend(items.iter().map(|i| i.0));
    Ok((comp.0, out))
}

/// Extensions imported as data footage.
pub const DATA_EXTENSIONS: &[&str] = &["json", "csv", "tsv"];

/// A data footage item for `path` (JSON / CSV / TSV), `None` for other files.
pub(crate) fn data_footage(services: &dyn crate::Services, path: &str) -> Option<std::result::Result<effectcraft_project::Footage, String>> {
    let ext = std::path::Path::new(path).extension().and_then(std::ffi::OsStr::to_str).unwrap_or("").to_ascii_lowercase();
    if !DATA_EXTENSIONS.contains(&ext.as_str()) {
        return None;
    }
    Some((|| {
        let bytes = services.read_file(path).map_err(|e| e.to_string())?;
        let text = String::from_utf8(bytes).map_err(|_| "data files must be UTF-8 text".to_string())?;
        if ext == "json" {
            serde_json::from_str::<Value>(text.trim_start_matches('\u{feff}')).map_err(|e| format!("invalid JSON: {e}"))?;
        }
        Ok(effectcraft_project::Footage { path: path.to_string(), kind: FootageKind::Data, codec: ext.to_uppercase(), data: Some(text), ..Default::default() })
    })())
}

fn project_settings(s: &mut Session, p: &Value) -> Result<Value> {
    s.edit("Project Settings", None, |proj, _| {
        if let Some(b) = str_p(p, "bitDepth") {
            proj.settings.bit_depth = match b {
                "8" | "8bpc" | "8 bpc" => effectcraft_project::BitDepth::Bpc8,
                "16" | "16bpc" | "16 bpc" => effectcraft_project::BitDepth::Bpc16,
                "32" | "32bpc" | "32 bpc" => effectcraft_project::BitDepth::Bpc32,
                _ => return Err(bad("file.projectSettings", "bitDepth must be 8, 16 or 32")),
            };
        } else if let Some(n) = p.get("bitDepth").and_then(Value::as_u64) {
            proj.settings.bit_depth = match n {
                16 => effectcraft_project::BitDepth::Bpc16,
                32 => effectcraft_project::BitDepth::Bpc32,
                _ => effectcraft_project::BitDepth::Bpc8,
            };
        }
        if let Some(l) = p.get("linearize").and_then(Value::as_bool) {
            proj.settings.linearize = l;
        }
        if let Some(l) = p.get("blendLinear").or_else(|| p.get("blendColorsUsing1Gamma")).and_then(Value::as_bool) {
            proj.settings.blend_linear = l;
        }
        use effectcraft_project::{ColorEngine, ColorSpace, HdrMode};
        let cmd = "file.projectSettings";
        if let Some(e) = str_p(p, "colorEngine") {
            let engine = match e.to_ascii_lowercase().replace([' ', '-', '_'], "").as_str() {
                "adobe" | "adobemanaged" | "builtin" => ColorEngine::Adobe,
                "ocio" | "ociomanaged" => ColorEngine::Ocio,
                _ => return Err(bad(cmd, format!("colorEngine: adobe|ocio, not `{e}`"))),
            };
            if engine == ColorEngine::Ocio && proj.settings.color_engine != ColorEngine::Ocio {
                // The OCIO built-in config works in ACES and renders the display through its
                // tone-mapped view.
                if !proj.settings.working_space.is_some_and(|w| w.is_linear()) {
                    proj.settings.working_space = Some(ColorSpace::AcesCg);
                }
                if proj.settings.hdr == HdrMode::Clip {
                    proj.settings.hdr = HdrMode::ToneMap;
                }
            }
            proj.settings.color_engine = engine;
        }
        if let Some(w) = p.get("workingSpace") {
            let ids = ColorSpace::WORKING.iter().map(|c| c.id()).collect::<Vec<_>>().join("|");
            proj.settings.working_space = match w.as_str() {
                None | Some("none" | "None" | "") => None,
                Some(n) => Some(
                    ColorSpace::parse(n).filter(|c| ColorSpace::WORKING.contains(c)).ok_or_else(|| bad(cmd, format!("workingSpace: none|{ids}, not `{n}`")))?,
                ),
            };
        }
        if let Some(g) = p.get("workingGamma") {
            // After Effects takes 2.2 or 2.4 only (`app.project.workingGamma`).
            proj.settings.working_gamma = match g.as_f64() {
                Some(g) if (g - 2.2).abs() < 1e-6 => 2.2,
                Some(g) if (g - 2.4).abs() < 1e-6 => 2.4,
                _ => return Err(bad(cmd, format!("workingGamma: 2.2|2.4, not `{g}`"))),
            };
        }
        if proj.settings.color_engine == ColorEngine::Ocio && !proj.settings.working_space.is_some_and(|w| w.is_linear()) {
            return Err(bad(cmd, "the OCIO built-in config's working spaces are acescg and aces2065"));
        }
        if let Some(h) = str_p(p, "hdr") {
            proj.settings.hdr = match h.to_ascii_lowercase().replace([' ', '-', '_'], "").as_str() {
                "clip" | "off" | "none" => HdrMode::Clip,
                "compand" => HdrMode::Compand,
                "tonemap" | "tonemapped" => HdrMode::ToneMap,
                _ => return Err(bad(cmd, format!("hdr: clip|compand|toneMap, not `{h}`"))),
            };
        }
        if let Some(o) = p.get("outputSpace") {
            proj.settings.output_space = match o.as_str() {
                None | Some("none" | "None" | "" | "default") => None,
                Some(n) => Some(ColorSpace::parse(n).ok_or_else(|| bad(cmd, format!("outputSpace: srgb|rec709|rec2020|p3|rec2100pq|rec2100hlg, not `{n}`")))?),
            };
        }
        if let Some(r) = p.get("renderer").or_else(|| p.get("gpuAcceleration")) {
            proj.settings.gpu_acceleration = match r {
                Value::Bool(b) => *b,
                Value::String(s) => match effectcraft_render::Backend::parse(s) {
                    Some(effectcraft_render::Backend::Cpu) => false,
                    Some(_) => true,
                    None => return Err(bad("file.projectSettings", format!("renderer: gpu|software, not `{s}`"))),
                },
                _ => return Err(bad("file.projectSettings", "renderer: gpu|software")),
            };
        }
        if let Some(t) = str_p(p, "timeDisplay") {
            proj.settings.time_display = effectcraft_project::TimeDisplayStyle::parse(t)
                .ok_or_else(|| bad("file.projectSettings", format!("timeDisplay: timecode|frames|feet35|feet16, not `{t}`")))?;
        }
        if let Some(f) = p.get("frameStart") {
            // Frame Count: After Effects offers Start at 0 and Start at 1 only. Scripts and dialog
            // number fields may send `1.0`.
            proj.settings.frame_start = match f.as_f64() {
                Some(0.0) => 0,
                Some(1.0) => 1,
                _ => return Err(bad(cmd, format!("frameStart: 0|1, not `{f}`"))),
            };
        }
        Ok(())
    })?;
    Ok(serde_json::to_value(&s.project.settings).unwrap_or_default())
}

/// Video Rendering and Effects: report or set the renderer (GPU Acceleration when a GPU
/// adapter exists, else Software Rendering).
fn render_backend(s: &mut Session, p: &Value) -> Result<Value> {
    if let Some(b) = p.get("backend").or_else(|| p.get("renderer")) {
        let gpu = match b {
            Value::Bool(b) => *b,
            Value::String(v) => match effectcraft_render::Backend::parse(v) {
                Some(effectcraft_render::Backend::Cpu) => false,
                Some(_) => true,
                None => return Err(bad("render.backend", format!("backend: gpu|cpu, not `{v}`"))),
            },
            _ => return Err(bad("render.backend", "backend: gpu|cpu")),
        };
        if gpu != s.project.settings.gpu_acceleration {
            s.edit("Project Settings", None, |proj, _| {
                proj.settings.gpu_acceleration = gpu;
                Ok(())
            })?;
        }
    }
    Ok(backend_status(s))
}

/// The renderer setting and what renders with it.
pub fn backend_status(s: &Session) -> Value {
    let adapter = s.accel.as_ref().map(|a| a.name());
    let gpu = s.project.settings.gpu_acceleration;
    // Why it renders on the CPU.
    let why = if !gpu {
        Some("the project's renderer is Software Rendering".to_string())
    } else if adapter.is_none() {
        Some(s.accel_note.clone().unwrap_or_else(|| "no GPU compositor is attached".into()))
    } else {
        None
    };
    json!({
        "renderer": if gpu { "GPU Acceleration" } else { "Software Rendering" },
        "gpuAcceleration": gpu,
        "adapter": adapter,
        "active": if gpu && adapter.is_some() { "gpu" } else { "cpu" },
        "why": why,
    })
}

fn cycle_depth(s: &mut Session, _: &Value) -> Result<Value> {
    s.edit("Project Bit Depth", None, |proj, _| {
        proj.settings.bit_depth = proj.settings.bit_depth.next();
        Ok(())
    })?;
    Ok(json!(s.project.settings.bit_depth.label()))
}

pub fn specs() -> Vec<CommandSpec> {
    vec![
        cmd!("file.newProject", "New Project", ["File", "New"], Some("Cmd+Alt+N"), "{}", always, new_project),
        cmd!("file.openDemoProject", "Open Demo Project", ["Help"], None, "{}", always, demo),
        cmd!("file.open", "Open Project...", ["File"], Some("Cmd+O"), "{path}", always, open),
        cmd!("file.save", "Save", ["File"], Some("Cmd+S"), "{path?}", always, save),
        cmd!("file.saveAs", "Save As...", ["File", "Save As"], Some("Cmd+Shift+S"), "{path}", always, save_as),
        // Reachable without a path, so an untitled project returns Save's needs-a-path signal.
        cmd!("file.incrementAndSave", "Increment and Save", ["File"], Some("Cmd+Alt+Shift+S"), "{}", always, increment_save),
        cmd!("file.revert", "Revert", ["File"], None, "{}", has_path, revert),
        cmd!(
            "file.import",
            "Import Media...",
            ["File"],
            Some("Cmd+I"),
            "{paths: [string] (files or folders; a folder's subfolders import too, one bin per folder that holds footage), folder?: item id (custom: the Project folder to import into; default the root), sequence?: bool (the Sequence checkbox: true imports numbered stills of one run as one image sequence, one picked file bringing its whole run and several picked files that range; default false: picked or dropped files import as stills, as in After Effects; folders' runs import as sequences; false imports stills and a folder's files individually), alphabetical?: bool (Force Alphabetical Order: every image of that type in the folder, by name), frameRate?: fps (image sequences; default Settings ▸ Import ▸ Sequence Footage), importAs?: footage|composition|compositionLayerSizes (Photoshop, PDF, Illustrator and EPS files), layer?: name|index (footage of one Photoshop layer), page?: number from 1 (PDF / Illustrator page), drag?: bool (dropped files: Settings ▸ Import ▸ Default Drag Import As; files import as stills unless sequence), addToComp?: bool (also add them to the active comp, at time?, index?, position? as in layer.addItem), newComp?: bool (make one new composition of the footage and solids imported, as file.newCompFromSelection with single; a layered file imported as a composition is that composition and gets no other; takes precedence over addToComp), newSequence?: bool (custom: instead make one sequence of them end to end, matching the first file, and open it in Edit view), background?: bool (probe the files in a background job, jobs.list / jobs.wait; returns {job})}",
            always,
            // Settings > Import > Open the trim window after importing video.
            super::footage_trim::import_then_trim
        ),
        cmd!(
            "file.projectSettings",
            "Project Settings...",
            ["File"],
            Some("Cmd+Alt+Shift+K"),
            "{bitDepth?: 8|16|32, colorEngine?: adobe|ocio, workingSpace?: none|srgb|rec709|rec2020|p3|acescg|aces2065, workingGamma?: 2.2|2.4 (with no working space), linearize?, blendLinear?, hdr?: clip|compand|toneMap, outputSpace?: srgb|rec709|rec2020|p3|rec2100pq|rec2100hlg, renderer?: gpu|software, timeDisplay?: timecode|frames|feet35|feet16, frameStart?: 0|1 (Frame Count: Start at 0 / Start at 1)}",
            always,
            project_settings
        ),
        cmd!("file.cycleBitDepth", "Cycle Project Bit Depth", [], None, "{}", always, cycle_depth),
        cmd!("render.backend", "Video Rendering and Effects", [], None, "{backend?: gpu|cpu}", always, render_backend),
    ]
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    /// A project saved to a folder that isn't there says so, and nothing is written.
    #[test]
    fn saving_into_a_missing_folder_names_the_folder() {
        let mut s = crate::Session::default();
        let dir = std::env::temp_dir().join(format!("ec-save-missing-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join("Progres").join("show.ecproj");
        let e = s.execute("file.saveAs", json!({"path": path.to_string_lossy()})).unwrap_err().to_string();
        assert!(e.contains("doesn't exist") && e.contains("Progres"), "{e}");
        assert!(!path.exists() && s.path.is_none());
    }
}
