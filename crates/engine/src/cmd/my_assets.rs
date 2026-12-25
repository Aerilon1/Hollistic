//! Hollistic: **My Assets**: media the user stars once (a channel intro, end cards, subscribe
//! reminders, a logo, a music bed) and finds again in every project, in the Library's My Assets tab.
//!
//! - **Storage.** Starring copies the file into `<settings folder>/MyAssets/<kind>/` (`video`,
//!   `image`, `audio`) and lists it in `MyAssets/index.json`, so a portable copy keeps its assets
//!   in `HollisticData` with everything else. A file over [`LINK_OVER`] is linked instead (its
//!   original path is kept); when that file goes away, the asset shows as missing and
//!   `myAssets.relink` points it at the file's new place.
//! - **The index is hostile input.** An entry with a bad id, kind, file name (separators, `..`,
//!   device names) or link (relative, a network path) is skipped, so a damaged or hand-edited
//!   index can never make Hollistic read or delete a file outside the folder.
//! - **Every new project** (`file.newProject`, `project.setup`, `templates.create`, and Home's
//!   Start from footage) imports the assets marked "Add to every new project" into a `My Assets`
//!   folder of the Project panel ([`add_to_new_project`]); nothing goes on the timeline.
//!
//! Commands: `myAssets.list`, `myAssets.add {path | item}`, `myAssets.remove {id}`,
//! `myAssets.setAuto {id, on}`, `myAssets.import {id}`, `myAssets.addToTimeline {id, time?, track?}`,
//! `myAssets.relink {id, path}`, `myAssets.revealFolder {id?}`.

use std::path::{Path, PathBuf};

use effectcraft_color::Label;
use effectcraft_project::edit_sequence::{self, BarKind};
use effectcraft_project::{FootageKind, ItemId, ItemKind, Project};
use effectcraft_time::Tick;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::{CommandSpec, always, b_p, bad, comp_id, f_p, str_p};
use crate::{EngineError, Result, Session, cmd, query};

/// The settings-folder subfolder the assets and their index live in.
pub const DIR: &str = "MyAssets";
/// The list of assets, in [`DIR`].
pub const INDEX: &str = "index.json";
/// The Project panel folder assets are imported into.
pub const FOLDER: &str = "My Assets";
/// Files bigger than this are linked rather than copied (unless `link` says otherwise).
pub const LINK_OVER: u64 = 500 * 1024 * 1024;
/// An index bigger than this isn't read (a real one is a few hundred bytes per asset).
const MAX_INDEX_BYTES: u64 = 4 * 1024 * 1024;
/// Entries read from the index at most.
const MAX_ASSETS: usize = 2000;
/// The longest name kept.
const MAX_NAME: usize = 120;

/// What an asset is: the folder it is copied into.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    Video,
    Image,
    Audio,
}

impl Kind {
    pub fn dir(self) -> &'static str {
        match self {
            Kind::Video => "video",
            Kind::Image => "image",
            Kind::Audio => "audio",
        }
    }

    /// The kind of a file, from its extension (an animated GIF is a video).
    pub fn of_path(path: &str) -> Option<Kind> {
        match crate::media_browser::kind_of(path)? {
            "video" => Some(Kind::Video),
            "image" => Some(Kind::Image),
            "audio" => Some(Kind::Audio),
            _ => None,
        }
    }
}

/// One entry of `index.json`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Asset {
    pub id: String,
    pub name: String,
    pub kind: Kind,
    /// The copy's file name in `MyAssets/<kind>/` (empty for a linked asset).
    #[serde(default)]
    pub file: String,
    /// When it was starred (seconds since 1970).
    #[serde(default)]
    pub added: u64,
    /// "Add to every new project".
    #[serde(default)]
    pub auto_add: bool,
    /// A linked asset's file (an absolute path); `None` for a copy.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub linked: Option<String>,
    /// The file it was starred from (shows the star on that file and stops starring it twice).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
}

#[derive(Serialize, Deserialize)]
struct IndexFile {
    version: u32,
    assets: Vec<Asset>,
}

// ------------------------------------------------------------------------- the index

/// Windows device names: `MyAssets/video/CON.mp4` would open the console, not a file.
fn reserved(name: &str) -> bool {
    let stem = name.split('.').next().unwrap_or(name).trim_end().to_ascii_uppercase();
    matches!(stem.as_str(), "CON" | "PRN" | "AUX" | "NUL" | "CONIN$" | "CONOUT$")
        || (stem.len() == 4 && (stem.starts_with("COM") || stem.starts_with("LPT")) && stem.as_bytes().get(3).is_some_and(u8::is_ascii_digit))
}

/// A file name that stays inside its folder on every platform.
pub fn safe_file(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 255
        && !name.starts_with('.')
        && !name.ends_with(['.', ' '])
        && !name.chars().any(|c| matches!(c, '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|') || c.is_control())
        && !reserved(name)
}

fn safe_id(id: &str) -> bool {
    !id.is_empty() && id.len() <= 64 && id.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
}

/// A network path (`\\server\share`, `//server/share`): never read from the index, where it could
/// make Windows sign in to a server the index names.
fn network(path: &str) -> bool {
    path.starts_with("\\\\") || path.starts_with("//")
}

/// A shown name: no control characters, trimmed, at most [`MAX_NAME`] characters.
fn clean_name(name: &str) -> String {
    let n: String = name.chars().filter(|c| !c.is_control()).take(MAX_NAME).collect();
    n.trim().to_string()
}

/// `a` made safe to use, or `None` when it can't be.
fn checked(mut a: Asset) -> Option<Asset> {
    if !safe_id(&a.id) {
        return None;
    }
    match &a.linked {
        Some(l) => {
            if !Path::new(l).is_absolute() || network(l) || l.contains('\0') || Kind::of_path(l) != Some(a.kind) {
                return None;
            }
            a.file.clear();
        }
        None => {
            if !safe_file(&a.file) || Kind::of_path(&a.file) != Some(a.kind) {
                return None;
            }
        }
    }
    a.source = a.source.filter(|s| !s.contains('\0') && s.len() <= 4096);
    a.name = clean_name(&a.name);
    if a.name.is_empty() {
        a.name = Path::new(a.linked.as_deref().unwrap_or(&a.file)).file_stem().map_or_else(|| "Asset".into(), |s| s.to_string_lossy().into_owned());
    }
    Some(a)
}

/// How many damaged indexes are kept (`index.json.bad-<time>`), newest first.
pub const KEEP_BACKUPS: usize = 5;

/// What reading `index.json` found.
struct Read {
    assets: Vec<Asset>,
    /// The file is there but couldn't all be used (not readable, not JSON, the wrong shape, too
    /// big, or some entries skipped): it is kept as a backup before the next write, and the
    /// assets still in the kind folders are listed again.
    damaged: bool,
}

fn read_index(root: &Path) -> Read {
    let path = root.join(INDEX);
    let damaged = |why: &str| {
        log::warn!("My Assets: {} {why}; it is kept as a backup and the assets on disk are listed again", path.display());
        Read { assets: vec![], damaged: true }
    };
    let meta = match std::fs::symlink_metadata(&path) {
        Ok(m) => m,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Read { assets: vec![], damaged: false },
        Err(_) => return damaged("can't be read"),
    };
    if !meta.is_file() || meta.len() > MAX_INDEX_BYTES {
        return damaged("isn't a readable index");
    }
    let Ok(text) = std::fs::read_to_string(&path) else { return damaged("can't be read") };
    let Ok(v) = serde_json::from_str::<Value>(&text) else { return damaged("isn't valid JSON") };
    let Some(list) = v.get("assets").and_then(Value::as_array) else { return damaged("has no list of assets") };
    let mut seen = std::collections::HashSet::new();
    let mut out = vec![];
    for e in list.iter().take(MAX_ASSETS) {
        let Some(a) = serde_json::from_value::<Asset>(e.clone()).ok().and_then(checked) else { continue };
        if seen.insert(a.id.clone()) {
            out.push(a);
        }
    }
    let skipped = out.len() != list.len();
    if skipped {
        log::warn!("My Assets: {} entries of {} were skipped", list.len().saturating_sub(out.len()), path.display());
    }
    Read { assets: out, damaged: skipped }
}

/// A stable id for a file found on disk (the same on every read, so the list and a later command agree).
fn found_id(kind: Kind, file: &str) -> String {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in kind.dir().bytes().chain(*b"/").chain(file.bytes()) {
        h = (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
    }
    format!("r{h:016x}")
}

/// `assets` plus the copies in the kind folders that no entry lists (what a damaged index forgot),
/// named after their files, not added to new projects.
fn with_files_on_disk(root: &Path, mut assets: Vec<Asset>) -> Vec<Asset> {
    for kind in [Kind::Video, Kind::Image, Kind::Audio] {
        let Ok(rd) = std::fs::read_dir(root.join(kind.dir())) else { continue };
        let mut found: Vec<(String, u64)> = rd
            .flatten()
            .filter(|e| e.file_type().is_ok_and(|t| t.is_file()))
            .filter_map(|e| {
                let name = e.file_name().to_str()?.to_string();
                let added = e.metadata().ok()?.modified().ok()?.duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
                Some((name, added))
            })
            .filter(|(n, _)| safe_file(n) && Kind::of_path(n) == Some(kind))
            .collect();
        found.sort();
        for (file, added) in found {
            if assets.len() >= MAX_ASSETS {
                return assets;
            }
            if assets.iter().any(|a| a.linked.is_none() && a.kind == kind && a.file == file) {
                continue;
            }
            let id = found_id(kind, &file);
            if assets.iter().any(|a| a.id == id) {
                continue;
            }
            let name = clean_name(&Path::new(&file).file_stem().map_or_else(|| file.clone(), |n| n.to_string_lossy().into_owned()));
            assets.push(Asset { id, name, kind, file, added, auto_add: false, linked: None, source: None });
        }
    }
    assets
}

/// The assets in `root/index.json`, in their order; entries that aren't safe are skipped. When the
/// index is damaged, the copies still in the kind folders are listed too.
pub fn load(root: &Path) -> Vec<Asset> {
    let r = read_index(root);
    if r.damaged { with_files_on_disk(root, r.assets) } else { r.assets }
}

/// [`load`] before a change is written: a damaged index is first kept as `index.json.bad-<time>`
/// (the newest [`KEEP_BACKUPS`] are kept), so writing the list again never forgets what it held.
fn load_for_write(root: &Path, c: &str) -> Result<Vec<Asset>> {
    let r = read_index(root);
    if !r.damaged {
        return Ok(r.assets);
    }
    let path = root.join(INDEX);
    let stamp = now();
    let backup = (0..1000)
        .map(|n| root.join(if n == 0 { format!("{INDEX}.bad-{stamp}") } else { format!("{INDEX}.bad-{stamp}-{n}") }))
        .find(|p| !p.exists())
        .ok_or_else(|| bad(c, "too many damaged copies of the My Assets list"))?;
    // A copy, not a rename: the damaged file stays until the new list replaces it atomically.
    std::fs::copy(&path, &backup).map_err(|e| bad(c, format!("the My Assets list is damaged and couldn't be backed up ({e}); nothing was changed")))?;
    prune_backups(root);
    Ok(with_files_on_disk(root, r.assets))
}

/// Delete all but the newest [`KEEP_BACKUPS`] damaged copies.
fn prune_backups(root: &Path) {
    let Ok(rd) = std::fs::read_dir(root) else { return };
    let prefix = format!("{INDEX}.bad-");
    let mut backups: Vec<(std::time::SystemTime, PathBuf)> = rd
        .flatten()
        .filter(|e| e.file_name().to_str().is_some_and(|n| n.starts_with(&prefix)) && e.file_type().is_ok_and(|t| t.is_file()))
        .filter_map(|e| Some((e.metadata().ok()?.modified().ok()?, e.path())))
        .collect();
    backups.sort_by(|a, b| b.cmp(a));
    for (_, p) in backups.into_iter().skip(KEEP_BACKUPS) {
        let _ = std::fs::remove_file(p);
    }
}

/// The settings folder's `MyAssets` folder.
fn root(s: &Session, c: &str) -> Result<PathBuf> {
    s.config.as_ref().and_then(|c| c.dir()).map(|d| d.join(DIR)).ok_or_else(|| bad(c, "My Assets needs a settings folder, and this session has none"))
}

/// The `MyAssets` folder of this session's settings, if it has one (the frontend reads the list
/// for the Project panel's and the Media Browser's stars).
pub fn folder(s: &Session) -> Option<PathBuf> {
    s.config.as_ref().and_then(|c| c.dir()).map(|d| d.join(DIR))
}

fn save(s: &Session, root: &Path, assets: &[Asset], c: &str) -> Result<()> {
    let cfg = s.config.as_ref().ok_or_else(|| bad(c, "no settings store"))?;
    let text = serde_json::to_string_pretty(&IndexFile { version: 1, assets: assets.to_vec() }).map_err(|e| EngineError::Other(e.to_string()))?;
    let path = root.join(INDEX);
    cfg.files().write(&path, text.as_bytes()).map_err(|e| bad(c, format!("can't write {}: {e}", path.display())))
}

/// Where the asset's file is.
pub fn path_of(root: &Path, a: &Asset) -> PathBuf {
    match &a.linked {
        Some(l) => PathBuf::from(l),
        None => root.join(a.kind.dir()).join(&a.file),
    }
}

/// Whether `path` (a footage file) is starred: it is an asset's file, or the file one was starred from.
pub fn is_starred(root: &Path, assets: &[Asset], path: &str) -> bool {
    !path.is_empty() && assets.iter().any(|a| a.source.as_deref() == Some(path) || path_of(root, a) == Path::new(path))
}

/// The paths that show a star: every asset's file and the file it was starred from.
pub fn starred_paths(s: &Session) -> std::collections::HashSet<String> {
    let Some(root) = folder(s) else { return Default::default() };
    load(&root).iter().flat_map(|a| [Some(path_of(&root, a).to_string_lossy().into_owned()), a.source.clone()]).flatten().collect()
}

fn find<'a>(assets: &'a [Asset], p: &Value, c: &str) -> Result<&'a Asset> {
    let id = str_p(p, "id").ok_or_else(|| bad(c, "missing `id` (see myAssets.list)"))?;
    assets.iter().find(|a| a.id == id).ok_or_else(|| bad(c, format!("no asset `{id}` in My Assets")))
}

fn now() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

fn new_id(assets: &[Asset]) -> String {
    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64);
    loop {
        let id = format!("a{:x}", nanos ^ N.fetch_add(1, std::sync::atomic::Ordering::Relaxed).wrapping_mul(0x9E37_79B9));
        if !assets.iter().any(|a| a.id == id) {
            return id;
        }
    }
}

/// A file name for a copy of `src` that is safe ([`safe_file`]) and not taken in `dir`.
fn copy_name(dir: &Path, src: &str) -> String {
    let base = Path::new(src).file_name().map_or_else(|| "asset".into(), |n| n.to_string_lossy().into_owned());
    let (stem, ext) = match base.rsplit_once('.') {
        Some((s, e)) if !s.is_empty() && !e.is_empty() => (s.to_string(), format!(".{e}")),
        _ => (base.clone(), String::new()),
    };
    let ext: String = ext.chars().filter(|c| c.is_ascii_alphanumeric() || *c == '.').take(12).collect();
    let mut stem: String =
        stem.chars().map(|c| if matches!(c, '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|') || c.is_control() { '_' } else { c }).take(100).collect();
    stem = stem.trim_matches(['.', ' ']).to_string();
    if stem.is_empty() || reserved(&stem) {
        stem = format!("asset {stem}").trim().to_string();
    }
    for n in 1..10_000 {
        let name = if n == 1 { format!("{stem}{ext}") } else { format!("{stem} ({n}){ext}") };
        if safe_file(&name) && !dir.join(&name).exists() {
            return name;
        }
    }
    format!("{}{ext}", new_id(&[]))
}

/// Copy `src` into `dir` as a new file; its name.
fn copy_in(dir: &Path, src: &str, c: &str) -> Result<String> {
    std::fs::create_dir_all(dir).map_err(|e| bad(c, format!("can't make {}: {e}", dir.display())))?;
    let name = copy_name(dir, src);
    let tmp = dir.join(format!(".{name}.{}.part", std::process::id()));
    if let Err(e) = std::fs::copy(src, &tmp) {
        let _ = std::fs::remove_file(&tmp);
        return Err(bad(c, format!("can't copy {src}: {e}")));
    }
    if let Err(e) = std::fs::rename(&tmp, dir.join(&name)) {
        let _ = std::fs::remove_file(&tmp);
        return Err(bad(c, format!("can't copy {src}: {e}")));
    }
    Ok(name)
}

/// The listing row of an asset.
fn row(s: &Session, root: &Path, a: &Asset) -> Value {
    let path = path_of(root, a);
    let p = path.to_string_lossy().into_owned();
    let item = footage_item(&s.project, &p);
    json!({
        "id": a.id,
        "name": a.name,
        "kind": a.kind.dir(),
        "path": p,
        "autoAdd": a.auto_add,
        "linked": a.linked.is_some(),
        "missing": !path.is_file(),
        "added": a.added,
        "item": item.map(|i| i.0),
    })
}

// ------------------------------------------------------------------------- the project side

/// The footage item of the project that reads `path`.
fn footage_item(p: &Project, path: &str) -> Option<ItemId> {
    let mut ids: Vec<ItemId> = p.items.values().filter(|i| matches!(&i.kind, ItemKind::Footage(f) if f.path == path)).map(|i| i.id).collect();
    ids.sort_by_key(|i| i.0);
    ids.first().copied()
}

/// The Project panel's `My Assets` folder (at the root), made when there is none.
fn project_folder(s: &mut Session) -> Result<ItemId> {
    if let Some(id) = s.project.items.values().filter(|i| i.is_folder() && i.parent.is_none() && i.name == FOLDER).map(|i| i.id).min_by_key(|i| i.0) {
        return Ok(id);
    }
    s.edit("New Folder", None, |proj, _| Ok(proj.add_item(FOLDER, Label::Yellow, None, ItemKind::Folder)))
}

/// Whether the project holds nothing but its `My Assets` folder (what a new project starts with):
/// the frontend still offers Project Setup over such a project.
pub fn only_my_assets(p: &Project) -> bool {
    let folders: std::collections::HashSet<ItemId> =
        p.items.values().filter(|i| i.is_folder() && i.parent.is_none() && i.name == FOLDER).map(|i| i.id).collect();
    p.items.values().all(|i| folders.contains(&i.id) || i.parent.is_some_and(|f| folders.contains(&f)))
}

/// `path`'s footage item, imported into the `My Assets` folder when the project has none.
fn ensure_imported(s: &mut Session, path: &str, c: &str) -> Result<ItemId> {
    if let Some(i) = footage_item(&s.project, path) {
        return Ok(i);
    }
    let folder = project_folder(s)?;
    let r = s.execute("file.import", json!({"paths": [path], "folder": folder.0}))?;
    let err = r.get("errors").and_then(|e| e.get(0)).and_then(Value::as_str).unwrap_or("the file didn't import").to_string();
    r.get("items").and_then(|a| a.get(0)).and_then(Value::as_u64).map(ItemId).ok_or_else(|| bad(c, err))
}

/// Imports the assets marked "Add to every new project" that the project doesn't hold yet into its
/// `My Assets` folder (none go on a timeline). Returns what went wrong, in words.
fn import_auto_assets(s: &mut Session) -> Vec<String> {
    let Some(root) = folder(s) else { return vec![] };
    let mut paths = vec![];
    let mut problems = vec![];
    for a in load(&root).into_iter().filter(|a| a.auto_add) {
        let path = path_of(&root, &a);
        let p = path.to_string_lossy().into_owned();
        if !path.is_file() {
            problems.push(format!("“{}” can't be found", a.name));
        } else if footage_item(&s.project, &p).is_none() {
            paths.push(p);
        }
    }
    if !paths.is_empty() {
        let r = project_folder(s).and_then(|f| s.execute("file.import", json!({"paths": paths, "folder": f.0})));
        match r {
            Ok(r) => problems.extend(r.get("errors").and_then(Value::as_array).into_iter().flatten().filter_map(Value::as_str).map(str::to_string)),
            Err(e) => problems.push(e.to_string()),
        }
    }
    problems
}

fn note_problems(s: &mut Session, problems: &[String]) {
    if let Some(first) = problems.first() {
        let more = if problems.len() > 1 { format!(" (and {} more)", problems.len() - 1) } else { String::new() };
        s.events.push(crate::Event::Toast { message: format!("My Assets: {first}{more}. Open the Library's My Assets tab to fix it."), error: true });
    }
}

/// A project was just made: bring in the assets marked "Add to every new project". The project
/// still starts with nothing to undo and nothing to save. Never fails the new project.
pub(crate) fn add_to_new_project(s: &mut Session) {
    let before = s.project.clone();
    let problems = import_auto_assets(s);
    if !std::sync::Arc::ptr_eq(&before, &s.project) {
        s.history = Default::default();
        s.mark_saved();
    }
    note_problems(s, &problems);
}

/// Home's Start from footage made the project's first sequence: bring in the assets marked "Add to
/// every new project" as part of that step.
pub(crate) fn add_to_first_sequence(s: &mut Session) {
    if s.project.comps().count() == 1 {
        let problems = import_auto_assets(s);
        note_problems(s, &problems);
    }
}

// ------------------------------------------------------------------------- commands

fn list(s: &mut Session, _: &Value) -> Result<Value> {
    let Some(root) = folder(s) else { return Ok(json!({"folder": null, "assets": []})) };
    let rows: Vec<Value> = load(&root).iter().map(|a| row(s, &root, a)).collect();
    Ok(json!({"folder": root.to_string_lossy(), "assets": rows}))
}

/// The file and kind `myAssets.add` stars: the project item `item`, or the file `path`.
fn source_of(s: &Session, p: &Value, c: &str) -> Result<(String, Kind)> {
    const ONLY: &str = "only videos, pictures and sounds can go in My Assets";
    if let Some(v) = p.get("item").or_else(|| p.get("projectItem")).filter(|v| !v.is_null()) {
        let id = v.as_u64().map(ItemId).ok_or_else(|| bad(c, "item: a Project panel item id"))?;
        let it = s.project.item(id).ok_or_else(|| bad(c, "no such item"))?;
        let ItemKind::Footage(f) = &it.kind else { return Err(bad(c, ONLY)) };
        let path = s.stored_path(&f.path).map_err(|why| bad(c, crate::doc_path::refusal(&f.path, why)))?.to_string_lossy().into_owned();
        let kind = match f.kind {
            FootageKind::Still => Kind::Image,
            FootageKind::Audio => Kind::Audio,
            FootageKind::Video => Kind::of_path(&path).filter(|k| *k != Kind::Image).unwrap_or(if f.has_video { Kind::Video } else { Kind::Audio }),
            FootageKind::Sequence => return Err(bad(c, "image sequences can't go in My Assets yet")),
            FootageKind::Model | FootageKind::Data => return Err(bad(c, ONLY)),
        };
        return Ok((path, kind));
    }
    let path = str_p(p, "path").ok_or_else(|| bad(c, "missing `path` or `item`"))?.to_string();
    let kind = Kind::of_path(&path).ok_or_else(|| bad(c, ONLY))?;
    Ok((path, kind))
}

/// `myAssets.add {path | item, name?, link?, autoAdd?}`.
fn add(s: &mut Session, p: &Value) -> Result<Value> {
    const C: &str = "myAssets.add";
    let root = root(s, C)?;
    let (src, kind) = source_of(s, p, C)?;
    let meta = std::fs::metadata(&src).map_err(|e| bad(C, format!("can't read {src}: {e}")))?;
    if !meta.is_file() {
        return Err(bad(C, format!("{src} isn't a file")));
    }
    let mut assets = load_for_write(&root, C)?;
    if let Some(a) = assets.iter().find(|a| is_starred(&root, std::slice::from_ref(a), &src)) {
        return Ok(json!({"asset": row(s, &root, a), "already": true}));
    }
    let name = str_p(p, "name")
        .map(clean_name)
        .filter(|n| !n.is_empty())
        .unwrap_or_else(|| clean_name(&Path::new(&src).file_stem().map_or_else(|| "Asset".into(), |n| n.to_string_lossy().into_owned())));
    let abs = Path::new(&src).is_absolute() && !network(&src);
    let link = abs && b_p(p, "link").unwrap_or(meta.len() > LINK_OVER);
    let mut a = Asset {
        id: new_id(&assets),
        name,
        kind,
        file: String::new(),
        added: now(),
        auto_add: b_p(p, "autoAdd").unwrap_or(false),
        linked: None,
        source: Some(src.clone()),
    };
    if link {
        a.linked = Some(src.clone());
    } else {
        a.file = copy_in(&root.join(kind.dir()), &src, C)?;
    }
    assets.push(a.clone());
    if let Err(e) = save(s, &root, &assets, C) {
        if !link {
            let _ = std::fs::remove_file(path_of(&root, &a));
        }
        return Err(e);
    }
    s.toast(format!("Added “{}” to My Assets", a.name));
    Ok(json!({"asset": row(s, &root, &a), "linked": link}))
}

/// `myAssets.remove {id, deleteFile?}`: off the list; with `deleteFile` the copy is deleted too
/// (a linked file is never deleted). By default the copy stays, so projects that use it keep working.
fn remove(s: &mut Session, p: &Value) -> Result<Value> {
    const C: &str = "myAssets.remove";
    let root = root(s, C)?;
    let mut assets = load_for_write(&root, C)?;
    let a = find(&assets, p, C)?.clone();
    assets.retain(|x| x.id != a.id);
    save(s, &root, &assets, C)?;
    let mut deleted = false;
    if b_p(p, "deleteFile").unwrap_or(false) && a.linked.is_none() {
        // `checked` made sure the name stays inside the kind's folder.
        match std::fs::remove_file(path_of(&root, &a)) {
            Ok(()) => deleted = true,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => s.toast(format!("Couldn't delete the copy of “{}”: {e}", a.name)),
        }
    }
    Ok(json!({"id": a.id, "deleted": deleted}))
}

/// `myAssets.setAuto {id, on}`.
fn set_auto(s: &mut Session, p: &Value) -> Result<Value> {
    const C: &str = "myAssets.setAuto";
    let root = root(s, C)?;
    let mut assets = load_for_write(&root, C)?;
    let id = find(&assets, p, C)?.id.clone();
    let on = b_p(p, "on").ok_or_else(|| bad(C, "missing `on` (true or false)"))?;
    for a in assets.iter_mut().filter(|a| a.id == id) {
        a.auto_add = on;
    }
    save(s, &root, &assets, C)?;
    Ok(json!({"id": id, "autoAdd": on}))
}

/// The asset's file, which must be there.
fn present(root: &Path, a: &Asset, c: &str) -> Result<String> {
    let path = path_of(root, a);
    if !path.is_file() {
        return Err(bad(c, format!("“{}” can't be found. Relink it in the Library's My Assets tab.", a.name)));
    }
    Ok(path.to_string_lossy().into_owned())
}

/// `myAssets.import {id}`: into the project's `My Assets` folder (once). One undo step.
fn import(s: &mut Session, p: &Value) -> Result<Value> {
    const C: &str = "myAssets.import";
    let root = root(s, C)?;
    let assets = load(&root);
    let a = find(&assets, p, C)?;
    let path = present(&root, a, C)?;
    let item = super::app_more::grouped(s, "Import from My Assets", |s| ensure_imported(s, &path, C))?;
    Ok(json!({"item": item.0}))
}

fn has_sequence(s: &Session) -> std::result::Result<(), String> {
    if s.active_comp().is_some_and(|c| c.edit.is_some()) { Ok(()) } else { Err("open a sequence (the Edit view) first".into()) }
}

/// `myAssets.addToTimeline {comp?, id, time? (s), track?}`: imported (once) and placed at `time`
/// (default the playhead) on the first free track from `track`, as the Library's sounds and stickers
/// are: a sound on a free audio track, a picture or video on a free video track above the clips
/// there (its sound on a free audio track). Nothing is cut or pushed. One undo step.
fn add_to_timeline(s: &mut Session, p: &Value) -> Result<Value> {
    const C: &str = "myAssets.addToTimeline";
    let cid = comp_id(s, p)?;
    if !s.project.comp(cid).is_some_and(|c| c.edit.is_some()) {
        return Err(bad(C, "the composition is not a sequence"));
    }
    let root = root(s, C)?;
    let assets = load(&root);
    let a = find(&assets, p, C)?;
    let path = present(&root, a, C)?;
    let at = f_p(p, "time").filter(|t| t.is_finite()).map(Tick::from_seconds_f64);
    let track = p.get("track").or_else(|| p.get("lane")).and_then(Value::as_u64).map(|l| l.min(64) as u16);
    let still = Tick::from_seconds_f64(s.prefs.editing.still_seconds(s.prefs.import.still_seconds));
    super::app_more::grouped(s, "Add from My Assets", |s| {
        let item = ensure_imported(s, &path, C)?;
        let it = s.project.item(item).ok_or_else(|| bad(C, "the import made no item"))?;
        let (video, audio) = match &it.kind {
            ItemKind::Footage(f) => (f.has_video || f.kind == FootageKind::Still, f.has_audio),
            _ => (true, false),
        };
        let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
        let fr = comp.frame_rate;
        let t = fr.snap_nearest(at.unwrap_or_else(|| s.time_of(cid))).max(Tick::ZERO);
        let dur = it.duration().filter(|d| *d > Tick::ZERO).unwrap_or(still);
        let dur = fr.snap_nearest(dur).max(fr.frame_duration());
        let lay = edit_sequence::layout(&s.project, comp);
        let mut q = json!({"comp": cid.0, "item": item.0, "time": t.seconds(), "mode": "overwrite"});
        let lane = if video {
            let from = track.unwrap_or_else(|| {
                lay.bars
                    .iter()
                    .filter(|b| b.kind == BarKind::Video && comp.layer(b.layer).is_some_and(|l| l.in_point <= t && l.out_point > t))
                    .map(|b| b.lane.saturating_add(1))
                    .max()
                    .unwrap_or(0)
            });
            let lane = super::edit_tracks::free_lane(comp, &lay, false, t, dur, from).ok_or_else(|| bad(C, "no video track is free there"))?;
            if audio {
                let al = super::edit_tracks::free_lane(comp, &lay, true, t, dur, 0).ok_or_else(|| bad(C, "no audio track is free there"))?;
                q["audioLane"] = json!(al);
            }
            lane
        } else {
            super::edit_tracks::free_lane(comp, &lay, true, t, dur, track.unwrap_or(0)).ok_or_else(|| bad(C, "no audio track is free there"))?
        };
        q["lane"] = json!(lane);
        let r = s.execute("clip.add", q)?;
        Ok(json!({"item": item.0, "layer": r["layer"].clone(), "lane": lane}))
    })
}

/// `myAssets.relink {id, path}`: a linked asset points at `path`; a copied one gets a fresh copy of it.
fn relink(s: &mut Session, p: &Value) -> Result<Value> {
    const C: &str = "myAssets.relink";
    let root = root(s, C)?;
    let mut assets = load_for_write(&root, C)?;
    let a = find(&assets, p, C)?.clone();
    let path = str_p(p, "path").ok_or_else(|| bad(C, "missing `path`"))?.to_string();
    if !Path::new(&path).is_file() {
        return Err(bad(C, format!("{path} isn't a file")));
    }
    if Kind::of_path(&path) != Some(a.kind) {
        return Err(bad(C, format!("“{}” is a {} file; pick a {} file", a.name, a.kind.dir(), a.kind.dir())));
    }
    let mut new = a.clone();
    new.source = Some(path.clone());
    if a.linked.is_some() && Path::new(&path).is_absolute() && !network(&path) {
        new.linked = Some(path.clone());
    } else {
        new.linked = None;
        new.file = copy_in(&root.join(a.kind.dir()), &path, C)?;
    }
    for x in assets.iter_mut().filter(|x| x.id == a.id) {
        *x = new.clone();
    }
    save(s, &root, &assets, C)?;
    Ok(json!({"asset": row(s, &root, &new)}))
}

/// `myAssets.revealFolder {id?}`: the My Assets folder (or the folder an asset's file is in) in the
/// file manager.
fn reveal(s: &mut Session, p: &Value) -> Result<Value> {
    const C: &str = "myAssets.revealFolder";
    let root = root(s, C)?;
    std::fs::create_dir_all(&root).map_err(|e| bad(C, format!("can't make {}: {e}", root.display())))?;
    let dir = match str_p(p, "id") {
        Some(_) => {
            let assets = load(&root);
            let a = find(&assets, p, C)?;
            path_of(&root, a).parent().map(Path::to_path_buf).filter(|d| d.is_dir()).unwrap_or_else(|| root.clone())
        }
        None => root,
    };
    let url = super::layer_menu::file_url(&dir.to_string_lossy());
    s.events.push(crate::Event::OpenUrl(url.clone()));
    Ok(json!({"path": dir.to_string_lossy(), "url": url}))
}

pub fn specs() -> Vec<CommandSpec> {
    vec![
        query!(
            "myAssets.list",
            "My Assets",
            "{} → {folder, assets: [{id, name, kind: video|image|audio, path, autoAdd, linked, missing, added, item?}]}",
            list
        ),
        cmd!(
            "myAssets.add",
            "Star to My Assets",
            [],
            None,
            "{path? | item? (a Project panel footage item), name?, link?: bool (default: link files over 500 MB, copy the rest), autoAdd?: bool}",
            always,
            add
        ),
        cmd!("myAssets.remove", "Remove from My Assets", [], None, "{id, deleteFile?: bool (also delete the copy; default false)}", always, remove),
        cmd!("myAssets.setAuto", "Add to Every New Project", [], None, "{id, on: bool}", always, set_auto),
        cmd!("myAssets.import", "Import from My Assets", [], None, "{id}", always, import),
        cmd!("myAssets.addToTimeline", "Add from My Assets", [], None, "{comp?, id, time? (s; default the playhead), track?}", has_sequence, add_to_timeline),
        cmd!("myAssets.relink", "Relink My Asset", [], None, "{id, path}", always, relink),
        cmd!("myAssets.revealFolder", "Show My Assets Folder", [], None, "{id?}", always, reveal),
    ]
}

#[cfg(test)]
mod tests;
