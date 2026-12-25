//! File access confinement for automation (`effectcraft-cli mcp --automation-read-root DIR
//! --automation-write-root DIR`, as in PhotoCraft): an agent may only read files under a read
//! root (or a write root) and only write under a write root.
//!
//! Every engine command an agent runs ([`crate::Backend::exec`], also each step of an
//! `engine.batch`) is checked before it runs: its file parameters must be absolute paths inside
//! the roots (symbolic links resolved, no `..`), any other absolute path in its file parameters too,
//! and commands that write to a file they are not given (Save, Increment and Save, rendering the
//! Render Queue) are checked against where they would write. Queueing a render without naming
//! its output needs a saved project, because the default output of an unsaved one is the home
//! folder. In a headless session the footage and other files a project or an imported file names
//! are read only inside the roots ([`ConfinedFootage`], [`ConfinedServices`]). Commands that run
//! code or open other applications (scripts, ScriptUI panels and the events that reach them,
//! Execute File, Reveal in Finder…) are refused while confined, as is granting scripts the file
//! and network access the user withheld.

use std::path::{Component, Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use effectcraft_engine::Services;
use effectcraft_engine::project::{Footage, ItemId};
use effectcraft_engine::raster::Image;
use effectcraft_engine::render::{FloatCurve, FootageSource};
use effectcraft_engine::time::Tick;
use serde_json::Value;

use crate::{Error, Result};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Access {
    Read,
    Write,
}

/// The folders an agent may read and write.
#[derive(Clone, Debug)]
pub struct Confinement {
    read: Vec<PathBuf>,
    write: Vec<PathBuf>,
    /// The drives and shares the roots are on, as given and resolved ([`volume`]).
    volumes: Vec<String>,
}

/// Commands that run code, act outside the project or open other applications, besides the
/// commands that run scripts ([`effectcraft_engine::commands::scripts::RUNS_SCRIPTS`]).
const REFUSED: &[&str] = &[
    "file.installScript",
    "file.installScriptUIPanel",
    "file.uninstallScript",
    // A ScriptUI panel's script runs when the panel opens, when an event reaches one of its
    // controls, and when one of its `app.scheduleTask` tasks comes due.
    "window.scriptPanel",
    "window.restoreScriptPanels",
    "script.runTasks",
    "scriptui.click",
    "scriptui.set",
    "scriptui.mouse",
    "scriptui.close",
    "file.executeFile",
    "file.revealInFinder",
    "layer.openSource",
    "help.revealLogFile",
    // Hands the footage file to the platform's default application.
    "edit.editOriginal",
    "file.autoSave",
    // They point the ML worker at a folder it loads DLLs from (and rewrite
    // runtime.json): code an agent must not plant.
    "ai.chooseRuntimeFolder",
    "ai.chooseModelsFolder",
    // Watch Folder renders the projects it finds to the outputs they name and writes status
    // files into the watched folder: neither is a path the agent gives, so neither is checked.
    "file.watchFolder",
    "file.watchFolder.poll",
];

/// Most numbered folders `check_render_folder` inspects for one output; more are refused.
const MAX_NUMBERED_FOLDERS: usize = 4096;

/// Commands that read files named by these parameters.
const READS: &[(&str, &[&str])] = &[
    ("file.open", &["path"]),
    ("file.openRecent", &["path"]),
    ("file.import", &["path", "paths"]),
    ("file.importMultiple", &["paths"]),
    ("file.importRecent", &["path"]),
    ("file.replaceFootage", &["path"]),
    ("file.relinkFootage", &["folder"]),
    ("file.setProxy", &["path"]),
    ("anim.applyPreset", &["path"]),
    ("anim.applyRecentPreset", &["path"]),
    ("keys.rpfCameraImport", &["path"]),
    ("essential.importTemplate", &["path"]),
    ("view.importGuides", &["path"]),
    ("shortcuts.import", &["path"]),
    ("mediaBrowser.go", &["path"]),
    ("mediaBrowser.addFavorite", &["path"]),
    // These read the files they are given but were missing, so a relative path went
    // unchecked.
    ("essential.templateInfo", &["path"]),
    ("file.importProject", &["path"]),
    ("footage.relink", &["path"]),
    ("layer.newModel", &["path"]),
    ("mediaBrowser.fileInfo", &["path"]),
    ("mediaBrowser.list", &["path"]),
    ("mediaBrowser.import", &["paths"]),
    ("mediaBrowser.removeFavorite", &["path"]),
    ("face.model.install", &["path"]),
    ("roto.model.install", &["path"]),
    // Looks up what the file at `path` is (writable roots are readable too).
    ("file.checkOutput", &["path"]),
    // Reads the template at `path`; what it writes is in `MIXED_WRITES`.
    ("templates.create", &["path"]),
];

/// Commands that read some parameters (listed in [`READS`]) and write others.
const MIXED_WRITES: &[(&str, &[&str])] = &[("templates.create", &["projectPath", "footageDir"])];

/// Commands that write files named by these parameters.
const WRITES: &[(&str, &[&str])] = &[
    ("file.save", &["path"]),
    ("file.saveAs", &["path"]),
    ("file.saveCopy", &["path"]),
    ("file.saveCopyAsXml", &["path"]),
    ("file.collectFiles", &["folder"]),
    // This query checks a proposed write destination, so it follows write confinement.
    ("file.checkOutput", &["path"]),
    ("comp.saveFrameAs", &["path"]),
    ("comp.saveFrameAsPsd", &["path"]),
    ("comp.saveFrameAsExr", &["path"]),
    ("anim.savePreset", &["path"]),
    ("view.exportGuides", &["path"]),
    ("render.saveCurrentPreview", &["path"]),
    ("render.preRender", &["output"]),
    ("essential.exportTemplate", &["path"]),
    ("shortcuts.export", &["path"]),
    ("renderQueue.add", &["output", "path"]),
    ("journal.export", &["path"]),
    ("help.exportRepro", &["path"]),
    // `path` / `output` may also be a file-name template, as for render.preRender.
    ("file.createProxy", &["path", "output"]),
];

// Writers and readers the tables above missed, upstream's and the fork's.
/// Commands that write files named by these parameters (besides [`WRITES`]).
const CUSTOM_WRITES: &[(&str, &[&str])] = &[
    // Hollistic: footage proxies and screen / webcam recordings write into `folder`.
    ("media.makeProxy", &["folder"]),
    ("record.start", &["folder"]),
    ("contentFill.generate", &["outputDir"]),
    ("layer.newContentAwareFill", &["outputDir"]),
    ("captions.export", &["path"]),
    ("curves.export", &["path"]),
    // Upstream writers the tables missed. A template's project and its extracted footage;
    // a proxy's or an extra output module's file (a read root is not enough).
    ("templates.create", &["projectPath", "footageDir"]),
    ("file.createProxy", &["path", "output"]),
    ("render.addOutputModule", &["output", "path"]),
    // The fork's exporters of a look and of caption themes (a read root is not enough).
    ("looks.export", &["path"]),
    ("captions.exportThemes", &["path"]),
    // Importers that write the file's embedded images / media beside it (as
    // `layer.create {op: shapesFromVector}`): the file must be in a write root.
    ("essential.importTemplate", &["path"]),
    // Record Voice-Over writes the take (a WAV file) into `folder`.
    ("audio.record.start", &["folder"]),
];

/// Commands that read files named by these parameters (besides [`READS`]).
const CUSTOM_READS: &[(&str, &[&str])] = &[
    ("captions.import", &["path"]),
    ("curves.import", &["path"]),
    ("file.importProject", &["path"]),
    ("file.importFilmora", &["path"]),
    ("templates.create", &["path"]), // An `.ectemplate` file
    ("looks.import", &["path"]),
    ("captions.importThemes", &["path"]),
    ("captions.script", &["path"]), // A `.txt` script
    // Readers the tables missed (a relative path or `..` went unchecked).
    ("footage.relink", &["path"]),
    ("layer.newModel", &["path"]),
    ("file.importAndTrim", &["paths"]),
    ("mediaBrowser.import", &["paths", "path"]),
    ("mediaBrowser.list", &["path"]),
    ("mediaBrowser.fileInfo", &["path"]),
    ("essential.templateInfo", &["path"]),
    // The looks commands read the single-effect preset files in `presetsDir`
    // (`looks.delete` / `looks.rename` are refused outright, `CUSTOM_REFUSED`).
    ("looks.list", &["presetsDir"]),
    ("looks.favourite", &["presetsDir"]),
    ("looks.export", &["presetsDir"]),
    ("effect.applyLook", &["presetsDir"]),
    ("effect.applyWithLook", &["presetsDir"]),
    // My Assets copies (or links) the file into the settings folder's MyAssets, like
    // `looks.import` copies a preset into the presets folder.
    ("myAssets.add", &["path"]),
    ("myAssets.relink", &["path"]),
];

/// Commands that read the files named by keys of each object in an array
/// parameter: `tts.placeAll` imports every `lines[].path` (through `tts.place`'s code, so its
/// row in [`CUSTOM_READS`] never runs).
const CUSTOM_NESTED_READS: &[(&str, &str, &[&str])] = &[];

/// Parameters read as a file when given a non-empty string, where "" means
/// "clear it" (so they can't be [`CUSTOM_READS`] rows): `view.customRgb` reads its `icc` profile.
const CUSTOM_READS_UNLESS_EMPTY: &[(&str, &[&str])] = &[("view.customRgb", &["icc"])];

/// Writers whose output folder defaults to one beside the project or in the temporary folder:
/// while confined, the folder must be given (and inside a write root).
/// Record Voice-Over's takes default to a folder beside the project (or the app's data folder).
const CUSTOM_NEEDS_TARGET: &[(&str, &str)] =
    &[("contentFill.generate", "outputDir"), ("layer.newContentAwareFill", "outputDir"), ("audio.record.start", "folder")];

/// Commands that download, run the AI runtime's programs or write into the settings folder's
/// voice library (as `file.installScript` writes into the Scripts folder).
/// Also the user templates folder (Save as Template) and the models folder (Roto Brush and
/// Face Tracking models: install, download with the system curl, remove).
const CUSTOM_REFUSED: &[&str] = &[
    "templates.saveAs",
    "roto.model.install",
    "roto.model.download",
    "roto.model.remove",
    "face.model.install",
    "face.model.download",
    "face.model.remove",
    // Dub to English's voice model: downloaded with the system curl into the models folder.
    "captions.dubVoice.download",
    // AI components: downloaded with the system curl into the models / AI libraries folders,
    // or deleted from them.
    "setup.download",
    "setup.remove",
    "setup.autoDownload",
    // The watch renders every project dropped in the folder (outputs wherever each project's
    // Render Queue says) and writes a status file beside each, like `file.autoSave`.
    "file.watchFolder",
    // Poll Watch Folder renders a folder's projects too (`folder`, or the watched one).
    "file.watchFolder.poll",
    // Open the file manager or a file's own application (as `file.revealInFinder`,
    // `layer.openSource`), run script code (the `script_ui` tool is refused already) or delete a
    // user template's file (as `templates.saveAs` writes one).
    "layer.revealInFinder",
    "edit.editOriginal",
    "cache.openFolder",
    "window.scriptPanel",
    "window.restoreScriptPanels",
    "script.runTasks",
    "scriptui.click",
    "scriptui.set",
    "scriptui.mouse",
    "scriptui.close",
    "templates.delete",
    // Delete or rename an entry of the user's libraries kept in the settings folder (looks,
    // caption themes, curve presets): the entry is lost, and it isn't the agent's to lose. The
    // additive saves (`effect.saveLook`, `captions.saveTheme`, `looks.favourite`) stay allowed:
    // they add an entry and remove nothing (`curves.savePreset` replaces a preset of the same
    // name: `Lookup::CurvePresets`).
    "looks.delete",
    "looks.rename",
    "captions.deleteTheme",
    "curves.deletePreset",
    // Wipe what the user keeps in the settings file: every setting or page of them, every
    // keyboard shortcut (or one binding back to its default), the saved composition presets
    // (`comp.savePreset` replaces one of its name: `Lookup::CompPresets`) and the recent lists.
    // `prefs.set` (one value at a time) and the additive shortcut presets stay allowed.
    "prefs.reset",
    "shortcuts.reset",
    "comp.deletePreset",
    "file.clearRecent",
    "file.clearRecentFootage",
    "anim.clearRecentPresets",
    // The saved workspaces (a frontend command run over the bridge): Save Changes
    // overwrites the current one, Save as New one of the same name (the names are the window's,
    // not looked up), Edit deletes or renames one.
    "window.saveWorkspace",
    "window.saveWorkspaceAs",
    "window.editWorkspaces",
];

/// `prefs.set` reaches every value of the settings file by its dotted (or `/`) key,
/// so a whole page or list (an object or array value) resets or empties it, and the saved
/// composition presets and the recent and favourite lists are themselves settings values; a
/// lower `general.recentItems` truncates Open Recent. Refused while confined: they are what
/// `prefs.reset`, `comp.deletePreset` and the recent-list clears would lose.
fn wiping_prefs_set(id: &str, params: &Value) -> bool {
    const KEPT: &[&str] = &["compPresets", "recentProjects", "recentFootage", "recentPresets", "recentFonts", "effectsFavorites"];
    if id != "prefs.set" {
        return false;
    }
    let mut pairs: Vec<(&str, &Value)> = params.get("values").and_then(Value::as_object).into_iter().flatten().map(|(k, v)| (k.as_str(), v)).collect();
    if let Some(k) = params.get("key").and_then(Value::as_str) {
        pairs.push((k, params.get("value").unwrap_or(&Value::Null)));
    }
    pairs.iter().any(|(k, v)| {
        let key = k.replace('/', ".");
        v.is_object() || v.is_array() || KEPT.contains(&key.split('.').next().unwrap_or_default()) || key == "general.recentItems"
    })
}

/// The keyboard shortcut preset operations that remove or rename a preset of the user's.
/// `select` (also the default op), `new` and `duplicate` add or switch and lose nothing; any
/// other op is refused (`delete`, `rename`, and an unknown one, which the engine rejects anyway).
fn destructive_shortcut_preset(id: &str, params: &Value) -> bool {
    id == "shortcuts.preset" && !matches!(params.get("op").and_then(Value::as_str), None | Some("select" | "new" | "duplicate"))
}

/// The library imports that replace the user's entries of the same name (`{replace: true}`)
/// instead of adding beside them. The additive form stays allowed.
fn replacing_import(id: &str, params: &Value) -> bool {
    matches!(id, "curves.import" | "curves.importScriptUi") && params.get("replace").is_some_and(|v| !v.is_null() && v != &Value::Bool(false))
}

/// Update Caption Theme from the track overwrites the user theme the track's
/// copy came from (any library id the project names). `captions.saveTheme` adds a new one.
fn overwriting_theme_update(id: &str, params: &Value) -> bool {
    id == "captions.updateTheme" && params.get("from").and_then(Value::as_str) != Some("library")
}

/// A curve preset name as `curves.savePreset` keeps it (`clean_name` in
/// `effectcraft-retime`'s `curves.rs`: trimmed, no control characters, at most 64 characters).
fn curve_preset_name(name: &str) -> String {
    let n: String = name.trim().chars().filter(|c| !c.is_control()).take(64).collect();
    n.trim().to_string()
}

/// `templates.create` from a template file or a user template extracts its embedded
/// footage beside `projectPath`, else into the settings folder: while confined, one of them
/// must be given (a built-in template id embeds no footage).
fn template_needs_target(id: &str, params: &Value) -> bool {
    let given = |k: &str| params.get(k).and_then(Value::as_str).is_some_and(|v| !v.is_empty());
    id == "templates.create"
        && (given("path") || params.get("id").and_then(Value::as_str).is_some_and(|i| i.starts_with("user/")))
        && !given("projectPath")
        && !given("footageDir")
}

/// `cache.purge {kind: depth}` empties the depth-map cache that
/// `depth.deleteMaps` deletes one clip's maps from, every clip's at once (refused as it is). The
/// purges of every kind (`cache.purge` without `kind` or `all`, `edit.purge`) run with
/// `keepDepth` instead ([`keep_depth_maps`]).
fn depth_cache_purge(id: &str, params: &Value) -> bool {
    id == "cache.purge" && params.get("kind").and_then(Value::as_str).is_some_and(|k| k.trim().eq_ignore_ascii_case("depth"))
}

/// The cache purges as a confined agent runs them: `cache.purge` and
/// `edit.purge` (alone or as a batch step) get `keepDepth: true`, whatever was given, so every
/// other cache still goes and the computed depth maps stay. Other commands pass unchanged.
pub fn keep_depth_maps(id: &str, mut params: Value) -> Value {
    match id {
        "cache.purge" | "edit.purge" => {
            if !params.is_object() {
                params = Value::Object(Default::default());
            }
            if let Some(o) = params.as_object_mut() {
                o.insert("keepDepth".into(), Value::Bool(true));
            }
        }
        "engine.batch" => {
            for step in params.get_mut("steps").and_then(Value::as_array_mut).into_iter().flatten() {
                let Some(inner) = step.get("command").or_else(|| step.get("id")).and_then(Value::as_str).map(str::to_string) else { continue };
                let Some(o) = step.as_object_mut() else { continue };
                let inner_params = o.remove("params").unwrap_or(Value::Null);
                let kept = keep_depth_maps(&inner, inner_params);
                if !kept.is_null() {
                    o.insert("params".into(), kept);
                }
            }
        }
        _ => {}
    }
    params
}

/// `layer.create {op: shapesFromVector}` writes the vector file's embedded images as PNGs
/// beside it. The file isn't a parameter (the layers name it), so the op is refused outright.
fn vector_images_op(id: &str, params: &Value) -> bool {
    id == "layer.create" && params.get("op").and_then(Value::as_str) == Some("shapesFromVector")
}

/// Commands that write where they are not told: the project's file, the Render Queue's outputs.
const IMPLICIT_WRITES: &[&str] = &["file.save", "file.incrementAndSave", "renderQueue.render", "render.preRender"];

/// Commands that queue a render, whose output defaults to the project's folder when not given.
const QUEUES_AN_OUTPUT: &[&str] = &["renderQueue.add", "render.preRender", "file.createProxy"];

/// What must be looked up before an implicitly writing command may run.
#[derive(Debug, PartialEq, Eq)]
pub enum Lookup {
    /// The open project's file (`project.summary` → `path`).
    ProjectFile,
    /// Every output of the queued Render Queue items (`renderQueue.list`).
    RenderOutputs,
    /// Whether the open project has a file (`project.summary` → `path`): a render queued without
    /// `output` (Render Queue, Pre-render, Create Proxy) writes beside it, or to the home folder
    /// before the first save.
    QueueDefault,
    /// Every file the open project's footage names (`footage.paths`), for
    /// `file.collectFiles`, which copies them all (and `essential.exportTemplate`,
    /// which copies its composition's into the template file).
    FootagePaths,
    /// The curve presets (`curves.presets`), for `curves.savePreset` with
    /// this name: a user preset of that name would have its curve replaced.
    CurvePresets(String),
    /// The composition presets (`comp.presets`), for `comp.savePreset` with this name: a
    /// preset of that name would be replaced.
    CompPresets(String),
}

impl Confinement {
    /// Roots that must exist (each resolved to its real path). With no write root nothing may be
    /// written; write roots may also be read.
    pub fn new(read: &[PathBuf], write: &[PathBuf]) -> Result<Self> {
        let real = |p: &PathBuf| p.canonicalize().map_err(|e| Error::BadArgs(format!("automation root {}: {e}", p.display())));
        let volumes = read.iter().chain(write).filter_map(|p| volume(p)).collect();
        let read = read.iter().map(real).collect::<Result<Vec<_>>>()?;
        let write = write.iter().map(real).collect::<Result<Vec<_>>>()?;
        let mut c = Self { read, write, volumes };
        c.volumes.extend(c.read.iter().chain(&c.write).filter_map(|p| volume(p)));
        Ok(c)
    }

    /// The write roots, for a message.
    fn write_roots(&self) -> String {
        if self.write.is_empty() { "none".into() } else { self.write.iter().map(|r| r.display().to_string()).collect::<Vec<_>>().join(", ") }
    }

    fn roots(&self, access: Access) -> impl Iterator<Item = &PathBuf> {
        let read = if access == Access::Read { &self.read[..] } else { &[] };
        read.iter().chain(&self.write)
    }

    /// `path` resolved, if it is inside the roots for `access`.
    pub fn check(&self, path: &str, access: Access) -> Result<PathBuf> {
        let denied = |why: &str| {
            let kind = if access == Access::Read { "read" } else { "write" };
            let roots: Vec<String> = self.roots(access).map(|r| r.display().to_string()).collect();
            let roots = if roots.is_empty() { "none".to_string() } else { roots.join(", ") };
            Error::BadArgs(format!("cannot {kind} `{path}`: {why} (automation {kind} roots: {roots})"))
        };
        let p = Path::new(path);
        if !p.is_absolute() {
            return Err(denied("give an absolute path"));
        }
        if p.components().any(|c| matches!(c, Component::ParentDir)) {
            return Err(denied("`..` is not allowed"));
        }
        // A drive or share no root is on is refused before it is touched
        // (resolving `\\server\share\…` would connect to that server).
        if let Some(v) = volume(p)
            && !self.volumes.contains(&v)
        {
            return Err(denied("it is outside the automation roots"));
        }
        let real = resolve(p).ok_or_else(|| denied("it can't be resolved"))?;
        if self.roots(access).any(|r| real.starts_with(r)) { Ok(real) } else { Err(denied("it is outside the automation roots")) }
    }

    /// A render output's folder holds no symbolic link that leads outside the write roots. An
    /// image sequence is written to numbered names (`out_[#####].png` → `out_00001.png`, and a
    /// sequence output without `#` gets `_00001` too) that the check of its template never
    /// resolved, and each frame file is created through whatever link already sits at its name,
    /// truncating the file it points to. A link that can't be resolved counts as outside: the
    /// render would create its target. When the frame number is in a folder name, the same goes for
    /// each existing numbered folder and the folder it holds the frames in.
    fn check_render_folder(&self, output: &str) -> Result<()> {
        let real = self.check(output, Access::Write)?;
        if let Some(dir) = real.parent() {
            self.check_no_outward_links(dir, output)?;
        }
        // The frame number may sit in a folder name (`shots_[##]/f_[#####].png`): the folders the
        // frames go to are the numbered ones that exist, which the template's own parent is not.
        let (before, _, after) = effectcraft_engine::project::render_queue::sequence_parts(output);
        let sep = ['/', '\\'];
        let Some((dir_tail, rest)) = after.split_once(sep) else { return Ok(()) };
        let (parent, prefix) = before.rsplit_once(sep).unwrap_or(("", &before));
        // A parent that doesn't exist has no numbered folders; one that can't be listed might.
        let scan = if parent.is_empty() { Path::new("/") } else { Path::new(parent) };
        let entries = match std::fs::read_dir(scan) {
            Ok(entries) => entries,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
            Err(e) => return Err(Error::BadArgs(format!("cannot render to `{output}`: its numbered folders in `{}` can't be checked: {e}", scan.display()))),
        };
        let mut seen = 0;
        for e in entries {
            let e =
                e.map_err(|e| Error::BadArgs(format!("cannot render to `{output}`: its numbered folders in `{}` can't be checked: {e}", scan.display())))?;
            let name = e.file_name().to_string_lossy().into_owned();
            let Some(digits) = name.strip_prefix(prefix).and_then(|n| n.strip_suffix(dir_tail)) else { continue };
            if !digits.strip_prefix('-').unwrap_or(digits).bytes().all(|b| b.is_ascii_digit()) || digits.is_empty() {
                continue;
            }
            seen += 1;
            if seen > MAX_NUMBERED_FOLDERS {
                return Err(Error::BadArgs(format!("cannot render to `{output}`: more than {MAX_NUMBERED_FOLDERS} numbered folders already exist to check")));
            }
            // The numbered folder itself may be a link out; `check` resolves every existing part.
            let frame_file = e.path().join(rest);
            let frame_file = frame_file.to_string_lossy();
            self.check(&frame_file, Access::Write)?;
            if let Some(dir) = Path::new(&*frame_file).parent().and_then(resolve) {
                self.check_no_outward_links(&dir, output)?;
            }
        }
        Ok(())
    }

    /// `dir` holds no symbolic link that leads outside the write roots.
    fn check_no_outward_links(&self, dir: &Path, output: &str) -> Result<()> {
        // A folder that does not exist yet holds no link; one that can't be listed might.
        let cannot = |e: std::io::Error| Error::BadArgs(format!("cannot render to `{output}`: its folder `{}` can't be checked for links: {e}", dir.display()));
        let entries = match std::fs::read_dir(dir) {
            Ok(entries) => entries,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
            Err(e) => return Err(cannot(e)),
        };
        for e in entries {
            let e = e.map_err(cannot)?;
            if !e.file_type().map_err(cannot)?.is_symlink() {
                continue;
            }
            let link = e.path();
            if !link.canonicalize().is_ok_and(|r| self.write.iter().any(|w| r.starts_with(w))) {
                return Err(Error::BadArgs(format!(
                    "cannot render to `{output}`: its folder holds `{}`, a link that leads outside the automation write roots, where a numbered frame could be written",
                    link.display()
                )));
            }
        }
        Ok(())
    }

    /// Check engine command `id` with `params` before it runs. Returns what must still be looked
    /// up and passed to [`Confinement::check_lookup`] for commands that write implicitly.
    pub fn check_command(&self, id: &str, params: &Value) -> Result<Vec<Lookup>> {
        // Before the fork's refusals (3356 `wiping_prefs_set` refuses a whole
        // Scripting page too), so a Scripting key is refused with this reason.
        // Scripts can't grant themselves the access the user withheld
        // (`effectcraft_engine::prefs::Scripting::same_permissions`), and neither may a confined
        // agent: `prefs.set` saves the settings file, so a script run long after this session
        // would still have it. (`prefs.reset` only puts the defaults back, which grant nothing.)
        if id == "prefs.set" && prefs_keys(params).iter().any(|k| is_scripting_pref(k)) {
            return Err(Error::BadArgs(
                "`prefs.set`: the Scripting settings decide what a script may do, so they can't be changed while file access is confined".into(),
            ));
        }
        // A folder setting or the overflow folders must be absolute (see [`relative_path_setting`]).
        if let Some((key, value)) = relative_path_setting(id, params) {
            return Err(Error::BadArgs(format!("cannot write `{value}` as `{key}`: give an absolute path (automation write roots: {})", self.write_roots())));
        }
        if REFUSED.contains(&id)
            || effectcraft_engine::commands::scripts::RUNS_SCRIPTS.contains(&id)
            || CUSTOM_REFUSED.contains(&id)
            || vector_images_op(id, params)
            || replacing_import(id, params)
            || overwriting_theme_update(id, params)
            || destructive_shortcut_preset(id, params)
            || wiping_prefs_set(id, params)
            || depth_cache_purge(id, params)
        {
            return Err(Error::BadArgs(format!("`{id}` is not available while file access is confined (--automation-read-root/--automation-write-root)")));
        }
        if id == "engine.batch" {
            for step in params.get("steps").and_then(Value::as_array).into_iter().flatten() {
                let Some(inner) = step.get("command").or_else(|| step.get("id")).and_then(Value::as_str) else { continue };
                let inner_params = step.get("params").cloned().unwrap_or(Value::Null);
                // A whole `params` given as a `$N` reference becomes an earlier step's result
                // only as the batch runs, so none of its file paths would have been checked
                // (`essential.templateInfo` returns a manifest naming any file at all).
                if !matches!(inner_params, Value::Null | Value::Object(_)) {
                    return Err(Error::BadArgs(format!("`{inner}` in a batch: `params` must be an object while file access is confined")));
                }
                // The read and the write parameters both.
                let mixed = keys_of(MIXED_WRITES, inner).unwrap_or(&[]);
                let named = [read_keys(inner), write_keys(inner)].into_iter().flatten().flatten().chain(mixed);
                // A step's `$N` reference is resolved only as the batch runs: never for a file.
                if named.filter_map(|k| inner_params.get(*k)).any(has_reference) {
                    return Err(Error::BadArgs(format!("`{inner}` in a batch: file paths can't be `$N` references while file access is confined")));
                }
                // A reference anywhere else (a setting's value, a folder list, a LUT or
                // ICC name) would carry a path the tables above never see.
                if has_unlisted_reference(&inner_params) {
                    return Err(Error::BadArgs(format!(
                        "`{inner}` in a batch: only an id-like parameter ({}) can be a `$N` reference while file access is confined; run this step on its own",
                        REFERENCE_KEYS.join(", ")
                    )));
                }
                if !self.check_command(inner, &inner_params)?.is_empty() {
                    return Err(Error::BadArgs(format!(
                        "`{inner}` needs a lookup (its project's footage or files, the queue's outputs, the curve or composition presets) before it runs: run it on its own while file access is confined"
                    )));
                }
            }
            return Ok(vec![]);
        }
        // A command may read some parameters and write others.
        let (writes, reads) = (write_keys(id), read_keys(id));
        let access = if writes.is_some() || id.starts_with("renderQueue.") || id == "prefs.set" { Access::Write } else { Access::Read };
        let checked = [(writes.unwrap_or(&[]), Access::Write), (reads.unwrap_or(&[]), Access::Read)];
        let named: Vec<&str> = checked.iter().flat_map(|(k, _)| k.iter().copied()).collect();
        if let Some((_, key)) = CUSTOM_NEEDS_TARGET.iter().find(|(c, _)| *c == id)
            && params.get(*key).is_none_or(Value::is_null)
        {
            return Err(Error::BadArgs(format!("`{id}`: give `{key}` inside an automation write root while file access is confined")));
        }
        if template_needs_target(id, params) {
            return Err(Error::BadArgs(format!(
                "`{id}`: give `projectPath` or `footageDir` inside an automation write root while file access is confined (the template's footage is extracted there)"
            )));
        }
        let mut given = false;
        // Whether one of them is a file: not a Render Queue template, whose own output is relative
        // and resolved like one the agent never gave, and not an array, which the commands that
        // take a single output read as nothing at all.
        let mut gave_a_file = false;
        for (key, access) in checked.iter().flat_map(|(keys, a)| keys.iter().map(move |k| (k, *a))) {
            let Some(v) = params.get(*key).filter(|v| !v.is_null()) else { continue };
            given = true;
            let paths: Vec<&Value> = match v {
                Value::Array(a) => a.iter().collect(),
                v => vec![v],
            };
            for p in paths {
                // A Render Queue output may name a template instead of a file.
                match p.as_str() {
                    Some(s) if matches!(id, "render.preRender" | "file.createProxy") && !looks_like_path(s) => {}
                    Some(s) => {
                        gave_a_file |= v.is_string();
                        self.check(s, access)?;
                        if QUEUES_AN_OUTPUT.contains(&id) || id.starts_with("renderQueue.") {
                            self.check_render_folder(s)?;
                        }
                    }
                    None => return Err(Error::BadArgs(format!("`{id}`: `{key}` must be a path"))),
                }
            }
        }
        // Files named inside an array of objects (`tts.placeAll`'s `lines[].path`).
        for (_, list, keys) in CUSTOM_NESTED_READS.iter().filter(|(c, _, _)| *c == id) {
            for item in params.get(*list).and_then(Value::as_array).into_iter().flatten() {
                for key in *keys {
                    let Some(v) = item.get(*key).filter(|v| !v.is_null()) else { continue };
                    let p = v.as_str().ok_or_else(|| Error::BadArgs(format!("`{id}`: `{list}[].{key}` must be a path")))?;
                    self.check(p, Access::Read)?;
                }
            }
        }
        // A file read unless the string is empty (the command trims it).
        for key in keys_of(CUSTOM_READS_UNLESS_EMPTY, id).unwrap_or(&[]) {
            if let Some(p) = params.get(*key).and_then(Value::as_str).map(str::trim).filter(|p| !p.is_empty()) {
                self.check(p, Access::Read)?;
            }
        }
        // Parameters of a reading command that it writes to.
        let mixed = keys_of(MIXED_WRITES, id).unwrap_or(&[]);
        for key in mixed {
            if let Some(p) = params.get(*key).filter(|v| !v.is_null()) {
                let p = p.as_str().ok_or_else(|| Error::BadArgs(format!("`{id}`: `{key}` must be a path")))?;
                self.check(p, Access::Write)?;
            }
        }
        // Any other absolute path the command is given.
        let named: Vec<&str> = named.iter().chain(mixed).copied().collect();
        let mut other = vec![];
        absolute_strings(params, &named, &mut other);
        for s in other {
            self.check(&s, access)?;
        }
        // An entry of a recent list by index is a path the agent didn't give.
        // So is the Media Browser's folder (its home folder at first).
        if matches!(id, "file.openRecent" | "file.importRecent" | "anim.applyRecentPreset" | "mediaBrowser.list") && !given {
            return Err(Error::BadArgs(format!("`{id}`: give `path` while file access is confined")));
        }
        // The default repro destination is the settings store, not an automation write root.
        // Require a single explicit path so missing, null or array parameters cannot bypass it.
        if id == "help.exportRepro" && params.get("path").and_then(Value::as_str).is_none() {
            return Err(Error::BadArgs("`help.exportRepro`: give `path` inside an automation write root while file access is confined".into()));
        }
        let mut lookups = vec![];
        // Collect Files copies every footage file of the project, wherever it is.
        // Export Essential Graphics Template copies its composition's footage into
        // the template (all the project's is checked: a superset).
        if matches!(id, "file.collectFiles" | "essential.exportTemplate") {
            lookups.push(Lookup::FootagePaths);
        }
        // Save Curve Preset replaces the curve of a user preset of its name.
        if id == "curves.savePreset"
            && let Some(name) = params.get("name").and_then(Value::as_str)
        {
            lookups.push(Lookup::CurvePresets(name.to_string()));
        }
        // Save Composition Preset replaces a saved preset of its name.
        if id == "comp.savePreset"
            && let Some(name) = params.get("name").and_then(Value::as_str)
        {
            lookups.push(Lookup::CompPresets(name.to_string()));
        }
        // An output the agent did not name is derived from where the project sits: the Default
        // Output Folder preference when that is set, beside the project file otherwise — and the
        // home folder when the project has never been saved, outside every root. Only
        // that last case is certainly outside, and reading the preference here would duplicate
        // the engine's precedence, so an unsaved project is told to name its output instead.
        if QUEUES_AN_OUTPUT.contains(&id) && !gave_a_file {
            lookups.push(Lookup::QueueDefault);
        }
        if IMPLICIT_WRITES.contains(&id) && !(given && id == "file.save") {
            lookups.push(if id == "file.save" || id == "file.incrementAndSave" { Lookup::ProjectFile } else { Lookup::RenderOutputs });
        }
        Ok(lookups)
    }

    /// Check what a [`Lookup`] found: `project.summary`, `renderQueue.list`, `footage.paths`,
    /// `curves.presets` or `comp.presets`' result.
    pub fn check_lookup(&self, lookup: &Lookup, found: &Value) -> Result<()> {
        match lookup {
            Lookup::ProjectFile => match found.get("path").and_then(Value::as_str) {
                // Increment and Save writes beside it.
                Some(p) => self.check(p, Access::Write).map(drop),
                None => Err(Error::BadArgs("the project has no file yet: give `path` (Save As) inside an automation write root".into())),
            },
            // A saved project's default output sits beside it, and rendering checks it then.
            Lookup::QueueDefault => match found.get("path").and_then(Value::as_str) {
                Some(_) => Ok(()),
                None => Err(Error::BadArgs(
                    "the project has no file yet, so the default output would go to the home folder: give `output` inside an automation write root, or save the project inside one first".into(),
                )),
            },
            Lookup::RenderOutputs => {
                let items = found.get("items").or(Some(found)).and_then(Value::as_array).cloned().unwrap_or_default();
                for it in items.iter().filter(|it| it.get("render").and_then(Value::as_bool) != Some(false)) {
                    let extra = it.get("extraOutputs").and_then(Value::as_array).into_iter().flatten().map(|o| o.get("outputPath"));
                    for p in std::iter::once(it.get("outputPath")).chain(extra).flatten() {
                        if let Some(p) = p.as_str() {
                            self.check(p, Access::Write)?;
                            self.check_render_folder(p)?;
                        }
                    }
                    // Every Log setting writes beside the output when a render fails, even with no
                    // `logPath` shown yet.
                    if let Some(p) = it.get("outputPath").and_then(Value::as_str) {
                        self.check(&effectcraft_engine::project::render_queue::log_path(p), Access::Write)?;
                    }
                }
                Ok(())
            }
            // The project may be one the agent could read, but its footage's bytes
            // would be written into a write root: every file must be readable by the agent too.
            Lookup::FootagePaths => {
                let Some(list) = found.get("paths").and_then(Value::as_array) else {
                    return Err(Error::BadArgs("`footage.paths` returned no list of footage files".into()));
                };
                for p in list.iter().filter_map(Value::as_str) {
                    self.check(p, Access::Read).map_err(|e| {
                        Error::BadArgs(format!(
                            "this would copy the project's footage, which the agent can't read (a project may name files outside the roots): {e}"
                        ))
                    })?;
                }
                Ok(())
            }
            // Only a new name is saved (the engine compares exactly; here case is ignored
            // and the name trimmed, which refuses a superset). `comp.presets` is the list itself.
            Lookup::CompPresets(name) => {
                let Some(list) = found.as_array().or_else(|| found.get("presets").and_then(Value::as_array)) else {
                    return Err(Error::BadArgs("`comp.presets` returned no list of presets".into()));
                };
                let name = name.trim();
                if list.iter().any(|p| p.get("name").and_then(Value::as_str).is_none_or(|n| n.trim().eq_ignore_ascii_case(name))) {
                    return Err(Error::BadArgs(format!(
                        "`comp.savePreset`: the composition preset `{name}` exists and would be replaced; choose a new name while file access is confined"
                    )));
                }
                Ok(())
            }
            // Only a new name is saved while confined (a fail-closed result
            // without a list is refused).
            Lookup::CurvePresets(name) => {
                let Some(list) = found.get("presets").and_then(Value::as_array) else {
                    return Err(Error::BadArgs("`curves.presets` returned no list of presets".into()));
                };
                let name = curve_preset_name(name);
                let taken = list
                    .iter()
                    .filter(|p| p.get("builtIn").and_then(Value::as_bool) != Some(true))
                    .any(|p| p.get("name").and_then(Value::as_str).is_some_and(|n| n.eq_ignore_ascii_case(&name)));
                if taken {
                    return Err(Error::BadArgs(format!(
                        "`curves.savePreset`: the user curve preset `{name}` exists and would be replaced; choose a new name while file access is confined"
                    )));
                }
                Ok(())
            }
        }
    }
}

/// The session's footage, read only inside the read roots. The
/// commands an agent runs are checked by the paths they are given, but a project opened or
/// imported from a read root names its own footage, which is read when it renders: a file
/// outside the roots shows as missing footage instead.
pub struct ConfinedFootage {
    inner: Arc<dyn FootageSource>,
    confinement: Confinement,
}

impl ConfinedFootage {
    pub fn new(inner: Arc<dyn FootageSource>, confinement: Confinement) -> Self {
        Self { inner, confinement }
    }

    /// Whether every file of `f` (its file and each frame of a sequence) is inside the roots.
    /// Checked on every read, not remembered: a symbolic link inside a root can be pointed
    /// elsewhere after it was first read.
    fn inside(&self, f: &Footage) -> bool {
        std::iter::once(&f.path).chain(&f.sequence).filter(|p| !p.is_empty()).all(|p| self.confinement.check(p, Access::Read).is_ok())
    }

    /// [`Self::inside`] for a read: a refused one is counted on this thread, so the render
    /// [`recording`](FootageSource::recording) it can't list what it made without the footage.
    fn readable(&self, f: &Footage) -> bool {
        let inside = self.inside(f);
        if !inside {
            let _ = REFUSED_READS.try_with(|n| n.set(n.get().wrapping_add(1)));
        }
        inside
    }
}

thread_local! {
    /// Footage reads refused on this thread (see [`ConfinedFootage::readable`]).
    static REFUSED_READS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// The number of reads this thread has refused for lying outside the allowed roots.
fn refused_reads() -> u64 {
    REFUSED_READS.try_with(std::cell::Cell::get).unwrap_or(0)
}

impl FootageSource for ConfinedFootage {
    /// The frame from the inner source, or `None` when the footage lies outside the allowed roots.
    fn frame(&self, item: ItemId, footage: &Footage, t: Tick) -> Option<Arc<Image>> {
        self.readable(footage).then(|| self.inner.frame(item, footage, t)).flatten()
    }
    /// The frame scaled to `width` by `height`, or `None` when the footage lies outside the allowed roots.
    fn frame_at_size(&self, item: ItemId, footage: &Footage, t: Tick, width: u32, height: u32) -> Option<Arc<Image>> {
        self.readable(footage).then(|| self.inner.frame_at_size(item, footage, t, width, height)).flatten()
    }
    /// The frame with an explicit size and float curve, or `None` when the footage lies outside the allowed roots.
    fn frame_with(&self, item: ItemId, footage: &Footage, t: Tick, size: Option<(u32, u32)>, float: FloatCurve) -> Option<Arc<Image>> {
        self.readable(footage).then(|| self.inner.frame_with(item, footage, t, size, float)).flatten()
    }
    /// The frame as 8-bit levels, or `None` when the footage lies outside the allowed roots.
    fn frame8(&self, item: ItemId, footage: &Footage, t: Tick, float: FloatCurve) -> Option<Arc<effectcraft_engine::render::disk_cache::Frame8>> {
        self.readable(footage).then(|| self.inner.frame8(item, footage, t, float)).flatten()
    }
    /// The footage audio from the inner source, or `None` when the footage lies outside the allowed roots.
    fn audio(&self, item: ItemId, footage: &Footage, t: Tick, frames: usize, rate: u32) -> Option<Vec<f32>> {
        self.readable(footage).then(|| self.inner.audio(item, footage, t, frames, rate)).flatten()
    }
    /// The 3D model for the footage, or `None` when the footage lies outside the allowed roots.
    fn model(&self, item: ItemId, footage: &Footage) -> Option<Arc<effectcraft_model::Model>> {
        self.readable(footage).then(|| self.inner.model(item, footage)).flatten()
    }
    /// The rasterised vector footage at `scale`, or `None` when the footage lies outside the allowed roots.
    fn vector_frame(&self, item: ItemId, footage: &Footage, scale: f64) -> Option<Arc<Image>> {
        self.readable(footage).then(|| self.inner.vector_frame(item, footage, scale)).flatten()
    }
    /// Says why footage outside the roots shows nothing, so the agent can act on it.
    fn problem(&self, footage: &Footage) -> Option<String> {
        if !self.inside(footage) {
            return Some(format!("{} is outside the automation read roots, so it is not read", footage.path));
        }
        self.inner.problem(footage)
    }
    fn set_cache_budget(&self, bytes: usize) {
        self.inner.set_cache_budget(bytes)
    }
    fn purge(&self) {
        self.inner.purge()
    }
    fn forget(&self, path: &str) {
        self.inner.forget(path)
    }
    fn set_conform_folder(&self, folder: Option<PathBuf>) {
        self.inner.set_conform_folder(folder)
    }
    /// The inner source's cache budget.
    fn cache_budget(&self) -> Option<usize> {
        self.inner.cache_budget()
    }
    /// Runs `f` under the inner source's cancel flag.
    fn cancellable(&self, cancel: &Arc<AtomicBool>, f: &mut dyn FnMut()) {
        self.inner.cancellable(cancel, f)
    }
    /// Whether the inner source has been called off.
    fn called_off(&self) -> bool {
        self.inner.called_off()
    }
    // The fork's footage methods are forwarded too (every wrapper forwards every
    // method, `effectcraft_render::footage_forward`): reads only inside the roots (
    // a refused one counted, as upstream's readers do: the render's file list is then
    // incomplete).
    fn frame_reduced(&self, item: ItemId, footage: &Footage, t: Tick, level: u8) -> Option<Arc<Image>> {
        self.readable(footage).then(|| self.inner.frame_reduced(item, footage, t, level)).flatten()
    }
    fn audio_track(&self, item: ItemId, footage: &Footage, track: u32, t: Tick, frames: usize, rate: u32) -> Option<Vec<f32>> {
        self.readable(footage).then(|| self.inner.audio_track(item, footage, track, t, frames, rate)).flatten()
    }
    fn thumbnail_at(&self, item: ItemId, footage: &Footage, t: Tick, max_side: u32) -> Option<Arc<Image>> {
        self.readable(footage).then(|| self.inner.thumbnail_at(item, footage, t, max_side)).flatten()
    }
    fn audio_native(&self, item: ItemId, footage: &Footage, track: u32, t: Tick, seconds: f64) -> Option<(u32, Vec<f32>)> {
        self.readable(footage).then(|| self.inner.audio_native(item, footage, track, t, seconds)).flatten()
    }
    fn warm(&self, item: ItemId, footage: &Footage, t: Tick, level: u8, float: FloatCurve) -> bool {
        // Footage outside the roots is never read: nothing to warm.
        !self.inside(footage) || self.inner.warm(item, footage, t, level, float)
    }
    fn decode_ahead(&self, item: ItemId, footage: &Footage, times: &[Tick], level: u8, size: Option<(u32, u32)>, float: FloatCurve) {
        if self.inside(footage) {
            self.inner.decode_ahead(item, footage, times, level, size, float)
        }
    }
    fn conformed_path(&self, path: &str, rate: u32) -> Option<PathBuf> {
        self.inner.conformed_path(path, rate)
    }
    fn set_hardware_decode(&self, on: effectcraft_engine::render::HardwareDecode) {
        self.inner.set_hardware_decode(on)
    }
    fn decode_counters(&self) -> Option<effectcraft_engine::render::DecodeCounters> {
        self.inner.decode_counters()
    }
    /// The files read inside the roots, as the inner source notes them. Footage outside reads
    /// nothing, and what is made without it can't be listed by its files: a refused read makes
    /// the list incomplete, so it never outlives the session in a disk cache (another session
    /// with other roots would read the footage).
    fn recording(&self, reads: &effectcraft_engine::render::reads::ReadLog, f: &mut dyn FnMut()) {
        let refused = refused_reads();
        self.inner.recording(reads, f);
        if refused_reads() != refused {
            reads.mark_incomplete();
        }
    }
}

/// The session's file reads, only inside the read roots: what a project or an imported file
/// pulls in by itself (an SVG's images, a timeline's media) is checked like a path
/// the agent gives. Writes are left to the command checks.
pub struct ConfinedServices {
    inner: Arc<dyn Services>,
    confinement: Confinement,
}

impl ConfinedServices {
    pub fn new(inner: Arc<dyn Services>, confinement: Confinement) -> Self {
        Self { inner, confinement }
    }

    fn inside(&self, path: &str) -> bool {
        self.confinement.check(path, Access::Read).is_ok()
    }
}

impl Services for ConfinedServices {
    fn read_file(&self, path: &str) -> std::io::Result<Vec<u8>> {
        self.confinement.check(path, Access::Read).map_err(|e| std::io::Error::new(std::io::ErrorKind::PermissionDenied, e.to_string()))?;
        self.inner.read_file(path)
    }
    fn write_file(&self, path: &str, data: &[u8]) -> std::io::Result<()> {
        self.inner.write_file(path, data)
    }
    fn exists(&self, path: &str) -> bool {
        self.inside(path) && self.inner.exists(path)
    }
    fn stamp(&self, path: &str) -> Option<(u64, u128)> {
        if self.inside(path) { self.inner.stamp(path) } else { None }
    }
    fn store_file(&self, path: &str, data: &[u8]) -> std::io::Result<()> {
        self.inner.store_file(path, data)
    }
    fn list_dir(&self, dir: &str) -> Vec<String> {
        if self.inside(dir) { self.inner.list_dir(dir) } else { vec![] }
    }
    fn list_subdirs(&self, dir: &str) -> Vec<String> {
        if self.inside(dir) { self.inner.list_subdirs(dir) } else { vec![] }
    }
    fn is_dir(&self, path: &str) -> bool {
        self.inside(path) && self.inner.is_dir(path)
    }
    fn full_path(&self, path: &str) -> Option<String> {
        self.inner.full_path(path)
    }
}

/// Whether a `prefs.set` key reaches the Scripting page. `Prefs::set` turns the key into a JSON
/// pointer (`key.replace('.', "/")`), so `scripting/allowScriptsWriteFiles` resolves as well as
/// the dotted spelling, and the page on its own replaces every setting on it.
fn is_scripting_pref(key: &str) -> bool {
    key.split(['.', '/']).next().is_some_and(|page| page.eq_ignore_ascii_case("scripting"))
}

/// The settings that hold a folder or file the app later reads or writes (from the
/// prefs table: every String setting named folder / path), by their `prefs.set` key.
const PATH_PREFS: &[&str] =
    &["autoSave.folder", "project.templatePath", "export.defaultOutputFolder", "disk.diskCacheFolder", "disk.mediaCacheFolder", "disk.conformedMediaFolder"];

/// A path-valued setting given a value that isn't absolute while confined, as
/// `(setting, value)`. A relative folder resolves against the process's working directory, outside
/// every write root, and [`absolute_strings`] only sees the absolute spellings. Covers
/// [`PATH_PREFS`] (by `key` or in `values`, `.` or `/` separated) and the folders of
/// `renderQueue.setOverflowFolders`; an empty value (the default) and an absolute one go on to
/// the usual root check. A number is a relative name too (`prefs.set` stores `5` in
/// a text setting as `"5"`).
fn relative_path_setting(id: &str, params: &Value) -> Option<(String, String)> {
    let relative = |s: &str| {
        let t = s.trim();
        !t.is_empty() && !Path::new(t).is_absolute()
    };
    if id == "renderQueue.setOverflowFolders" {
        let folders = params.get("folders")?.as_array()?;
        return folders.iter().filter_map(Value::as_str).find(|f| relative(f)).map(|f| ("folders".to_string(), f.to_string()));
    }
    if id != "prefs.set" {
        return None;
    }
    let mut pairs: Vec<(&str, &Value)> = params.get("values").and_then(Value::as_object).into_iter().flatten().map(|(k, v)| (k.as_str(), v)).collect();
    if let Some(k) = params.get("key").and_then(Value::as_str) {
        pairs.push((k, params.get("value").unwrap_or(&Value::Null)));
    }
    pairs.into_iter().find_map(|(k, v)| {
        let key = k.replace('/', ".");
        let v = match v {
            Value::String(s) => s.clone(),
            Value::Number(n) => n.to_string(),
            _ => return None,
        };
        let v = Some(v).filter(|v| relative(v))?;
        PATH_PREFS.iter().any(|p| p.eq_ignore_ascii_case(&key)).then_some((key, v))
    })
}

/// The settings `prefs.set` is given: `key`, and the keys of `values`.
fn prefs_keys(params: &Value) -> Vec<&str> {
    let mut keys: Vec<&str> = params.get("key").and_then(Value::as_str).into_iter().collect();
    if let Some(Value::Object(m)) = params.get("values") {
        keys.extend(m.keys().map(String::as_str));
    }
    keys
}

fn keys_of(table: &[(&str, &'static [&'static str])], id: &str) -> Option<&'static [&'static str]> {
    table.iter().find(|(c, _)| *c == id).map(|(_, k)| *k)
}

// The upstream tables and the fork's.
fn write_keys(id: &str) -> Option<&'static [&'static str]> {
    keys_of(WRITES, id).or_else(|| keys_of(CUSTOM_WRITES, id))
}

fn read_keys(id: &str) -> Option<&'static [&'static str]> {
    keys_of(READS, id).or_else(|| keys_of(CUSTOM_READS, id))
}

/// A parameter whose name says it holds a file (`path`, `outputDir`, `folders`,
/// `icc`…). Any string in these that may be a path is checked; in other parameters only one that
/// can't be anything else ([`plainly_a_path`]): text, expressions and other values may start with
/// `/`, `~` or `Q:` without naming a file.
fn file_key(key: &str) -> bool {
    let k = key.to_ascii_lowercase();
    ["path", "dir", "folder", "file", "output", "input", "icc", "lut"].iter().any(|w| k.contains(w))
}

/// A string that names a file wherever it is given (a setting's `value`, an
/// effect's LUT file by the property's uid): `X:\`, `X:/` or `X:name`, `\\server`, `\dir`,
/// `//server`, `/dir`, `~`, `~/`, a `file:` URL. `Q: hi`, `// comment`, `/* … */` and `~ notes`
/// aren't.
fn plainly_a_path(t: &str) -> bool {
    let b = t.as_bytes();
    let name = |c: Option<&u8>| c.is_some_and(|c| !c.is_ascii() || c.is_ascii_alphanumeric() || br"/\._-~$%?".contains(c));
    let drive = b.first().is_some_and(u8::is_ascii_alphabetic) && b.get(1) == Some(&b':') && b.get(2).is_none_or(|c| !c.is_ascii_whitespace());
    // `//` starts a comment unless a name follows it (`//server/share`).
    let rooted = matches!(b.first(), Some(b'/' | b'\\')) && name(b.get(1)) && (b.get(1) != Some(&b'/') || name(b.get(2)));
    let home = b.first() == Some(&b'~') && matches!(b.get(1), None | Some(b'/' | b'\\'));
    let url = t.get(..5).is_some_and(|p| p.eq_ignore_ascii_case("file:")) && b.get(5).is_some_and(|c| !c.is_ascii_whitespace());
    drive || rooted || home || url
}

/// The parameters of a confined batch step that may be a `$N` reference (they name
/// a layer, item, property or effect, never a file). Not `key`: the checks above
/// decide on `prefs.set`'s literal key (Scripting, the kept lists), so `{key: "$N"}` would pick the
/// setting after them (`scripting.allowScriptsWriteFiles`). `parent` (Set Parent) is a layer.
const REFERENCE_KEYS: &[&str] = &["layer", "layers", "comp", "item", "items", "prop", "index", "mask", "effect", "parent"];

/// Whether `params` holds a `$` reference anywhere but directly (a string, or an array of them)
/// under one of the [`REFERENCE_KEYS`].
fn has_unlisted_reference(params: &Value) -> bool {
    match params {
        Value::Object(o) => o.iter().any(|(k, v)| {
            if REFERENCE_KEYS.contains(&k.as_str()) && matches!(v, Value::String(_) | Value::Array(_)) {
                // An allowed key still can't carry a nested object holding one.
                matches!(v, Value::Array(a) if a.iter().any(|x| matches!(x, Value::Object(_) | Value::Array(_)) && has_reference_deep(x)))
            } else {
                has_reference_deep(v)
            }
        }),
        v => has_reference_deep(v),
    }
}

fn has_reference_deep(v: &Value) -> bool {
    match v {
        Value::String(s) => s.starts_with('$'),
        Value::Array(a) => a.iter().any(has_reference_deep),
        Value::Object(o) => o.values().any(has_reference_deep),
        _ => false,
    }
}

fn has_reference(v: &Value) -> bool {
    match v {
        Value::String(s) => s.starts_with('$'),
        Value::Array(a) => a.iter().any(has_reference),
        _ => false,
    }
}

/// A file path rather than a template name: has a separator or an extension.
fn looks_like_path(s: &str) -> bool {
    s.contains(['/', '\\']) || Path::new(s).extension().is_some()
}

/// Strings in `v` (recursively, except under the top-level `skip` keys) that are absolute paths,
/// `~` paths or `file:` URLs.
/// In parameters not named like files ([`file_key`]), only [`plainly_a_path`] strings.
fn absolute_strings(v: &Value, skip: &[&str], out: &mut Vec<String>) {
    fn walk(v: &Value, out: &mut Vec<String>, depth: usize, file: bool) {
        if depth > 64 {
            return;
        }
        match v {
            Value::String(s) => {
                let t = s.trim();
                let drive = t.len() > 2 && t.as_bytes().get(1) == Some(&b':') && t.as_bytes().first().is_some_and(u8::is_ascii_alphabetic);
                let loose = t.starts_with('/') || t.starts_with('\\') || t.starts_with('~') || drive || t.to_ascii_lowercase().starts_with("file:");
                // A relative path climbing out with `..` (`..\x`, `a/../b`).
                let climbs = t.contains(['/', '\\']) && t.split(['/', '\\']).any(|c| c == "..");
                // Elsewhere only a string that can't be anything but a path.
                if (file && (loose || climbs)) || plainly_a_path(t) {
                    out.push(t.to_string());
                }
            }
            Value::Array(a) => a.iter().for_each(|x| walk(x, out, depth + 1, file)),
            Value::Object(o) => o.iter().for_each(|(k, x)| walk(x, out, depth + 1, file || file_key(k))),
            _ => {}
        }
    }
    match v {
        Value::Object(o) => o.iter().filter(|(k, _)| !skip.contains(&k.as_str())).for_each(|(k, x)| walk(x, out, 0, file_key(k))),
        v => walk(v, out, 0, false),
    }
}

/// The drive (`C:`) or share (`\\server\share`) an absolute Windows path is
/// on, lower-case; any other prefix (`\\.\`, a volume GUID) is its own; `None` without a prefix.
fn volume(p: &Path) -> Option<String> {
    use std::path::Prefix;
    let Some(Component::Prefix(pre)) = p.components().next() else { return None };
    let v = match pre.kind() {
        Prefix::Disk(d) | Prefix::VerbatimDisk(d) => format!("{}:", char::from(d)),
        Prefix::UNC(server, share) | Prefix::VerbatimUNC(server, share) => format!(r"\\{}\{}", server.to_string_lossy(), share.to_string_lossy()),
        Prefix::DeviceNS(n) => format!(r"\\.\{}", n.to_string_lossy()),
        Prefix::Verbatim(n) => format!(r"\\?\{}", n.to_string_lossy()),
    };
    Some(v.to_lowercase())
}

/// `p` with symbolic links resolved: its longest existing ancestor's real path plus the rest
/// (which doesn't exist yet, so can't be a link).
fn resolve(p: &Path) -> Option<PathBuf> {
    let mut rest = vec![];
    let mut at = p;
    loop {
        if let Ok(real) = at.canonicalize() {
            return Some(rest.iter().rev().fold(real, |acc: PathBuf, c| acc.join(c)));
        }
        rest.push(at.file_name()?.to_os_string());
        at = at.parent()?;
    }
}

/// The fork's and upstream's missed writers, path-shaped text, the refused
/// runtime commands.
#[cfg(test)]
mod custom_tests {
    use serde_json::json;

    use super::*;

    struct Roots {
        base: PathBuf,
        read: PathBuf,
        write: PathBuf,
        outside: PathBuf,
    }

    impl Roots {
        fn new(tag: &str) -> Self {
            let base = std::env::temp_dir().join(format!("ec-confine-{tag}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&base);
            let (read, write, outside) = (base.join("in"), base.join("out"), base.join("elsewhere"));
            for d in [&read, &write, &outside] {
                std::fs::create_dir_all(d).unwrap();
            }
            Roots { base, read, write, outside }
        }
        fn confine(&self) -> Confinement {
            Confinement::new(std::slice::from_ref(&self.read), std::slice::from_ref(&self.write)).unwrap()
        }
        fn at(dir: &Path, f: &str) -> String {
            dir.join(f).to_string_lossy().into_owned()
        }
    }

    impl Drop for Roots {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.base);
        }
    }

    /// `ConfinedFootage` forwards every footage method (the fork's audio track,
    /// reduced frames, decode-ahead, hardware decoding… too) for footage inside the roots, and
    /// reads nothing outside them.
    #[test]
    fn confined_footage_forwards_every_method() {
        use effectcraft_engine::project::FootageKind;
        use effectcraft_engine::render::FloatCurve;
        use effectcraft_engine::render::footage_forward::Recorder;

        let r = Roots::new("footage-forward");
        let rec = Arc::new(Recorder::default());
        let src = ConfinedFootage::new(rec.clone(), r.confine());
        let footage = |path: String| Footage { path, kind: FootageKind::Video, has_video: true, has_audio: true, width: 2, height: 2, ..Default::default() };
        let outside = footage(Roots::at(&r.outside, "a.mp4"));
        assert!(src.frame(ItemId(1), &outside, Tick::ZERO).is_none(), "outside the roots: not read");
        assert!(rec.missed().contains(&"frame"), "the outside read never reached the source");
        let (id, t, f) = (ItemId(1), Tick::ZERO, footage(Roots::at(&r.read, "a.mp4")));
        let _ = src.frame(id, &f, t);
        let _ = src.frame_reduced(id, &f, t, 1);
        let _ = src.frame_at_size(id, &f, t, 1, 1);
        let _ = src.frame_with(id, &f, t, None, FloatCurve::Srgb);
        let _ = src.audio(id, &f, t, 4, 48_000);
        let _ = src.audio_track(id, &f, 1, t, 4, 48_000);
        let _ = src.model(id, &f);
        src.set_cache_budget(1);
        src.purge();
        src.forget(&f.path);
        src.set_conform_folder(None);
        let _ = src.conformed_path(&f.path, 48_000);
        src.set_hardware_decode(effectcraft_engine::render::HardwareDecode::Off);
        let _ = src.cache_budget();
        let _ = src.vector_frame(id, &f, 1.0);
        src.cancellable(&Arc::default(), &mut || {});
        let _ = src.called_off();
        let _ = src.problem(&f);
        let _ = src.decode_counters();
        let _ = src.thumbnail_at(id, &f, t, 2);
        let _ = src.audio_native(id, &f, 0, t, 0.001);
        let _ = src.warm(id, &f, t, 0, FloatCurve::Srgb);
        src.decode_ahead(id, &f, &[t], 0, None, FloatCurve::Srgb);
        let _ = src.frame8(id, &f, t, FloatCurve::Srgb);
        src.recording(&effectcraft_engine::render::reads::ReadLog::new(), &mut || {});
        assert!(rec.missed().is_empty(), "not forwarded: {:?}", rec.missed());
    }

    #[test]
    fn confine_checks_every_listed_writer() {
        let r = Roots::new("writers");
        let c = r.confine();
        for (id, keys) in CUSTOM_WRITES {
            for key in *keys {
                let mut p = json!({ *key: Roots::at(&r.write, "x.out") });
                assert!(c.check_command(id, &p).is_ok(), "{id} {key} inside the write root");
                for outside in [Roots::at(&r.outside, "x.out"), Roots::at(&r.read, "x.out"), "relative.out".to_string()] {
                    p[*key] = json!(outside);
                    assert!(c.check_command(id, &p).is_err(), "{id} {key} = {outside} must be refused");
                }
            }
        }
        // A reader may read a read root, not outside it.
        for (id, keys) in CUSTOM_READS {
            for key in *keys {
                let mut p = json!({ *key: Roots::at(&r.read, "x.in") });
                if *id == "templates.create" {
                    p["footageDir"] = json!(Roots::at(&r.write, "Footage"));
                }
                assert!(c.check_command(id, &p).is_ok(), "{id} {key} inside the read root");
                p[*key] = json!(Roots::at(&r.outside, "x.in"));
                assert!(c.check_command(id, &p).is_err(), "{id} {key} outside must be refused");
            }
        }
        // Writers that default to a folder beside the project or in the temporary folder.
        for (id, key) in CUSTOM_NEEDS_TARGET {
            let msg = c.check_command(id, &json!({})).unwrap_err().to_string();
            assert!(msg.contains(key), "{id}: {msg}");
        }
        // In a batch too.
        let steps = json!({"steps": [{"command": "captions.export", "params": {"path": Roots::at(&r.outside, "c.srt")}}]});
        assert!(c.check_command("engine.batch", &steps).is_err());
        let steps = json!({"steps": [{"command": "file.saveCopy", "params": {"path": "$1.path"}}]});
        assert!(c.check_command("engine.batch", &steps).is_err());
    }

    #[test]
    fn confine_lets_text_that_looks_like_a_path_through() {
        let r = Roots::new("text");
        let c = r.confine();
        assert!(c.check_command("layer.setText", &json!({"text": "Q: hi"})).is_ok());
        assert!(c.check_command("layer.newText", &json!({"text": "/ slash and ~tilde"})).is_ok());
        assert!(c.check_command("prop.setExpression", &json!({"path": "transform/opacity", "expression": "/* a comment */ 50"})).is_ok());
        assert!(c.check_command("prop.setExpression", &json!({"path": "transform/opacity", "expression": "// a comment\n50"})).is_ok());
        assert!(c.check_command("prop.set", &json!({"path": "text/sourceText", "value": "C: is a drive"})).is_ok());
        // Text that can only be a path is checked like one (it may name an effect's file).
        assert!(c.check_command("prop.set", &json!({"path": "text/sourceText", "value": "C:\\ is a drive"})).is_err());
        assert!(c.check_command("captions.editText", &json!({"text": "~ file: notes"})).is_ok());
        // A parameter named like a file is still checked, on any command.
        assert!(c.check_command("footage.relink", &json!({"item": 1, "path": Roots::at(&r.outside, "a.mov")})).is_err());
        assert!(c.check_command("view.customRgb", &json!({"icc": Roots::at(&r.outside, "p.icc")})).is_err());
        assert!(c.check_command("renderQueue.setOverflowFolders", &json!({"folders": [Roots::at(&r.outside, "")]})).is_err());
        assert!(c.check_command("footage.relink", &json!({"item": 1, "path": Roots::at(&r.read, "a.mov")})).is_ok());
    }

    /// A path in a parameter that isn't named like a file (a setting's `value`, an
    /// effect's LUT file set by the property's uid, a UNC share) is still checked.
    #[test]
    fn confine_checks_paths_in_parameters_not_named_like_files() {
        let r = Roots::new("values");
        let c = r.confine();
        // A folder setting (auto-save, disk cache) is written to later: a write root only.
        for (dir, ok) in [(&r.outside, false), (&r.read, false), (&r.write, true)] {
            let p = json!({"key": "autoSave.folder", "value": Roots::at(dir, "saves")});
            assert_eq!(c.check_command("prefs.set", &p).is_ok(), ok, "{p}");
        }
        // An effect's LUT file, by the property's uid.
        assert!(c.check_command("prop.set", &json!({"layer": 1, "prop": 7, "value": Roots::at(&r.outside, "look.cube")})).is_err());
        assert!(c.check_command("prop.set", &json!({"layer": 1, "prop": 7, "value": Roots::at(&r.read, "look.cube")})).is_ok());
        for share in [
            r"\\server\share\look.cube",
            r"\Windows\look.cube",
            "//server/share/look.cube",
            "/etc/look.cube",
            "~/look.cube",
            "file:///etc/look.cube",
            "C:look.cube",
        ] {
            assert!(c.check_command("prop.set", &json!({"layer": 1, "prop": 7, "value": share})).is_err(), "{share}");
        }
    }

    /// A path-valued setting (and the overflow folder list) names an absolute path
    /// while confined: a relative one would resolve against the process's working directory.
    #[test]
    fn confine_path_settings_refuse_relative_values() {
        let r = Roots::new("2696");
        let c = r.confine();
        let keys = [
            "autoSave.folder",
            "project.templatePath",
            "export.defaultOutputFolder",
            "disk.diskCacheFolder",
            "disk.mediaCacheFolder",
            "disk.conformedMediaFolder",
            "autoSave/folder",
        ];
        for key in keys {
            for bad in ["x", r"a", "./x", " x "] {
                for p in [json!({"key": key, "value": bad}), json!({"values": {key: bad}})] {
                    let msg = c.check_command("prefs.set", &p).unwrap_err().to_string();
                    assert!(msg.contains("give an absolute path"), "{p}: {msg}");
                    let steps = json!({"steps": [{"command": "prefs.set", "params": p}]});
                    assert!(c.check_command("engine.batch", &steps).is_err(), "{p} in a batch");
                }
            }
            let inside = Roots::at(&r.write, "saves");
            assert!(c.check_command("prefs.set", &json!({"key": key, "value": inside})).is_ok(), "{key}");
            // Clearing a folder setting falls back to the default; other settings are untouched.
            assert!(c.check_command("prefs.set", &json!({"key": key, "value": ""})).is_ok(), "{key} cleared");
        }
        // A number is stored as a relative name; drive-relative and rooted-without-drive
        // Windows forms aren't absolute either.
        for bad in [json!(5), json!(2.5), json!(r"C:saves"), json!(r"\saves")] {
            let msg = c.check_command("prefs.set", &json!({"key": "autoSave.folder", "value": bad})).unwrap_err().to_string();
            assert!(msg.contains("give an absolute path"), "{bad}: {msg}");
        }
        assert!(c.check_command("prefs.set", &json!({"key": "general.language", "value": "x"})).is_ok());
        assert!(c.check_command("prefs.set", &json!({"key": "composition.motionPath", "value": "all"})).is_ok());
        for bad in ["x", r"a"] {
            let msg = c.check_command("renderQueue.setOverflowFolders", &json!({"folders": [bad]})).unwrap_err().to_string();
            assert!(msg.contains("give an absolute path"), "{bad}: {msg}");
        }
        let inside = Roots::at(&r.write, "spill");
        assert!(c.check_command("renderQueue.setOverflowFolders", &json!({"folders": [inside]})).is_ok());
        assert!(c.check_command("renderQueue.setOverflowFolders", &json!({"folders": []})).is_ok());
    }

    #[test]
    fn confine_refuses_downloads_runtime_checks_and_the_voice_library() {
        let r = Roots::new("refused");
        let c = r.confine();
        for id in CUSTOM_REFUSED {
            let msg = c.check_command(id, &json!({})).unwrap_err().to_string();
            assert!(msg.contains("not available while file access is confined"), "{id}: {msg}");
        }
        let steps = json!({"steps": [{"command": "templates.saveAs"}]});
        assert!(c.check_command("engine.batch", &steps).is_err());
    }

    /// Upstream's writers and downloaders: inside the write root allowed, elsewhere (a read
    /// root too) refused; the user templates and models folders refused outright.
    #[test]
    fn confine_covers_templates_proxies_output_modules_and_models() {
        let r = Roots::new("2600");
        let c = r.confine();
        for (id, key) in [
            ("templates.create", "projectPath"),
            ("templates.create", "footageDir"),
            ("file.createProxy", "path"),
            ("file.createProxy", "output"),
            ("render.addOutputModule", "output"),
            ("render.addOutputModule", "path"),
        ] {
            let p = json!({"id": "basic", key: Roots::at(&r.write, "x.mov")});
            assert!(c.check_command(id, &p).is_ok(), "{id} {key} inside the write root");
            for outside in [Roots::at(&r.outside, "x.mov"), Roots::at(&r.read, "x.mov"), "relative.mov".to_string()] {
                let p = json!({"id": "basic", key: outside});
                assert!(c.check_command(id, &p).is_err(), "{id} {key} = {outside} must be refused");
            }
        }
        // A template file is read; its footage needs a folder inside the write root.
        let file = Roots::at(&r.read, "t.ectemplate");
        let msg = c.check_command("templates.create", &json!({"path": file})).unwrap_err().to_string();
        assert!(msg.contains("projectPath") && msg.contains("footageDir"), "{msg}");
        assert!(c.check_command("templates.create", &json!({"id": "user/Mine.ectemplate"})).is_err());
        assert!(c.check_command("templates.create", &json!({"path": file, "projectPath": Roots::at(&r.write, "p.ecproj")})).is_ok());
        assert!(c.check_command("templates.create", &json!({"path": Roots::at(&r.outside, "t.ectemplate"), "footageDir": Roots::at(&r.write, "F")})).is_err());
        // A built-in template embeds no footage: no folder needed.
        assert!(c.check_command("templates.create", &json!({"id": "basic"})).is_ok());
        for id in [
            "templates.saveAs",
            "roto.model.install",
            "roto.model.download",
            "roto.model.remove",
            "face.model.install",
            "face.model.download",
            "face.model.remove",
            "captions.dubVoice.download",
            "setup.download",
            "setup.remove",
        ] {
            let msg = c.check_command(id, &json!({"id": "x", "path": Roots::at(&r.write, "m.onnx")})).unwrap_err().to_string();
            assert!(msg.contains("not available while file access is confined"), "{id}: {msg}");
        }
        let steps = json!({"steps": [{"command": "file.createProxy", "params": {"path": Roots::at(&r.read, "p.mov")}}]});
        assert!(c.check_command("engine.batch", &steps).is_err());
    }

    /// Watch Folder renders every project dropped in the folder and writes a status file
    /// beside each; Create Shapes from Vector Layer writes the file's images beside the source.
    /// Neither names a checkable write path, so both are refused (also in a batch).
    #[test]
    fn confine_refuses_the_watch_folder_and_shapes_from_vector() {
        let r = Roots::new("2650");
        let c = r.confine();
        for (id, p) in [
            ("file.watchFolder", json!({"folder": Roots::at(&r.write, "watch")})),
            ("file.watchFolder", json!({"folder": Roots::at(&r.read, "watch")})),
            ("layer.create", json!({"op": "shapesFromVector"})),
            ("layer.create", json!({"op": "shapesFromVector", "layers": [1]})),
        ] {
            let msg = c.check_command(id, &p).unwrap_err().to_string();
            assert!(msg.contains("not available while file access is confined"), "{id} {p}: {msg}");
            let steps = json!({"steps": [{"command": id, "params": p}]});
            assert!(c.check_command("engine.batch", &steps).is_err(), "{id} {p} in a batch");
        }
        // The other Create ops write nothing.
        assert!(c.check_command("layer.create", &json!({"op": "editableText"})).is_ok());
        assert!(c.check_command("layer.create", &json!({"op": "editableText", "layers": [1]})).is_ok());
    }

    /// Poll Watch Folder, the commands that open another application or run script
    /// code, Delete Template; the importers writing beside their file; the readers the tables
    /// missed (relative paths, `..`); a drive or share no root is on (never touched).
    #[test]
    fn confine_closes_the_remaining_gaps() {
        let r = Roots::new("2650-review");
        let c = r.confine();
        for id in [
            "file.watchFolder.poll",
            "layer.revealInFinder",
            "edit.editOriginal",
            "cache.openFolder",
            "window.scriptPanel",
            "window.restoreScriptPanels",
            "script.runTasks",
            "scriptui.click",
            "scriptui.set",
            "scriptui.mouse",
            "scriptui.close",
            "templates.delete",
        ] {
            let p = json!({"folder": Roots::at(&r.write, "w"), "name": "Panel.jsx", "kind": "depth", "id": "user/T.ectemplate", "widget": "ok"});
            let msg = c.check_command(id, &p).unwrap_err().to_string();
            assert!(msg.contains("not available while file access is confined"), "{id}: {msg}");
            assert!(c.check_command("engine.batch", &json!({"steps": [{"command": id, "params": p}]})).is_err(), "{id} in a batch");
        }
        // Reading a script window's state stays open.
        assert!(c.check_command("scriptui.list", &json!({})).is_ok());
        // A template's media are written beside the file: a write root only.
        let id = "essential.importTemplate";
        assert!(c.check_command(id, &json!({"path": Roots::at(&r.write, "a.json")})).is_ok(), "{id} in the write root");
        assert!(c.check_command(id, &json!({"path": Roots::at(&r.read, "a.json")})).is_err(), "{id} in a read root");
        // Readers: an absolute path in a root; relative or climbing paths are refused.
        for (id, key) in [
            ("footage.relink", "path"),
            ("layer.newModel", "path"),
            ("file.importAndTrim", "paths"),
            ("mediaBrowser.import", "paths"),
            ("mediaBrowser.list", "path"),
            ("mediaBrowser.fileInfo", "path"),
            ("essential.templateInfo", "path"),
        ] {
            assert!(c.check_command(id, &json!({"item": 1, key: Roots::at(&r.read, "a.mov")})).is_ok(), "{id} in the read root");
            for bad in ["a.mov", r"..\..\a.mov", "../a.mov"] {
                assert!(c.check_command(id, &json!({"item": 1, key: bad})).is_err(), "{id} {key} = {bad}");
            }
        }
        // The Media Browser's own folder (its home folder at first) is not one the agent named.
        assert!(c.check_command("mediaBrowser.list", &json!({})).is_err());
        // `..` in a file parameter of any command; property paths and plain values pass.
        assert!(c.check_command("view.customRgb", &json!({"icc": r"..\..\p.icc"})).is_err());
        assert!(c.check_command("view.customRgb", &json!({"icc": "profiles/../../p.icc"})).is_err());
        assert!(c.check_command("view.customRgb", &json!({"icc": ""})).is_ok());
        assert!(c.check_command("prop.set", &json!({"path": "effects/#1/blurriness", "value": 5})).is_ok());
        // A share or drive no root is on is refused before it is resolved (no connection).
        for far in [r"\\203.0.113.9\share\a.png", "//203.0.113.9/share/a.png", r"\\?\UNC\203.0.113.9\share\a.png", r"\\.\pipe\x", "Q:\\x.png"] {
            let msg = c.check(far, Access::Read).unwrap_err().to_string();
            assert!(msg.contains("outside the automation roots"), "{far}: {msg}");
        }
        // The roots' own drive, also in its verbatim form, still works.
        let verbatim = r.write.canonicalize().unwrap().join("v.png");
        assert!(c.check(&verbatim.to_string_lossy(), Access::Write).is_ok(), "{}", verbatim.display());
        assert!(c.check(&Roots::at(&r.write, "v.png"), Access::Write).is_ok());
    }

    /// Export Look and Export Caption Themes wrote the file they are given into a
    /// read root (only the read check applied); their imports need an absolute path in a root.
    #[test]
    fn confine_checks_look_and_caption_theme_files() {
        let r = Roots::new("2600-looks");
        let c = r.confine();
        for id in ["looks.export", "captions.exportThemes"] {
            assert!(c.check_command(id, &json!({"id": "x", "path": Roots::at(&r.write, "x.json")})).is_ok(), "{id} inside the write root");
            for outside in [Roots::at(&r.read, "x.json"), Roots::at(&r.outside, "x.json"), "x.json".to_string()] {
                assert!(c.check_command(id, &json!({"id": "x", "path": outside})).is_err(), "{id} {outside} must be refused");
            }
        }
        for id in ["looks.import", "captions.importThemes"] {
            assert!(c.check_command(id, &json!({"path": Roots::at(&r.read, "x.json")})).is_ok(), "{id} inside the read root");
            for outside in [Roots::at(&r.outside, "x.json"), "x.json".to_string()] {
                assert!(c.check_command(id, &json!({"path": outside})).is_err(), "{id} {outside} must be refused");
            }
        }
    }

    /// Removing, renaming or replacing an entry of the user's libraries (looks, caption
    /// themes, curve presets in the settings folder) is refused while confined, also in a batch;
    /// adding one stays allowed.
    #[test]
    fn confine_refuses_deleting_and_replacing_library_entries() {
        let r = Roots::new("3346-library");
        let c = r.confine();
        for (id, p) in [
            ("looks.delete", json!({"id": "user-1"})),
            ("looks.rename", json!({"id": "user-1", "name": "Mine"})),
            ("captions.deleteTheme", json!({"id": "user-1"})),
            ("curves.deletePreset", json!({"name": "Mine"})),
            ("curves.import", json!({"path": Roots::at(&r.read, "p.flow"), "replace": true})),
            ("curves.importScriptUi", json!({"replace": true})),
        ] {
            let msg = c.check_command(id, &p).unwrap_err().to_string();
            assert!(msg.contains("not available while file access is confined"), "{id}: {msg}");
            let steps = json!({"steps": [{"command": id, "params": p}]});
            assert!(c.check_command("engine.batch", &steps).is_err(), "{id} in a batch");
        }
        // The additive forms add an entry and lose nothing.
        for (id, p) in [
            ("effect.saveLook", json!({"name": "Mine"})),
            ("captions.saveTheme", json!({"name": "Mine"})),
            ("curves.savePreset", json!({"name": "Mine"})),
            ("looks.favourite", json!({"id": "user-1", "on": true})),
            ("curves.import", json!({"path": Roots::at(&r.read, "p.flow")})),
            ("curves.import", json!({"path": Roots::at(&r.read, "p.flow"), "replace": false})),
            ("curves.importScriptUi", json!({})),
            ("curves.importScriptUi", json!({"replace": false})),
        ] {
            assert!(c.check_command(id, &p).is_ok(), "{id} {p}");
        }
        // A replacing import still needs a readable file.
        assert!(c.check_command("curves.import", &json!({"path": Roots::at(&r.outside, "p.flow")})).is_err());
    }

    /// `file.collectFiles` copies every footage file of the project into its folder: it
    /// asks for the project's footage paths, and each must be readable by the agent.
    #[test]
    fn confine_collect_files_needs_every_footage_path_in_the_roots() {
        let r = Roots::new("3346-collect");
        let c = r.confine();
        let folder = json!({"folder": Roots::at(&r.write, "collected")});
        assert_eq!(c.check_command("file.collectFiles", &folder).unwrap(), vec![Lookup::FootagePaths]);
        // Its folder is still checked as a write.
        assert!(c.check_command("file.collectFiles", &json!({"folder": Roots::at(&r.read, "collected")})).is_err());
        assert!(c.check_command("file.collectFiles", &json!({"folder": Roots::at(&r.outside, "collected")})).is_err());
        // In a batch it is a lookup too: run it on its own.
        let steps = json!({"steps": [{"command": "file.collectFiles", "params": folder}]});
        assert!(c.check_command("engine.batch", &steps).is_err());

        let found = |paths: &[String]| json!({"paths": paths});
        let (inside, write, outside) = (Roots::at(&r.read, "a.png"), Roots::at(&r.write, "b.png"), Roots::at(&r.outside, "x.png"));
        assert!(c.check_lookup(&Lookup::FootagePaths, &found(&[])).is_ok(), "no footage");
        assert!(c.check_lookup(&Lookup::FootagePaths, &found(&[inside.clone(), write.clone()])).is_ok(), "read and write roots");
        for bad in [vec![inside.clone(), outside.clone()], vec![outside.clone()], vec!["rel.png".to_string()], vec![r"\\203.0.113.9\share\x.png".to_string()]] {
            let msg = c.check_lookup(&Lookup::FootagePaths, &found(&bad)).unwrap_err().to_string();
            assert!(msg.contains(bad.last().map(String::as_str).unwrap_or_default()), "names the path: {msg}");
        }
        // A result without a list is not trusted.
        assert!(c.check_lookup(&Lookup::FootagePaths, &json!({})).is_err());
    }

    /// A project in a read root that names a file outside the roots cannot be
    /// collected into a write root; one whose footage is inside the roots collects as before;
    /// unconfined, nothing changes.
    #[test]
    fn confined_collect_files_refuses_footage_outside_the_roots() {
        use std::sync::Arc;

        use effectcraft_engine::color::Label;
        use effectcraft_engine::project::{Footage, FootageKind, ItemKind};

        use crate::{Backend, Session};

        let r = Roots::new("3346-e2e");
        let png = crate::encode_png(2, 2, vec![255; 16], 0).unwrap();
        let save = |name: &str, footage: &[String]| -> String {
            let mut session = Session::default();
            for (i, f) in footage.iter().enumerate() {
                std::fs::write(f, &png).unwrap();
                Arc::make_mut(&mut session.project).add_item(
                    &format!("footage {i}"),
                    Label::Aqua,
                    None,
                    ItemKind::Footage(Footage { path: f.clone(), kind: FootageKind::Still, width: 2, height: 2, has_video: true, ..Default::default() }),
                );
            }
            let project = Roots::at(&r.read, name);
            session.execute("file.saveAs", json!({"path": project})).unwrap();
            project
        };
        let confined = |project: &str| {
            let mut b = Backend::headless(Session::default());
            b.confine(r.confine());
            b.exec("file.open", json!({"path": project})).unwrap();
            b
        };

        // The project is the agent's to read, one of its two files is not.
        let mixed = save("mixed.ecproj", &[Roots::at(&r.read, "in.png"), Roots::at(&r.outside, "secret.png")]);
        let target = Roots::at(&r.write, "collected-mixed");
        let msg = confined(&mixed).exec("file.collectFiles", json!({"folder": target})).unwrap_err().to_string();
        assert!(msg.contains("secret.png") && msg.contains("outside the automation roots"), "{msg}");
        assert!(!std::path::Path::new(&target).exists(), "nothing was created");

        // All footage inside the roots: collected, the copy is in the write root.
        let tidy = save("tidy.ecproj", &[Roots::at(&r.read, "one.png"), Roots::at(&r.write, "two.png")]);
        let target = Roots::at(&r.write, "collected-tidy");
        let done = confined(&tidy).exec("file.collectFiles", json!({"folder": target})).unwrap();
        assert_eq!(done["copied"], json!(2), "{done}");
        assert!(std::path::Path::new(&target).join("(Footage)").join("one.png").is_file());

        // Unconfined: the same project collects, its outside file included.
        let mut free = Backend::headless(Session::default());
        free.exec("file.open", json!({"path": mixed})).unwrap();
        let target = Roots::at(&r.outside, "collected-free");
        let done = free.exec("file.collectFiles", json!({"folder": target})).unwrap();
        assert_eq!(done["copied"], json!(2), "{done}");
        // The library commands are not refused unconfined (this session has no settings folder to edit).
        let msg = free.exec("looks.delete", json!({"id": "user-1"})).unwrap_err().to_string();
        assert!(!msg.contains("not available while file access is confined"), "{msg}");
    }

    /// Update Caption Theme from the track overwrote the user theme its copy came
    /// from, Save Curve Preset replaced a user preset of its name, and Export Essential Graphics
    /// Template embedded footage from outside the roots: refused while confined. The additive
    /// forms stay allowed.
    #[test]
    fn confine_overwrites_and_template_footage() {
        let r = Roots::new("3346-review");
        let c = r.confine();
        for p in [json!({"from": "track"}), json!({"from": "track", "name": "New"}), json!({})] {
            let msg = c.check_command("captions.updateTheme", &p).unwrap_err().to_string();
            assert!(msg.contains("not available while file access is confined"), "{p}: {msg}");
            assert!(c.check_command("engine.batch", &json!({"steps": [{"command": "captions.updateTheme", "params": p}]})).is_err(), "{p} in a batch");
        }
        assert_eq!(c.check_command("captions.updateTheme", &json!({"from": "library"})).unwrap(), Vec::<Lookup>::new(), "re-copying into the project");

        let tpl = json!({"path": Roots::at(&r.write, "t.ectemplate")});
        assert_eq!(c.check_command("essential.exportTemplate", &tpl).unwrap(), vec![Lookup::FootagePaths]);
        assert!(c.check_command("engine.batch", &json!({"steps": [{"command": "essential.exportTemplate", "params": tpl}]})).is_err());

        assert_eq!(c.check_command("curves.savePreset", &json!({"name": "Mine"})).unwrap(), vec![Lookup::CurvePresets("Mine".into())]);
        let presets = json!({"presets": [{"name": "Ease", "builtIn": true}, {"name": "Mine", "builtIn": false}]});
        for name in ["Mine", " mine	", "MINE"] {
            let msg = c.check_lookup(&Lookup::CurvePresets(name.into()), &presets).unwrap_err().to_string();
            assert!(msg.contains("would be replaced"), "{name:?}: {msg}");
        }
        assert!(c.check_lookup(&Lookup::CurvePresets("Other".into()), &presets).is_ok());
        assert!(c.check_lookup(&Lookup::CurvePresets("Ease".into()), &presets).is_ok(), "the engine refuses built-in names itself");
        assert!(c.check_lookup(&Lookup::CurvePresets("Other".into()), &json!({})).is_err(), "no list: not trusted");
    }

    /// A confined agent saves new curve presets but can't replace one.
    #[test]
    fn confined_save_curve_preset_never_replaces_a_user_preset() {
        use std::sync::Arc;

        use effectcraft_engine::config::MemoryConfig;

        use crate::{Backend, Session};

        let r = Roots::new("3346-curves");
        let mut b = Backend::headless(Session { config: Some(Arc::new(MemoryConfig::default())), ..Default::default() });
        b.exec("curves.savePreset", json!({"name": "Mine", "bezier": [0.1, 0.2, 0.3, 0.4]})).unwrap();
        b.confine(r.confine());
        let msg = b.exec("curves.savePreset", json!({"name": "mine", "bezier": [0.9, 0.9, 0.9, 0.9]})).unwrap_err().to_string();
        assert!(msg.contains("would be replaced"), "{msg}");
        b.exec("curves.savePreset", json!({"name": "Mine 2", "bezier": [0.9, 0.9, 0.9, 0.9]})).unwrap();
        let list = b.exec("curves.presets", json!({"group": "User"})).unwrap();
        let mine = list["presets"].as_array().unwrap().iter().find(|p| p["name"] == "Mine").cloned().unwrap();
        assert_eq!(mine["bezier"], json!([0.1, 0.2, 0.3, 0.4]), "the user's curve is kept");
        assert_eq!(list["presets"].as_array().unwrap().len(), 2, "{list}");
    }

    /// Resetting the settings or the shortcuts, deleting a composition preset, clearing a
    /// recent list or deleting / renaming a shortcut preset wipes what the user keeps: refused
    /// while confined, also in a batch. Changing one value, adding and switching stay allowed.
    #[test]
    fn confine_refuses_wiping_settings_and_presets() {
        let r = Roots::new("3356-wipe");
        let c = r.confine();
        for (id, p) in [
            ("prefs.reset", json!({})),
            ("prefs.reset", json!({"page": "general"})),
            ("shortcuts.reset", json!({})),
            ("shortcuts.reset", json!({"command": "file.save"})),
            ("comp.deletePreset", json!({"name": "Mine"})),
            ("file.clearRecent", json!({})),
            ("file.clearRecentFootage", json!({})),
            ("anim.clearRecentPresets", json!({})),
            ("shortcuts.preset", json!({"op": "delete", "name": "Mine"})),
            ("shortcuts.preset", json!({"op": "rename", "name": "Mine", "newName": "Yours"})),
            ("shortcuts.preset", json!({"op": "wipe"})),
        ] {
            let msg = c.check_command(id, &p).unwrap_err().to_string();
            assert!(msg.contains("not available while file access is confined"), "{id} {p}: {msg}");
            let steps = json!({"steps": [{"command": id, "params": p}]});
            assert!(c.check_command("engine.batch", &steps).is_err(), "{id} {p} in a batch");
        }
        for (id, p) in [
            ("prefs.set", json!({"key": "general.undoLevels", "value": 50})),
            ("shortcuts.set", json!({"command": "file.save", "keys": "Cmd+Shift+K"})),
            ("shortcuts.preset", json!({})),
            ("shortcuts.preset", json!({"op": "select", "name": "Mine"})),
            ("shortcuts.preset", json!({"op": "new", "name": "Mine"})),
            ("shortcuts.preset", json!({"op": "duplicate", "name": "Mine"})),
            ("shortcuts.import", json!({"preset": {"name": "Mine", "overrides": {}}})),
            ("comp.presets", json!({})),
        ] {
            assert!(c.check_command(id, &p).is_ok(), "{id} {p}");
        }
    }

    /// Save Composition Preset replaces a saved preset of its name: looked up, and only a
    /// new name is saved (a result without a list is not trusted).
    #[test]
    fn confine_comp_save_preset_needs_a_new_name() {
        let r = Roots::new("3356-presets");
        let c = r.confine();
        let save = json!({"name": " Mine ", "width": 640, "height": 360, "pixelAspect": 1, "frameRate": 24});
        assert_eq!(c.check_command("comp.savePreset", &save).unwrap(), vec![Lookup::CompPresets(" Mine ".into())]);
        assert!(c.check_command("engine.batch", &json!({"steps": [{"command": "comp.savePreset", "params": save}]})).is_err(), "run it on its own");
        let list = json!([{"name": "HD", "width": 1920}, {"name": "Mine", "width": 640}]);
        for name in ["Mine", " Mine ", "mine", "MINE"] {
            let msg = c.check_lookup(&Lookup::CompPresets(name.into()), &list).unwrap_err().to_string();
            assert!(msg.contains("would be replaced"), "{name:?}: {msg}");
        }
        assert!(c.check_lookup(&Lookup::CompPresets("Mine 2".into()), &list).is_ok());
        assert!(c.check_lookup(&Lookup::CompPresets("Mine".into()), &json!([])).is_ok(), "no presets yet");
        assert!(c.check_lookup(&Lookup::CompPresets("Mine".into()), &json!({"presets": []})).is_ok());
        assert!(c.check_lookup(&Lookup::CompPresets("Mine 2".into()), &json!({})).is_err(), "no list: not trusted");
        assert!(c.check_lookup(&Lookup::CompPresets("Mine 2".into()), &json!([{"width": 1}])).is_err(), "a nameless entry: not trusted");
    }

    /// A confined agent saves new composition presets but can't replace or delete
    /// one, nor reset the settings; unconfined the same commands run.
    #[test]
    fn confined_comp_presets_and_settings_are_kept() {
        use std::sync::Arc;

        use effectcraft_engine::config::MemoryConfig;

        use crate::{Backend, Session};

        let r = Roots::new("3356-e2e-presets");
        let mut b = Backend::headless(Session { config: Some(Arc::new(MemoryConfig::default())), ..Default::default() });
        let preset = |name: &str, w: u32| json!({"name": name, "width": w, "height": 360, "pixelAspect": 1, "frameRate": 24});
        b.exec("comp.savePreset", preset("Mine", 640)).unwrap();
        b.exec("prefs.set", json!({"key": "general.undoLevels", "value": 17})).unwrap();
        b.confine(r.confine());
        let msg = b.exec("comp.savePreset", preset("mine", 800)).unwrap_err().to_string();
        assert!(msg.contains("would be replaced"), "{msg}");
        b.exec("comp.savePreset", preset("Mine 2", 800)).unwrap();
        for (id, p) in [("comp.deletePreset", json!({"name": "Mine"})), ("prefs.reset", json!({})), ("shortcuts.reset", json!({}))] {
            let msg = b.exec(id, p).unwrap_err().to_string();
            assert!(msg.contains("not available while file access is confined"), "{id}: {msg}");
        }
        let list = b.exec("comp.presets", json!({})).unwrap();
        let mine = list.as_array().unwrap().iter().find(|p| p["name"] == "Mine").cloned().unwrap();
        assert_eq!(mine["width"], json!(640), "the user's preset is kept: {list}");
        assert_eq!(list.as_array().unwrap().len(), 2, "{list}");
        assert_eq!(b.exec("prefs.get", json!({"key": "general.undoLevels"})).unwrap(), json!(17), "the setting is kept");

        // Unconfined, the same commands run.
        let mut free = Backend::headless(Session { config: Some(Arc::new(MemoryConfig::default())), ..Default::default() });
        free.exec("comp.savePreset", preset("Mine", 640)).unwrap();
        free.exec("comp.savePreset", preset("Mine", 800)).unwrap();
        free.exec("comp.deletePreset", json!({"name": "Mine"})).unwrap();
        free.exec("prefs.set", json!({"key": "general.undoLevels", "value": 17})).unwrap();
        free.exec("prefs.reset", json!({})).unwrap();
        assert_ne!(free.exec("prefs.get", json!({"key": "general.undoLevels"})).unwrap(), json!(17), "reset to the default");
        free.exec("shortcuts.reset", json!({})).unwrap();
    }

    /// A confined agent's purges of every kind keep the depth maps: `edit.purge` and
    /// `cache.purge` run with `keepDepth: true` (alone, in a batch, over a given `false`); unconfined
    /// they run as asked.
    #[test]
    fn confined_purges_keep_the_depth_maps() {
        use crate::{Backend, Session};

        let r = Roots::new("3372-keep");
        let mut b = Backend::headless(Session::default());
        let out = b.exec("edit.purge", json!({"what": "disk"})).unwrap();
        assert!(out.get("keptDepth").is_none(), "unconfined: {out}");
        b.confine(r.confine());
        for p in [json!({}), json!({"what": "all"}), json!({"what": "disk", "keepDepth": false}), Value::Null] {
            let out = b.exec("edit.purge", p.clone()).unwrap();
            assert_eq!(out["keptDepth"], json!(true), "{p}: {out}");
        }
        let steps = json!({"steps": [{"command": "edit.purge", "params": {"what": "memoryAndDisk", "keepDepth": false}}, {"command": "edit.purge"}]});
        let out = b.exec("engine.batch", steps).unwrap();
        assert_eq!(out.to_string().matches("\"keptDepth\":true").count(), 2, "in a batch: {out}");
        // `cache.purge` (no manager in this session to run it): its parameters as they go out.
        assert_eq!(keep_depth_maps("cache.purge", json!({"kind": "all", "keepDepth": false})), json!({"kind": "all", "keepDepth": true}));
        assert_eq!(keep_depth_maps("cache.purge", Value::Null), json!({"keepDepth": true}));
        let nested =
            json!({"steps": [{"id": "engine.batch", "params": {"steps": [{"id": "cache.purge"}]}}, {"command": "layer.select", "params": {"layers": [1]}}]});
        assert_eq!(
            keep_depth_maps("engine.batch", nested),
            json!({"steps": [{"id": "engine.batch", "params": {"steps": [{"id": "cache.purge", "params": {"keepDepth": true}}]}}, {"command": "layer.select", "params": {"layers": [1]}}]})
        );
        assert_eq!(keep_depth_maps("layer.select", json!({"layers": [1]})), json!({"layers": [1]}));
    }

    /// Purging the depth-map cache kind empties every clip's maps (what
    /// `depth.deleteMaps` does for one): refused while confined, alone and in a batch; the other
    /// kinds and the purge of every kind stay allowed.
    #[test]
    fn confined_depth_cache_purge_is_refused() {
        let r = Roots::new("3372-purge");
        let c = r.confine();
        for kind in ["depth", "Depth", " depth "] {
            let msg = c.check_command("cache.purge", &json!({"kind": kind})).unwrap_err().to_string();
            assert!(msg.contains("not available while file access is confined"), "{kind}: {msg}");
        }
        let steps = json!({"steps": [{"command": "cache.purge", "params": {"kind": "depth"}}]});
        assert!(c.check_command("engine.batch", &steps).is_err(), "refused in a batch");
        for p in [json!({}), json!({"kind": "all"}), json!({"kind": "flow"}), json!({"kind": null})] {
            assert!(c.check_command("cache.purge", &p).is_ok(), "{p} stays allowed");
        }
    }

    /// Export Template with the comp it exports asks for that comp's footage only; the
    /// lookup's result is checked as before.
    #[test]
    fn confine_export_template_looks_up_its_comps_footage() {
        let r = Roots::new("3356-lookup-comp");
        let c = r.confine();
        let tpl = json!({"path": Roots::at(&r.write, "t.ectemplate"), "comp": "Main"});
        assert_eq!(c.check_command("essential.exportTemplate", &tpl).unwrap(), vec![Lookup::FootagePaths]);
        let inside = json!({"paths": [Roots::at(&r.read, "a.png")]});
        assert!(c.check_lookup(&Lookup::FootagePaths, &inside).is_ok());
        let outside = json!({"paths": [Roots::at(&r.read, "a.png"), Roots::at(&r.outside, "b.png")]});
        assert!(c.check_lookup(&Lookup::FootagePaths, &outside).unwrap_err().to_string().contains("b.png"));
    }

    /// A confined Export Template of a comp whose footage is inside the roots is
    /// allowed although the project has an unrelated clip outside them; the comp using the outside
    /// clip is refused naming the path; without a comp the whole project is checked.
    #[test]
    fn confined_export_template_checks_only_its_comps_footage() {
        use effectcraft_engine::color::Label;
        use effectcraft_engine::project::{Footage, FootageKind, ItemKind};

        use crate::{Backend, Session};

        let r = Roots::new("3356-e2e-template");
        let png = crate::encode_png(2, 2, vec![255; 16], 0).unwrap();
        let (inside, outside) = (Roots::at(&r.read, "in.png"), Roots::at(&r.outside, "secret.png"));
        let mut session = Session::default();
        let mut clips = vec![];
        for (name, f) in [("inside", &inside), ("outside", &outside)] {
            std::fs::write(f, &png).unwrap();
            let kind = ItemKind::Footage(Footage { path: f.clone(), kind: FootageKind::Still, width: 2, height: 2, has_video: true, ..Default::default() });
            clips.push(std::sync::Arc::make_mut(&mut session.project).add_item(name, Label::Aqua, None, kind));
        }
        let mut comps = vec![];
        for (name, clip) in [("Uses inside", clips[0]), ("Uses outside", clips[1])] {
            session.execute("comp.new", json!({"name": name, "width": 64, "height": 64, "frameRate": 24, "duration": 1})).unwrap();
            let cid = session.active_comp_id().unwrap();
            session.execute("layer.addItem", json!({"comp": cid.0, "item": clip.0, "time": 0})).unwrap();
            session.execute("essential.addComment", json!({"comp": cid.0, "text": "Hello"})).unwrap();
            comps.push(cid);
        }
        let mut b = Backend::headless(session);
        b.confine(r.confine());
        let export = |comp: Option<u64>, file: &str| {
            let mut p = json!({"path": Roots::at(&r.write, file)});
            if let Some(c) = comp {
                p["comp"] = json!(c);
            }
            p
        };

        // The comp using only the inside clip exports, with an outside clip in the project.
        let done = b.exec("essential.exportTemplate", export(Some(comps[0].0), "a.ectemplate")).unwrap();
        assert!(done["bytes"].as_u64().unwrap() > 0, "{done}");
        assert!(r.write.join("a.ectemplate").is_file());
        // The comp using the outside clip is refused, naming the path; nothing is written.
        let msg = b.exec("essential.exportTemplate", export(Some(comps[1].0), "b.ectemplate")).unwrap_err().to_string();
        assert!(msg.contains("secret.png") && msg.contains("outside the automation roots"), "{msg}");
        assert!(!r.write.join("b.ectemplate").exists(), "nothing was written");
        // Without a comp the whole project is checked: refused (fail-safe).
        let msg = b.exec("essential.exportTemplate", export(None, "c.ectemplate")).unwrap_err().to_string();
        assert!(msg.contains("secret.png"), "{msg}");
        assert!(!r.write.join("c.ectemplate").exists());
        // A comp that doesn't exist fails; it is never treated as "all footage is fine".
        assert!(b.exec("essential.exportTemplate", export(Some(999_999), "d.ectemplate")).is_err());
    }

    /// A confined batch step's `$N` reference may carry an id, never a path into a
    /// parameter the tables don't name.
    #[test]
    fn confine_refuses_batch_references_outside_id_keys() {
        let r = Roots::new("2688");
        let c = r.confine();
        for steps in [
            json!([{"command": "prefs.get", "params": {"key": "disk.diskCacheFolder"}}, {"command": "prefs.set", "params": {"key": "autoSave.folder", "value": "$1"}}]),
            json!([{"command": "prefs.get", "params": {"key": "disk.diskCacheFolder"}}, {"command": "renderQueue.setOverflowFolders", "params": {"folders": ["$1"]}}]),
            json!([{"command": "prefs.get", "params": {"key": "x"}}, {"command": "prop.set", "params": {"layer": 1, "path": "x", "value": "$1.0"}}]),
            json!([{"command": "prefs.get", "params": {"key": "x"}}, {"command": "view.customRgb", "params": {"icc": "$1"}}]),
            json!([{"command": "prefs.get", "params": {"key": "x"}}, {"command": "prefs.set", "params": {"values": {"autoSave.folder": "$1"}}}]),
            json!([{"command": "layer.newSolid"}, {"command": "layer.setName", "params": {"layer": "$1.layer", "name": "$1"}}]),
        ] {
            let msg = c.check_command("engine.batch", &json!({"steps": steps})).unwrap_err().to_string();
            assert!(msg.contains("$N"), "{steps}: {msg}");
        }
        let ok = json!({"steps": [{"command": "layer.newSolid"}, {"command": "layer.setName", "params": {"layer": "$1.layer", "name": "x"}}]});
        assert!(c.check_command("engine.batch", &ok).is_ok());
    }

    /// A `$N` reference can't pick what a confined step's checks decide on (which
    /// setting `prefs.set` writes, a template id, a purge kind, a preset op), wherever it sits; an
    /// agent's layer batches (create, then key, style, parent) still run.
    #[test]
    fn confine_batch_references_only_pick_ids() {
        let r = Roots::new("2688-review");
        let c = r.confine();
        let refused = |steps: Value| c.check_command("engine.batch", &json!({"steps": steps})).is_err();
        for step in [
            // `key` picks the setting after the Scripting and kept-list checks saw `$2`.
            json!({"command": "prefs.set", "params": {"key": "$2", "value": true}}),
            json!({"command": "prefs.set", "params": {"key": "$1.key", "value": 0}}),
            json!({"command": "prefs.get", "params": {"key": "$1"}}),
            json!({"command": "templates.create", "params": {"id": "$1"}}),
            json!({"command": "cache.purge", "params": {"kind": "$1"}}),
            json!({"command": "shortcuts.preset", "params": {"op": "$1", "name": "Mine"}}),
            json!({"command": "captions.updateTheme", "params": {"from": "$1"}}),
            // The whole params, a nested object or array under an allowed key, other spellings.
            json!({"command": "prefs.set", "params": "$1"}),
            json!({"command": "layer.setName", "params": {"layer": {"path": "$1"}, "name": "x"}}),
            json!({"command": "layer.setName", "params": {"layers": [["$1"]], "name": "x"}}),
            json!({"command": "layer.setName", "params": {"Layer": "$1", "name": "x"}}),
            json!({"command": "layer.setName", "params": {"layer": 1, "name": "$$1"}}),
            json!({"command": "layer.setName", "params": {"layer": 1, "name": "$+1"}}),
            json!({"id": "prefs.set", "params": {"values": {"autoSave.folder": ["$1"]}}}),
        ] {
            assert!(refused(json!([{"command": "layer.newNull"}, step])), "{step}");
        }
        let ok = json!([
            {"command": "layer.newText", "params": {"text": "Hi", "name": "Title"}},
            {"command": "layer.newNull"},
            {"command": "prop.addKey", "params": {"layer": "$1.layer", "path": "transform/opacity", "time": 0, "value": 0}},
            {"command": "effect.apply", "params": {"layer": "$1.layer", "effect": "Glow"}},
            {"command": "prop.set", "params": {"layer": "$1.layer", "prop": "$4.prop", "value": 5}},
            {"command": "layer.setParent", "params": {"layers": ["$1.layer"], "parent": "$2.layer"}},
            {"command": "comp.open", "params": {"comp": "$1.comp"}},
        ]);
        assert!(c.check_command("engine.batch", &json!({"steps": ok})).is_ok());
    }

    /// End to end, a confined batch can't route a setting's name from an earlier
    /// step into `prefs.set`'s `key` and grant scripts the file access the user withheld.
    #[test]
    fn confined_batch_cant_pick_the_setting_it_writes() {
        use effectcraft_engine::config::MemoryConfig;

        use crate::{Backend, Session};

        let r = Roots::new("2688-review-e2e");
        let mut b = Backend::headless(Session { config: Some(Arc::new(MemoryConfig::default())), ..Default::default() });
        b.confine(r.confine());
        // The folder is absolute (a relative one is refused up front); its last part names the setting.
        let folder = Roots::at(&r.write, "scripting.allowScriptsWriteFiles");
        let steps = json!([
            {"command": "prefs.set", "params": {"key": "autoSave.folder", "value": folder}},
            {"command": "prefs.get", "params": {"key": "autoSave.folder"}},
            {"command": "prefs.set", "params": {"key": "$2", "value": true}},
        ]);
        let msg = b.exec("engine.batch", json!({"steps": steps})).unwrap_err().to_string();
        assert!(msg.contains("$N"), "{msg}");
        assert_eq!(b.exec("prefs.get", json!({"key": "scripting.allowScriptsWriteFiles"})).unwrap(), json!(false));
    }

    /// `prefs.set` of a whole page or list, of the saved composition presets or
    /// recent lists (whole or one entry, by `.` or `/` key, alone or in `values`) or of
    /// `general.recentItems` is refused while confined, also in a batch; so are the workspace
    /// saves and edits. One scalar setting stays allowed.
    #[test]
    fn confine_refuses_prefs_set_wipes_and_workspace_edits() {
        let r = Roots::new("3356r-prefs");
        let c = r.confine();
        for p in [
            json!({"key": "compPresets", "value": []}),
            json!({"key": "compPresets.0.width", "value": 4}),
            json!({"key": "compPresets/0/name", "value": "X"}),
            json!({"key": "recentProjects", "value": []}),
            json!({"key": "recentFootage.0", "value": "x"}),
            json!({"key": "recentPresets", "value": []}),
            json!({"key": "recentFonts", "value": []}),
            json!({"key": "effectsFavorites", "value": []}),
            json!({"key": "general", "value": {}}),
            json!({"key": "labels", "value": []}),
            json!({"key": "general.recentItems", "value": 1}),
            json!({"key": "general/recentItems", "value": 1}),
            json!({"values": {"general.undoLevels": 50, "compPresets": []}}),
            json!({"values": {"general": {"undoLevels": 50}}}),
        ] {
            let msg = c.check_command("prefs.set", &p).unwrap_err().to_string();
            assert!(msg.contains("not available while file access is confined"), "{p}: {msg}");
            assert!(c.check_command("engine.batch", &json!({"steps": [{"command": "prefs.set", "params": p}]})).is_err(), "{p} in a batch");
        }
        for p in [
            json!({"key": "general.undoLevels", "value": 50}),
            json!({"values": {"general.undoLevels": 50, "appearance.theme": "dark"}}),
            json!({"key": "labels.3.color", "value": "#ff0000"}),
        ] {
            assert!(c.check_command("prefs.set", &p).is_ok(), "{p}");
        }
        for (id, p) in [
            ("window.saveWorkspace", json!({})),
            ("window.saveWorkspaceAs", json!({"name": "Mine"})),
            ("window.editWorkspaces", json!({"name": "Mine", "delete": true})),
            ("window.editWorkspaces", json!({"name": "Mine", "rename": "Yours"})),
        ] {
            assert!(c.check_command(id, &p).is_err(), "{id} {p}");
        }
        assert!(c.check_command("window.workspace", &json!({"name": "Editing"})).is_ok());
    }

    /// A confined `prefs.set` can't empty or edit the saved composition
    /// presets nor reset a page; unconfined it can.
    #[test]
    fn confined_prefs_set_keeps_comp_presets() {
        use std::sync::Arc;

        use effectcraft_engine::config::MemoryConfig;

        use crate::{Backend, Session};

        let r = Roots::new("3356r-e2e-prefs");
        let preset = json!({"name": "Mine", "width": 640, "height": 360, "pixelAspect": 1, "frameRate": 24});
        let mut b = Backend::headless(Session { config: Some(Arc::new(MemoryConfig::default())), ..Default::default() });
        b.exec("comp.savePreset", preset.clone()).unwrap();
        b.exec("prefs.set", json!({"key": "general.undoLevels", "value": 17})).unwrap();
        b.confine(r.confine());
        for p in [json!({"key": "compPresets", "value": []}), json!({"key": "compPresets.0.width", "value": 800}), json!({"key": "general", "value": {}})] {
            let msg = b.exec("prefs.set", p.clone()).unwrap_err().to_string();
            assert!(msg.contains("not available while file access is confined"), "{p}: {msg}");
        }
        let list = b.exec("comp.presets", json!({})).unwrap();
        assert_eq!(list.as_array().map(Vec::len), Some(1), "{list}");
        assert_eq!(list[0]["width"], json!(640), "{list}");
        assert_eq!(b.exec("prefs.get", json!({"key": "general.undoLevels"})).unwrap(), json!(17));
        b.exec("prefs.set", json!({"key": "general.undoLevels", "value": 18})).unwrap();

        let mut free = Backend::headless(Session { config: Some(Arc::new(MemoryConfig::default())), ..Default::default() });
        free.exec("comp.savePreset", preset).unwrap();
        free.exec("prefs.set", json!({"key": "compPresets", "value": []})).unwrap();
        assert_eq!(free.exec("comp.presets", json!({})).unwrap(), json!([]), "unconfined, the list is a setting like any other");
    }

    /// `tts.placeAll` imports every `lines[].path` and the looks commands
    /// list the preset files in `presetsDir`: a relative path (resolved against the working
    /// directory, outside every root) is refused like `tts.place`'s; one inside a read root passes.
    #[test]
    fn confine_dialogue_lines_and_look_preset_folders_are_reads() {
        let r = Roots::new("9105");
        let c = r.confine();
        for (id, _, _) in CUSTOM_NESTED_READS {
            assert!(effectcraft_engine::command_specs().iter().any(|s| s.id == *id), "{id} is not a command");
        }
        for id in ["looks.list", "looks.favourite", "looks.export", "effect.applyLook", "effect.applyWithLook"] {
            let mut p = json!({"id": "x", "look": "x", "presetsDir": "p"});
            if id == "looks.export" {
                p["path"] = json!(Roots::at(&r.write, "x.ecpreset"));
            }
            assert!(c.check_command(id, &p).is_err(), "{id} with a relative presetsDir must be refused");
            p["presetsDir"] = json!(Roots::at(&r.outside, "presets"));
            assert!(c.check_command(id, &p).is_err(), "{id} with presetsDir outside the roots must be refused");
            p["presetsDir"] = json!(Roots::at(&r.read, "presets"));
            assert!(c.check_command(id, &p).is_ok(), "{id} with presetsDir inside the read root");
        }
    }

    /// `view.customRgb` reads its `icc` profile (`services.read_file`): a
    /// relative path (resolved against the working directory, outside every root: the app reads it
    /// in bridge mode) is refused like 9080-01's; "" (clear) and a read root's file pass.
    #[test]
    fn confine_custom_rgb_icc_is_a_read() {
        let r = Roots::new("9105-icc");
        let c = r.confine();
        for (id, _) in CUSTOM_READS_UNLESS_EMPTY {
            assert!(effectcraft_engine::command_specs().iter().any(|s| s.id == *id), "{id} is not a command");
        }
        for bad in ["p.icc", "profiles/p.icc", r"profiles\p.icc", " p.icc "] {
            assert!(c.check_command("view.customRgb", &json!({"icc": bad})).is_err(), "icc {bad:?} must be refused");
            let steps = json!({"steps": [{"command": "view.customRgb", "params": {"icc": bad}}]});
            assert!(c.check_command("engine.batch", &steps).is_err(), "batched icc {bad:?} must be refused");
            let nested = json!({"steps": [{"command": "engine.batch", "params": steps}]});
            assert!(c.check_command("engine.batch", &nested).is_err(), "nested batch icc {bad:?} must be refused");
        }
        for ok in ["", "  "] {
            assert!(c.check_command("view.customRgb", &json!({"icc": ok})).is_ok(), "icc {ok:?} clears the profile");
        }
        assert!(c.check_command("view.customRgb", &json!({"icc": Roots::at(&r.read, "p.icc")})).is_ok());
        assert!(c.check_command("view.customRgb", &json!({"red": [0.64, 0.33]})).is_ok(), "no icc at all");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Commands whose parameters are named like files but aren't: property paths
    /// (`path|prop`), project folders, layers to track or target.
    const NOT_FILES: &[&str] = &[
        "camera.createFromSolve",
        "edit.label",
        "edit.pasteReversedKeyframes",
        "effect.editDropdown",
        "essential.addProperty",
        "essential.canAdd",
        "essential.linkProperty",
        "essential.unlinkProperty",
        "keys.paste",
        "keys.set",
        "keys.setEase",
        "keys.setSpatialTangents",
        "project.move",
        "prop.addKey",
        "prop.convertExpressionToKeyframes",
        "prop.deselect",
        "prop.editGradient",
        "prop.get",
        "prop.pickWhip",
        "prop.reset",
        "prop.select",
        "prop.set",
        "prop.setExpression",
        "prop.toggleAnimation",
        "prop.toggleKey",
        "track.new",
        "track.property",
        "track.setTarget",
    ];

    /// The fork's commands whose file-named parameters aren't files (`curves.read`'s
    /// `path` is a property path).
    /// captions' `target` / `source` (captions, words, a theme's marks), audio's
    /// `target` (a loudness) and `output` (which part of the sound).
    const CUSTOM_NOT_FILES: &[&str] = &[
        // Hollistic: Follow an Object's `source` is the clip the object is in.
        "track.follow",
        "curves.read",
        "captions.applyTheme",
        "captions.editTheme",
        "audio.normalize",
        "audio.isolateVoice",
        // Dub to English's `source` is clip|sequence.
        "captions.dubToEnglish",
        // Clean Up Voice's `target` is a loudness (LUFS).
        "audio.cleanUpVoice",
        "audio.cleanUpVoice.preview",
    ];

    /// Every engine command with a parameter named like a file is classified, so a new one
    /// can't silently skip confinement: it reads or writes the files it is given, is
    /// refused, writes where it isn't told (checked by a lookup), sets Render Queue outputs
    /// (checked when the queue renders), or is listed in `NOT_FILES`.
    #[test]
    fn every_command_with_file_parameters_is_classified() {
        const FILE_KEYS: &[&str] =
            &["path", "paths", "folder", "file", "files", "dir", "directory", "output", "outputs", "source", "target", "projectPath", "footageDir"];
        // The looks commands' preset folder.
        const CUSTOM_FILE_KEYS: &[&str] = &["presetsDir"];
        let mut missing = vec![];
        for spec in effectcraft_engine::command_specs() {
            let Some(params) = effectcraft_engine::commands::accepted_params(spec.params) else { continue };
            let id = spec.id;
            let classified = keys_of(READS, id).is_some()
                || keys_of(WRITES, id).is_some()
                || REFUSED.contains(&id)
                || effectcraft_engine::commands::scripts::RUNS_SCRIPTS.contains(&id)
                || IMPLICIT_WRITES.contains(&id)
                || id.starts_with("renderQueue.")
                || id == "render.addOutputModule"
                || NOT_FILES.contains(&id)
                // The fork's tables (and its commands whose file-named parameters aren't files).
                || keys_of(CUSTOM_READS, id).is_some()
                || keys_of(CUSTOM_WRITES, id).is_some()
                || CUSTOM_NEEDS_TARGET.iter().any(|(c, _)| *c == id)
                || CUSTOM_REFUSED.contains(&id)
                || CUSTOM_NOT_FILES.contains(&id)
                || CUSTOM_NESTED_READS.iter().any(|(c, _, _)| *c == id);
            if params.iter().any(|p| FILE_KEYS.contains(&p.as_str()) || CUSTOM_FILE_KEYS.contains(&p.as_str())) && !classified {
                missing.push(format!("{id} {}", spec.params));
            }
        }
        assert!(missing.is_empty(), "add these to READS / WRITES / REFUSED or NOT_FILES:\n{}", missing.join("\n"));
        // And every listed command exists.
        for id in READS.iter().chain(WRITES).chain(MIXED_WRITES).map(|(c, _)| *c).chain(NOT_FILES.iter().copied()) {
            assert!(effectcraft_engine::command_specs().iter().any(|s| s.id == id), "{id} is not a command");
        }
    }

    /// Footage outside the roots shows nothing: a render that asked for it can't be listed by its
    /// files, or a disk cache would keep the empty picture for a session with other
    /// roots. Reads inside the roots record as the inner source tells.
    #[test]
    fn a_refused_footage_read_makes_the_render_unlisted() {
        use effectcraft_engine::render::reads::{FileStamp, ReadFile, ReadLog};
        /// Reads every file, noting it.
        struct Noting;
        impl FootageSource for Noting {
            /// Returns a 1x1 frame and notes the footage path it was asked for.
            fn frame(&self, _: ItemId, f: &Footage, _: Tick) -> Option<Arc<Image>> {
                NOTED.with(|n| n.borrow_mut().push(f.path.clone()));
                Some(Arc::new(Image::new(1, 1)))
            }
            /// Runs `f`, then reports every path noted meanwhile to `reads` as a file with a missing stamp.
            fn recording(&self, reads: &ReadLog, f: &mut dyn FnMut()) {
                f();
                for p in NOTED.with(|n| std::mem::take(&mut *n.borrow_mut())) {
                    reads.note(ReadFile::new(p, FileStamp::Missing));
                }
            }
        }
        thread_local! {
            static NOTED: std::cell::RefCell<Vec<String>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        // (a fresh directory, removed when the test ends, panicking or not)
        let tmp = tempfile::tempdir().unwrap();
        let base = tmp.path();
        let (inside, outside) = (base.join("in"), base.join("elsewhere"));
        for d in [&inside, &outside] {
            std::fs::create_dir_all(d).unwrap();
        }
        let c = Confinement::new(std::slice::from_ref(&inside), &[]).unwrap();
        let src = ConfinedFootage::new(Arc::new(Noting), c);
        let footage = |d: &std::path::Path| Footage { path: d.join("a.png").to_string_lossy().into_owned(), ..Default::default() };
        let read = |f: &Footage| {
            let log = ReadLog::new();
            let mut got = None;
            src.recording(&log, &mut || got = src.frame(ItemId(1), f, Tick::ZERO));
            (got.is_some(), log.into_files())
        };
        let (shown, files) = read(&footage(&inside));
        assert!(shown && files.is_complete() && files.len() == 1, "inside the roots: {files:?}");
        let (shown, files) = read(&footage(&outside));
        assert!(!shown && !files.is_complete(), "outside the roots: {files:?}");
        // The next render on the thread is not affected.
        assert!(read(&footage(&inside)).1.is_complete());
    }

    /// The fork's 1860 readers (Half / Quarter frames, audio tracks,
    /// thumbnails, native audio) count a refused read as upstream's do: a render reading
    /// footage outside the roots through them isn't recorded as a complete file list.
    #[test]
    fn a_refused_fork_read_makes_the_render_unlisted() {
        use effectcraft_engine::render::reads::ReadLog;
        let tmp = tempfile::tempdir().unwrap();
        let (inside, outside) = (tmp.path().join("in"), tmp.path().join("elsewhere"));
        for d in [&inside, &outside] {
            std::fs::create_dir_all(d).unwrap();
        }
        let c = Confinement::new(std::slice::from_ref(&inside), &[]).unwrap();
        let rec = Arc::new(effectcraft_engine::render::footage_forward::Recorder::default());
        let src = ConfinedFootage::new(rec, c);
        let f = Footage { path: outside.join("a.mp4").to_string_lossy().into_owned(), has_video: true, has_audio: true, ..Default::default() };
        let reads: [(&str, &dyn Fn()); 4] = [
            ("frame_reduced", &|| assert!(src.frame_reduced(ItemId(1), &f, Tick::ZERO, 1).is_none())),
            ("audio_track", &|| assert!(src.audio_track(ItemId(1), &f, 1, Tick::ZERO, 4, 48_000).is_none())),
            ("thumbnail_at", &|| assert!(src.thumbnail_at(ItemId(1), &f, Tick::ZERO, 2).is_none())),
            ("audio_native", &|| assert!(src.audio_native(ItemId(1), &f, 0, Tick::ZERO, 0.001).is_none())),
        ];
        for (name, read) in reads {
            let log = ReadLog::new();
            src.recording(&log, &mut || read());
            assert!(!log.into_files().is_complete(), "{name}: a refused read leaves the list incomplete");
        }
    }

    #[test]
    fn watch_folder_and_edit_original_are_refused_while_confined() {
        let dir = std::env::temp_dir();
        let c = Confinement::new(std::slice::from_ref(&dir), std::slice::from_ref(&dir)).unwrap();
        for id in ["file.watchFolder", "file.watchFolder.poll", "edit.editOriginal"] {
            let e = c.check_command(id, &serde_json::json!({"folder": dir.to_string_lossy()})).unwrap_err().to_string();
            assert!(e.contains("not available while file access is confined"), "{id}: {e}");
        }
    }

    #[test]
    fn relative_and_outside_paths_of_newly_listed_commands_are_refused() {
        let base = std::env::temp_dir().join(format!("ec-confine-1243-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let (read, write, outside) = (base.join("in"), base.join("out"), base.join("elsewhere"));
        for d in [&read, &write, &outside] {
            std::fs::create_dir_all(d).unwrap();
        }
        let c = Confinement::new(std::slice::from_ref(&read), std::slice::from_ref(&write)).unwrap();
        let p = |d: &std::path::Path, f: &str| d.join(f).to_string_lossy().into_owned();
        let up = format!("{}/../elsewhere/t.ectemplate", read.display());
        for (id, key) in [
            ("essential.templateInfo", "path"),
            ("file.importProject", "path"),
            ("footage.relink", "path"),
            ("layer.newModel", "path"),
            ("mediaBrowser.fileInfo", "path"),
            ("mediaBrowser.list", "path"),
            ("face.model.install", "path"),
            ("templates.create", "path"),
        ] {
            for bad in ["t.ectemplate".to_string(), "../elsewhere/t.ectemplate".to_string(), up.clone(), p(&outside, "t.ectemplate")] {
                assert!(c.check_command(id, &serde_json::json!({key: bad})).is_err(), "{id} {key}={bad}");
            }
            // The fork refuses installing a model (it writes into the models folder)
            // and asks `templates.create` from a file for where its footage goes.
            let inside = match id {
                "face.model.install" => continue,
                "templates.create" => serde_json::json!({key: p(&read, "t.ectemplate"), "projectPath": p(&write, "new.ecproj")}),
                _ => serde_json::json!({key: p(&read, "t.ectemplate")}),
            };
            assert!(c.check_command(id, &inside).is_ok(), "{id} in a read root");
        }
        // Batched too.
        let steps = serde_json::json!({"steps": [{"command": "essential.templateInfo", "params": {"path": "t.ectemplate"}}]});
        assert!(c.check_command("engine.batch", &steps).is_err());
        // Writes: into a write root only.
        for id in ["file.checkOutput"] {
            for bad in ["cut.xml".to_string(), p(&read, "cut.xml"), p(&outside, "cut.xml")] {
                assert!(c.check_command(id, &serde_json::json!({"path": bad})).is_err(), "{id} {bad}");
            }
            assert!(c.check_command(id, &serde_json::json!({"path": p(&write, "cut.xml")})).is_ok());
        }
        let create = |project: String| serde_json::json!({"path": p(&read, "t.ectemplate"), "projectPath": project});
        assert!(c.check_command("templates.create", &create(p(&read, "new.ecproj"))).is_err(), "templates.create writes projectPath");
        assert!(c.check_command("templates.create", &create(p(&write, "new.ecproj"))).is_ok());
        assert!(c.check_command("file.createProxy", &serde_json::json!({"output": "[compName]_proxy"})).is_ok(), "a template name");
        assert!(c.check_command("file.createProxy", &serde_json::json!({"output": p(&outside, "proxy.mov")})).is_err());
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn a_batch_step_whose_params_are_a_reference_is_refused() {
        let base = std::env::temp_dir().join(format!("ec-confine-batch-ref-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let (read, write) = (base.join("in"), base.join("out"));
        for d in [&read, &write] {
            std::fs::create_dir_all(d).unwrap();
        }
        let c = Confinement::new(std::slice::from_ref(&read), std::slice::from_ref(&write)).unwrap();
        let info = read.join("t.ectemplate").to_string_lossy().into_owned();
        // Step 2's params are step 1's result, which can name any `path`.
        let steps = serde_json::json!({"steps": [
            {"command": "essential.templateInfo", "params": {"path": info}},
            {"command": "file.saveAs", "params": "$1"},
        ]});
        let e = c.check_command("engine.batch", &steps).unwrap_err().to_string();
        assert!(e.contains("must be an object"), "{e}");
        for params in [serde_json::json!("$1.manifest"), serde_json::json!(["$1"]), serde_json::json!(7)] {
            let steps = serde_json::json!({"steps": [{"command": "file.saveAs", "params": params}]});
            assert!(c.check_command("engine.batch", &steps).is_err(), "{params}");
        }
        // Object params (or none) are checked as before.
        let saved = write.join("p.ecproj").to_string_lossy().into_owned();
        let steps = serde_json::json!({"steps": [{"command": "file.saveAs", "params": {"path": saved}}, {"command": "edit.undo"}]});
        assert!(c.check_command("engine.batch", &steps).is_ok());
        let _ = std::fs::remove_dir_all(&base);
    }

    #[cfg(unix)]
    #[test]
    fn a_render_folder_with_a_link_out_of_the_write_roots_is_refused() {
        let base = std::env::temp_dir().join(format!("ec-confine-seq-link-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let (read, write, outside) = (base.join("in"), base.join("out"), base.join("elsewhere"));
        for d in [&read, &write, &outside] {
            std::fs::create_dir_all(d).unwrap();
        }
        let c = Confinement::new(std::slice::from_ref(&read), std::slice::from_ref(&write)).unwrap();
        let template = write.join("frames_[#####].png").to_string_lossy().into_owned();
        let add = serde_json::json!({"output": template});
        let queue = serde_json::json!({"items": [{"outputPath": template}]});
        assert!(c.check_command("renderQueue.add", &add).is_ok());
        assert!(c.check_lookup(&Lookup::RenderOutputs, &queue).is_ok());
        // A link inside the write root is fine.
        std::os::unix::fs::symlink(write.join("kept.png"), write.join("frames_00002.png")).unwrap();
        std::fs::write(write.join("kept.png"), b"x").unwrap();
        assert!(c.check_lookup(&Lookup::RenderOutputs, &queue).is_ok());
        // Frame 1's name leads outside: rendering would truncate that file.
        std::os::unix::fs::symlink(outside.join("victim"), write.join("frames_00001.png")).unwrap();
        assert!(c.check_command("renderQueue.add", &add).is_err());
        assert!(c.check_command("render.preRender", &add).is_err());
        let e = c.check_lookup(&Lookup::RenderOutputs, &queue).unwrap_err().to_string();
        assert!(e.contains("frames_00001.png"), "{e}");
        let _ = std::fs::remove_dir_all(&base);
    }

    #[cfg(unix)]
    #[test]
    fn a_render_folder_that_cannot_be_listed_is_refused() {
        use std::os::unix::fs::PermissionsExt;
        let base = std::env::temp_dir().join(format!("ec-confine-seq-nolist-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let write = base.join("out");
        std::fs::create_dir_all(&write).unwrap();
        let c = Confinement::new(&[], std::slice::from_ref(&write)).unwrap();
        let template = write.join("frames_[#####].png").to_string_lossy().into_owned();
        let add = serde_json::json!({"output": template});
        // Writable and searchable but not listable: a link in it could not be seen.
        std::fs::set_permissions(&write, std::fs::Permissions::from_mode(0o300)).unwrap();
        // A user who can list it anyway (root) sees no difference to test.
        if std::fs::read_dir(&write).is_err() {
            assert!(c.check_command("renderQueue.add", &add).is_err());
        }
        std::fs::set_permissions(&write, std::fs::Permissions::from_mode(0o700)).unwrap();
        assert!(c.check_command("renderQueue.add", &add).is_ok());
        let _ = std::fs::remove_dir_all(&base);
    }

    #[cfg(unix)]
    #[test]
    fn an_errors_only_render_log_linked_out_of_the_write_roots_is_refused_without_log_path() {
        let base = std::env::temp_dir().join(format!("ec-confine-log-link-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let (write, outside) = (base.join("out"), base.join("elsewhere"));
        for d in [&write.join("sub"), &outside] {
            std::fs::create_dir_all(d).unwrap();
        }
        let c = Confinement::new(&[], std::slice::from_ref(&write)).unwrap();
        // The output is a link to another folder inside the root, so scanning the output's real
        // folder for links does not see the log's name beside the output.
        std::fs::write(write.join("sub/shot.mp4"), b"x").unwrap();
        std::os::unix::fs::symlink(write.join("sub/shot.mp4"), write.join("shot.mp4")).unwrap();
        let output = write.join("shot.mp4").to_string_lossy().into_owned();
        let log = effectcraft_engine::project::render_queue::log_path(&output);
        let item = serde_json::json!({"outputPath": output, "logLabel": "Errors Only"});
        let queue = serde_json::json!({"items": [item]});
        assert!(c.check_lookup(&Lookup::RenderOutputs, &queue).is_ok());
        std::fs::write(outside.join("victim"), b"x").unwrap();
        std::os::unix::fs::symlink(outside.join("victim"), &log).unwrap();
        let with_log = serde_json::json!({"items": [{"outputPath": output, "logLabel": "Errors Only", "logPath": log}]});
        assert!(c.check_lookup(&Lookup::RenderOutputs, &with_log).is_err(), "refused when the item names its log");
        // An Errors Only item that has not failed reports no `logPath`, but a failed render would
        // still write its log there.
        assert!(c.check_lookup(&Lookup::RenderOutputs, &queue).is_err(), "refused when the item names no log");
        let _ = std::fs::remove_dir_all(&base);
    }

    #[cfg(unix)]
    #[test]
    fn numbered_render_folders_with_links_out_of_the_write_roots_are_refused() {
        let base = std::env::temp_dir().join(format!("ec-confine-seq-dir-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let (write, outside) = (base.join("out"), base.join("elsewhere"));
        for d in [&write, &outside] {
            std::fs::create_dir_all(d).unwrap();
        }
        let c = Confinement::new(&[], std::slice::from_ref(&write)).unwrap();
        let template = write.join("shot_[###]/f_[#####].png").to_string_lossy().into_owned();
        let add = serde_json::json!({"output": template});
        assert!(c.check_command("renderQueue.add", &add).is_ok(), "no numbered folder exists yet");
        // A numbered folder inside the roots holding a link out is refused.
        std::fs::create_dir(write.join("shot_001")).unwrap();
        assert!(c.check_command("renderQueue.add", &add).is_ok());
        std::os::unix::fs::symlink(outside.join("victim"), write.join("shot_001/f_00001.png")).unwrap();
        assert!(c.check_command("renderQueue.add", &add).is_err());
        std::fs::remove_file(write.join("shot_001/f_00001.png")).unwrap();
        // A numbered folder that is itself a link out is refused.
        std::os::unix::fs::symlink(&outside, write.join("shot_002")).unwrap();
        assert!(c.check_command("render.preRender", &add).is_err());
        // Unrelated names are left alone.
        std::fs::remove_file(write.join("shot_002")).unwrap();
        std::os::unix::fs::symlink(&outside, write.join("shot_notes")).unwrap();
        assert!(c.check_command("renderQueue.add", &add).is_ok());
        let _ = std::fs::remove_dir_all(&base);
    }
}
