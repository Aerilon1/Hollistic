//! The download manager: a queue of components, one transfer at a time on its own thread (no AI
//! worker or AI libraries needed), with per-component [`State`], cancel, retry (download again),
//! remove, and change notifications so caches of "missing" refresh without a restart.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError, RwLock};
use std::time::Duration;

use serde::Serialize;

use crate::archive::{self, Want, part_path};
use crate::catalog::{ArchiveFormat, ArchiveSpec, Base, Component, FileSpec, Item, RUNTIME_ID, SMALL_CARD_BYTES, Source, Tier};
use crate::fetch::{self, Fetch, Stage};
use crate::folders::{Folders, Machine};
use crate::space::{self, SpaceFn, Verdict};
use crate::{CANCELLED, DISK_FULL};

/// A component's state.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(tag = "state", rename_all = "camelCase")]
pub enum State {
    NotInstalled,
    Queued,
    Downloading { done: u64, total: u64, file: String },
    Verifying { done: u64, total: u64, file: String },
    Extracting { file: String },
    Installed,
    Failed { message: String },
    Unavailable { reason: String },
}

/// One component as the setup guide and agents see it.
#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct View {
    pub id: &'static str,
    pub name: &'static str,
    pub what_for: &'static str,
    pub features: &'static [&'static str],
    pub commands: &'static [&'static str],
    pub tier: Tier,
    pub licence: Option<&'static str>,
    pub needs: &'static [&'static str],
    #[serde(flatten)]
    pub state: State,
    /// Bytes downloaded to get it from nothing (this PC's variant).
    pub download_bytes: u64,
    /// Bytes on disk once installed.
    pub installed_bytes: u64,
    /// Bytes still to download now.
    pub remaining_bytes: u64,
    /// Disk space a download needs now (remaining + unpacking + margin) on the tightest drive.
    pub needed_bytes: u64,
    /// Free space on that drive (`None`: unknown).
    pub free_bytes: Option<u64>,
    /// Whether it fits (with what is already queued on the same drive).
    pub fits: bool,
    /// That drive in words (`drive D:`).
    pub drive: Option<String>,
    /// Some of its files come from the folder shipped with the app (no download).
    pub from_bundle: bool,
    /// Some of its files are there but not all (an incomplete copy: it doesn't count as installed).
    pub partial: bool,
    /// `"small card"` when the variant for graphics cards under 8 GB is the one offered.
    pub variant: Option<&'static str>,
}

/// After an install or a removal.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Change {
    pub id: String,
    pub installed: bool,
    pub generation: u64,
}

/// What `remove` did.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Removed {
    pub files: usize,
    pub freed_bytes: u64,
    /// Files kept because another installed component uses them (its id: the file).
    pub kept: Vec<String>,
    /// Files that couldn't be deleted (in use).
    pub problems: Vec<String>,
}

/// The queue at a glance.
#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Status {
    pub generation: u64,
    pub active: Option<String>,
    pub queue: Vec<String>,
    pub busy: bool,
    /// Every component that isn't idle (queued, downloading, failed).
    pub states: Vec<(String, State)>,
}

type Hook = Arc<dyn Fn(&Change) + Send + Sync>;
/// The app's own "can the AI worker start" check, run after the AI libraries arrive.
pub type RuntimeCheck = Arc<dyn Fn() -> Result<(), String> + Send + Sync>;

struct Active {
    id: String,
    cancel: Arc<AtomicBool>,
    state: State,
}

#[derive(Default)]
struct Queue {
    waiting: VecDeque<String>,
    active: Option<Active>,
    failed: Vec<(String, String)>,
    generation: u64,
    running: bool,
}

struct Inner {
    catalog: &'static [Component],
    folders: RwLock<Folders>,
    machine: RwLock<Machine>,
    space: SpaceFn,
    runtime_check: RwLock<Option<RuntimeCheck>>,
    /// The runtime check's last answer (`None`: no check installed).
    runtime_ok: RwLock<Option<bool>>,
    q: Mutex<Queue>,
    idle: Condvar,
    hooks: Mutex<Vec<Hook>>,
    /// A folder of verified downloads to reuse (packaging; `None` in the app).
    cache: RwLock<Option<PathBuf>>,
}

/// What [`Manager::import`] did.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Imported {
    /// Files copied (size and, where pinned, SHA-256 checked).
    pub copied: usize,
    pub bytes: u64,
}

/// The download manager. Cheap to clone (shared).
#[derive(Clone)]
pub struct Manager {
    inner: Arc<Inner>,
}

/// What getting one component takes.
#[derive(Default)]
struct Plan {
    steps: Vec<Step>,
    /// Bytes downloaded.
    download: u64,
    /// Bytes copied from the bundled folder.
    copy: u64,
    /// (a path on the drive, bytes) for the space check.
    needs: Vec<(PathBuf, u64)>,
    /// Why it can't be got (`Some`: unavailable).
    blocked: Option<String>,
    from_bundle: bool,
}

enum Step {
    Copy { src: PathBuf, dest: PathBuf, size: u64, sha: Option<&'static str>, label: String },
    Get { url: String, dest: PathBuf, size: u64, sha: &'static str, label: String },
    Unpack { archive: ArchiveSpec, at: PathBuf, wants: Vec<Want> },
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

fn read<T: Clone>(m: &RwLock<T>) -> T {
    m.read().unwrap_or_else(PoisonError::into_inner).clone()
}

fn label_of(f: &FileSpec) -> String {
    f.path.rsplit('/').next().unwrap_or(f.path).to_string()
}

/// "Drive D: ran out of space while downloading Auto captions. Free up space and try again."
fn disk_full_text(name: &str, err: &str) -> String {
    match err.find(DISK_FULL) {
        Some(at) => {
            let path = err.get(at + DISK_FULL.len()..).unwrap_or("");
            let drive = space::drive_name(Path::new(path));
            let drive = drive.get(..1).map(str::to_uppercase).unwrap_or_default() + drive.get(1..).unwrap_or("");
            format!("{drive} ran out of space while downloading {name}. Free up space and try again.")
        }
        None => err.to_string(),
    }
}

const NO_NVIDIA: &str = "AI features need an NVIDIA graphics card (GTX 16-series or newer), and this PC doesn't seem to have one, so this download wouldn't help. Face finding, removing backgrounds, voice isolation, the Roto Brush model and the English voice work without one, only slower.";
const NO_SOURCE: &str = "it only comes with some copies of Hollistic (it can't be downloaded).";
const NO_FOLDER: &str = "There's no folder to save it in.";

impl Manager {
    /// A manager over `catalog` (usually [`crate::CATALOG`]).
    pub fn new(catalog: &'static [Component], folders: Folders, machine: Machine, space: SpaceFn) -> Manager {
        let m = Manager {
            inner: Arc::new(Inner {
                catalog,
                folders: RwLock::new(folders),
                machine: RwLock::new(machine),
                space,
                runtime_check: RwLock::new(None),
                runtime_ok: RwLock::new(None),
                q: Mutex::new(Queue::default()),
                idle: Condvar::new(),
                hooks: Mutex::new(vec![]),
                cache: RwLock::new(None),
            }),
        };
        m.clean_parts();
        m
    }

    /// The real catalog, this PC and the real free-space reader.
    pub fn system(folders: Folders) -> Manager {
        Manager::new(crate::CATALOG, folders, Machine::detect(), space::system())
    }

    pub fn catalog(&self) -> &'static [Component] {
        self.inner.catalog
    }

    pub fn folders(&self) -> Folders {
        read(&self.inner.folders)
    }

    pub fn set_folders(&self, f: Folders) {
        *self.inner.folders.write().unwrap_or_else(PoisonError::into_inner) = f;
        self.refresh_runtime();
    }

    pub fn machine(&self) -> Machine {
        read(&self.inner.machine)
    }

    pub fn set_machine(&self, m: Machine) {
        *self.inner.machine.write().unwrap_or_else(PoisonError::into_inner) = m;
    }

    /// Set the video memory (keeps what else is known).
    pub fn set_vram(&self, vram: Option<u64>) {
        let mut m = self.inner.machine.write().unwrap_or_else(PoisonError::into_inner);
        if vram.is_some() {
            m.vram = vram;
        }
    }

    /// The app's own AI-libraries check: the libraries count as installed when it passes, and a
    /// download of them fails when it doesn't afterwards.
    pub fn set_runtime_check(&self, check: Option<RuntimeCheck>) {
        *self.inner.runtime_check.write().unwrap_or_else(PoisonError::into_inner) = check;
        self.refresh_runtime();
    }

    fn refresh_runtime(&self) {
        let check = read(&self.inner.runtime_check);
        let ok = check.map(|c| c().is_ok());
        *self.inner.runtime_ok.write().unwrap_or_else(PoisonError::into_inner) = ok;
    }

    /// Reuse downloads from `dir` and keep a copy of each new one there (packaging, so a second
    /// package doesn't download ~2 GB again). A cached file is used only when its size and
    /// SHA-256 match the pin again; a damaged one is deleted and downloaded anew.
    pub fn set_cache(&self, dir: Option<PathBuf>) {
        *self.inner.cache.write().unwrap_or_else(PoisonError::into_inner) = dir;
    }

    /// Call `f` after every install or removal (on the download thread).
    pub fn on_change(&self, f: impl Fn(&Change) + Send + Sync + 'static) {
        lock(&self.inner.hooks).push(Arc::new(f));
    }

    /// Bumped after every install or removal: compare it to notice changes.
    pub fn generation(&self) -> u64 {
        lock(&self.inner.q).generation
    }

    fn component(&self, id: &str) -> Option<&'static Component> {
        self.inner.catalog.iter().find(|c| c.id == id)
    }

    // ------------------------------------------------------------------------------------------
    // what is there
    // ------------------------------------------------------------------------------------------

    fn installed_items(&self, items: &[Item], f: &Folders) -> bool {
        items.iter().flat_map(Item::files).all(|x| f.found(&x).is_some())
    }

    /// The variant of `c` this PC gets: the small-card one under 8 GB of video memory, or
    /// whichever is installed when the other isn't.
    fn items_of(&self, c: &Component, f: &Folders) -> (&'static [Item], Option<&'static str>) {
        let Some(small) = c.small_card_items else { return (c.items, None) };
        let vram = self.machine().vram;
        let small_card = vram.is_some_and(|v| v > 0 && v < SMALL_CARD_BYTES);
        let (first, other) = if small_card { (small, c.items) } else { (c.items, small) };
        let pick = if !self.installed_items(first, f) && self.installed_items(other, f) { other } else { first };
        (pick, (std::ptr::eq(pick, small)).then_some("small card"))
    }

    /// Whether `c` is installed.
    pub fn installed(&self, c: &Component) -> bool {
        if c.id == RUNTIME_ID && read(&self.inner.runtime_ok) == Some(true) {
            return true;
        }
        let f = self.folders();
        let (items, _) = self.items_of(c, &f);
        self.installed_items(items, &f)
    }

    fn plan(&self, c: &Component) -> Plan {
        let f = self.folders();
        let (items, _) = self.items_of(c, &f);
        let mut p = Plan::default();
        if c.id == RUNTIME_ID && read(&self.inner.runtime_ok) == Some(true) {
            return p;
        }
        let mut max_archive = 0u64;
        let mut archive_at: Option<PathBuf> = None;
        for item in items {
            match item {
                Item::File { file, source } => {
                    if f.found(file).is_some() {
                        continue;
                    }
                    let Some(dest) = f.dest(file) else {
                        p.blocked.get_or_insert_with(|| NO_FOLDER.into());
                        continue;
                    };
                    if let Some(src) = f.bundled(file) {
                        p.from_bundle = true;
                        p.copy += file.size;
                        p.needs.push((dest.clone(), file.size));
                        p.steps.push(Step::Copy { src, dest, size: file.size, sha: file.sha256, label: label_of(file) });
                        continue;
                    }
                    let url = match source {
                        Source::Url(u) => Some(u.to_string()),
                        Source::Mirror(rel) => f
                            .mirror
                            .as_deref()
                            .map(str::trim)
                            .filter(|m| m.starts_with("https://") || m.starts_with("http://"))
                            .map(|m| format!("{}/{}", m.trim_end_matches('/'), rel.trim_start_matches('/'))),
                        Source::Manual => None,
                    };
                    let (Some(url), Some(sha)) = (url, file.sha256) else {
                        p.blocked.get_or_insert_with(|| NO_SOURCE.into());
                        continue;
                    };
                    p.download += file.size;
                    p.needs.push((dest.clone(), file.size));
                    p.steps.push(Step::Get { url, dest, size: file.size, sha, label: label_of(file) });
                }
                Item::Archive(a) => {
                    let missing: Vec<&crate::catalog::Member> = a.members.iter().filter(|m| f.found(&m.file).is_none()).collect();
                    if missing.is_empty() {
                        continue;
                    }
                    // All of them shipped with the app: copy, no download.
                    if missing.iter().all(|m| f.bundled(&m.file).is_some()) {
                        for m in &missing {
                            let (Some(src), Some(dest)) = (f.bundled(&m.file), f.dest(&m.file)) else { continue };
                            p.from_bundle = true;
                            p.copy += m.file.size;
                            p.needs.push((dest.clone(), m.file.size));
                            p.steps.push(Step::Copy { src, dest, size: m.file.size, sha: m.file.sha256, label: label_of(&m.file) });
                        }
                        continue;
                    }
                    let mut wants = vec![];
                    for m in &missing {
                        let Some(dest) = f.dest(&m.file) else {
                            p.blocked.get_or_insert_with(|| NO_FOLDER.into());
                            continue;
                        };
                        p.needs.push((dest.clone(), m.file.size));
                        wants.push(Want { suffix: m.suffix.into(), dest, size: m.file.size, sha256: m.file.sha256.map(str::to_string) });
                    }
                    let base = missing.first().and_then(|m| f.dir(m.file.base));
                    let Some(at) = f.downloads.clone().or_else(|| base.map(|b| b.join(".downloads"))) else {
                        p.blocked.get_or_insert_with(|| NO_FOLDER.into());
                        continue;
                    };
                    p.download += a.size;
                    max_archive = max_archive.max(a.size);
                    archive_at.get_or_insert_with(|| at.clone());
                    p.steps.push(Step::Unpack { archive: *a, at: at.join(a.name), wants });
                }
            }
        }
        // Archives are fetched and unpacked one at a time and deleted: the biggest one at once.
        if let Some(at) = archive_at {
            p.needs.push((at, max_archive));
        }
        p
    }

    fn verdict(&self, needs: &[(PathBuf, u64)]) -> Option<Verdict> {
        space::verdicts(needs, &self.inner.space).into_iter().next()
    }

    /// The needs of everything queued or downloading (for the space check of more).
    fn pending_needs(&self, except: &[&str]) -> Vec<(PathBuf, u64)> {
        let ids: Vec<String> = {
            let q = lock(&self.inner.q);
            q.active.iter().map(|a| a.id.clone()).chain(q.waiting.iter().cloned()).collect()
        };
        ids.iter().filter(|id| !except.contains(&id.as_str())).filter_map(|id| self.component(id)).flat_map(|c| self.plan(c).needs).collect()
    }

    fn state_of(&self, c: &Component, plan: &Plan) -> State {
        {
            let q = lock(&self.inner.q);
            if let Some(a) = q.active.as_ref().filter(|a| a.id == c.id) {
                return a.state.clone();
            }
            if q.waiting.iter().any(|w| w == c.id) {
                return State::Queued;
            }
        }
        if self.installed(c) {
            return State::Installed;
        }
        if let Some((_, m)) = lock(&self.inner.q).failed.iter().find(|(id, _)| id == c.id) {
            return State::Failed { message: m.clone() };
        }
        if c.needs_nvidia && self.machine().nvidia == Some(false) {
            return State::Unavailable { reason: NO_NVIDIA.into() };
        }
        if let Some(why) = &plan.blocked {
            return State::Unavailable { reason: why.clone() };
        }
        State::NotInstalled
    }

    /// One component.
    pub fn view(&self, id: &str) -> Option<View> {
        let c = self.component(id)?;
        let f = self.folders();
        let (items, variant) = self.items_of(c, &f);
        let plan = self.plan(c);
        let state = self.state_of(c, &plan);
        let mut needs = self.pending_needs(&[c.id]);
        let idle = matches!(state, State::NotInstalled | State::Failed { .. });
        if idle {
            needs.extend(plan.needs.iter().cloned());
        }
        let v = if plan.needs.is_empty() && !idle { None } else { self.verdict(&needs) };
        Some(View {
            id: c.id,
            name: c.name,
            what_for: c.what_for,
            features: c.features,
            commands: c.commands,
            tier: c.tier,
            licence: c.licence,
            needs: c.needs,
            download_bytes: items.iter().map(Item::download_bytes).sum(),
            installed_bytes: items.iter().flat_map(Item::files).map(|x| x.size).sum(),
            remaining_bytes: if matches!(state, State::Installed) { 0 } else { plan.download },
            needed_bytes: v.as_ref().map_or(0, |v| v.needed),
            free_bytes: v.as_ref().and_then(|v| v.free),
            fits: v.as_ref().is_none_or(|v| v.fits),
            drive: v.map(|v| v.drive),
            // Installed, it came with Hollistic when the bundled folder has it all, or
            // (portable) the package shipped every file of it where it is.
            from_bundle: plan.from_bundle
                || (matches!(state, State::Installed)
                    && items.iter().flat_map(Item::files).all(|x| f.bundled(&x).is_some_and(|p| p.is_file()) || f.shipped(&x))),
            partial: !matches!(state, State::Installed) && {
                let files: Vec<_> = items.iter().flat_map(Item::files).collect();
                let found = files.iter().filter(|x| f.found(x).is_some()).count();
                found > 0 && found < files.len()
            },
            variant,
            state,
        })
    }

    /// Every component, in catalog order.
    pub fn list(&self) -> Vec<View> {
        self.inner.catalog.iter().filter_map(|c| self.view(c.id)).collect()
    }

    pub fn status(&self) -> Status {
        let q = lock(&self.inner.q);
        let mut states: Vec<(String, State)> = vec![];
        if let Some(a) = &q.active {
            states.push((a.id.clone(), a.state.clone()));
        }
        states.extend(q.waiting.iter().map(|w| (w.clone(), State::Queued)));
        states.extend(q.failed.iter().map(|(id, m)| (id.clone(), State::Failed { message: m.clone() })));
        Status {
            generation: q.generation,
            active: q.active.as_ref().map(|a| a.id.clone()),
            queue: q.waiting.iter().cloned().collect(),
            busy: q.active.is_some() || !q.waiting.is_empty(),
            states,
        }
    }

    // ------------------------------------------------------------------------------------------
    // downloading
    // ------------------------------------------------------------------------------------------

    /// Queue `ids` (and, with `with_needs`, the components they need that aren't installed),
    /// after checking they can be got and fit together with what is already queued. Returns the
    /// ids queued, in order.
    pub fn download(&self, ids: &[&str], with_needs: bool) -> Result<Vec<String>, String> {
        let mut order: Vec<&'static Component> = vec![];
        fn add(m: &Manager, c: &'static Component, with_needs: bool, order: &mut Vec<&'static Component>, depth: usize) {
            if depth > 8 || order.iter().any(|o| o.id == c.id) {
                return;
            }
            if with_needs {
                for n in c.needs {
                    if let Some(nc) = m.component(n) {
                        add(m, nc, with_needs, order, depth + 1);
                    }
                }
            }
            order.push(c);
        }
        for id in ids {
            let c = self.component(id).ok_or_else(|| format!("unknown component `{id}`"))?;
            add(self, c, with_needs, &mut order, 0);
        }
        let mut todo: Vec<&'static Component> = vec![];
        let mut needs: Vec<(PathBuf, u64)> = vec![];
        for c in order {
            let plan = self.plan(c);
            match self.state_of(c, &plan) {
                State::Installed | State::Queued | State::Downloading { .. } | State::Verifying { .. } | State::Extracting { .. } => continue,
                State::Unavailable { reason } => {
                    // A need that can't be got doesn't stop the asked-for component.
                    if ids.contains(&c.id) {
                        return Err(format!("{}: {reason}", c.name));
                    }
                    continue;
                }
                State::NotInstalled | State::Failed { .. } => {}
            }
            needs.extend(plan.needs);
            todo.push(c);
        }
        if todo.is_empty() {
            return Ok(vec![]);
        }
        needs.extend(self.pending_needs(&[]));
        if let Some(v) = self.verdict(&needs).filter(|v| !v.fits) {
            let what = match todo.as_slice() {
                [one] => one.name.to_string(),
                _ => "These downloads".to_string(),
            };
            return Err(space::refusal(&what, &v));
        }
        let queued: Vec<String> = todo.iter().map(|c| c.id.to_string()).collect();
        {
            let mut q = lock(&self.inner.q);
            for id in &queued {
                q.failed.retain(|(f, _)| f != id);
                q.waiting.push_back(id.clone());
            }
        }
        self.start();
        Ok(queued)
    }

    /// Queue every component whose missing files all ship with the app (no download). Those
    /// that need an NVIDIA card are left out without one: refused, they stopped all the others.
    pub fn install_bundled(&self) -> Vec<String> {
        let ids: Vec<&str> = self
            .inner
            .catalog
            .iter()
            .filter(|c| {
                if c.needs_nvidia && self.machine().nvidia == Some(false) {
                    return false;
                }
                let p = self.plan(c);
                p.from_bundle && p.download == 0 && p.blocked.is_none() && !p.steps.is_empty()
            })
            .map(|c| c.id)
            .collect();
        self.download(&ids, false).unwrap_or_default()
    }

    fn start(&self) {
        let mut q = lock(&self.inner.q);
        if q.running || q.waiting.is_empty() {
            return;
        }
        q.running = true;
        drop(q);
        let me = self.clone();
        if let Err(e) = std::thread::Builder::new().name("ec-components".into()).spawn(move || me.run()) {
            let mut q = lock(&self.inner.q);
            q.running = false;
            let ids: Vec<String> = q.waiting.drain(..).collect();
            for id in ids {
                q.failed.push((id, format!("couldn't start the download: {e}")));
            }
            self.inner.idle.notify_all();
        }
    }

    fn run(&self) {
        loop {
            let next = {
                let mut q = lock(&self.inner.q);
                match q.waiting.pop_front() {
                    Some(id) => {
                        let cancel = Arc::new(AtomicBool::new(false));
                        q.active = Some(Active { id: id.clone(), cancel: cancel.clone(), state: State::Queued });
                        Some((id, cancel))
                    }
                    None => {
                        q.running = false;
                        q.active = None;
                        self.inner.idle.notify_all();
                        None
                    }
                }
            };
            let Some((id, cancel)) = next else { return };
            let result = match self.component(&id) {
                Some(c) => self.execute(c, &cancel),
                None => Err(format!("unknown component `{id}`")),
            };
            let installed = result.is_ok();
            let generation = {
                let mut q = lock(&self.inner.q);
                q.active = None;
                match result {
                    Ok(()) => {}
                    Err(e) if e == CANCELLED => {}
                    Err(e) => {
                        log::warn!("download of {id}: {e}");
                        q.failed.retain(|(f, _)| *f != id);
                        q.failed.push((id.clone(), e));
                    }
                }
                if installed {
                    q.generation = q.generation.wrapping_add(1);
                }
                q.generation
            };
            if installed {
                self.notify(&Change { id, installed: true, generation });
            }
        }
    }

    fn notify(&self, change: &Change) {
        if change.id == RUNTIME_ID {
            self.refresh_runtime();
        }
        let hooks = lock(&self.inner.hooks).clone();
        for h in hooks {
            h(change);
        }
    }

    fn set_state(&self, id: &str, s: State) {
        if let Some(a) = lock(&self.inner.q).active.as_mut().filter(|a| a.id == id) {
            a.state = s;
        }
    }

    fn execute(&self, c: &Component, cancel: &Arc<AtomicBool>) -> Result<(), String> {
        let plan = self.plan(c);
        if let Some(why) = &plan.blocked {
            return Err(why.clone());
        }
        if c.needs_nvidia && self.machine().nvidia == Some(false) {
            return Err(NO_NVIDIA.into());
        }
        // The space again, now that it is this one's turn (others may have filled the drive).
        if let Some(v) = self.verdict(&plan.needs).filter(|v| !v.fits) {
            return Err(space::refusal(c.name, &v));
        }
        let is_cancelled = || cancel.load(Ordering::Relaxed);
        let total = plan.download + plan.copy;
        let mut done = 0u64;
        for step in &plan.steps {
            if is_cancelled() {
                return Err(CANCELLED.into());
            }
            match step {
                Step::Copy { src, dest, size, sha, label } => {
                    self.set_state(c.id, State::Downloading { done, total, file: label.clone() });
                    fetch::copy_verified(src, dest, *size, *sha, &is_cancelled).map_err(|e| disk_full_text(c.name, &e))?;
                    done += size;
                }
                Step::Get { url, dest, size, sha, label } => {
                    self.get(c, url, dest, *size, sha, label, done, total, &is_cancelled)?;
                    done += size;
                }
                Step::Unpack { archive, at, wants } => {
                    let r = self.get(c, archive.url, at, archive.size, archive.sha256, archive.name, done, total, &is_cancelled).and_then(|()| {
                        let limit = wants.iter().map(|w| w.size).sum::<u64>().saturating_mul(64).max(1 << 30);
                        let id = c.id;
                        let mut progress = |file: &str| self.set_state(id, State::Extracting { file: file.rsplit('/').next().unwrap_or(file).to_string() });
                        let r = match archive.format {
                            ArchiveFormat::Zip => archive::extract_zip(at, wants, &is_cancelled, &mut progress),
                            ArchiveFormat::TarGz => archive::extract_tar_gz(at, wants, limit, &is_cancelled, &mut progress),
                        };
                        r.map_err(|e| disk_full_text(c.name, &e))
                    });
                    let _ = std::fs::remove_file(at);
                    if let Some(dir) = at.parent() {
                        let _ = std::fs::remove_dir(dir);
                        // A failed first download leaves no empty runtime folder behind (the
                        // app would take it for a runtime); a folder holding anything stays.
                        if r.is_err() {
                            // At most two levels (`cuda\bin`, `audio\dfn3`): never above its folder.
                            for w in wants {
                                let mut d = w.dest.parent().map(Path::to_path_buf);
                                for _ in 0..2 {
                                    let Some(p) = d.filter(|p| std::fs::remove_dir(p).is_ok()) else { break };
                                    d = p.parent().map(Path::to_path_buf);
                                }
                            }
                            if let Some(root) = dir.parent() {
                                let _ = std::fs::remove_dir(root);
                            }
                        }
                    }
                    r?;
                    done += archive.size;
                }
            }
        }
        if !self.installed_items(self.items_of(c, &self.folders()).0, &self.folders()) {
            return Err("some files are still missing after the download: try again".into());
        }
        if c.id == RUNTIME_ID
            && let Some(check) = read(&self.inner.runtime_check)
        {
            check().map_err(|e| format!("the AI libraries arrived, but the AI engine still can't start: {e}"))?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn get(
        &self,
        c: &Component,
        url: &str,
        dest: &Path,
        size: u64,
        sha: &str,
        label: &str,
        done: u64,
        total: u64,
        cancel: &dyn Fn() -> bool,
    ) -> Result<(), String> {
        let id = c.id;
        let file = label.to_string();
        let mut progress = |stage: Stage, d: u64, _t: u64| {
            let s = match stage {
                Stage::Downloading => State::Downloading { done: done + d, total, file: file.clone() },
                Stage::Verifying => State::Verifying { done: done + d, total, file: file.clone() },
            };
            self.set_state(id, s);
        };
        let cached = read(&self.inner.cache).map(|d| d.join(cache_name(sha, url)));
        if let Some(cached) = cached.as_deref().filter(|p| std::fs::metadata(p).is_ok_and(|m| m.is_file() && m.len() == size)) {
            progress(Stage::Verifying, 0, size);
            match fetch::copy_verified(cached, dest, size, Some(sha), cancel) {
                Ok(()) => return Ok(()),
                Err(e) if e == CANCELLED => return Err(e),
                Err(e) => {
                    log::warn!("cached download {} not used: {e}", cached.display());
                    let _ = std::fs::remove_file(cached);
                }
            }
        }
        fetch::fetch(&Fetch { url, dest, size, sha256: sha }, cancel, &mut progress).map_err(|e| disk_full_text(c.name, &e))?;
        // Checked by the download just now: copied without hashing again. A failed copy only
        // means the next run downloads it again.
        if let Some(cached) = cached
            && let Err(e) = fetch::copy_verified(dest, &cached, size, None, cancel)
        {
            log::warn!("couldn't keep a copy of {label} in {}: {e}", cached.display());
        }
        Ok(())
    }

    /// Install `id` from files already on this PC: each of its files is looked for in `from`
    /// (at its path, under its models subfolder (`frame-weights`, `roto`) or the runtime's `ort` /
    /// `cuda\bin`, or by its file name) and copied in when its size and, where pinned, SHA-256
    /// match. For parts with no public download (packaging), and for an AI-libraries folder
    /// someone already has. Every file must be found.
    pub fn import(&self, id: &str, from: &Path) -> Result<Imported, String> {
        let c = self.component(id).ok_or_else(|| format!("unknown component `{id}`"))?;
        if lock(&self.inner.q).active.as_ref().is_some_and(|a| a.id == id) {
            return Err(format!("{} is downloading: cancel it first", c.name));
        }
        if !from.is_dir() {
            return Err(format!("{} is not a folder", from.display()));
        }
        let f = self.folders();
        let (items, _) = self.items_of(c, &f);
        let mut plan: Vec<(PathBuf, PathBuf, FileSpec)> = vec![];
        let mut missing: Vec<String> = vec![];
        for file in items.iter().flat_map(Item::files) {
            let dest = f.dest(&file).ok_or_else(|| format!("{}: {NO_FOLDER}", c.name))?;
            match import_candidates(from, &file).into_iter().find(|p| std::fs::metadata(p).is_ok_and(|m| m.is_file() && m.len() == file.size)) {
                Some(src) => plan.push((src, dest, file)),
                None => missing.push(format!("{} ({} bytes)", file.path, file.size)),
            }
        }
        if !missing.is_empty() {
            return Err(format!("{}: not found in {} with the expected size: {}", c.name, from.display(), missing.join(", ")));
        }
        let mut out = Imported::default();
        for (src, dest, file) in plan {
            fetch::copy_verified(&src, &dest, file.size, file.sha256, &|| false).map_err(|e| format!("{}: {}", c.name, disk_full_text(c.name, &e)))?;
            out.copied += 1;
            out.bytes += file.size;
        }
        let generation = {
            let mut q = lock(&self.inner.q);
            q.failed.retain(|(x, _)| x != id);
            q.generation = q.generation.wrapping_add(1);
            q.generation
        };
        self.notify(&Change { id: id.to_string(), installed: true, generation });
        Ok(out)
    }

    /// Cancel `id` (queued or downloading), or everything. Returns the ids cancelled.
    pub fn cancel(&self, id: Option<&str>) -> Vec<String> {
        let mut q = lock(&self.inner.q);
        let mut out = vec![];
        q.waiting.retain(|w| {
            let hit = id.is_none_or(|i| i == w);
            if hit {
                out.push(w.clone());
            }
            !hit
        });
        if let Some(a) = q.active.as_ref().filter(|a| id.is_none_or(|i| i == a.id)) {
            a.cancel.store(true, Ordering::Relaxed);
            out.push(a.id.clone());
        }
        // Cancelling a failed one clears its message.
        q.failed.retain(|(f, _)| id.is_some_and(|i| i != f));
        out
    }

    /// Wait until nothing is queued or downloading (`false`: timed out).
    pub fn wait_idle(&self, timeout: Duration) -> bool {
        let q = lock(&self.inner.q);
        let (q, r) = self.inner.idle.wait_timeout_while(q, timeout, |q| q.running || !q.waiting.is_empty()).unwrap_or_else(PoisonError::into_inner);
        drop(q);
        !r.timed_out()
    }

    // ------------------------------------------------------------------------------------------
    // removing
    // ------------------------------------------------------------------------------------------

    /// Delete `id`'s files to free space: never a file another installed component uses, never
    /// anything outside the models and runtime folders (the bundled folder, a configured frame
    /// weights folder and older Roto Brush places are only read).
    pub fn remove(&self, id: &str) -> Result<Removed, String> {
        let c = self.component(id).ok_or_else(|| format!("unknown component `{id}`"))?;
        {
            let mut q = lock(&self.inner.q);
            if q.active.as_ref().is_some_and(|a| a.id == id) {
                return Err(format!("{} is downloading: cancel it first", c.name));
            }
            q.waiting.retain(|w| w != id);
            q.failed.retain(|(f, _)| f != id);
        }
        let f = self.folders();
        let others: Vec<&'static Component> = self.inner.catalog.iter().filter(|o| o.id != id && self.installed(o)).collect();
        let mut out = Removed::default();
        let mut dirs: Vec<(PathBuf, PathBuf)> = vec![];
        for file in c.all_files() {
            let (Some(dest), Some(base)) = (f.dest(&file), f.dir(file.base)) else { continue };
            if !dest.starts_with(&base) {
                continue;
            }
            if let Some(o) = others.iter().find(|o| o.all_files().iter().any(|x| x.base == file.base && x.path == file.path)) {
                if dest.is_file() {
                    out.kept.push(format!("{}: {}", o.id, label_of(&file)));
                }
                continue;
            }
            let _ = std::fs::remove_file(part_path(&dest));
            let Ok(meta) = std::fs::metadata(&dest) else { continue };
            if !meta.is_file() {
                continue;
            }
            match std::fs::remove_file(&dest) {
                Ok(()) => {
                    out.files += 1;
                    out.freed_bytes += meta.len();
                    if let Some(parent) = dest.parent() {
                        dirs.push((parent.to_path_buf(), base.clone()));
                    }
                }
                Err(e) => out.problems.push(format!("{} is in use or can't be deleted ({e}): close Hollistic's AI tasks and try again", label_of(&file))),
            }
        }
        // Empty folders it made go too (never the base folder itself).
        for (mut d, base) in dirs {
            while d != base && d.starts_with(&base) && std::fs::remove_dir(&d).is_ok() {
                match d.parent() {
                    Some(p) => d = p.to_path_buf(),
                    None => break,
                }
            }
        }
        let generation = {
            let mut q = lock(&self.inner.q);
            q.generation = q.generation.wrapping_add(1);
            q.generation
        };
        self.notify(&Change { id: id.to_string(), installed: false, generation });
        Ok(out)
    }

    /// Delete `.part` files a crash or a closed app left beside any component file.
    pub fn clean_parts(&self) {
        if lock(&self.inner.q).active.is_some() {
            return;
        }
        let f = self.folders();
        for c in self.inner.catalog {
            for file in c.all_files() {
                if let Some(d) = f.dest(&file) {
                    let _ = std::fs::remove_file(part_path(&d));
                }
            }
            for item in c.items.iter().chain(c.small_card_items.unwrap_or(&[])) {
                if let Item::Archive(a) = item {
                    let base = a.members.first().and_then(|m| f.dir(m.file.base));
                    if let Some(at) = f.downloads.clone().or_else(|| base.map(|b| b.join(".downloads"))) {
                        let _ = std::fs::remove_file(part_path(&at.join(a.name)));
                        let _ = std::fs::remove_file(at.join(a.name));
                    }
                }
            }
        }
    }
}

/// A cached download's file name: the start of its SHA-256 and the URL's last part (only plain
/// characters), so two files of the same name never share a cache entry.
pub fn cache_name(sha256: &str, url: &str) -> String {
    let leaf = url.split(['?', '#']).next().unwrap_or(url).rsplit('/').next().unwrap_or("");
    let leaf: String = leaf.chars().map(|ch| if ch.is_ascii_alphanumeric() || matches!(ch, '.' | '-' | '_') { ch } else { '_' }).take(120).collect();
    let leaf = leaf.trim_start_matches('.');
    let sha: String = sha256.chars().filter(char::is_ascii_hexdigit).take(16).collect::<String>().to_lowercase();
    if leaf.is_empty() { format!("{sha}.bin") } else { format!("{sha}-{leaf}") }
}

/// Where [`Manager::import`] looks for `f` in `from`.
fn import_candidates(from: &Path, f: &FileSpec) -> Vec<PathBuf> {
    let Some(rel) = crate::folders::relative(f.path) else { return vec![] };
    let under: &[&[&str]] = match f.base {
        Base::Models => &[&[], &["models"]],
        Base::FrameWeights => &[&[], &[crate::folders::FRAME_WEIGHTS], &["models", crate::folders::FRAME_WEIGHTS]],
        Base::Roto => &[&[], &[crate::folders::ROTO], &["models", crate::folders::ROTO]],
        Base::RuntimeOrt => &[&[], &["ort"], &["runtime", "ort"]],
        Base::RuntimeCuda => &[&[], &["cuda", "bin"], &["runtime", "cuda", "bin"]],
    };
    let mut out: Vec<PathBuf> = under.iter().map(|parts| parts.iter().fold(from.to_path_buf(), |p, s| p.join(s)).join(&rel)).collect();
    if let Some(name) = rel.file_name() {
        out.push(from.join(name));
    }
    out
}

/// The models folder's base for `base` (for hosts showing where things go).
pub fn base_dir(f: &Folders, base: Base) -> Option<PathBuf> {
    f.dir(base)
}
