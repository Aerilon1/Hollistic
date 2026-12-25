//! One disk budget for every regenerable cache.
//!
//! Settings ▸ Disk ▸ Maximum Disk Cache Size is one limit for the render disk cache (which since
//! upstream #783 also holds Roto Brush / Object Matte segmentations), the conformed audio, the
//! waveform peaks, the caption transcripts and every `cachestore` kind (`<Disk Cache>\ai\<id>\`).
//! A background thread (`effectcraft_cachestore::Manager`) enforces it by oldest use with
//! per-kind floors (`cache.json`), and stops the caches writing before the disk fills up.
//!
//! - [`on_disk_cache`] runs after every settings apply (`Session::prefs_changed`): it sets the
//!   cachestore root, hands the manager the current stores and wakes it.
//! - [`tick`] runs from `Session::memory_tick`: it refreshes the open project's audio pins after
//!   edits and toasts once when the disk is low.
//! - [`status`] (the manager's latest snapshot, no file scan) and [`purge`] serve the `cache.*`
//!   commands, Edit ▸ Purge ▸ All Disk Cache and AI Engine ▸ Storage.
//!
//! Upstream cache code isn't changed: the render cache is budgeted through `set_max_bytes`
//! (its own LRU inside the share), and the other adapters only read and delete their files.
//! Project assets (depth bakes, TTS takes, Content-Aware Fill output, project folders) never get
//! a store.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError, Weak};
use std::time::{Duration, Instant, SystemTime};

use effectcraft_cachestore::kind::GIB;
#[cfg(test)]
use effectcraft_cachestore::manager::Options;
use effectcraft_cachestore::{CONFIG_FILE, CacheConfig, FolderStore, Kind, LowSpace, Managed, Manager, Setup, Store, Usage, VolumeStatus};
use effectcraft_project::ItemKind;
use effectcraft_render::disk_cache::DiskCache;

use crate::Session;

/// Conformed audio is pinned by its file's hash, which is the same at every rate (and track).
const PIN_RATE: u32 = 48_000;
/// Pins of an unchanged footage list are read again at most this often (they stat every file).
const PIN_REFRESH: Duration = Duration::from_secs(60);

/// The render disk cache as a budgeted store: it keeps its own LRU inside the share the budget
/// gives it (`set_max_bytes`, which evicts on the manager's thread, never the UI's). Held weakly:
/// a disabled or replaced cache isn't kept alive (upstream registers it weakly as the
/// segmentation store too).
pub struct RenderStore(Weak<DiskCache>);

impl RenderStore {
    pub fn new(cache: &Arc<DiskCache>) -> RenderStore {
        RenderStore(Arc::downgrade(cache))
    }

    /// The cache, while something else keeps it open.
    pub fn cache(&self) -> Option<Arc<DiskCache>> {
        self.0.upgrade()
    }
}

impl Store for RenderStore {
    fn kind(&self) -> Kind {
        Kind::Render
    }

    fn usage(&self) -> Usage {
        let Some(c) = self.cache() else { return Usage::default() };
        let st = c.stats();
        Usage { bytes: st.bytes, entries: st.entries as u64, in_use: 0, indexing: false }
    }

    fn oldest_use(&self) -> Option<SystemTime> {
        // A share store: never evicted by age.
        None
    }

    fn evict_oldest(&self, _bytes: u64) -> u64 {
        0
    }

    /// Everything, segmentations included (`DiskCache::clear`; only its own folders).
    fn purge(&self) -> u64 {
        let Some(c) = self.cache() else { return 0 };
        let before = c.stats().bytes;
        c.clear();
        before.saturating_sub(c.stats().bytes)
    }

    fn limit_share(&self) -> bool {
        true
    }

    fn set_limit(&self, bytes: u64) {
        if let Some(c) = self.cache() {
            c.set_max_bytes(bytes);
        }
    }
}

/// The once-per-block "disk space is low" toast.
#[derive(Default)]
struct LowSpaceToast {
    shown: bool,
}

impl LowSpaceToast {
    /// The toast for this reading, if one is due: once when writes are blocked, again only after
    /// a reading with room and a new block.
    fn step(&mut self, blocked: &[LowSpace]) -> Option<String> {
        let Some(low) = blocked.first() else {
            self.shown = false;
            return None;
        };
        if self.shown {
            return None;
        }
        self.shown = true;
        Some(format!("Disk space is low: AI and audio caches stopped writing ({} {} free)", low.volume, effectcraft_cachestore::space::format_gb(low.free)))
    }
}

#[derive(Default)]
struct State {
    conformed: Option<Arc<FolderStore>>,
    peaks: Option<Arc<FolderStore>>,
    /// The project revision the pins were last checked at, the footage list they were computed
    /// for, and when.
    pin_revision: Option<u64>,
    pin_paths: u64,
    pins_at: Option<Instant>,
    /// The open project's processed-audio entries (`audio_cache::pins`).
    processed: Vec<effectcraft_cachestore::PinGuard>,
    toast: LowSpaceToast,
    /// The session that set the budget up (its config store), so another session's ticks don't
    /// move the pins.
    owner: Option<usize>,
    swept: bool,
    /// `cache.json` as the last settings apply read it, and why it was unreadable (the
    /// Storage tab shows both without reading the file again).
    config: CacheConfig,
    warning: Option<String>,
}

/// The manager and what the engine keeps next to it.
pub(crate) struct Budgeter {
    manager: Manager,
    /// Also budget the cachestore registry's generic stores (off in tests, which run in parallel
    /// in one process).
    registry: bool,
    /// Stores tests add.
    extra: Vec<Managed>,
    state: Mutex<State>,
}

#[cfg_attr(test, allow(dead_code))]
static GLOBAL: OnceLock<Budgeter> = OnceLock::new();

#[cfg(test)]
thread_local! {
    static TEST: std::cell::RefCell<Option<Arc<Budgeter>>> = const { std::cell::RefCell::new(None) };
}

impl Budgeter {
    #[cfg_attr(test, allow(dead_code))]
    fn global() -> Budgeter {
        let manager = Manager::start();
        manager.wake_on_writes();
        Budgeter { manager, registry: true, extra: vec![], state: Mutex::new(State::default()) }
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    #[cfg(test)]
    pub(crate) fn manager(&self) -> &Manager {
        &self.manager
    }

    fn apply(&self, s: &Session, root: &Path) {
        if self.registry {
            effectcraft_cachestore::set_root(Some(root));
        }
        let text = s.config.as_ref().and_then(|c| c.read(CONFIG_FILE));
        let (config, warning) = CacheConfig::parse(text.as_deref());
        if let Some(w) = &warning {
            log::warn!("{w}");
        }
        let total = u64::from(s.prefs.disk.disk_cache_max_gb.max(1)) * GIB;
        let (mut stores, conformed, peaks) = stores_for(s);
        stores.extend(self.extra.iter().cloned());

        let mut st = self.lock();
        st.conformed = conformed;
        st.peaks = peaks;
        st.config = config.clone();
        st.warning = warning;
        st.owner = owner(s);
        refresh_pins(s, &mut st, true);
        let sweep = !std::mem::replace(&mut st.swept, true);
        drop(st);
        if sweep {
            // Job scratch a crash or a kill left behind (off the UI thread: it deletes files).
            let root = root.to_path_buf();
            let _ = std::thread::Builder::new().name("cachestore-sweep".into()).spawn(move || {
                let n = effectcraft_cachestore::jobs::sweep_stale_in(&root);
                if n > 0 {
                    log::info!("removed {} of stale job scratch", effectcraft_cachestore::space::format_gb(n));
                }
            });
        }
        self.manager.configure(Setup { total, config, stores, registry: self.registry });
    }

    /// The tick's part: pins after edits, then the toast (if due).
    fn tick(&self, s: &Session) -> Option<String> {
        let mut st = self.lock();
        if st.owner != owner(s) {
            return None;
        }
        if refresh_pins(s, &mut st, false) {
            self.manager.wake();
        }
        let status = self.manager.status();
        st.toast.step(&status.blocked)
    }
}

impl Budgeter {
    /// The manager's latest snapshot as the Storage tab shows it (`None` before the first
    /// settings apply, or when no cache root is set).
    fn status(&self, s: &Session) -> Option<CacheStatus> {
        if !self.manager.configured() {
            return None;
        }
        let snap = self.manager.status();
        let (config, warning) = {
            let st = self.lock();
            (st.config.clone(), st.warning.clone())
        };
        let root = cache_root(s);
        let kinds: Vec<KindStatus> = Kind::ALL
            .into_iter()
            .map(|kind| {
                let info = kind.info();
                let mut row = KindStatus {
                    kind,
                    label: info.label,
                    folder: root.as_ref().and_then(|r| kind.folder().map(|f| r.join(f))),
                    bytes: 0,
                    entries: 0,
                    in_use: 0,
                    floor_bytes: config.floor(kind),
                    oldest_use: None,
                    indexing: false,
                    regenerable: info.regenerable,
                    // The render cache trims in the background (live, not the snapshot)
                    trimming: kind == Kind::Render && s.disk_cache.as_ref().is_some_and(|d| d.trimming()),
                };
                for st in snap.stores.iter().filter(|x| x.kind == kind) {
                    row.bytes = row.bytes.saturating_add(st.usage.bytes);
                    row.entries = row.entries.saturating_add(st.usage.entries);
                    row.in_use = row.in_use.saturating_add(st.usage.in_use);
                    row.indexing |= st.usage.indexing;
                    row.oldest_use = match (row.oldest_use, st.oldest_use) {
                        (Some(a), Some(b)) => Some(a.min(b)),
                        (a, b) => a.or(b),
                    };
                    // An adapter kind's folder is wherever its setting points.
                    if !info.generic || row.folder.is_none() {
                        row.folder = Some(st.dir.clone());
                    }
                }
                row
            })
            .collect();
        let used = kinds.iter().map(|k| k.bytes).fold(0, u64::saturating_add);
        Some(CacheStatus {
            root,
            limit: u64::from(s.prefs.disk.disk_cache_max_gb.max(1)) * GIB,
            used,
            volumes: snap.volumes,
            kinds,
            warning,
            passes: snap.passes,
        })
    }

    /// Purge `kind` (every kind but the render cache and `keep` for `None`) and wake the manager.
    fn purge(&self, kind: Option<Kind>, keep: &[Kind]) -> Purged {
        let mut freed: BTreeMap<Kind, u64> = BTreeMap::new();
        for m in self.manager.managed() {
            let k = m.store.kind();
            let hit = match kind {
                Some(want) => k == want,
                None => k != Kind::Render && !keep.contains(&k),
            };
            if hit {
                *freed.entry(k).or_insert(0) += m.store.purge();
            }
        }
        self.manager.wake();
        Purged { freed: freed.into_iter().collect() }
    }
}

/// One cache kind as `cache.status` and the Storage tab show it.
#[derive(Clone, Debug, PartialEq)]
pub struct KindStatus {
    pub kind: Kind,
    pub label: &'static str,
    /// Where its files are (none for a kind with no store and no cache root yet).
    pub folder: Option<PathBuf>,
    pub bytes: u64,
    pub entries: u64,
    /// Bytes that can't be purged right now (the open project's audio, running jobs).
    pub in_use: u64,
    pub floor_bytes: u64,
    pub oldest_use: Option<SystemTime>,
    /// The store is still reading its folder: `bytes` and `entries` are incomplete.
    pub indexing: bool,
    pub regenerable: bool,
    /// The render cache's trimmer is deleting its least recently used entries.
    pub trimming: bool,
}

/// The caches as the manager last saw them.
#[derive(Clone, Debug, PartialEq)]
pub struct CacheStatus {
    pub root: Option<PathBuf>,
    /// Settings ▸ Disk ▸ Maximum Disk Cache Size, in bytes.
    pub limit: u64,
    pub used: u64,
    pub volumes: Vec<VolumeStatus>,
    /// One row for each of the 13 kinds, in [`Kind::ALL`] order.
    pub kinds: Vec<KindStatus>,
    /// `cache.json` was unreadable or had bad floors (the defaults are in use for them).
    pub warning: Option<String>,
    /// Manager passes so far (a purge shows in the sizes after the next one).
    pub passes: u64,
}

fn unix_secs(t: SystemTime) -> u64 {
    t.duration_since(SystemTime::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

impl CacheStatus {
    /// `cache.status`'s answer (camelCase).
    pub fn to_json(&self) -> serde_json::Value {
        use serde_json::json;
        let path = |p: &Option<PathBuf>| p.as_ref().map(|p| p.to_string_lossy().into_owned());
        json!({
            "available": true,
            "root": path(&self.root),
            "limitBytes": self.limit,
            "usedBytes": self.used,
            "passes": self.passes,
            "warning": self.warning,
            "volumes": self.volumes.iter().map(|v| json!({
                "path": v.dir.to_string_lossy(),
                "volume": v.volume,
                "free": v.free,
                "total": v.total,
                "minFree": v.min_free,
                "blocked": v.blocked,
            })).collect::<Vec<_>>(),
            "kinds": self.kinds.iter().map(|k| json!({
                "id": k.kind.id(),
                "label": k.label,
                "folder": path(&k.folder),
                "bytes": k.bytes,
                "entries": k.entries,
                "inUse": k.in_use,
                "floorBytes": k.floor_bytes,
                "oldestUse": k.oldest_use.map(unix_secs),
                "indexing": k.indexing,
                "regenerable": k.regenerable,
                "trimming": k.trimming,
            })).collect::<Vec<_>>(),
        })
    }
}

/// What a purge removed, by kind (a kind with a store but nothing to delete is listed with 0).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Purged {
    pub freed: Vec<(Kind, u64)>,
}

impl Purged {
    pub fn total(&self) -> u64 {
        self.freed.iter().fold(0, |a, (_, n)| a.saturating_add(*n))
    }
}

/// The manager's latest snapshot of every cache (no file scan on this thread), or `None` when the
/// manager isn't running or hasn't been given its caches yet (headless without a settings folder).
pub fn status(s: &Session) -> Option<CacheStatus> {
    with_budgeter(false, |b| b.status(s)).flatten()
}

/// Delete one kind's files (`Some`) or those of every kind **except the render cache** (`None`:
/// Edit ▸ Purge clears that itself). Only inside each store's own folder; the open project's
/// pinned audio and peaks, running jobs' scratch and everything that is not a cache file (depth
/// bakes, Speech Studio takes, Content-Aware Fill output, the project folder) stay. Wakes the
/// manager, so the sizes in [`status`] follow with its next pass.
pub fn purge(_s: &Session, kind: Option<Kind>) -> Purged {
    purge_kinds(kind, &[])
}

/// Hollistic: [`purge`] / [`purge_keeping`] without a session, for a purge run off the UI thread
/// (`cache.purge` deleting gigabytes froze the window for a minute).
pub fn purge_kinds(kind: Option<Kind>, keep: &[Kind]) -> Purged {
    with_budgeter(false, |b| b.purge(kind, keep)).unwrap_or_default()
}

/// [`purge`] of every kind (`None`) that also keeps the kinds in `keep`
/// (`keepDepth`: a confined agent's purge leaves the depth maps).
pub fn purge_keeping(_s: &Session, keep: &[Kind]) -> Purged {
    with_budgeter(false, |b| b.purge(None, keep)).unwrap_or_default()
}

/// Whether the budget manager has been given its caches (what `cache.purge` and the Storage tab
/// need; cheap enough for a menu's enablement).
pub fn running() -> bool {
    with_budgeter(false, |b| b.manager.configured()).unwrap_or(false)
}

/// The process-wide budgeter (started on first use when `start`). The engine's own tests never
/// start it (it would budget the real default cache folders): only a test's [`test_budgeter`].
fn with_budgeter<R>(start: bool, f: impl FnOnce(&Budgeter) -> R) -> Option<R> {
    #[cfg(test)]
    {
        let _ = start;
        TEST.with(|t| t.borrow().clone()).map(|b| f(&b))
    }
    #[cfg(not(test))]
    {
        if start { Some(f(GLOBAL.get_or_init(Budgeter::global))) } else { GLOBAL.get().map(f) }
    }
}

/// Which session set the budget up: its config store, by address.
fn owner(s: &Session) -> Option<usize> {
    s.config.as_ref().map(|c| Arc::as_ptr(c).cast::<()>().addr())
}

/// The cachestore root: Settings ▸ Disk ▸ Disk Cache folder, else (frontends whose settings
/// store is a folder: the desktop app, the CLI) the platform disk cache folder; none for
/// headless sessions, which stay off disk. (An in-memory settings store, as tests use, doesn't
/// take the real default folder.)
pub fn cache_root(s: &Session) -> Option<PathBuf> {
    let f = s.prefs.disk.disk_cache_folder.trim();
    if !f.is_empty() {
        return Some(PathBuf::from(f));
    }
    s.config.as_ref().and_then(|c| c.dir()).map(|_| effectcraft_render::disk_cache::default_folder())
}

/// Settings were applied (one line after `configure_disk_cache`, in `prefs_changed`): set the
/// cachestore root, hand the manager the current caches and wake it. A session without a cache
/// root (headless, or an in-memory settings store) changes nothing: it stays off disk and never
/// detaches a frontend's budget (the cachestore registry starts with no root).
pub fn on_disk_cache(s: &Session) {
    let Some(root) = cache_root(s) else { return };
    with_budgeter(true, |b| b.apply(s, &root));
}

/// From `memory_tick` (every few seconds on desktop): refresh the audio pins when the project
/// changed, and toast once when the caches stopped writing for lack of disk space.
pub fn tick(s: &mut Session) {
    // The disk cache's frame write queue scales with RAM.
    effectcraft_render::disk_cache::set_system_ram(s.sys_memory.map(|m| m.total));
    if let Some(msg) = with_budgeter(false, |b| b.tick(s)).flatten() {
        s.toast(msg);
    }
}

/// Folders that hold project assets, not caches: no store is ever registered there.
fn asset_folder(s: &Session, dir: &Path) -> bool {
    let tmp = std::env::temp_dir();
    let temp_assets = ["effectcraft-depth", "effectcraft-tts", "effectcraft-fill"].iter().any(|n| dir.starts_with(tmp.join(n)));
    let project_dir = s.path.as_deref().and_then(|p| Path::new(p).parent()).is_some_and(|p| !p.as_os_str().is_empty() && p == dir);
    temp_assets || project_dir
}

/// A Disk folder `setting`'s folder (`resolved`) as the budget may manage it: the platform default
/// folder only for a settings store that is a folder, as in [`cache_root`]. (The session's own
/// fallback takes it for any settings store, so an in-memory store with only a Disk Cache folder
/// set, as tests use, would otherwise budget the user's real conformed audio and peaks.)
fn budget_folder(s: &Session, setting: &str, resolved: Option<PathBuf>) -> Option<PathBuf> {
    if setting.trim().is_empty() && s.config.as_ref().and_then(|c| c.dir()).is_none() {
        return None;
    }
    resolved
}

/// The adapter stores of `s`: the render disk cache, conformed audio, peaks and transcripts
/// (and the conformed and peaks stores, which carry the pins).
pub(crate) fn stores_for(s: &Session) -> (Vec<Managed>, Option<Arc<FolderStore>>, Option<Arc<FolderStore>>) {
    let mut out = vec![];
    if let Some(dc) = &s.disk_cache {
        out.push(Managed::new(Arc::new(RenderStore::new(dc)), dc.folder()));
    }
    let folder = |kind: Kind, dir: Option<PathBuf>, ext: &str| {
        let dir = dir?;
        if asset_folder(s, &dir) {
            log::warn!("{} cache folder {} holds project assets: not budgeted", kind.id(), dir.display());
            return None;
        }
        Some(Arc::new(FolderStore::new(kind, dir, ext)))
    };
    let disk = &s.prefs.disk;
    let conformed = folder(Kind::ConformedAudio, budget_folder(s, &disk.conformed_media_folder, s.conformed_audio_folder()), "ecaf");
    let peaks = folder(Kind::Peaks, budget_folder(s, &disk.media_cache_folder, s.media_cache_folder()).map(|d| d.join("Peaks")), "ecpk");
    let transcripts = folder(Kind::Transcripts, crate::commands::captions::cache_dir(s), "json");
    for f in [&conformed, &peaks, &transcripts].into_iter().flatten() {
        out.push(Managed::new(f.clone(), f.dir()));
    }
    (out, conformed, peaks)
}

/// The footage of the open project whose audio is in use (has audio, not missing).
fn audio_footage(s: &Session) -> Vec<&str> {
    s.project
        .items
        .values()
        .filter_map(|i| match &i.kind {
            ItemKind::Footage(f) if f.has_audio && !f.missing => Some(f.path.as_str()),
            _ => None,
        })
        .collect()
}

/// The 16-hex hash a conformed-audio or peaks file name starts with (`<hash>_<rate>.ecaf`,
/// `<hash>_<rate>.t<n>.ecaf`, `<hash>_<bins>.ecpk`).
fn hash_prefix(file: &Path) -> Option<String> {
    let name = file.file_name()?.to_str()?;
    let (hex, _) = name.split_once('_')?;
    (hex.len() == 16 && hex.bytes().all(|b| b.is_ascii_hexdigit())).then(|| hex.to_string())
}

/// The pins of the open project: (conformed-audio prefixes, peaks prefixes).
pub(crate) fn pins(s: &Session) -> (Vec<String>, Vec<String>) {
    let media = s.media_cache_folder();
    let (mut conformed, mut peaks) = (vec![], vec![]);
    for path in audio_footage(s) {
        if let Some(h) = s.footage.conformed_path(path, PIN_RATE).as_deref().and_then(hash_prefix) {
            conformed.push(h);
        }
        if let Some(h) = media.as_deref().and_then(|m| crate::media_cache::peaks_path(m, path, 1)).as_deref().and_then(hash_prefix) {
            peaks.push(h);
        }
    }
    conformed.sort();
    conformed.dedup();
    peaks.sort();
    peaks.dedup();
    (conformed, peaks)
}

/// Recompute the pins (always with `force`; otherwise when the project changed: right away when
/// its footage list did, else at most every [`PIN_REFRESH`]). Returns whether they were set.
fn refresh_pins(s: &Session, st: &mut State, force: bool) -> bool {
    if !force && st.pin_revision == Some(s.revision) {
        return false;
    }
    st.pin_revision = Some(s.revision);
    st.processed = crate::audio_cache::pins(s); // "1390 adds the processed-audio pins"
    let paths = {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        audio_footage(s).hash(&mut h);
        h.finish()
    };
    let recent = st.pins_at.is_some_and(|t| t.elapsed() < PIN_REFRESH);
    if !force && paths == st.pin_paths && recent {
        return false;
    }
    let (conformed, peaks) = pins(s);
    if let Some(c) = &st.conformed {
        c.set_pinned_prefixes(conformed);
    }
    if let Some(p) = &st.peaks {
        p.set_pinned_prefixes(peaks);
    }
    st.pin_paths = paths;
    st.pins_at = Some(Instant::now());
    true
}

/// Tests: this thread's sessions use their own budgeter (no registry, `extra` stores added, the
/// given clock and free-space probe) until the returned value is dropped.
#[cfg(test)]
pub(crate) fn test_budgeter(extra: Vec<Managed>, opts: Options) -> TestBudgeter {
    let b = Arc::new(Budgeter { manager: Manager::start_with(opts), registry: false, extra, state: Mutex::new(State::default()) });
    TEST.with(|t| *t.borrow_mut() = Some(b.clone()));
    TestBudgeter(b)
}

#[cfg(test)]
pub(crate) struct TestBudgeter(pub(crate) Arc<Budgeter>);

#[cfg(test)]
impl Drop for TestBudgeter {
    fn drop(&mut self) {
        TEST.with(|t| *t.borrow_mut() = None);
    }
}

#[cfg(test)]
#[path = "tests_cache_budget.rs"]
pub(crate) mod tests;
