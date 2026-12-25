//! The disk budget through the session (`cache_budget`).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime};

use effectcraft_cachestore::kind::GIB;
use effectcraft_cachestore::manager::{Managed, Options, SpaceProbe, SystemClock};
use effectcraft_cachestore::space::Space;
use effectcraft_cachestore::{Codec, FileStore, JobsStore, Key, Kind, LowSpace, Store, Stored, Usage};
use effectcraft_project::{Footage, FootageKind, ItemKind};

use super::*;
use crate::Session;
use crate::config::DirConfig;

pub(crate) const T: Duration = Duration::from_secs(20);

/// A fresh folder under the temp dir, removed on drop.
pub(crate) struct TempDir(PathBuf);

impl TempDir {
    pub(crate) fn new(name: &str) -> TempDir {
        let p = std::env::temp_dir().join(format!("ec-cache-budget-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        TempDir(p)
    }
    pub(crate) fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// One volume, `V:`, with the free space the test sets.
pub(crate) struct FakeProbe {
    free: AtomicU64,
}

impl SpaceProbe for FakeProbe {
    fn space(&self, _: &Path) -> Option<Space> {
        Some(Space { free: self.free.load(Ordering::Relaxed), total: 1000 * GIB })
    }
    fn volume(&self, _: &Path) -> String {
        "V:".into()
    }
}

pub(crate) fn opts(probe: Arc<FakeProbe>) -> Options {
    Options { clock: Arc::new(SystemClock), probe, period: Duration::from_secs(60), min_gap: Duration::ZERO, poll: Duration::from_millis(5) }
}

pub(crate) fn roomy() -> Arc<FakeProbe> {
    Arc::new(FakeProbe { free: AtomicU64::new(500 * GIB) })
}

/// A depth store holding `bytes`, all in use (so the budget can't evict it).
struct FakeDepth(u64);

impl Store for FakeDepth {
    fn kind(&self) -> Kind {
        Kind::Depth
    }
    fn usage(&self) -> Usage {
        Usage { bytes: self.0, entries: 1, in_use: self.0, indexing: false }
    }
    fn oldest_use(&self) -> Option<SystemTime> {
        None
    }
    fn evict_oldest(&self, _: u64) -> u64 {
        0
    }
    fn purge(&self) -> u64 {
        0
    }
}

/// A session with a settings folder and every cache folder under `root`.
pub(crate) fn session(root: &Path) -> Session {
    let mut s = Session { config: Some(Arc::new(DirConfig::new(root.join("config")))), ..Default::default() };
    let d = &mut s.prefs.disk;
    d.disk_cache_folder = root.join("Disk Cache").to_string_lossy().into_owned();
    d.conformed_media_folder = root.join("Conformed Audio").to_string_lossy().into_owned();
    d.media_cache_folder = root.join("Media Cache").to_string_lossy().into_owned();
    s
}

#[test]
fn disk_cache_share_survives_prefs_apply() {
    // The disk cache is the process-wide segmentation store while it's open.
    crate::tests::roto::hold_roto_cache_test_lock();
    let t = TempDir::new("share");
    let b = test_budgeter(vec![Managed::new(Arc::new(FakeDepth(3 * GIB)), t.path())], opts(roomy()));
    let m = b.0.manager();
    let mut s = session(t.path());
    s.prefs.disk.disk_cache_enabled = true;
    s.prefs.disk.disk_cache_max_gb = 10;
    s.prefs_changed();
    assert!(m.sync(T));
    let first = s.disk_cache.clone().unwrap();
    // 10 GB in all, 3 GB of it depth: the render cache gets 7 GB, not the pref's 10.
    assert_eq!(first.max_bytes(), 7 * GIB);
    assert_eq!(m.status().enforced.render_limit, Some(7 * GIB));
    // Every settings apply resets the pref limit upstream; the next pass sets the share again.
    s.prefs_changed();
    assert!(m.sync(T));
    assert_eq!(first.max_bytes(), 7 * GIB);
    // A new folder opens a new cache: the manager holds that one.
    s.prefs.disk.disk_cache_folder = t.path().join("Disk Cache 2").to_string_lossy().into_owned();
    s.prefs_changed();
    assert!(m.sync(T));
    let second = s.disk_cache.clone().unwrap();
    assert!(!Arc::ptr_eq(&first, &second));
    assert_eq!(second.max_bytes(), 7 * GIB);
    // Disk Cache off: no render share, and the manager keeps neither cache alive.
    s.prefs.disk.disk_cache_enabled = false;
    s.prefs_changed();
    assert!(m.sync(T));
    assert!(s.disk_cache.is_none());
    assert!(m.stores().iter().all(|x| x.store.kind() != Kind::Render));
    assert_eq!(m.status().enforced.render_limit, None);
    // upstream's disk-space reader holds a cache until its reading ends.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while (Arc::strong_count(&first) > 1 || Arc::strong_count(&second) > 1) && std::time::Instant::now() < deadline {
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert_eq!(Arc::strong_count(&first), 1);
    assert_eq!(Arc::strong_count(&second), 1);
    // The other kinds keep the same total.
    assert!(m.stores().iter().any(|x| x.store.kind() == Kind::Depth));
}

/// Conformed audio named like the media pool names it (a hash of the path, then the rate).
#[derive(Default)]
struct Conforming {
    folder: Mutex<Option<PathBuf>>,
}

impl crate::render::FootageSource for Conforming {
    fn frame(&self, _: effectcraft_project::ItemId, _: &Footage, _: effectcraft_time::Tick) -> Option<Arc<crate::render::Image>> {
        None
    }
    fn set_conform_folder(&self, folder: Option<PathBuf>) {
        *self.folder.lock().unwrap() = folder;
    }
    fn conformed_path(&self, path: &str, rate: u32) -> Option<PathBuf> {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for b in path.bytes() {
            h = (h ^ b as u64).wrapping_mul(0x100_0000_01b3);
        }
        Some(self.folder.lock().unwrap().as_ref()?.join(format!("{h:016x}_{rate}.ecaf")))
    }
}

fn add_footage(s: &mut Session, path: &Path, has_audio: bool, missing: bool) {
    std::fs::write(path, b"RIFF").unwrap();
    let f = Footage { path: path.to_string_lossy().into_owned(), kind: FootageKind::Video, has_audio, missing, loop_count: 1, ..Default::default() };
    Arc::make_mut(&mut s.project).add_item("clip", Default::default(), None, ItemKind::Footage(f));
}

pub(crate) fn touch(path: &Path) -> PathBuf {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, b"cache").unwrap();
    path.to_path_buf()
}

#[test]
fn open_project_audio_is_pinned() {
    let t = TempDir::new("pins");
    let mut s = session(t.path());
    // Headless with no Disk Cache folder: the session leaves the process-wide budget alone.
    s.config = None;
    s.prefs.disk.disk_cache_folder.clear();
    s.footage = Arc::new(Conforming::default());
    s.prefs_changed();
    let (a, b) = (t.path().join("a.mov"), t.path().join("b.mov"));
    add_footage(&mut s, &a, true, false);
    add_footage(&mut s, &b, true, false);
    // Neither silent nor missing footage pins anything.
    add_footage(&mut s, &t.path().join("silent.mov"), false, false);
    add_footage(&mut s, &t.path().join("gone.mov"), true, true);
    let conformed_name = |p: &Path, rate: u32| s.footage.conformed_path(&p.to_string_lossy(), rate).unwrap();
    let pinned = [
        touch(&conformed_name(&a, 48_000)),
        touch(&conformed_name(&a, 44_100)),
        touch(&conformed_name(&b, 48_000)),
        // A second track's file of b at the other rate: the same hash.
        touch(&conformed_name(&b, 44_100).with_file_name(format!("{}.t1.ecaf", conformed_name(&b, 44_100).file_stem().unwrap().to_string_lossy()))),
    ];
    let unrelated = touch(&t.path().join("Conformed Audio").join("0123456789abcdef_48000.ecaf"));
    let silent = touch(&conformed_name(&t.path().join("silent.mov"), 48_000));
    // Peaks of a and of something else.
    let media = s.media_cache_folder().unwrap();
    let peaks_a = touch(&crate::media_cache::peaks_path(&media, &a.to_string_lossy(), 200).unwrap());
    let peaks_other = touch(&media.join("Peaks").join("0123456789abcdef_200.ecpk"));

    let (conformed_pins, peaks_pins) = pins(&s);
    assert_eq!(conformed_pins.len(), 2, "{conformed_pins:?}");
    assert_eq!(peaks_pins.len(), 2, "{peaks_pins:?}");
    let (_, conformed, peaks) = stores_for(&s);
    let (conformed, peaks) = (conformed.unwrap(), peaks.unwrap());
    conformed.set_pinned_prefixes(conformed_pins);
    peaks.set_pinned_prefixes(peaks_pins);
    // Eviction to zero keeps the four pinned files and removes the other two.
    assert_eq!(conformed.evict_oldest(u64::MAX), 2 * 5);
    for p in &pinned {
        assert!(p.exists(), "{}", p.display());
    }
    assert!(!unrelated.exists() && !silent.exists());
    assert_eq!(peaks.purge(), 5);
    assert!(peaks_a.exists() && !peaks_other.exists());
}

fn toasts(s: &mut Session) -> Vec<String> {
    s.drain_events()
        .into_iter()
        .filter_map(|e| match e {
            crate::Event::Toast { message, .. } if message.starts_with("Disk space is low") => Some(message),
            _ => None,
        })
        .collect()
}

#[test]
fn low_disk_toasts_once_per_block() {
    let t = TempDir::new("toast");
    let probe = Arc::new(FakeProbe { free: AtomicU64::new(20 * GIB) });
    let b = test_budgeter(vec![], opts(probe.clone()));
    let m = b.0.manager();
    let mut s = session(t.path());
    s.prefs.disk.disk_cache_enabled = false;
    s.prefs_changed();
    assert!(m.sync(T));
    s.drain_events();
    // 20 GB free on a 1000 GB volume (50 GB stay free): blocked, one toast for two ticks.
    tick(&mut s);
    assert_eq!(toasts(&mut s), vec!["Disk space is low: AI and audio caches stopped writing (V: 20 GB free)".to_string()]);
    tick(&mut s);
    assert!(toasts(&mut s).is_empty());
    // Room again: no toast; then a new block toasts again.
    probe.free.store(400 * GIB, Ordering::Relaxed);
    assert!(m.sync(T));
    tick(&mut s);
    assert!(toasts(&mut s).is_empty());
    probe.free.store(8 * GIB, Ordering::Relaxed);
    assert!(m.sync(T));
    tick(&mut s);
    assert_eq!(toasts(&mut s).len(), 1);
    // Another session's ticks don't toast (or move the pins).
    let mut other = session(t.path());
    tick(&mut other);
    assert!(toasts(&mut other).is_empty());
}

#[test]
fn the_toast_rule() {
    let low = |free| vec![LowSpace { volume: "C:".into(), free }];
    let mut t = LowSpaceToast::default();
    assert_eq!(t.step(&[]), None);
    assert_eq!(t.step(&low(GIB * 81 / 10)).as_deref(), Some("Disk space is low: AI and audio caches stopped writing (C: 8.1 GB free)"));
    assert_eq!(t.step(&low(GIB)), None);
    assert_eq!(t.step(&[]), None);
    assert!(t.step(&low(GIB)).is_some());
}

#[test]
fn budget_never_touches_project_assets() {
    crate::tests::roto::hold_roto_cache_test_lock();
    let t = TempDir::new("assets");
    let _b = test_budgeter(vec![], opts(roomy()));
    let root = t.path();
    // Project assets next to the cache folders (and decoys with cache extensions among them).
    let assets = [
        touch(&root.join("Depth").join("shot_Depth_1").join("0001.png")),
        touch(&root.join("Depth").join("shot_Depth_1").join("0123456789abcdef_48000.ecaf")),
        touch(&root.join("effectcraft-depth").join("x_Depth_1").join("0001.png")),
        touch(&root.join("effectcraft-tts").join("take.wav")),
        touch(&root.join("effectcraft-tts").join("take.json")),
        touch(&root.join("effectcraft-fill").join("layer_Fill_1").join("0001.png")),
        touch(&root.join("project.ecproj")),
        touch(&root.join("notes.json")),
        touch(&root.join("0123456789abcdef_48000.ecaf")),
        // Inside a cache folder but one level down, or another extension.
        touch(&root.join("Conformed Audio").join("keep").join("0123456789abcdef_48000.ecaf")),
        touch(&root.join("Conformed Audio").join("readme.txt")),
        touch(&root.join("Media Cache").join("other.ecpk")),
        touch(&root.join("config").join("prefs.json")),
    ];
    let mut s = session(root);
    s.path = Some(root.join("project.ecproj").to_string_lossy().into_owned());
    s.prefs.disk.disk_cache_enabled = true;
    s.prefs_changed();
    let dc = s.disk_cache.clone().unwrap();
    dc.put_frame_now(1, 1, 1, &[1, 2, 3, 4], &effectcraft_render::reads::ReadFiles::default());
    let caches = [
        touch(&root.join("Conformed Audio").join("fedcba9876543210_48000.ecaf")),
        touch(&root.join("Media Cache").join("Peaks").join("fedcba9876543210_200.ecpk")),
        touch(&root.join("config").join("transcripts").join("clip.json")),
    ];
    let (mut stores, _, _) = stores_for(&s);
    let depth = Arc::new(FileStore::open(Path::new(&s.prefs.disk.disk_cache_folder), Kind::Depth).unwrap());
    depth.wait_indexed();
    assert!(matches!(depth.put(Key(7), Codec::RAW, b"depth"), Stored::Written(_)));
    stores.push(Managed::file_store(depth.clone()));
    let jobs = JobsStore::open(Path::new(&s.prefs.disk.disk_cache_folder));
    stores.push(Managed::new(Arc::new(jobs), root));
    assert_eq!(stores.len(), 6, "render, conformed, peaks, transcripts, depth, jobs");
    for m in &stores {
        m.store.evict_oldest(u64::MAX);
        m.store.purge();
    }
    for a in &assets {
        assert!(a.exists(), "{} was deleted", a.display());
    }
    for c in &caches {
        assert!(!c.exists(), "{} was kept", c.display());
    }
    assert!(!depth.contains(Key(7)));
    assert_eq!(dc.stats().entries, 0);
    // A cache folder setting that points at the project folder or a temp asset folder gets no
    // store.
    s.prefs.disk.conformed_media_folder = root.to_string_lossy().into_owned();
    s.prefs.disk.media_cache_folder = std::env::temp_dir().join("effectcraft-tts").to_string_lossy().into_owned();
    let (stores, conformed, peaks) = stores_for(&s);
    assert!(conformed.is_none() && peaks.is_none());
    assert!(stores.iter().all(|m| !matches!(m.store.kind(), Kind::ConformedAudio | Kind::Peaks)));
}

/// An in-memory settings store (as UI tests use) with only a Disk Cache folder set never
/// budgets the platform's default Conformed Audio and Media Cache folders (the user's real ones).
#[test]
fn an_in_memory_settings_store_never_budgets_the_default_folders() {
    let t = TempDir::new("memory-config");
    let mut s = Session { config: Some(Arc::new(crate::config::MemoryConfig::default())), ..Default::default() };
    s.prefs.disk.disk_cache_enabled = false;
    s.prefs.disk.disk_cache_folder = t.path().join("Disk Cache").to_string_lossy().into_owned();
    // (The session itself still falls back to the default folders for any settings store.)
    assert!(s.conformed_audio_folder().is_some() && s.media_cache_folder().is_some());
    let (stores, conformed, peaks) = stores_for(&s);
    assert!(conformed.is_none() && peaks.is_none());
    assert!(stores.is_empty(), "{:?}", stores.iter().map(|m| m.store.kind()).collect::<Vec<_>>());
    // Set explicitly, they are budgeted.
    s.prefs.disk.conformed_media_folder = t.path().join("Conformed Audio").to_string_lossy().into_owned();
    s.prefs.disk.media_cache_folder = t.path().join("Media Cache").to_string_lossy().into_owned();
    let (_, conformed, peaks) = stores_for(&s);
    assert!(conformed.is_some_and(|c| c.dir().starts_with(t.path())) && peaks.is_some_and(|p| p.dir().starts_with(t.path())));
}

// ---------------------------------------------------------------- status and purge

/// A session with a Disk Cache folder whose depth and thumbs stores hold two entries each,
/// under a test budgeter that has had a pass.
pub(crate) struct Rig {
    pub(crate) s: Session,
    pub(crate) depth: Arc<FileStore>,
    pub(crate) thumbs: Arc<FileStore>,
    pub(crate) b: TestBudgeter,
    pub(crate) t: TempDir,
}

fn put_bytes(store: &FileStore, key: u128, n: usize) {
    assert!(matches!(store.put(Key(key), Codec::RAW, &vec![7u8; n]), Stored::Written(_)));
}

pub(crate) fn rig(name: &str) -> Rig {
    crate::tests::roto::hold_roto_cache_test_lock();
    let t = TempDir::new(name);
    let cache = t.path().join("Disk Cache");
    let depth = Arc::new(FileStore::open(&cache, Kind::Depth).unwrap());
    let thumbs = Arc::new(FileStore::open(&cache, Kind::Thumbs).unwrap());
    depth.wait_indexed();
    thumbs.wait_indexed();
    for i in 0..2 {
        put_bytes(&depth, 10 + i, 4096);
        put_bytes(&thumbs, 20 + i, 2048);
    }
    let b = test_budgeter(vec![Managed::file_store(depth.clone()), Managed::file_store(thumbs.clone())], opts(roomy()));
    let mut s = session(t.path());
    s.prefs_changed();
    assert!(b.0.manager().sync(T));
    Rig { s, depth, thumbs, b, t }
}

impl Rig {
    /// Wait for the manager's next pass (the snapshot `status` reads).
    pub(crate) fn sync(&self) {
        assert!(self.b.0.manager().sync(T));
    }

    pub(crate) fn cache_folder(&self) -> PathBuf {
        self.t.path().join("Disk Cache")
    }
}

#[test]
fn status_lists_every_kind() {
    // This test's session sets the process-wide segmentation store
    crate::tests::roto::hold_roto_cache_test_lock();
    let r = rig("status-kinds");
    let st = status(&r.s).unwrap();
    assert_eq!(st.kinds.len(), 13);
    assert_eq!(st.kinds.iter().map(|k| k.kind).collect::<Vec<_>>(), Kind::ALL.to_vec());
    let row = |k: Kind| st.kinds.iter().find(|x| x.kind == k).unwrap();
    assert_eq!(row(Kind::Depth).entries, 2);
    assert!(row(Kind::Depth).bytes >= 2 * 4096);
    assert_eq!(row(Kind::Thumbs).entries, 2);
    assert_eq!((row(Kind::Flow).bytes, row(Kind::Flow).entries), (0, 0));
    assert_eq!(row(Kind::Depth).floor_bytes, Kind::Depth.info().default_floor);
    assert_eq!(row(Kind::Depth).folder.as_deref(), Some(r.cache_folder().join("ai").join("depth").as_path()));
    assert_eq!(row(Kind::Flow).folder.as_deref(), Some(r.cache_folder().join("ai").join("flow").as_path()));
    assert!(row(Kind::Depth).oldest_use.is_some() && row(Kind::Flow).oldest_use.is_none());
    assert!(!row(Kind::Jobs).regenerable && row(Kind::Depth).regenerable);
    assert_eq!(st.limit, 30 * GIB);
    assert_eq!(st.used, st.kinds.iter().map(|k| k.bytes).sum::<u64>());
    assert_eq!(st.root.as_deref(), Some(r.cache_folder().as_path()));
    assert_eq!(st.warning, None);
    assert_eq!(st.volumes.len(), 1);
    assert_eq!((st.volumes[0].volume.as_str(), st.volumes[0].blocked), ("V:", false));
    // The JSON answer carries the same rows, camelCase.
    let j = st.to_json();
    assert_eq!(j["available"], true);
    let ids: Vec<&str> = j["kinds"].as_array().unwrap().iter().map(|k| k["id"].as_str().unwrap()).collect();
    assert_eq!(ids, Kind::ALL.iter().map(|k| k.id()).collect::<Vec<_>>());
    assert_eq!(j["kinds"][4]["id"], "depth");
    assert_eq!(j["kinds"][4]["entries"], 2);
    assert_eq!(j["limitBytes"], 30u64 * GIB);
    assert!(j["kinds"][0]["inUse"].is_u64() && j["volumes"][0]["minFree"].is_u64());
}

#[test]
fn without_a_manager_there_is_no_status() {
    // No budgeter on this thread (and a session without caches).
    let s = Session::default();
    assert!(status(&s).is_none());
    assert!(!running());
    assert_eq!(purge(&s, None), Purged::default());
}

#[test]
fn purging_one_kind_leaves_the_others() {
    // This test's session sets the process-wide segmentation store
    crate::tests::roto::hold_roto_cache_test_lock();
    let r = rig("purge-one");
    let p = purge(&r.s, Some(Kind::Depth));
    assert_eq!(p.freed.len(), 1);
    assert_eq!(p.freed[0].0, Kind::Depth);
    assert!(p.total() >= 2 * 4096, "{p:?}");
    assert!(!r.depth.contains(Key(10)) && !r.depth.contains(Key(11)));
    assert!(r.thumbs.contains(Key(20)) && r.thumbs.contains(Key(21)));
    // The snapshot follows with the manager's next pass.
    r.sync();
    let st = status(&r.s).unwrap();
    let entries = |k: Kind| st.kinds.iter().find(|x| x.kind == k).unwrap().entries;
    assert_eq!((entries(Kind::Depth), entries(Kind::Thumbs)), (0, 2));
}

#[test]
fn pinned_entries_survive_a_purge() {
    crate::tests::roto::hold_roto_cache_test_lock();
    let t = TempDir::new("pinned-purge");
    let b = test_budgeter(vec![], opts(roomy()));
    let mut s = session(t.path());
    s.footage = Arc::new(Conforming::default());
    // The first apply tells the pool its conform folder; the second pins the footage added since.
    s.prefs_changed();
    let a = t.path().join("a.mov");
    add_footage(&mut s, &a, true, false);
    s.prefs_changed();
    assert!(b.0.manager().sync(T));
    let pinned = touch(&s.footage.conformed_path(&a.to_string_lossy(), 48_000).unwrap());
    let other = touch(&t.path().join("Conformed Audio").join("0123456789abcdef_48000.ecaf"));
    let p = purge(&s, Some(Kind::ConformedAudio));
    assert_eq!(p.total(), 5, "{p:?}");
    assert!(pinned.exists() && !other.exists());
    // The same for a purge of everything.
    purge(&s, None);
    assert!(pinned.exists());
    assert!(b.0.manager().sync(T));
    let st = status(&s).unwrap();
    let row = st.kinds.iter().find(|k| k.kind == Kind::ConformedAudio).unwrap();
    assert_eq!((row.bytes, row.in_use, row.entries), (5, 5, 1));
}

#[test]
fn purge_all_keeps_the_render_cache() {
    // This test's session sets the process-wide segmentation store
    crate::tests::roto::hold_roto_cache_test_lock();
    let r = rig("purge-all");
    let dc = r.s.disk_cache.clone().unwrap();
    dc.put_frame_now(1, 1, 1, &[1, 2, 3, 4], &effectcraft_render::reads::ReadFiles::default());
    assert_eq!(dc.stats().entries, 1);
    let p = purge(&r.s, None);
    let kinds: Vec<Kind> = p.freed.iter().map(|x| x.0).collect();
    assert!(kinds.contains(&Kind::Depth) && kinds.contains(&Kind::Thumbs), "{kinds:?}");
    assert!(!kinds.contains(&Kind::Render));
    assert_eq!(r.depth.usage().entries + r.thumbs.usage().entries, 0);
    assert_eq!(dc.stats().entries, 1, "the render cache is the caller's");
    // Asked for by name, it goes (segmentations included).
    let p = purge(&r.s, Some(Kind::Render));
    assert_eq!(p.freed.iter().map(|x| x.0).collect::<Vec<_>>(), vec![Kind::Render]);
    assert_eq!(dc.stats().entries, 0);
}
