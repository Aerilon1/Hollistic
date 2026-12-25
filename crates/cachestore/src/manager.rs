//! The background eviction thread: one thread, `cachestore-budget`, holds the stores and
//! runs [`enforce`] when woken (a cachestore write through [`crate::on_write`], the settings hook,
//! a pin change) and every 60 s, never on the render path.
//!
//! Free space (D-S5), per volume of the stores: below [`min_free`] the stores on that volume are
//! evicted down to it; if it's still below, the generic stores there stop accepting writes
//! ([`FileStore::set_accepting`]) and a share store (the render cache) is capped at its current
//! size. Both are undone once a later reading has room again.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError, Weak};
use std::thread::JoinHandle;
use std::time::{Duration, Instant, SystemTime};

use crate::budget::{Budget, Enforced, enforce};
use crate::config::CacheConfig;
use crate::file_store::FileStore;
use crate::kind::Kind;
use crate::space::{self, Space, min_free};
use crate::store::{Store, Usage};

/// One store under the manager.
#[derive(Clone)]
pub struct Managed {
    pub store: Arc<dyn Store>,
    /// Its folder (for the free-space volume).
    pub dir: PathBuf,
    /// The generic store whose writes are blocked while its volume is low on space.
    pub gate: Option<Arc<FileStore>>,
}

impl Managed {
    pub fn new(store: Arc<dyn Store>, dir: impl Into<PathBuf>) -> Managed {
        Managed { store, dir: dir.into(), gate: None }
    }

    /// A generic file store (its writes are gated on free space).
    pub fn file_store(store: Arc<FileStore>) -> Managed {
        let dir = store.dir().to_path_buf();
        Managed { store: store.clone(), dir, gate: Some(store) }
    }
}

/// What the manager budgets.
#[derive(Clone, Default)]
pub struct Setup {
    /// The total for everything (bytes).
    pub total: u64,
    pub config: CacheConfig,
    /// The adapter stores (and any others the caller owns).
    pub stores: Vec<Managed>,
    /// Also budget the registry's generic stores (those whose folder exists under
    /// [`crate::root`]) and its job scratch.
    pub registry: bool,
}

/// The time source (injected in tests).
pub trait Clock: Send + Sync {
    fn now(&self) -> Instant;
}

/// The system clock.
pub struct SystemClock;

impl Clock for SystemClock {
    fn now(&self) -> Instant {
        Instant::now()
    }
}

/// The free-space probe (injected in tests).
pub trait SpaceProbe: Send + Sync {
    fn space(&self, dir: &Path) -> Option<Space>;
    /// The volume name shown to the user (`C:`).
    fn volume(&self, dir: &Path) -> String {
        space::volume_label(dir)
    }
    /// Forget cached readings (after evicting for space).
    fn refresh(&self) {}
}

/// [`space::volume_space`] (cached 30 s per volume).
pub struct SystemProbe;

impl SpaceProbe for SystemProbe {
    fn space(&self, dir: &Path) -> Option<Space> {
        space::volume_space(dir)
    }
    fn refresh(&self) {
        space::refresh();
    }
}

/// How the thread runs.
#[derive(Clone)]
pub struct Options {
    pub clock: Arc<dyn Clock>,
    pub probe: Arc<dyn SpaceProbe>,
    /// A pass at least this often, woken or not (60 s).
    pub period: Duration,
    /// Passes from wakes are at least this far apart (writes can come by the thousand).
    pub min_gap: Duration,
    /// The longest the thread sleeps before it looks at the clock again (a fake clock in tests
    /// doesn't wake a condition variable).
    pub poll: Duration,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            clock: Arc::new(SystemClock),
            probe: Arc::new(SystemProbe),
            period: Duration::from_secs(60),
            min_gap: Duration::from_secs(1),
            poll: Duration::from_secs(60),
        }
    }
}

/// A volume whose caches stopped writing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LowSpace {
    /// `C:`
    pub volume: String,
    pub free: u64,
}

/// One store as the last pass saw it (the Storage tab and `cache.status` read these, so the
/// UI thread never scans a folder).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StoreSnapshot {
    pub kind: Kind,
    pub dir: PathBuf,
    pub usage: Usage,
    /// The last use of the oldest entry that could be evicted.
    pub oldest_use: Option<SystemTime>,
}

/// One volume the stores live on, as the last pass saw it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VolumeStatus {
    /// `C:`
    pub volume: String,
    pub dir: PathBuf,
    pub free: u64,
    pub total: u64,
    /// Bytes that stay free on it.
    pub min_free: u64,
    /// Writes of the generic stores there are blocked.
    pub blocked: bool,
}

/// What the last pass did.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Status {
    /// Volumes where writes are blocked (empty when there's room everywhere).
    pub blocked: Vec<LowSpace>,
    /// The budget pass (bytes freed per kind, the render limit, what's still over).
    pub enforced: Enforced,
    /// Bytes freed for free space, per kind.
    pub freed_for_space: Vec<(Kind, u64)>,
    /// Passes run so far.
    pub passes: u64,
    /// The total for everything (bytes), as of the last pass.
    pub total: u64,
    /// Every store the pass saw, in [`Kind`] order.
    pub stores: Vec<StoreSnapshot>,
    /// Every volume the stores live on.
    pub volumes: Vec<VolumeStatus>,
}

struct State {
    setup: Option<Setup>,
    /// Wake requests so far, and the last one a finished pass served.
    requested: u64,
    served: u64,
    stop: bool,
    status: Status,
    /// Volumes blocked by the last pass (to log changes once).
    blocked: BTreeSet<String>,
}

struct Shared {
    state: Mutex<State>,
    cv: Condvar,
    opts: Options,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// The eviction thread (see the module docs). Dropping it stops the thread.
pub struct Manager {
    shared: Arc<Shared>,
    thread: Option<JoinHandle<()>>,
}

impl Manager {
    /// Start with the system clock and free-space probe.
    pub fn start() -> Manager {
        Manager::start_with(Options::default())
    }

    pub fn start_with(opts: Options) -> Manager {
        let shared = Arc::new(Shared {
            state: Mutex::new(State { setup: None, requested: 0, served: 0, stop: false, status: Status::default(), blocked: BTreeSet::new() }),
            cv: Condvar::new(),
            opts,
        });
        let s = shared.clone();
        let thread = std::thread::Builder::new()
            .name("cachestore-budget".into())
            .spawn(move || run(&s))
            .map_err(|e| log::warn!("cache budget thread not started: {e}"))
            .ok();
        Manager { shared, thread }
    }

    /// Replace what's budgeted and wake the thread. Returns the wake ticket ([`Manager::wait`]).
    pub fn configure(&self, setup: Setup) -> u64 {
        let mut st = self.shared.lock();
        st.setup = Some(setup);
        st.requested += 1;
        let n = st.requested;
        drop(st);
        self.shared.cv.notify_all();
        n
    }

    /// Change the pins (or anything else) of the current setup in place and wake the thread.
    pub fn update(&self, f: impl FnOnce(&mut Setup)) -> u64 {
        let mut st = self.shared.lock();
        if let Some(s) = st.setup.as_mut() {
            f(s);
        }
        st.requested += 1;
        let n = st.requested;
        drop(st);
        self.shared.cv.notify_all();
        n
    }

    /// Stop budgeting (the stores are released; blocked gates reopen on the next setup).
    pub fn clear(&self) -> u64 {
        let mut st = self.shared.lock();
        st.setup = None;
        st.requested += 1;
        let n = st.requested;
        drop(st);
        self.shared.cv.notify_all();
        n
    }

    /// Ask for a pass soon. Returns the wake ticket.
    pub fn wake(&self) -> u64 {
        let mut st = self.shared.lock();
        st.requested += 1;
        let n = st.requested;
        drop(st);
        self.shared.cv.notify_all();
        n
    }

    /// Wake this manager after every cachestore write ([`crate::on_write`]; replaces an
    /// earlier hook). The hook holds the manager weakly.
    pub fn wake_on_writes(&self) {
        let weak: Weak<Shared> = Arc::downgrade(&self.shared);
        crate::on_write(Box::new(move |_| {
            if let Some(s) = weak.upgrade() {
                let mut st = s.lock();
                st.requested += 1;
                drop(st);
                s.cv.notify_all();
            }
        }));
    }

    /// Wait until a pass that started after `ticket` was issued has finished (false on timeout).
    pub fn wait(&self, ticket: u64, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        let mut st = self.shared.lock();
        while st.served < ticket {
            let now = Instant::now();
            if now >= deadline || self.thread.is_none() {
                return false;
            }
            st = self.shared.cv.wait_timeout(st, deadline - now).map(|(g, _)| g).unwrap_or_else(|e| e.into_inner().0);
        }
        true
    }

    /// Wake and wait for the pass (tests and the earlier commands).
    pub fn sync(&self, timeout: Duration) -> bool {
        let t = self.wake();
        self.wait(t, timeout)
    }

    pub fn status(&self) -> Status {
        self.shared.lock().status.clone()
    }

    /// The stores of the current setup (without the registry's).
    pub fn stores(&self) -> Vec<Managed> {
        self.shared.lock().setup.as_ref().map(|s| s.stores.clone()).unwrap_or_default()
    }

    /// The stores of the current setup plus (when it asks for them) the registry's generic stores
    /// and the job scratch: what a pass budgets. Empty without a setup.
    pub fn managed(&self) -> Vec<Managed> {
        let setup = self.shared.lock().setup.clone();
        setup.map(|s| all_stores(&s)).unwrap_or_default()
    }

    /// Whether a setup is in place (`cache.status` is `available` only then).
    pub fn configured(&self) -> bool {
        self.shared.lock().setup.is_some()
    }
}

impl Drop for Manager {
    fn drop(&mut self) {
        self.shared.lock().stop = true;
        self.shared.cv.notify_all();
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

fn run(shared: &Shared) {
    let o = &shared.opts;
    let mut next_tick = o.clock.now() + o.period;
    let mut last_pass: Option<Instant> = None;
    loop {
        let mut st = shared.lock();
        let (setup, ticket) = loop {
            if st.stop {
                return;
            }
            let now = o.clock.now();
            let woken = st.requested > st.served;
            let gap_ok = last_pass.is_none_or(|t| now.saturating_duration_since(t) >= o.min_gap);
            if (woken && gap_ok) || now >= next_tick {
                break (st.setup.clone(), st.requested);
            }
            let until_tick = next_tick.saturating_duration_since(now);
            let until_gap = last_pass.map(|t| o.min_gap.saturating_sub(now.saturating_duration_since(t))).unwrap_or_default();
            let sleep = if woken { until_gap } else { until_tick }.min(o.poll).max(Duration::from_millis(1));
            st = shared.cv.wait_timeout(st, sleep).map(|(g, _)| g).unwrap_or_else(|e| e.into_inner().0);
        };
        let previously_blocked = st.blocked.clone();
        drop(st);

        let (status, blocked) = match setup {
            Some(setup) => pass(&setup, o.probe.as_ref(), &previously_blocked),
            None => (Status::default(), BTreeSet::new()),
        };

        let now = o.clock.now();
        last_pass = Some(now);
        next_tick = now + o.period;
        let mut st = shared.lock();
        let passes = st.status.passes + 1;
        st.status = Status { passes, ..status };
        st.blocked = blocked;
        st.served = st.served.max(ticket);
        drop(st);
        shared.cv.notify_all();
    }
}

/// The stores of `setup` plus (with `registry`) the registry's generic stores and job scratch.
fn all_stores(setup: &Setup) -> Vec<Managed> {
    let mut out = setup.stores.clone();
    if setup.registry
        && let Some(root) = crate::root()
    {
        for k in Kind::ALL {
            let Some(folder) = k.folder().filter(|_| k != Kind::Jobs) else { continue };
            // Only kinds something has written: opening one creates its folder.
            if !root.join(&folder).is_dir() {
                continue;
            }
            if let Some(s) = crate::store(k) {
                out.push(Managed::file_store(s));
            }
        }
        if let Some(j) = crate::jobs_store() {
            let dir = j.dir();
            out.push(Managed::new(Arc::new(j), dir));
        }
    }
    out
}

/// One budget pass. Returns the status and the blocked volumes.
fn pass(setup: &Setup, probe: &dyn SpaceProbe, previously_blocked: &BTreeSet<String>) -> (Status, BTreeSet<String>) {
    let stores = all_stores(setup);
    let budget = Budget::new(setup.total, &setup.config);
    let refs: Vec<&dyn Store> = stores.iter().map(|m| m.store.as_ref()).collect();
    let enforced = enforce(&refs, &budget, 0);

    // The stores by volume.
    let mut volumes: BTreeMap<String, (PathBuf, Vec<usize>)> = BTreeMap::new();
    for (i, m) in stores.iter().enumerate() {
        volumes.entry(probe.volume(&m.dir)).or_insert_with(|| (m.dir.clone(), vec![])).1.push(i);
    }
    let shortfall = |s: Space| min_free(s.total).saturating_sub(s.free);

    // Below the minimum: evict down to it, on that volume only.
    let mut freed_for_space: BTreeMap<Kind, u64> = BTreeMap::new();
    let mut evicted = false;
    for (dir, idx) in volumes.values() {
        let Some(s) = probe.space(dir) else { continue };
        let need = shortfall(s);
        if need == 0 {
            continue;
        }
        let on: Vec<&dyn Store> = idx.iter().filter_map(|&i| stores.get(i)).map(|m| m.store.as_ref()).collect();
        let r = enforce(&on, &budget, need);
        for (k, n) in r.freed {
            *freed_for_space.entry(k).or_insert(0) += n;
            evicted = true;
        }
        // A share store trims itself to its new limit: read the volume again too.
        evicted |= r.render_limit.is_some();
    }
    if evicted {
        probe.refresh();
    }

    // Still below: block writes there; elsewhere (or once there's room) reopen them.
    let mut blocked = BTreeSet::new();
    let mut low = vec![];
    let mut volume_rows = vec![];
    for (volume, (dir, idx)) in &volumes {
        let s = probe.space(dir);
        let is_low = s.is_some_and(|s| shortfall(s) > 0);
        if let Some(sp) = s {
            volume_rows.push(VolumeStatus {
                volume: volume.clone(),
                dir: dir.clone(),
                free: sp.free,
                total: sp.total,
                min_free: min_free(sp.total),
                blocked: is_low,
            });
        }
        for m in idx.iter().filter_map(|&i| stores.get(i)) {
            if let Some(g) = &m.gate {
                g.set_accepting(!is_low);
            }
            if is_low && m.store.limit_share() {
                // Keep it from growing; the next pass with room sets its share again.
                let u = m.store.usage();
                m.store.set_limit(u.bytes);
            }
        }
        if let Some(s) = s.filter(|_| is_low) {
            if !previously_blocked.contains(volume) {
                log::warn!("disk space low on {volume} ({} free): caches stopped writing", space::format_gb(s.free));
            }
            blocked.insert(volume.clone());
            low.push(LowSpace { volume: volume.clone(), free: s.free });
        } else if previously_blocked.contains(volume) {
            log::info!("disk space back on {volume}: caches write again");
        }
    }
    // What the Storage tab shows, read here so the UI never scans a folder.
    let mut snapshots: Vec<StoreSnapshot> =
        stores.iter().map(|m| StoreSnapshot { kind: m.store.kind(), dir: m.dir.clone(), usage: m.store.usage(), oldest_use: m.store.oldest_use() }).collect();
    snapshots.sort_by_key(|x| x.kind);
    let status = Status {
        blocked: low,
        enforced,
        freed_for_space: freed_for_space.into_iter().collect(),
        passes: 0,
        total: setup.total,
        stores: snapshots,
        volumes: volume_rows,
    };
    (status, blocked)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
    use super::*;
    use crate::codec::Codec;
    use crate::file_store::{SkipReason, Stored};
    use crate::key::Key;
    use crate::kind::GIB;
    use crate::store::Usage;
    use crate::testutil::TempDir;
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
    use std::time::SystemTime;

    const T: Duration = Duration::from_secs(10);

    /// A clock the test moves.
    struct FakeClock {
        start: Instant,
        offset_ms: AtomicU64,
    }

    impl FakeClock {
        fn new() -> Arc<FakeClock> {
            Arc::new(FakeClock { start: Instant::now(), offset_ms: AtomicU64::new(0) })
        }
        fn advance(&self, d: Duration) {
            self.offset_ms.fetch_add(d.as_millis() as u64, Ordering::Relaxed);
        }
    }

    impl Clock for FakeClock {
        fn now(&self) -> Instant {
            self.start + Duration::from_millis(self.offset_ms.load(Ordering::Relaxed))
        }
    }

    /// Free space the test sets (one volume, `V:`).
    struct FakeProbe {
        free: AtomicU64,
        total: u64,
    }

    impl SpaceProbe for FakeProbe {
        fn space(&self, _: &Path) -> Option<Space> {
            Some(Space { free: self.free.load(Ordering::Relaxed), total: self.total })
        }
        fn volume(&self, _: &Path) -> String {
            "V:".into()
        }
    }

    fn opts(clock: Arc<FakeClock>, probe: Arc<FakeProbe>) -> Options {
        Options { clock, probe, period: Duration::from_secs(60), min_gap: Duration::ZERO, poll: Duration::from_millis(5) }
    }

    fn roomy() -> Arc<FakeProbe> {
        Arc::new(FakeProbe { free: AtomicU64::new(500 * GIB), total: 1000 * GIB })
    }

    /// Every floor 0 except the given ones (GB).
    fn floors(gb: &[(Kind, f64)]) -> CacheConfig {
        let mut c = CacheConfig::default();
        for k in Kind::ALL {
            c.set_floor(k, Some(0.0));
        }
        for &(k, v) in gb {
            c.set_floor(k, Some(v));
        }
        c
    }

    /// A store reporting fixed sizes, counting its passes and evicting from a counter.
    struct Counted {
        kind: Kind,
        bytes: AtomicU64,
        pinned: u64,
        share: bool,
        limit: AtomicU64,
        usages: AtomicUsize,
    }

    impl Counted {
        fn new(kind: Kind, bytes: u64) -> Arc<Counted> {
            Arc::new(Counted { kind, bytes: AtomicU64::new(bytes), pinned: 0, share: false, limit: AtomicU64::new(u64::MAX), usages: AtomicUsize::new(0) })
        }
    }

    impl Store for Counted {
        fn kind(&self) -> Kind {
            self.kind
        }
        fn usage(&self) -> Usage {
            self.usages.fetch_add(1, Ordering::Relaxed);
            Usage { bytes: self.bytes.load(Ordering::Relaxed), entries: 1, in_use: self.pinned, indexing: false }
        }
        fn oldest_use(&self) -> Option<SystemTime> {
            (self.bytes.load(Ordering::Relaxed) > self.pinned).then_some(SystemTime::UNIX_EPOCH)
        }
        fn evict_oldest(&self, n: u64) -> u64 {
            let b = self.bytes.load(Ordering::Relaxed);
            let got = n.min(b.saturating_sub(self.pinned));
            self.bytes.store(b - got, Ordering::Relaxed);
            got
        }
        fn purge(&self) -> u64 {
            self.evict_oldest(u64::MAX)
        }
        fn limit_share(&self) -> bool {
            self.share
        }
        fn set_limit(&self, b: u64) {
            self.limit.store(b, Ordering::Relaxed);
            // Trims itself like the render cache.
            let cur = self.bytes.load(Ordering::Relaxed);
            self.bytes.store(cur.min(b), Ordering::Relaxed);
        }
    }

    fn put(s: &FileStore, key: u128, bytes: usize) {
        // Incompressible bytes, so the file is about `bytes` long.
        let raw: Vec<u8> = (0..bytes).map(|i| ((i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 56) as u8).collect();
        assert!(matches!(s.put(Key(key), Codec::RAW, &raw), Stored::Written(_)));
    }

    #[test]
    fn over_limit_writes_converge_below_the_total_within_one_pass() {
        let t = TempDir::new("mgr-converge");
        let thumbs = Arc::new(FileStore::open(t.path(), Kind::Thumbs).unwrap());
        let depth = Arc::new(FileStore::open(t.path(), Kind::Depth).unwrap());
        thumbs.wait_indexed();
        depth.wait_indexed();
        for i in 0..20 {
            put(&thumbs, i, 64 * 1024);
            put(&depth, 100 + i, 64 * 1024);
        }
        let used = thumbs.usage().bytes + depth.usage().bytes;
        let m = Manager::start_with(opts(FakeClock::new(), roomy()));
        let total = used / 2;
        let ticket = m.configure(Setup {
            total,
            config: floors(&[]),
            stores: vec![Managed::file_store(thumbs.clone()), Managed::file_store(depth.clone())],
            registry: false,
        });
        assert!(m.wait(ticket, T));
        let after = thumbs.usage().bytes + depth.usage().bytes;
        assert!(after <= total, "{after} > {total}");
        assert!(after + 70 * 1024 > total, "stops near the total");
        let st = m.status();
        assert_eq!(st.enforced.over_after, 0);
        assert!(st.blocked.is_empty());
        assert!(st.passes >= 1);
        // The oldest go first: the first thumbs (written before the depth entries of the same
        // round) are gone.
        assert!(!thumbs.contains(Key(0)));
        assert!(depth.contains(Key(119)));
    }

    #[test]
    fn floors_and_pins_are_kept() {
        let t = TempDir::new("mgr-floors");
        let depth = Arc::new(FileStore::open(t.path(), Kind::Depth).unwrap());
        depth.wait_indexed();
        for i in 0..10 {
            put(&depth, i, 64 * 1024);
        }
        let _pin = depth.pin(Key(0));
        let flow = Counted::new(Kind::Flow, 4 * GIB);
        let m = Manager::start_with(opts(FakeClock::new(), roomy()));
        // Total 0: everything evictable goes, except flow's 1 GB floor and the pinned entry.
        let ticket = m.configure(Setup {
            total: 0,
            config: floors(&[(Kind::Flow, 1.0)]),
            stores: vec![Managed::file_store(depth.clone()), Managed::new(flow.clone(), t.path())],
            registry: false,
        });
        assert!(m.wait(ticket, T));
        assert!(depth.contains(Key(0)), "pinned");
        assert_eq!(depth.usage().entries, 1);
        // Floors scale to a total of 0, so flow's floor is 0 there; with room for it, it's kept.
        flow.bytes.store(4 * GIB, Ordering::Relaxed);
        let ticket = m.configure(Setup {
            total: 2 * GIB,
            config: floors(&[(Kind::Flow, 1.0)]),
            stores: vec![Managed::file_store(depth.clone()), Managed::new(flow.clone(), t.path())],
            registry: false,
        });
        assert!(m.wait(ticket, T));
        assert_eq!(flow.bytes.load(Ordering::Relaxed), 2 * GIB - depth.usage().bytes, "evicted to the total, not past it");
        assert!(flow.bytes.load(Ordering::Relaxed) >= GIB, "the floor stays");
    }

    #[test]
    fn low_space_blocks_writes_and_a_later_reading_unblocks_them() {
        let t = TempDir::new("mgr-space");
        let thumbs = Arc::new(FileStore::open(t.path(), Kind::Thumbs).unwrap());
        thumbs.wait_indexed();
        for i in 0..4 {
            put(&thumbs, i, 1024);
        }
        let mut render = Counted::new(Kind::Render, 3 * GIB);
        Arc::get_mut(&mut render).unwrap().share = true;
        // 1000 GB volume: 50 GB must stay free; 20 GB free and nothing big enough to evict.
        let probe = Arc::new(FakeProbe { free: AtomicU64::new(20 * GIB), total: 1000 * GIB });
        let m = Manager::start_with(opts(FakeClock::new(), probe.clone()));
        let ticket = m.configure(Setup {
            total: 100 * GIB,
            config: floors(&[(Kind::Render, 5.0)]),
            stores: vec![Managed::file_store(thumbs.clone()), Managed::new(render.clone(), t.path())],
            registry: false,
        });
        assert!(m.wait(ticket, T));
        let st = m.status();
        assert_eq!(st.blocked, vec![LowSpace { volume: "V:".into(), free: 20 * GIB }]);
        assert!(!thumbs.accepting());
        assert_eq!(thumbs.put(Key(99), Codec::RAW, b"x"), Stored::Skipped(SkipReason::LowSpace));
        // Unpinned thumbs went for space; the render share is capped at what it holds.
        assert_eq!(thumbs.usage().entries, 0);
        assert!(render.limit.load(Ordering::Relaxed) <= 3 * GIB);
        // Room again: writes reopen and the render share is the total minus the others.
        probe.free.store(400 * GIB, Ordering::Relaxed);
        assert!(m.sync(T));
        assert!(m.status().blocked.is_empty());
        assert!(thumbs.accepting());
        assert!(matches!(thumbs.put(Key(100), Codec::RAW, b"y"), Stored::Written(_)));
        assert!(render.limit.load(Ordering::Relaxed) > 90 * GIB);
    }

    #[test]
    fn the_60_s_tick_runs_with_no_writes() {
        let clock = FakeClock::new();
        let flow = Counted::new(Kind::Flow, GIB);
        let m = Manager::start_with(opts(clock.clone(), roomy()));
        let ticket =
            m.configure(Setup { total: 10 * GIB, config: floors(&[]), stores: vec![Managed::new(flow.clone(), std::env::temp_dir())], registry: false });
        assert!(m.wait(ticket, T));
        let passes = m.status().passes;
        // No wake and no time: no pass.
        std::thread::sleep(Duration::from_millis(50));
        assert_eq!(m.status().passes, passes);
        // Grow past the total without waking it; 61 s later the tick enforces it anyway.
        flow.bytes.store(12 * GIB, Ordering::Relaxed);
        clock.advance(Duration::from_secs(61));
        let deadline = Instant::now() + T;
        while m.status().passes == passes && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(m.status().passes > passes, "the tick ran");
        assert_eq!(flow.bytes.load(Ordering::Relaxed), 10 * GIB);
    }

    #[test]
    fn update_wakes_it_and_clear_releases_the_stores() {
        let flow = Counted::new(Kind::Flow, GIB);
        let m = Manager::start_with(opts(FakeClock::new(), roomy()));
        let ticket =
            m.configure(Setup { total: 10 * GIB, config: floors(&[]), stores: vec![Managed::new(flow.clone(), std::env::temp_dir())], registry: false });
        assert!(m.wait(ticket, T));
        let before = flow.usages.load(Ordering::Relaxed);
        // `update` changes the setup in place and wakes it.
        let ticket = m.update(|s| s.total = GIB / 2);
        assert!(m.wait(ticket, T));
        assert!(flow.usages.load(Ordering::Relaxed) > before);
        assert_eq!(flow.bytes.load(Ordering::Relaxed), GIB / 2);
        assert_eq!(m.stores().len(), 1);
        assert!(m.wait(m.clear(), T));
        assert!(m.stores().is_empty());
        assert_eq!(Arc::strong_count(&flow), 1, "the manager holds nothing after clear");
    }

    #[test]
    fn the_status_lists_every_store_and_volume() {
        let t = TempDir::new("mgr-snapshot");
        let thumbs = Arc::new(FileStore::open(t.path(), Kind::Thumbs).unwrap());
        thumbs.wait_indexed();
        put(&thumbs, 1, 1000);
        let flow = Counted::new(Kind::Flow, GIB);
        let m = Manager::start_with(opts(FakeClock::new(), roomy()));
        assert!(!m.configured());
        assert!(m.managed().is_empty());
        let ticket = m.configure(Setup {
            total: 10 * GIB,
            config: floors(&[]),
            stores: vec![Managed::file_store(thumbs.clone()), Managed::new(flow.clone(), t.path())],
            registry: false,
        });
        assert!(m.wait(ticket, T));
        assert!(m.configured());
        assert_eq!(m.managed().len(), 2);
        let st = m.status();
        assert_eq!(st.total, 10 * GIB);
        // In kind order, whatever order the setup listed them in.
        assert_eq!(st.stores.iter().map(|x| x.kind).collect::<Vec<_>>(), vec![Kind::Flow, Kind::Thumbs]);
        assert_eq!(st.stores[0].usage.bytes, GIB);
        assert_eq!(st.stores[1].usage.entries, 1);
        assert!(st.stores[1].oldest_use.is_some());
        assert_eq!(st.volumes.len(), 1);
        let v = &st.volumes[0];
        assert_eq!((v.volume.as_str(), v.free, v.total, v.min_free, v.blocked), ("V:", 500 * GIB, 1000 * GIB, 50 * GIB, false));
        // Without a setup there is nothing to show.
        assert!(m.wait(m.clear(), T));
        assert!(!m.configured());
        assert!(m.status().stores.is_empty());
    }
}
