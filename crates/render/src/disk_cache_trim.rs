//! The disk cache's free-space reserve (capped at 50 GiB) and its background
//! trimmer: water marks, a paced batch per tick off the write path, and the protected entries
//! (the frames playback and the idle pre-render need) that eviction takes last.
//!
//! * Trimming starts once the cache holds more than [`high_mark`] (95 %) of its limit and goes
//!   down to [`low_mark`] (90 %). Upstream evicted from 100 % to 90 % in one burst on whichever
//!   thread crossed the limit: the writer before a write (queued frame writes waited behind
//!   thousands of deletes, and a full queue drops writes), the free-space poll, the budget
//!   manager, the carry of kept frames.
//! * The writer thread trims between its jobs, one batch at a time ([`BATCH_FILES`] files or
//!   [`BATCH_BYTES`], whichever comes first), taken under the index lock and deleted outside it,
//!   then waits [`PAUSE`] before the next batch (writes go in between). "Low priority" is this
//!   pacing: no OS thread priority. Everyone else only wakes it ([`DiskCache::evict`]).
//! * Writes over the limit are kept while it catches up, up to a ceiling: the limit plus one
//!   batch, and never into the free-space reserve ([`DiskCache::trim_admits`]).
//! * Protected frames ([`DiskCache::set_protected`]) go last: the least recently used of the
//!   others first, the protected ones only once nothing else is left (the limit still wins).

use std::time::{Duration, Instant};

use super::*;

/// The most the cache keeps free on its disk: the cache manager's own cap
/// (`effectcraft_cachestore::space::MAX_MIN_FREE`), so the two agree.
pub const MAX_RESERVE: u64 = effectcraft_cachestore::space::MAX_MIN_FREE;

/// Bytes the cache leaves free on a disk of `total` bytes: 5 % of the disk, at least 2 GiB and
/// at most [`MAX_RESERVE`] (a 1.86 TiB disk kept 93 GiB free before, so with 93 GiB free the
/// cache could hold nothing).
pub fn free_space_reserve(total: u64) -> u64 {
    (2u64 << 30).max((total / 20).min(MAX_RESERVE))
}

/// Files one trim batch deletes at most.
pub(super) const BATCH_FILES: usize = 64;
/// Bytes one trim batch deletes at most (a batch stops once it reaches them).
pub(super) const BATCH_BYTES: u64 = 512 << 20;
/// The wait between two batches.
pub(super) const PAUSE: Duration = Duration::from_millis(20);
/// The writer's wait for work while nothing needs trimming (upstream's).
const IDLE_WAIT: Duration = Duration::from_millis(500);
/// Protected keys kept at most (the nearest the caller lists first).
pub const MAX_PROTECTED: usize = 1 << 16;

/// Trimming starts above this: 95 % of `limit`.
pub(super) fn high_mark(limit: u64) -> u64 {
    limit - limit / 20
}

/// Trimming goes down to this: 90 % of `limit`.
pub(super) fn low_mark(limit: u64) -> u64 {
    limit - limit / 10
}

/// An entry of the least-recently-used order: its last use when the order was taken, its kind
/// and key.
type Aged = (u64, Kind, u128);

/// The trim episode's least-recently-used order and how far it got.
#[derive(Default)]
pub(super) struct Order {
    lru: Option<Vec<Aged>>,
    cursor: usize,
    /// The unprotected entries are gone: the protected ones go now.
    fallback: bool,
    /// Entries this pass over `lru` took.
    taken: usize,
}

/// The trimmer's state (one per cache).
#[derive(Default)]
pub(super) struct Trim {
    /// A trim episode runs: above the high mark, until the low mark.
    active: AtomicBool,
    order: Mutex<Order>,
    protected: Mutex<HashSet<u128>>,
    /// Tests: the writer takes no batch ([`DiskCache::trim_tick`] still runs when called).
    #[cfg(test)]
    pub(super) paused: AtomicBool,
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Every entry from least to most recently used, with its last use.
fn aged(index: &DiskIndex) -> Vec<Aged> {
    let mut v: Vec<Aged> = index.map.iter().map(|((kind, key), m)| (m.last_use, *kind, *key)).collect();
    v.sort_unstable_by_key(|e| e.0);
    v
}

/// One batch of victims (removed from `index`; the caller deletes their files) and whether the
/// cache is down to the low mark of `limit`. Least recently used first, the protected frames
/// only once nothing else is left; an entry used since the order was taken is skipped (it is
/// recent now) and a new order is taken when this one runs out.
pub(super) fn pick(index: &mut DiskIndex, order: &mut Order, limit: u64, protected: &HashSet<u128>) -> (Vec<(Kind, u128)>, bool) {
    let low = low_mark(limit);
    let mut out = vec![];
    let mut bytes = 0u64;
    let mut ends = 0;
    loop {
        if index.total() <= low || index.is_empty() {
            *order = Order::default();
            return (out, true);
        }
        if out.len() >= BATCH_FILES || bytes >= BATCH_BYTES {
            return (out, false);
        }
        let next = order.lru.as_ref().and_then(|v| v.get(order.cursor)).copied();
        let Some((last_use, kind, key)) = next else {
            // The end of the order (bounded: a new order always has something to take).
            ends += 1;
            if ends > 3 {
                return (out, false);
            }
            if order.lru.is_some() && !order.fallback && order.taken == 0 {
                // A whole pass took nothing: only protected (or just used) entries are left.
                order.fallback = true;
                order.cursor = 0;
                continue;
            }
            // (and entries written or used since the order was taken)
            *order = Order { lru: Some(aged(index)), ..Order::default() };
            continue;
        };
        order.cursor += 1;
        if index.map.get(&(kind, key)).is_none_or(|m| m.last_use != last_use) {
            continue;
        }
        if !order.fallback && kind == Kind::Frame && protected.contains(&key) {
            continue;
        }
        if let Some(b) = index.remove(kind, key) {
            bytes = bytes.saturating_add(b);
            order.taken += 1;
            out.push((kind, key));
        }
    }
}

impl DiskCache {
    /// Start trimming when the cache is above its high mark (the writer thread does it).
    pub(super) fn trim_wake(&self) {
        let limit = self.limit_bytes();
        let started = {
            let Ok(g) = self.index.lock() else { return };
            let start = g.total() > high_mark(limit) && !self.trim.active.swap(true, Ordering::AcqRel);
            if start {
                *lock(&self.trim.order) = Order::default();
            }
            start
        };
        if started {
            // (under the queue's lock, so a `flush` checking it can't miss the change)
            let (m, cv) = &*self.queue;
            drop(m.lock());
            cv.notify_all();
        }
    }

    /// One trim batch: victims taken under the index lock, their files deleted outside it.
    pub(super) fn trim_tick(&self) {
        if !self.trim.active.load(Ordering::Acquire) || self.scanning() {
            return;
        }
        let limit = self.limit_bytes();
        // The episode's order is taken (and sorted) outside the index lock.
        if lock(&self.trim.order).lru.is_none() {
            let lru = self.index.lock().map(|g| aged(&g)).unwrap_or_default();
            let mut o = lock(&self.trim.order);
            if o.lru.is_none() {
                *o = Order { lru: Some(lru), ..Order::default() };
            }
        }
        let (victims, done) = {
            let Ok(mut g) = self.index.lock() else { return };
            pick(&mut g, &mut lock(&self.trim.order), limit, &lock(&self.trim.protected))
        };
        for (kind, key) in victims {
            let _ = std::fs::remove_file(self.path(kind, key));
            self.evictions.fetch_add(1, Ordering::Relaxed);
        }
        // The episode ends once its files are gone (a `flush` waiting for it sees them gone),
        // unless the cache went over the high mark again meanwhile. (Under the index lock:
        // `trim_wake` decides under it too.)
        if done
            && let Ok(g) = self.index.lock()
            && g.total() <= high_mark(self.limit_bytes())
        {
            self.trim.active.store(false, Ordering::Release);
        }
    }

    /// Stop trimming: everything is about to go ([`DiskCache::clear`]).
    pub(super) fn trim_stop(&self) {
        let _g = self.index.lock();
        self.trim.active.store(false, Ordering::Release);
        *lock(&self.trim.order) = Order::default();
    }

    /// Wait until the queued writes are on disk, not for a trim ([`DiskCache::clear`]: everything
    /// goes; a write landing meanwhile wakes the trimmer again, and a whole trim of small entries
    /// takes many batches).
    pub(super) fn flush_writes(&self) {
        let (m, cv) = &*self.queue;
        let Ok(mut q) = m.lock() else { return };
        while !q.is_empty() || q.busy {
            q = match cv.wait(q) {
                Ok(q) => q,
                Err(_) => return,
            };
        }
    }

    /// Whether a write of `bytes` may go in now: the cache stays under the limit plus one batch
    /// ([`BATCH_BYTES`]) while the trimmer catches up, and never takes the free-space reserve.
    pub(super) fn trim_admits(&self, bytes: u64) -> bool {
        let ceiling = self.max_bytes().saturating_add(BATCH_BYTES).min(self.disk_cap.load(Ordering::Relaxed));
        self.index.lock().is_ok_and(|g| g.total().saturating_add(bytes) <= ceiling)
    }

    /// The trimmer is deleting the least recently used entries (Storage shows "Trimming…").
    pub fn trimming(&self) -> bool {
        self.trim.active.load(Ordering::Acquire)
    }

    /// The frames eviction takes last (disk keys of [`Kind::Frame`] entries): the ones playback
    /// and the idle pre-render need next. Replaces the previous set; at most [`MAX_PROTECTED`]
    /// keys, the first ones listed.
    pub fn set_protected(&self, keys: impl IntoIterator<Item = u128>) {
        let set: HashSet<u128> = keys.into_iter().take(MAX_PROTECTED).collect();
        *lock(&self.trim.protected) = set;
    }

    /// Whether frame `key` is protected ([`DiskCache::set_protected`]).
    pub fn is_protected(&self, key: u128) -> bool {
        lock(&self.trim.protected).contains(&key)
    }

    /// How many frames are protected.
    pub fn protected_len(&self) -> usize {
        lock(&self.trim.protected).len()
    }
}

/// The writer thread, between jobs: one batch when it is due ([`PAUSE`] after the last).
pub(super) fn step(cache: &DiskCache, last: &mut Option<Instant>) {
    if !next_wait(cache, *last).is_zero() {
        return;
    }
    cache.trim_tick();
    *last = Some(Instant::now());
    if !cache.trimming() {
        // (under the queue's lock: a `flush` waiting for the trim can't miss its end)
        let (m, cv) = &*cache.queue;
        drop(m.lock());
        cv.notify_all();
    }
}

/// How long the writer may wait for a job before the next batch is due.
pub(super) fn next_wait(cache: &DiskCache, last: Option<Instant>) -> Duration {
    #[cfg(test)]
    if cache.trim.paused.load(Ordering::Acquire) {
        return Duration::from_millis(20);
    }
    if !cache.trimming() {
        return IDLE_WAIT;
    }
    last.map_or(Duration::ZERO, |t| PAUSE.saturating_sub(t.elapsed()))
}
