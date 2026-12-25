//! Memoised cache-key inputs for Flow Retime.
//!
//! Three inputs of Flow Retime's cache keys cost real work each time they are asked for, and the
//! viewer asks for them at every frame of a scrub:
//!
//! - a precomp layer's identity, [`crate::disk_cache::comp_content_key`] (a walk of the nested
//!   comps), once per output frame from `flow_host::source_position`;
//! - a footage layer's identity, which stats the file (`flow_host::footage_id`);
//! - a drawings plan's key (`flow_drawings::state_hash_upto`: the plan, which stats the file and
//!   hashes the Follow matte layer) in every layer key.
//!
//! All three are pure functions of the project (and the file's size and time), so they are
//! remembered **per project revision**: the session ([`advance`], from `Session::bump`) says which
//! project is live and starts a fresh memo at every revision. A project that is not the live one
//! (a test's, the CLI's, an Essential Properties override copy, an older snapshot) is never
//! memoised: the call computes as before. An entry also expires after [`MAX_AGE`], so footage
//! edited on disk is noticed within seconds without a project edit, as before.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError, Weak};
use std::time::{Duration, Instant};

use effectcraft_project::{Footage, ItemId, LayerId, Project, Uid};

/// How long an entry is trusted: a footage file changed on disk shows within this.
pub const MAX_AGE: Duration = Duration::from_secs(2);
/// Entries kept for one revision (a few hundred layers' worth); more start a fresh memo.
const MAX_ENTRIES: usize = 8192;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Slot {
    /// `comp_content_key` of a precomp item.
    Comp(ItemId),
    /// The footage identity of an item as decoded (`address`: the footage or its proxy).
    Footage(ItemId, usize),
    /// The drawings plan key of an instance (comp, layer, effect uid).
    Plan(ItemId, LayerId, Uid),
}

struct Live {
    /// The live project's address; `keepalive` reserves it, so no other project can take it
    /// while this entry exists.
    ptr: usize,
    #[allow(dead_code)]
    keepalive: Weak<Project>,
    memo: HashMap<Slot, (Instant, Option<u128>)>,
    /// An expression Time Remap's chunks of the live revision ([`remap_chunk`]).
    chunks: Chunks,
}

static LIVE: Mutex<Option<Live>> = Mutex::new(None);

/// The expression Time Remap chunks of projects that were live before, most
/// recent first. An export renders the revision it started from while the session moves on (the
/// Render Queue's own status updates are edits), so without these every frame of it rebuilt its
/// chunks. Each entry reserves its project's address as [`Live`] does, so only that project can
/// be found by it; an entry whose project is gone is dropped at the next [`advance`].
struct Kept {
    ptr: usize,
    keepalive: Weak<Project>,
    chunks: Chunks,
}

static KEPT: Mutex<Vec<Kept>> = Mutex::new(Vec::new());

/// Earlier revisions whose chunks [`KEPT`] holds (each at most
/// [`MAX_CHUNKS`]).
const MAX_KEPT: usize = 4;

/// Counts [`advance`] and [`clear`] calls ([`generation`]).
static GENERATION: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Changes at every session revision (and when the live project is forgotten).
/// Per-thread caches keyed by a project's address (`sampleImage`'s pixels) start afresh when it
/// changes: an edit made in place keeps the address, and a project freed and another allocated at
/// its address would otherwise read the first one's entries. and when a LUT
/// / OCIO file is seen edited (`file_stamp::changes`: those keys hold no file's stamp).
pub fn generation() -> u64 {
    GENERATION.load(std::sync::atomic::Ordering::Acquire) ^ (effectcraft_effects::file_stamp::changes() << 32)
}

thread_local! {
    /// (asks, computed) on this thread: what the tests count.
    static STATS: std::cell::Cell<(u64, u64)> = const { std::cell::Cell::new((0, 0)) };
}

#[cfg(test)]
thread_local! {
    /// File stats made for cache keys on this thread (tests).
    static FILE_STATS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// A footage file was stat'ed for a cache key (tests count them).
#[cfg(test)]
pub(crate) fn note_file_stat() {
    FILE_STATS.with(|c| c.set(c.get() + 1));
}

#[cfg(test)]
pub(crate) fn file_stats() -> u64 {
    FILE_STATS.with(std::cell::Cell::get)
}

/// (asks, computed) on this thread since the last [`reset_counters`]: before the memo every ask
/// computed; the difference is the work saved.
pub fn counters() -> (u64, u64) {
    STATS.with(std::cell::Cell::get)
}

pub fn reset_counters() {
    STATS.with(|s| s.set((0, 0)));
}

/// The session's project changed (or was replaced): `project` is the live one, with an empty
/// memo. Called from `Session::bump`.
pub fn advance(project: &Arc<Project>) {
    let ptr = Arc::as_ptr(project) as usize;
    let old = {
        let mut g = LIVE.lock().unwrap_or_else(PoisonError::into_inner);
        g.replace(Live { ptr, keepalive: Arc::downgrade(project), memo: HashMap::new(), chunks: Chunks::default() })
    };
    GENERATION.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
    // The revision left behind keeps its chunks while something (an
    // export) still holds it.
    let mut kept = KEPT.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(o) = old.filter(|o| o.ptr != ptr && !o.chunks.is_empty() && o.keepalive.strong_count() > 0) {
        kept.insert(0, Kept { ptr: o.ptr, keepalive: o.keepalive, chunks: o.chunks });
    }
    kept.retain(|k| k.ptr != ptr && k.keepalive.strong_count() > 0);
    kept.truncate(MAX_KEPT);
}

/// Empty the live project's memo (it stays the live one): state outside the
/// project that the keys fold changed, such as a drawings list that arrived (a nested comp's key
/// and a Follow matte's plan fold whether its lists are ready, `flow_drawings::state_hash`).
pub(crate) fn forget() {
    if let Some(l) = LIVE.lock().unwrap_or_else(PoisonError::into_inner).as_mut() {
        l.memo.clear();
        l.chunks.clear();
    }
    KEPT.lock().unwrap_or_else(PoisonError::into_inner).clear();
}

/// Forget the live project (a closed session; tests).
pub fn clear() {
    *LIVE.lock().unwrap_or_else(PoisonError::into_inner) = None;
    KEPT.lock().unwrap_or_else(PoisonError::into_inner).clear();
    GENERATION.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
}

/// `make()` for `slot`, remembered when `project` is the live one.
fn memo(project: &Project, slot: Slot, make: impl FnOnce() -> Option<u128>) -> Option<u128> {
    STATS.with(|s| s.set((s.get().0 + 1, s.get().1)));
    let ptr = std::ptr::from_ref(project) as usize;
    {
        let g = LIVE.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(l) = g.as_ref().filter(|l| l.ptr == ptr)
            && let Some((at, v)) = l.memo.get(&slot)
            && at.elapsed() < MAX_AGE
        {
            return *v;
        }
    }
    STATS.with(|s| s.set((s.get().0, s.get().1 + 1)));
    let v = make();
    let mut g = LIVE.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(l) = g.as_mut().filter(|l| l.ptr == ptr) {
        if l.memo.len() >= MAX_ENTRIES {
            l.memo.clear();
        }
        l.memo.insert(slot, (Instant::now(), v));
    }
    v
}

/// Which chunk of which expression Time Remap: (comp, layer, what the evaluation
/// could see besides the project: bit 0 an expression engine, bit 1 footage; the chunk's second).
pub(crate) type RemapKey = (ItemId, LayerId, u8, i64);

/// Chunks kept for one revision (a chunk is 101 points, 1.6 KB: about 3 MB); more start afresh.
const MAX_CHUNKS: usize = 2048;

/// A chunk and, for an expression that reads outside the project, when it was
/// computed (it is trusted for [`MAX_AGE`] only).
struct ChunkEntry {
    at: Option<Instant>,
    pts: Arc<[(f64, f64)]>,
}

/// A revision's chunks: its own, and those of the Essential Properties override
/// copies rendered from it ([`derive`]), by derivation. Each map is bounded at [`MAX_CHUNKS`]
/// on its own, so copies with animated override values (a new copy every frame) never push out
/// the revision's own chunks.
#[derive(Default)]
struct Chunks {
    own: HashMap<RemapKey, ChunkEntry>,
    derived: HashMap<(u128, RemapKey), ChunkEntry>,
}

impl Chunks {
    fn get(&self, d: u128, key: &RemapKey) -> Option<Arc<[(f64, f64)]>> {
        let e = if d == 0 { self.own.get(key) } else { self.derived.get(&(d, *key)) }?;
        e.at.is_none_or(|at| at.elapsed() < MAX_AGE).then(|| e.pts.clone())
    }
    fn put(&mut self, d: u128, key: RemapKey, e: ChunkEntry) {
        fn bounded<K: std::hash::Hash + Eq>(m: &mut HashMap<K, ChunkEntry>, k: K, e: ChunkEntry) {
            if m.len() >= MAX_CHUNKS {
                m.clear();
            }
            m.insert(k, e);
        }
        if d == 0 { bounded(&mut self.own, key, e) } else { bounded(&mut self.derived, (d, key), e) }
    }
    fn is_empty(&self) -> bool {
        self.own.is_empty() && self.derived.is_empty()
    }
    fn clear(&mut self) {
        self.own.clear();
        self.derived.clear();
    }
}

/// The Essential Properties override copies being rendered: (the copy's address,
/// the address of the project it was ultimately derived from, the derivation: a hash of each
/// step's precomp item and override values, never 0). Registered by [`derive`] for as long as
/// the copy lives, so the address can't be another project's meanwhile.
static DERIVED: Mutex<Vec<(usize, usize, u128)>> = Mutex::new(Vec::new());

/// Keeps an override copy registered ([`derive`]); unregisters it when dropped,
/// which the borrow makes happen before the copy goes.
pub struct Derived<'a> {
    ptr: usize,
    _copy: std::marker::PhantomData<&'a Project>,
}

impl Drop for Derived<'_> {
    fn drop(&mut self) {
        if self.ptr == 0 {
            return;
        }
        let mut v = DERIVED.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(i) = v.iter().rposition(|e| e.0 == self.ptr) {
            v.swap_remove(i);
        }
    }
}

/// `copy` is `essential::with_overrides(base, item, overrides)` (the project an
/// Essential Properties instance renders, made afresh per instance and frame): while the returned
/// guard lives, [`remap_chunk`] keeps `copy`'s chunks with `base`'s revision (the live one or a
/// kept one), keyed by the derivation, instead of computing them on every call. A copy is a pure
/// function of its base, the item and the values, so equal derivations hold equal chunks. A base
/// that is itself a copy chains (a nested overridden precomp).
pub fn derive<'a>(base: &Project, copy: &'a Project, item: ItemId, overrides: &[effectcraft_project::essential::Override]) -> Derived<'a> {
    let none = Derived { ptr: 0, _copy: std::marker::PhantomData };
    let mut h = crate::disk_cache::Hash128::default();
    h.write(b"ec.key_memo.derived.1");
    h.write_u64(item.0);
    for o in overrides {
        let Ok(v) = serde_json::to_vec(&o.value) else { return none };
        h.write_u64(o.control);
        h.write_u64(v.len() as u64);
        h.write(&v);
        // JSON writes NaN and ±inf all as `null`: the numbers' own bits too,
        // or copies with different values shared their chunks.
        for c in o.value.components() {
            h.write_u64(c.to_bits());
        }
    }
    let (base, ptr) = (std::ptr::from_ref(base) as usize, std::ptr::from_ref(copy) as usize);
    let mut v = DERIVED.lock().unwrap_or_else(PoisonError::into_inner);
    let (root, parent) = v.iter().rev().find(|e| e.0 == base).map_or((base, 0), |e| (e.1, e.2));
    h.write_u64(parent as u64);
    h.write_u64((parent >> 64) as u64);
    v.push((ptr, root, h.finish().max(1)));
    Derived { ptr, _copy: std::marker::PhantomData }
}

/// The points `make()` computes for `key` (a second of an expression Time Remap's
/// grid), remembered for the live project's revision: the expression is a pure function of the
/// project and the time, so an edit (a new revision, [`advance`]) is the only thing that changes
/// it. and for the last [`MAX_KEPT`] revisions still held ([`KEPT`]: an
/// export of a revision the session has left). Any other project (never live: a test's, the
/// CLI's) computes every time. Bounded: at [`MAX_CHUNKS`] a revision's memo starts afresh.
/// An Essential Properties override copy registered by [`derive`] is remembered
/// with the revision it was made from; a `volatile` chunk (an expression that reads analysed
/// sound) is trusted for [`MAX_AGE`] only.
pub(crate) fn remap_chunk(project: &Project, key: RemapKey, volatile: bool, make: impl FnOnce() -> Arc<[(f64, f64)]>) -> Arc<[(f64, f64)]> {
    let ptr = std::ptr::from_ref(project) as usize;
    let (ptr, d) = DERIVED.lock().unwrap_or_else(PoisonError::into_inner).iter().rev().find(|e| e.0 == ptr).map_or((ptr, 0), |e| (e.1, e.2));
    if let Some(hit) = LIVE.lock().unwrap_or_else(PoisonError::into_inner).as_ref().filter(|l| l.ptr == ptr).and_then(|l| l.chunks.get(d, &key)) {
        return hit;
    }
    let kept = |k: &&mut Kept| k.ptr == ptr && k.keepalive.strong_count() > 0;
    if let Some(hit) = KEPT.lock().unwrap_or_else(PoisonError::into_inner).iter_mut().find(|k| kept(k)).and_then(|k| k.chunks.get(d, &key)) {
        return hit;
    }
    let v = make(); // not under the lock: it runs expressions, which may ask for other layers' sound
    let entry = || ChunkEntry { at: volatile.then(Instant::now), pts: v.clone() };
    if let Some(l) = LIVE.lock().unwrap_or_else(PoisonError::into_inner).as_mut().filter(|l| l.ptr == ptr) {
        l.chunks.put(d, key, entry());
        return v;
    }
    if let Some(k) = KEPT.lock().unwrap_or_else(PoisonError::into_inner).iter_mut().find(|k| kept(k)) {
        k.chunks.put(d, key, entry());
    }
    v
}

/// [`crate::disk_cache::comp_content_key`] of precomp `item`, once per revision.
pub fn comp_content_key(project: &Project, item: ItemId) -> u128 {
    memo(project, Slot::Comp(item), || Some(crate::disk_cache::comp_content_key(project, item))).unwrap_or_default()
}

/// The identity of footage `pf` (item `item`, the footage or its proxy as decoded) from `make`
/// (it stats the file), once per revision.
pub(crate) fn footage_identity(project: &Project, item: ItemId, pf: &Footage, make: impl FnOnce() -> u64) -> u64 {
    let slot = Slot::Footage(item, std::ptr::from_ref(pf) as usize);
    memo(project, slot, || Some(u128::from(make()))).map_or(0, |v| v as u64)
}

/// The drawings plan key of instance `uid` on layer `layer` of comp `cid` from `make` (`None`:
/// the instance needs no analysis), once per revision.
pub(crate) fn plan_key(project: &Project, cid: ItemId, layer: LayerId, uid: Uid, make: impl FnOnce() -> Option<u128>) -> Option<u128> {
    memo(project, Slot::Plan(cid, layer, uid), make)
}

/// The live project is process-wide: every test that registers one ([`advance`])
/// takes this turn first.
#[cfg(test)]
pub(crate) static TEST_TURN: Mutex<()> = Mutex::new(());

/// Earlier revisions whose chunks are kept (tests).
#[cfg(test)]
pub(crate) fn kept_count() -> usize {
    KEPT.lock().unwrap_or_else(PoisonError::into_inner).len()
}

/// Chunks held for the live project (tests).
#[cfg(test)]
pub(crate) fn chunk_count() -> usize {
    LIVE.lock().unwrap_or_else(PoisonError::into_inner).as_ref().map_or(0, |l| l.chunks.own.len())
}

/// Make every timed chunk of the live revision `by` older (tests: [`MAX_AGE`]
/// passing without a sleep).
#[cfg(test)]
pub(crate) fn age_chunks(by: Duration) {
    if let Some(l) = LIVE.lock().unwrap_or_else(PoisonError::into_inner).as_mut() {
        for e in l.chunks.own.values_mut().chain(l.chunks.derived.values_mut()) {
            e.at = e.at.and_then(|at| at.checked_sub(by));
        }
    }
}

#[cfg(test)]
#[path = "tests_key_memo.rs"]
mod tests;
