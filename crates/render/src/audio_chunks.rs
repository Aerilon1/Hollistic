//! Processed audio in chunks on a fixed sample grid, so audio effects stop running
//! seconds of pre-roll for every mix block. A child of `audio.rs` (it uses its private mix types),
//! kept in its own file so upstream's changes there merge cleanly.
//!
//! **Why.** `layer_audio` (and the rack host and the bus mixdown) run a chain's effects from a
//! cleared state over a pre-roll before every block and keep only the block: a Compressor with a
//! 300 ms release processes about 2.7 s for each 21 ms device block, and a bus stacks its own
//! pre-roll on top. Effects can't resume their state between calls (they build it inside each
//! call), so this module amortises the pre-roll instead.
//!
//! **How.** A chain's processed audio is made in chunks of K frames on a grid fixed in comp sample
//! indices: chunk c covers `[c·K + o, (c+1)·K + o)` (o: a per-layer offset, so the layers of a comp
//! don't all miss in the same block), made by the unchanged chain code over that span — from a
//! cleared state over its pre-roll before the chunk. A block is cut out of the chunks it overlaps.
//! The work per sample drops from `(pre + block) / block` to `(pre + K) / K`, and the samples
//! depend only on the grid: **the same for any block size and any start point** (seek, loop wrap,
//! preview or export). They are not bit-identical to the per-block mix (the history before a
//! sample differs), only within the effects' settle tolerance.
//!
//! **What is cached.** Layer chains with a pre-roll (upstream effects whose parameters don't move,
//! rack chains with keyframes: they take per-step automation on their grid) and the bus mixdown's
//! track and master buses ([`super::bus`]). Kept on the per-block path (counted in
//! [`ChunkStats::per_block`]): chains with animated upstream-effect parameters (they take one value
//! per call, which would step once per chunk), anything with an expression in its audio (an
//! expression can read anything, which the key doesn't cover), Backwards, and layers without
//! effects (no pre-roll to save). A bus, or a layer whose source is a precomp, is kept per block
//! too when the sound it sums holds such an expression or keyframed upstream effect (a chunk
//! would mix that layer in one call over the whole chunk).
//!
//! **Keys.** (what: layer / track bus / master bus, a fingerprint of everything that sound depends
//! on, the rate, K, the nesting depth, the chunk index). A layer's fingerprint is its own content
//! (`Debug`, hashed once per comp snapshot: a comp is an `Arc` that an edit replaces, and this
//! cache holds the old one, so a pointer match is the same content), its comp's frame rate and its
//! source (a footage item's audio fields, read every time; a precomp's sound). A bus's is its
//! comp's sound: every audible layer and bus layer (silent ones, such as captions, aren't hashed),
//! the sequence's audio tracks, their sources. An edit changes the fingerprint, so its chunks miss
//! and age out; an edit to another layer leaves a layer's chunks valid.
//!
//! **Threading.** [`mix_comp_cached`] makes the cache the active one for the calling thread while
//! it mixes (a thread-local, so `mix_into` and its nested precomps need no new parameter). Chunks
//! are built on that thread: the feeder or the export, never the device callback or the UI. The
//! lock is held only to look up, insert and evict.
//!
//! One cache lives as long as the app ([`mix_comp_cached`] for every playback, so a
//! replay starts from memory; Edit ▸ Purge and a reloaded file [`AudioChunks::clear`] it). A scrub
//! reads it without building ([`mix_comp_peek`]). The chunks a block misses are built on a few
//! threads first ([`warm_layers`], the bus mixdown's tracks), then the unchanged serial mix reads
//! them. A chunk whose source read failed is served only to the rest of that pass ([`Watched`]).
//! Exports use longer chunks ([`ChunkSize::Export`]).

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::{Arc, Mutex, OnceLock};

use effectcraft_effects::{Params, audio_fx, audio_rack};
use effectcraft_project::{Comp, Footage, GroupKind, ItemId, ItemKind, Layer, LayerId, LayerSource, Node, Project, PropGroup};
use effectcraft_time::Tick;

use super::{MAX_DEPTH, MixEnv, audio_effect_groups, units_ceil};
use crate::{ExprHost, FootageSource, Image};

/// Default memory bound of one cache (bytes): about 350 chunk-seconds of 48 kHz stereo.
pub const DEFAULT_BUDGET: usize = 128 << 20;

/// Snapshots of comps whose fingerprints are remembered (each keeps its comp alive).
const MEMO_COMPS: usize = 32;

/// How long a chunk is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ChunkSize {
    /// From the chain's pre-roll: [`auto_chunk`].
    Auto,
    /// A fixed length in seconds (for measurements and tests).
    Seconds(f64),
    /// exports: [`export_chunk`] (fewer pre-rolls; the preview's grid isn't shared).
    Export,
}

/// The chunk length (frames) of a chain with `pre` frames of pre-roll at `rate` Hz under `size`.
fn chunk_frames(size: ChunkSize, pre: i64, rate: u32) -> i64 {
    match size {
        ChunkSize::Auto => auto_chunk(pre, rate),
        ChunkSize::Seconds(s) => {
            let k = (s * f64::from(rate)).round();
            if k.is_finite() && k >= 64.0 { (k as i64).min(i64::from(rate).saturating_mul(60)) } else { 64 }
        }
        ChunkSize::Export => export_chunk(pre, rate),
    }
}

/// An export's chunk length: half the pre-roll, at least 4 s, at most 60 s. An
/// export reads every chunk once, start to end, so a longer chunk costs no more on a miss and cuts
/// the pre-roll's share: `(pre + K) / K` is 1.075 for a 300 ms release (3.7 at K = 1 s), 3 for a
/// default Compressor's 8.2 s Auto Release pre-roll (9.2).
pub fn export_chunk(pre: i64, rate: u32) -> i64 {
    let r = i64::from(rate.max(1));
    (pre / 2).max(r.saturating_mul(4)).min(r.saturating_mul(60)).max(64)
}

/// How far (frames, each side) an export's mix of `env`'s comp may read layer
/// `l`'s sound around the samples it delivers. Every level that cuts its output on an export grid
/// (the master bus, `l`'s audio track bus, `l` itself) starts a chunk up to one [`export_chunk`]
/// away and builds it from its chain's pre-roll and latency before that (the most of the chain's
/// at `times` and where its chunk length is chosen), so the levels add up. A bus that may not cut
/// (no plan, per-block mixing) only reads less.
pub(super) fn export_reach(env: &MixEnv, l: &Layer, times: &[Tick]) -> i64 {
    let rate = env.rate;
    // And at the level's keyframes near `times`: every chunk inside the span
    // builds from the pre-roll at its own start, and a keyframed pre-roll peaks at a key.
    let near = Tick::from_seconds_f64(KEY_WINDOW_SECONDS);
    let lo = times.iter().copied().min().unwrap_or(Tick::ZERO);
    let hi = times.iter().copied().max().unwrap_or(Tick::ZERO);
    let (lo, hi) = (Tick(lo.0.saturating_sub(near.0)), Tick(hi.0.saturating_add(near.0)));
    // One level: its chunk (from the shape at `at0`, as the mix chooses it) and its largest shape.
    let level = |b: &Layer, shape: &dyn Fn(Tick) -> i64, at0: Tick| {
        let mut at = times.to_vec();
        at.push(at0);
        key_times(b, lo, hi, &mut at);
        let most = at.into_iter().map(shape).max().unwrap_or(0);
        export_chunk(shape(at0), rate).saturating_add(most)
    };
    let mut reach = level(l, &|t| layer_preroll(env, l, t), l.in_point);
    let track = l.clip.as_ref().and_then(|c| c.audio);
    for (i, b) in env.comp.layers.iter().enumerate() {
        let on_path = match b.audio_bus {
            Some(effectcraft_project::audio_mix::AudioBus::Master) => true,
            Some(effectcraft_project::audio_mix::AudioBus::Track(n)) => track == Some(n),
            None => false,
        };
        if !on_path || !effectcraft_project::audio_mix::is_live(env.comp, i) {
            continue;
        }
        let shape = |t: Tick| {
            let chain: Vec<(&str, &PropGroup, Params)> =
                audio_effect_groups(b).filter(|(id, _)| !audio_rack::layers_only(id)).map(|(id, g)| (id, g, env.params(b, g, t))).collect();
            let (pre, lats, _) = super::rack_host::chain_shape(&chain, rate);
            pre.saturating_add(i64::try_from(lats.iter().fold(0usize, |a, x| a.saturating_add(*x))).unwrap_or(0))
        };
        // A master without effects sums the block directly; a track bus cuts with automated levels too.
        let has_fx = audio_effect_groups(b).any(|(id, _)| !audio_rack::layers_only(id));
        if has_fx || b.audio_bus != Some(effectcraft_project::audio_mix::AudioBus::Master) {
            reach = reach.saturating_add(level(b, &shape, Tick::ZERO));
        }
    }
    reach
}

/// How far around the span [`export_reach`] looks for keyframes: the chunks
/// of the levels above a layer (each at most a minute) and their pre-rolls.
const KEY_WINDOW_SECONDS: f64 = 300.0;

/// The comp times in `[lo, hi]` of the keyframes of `l`'s audio effects
/// (at most [`MAX_KEY_TIMES`] in all, so a densely automated chain stays cheap to measure).
fn key_times(l: &Layer, lo: Tick, hi: Tick, out: &mut Vec<Tick>) {
    fn walk(g: &PropGroup, l: &Layer, lo: Tick, hi: Tick, left: &mut usize, out: &mut Vec<Tick>) {
        for c in &g.children {
            match c {
                Node::Prop(p) => {
                    for t in p.keys.iter().map(|k| l.comp_time(k.time)).filter(|t| *t >= lo && *t <= hi) {
                        if *left == 0 {
                            return;
                        }
                        *left -= 1;
                        out.push(t);
                    }
                }
                Node::Group(sg) => walk(sg, l, lo, hi, left, out),
            }
        }
    }
    let mut left = MAX_KEY_TIMES;
    for (_, g) in audio_effect_groups(l) {
        walk(g, l, lo, hi, &mut left, out);
    }
}

/// The most keyframe times [`key_times`] returns for one layer.
const MAX_KEY_TIMES: usize = 4096;

/// The automatic chunk length: half the pre-roll, between a quarter of a second and one second.
/// The work per sample is `(pre + K) / K` and a miss costs `pre + K`: K = pre / 2 keeps both near
/// the best trade (3× in steady state; a start or seek costs 1.5 pre-rolls, against 1 before).
pub fn auto_chunk(pre: i64, rate: u32) -> i64 {
    let r = i64::from(rate.max(1));
    (pre / 2).clamp((r / 4).max(64), r.max(64))
}

/// Counters of one cache (for tests, perf readouts and the playback stats).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ChunkStats {
    /// Chunks held, and their size in bytes.
    pub entries: usize,
    pub bytes: usize,
    /// The memory bound.
    pub budget: usize,
    /// Chunk reads served from memory / built.
    pub hits: u64,
    pub misses: u64,
    /// Chains mixed on the per-block path while this cache was active (see the module doc).
    pub per_block: u64,
}

struct Entry {
    buf: Arc<[f32]>,
    last: u64,
    /// Built while a source read failed: served only to a read starting at
    /// or after this comp sample (the end of the last read of it, so the rest of that pass); a
    /// loop, a replay, a seek back or a peek builds it again.
    failed_until: Option<i64>,
}

/// What is remembered of one comp snapshot (kept alive here, so a pointer match is the same
/// content): its layers' content hashes, made as they are first needed.
struct Memo {
    comp: Arc<Comp>,
    layers: HashMap<LayerId, (u64, bool)>,
    last: u64,
}

#[derive(Default)]
struct Inner {
    map: HashMap<(u64, i64), Entry>,
    bytes: usize,
    clock: u64,
    memo: Vec<Memo>,
    hits: u64,
    misses: u64,
    per_block: u64,
    /// Bumped by [`AudioChunks::clear`]: a chunk built before it isn't inserted.
    generation: u64,
}

struct Shared {
    inner: Mutex<Inner>,
    budget: usize,
    size: ChunkSize,
}

/// A cache of processed audio chunks, shared by clones (the app's, kept across playbacks, or one per
/// export). Dropping the last clone frees it.
#[derive(Clone)]
pub struct AudioChunks(Arc<Shared>);

impl Default for AudioChunks {
    fn default() -> Self {
        AudioChunks::new(DEFAULT_BUDGET, ChunkSize::Auto)
    }
}

impl std::fmt::Debug for AudioChunks {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AudioChunks").field("stats", &self.stats()).finish()
    }
}

impl AudioChunks {
    /// A cache holding at most `budget` bytes of chunks of `size`.
    pub fn new(budget: usize, size: ChunkSize) -> AudioChunks {
        AudioChunks(Arc::new(Shared { inner: Mutex::new(Inner::default()), budget, size }))
    }

    /// An export's cache: [`ChunkSize::Export`] chunks.
    pub fn for_export() -> AudioChunks {
        AudioChunks::new(DEFAULT_BUDGET, ChunkSize::Export)
    }

    pub fn stats(&self) -> ChunkStats {
        let g = self.lock();
        ChunkStats { entries: g.map.len(), bytes: g.bytes, budget: self.0.budget, hits: g.hits, misses: g.misses, per_block: g.per_block }
    }

    /// Drop every chunk and remembered comp. a chunk still being built from before
    /// isn't kept either (the file it read may have been replaced since).
    pub fn clear(&self) {
        let mut g = self.lock();
        g.map.clear();
        g.memo.clear();
        g.bytes = 0;
        g.generation = g.generation.wrapping_add(1);
    }

    fn generation(&self) -> u64 {
        self.lock().generation
    }

    /// Is chunk `key` held (no counters touched)?
    fn has(&self, key: (u64, i64)) -> bool {
        self.lock().map.contains_key(&key)
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Inner> {
        self.0.inner.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn note_per_block(&self) {
        self.lock().per_block += 1;
    }

    /// Chunk `key` for a read of comp samples `[from, to)` (a failed chunk only
    /// for a later read of the same pass, never a peek; serving it counts a failed read here, so a
    /// chunk built from it is a failed one too).
    fn get(&self, key: (u64, i64), from: i64, to: i64, peek: bool) -> Option<Arc<[f32]>> {
        let mut g = self.lock();
        g.clock += 1;
        let now = g.clock;
        let found = g.map.get_mut(&key).and_then(|e| match e.failed_until {
            None => {
                e.last = now;
                Some((e.buf.clone(), false))
            }
            Some(f) if !peek && from >= f => {
                e.last = now;
                e.failed_until = Some(to);
                Some((e.buf.clone(), true))
            }
            Some(_) => None,
        });
        if found.is_some() {
            g.hits += 1;
        } else {
            g.misses += 1;
        }
        drop(g);
        found.map(|(buf, failed)| {
            if failed {
                READ_FAILURES.with(|c| c.set(c.get().wrapping_add(1)));
            }
            buf
        })
    }

    /// Keep chunk `key`, built while the cache was at `generation` (dropped when it was
    /// cleared since; `failed_until`, see [`Entry`]).
    fn insert(&self, key: (u64, i64), buf: Arc<[f32]>, generation: u64, failed_until: Option<i64>) {
        let bytes = buf.len() * std::mem::size_of::<f32>();
        let mut g = self.lock();
        if g.generation != generation {
            return;
        }
        g.clock += 1;
        let now = g.clock;
        if let Some(old) = g.map.insert(key, Entry { buf, last: now, failed_until }) {
            g.bytes = g.bytes.saturating_sub(old.buf.len() * std::mem::size_of::<f32>());
        }
        g.bytes = g.bytes.saturating_add(bytes);
        // Least recently used first; the chunk just inserted (`now`) goes last.
        while g.bytes > self.0.budget && g.map.len() > 1 {
            let Some(oldest) = g.map.iter().filter(|(_, e)| e.last != now).min_by_key(|(_, e)| e.last).map(|(k, _)| *k) else { break };
            if let Some(e) = g.map.remove(&oldest) {
                g.bytes = g.bytes.saturating_sub(e.buf.len() * std::mem::size_of::<f32>());
            }
        }
    }

    /// The memo of comp `comp`'s current snapshot (made on first sight), passed to `f`.
    fn with_memo<R>(&self, comp: &Arc<Comp>, f: impl FnOnce(&mut Memo) -> R) -> R {
        let mut g = self.lock();
        g.clock += 1;
        let now = g.clock;
        let i = match g.memo.iter().position(|m| Arc::ptr_eq(&m.comp, comp)) {
            Some(i) => i,
            None => {
                if g.memo.len() >= MEMO_COMPS
                    && let Some(old) = g.memo.iter().enumerate().min_by_key(|(_, m)| m.last).map(|(i, _)| i)
                {
                    g.memo.swap_remove(old);
                }
                g.memo.push(Memo { comp: comp.clone(), layers: HashMap::new(), last: now });
                g.memo.len() - 1
            }
        };
        let mut scratch = Memo { comp: comp.clone(), layers: HashMap::new(), last: now };
        let m = g.memo.get_mut(i).unwrap_or(&mut scratch);
        m.last = now;
        f(m)
    }
}

impl Memo {
    /// Layer `l`'s content hash (its `Debug`) and whether its sound can't be part of a chunk (an
    /// audio expression, or upstream effects with keyframes: [`steps_per_call`]), made on first
    /// use (`l` is a layer of this memo's comp snapshot).
    fn layer(&mut self, l: &Layer) -> (u64, bool) {
        *self.layers.entry(l.id).or_insert_with(|| {
            let mut h = KeyHasher::new();
            hash_debug(&mut h, l);
            (h.finish(), audio_expression(l) || steps_per_call(l))
        })
    }
}

// ---------------------------------------------------------------- the active cache

#[derive(Clone, Default)]
struct Active {
    cache: Option<AudioChunks>,
    /// Chunks being built on this thread, innermost last (a layer's build mixes it per block).
    building: Vec<u64>,
    /// Read chunks, never build one ([`mix_comp_peek`]).
    peek: bool,
    /// Build the missing chunks one after another ([`set_serial_builds`]).
    serial: bool,
    /// No warm-up: the earlier path ([`set_warm_ups`]).
    no_warm: bool,
}

thread_local! {
    static ACTIVE: RefCell<Active> = RefCell::new(Active::default());
    /// Source reads that failed on this thread ([`Watched`]): a chunk whose build
    /// saw this move is a failed one ([`Entry::failed_until`]).
    static READ_FAILURES: Cell<u64> = const { Cell::new(0) };
    /// Chunks a peeking bus mixdown didn't find ([`bus_cut`]).
    static PEEK_MISSES: Cell<u64> = const { Cell::new(0) };
}

/// Makes a cache the active one until dropped (then the previous one is again). Holds the
/// previous state, `None` when the cache couldn't be made active (nothing to restore).
struct Scope(Option<Active>);

impl Scope {
    /// `c` active on this thread (`peek`: read only), this thread's builds kept.
    fn enter(c: &AudioChunks, peek: bool) -> Scope {
        Scope(ACTIVE.with(|a| {
            a.try_borrow_mut().ok().map(|mut a| {
                let prev = a.clone();
                a.cache = Some(c.clone());
                a.peek = peek;
                prev
            })
        }))
    }

    /// A chunk thread takes on `state` (the cache and builds of the thread that
    /// handed it the job).
    fn adopt(state: &Active) -> Scope {
        Scope(ACTIVE.with(|a| a.try_borrow_mut().ok().map(|mut a| std::mem::replace(&mut *a, state.clone()))))
    }
}

impl Drop for Scope {
    fn drop(&mut self) {
        let Some(prev) = self.0.take() else { return };
        ACTIVE.with(|a| {
            if let Ok(mut a) = a.try_borrow_mut() {
                *a = prev;
            }
        });
    }
}

fn peeking() -> bool {
    ACTIVE.with(|a| a.try_borrow().is_ok_and(|a| a.peek))
}

/// Are missing chunks built ahead on this thread (a cache active, not
/// peeking, warm-ups on)?
pub(super) fn warming() -> bool {
    ACTIVE.with(|a| a.try_borrow().is_ok_and(|a| a.cache.is_some() && !a.peek && !a.no_warm))
}

/// The failed source reads on this thread so far ([`READ_FAILURES`]).
pub(super) fn read_failures() -> u64 {
    READ_FAILURES.with(Cell::get)
}

/// On this thread, build missing chunks ahead of the mix (`true`, the
/// default) or only as the mix reads them (`false`: the earlier path; the samples are the same).
#[cfg(test)]
fn set_warm_ups(on: bool) {
    ACTIVE.with(|a| {
        if let Ok(mut a) = a.try_borrow_mut() {
            a.no_warm = !on;
        }
    });
}

/// On this thread, build the chunks a block misses one after another (`true`) or on
/// several threads (`false`, the default). The samples are the same either way (for tests and
/// measurements).
#[doc(hidden)]
pub fn set_serial_builds(serial: bool) {
    ACTIVE.with(|a| {
        if let Ok(mut a) = a.try_borrow_mut() {
            a.serial = serial;
        }
    });
}

/// The footage source of a cached mix: every read goes to the source; an audio read
/// of a file that should have sound (not offline) and gave none (a decode failure, a file locked
/// for a moment) is counted, so the chunk built from it isn't kept: the next pass reads again
/// instead of serving that silence every loop.
struct Watched<'a>(&'a dyn FootageSource);

impl Watched<'_> {
    fn note(f: &Footage, got: bool) {
        if !got && f.has_audio && !f.missing {
            READ_FAILURES.with(|c| c.set(c.get().wrapping_add(1)));
        }
    }
}

impl FootageSource for Watched<'_> {
    fn frame(&self, item: ItemId, footage: &Footage, t: Tick) -> Option<Arc<Image>> {
        self.0.frame(item, footage, t)
    }
    // upstream's 8-bit levels and read files go through too (a forgotten
    // `recording` marks every render through this source incomplete: never kept on disk).
    fn frame8(&self, item: ItemId, footage: &Footage, t: Tick, float: crate::FloatCurve) -> Option<Arc<crate::disk_cache::Frame8>> {
        self.0.frame8(item, footage, t, float)
    }
    fn recording(&self, reads: &crate::reads::ReadLog, f: &mut dyn FnMut()) {
        self.0.recording(reads, f)
    }
    fn audio(&self, item: ItemId, footage: &Footage, t: Tick, frames: usize, rate: u32) -> Option<Vec<f32>> {
        let v = self.0.audio(item, footage, t, frames, rate);
        Watched::note(footage, v.is_some());
        v
    }
    fn audio_track(&self, item: ItemId, footage: &Footage, track: u32, t: Tick, frames: usize, rate: u32) -> Option<Vec<f32>> {
        let v = self.0.audio_track(item, footage, track, t, frames, rate);
        Watched::note(footage, v.is_some());
        v
    }
    fn audio_native(&self, item: ItemId, footage: &Footage, track: u32, t: Tick, seconds: f64) -> Option<(u32, Vec<f32>)> {
        self.0.audio_native(item, footage, track, t, seconds)
    }
    fn problem(&self, footage: &Footage) -> Option<String> {
        self.0.problem(footage)
    }
    fn called_off(&self) -> bool {
        self.0.called_off()
    }
    // The rest forwarded too (a forgotten one answers the default).
    fn frame_reduced(&self, item: ItemId, footage: &Footage, t: Tick, level: u8) -> Option<Arc<Image>> {
        self.0.frame_reduced(item, footage, t, level)
    }
    fn frame_at_size(&self, item: ItemId, footage: &Footage, t: Tick, width: u32, height: u32) -> Option<Arc<Image>> {
        self.0.frame_at_size(item, footage, t, width, height)
    }
    fn frame_with(&self, item: ItemId, footage: &Footage, t: Tick, size: Option<(u32, u32)>, float: crate::FloatCurve) -> Option<Arc<Image>> {
        self.0.frame_with(item, footage, t, size, float)
    }
    fn model(&self, item: ItemId, footage: &Footage) -> Option<Arc<effectcraft_model::Model>> {
        self.0.model(item, footage)
    }
    fn set_cache_budget(&self, bytes: usize) {
        self.0.set_cache_budget(bytes);
    }
    fn purge(&self) {
        self.0.purge();
    }
    fn forget(&self, path: &str) {
        self.0.forget(path);
    }
    fn set_conform_folder(&self, folder: Option<std::path::PathBuf>) {
        self.0.set_conform_folder(folder);
    }
    fn conformed_path(&self, path: &str, rate: u32) -> Option<std::path::PathBuf> {
        self.0.conformed_path(path, rate)
    }
    fn set_hardware_decode(&self, on: crate::HardwareDecode) {
        self.0.set_hardware_decode(on);
    }
    fn cache_budget(&self) -> Option<usize> {
        self.0.cache_budget()
    }
    fn vector_frame(&self, item: ItemId, footage: &Footage, scale: f64) -> Option<Arc<Image>> {
        self.0.vector_frame(item, footage, scale)
    }
    fn cancellable(&self, cancel: &Arc<std::sync::atomic::AtomicBool>, f: &mut dyn FnMut()) {
        self.0.cancellable(cancel, f);
    }
    fn decode_counters(&self) -> Option<crate::DecodeCounters> {
        self.0.decode_counters()
    }
    fn thumbnail_at(&self, item: ItemId, footage: &Footage, t: Tick, max_side: u32) -> Option<Arc<Image>> {
        self.0.thumbnail_at(item, footage, t, max_side)
    }
    fn warm(&self, item: ItemId, footage: &Footage, t: Tick, level: u8, float: crate::FloatCurve) -> bool {
        self.0.warm(item, footage, t, level, float)
    }
    fn decode_ahead(&self, item: ItemId, footage: &Footage, times: &[Tick], level: u8, size: Option<(u32, u32)>, float: crate::FloatCurve) {
        self.0.decode_ahead(item, footage, times, level, size, float);
    }
}

/// Marks a chunk as being built on this thread until dropped.
struct Building;

impl Building {
    fn enter(id: u64) -> Building {
        ACTIVE.with(|a| {
            if let Ok(mut a) = a.try_borrow_mut() {
                a.building.push(id);
            }
        });
        Building
    }
}

impl Drop for Building {
    fn drop(&mut self) {
        ACTIVE.with(|a| {
            if let Ok(mut a) = a.try_borrow_mut() {
                a.building.pop();
            }
        });
    }
}

/// The active cache, unless chunk `id` is being built here (then its own build mixes per block).
fn active(id: Option<u64>) -> Option<AudioChunks> {
    ACTIVE.with(|a| {
        let a = a.try_borrow().ok()?;
        if id.is_some() && a.building.last().copied() == id {
            return None;
        }
        a.cache.clone()
    })
}

/// `mix_comp` with `chunks` active: the same mix, its effect chains served from the chunk cache.
#[allow(clippy::too_many_arguments)]
pub fn mix_comp_cached(
    project: &Project,
    footage: &dyn FootageSource,
    expr: Option<&dyn ExprHost>,
    comp: ItemId,
    start: Tick,
    frames: usize,
    rate: u32,
    chunks: &AudioChunks,
) -> Vec<f32> {
    let _scope = Scope::enter(chunks, false);
    super::mix_comp(project, &Watched(footage), expr, comp, start, frames, rate) // `Watched`
}

/// `mix_comp` reading `chunks` where they hold the span and mixing per block where
/// they don't, never building one (an audio scrub's snippet: a chunk would cost more than the
/// snippet). The samples are those of [`mix_comp_cached`] where every chunk was there, else those
/// of `mix_comp`.
#[allow(clippy::too_many_arguments)]
pub fn mix_comp_peek(
    project: &Project,
    footage: &dyn FootageSource,
    expr: Option<&dyn ExprHost>,
    comp: ItemId,
    start: Tick,
    frames: usize,
    rate: u32,
    chunks: &AudioChunks,
) -> Vec<f32> {
    let _scope = Scope::enter(chunks, true);
    super::mix_comp(project, footage, expr, comp, start, frames, rate)
}

/// `mix_comp_tapped` with `chunks` active.
#[allow(clippy::too_many_arguments)]
pub fn mix_comp_tapped_cached(
    project: &Project,
    footage: &dyn FootageSource,
    expr: Option<&dyn ExprHost>,
    comp: ItemId,
    start: Tick,
    frames: usize,
    rate: u32,
    taps: &mut super::Taps,
    chunks: &AudioChunks,
) -> Vec<f32> {
    let _scope = Scope::enter(chunks, false);
    super::mix_comp_tapped(project, &Watched(footage), expr, comp, start, frames, rate, taps) // `Watched`
}

// ---------------------------------------------------------------- fingerprints

/// FNV-1a 64-bit hasher fed by `Debug` output and raw values (as the layer cache's keys).
struct KeyHasher(u64);

impl KeyHasher {
    fn new() -> KeyHasher {
        KeyHasher(0xcbf2_9ce4_8422_2325)
    }
}

impl Hasher for KeyHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 ^= u64::from(b);
            self.0 = self.0.wrapping_mul(0x0100_0000_01b3);
        }
    }
}

impl std::fmt::Write for KeyHasher {
    fn write_str(&mut self, s: &str) -> std::fmt::Result {
        Hasher::write(self, s.as_bytes());
        Ok(())
    }
}

fn hash_debug(h: &mut KeyHasher, v: &impl std::fmt::Debug) {
    use std::fmt::Write;
    let _ = write!(h, "{v:?}");
    Hasher::write_u8(h, 0xff);
}

fn group_has_expression(g: &PropGroup) -> bool {
    g.children.iter().any(|c| match c {
        Node::Prop(p) => p.has_expression(),
        Node::Group(sub) => group_has_expression(sub),
    })
}

/// Has the layer an expression anywhere its sound reads: Audio Levels, Time Remap, its audio
/// effects.
fn audio_expression(l: &Layer) -> bool {
    l.props.sub("audio").is_some_and(group_has_expression)
        || l.props.get("timeRemap").is_some_and(|p| p.has_expression())
        || l.effects().is_some_and(|fx| {
            fx.groups().any(|g| matches!(&g.kind, GroupKind::Effect { effect } if audio_fx::is_audio_effect(effect)) && group_has_expression(g))
        })
}

/// Has the layer an upstream audio effect with keyframes? Such an effect
/// takes one value per call: per block on the per-block path, but once per chunk (and its
/// pre-roll) inside a bus chunk or an outer layer's chunk that mixes this layer, so its sweep
/// would step once a chunk. A comp holding such a layer is mixed per block ([`comp_fp`]).
fn steps_per_call(l: &Layer) -> bool {
    audio_effect_groups(l).any(|(id, g)| audio_rack::get(id).is_none() && g.children.iter().any(|c| matches!(c, Node::Prop(p) if p.is_animated())))
}

/// Can a chain of these effect groups be made in chunks: no expression, and upstream effects'
/// parameters constant (rack effects follow their keys on their own grid).
fn chain_cacheable<'a>(mut groups: impl Iterator<Item = (&'a str, &'a PropGroup)>) -> bool {
    groups.all(|(id, g)| {
        let rack = audio_rack::get(id).is_some();
        !audio_fx::reverses(id)
            && g.children.iter().all(|c| match c {
                Node::Prop(p) => !p.has_expression() && (rack || !p.is_animated()),
                Node::Group(sub) => !group_has_expression(sub),
            })
    })
}

/// The audio-relevant fields of a footage item (not its transcripts or frame interpretation).
fn hash_footage(h: &mut KeyHasher, project: &Project, item: ItemId) {
    item.hash(h);
    match project.item(item).map(|i| &i.kind) {
        Some(ItemKind::Footage(f)) => {
            hash_debug(h, &(&f.path, &f.kind, f.has_audio, f.missing, f.duration, f.frame_rate, f.native_rate, f.loop_count, &f.codec, &f.audio_tracks));
        }
        Some(_) => Hasher::write_u8(h, 1),
        None => Hasher::write_u8(h, 0),
    }
}

/// Fingerprint of comp `id`'s sound (its audible layers and buses, its sequence's audio tracks,
/// their footage's audio fields, its precomps; not its silent layers, such as captions), `None`
/// when one of them has an audio expression or keyframed upstream effects (or it is nested too
/// deep).
fn comp_fp(chunks: &AudioChunks, project: &Project, id: ItemId, depth: usize) -> Option<u64> {
    if depth >= MAX_DEPTH {
        return None;
    }
    let comp = project.comp_arc(id)?;
    let mut h = KeyHasher::new();
    id.hash(&mut h);
    comp.frame_rate.as_f64().to_bits().hash(&mut h);
    hash_debug(&mut h, &comp.edit.as_ref().map(|e| &e.audio_tracks));
    let heard: Vec<(usize, &Layer)> = comp.layers.iter().enumerate().filter(|(_, l)| l.audio_bus.is_some() || super::audible(project, l)).collect();
    let hashes = chunks.with_memo(&comp, |m| heard.iter().map(|(_, l)| m.layer(l)).collect::<Vec<_>>());
    for ((i, l), (lh, held)) in heard.iter().zip(hashes) {
        if held {
            return None;
        }
        (i, lh).hash(&mut h);
        super::processed_audio::fp_salt(l).hash(&mut h); // A processed chunk landed
        cached_aux(project, id, l, &mut h);
        match &l.source {
            LayerSource::Footage { item } => hash_footage(&mut h, project, *item),
            LayerSource::Comp { item } => comp_fp(chunks, project, *item, depth + 1)?.hash(&mut h),
            _ => {}
        }
    }
    Some(h.finish())
}

/// Fingerprint of layer `l`'s processed audio in `env`'s comp, `None` when it can't be cached.
fn layer_fp(chunks: &AudioChunks, env: &MixEnv, l: &Layer) -> Option<u64> {
    let comp = env.project.comp_arc(env.comp_id).filter(|c| std::ptr::eq(&**c, env.comp))?;
    let (lh, held) = chunks.with_memo(&comp, |m| m.layer(l));
    if held {
        return None;
    }
    let mut h = KeyHasher::new();
    lh.hash(&mut h);
    env.comp_id.hash(&mut h);
    super::processed_audio::fp_salt(l).hash(&mut h); // A processed chunk landed
    cached_aux(env.project, env.comp_id, l, &mut h);
    env.comp.frame_rate.as_f64().to_bits().hash(&mut h);
    match &l.source {
        LayerSource::Footage { item } => hash_footage(&mut h, env.project, *item),
        LayerSource::Comp { item } => comp_fp(chunks, env.project, *item, env.depth + 1)?.hash(&mut h),
        _ => {}
    }
    // A layer whose Auto Duck listens to another layer sounds like that layer too:
    // its chunks follow the whole comp's sound.
    if keyed(l) {
        comp_fp(chunks, env.project, env.comp_id, env.depth)?.hash(&mut h);
    }
    Some(h.finish())
}

/// The sound of layer `l`'s cached effects' impulse response layers (of comp
/// `comp_id`; nothing without one, [`super::processed_audio::aux_sound`]): an edit to one (muted,
/// so the comp's sound doesn't hold it, or a precomp) misses the layer's chunks too, so the cached
/// step runs and asks for the new processed chunk.
fn cached_aux(project: &Project, comp_id: ItemId, l: &Layer, h: &mut KeyHasher) {
    if let Some(a) = super::processed_audio::aux_sound(project, comp_id, l) {
        a.hash(h);
    }
}

/// Has `l` an enabled sidechain effect with a key set (or keyframed)?
/// (And the processed-audio prepare's margin: its key is read before its own chunks.)
pub(super) fn keyed(l: &Layer) -> bool {
    audio_effect_groups(l)
        .any(|(id, g)| audio_rack::sidechain_param(id).and_then(|pid| g.get(pid)).is_some_and(|p| p.value.as_layer().is_some() || !p.keys.is_empty()))
}

/// The cache key of chunk `c` of `what` (a fingerprint and its own salt).
fn key(what: u64, rate: u32, k: i64, depth: usize, c: i64) -> (u64, i64) {
    let mut h = KeyHasher::new();
    what.hash(&mut h);
    rate.hash(&mut h);
    k.hash(&mut h);
    depth.hash(&mut h);
    (h.finish(), c)
}

/// `n` frames from comp sample `i0` cut out of chunks of `k` frames on the grid offset by `off`:
/// chunk c covers `[c·k + off, (c+1)·k + off)`, read from the cache under `key(c)` or made by
/// `build(chunk start)` (which must return `k` frames). `None` when peeking and a
/// chunk isn't there; a chunk whose build saw a source read fail is kept only for the rest of this
/// pass (dropping it rebuilt it on every block of a file that can't be decoded).
fn cut(chunks: &AudioChunks, i0: i64, n: usize, k: i64, off: i64, key: impl Fn(i64) -> (u64, i64), mut build: impl FnMut(i64) -> Vec<f32>) -> Option<Vec<f32>> {
    let mut out = vec![0.0f32; n.saturating_mul(2)];
    if n == 0 || k <= 0 {
        return Some(out);
    }
    let peek = peeking();
    let end = i0.saturating_add(i64::try_from(n).unwrap_or(i64::MAX));
    let (c0, c1) = ((i0 - off).div_euclid(k), (end - 1 - off).div_euclid(k));
    for c in c0..=c1 {
        let at = c * k + off;
        let kk = key(c);
        let buf = match chunks.get(kk, i0, end, peek) {
            Some(b) => b,
            None if peek => return None,
            None => {
                let (generation, failures) = (chunks.generation(), READ_FAILURES.with(Cell::get));
                let mut v = build(at);
                v.resize(usize::try_from(k).unwrap_or(0).saturating_mul(2), 0.0);
                let b: Arc<[f32]> = v.into();
                let failed = READ_FAILURES.with(Cell::get) != failures;
                chunks.insert(kk, b.clone(), generation, failed.then_some(end));
                b
            }
        };
        // The overlap of [at, at + k) and [i0, end).
        let (a, b) = (at.max(i0), (at + k).min(end));
        if a >= b {
            continue;
        }
        let (src, dst) = (usize::try_from(a - at).unwrap_or(0) * 2, usize::try_from(a - i0).unwrap_or(0) * 2);
        let len = usize::try_from(b - a).unwrap_or(0) * 2;
        if let (Some(s), Some(d)) = (buf.get(src..src + len), out.get_mut(dst..dst + len)) {
            d.copy_from_slice(s);
        }
    }
    Some(out)
}

/// The build marker of layer `l` of `env`'s comp.
fn layer_build_id(env: &MixEnv, l: &Layer) -> u64 {
    let mut h = KeyHasher::new();
    env.comp_id.hash(&mut h);
    l.id.hash(&mut h);
    env.depth.hash(&mut h);
    h.finish()
}

/// The pre-roll (frames) of layer `l`'s chain at comp time `t`, as `layer_audio` / the rack host
/// compute it (the rack host's includes the chain's latency).
fn layer_preroll(env: &MixEnv, l: &Layer, t: Tick) -> i64 {
    let chain: Vec<(&str, &PropGroup, Params)> = audio_effect_groups(l).map(|(id, g)| (id, g, env.params(l, g, t))).collect();
    if chain.iter().any(|(id, _, _)| audio_rack::get(id).is_some()) {
        let (pre, lats, _) = super::rack_host::chain_shape(&chain, env.rate);
        return pre.saturating_add(i64::try_from(lats.iter().sum::<usize>()).unwrap_or(0));
    }
    let s: f64 = chain.iter().map(|(id, _, p)| audio_fx::preroll(id, p)).sum();
    if s.is_finite() && s > 0.0 { (s * f64::from(env.rate)).ceil() as i64 } else { 0 }
}

/// How layer `l`'s processed audio is cut into chunks: its fingerprint, chunk length
/// and grid offset (`None` from [`layer_plan`] when its chain can't be chunked).
struct LayerPlan {
    fp: u64,
    k: i64,
    off: i64,
}

fn layer_plan(chunks: &AudioChunks, env: &MixEnv, l: &Layer) -> Option<LayerPlan> {
    let fp = if chain_cacheable(audio_effect_groups(l)) { layer_fp(chunks, env, l) } else { None }?;
    let k = chunk_frames(chunks.0.size, layer_preroll(env, l, l.in_point), env.rate);
    // Stagger the layers' grids so their chunks don't all miss in the same block.
    let off = {
        let mut h = KeyHasher::new();
        l.id.hash(&mut h);
        i64::try_from(h.finish() % u64::try_from(k).unwrap_or(1).max(1)).unwrap_or(0)
    };
    Some(LayerPlan { fp, k, off })
}

fn layer_key(env: &MixEnv, p: &LayerPlan, c: i64) -> (u64, i64) {
    key(p.fp ^ 0x4c41_5945_5200_0000, env.rate, p.k, env.depth, c)
}

/// `n` frames of layer `l` (build marker `id`) from comp sample `i0`, cut out of its chunks.
fn layer_cut(chunks: &AudioChunks, env: &MixEnv, l: &Layer, p: &LayerPlan, id: u64, i0: i64, n: usize) -> Option<Vec<f32>> {
    let k = p.k;
    cut(
        chunks,
        i0,
        n,
        k,
        p.off,
        |c| layer_key(env, p, c),
        |at| {
            let _b = Building::enter(id);
            env.layer_audio(l, at, usize::try_from(k).unwrap_or(0))
        },
    )
}

/// `MixEnv::layer_audio` through the active cache: `None` (mix per block) without one, while
/// this layer's own chunk is being built, without effects, or when the chain can't be chunked
/// (or when peeking and a chunk isn't there).
pub(super) fn layer_audio(env: &MixEnv, l: &Layer, i0: i64, n: usize) -> Option<Vec<f32>> {
    let id = layer_build_id(env, l);
    let chunks = active(Some(id))?;
    audio_effect_groups(l).next()?;
    let Some(p) = layer_plan(&chunks, env, l) else {
        chunks.note_per_block();
        return None;
    };
    layer_cut(&chunks, env, l, &p, id, i0, n)
}

// ---------------------------------------------------------------- parallel builds

/// The threads that build missing chunks side by side: a pool of their own, so the feeder doesn't
/// wait behind the frame renders' jobs in rayon's global pool. `None` when it can't start (then
/// the chunks are built one after another).
fn pool() -> Option<&'static rayon::ThreadPool> {
    static POOL: OnceLock<Option<rayon::ThreadPool>> = OnceLock::new();
    POOL.get_or_init(|| {
        let n = std::thread::available_parallelism().map_or(2, |n| (n.get() / 2).clamp(2, 4));
        rayon::ThreadPoolBuilder::new().num_threads(n).thread_name(|i| format!("ec-audio-chunks-{i}")).build().ok()
    })
    .as_ref()
}

/// A job that builds chunks into the active cache.
pub(super) type Job<'a> = Box<dyn FnOnce() + Send + 'a>;

/// Run `jobs` on the chunk threads (each with this thread's cache and builds) and wait for them
/// all; one after another when there are fewer than two, when building serially or peeking, or
/// without the pool.
pub(super) fn run_jobs(jobs: Vec<Job<'_>>) {
    let state = ACTIVE.with(|a| a.try_borrow().ok().map(|a| a.clone()));
    let pool = pool().filter(|_| jobs.len() > 1 && state.as_ref().is_some_and(|s| !s.serial && !s.peek));
    let (Some(pool), Some(state)) = (pool, state) else {
        for j in jobs {
            j();
        }
        return;
    };
    let state = &state;
    // And the caller's export scope (a processed-audio miss stops the
    // export instead of playing the dry sound) and AI ticket.
    let (strict, ticket) = (super::processed_audio::is_strict(), &crate::ai::ticket());
    pool.scope(|s| {
        for j in jobs {
            s.spawn(move |_| {
                let _scope = Scope::adopt(state);
                let _strict = strict.then(super::processed_audio::strict);
                crate::ai::carry(ticket.as_ref(), j);
            });
        }
    });
}

/// Build, on several threads, the chunks of `layers` that the mix reads over comp samples
/// `[s0, s0 + n)` (each layer within its [in, out), as `add_layer` reads it) and the cache doesn't
/// hold yet. The mix that follows reads them as before; a chunk is the same whichever thread
/// builds it. Nothing without an active cache, when peeking, or with fewer than two missing.
pub(super) fn warm_layers<'a>(env: &MixEnv, layers: impl Iterator<Item = &'a Layer>, s0: i64, n: usize) {
    let Some(chunks) = active(None) else { return };
    if !warming() {
        return;
    }
    let rate = env.rate;
    let end = s0.saturating_add(i64::try_from(n).unwrap_or(i64::MAX));
    let mut missing: Vec<(&Layer, Arc<LayerPlan>, u64, i64)> = vec![];
    for l in layers {
        if audio_effect_groups(l).next().is_none() {
            continue;
        }
        let (a, b) = (s0.max(units_ceil(l.in_point, rate)), end.min(units_ceil(l.out_point, rate)));
        let id = layer_build_id(env, l);
        if a >= b || active(Some(id)).is_none() {
            continue;
        }
        let Some(p) = layer_plan(&chunks, env, l) else { continue };
        let p = Arc::new(p);
        let (c0, c1) = ((a - p.off).div_euclid(p.k), (b - 1 - p.off).div_euclid(p.k));
        missing.extend((c0..=c1).filter(|c| !chunks.has(layer_key(env, &p, *c))).map(|c| (l, p.clone(), id, c)));
    }
    // Only what the cache holds with room to spare: chunks evicted before
    // the mix reads them would be built twice.
    let bytes =
        missing.iter().fold(0usize, |b, (_, p, _, _)| b.saturating_add(usize::try_from(p.k).unwrap_or(0).saturating_mul(2 * std::mem::size_of::<f32>())));
    if missing.len() < 2 || bytes > chunks.0.budget / 4 {
        return;
    }
    let chunks = &chunks;
    let jobs = missing
        .into_iter()
        .map(|(l, p, id, c)| {
            Box::new(move || {
                let k = usize::try_from(p.k).unwrap_or(0);
                let _ = layer_cut(chunks, env, l, &p, id, c * p.k + p.off, k);
            }) as Job<'_>
        })
        .collect();
    run_jobs(jobs);
}

/// The bus mixdown through the active cache: the cache and comp `env`'s fingerprint when the
/// buses' chains can be chunked (else the mix is per block, counted).
pub(super) fn bus_chunks(env: &MixEnv, buses: &[&Layer]) -> Option<(AudioChunks, u64)> {
    let chunks = active(None)?;
    let ok = buses.iter().all(|b| chain_cacheable(audio_effect_groups(b).filter(|(id, _)| !audio_rack::layers_only(id))));
    match ok.then(|| comp_fp(&chunks, env.project, env.comp_id, env.depth)).flatten() {
        Some(fp) => Some((chunks, fp)),
        None => {
            chunks.note_per_block();
            None
        }
    }
}

/// [`cut`] for the bus mixdown: `n` frames from `i0` of the bus output `what` (salted fingerprint)
/// in chunks of `k`, built by `build(chunk start)`. silence when peeking and a chunk
/// isn't there, counted ([`peek_misses`]: the mixdown then mixes per block).
pub(super) fn bus_cut(chunks: &AudioChunks, env: &MixEnv, what: u64, i0: i64, n: usize, k: i64, build: impl FnMut(i64) -> Vec<f32>) -> Vec<f32> {
    let (rate, depth) = (env.rate, env.depth);
    cut(chunks, i0, n, k, 0, |c| key(what, rate, k, depth, c), build).unwrap_or_else(|| {
        PEEK_MISSES.with(|m| m.set(m.get().wrapping_add(1)));
        vec![0.0; n.saturating_mul(2)]
    })
}

/// Does the cache lack any chunk of bus output `what` over `[i0, i0 + n)`?
pub(super) fn bus_missing(chunks: &AudioChunks, env: &MixEnv, what: u64, i0: i64, n: usize, k: i64) -> bool {
    if n == 0 || k <= 0 {
        return false;
    }
    let end = i0.saturating_add(i64::try_from(n).unwrap_or(i64::MAX));
    (i0.div_euclid(k)..=(end - 1).div_euclid(k)).any(|c| !chunks.has(key(what, env.rate, k, env.depth, c)))
}

/// Peeking bus reads that found no chunk on this thread so far (`None` when not
/// peeking).
pub(super) fn peek_misses() -> Option<u64> {
    peeking().then(|| PEEK_MISSES.with(Cell::get))
}

/// The chunk length of a bus chain with `pre` frames of pre-roll and latency.
pub(super) fn bus_chunk_frames(chunks: &AudioChunks, pre: i64, rate: u32) -> i64 {
    chunk_frames(chunks.0.size, pre, rate)
}

#[cfg(test)]
#[path = "tests_audio_chunks.rs"]
mod tests;
