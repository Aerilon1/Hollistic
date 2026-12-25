//! The flow library: the
//! flow twin of the (removed) depth library. Flow Retime's Motion Weighted / Cel Synth (and
//! the depth effects after it) read a drawing pair's flow from here.
//!
//! - **What a flow is keyed by** ([`pair_key`]): the source's identity and the two drawings'
//!   identities (lower first: reverse play reads the same entry), the quality, `FlowOpts::hash`,
//!   the working size, the **backend** that computed it ([`Backend`]: a pair computed on the GPU
//!   is never served to a CPU-only render, so one shot never mixes the two) and `FLOW_VERSION`;
//!   never the preview scale, the comp, the time or the layer. Half and Full previews and an
//!   export share one entry.
//! - **Two tiers.** A RAM LRU ([`RAM_BYTES`]), then the cache root's `flow` disk kind
//!   (`effectcraft_cachestore`, `Kind::Flow`: `flow::Packed` planes, byte shuffle + LZ4), so an
//!   analysed shot survives a restart; footage only ([`PairId::disk`]: a precomp's frames have no
//!   identity that outlives the session). Without a cache root (headless, the CLI's regression
//!   tier) the RAM tier works alone.
//! - **Every stored field is the packed one** (`unpack(pack(field))`, 1/16 px vectors, u8
//!   confidence): a miss computes, packs and serves what a later hit, in this session or the
//!   next, reads back, so a render never depends on whether its pair was cached (handoff ruling
//!   5). The project stores nothing.
//! - [`get_or_compute`] holds a per-key in-flight lock: parallel export threads compute a pair
//!   once.
//! - **The estimator** ([`Estimator`], [`set_estimator`]): the desktop app registers its GPU
//!   (`effectcraft_gpu::flow`); renders, the GPU compositor and Analyze Motion compute Good fields
//!   through it, and without one on the CPU ([`CpuEstimator`]).
//! - **neural flows** ([`neural`]): GMFlow from the ML worker, computed by a
//!   host-side [`NeuralSource`] (the renderer passes one over its AI frame engine; this crate
//!   never calls the worker), keyed like the other pairs with [`Backend::Neural`] and the flow
//!   model's identity in place of `FlowOpts::hash`, in the same two tiers.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use effectcraft_cachestore::{Codec, FileStore, Kind, Precision};
/// The stable key (re-exported for hosts).
pub use effectcraft_cachestore::{Key, KeyHasher};
use effectcraft_flow::{FLOW_VERSION, FlowField, FlowOpts, FuseOpts, Packed, Prep};
use effectcraft_raster::Image;

pub use crate::flow_retime::Quality;

/// Moves every flow key (a change of what an entry holds; also the disk entries' layout).
pub const KEY_VERSION: u64 = 1;

/// The RAM tier's budget (a 1080p pair: ≈ 54 MB unpacked).
pub const RAM_BYTES: usize = 512 << 20;

/// Where a field was computed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Backend {
    Cpu,
    Gpu,
    /// The ML worker's flow model ([`neural`]).
    Neural,
}

/// What a pair's flow is asked at.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FlowReq {
    pub quality: Quality,
    /// `FlowOpts::hash` (Good) or 0 (Draft; a GPU Draft: `FlowOpts::draft`'s,
    /// [`req_for`]).
    pub opts_hash: u64,
    /// The working size (`flow::working_size` of the source; (0, 0) when unknown: RAM-only pairs).
    pub working: (u32, u32),
}

impl FlowReq {
    /// The request at `quality` for frames of `size` (`None`: unknown).
    pub fn new(quality: Quality, size: Option<(u32, u32)>) -> FlowReq {
        let opts_hash = match quality {
            Quality::Good => FlowOpts::good().hash(),
            Quality::Draft => 0,
            // Without the inputs' keys ([`fused_req`] is what Best is keyed by).
            Quality::Best => FuseOpts::best().hash(),
        };
        let working = size.map_or((0, 0), |(w, h)| effectcraft_flow::working_size(w, h));
        FlowReq { quality, opts_hash, working }
    }

    /// [`FlowReq::new`] with Tracking Prep `prep`: a Good field's options are
    /// `FlowOpts::prepped(prep)` (`Prep::None`: exactly [`FlowReq::new`]'s key); Draft and Best
    /// as [`FlowReq::new`] (Best's own key is [`fused_req_prep`]).
    pub fn prepped(quality: Quality, prep: Prep, size: Option<(u32, u32)>) -> FlowReq {
        let mut r = FlowReq::new(quality, size);
        if quality == Quality::Good {
            r.opts_hash = FlowOpts::prepped(prep).hash();
        }
        r
    }
}

/// A drawing pair: the source and its two frames' identities as given (`a` the earlier drawing).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PairId {
    pub source: u64,
    pub a: u64,
    pub b: u64,
    /// The identities outlive the session (footage): the disk tier may keep the pair.
    pub disk: bool,
}

impl PairId {
    /// The pair's frames in key order (lower identity first) and whether that swaps `a` and `b`:
    /// the field is always computed and stored from the first to the second.
    pub fn ordered(&self) -> (u64, u64, bool) {
        if self.a <= self.b { (self.a, self.b, false) } else { (self.b, self.a, true) }
    }
}

/// The cache key of the flow of drawings `a`, `b` (any order: the lower first) of `source` at
/// `req`, computed on `backend`.
pub fn pair_key(source: u64, a: u64, b: u64, req: &FlowReq, backend: Backend) -> Key {
    let (lo, hi) = (a.min(b), a.max(b));
    let mut h = KeyHasher::new();
    h.write_str("ec.flow.pair");
    h.write_u64(KEY_VERSION);
    h.write_u64(source);
    h.write_u64(lo);
    h.write_u64(hi);
    h.write_u64(match req.quality {
        Quality::Draft => 0,
        Quality::Good => 1,
        Quality::Best => 2,
    });
    h.write_u64(req.opts_hash);
    h.write_u64(u64::from(req.working.0));
    h.write_u64(u64::from(req.working.1));
    h.write_u64(match backend {
        Backend::Cpu => 0,
        Backend::Gpu => 1,
        Backend::Neural => 2,
    });
    h.write_u64(u64::from(FLOW_VERSION));
    h.finish()
}

/// A pair's flow (at the working size, from the pair's first frame to its second in key order)
/// and its scene-cut dissimilarity.
#[derive(Debug)]
pub struct PairFlow {
    pub field: FlowField,
    pub dissimilarity: f32,
}

impl PairFlow {
    fn bytes(&self) -> usize {
        let n = self.field.w * self.field.h;
        n * (2 * 8 + 2 * 4 + 2) + 64
    }
}

// ---------------------------------------------------------------- the estimator

/// Computes Good fields (the GPU in the desktop app, else the CPU).
pub trait Estimator: Send + Sync {
    /// Where a Good field would be computed now (decided before any input is seen).
    fn backend(&self) -> Backend;
    /// The Good field of two working-size frames (one size) and where it was computed; `None`
    /// when it couldn't be.
    fn good(&self, a: &Image, b: &Image) -> Option<(FlowField, Backend)>;
    /// The CPU part of the Good field of `a`, `b` made ahead
    /// ([`effectcraft_flow::seed`]: the structure images and the global-motion seed), on another
    /// thread while the previous pair computes (an in-order run: Analyze Motion). `None`: nothing
    /// to make ahead.
    fn seed(&self, a: &Image, b: &Image) -> Option<effectcraft_flow::Seed> {
        let _ = (a, b);
        None
    }
    /// [`Estimator::good`] with `seed` made by [`Estimator::seed`] from the same
    /// frames: the same field.
    fn good_seeded(&self, a: &Image, b: &Image, seed: Option<effectcraft_flow::Seed>) -> Option<(FlowField, Backend)> {
        let _ = seed;
        self.good(a, b)
    }
    /// Drop what the estimator keeps on its device between pairs (Purge, Free GPU
    /// Memory).
    fn release(&self) {}
    /// Bytes the estimator keeps on its device now (counted as the editor's video
    /// memory in the Hardware Allowance while held).
    fn held_bytes(&self) -> u64 {
        0
    }
    /// Where [`Estimator::fuse`] would run now (part of a Best pair's key).
    fn fuse_backend(&self) -> Backend {
        Backend::Cpu
    }
    /// Quality ▸ Best's fusion of `candidates` (fields on the frames' grid) between
    /// two working-size frames (one size), and where it ran; `None` when it couldn't.
    fn fuse(&self, a: &Image, b: &Image, candidates: &[effectcraft_flow::Candidate]) -> Option<(FlowField, Backend)> {
        effectcraft_flow::fuse(a, b, candidates, &FuseOpts::best()).ok().map(|f| (f, Backend::Cpu))
    }
    /// Where [`Estimator::fuse_with`] would run `opts` now: [`Estimator::fuse_backend`]
    /// for `FuseOpts::best()`, else the CPU (an estimator that only runs Best's default options).
    fn fuse_backend_with(&self, opts: &FuseOpts) -> Backend {
        if *opts == FuseOpts::best() { self.fuse_backend() } else { Backend::Cpu }
    }
    /// [`Estimator::fuse`] with `opts` (Tracking Prep ▸ Lines: the line term,
    /// `FuseOpts::lines`): [`Estimator::fuse`] for `FuseOpts::best()`, else `flow::fuse` on the CPU.
    fn fuse_with(&self, a: &Image, b: &Image, candidates: &[effectcraft_flow::Candidate], opts: &FuseOpts) -> Option<(FlowField, Backend)> {
        if *opts == FuseOpts::best() {
            return self.fuse(a, b, candidates);
        }
        effectcraft_flow::fuse(a, b, candidates, opts).ok().map(|f| (f, Backend::Cpu))
    }
    /// Where [`Estimator::good_with`] would compute `opts` now: this estimator's
    /// [`Estimator::backend`] for `FlowOpts::good()`, else the CPU (an estimator that only runs
    /// the Good options; the GPU estimator overrides it for Tracking Prep).
    fn backend_with(&self, opts: &FlowOpts) -> Backend {
        if *opts == FlowOpts::good() { self.backend() } else { Backend::Cpu }
    }
    /// The field of `opts` (Tracking Prep's structure channels): `good_seeded` for
    /// `FlowOpts::good()`, else `flow::estimate_seeded` on the CPU.
    fn good_with(&self, a: &Image, b: &Image, opts: &FlowOpts, seed: Option<effectcraft_flow::Seed>) -> Option<(FlowField, Backend)> {
        if *opts == FlowOpts::good() {
            return self.good_seeded(a, b, seed);
        }
        effectcraft_flow::estimate_seeded(a, b, opts, seed).ok().map(|f| (f, Backend::Cpu))
    }
    /// [`Estimator::seed`] for `opts` (the seed's structure images are `opts`'s).
    fn seed_with(&self, a: &Image, b: &Image, opts: &FlowOpts) -> Option<effectcraft_flow::Seed> {
        if *opts == FlowOpts::good() { self.seed(a, b) } else { Some(effectcraft_flow::seed(a, b, opts)) }
    }
    /// Where [`Estimator::good_guided`] would compute `opts` now (the CPU unless
    /// the estimator runs guides itself).
    fn backend_guided(&self, opts: &FlowOpts) -> Backend {
        let _ = opts;
        Backend::Cpu
    }
    /// The field of `opts` honouring `guides` (working pixels, from `a` to `b`):
    /// `flow::estimate_guided` on the CPU unless the estimator runs guides itself.
    fn good_guided(
        &self,
        a: &Image,
        b: &Image,
        opts: &FlowOpts,
        seed: Option<effectcraft_flow::Seed>,
        guides: &effectcraft_flow::Guides,
    ) -> Option<(FlowField, Backend)> {
        effectcraft_flow::estimate_guided(a, b, opts, seed, None, guides).ok().map(|f| (f, Backend::Cpu))
    }
    /// The field of `opts` with the segment anchors' field made ahead (`anchors`:
    /// `flow::anchors_of` of the pair's cached cels, on the frames' grid; ignored with matching
    /// off; `None` with it on: made here) and `guides` (empty: none). `flow::estimate_guided` on
    /// the CPU unless the estimator runs anchors itself ([`Estimator::backend_with`] /
    /// [`Estimator::backend_guided`] say where).
    fn good_anchored(
        &self,
        a: &Image,
        b: &Image,
        opts: &FlowOpts,
        seed: Option<effectcraft_flow::Seed>,
        anchors: Option<&FlowField>,
        guides: &effectcraft_flow::Guides,
    ) -> Option<(FlowField, Backend)> {
        effectcraft_flow::estimate_guided(a, b, opts, seed, anchors, guides).ok().map(|f| (f, Backend::Cpu))
    }
    /// `img` blurred along `m` over shutter `o` (`effectcraft_flow::vblur`; the GPU
    /// estimator runs `ofl_vblur`, the same pixels within 1/255).
    fn vblur(&self, img: &Image, m: &effectcraft_flow::Motion, o: &effectcraft_flow::VblurOpts) -> Image {
        effectcraft_flow::vblur(img, m, o)
    }
}

/// The field type an [`Estimator`] returns (for implementors outside the flow crate).
pub type Field = FlowField;

/// `effectcraft_flow::estimate` with `FlowOpts::good()`.
pub struct CpuEstimator;

impl Estimator for CpuEstimator {
    fn backend(&self) -> Backend {
        Backend::Cpu
    }
    fn good(&self, a: &Image, b: &Image) -> Option<(FlowField, Backend)> {
        effectcraft_flow::estimate(a, b, &FlowOpts::good()).ok().map(|f| (f, Backend::Cpu))
    }
    fn seed(&self, a: &Image, b: &Image) -> Option<effectcraft_flow::Seed> {
        Some(effectcraft_flow::seed(a, b, &FlowOpts::good()))
    }
    fn good_seeded(&self, a: &Image, b: &Image, seed: Option<effectcraft_flow::Seed>) -> Option<(FlowField, Backend)> {
        effectcraft_flow::estimate_seeded(a, b, &FlowOpts::good(), seed).ok().map(|f| (f, Backend::Cpu))
    }
}

static ESTIMATOR: Mutex<Option<Arc<dyn Estimator>>> = Mutex::new(None);

/// Register the estimator Good fields are computed with (`None`: the CPU's).
pub fn set_estimator(e: Option<Arc<dyn Estimator>>) {
    *ESTIMATOR.lock().unwrap_or_else(PoisonError::into_inner) = e;
}

/// [`Estimator::release`] of the registered estimator (Purge, Free GPU Memory).
pub fn release() {
    let e = ESTIMATOR.lock().unwrap_or_else(PoisonError::into_inner).clone();
    if let Some(e) = e {
        e.release();
    }
}

/// [`Estimator::held_bytes`] of the registered estimator (0 without one).
pub fn held_bytes() -> u64 {
    let e = ESTIMATOR.lock().unwrap_or_else(PoisonError::into_inner).clone();
    e.map_or(0, |e| e.held_bytes())
}

/// The registered estimator, else the CPU's.
pub fn estimator() -> Arc<dyn Estimator> {
    ESTIMATOR.lock().unwrap_or_else(PoisonError::into_inner).clone().unwrap_or_else(|| Arc::new(CpuEstimator))
}

/// The backend a field at `quality` would be computed on with `est` (Draft: the CPU's block
/// matching, or the estimator's coarse DIS when it runs that on the GPU).
pub fn backend_for(est: &dyn Estimator, quality: Quality) -> Backend {
    backend_for_prep(est, quality, Prep::None)
}

/// [`backend_for`] with Tracking Prep `prep` (a Good field with structure channels
/// the estimator doesn't run: the CPU, [`Estimator::backend_with`]).
pub fn backend_for_prep(est: &dyn Estimator, quality: Quality, prep: Prep) -> Backend {
    match quality {
        Quality::Good => est.backend_with(&FlowOpts::prepped(prep)),
        Quality::Draft => draft_backend(est, prep),
        Quality::Best => est.fuse_backend_with(&FuseOpts::for_prep(prep)), // Lines' line term
    }
}

/// Where Quality ▸ Draft runs with `est`: the GPU when the estimator runs Draft's
/// coarse DIS there (`FlowOpts::draft`), else the CPU's block matching (`flow::estimate_draft`, the
/// Draft every machine had in earlier versions).
pub fn draft_backend(est: &dyn Estimator, prep: Prep) -> Backend {
    if est.backend_with(&FlowOpts::draft(prep)) == Backend::Gpu { Backend::Gpu } else { Backend::Cpu }
}

/// The request and wanted backend of a pair at `quality` with `est` (the frames'
/// `size`, `None`: unknown): [`FlowReq::prepped`] and [`backend_for_prep`], except a GPU Draft,
/// keyed by its DIS options (`FlowOpts::draft(prep).hash()`; the CPU's block Draft keeps 0).
pub fn req_for(est: &dyn Estimator, quality: Quality, prep: Prep, size: Option<(u32, u32)>) -> (FlowReq, Backend) {
    let mut req = FlowReq::prepped(quality, prep, size);
    let want = backend_for_prep(est, quality, prep);
    if quality == Quality::Draft && want == Backend::Gpu {
        req.opts_hash = FlowOpts::draft(prep).hash();
    }
    (req, want)
}

// ---------------------------------------------------------------- the RAM tier

struct Lru {
    map: HashMap<Key, (Arc<PairFlow>, u64)>,
    bytes: usize,
    tick: u64,
    cap: usize,
}

impl Default for Lru {
    fn default() -> Self {
        Lru { map: HashMap::new(), bytes: 0, tick: 0, cap: RAM_CAP.load(Ordering::Relaxed) }
    }
}

impl Lru {
    fn get(&mut self, k: Key) -> Option<Arc<PairFlow>> {
        self.tick += 1;
        let tick = self.tick;
        let e = self.map.get_mut(&k)?;
        e.1 = tick;
        Some(e.0.clone())
    }

    #[cfg(test)]
    fn insert(&mut self, k: Key, v: Arc<PairFlow>) {
        let _ = self.insert_evicting(k, v);
    }

    fn insert_evicting(&mut self, k: Key, v: Arc<PairFlow>) -> Vec<(Key, Arc<PairFlow>)> {
        self.tick += 1;
        if let Some((old, _)) = self.map.insert(k, (v.clone(), self.tick)) {
            self.bytes = self.bytes.saturating_sub(old.bytes());
        }
        self.bytes += v.bytes();
        let mut evicted = Vec::new();
        while self.bytes > self.cap && self.map.len() > 1 {
            let Some(oldest) = self.map.iter().filter(|(key, _)| **key != k).min_by_key(|(_, (_, t))| *t).map(|(key, _)| *key) else { break };
            if let Some((gone, _)) = self.map.remove(&oldest) {
                self.bytes = self.bytes.saturating_sub(gone.bytes());
                evicted.push((oldest, gone));
            }
        }
        evicted
    }
}

fn packed_bytes(p: &Packed) -> usize {
    p.w.saturating_mul(p.h).saturating_mul(11).saturating_add(64)
}

struct PackedEntry {
    packed: Packed,
    dissimilarity: f32,
    tick: u64,
    bytes: usize,
}

#[derive(Default)]
struct PackedLru {
    map: HashMap<Key, PackedEntry>,
    bytes: usize,
    tick: u64,
}

impl PackedLru {
    fn remove(&mut self, k: Key) -> Option<PackedEntry> {
        let gone = self.map.remove(&k)?;
        self.bytes = self.bytes.saturating_sub(gone.bytes);
        Some(gone)
    }

    fn insert(&mut self, k: Key, pf: &PairFlow) {
        self.tick += 1;
        let packed = pf.field.pack();
        let bytes = packed_bytes(&packed);
        if let Some(old) = self.map.insert(k, PackedEntry { packed, dissimilarity: pf.dissimilarity, tick: self.tick, bytes }) {
            self.bytes = self.bytes.saturating_sub(old.bytes);
        }
        self.bytes += bytes;
    }

    fn evict_oldest(&mut self) -> bool {
        let Some(oldest) = self.map.iter().min_by_key(|(_, e)| e.tick).map(|(k, _)| *k) else {
            return false;
        };
        self.remove(oldest).is_some()
    }
}

/// Two-tier RAM cache: unpacked `Arc<PairFlow>` hot tier (~1/3 of `cap`) plus quantized [`Packed`]
/// tier (11 B/px instead of 26 B/px) inside the total [`cap`] budget so more pairs stay in RAM
/// before falling back to disk or recomputation.
struct RamCache {
    hot: Lru,
    packed: PackedLru,
    cap: usize,
}

impl Default for RamCache {
    fn default() -> Self {
        let cap = RAM_CAP.load(Ordering::Relaxed);
        RamCache { hot: Lru { cap: cap / 3, ..Lru::default() }, packed: PackedLru::default(), cap }
    }
}

impl RamCache {
    fn set_cap(&mut self, cap: usize) {
        self.cap = cap;
        self.hot.cap = cap / 3;
    }

    fn trim(&mut self) {
        while self.hot.bytes + self.packed.bytes > self.cap && self.packed.evict_oldest() {}
    }

    fn get(&mut self, k: Key) -> Option<Arc<PairFlow>> {
        if let Some(v) = self.hot.get(k) {
            return Some(v);
        }
        let entry = self.packed.remove(k)?;
        let pf = Arc::new(PairFlow { field: entry.packed.unpack(), dissimilarity: entry.dissimilarity });
        self.insert_hot_only(k, pf.clone());
        Some(pf)
    }

    fn insert_hot_only(&mut self, k: Key, v: Arc<PairFlow>) {
        for (ek, ev) in self.hot.insert_evicting(k, v) {
            if ek != k && packed_bytes_for(&ev) + self.hot.bytes <= self.cap {
                self.packed.insert(ek, &ev);
            }
        }
        self.trim();
    }

    fn insert(&mut self, k: Key, v: Arc<PairFlow>) {
        self.packed.remove(k);
        self.insert_hot_only(k, v);
    }
}

fn packed_bytes_for(pf: &PairFlow) -> usize {
    pf.field.w.saturating_mul(pf.field.h).saturating_mul(11).saturating_add(64)
}

fn ram() -> &'static Mutex<RamCache> {
    static C: OnceLock<Mutex<RamCache>> = OnceLock::new();
    C.get_or_init(Default::default)
}

/// The RAM tier's budget ([`RAM_BYTES`] until set; [`set_ram_bytes`]).
static RAM_CAP: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(RAM_BYTES);

/// The RAM tier's budget from now on (the editor scales [`RAM_BYTES`] with the
/// machine's RAM under 16 GB); what is over goes at the next insert.
pub fn set_ram_bytes(bytes: usize) {
    RAM_CAP.store(bytes, Ordering::Relaxed);
    ram().lock().unwrap_or_else(PoisonError::into_inner).set_cap(bytes);
}

/// The RAM tier's budget now ([`set_ram_bytes`]).
pub fn ram_bytes() -> usize {
    RAM_CAP.load(Ordering::Relaxed)
}

/// Drop every flow kept in RAM (Edit ▸ Purge; the disk tier stays).
pub fn purge() {
    *ram().lock().unwrap_or_else(PoisonError::into_inner) = RamCache::default();
    GENERATION.fetch_add(1, Ordering::SeqCst);
}

static COMPUTED: AtomicU64 = AtomicU64::new(0);

/// Fields [`get_or_compute`] computed so far in this process (tests and Analyze Motion count
/// them).
pub fn computed() -> u64 {
    COMPUTED.load(Ordering::SeqCst)
}

/// Bumped whenever a flow is stored or the cache is purged: a draft, which
/// only looks flows up (a miss cross-fades), shows something else afterwards, so the renderer's
/// draft cache keys of Flow Retime layers fold it in.
static GENERATION: AtomicU64 = AtomicU64::new(0);

/// See [`GENERATION`].
pub fn generation() -> u64 {
    GENERATION.load(Ordering::SeqCst)
}

// ---------------------------------------------------------------- the disk tier

/// Tests hand in a store on a temp root instead of the process-wide one.
#[cfg(test)]
pub(crate) static TEST_DISK: Mutex<Option<Arc<FileStore>>> = Mutex::new(None);

/// The `flow` store under the cache root (none without a root).
fn disk_store() -> Option<Arc<FileStore>> {
    #[cfg(test)]
    if let Some(s) = TEST_DISK.lock().unwrap_or_else(PoisonError::into_inner).clone() {
        return Some(s);
    }
    effectcraft_cachestore::store(Kind::Flow)
}

/// The largest side a stored field may claim (the working size's bound, with room).
const MAX_SIDE: usize = 8192;

/// A disk entry: [`KEY_VERSION`], width, height (u32 LE), the dissimilarity (f32 LE), then the
/// packed planes: fw, bw (i16 LE pairs), conf, conf_bw, occ (u8).
fn encode(pf: &PairFlow) -> Vec<u8> {
    let p = pf.field.pack();
    let n = p.w * p.h;
    let mut v = Vec::with_capacity(16 + n * 11);
    v.extend_from_slice(&(KEY_VERSION as u32).to_le_bytes());
    v.extend_from_slice(&(p.w as u32).to_le_bytes());
    v.extend_from_slice(&(p.h as u32).to_le_bytes());
    v.extend_from_slice(&pf.dissimilarity.to_le_bytes());
    for q in p.fw.iter().chain(&p.bw) {
        v.extend_from_slice(&q[0].to_le_bytes());
        v.extend_from_slice(&q[1].to_le_bytes());
    }
    v.extend_from_slice(&p.conf);
    v.extend_from_slice(&p.conf_bw);
    v.extend_from_slice(&p.occ);
    v
}

/// [`encode`]'s bytes read back (`None`: another layout or a size that doesn't match).
fn decode(raw: &[u8]) -> Option<PairFlow> {
    let word = |i: usize| raw.get(i..i + 4).and_then(|b| b.try_into().ok()).map(u32::from_le_bytes);
    if u64::from(word(0)?) != KEY_VERSION {
        return None;
    }
    let (w, h) = (word(4)? as usize, word(8)? as usize);
    let dissimilarity = f32::from_bits(word(12)?);
    if w == 0 || h == 0 || w > MAX_SIDE || h > MAX_SIDE {
        return None;
    }
    let n = w * h;
    if raw.len() != 16 + n * 11 {
        return None;
    }
    let vecs = raw.get(16..16 + 8 * n)?;
    let pairs: Vec<[i16; 2]> = vecs.as_chunks::<4>().0.iter().map(|c| [i16::from_le_bytes([c[0], c[1]]), i16::from_le_bytes([c[2], c[3]])]).collect();
    let (fw, bw) = pairs.split_at(n);
    let rest = raw.get(16 + 8 * n..)?;
    let packed = Packed {
        w,
        h,
        fw: fw.to_vec(),
        bw: bw.to_vec(),
        conf: rest.get(..n)?.to_vec(),
        conf_bw: rest.get(n..2 * n)?.to_vec(),
        occ: rest.get(2 * n..3 * n)?.to_vec(),
    };
    Some(PairFlow { field: packed.unpack(), dissimilarity })
}

/// A small record beside the flows in the disk tier (`crate::flow_warp`'s warp
/// scores): stored as is under `key`. Nothing without a cache root.
pub fn put_record(key: Key, bytes: &[u8]) {
    if let Some(s) = disk_store() {
        s.put(key, Codec::RAW, bytes);
    }
}

/// [`put_record`]'s bytes under `key`.
pub fn get_record(key: Key) -> Option<Vec<u8>> {
    disk_store()?.get(key)
}

// ---------------------------------------------------------------- lookups

/// The flow under `key`: RAM, then (`disk`) the disk tier (then kept in RAM).
pub fn lookup(key: Key, disk: bool) -> Option<Arc<PairFlow>> {
    if let Some(hit) = ram().lock().unwrap_or_else(PoisonError::into_inner).get(key) {
        return Some(hit);
    }
    if !disk {
        return None;
    }
    let pf = Arc::new(decode(&disk_store()?.get(key)?)?);
    ram().lock().unwrap_or_else(PoisonError::into_inner).insert(key, pf.clone());
    Some(pf)
}

/// Keep `pf` under `key` (RAM, and the disk tier with `disk`) as its packed form; returns what a
/// lookup serves.
pub fn insert(key: Key, pf: PairFlow, disk: bool) -> Arc<PairFlow> {
    let stored = PairFlow { field: pf.field.pack().unpack(), dissimilarity: pf.dissimilarity };
    if disk && let Some(s) = disk_store() {
        s.put(key, Codec::for_precision(Precision::I16), &encode(&stored));
    }
    let stored = Arc::new(stored);
    ram().lock().unwrap_or_else(PoisonError::into_inner).insert(key, stored.clone());
    GENERATION.fetch_add(1, Ordering::SeqCst);
    stored
}

/// [`get_or_compute`]'s store: `pf` under `at` (the backend it came from)
/// and, when that isn't `want`, in RAM under `want` too; unless `want` already holds a flow (a
/// duplicate computation without the gate finished first): then that one, so one key never
/// serves two results (a GPU fallback or a neural model can differ between two runs).
fn insert_first(want: Key, at: Key, pf: PairFlow, disk: bool) -> Arc<PairFlow> {
    let stored = Arc::new(PairFlow { field: pf.field.pack().unpack(), dissimilarity: pf.dissimilarity });
    {
        let mut ram = ram().lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(first) = ram.get(want) {
            return first;
        }
        ram.insert(at, stored.clone());
        if at != want {
            ram.insert(want, stored.clone());
        }
    }
    if disk && let Some(s) = disk_store() {
        s.put(at, Codec::for_precision(Precision::I16), &encode(&stored));
    }
    GENERATION.fetch_add(1, Ordering::SeqCst);
    stored
}

thread_local! {
    /// The pairs whose in-flight gate this thread holds (see [`get_or_compute`]).
    static GATES_HELD: std::cell::RefCell<Vec<Key>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Marks a pair's gate as held by this thread while it lives (as depth_lib's
/// `PassHeld`).
struct GateHeld(Key);

impl GateHeld {
    fn new(k: Key) -> GateHeld {
        GATES_HELD.with(|h| h.borrow_mut().push(k));
        GateHeld(k)
    }

    fn here(k: Key) -> bool {
        GATES_HELD.with(|h| h.borrow().contains(&k))
    }

    fn any() -> bool {
        GATES_HELD.with(|h| !h.borrow().is_empty())
    }
}

impl Drop for GateHeld {
    fn drop(&mut self) {
        GATES_HELD.with(|h| {
            let mut h = h.borrow_mut();
            if let Some(i) = h.iter().rposition(|k| *k == self.0) {
                h.remove(i);
            }
        });
    }
}

/// How long a rayon worker waits for a busy in-flight gate ([`gate_turn`]).
const GATE_PATIENCE: std::time::Duration = std::time::Duration::from_secs(3);

/// The turn at the in-flight `gate` of a pair ([`get_or_compute`],
/// `flow_warp::analyse`) for a thread that holds no gate (the [`GateHeld`] covers those):
/// outside rayon, wait for it; a rayon worker waits at most [`GATE_PATIENCE`] and then goes on
/// without it (`None`: the caller computes the pair itself, the lesser evil). A worker waiting in
/// its own parallel work runs queued jobs: it took a part of the gate holder's work (converting
/// a precomp's frame) and, waiting inside that, another frame's render that asked for the same
/// pair. Waiting for the gate there waited on its own stack: an export froze, its CPU idle.
pub(crate) fn gate_turn(gate: &Mutex<()>) -> Option<std::sync::MutexGuard<'_, ()>> {
    if rayon::current_thread_index().is_none() {
        return Some(gate.lock().unwrap_or_else(PoisonError::into_inner));
    }
    let t0 = std::time::Instant::now();
    loop {
        match gate.try_lock() {
            Ok(g) => return Some(g),
            Err(std::sync::TryLockError::Poisoned(p)) => return Some(p.into_inner()),
            Err(std::sync::TryLockError::WouldBlock) if t0.elapsed() >= GATE_PATIENCE => return None,
            Err(std::sync::TryLockError::WouldBlock) => std::thread::sleep(std::time::Duration::from_millis(2)),
        }
    }
}

/// The flow of `pair` at `req`, wanted from `want` (the estimator's [`Backend`] now): cached,
/// else `compute` (with the pair's frames in key order) gives it and where it was computed, and
/// it is stored under that backend. A result from another backend than wanted (a GPU that fell
/// back) is also kept in RAM under the wanted key, so the pair isn't computed again this session.
/// One computation per key at a time.
pub fn get_or_compute(pair: &PairId, req: &FlowReq, want: Backend, compute: impl FnOnce() -> Option<(PairFlow, Backend)>) -> Option<Arc<PairFlow>> {
    let key = pair_key(pair.source, pair.a, pair.b, req, want);
    if let Some(hit) = lookup(key, pair.disk) {
        return Some(hit);
    }
    static IN_FLIGHT: OnceLock<Mutex<HashMap<Key, Arc<Mutex<()>>>>> = OnceLock::new();
    let flights = IN_FLIGHT.get_or_init(Default::default);
    let gate = flights.lock().unwrap_or_else(PoisonError::into_inner).entry(key).or_default().clone();
    let result = {
        // A thread that holds a gate never waits for one: a rayon worker waiting
        // inside `compute` runs other queued renders, and one asking for this pair (or, with two
        // workers, each for the other's) would lock a gate its own stack holds. It computes
        // without the gate instead (a duplicate computation is the lesser evil).
        let turn = if GateHeld::here(key) {
            None
        } else if GateHeld::any() {
            match gate.try_lock() {
                Ok(g) => Some(g),
                Err(std::sync::TryLockError::Poisoned(p)) => Some(p.into_inner()),
                Err(std::sync::TryLockError::WouldBlock) => None,
            }
        } else {
            gate_turn(&gate)
        };
        let _held = turn.is_some().then(|| GateHeld::new(key));
        match lookup(key, pair.disk) {
            Some(hit) => Some(hit),
            None => compute().map(|(pf, got)| {
                COMPUTED.fetch_add(1, Ordering::SeqCst);
                insert_first(key, pair_key(pair.source, pair.a, pair.b, req, got), pf, pair.disk)
            }),
        }
    };
    let mut f = flights.lock().unwrap_or_else(PoisonError::into_inner);
    if f.get(&key).is_some_and(|g| Arc::ptr_eq(g, &gate)) && Arc::strong_count(&gate) <= 2 {
        f.remove(&key);
    }
    result
}

// ---------------------------------------------------------------- neural flows

/// What computes neural flows: a host-side caller over the ML worker's `flow` (the renderer's
/// over its AI frame engine).
pub trait NeuralSource {
    /// The flow model's identity (its registry id and its files' stamp): part of the key. `None`:
    /// no flow model here, so no neural flow.
    fn identity(&self) -> Option<u64>;
    /// The flow from `a` to `b` (two frames of one size) on their grid, vectors in their pixels;
    /// `None` when it couldn't be computed. `drawings`: the (virtual) drawings the
    /// frames are, in the same order (an `interp` of the pair asks with the same frames' ids).
    fn flow(&self, drawings: [i64; 2], a: &Image, b: &Image) -> Option<FlowField>;
}

/// The smallest short side (px) of a working-size pair Best fuses the neural flow
/// of: GMFlow on a 360 × 216 crop panned 6 px gave mostly noise (warping by it was worse than no
/// flow), the same content at 1080 × 648 was within 0.8 px. What an AI frame engine reports as
/// [`crate::EffectHost::neural_min_side`] when its flow model is this good.
pub const NEURAL_MIN_SIDE: u32 = 540;

/// The request a neural flow is keyed under: Good, the flow model's identity in place of
/// `FlowOpts::hash`, the working size.
pub fn neural_req(model: u64, size: Option<(u32, u32)>) -> FlowReq {
    FlowReq { quality: Quality::Good, opts_hash: model, working: size.map_or((0, 0), |(w, h)| effectcraft_flow::working_size(w, h)) }
}

/// The neural flow of drawings `a`, `b` of `src` (whether it runs from `b` to `a`, as
/// `flow_retime::classic::pair_flow` says): cached under [`Backend::Neural`], else `caller` measures
/// it on the working-size frames and it is stored. `None`: no flow model (`caller.identity()`),
/// no source pixels, frames of different sizes, or a failed request (asked again next time).
pub fn neural(caller: &dyn NeuralSource, src: &dyn crate::flow_retime::classic::PairFrames, a: i64, b: i64) -> Option<(Arc<PairFlow>, bool)> {
    let model = caller.identity()?;
    let (pair, size) = src.pair(a, b);
    let (_, _, swapped) = pair.ordered();
    let (first, second) = if swapped { (b, a) } else { (a, b) };
    let key_size = if pair.disk { src.preview_size().or(size) } else { src.preview_size() };
    let req = neural_req(model, key_size);
    if src.cancelled() {
        return None;
    }
    let pf = get_or_compute(&pair, &req, Backend::Neural, || {
        if src.cancelled() {
            return None;
        }
        let (pa, pb) = (src.pixels(first)?, src.pixels(second)?);
        if (pa.width, pa.height) != (pb.width, pb.height) || pa.width == 0 || pa.height == 0 {
            return None;
        }
        let wa = effectcraft_flow::to_working(&pa, pa.width, pa.height);
        let wb = effectcraft_flow::to_working(&pb, pb.width, pb.height);
        drop((pa, pb));
        if src.cancelled() {
            return None;
        }
        let field = caller.flow([first, second], &wa, &wb)?;
        if (field.w, field.h) != (wa.width as usize, wa.height as usize) {
            return None;
        }
        let cuts = |i: &Image| effectcraft_raster::cuts::signature(i);
        let dissimilarity = effectcraft_raster::cuts::dissimilarity(&cuts(&wa), &cuts(&wb));
        Some((PairFlow { field, dissimilarity }, Backend::Neural))
    })?;
    Some((pf, swapped))
}

// ---------------------------------------------------------------- fused flows

/// The request a Best (fused) pair is keyed under: every input's key folded into
/// `opts_hash` (`FuseOpts::best`, the Good field's options and backend, the flow model's
/// identity), the working size.
pub fn fused_req(model: u64, good: Backend, size: Option<(u32, u32)>) -> FlowReq {
    fused_req_prep(model, good, Prep::None, size)
}

/// [`fused_req`] whose Good input has Tracking Prep `prep` (`Prep::None`: the same
/// key).
pub fn fused_req_prep(model: u64, good: Backend, prep: Prep, size: Option<(u32, u32)>) -> FlowReq {
    let mut h = KeyHasher::new();
    h.write_str("ec.flow.fused");
    h.write_u64(FuseOpts::for_prep(prep).hash()); // Lines: the line term (None: best())
    h.write_u64(FlowOpts::prepped(prep).hash());
    h.write_u64(model);
    h.write_u64(match good {
        Backend::Cpu => 0,
        Backend::Gpu => 1,
        Backend::Neural => 2,
    });
    let k = h.finish().0;
    let working = size.map_or((0, 0), |(w, h)| effectcraft_flow::working_size(w, h));
    FlowReq { quality: Quality::Best, opts_hash: (k as u64) ^ ((k >> 64) as u64), working }
}

#[cfg(test)]
#[path = "flow_lib_tests.rs"]
pub(crate) mod tests;
