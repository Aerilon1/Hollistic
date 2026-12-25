//! Flow Retime's drawings analysis.
//!
//! Flow Retime interpolates between drawings: with Drawings ▸ Auto / On 2's / 3's / 4's it keeps
//! one source frame per drawing and makes the in-betweens between the kept ones. The kept list
//! ([`Drawings`]) is **derived data**: a pure function of the instance's settings, the layer's
//! timing and the file, cached here under a key of all of them ([`Plan::key`]) and never written
//! into the project, so undo stays one step and an export never depends on a background job.
//!
//! - [`plan`]: what an instance needs, from the project alone (no decoding): the file, the
//!   analysis range (the source frames the layer shows at its in and out points and at every
//!   Time Remap key, widened by the cadence window, clamped to the file; the whole file in Speed /
//!   Source Frame), the settings and the key. Every frame, a precomp → no analysis; footage with
//!   a Remove Dead Frames map → `FromFootage` (its frames are drawings already).
//! - [`thumbs`]: 8-bit 224² luma thumbnails of the file frames in a range: a RAM LRU (512 MB),
//!   then the `cachestore` `thumbs` kind (keyed by the file's identity, the frame and the side;
//!   U8 + LZ4), else decoded (the original file, never the proxy: the viewer and an export see
//!   the same list).
//! - [`analyse`]: thumbs → `dedup::diff_u8` (inside the Follow box, read where each source frame
//!   first shows; or weighted by the Follow matte's alpha thumbs, [`matte_thumbs`])
//!   → `cadence::kept_with`; and the shot events on the same thumbs
//!   (`effectcraft_flow::events::detect`, [`Drawings::events`]); with Drawings ▸
//!   Per region, the regions of each shot (`effectcraft_flow::regions::find`, Follow's area as the
//!   subject: [`Drawings::regions`]). Results go to a RAM map and the `drawings` kind (JSON).
//! - The renderer's host ([`host_state`]): a hit is `Ready`; a miss queues a request and renders
//!   `Pending` (like Every frame), except in a final render (no frame job: an export, the CLI),
//!   which analyses right there. [`state_hash`] goes into the layer, comp-content and viewer keys
//!   so a pending frame is never served as a ready one; [`epoch`] moves when an analysis lands.
//! - The engine's `layer.flowRetimeAnalyse` runs the queued requests ([`take_requests`],
//!   [`ensure`]) as a background job that edits nothing; the Render Queue runs [`prepare`] before
//!   the first frame.

use std::cell::Cell;
use std::collections::{BTreeSet, HashMap};
use std::hash::{Hash, Hasher};
use std::ops::RangeInclusive;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, LazyLock, Mutex, MutexGuard, PoisonError};

use effectcraft_cachestore::{Codec, FileStore, Key, KeyHasher, Kind, Precision};
use effectcraft_effects::flow_retime::{self, Drawings, DrawingsMode, DrawingsSettings, DrawingsState, Follow, ID, TimeMode};
use effectcraft_project::{Comp, FieldOrder, Footage, FootageKind, ItemId, ItemKind, Layer, LayerId, LayerSource, Project, PropGroup, Uid};
use effectcraft_raster::cadence;
use effectcraft_raster::dedup::{self, SIDE, ThumbU8};
use effectcraft_time::Tick;

use crate::{EvalCtx, FootageSource, RenderOpts, Renderer};

/// Part of every key: bump it when the analysis changes what it finds (2: the
/// lists carry the shot events; 3: and Per region's regions).
pub const ANALYSIS_VERSION: u64 = 3;
/// Part of the thumb and matte thumb keys (the thumbs didn't change with the
/// events: [`ANALYSIS_VERSION`] 1's are still good).
const THUMB_VERSION: u64 = 1;
/// The RAM thumbnail cache's size.
pub const RAM_THUMB_BYTES: usize = 512 * 1024 * 1024;
/// Source frames the analysis range reaches past what the layer shows (the cadence window).
const WIDEN: i64 = cadence::CADENCE_WINDOW as i64;
/// Kept lists remembered in RAM (a few KB each).
const MAX_LISTS: usize = 4096;
/// Requests waiting for the background job, at most.
const MAX_REQUESTS: usize = 256;
/// What an analysis cancelled by its caller returns.
pub const CANCELLED: &str = "cancelled";

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

// ---------------------------------------------------------------- thumbnails

/// A least-recently-used map of thumbs (or lists), capped by `cap` units (bytes or entries).
struct Lru<T> {
    map: HashMap<u128, (Arc<T>, u64)>,
    used: usize,
    clock: u64,
}

impl<T> Lru<T> {
    fn new() -> Lru<T> {
        Lru { map: HashMap::new(), used: 0, clock: 0 }
    }
    fn get(&mut self, k: u128) -> Option<Arc<T>> {
        self.clock += 1;
        let now = self.clock;
        let e = self.map.get_mut(&k)?;
        e.1 = now;
        Some(e.0.clone())
    }
    /// Insert `v` (`size` units); past `cap` the least recently used go, down to 90 %.
    fn insert(&mut self, k: u128, v: Arc<T>, size: impl Fn(&T) -> usize, cap: usize) {
        self.clock += 1;
        self.used += size(&v);
        if let Some((old, _)) = self.map.insert(k, (v, self.clock)) {
            self.used = self.used.saturating_sub(size(&old));
        }
        if self.used > cap {
            let mut ages: Vec<(u64, u128)> = self.map.iter().map(|(k, (_, t))| (*t, *k)).collect();
            ages.sort_unstable();
            for (_, k) in ages {
                if self.used <= cap / 10 * 9 {
                    break;
                }
                if let Some((v, _)) = self.map.remove(&k) {
                    self.used = self.used.saturating_sub(size(&v));
                }
            }
        }
    }
    #[cfg(test)]
    fn remove(&mut self, k: u128, size: impl Fn(&T) -> usize) {
        if let Some((v, _)) = self.map.remove(&k) {
            self.used = self.used.saturating_sub(size(&v));
        }
    }
}

static THUMBS: LazyLock<Mutex<Lru<ThumbU8>>> = LazyLock::new(|| Mutex::new(Lru::new()));

fn thumb_bytes(t: &ThumbU8) -> usize {
    t.luma.len()
}

/// The disk key of file frame `frame` of the file `source` identifies.
fn thumb_key(source: u64, frame: i64) -> Key {
    let mut h = KeyHasher::new();
    h.write_str("ec.flow.thumb");
    h.write_u64(THUMB_VERSION);
    h.write_u64(source);
    h.write_u64(frame as u64);
    h.write_u64(SIDE as u64);
    h.finish()
}

/// The file frame virtual frame `k` of `f` shows (no duplicate-frame map here: the loops).
fn file_frame(f: &Footage, k: i64) -> i64 {
    let n = crate::ai_fx_host::file_frames(f).max(1);
    if f.loop_count > 1 && k >= 0 { k % n } else { k.clamp(0, n - 1) }
}

/// Virtual frames of `f` without a duplicate-frame map: its frames times its loops.
fn virtual_frames(f: &Footage) -> i64 {
    crate::ai_fx_host::file_frames(f).saturating_mul(i64::from(f.loop_count.max(1)))
}

/// Where [`thumbs`] found the thumbs (the tests read it; a second run decodes nothing).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ThumbStats {
    pub decoded: usize,
    pub ram: usize,
    pub disk: usize,
    /// Frames that couldn't be decoded (they count as held).
    pub missing: usize,
}

/// The thumbs of footage `f` (item `item`, the file `source` identifies) at virtual frames
/// `frames`: RAM, then the `thumbs` disk kind, else decoded; `None` for a frame that can't be
/// decoded. `progress(done, total)` returning false cancels ([`CANCELLED`]).
pub fn thumbs(
    footage: &dyn FootageSource,
    item: ItemId,
    f: &Footage,
    source: u64,
    frames: RangeInclusive<i64>,
    progress: &dyn Fn(u64, u64) -> bool,
) -> Result<(Vec<Option<Arc<ThumbU8>>>, ThumbStats), String> {
    let disk = effectcraft_cachestore::store(Kind::Thumbs);
    thumbs_in(disk.as_deref(), footage, item, f, source, frames, progress)
}

/// [`thumbs`] with the disk store `disk` (none: RAM only, as a headless session).
pub fn thumbs_in(
    disk: Option<&FileStore>,
    footage: &dyn FootageSource,
    item: ItemId,
    f: &Footage,
    source: u64,
    frames: RangeInclusive<i64>,
    progress: &dyn Fn(u64, u64) -> bool,
) -> Result<(Vec<Option<Arc<ThumbU8>>>, ThumbStats), String> {
    let total = u64::try_from(frames.end().saturating_sub(*frames.start()).saturating_add(1)).unwrap_or(0);
    let mut out = Vec::with_capacity(usize::try_from(total).unwrap_or(0).min(1 << 20));
    let mut stats = ThumbStats::default();
    for (n, k) in frames.enumerate() {
        let ff = file_frame(f, k);
        let key = thumb_key(source, ff);
        let ram = lock(&THUMBS).get(key.0);
        let t = match ram {
            Some(t) => {
                stats.ram += 1;
                Some(t)
            }
            None => match disk.and_then(|s| s.get(key)).filter(|raw| raw.len() == SIDE * SIDE) {
                Some(luma) => {
                    stats.disk += 1;
                    let t = Arc::new(ThumbU8 { luma });
                    lock(&THUMBS).insert(key.0, t.clone(), thumb_bytes, RAM_THUMB_BYTES);
                    Some(t)
                }
                None => match footage.frame(item, f, f.frame_rate.tick_of(ff)) {
                    Some(img) => {
                        stats.decoded += 1;
                        let t = Arc::new(dedup::thumb_u8(&img));
                        if let Some(s) = disk {
                            s.put(key, Codec::for_precision(Precision::U8), &t.luma);
                        }
                        lock(&THUMBS).insert(key.0, t.clone(), thumb_bytes, RAM_THUMB_BYTES);
                        Some(t)
                    }
                    None => {
                        stats.missing += 1;
                        None
                    }
                },
            },
        };
        out.push(t);
        if n % 8 == 7 && !progress(n as u64 + 1, total) {
            return Err(CANCELLED.to_string());
        }
    }
    Ok((out, stats))
}

/// Test helper — forget the RAM thumbs of the file `source` at virtual frames `frames`
/// (to read them back from a disk store).
#[cfg(test)]
pub(crate) fn forget_thumbs(f: &Footage, source: u64, frames: RangeInclusive<i64>) {
    let mut ram = lock(&THUMBS);
    for k in frames {
        ram.remove(thumb_key(source, file_frame(f, k)).0, thumb_bytes);
    }
}

// ---------------------------------------------------------------- the kept lists

static LISTS: LazyLock<Mutex<Lru<Drawings>>> = LazyLock::new(|| Mutex::new(Lru::new()));
/// Keys whose analysis failed, with why (not queued again; a final render tries again).
static FAILED: LazyLock<Mutex<HashMap<u128, String>>> = LazyLock::new(|| Mutex::new(HashMap::new()));
static QUEUE: Mutex<Vec<Request>> = Mutex::new(Vec::new());
static EPOCH: AtomicU64 = AtomicU64::new(0);

thread_local! {
    /// Kept lists found in a cache by [`host_state`] on this thread (tests).
    static HITS: Cell<u64> = const { Cell::new(0) };
    /// Analyses run on this thread (tests).
    static ANALYSES: Cell<u64> = const { Cell::new(0) };
    /// Matte frames rendered on this thread (tests).
    static MATTES: Cell<u64> = const { Cell::new(0) };
    /// Analyses running on this thread (a matte layer that itself needs one).
    static NESTING: Cell<u32> = const { Cell::new(0) };
}

/// Matte thumbs rendered on this thread (not found in a cache): what the tests count.
pub fn matte_renders() -> u64 {
    MATTES.with(Cell::get)
}

/// Analyses that run inside another (a Follow matte whose own render needs a list)
/// stop here: a cycle of mattes never recurses without end.
const MAX_NESTING: u32 = 3;

/// (cache hits of the host, analyses run) on this thread: what the tests count.
pub fn counters() -> (u64, u64) {
    (HITS.with(Cell::get), ANALYSES.with(Cell::get))
}

/// Moves each time an analysis lands: the viewer re-reads its content keys
/// (`flow_retime_ui::watch` bumps the session).
pub fn epoch() -> u64 {
    EPOCH.load(Ordering::Relaxed)
}

/// An analysis the renderer asked for (a pending instance).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Request {
    pub comp: ItemId,
    pub layer: LayerId,
    /// The Flow Retime instance's uid.
    pub effect: Uid,
    key: u128,
}

/// The queued requests, emptied.
pub fn take_requests() -> Vec<Request> {
    std::mem::take(&mut *lock(&QUEUE))
}

/// Requests are waiting for the background job.
pub fn has_requests() -> bool {
    !lock(&QUEUE).is_empty()
}

fn request(r: Request) {
    if lock(&FAILED).contains_key(&r.key) {
        return;
    }
    let mut q = lock(&QUEUE);
    if q.len() < MAX_REQUESTS && !q.iter().any(|o| o.key == r.key) {
        q.push(r);
    }
}

/// The kept list under `key`: RAM, then the `drawings` disk kind (then kept in RAM, so the frame
/// keyed by [`state_hash`] renders what the key says).
fn lookup(key: Key, disk: Option<&FileStore>) -> Option<Arc<Drawings>> {
    if let Some(d) = lock(&LISTS).get(key.0) {
        return Some(d);
    }
    let d = Arc::new(Drawings::from_json(&disk?.get(key)?)?);
    lock(&LISTS).insert(key.0, d.clone(), |_| 1, MAX_LISTS);
    Some(d)
}

/// Keep `d` under `key` (RAM and disk) and move the epoch.
fn remember(key: Key, d: Drawings, disk: Option<&FileStore>) -> Arc<Drawings> {
    let d = Arc::new(d);
    lock(&LISTS).insert(key.0, d.clone(), |_| 1, MAX_LISTS);
    if let Some(s) = disk {
        s.put(key, Codec::for_precision(Precision::Json), &d.to_json());
    }
    lock(&FAILED).remove(&key.0);
    EPOCH.fetch_add(1, Ordering::Relaxed);
    crate::key_memo::forget(); // Keys that fold this list's readiness change
    d
}

fn fail(key: Key, why: &str) {
    lock(&FAILED).insert(key.0, why.to_string());
}

// ---------------------------------------------------------------- one analysis per key

/// The keys being analysed now with the thread doing it, and the key each waiting thread waits
/// for.
#[derive(Default)]
struct Inflight {
    owners: HashMap<u128, std::thread::ThreadId>,
    waiting: HashMap<std::thread::ThreadId, u128>,
}

impl Inflight {
    /// Whether `me` waiting for a key `owner` runs would close a cycle: `owner` (or a thread it
    /// waits for, and so on) is itself waiting for a key `me` runs (two Follow mattes that need
    /// each other's lists on two threads). Such a thread analyses the key itself instead; the
    /// nesting guard of `analyse` ends the cycle with its error, as on one thread.
    fn would_deadlock(&self, owner: std::thread::ThreadId, me: std::thread::ThreadId) -> bool {
        let mut t = owner;
        for _ in 0..64 {
            let Some(next) = self.waiting.get(&t).and_then(|k| self.owners.get(k)).copied() else { return false };
            if next == me {
                return true;
            }
            t = next;
        }
        false
    }
}

/// The keys being analysed now, with the thread doing it; a thread that needs one of them waits
/// for the list instead of running a second analysis (frame renders run in parallel in an export).
static INFLIGHT: LazyLock<(Mutex<Inflight>, Condvar)> = LazyLock::new(|| (Mutex::new(Inflight::default()), Condvar::new()));

/// Ownership of a key's analysis; releasing it wakes the threads waiting for it.
struct Flight(Option<u128>);

impl Drop for Flight {
    fn drop(&mut self) {
        if let Some(k) = self.0 {
            lock(&INFLIGHT.0).owners.remove(&k);
            INFLIGHT.1.notify_all();
        }
    }
}

/// How often a waiting thread looks whether its caller called it off.
const WAIT_SLICE: std::time::Duration = std::time::Duration::from_millis(100);

/// The kept list of `p`: found when another thread analyses it meanwhile (this thread waits for
/// it), else analysed here and remembered. `.1`: this call ran the analysis. A failed analysis
/// of the thread we waited for is run again by the first waiter (the failure is remembered, but
/// a final render always tries once more).
fn analyse_once(
    p: &Plan,
    footage: &dyn FootageSource,
    thumbs: Option<&FileStore>,
    disk: Option<&FileStore>,
    progress: &dyn Fn(u64, u64) -> bool,
) -> Result<(Arc<Drawings>, bool), String> {
    let (me, key) = (std::thread::current().id(), p.key.0);
    let _flight = loop {
        if let Some(d) = lookup(p.key, disk) {
            return Ok((d, false));
        }
        let mut running = lock(&INFLIGHT.0);
        let owner = running.owners.get(&key).copied();
        match owner {
            // This thread already runs it (a Follow matte that needs its own layer's list), or
            // waiting would wait for ourselves: the nesting guard of `analyse` ends the cycle.
            Some(owner) if owner == me || running.would_deadlock(owner, me) => break Flight(None),
            Some(_) => {
                running.waiting.insert(me, key);
                let (mut g, _) = INFLIGHT.1.wait_timeout(running, WAIT_SLICE).unwrap_or_else(PoisonError::into_inner);
                g.waiting.remove(&me);
                drop(g);
                if !progress(0, 0) {
                    return Err(CANCELLED.to_string());
                }
            }
            None => {
                running.owners.insert(key, me);
                break Flight(Some(key));
            }
        }
    };
    // Another thread may have finished between the lookup and the claim.
    if let Some(d) = lookup(p.key, disk) {
        return Ok((d, false));
    }
    let d = analyse(p, footage, thumbs, progress)?;
    Ok((remember(p.key, d, disk), true))
}

// ---------------------------------------------------------------- the plan

/// What a Flow Retime instance's drawings depend on.
pub struct Plan<'a> {
    pub item: ItemId,
    /// The footage analysed (the original, never the proxy).
    pub footage: &'a Footage,
    /// The file's identity (path, size and time, interpretation, working space).
    pub source: u64,
    /// Virtual frames analysed (first, last).
    pub range: (i64, i64),
    pub settings: DrawingsSettings,
    /// Everything above, the box, the matte and [`ANALYSIS_VERSION`].
    pub key: Key,
    /// Follow ▸ Matte layer's layer (in the layer's comp; never the layer itself).
    pub matte: Option<&'a Layer>,
    project: &'a Project,
    cid: ItemId,
    layer: &'a Layer,
    group: &'a PropGroup,
}

/// What [`plan`] found.
pub enum Planned<'a> {
    /// Drawings ▸ Every frame, or nothing to analyse (a precomp, a solid, a still).
    Every,
    /// The footage has a Remove Dead Frames map.
    FromFootage,
    Analyse(Box<Plan<'a>>),
}

/// The settings of Flow Retime instance `g` (read at the layer's in point: one list per instance).
fn params_of(ctx: &EvalCtx, layer: &Layer, g: &PropGroup) -> effectcraft_effects::Params {
    effectcraft_effects::flatten_params(g, &mut |pr| ctx.value(layer, pr))
}

/// The box params (`followBox/center`, `followBox/size`) have keys or expressions.
fn box_animated(g: &PropGroup) -> bool {
    g.sub("followBox").is_some_and(|b| ["center", "size"].iter().any(|m| b.get(m).is_some_and(|p| !p.keys.is_empty() || p.expr.is_some())))
}

/// The (virtual) source position of `f` the layer shows at comp time `t`: the layer's timing, or
/// Flow Retime's Speed / Source Frame (`s`).
fn position_at(ctx: &EvalCtx, layer: &Layer, f: &Footage, s: &flow_retime::Settings, t: Tick) -> f64 {
    let c = ctx.at(t);
    let secs = match flow_retime::effect_seconds(layer.layer_time(t).seconds(), s, ctx.comp.frame_rate.as_f64()) {
        Some(secs) => Tick::from_seconds_f64(secs),
        None => c.source_time(layer),
    };
    let (i, w) = crate::footage_position(f, secs);
    i as f64 + w
}

/// The source frames (lowest, highest) the layer shows in Layer timing: at its in and out points
/// and at every Time Remap key inside them.
fn layer_span(ctx: &EvalCtx, layer: &Layer, f: &Footage, s: &flow_retime::Settings) -> (f64, f64) {
    let fd = ctx.comp.frame_duration();
    let mut times = vec![layer.in_point, (layer.out_point - fd).max(layer.in_point)];
    if let Some(tr) = layer.props.get("timeRemap") {
        times.extend(tr.keys.iter().map(|k| layer.comp_time(k.time)).filter(|t| *t >= layer.in_point && *t < layer.out_point));
    }
    let ps: Vec<f64> = times.into_iter().map(|t| position_at(ctx, layer, f, s, t)).filter(|p| p.is_finite()).collect();
    let lo = ps.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = ps.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if lo.is_finite() && hi.is_finite() { (lo, hi) } else { (0.0, 0.0) }
}

/// The (virtual) source frames (first, last) of footage the layer shows through
/// instance `g`: at its in and out points and at every Time Remap key, clamped to the file (the
/// whole file in Speed / Source Frame). [`Plan::range`] is this widened by the cadence window,
/// for the analysis; the drawing strip shows only these. `None`: not a footage layer with frames.
pub fn shown_range(project: &Project, cid: ItemId, layer: &Layer, g: &PropGroup) -> Option<(i64, i64)> {
    let comp = project.comp(cid)?;
    let LayerSource::Footage { item } = layer.source else { return None };
    let ItemKind::Footage(f) = &project.item(item)?.kind else { return None };
    if !f.has_video || !matches!(f.kind, FootageKind::Video | FootageKind::Sequence) || f.fields != FieldOrder::Off {
        return None;
    }
    let n = virtual_frames(f);
    if n < 1 {
        return None;
    }
    let ctx = EvalCtx::new(project, cid, comp, layer.in_point);
    let s = flow_retime::settings(&params_of(&ctx, layer, g));
    let (lo, hi) = match s.time {
        TimeMode::Layer => {
            let (a, b) = layer_span(&ctx, layer, f, &s);
            (a.floor() as i64, b.ceil() as i64)
        }
        TimeMode::Speed | TimeMode::SourceFrame => (0, n - 1),
    };
    Some((lo.clamp(0, n - 1), hi.clamp(0, n - 1)))
}

/// What Flow Retime instance `g` on `layer` (of comp `cid`) needs for its drawings.
pub fn plan<'a>(project: &'a Project, cid: ItemId, layer: &'a Layer, g: &'a PropGroup) -> Planned<'a> {
    let Some(comp) = project.comp(cid) else { return Planned::Every };
    let ctx = EvalCtx::new(project, cid, comp, layer.in_point);
    let params = params_of(&ctx, layer, g);
    let ds = flow_retime::drawings_settings(&params);
    if ds.mode == DrawingsMode::EveryFrame || layer.switches.adjustment {
        return Planned::Every;
    }
    let LayerSource::Footage { item } = layer.source else { return Planned::Every };
    let Some(ItemKind::Footage(f)) = project.item(item).map(|i| &i.kind) else { return Planned::Every };
    if !f.has_video || !matches!(f.kind, FootageKind::Video | FootageKind::Sequence) || f.fields != FieldOrder::Off {
        return Planned::Every;
    }
    if f.dedup.as_ref().is_some_and(|d| !d.kept.is_empty()) {
        return Planned::FromFootage;
    }
    let n = virtual_frames(f);
    let s = flow_retime::settings(&params);
    let (lo, hi) = match s.time {
        TimeMode::Layer => {
            let (a, b) = layer_span(&ctx, layer, f, &s);
            ((a.floor() as i64).saturating_sub(WIDEN), (b.ceil() as i64).saturating_add(WIDEN))
        }
        // Effect-only time can reach any frame: the whole file.
        TimeMode::Speed | TimeMode::SourceFrame => (0, n - 1),
    };
    let range = (lo.clamp(0, n - 1), hi.clamp(0, n - 1));
    let source = crate::ai_fx_host::footage_source_with(&crate::color::Pipe::of(&project.settings), f);
    let mut h = KeyHasher::new();
    h.write_str("ec.flow.drawings");
    h.write_u64(ANALYSIS_VERSION);
    h.write_u64(u64::from(effectcraft_flow::EVENTS_VERSION));
    h.write_u64(u64::from(effectcraft_flow::REGIONS_VERSION));
    h.write_u64(source);
    h.write_u64(u64::from(f.loop_count));
    h.write_u64(range.0 as u64);
    h.write_u64(range.1 as u64);
    h.write_str(&format!("{ds:?}"));
    if ds.follow == Follow::Box {
        h.write_str(&format!("{:?} {} {}", g.sub("followBox"), f.width, f.height));
    }
    // An animated box and a Follow matte are read where each frame first shows: the timing
    // counts too. (the matte's thumbs follow the layer's timing.)
    if (ds.follow == Follow::Box && box_animated(g)) || ds.follow == Follow::Matte {
        h.write_str(&format!(
            "{:?} {:?} {:?} {:?} {:?} {:?}",
            layer.props.get("timeRemap"),
            layer.in_point,
            layer.out_point,
            layer.start_time,
            layer.stretch,
            s
        ));
    }
    // The matte's content (its layer, its source and timing; not the time: the
    // analysis renders it where each source frame shows).
    let matte = (ds.follow == Follow::Matte).then_some(ds.matte).flatten().filter(|m| *m != layer.id.0).and_then(|m| comp.layer(LayerId(m)));
    if let Some(m) = matte {
        let id = matte_identity(project, comp, m);
        h.write_u64((id >> 64) as u64);
        h.write_u64(id as u64);
    }
    // The layer's `cut` / `hold` markers (time, kind, duration) and the timing that
    // places them on source frames (none: the key as before).
    let marks = marker_events(layer);
    if !marks.is_empty() {
        h.write_str("ec.flow.markers");
        h.write_str(&format!(
            "{marks:?} {:?} {:?} {:?} {:?} {:?} {s:?}",
            layer.props.get("timeRemap"),
            layer.in_point,
            layer.out_point,
            layer.start_time,
            layer.stretch
        ));
    }
    let key = h.finish();
    Planned::Analyse(Box::new(Plan { item, footage: f, source, range, settings: ds, key, matte, project, cid, layer, group: g }))
}

/// The thumb-space rectangle of the Follow box at comp time `t` (`None`: empty, the whole frame).
fn box_rect(p: &Plan, ctx: &EvalCtx, t: Tick) -> Option<[usize; 4]> {
    let params = params_of(&ctx.at(t), p.layer, p.group);
    let (c, s) = (params.v2("followBox/center"), params.v2("followBox/size"));
    let (w, h) = (f64::from(p.footage.width.max(1)), f64::from(p.footage.height.max(1)));
    let side = SIDE as f64;
    let x0 = ((c[0] - s[0].abs() / 2.0) / w * side).floor().clamp(0.0, side);
    let x1 = ((c[0] + s[0].abs() / 2.0) / w * side).ceil().clamp(0.0, side);
    let y0 = ((c[1] - s[1].abs() / 2.0) / h * side).floor().clamp(0.0, side);
    let y1 = ((c[1] + s[1].abs() / 2.0) / h * side).ceil().clamp(0.0, side);
    (x1 > x0 && y1 > y0).then_some([x0 as usize, y0 as usize, x1 as usize, y1 as usize])
}

/// The comp time that first shows each source frame of the range (`None`: never
/// shown), found by walking the layer's comp frames.
fn first_shown(p: &Plan, ctx: &EvalCtx, comp: &Comp) -> Option<Vec<Option<Tick>>> {
    let (lo, hi) = p.range;
    let len = usize::try_from(hi - lo + 1).ok()?;
    let s = flow_retime::settings(&params_of(ctx, p.layer, p.group));
    let mut first: Vec<Option<Tick>> = vec![None; len];
    let fd = comp.frame_duration();
    let mut t = p.layer.in_point;
    let mut guard = 0u32;
    while t < p.layer.out_point && fd > Tick::ZERO && guard < 1_000_000 {
        let k = position_at(ctx, p.layer, p.footage, &s, t).round() as i64;
        if let Some(slot) = usize::try_from(k - lo).ok().and_then(|i| first.get_mut(i))
            && slot.is_none()
        {
            *slot = Some(t);
        }
        t += fd;
        guard += 1;
    }
    Some(first)
}

/// The Follow box of each frame of the range (`None` for Whole frame): a still box everywhere,
/// else the box at the comp frame that first shows each source frame (frames the layer never
/// shows take the one before).
fn box_rects(p: &Plan) -> Option<Vec<Option<[usize; 4]>>> {
    if p.settings.follow != Follow::Box {
        return None;
    }
    let comp = p.project.comp(p.cid)?;
    let ctx = EvalCtx::new(p.project, p.cid, comp, p.layer.in_point);
    let (lo, hi) = p.range;
    let len = usize::try_from(hi - lo + 1).ok()?;
    let still = box_rect(p, &ctx, p.layer.in_point);
    if !box_animated(p.group) {
        return Some(vec![still; len]);
    }
    let first = first_shown(p, &ctx, comp)?;
    let mut out = Vec::with_capacity(len);
    let mut last = still;
    for at in first {
        if let Some(t) = at {
            last = box_rect(p, &ctx, t);
        }
        out.push(last);
    }
    Some(out)
}

// ---------------------------------------------------------------- Follow ▸ Matte layer

/// What the matte layer `m` renders, without the time: its layer, source and timing, and the
/// comp's size and the colour pipeline. A change of the matte changes this (and with it the
/// analysis key); a change of anything else about the footage layer doesn't.
pub(crate) fn matte_identity(project: &Project, comp: &Comp, m: &Layer) -> u128 {
    let pipe = crate::color::Pipe::of(&project.settings);
    let mut h = KeyHasher::new();
    h.write_str("ec.flow.matte.layer");
    h.write_u64(THUMB_VERSION);
    h.write_u64(m.id.0);
    h.write_str(&format!(
        "{}x{} {:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?}",
        comp.width,
        comp.height,
        comp.frame_rate,
        pipe.key(),
        m.source,
        m.props,
        m.switches.pixels(),
        m.in_point,
        m.out_point,
        m.start_time,
        m.stretch
    ));
    match m.source {
        LayerSource::Comp { item } => {
            let k = crate::disk_cache::comp_content_key(project, item);
            h.write_u64((k >> 64) as u64);
            h.write_u64(k as u64);
        }
        LayerSource::Footage { item } => {
            if let Some(ItemKind::Footage(f)) = project.item(item).map(|i| &i.kind) {
                h.write_u64(crate::ai_fx_host::footage_source_with(&pipe, f));
                h.write_str(&format!("{f:?}"));
            }
        }
        LayerSource::Solid { item } => h.write_str(&format!("{:?}", project.item(item).map(|i| &i.kind))),
        _ => {}
    }
    h.finish().0
}

/// The alpha of the matte layer `m` at comp time `t` as a thumb: the layer rendered as a layer
/// (its source, masks and effects; draft off, no proxies, no motion blur) at thumb size and
/// stretched over the footage frame, like the Follow box's layer pixels. `None`: it didn't render.
fn render_matte(p: &Plan, m: &Layer, footage: &dyn FootageSource, t: Tick) -> Option<ThumbU8> {
    let comp = p.project.comp(p.cid)?;
    let scale = SIDE as f64 / f64::from(comp.width.max(comp.height).max(1));
    let opts = RenderOpts { scale, motion_blur: false, draft: false, proxy: effectcraft_project::render_queue::ProxyUse::UseNone, ..RenderOpts::default() };
    let r = Renderer::new(p.project, footage, opts).nested();
    let ctx = EvalCtx::new(p.project, p.cid, comp, t);
    let buf = r.content_buf(&ctx, m)?;
    let (size, origin) = ctx.effect_bounds(m);
    let side = SIDE as f64;
    let mut luma = vec![0u8; SIDE * SIDE];
    for y in 0..SIDE {
        for x in 0..SIDE {
            let at = [origin[0] + (x as f64 + 0.5) / side * size[0], origin[1] + (y as f64 + 0.5) / side * size[1]];
            let (px, py) = buf.to_px(at);
            let a = buf.img.get(px.floor() as i64, py.floor() as i64)[3];
            if let Some(v) = luma.get_mut(y * SIDE + x) {
                *v = (a.clamp(0.0, 1.0) * 255.0).round() as u8;
            }
        }
    }
    Some(ThumbU8 { luma })
}

/// The matte thumb of identity `id` at comp time `at`: RAM, then the `thumbs` disk kind, else
/// rendered (and kept in both). Keyed by the matte's content and the time, not by the footage.
fn matte_thumb(p: &Plan, m: &Layer, footage: &dyn FootageSource, disk: Option<&FileStore>, id: u128, at: Tick) -> Option<Arc<ThumbU8>> {
    let mut h = KeyHasher::new();
    h.write_str("ec.flow.matte");
    h.write_u64(THUMB_VERSION);
    h.write_u64((id >> 64) as u64);
    h.write_u64(id as u64);
    h.write_u64(at.0 as u64);
    h.write_u64(SIDE as u64);
    let key = h.finish();
    let ram = lock(&THUMBS).get(key.0);
    if let Some(t) = ram {
        return Some(t);
    }
    if let Some(luma) = disk.and_then(|s| s.get(key)).filter(|raw| raw.len() == SIDE * SIDE) {
        let t = Arc::new(ThumbU8 { luma });
        lock(&THUMBS).insert(key.0, t.clone(), thumb_bytes, RAM_THUMB_BYTES);
        return Some(t);
    }
    MATTES.with(|c| c.set(c.get() + 1));
    let t = Arc::new(render_matte(p, m, footage, at)?);
    if let Some(s) = disk {
        s.put(key, Codec::for_precision(Precision::U8), &t.luma);
    }
    lock(&THUMBS).insert(key.0, t.clone(), thumb_bytes, RAM_THUMB_BYTES);
    Some(t)
}

/// One matte thumb per frame of the range (`None` entries: that frame didn't render).
type MatteThumbs = Vec<Option<Arc<ThumbU8>>>;

/// The matte thumb of each frame of the range (`None`: Follow isn't Matte, or the layer has no
/// matte): the matte layer at the comp frame that first shows the source frame (the one before for
/// frames the layer never shows). An entry that didn't render is `None` (that frame is measured
/// whole). `progress` as [`thumbs`].
fn matte_thumbs(p: &Plan, footage: &dyn FootageSource, disk: Option<&FileStore>, progress: &dyn Fn(u64, u64) -> bool) -> Result<Option<MatteThumbs>, String> {
    let (Some(m), Some(comp)) = (p.matte, p.project.comp(p.cid)) else { return Ok(None) };
    let ctx = EvalCtx::new(p.project, p.cid, comp, p.layer.in_point);
    let Some(first) = first_shown(p, &ctx, comp) else { return Ok(None) };
    let id = matte_identity(p.project, comp, m);
    let total = first.len() as u64;
    let mut out: MatteThumbs = Vec::with_capacity(first.len());
    let mut at = p.layer.in_point;
    let mut last: Option<(Tick, Option<Arc<ThumbU8>>)> = None;
    for (n, t) in first.iter().enumerate() {
        if let Some(t) = t {
            at = *t;
        }
        let thumb = match &last {
            Some((lt, th)) if *lt == at => th.clone(),
            _ => {
                let th = matte_thumb(p, m, footage, disk, id, at);
                last = Some((at, th.clone()));
                th
            }
        };
        out.push(thumb);
        if !progress(n as u64 + 1, total) {
            return Err(CANCELLED.to_string());
        }
    }
    Ok(Some(out))
}

/// Counts an analysis in progress on this thread; `enter` fails past [`MAX_NESTING`].
struct Nest;

impl Nest {
    fn enter() -> Option<Nest> {
        NESTING.with(|n| {
            if n.get() >= MAX_NESTING {
                None
            } else {
                n.set(n.get() + 1);
                Some(Nest)
            }
        })
    }
}

impl Drop for Nest {
    fn drop(&mut self) {
        NESTING.with(|n| n.set(n.get().saturating_sub(1)));
    }
}

/// Analyse `p`: the thumbs of its range (`thumbs`: the disk store, none in RAM-only sessions),
/// their differences (inside the Follow box) and the cadence. `progress` as [`thumbs`].
pub fn analyse(p: &Plan, footage: &dyn FootageSource, thumbs: Option<&FileStore>, progress: &dyn Fn(u64, u64) -> bool) -> Result<Drawings, String> {
    ANALYSES.with(|c| c.set(c.get() + 1));
    let Some(_nest) = Nest::enter() else { return Err(format!("{}: the Follow mattes call each other", p.layer.name)) };
    let (lo, hi) = p.range;
    let (ts, _) = thumbs_in(thumbs, footage, p.item, p.footage, p.source, lo..=hi, progress)?;
    if ts.iter().all(Option::is_none) {
        return Err(format!("{}: no frames could be decoded", p.footage.path));
    }
    let rects = box_rects(p);
    let mattes = matte_thumbs(p, footage, thumbs, progress)?;
    let mut d = Vec::with_capacity(ts.len());
    let mut last: Option<(usize, &Arc<ThumbU8>)> = None;
    for (i, t) in ts.iter().enumerate() {
        let rect = rects.as_ref().and_then(|r| r.get(i).copied().flatten());
        // A frame that can't be decoded counts as held.
        d.push(match (last, t) {
            (Some((j, a)), Some(b)) => {
                // Weighted by the matte (both frames' alpha); no matte (or an empty
                // one) there: the whole frame.
                let weighted = mattes.as_ref().and_then(|m| dedup::diff_u8_weighted(a, b, m.get(j)?.as_ref()?, m.get(i)?.as_ref()?));
                weighted.unwrap_or_else(|| dedup::diff_u8(a, b, rect))
            }
            _ => 0.0,
        });
        if let Some(t) = t {
            last = Some((i, t));
        }
    }
    let range = (u32::try_from(lo).unwrap_or(0), u32::try_from(hi).unwrap_or(0));
    let (kept, step) = cadence::kept_with(&d, p.settings.step(), p.settings.first, p.settings.keep_extra, range);
    // Auto reports the commonest gap between drawings (1 on ones: the cadence's own report is a
    // step it looked for even where it found none).
    let step = if matches!(p.settings.mode, DrawingsMode::Auto | DrawingsMode::PerRegion) { commonest_gap(&kept).unwrap_or(1) } else { step };
    // The shot events, from the same thumbs (no extra decode).
    let frames: Vec<Option<&[u8]>> = ts.iter().map(|t| t.as_ref().map(|t| t.luma.as_slice())).collect();
    let mut events = effectcraft_flow::events::detect(&frames, SIDE, range.0, &kept, &effectcraft_flow::EventOpts::default());
    events.extend(forced_events(p, &kept)); // The `cut` / `hold` markers
    // Per region: the regions of each shot, from the same thumbs (or
    // Timing ▸ Keep drawn feel with Follow set: `DrawingsSettings::regions`).
    let regions = if p.settings.regions {
        let grid = effectcraft_flow::regions::Grid::for_source(p.footage.width, p.footage.height);
        let subject = subject_tiles(rects.as_deref(), mattes.as_deref(), grid);
        let cuts: Vec<u32> = events.iter().filter(|e| e.kind == effectcraft_flow::EventKind::Cut).map(|e| e.from).collect();
        let input =
            effectcraft_flow::regions::RegionInput { frames: &frames, side: SIDE, first: range.0, grid, kept: &kept, cuts: &cuts, subject: subject.as_deref() };
        let opts = effectcraft_flow::regions::CadenceOpts { step: None, first: p.settings.first, keep_extra: p.settings.keep_extra };
        effectcraft_flow::regions::find(&input, &opts)
    } else {
        vec![]
    };
    Ok(Drawings::new(kept, step).with_events(events).with_regions(regions))
}

/// Follow's area as tile weights (0–1) for Per region: the share of each tile the
/// Follow box covers, or the Follow matte's mean alpha there, over the analysed frames. `None`:
/// Follow ▸ Whole frame (or a box / matte that covers nothing).
fn subject_tiles(rects: Option<&[Option<[usize; 4]>]>, mattes: Option<&[Option<Arc<ThumbU8>>]>, grid: effectcraft_flow::regions::Grid) -> Option<Vec<f32>> {
    let n = grid.tiles();
    let (mut sum, mut cnt, mut frames) = (vec![0.0f32; n], vec![0.0f32; n], 0usize);
    let mut add = |weight: &dyn Fn(usize, usize) -> f32| {
        for y in 0..SIDE {
            for x in 0..SIDE {
                let t = grid.tile_of(x, y, SIDE);
                if let (Some(s), Some(c)) = (sum.get_mut(t), cnt.get_mut(t)) {
                    *s += weight(x, y);
                    *c += 1.0;
                }
            }
        }
        frames += 1;
    };
    if let Some(ms) = mattes {
        for m in ms.iter().flatten().filter(|m| m.luma.len() == SIDE * SIDE) {
            add(&|x, y| f32::from(m.luma.get(y * SIDE + x).copied().unwrap_or(0)) / 255.0);
        }
    } else if let Some(rs) = rects {
        for [x0, y0, x1, y1] in rs.iter().flatten() {
            add(&|x, y| if (*x0..*x1).contains(&x) && (*y0..*y1).contains(&y) { 1.0 } else { 0.0 });
        }
    }
    let w: Vec<f32> = sum.iter().zip(&cnt).map(|(s, c)| if *c > 0.0 { s / c } else { 0.0 }).collect();
    (frames > 0 && w.iter().any(|v| *v > 0.0)).then_some(w)
}

// ---------------------------------------------------------------- marker events

/// The layer markers Flow Retime reads: `(layer time, kind, duration)` of each whose
/// comment is `cut` or `hold` (`flow_retime::marker_event`), in time order.
pub(crate) fn marker_events(layer: &Layer) -> Vec<(Tick, flow_retime::MarkerEvent, Tick)> {
    let mut v: Vec<(Tick, flow_retime::MarkerEvent, Tick)> =
        layer.markers.iter().filter_map(|m| Some((m.time, flow_retime::marker_event(&m.comment)?, m.duration))).collect();
    v.sort_by_key(|(t, k, d)| (t.0, *k == flow_retime::MarkerEvent::Hold, d.0));
    v
}

/// The events `p`'s layer markers force (`kept`: the drawings found): `cut` a Cut
/// at the source frame shown at the marker; `hold` a Hold over the frames its duration shows, or
/// without one from the frame shown to the frame before the next drawing.
fn forced_events(p: &Plan, kept: &[u32]) -> Vec<effectcraft_flow::Event> {
    use effectcraft_flow::{Event, EventKind};
    let marks = marker_events(p.layer);
    let Some(comp) = p.project.comp(p.cid).filter(|_| !marks.is_empty()) else { return vec![] };
    let ctx = EvalCtx::new(p.project, p.cid, comp, p.layer.in_point);
    let s = flow_retime::settings(&params_of(&ctx, p.layer, p.group));
    let pos_at = |lt: Tick| position_at(&ctx, p.layer, p.footage, &s, p.layer.comp_time(lt));
    let frame = |pos: f64| -> u32 { if pos.is_finite() { pos.clamp(0.0, f64::from(u32::MAX)) as u32 } else { 0 } };
    let frame_at = |lt: Tick| frame((pos_at(lt) + 1e-6).floor());
    // A duration ends before the frame shown at its end (the frames it
    // shows: `t ≤ time < t + dur`), not with it.
    let last_before = |lt: Tick| frame((pos_at(lt) - 1e-6).ceil() - 1.0);
    marks
        .into_iter()
        .map(|(t, kind, dur)| {
            let from = frame_at(t);
            match kind {
                flow_retime::MarkerEvent::Cut => Event { kind: EventKind::Cut, from, to: from },
                flow_retime::MarkerEvent::Hold => {
                    let to = if dur > Tick::ZERO { last_before(t + dur).max(from) } else { kept.iter().copied().find(|k| *k > from).map_or(from, |k| k - 1) };
                    Event { kind: EventKind::Hold, from, to }
                }
            }
        })
        .collect()
}

/// The commonest gap between consecutive frames of `kept` (the shorter on a tie).
fn commonest_gap(kept: &[u32]) -> Option<u32> {
    let mut count: std::collections::BTreeMap<u32, usize> = std::collections::BTreeMap::new();
    for w in kept.windows(2) {
        *count.entry(w[1].saturating_sub(w[0])).or_default() += 1;
    }
    count.into_iter().max_by(|a, b| a.1.cmp(&b.1).then(b.0.cmp(&a.0))).map(|(g, _)| g)
}

// ---------------------------------------------------------------- the renderer's and the engine's side

/// The key of the analysis instance `g` of `layer` needs (`None`: Every frame, a
/// footage map, or nothing to analyse), remembered per project revision: [`plan`] stats the file
/// and hashes the Follow matte, and the layer keys, the host and the header all ask at every frame.
fn plan_key(project: &Project, cid: ItemId, layer: &Layer, g: &PropGroup) -> Option<Key> {
    crate::key_memo::plan_key(project, cid, layer.id, g.uid, || if let Planned::Analyse(p) = plan(project, cid, layer, g) { Some(p.key.0) } else { None })
        .map(Key)
}

/// What the UI and `layer.flowRetimeInfo` show for instance `g`: the state (no analysis is
/// started) and why the last analysis failed, if it did.
pub fn status(project: &Project, cid: ItemId, layer: &Layer, g: &PropGroup) -> (DrawingsState, Option<String>) {
    // An instance that needs an analysis: its remembered key.
    if let Some(key) = plan_key(project, cid, layer, g) {
        let disk = effectcraft_cachestore::store(Kind::Drawings);
        return match lookup(key, disk.as_deref()) {
            Some(d) => (DrawingsState::Ready(d), None),
            None => (DrawingsState::Pending, lock(&FAILED).get(&key.0).cloned()),
        };
    }
    match plan(project, cid, layer, g) {
        Planned::Every => (DrawingsState::EveryFrame, None),
        Planned::FromFootage => (DrawingsState::FromFootage, None),
        Planned::Analyse(p) => {
            let disk = effectcraft_cachestore::store(Kind::Drawings);
            match lookup(p.key, disk.as_deref()) {
                Some(d) => (DrawingsState::Ready(d), None),
                None => (DrawingsState::Pending, lock(&FAILED).get(&p.key.0).cloned()),
            }
        }
    }
}

/// The comp times where each kept drawing of instance `g` first shows (the speed
/// graph's ticks), ascending; empty unless the list is ready (a cache lookup, never an analysis).
/// Found by walking the layer's comp frames, so it is remembered per key and timing.
pub fn drawing_times(project: &Project, cid: ItemId, layer: &Layer, g: &PropGroup) -> Arc<Vec<Tick>> {
    static TIMES: LazyLock<Mutex<HashMap<u128, Arc<Vec<Tick>>>>> = LazyLock::new(|| Mutex::new(HashMap::new()));
    let none = || Arc::new(Vec::new());
    let Planned::Analyse(p) = plan(project, cid, layer, g) else { return none() };
    let disk = effectcraft_cachestore::store(Kind::Drawings);
    let Some(d) = lookup(p.key, disk.as_deref()) else { return none() };
    let Some(comp) = project.comp(cid) else { return none() };
    let mut h = KeyHasher::new();
    h.write_u64((p.key.0 >> 64) as u64);
    h.write_u64(p.key.0 as u64);
    h.write_str(&format!("{:?} {:?} {:?} {:?} {:?}", layer.props.get("timeRemap"), layer.in_point, layer.out_point, layer.start_time, layer.stretch));
    let memo = h.finish().0;
    if let Some(t) = lock(&TIMES).get(&memo) {
        return t.clone();
    }
    let ctx = EvalCtx::new(project, cid, comp, layer.in_point);
    let Some(first) = first_shown(&p, &ctx, comp) else { return none() };
    let lo = p.range.0;
    let times: Vec<Tick> = d.kept.iter().filter_map(|k| first.get(usize::try_from(i64::from(*k) - lo).ok()?).copied().flatten()).collect();
    let mut sorted = times;
    sorted.sort();
    sorted.dedup();
    let out = Arc::new(sorted);
    let mut m = lock(&TIMES);
    if m.len() >= 64 {
        m.clear();
    }
    m.insert(memo, out.clone());
    out
}

/// [`effectcraft_effects::EffectHost::drawings`] of instance `g` on `layer`: a cached list, else
/// in a final render the analysis now (a failure stops an export and names the layer), else
/// `Pending` with a request queued.
pub(crate) fn host_state(r: &Renderer, ctx: &EvalCtx, layer: &Layer, g: &PropGroup) -> DrawingsState {
    // A list found (or, outside a final render, queued) from the remembered key,
    // without planning again: the plan stats the file at every frame.
    if let Some(key) = plan_key(r.project, ctx.comp_id, layer, g) {
        let disk = effectcraft_cachestore::store(Kind::Drawings);
        if let Some(d) = lookup(key, disk.as_deref()) {
            HITS.with(|c| c.set(c.get() + 1));
            return DrawingsState::Ready(d);
        }
        if !crate::ai_fx_host::final_render(r.opts.draft) {
            request(Request { comp: ctx.comp_id, layer: layer.id, effect: g.uid, key: key.0 });
            return DrawingsState::Pending;
        }
    }
    let p = match plan(r.project, ctx.comp_id, layer, g) {
        Planned::Every => return DrawingsState::EveryFrame,
        Planned::FromFootage => return DrawingsState::FromFootage,
        Planned::Analyse(p) => p,
    };
    let disk = effectcraft_cachestore::store(Kind::Drawings);
    if let Some(d) = lookup(p.key, disk.as_deref()) {
        HITS.with(|c| c.set(c.get() + 1));
        return DrawingsState::Ready(d);
    }
    if crate::ai_fx_host::final_render(r.opts.draft) {
        let thumbs = effectcraft_cachestore::store(Kind::Thumbs);
        return match analyse_once(&p, r.footage, thumbs.as_deref(), disk.as_deref(), &|_, _| !r.footage.called_off()) {
            Ok((d, _)) => DrawingsState::Ready(d),
            Err(e) => {
                fail(p.key, &e);
                crate::ai_fx_host::step_failed(r.opts.draft, &failure_text(&layer.name, &e));
                DrawingsState::Pending
            }
        };
    }
    request(Request { comp: ctx.comp_id, layer: layer.id, effect: g.uid, key: p.key.0 });
    DrawingsState::Pending
}

fn failure_text(layer: &str, why: &str) -> String {
    format!("Flow Retime: the drawings of “{layer}” couldn't be analysed ({why})")
}

/// The part of a cache key the drawings of `layer`'s Flow Retime instances add: their keys and
/// whether each list is ready (`None`: no instance needs an analysis). A frame rendered pending
/// and one rendered with the drawings never share a key.
pub fn state_hash(project: &Project, cid: ItemId, layer: &Layer) -> Option<u64> {
    state_hash_upto(project, cid, layer, None)
}

/// [`state_hash`] of the instances among the first `effects` effects (`None`: all; the layer
/// cache keys a layer's input with its first few effects).
pub fn state_hash_upto(project: &Project, cid: ItemId, layer: &Layer, effects: Option<usize>) -> Option<u64> {
    // A layer without effects can still have Fill frames ▸ Good's instance.
    let none = PropGroup::new(0, "effects", "Effects");
    let fx = layer.effects().unwrap_or(&none);
    let mut h = std::collections::hash_map::DefaultHasher::new();
    let mut any = false;
    let mut disk = None;
    for g in fx.groups().take(effects.unwrap_or(usize::MAX)).filter(|g| g.enabled && g.match_id == ID) {
        if let Some(key) = plan_key(project, cid, layer, g) {
            let d = disk.get_or_insert_with(|| effectcraft_cachestore::store(Kind::Drawings));
            (0x00d4_a311_u64, key.0, lookup(key, d.as_deref()).is_some()).hash(&mut h);
            any = true;
        }
    }
    // Fill frames ▸ Good's implicit instance (before every effect).
    if effects != Some(0)
        && let Some(g) = implicit_of(project, cid, layer)
        && let Some(key) = plan_key(project, cid, layer, &g)
    {
        let d = disk.get_or_insert_with(|| effectcraft_cachestore::store(Kind::Drawings));
        (0x1210_a311_u64, key.0, lookup(key, d.as_deref()).is_some()).hash(&mut h);
        any = true;
    }
    any.then(|| h.finish())
}

/// The drawings of instance `effect` on layer `lid` of comp `cid`, analysed now when missing
/// (`layer.flowRetimeAnalyse`): the state, and whether an analysis ran (`EveryFrame` when the
/// layer or the instance is gone).
pub fn ensure(
    project: &Project,
    footage: &dyn FootageSource,
    cid: ItemId,
    lid: LayerId,
    effect: Uid,
    progress: &dyn Fn(u64, u64) -> bool,
) -> Result<(DrawingsState, bool), String> {
    // A request for a layer or an instance that is gone (deleted, undone): nothing to do.
    let Some(layer) = project.comp(cid).and_then(|c| c.layer(lid)) else { return Ok((DrawingsState::EveryFrame, false)) };
    // Fill frames ▸ Good's implicit instance has a uid of its own.
    let implicit = if effect == crate::comp_ai::IMPLICIT_UID { implicit_of(project, cid, layer) } else { None };
    let Some(g) = implicit.as_ref().or_else(|| layer.effects().and_then(|fx| fx.groups().find(|g| g.uid == effect && g.match_id == ID))) else {
        return Ok((DrawingsState::EveryFrame, false));
    };
    let p = match plan(project, cid, layer, g) {
        Planned::Every => return Ok((DrawingsState::EveryFrame, false)),
        Planned::FromFootage => return Ok((DrawingsState::FromFootage, false)),
        Planned::Analyse(p) => p,
    };
    let disk = effectcraft_cachestore::store(Kind::Drawings);
    if let Some(d) = lookup(p.key, disk.as_deref()) {
        return Ok((DrawingsState::Ready(d), false));
    }
    let thumbs = effectcraft_cachestore::store(Kind::Thumbs);
    match analyse_once(&p, footage, thumbs.as_deref(), disk.as_deref(), progress) {
        Ok((d, ran)) => Ok((DrawingsState::Ready(d), ran)),
        Err(e) if e == CANCELLED => Err(e),
        Err(e) => {
            fail(p.key, &e);
            Err(failure_text(&layer.name, &e))
        }
    }
}

/// Before a final render of `comps` (the Render Queue, Save Current Preview): every pending
/// analysis of their layers and of the comps they nest, with `note("Analysing drawings for
/// <layer>")` before each. An analysis that fails stops it and names the layer; `cancel`
/// stops it with [`CANCELLED`]. Returns how many ran.
pub fn prepare(
    project: &Project,
    footage: &dyn FootageSource,
    comps: &[ItemId],
    note: &mut dyn FnMut(&str),
    cancel: &dyn Fn() -> bool,
) -> Result<usize, String> {
    let disk = effectcraft_cachestore::store(Kind::Drawings);
    let thumbs = effectcraft_cachestore::store(Kind::Thumbs);
    let mut seen = BTreeSet::new();
    let mut stack: Vec<ItemId> = comps.to_vec();
    let mut ran = 0;
    while let Some(cid) = stack.pop() {
        if !seen.insert(cid) || seen.len() > 10_000 {
            continue;
        }
        let Some(comp) = project.comp(cid) else { continue };
        for layer in &comp.layers {
            if let LayerSource::Comp { item } = layer.source {
                stack.push(item);
            }
            // And Fill frames ▸ Good's implicit instance.
            let implicit = implicit_of(project, cid, layer);
            let none = PropGroup::new(0, "effects", "Effects");
            // Only where the effects render (Effects switch on; Render Settings ▸
            // Effects reach it through the item's copy), as Remove Background's prepare: a failed
            // analysis of a Flow Retime the export doesn't render failed the item.
            let effects = if layer.switches.effects { layer.effects() } else { None };
            let explicit = effects.unwrap_or(&none).groups().filter(|g| g.enabled && g.match_id == ID);
            for g in explicit.chain(implicit.iter()) {
                let Planned::Analyse(p) = plan(project, cid, layer, g) else { continue };
                if lookup(p.key, disk.as_deref()).is_some() {
                    continue;
                }
                if cancel() {
                    return Err(CANCELLED.to_string());
                }
                note(&format!("Analysing drawings for {}", layer.name));
                match analyse_once(&p, footage, thumbs.as_deref(), disk.as_deref(), &|_, _| !cancel()) {
                    Ok((_, did)) => ran += usize::from(did),
                    Err(e) if e == CANCELLED => return Err(e),
                    Err(e) => {
                        fail(p.key, &e);
                        return Err(failure_text(&layer.name, &e));
                    }
                }
            }
        }
    }
    Ok(ran)
}

/// Whether any Render Settings could give [`prepare`] work in `project`: a layer
/// with an enabled Flow Retime (whatever its Effects switch: Effects ▸ All On), or a comp with
/// Fill frames ▸ Auto at Good / Best (whatever its Frame Blending switch). Without one the queue
/// copies the project for no override.
pub fn may_analyse(project: &Project) -> bool {
    use effectcraft_project::comp_ai::FillQuality;
    project.comps().any(|(_, c)| {
        c.ai.as_ref().is_some_and(|a| a.fill_auto() && matches!(a.fill_quality, FillQuality::Good | FillQuality::Best))
            || c.layers.iter().any(|l| l.effects().is_some_and(|fx| fx.groups().any(|g| g.enabled && g.match_id == ID)))
    })
}

// ---------------------------------------------------------------- Analyze Motion

/// Fill frames ▸ Good's implicit Flow Retime of `layer` in comp `cid`
/// (`comp_ai::implicit_of`).
fn implicit_of(project: &Project, cid: ItemId, layer: &Layer) -> Option<PropGroup> {
    crate::comp_ai::implicit_of(project, project.comp(cid)?, layer)
}

/// The (virtual) drawing pairs Analyze Motion fills the flow of for Flow Retime
/// instance `g` on `layer`: consecutive kept drawings (Drawings ▸ Auto / On 2's …: their list
/// covers the analysis range), else consecutive frames over the frames the layer shows (widened
/// by the cadence window; Speed / Source Frame: the whole file). Empty for a layer without footage
/// frames (a precomp's pairs are measured as they render). `Err`: the drawings aren't analysed.
pub fn motion_pairs(project: &Project, cid: ItemId, layer: &Layer, g: &PropGroup) -> Result<Vec<(i64, i64)>, String> {
    let Some(comp) = project.comp(cid) else { return Ok(vec![]) };
    let LayerSource::Footage { item } = layer.source else { return Ok(vec![]) };
    let Some(ItemKind::Footage(f)) = project.item(item).map(|i| &i.kind) else { return Ok(vec![]) };
    if layer.switches.adjustment || !f.has_video || !matches!(f.kind, FootageKind::Video | FootageKind::Sequence) || f.fields != FieldOrder::Off {
        return Ok(vec![]);
    }
    let kept = match plan(project, cid, layer, g) {
        Planned::Analyse(p) => {
            let disk = effectcraft_cachestore::store(Kind::Drawings);
            let d = lookup(p.key, disk.as_deref()).ok_or_else(|| "the drawings aren't analysed yet".to_string())?;
            let mut pairs: Vec<(i64, i64)> = d.kept.windows(2).map(|w| (i64::from(w[0]), i64::from(w[1]))).collect();
            // And each region's own drawing pairs (Per region).
            if !d.regions.is_empty() {
                pairs.extend(d.regions.iter().flat_map(|r| r.kept.windows(2).map(|w| (i64::from(w[0]), i64::from(w[1])))));
                pairs.sort_unstable();
                pairs.dedup();
            }
            return Ok(pairs);
        }
        Planned::Every | Planned::FromFootage => {
            let ctx = EvalCtx::new(project, cid, comp, layer.in_point);
            let s = flow_retime::settings(&params_of(&ctx, layer, g));
            let n = crate::flow_host::virtual_frames(f);
            if n < 2 {
                return Ok(vec![]);
            }
            match s.time {
                TimeMode::Layer => {
                    let (a, b) = layer_span(&ctx, layer, f, &s);
                    ((a.floor() as i64).saturating_sub(WIDEN).clamp(0, n - 1), (b.ceil() as i64).saturating_add(WIDEN).clamp(0, n - 1))
                }
                TimeMode::Speed | TimeMode::SourceFrame => (0, n - 1),
            }
        }
    };
    Ok((kept.0..kept.1).map(|k| (k, k + 1)).collect())
}

/// Analyze Motion (the flow cache's background fill).
#[path = "flow_motion.rs"]
pub mod motion;

#[cfg(test)]
#[path = "tests_flow_drawings.rs"]
mod tests;
