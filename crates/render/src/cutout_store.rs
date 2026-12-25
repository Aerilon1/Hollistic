//! Remove Background's mask and embedding store.
//!
//! - **Masks** are derived data in Roto Brush's content-keyed segmentation cache
//!   ([`roto::replace_through`] / [`roto::cached_through`]: memory, then the render disk cache when
//!   one is configured), so persistence, eviction and Purge are Roto Brush's. A mask's key
//!   ([`mask_key`]) is the source (`stamp`), the model, the object, its segment's bounding
//!   anchors' prompts and the source frame: a correction on one anchor re-keys only the segments
//!   it bounds, and moving or trimming the layer keeps every key.
//! - **Embeddings** (the image encoder's output for a source frame; a later step computes them) are kept
//!   in the cache root's `cutoutEmbeddings` kind by `(stamp, frame, model)` (float16, LZ4) behind
//!   a RAM LRU (1 GB without a disk store, a few frames with one).
//! - [`epoch`] counts the masks put (and forgotten: [`forget_masks`]); the layer cache and the viewer's frame keys fold it for
//!   layers running Remove Background ([`state_hash`]), so a frame drawn with a segment's nearest mask
//!   is drawn again once its own lands.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use effectcraft_cachestore::{Codec, FileStore, Key, KeyHasher, Kind, Precision, quant};
use effectcraft_effects::autocutout::edges::SoftAlpha;
use effectcraft_effects::autocutout::{self, CutoutFrame, CutoutReq, Mask};
use effectcraft_effects::roto;
use effectcraft_project::{GroupKind, Layer};

/// The segmentation cache's scale slot for masks (they come at the model's resolution).
const MASK_SCALE: f64 = 1.0;
/// Frames searched each way for a segment's nearest finished mask (memory only).
const NEAREST_REACH: i64 = 300;
/// Embedding entry layout version.
const EMBED_VERSION: u32 = 1;
/// RAM kept for embeddings without a disk store / with one.
const RAM_HEADLESS: usize = 1 << 30;
const RAM_WITH_DISK: usize = 96 << 20;

static EPOCH: AtomicU64 = AtomicU64::new(0);

/// Masks put since the process started (part of the cache keys of layers running Remove Background).
pub fn epoch() -> u64 {
    EPOCH.load(Ordering::SeqCst)
}

/// The key a mask of `req` is cached under (its frame `req.frame`).
pub fn mask_key(req: &CutoutReq) -> u64 {
    mask_key_at(req, req.frame)
}

fn mask_key_at(req: &CutoutReq, frame: i64) -> u64 {
    mask_key_with(req, req.segment_key, frame)
}

fn mask_key_with(req: &CutoutReq, segment_key: u64, frame: i64) -> u64 {
    let mut h = KeyHasher::new();
    h.write_str("ec.cutout.mask");
    h.write_u64(1);
    h.write_u64(req.stamp);
    h.write_str(req.model);
    h.write_u64(u64::from(autocutout::MODEL_SIDE));
    h.write_u64(u64::from(req.object));
    h.write_u64(segment_key);
    h.write_u64(frame as u64);
    effectcraft_effects::source_frame::fold(h.finish())
}

/// Store `mask` as `req`'s frame's mask (memory and, when configured, the disk cache). A mask
/// whose plane doesn't match its size is refused. it replaces a mask the key holds
/// (the frames after it in a pass were made from it) and what was noted about that one.
pub fn put_mask(req: &CutoutReq, mut mask: Mask) -> Option<Arc<Mask>> {
    let n = mask.w.checked_mul(mask.h)?;
    if n == 0 || mask.matte.len() != n {
        return None;
    }
    // The segmentation format keeps a refine band of the same size (here empty).
    let _change = Change::begin();
    mask.refine = vec![0; n];
    let m = Arc::new(mask);
    forget_scores(mask_key(req));
    roto::replace_through(mask_key(req), MASK_SCALE, m.clone());
    forget_area(mask_key(req));
    EPOCH.fetch_add(1, Ordering::SeqCst);
    Some(m)
}

/// Forget the masks under these keys (memory and the disk cache,
/// [`roto::forget_through`]) and bump the [`epoch`], so a frame the viewer or the layer cache drew
/// from one of them is drawn again (a degraded pass's or anchor's masks).
pub fn forget_masks(keys: impl IntoIterator<Item = u64>) {
    let _change = Change::begin();
    let keys: Vec<u64> = keys.into_iter().collect();
    keys.iter().for_each(|k| forget_area(*k)); // The area noted goes with the mask
    roto::forget_through(keys);
    EPOCH.fetch_add(1, Ordering::SeqCst);
}

/// `req`'s frame's own mask (memory, then the disk cache). else the prompt-carried
/// fallback's ([`put_fallback_mask`]).
pub fn mask(req: &CutoutReq) -> Option<Arc<Mask>> {
    own_mask(req).or_else(|| roto::cached_through(fallback_key(req), MASK_SCALE))
}

/// `req`'s frame's mask the model made (a decode or a propagation pass), never the
/// prompt-carried fallback's.
pub fn own_mask(req: &CutoutReq) -> Option<Arc<Mask>> {
    roto::cached_through(mask_key(req), MASK_SCALE)
}

/// Whether [`mask`] would find a mask, with no file read (the span bar's
/// ready frames, four times a second over a clip longer than the memory cache holds).
pub fn mask_known(req: &CutoutReq) -> bool {
    roto::known_through(mask_key(req), MASK_SCALE) || roto::known_through(fallback_key(req), MASK_SCALE)
}

/// Whether [`own_mask`] would find a mask, with no file read.
pub fn own_known(req: &CutoutReq) -> bool {
    roto::known_through(mask_key(req), MASK_SCALE)
}

/// The key the prompt-carried fallback's mask of `req`'s frame is kept under (the
/// propagated and the fallback's masks never share a key).
pub fn fallback_key(req: &CutoutReq) -> u64 {
    mask_key(req) ^ 0x1510_fa11_bac0_0000
}

/// As [`put_mask`], for the prompt-carried fallback's mask. the
/// frame's stats stay when it has the model's own mask ([`mask`] answers that one).
pub fn put_fallback_mask(req: &CutoutReq, mut mask: Mask) -> Option<Arc<Mask>> {
    let n = mask.w.checked_mul(mask.h)?;
    if n == 0 || mask.matte.len() != n {
        return None;
    }
    let _change = Change::begin();
    mask.refine = vec![0; n];
    let m = Arc::new(mask);
    if !own_known(req) {
        forget_scores(mask_key(req));
    }
    roto::replace_through(fallback_key(req), MASK_SCALE, m.clone());
    forget_area(mask_key(req));
    EPOCH.fetch_add(1, Ordering::SeqCst);
    Some(m)
}

/// The finished mask in memory nearest to `req.frame` in its segment or on one of its bounding
/// anchors (ties: the earlier frame), within [`NEAREST_REACH`] frames.
pub fn nearest_in_segment(req: &CutoutReq) -> Option<Arc<Mask>> {
    let [lo, hi] = req.segment;
    for d in 1..=NEAREST_REACH {
        for f in [req.frame.checked_sub(d), req.frame.checked_add(d)].into_iter().flatten() {
            let key = if (lo..=hi).contains(&f) {
                mask_key_at(req, f)
            } else if let Some((_, k)) = req.anchors.iter().flatten().find(|(af, _)| *af == f) {
                mask_key_with(req, *k, f)
            } else {
                continue;
            };
            if let Some(m) = roto::cached(key, MASK_SCALE) {
                return Some(m);
            }
        }
    }
    None
}

/// The host's answer ([`effectcraft_effects::EffectHost::cutout_mask`]).
pub fn lookup(req: &CutoutReq) -> CutoutFrame {
    match mask(req) {
        Some(m) => CutoutFrame::Ready(m),
        None => CutoutFrame::Pending { nearest: nearest_in_segment(req) },
    }
}

/// Whether `layer` runs an enabled Remove Background among its first `effects` effects (`None`: all).
pub fn uses_cutout(layer: &Layer, effects: Option<usize>) -> bool {
    layer.switches.effects
        && layer.effects().is_some_and(|fx| {
            fx.groups().take(effects.unwrap_or(usize::MAX)).any(|g| g.enabled && matches!(&g.kind, GroupKind::Effect { effect } if effect == autocutout::ID))
        })
}

/// The part of a cache key Remove Background adds to `layer` (its first `effects` effects; `None`:
/// all): the mask [`epoch`], so a frame drawn while a mask was pending is drawn again. `None`:
/// the layer doesn't run it.
/// Not the epoch itself but the masks' state ([`MaskState`]): the epoch
/// restarts at 0 in each process, so a later session reaching the same count after the layer's
/// masks were replaced (props unchanged) matched an earlier session's disk entries drawn with the
/// dropped masks, and a per-process salt missed every disk entry after a restart.
pub fn state_hash(layer: &Layer, effects: Option<usize>) -> Option<u64> {
    uses_cutout(layer, effects).then(|| mask_state() ^ 0x1490_c070_0000_0000)
}

// ---------------------------------------------------------------- the masks' state

/// The segmentation key the masks' state is written down under, beside the masks in roto's
/// second-level store (the disk cache): it persists, and is purged or evicted, with them.
const STATE_KEY: u64 = 0x2686_5ea7_c070_0001;

/// How long the masks stay unchanged before their state is written down (a propagation puts
/// several a second).
const SETTLE: std::time::Duration = std::time::Duration::from_millis(if cfg!(test) { 20 } else { 2000 });

/// The masks' state in this process, which [`state_hash`] keys by. It is
/// the state written down in the masks' store when this process found one there and changed no
/// mask since (frames a past session drew keep their disk entries across restarts), else a value
/// no other process uses (a random base, this process's salt and the [`epoch`]). It is written
/// down once the masks settle ([`SETTLE`]); a change removes it from the store first, so a
/// session that ends before writing it down leaves none (the next one starts afresh).
struct MaskState {
    /// The store generation it was set up for (`roto::seg_store_generation`; `None`: not yet).
    store: Option<Option<u64>>,
    /// The state while the epoch is `at`.
    base: u64,
    at: u64,
    salt: u64,
    /// The store holds `base` (read at set-up or written since).
    written: bool,
    /// The store generation known to hold no state.
    cleared: Option<Option<u64>>,
    /// Whether this process writes its state down: not after moving to another store with masks
    /// read from or made in the one before (its memory cache may hold them).
    may_write: bool,
    /// Changes under way ([`Change`]), when the last ended, and whether any was made.
    changing: usize,
    last: Option<std::time::Instant>,
    changed: bool,
}

impl MaskState {
    fn new() -> MaskState {
        MaskState { store: None, base: 0, at: 0, salt: random(), written: false, cleared: None, may_write: true, changing: 0, last: None, changed: false }
    }

    fn value(&self, epoch: u64) -> u64 {
        if epoch == self.at {
            return self.base;
        }
        let mut h = KeyHasher::new();
        h.write_str("ec.cutout.state");
        h.write_u64(self.base);
        h.write_u64(self.salt);
        h.write_u64(epoch);
        let k = h.finish().0;
        (k as u64) ^ ((k >> 64) as u64)
    }

    fn set_up(&mut self, store: Option<u64>, epoch: u64) {
        // Read the store's state only while no mask was made or read in this process.
        let fresh = !self.changed && self.store.flatten().is_none();
        self.store = Some(store);
        self.at = epoch;
        self.may_write = fresh;
        match (fresh && store.is_some()).then(read_state).flatten() {
            Some(v) => {
                self.base = v;
                self.written = true;
                self.cleared = None;
            }
            None => {
                self.base = random();
                self.written = false;
                if fresh {
                    self.cleared = Some(store);
                }
            }
        }
    }
}

fn mask_state_slot() -> std::sync::MutexGuard<'static, MaskState> {
    static S: std::sync::OnceLock<Mutex<MaskState>> = std::sync::OnceLock::new();
    S.get_or_init(|| Mutex::new(MaskState::new())).lock().unwrap_or_else(PoisonError::into_inner)
}

fn random() -> u64 {
    use std::hash::BuildHasher;
    std::collections::hash_map::RandomState::new().hash_one(0x2686_c070_u64)
}

fn read_state() -> Option<u64> {
    let s = roto::cached_through(STATE_KEY, MASK_SCALE)?;
    Some(u64::from_le_bytes(s.matte.get(..8)?.try_into().ok()?))
}

fn write_state(v: u64) {
    let seg = Mask { w: 8, h: 1, matte: v.to_le_bytes().to_vec(), refine: vec![0; 8], ..Default::default() };
    roto::replace_through(STATE_KEY, MASK_SCALE, Arc::new(seg));
}

/// The masks' state now ([`MaskState`]); written down when they settled.
fn mask_state() -> u64 {
    let store = roto::seg_store_generation();
    let mut s = mask_state_slot();
    let e = epoch(); // under the lock: no change ends meanwhile
    if s.store != Some(store) {
        s.set_up(store, e);
    }
    if s.may_write && store.is_some() && !s.written && s.changing == 0 && s.last.is_none_or(|t| t.elapsed() >= SETTLE) {
        s.base = s.value(e);
        s.at = e;
        write_state(s.base);
        s.written = true;
        s.cleared = None;
    }
    s.value(e)
}

/// A mask change under way (made before the store changes, dropped after the [`epoch`] moved):
/// the store's state goes first (a session that ends meanwhile leaves none), and none is written
/// while it lives.
struct Change;

impl Change {
    fn begin() -> Change {
        let store = roto::seg_store_generation();
        let mut s = mask_state_slot();
        if s.cleared != Some(store) {
            roto::forget_through([STATE_KEY]);
            s.cleared = Some(store);
        }
        s.written = false;
        s.changing += 1;
        s.changed = true;
        Change
    }
}

impl Drop for Change {
    fn drop(&mut self) {
        let mut s = mask_state_slot();
        s.changing = s.changing.saturating_sub(1);
        s.last = Some(std::time::Instant::now());
    }
}

/// Test hook: this process ends and another starts (its own salt, the store's state read again).
#[cfg(test)]
pub(crate) fn restart_mask_state() {
    *mask_state_slot() = MaskState::new();
    roto::forget([STATE_KEY]);
}

// ---------------------------------------------------------------- disagreement

/// Masks of the pass a frame isn't governed by, waiting for the governing one (RAM, by key).
static OTHER: Mutex<Vec<(u64, Arc<Mask>)>> = Mutex::new(Vec::new());
/// The IoU of a frame's two passes' masks, by the frame's mask key (RAM; in front
/// of the cache root's store, [`score_key`]).
static DISAGREE: Mutex<Vec<(u64, f32)>> = Mutex::new(Vec::new());
const DISAGREE_KEPT: usize = 8192;
const OTHER_KEPT: usize = 256;
/// The disk entry of a frame's two-pass score: this version, then the IoU (f32 LE).
const SCORE_VERSION: u32 = 1;

/// The key a frame's two-pass score is kept under in the cache root's store (the
/// embeddings' kind: Remove Background's own entries), from the frame's mask key.
fn score_key(mask_key: u64) -> Key {
    let mut h = KeyHasher::new();
    h.write_str("ec.cutout.score");
    h.write_u64(1);
    h.write_u64(mask_key);
    h.finish()
}

fn score_bytes(iou: f32) -> Vec<u8> {
    let mut v = SCORE_VERSION.to_le_bytes().to_vec();
    v.extend_from_slice(&iou.to_le_bytes());
    v
}

fn score_of(raw: &[u8]) -> Option<f32> {
    let word = |i: usize| raw.get(i..i + 4).and_then(|b| <[u8; 4]>::try_from(b).ok());
    if raw.len() != 8 || u32::from_le_bytes(word(0)?) != SCORE_VERSION {
        return None;
    }
    Some(f32::from_le_bytes(word(4)?)).filter(|v| v.is_finite())
}

fn ram_disagreement(key: u64) -> Option<f32> {
    DISAGREE.lock().unwrap_or_else(PoisonError::into_inner).iter().find(|(k, _)| *k == key).map(|(_, v)| *v)
}

/// Mask keys known to have no two-pass score / no IoU estimate on disk, so the span
/// bar's recompute (four times a second while masks stream in) doesn't read the disk again for each
/// unscored frame. Cleared by the keys' `note_*_in`.
static NO_SCORE: Mutex<Option<std::collections::HashSet<u64>>> = Mutex::new(None);
static NO_IOU: Mutex<Option<std::collections::HashSet<u64>>> = Mutex::new(None);
const UNSCORED_KEPT: usize = 1 << 17;

fn is_unscored(t: &Mutex<Option<std::collections::HashSet<u64>>>, key: u64) -> bool {
    t.lock().unwrap_or_else(PoisonError::into_inner).as_ref().is_some_and(|s| s.contains(&key))
}

fn set_unscored(t: &Mutex<Option<std::collections::HashSet<u64>>>, key: u64, unscored: bool) {
    let mut g = t.lock().unwrap_or_else(PoisonError::into_inner);
    if unscored {
        let s = g.get_or_insert_with(Default::default);
        if s.len() >= UNSCORED_KEPT {
            s.clear();
        }
        s.insert(key);
    } else if let Some(s) = g.as_mut() {
        s.remove(&key);
    }
}

fn ram_note_disagreement(key: u64, iou: f32) {
    let mut d = DISAGREE.lock().unwrap_or_else(PoisonError::into_inner);
    d.retain(|(k, _)| *k != key);
    d.push((key, iou));
    if d.len() > DISAGREE_KEPT {
        d.drain(..DISAGREE_KEPT / 4);
    }
}

/// Keep `iou` as the two-pass score of the frame whose mask key is `key`: in RAM
/// and in `disk` (`None`: RAM only), so it survives a restart.
pub fn note_disagreement_in(disk: Option<&FileStore>, key: u64, iou: f32) {
    if !iou.is_finite() {
        return;
    }
    ram_note_disagreement(key, iou);
    set_unscored(&NO_SCORE, key, false);
    if let Some(d) = disk {
        d.put(score_key(key), Codec::RAW, &score_bytes(iou));
    }
}

/// The two-pass score of the frame whose mask key is `key`, from RAM or `disk`
/// (`None`: not scored — never "they agree").
pub fn disagreement_in(disk: Option<&FileStore>, key: u64) -> Option<f32> {
    if let Some(v) = ram_disagreement(key) {
        return Some(v);
    }
    let disk = disk?;
    if is_unscored(&NO_SCORE, key) {
        return None;
    }
    let Some(v) = disk.get(score_key(key)).and_then(|raw| score_of(&raw)) else {
        set_unscored(&NO_SCORE, key, true);
        return None;
    };
    ram_note_disagreement(key, v);
    Some(v)
}

/// Drop the two-pass scores of these mask keys from RAM only (tests: a restart).
#[cfg(test)]
pub(crate) fn forget_scores_in_ram(keys: &[u64]) {
    DISAGREE.lock().unwrap_or_else(PoisonError::into_inner).retain(|(k, _)| !keys.contains(k));
}

pub(crate) fn score_store() -> Option<Arc<FileStore>> {
    effectcraft_cachestore::store(Kind::CutoutEmbeddings)
}

/// The IoU of two masks (≥ half in), the second sampled at the first's size.
pub fn mask_iou(a: &Mask, b: &Mask) -> f32 {
    let (mut i, mut u) = (0u64, 0u64);
    for y in 0..a.h {
        for x in 0..a.w {
            let p = a.matte.get(y * a.w + x).is_some_and(|v| *v >= 128);
            let (bx, by) = (x * b.w / a.w.max(1), y * b.h / a.h.max(1));
            let q = b.matte.get(by * b.w + bx).is_some_and(|v| *v >= 128);
            i += u64::from(p && q);
            u += u64::from(p || q);
        }
    }
    if u == 0 { 1.0 } else { i as f32 / u as f32 }
}

fn note_disagreement(key: u64, iou: f32) {
    note_disagreement_in(score_store().as_deref(), key, iou);
}

/// A propagation pass made `mask` for `req`'s frame: the frame's own mask when the
/// pass `governs` it (stored by the caller), else the other pass's: the IoU of the two is kept as
/// the frame's [`disagreement`] as soon as both exist. a kept mask's score stays
/// (a mask made again lost it: [`put_mask`]).
pub fn note_pass_mask(req: &CutoutReq, mask: Arc<Mask>, governs: bool) {
    let key = mask_key(req);
    if governs {
        let other = {
            let mut o = OTHER.lock().unwrap_or_else(PoisonError::into_inner);
            o.iter().position(|(k, _)| *k == key).map(|i| o.swap_remove(i).1)
        };
        if let Some(other) = other {
            note_disagreement(key, mask_iou(&mask, &other));
        }
    } else if let Some(own) = self::mask(req) {
        if disagreement(req).is_none() {
            note_disagreement(key, mask_iou(&own, &mask));
        }
    } else {
        note_other_pass_mask(req, mask);
    }
}

/// Keep `mask`, made by the pass `req`'s frame isn't governed by, for the governing
/// pass (RAM). What [`note_pass_mask`] does while the frame has no mask, and [`crate::cutout_prop`]
/// when the governing pass is still to run: it will replace the mask the frame has.
pub fn note_other_pass_mask(req: &CutoutReq, mask: Arc<Mask>) {
    let key = mask_key(req);
    let mut o = OTHER.lock().unwrap_or_else(PoisonError::into_inner);
    o.retain(|(k, _)| *k != key);
    o.push((key, mask));
    if o.len() > OTHER_KEPT {
        o.remove(0);
    }
}

/// The IoU of the masks the two passes through `req`'s frame made (1: they agree),
/// once both ran (in this session or, with a cache root, an earlier one; `None`:
/// not scored).
pub fn disagreement(req: &CutoutReq) -> Option<f32> {
    disagreement_in(score_store().as_deref(), mask_key(req))
}

// ---------------------------------------------------------------- confidence

/// The model's IoU estimate of a frame's mask, by the frame's mask key (RAM; in
/// front of the cache root's store, [`iou_key`]).
static IOU: Mutex<Option<HashMap<u64, f32>>> = Mutex::new(None);
/// The part of the frame a frame's mask covers, by the frame's mask key (RAM; dropped when a mask
/// is put under the key).
static AREA: Mutex<Option<HashMap<u64, f32>>> = Mutex::new(None);
const STATS_KEPT: usize = 262_144;

fn note_in(table: &Mutex<Option<HashMap<u64, f32>>>, key: u64, v: f32) {
    let mut t = table.lock().unwrap_or_else(PoisonError::into_inner);
    let t = t.get_or_insert_with(HashMap::new);
    if t.len() >= STATS_KEPT {
        t.clear();
    }
    t.insert(key, v);
}

fn read_in(table: &Mutex<Option<HashMap<u64, f32>>>, key: u64) -> Option<f32> {
    table.lock().unwrap_or_else(PoisonError::into_inner).as_ref()?.get(&key).copied()
}

fn forget_area(key: u64) {
    if let Some(t) = AREA.lock().unwrap_or_else(PoisonError::into_inner).as_mut() {
        t.remove(&key);
    }
}

/// 3388 on the problem frames: drop everything a pass or a decode read
/// without a failed AI step noted about these frames' masks (by [`mask_key`]): the IoU estimates,
/// the areas, the two passes' agreement and a pass's mask waiting for the governing one.
pub fn forget_stats(keys: impl IntoIterator<Item = u64>) {
    let keys: std::collections::HashSet<u64> = keys.into_iter().collect();
    if keys.is_empty() {
        return;
    }
    for t in [&IOU, &AREA] {
        if let Some(t) = t.lock().unwrap_or_else(PoisonError::into_inner).as_mut() {
            t.retain(|k, _| !keys.contains(k));
        }
    }
    DISAGREE.lock().unwrap_or_else(PoisonError::into_inner).retain(|(k, _)| !keys.contains(k));
    OTHER.lock().unwrap_or_else(PoisonError::into_inner).retain(|(k, _)| !keys.contains(k));
    // And the scores kept on disk.
    if let Some(d) = score_store() {
        for k in &keys {
            d.remove(score_key(*k));
            d.remove(iou_key(*k));
        }
    }
}

/// Drop the IoU estimate and the two-pass score of the frame whose mask key is
/// `key` (RAM and disk): its mask is being made, again or for the first time. A mask the other pass
/// left waiting stays.
fn forget_scores(key: u64) {
    if let Some(t) = IOU.lock().unwrap_or_else(PoisonError::into_inner).as_mut() {
        t.remove(&key);
    }
    DISAGREE.lock().unwrap_or_else(PoisonError::into_inner).retain(|(k, _)| *k != key);
    if let Some(d) = score_store() {
        d.remove(score_key(key));
        d.remove(iou_key(key));
    }
}

/// Keep the model's IoU estimate of `req`'s frame's mask (for its problem frames).
pub fn note_iou(req: &CutoutReq, iou: f32) {
    note_iou_in(score_store().as_deref(), req, iou);
}

/// The model's IoU estimate of `req`'s frame's mask.
pub fn iou(req: &CutoutReq) -> Option<f32> {
    iou_in(score_store().as_deref(), req)
}

/// [`note_iou`] with the disk store `disk` (`None`: RAM only).
pub fn note_iou_in(disk: Option<&FileStore>, req: &CutoutReq, iou: f32) {
    if iou.is_finite() {
        note_in(&IOU, mask_key(req), iou);
        set_unscored(&NO_IOU, mask_key(req), false);
        if let Some(d) = disk {
            d.put(iou_key(mask_key(req)), Codec::RAW, &score_bytes(iou));
        }
    }
}

/// [`iou`] from RAM or `disk` (an earlier session's).
pub fn iou_in(disk: Option<&FileStore>, req: &CutoutReq) -> Option<f32> {
    let key = mask_key(req);
    if let Some(v) = read_in(&IOU, key) {
        return Some(v);
    }
    let disk = disk?;
    if is_unscored(&NO_IOU, key) {
        return None;
    }
    let Some(v) = disk.get(iou_key(key)).and_then(|raw| score_of(&raw)) else {
        set_unscored(&NO_IOU, key, true);
        return None;
    };
    note_in(&IOU, key, v);
    Some(v)
}

/// The key a frame's IoU estimate is kept under beside its two-pass score (the
/// same entry layout, [`score_bytes`]).
fn iou_key(mask_key: u64) -> Key {
    let mut h = KeyHasher::new();
    h.write_str("ec.cutout.iou");
    h.write_u64(1);
    h.write_u64(mask_key);
    h.finish()
}

/// Drop the IoU estimates of these mask keys from RAM only (tests: a restart).
#[cfg(test)]
pub(crate) fn forget_iou_in_ram(keys: &[u64]) {
    if let Some(t) = IOU.lock().unwrap_or_else(PoisonError::into_inner).as_mut() {
        t.retain(|k, _| !keys.contains(k));
    }
}

/// The part of a mask at or above half (0-1).
pub fn mask_area(m: &Mask) -> f32 {
    if m.matte.is_empty() {
        return 0.0;
    }
    m.matte.iter().filter(|v| **v >= 128).count() as f32 / m.matte.len() as f32
}

/// The part of the frame `req`'s frame's own mask covers (`None`: no mask yet).
pub fn area(req: &CutoutReq) -> Option<f32> {
    // A frame whose mask is gone (evicted, purged) isn't judged.
    if !mask_known(req) {
        return None;
    }
    let key = mask_key(req);
    // The noted area first: no mask read (a file) for a frame measured already.
    if let Some(a) = read_in(&AREA, key) {
        return Some(a);
    }
    let m = mask(req)?;
    let a = mask_area(&m);
    note_in(&AREA, key, a);
    Some(a)
}

// ---------------------------------------------------------------- embeddings

/// The image encoder's output for one source frame (flattened NCHW, as the worker returns it).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Embedding {
    /// The top-level features.
    pub top: Vec<f32>,
    /// The two high-resolution feature maps.
    pub high_res_0: Vec<f32>,
    pub high_res_1: Vec<f32>,
}

impl Embedding {
    fn bytes(&self) -> usize {
        (self.top.len() + self.high_res_0.len() + self.high_res_1.len()) * 4
    }

    /// The disk entry: version, the three lengths (u32 LE), then the values as float16.
    fn encode(&self) -> Vec<u8> {
        let mut v = Vec::with_capacity(16 + self.bytes() / 2);
        v.extend_from_slice(&EMBED_VERSION.to_le_bytes());
        for t in [&self.top, &self.high_res_0, &self.high_res_1] {
            v.extend_from_slice(&(t.len() as u32).to_le_bytes());
        }
        for t in [&self.top, &self.high_res_0, &self.high_res_1] {
            v.extend_from_slice(&quant::f16_encode(t));
        }
        v
    }

    fn decode(raw: &[u8]) -> Option<Embedding> {
        let word = |i: usize| raw.get(i..i + 4).and_then(|b| b.try_into().ok()).map(u32::from_le_bytes);
        if word(0)? != EMBED_VERSION {
            return None;
        }
        let lens = [word(4)? as usize, word(8)? as usize, word(12)? as usize];
        let all = quant::f16_decode(raw.get(16..)?)?;
        if all.len() != lens.iter().try_fold(0usize, |a, n| a.checked_add(*n))? {
            return None;
        }
        let (top, rest) = all.split_at(lens[0]);
        let (h0, h1) = rest.split_at(lens[1]);
        Some(Embedding { top: top.to_vec(), high_res_0: h0.to_vec(), high_res_1: h1.to_vec() })
    }
}

/// The key of an embedding: the source, its frame, the model.
pub fn embedding_key(stamp: u64, frame: i64, model: &str) -> Key {
    let mut h = KeyHasher::new();
    h.write_str("ec.cutout.embedding");
    h.write_u64(1);
    h.write_u64(stamp);
    h.write_u64(frame as u64);
    h.write_str(model);
    h.finish()
}

struct Ram {
    map: VecDeque<(Key, Arc<Embedding>)>,
    bytes: usize,
}

static RAM: Mutex<Ram> = Mutex::new(Ram { map: VecDeque::new(), bytes: 0 });

fn ram_put(key: Key, e: Arc<Embedding>, cap: usize) {
    let mut r = RAM.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(i) = r.map.iter().position(|(k, _)| *k == key)
        && let Some((_, old)) = r.map.remove(i)
    {
        r.bytes = r.bytes.saturating_sub(old.bytes());
    }
    r.bytes += e.bytes();
    r.map.push_back((key, e));
    while r.bytes > cap && r.map.len() > 1 {
        let Some((_, old)) = r.map.pop_front() else { break };
        r.bytes = r.bytes.saturating_sub(old.bytes());
    }
}

fn ram_get(key: Key) -> Option<Arc<Embedding>> {
    let mut r = RAM.lock().unwrap_or_else(PoisonError::into_inner);
    let i = r.map.iter().position(|(k, _)| *k == key)?;
    let hit = r.map.remove(i)?;
    let e = hit.1.clone();
    r.map.push_back(hit);
    Some(e)
}

/// Drop every embedding kept in RAM (Edit ▸ Purge; tests).
pub fn purge_embeddings() {
    let mut r = RAM.lock().unwrap_or_else(PoisonError::into_inner);
    r.map.clear();
    r.bytes = 0;
}

/// Drop the embedding of `(stamp, frame, model)` from RAM and the cache
/// root's store (one computed from a frame read without a failed AI step).
pub fn forget_embedding(stamp: u64, frame: i64, model: &str) {
    let key = embedding_key(stamp, frame, model);
    if let Some(d) = effectcraft_cachestore::store(Kind::CutoutEmbeddings) {
        d.remove(key);
    }
    let mut r = RAM.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(i) = r.map.iter().position(|(k, _)| *k == key)
        && let Some((_, old)) = r.map.remove(i)
    {
        r.bytes = r.bytes.saturating_sub(old.bytes());
    }
}

/// Keep `e` as the embedding of `(stamp, frame, model)`: in RAM and in the cache root's store.
pub fn put_embedding(stamp: u64, frame: i64, model: &str, e: Embedding) -> Arc<Embedding> {
    put_embedding_in(effectcraft_cachestore::store(Kind::CutoutEmbeddings).as_deref(), stamp, frame, model, e)
}

/// The embedding of `(stamp, frame, model)`, from RAM or the cache root's store.
pub fn embedding(stamp: u64, frame: i64, model: &str) -> Option<Arc<Embedding>> {
    embedding_in(effectcraft_cachestore::store(Kind::CutoutEmbeddings).as_deref(), stamp, frame, model)
}

/// [`put_embedding`] with the disk store `disk` (`None`: RAM only).
pub fn put_embedding_in(disk: Option<&FileStore>, stamp: u64, frame: i64, model: &str, e: Embedding) -> Arc<Embedding> {
    let key = embedding_key(stamp, frame, model);
    if let Some(d) = disk {
        d.put(key, Codec::for_precision(Precision::F16), &e.encode());
    }
    let e = Arc::new(e);
    ram_put(key, e.clone(), if disk.is_some() { RAM_WITH_DISK } else { RAM_HEADLESS });
    e
}

/// [`embedding`] with the disk store `disk`.
pub fn embedding_in(disk: Option<&FileStore>, stamp: u64, frame: i64, model: &str) -> Option<Arc<Embedding>> {
    let key = embedding_key(stamp, frame, model);
    if let Some(e) = ram_get(key) {
        return Some(e);
    }
    let e = Arc::new(Embedding::decode(&disk?.get(key)?)?);
    ram_put(key, e.clone(), RAM_WITH_DISK);
    Some(e)
}

// ---------------------------------------------------------------- anchor logits

/// The disk entry of an anchor's logits: this version, the prompt hash they were
/// made with (u64 LE), the count (u32 LE), the count of the mask prompt the
/// decode started from (u32 LE, 0: none), then the values and that prompt (f32 LE, exact: a restart
/// gives the same mask prompt, and a decode from the same start gives the same mask).
const LOGITS_VERSION: u32 = 1;
const LOGITS_MAX: usize = 1 << 20;

/// The key an anchor's latest logits are kept under beside its embedding (the
/// prompt hash is in the entry: a decode with other prompts replaces it).
pub(crate) fn logits_key(stamp: u64, object: u32, frame: i64, model: &str) -> Key {
    let mut h = KeyHasher::new();
    h.write_str("ec.cutout.logits");
    h.write_u64(1);
    h.write_u64(stamp);
    h.write_u64(u64::from(object));
    h.write_u64(frame as u64);
    h.write_str(model);
    h.finish()
}

fn logits_bytes(prompts: u64, v: &[f32], from: &[f32]) -> Vec<u8> {
    let mut b = Vec::with_capacity(20 + (v.len() + from.len()) * 4);
    b.extend_from_slice(&LOGITS_VERSION.to_le_bytes());
    b.extend_from_slice(&prompts.to_le_bytes());
    b.extend_from_slice(&(v.len() as u32).to_le_bytes());
    b.extend_from_slice(&(from.len() as u32).to_le_bytes());
    for x in v.iter().chain(from) {
        b.extend_from_slice(&x.to_le_bytes());
    }
    b
}

/// A logits entry: the prompt hash, the values and the mask prompt they were made from.
struct LogitsEntry {
    prompts: u64,
    values: Vec<f32>,
    from: Option<Vec<f32>>,
}

fn logits_of(raw: &[u8]) -> Option<LogitsEntry> {
    let version = u32::from_le_bytes(raw.get(0..4)?.try_into().ok()?);
    let prompts = u64::from_le_bytes(raw.get(4..12)?.try_into().ok()?);
    let n = u32::from_le_bytes(raw.get(12..16)?.try_into().ok()?) as usize;
    let m = u32::from_le_bytes(raw.get(16..20)?.try_into().ok()?) as usize;
    let body = raw.get(20..)?;
    if version != LOGITS_VERSION || n > LOGITS_MAX || m > LOGITS_MAX || body.len() != (n + m) * 4 {
        return None;
    }
    let mut v: Vec<f32> = body.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
    if !v.iter().all(|x| x.is_finite()) {
        return None;
    }
    let from = v.split_off(n);
    Some(LogitsEntry { prompts, values: v, from: (!from.is_empty()).then_some(from) })
}

/// Keep the logits an anchor's decode made with the prompts hashing to `prompts`
/// (and the mask prompt `from` it started from) in `disk`, replacing the
/// anchor's earlier entry.
#[allow(clippy::too_many_arguments)]
pub fn put_logits_in(disk: Option<&FileStore>, stamp: u64, object: u32, frame: i64, model: &str, prompts: u64, v: &[f32], from: Option<&[f32]>) {
    let from = from.unwrap_or_default();
    if let Some(d) = disk
        && !v.is_empty()
        && v.len() <= LOGITS_MAX
        && from.len() <= LOGITS_MAX
    {
        d.put(logits_key(stamp, object, frame, model), Codec::RAW, &logits_bytes(prompts, v, from));
    }
}

/// The anchor's logits in `disk`, when they were made with the prompts hashing to
/// `prompts`.
pub fn logits_in(disk: Option<&FileStore>, stamp: u64, object: u32, frame: i64, model: &str, prompts: u64) -> Option<Vec<f32>> {
    let e = logits_of(&disk?.get(logits_key(stamp, object, frame, model))?)?;
    (e.prompts == prompts).then_some(e.values)
}

/// The mask prompt the decode of the anchor's entry in `disk` started from
/// (the outer `None`: no entry for the prompts hashing to `prompts`; the inner one: it started
/// from none).
pub fn logits_from_in(disk: Option<&FileStore>, stamp: u64, object: u32, frame: i64, model: &str, prompts: u64) -> Option<Option<Vec<f32>>> {
    let e = logits_of(&disk?.get(logits_key(stamp, object, frame, model))?)?;
    (e.prompts == prompts).then_some(e.from)
}

/// Drop the anchor's logits from `disk` (`prompts`: only when made with those).
pub fn forget_logits_in(disk: Option<&FileStore>, stamp: u64, object: u32, frame: i64, model: &str, prompts: Option<u64>) {
    let Some(d) = disk else { return };
    let key = logits_key(stamp, object, frame, model);
    if prompts.is_none_or(|p| d.get(key).and_then(|raw| logits_of(&raw)).is_none_or(|e| e.prompts == p)) {
        d.remove(key);
    }
}

// ---------------------------------------------------------------- soft alphas

/// Soft alpha entry layout version.
const SOFT_VERSION: u32 = 1;
/// RAM kept for soft alphas (the disk entries in `cutoutMasks` stay).
const RAM_SOFT: usize = 256 << 20;

/// The cache key of the soft alpha the effect keys `key`
/// (`autocutout::edges`: the object's mask request, the matting model, Edge Width, the strokes).
pub fn soft_key(key: u64) -> Key {
    let mut h = KeyHasher::new();
    h.write_str("ec.cutout.softAlpha");
    h.write_u64(u64::from(SOFT_VERSION));
    h.write_u64(key);
    h.finish()
}

fn soft_encode(a: &SoftAlpha) -> Vec<u8> {
    let mut v = Vec::with_capacity(12 + a.data.len());
    v.extend_from_slice(&SOFT_VERSION.to_le_bytes());
    v.extend_from_slice(&(a.w as u32).to_le_bytes());
    v.extend_from_slice(&(a.h as u32).to_le_bytes());
    v.extend_from_slice(&a.data);
    v
}

fn soft_decode(raw: &[u8]) -> Option<SoftAlpha> {
    let word = |i: usize| raw.get(i..i + 4).and_then(|b| b.try_into().ok()).map(u32::from_le_bytes);
    if word(0)? != SOFT_VERSION {
        return None;
    }
    let (w, h) = (word(4)? as usize, word(8)? as usize);
    let data = raw.get(12..)?;
    let n = w.checked_mul(h).filter(|n| *n > 0 && *n <= effectcraft_track::roto::rle::MAX_PLANE_BYTES)?;
    (data.len() == n).then(|| SoftAlpha { w, h, data: data.to_vec() })
}

struct SoftRam {
    map: VecDeque<(u64, Arc<SoftAlpha>)>,
    bytes: usize,
}

static SOFT: Mutex<SoftRam> = Mutex::new(SoftRam { map: VecDeque::new(), bytes: 0 });

fn soft_ram_put(key: u64, a: Arc<SoftAlpha>) {
    let mut r = SOFT.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(i) = r.map.iter().position(|(k, _)| *k == key)
        && let Some((_, old)) = r.map.remove(i)
    {
        r.bytes = r.bytes.saturating_sub(old.data.len());
    }
    r.bytes += a.data.len();
    r.map.push_back((key, a));
    while r.bytes > RAM_SOFT && r.map.len() > 1 {
        let Some((_, old)) = r.map.pop_front() else { break };
        r.bytes = r.bytes.saturating_sub(old.data.len());
    }
}

fn soft_ram_get(key: u64) -> Option<Arc<SoftAlpha>> {
    let r = SOFT.lock().unwrap_or_else(PoisonError::into_inner);
    r.map.iter().find(|(k, _)| *k == key).map(|(_, a)| a.clone())
}

/// Keep `a` as the soft alpha `key` (RAM and the cache root's `cutoutMasks` store
/// `disk`); a damaged plane is refused. Bumps the [`epoch`] (the viewer draws the soft edge).
pub fn put_soft_in(disk: Option<&FileStore>, key: u64, a: SoftAlpha) -> Option<Arc<SoftAlpha>> {
    let n = a.w.checked_mul(a.h).filter(|n| *n > 0 && *n <= effectcraft_track::roto::rle::MAX_PLANE_BYTES)?;
    if a.data.len() != n {
        return None;
    }
    let _change = Change::begin();
    if let Some(d) = disk {
        d.put(soft_key(key), Codec::for_precision(Precision::U8), &soft_encode(&a));
    }
    let a = Arc::new(a);
    soft_ram_put(key, a.clone());
    EPOCH.fetch_add(1, Ordering::SeqCst);
    Some(a)
}

/// The soft alpha `key`, from RAM or `disk`.
pub fn soft_in(disk: Option<&FileStore>, key: u64) -> Option<Arc<SoftAlpha>> {
    if let Some(a) = soft_ram_get(key) {
        return Some(a);
    }
    let a = Arc::new(soft_decode(&disk?.get(soft_key(key))?)?);
    soft_ram_put(key, a.clone());
    Some(a)
}

fn soft_store() -> Option<Arc<FileStore>> {
    effectcraft_cachestore::store(Kind::CutoutMasks)
}

/// [`put_soft_in`] with the cache root's store.
pub fn put_soft(key: u64, a: SoftAlpha) -> Option<Arc<SoftAlpha>> {
    put_soft_in(soft_store().as_deref(), key, a)
}

/// [`soft_in`] with the cache root's store.
pub fn soft(key: u64) -> Option<Arc<SoftAlpha>> {
    soft_in(soft_store().as_deref(), key)
}

/// Drop the soft alphas `keys` (RAM and disk): what a refine job made under a
/// failed AI step. Bumps the [`epoch`] when one went.
pub fn forget_soft_in(disk: Option<&FileStore>, keys: &[u64]) {
    let _change = Change::begin();
    let mut gone = false;
    {
        let mut r = SOFT.lock().unwrap_or_else(PoisonError::into_inner);
        let before = r.map.len();
        r.map.retain(|(k, _)| !keys.contains(k));
        r.bytes = r.map.iter().map(|(_, a)| a.data.len()).sum();
        gone |= r.map.len() != before;
    }
    if let Some(d) = disk {
        for k in keys {
            gone |= d.remove(soft_key(*k));
        }
    }
    if gone {
        EPOCH.fetch_add(1, Ordering::SeqCst);
    }
}

/// [`forget_soft_in`] with the cache root's store.
pub fn forget_soft(keys: &[u64]) {
    forget_soft_in(soft_store().as_deref(), keys);
}

/// Drop every soft alpha kept in RAM (Edit ▸ Purge; tests).
pub fn purge_soft() {
    let mut r = SOFT.lock().unwrap_or_else(PoisonError::into_inner);
    r.map.clear();
    r.bytes = 0;
}

#[cfg(test)]
#[path = "cutout_store_tests.rs"]
mod tests;
