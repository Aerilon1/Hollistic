//! The identity of the files effects read.
//!
//! Apply Color LUT, Lumetri's Input LUT and Look, OCIO File Transform and an OCIO config (with the
//! LUTs it names) read a file by path and keep the parse. [`Loaded`] keeps each parse with the
//! [`Stamp`] (size and modified time) of every file it read, and parses again once one changes: an
//! edited `.cube` is used without restarting the app. The render caches' keys fold the same stamps
//! ([`layer_files_key`]: the layer key, which is also the disk tier's, and the comp content key),
//! so a layer whose LUT was edited renders again, also when an export or a later session would
//! otherwise read its old entry from the disk cache.
//!
//! A stat costs microseconds (more under an antivirus' file filter), and the keys are asked for
//! many times a frame, so [`stamp`] trusts one for [`FRESH`]: one stat per file per window, however
//! many layers, frames or threads ask. A file edited on disk shows within that window.

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{LazyLock, Mutex, PoisonError};
use std::time::{Duration, Instant, UNIX_EPOCH};

use effectcraft_keyframe::Value;
use effectcraft_project::{GroupKind, Layer, Node, PropGroup, Property};

/// How long a file's stamp is trusted before it is stat'ed again.
pub const FRESH: Duration = Duration::from_millis(250);

/// A file's size and modified time (nanoseconds since the Unix epoch; 0 when the system gives none).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Stamp {
    pub len: u64,
    pub modified: u64,
}

/// Effect parameters that name a file the effect reads: `(effect, parameter path)` (a nested
/// parameter's path is its groups' match ids joined by `/`, as in [`crate::Params`]). A
/// test checks every `ParamUi::File`
/// parameter of the registry is here.
pub const FILE_PARAMS: &[(&str, &str)] = &[
    ("ec.utility.applylut", "lut"),
    ("ec.color.lumetri", "basicCorrection/inputLutFile"),
    ("ec.color.lumetri", "creative/lookFile"),
    // Mocha Shape's `shapeData` is a hidden parameter (`ParamUi::Hidden`), not a
    // `ParamUi::File`, so `every_file_parameter_is_listed` can't find it: it is listed by hand.
    ("ec.obsolete.mochashape", "shapeData"),
];

static STATS: AtomicU64 = AtomicU64::new(0);

type Stamps = Mutex<HashMap<String, (Instant, Option<Stamp>)>>;
static STAMPS: LazyLock<Stamps> = LazyLock::new(|| Mutex::new(HashMap::new()));

/// How many times a file was stat'ed (tests count them).
pub fn stat_count() -> u64 {
    STATS.load(Ordering::Relaxed)
}

fn stat(path: &str) -> Option<Stamp> {
    STATS.fetch_add(1, Ordering::Relaxed);
    let md = std::fs::metadata(path).ok()?;
    let modified = md.modified().ok().and_then(|t| t.duration_since(UNIX_EPOCH).ok()).map_or(0, |d| d.as_nanos() as u64);
    Some(Stamp { len: md.len(), modified })
}

/// `path`'s stamp (`None`: no such file), stat'ed at most once per [`FRESH`].
pub fn stamp(path: &str) -> Option<Stamp> {
    let path = path.trim();
    if path.is_empty() {
        return None;
    }
    let now = Instant::now();
    if let Some((at, s)) = STAMPS.lock().unwrap_or_else(PoisonError::into_inner).get(path)
        && now.saturating_duration_since(*at) < FRESH
    {
        return *s;
    }
    let s = stat(path);
    record(&mut STAMPS.lock().unwrap_or_else(PoisonError::into_inner), path, now, s)
}

static CHANGES: AtomicU64 = AtomicU64::new(0);

/// How many times a kept stamp was seen to change (or the stamps were
/// forgotten). Caches that don't key by the stamps (`sampleImage`'s pixels) start afresh when it
/// moves.
pub fn changes() -> u64 {
    CHANGES.load(Ordering::Acquire)
}

/// Keep `s`, stat'ed just after `at`, unless a stat begun later is kept already, and return the
/// stamp kept (the stamps every thread sees only move forward. A slow stat
/// begun before an edit must not bring the old stamp back after a faster one saw the new: a key
/// folding the new stamp would then cache pixels of the old parse for good.
fn record(m: &mut HashMap<String, (Instant, Option<Stamp>)>, path: &str, at: Instant, s: Option<Stamp>) -> Option<Stamp> {
    match m.get(path) {
        Some((kept_at, kept)) if *kept_at > at => return *kept,
        Some((_, kept)) if *kept != s => {
            CHANGES.fetch_add(1, Ordering::AcqRel);
        }
        _ => {}
    }
    if m.len() >= 4096 {
        m.clear();
        CHANGES.fetch_add(1, Ordering::AcqRel);
    }
    m.insert(path.to_string(), (at, s));
    s
}

thread_local! {
    /// The files read by the loads running on this thread, innermost last ([`Loaded::get`]).
    static READS: RefCell<Vec<Vec<String>>> = const { RefCell::new(Vec::new()) };
}

/// `path` was read: it counts for every load running on this thread.
fn note(paths: &[String]) {
    READS.with(|r| {
        if let Some(top) = r.borrow_mut().last_mut() {
            top.extend(paths.iter().cloned());
        }
    });
}

/// `load()` and the files it read through a [`Loaded`].
fn collect<T>(load: impl FnOnce() -> T) -> (T, Vec<String>) {
    struct Pop;
    impl Drop for Pop {
        fn drop(&mut self) {
            READS.with(|r| r.borrow_mut().pop());
        }
    }
    READS.with(|r| r.borrow_mut().push(Vec::new()));
    let pop = Pop;
    let v = load();
    let read = READS.with(|r| r.borrow_mut().last_mut().map(std::mem::take).unwrap_or_default());
    drop(pop);
    (v, read)
}

struct Entry<T> {
    /// The files the parse was made from (its own first) and their stamps then.
    files: Vec<(String, Option<Stamp>)>,
    value: T,
}

/// Parses kept by source (a path, or inline text), each with the stamps of the files it read.
pub struct Loaded<T> {
    map: Mutex<HashMap<String, Entry<T>>>,
}

impl<T: Clone> Default for Loaded<T> {
    fn default() -> Self {
        Loaded { map: Mutex::new(HashMap::new()) }
    }
}

impl<T: Clone> Loaded<T> {
    /// The parse of `src`: the kept one while the files it read are unchanged, else `load()`.
    /// `path`: the file `src` names (`None` for inline text).
    pub fn get(&self, src: &str, path: Option<&str>, load: impl FnOnce() -> T) -> T {
        // The stamps are checked unlocked: a stat (a slow or offline drive) never holds up the
        // other threads' loads.
        let kept = self.map.lock().unwrap_or_else(PoisonError::into_inner).get(src).map(|e| (e.value.clone(), e.files.clone()));
        if let Some((v, files)) = kept
            && files.iter().all(|(p, s)| stamp(p) == *s)
        {
            note(&files.into_iter().map(|(p, _)| p).collect::<Vec<_>>());
            return v;
        }
        // Stamp before reading, so an edit made while it parses is read again next time.
        let own = path.map(|p| (p.trim().to_string(), stamp(p)));
        let (value, read) = collect(load);
        let mut files: Vec<(String, Option<Stamp>)> = own.into_iter().collect();
        for p in read {
            if !files.iter().any(|(q, _)| *q == p) {
                let s = stamp(&p);
                files.push((p, s));
            }
        }
        let paths: Vec<String> = files.iter().map(|(p, _)| p.clone()).collect();
        note(&paths);
        let mut m = self.map.lock().unwrap_or_else(PoisonError::into_inner);
        if m.len() >= 256 {
            m.clear();
        }
        m.insert(src.to_string(), Entry { files, value: value.clone() });
        value
    }
}

/// The parses of `mocha_shape::load` (shape data in a file; inline JSON is unstamped).
/// (the LUT / OCIO parses moved to upstream's `file_cache`, #3493 / #3538.)
pub(crate) static SHAPES: LazyLock<Loaded<Option<std::sync::Arc<Vec<crate::mocha_shape::MochaShape>>>>> = LazyLock::new(Loaded::default);

/// Whether a Color LUT parameter's text is an inline `.cube` rather than a path: it
/// has a line break, or its first word is a `.cube` keyword (`TITLE`, `LUT_1D_SIZE`,
/// `LUT_3D_SIZE`, `DOMAIN_MIN` / `DOMAIN_MAX`) or starts a `#` comment. A path may contain
/// `LUT_` (`C:\Grades\Film_LUT_v2.cube`), so the text is not searched for it.
pub fn is_inline_lut(src: &str) -> bool {
    if src.contains('\n') {
        return true;
    }
    let word = src.split_whitespace().next().unwrap_or("");
    word.starts_with('#') || word.starts_with("DOMAIN_") || matches!(word, "TITLE" | "LUT_1D_SIZE" | "LUT_3D_SIZE")
}

/// Whether a Mocha Shape's `shapeData` is inline JSON rather than a path.
pub fn is_inline_shapes(src: &str) -> bool {
    let s = src.trim_start();
    s.starts_with('{') || s.starts_with('[')
}

/// Whether the value of parameter `param` names a file (not inline `.cube` / config / JSON text).
fn is_path(param: &str, s: &str) -> bool {
    !s.trim().is_empty()
        && !s.contains('\n')
        && match param {
            "lut" | "inputLutFile" | "lookFile" => !is_inline_lut(s),
            "shapeData" => !is_inline_shapes(s),
            _ => true,
        }
}

/// The parameter at `path` (`a/b/c`) in effect group `g`.
fn param<'a>(g: &'a PropGroup, path: &str) -> Option<&'a Property> {
    let (groups, last) = path.rsplit_once('/').map_or(("", path), |(a, b)| (a, b));
    let mut g = g;
    for part in groups.split('/').filter(|s| !s.is_empty()) {
        g = g.sub(part)?;
    }
    g.children.iter().find_map(|c| match c {
        Node::Prop(p) if p.match_id == last => Some(p),
        _ => None,
    })
}

fn fnv(h: u64, bytes: &[u8]) -> u64 {
    bytes.iter().fold(h, |h, b| (h ^ u64::from(*b)).wrapping_mul(0x0100_0000_01b3))
}

fn fnv_stamp(h: u64, s: Option<Stamp>) -> u64 {
    match s {
        Some(s) => fnv(fnv(fnv(h, &[1]), &s.len.to_le_bytes()), &s.modified.to_le_bytes()),
        None => fnv(h, &[0]),
    }
}

/// The identity of file `path`, which an effect reads.
fn source_identity(h: u64, path: &str) -> u64 {
    let path = path.trim();
    let h = fnv(fnv(h, path.as_bytes()), &[0xff]);
    fnv_stamp(h, stamp(path))
}

/// The identity of the files `layer`'s effects read (only its first `effects` effects, when
/// given; disabled effects and a layer with its Effects switch off read none): the stamps of
/// every [`FILE_PARAMS`] value that names a file. `None` when they read no file, so the keys of
/// such layers are as before. Stable across runs (the disk cache's keys fold it).
pub fn layer_files_key(layer: &Layer, effects: Option<usize>) -> Option<u64> {
    if !layer.switches.effects {
        return None;
    }
    let fx = layer.effects()?;
    let mut h: Option<u64> = None;
    for g in fx.groups().take(effects.unwrap_or(usize::MAX)).filter(|g| g.enabled) {
        let GroupKind::Effect { effect } = &g.kind else { continue };
        for (_, path) in FILE_PARAMS.iter().filter(|(id, _)| id == effect) {
            let Some(p) = param(g, path) else { continue };
            for v in std::iter::once(&p.value).chain(p.keys.iter().map(|k| &k.value)) {
                let leaf = path.rsplit('/').next().unwrap_or(path);
                if let Value::Str(s) = v
                    && is_path(leaf, s)
                {
                    h = Some(source_identity(h.unwrap_or(0xcbf2_9ce4_8422_2325), s));
                }
            }
        }
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A stat begun before a newer kept one (a slow thread's, straddling an
    /// edit) doesn't bring the old stamp back; a later one replaces it and counts as a change.
    #[test]
    fn a_slower_older_stat_never_replaces_a_newer_stamp() {
        let mut m = HashMap::new();
        let (old, new) = (Some(Stamp { len: 10, modified: 1 }), Some(Stamp { len: 10, modified: 2 }));
        let t0 = Instant::now();
        let (t1, t2) = (t0 + Duration::from_millis(1), t0 + Duration::from_millis(2));
        assert_eq!(record(&mut m, "a.cube", t0, old), old);
        let before = changes();
        assert_eq!(record(&mut m, "a.cube", t2, new), new);
        assert!(changes() > before, "a changed stamp counts");
        // Begun at t1 (before the edit the t2 stat saw), finished last.
        assert_eq!(record(&mut m, "a.cube", t1, old), new, "the older stat replaced the newer stamp");
        assert_eq!(m.get("a.cube").map(|e| e.1), Some(new));
    }
}
