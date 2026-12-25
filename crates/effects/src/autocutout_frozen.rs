//! Remove Background's frozen frames
//! (Freeze).
//!
//! `cutout.freeze` writes the final matte of every frame of the span as a 16-bit grey PNG into a
//! sidecar folder next to the project (`<project folder>\Cutout\<name>_Cutout_<k>\`): a whole
//! shot of mattes is too big for the project file. The hidden **Frozen** parameter keeps only
//! [`Frozen`] (the folder, the frames, the checksum of the folder's [`INDEX`]); the index keeps
//! each frame's pixel checksum and the settings key it was made with ([`key`]: the parameters
//! minus the prompts and the view-only ones, the layer size, the frame rate; the model is the
//! Quality parameter). A frozen frame renders while its key matches and its file is intact,
//! ignoring the model, the mask cache and prompt edits; a missing, changed or oversized file, or
//! a changed setting, renders the live cutout instead and says so ([`Found::Live`]).

use std::collections::{BTreeMap, HashSet};
use std::sync::{Arc, Mutex, PoisonError};

use effectcraft_keyframe::Value;
use serde::{Deserialize, Serialize};

use crate::Params;
use crate::util::Plane;

/// The hidden parameter holding the [`Frozen`] JSON (empty: not frozen).
pub const FROZEN: &str = "frozen";
/// The sidecar folder's index file.
pub const INDEX: &str = "index.json";
/// The largest frozen plane decoded (bytes): Roto Brush's frozen mattes' cap (its
/// constant, no copy that could drift from it).
pub use effectcraft_track::roto::rle::MAX_PLANE_BYTES;

/// What the Frozen parameter holds.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct Frozen {
    /// The sidecar folder (absolute: the fallback).
    pub folder: String,
    /// The folder relative to the project file's folder (`/` separators; empty:
    /// unknown). The engine resolves it when the project opens, so a moved project folder keeps
    /// its frozen frames ([`Frozen::moved`]).
    pub rel: String,
    /// The first and last source frame frozen (inclusive).
    pub frames: [i64; 2],
    /// [`checksum`] of the folder's index file.
    pub checksum: String,
    /// Hollistic: made by itself after a run (playback reads it; an edit of the prompts unfreezes it).
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub auto: bool,
}

impl Frozen {
    pub fn from_json(s: &str) -> Option<Frozen> {
        if s.trim().is_empty() {
            return None;
        }
        serde_json::from_str::<Frozen>(s).ok().filter(|f| !f.folder.is_empty())
    }
    pub fn to_json(&self) -> String {
        serde_json::to_string(self).unwrap_or_default()
    }
    /// The folder to use when the project file lives in `project_dir`: the relative
    /// one when it holds this Freeze's index (and isn't the stored one), else `None` (keep `folder`).
    /// Built with the platform's separator (an unmoved project keeps the same
    /// string), plain names only (no way out of the project folder), and the index must match
    /// [`Frozen::checksum`]: after a Save As the same relative path can be another project's sidecar.
    pub fn moved(&self, project_dir: &std::path::Path) -> Option<String> {
        if self.rel.is_empty() {
            return None;
        }
        let mut dir = project_dir.to_path_buf();
        for part in self.rel.split('/') {
            let mut c = std::path::Path::new(part).components();
            if !matches!((c.next(), c.next()), (Some(std::path::Component::Normal(_)), None)) {
                return None;
            }
            dir.push(part);
        }
        let now = dir.to_string_lossy().to_string();
        if now == self.folder {
            return None;
        }
        let bytes = std::fs::read(dir.join(INDEX)).ok()?;
        (checksum(&bytes) == self.checksum).then_some(now)
    }
}

/// `folder` relative to `project_dir` (`/` separators), if it lies inside it.
pub fn relative_to(folder: &std::path::Path, project_dir: &std::path::Path) -> String {
    folder.strip_prefix(project_dir).map(|r| r.components().map(|c| c.as_os_str().to_string_lossy()).collect::<Vec<_>>().join("/")).unwrap_or_default()
}

/// One frozen frame in the index.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct Entry {
    /// [`plane_sum`] of the frame's 16-bit values.
    pub sum: String,
    /// The settings [`key`] the frame was made with.
    pub key: String,
}

/// The sidecar folder's index.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct Index {
    /// The frames' size (the layer's, in layer pixels).
    pub size: [u32; 2],
    /// Source frame → its entry.
    pub frames: BTreeMap<i64, Entry>,
}

fn fnv(h: &mut u64, bytes: &[u8]) {
    for b in bytes {
        *h ^= u64::from(*b);
        *h = h.wrapping_mul(0x0100_0000_01b3);
    }
}

const FNV0: u64 = 0xcbf2_9ce4_8422_2325;

/// The instance's frozen state (`None`: not frozen, or a damaged parameter).
pub fn frozen(params: &Params) -> Option<Frozen> {
    match params.get(FROZEN) {
        Some(Value::Str(s)) => Frozen::from_json(s),
        _ => None,
    }
}

/// Whether the instance is frozen.
pub fn is_frozen(params: &Params) -> bool {
    frozen(params).is_some()
}

/// What a frozen frame depends on (upstream's `roto::frozen_key` rule): every parameter but
/// the prompts (Data), Frozen and the view-only Output, the layer size and the frame rate. Taken
/// per frame, so an animated Choke or Feather is checked on each frame.
pub fn key(params: &Params, layer_size: [f64; 2], fps: f64) -> String {
    // Hollistic: Smooth and Shift at 0 (as projects frozen before they existed) leave the key as it was.
    let unset = |k: &str| matches!(k, "smooth" | "shift") && params.values.get(k).is_none_or(|v| v.as_f64() == 0.0);
    let mut ids: Vec<&String> = params.values.keys().filter(|k| !matches!(k.as_str(), super::DATA | FROZEN | "output") && !unset(k)).collect();
    ids.sort();
    let mut h = FNV0;
    for id in ids {
        fnv(&mut h, id.as_bytes());
        fnv(&mut h, format!("{:?}", params.values.get(id)).as_bytes());
    }
    fnv(&mut h, &layer_size[0].to_le_bytes());
    fnv(&mut h, &layer_size[1].to_le_bytes());
    fnv(&mut h, &fps.to_le_bytes());
    format!("{h:016x}")
}

/// The file of source frame `frame` in the sidecar folder.
pub fn file_name(frame: i64) -> String {
    format!("cutout_{frame:06}.png")
}

/// The checksum of a frame's 16-bit values.
pub fn plane_sum(v: &[u16]) -> String {
    let mut h = FNV0;
    for x in v {
        fnv(&mut h, &x.to_le_bytes());
    }
    format!("{h:016x}")
}

/// The checksum of the index file's bytes (what [`Frozen::checksum`] holds).
pub fn checksum(bytes: &[u8]) -> String {
    let mut h = FNV0;
    fnv(&mut h, bytes);
    format!("{h:016x}")
}

/// A matte (0–1) as 16-bit values, rounded to 1/65535.
pub fn quantize(p: &Plane) -> Vec<u16> {
    p.data.iter().map(|v| (if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 } * 65535.0).round() as u16).collect()
}

/// A 16-bit grey PNG of `v` (`w × h`).
pub fn encode(v: &[u16], w: u32, h: u32) -> Result<Vec<u8>, String> {
    use image::ImageEncoder;
    let n = (w as usize).checked_mul(h as usize).ok_or("the frame is too large")?;
    if v.len() != n || n == 0 {
        return Err("the frame's size doesn't match its values".into());
    }
    let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_ne_bytes()).collect();
    let mut out = vec![];
    image::codecs::png::PngEncoder::new(&mut out).write_image(&bytes, w, h, image::ExtendedColorType::L16).map_err(|e| e.to_string())?;
    Ok(out)
}

/// Decode a frozen PNG that must be `w × h`: its header is checked before anything is decoded
/// (a wrong size, or a plane over [`MAX_PLANE_BYTES`], is refused).
pub fn decode(bytes: &[u8], w: u32, h: u32) -> Result<Vec<u16>, String> {
    use image::ImageDecoder;
    let dec = image::codecs::png::PngDecoder::new(std::io::Cursor::new(bytes)).map_err(|e| format!("not a PNG ({e})"))?;
    let (fw, fh) = dec.dimensions();
    if (fw, fh) != (w, h) {
        return Err(format!("the frame is {fw} × {fh}, the layer {w} × {h}"));
    }
    let n = (w as usize).checked_mul(h as usize).ok_or("the frame is too large")?;
    if n.saturating_mul(2) > MAX_PLANE_BYTES || dec.total_bytes() > MAX_PLANE_BYTES as u64 {
        return Err("the frame is too large".into());
    }
    let img = image::DynamicImage::from_decoder(dec).map_err(|e| e.to_string())?;
    let v = img.into_luma16().into_raw();
    if v.len() != n {
        return Err("the frame's size doesn't match".into());
    }
    Ok(v)
}

/// What a render finds for a frame.
#[derive(Clone, Debug)]
pub enum Found {
    /// Not frozen there (no Frozen parameter, or a frame outside the frozen ones).
    No,
    /// The frozen matte (layer pixels, 0–1).
    Frame(Plane),
    /// Frozen, but this frame renders live: why.
    Live(String),
}

type Indexes = Vec<((String, String), Arc<Index>)>;
type Planes = Vec<((String, i64, String), Arc<Vec<u16>>)>;

static INDEXES: Mutex<Indexes> = Mutex::new(Vec::new());
static PLANES: Mutex<Planes> = Mutex::new(Vec::new());
static WARNED: Mutex<Option<HashSet<(String, i64)>>> = Mutex::new(None);
const PLANES_KEPT: usize = 8;

/// The index of `f`'s folder, checked against its checksum (cached while it matches).
fn index(f: &Frozen) -> Result<Arc<Index>, String> {
    let k = (f.folder.clone(), f.checksum.clone());
    let path = std::path::Path::new(&f.folder).join(INDEX);
    // A cached index whose file is gone (the folder was moved or deleted
    // while the project was open) is no index: forget it, so status and renders see it go.
    if !path.is_file() {
        forget(&f.folder);
    } else if let Some((_, i)) = INDEXES.lock().unwrap_or_else(PoisonError::into_inner).iter().find(|(x, _)| *x == k) {
        return Ok(i.clone());
    }
    let bytes = std::fs::read(&path).map_err(|e| format!("the frozen frames' index is missing ({e})"))?;
    if checksum(&bytes) != f.checksum {
        return Err("the frozen frames' index was changed".into());
    }
    let i: Index = serde_json::from_slice(&bytes).map_err(|e| format!("the frozen frames' index is damaged ({e})"))?;
    let i = Arc::new(i);
    let mut c = INDEXES.lock().unwrap_or_else(PoisonError::into_inner);
    if c.len() >= 16 {
        c.remove(0);
    }
    c.push((k, i.clone()));
    Ok(i)
}

/// Whether every frame of a frozen instance is there as frozen (its index intact; the files are
/// checked as they render). `false` when not frozen.
pub fn intact(params: &Params) -> bool {
    frozen(params).is_some_and(|f| index(&f).is_ok())
}

/// Whether every source frame in `shown` (the frames the layer shows inside the
/// cutout's span, not their min..max: Freeze writes those alone, and a sped-up layer has gaps) is
/// there as frozen: inside the frozen range and in the index. A layer lengthened or retimed after
/// Freeze also shows frames that render live.
pub fn covers(params: &Params, shown: &[i64]) -> bool {
    let Some(f) = frozen(params) else { return false };
    let Ok(i) = index(&f) else { return false };
    shown.iter().all(|k| *k >= f.frames[0] && *k <= f.frames[1] && i.frames.contains_key(k))
}

/// The frames of `shown` that a frozen instance doesn't hold (outside the
/// frozen range or the index; every frame of `shown` when the index is gone or changed): they are
/// cut by the model again. `None` when the instance isn't frozen.
pub fn missing(params: &Params, shown: &[i64]) -> Option<Vec<i64>> {
    let f = frozen(params)?;
    let Ok(i) = index(&f) else { return Some(shown.to_vec()) };
    Some(shown.iter().copied().filter(|k| *k < f.frames[0] || *k > f.frames[1] || !i.frames.contains_key(k)).collect())
}

/// Whether `frame` renders from its frozen matte with these parameters (what
/// [`lookup`] checks, without decoding the file): a setting changed since Freeze renders live.
pub fn current(params: &Params, layer_size: [f64; 2], fps: f64, frame: i64) -> bool {
    let Some(f) = frozen(params) else { return false };
    let Ok(i) = index(&f) else { return false };
    let size = [layer_size[0].round(), layer_size[1].round()];
    [f64::from(i.size[0]), f64::from(i.size[1])] == size
        && frame >= f.frames[0]
        && frame <= f.frames[1]
        && i.frames.get(&frame).is_some_and(|e| e.key == key(params, layer_size, fps))
}

/// The frozen frame `frame`'s values, checked against the index.
fn plane(f: &Frozen, i: &Index, frame: i64) -> Result<Arc<Vec<u16>>, String> {
    let e = i.frames.get(&frame).ok_or_else(|| format!("source frame {frame} wasn't frozen"))?;
    let k = (f.folder.clone(), frame, e.sum.clone());
    if let Some((_, p)) = PLANES.lock().unwrap_or_else(PoisonError::into_inner).iter().find(|(x, _)| *x == k) {
        return Ok(p.clone());
    }
    let path = std::path::Path::new(&f.folder).join(file_name(frame));
    let bytes = std::fs::read(&path).map_err(|e| format!("the frozen frame {} is missing ({e})", path.display()))?;
    let v = decode(&bytes, i.size[0], i.size[1]).map_err(|e| format!("the frozen frame {} is unusable: {e}", path.display()))?;
    if plane_sum(&v) != e.sum {
        return Err(format!("the frozen frame {} was changed", path.display()));
    }
    let v = Arc::new(v);
    let mut c = PLANES.lock().unwrap_or_else(PoisonError::into_inner);
    if c.len() >= PLANES_KEPT {
        c.remove(0);
    }
    c.push((k, v.clone()));
    Ok(v)
}

/// The frozen matte of source frame `frame` for an instance with `params` on a layer of
/// `layer_size` at `fps`. A frame that can't be used is logged once per folder and frame.
pub fn lookup(params: &Params, layer_size: [f64; 2], fps: f64, frame: i64) -> Found {
    let Some(f) = frozen(params) else { return Found::No };
    if frame < f.frames[0] || frame > f.frames[1] {
        return Found::No;
    }
    let got = index(&f).and_then(|i| {
        let size = [layer_size[0].round(), layer_size[1].round()];
        if [f64::from(i.size[0]), f64::from(i.size[1])] != size {
            return Err(format!("the layer is no longer {} × {}", i.size[0], i.size[1]));
        }
        let e = i.frames.get(&frame).ok_or_else(|| format!("source frame {frame} wasn't frozen"))?;
        if e.key != key(params, layer_size, fps) {
            return Err("a setting changed since Freeze".into());
        }
        let v = plane(&f, &i, frame)?;
        Ok(Plane { w: i.size[0] as usize, h: i.size[1] as usize, data: v.iter().map(|x| f32::from(*x) / 65535.0).collect() })
    });
    match got {
        Ok(p) => Found::Frame(p),
        Err(why) => {
            let mut w = WARNED.lock().unwrap_or_else(PoisonError::into_inner);
            let set = w.get_or_insert_with(HashSet::new);
            if set.len() > 4096 {
                set.clear();
            }
            if set.insert((f.folder.clone(), frame)) {
                log::warn!("Remove Background: {why}; source frame {frame} renders the live cutout");
            }
            Found::Live(why)
        }
    }
}

/// Forget the cached index and frames of `folder` (after a Freeze rewrote it, and in tests).
pub fn forget(folder: &str) {
    INDEXES.lock().unwrap_or_else(PoisonError::into_inner).retain(|((f, _), _)| f != folder);
    PLANES.lock().unwrap_or_else(PoisonError::into_inner).retain(|((f, _, _), _)| f != folder);
    if let Some(s) = WARNED.lock().unwrap_or_else(PoisonError::into_inner).as_mut() {
        s.retain(|(f, _)| f != folder);
    }
}

// ---------------------------------------------------------------- the matte Freeze captures

thread_local! {
    /// The instance (seed) and source frame whose matte this thread's next render hands over,
    /// and the matte.
    static CAPTURE: std::cell::RefCell<Option<(u32, i64, Option<Plane>)>> = const { std::cell::RefCell::new(None) };
}

/// Run `f` (a render of the layer up to and including instance `seed` on source frame `frame`,
/// on this thread) and take that instance's live matte of that frame (layer grid, 0–1): what
/// Freeze writes. The frozen frames are not used meanwhile. keyed by the
/// frame too: a render of another frame of the same instance that runs nested on this thread (a
/// job rayon's work stealing hands it while `f` waits) neither hands its matte over nor skips the
/// frozen frames.
pub fn capture<R>(seed: u32, frame: i64, f: impl FnOnce() -> R) -> (R, Option<Plane>) {
    let prev = CAPTURE.with(|c| c.replace(Some((seed, frame, None))));
    let r = f();
    let got = CAPTURE.with(|c| c.replace(prev)).and_then(|(_, _, p)| p);
    (r, got)
}

/// Whether this thread is capturing instance `seed`'s matte of source frame `frame`.
pub(crate) fn capturing(seed: u32, frame: i64) -> bool {
    CAPTURE.with(|c| c.borrow().as_ref().is_some_and(|(s, f, _)| *s == seed && *f == frame))
}

/// Hand over instance `seed`'s matte of source frame `frame` to a running [`capture`].
pub(crate) fn captured(seed: u32, frame: i64, p: &Plane) {
    CAPTURE.with(|c| {
        if let Some((s, f, slot)) = c.borrow_mut().as_mut()
            && *s == seed
            && *f == frame
        {
            *slot = Some(p.clone());
        }
    });
}

/// Roto Brush / Object Matte's frozen mattes `fc` are stale: no key form matches
/// them (`matches`, asked last) though they cover every frame of `span` (inclusive) at the
/// layer's frame `size` ([`frame_size`]). A Freeze made with the Animation matte in earlier versions folded a
/// per-session fingerprint into its key, which no later session can rebuild. The render cuts such
/// a matte live, as for any key that doesn't match, and the panel says so and offers Keep (re-key
/// the frames: one undo step) or Unfreeze. Frames short of the span or of another size aren't
/// offered: they aren't a whole Freeze of this layer. nor a Freeze written
/// now ([`crate::roto::FrozenCache::form`]): its key misses only because the settings
/// changed since (the footage replaced drops the frozen mattes), and Keep would lay the old matte
/// over them.
pub fn stale(fc: &crate::roto::FrozenCache, span: [i64; 2], size: [usize; 2], matches: impl FnOnce() -> bool) -> bool {
    fc.form < crate::roto::KEY_FORM && span[0] <= span[1] && fc.size == size && (span[0]..=span[1]).all(|f| fc.frames.contains_key(&f)) && !matches()
}

/// The layer's frame size for `layer_size`: the grid a Freeze stores its frames on.
pub fn frame_size(layer_size: [f64; 2]) -> [usize; 2] {
    layer_size.map(|v| if v.is_finite() { v.round().max(1.0) as usize } else { 1 })
}
