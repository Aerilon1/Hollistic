//! cross-scale stand-in frames.
//!
//! When the viewer's exact frame isn't cached yet (a zoom, a Resolution change, Fast Previews ▸
//! Adaptive Resolution while dragging, a preview playing at its own Resolution), the viewer shows
//! the same frame at another scale instead of a stale or blank one: the same comp content, comp,
//! frame, view and render options ([`FrameKey`] but its `scale`), never another time, view,
//! option set or content. The exact frame replaces it as soon as it is cached.
//!
//! - Stand-ins are only ever *returned* with the key they came from, never stored under the
//!   wanted key, so the viewer knows they are provisional and keeps asking for the exact frame.
//! - Preference: a derived frame at the wanted scale, then the nearest finer scale, then the
//!   nearest coarser.
//! - Derived frames: a finer CPU frame box-averaged down by a whole factor (2, 3 or 4) off the UI
//!   thread. A true render at the coarser scale differs for scale-dependent effects (blur radii,
//!   strokes), so a derived frame is only ever a stand-in: it lives outside the frame cache, is
//!   handed out under [`derived_key`] (never the wanted key) and only while the very frame it was
//!   made from is still cached.
//! - Export never goes through here (it renders its own frames).

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::{Arc, Mutex, Weak};

use super::{FrameImage, FrameKey, Frames};

/// The tag a derived frame's key carries in its options ([`derived_key`]): a key no render ever
/// has, so the viewer sees a stand-in (not the exact frame) and a later exact frame replaces it.
const DERIVED: u64 = 0x1900_d0e5_7a2d_5ca1;

/// The derived frames kept, at most this share of the RAM preview budget.
const DERIVED_SHARE: usize = 16;

/// Derived frames made at once at most. Each takes one thread of rayon's global pool, where the
/// UI thread's own texture averaging also runs (a parallel loop that waits for free threads): a
/// playback deriving every frame ahead held a UI frame for 300 ms.
const MAX_DERIVING: usize = 2;

/// The stand-ins handed out most recently ([`Frames::stand_in_of`]).
const RECENT: usize = 8;

/// A frame's place but its scale: content, comp, frame, view, options.
type Spot = (u64, u64, i64, u64, u64);

fn spot(k: &FrameKey) -> Spot {
    (k.content, k.comp, k.frame, k.view, k.opts)
}

/// The key a frame derived for `wanted` is shown under: `wanted` with tagged options.
pub fn derived_key(wanted: &FrameKey) -> FrameKey {
    FrameKey { opts: wanted.opts ^ DERIVED, ..*wanted }
}

/// A coarser frame made from a finer cached one.
struct Derived {
    /// The cached frame it was made from, and its pixels (not kept alive by this).
    src: FrameKey,
    from: Weak<egui::ColorImage>,
    img: Arc<egui::ColorImage>,
}

/// The frame cache's per-spot scale index and the derived frames (a field of the cache, kept in
/// step by its insert / remove / clear and by the frame migration).
#[derive(Default)]
pub(super) struct Scales {
    /// The cached scales of every spot.
    index: HashMap<Spot, Vec<u32>>,
    /// Derived frames by the key they stand in for, oldest first in `order`.
    derived: HashMap<FrameKey, Derived>,
    order: VecDeque<FrameKey>,
    bytes: usize,
    /// Keys whose derived frame is being made.
    deriving: HashSet<FrameKey>,
}

impl Scales {
    /// Frame `k` was cached.
    pub(super) fn added(&mut self, k: &FrameKey) {
        let v = self.index.entry(spot(k)).or_default();
        if !v.contains(&k.scale) {
            v.push(k.scale);
        }
        // The exact frame is here: its derived stand-in has done its job.
        if let Some(d) = self.derived.remove(k) {
            self.bytes = self.bytes.saturating_sub(bytes(&d.img));
            self.order.retain(|o| o != k);
        }
    }

    /// Frame `k` left the cache.
    pub(super) fn removed(&mut self, k: &FrameKey) {
        let s = spot(k);
        if let Some(v) = self.index.get_mut(&s) {
            v.retain(|x| *x != k.scale);
            if v.is_empty() {
                self.index.remove(&s);
            }
        }
        // The frames derived from it go with it.
        if !self.derived.is_empty() {
            let before = self.derived.len();
            self.derived.retain(|_, d| d.src != *k);
            if self.derived.len() != before {
                let Scales { derived, order, .. } = self;
                order.retain(|o| derived.contains_key(o));
                self.bytes = self.derived.values().map(|d| bytes(&d.img)).sum();
            }
        }
    }

    /// The other cached scales of `k`'s spot.
    pub(super) fn others(&self, k: &FrameKey) -> impl Iterator<Item = u32> + Clone + '_ {
        let scale = k.scale;
        self.index.get(&spot(k)).into_iter().flatten().copied().filter(move |s| *s != scale)
    }

    /// Sorted frame numbers present in `index` at any scale for `base`'s series
    /// (content, comp, view and options).
    pub(super) fn frames_of(&self, base: &FrameKey) -> Vec<i64> {
        let mut v: Vec<i64> = self
            .index
            .keys()
            .filter(|&&(content, comp, _, view, opts)| content == base.content && comp == base.comp && view == base.view && opts == base.opts)
            .map(|&(_, _, frame, _, _)| frame)
            .collect();
        v.sort_unstable();
        v
    }

    /// The derived frame for `wanted` while the frame it was made from is still cached.
    fn derived_for(&self, wanted: &FrameKey, map: &HashMap<FrameKey, super::Cached>) -> Option<(&Derived, Arc<egui::ColorImage>)> {
        let d = self.derived.get(wanted)?;
        let live = matches!(map.get(&d.src), Some(super::Cached { img: FrameImage::Cpu(a), .. }) if std::ptr::eq(Arc::as_ptr(a), d.from.as_ptr()));
        live.then(|| (d, d.img.clone()))
    }

    /// Keep `d` as the derived frame for `wanted`, within `budget` bytes (the oldest go first,
    /// and those whose source pixels are gone).
    fn put(&mut self, wanted: FrameKey, d: Derived, budget: usize) {
        self.bytes += bytes(&d.img);
        if let Some(old) = self.derived.insert(wanted, d) {
            self.bytes = self.bytes.saturating_sub(bytes(&old.img));
        } else {
            self.order.push_back(wanted);
        }
        self.derived.retain(|_, d| d.from.strong_count() > 0);
        while self.bytes > budget
            && let Some(k) = self.order.pop_front()
        {
            if let Some(d) = self.derived.remove(&k) {
                self.bytes = self.bytes.saturating_sub(bytes(&d.img));
            }
        }
        let Scales { derived, order, .. } = self;
        order.retain(|k| derived.contains_key(k));
        self.bytes = self.derived.values().map(|d| bytes(&d.img)).sum();
    }
}

fn bytes(img: &egui::ColorImage) -> usize {
    img.size[0] * img.size[1] * 4
}

/// The stand-in scale for `wanted` among `cached`: the nearest finer, else the nearest coarser.
pub fn pick(wanted: u32, cached: impl Iterator<Item = u32> + Clone) -> Option<u32> {
    cached.clone().filter(|s| *s > wanted).min().or_else(|| cached.filter(|s| *s < wanted).max())
}

/// The whole factor (2, 3 or 4) a frame at scale `finer` (‰) is box-averaged down by to stand in
/// at `wanted`: Full → Half / Third / Quarter, Half → Quarter. other ratios at the
/// nearest whole one not coarser than `wanted` (Adaptive's `full × 0.5` floored by its limit,
/// Custom factors: 1000 → 420 by 2, a frame of 500): their finer stand-in was averaged for its
/// texture on the UI thread each time one went up. `None` under 2× and past 4×
/// (left to the texture averaging).
pub fn derive_factor(finer: u32, wanted: u32) -> Option<usize> {
    if wanted == 0 || finer <= wanted {
        return None;
    }
    let (f, w) = (f64::from(finer), f64::from(wanted));
    // The scales are thousandths: Third is 333, three of them 999 (within 1 % counts as whole).
    let k = (f / w + 0.01).floor();
    (2.0..=4.0).contains(&k).then_some(k as usize)
}

/// The scales a disk-cached stand-in is looked for at ([`Frames::request_disk_stand_in`]):
/// the Resolutions and the proxy pre-render scales.
pub const DISK_SCALES: [u32; 4] = [1000, 500, 333, 250];

/// `img` box-averaged down by `k`: each pixel the mean of a `k` × `k` box of premultiplied
/// pixels (edge boxes average the pixels they have), `ceil(w / k)` × `ceil(h / k)` like the
/// frames' own `ceil(w × scale)`.
/// One thread, no parallel loop (see [`MAX_DERIVING`]); the same rounding as the textures'
/// averaging (`frames::average_down`).
pub fn derive(img: &egui::ColorImage, k: usize) -> egui::ColorImage {
    let k = k.max(1);
    let [w, h] = img.size;
    let (fw, fh) = (w.div_ceil(k), h.div_ceil(k));
    let mut px = Vec::with_capacity(fw * fh);
    let mut sums = vec![[0u32; 4]; fw];
    for by in 0..fh {
        sums.iter_mut().for_each(|s| *s = [0; 4]);
        let rows = (by * k)..((by * k + k).min(h));
        let n_rows = rows.len() as u32;
        for y in rows {
            let row = img.pixels.get(y * w..(y + 1) * w).unwrap_or_default();
            for (x, c) in row.iter().enumerate() {
                if let Some(s) = sums.get_mut(x / k) {
                    for (s, v) in s.iter_mut().zip(c.to_array()) {
                        *s += u32::from(v);
                    }
                }
            }
        }
        for (bx, s) in sums.iter().enumerate() {
            let n = (n_rows * (((bx * k + k).min(w)).saturating_sub(bx * k)) as u32).max(1);
            let [r, g, b, a] = s.map(|v| ((v + n / 2) / n).min(255) as u8);
            px.push(egui::Color32::from_rgba_premultiplied(r, g, b, a));
        }
    }
    egui::ColorImage::new([fw, fh], px)
}

/// The scale's name in the Resolution readout: Full, Half, Third, Quarter, else a percentage.
pub fn scale_name(scale: u32) -> String {
    match scale {
        1000 => crate::i18n::tr("Full").to_string(),
        500 => crate::i18n::tr("Half").to_string(),
        333 => crate::i18n::tr("Third").to_string(),
        250 => crate::i18n::tr("Quarter").to_string(),
        s => format!("{:.0}%", f64::from(s) / 10.0),
    }
}

/// The Resolution readout while a stand-in shows: "Half → Full" (shown → wanted).
pub fn readout(from: u32, to: u32) -> String {
    format!("{} \u{2192} {}", scale_name(from), scale_name(to))
}

/// The scale's short name for the Resolution field's 84 px: Full, 1/2, 1/3, 1/4,
/// else a percentage.
pub fn short_name(scale: u32) -> String {
    match scale {
        1000 => crate::i18n::tr("Full").to_string(),
        500 => "1/2".into(),
        333 => "1/3".into(),
        250 => "1/4".into(),
        s => format!("{:.0}%", f64::from(s) / 10.0),
    }
}

/// [`readout`] in short names: "1/4 \u{2192} Full".
pub fn short_readout(from: u32, to: u32) -> String {
    format!("{} \u{2192} {}", short_name(from), short_name(to))
}

/// The stand-ins handed out most recently: (the key shown, the key it stands in for, the scale
/// its pixels came from).
pub(super) type Recent = Mutex<VecDeque<(FrameKey, FrameKey, u32)>>;

impl Frames {
    /// The stand-in for `wanted` (not cached): a derived frame at its scale, else the same frame
    /// at the nearest finer, else the nearest coarser cached scale, with the key it is shown
    /// under. A finer CPU frame at a whole ratio also starts its derived frame.
    pub(super) fn scale_stand_in(&self, wanted: &FrameKey) -> Option<(FrameKey, FrameImage)> {
        let mut c = self.cache.lock().ok()?;
        if c.map.contains_key(wanted) {
            return None;
        }
        let (found, from) = if let Some((d, img)) = c.scales.derived_for(wanted, &c.map) {
            ((derived_key(wanted), FrameImage::Cpu(img)), d.src.scale)
        } else {
            let s = pick(wanted.scale, c.scales.others(wanted))?;
            let (k, img) = c.map.get_key_value(&FrameKey { scale: s, ..*wanted }).map(|(k, i)| (*k, i.img.clone()))?;
            c.touch(&k);
            ((k, img), s)
        };
        drop(c);
        if let Ok(mut r) = self.stand_ins.lock() {
            r.retain(|(k, _, _)| *k != found.0);
            if r.len() >= RECENT {
                r.pop_front();
            }
            r.push_back((found.0, *wanted, from));
        }
        self.derive_for(wanted);
        Some(found)
    }

    /// The disk tier's stand-in for `wanted` (rendered with `opts`; not playable
    /// from RAM): the same frame at the nearest finer, else coarser, of [`DISK_SCALES`] in the disk
    /// cache is asked for (a background frame: one read, no render), and stands in once in RAM.
    /// Only RAM frames stood in, so a reopened project's disk proxies never did.
    /// `true` when one was asked for; nothing until the comp's content key is known (it is hashed
    /// off the UI thread, as the blue bar's).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn request_disk_stand_in(
        &self,
        src: &super::RenderSource,
        wanted: &FrameKey,
        comp: effectcraft_engine::project::ItemId,
        t: effectcraft_engine::time::Tick,
        opts: effectcraft_engine::render::RenderOpts,
    ) -> bool {
        let Some(dc) = &src.disk else { return false };
        if self.playable(wanted) {
            return false;
        }
        // (no virtual-file epoch: upstream's read files carry the virtual files' identity)
        let known = self.content_keys.lock().unwrap_or_else(std::sync::PoisonError::into_inner).get(&(wanted.revision, wanted.comp)).copied();
        let Some(content) = known else {
            self.request_content_key(src.project.clone(), wanted.revision, wanted.comp);
            return false;
        };
        let at = |s: u32| effectcraft_engine::render::RenderOpts { scale: f64::from(s) / 1000.0, ..opts };
        let stored = |s: u32, o: &effectcraft_engine::render::RenderOpts| {
            dc.contains(super::disk_cache::Kind::Frame, super::disk_cache::frame_key(content, wanted.frame, s, wanted.view ^ super::opts_hash(o)))
        };
        // The exact frame on disk reads as fast (the viewer's own request reads it):
        // a stand-in read beside it was wasted, a Full one for a Quarter viewer 16 times the bytes.
        if stored(wanted.scale, &opts) {
            return false;
        }
        let on_disk: Vec<u32> = DISK_SCALES.into_iter().filter(|s| *s != wanted.scale && stored(*s, &at(*s))).collect();
        let Some(s) = pick(wanted.scale, on_disk.iter().copied()) else { return false };
        self.request(src, FrameKey { scale: s, ..*wanted }, comp, t, at(s));
        true
    }

    /// Whether frame `k` can be shown now: it is cached, or a stand-in for it is (the playback
    /// pick: a softer frame instead of holding or dropping it).
    pub fn playable(&self, k: &FrameKey) -> bool {
        self.cache.lock().is_ok_and(|c| c.map.contains_key(k) || c.scales.others(k).any(|s| c.map.contains_key(&FrameKey { scale: s, ..*k })))
    }

    /// Sorted frame numbers of `base`'s series that can be shown now (exact or through a
    /// stand-in at another cached scale).
    pub fn playable_frames(&self, base: &FrameKey) -> Vec<i64> {
        let Ok(c) = self.cache.lock() else { return vec![] };
        c.scales.frames_of(base)
    }

    /// When `shown` is a stand-in handed out recently: the key it stands in for and the scale its
    /// pixels came from.
    pub fn stand_in_of(&self, shown: &FrameKey) -> Option<(FrameKey, u32)> {
        let r = self.stand_ins.lock().ok()?;
        r.iter().rev().find(|(k, _, _)| k == shown).map(|(_, w, s)| (*w, *s))
    }

    /// `k` is shown as the exact frame it is: no longer a stand-in for another scale.
    pub(super) fn shown_exact(&self, k: &FrameKey) {
        if let Ok(mut r) = self.stand_ins.lock()
            && !r.is_empty()
        {
            r.retain(|(s, _, _)| s != k);
        }
    }

    /// The scale the viewer is at while it shows `shown`: the wanted one's for a stand-in.
    pub fn wanted_scale(&self, shown: &FrameKey) -> u32 {
        self.stand_in_of(shown).map_or(shown.scale, |(w, _)| w.scale)
    }

    /// Start the derived frame for `wanted` (not cached) from a finer cached CPU frame at a whole
    /// ratio, off the UI thread, unless one is there or being made.
    pub fn derive_for(&self, wanted: &FrameKey) {
        let Ok(mut c) = self.cache.lock() else { return };
        if c.map.contains_key(wanted)
            || c.scales.deriving.len() >= MAX_DERIVING
            || c.scales.deriving.contains(wanted)
            || c.scales.derived_for(wanted, &c.map).is_some()
        {
            return;
        }
        let Some((src, img, k)) = c.scales.others(wanted).filter(|s| *s > wanted.scale).collect::<Vec<_>>().into_iter().find_map(|s| {
            let k = derive_factor(s, wanted.scale)?;
            match c.map.get_key_value(&FrameKey { scale: s, ..*wanted }) {
                Some((key, super::Cached { img: FrameImage::Cpu(img), .. })) => Some((*key, img.clone(), k)),
                _ => None,
            }
        }) else {
            return;
        };
        c.scales.deriving.insert(*wanted);
        drop(c);
        let (cache, ctx, wanted) = (self.cache.clone(), self.ctx.clone(), *wanted);
        // The global pool: the frame threads are busy rendering (their own parallel loops run in
        // their pool), and the UI thread's texture averaging runs here too.
        rayon::spawn(move || {
            let made = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| derive(&img, k))).ok();
            let Ok(mut c) = cache.lock() else { return };
            c.scales.deriving.remove(&wanted);
            let live = matches!(c.map.get(&src), Some(super::Cached { img: FrameImage::Cpu(a), .. }) if Arc::ptr_eq(a, &img));
            if let Some(made) = made.filter(|_| live && !c.map.contains_key(&wanted)) {
                let budget = c.budget / DERIVED_SHARE;
                c.scales.put(wanted, Derived { src, from: Arc::downgrade(&img), img: Arc::new(made) }, budget);
                drop(c);
                if let Some(ctx) = ctx {
                    ctx.request_repaint();
                }
            }
        });
    }
}

#[cfg(test)]
impl Frames {
    /// Whether a derived frame for `wanted` is kept (tests).
    pub(super) fn has_derived(&self, wanted: &FrameKey) -> bool {
        self.cache.lock().is_ok_and(|c| c.scales.derived.contains_key(wanted))
    }

    /// Whether the scale index agrees with the cache (tests).
    pub(super) fn scale_index_agrees(&self) -> bool {
        let Ok(c) = self.cache.lock() else { return false };
        let n: usize = c.scales.index.values().map(Vec::len).sum();
        n == c.map.len() && c.map.keys().all(|k| c.scales.index.get(&spot(k)).is_some_and(|v| v.contains(&k.scale)))
    }
}

#[cfg(test)]
#[path = "tests_frames_scale.rs"]
mod tests;
