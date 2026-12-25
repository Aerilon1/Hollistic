//! The process's ledger of in-flight frame memory.
//!
//! The preview's frame threads (one per core) and an export's stream workers each render one
//! whole frame at a time, and nothing else bounds the buffers of the frames rendering: an 8K
//! frame at Full commits about 0.9 GB while it renders, so sixteen at once, or a preview
//! beside an export, could fail an allocation, and Rust aborts the process on that (exit
//! 0xc0000409, unsaved work lost). Every consumer now asks this ledger for a frame's estimated
//! bytes ([`frame_bytes`]) before it starts one ([`FrameBudget::try_admit`]); a frame that
//! doesn't fit waits, so the consumers render fewer frames at once instead of aborting. The
//! [`Permit`] gives the bytes back when it drops (a panicking render's too).
//!
//! The floor: a consumer with no frame of its own rendering is always admitted, so the preview
//! and each export always render at least one frame (a budget below one frame can't strand
//! anything). The limit comes from the machine's free commit and RAM at every memory reading
//! (`effectcraft_engine::hardware::frame_budget_for`); [`DEFAULT_LIMIT`] until the first.
//!
//! Tests build their own ledger (`Box::leak(Box::new(FrameBudget::new(…)))`) and hand it to
//! the consumer: no process-wide test state.

use std::collections::HashSet;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, PoisonError};

use effectcraft_project::{ItemId, LayerSource, Project};
use effectcraft_time::Tick;

/// Bytes of one pixel of a frame buffer (RGBA f32).
pub const PIXEL_BYTES: u64 = 16;

/// A rendering frame's memory in top-level canvases: its canvas, the layers' and effects'
/// intermediate buffers, the display / encoder copy. Measured 1.7 for an 8K blurred solid in
/// the preview ((14.7 − 2.4) GB over 14 more threads ≈ 0.88 GB a frame) and 1.7 for an
/// 8K comp of three solids in an H.264 export (peak commit 2.0 / 3.0 / 4.7 / 8.4 GB at
/// 1 / 2 / 4 / 8 stream workers, 0.91 GB a worker with its share of the window); 3 leaves room
/// for heavier effect chains.
pub const FACTOR: u64 = 3;

/// The limit before the first memory reading, or when the memory is unknown.
pub const DEFAULT_LIMIT: u64 = 8 << 30;

/// The estimated memory of a frame of a `width` × `height` comp rendered at `scale`
/// (`ceil(w·scale) × ceil(h·scale) × 16 × FACTOR`); 0 for an empty or nonsense size.
pub fn frame_bytes(width: u32, height: u32, scale: f64) -> u64 {
    let side = |n: u32| {
        let v = (f64::from(n) * scale).ceil();
        if v.is_finite() && v > 0.0 { v.min(f64::from(u32::MAX)) as u64 } else { 0 }
    };
    side(width).saturating_mul(side(height)).saturating_mul(PIXEL_BYTES * FACTOR)
}

/// Nesting levels [`nested_bytes`] follows: the renderer draws nothing deeper
/// (`Renderer::comp_frame_cpu`).
const MAX_NESTING: usize = 16;

/// The estimated memory of a frame of `comp`'s biggest nested comp, 0 without one:
/// a precomp renders into a canvas of its own size whatever the size of its parent, at `scale`
/// (Preserve Resolution: at Full when `scale` is lower), so an 8K precomp in a 1080p comp commits
/// 8K memory. At most an 8K frame ([`eight_k_frame`]). Every layer counts: a hidden one can feed
/// a matte or an effect, and a collapsed or proxied one, or one only part of the comp shows, is
/// charged too (the safe side). A walk with a visited set: a damaged project's cycle ends.
pub fn nested_bytes(project: &Project, comp: ItemId, scale: f64) -> u64 {
    let mut seen = HashSet::new();
    let mut level = vec![(comp, scale)];
    let mut most = 0;
    for _ in 0..MAX_NESTING {
        let mut next = Vec::new();
        for (id, s) in level {
            for l in project.comp(id).into_iter().flat_map(|c| c.layers.iter()) {
                let LayerSource::Comp { item } = l.source else { continue };
                let Some(nc) = project.comp(item) else { continue };
                let ns = if s < 1.0 && nc.preserve_resolution { 1.0 } else { s };
                if seen.insert((item, ns.to_bits())) {
                    most = most.max(frame_bytes(nc.width, nc.height, ns));
                    next.push((item, ns));
                }
            }
        }
        if next.is_empty() {
            break;
        }
        level = next;
    }
    most.min(eight_k_frame())
}

/// Estimated extra working memory for heavy time / expansion effects (`Flow Retime`, `Motion Tile`
/// above 100%) across `comp` and its nested comps, capped at an 8K frame.
pub fn effect_overhead_bytes(project: &Project, comp: ItemId, scale: f64) -> u64 {
    effect_overhead_bytes_at(project, comp, scale, None)
}

/// Time-aware [`effect_overhead_bytes`]: when `time` is `Some(t)`, skips layers inactive at `t`
/// (`t < in_point || t >= out_point`), and narrows simple nested precomps to their corresponding
/// layer time (`None` keeps conservative whole-comp estimation for time-remapped/stretched layers).
pub fn effect_overhead_bytes_at(project: &Project, comp: ItemId, scale: f64, time: Option<Tick>) -> u64 {
    let key_time = |t: Option<Tick>| t.map(|v| v.0);
    let mut seen = HashSet::new();
    let mut level = Vec::new();
    if seen.insert((comp, scale.to_bits(), key_time(time))) {
        level.push((comp, scale, time));
    }
    let mut extra = 0u64;
    for _ in 0..MAX_NESTING {
        let mut next = Vec::new();
        for (id, s, cur_t) in level {
            let Some(c) = project.comp(id) else { continue };
            for l in &c.layers {
                if !l.switches.video {
                    continue;
                }
                if let Some(t) = cur_t
                    && (t < l.in_point || t >= l.out_point)
                {
                    continue;
                }
                if l.switches.effects
                    && let Some(fx) = l.effects()
                {
                    let mut flow_retime = false;
                    let mut tile_mul = 1.0f64;
                    for g in fx.groups().filter(|g| g.enabled) {
                        if g.match_id == effectcraft_effects::flow_retime::ID {
                            let non_hold = g.get("interp").is_none_or(|p| p.value.as_enum() != 0 || !p.keys.is_empty())
                                || g.get("override").is_some_and(|p| p.value.as_enum() > 1 || !p.keys.is_empty());
                            if non_hold {
                                flow_retime = true;
                            }
                        } else if g.match_id == "ec.stylize.motiontile" {
                            let ow = g.get("outputWidth").map_or(100.0, |p| p.value.as_f64());
                            let oh = g.get("outputHeight").map_or(100.0, |p| p.value.as_f64());
                            if ow.is_finite() && oh.is_finite() && (ow > 100.0 || oh > 100.0) {
                                tile_mul = tile_mul.max((ow / 100.0).clamp(1.0, 4.0) * (oh / 100.0).clamp(1.0, 4.0));
                            }
                        }
                    }
                    if flow_retime {
                        let sw = (f64::from(c.width) * s).ceil().clamp(1.0, f64::from(u32::MAX)) as u32;
                        let sh = (f64::from(c.height) * s).ceil().clamp(1.0, f64::from(u32::MAX)) as u32;
                        let (ww, wh) = effectcraft_flow::working_size(sw, sh);
                        extra = extra.saturating_add(u64::from(ww).saturating_mul(u64::from(wh)).saturating_mul(200));
                    }
                    if tile_mul > 1.0 {
                        let base = frame_bytes(c.width, c.height, s);
                        extra = extra.saturating_add((base as f64 * tile_mul) as u64);
                    }
                }
                if let LayerSource::Comp { item } = l.source
                    && let Some(nc) = project.comp(item)
                {
                    let ns = if s < 1.0 && nc.preserve_resolution { 1.0 } else { s };
                    let nt = cur_t.and_then(|t| {
                        let simple = l.props.sub("timeRemap").is_none() && (l.effective_stretch() - 100.0).abs() < 1e-6;
                        simple.then(|| l.layer_time(t))
                    });
                    if seen.insert((item, ns.to_bits(), key_time(nt))) {
                        next.push((item, ns, nt));
                    }
                }
            }
        }
        if next.is_empty() {
            break;
        }
        level = next;
    }
    extra.min(eight_k_frame())
}

/// The memory of an 8K (7680 × 4320) frame at Full ([`frame_bytes`]), the unit the log and the
/// budget's least value use.
pub fn eight_k_frame() -> u64 {
    frame_bytes(7680, 4320, 1.0)
}

#[derive(Debug, Default)]
struct Ledger {
    limit: u64,
    admitted: u64,
    /// The most bytes admitted at once since the ledger was made (tests, measurements).
    peak: u64,
    /// The largest single frame admitted since the ledger was made.
    largest: u64,
}

/// A ledger of in-flight frame bytes against a limit (see the module docs).
#[derive(Debug)]
pub struct FrameBudget {
    state: Mutex<Ledger>,
}

impl Default for FrameBudget {
    fn default() -> FrameBudget {
        FrameBudget::new(DEFAULT_LIMIT)
    }
}

impl FrameBudget {
    /// A ledger with nothing admitted and `limit` bytes of room.
    pub const fn new(limit: u64) -> FrameBudget {
        FrameBudget { state: Mutex::new(Ledger { limit, admitted: 0, peak: 0, largest: 0 }) }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Ledger> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The limit in bytes.
    pub fn limit(&self) -> u64 {
        self.lock().limit
    }

    /// Set the limit (frames already admitted keep their bytes; a lower limit only holds new
    /// ones back). Returns the limit before.
    pub fn set_limit(&self, limit: u64) -> u64 {
        std::mem::replace(&mut self.lock().limit, limit)
    }

    /// The bytes of the frames rendering now.
    pub fn admitted(&self) -> u64 {
        self.lock().admitted
    }

    /// The most bytes admitted at once so far.
    pub fn peak(&self) -> u64 {
        self.lock().peak
    }

    /// The largest single frame admitted so far (0: none yet): the frame budget's
    /// floor on machines with little RAM (`effectcraft_engine::hardware::frame_budget_on`).
    pub fn largest(&self) -> u64 {
        self.lock().largest
    }

    /// The bytes a frame may still take without passing the limit.
    pub fn room(&self) -> u64 {
        let l = self.lock();
        l.limit.saturating_sub(l.admitted)
    }

    /// Whether a frame of `bytes` would be admitted now by a consumer with `running_here` frames
    /// of its own rendering (the floor: always when it has none).
    pub fn fits(&self, bytes: u64, running_here: usize) -> bool {
        running_here == 0 || bytes <= self.room()
    }

    /// Admit a frame of `bytes` for a consumer with `running_here` frames of its own rendering:
    /// when it fits in the room left, or always when `running_here == 0` (the floor). `None`:
    /// it doesn't fit; the consumer starts it later.
    pub fn try_admit(&'static self, bytes: u64, running_here: usize) -> Option<Permit> {
        let mut l = self.lock();
        if running_here > 0 && bytes > l.limit.saturating_sub(l.admitted) {
            return None;
        }
        l.admitted = l.admitted.saturating_add(bytes);
        l.peak = l.peak.max(l.admitted);
        l.largest = l.largest.max(bytes);
        Some(Permit { ledger: self, bytes })
    }

    fn give_back(&self, bytes: u64) {
        let mut l = self.lock();
        l.admitted = l.admitted.saturating_sub(bytes);
    }
}

/// An admitted frame's bytes; given back to the ledger when dropped (also by an unwinding
/// render).
#[derive(Debug)]
pub struct Permit {
    ledger: &'static FrameBudget,
    bytes: u64,
}

impl Permit {
    /// The bytes it holds.
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    /// Hold only `bytes` from now on (a rendered frame keeps its converted
    /// pixels'); the rest goes back. It never grows.
    pub fn shrink(&mut self, bytes: u64) {
        let back = self.bytes.saturating_sub(bytes);
        self.ledger.give_back(back);
        self.bytes -= back;
    }
}

impl Drop for Permit {
    fn drop(&mut self) {
        self.ledger.give_back(self.bytes);
    }
}

/// Below this much RAM the fixed RAM budgets tuned on 31 GB (PSD decode, the EXR
/// channel cache, the flow fields' RAM tier) shrink with it ([`ram_scaled`]).
pub const SMALL_RAM_BUDGETS: u64 = 16 << 30;

/// The machine's RAM (bytes; 0: unknown), from the editor's memory readings.
static MACHINE_RAM: AtomicU64 = AtomicU64::new(0);

/// Record the machine's RAM (`None`: unknown) for [`machine_ram_scaled`].
pub fn set_machine_ram(total: Option<u64>) {
    MACHINE_RAM.store(total.unwrap_or(0), Ordering::Relaxed);
}

/// `budget` on a machine with `total` bytes of RAM: `budget × total / 16 GB` under
/// [`SMALL_RAM_BUDGETS`], else (and when unknown) `budget`. Pure.
pub fn ram_scaled(budget: u64, total: Option<u64>) -> u64 {
    match total.filter(|t| *t > 0 && *t < SMALL_RAM_BUDGETS) {
        Some(t) => u64::try_from(u128::from(budget) * u128::from(t) / u128::from(SMALL_RAM_BUDGETS)).unwrap_or(budget),
        None => budget,
    }
}

/// [`ram_scaled`] on this machine ([`set_machine_ram`]; unknown: `budget`).
pub fn machine_ram_scaled(budget: u64) -> u64 {
    ram_scaled(budget, Some(MACHINE_RAM.load(Ordering::Relaxed)))
}

/// Hollistic: the most one frame may be estimated at ([`frame_bytes`]) on a machine with `total`
/// bytes of RAM before its render is refused outright: a quarter of the RAM, at least 1 GiB
/// (8 GiB when the RAM is unknown). 16 GB: 4 GiB, about a 9000 × 9000 frame; an 8K frame
/// (1.6 GB) renders on 8 GB. Pure.
pub fn single_frame_cap_for(total: Option<u64>) -> u64 {
    match total.filter(|t| *t > 0) {
        Some(t) => (t / 4).max(1 << 30),
        None => 8 << 30,
    }
}

/// Hollistic: [`single_frame_cap_for`] this machine ([`set_machine_ram`]).
pub fn single_frame_cap() -> u64 {
    single_frame_cap_for(Some(MACHINE_RAM.load(Ordering::Relaxed)))
}

/// Hollistic: refuse a render of a `width` × `height` frame at `scale` whose estimate passes
/// `cap` ([`single_frame_cap`]): the error says the size and what to do, where rendering it
/// would allocate tens of GB and abort the app (a 30000 × 30000 comp at Full is 43 GB).
pub fn check_frame_size(width: u32, height: u32, scale: f64, cap: u64) -> Result<(), String> {
    let bytes = frame_bytes(width, height, scale);
    if bytes <= cap {
        return Ok(());
    }
    let side = |n: u32| (f64::from(n) * scale).ceil();
    let gb = |b: u64| b as f64 / (1u64 << 30) as f64;
    Err(format!(
        "a {} × {} frame needs about {:.1} GB to render, more than this computer can spare ({:.1} GB): render it smaller (a lower resolution or max_side)",
        side(width),
        side(height),
        gb(bytes),
        gb(cap)
    ))
}

/// Hollistic: whether a frame of `bytes` can start now: the memory can be reserved
/// ([`effectcraft_raster::can_reserve`]). A frame whose memory can't be had waits (an export)
/// or is asked for again (the preview) instead of aborting the app halfway through its buffers.
pub fn headroom_for(bytes: u64) -> bool {
    effectcraft_raster::can_reserve(bytes)
}

/// The process's ledger: the preview and every export count against it.
pub fn global() -> &'static FrameBudget {
    static GLOBAL: FrameBudget = FrameBudget::new(DEFAULT_LIMIT);
    &GLOBAL
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ledger(limit: u64) -> &'static FrameBudget {
        Box::leak(Box::new(FrameBudget::new(limit)))
    }

    #[test]
    fn a_frame_is_its_pixels_times_the_factor() {
        assert_eq!(eight_k_frame(), 7680 * 4320 * 16 * FACTOR);
        assert_eq!(frame_bytes(7680, 4320, 0.25), 1920 * 1080 * 16 * FACTOR, "Quarter");
        assert_eq!(frame_bytes(1001, 3, 0.5), 501 * 2 * 16 * FACTOR, "rounded up");
        assert_eq!(frame_bytes(0, 4320, 1.0), 0);
        assert_eq!(frame_bytes(100, 100, f64::NAN), 0);
        assert_eq!(frame_bytes(100, 100, -1.0), 0);
        assert!(frame_bytes(u32::MAX, u32::MAX, 1e9) > 0, "saturates instead of wrapping");
    }

    #[test]
    fn admission_stops_at_the_limit() {
        let b = ledger(250);
        let p1 = b.try_admit(100, 0).expect("the floor");
        let p2 = b.try_admit(100, 1).expect("fits");
        assert!(b.try_admit(100, 2).is_none(), "a third doesn't fit in 250");
        assert!(!b.fits(100, 2));
        assert!(b.fits(50, 2));
        assert_eq!((b.admitted(), b.room()), (200, 50));
        drop(p1);
        let p3 = b.try_admit(100, 1).expect("room again");
        assert_eq!(b.admitted(), 200);
        drop((p2, p3));
        assert_eq!((b.admitted(), b.peak()), (0, 200));
    }

    #[test]
    fn the_floor_admits_one_frame_larger_than_the_limit() {
        let b = ledger(10);
        let p = b.try_admit(1000, 0).expect("a consumer with nothing rendering always renders one");
        assert!(b.try_admit(1000, 1).is_none(), "but only one");
        assert!(b.try_admit(1, 1).is_none(), "nothing beside it");
        assert_eq!(b.room(), 0);
        drop(p);
        assert_eq!(b.admitted(), 0);
    }

    #[test]
    fn a_dropped_or_panicked_permit_gives_its_bytes_back() {
        let b = ledger(100);
        let p = b.try_admit(60, 0).expect("fits");
        assert_eq!(p.bytes(), 60);
        drop(p);
        assert_eq!(b.admitted(), 0);
        let r = std::panic::catch_unwind(|| {
            let _p = b.try_admit(80, 0).expect("fits");
            assert_eq!(b.admitted(), 80);
            panic!("the render panicked");
        });
        assert!(r.is_err());
        assert_eq!(b.admitted(), 0, "the unwinding render gave its bytes back");
    }

    #[test]
    fn two_consumers_sharing_a_ledger_each_keep_their_floor() {
        let b = ledger(100);
        // The preview takes all of it.
        let preview = b.try_admit(100, 0).expect("the preview's floor");
        // An export with nothing rendering still renders one frame; a second waits.
        let export = b.try_admit(100, 0).expect("the export's floor");
        assert!(b.try_admit(100, 1).is_none());
        assert!(b.try_admit(1, 1).is_none(), "the preview's second frame waits too");
        drop(preview);
        assert!(b.try_admit(100, 1).is_none(), "the export's frame still holds the room");
        drop(export);
        assert!(b.try_admit(100, 1).is_some());
    }

    #[test]
    fn a_lower_limit_holds_new_frames_back_only() {
        let b = ledger(300);
        let p = [b.try_admit(100, 0), b.try_admit(100, 1), b.try_admit(100, 2)];
        assert!(p.iter().all(Option::is_some));
        assert_eq!(b.set_limit(150), 300);
        assert_eq!(b.admitted(), 300, "nothing is taken back");
        assert!(b.try_admit(1, 3).is_none());
        drop(p);
        assert_eq!(b.room(), 150);
    }

    /// A permit keeps the bytes it shrinks to, and never grows.
    #[test]
    fn a_shrunk_permit_gives_the_rest_back() {
        let b = ledger(100);
        let mut p = b.try_admit(80, 0).expect("fits");
        p.shrink(10);
        assert_eq!((p.bytes(), b.admitted(), b.room()), (10, 10, 90));
        p.shrink(50);
        assert_eq!((p.bytes(), b.admitted()), (10, 10), "it never grows");
        drop(p);
        assert_eq!(b.admitted(), 0);
    }

    /// `(project, top, nested)`: a `top` comp with a layer of a `nested` comp.
    fn nesting(top: (u32, u32), nested: (u32, u32), preserve: bool) -> (Project, ItemId, ItemId) {
        use effectcraft_color::Label;
        use effectcraft_project::{Comp, ItemKind, build};
        use effectcraft_time::{FrameRate, Tick};
        let (fr, len) = (FrameRate::new(24, 1), Tick::from_seconds_f64(1.0));
        let mut p = Project::default();
        let mut inner = Comp::new(nested.0, nested.1, fr, len);
        inner.preserve_resolution = preserve;
        let nid = p.add_item("Nested", Label::Sandstone, None, ItemKind::Comp(inner.into()));
        let mut outer = Comp::new(top.0, top.1, fr, len);
        let l = build::layer(&mut p, &outer, "Nested", LayerSource::Comp { item: nid }, nested, None);
        outer.layers.push(l);
        let tid = p.add_item("Top", Label::Sandstone, None, ItemKind::Comp(outer.into()));
        (p, tid, nid)
    }

    /// The biggest comp a frame reaches, at its render scale, at most 8K.
    #[test]
    fn nested_bytes_is_the_biggest_comp_below_at_most_8k() {
        let (p, top, nested) = nesting((1920, 1080), (7680, 4320), false);
        assert_eq!(nested_bytes(&p, top, 1.0), eight_k_frame());
        assert_eq!(nested_bytes(&p, top, 0.5), frame_bytes(7680, 4320, 0.5), "Half renders it at half");
        assert_eq!(nested_bytes(&p, nested, 1.0), 0, "no precomps");
        assert_eq!(nested_bytes(&p, ItemId(u64::MAX), 1.0), 0, "a comp that is gone");
        let (p, top, _) = nesting((1920, 1080), (7680, 4320), true);
        assert_eq!(nested_bytes(&p, top, 0.25), eight_k_frame(), "Preserve Resolution draws it at Full");
        assert_eq!(nested_bytes(&p, top, 2.0), eight_k_frame(), "at most an 8K frame");
        let (p, top, _) = nesting((1920, 1080), (15360, 8640), false);
        assert_eq!(nested_bytes(&p, top, 1.0), eight_k_frame(), "at most an 8K frame");
    }

    /// A damaged project's precomp cycle ends the walk.
    #[test]
    fn nested_bytes_survives_a_cycle() {
        let (mut p, top, nested) = nesting((100, 100), (200, 200), false);
        let back = p.comp(nested).map(|c| {
            let mut c = c.clone();
            let mut l = p.comp(top).and_then(|t| t.layers.first().cloned()).expect("the precomp layer");
            l.source = LayerSource::Comp { item: top };
            c.layers.push(l);
            c
        });
        let item = p.items.get_mut(&nested).expect("the comp");
        item.kind = effectcraft_project::ItemKind::Comp(back.expect("the comp").into());
        assert_eq!(nested_bytes(&p, top, 1.0), frame_bytes(200, 200, 1.0));
    }

    /// Hollistic: the tester's 30000 × 30000 comp at Full (43 GB) is refused; a 1080p or 8K frame
    /// renders; the cap follows the RAM.
    #[test]
    fn a_frame_too_big_for_the_machine_is_refused() {
        const GIB: u64 = 1 << 30;
        assert_eq!(single_frame_cap_for(Some(16 * GIB)), 4 * GIB);
        assert_eq!(single_frame_cap_for(Some(2 * GIB)), GIB);
        assert_eq!(single_frame_cap_for(None), 8 * GIB);
        let cap = single_frame_cap_for(Some(16 * GIB));
        let e = check_frame_size(30000, 30000, 1.0, cap).expect_err("43 GB");
        assert!(e.contains("30000 × 30000") && e.contains("max_side"), "{e}");
        assert!(check_frame_size(30000, 30000, 1000.0 / 30000.0, cap).is_ok(), "max_side 1000");
        assert!(check_frame_size(7680, 4320, 1.0, single_frame_cap_for(Some(8 * GIB))).is_ok(), "8K on 8 GB");
        assert!(check_frame_size(1920, 1080, 1.0, cap).is_ok());
    }

    /// Hollistic: a frame whose memory can't be had is held back (the injected limit stands in
    /// for exhausted commit); the only test of this binary that sets the limit.
    #[test]
    fn a_frame_without_memory_waits() {
        assert!(headroom_for(frame_bytes(1920, 1080, 1.0)));
        effectcraft_raster::set_fallible_limit(Some(64 << 20));
        let blocked = !headroom_for(frame_bytes(1920, 1080, 1.0));
        let small = headroom_for(frame_bytes(64, 64, 1.0));
        effectcraft_raster::set_fallible_limit(None);
        assert!(blocked && small);
        assert!(!headroom_for(u64::MAX / 2), "an impossible size is never started");
    }

    #[test]
    fn the_global_ledger_starts_at_the_default() {
        // Read only: other tests of this binary never change it.
        assert!(global().limit() > 0);
        assert_eq!(FrameBudget::default().limit(), DEFAULT_LIMIT);
    }

    /// The ledger remembers the largest frame it admitted (the low-RAM floor).
    #[test]
    fn the_largest_admitted_frame_is_remembered() {
        let b = ledger(1000);
        assert_eq!(b.largest(), 0, "none yet");
        let p = b.try_admit(300, 0).expect("the floor");
        drop(b.try_admit(100, 1).expect("fits"));
        assert!(b.try_admit(900, 1).is_none(), "a frame that waits is not admitted");
        drop(p);
        assert_eq!(b.largest(), 300, "kept after the frames are done");
    }

    #[test]
    fn effect_overhead_bytes_at_skips_inactive_layers() {
        use effectcraft_color::Label;
        use effectcraft_project::{Comp, GroupKind, ItemKind, LayerSource, PropGroup, build};
        use effectcraft_time::FrameRate;

        let mut p = Project::default();
        let inner = Comp::new(1920, 1080, FrameRate::FPS_30, Tick::from_seconds_f64(10.0));
        let iid = p.add_item("Inner", Label::Sandstone, None, ItemKind::Comp(inner.into()));
        let comp = Comp::new(1920, 1080, FrameRate::FPS_30, Tick::from_seconds_f64(10.0));
        let cid = p.add_item("C", Label::Sandstone, None, ItemKind::Comp(comp.clone().into()));
        let mut layer = build::layer(&mut p, &comp, "Flow", LayerSource::Comp { item: iid }, (1920, 1080), None);
        layer.in_point = Tick::from_seconds_f64(5.0);
        layer.out_point = Tick::from_seconds_f64(8.0);
        let id = effectcraft_effects::flow_retime::ID;
        let mut g = PropGroup::new(9_500_001, id, "Flow Retime");
        g.kind = GroupKind::Effect { effect: id.into() };
        g.enabled = true;
        layer.props.sub_mut("effects").unwrap().children.push(effectcraft_project::Node::Group(g));
        p.comp_mut(cid).unwrap().layers.push(layer);

        assert_eq!(effect_overhead_bytes_at(&p, cid, 0.25, Some(Tick::from_seconds_f64(1.0))), 0, "inactive before in_point");
        assert_eq!(effect_overhead_bytes_at(&p, cid, 0.25, Some(Tick::from_seconds_f64(8.0))), 0, "inactive at out_point");
        assert!(effect_overhead_bytes_at(&p, cid, 0.25, Some(Tick::from_seconds_f64(6.0))) > 0, "active inside layer span");
        assert!(effect_overhead_bytes(&p, cid, 0.25) > 0, "conservative whole-comp estimate remains nonzero");
    }
}
