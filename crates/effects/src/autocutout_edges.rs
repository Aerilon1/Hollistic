//! Remove Background's **Edge Mode**: crisp
//! edges snapped to the ink lines on animation, the matting model's soft edges on live action,
//! chosen per shot (or by hand), and the Refine Edge brush's areas of soft matting.
//!
//! - **Auto** ([`resolve`]) looks at 5 source frames spread over the cutout's span at a fixed
//!   working size ([`WORK_SIDE`], never the preview's): the share of pixels that sit on a ≤ 16
//!   colour palette (the quantiser, [`FLAT_DE`]) and the share of ink-line pixels (the line
//!   map). Both high: **Hard** ("looks like animation"); else **Soft** when the matting model is
//!   installed, **Plain** when it isn't (the guided upsample, never a failing render).
//!   The verdict is kept in RAM per (source stamp, span).
//! - **Hard**: `track::cutout::edges::{hard, finish}` on each object's upsampled mask (graph cut
//!   in a ±Edge Width band, the line map as barriers, then Reduce Chatter with the neighbouring
//!   frames' masks and the optional matte motion blur).
//! - **Soft**: the Hard edge first (the preview shows it until the soft alpha is ready, status
//!   "Refining edges…"), then the matting model's alpha inside the trimap's unknown band, kept per
//!   frame and object by the host ([`EffectHost::cutout_soft`]: `render::cutout_store`'s
//!   full-resolution entries in the `cutoutMasks` cache). A final render or the refine job
//!   ([`refining`]) makes a missing one now ([`EffectHost::cutout_refine`]); one that can't be made
//!   stops a final render naming the step. Then Reduce Chatter with the neighbours' refined
//!   alphas and Decontaminate (`roto::refine::decontaminate`).
//! - **Refine Edge** strokes (`OverrideKind::Refine` overrides) ask for the soft alpha inside them
//!   in any mode (and widen the band in Soft).

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use effectcraft_cachestore::KeyHasher;
use effectcraft_flow::lines::{LineOpts, line_map, line_map_luma};
use effectcraft_flow::quantize::{QuantOpts, de2, lab, quantize};
use effectcraft_keyframe::Value;
use effectcraft_raster::Image;
use effectcraft_track::cutout::edges as te;

use super::{CutoutData, CutoutFrame, CutoutReq, Mask, OverrideKind, requests, union_on_grid};
use crate::source_frame::SourceFrame;
use crate::util::Plane;
use crate::util::guided::{Mapping, resample};
use crate::warp_stab::param;
use crate::{Buf, EffectHost, Params};

/// Edge Mode (append-only: the index is saved). Auto first (ruling 2); Plain (the 1500
/// guided upsample, what Auto picks on live action without the matting model) last.
pub const EDGE_MODES: [&str; 4] = ["Auto", "Hard", "Soft", "Plain"];
/// The matting model Soft runs (the worker's `matteRefine`; ViTMatte small, MIT).
pub const MATTE_MODEL: &str = "vitmatte-small";
/// The detector's working long side (source pixels divided by a whole number down to this).
pub const WORK_SIDE: u32 = 512;
/// Frames the detector reads.
pub const DETECT_FRAMES: usize = 5;
/// How far either way of an anchor [`verdict_near`] looks.
pub const NEAR_FRAMES: i64 = 6;
/// The palette the flat-colour score counts against.
pub const PALETTE: u32 = 16;
/// A pixel within this ΔE (CIE76) of its palette colour is flat.
pub const FLAT_DE: f32 = 6.0;
/// Animation: at least this share of flat pixels …
pub const FLAT_MIN: f32 = 0.6;
/// … and at least this share of ink-line pixels.
pub const LINES_MIN: f32 = 0.004;

/// The edges an object gets.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Mode {
    Hard,
    Soft,
    Plain,
}

impl Mode {
    pub fn label(self) -> &'static str {
        match self {
            Mode::Hard => "Hard",
            Mode::Soft => "Soft",
            Mode::Plain => "Plain",
        }
    }
}

/// The detector's look at a shot.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Verdict {
    /// Share of pixels on the ≤ 16 colour palette (0-1).
    pub flat: f32,
    /// Share of ink-line pixels (0-1).
    pub lines: f32,
}

impl Verdict {
    pub fn animation(&self) -> bool {
        self.flat >= FLAT_MIN && self.lines >= LINES_MIN
    }
}

/// Why the instance runs the mode it runs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Why {
    /// Edge Mode names it.
    Chosen,
    /// Auto: the shot looks like animation.
    Animation(Verdict),
    /// Auto: live action, the matting model installed.
    LiveAction(Verdict),
    /// Auto: live action, the matting model isn't installed.
    NoMattingModel(Verdict),
    /// Auto: no frame of the span could be read (nothing prompted, no source frames).
    Unread,
}

/// What Edge Mode means for an instance now.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Resolved {
    pub mode: Mode,
    pub auto: bool,
    pub why: Why,
}

impl Resolved {
    /// The effect header's words ("Edges: Hard — looks like animation"; translations tabled).
    pub fn line(&self) -> String {
        format!("Edges: {} — {}", self.mode.label(), self.reason())
    }

    /// Why, in a few words.
    pub fn reason(&self) -> String {
        match self.why {
            Why::Chosen => "chosen".into(),
            Why::Animation(_) => "looks like animation".into(),
            Why::LiveAction(_) => "looks like live action".into(),
            Why::NoMattingModel(_) => format!("live action, the matting model ({MATTE_MODEL}) isn't installed"),
            Why::Unread => "no frame to look at yet".into(),
        }
    }

    /// The Auto popup's closed text: "Auto: Hard (animation)".
    pub fn auto_text(&self) -> String {
        let what = match self.why {
            Why::Animation(_) => "animation",
            Why::LiveAction(_) | Why::NoMattingModel(_) => "live action",
            Why::Chosen | Why::Unread => return format!("Auto: {}", self.mode.label()),
        };
        format!("Auto: {} ({what})", self.mode.label())
    }

    /// The Auto popup's tooltip: the scores behind the choice.
    pub fn tip(&self) -> String {
        match self.why {
            Why::Animation(v) | Why::LiveAction(v) | Why::NoMattingModel(v) => format!(
                "{}: {:.0} % of the pixels on a {PALETTE}-colour palette (animation ≥ {:.0} %), {:.1} % on ink lines (≥ {:.1} %)",
                self.reason(),
                v.flat * 100.0,
                FLAT_MIN * 100.0,
                v.lines * 100.0,
                LINES_MIN * 100.0
            ),
            _ => self.reason(),
        }
    }
}

/// The edge parameters of an instance.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// `None`: Auto.
    pub pick: Option<Mode>,
    /// Edge Width (layer px).
    pub width: f64,
    /// Reduce Chatter (0-100 %).
    pub chatter: f64,
    pub motion_blur: bool,
    pub decontaminate: bool,
}

fn num_of(params: &Params, id: &str, default: f64) -> f64 {
    param(params, id).map(Value::as_f64).filter(|v| v.is_finite()).unwrap_or(default)
}

fn bool_of(params: &Params, id: &str, default: bool) -> bool {
    match param(params, id) {
        Some(Value::Bool(b)) => *b,
        Some(v) => v.as_f64() != 0.0,
        None => default,
    }
}

/// The instance's edge parameters (absent ones: the spec defaults).
pub fn settings(params: &Params) -> Settings {
    let pick = match param(params, "edgeMode").map(Value::as_enum).unwrap_or(0) {
        1 => Some(Mode::Hard),
        2 => Some(Mode::Soft),
        3 => Some(Mode::Plain),
        _ => None,
    };
    Settings {
        pick,
        width: num_of(params, "edgeWidth", 6.0).clamp(0.5, 200.0),
        chatter: num_of(params, "chatter", 30.0).clamp(0.0, 100.0),
        motion_blur: bool_of(params, "motionBlur", false),
        decontaminate: bool_of(params, "decontaminate", true),
    }
}

// ---------------------------------------------------------------- the detector

/// The flat-colour and line shares of `frames` (each reduced to [`WORK_SIDE`]); `None`: none.
pub fn verdict_of(frames: &[Arc<Image>]) -> Option<Verdict> {
    let per: Vec<Verdict> = frames.iter().filter(|f| f.width > 0 && f.height > 0).map(|f| verdict_one(f)).collect();
    if per.is_empty() {
        return None;
    }
    let n = per.len() as f32;
    Some(Verdict { flat: per.iter().map(|v| v.flat).sum::<f32>() / n, lines: per.iter().map(|v| v.lines).sum::<f32>() / n })
}

fn verdict_one(img: &Image) -> Verdict {
    let div = img.width.max(img.height).div_ceil(WORK_SIDE).max(1);
    let r = crate::autocutout_follow::reduced(img, div);
    let n = r.data.len().max(1) as f32;
    let q = quantize(&r, &QuantOpts { max_colours: PALETTE, ..QuantOpts::default() });
    let tol = FLAT_DE * FLAT_DE;
    let flat = r
        .data
        .iter()
        .zip(&q.index)
        .filter(|(p, i)| {
            let a = p[3].max(1e-6);
            let c = [(p[0] / a).clamp(0.0, 1.0), (p[1] / a).clamp(0.0, 1.0), (p[2] / a).clamp(0.0, 1.0)];
            q.lab.get(usize::from(**i)).is_some_and(|l| de2(lab(c), *l) <= tol)
        })
        .count() as f32
        / n;
    let lines = line_map(&r, &LineOpts::default()).count() as f32 / n;
    Verdict { flat, lines }
}

/// The source frames the detector reads: [`DETECT_FRAMES`] spread evenly over `span`.
pub fn detect_frames(span: [i64; 2]) -> Vec<i64> {
    let [a, b] = [span[0].min(span[1]), span[0].max(span[1])];
    let mut out: Vec<i64> = (0..DETECT_FRAMES as i64).map(|i| a + (b - a) * i / (DETECT_FRAMES as i64 - 1)).collect();
    out.dedup();
    out
}

/// The span the detector looks at: the data's span, else its anchors' frames.
pub fn span_of(d: &CutoutData) -> Option<[i64; 2]> {
    if let Some(s) = d.span {
        return Some(s);
    }
    let lo = d.anchors.iter().map(|a| a.frame).min()?;
    let hi = d.anchors.iter().map(|a| a.frame).max()?;
    Some([lo, hi])
}

/// The source, the span and what a precomp's frames are drawn from.
type VerdictKey = (u64, [i64; 2], u64);

fn verdicts() -> &'static Mutex<HashMap<VerdictKey, Verdict>> {
    static V: OnceLock<Mutex<HashMap<VerdictKey, Verdict>>> = OnceLock::new();
    V.get_or_init(Default::default)
}

/// Drop every kept verdict (Edit ▸ Purge; tests).
pub fn purge_verdicts() {
    verdicts().lock().unwrap_or_else(PoisonError::into_inner).clear();
}

/// The shot's verdict (kept, else read from the host's source frames and kept; only when
/// the frames were read with every AI step under them).
pub fn shot_verdict(host: &dyn EffectHost, d: &CutoutData, sf: &SourceFrame) -> Option<Verdict> {
    verdict_over(host, span_of(d)?, sf)
}

/// The verdict of the frames around source frame `sf.index` ([`NEAR_FRAMES`] each
/// way, kept the same way): what Animation Assist's Auto asks per anchor, so a clip mixing animation
/// and live action gets each anchor's own answer.
pub fn verdict_near(host: &dyn EffectHost, sf: &SourceFrame) -> Option<Verdict> {
    let last = sf.frames.saturating_sub(1).max(0);
    verdict_over(host, [sf.index.saturating_sub(NEAR_FRAMES).max(0), sf.index.saturating_add(NEAR_FRAMES).min(last)], sf)
}

fn verdict_over(host: &dyn EffectHost, span: [i64; 2], sf: &SourceFrame) -> Option<Verdict> {
    let key = (super::stamp_of(sf), span, host.source_content());
    if let Some(v) = verdicts().lock().unwrap_or_else(PoisonError::into_inner).get(&key) {
        return Some(*v);
    }
    // The colour distances of `verdict_of` assume encoded colour.
    let frames: Vec<Arc<Image>> =
        detect_frames(span).into_iter().filter_map(|f| host.source_pixels(f)).map(|f| crate::ai_matte::model_pixels(f, sf.model_space())).collect();
    let v = verdict_of(&frames)?;
    if crate::roto::keeps_segmentations() {
        let mut m = verdicts().lock().unwrap_or_else(PoisonError::into_inner);
        if m.len() > 1024 {
            m.clear();
        }
        m.insert(key, v);
    }
    Some(v)
}

/// What Edge Mode means for the instance on `sf`.
pub fn resolve(s: &Settings, host: &dyn EffectHost, d: &CutoutData, sf: &SourceFrame) -> Resolved {
    if let Some(mode) = s.pick {
        return Resolved { mode, auto: false, why: Why::Chosen };
    }
    match shot_verdict(host, d, sf) {
        Some(v) if v.animation() => Resolved { mode: Mode::Hard, auto: true, why: Why::Animation(v) },
        Some(v) if host.matte_installed(MATTE_MODEL) => Resolved { mode: Mode::Soft, auto: true, why: Why::LiveAction(v) },
        Some(v) => Resolved { mode: Mode::Plain, auto: true, why: Why::NoMattingModel(v) },
        None => Resolved { mode: Mode::Plain, auto: true, why: Why::Unread },
    }
}

fn resolved_map() -> &'static Mutex<HashMap<u32, Resolved>> {
    static R: OnceLock<Mutex<HashMap<u32, Resolved>>> = OnceLock::new();
    R.get_or_init(Default::default)
}

/// What instance `seed`'s last render resolved Edge Mode to (the header and the Auto popup).
pub fn last_resolved(seed: u32) -> Option<Resolved> {
    resolved_map().lock().unwrap_or_else(PoisonError::into_inner).get(&seed).copied()
}

pub(crate) fn note_resolved(seed: u32, r: Resolved) {
    let mut m = resolved_map().lock().unwrap_or_else(PoisonError::into_inner);
    if m.len() > 4096 {
        m.clear();
    }
    m.insert(seed, r);
}

// ---------------------------------------------------------------- soft alphas

/// A refined alpha (0-255), full resolution of the layer's source frame.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SoftAlpha {
    pub w: usize,
    pub h: usize,
    pub data: Vec<u8>,
}

/// What [`EffectHost::cutout_refine`] is asked: refine `trimap` (0 / [`te::UNKNOWN`] / 255, `w ×
/// h`) on `frame` (the source frame at full resolution, `w × h`) with `model`, kept as `key`.
pub struct SoftReq<'a> {
    pub key: u64,
    pub model: &'static str,
    pub frame: &'a Image,
    pub trimap: &'a [u8],
    pub w: usize,
    pub h: usize,
}

thread_local! {
    /// The keys refined on this thread inside [`refining`] (a stack: nested calls each keep theirs).
    static REFINING: RefCell<Vec<Vec<u64>>> = const { RefCell::new(Vec::new()) };
}

/// Run `f` (renders of Remove Background instances) making every missing soft alpha now, as a final
/// render does: the refine job (`cutout.refineEdges`). Returns the keys refined.
pub fn refining<R>(f: impl FnOnce() -> R) -> (R, Vec<u64>) {
    REFINING.with(|r| r.borrow_mut().push(vec![]));
    let out = f();
    let keys = REFINING.with(|r| r.borrow_mut().pop()).unwrap_or_default();
    (out, keys)
}

fn in_refining() -> bool {
    REFINING.with(|r| !r.borrow().is_empty())
}

fn note_refined(key: u64) {
    REFINING.with(|r| {
        if let Some(top) = r.borrow_mut().last_mut() {
            top.push(key);
        }
    });
}

/// How an instance's soft edges stand after a render.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Phase {
    /// Nothing soft asked, or every soft alpha was there.
    #[default]
    Done,
    /// A soft alpha isn't made yet (the preview showed the Hard edge).
    Refining,
    /// The matting model isn't installed (the preview showed the Hard edge).
    NeedsModel,
    /// A final render couldn't make one (reported as the failed step).
    Failed,
}

/// The per-frame edge work of one render ([`super::objects_edged`]).
pub struct Edger<'a> {
    pub host: &'a dyn EffectHost,
    pub d: &'a CutoutData,
    pub sf: &'a SourceFrame,
    pub reqs: &'a [CutoutReq],
    pub model: &'static str,
    pub s: Settings,
    pub mode: Mode,
    /// Straight colour (working space: what Decontaminate writes back) and line strength on the
    /// layer grid.
    pub rgb: Vec<[f32; 3]>,
    /// The straight colour the edge snap and Reduce Chatter compare, in a linear
    /// working space: sRGB-encoded (their distances assume it). `None`: `rgb` is that already.
    encoded: Option<Vec<[f32; 3]>>,
    pub lines: Option<Vec<f32>>,
    pub w: usize,
    pub h: usize,
    /// Grid pixels per source pixel.
    pub scale: f64,
    /// The layer's size (layer px).
    pub layer: [f64; 2],
    phase: Mutex<Phase>,
    /// The union of the unknown bands soft alphas went into (Decontaminate's region).
    soft_band: Mutex<Option<Vec<u8>>>,
}

/// `buf`'s straight colour on the `w × h` layer grid (placed by its offset; 0 outside).
pub fn rgb_on_grid(buf: &Buf, w: usize, h: usize) -> Vec<[f32; 3]> {
    let (ox, oy) = (buf.offset[0].round() as i64, buf.offset[1].round() as i64);
    (0..w * h)
        .map(|i| {
            let (bx, by) = ((i % w) as i64 + ox, (i / w) as i64 + oy);
            if bx < 0 || by < 0 || bx >= i64::from(buf.img.width) || by >= i64::from(buf.img.height) {
                return [0.0; 3];
            }
            let p = buf.img.get(bx, by);
            let a = p[3];
            if a > 1e-6 { [p[0] / a, p[1] / a, p[2] / a] } else { [0.0; 3] }
        })
        .collect()
}

/// The overrides of kind Refine of `object` covering `frame`.
fn refine_strokes(d: &CutoutData, object: u32, frame: i64) -> Vec<&super::Override> {
    d.overrides_at(object, frame).into_iter().filter(|o| o.kind == OverrideKind::Refine).collect()
}

/// Whether any Refine Edge stroke of a visible object covers `frame`.
pub fn has_refine(d: &CutoutData, frame: i64) -> bool {
    d.objects.iter().filter(|o| o.visible).any(|o| !refine_strokes(d, o.id, frame).is_empty())
}

impl<'a> Edger<'a> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        host: &'a dyn EffectHost,
        d: &'a CutoutData,
        sf: &'a SourceFrame,
        reqs: &'a [CutoutReq],
        model: &'static str,
        s: Settings,
        mode: Mode,
        buf: &Buf,
        // `buf` as [`crate::ai_matte::model_frame`] gives it in a linear working space.
        encoded: Option<&Buf>,
        guide: &Plane,
        w: usize,
        h: usize,
        scale: f64,
        layer: [f64; 2],
    ) -> Edger<'a> {
        let lines = (mode != Mode::Plain).then(|| line_map_luma(&guide.data, w, h, &LineOpts::default()).soft);
        Edger {
            host,
            d,
            sf,
            reqs,
            model,
            s,
            mode,
            rgb: rgb_on_grid(buf, w, h),
            encoded: encoded.map(|e| rgb_on_grid(e, w, h)),
            lines,
            w,
            h,
            scale,
            layer,
            phase: Mutex::new(Phase::Done),
            soft_band: Mutex::new(None),
        }
    }

    /// How the soft edges stand (the worst seen).
    pub fn phase(&self) -> Phase {
        *self.phase.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn note(&self, p: Phase) {
        let mut g = self.phase.lock().unwrap_or_else(PoisonError::into_inner);
        let rank = |p: Phase| match p {
            Phase::Done => 0,
            Phase::Refining => 1,
            Phase::NeedsModel => 2,
            Phase::Failed => 3,
        };
        if rank(p) > rank(*g) {
            *g = p;
        }
    }

    /// The unknown band the soft alphas went into (Decontaminate), if any.
    pub fn soft_band(&self) -> Option<Vec<u8>> {
        self.soft_band.lock().unwrap_or_else(PoisonError::into_inner).clone()
    }

    fn add_band(&self, tri: &[u8]) {
        let mut g = self.soft_band.lock().unwrap_or_else(PoisonError::into_inner);
        let b = g.get_or_insert_with(|| vec![0; tri.len()]);
        if b.len() == tri.len() {
            for (o, t) in b.iter_mut().zip(tri) {
                if *t == te::UNKNOWN {
                    *o = 1;
                }
            }
        }
    }

    /// The Refine Edge strokes of `object` on `frame` as coverage on a `w × h` grid of `scale`
    /// grid pixels per source pixel, and their hash (`None`: no stroke).
    fn refine_cov(&self, object: u32, frame: i64, w: usize, h: usize, scale: f64) -> Option<(Vec<f32>, u64)> {
        let strokes = refine_strokes(self.d, object, frame);
        if strokes.is_empty() {
            return None;
        }
        let mut cov = vec![0.0f32; w * h];
        let mut hh = KeyHasher::new();
        for o in strokes {
            let pts = match self.host.source_frame_at(frame) {
                Some(sf) => crate::autocutout_follow::carried(self.host, &sf, o),
                None => o.points.clone(),
            };
            for p in &pts {
                hh.write_u64(u64::from(p[0].to_bits()));
                hh.write_u64(u64::from(p[1].to_bits()));
            }
            hh.write_u64(u64::from(o.radius.to_bits()));
            let c = effectcraft_track::cutout::overrides::coverage(&pts, o.radius, w, h, scale as f32);
            for (a, b) in cov.iter_mut().zip(&c) {
                *a = a.max(*b);
            }
        }
        Some((cov, crate::source_frame::fold(hh.finish())))
    }

    /// The key of `object`'s soft alpha on source frame `frame` (`req`: its mask's request there).
    /// `masks`: the masks it is refined from ([`masks_sig`]).
    fn key(&self, req: &CutoutReq, masks: u64, strokes: Option<u64>, src: (usize, usize)) -> u64 {
        let mut k = KeyHasher::new();
        k.write_str("ec.cutout.soft");
        // A linear working space's alphas were made from raw frames before.
        k.write_u64(if self.sf.linear { 2 } else { 1 }); // A wide space: `req.stamp` ([`super::stamp_of`])
        k.write_u64(req.stamp);
        k.write_u64(req.frame as u64);
        k.write_u64(u64::from(req.object));
        k.write_str(req.model);
        k.write_u64(req.segment_key);
        k.write_str(MATTE_MODEL);
        k.write_u64(self.s.width.to_bits());
        k.write_u64(u64::from(self.mode == Mode::Soft));
        k.write_u64(strokes.unwrap_or(0));
        k.write_u64(src.0 as u64);
        k.write_u64(src.1 as u64);
        k.write_u64(masks);
        crate::source_frame::fold(k.finish())
    }

    /// `object`'s mask on source frame `frame` when it is that frame's own (the neighbours).
    fn own_mask_at(&self, object: u32, frame: i64) -> Option<(CutoutReq, Arc<Mask>)> {
        let r = requests(self.d, super::stamp_of(self.sf), frame, self.model).into_iter().find(|r| r.object == object)?;
        match self.host.cutout_mask(&r) {
            CutoutFrame::Ready(m) => Some((r, m)),
            _ => None,
        }
    }

    /// A soft alpha on this grid (bilinear when its size differs).
    fn on_grid(&self, a: &SoftAlpha) -> Option<Vec<u8>> {
        if a.data.len() != a.w.checked_mul(a.h)? || a.w == 0 {
            return None;
        }
        if (a.w, a.h) == (self.w, self.h) {
            return Some(a.data.clone());
        }
        let p = Plane { w: a.w, h: a.h, data: a.data.iter().map(|v| f32::from(*v) / 255.0).collect() };
        let r = resample(&p, (self.w, self.h), Mapping::fit((a.w, a.h), (self.w, self.h)), None);
        Some(r.data.iter().map(|v| (v * 255.0).round().clamp(0.0, 255.0) as u8).collect())
    }

    /// One object's edges: `up` its upsampled mask on the grid, `mine` its masks (for a refine
    /// at full resolution), `own`: whether they are the frame's own (no nearest stand-in).
    pub fn object(&self, object: u32, up: Plane, mine: &[Arc<Mask>], own: bool) -> Plane {
        let (w, h) = (self.w, self.h);
        if up.data.len() != w * h || self.rgb.len() != w * h {
            return up;
        }
        let width = (self.s.width * self.scale) as f32;
        let refine = self.refine_cov(object, self.sf.index, w, h, self.scale);
        let base = if self.mode == Mode::Plain {
            up.data.clone()
        } else {
            let rgb = self.encoded.as_deref().unwrap_or(&self.rgb);
            let hard = te::hard(rgb, &up.data, self.lines.as_deref(), w, h, width);
            let nb = |f: i64| self.own_mask_at(object, f).map(|(_, m)| union_on_grid(&[m], w, h, None).data);
            let (prev, next) = (nb(self.sf.index - 1), nb(self.sf.index + 1));
            te::finish(rgb, &hard, prev.as_deref(), next.as_deref(), w, h, width, self.s.chatter, self.s.motion_blur)
        };
        let soft_wanted = self.mode == Mode::Soft || refine.is_some();
        if !soft_wanted || !own {
            return Plane { w, h, data: base };
        }
        let band = (self.mode == Mode::Soft).then_some(width);
        let tri = te::trimap(&up.data, refine.as_ref().map(|(c, _)| c.as_slice()), w, h, band);
        if !te::has_unknown(&tri) {
            return Plane { w, h, data: base };
        }
        let Some(req) = self.reqs.iter().find(|r| r.object == object) else { return Plane { w, h, data: base } };
        let src_size = self.host.source_frame().map(|s| (s.size.0 as usize, s.size.1 as usize)).unwrap_or((w, h));
        let key = self.key(req, masks_sig(mine), refine.as_ref().map(|(_, k)| *k), src_size);
        let soft = match self.host.cutout_soft(key) {
            Some(a) => a,
            None if self.host.final_render() || in_refining() => match self.refine_now(object, key, mine, band.is_some()) {
                Ok(a) => a,
                Err(e) => {
                    self.note(Phase::Failed);
                    self.host.ai_step_failed(&format!("Remove Background: refining the edges of source frame {}: {e}", self.sf.index));
                    return Plane { w, h, data: base };
                }
            },
            None => {
                self.note(if self.host.matte_installed(MATTE_MODEL) { Phase::Refining } else { Phase::NeedsModel });
                self.host.provisional();
                return Plane { w, h, data: base };
            }
        };
        let Some(g) = self.on_grid(&soft) else { return Plane { w, h, data: base } };
        let mut out = te::with_soft(&base, &g, &tri);
        // Reduce Chatter with the neighbours' refined alphas (only those already made).
        let nbs: Vec<Vec<f32>> = [self.sf.index - 1, self.sf.index + 1]
            .into_iter()
            .filter_map(|f| {
                let (r, m) = self.own_mask_at(object, f)?;
                let strokes = self.refine_cov(object, f, w, h, self.scale).map(|(_, k)| k);
                let a = self.host.cutout_soft(self.key(&r, masks_sig(&[m]), strokes, src_size))?;
                let g = self.on_grid(&a)?;
                Some(g.iter().map(|v| f32::from(*v) / 255.0).collect())
            })
            .collect();
        let refs: Vec<&[f32]> = nbs.iter().map(Vec::as_slice).collect();
        te::soft_chatter(&mut out, &refs, &tri, self.s.chatter);
        self.add_band(&tri);
        Plane { w, h, data: out }
    }

    /// Make `object`'s soft alpha now at the source frame's full resolution.
    fn refine_now(&self, object: u32, key: u64, mine: &[Arc<Mask>], band: bool) -> Result<Arc<SoftAlpha>, String> {
        let src = self.host.source_pixels(self.sf.index).ok_or_else(|| "the source frame couldn't be read".to_string())?;
        // What the matting network and the trimap's guide read: encoded colour.
        let src = crate::ai_matte::model_pixels(src, self.sf.model_space());
        let (fw, fh) = (src.width as usize, src.height as usize);
        if fw == 0 || fh == 0 {
            return Err("an empty source frame".into());
        }
        let guide = Plane::luma(&src);
        let up = union_on_grid(mine, fw, fh, Some(&guide));
        // Full-resolution pixels per layer pixel, and per source pixel (the strokes).
        let per_layer = fw as f64 / self.layer[0].max(1.0);
        let refine = self.refine_cov(object, self.sf.index, fw, fh, fw as f64 / f64::from(self.sf.size.0.max(1)));
        let width = band.then_some((self.s.width * per_layer) as f32);
        let tri = te::trimap(&up.data, refine.as_ref().map(|(c, _)| c.as_slice()), fw, fh, width);
        let a = self.host.cutout_refine(&SoftReq { key, model: MATTE_MODEL, frame: &src, trimap: &tri, w: fw, h: fh })?;
        note_refined(key);
        Ok(a)
    }
}

/// A signature of the masks a soft alpha is refined from: a mask made again
/// under the same request (a Propagate pass replacing it, a fallback's redone, an evicted one
/// re-made) gets its own soft alpha, never the old mask's edge over its band. Word-wise, so the
/// render reads each mask once more at memory speed.
fn masks_sig(masks: &[Arc<Mask>]) -> u64 {
    let mut h: u64 = 0x2962_cbf2_9ce4_8422;
    let mut mix = |v: u64| h = (h ^ v).wrapping_mul(0x0100_0000_01b3).rotate_left(29);
    for m in masks {
        mix(m.w as u64);
        mix(m.h as u64);
        let (words, rest) = m.matte.as_chunks::<8>();
        words.iter().for_each(|w| mix(u64::from_le_bytes(*w)));
        rest.iter().for_each(|b| mix(u64::from(*b) | 0x100));
    }
    h
}

/// Decontaminate (Soft): `buf`'s edge colours inside `band` pulled towards the object's own for
/// `alpha` (layer grid), with Roto Brush's decontamination. Returns the colours on the grid and
/// where they changed (`None`: nothing to do).
pub fn decontaminate(rgb: &[[f32; 3]], alpha: &Plane, band: &[u8], width: f64, scale: f64) -> Option<Vec<[f32; 3]>> {
    let n = alpha.w.checked_mul(alpha.h)?;
    if rgb.len() != n || band.len() != n || alpha.data.len() != n {
        return None;
    }
    let mut c = rgb.to_vec();
    let p = effectcraft_track::roto::refine::MatteParams { decontaminate: true, decontamination: 100.0, extend_where_smoothed: false, ..Default::default() };
    let map = effectcraft_track::roto::refine::decontaminate(&mut c, &alpha.data, band, (alpha.w, alpha.h), &p, width * scale, scale);
    map.iter().any(|m| *m > 0.0).then_some(c)
}
