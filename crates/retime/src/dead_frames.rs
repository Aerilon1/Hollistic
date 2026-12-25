//! Remove Dead Frames' logic: the detection modes, the similarity and cadence analyses
//! over a frame source, applying (or clearing) the maps on a project, and the kept-frames copy of
//! footage. The engine's `ai_retime` module owns the commands, the background job, the FlowNetS
//! analysis (it needs the ML worker) and the file → frame source plumbing.

use std::sync::Arc;

use effectcraft_project::{DedupMap, Footage, FootageKind, ItemId, ItemKind, Project};
use effectcraft_raster::dedup::{self, Method};
use effectcraft_raster::{Image, cadence::cadence_kept};
use effectcraft_time::FrameRate;
use serde_json::{Value, json};

use crate::CANCELLED;

/// A source of the frames of one file: frame `i` (0-based), if it decodes.
pub type FrameFn<'a> = &'a dyn Fn(i64) -> Option<Arc<Image>>;

/// Frames in the file.
pub fn frame_count(f: &Footage) -> i64 {
    // Image sequences span their numbering (a gap shows placeholder frames).
    if f.kind == FootageKind::Sequence && !f.sequence.is_empty() {
        return f.sequence_frames();
    }
    let den = effectcraft_time::TICKS_PER_SECOND as i128 * f.frame_rate.den as i128;
    ((f.duration.0 as i128 * f.frame_rate.num as i128 + den / 2) / den) as i64
}

/// How Remove Dead Frames picks the frames it keeps: frames too similar to the last one
/// kept are dropped (`Similar`), or animation drawn on twos / threes keeps one frame per drawing
/// at its place in time (`Cadence`: the step, `None` = twos or threes, whichever the footage
/// shows). A cadence finds the drawings even when the background or an overlay moves on every
/// frame, which similarity can't.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Detect {
    Similar(Method),
    Cadence(Option<u32>),
}

impl Detect {
    /// `method` (`ssim`, `mse`, `vmaf`, `flownets` or `cadence`) and, for a cadence, `step`
    /// (2 to 8; anything else = found from the footage).
    pub fn parse(method: &str, step: Option<f64>) -> Option<Detect> {
        if method.eq_ignore_ascii_case("cadence") {
            return Some(Detect::Cadence(step.map(f64::round).filter(|v| (2.0..=8.0).contains(v)).map(|v| v as u32)));
        }
        Method::parse(method).map(Detect::Similar)
    }

    /// The sensitivity a run uses when none is given (a cadence has none).
    pub fn default_sensitivity(self) -> f32 {
        match self {
            Detect::Similar(m) => m.default_sensitivity(),
            Detect::Cadence(_) => 0.0,
        }
    }
}

/// The method parameter's error text.
pub const METHODS: &str = "method: ssim|mse|vmaf|flownets|cadence";

/// Where a timed map's in-betweens come from (Remove Dead Frames' result).
pub const FILL_GAPS_NOTE: &str = "The kept drawings hold until the next one: AI > Smooth Motion > Fill Gaps Between Drawings makes the frames between them, and Clip > Speed > New Timeline from Kept Frames plays just the drawings.";

/// The name of a kept-frames copy: the original's, without its extension, and this.
pub const KEPT_SUFFIX: &str = " (Kept Frames)";

/// Decode the `n` frames of a file and keep one per drawing by similarity (`method` is not
/// FlowNetS: that one runs in the ML worker). `progress(done, total)` returns false to cancel
/// (`Err(CANCELLED)`); `path` names the file in the error for a file nothing decodes from.
pub fn analyse_similar(frame: FrameFn, path: &str, n: i64, method: Method, sensitivity: f32, progress: &dyn Fn(u64, u64) -> bool) -> Result<DedupMap, String> {
    let mut kept = vec![];
    let mut last: Option<dedup::Thumb> = None;
    for i in 0..n {
        let Some(img) = frame(i) else { continue };
        let t = dedup::thumb(&img);
        if last.as_ref().is_some_and(|k| dedup::is_duplicate(k, &t, method, sensitivity)) {
            // A held drawing.
        } else {
            kept.push(i as u32);
            last = Some(t);
        }
        if i % 4 == 3 && !progress(i as u64 + 1, n as u64) {
            return Err(CANCELLED.to_string());
        }
    }
    if kept.is_empty() {
        return Err(format!("{path}: no frames could be decoded"));
    }
    Ok(DedupMap { kept, total: n as u32, method: method.name().into(), sensitivity, timed: false, packed_from: None })
}

/// Mean absolute luma difference of two thumbnails, 0–255.
pub fn thumb_diff(a: &dedup::Thumb, b: &dedup::Thumb) -> f32 {
    if a.luma.len() != b.luma.len() || a.luma.is_empty() {
        return 255.0;
    }
    a.luma.iter().zip(&b.luma).map(|(p, q)| (p - q).abs()).sum::<f32>() * 255.0 / a.luma.len() as f32
}

/// Remove Dead Frames ▸ On twos / threes: one frame per drawing ([`cadence_kept`]) in a
/// timed map ([`DedupMap::timed`]): the clip keeps its length and its time remapping, and frame
/// blending makes the frames between the drawings. The map's `sensitivity` holds the step.
pub fn analyse_cadence(frame: FrameFn, path: &str, n: i64, step: Option<u32>, progress: &dyn Fn(u64, u64) -> bool) -> Result<DedupMap, String> {
    let mut d = Vec::with_capacity(n.max(0) as usize);
    let mut last: Option<dedup::Thumb> = None;
    let mut decoded = 0;
    for i in 0..n {
        let t = frame(i).map(|img| dedup::thumb(&img));
        decoded += usize::from(t.is_some());
        // A frame that can't be decoded counts as held.
        d.push(match (&last, &t) {
            (Some(a), Some(b)) => thumb_diff(a, b),
            _ => 0.0,
        });
        if t.is_some() {
            last = t;
        }
        if i % 4 == 3 && !progress(i as u64 + 1, n as u64) {
            return Err(CANCELLED.to_string());
        }
    }
    if decoded == 0 {
        return Err(format!("{path}: no frames could be decoded"));
    }
    let (kept, step) = cadence_kept(&d, step);
    Ok(DedupMap { kept, total: n as u32, method: "cadence".into(), sensitivity: step as f32, timed: true, packed_from: None })
}

/// Set (or clear) the maps; layers that ran to the clip's end still do. Returns how many layers
/// extend past the shortened clip.
pub fn set_maps(proj: &mut Project, maps: &[(ItemId, Option<DedupMap>)]) -> usize {
    let mut past = 0;
    for (item, map) in maps {
        let Some(ItemKind::Footage(f)) = proj.item_mut(*item).map(|x| &mut x.kind) else { continue };
        let old = f.play_duration();
        // A kept-frames copy goes back to its own rate first.
        unpack(f);
        f.dedup = map.clone();
        let new = f.play_duration();
        if new == old {
            continue;
        }
        let ids: Vec<ItemId> = proj.comps().map(|(id, _)| *id).collect();
        for cid in ids {
            for l in proj.comp_mut(cid).into_iter().flat_map(|c| c.layers.iter_mut()) {
                if l.source.item() != Some(*item) {
                    continue;
                }
                if (l.stretch - 100.0).abs() < 1e-9 && l.out_point == l.start_time + old && l.props.get("timeRemap").is_none() {
                    l.out_point = l.start_time + new;
                } else if l.props.get("timeRemap").is_none() && l.layer_time(l.out_point) > new {
                    past += 1;
                }
            }
        }
    }
    past
}

/// `item` still plays the file `f` was analysed from (not replaced, reloaded at
/// another length or conformed to another rate while the analysis ran in the background).
pub fn same_file(p: &Project, item: ItemId, f: &Footage) -> bool {
    match p.item(item).map(|i| &i.kind) {
        Some(ItemKind::Footage(now)) => {
            now.path == f.path && now.kind == f.kind && now.frame_rate == f.frame_rate && now.duration == f.duration && now.sequence == f.sequence
        }
        _ => false,
    }
}

/// What a run reports about one item's map.
pub fn map_report(item: ItemId, m: &DedupMap) -> Value {
    let mut v = json!({"item": item.0, "kept": m.kept.len(), "total": m.total});
    if m.timed {
        v["keepTiming"] = json!(true);
    }
    if m.method == "cadence" {
        v["step"] = json!(m.sensitivity as u32);
    }
    v
}

/// How many file frames a drawing of `m` lasts (a cadence map's step; otherwise the
/// commonest gap between kept frames) and whether every drawing lasts exactly that (the first and
/// last may be shorter: the clip starts or ends mid-drawing). `false`: mixed timing (some threes
/// among twos, holds), so playing the drawings at one rate is only approximately real time.
pub fn drawing_step(m: &DedupMap) -> (u32, bool) {
    let gaps: Vec<u32> = m.kept.windows(2).map(|w| w[1].saturating_sub(w[0])).collect();
    let mut count: std::collections::BTreeMap<u32, usize> = Default::default();
    for g in &gaps {
        *count.entry(*g).or_default() += 1;
    }
    // The commonest gap (the shorter one on a tie).
    let common = count.iter().max_by(|a, b| a.1.cmp(b.1).then(b.0.cmp(a.0))).map_or(1, |(g, _)| *g);
    let step = if m.method == "cadence" && m.sensitivity >= 1.0 { m.sensitivity.round() as u32 } else { common }.max(1);
    let tail = m.total.saturating_sub(m.kept.last().copied().unwrap_or(0));
    let exact = gaps.first().is_none_or(|g| *g <= step) && gaps.iter().skip(1).all(|g| *g == step) && (1..=step).contains(&tail);
    (step, exact)
}

/// A kept-frames copy ([`DedupMap::packed_from`]) back at the rate it was interpreted at
/// before (every file frame at real speed again), its duration refitted to its frames at it.
pub fn unpack(f: &mut Footage) {
    let Some(rate) = f.dedup.as_ref().and_then(|m| m.packed_from) else { return };
    let frames = frame_count(f);
    f.frame_rate = rate;
    // The copy's own conform: the original had none when its rate is the file's.
    if f.native_rate == Some(rate) {
        f.native_rate = None;
    }
    if f.kind == FootageKind::Sequence && !f.sequence.is_empty() {
        f.sync_sequence_duration();
    } else {
        f.duration = rate.tick_of(frames);
    }
    if let Some(m) = &mut f.dedup {
        m.packed_from = None;
    }
}

/// The footage copy `footage.keptFramesComp` makes, and what its composition needs to know.
#[derive(Clone, Debug)]
pub struct KeptCopy {
    /// The copy: its map not timed, interpreted at the drawing rate (the footage itself, unchanged,
    /// when it already is such a copy).
    pub copy: Footage,
    /// The drawing rate: the footage's rate ÷ the step.
    pub rate: FrameRate,
    /// The footage already was a kept-frames copy, which plays its drawings at real speed.
    pub packed: bool,
    /// How many file frames a drawing lasts ([`drawing_step`]).
    pub step: u32,
    /// Every drawing lasts exactly `step` frames.
    pub exact: bool,
}

/// The kept-frames copy of `f` (whose dead-frame map is `m`): a copy conformed to the drawing
/// rate, so frame i of the file lasts one drawing. A kept-frames copy already plays its drawings
/// at real speed: a new composition holds it as it is (dividing its rate again would play it at
/// half speed).
pub fn kept_copy(f: &Footage, m: &DedupMap) -> KeptCopy {
    let (step, exact) = drawing_step(m);
    let packed = m.packed_from.is_some();
    let rate = if packed { f.frame_rate } else { FrameRate::new(f.frame_rate.num, f.frame_rate.den.saturating_mul(i64::from(step))) };
    let mut copy = f.clone();
    if !packed {
        copy.dedup = Some(DedupMap { timed: false, packed_from: Some(f.frame_rate), ..m.clone() });
        // Conformed to the drawing rate: frame i of the file lasts one drawing.
        copy.native_rate.get_or_insert(f.frame_rate);
        copy.frame_rate = rate;
        if copy.kind == FootageKind::Sequence && !copy.sequence.is_empty() {
            copy.sync_sequence_duration();
        } else {
            copy.duration = rate.tick_of(frame_count(f));
        }
    }
    KeptCopy { copy, rate, packed, step, exact }
}
