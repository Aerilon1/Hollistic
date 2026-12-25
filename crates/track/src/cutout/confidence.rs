//! Remove Background's confidence and problem frames.
//! Per frame of an object:
//!
//! `conf = min(the model's IoU estimate, 1 − the area jump vs the median of the ±2 frames,
//! the forward / backward passes' agreement)` (a later step keeps the agreement),
//!
//! and the frame is a **problem** when `conf <` [`THRESHOLD`] or the object is **lost** (an empty
//! mask after non-empty neighbours). What is unknown (no estimate, no second pass) counts as 1.
//! Derived data: the stats come from the mask store, nothing is saved in the project.

use serde::Serialize;

/// Below this confidence a frame is a problem.
pub const THRESHOLD: f32 = 0.7;
/// A mask covering less than this part of the frame is empty.
pub const EMPTY: f32 = 1e-4;

/// What is known about one frame's mask of one object.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FrameStat {
    pub frame: i64,
    /// The part of the frame the mask covers (0-1); `None`: no mask (not judged).
    pub area: Option<f32>,
    /// The model's IoU estimate.
    pub iou: Option<f32>,
    /// The IoU of the two passes' masks through the frame.
    pub agreement: Option<f32>,
}

/// Why a frame is a problem.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum Reason {
    /// The model's IoU estimate is low.
    Iou,
    /// The area jumps against the neighbouring frames.
    Area,
    /// The forward and backward passes disagree.
    Disagreement,
    /// The object vanished (an empty mask after non-empty neighbours).
    Lost,
}

impl Reason {
    pub fn key(self) -> &'static str {
        match self {
            Reason::Iou => "iou",
            Reason::Area => "area",
            Reason::Disagreement => "disagreement",
            Reason::Lost => "lost",
        }
    }
}

/// A problem frame.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Problem {
    pub frame: i64,
    pub confidence: f32,
    pub reasons: Vec<Reason>,
}

fn median(mut v: Vec<f32>) -> Option<f32> {
    if v.is_empty() {
        return None;
    }
    v.sort_by(f32::total_cmp);
    let n = v.len();
    Some(if n % 2 == 1 { v[n / 2] } else { (v[n / 2 - 1] + v[n / 2]) / 2.0 })
}

/// The confidence of `stats[i]` and the reasons it is low (`stats` in frame order, one object).
pub fn judge(stats: &[FrameStat], i: usize) -> (f32, Vec<Reason>) {
    let Some(s) = stats.get(i) else { return (1.0, vec![]) };
    let Some(area) = s.area else { return (1.0, vec![]) };
    let near: Vec<f32> = (i.saturating_sub(2)..=i.saturating_add(2))
        .filter(|j| *j != i)
        .filter_map(|j| stats.get(j))
        .filter(|n| n.frame.abs_diff(s.frame) <= 2)
        .filter_map(|n| n.area)
        .collect();
    let mut reasons = vec![];
    let lost = area < EMPTY && near.iter().any(|a| *a >= EMPTY);
    let area_conf = match median(near) {
        Some(m) if area.max(m) >= EMPTY => 1.0 - (area - m).abs() / area.max(m),
        _ => 1.0,
    };
    let iou = s.iou.filter(|v| v.is_finite()).unwrap_or(1.0).clamp(0.0, 1.0);
    let agree = s.agreement.filter(|v| v.is_finite()).unwrap_or(1.0).clamp(0.0, 1.0);
    if iou < THRESHOLD {
        reasons.push(Reason::Iou);
    }
    if lost {
        reasons.push(Reason::Lost);
    } else if area_conf < THRESHOLD {
        reasons.push(Reason::Area);
    }
    if agree < THRESHOLD {
        reasons.push(Reason::Disagreement);
    }
    (iou.min(area_conf).min(agree), reasons)
}

/// The problem frames of one object's `stats` (in frame order).
pub fn problems(stats: &[FrameStat]) -> Vec<Problem> {
    (0..stats.len())
        .filter_map(|i| {
            let (confidence, reasons) = judge(stats, i);
            (!reasons.is_empty()).then(|| Problem { frame: stats[i].frame, confidence, reasons })
        })
        .collect()
}

/// The problem frame to go to from `now` among `frames` (sorted or not): the next one after it
/// (`next`) or the previous one before it; `None` past the last / before the first (as the
/// marker jumps: no wrap).
pub fn step(frames: &[i64], now: i64, next: bool) -> Option<i64> {
    if next { frames.iter().copied().filter(|f| *f > now).min() } else { frames.iter().copied().filter(|f| *f < now).max() }
}
