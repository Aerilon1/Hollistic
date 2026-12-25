//! The bench's scores: J&F of a frame (`autocutout::score`, DAVIS's J and F), the
//! mean over a clip's ground-truth frames, and what a run's curve (the mean J&F after each user
//! action) says: J&F at a number of actions, the actions to reach the target, the area under it.

use effectcraft_effects::autocutout::score;

/// The J&F a run has to reach (the plan's "J&F ≥ 0.95").
pub const TARGET: f64 = 0.95;
/// The most actions the scripted user takes.
pub const MAX_ACTIONS: usize = 20;

/// A `w × h` mask.
#[derive(Clone, Debug, PartialEq)]
pub struct Mask {
    pub w: usize,
    pub h: usize,
    pub on: Vec<bool>,
}

impl Mask {
    pub fn empty(w: usize, h: usize) -> Mask {
        Mask { w, h, on: vec![false; w * h] }
    }
}

/// J and F of `pred` against `truth` (a size mismatch scores 0).
pub fn frame_score(pred: &Mask, truth: &Mask) -> score::Score {
    if (pred.w, pred.h) != (truth.w, truth.h) {
        return score::Score { j: 0.0, f: 0.0 };
    }
    score::score(&pred.on, &truth.on, truth.w, truth.h)
}

/// The mean J, F and J&F of `preds` against `truths` (frame by frame).
pub fn clip_score(preds: &[Mask], truths: &[Mask]) -> (f64, f64, f64) {
    if truths.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    let n = truths.len() as f64;
    let (mut j, mut f) = (0.0, 0.0);
    for (i, t) in truths.iter().enumerate() {
        let s = preds.get(i).map_or(score::Score { j: 0.0, f: 0.0 }, |p| frame_score(p, t));
        j += s.j;
        f += s.f;
    }
    (j / n, f / n, (j + f) / (2.0 * n))
}

/// J&F after `k` actions (≥ 1) of a curve (the value after each action; past its end the last
/// one: a run that stopped keeps its result).
pub fn jf_at(curve: &[f64], k: usize) -> f64 {
    curve.get(k.max(1) - 1).or(curve.last()).copied().unwrap_or(0.0)
}

/// The actions a curve took to reach `target` (`None`: never).
pub fn actions_to(curve: &[f64], target: f64) -> Option<usize> {
    curve.iter().position(|v| *v >= target).map(|i| i + 1)
}

/// The mean of the curve over 1..=[`MAX_ACTIONS`] actions (J&F at equal clicks, all budgets).
pub fn area(curve: &[f64]) -> f64 {
    (1..=MAX_ACTIONS).map(|k| jf_at(curve, k)).sum::<f64>() / MAX_ACTIONS as f64
}
