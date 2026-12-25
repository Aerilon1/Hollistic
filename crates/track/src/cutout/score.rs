//! How good a cut-out is:
//! the video-segmentation scores J (region similarity, the IoU) and F (the boundary F-measure,
//! boundaries matched within 0.8 % of the frame's diagonal, as the DAVIS benchmark does), and the
//! scripted user's next click ([`next_click`]: the centre of the largest error region). The
//! `cutout-bench` CLI and the regression suite's `cutout_jf` check use them.

use super::animation::inner_depth;

/// The boundary tolerance as a share of the frame's diagonal (DAVIS).
pub const BOUNDARY_SHARE: f64 = 0.008;

/// One frame's scores.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Score {
    pub j: f64,
    pub f: f64,
}

impl Score {
    /// The J&F mean.
    pub fn jf(&self) -> f64 {
        (self.j + self.f) / 2.0
    }
}

/// J: intersection over union of two `w × h` masks (both empty: 1).
pub fn jaccard(pred: &[bool], truth: &[bool]) -> f64 {
    let (mut i, mut u) = (0u64, 0u64);
    for (a, b) in pred.iter().zip(truth) {
        i += u64::from(*a && *b);
        u += u64::from(*a || *b);
    }
    if u == 0 { 1.0 } else { i as f64 / u as f64 }
}

/// A mask's boundary: the pixels whose right, lower or lower-right neighbour differs (the last
/// row and column have none), as DAVIS's `seg2bmap`.
pub fn boundary(m: &[bool], w: usize, h: usize) -> Vec<bool> {
    let at = |x: usize, y: usize| m.get(y * w + x).copied().unwrap_or(false);
    (0..w * h)
        .map(|i| {
            let (x, y) = (i % w, i / w);
            if x + 1 >= w || y + 1 >= h {
                return false;
            }
            let v = at(x, y);
            v != at(x + 1, y) || v != at(x, y + 1) || v != at(x + 1, y + 1)
        })
        .collect()
}

/// The boundary tolerance of a `w × h` frame in pixels (at least 1).
pub fn tolerance(w: usize, h: usize) -> f64 {
    (BOUNDARY_SHARE * ((w * w + h * h) as f64).sqrt()).ceil().max(1.0)
}

/// Each pixel's squared distance to the nearest pixel of `set` (none: far).
fn dist_to(set: &[bool], w: usize, h: usize) -> Vec<f32> {
    // The distance to the nearest set pixel is the depth of the pixels outside the set.
    let outside: Vec<bool> = set.iter().map(|v| !*v).collect();
    if !set.iter().any(|v| *v) {
        return vec![f32::MAX; w * h];
    }
    // `inner_depth` treats the plane's border as outside: pad so the border never counts.
    let (pw, ph) = (w + 2 * PAD, h + 2 * PAD);
    let mut padded = vec![true; pw * ph];
    for y in 0..h {
        for x in 0..w {
            padded[(y + PAD) * pw + x + PAD] = outside[y * w + x];
        }
    }
    let d = inner_depth(&padded, pw, ph);
    // A pixel nearer the padded border than any set pixel reads the border's distance; that is
    // at least PAD away, so it only matters beyond PAD (the tolerance is far below it).
    (0..w * h).map(|i| d.get((i / w + PAD) * pw + i % w + PAD).copied().unwrap_or(f32::MAX)).collect()
}

/// The padding [`dist_to`] keeps around the frame (more than any boundary tolerance it serves).
const PAD: usize = 64;

/// F: the boundary F-measure of `pred` against `truth` (`w × h`), boundaries matched within
/// [`tolerance`]. Both without a boundary: 1; one without: 0.
pub fn f_measure(pred: &[bool], truth: &[bool], w: usize, h: usize) -> f64 {
    let (bp, bt) = (boundary(pred, w, h), boundary(truth, w, h));
    let (np, nt) = (bp.iter().filter(|v| **v).count(), bt.iter().filter(|v| **v).count());
    if np == 0 && nt == 0 {
        return 1.0;
    }
    if np == 0 || nt == 0 {
        return 0.0;
    }
    let tol = tolerance(w, h).min(PAD as f64 - 1.0);
    let tol2 = (tol * tol) as f32;
    let (dt, dp) = (dist_to(&bt, w, h), dist_to(&bp, w, h));
    let hit_p = bp.iter().zip(&dt).filter(|(b, d)| **b && **d <= tol2).count();
    let hit_t = bt.iter().zip(&dp).filter(|(b, d)| **b && **d <= tol2).count();
    let (precision, recall) = (hit_p as f64 / np as f64, hit_t as f64 / nt as f64);
    if precision + recall == 0.0 { 0.0 } else { 2.0 * precision * recall / (precision + recall) }
}

/// J and F of `pred` against `truth` (`w × h`).
pub fn score(pred: &[bool], truth: &[bool], w: usize, h: usize) -> Score {
    if pred.len() != w * h || truth.len() != w * h {
        return Score { j: 0.0, f: 0.0 };
    }
    Score { j: jaccard(pred, truth), f: f_measure(pred, truth, w, h) }
}

/// What the scripted user does next: click (`positive`: add, else remove) at `x, y` (pixel
/// centres of the frame); `radius`: how far the click's spot is from the error region's edge (a
/// brush stroke's radius for tools that take strokes).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Click {
    pub x: f32,
    pub y: f32,
    pub positive: bool,
    pub radius: f32,
    /// The error region's size (pixels).
    pub area: usize,
}

/// The scripted user's click on one frame: the largest connected error region (4-connected:
/// missed foreground or kept background), clicked at its deepest point (farthest from its edge),
/// positive when it is missed foreground. `None`: no error.
pub fn next_click(pred: &[bool], truth: &[bool], w: usize, h: usize) -> Option<Click> {
    if w == 0 || h == 0 || pred.len() != w * h || truth.len() != w * h {
        return None;
    }
    let err: Vec<bool> = pred.iter().zip(truth).map(|(p, t)| p != t).collect();
    // Label the errors; a region is all missed or all extra (the two never touch as one, since
    // a missed and an extra pixel side by side are split by `truth`).
    let mut lab = vec![u32::MAX; w * h];
    let (mut best, mut best_n, mut next) = (u32::MAX, 0usize, 0u32);
    let mut stack = vec![];
    for start in 0..w * h {
        if lab[start] != u32::MAX || !err[start] {
            continue;
        }
        let kind = truth[start];
        lab[start] = next;
        stack.push(start);
        let mut n = 0usize;
        while let Some(i) = stack.pop() {
            n += 1;
            let (x, y) = (i % w, i / w);
            let mut visit = |j: usize| {
                if lab[j] == u32::MAX && err[j] && truth[j] == kind {
                    lab[j] = next;
                    stack.push(j);
                }
            };
            if x > 0 {
                visit(i - 1);
            }
            if x + 1 < w {
                visit(i + 1);
            }
            if y > 0 {
                visit(i - w);
            }
            if y + 1 < h {
                visit(i + w);
            }
        }
        if n > best_n {
            (best, best_n) = (next, n);
        }
        next += 1;
    }
    if best == u32::MAX {
        return None;
    }
    let region: Vec<bool> = lab.iter().map(|l| *l == best).collect();
    let d = inner_depth(&region, w, h);
    let at = (0..w * h).filter(|i| region[*i]).max_by(|a, b| d[*a].total_cmp(&d[*b]).then(b.cmp(a)))?;
    Some(Click { x: (at % w) as f32 + 0.5, y: (at / w) as f32 + 0.5, positive: truth[at], radius: d[at].sqrt().max(1.0), area: best_n })
}
