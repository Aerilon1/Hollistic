//! Auto Reframe's camera path: where a narrower window (a 9:16 crop of a 16:9 clip)
//! looks in every frame of an analysed clip.
//!
//! Per shot (never a pan across a cut):
//! 1. Faces are linked into tracklets (box overlap, short gaps bridged); the subject per frame
//!    is the best-scoring tracklet with hysteresis (a rival must lead by 30 % for 0.5 s), or
//!    every face when they fit in the window together. Without faces: the motion centroid.
//! 2. The target puts the subject's eyes on the eye line with room above the head; a lost
//!    subject is held for a second, then eased to the frame centre.
//! 3. A shot whose target stays inside the dead zone gets **one still window** (snapped to the
//!    centre when close). Otherwise the path is the **shortest line through a corridor**
//!    `target ± dead zone` (also bounded by the frame edges): exact holds while the subject
//!    stays in the dead zone, constant-speed pans when it walks, no wobble. Corners are rounded
//!    a little and the speed is capped.
//!
//! Everything is in normalised source coordinates (0–1 across the analysed frames).

use serde::{Deserialize, Serialize};

/// A detected face: box `[x0, y0, x1, y1]` (normalised) and confidence.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Det {
    pub b: [f32; 4],
    pub s: f32,
}

/// A detected object (Layer ▸ Detect Objects): box `[x0, y0, x1, y1]`
/// (normalised), score and COCO class.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ObjDet {
    pub b: [f32; 4],
    pub s: f32,
    pub c: u16,
}

/// One analysed frame.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Obs {
    /// Layer time (seconds).
    pub t: f64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub faces: Vec<Det>,
    /// Centroid of what moves (camera motion not removed), when anything does.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub motion: Option<[f32; 2]>,
    /// The objects Layer ▸ Detect Objects found at this time (the subject
    /// "Detected Object").
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub objects: Vec<ObjDet>,
}

/// What the analysis job found.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Analysis {
    /// Source size (pixels) the boxes were measured in.
    pub w: u32,
    pub h: u32,
    pub frames: Vec<Obs>,
    /// Layer times where a new shot starts.
    #[serde(default)]
    pub cuts: Vec<f64>,
    /// Whether faces were looked for (a face model was loaded).
    #[serde(default)]
    pub faces: bool,
}

impl Analysis {
    pub fn to_json(&self) -> String {
        serde_json::to_string(self).unwrap_or_default()
    }
    pub fn from_json(s: &str) -> Option<Analysis> {
        serde_json::from_str(s).ok()
    }
    /// The analysed layer-time range.
    pub fn range(&self) -> Option<(f64, f64)> {
        Some((self.frames.first()?.t, self.frames.last()?.t))
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Subject {
    /// Faces, else what moves, else the centre.
    #[default]
    Auto,
    Faces,
    Motion,
    /// A still centred window.
    Centre,
    /// The largest detected object of this COCO class per frame (Layer ▸ Detect
    /// Objects), framed by its centre; where none is, held, then eased to the centre.
    Object(u16),
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Axis {
    #[default]
    Both,
    Pan,
    Tilt,
}

/// Solver settings. Window sizes are normalised (a 9:16 window in a 16:9 frame filling its
/// height is `[0.316, 1.0]`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    pub window: [f64; 2],
    pub subject: Subject,
    /// Faces fitting in the window together are framed together.
    pub group: bool,
    /// Dead zone, as a fraction of the window.
    pub dead_zone: f64,
    /// How softly pans start and stop (σ, seconds; see [`smoothness_sigma`]).
    pub smooth: f64,
    /// Fastest pan, window widths per second.
    pub max_speed: f64,
    /// Eye line, fraction of the window height from its top.
    pub eye_line: f64,
    /// Room kept above the head, fraction of the window height.
    pub head_room: f64,
    pub axis: Axis,
}

impl Default for Settings {
    fn default() -> Self {
        Settings::preset(1, [0.316, 1.0])
    }
}

impl Settings {
    /// Tracking presets: 0 Slower, 1 Default, 2 Faster.
    pub fn preset(i: u32, window: [f64; 2]) -> Settings {
        let (dead_zone, max_speed, smoothness) = match i {
            0 => (0.18, 0.3, 80.0),
            2 => (0.06, 1.2, 35.0),
            _ => (0.12, 0.6, 60.0),
        };
        Settings {
            window,
            subject: Subject::Auto,
            group: true,
            dead_zone,
            smooth: smoothness_sigma(smoothness),
            max_speed,
            eye_line: 0.33,
            head_room: 0.10,
            axis: Axis::Both,
        }
    }
}

/// Smoothness 0–100 → Gaussian σ (seconds).
pub fn smoothness_sigma(s: f64) -> f64 {
    0.15 + (s.clamp(0.0, 100.0) / 100.0) * (1.2 - 0.15)
}

/// The solved path: the window centre per analysed frame (normalised).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Path {
    pub t: Vec<f64>,
    pub c: Vec<[f64; 2]>,
    /// Shot index per frame (no interpolation across a cut).
    pub shot: Vec<usize>,
}

impl Path {
    /// The centre at layer time `t` (held before the first and after the last frame).
    pub fn at(&self, t: f64) -> Option<[f64; 2]> {
        let n = self.t.len();
        if n == 0 || !t.is_finite() {
            return None;
        }
        let k = self.t.partition_point(|x| *x <= t);
        if k == 0 {
            return self.c.first().copied();
        }
        if k >= n {
            return self.c.last().copied();
        }
        let (i, j) = (k - 1, k);
        let (a, b) = (self.c.get(i)?, self.c.get(j)?);
        if self.shot.get(i) != self.shot.get(j) {
            // A cut between the two frames: no blend.
            return Some(*a);
        }
        let span = self.t[j] - self.t[i];
        let f = if span > 0.0 { ((t - self.t[i]) / span).clamp(0.0, 1.0) } else { 0.0 };
        Some([a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f])
    }
}

fn iou(a: &[f32; 4], b: &[f32; 4]) -> f32 {
    let ix = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0);
    let iy = (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
    let i = ix * iy;
    let u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i;
    if u > 0.0 { i / u } else { 0.0 }
}

/// Faces linked over the frames of one shot: per tracklet, its box per frame (`None` where
/// unseen).
fn tracklets(frames: &[Obs]) -> Vec<Vec<Option<Det>>> {
    const MAX_GAP: f64 = 0.5;
    let n = frames.len();
    let mut out: Vec<Vec<Option<Det>>> = vec![];
    // (tracklet, last frame seen)
    let mut alive: Vec<(usize, usize)> = vec![];
    for (i, f) in frames.iter().enumerate() {
        alive.retain(|&(_, last)| frames.get(last).is_some_and(|l| f.t - l.t <= MAX_GAP));
        let mut faces: Vec<Det> = f.faces.clone();
        faces.sort_by(|a, b| b.s.total_cmp(&a.s));
        let mut used: Vec<bool> = vec![false; alive.len()];
        for d in faces {
            let best = alive
                .iter()
                .enumerate()
                .filter(|(k, _)| !used[*k])
                .filter_map(|(k, &(tr, last))| {
                    let prev = out.get(tr)?.get(last)?.as_ref()?;
                    // Overlap, or a near centre for small fast faces.
                    let (pc, dc) = (centre(&prev.b), centre(&d.b));
                    let near = ((pc[0] - dc[0]).powi(2) + (pc[1] - dc[1]).powi(2)).sqrt() < (prev.b[2] - prev.b[0]).max(0.02);
                    let o = iou(&prev.b, &d.b);
                    (o > 0.2 || near).then_some((k, o + if near { 0.1 } else { 0.0 }))
                })
                .max_by(|a, b| a.1.total_cmp(&b.1));
            match best {
                Some((k, _)) => {
                    used[k] = true;
                    let tr = alive[k].0;
                    if let Some(slot) = out.get_mut(tr).and_then(|t| t.get_mut(i)) {
                        *slot = Some(d);
                    }
                    alive[k].1 = i;
                }
                None => {
                    let mut t = vec![None; n];
                    t[i] = Some(d);
                    out.push(t);
                    alive.push((out.len() - 1, i));
                    used.push(true);
                }
            }
        }
    }
    out
}

fn centre(b: &[f32; 4]) -> [f32; 2] {
    [(b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5]
}

/// How much a face counts: confidence × size × a little centrality.
fn score(d: &Det) -> f64 {
    let area = ((d.b[2] - d.b[0]) * (d.b[3] - d.b[1])).max(0.0) as f64;
    let c = centre(&d.b);
    let central = 1.0 - (c[0] as f64 - 0.5).abs() * 0.6;
    d.s as f64 * area.sqrt() * central
}

/// The box to frame in each frame of a shot (`None`: nothing to follow).
fn subject_boxes(frames: &[Obs], s: &Settings) -> Vec<Option<[f32; 4]>> {
    let n = frames.len();
    let tr = tracklets(frames);
    let mut out = vec![None; n];
    let mut cur: Option<usize> = None;
    // The frame the current subject was last seen in.
    let mut seen = 0usize;
    // A rival leading since this frame.
    let mut rival: Option<(usize, usize)> = None;
    for i in 0..n {
        let present: Vec<(usize, Det)> = tr.iter().enumerate().filter_map(|(k, t)| t.get(i).copied().flatten().map(|d| (k, d))).collect();
        if present.is_empty() {
            continue;
        }
        // Everyone, when they fit together.
        if s.group && present.len() > 1 {
            let u = present.iter().fold([1.0f32, 1.0, 0.0, 0.0], |u, (_, d)| [u[0].min(d.b[0]), u[1].min(d.b[1]), u[2].max(d.b[2]), u[3].max(d.b[3])]);
            if ((u[2] - u[0]) as f64) < s.window[0] * 0.8 && ((u[3] - u[1]) as f64) < s.window[1] * 0.8 {
                out[i] = Some(u);
                continue;
            }
        }
        let best = present.iter().max_by(|a, b| score(&a.1).total_cmp(&score(&b.1))).map(|p| p.0);
        let cur_det = cur.and_then(|c| present.iter().find(|p| p.0 == c).map(|p| p.1));
        match (cur_det, best) {
            // Missed for a moment (a blink, a turn): not lost yet; `fill` bridges the gap.
            (None, Some(_)) if cur.is_some() && frames[i].t - frames[seen].t <= 0.5 => continue,
            (None, Some(b)) => {
                // Lost (or nothing yet): the best one present.
                cur = Some(b);
                rival = None;
            }
            (Some(cd), Some(b)) if Some(b) != cur => {
                let bd = present.iter().find(|p| p.0 == b).map(|p| p.1);
                let leads = bd.is_some_and(|bd| score(&bd) > score(&cd) * 1.3);
                match rival {
                    Some((r, since)) if r == b && leads => {
                        if frames[i].t - frames[since].t >= 0.5 {
                            cur = Some(b);
                            rival = None;
                        }
                    }
                    _ if leads => rival = Some((b, i)),
                    _ => rival = None,
                }
            }
            _ => rival = None,
        }
        out[i] = cur.and_then(|c| present.iter().find(|p| p.0 == c)).map(|p| p.1.b);
        if out[i].is_some() {
            seen = i;
        }
    }
    out
}

/// The window centre that frames box `b` (eye line, head room), unclamped.
fn frame_box(b: &[f32; 4], s: &Settings) -> [f64; 2] {
    let (x0, y0, x1, y1) = (b[0] as f64, b[1] as f64, b[2] as f64, b[3] as f64);
    let wh = s.window[1];
    // BlazeFace boxes run from the brow to the chin: the eyes sit about a third down.
    let eyes = y0 + (y1 - y0) * 0.35;
    let mut cy = eyes - s.eye_line * wh + wh / 2.0;
    // Keep room above the head (the box top is the brow; the crown is ~40 % of the box higher).
    let crown = y0 - (y1 - y0) * 0.4;
    cy = cy.min(crown - s.head_room * wh + wh / 2.0);
    [(x0 + x1) / 2.0, cy]
}

fn gaussian(x: &[f64], t: &[f64], sigma: f64) -> Vec<f64> {
    if sigma <= 0.0 || x.len() < 3 {
        return x.to_vec();
    }
    let n = x.len();
    let mut out = vec![0.0; n];
    for i in 0..n {
        let (mut acc, mut w) = (0.0, 0.0);
        let mut j = i;
        while j > 0 && t[i] - t[j - 1] <= 3.0 * sigma {
            j -= 1;
        }
        let mut k = j;
        while k < n && t[k] - t[i] <= 3.0 * sigma {
            let d = (t[k] - t[i]) / sigma;
            let g = (-0.5 * d * d).exp();
            acc += g * x[k];
            w += g;
            k += 1;
        }
        out[i] = if w > 0.0 { acc / w } else { x[i] };
    }
    out
}

/// The shortest path through the corridor `lo ≤ x ≤ hi` (equivalently: the least sum of
/// squared steps; piecewise linear, touching the corridor only where it must). Solved by
/// over-relaxed projected Gauss–Seidel, coarse to fine.
fn taut(lo: &[f64], hi: &[f64]) -> Vec<f64> {
    let n = lo.len();
    if n == 0 {
        return vec![];
    }
    // Coarse first: every `step`-th sample with the tightest bounds of its neighbourhood.
    let mut x: Vec<f64> = (0..n).map(|i| (lo[i] + hi[i]) * 0.5).collect();
    if n > 64 {
        let step = 8;
        let m = n.div_ceil(step);
        let mut clo = vec![f64::NEG_INFINITY; m];
        let mut chi = vec![f64::INFINITY; m];
        for i in 0..n {
            let k = i / step;
            clo[k] = clo[k].max(lo[i]);
            chi[k] = chi[k].min(hi[i]);
        }
        for k in 0..m {
            if clo[k] > chi[k] {
                let mid = (clo[k] + chi[k]) * 0.5;
                (clo[k], chi[k]) = (mid, mid);
            }
        }
        let cx = taut(&clo, &chi);
        for (i, v) in x.iter_mut().enumerate() {
            let f = i as f64 / step as f64 - 0.5;
            let k0 = f.floor().max(0.0) as usize;
            let k1 = (k0 + 1).min(m - 1);
            let a = (f - k0 as f64).clamp(0.0, 1.0);
            *v = (cx[k0.min(m - 1)] * (1.0 - a) + cx[k1] * a).clamp(lo[i], hi[i]);
        }
    }
    let omega = 1.9;
    for _ in 0..4000 {
        let mut change = 0.0f64;
        for i in 0..n {
            let target = match (i.checked_sub(1).map(|k| x[k]), x.get(i + 1).copied()) {
                (Some(a), Some(b)) => (a + b) * 0.5,
                (Some(a), None) => a,
                (None, Some(b)) => b,
                (None, None) => x[i],
            };
            let v = (x[i] + omega * (target - x[i])).clamp(lo[i], hi[i]);
            change = change.max((v - x[i]).abs());
            x[i] = v;
        }
        if change < 1e-7 {
            break;
        }
    }
    x
}

/// A camera that stays put at least this long holds exactly (seconds).
const MIN_HOLD: f64 = 0.4;
/// Detection jitter smoothed out of the target before anything else (Gaussian σ, seconds).
const JITTER: f64 = 0.15;

/// One axis of one shot: the camera's centre per frame. `target` is the (jitter-smoothed)
/// target, `half` the window's half size, `dz` the dead zone (absolute), `smooth` how softly
/// pans start and stop (σ, seconds).
fn axis_path(target: &[f64], t: &[f64], half: f64, dz: f64, max_speed: f64, smooth: f64) -> Vec<f64> {
    // Pans start (and end) this much before (after) the hold they leave (reach).
    let lead = smooth * 0.4;
    let n = target.len();
    let (lo_b, hi_b) = (half, 1.0 - half);
    if n == 0 {
        return vec![];
    }
    if hi_b <= lo_b + 1e-9 {
        return vec![0.5; n];
    }
    let (mn, mx) = target.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), v| (a.min(*v), b.max(*v)));
    // Steady: one window for the whole shot.
    if mx - mn <= 2.0 * dz {
        let mut v: Vec<f64> = target.to_vec();
        v.sort_by(|a, b| a.total_cmp(b));
        let mut c = v[n / 2];
        if (c - 0.5).abs() < 0.08 && (0.5 - c).abs() <= dz + (mx - mn) / 2.0 {
            // Close to the centre (and the subject stays in the dead zone there): centred.
            if target.iter().all(|x| (x - 0.5).abs() <= dz) {
                c = 0.5;
            }
        }
        return vec![c.clamp(lo_b, hi_b); n];
    }
    let mut lo: Vec<f64> = target.iter().map(|x| (x - dz).clamp(lo_b, hi_b)).collect();
    let mut hi: Vec<f64> = target.iter().map(|x| (x + dz).clamp(lo_b, hi_b)).collect();
    // Holds: where a dead-zone follower stays put, the camera doesn't move at all; each hold
    // frames the subject as centrally as the corridor allows. The pans between holds are the
    // shortest lines through the corridor, starting a little early so they ease in.
    let mut follow = vec![target[0].clamp(lo[0], hi[0]); n];
    for i in 1..n {
        follow[i] = follow[i - 1].clamp(lo[i], hi[i]);
    }
    let mut i = 0;
    while i < n {
        let mut j = i;
        while j + 1 < n && (follow[j + 1] - follow[i]).abs() < 1e-12 {
            j += 1;
        }
        if t[j] - t[i] >= MIN_HOLD {
            let a = lo[i..=j].iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let b = hi[i..=j].iter().copied().fold(f64::INFINITY, f64::min);
            let mut run: Vec<f64> = target[i..=j].to_vec();
            run.sort_by(|x, y| x.total_cmp(y));
            let v = run[run.len() / 2].clamp(a.min(b), b.max(a));
            // Leave the ends of the hold (except at the shot's ends) free for the pans to ease.
            let first = if i == 0 { 0 } else { t[i..=j].partition_point(|x| *x < t[i] + lead) + i };
            let last = if j + 1 == n { j } else { j - t[i..=j].iter().rev().take_while(|x| **x > t[j] - lead).count().min(j - i) };
            for k in first..=last.max(first).min(j) {
                (lo[k], hi[k]) = (v, v);
            }
        }
        i = j + 1;
    }
    let mut x = taut(&lo, &hi);
    // Round the corners a little (ease in and out of pans), then cap the speed both ways.
    x = gaussian(&x, t, smooth * 0.3);
    let vmax = max_speed * half * 2.0;
    for i in 1..n {
        let lim = vmax * (t[i] - t[i - 1]).max(0.0);
        x[i] = x[i].clamp(x[i - 1] - lim, x[i - 1] + lim);
    }
    for i in (0..n.saturating_sub(1)).rev() {
        let lim = vmax * (t[i + 1] - t[i]).max(0.0);
        x[i] = x[i].clamp(x[i + 1] - lim, x[i + 1] + lim);
    }
    x.iter().map(|v| v.clamp(lo_b, hi_b)).collect()
}

/// Fill frames without a target: held for `HOLD` s, then eased to the centre over `EASE` s
/// (and back when the subject returns). A shot with no target at all is centred.
fn fill(raw: &[Option<[f64; 2]>], t: &[f64]) -> Vec<[f64; 2]> {
    const HOLD: f64 = 1.0;
    const EASE: f64 = 1.0;
    let n = raw.len();
    if raw.iter().all(Option::is_none) {
        return vec![[0.5, 0.5]; n];
    }
    let mut out = vec![[0.5, 0.5]; n];
    // The nearest known targets before and after each frame.
    let mut prevs: Vec<Option<(usize, [f64; 2])>> = vec![None; n];
    let mut nexts: Vec<Option<(usize, [f64; 2])>> = vec![None; n];
    let mut last = None;
    for i in 0..n {
        prevs[i] = last;
        if let Some(v) = raw[i] {
            last = Some((i, v));
        }
    }
    last = None;
    for i in (0..n).rev() {
        nexts[i] = last;
        if let Some(v) = raw[i] {
            last = Some((i, v));
        }
    }
    for i in 0..n {
        if let Some(v) = raw[i] {
            out[i] = v;
            continue;
        }
        let (prev, next) = (prevs[i], nexts[i]);
        // Distance in time to the nearest known target, and that target.
        let (d, v) = match (prev, next) {
            (Some((k, a)), Some((m, b))) => {
                let (da, db) = (t[i] - t[k], t[m] - t[i]);
                if da + db <= 2.0 * HOLD {
                    // A short gap: bridge it.
                    let f = da / (da + db).max(1e-9);
                    out[i] = [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f];
                    continue;
                }
                if da <= db { (da, a) } else { (db, b) }
            }
            (Some((k, a)), None) => (t[i] - t[k], a),
            (None, Some((m, b))) => (t[m] - t[i], b),
            (None, None) => (f64::INFINITY, [0.5, 0.5]),
        };
        let f = ((d - HOLD) / EASE).clamp(0.0, 1.0);
        let f = f * f * (3.0 - 2.0 * f);
        out[i] = [v[0] + (0.5 - v[0]) * f, v[1] + (0.5 - v[1]) * f];
    }
    out
}

/// Where things move between two luma thumbnails (`w×h`, same size): the centroid of the
/// pixels that changed clearly (normalised), `None` when hardly anything did.
pub fn motion_centroid(a: &[f32], b: &[f32], w: usize, h: usize) -> Option<[f32; 2]> {
    if a.len() != w * h || b.len() != w * h || w == 0 || h == 0 {
        return None;
    }
    let d: Vec<f32> = a.iter().zip(b).map(|(x, y)| (x - y).abs()).collect();
    let n = d.len() as f32;
    let mean = d.iter().sum::<f32>() / n;
    let sd = (d.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n).sqrt();
    let thr = (mean + 2.0 * sd).max(0.04);
    let (mut sx, mut sy, mut sw, mut count) = (0.0f64, 0.0f64, 0.0f64, 0usize);
    for (i, v) in d.iter().enumerate() {
        if *v > thr {
            let wgt = (*v - thr) as f64;
            sx += (i % w) as f64 * wgt;
            sy += (i / w) as f64 * wgt;
            sw += wgt;
            count += 1;
        }
    }
    // Less than 0.3 % of the frame changed, or nearly all of it (a cut, a flash, a whip pan).
    if sw <= 0.0 || count * 333 < d.len() || count * 2 > d.len() {
        return None;
    }
    Some([((sx / sw + 0.5) / w as f64) as f32, ((sy / sw + 0.5) / h as f64) as f32])
}

/// The centre of the largest object of class `c` in a frame.
fn object_target(f: &Obs, c: u16) -> Option<[f64; 2]> {
    let area = |o: &ObjDet| ((o.b[2] - o.b[0]).max(0.0) * (o.b[3] - o.b[1]).max(0.0)) as f64;
    let o = f.objects.iter().filter(|o| o.c == c && o.b.iter().all(|v| v.is_finite())).max_by(|a, b| area(a).total_cmp(&area(b)))?;
    Some([((o.b[0] + o.b[2]) * 0.5) as f64, ((o.b[1] + o.b[3]) * 0.5) as f64])
}

/// The raw target of each frame of one shot (`None`: nothing to follow there), and whether it
/// comes from boxes (faces or detected objects: what [`hidden_cuts`] can read).
fn targets(frames: &[Obs], s: &Settings) -> (Vec<Option<[f64; 2]>>, bool) {
    match s.subject {
        Subject::Centre => (vec![None; frames.len()], false),
        Subject::Motion => (frames.iter().map(|f| f.motion.map(|m| [m[0] as f64, m[1] as f64])).collect(), false),
        Subject::Object(c) => (frames.iter().map(|f| object_target(f, c)).collect(), true),
        Subject::Faces | Subject::Auto => {
            let boxes = subject_boxes(frames, s);
            let any = boxes.iter().any(Option::is_some);
            let raw = frames
                .iter()
                .zip(&boxes)
                .map(|(f, b)| match b {
                    Some(b) => Some(frame_box(b, s)),
                    // Auto: what moves, in shots without faces.
                    None if s.subject == Subject::Auto && !any => f.motion.map(|m| [m[0] as f64, m[1] as f64]),
                    None => None,
                })
                .collect();
            (raw, any)
        }
    }
}

/// The horizontal centres of what the subject could be in a frame (faces, or objects of the class).
fn candidates(f: &Obs, s: &Settings) -> Vec<f64> {
    match s.subject {
        Subject::Object(c) => f.objects.iter().filter(|o| o.c == c).map(|o| f64::from(o.b[0] + o.b[2]) * 0.5).collect(),
        _ => f.faces.iter().map(|d| f64::from(d.b[0] + d.b[2]) * 0.5).collect(),
    }
}

/// Cuts the analysis missed, read from the subject's track (indices into `frames` where a
/// new shot starts). A cut: the subject is steady at one place, then steady at another far
/// away within a moment, and in the frame where the new place first shows, nothing is left where
/// the old one was (a switch to another person who was there all along is a pan, not a cut).
/// The new shot starts at that first frame, so its window starts on the new subject instead of
/// panning over from the old one.
fn hidden_cuts(frames: &[Obs], raw: &[Option<[f64; 2]>], t: &[f64], s: &Settings) -> Vec<usize> {
    /// How far apart (normalised) the two places are.
    const JUMP: f64 = 0.25;
    /// The longest gap between them (seconds).
    const GAP: f64 = 0.6;
    /// How still each side stays (normalised), over up to `SIDE` samples.
    const STILL: f64 = 0.08;
    const SIDE: usize = 2;
    /// Something this close to the old place (normalised, across) means it is still there.
    const NEAR: f64 = 0.1;
    /// The old place showing again within this long (seconds) means the subject was only lost.
    const RETURN: f64 = 1.0;
    let present: Vec<(usize, [f64; 2])> = raw.iter().enumerate().filter_map(|(i, v)| v.map(|v| (i, v))).collect();
    let dist = |a: [f64; 2], b: [f64; 2]| ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt();
    let mut out = vec![];
    for w in 0..present.len().saturating_sub(1) {
        let ((p, a), (q, b)) = (present[w], present[w + 1]);
        let (Some(tp), Some(tq)) = (t.get(p), t.get(q)) else { continue };
        if dist(a, b) <= JUMP || tq - tp > GAP {
            continue;
        }
        let before = present[w.saturating_sub(SIDE)..w].iter().all(|(_, v)| dist(*v, a) <= STILL);
        let after = present.get(w + 2..(w + 2 + SIDE).min(present.len())).unwrap_or(&[]).iter().all(|(_, v)| dist(*v, b) <= STILL);
        // A detector that loses the subject for a moment (the largest box switching to another
        // person and back): the old place comes back soon after. Not a cut.
        let back = present
            .get(w + 2..)
            .unwrap_or(&[])
            .iter()
            .take_while(|(i, _)| t.get(*i).is_some_and(|ti| ti - tq <= RETURN))
            .any(|(_, v)| dist(*v, a) <= JUMP / 2.0);
        // …and the jump back to where it was a moment ago is not one either.
        let again = present
            .get(..w)
            .unwrap_or(&[])
            .iter()
            .rev()
            .take_while(|(i, _)| t.get(*i).is_some_and(|ti| tp - ti <= RETURN))
            .any(|(_, v)| dist(*v, b) <= JUMP / 2.0);
        if !(before && after) || back || again {
            continue;
        }
        let start = (p + 1..=q).find(|&k| {
            frames.get(k).is_some_and(|f| {
                let c = candidates(f, s);
                !c.is_empty() && c.iter().all(|x| (x - a[0]).abs() > NEAR)
            })
        });
        if let Some(k) = start {
            out.push(k);
        }
    }
    out
}

/// Solve the path for every analysed frame.
pub fn solve(a: &Analysis, s: &Settings) -> Path {
    let n = a.frames.len();
    let t: Vec<f64> = a.frames.iter().map(|f| f.t).collect();
    let mut by_cuts = vec![0usize; n];
    let mut k = 0;
    for i in 0..n {
        if i > 0 && a.cuts.iter().any(|c| *c > t[i - 1] + 1e-9 && *c <= t[i] + 1e-9) {
            k += 1;
        }
        by_cuts[i] = k;
    }
    // Each shot of the analysis, split again where the subject's track shows a cut the
    // analysis missed; every piece is solved on its own (its window starts on its subject).
    let mut pieces: Vec<(usize, usize, Vec<Option<[f64; 2]>>)> = vec![];
    let mut i0 = 0;
    while i0 < n {
        let mut i1 = i0;
        while i1 < n && by_cuts[i1] == by_cuts[i0] {
            i1 += 1;
        }
        let (raw, boxed) = targets(&a.frames[i0..i1], s);
        let splits = if boxed { hidden_cuts(&a.frames[i0..i1], &raw, &t[i0..i1], s) } else { vec![] };
        if splits.is_empty() {
            pieces.push((i0, i1, raw));
        } else {
            let mut from = i0;
            for at in splits.into_iter().map(|k| i0 + k).chain(std::iter::once(i1)) {
                if at > from {
                    pieces.push((from, at, targets(&a.frames[from..at], s).0));
                    from = at;
                }
            }
        }
        i0 = i1;
    }
    let mut shot = vec![0usize; n];
    let mut c = vec![[0.5, 0.5]; n];
    let half = [s.window[0].clamp(0.0, 1.0) / 2.0, s.window[1].clamp(0.0, 1.0) / 2.0];
    for (id, (i0, i1, raw)) in pieces.into_iter().enumerate() {
        for x in shot.get_mut(i0..i1).into_iter().flatten() {
            *x = id;
        }
        let ts = &t[i0..i1];
        let filled = fill(&raw, ts);
        for ax in 0..2 {
            let locked = (ax == 0 && s.axis == Axis::Tilt) || (ax == 1 && s.axis == Axis::Pan);
            let target: Vec<f64> = filled.iter().map(|v| v[ax]).collect();
            let sm = gaussian(&target, ts, JITTER);
            let dz = s.dead_zone.clamp(0.0, 0.45) * half[ax] * 2.0;
            let p = if locked { vec![0.5f64.clamp(half[ax], 1.0 - half[ax]); sm.len()] } else { axis_path(&sm, ts, half[ax], dz, s.max_speed, s.smooth) };
            for (j, v) in p.into_iter().enumerate() {
                if let Some(slot) = c.get_mut(i0 + j) {
                    slot[ax] = v;
                }
            }
        }
    }
    Path { t, c, shot }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FPS: f64 = 30.0;

    fn face(cx: f32, cy: f32, size: f32) -> Det {
        Det { b: [cx - size / 2.0, cy - size / 2.0, cx + size / 2.0, cy + size / 2.0], s: 0.9 }
    }

    fn clip(secs: f64, f: impl Fn(f64) -> Vec<Det>) -> Analysis {
        let frames = (0..(secs * FPS) as usize)
            .map(|i| {
                let t = i as f64 / FPS;
                Obs { t, faces: f(t), motion: None, ..Obs::default() }
            })
            .collect();
        Analysis { w: 1920, h: 1080, frames, cuts: vec![], faces: true }
    }

    fn xs(p: &Path) -> Vec<f64> {
        p.c.iter().map(|c| c[0]).collect()
    }

    /// The "Detected Object" subject follows the largest box of its class (a small
    /// box of the class and a large box of another class are ignored), smoothed like faces; a
    /// class that never appears gives a centred window.
    #[test]
    fn the_detected_object_subject_follows_the_largest_box_of_its_class() {
        let obj = |cx: f32, size: f32, c: u16| ObjDet { b: [cx - size / 2.0, 0.3, cx + size / 2.0, 0.3 + size], s: 0.8, c };
        // A dog (class 16) walks from 20 % to 80 % across a 16:9 clip in 4 s; a small dog stays
        // at 10 %, a big person stands at 50 %.
        let frames: Vec<Obs> = (0..(4.0 * FPS) as usize)
            .map(|i| {
                let t = i as f64 / FPS;
                let x = 0.2 + 0.6 * (t / 4.0) as f32;
                Obs { t, objects: vec![obj(x, 0.2, 16), obj(0.1, 0.05, 16), obj(0.5, 0.4, 0)], ..Obs::default() }
            })
            .collect();
        let a = Analysis { w: 1920, h: 1080, frames, cuts: vec![], faces: false };
        let s = Settings { subject: Subject::Object(16), ..Settings::default() };
        let p = solve(&a, &s);
        let x = xs(&p);
        assert!(x[0] < 0.35, "starts on the dog: {}", x[0]);
        assert!(*x.last().unwrap() > 0.65, "ends on the dog: {}", x.last().unwrap());
        assert!(x.windows(2).all(|w| w[1] >= w[0] - 1e-9), "follows without going back");
        // Nobody of that class: centred.
        let none = solve(&a, &Settings { subject: Subject::Object(2), ..Settings::default() });
        assert!(xs(&none).iter().all(|v| (v - 0.5).abs() < 1e-9));
        // Old analyses without objects still read.
        let old: Analysis = serde_json::from_str(r#"{"w": 10, "h": 10, "frames": [{"t": 0.0}]}"#).unwrap();
        assert!(old.frames[0].objects.is_empty());
    }

    #[test]
    fn a_still_subject_gets_one_still_window() {
        // A face that jitters a little off centre.
        let a = clip(5.0, |t| vec![face(0.62 + 0.01 * (t * 7.0).sin() as f32, 0.4, 0.15)]);
        let p = solve(&a, &Settings::default());
        let x = xs(&p);
        assert!(x.iter().all(|v| (v - x[0]).abs() < 1e-9), "no motion at all");
        assert!((x[0] - 0.62).abs() < 0.02, "{}", x[0]);
        // Close to the centre: centred.
        let a = clip(3.0, |_| vec![face(0.53, 0.4, 0.15)]);
        assert!(xs(&solve(&a, &Settings::default())).iter().all(|v| (v - 0.5).abs() < 1e-9));
    }

    #[test]
    fn a_walk_is_a_steady_pan_that_holds_at_both_ends() {
        // Still at 0.25 for 2 s, walks to 0.75 over 3 s, still for 2 s.
        let pos = |t: f64| {
            if t < 2.0 {
                0.25
            } else if t < 5.0 {
                0.25 + (t - 2.0) / 3.0 * 0.5
            } else {
                0.75
            }
        };
        let a = clip(7.0, |t| vec![face(pos(t) as f32, 0.4, 0.12)]);
        let s = Settings::default();
        let p = solve(&a, &s);
        let x = xs(&p);
        // Holds at the ends (within the dead zone of the subject).
        let dz = s.dead_zone * s.window[0];
        assert!((x[5] - x[20]).abs() < 1e-4, "{} {}", x[5], x[20]);
        assert!((x[200] - x[205]).abs() < 1e-4);
        assert!((x[5] - 0.25).abs() <= dz + 0.01 && (x[205] - 0.75).abs() <= dz + 0.01, "{} {}", x[5], x[205]);
        // A constant-speed middle.
        let v: Vec<f64> = (100..120).map(|i| x[i + 1] - x[i]).collect();
        let mean = v.iter().sum::<f64>() / v.len() as f64;
        assert!(mean > 0.0 && v.iter().all(|d| (d - mean).abs() < mean * 0.05), "{v:?}");
        // The subject is always inside the window.
        for (i, c) in p.c.iter().enumerate() {
            let f = pos(i as f64 / FPS);
            assert!((f - c[0]).abs() < s.window[0] / 2.0, "frame {i}: subject {f} window {c:?}");
        }
    }

    #[test]
    fn cuts_jump_and_the_window_stays_inside_the_frame() {
        let mut a = clip(4.0, |t| vec![face(if t < 2.0 { 0.05 } else { 0.9 }, 0.4, 0.1)]);
        a.cuts = vec![2.0];
        let s = Settings::default();
        let p = solve(&a, &s);
        let x = xs(&p);
        let half = s.window[0] / 2.0;
        assert!((x[30] - half).abs() < 1e-9, "clamped to the left edge: {}", x[30]);
        assert!((x[90] - 0.75f64.max(0.9).min(1.0 - half)).abs() < 0.02, "{}", x[90]);
        // No blend across the cut.
        assert_eq!(p.at(1.999), Some(p.c[59]));
        assert!((p.c[60][0] - p.c[59][0]).abs() > 0.3);
    }

    /// A cut the analysis missed (no `cuts`) still starts the new shot's window on its
    /// subject at its first frame, for faces and for detected objects, instead of panning over.
    #[test]
    fn a_missed_cut_starts_the_next_shot_on_its_subject() {
        let a = clip(4.0, |t| vec![face(if t < 2.0 { 0.2 } else { 0.8 }, 0.4, 0.1)]);
        assert!(a.cuts.is_empty());
        let p = solve(&a, &Settings::default());
        let x = xs(&p);
        assert!((x[30] - 0.2).abs() < 0.03, "{}", x[30]);
        assert!((x[60] - 0.8).abs() < 0.03, "the first frame after the cut: {}", x[60]);
        assert!((x[59] - 0.2).abs() < 0.03, "the last frame before it: {}", x[59]);
        assert_ne!(p.shot[59], p.shot[60]);
        // Detected objects, seen in every third frame only.
        let obj = |cx: f32| ObjDet { b: [cx - 0.05, 0.3, cx + 0.05, 0.5], s: 0.8, c: 0 };
        let frames: Vec<Obs> = (0..(4.0 * FPS) as usize)
            .map(|i| {
                let t = i as f64 / FPS;
                let objects = if i % 3 == 0 { vec![obj(if t < 2.0 { 0.25 } else { 0.75 })] } else { vec![] };
                Obs { t, objects, ..Obs::default() }
            })
            .collect();
        let a = Analysis { w: 1920, h: 1080, frames, cuts: vec![], faces: false };
        let x = xs(&solve(&a, &Settings { subject: Subject::Object(0), ..Settings::default() }));
        assert!((x[60] - 0.75).abs() < 0.03 && (x[57] - 0.25).abs() < 0.03, "{} {}", x[57], x[60]);
        // The detector loses the subject for 0.3 s while someone else is the largest box, then
        // finds it again: no cut, the window doesn't jump over and back.
        let frames: Vec<Obs> = (0..(4.0 * FPS) as usize)
            .map(|i| {
                let t = i as f64 / FPS;
                let objects = if (2.0..2.3).contains(&t) { vec![obj(0.75)] } else { vec![obj(0.25)] };
                Obs { t, objects, ..Obs::default() }
            })
            .collect();
        let a = Analysis { w: 1920, h: 1080, frames, cuts: vec![], faces: false };
        let p = solve(&a, &Settings { subject: Subject::Object(0), ..Settings::default() });
        assert!(p.shot.iter().all(|s| *s == 0), "one shot");
        assert!(xs(&p).iter().all(|v| *v < 0.5), "{:?}", xs(&p));
    }

    #[test]
    fn the_subject_switches_only_when_a_rival_leads_for_a_while() {
        // A big face left, a small one right; the right one grows bigger from 2 s.
        let a = clip(6.0, |t| {
            let right = if t < 2.0 { 0.08 } else { 0.25 };
            vec![face(0.2, 0.4, 0.15), face(0.85, 0.4, right)]
        });
        let s = Settings { group: false, ..Settings::default() };
        let x = xs(&solve(&a, &s));
        assert!(x[30] < 0.35, "starts on the big face: {}", x[30]);
        assert!(x[175] > 0.65, "ends on the one that became bigger: {}", x[175]);
        // A one-frame flicker doesn't switch.
        let a = clip(4.0, |t| {
            let right = if (2.0..2.05).contains(&t) { 0.3 } else { 0.08 };
            vec![face(0.2, 0.4, 0.15), face(0.85, 0.4, right)]
        });
        assert!(xs(&solve(&a, &s)).iter().all(|v| *v < 0.4));
    }

    #[test]
    fn a_missed_frame_does_not_switch_the_subject() {
        // Two similar faces far apart; the left one (the subject) is missed every 10th frame.
        let a = clip(4.0, |t| {
            let i = (t * FPS).round() as usize;
            let mut v = vec![face(0.85, 0.4, 0.14)];
            if i % 10 != 5 {
                v.push(face(0.15, 0.4, 0.15));
            }
            v
        });
        let s = Settings { group: false, ..Settings::default() };
        assert!(xs(&solve(&a, &s)).iter().all(|v| *v < 0.4), "stays on the left face");
    }

    #[test]
    fn a_lost_subject_is_held_then_eased_to_the_centre() {
        let a = clip(6.0, |t| if t < 1.0 { vec![face(0.15, 0.4, 0.12)] } else { vec![] });
        let x = xs(&solve(&a, &Settings::default()));
        assert!((x[45] - x[15]).abs() < 0.02, "held: {} {}", x[45], x[15]);
        assert!((x[170] - 0.5).abs() < 0.02, "centred: {}", x[170]);
        // Nothing at all: centred.
        let a = clip(2.0, |_| vec![]);
        assert!(xs(&solve(&a, &Settings::default())).iter().all(|v| (v - 0.5).abs() < 1e-9));
    }

    #[test]
    fn two_people_who_fit_are_framed_together() {
        let a = clip(3.0, |_| vec![face(0.55, 0.4, 0.06), face(0.7, 0.4, 0.06)]);
        let x = xs(&solve(&a, &Settings::default()));
        assert!((x[45] - 0.625).abs() < 0.04, "{}", x[45]);
    }

    #[test]
    fn solving_a_long_clip_is_fast() {
        let a = clip(120.0, |t| vec![face((0.5 + 0.3 * (t / 9.0).sin()) as f32, 0.4, 0.12)]);
        let t0 = std::time::Instant::now();
        let p = solve(&a, &Settings::default());
        assert_eq!(p.c.len(), 3600);
        assert!(t0.elapsed().as_millis() < 1500, "{:?}", t0.elapsed());
    }

    #[test]
    fn motion_is_found_where_pixels_change() {
        let (w, h) = (40, 20);
        let a = vec![0.2f32; w * h];
        let mut b = a.clone();
        for y in 5..10 {
            for x in 30..36 {
                b[y * w + x] = 0.9;
            }
        }
        let c = motion_centroid(&a, &b, w, h).unwrap_or([0.0; 2]);
        assert!((c[0] - 33.5 / 40.0).abs() < 0.03 && (c[1] - 7.5 / 20.0).abs() < 0.05, "{c:?}");
        assert_eq!(motion_centroid(&a, &a, w, h), None);
        // Everything changed: a cut, not a subject.
        assert_eq!(motion_centroid(&a, &vec![0.9; w * h], w, h), None);
    }

    #[test]
    fn json_round_trip() {
        let a = clip(0.2, |_| vec![face(0.5, 0.5, 0.1)]);
        assert_eq!(Analysis::from_json(&a.to_json()), Some(a));
    }
}
