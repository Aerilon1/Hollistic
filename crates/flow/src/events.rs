//! Shot events: what Flow Retime must not morph,
//! found on the drawings analysis' 8-bit luma thumbs (`render::flow_drawings`, `side`² values
//! each, the whole frame stretched to a square) and the camera motion between them
//! ([`crate::global_motion`]). Pure, deterministic functions of the thumbs: the analysis caches
//! what they find next to the kept drawings, so events are derived data like the drawings.
//!
//! - **Cut** ([`cut_frames`]): `raster::cuts` on the thumbs (the thumbs being grey: a 64-bin luma
//!   histogram replaces its colour one, its motion term is taken on the thumbs less their means,
//!   and the threshold is [`CUT_THRESHOLD`]). The event is the first frame of the new shot.
//! - **Flash** ([`flash_ranges`]): the mean luma jumps by more than 0.25 for 1-3 frames and comes
//!   back (impact frames, white / black flashes).
//! - **Dissolve** ([`dissolve_ranges`]): over at least 4 frames each frame is `α·F_start + (1 −
//!   α)·F_end` (least squares on an 8× reduced thumb) with a small residual and α falling; the
//!   range includes both pure ends (a fade to black ends on the black frame), and the camera's
//!   motion doesn't explain the change (a smooth picture panned a little is nearly such a mix).
//! - **Overlay** ([`overlay_masks`]): thumb pixels that stay within ±2 / 255 over at least 8
//!   drawings while the camera moves at least 4 thumb pixels, and that the camera's motion doesn't
//!   explain (a flat sky stays the same under a pan too; a hard subtitle doesn't move with it). The
//!   mask grows over the pixels static with them and connected to them, and is dilated by 1;
//!   groups that overlap in time and touch are one overlay.
//! - **Smear** ([`smear_score`], per drawing pair): mean |v| of the fastest 5 % of the Draft flow
//!   between the two thumbs × (1 − their mean confidence) × how much more drawing B is blurred
//!   along the motion than A is (the anisotropy of the frames' gradient structure tensors, and the
//!   gradient energy along the motion B lost); those vectors must agree in direction (a boiling
//!   texture's don't). Above [`EventOpts::smear_gate`] the pair is a smear.
//!
//! [`EVENTS_VERSION`] is part of the analysis key: bump it when detection changes what it finds.

use effectcraft_raster::Image;
use effectcraft_raster::cuts::{self, CutOpts};
use effectcraft_track::Plane;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

/// Part of the drawings analysis key.
/// 3: the camera search (`global_motion`, the smear / dissolve tests' camera)
/// accepts a fit the half-size copy rejected (the `FLOW_VERSION` 2), so cached analyses move.
pub const EVENTS_VERSION: u32 = 3; // 2: a smooth slow pan is no dissolve

/// A thumb-sized bit mask (`side`² bits, row by row).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct OverlayMask {
    pub side: u32,
    pub bits: Vec<u64>,
}

impl OverlayMask {
    pub fn new(side: usize) -> OverlayMask {
        OverlayMask { side: u32::try_from(side).unwrap_or(0), bits: vec![0; (side * side).div_ceil(64)] }
    }
    fn n(&self) -> usize {
        self.side as usize * self.side as usize
    }
    pub fn set(&mut self, i: usize) {
        if i < self.n()
            && let Some(w) = self.bits.get_mut(i / 64)
        {
            *w |= 1 << (i % 64);
        }
    }
    pub fn get(&self, i: usize) -> bool {
        i < self.n() && self.bits.get(i / 64).is_some_and(|w| w >> (i % 64) & 1 == 1)
    }
    /// Pixels set.
    pub fn count(&self) -> usize {
        self.bits.iter().map(|w| w.count_ones() as usize).sum()
    }
    /// The bit at the normalised frame position (`u`, `v` in 0..1; outside: false).
    pub fn at(&self, u: f64, v: f64) -> bool {
        let s = f64::from(self.side);
        if !(u >= 0.0 && v >= 0.0 && u < 1.0 && v < 1.0) || self.side == 0 {
            return false;
        }
        let (x, y) = ((u * s) as usize, (v * s) as usize);
        self.get(y.min(self.side as usize - 1) * self.side as usize + x.min(self.side as usize - 1))
    }
    /// Well formed: as many words as `side`² bits need.
    pub fn valid(&self) -> bool {
        self.bits.len() == self.n().div_ceil(64)
    }
}

/// What an event is.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum EventKind {
    /// A new shot starts at `from` (`from == to`).
    Cut,
    /// `alpha[k]`: how much of the frame `from` frame `from + k` is (1 at `from`, 0 at `to`).
    Dissolve { alpha: Vec<f32> },
    /// Frames `from..=to` are flash / impact frames.
    Flash,
    /// The drawing pair `from` → `to` is a smear.
    Smear,
    /// A static overlay (`mask`, thumb space) stays put over the drawings `from..=to`.
    Overlay { mask: OverlayMask },
    /// A layer marker `hold`: every in-between over frames `from..=to` shows the
    /// drawing before it (never detected; Flow Retime adds it from the markers).
    Hold,
}

impl EventKind {
    /// The kind's name (`layer.flowRetimeInfo`'s `kind`).
    pub fn name(&self) -> &'static str {
        match self {
            EventKind::Cut => "cut",
            EventKind::Dissolve { .. } => "dissolve",
            EventKind::Flash => "flash",
            EventKind::Smear => "smear",
            EventKind::Overlay { .. } => "overlay",
            EventKind::Hold => "hold",
        }
    }
    fn order(&self) -> u8 {
        match self {
            EventKind::Cut => 0,
            EventKind::Flash => 1,
            EventKind::Dissolve { .. } => 2,
            EventKind::Smear => 3,
            EventKind::Overlay { .. } => 4,
            EventKind::Hold => 5,
        }
    }
}

/// One event over the (virtual) source frames `from..=to`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Event {
    pub kind: EventKind,
    pub from: u32,
    pub to: u32,
}

impl Event {
    /// Well formed (a cache entry read back is checked with it).
    pub fn valid(&self) -> bool {
        self.from <= self.to
            && match &self.kind {
                EventKind::Dissolve { alpha } => alpha.len() == (self.to - self.from) as usize + 1 && alpha.iter().all(|a| a.is_finite()),
                EventKind::Overlay { mask } => mask.valid(),
                _ => true,
            }
    }
}

/// The detectors' settings.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EventOpts {
    pub cut: CutOpts,
    /// A flash: the mean luma (0..1) moves by more than this …
    pub flash_jump: f32,
    /// … for at most this many frames …
    pub flash_max: usize,
    /// … and comes back within this of where it was.
    pub flash_return: f32,
    /// A dissolve spans at least this many frames (its two pure ends included).
    pub dissolve_min: usize,
    /// Consecutive frame differences of a dissolve point the same way (cosine above this).
    pub dissolve_cos: f32,
    /// The fit's residual, relative to the two ends' difference, stays below this.
    pub dissolve_resid: f32,
    /// The two ends differ by at least this (RMS of their difference less its mean, 0..1).
    pub dissolve_contrast: f32,
    /// An overlay pixel stays within this (0..255) …
    pub overlay_tol: u8,
    /// … over at least this many drawings …
    pub overlay_min: usize,
    /// … while the camera moves at least this far (thumb pixels) …
    pub overlay_motion: f64,
    /// … with at least this many such pixels (each with 3 such neighbours).
    pub overlay_seeds: usize,
    /// A pair whose [`smear_score`] is above this is a smear.
    pub smear_gate: f32,
}

impl Default for EventOpts {
    fn default() -> Self {
        EventOpts {
            cut: CutOpts { threshold: CUT_THRESHOLD, ..CutOpts::default() },
            flash_jump: 0.25,
            flash_max: 3,
            flash_return: 0.1,
            dissolve_min: 4,
            dissolve_cos: 0.8,
            dissolve_resid: 0.15,
            dissolve_contrast: 0.05,
            overlay_tol: 2,
            overlay_min: 8,
            overlay_motion: 4.0,
            overlay_seeds: 12,
            smear_gate: SMEAR_GATE,
        }
    }
}

/// The cut test's threshold on the grey thumbs: a luma histogram shares more between two shots
/// than a colour one, so the colour frames' 0.25 reads lower here (a cut between two cel shots of
/// the bench: 0.24); the local-peak test (3 × the neighbours' median) still has to pass.
pub const CUT_THRESHOLD: f32 = 0.15;

/// [`EventOpts::smear_gate`]'s default.
pub const SMEAR_GATE: f32 = 0.12;
/// [`smear_score`]'s speed term reaches 1 at this many thumb pixels.
const SMEAR_SPEED: f32 = 8.0;
/// Below this an overlay pixel's colour and the moved background's count as the same (0..255).
const UNEXPLAINED: f32 = 16.0;

/// A thumb as an opaque grey image.
fn image(t: &[u8], side: usize) -> Image {
    let s = u32::try_from(side).unwrap_or(0);
    let mut img = Image::new(s, s);
    for (p, v) in img.data.iter_mut().zip(t) {
        let v = f32::from(*v) / 255.0;
        *p = [v, v, v, 1.0];
    }
    img
}

fn plane(t: &[u8], side: usize) -> Plane {
    Plane { w: side, h: side, ch: 1, data: t.iter().map(|v| f32::from(*v) / 255.0).collect() }
}

/// Luma histogram bins of [`signature`] (as many as `raster::cuts`' 4³ colour bins).
const LUMA_BINS: usize = 64;

/// `raster::cuts`' signature of a thumb: its colour histogram replaced by a luma histogram of as
/// many bins (a thumb is grey, and grey fills only 4 of the colour bins: two shots of similar
/// brightness looked alike), and its motion-compensated difference taken on the thumb less its
/// mean (a brightness change of a few levels moves every fine bin; it isn't a cut).
fn signature(t: &[u8], side: usize) -> cuts::Signature {
    let m = (mean(t) * 255.0).round() as i32;
    let centred: Vec<u8> = t.iter().map(|v| (i32::from(*v) - m + 128).clamp(0, 255) as u8).collect();
    let mut sig = cuts::signature(&image(&centred, side));
    let mut hist = vec![0.0f32; LUMA_BINS];
    for v in t {
        if let Some(h) = hist.get_mut(usize::from(*v) * LUMA_BINS / 256) {
            *h += 1.0;
        }
    }
    let n = t.len().max(1) as f32;
    sig.hist = hist.into_iter().map(|h| h / n).collect();
    sig
}

/// Frames (indices into `frames`) that start a new shot.
pub fn cut_frames(frames: &[&[u8]], side: usize, opts: &CutOpts) -> Vec<usize> {
    if frames.len() < 2 {
        return vec![];
    }
    let sigs: Vec<cuts::Signature> = frames.par_iter().map(|t| signature(t, side)).collect();
    let mut scores = vec![0.0f32];
    scores.extend(
        (1..frames.len())
            .into_par_iter()
            .map(|i| if frames[i] == frames[i - 1] { 0.0 } else { cuts::dissimilarity(&sigs[i - 1], &sigs[i]) })
            .collect::<Vec<_>>(),
    );
    cuts::detect(&scores, opts)
}

/// The mean luma (0..1) of a thumb.
fn mean(t: &[u8]) -> f32 {
    if t.is_empty() {
        return 0.0;
    }
    t.iter().map(|v| u64::from(*v)).sum::<u64>() as f32 / t.len() as f32 / 255.0
}

/// Flash frames (first, last; indices) from the frames' mean lumas.
pub fn flash_ranges(means: &[f32], opts: &EventOpts) -> Vec<(usize, usize)> {
    let n = means.len();
    let mut out = vec![];
    let mut i = 1;
    while i < n {
        let base = means[i - 1];
        let sign = (means[i] - base).signum();
        let mut found = None;
        for len in 1..=opts.flash_max.max(1) {
            let end = i + len;
            if end >= n || !means[i..end].iter().all(|v| (v - base) * sign > opts.flash_jump) {
                break;
            }
            if (means[end] - base).abs() <= opts.flash_return {
                found = Some(end - 1);
                break;
            }
        }
        match found {
            Some(e) => {
                out.push((i, e));
                i = e + 2;
            }
            None => i += 1,
        }
    }
    out
}

/// A thumb box-reduced by `k` (0..1 values).
fn reduce(t: &[u8], side: usize, k: usize) -> Vec<f32> {
    let r = side / k.max(1);
    let mut out = vec![0.0f32; r * r];
    for (j, o) in out.iter_mut().enumerate() {
        let (rx, ry) = (j % r, j / r);
        let mut s = 0u32;
        for y in ry * k..ry * k + k {
            for x in rx * k..rx * k + k {
                s += u32::from(t.get(y * side + x).copied().unwrap_or(0));
            }
        }
        *o = s as f32 / (k * k) as f32 / 255.0;
    }
    out
}

fn dot(a: &[f32], b: &[f32]) -> f64 {
    a.iter().zip(b).map(|(x, y)| f64::from(*x) * f64::from(*y)).sum()
}

fn rms(v: &[f32]) -> f64 {
    if v.is_empty() { 0.0 } else { (dot(v, v) / v.len() as f64).sqrt() }
}

/// Dissolves (first, last frame: the two pure ends; α per frame of the range).
pub fn dissolve_ranges(frames: &[&[u8]], side: usize, opts: &EventOpts) -> Vec<(usize, usize, Vec<f32>)> {
    let n = frames.len();
    if n < opts.dissolve_min.max(3) {
        return vec![];
    }
    let r: Vec<Vec<f32>> = frames.par_iter().map(|t| reduce(t, side, 8)).collect();
    let d: Vec<Vec<f32>> = (0..n - 1).map(|i| r[i + 1].iter().zip(&r[i]).map(|(b, a)| b - a).collect()).collect();
    let active: Vec<bool> = d.iter().map(|v| rms(v) > 0.002).collect();
    let parallel = |i: usize| {
        let (a, b) = (&d[i], &d[i + 1]);
        let (na, nb) = (dot(a, a).sqrt(), dot(b, b).sqrt());
        na > 0.0 && nb > 0.0 && dot(a, b) / (na * nb) > f64::from(opts.dissolve_cos)
    };
    let mut out = vec![];
    let mut i = 0;
    while i < n - 1 {
        if !active[i] {
            i += 1;
            continue;
        }
        let mut j = i;
        while j + 1 < n - 1 && active[j + 1] && parallel(j) {
            j += 1;
        }
        let (s, e) = (i, j + 1);
        if e - s + 1 >= opts.dissolve_min
            && let Some(alpha) = fit_dissolve(&r[s..=e], opts)
            && !camera_explains(frames[s], frames[e], side)
        {
            out.push((s, e, alpha));
        }
        i = j + 1;
    }
    out
}

/// α of each frame of `r` as a mix of its first and last (`None`: not a dissolve).
fn fit_dissolve(r: &[Vec<f32>], opts: &EventOpts) -> Option<Vec<f32>> {
    let (first, last) = (r.first()?, r.last()?);
    let dd: Vec<f32> = first.iter().zip(last).map(|(a, b)| a - b).collect();
    let dn = dot(&dd, &dd);
    // The two ends differ as pictures, not only in brightness (flat frames that brighten, a
    // picture whose exposure moves: no dissolve to make).
    let m = dd.iter().map(|v| f64::from(*v)).sum::<f64>() / dd.len().max(1) as f64;
    let shape: Vec<f32> = dd.iter().map(|v| (f64::from(*v) - m) as f32).collect();
    if rms(&shape) < f64::from(opts.dissolve_contrast) || dn <= 0.0 {
        return None;
    }
    let mut alpha = Vec::with_capacity(r.len());
    let mut prev = f64::INFINITY;
    for (k, f) in r.iter().enumerate() {
        let rel: Vec<f32> = f.iter().zip(last).map(|(x, b)| x - b).collect();
        let a = if k == 0 {
            1.0
        } else if k + 1 == r.len() {
            0.0
        } else {
            dot(&rel, &dd) / dn
        };
        let resid: Vec<f32> = rel.iter().zip(&dd).map(|(x, y)| x - (a as f32) * y).collect();
        if rms(&resid) > f64::from(opts.dissolve_resid) * rms(&dd) || !(-0.05..=1.05).contains(&a) || a > prev + 0.02 {
            return None;
        }
        prev = a;
        alpha.push(a.clamp(0.0, 1.0) as f32);
    }
    Some(alpha)
}

/// The camera's translation (thumb pixels) from thumb `a` to `b`: where the frame's centre goes;
/// none found: none.
fn camera_shift(a: &[u8], b: &[u8], side: usize) -> [f64; 2] {
    if a == b {
        return [0.0; 2];
    }
    let c = side as f64 / 2.0;
    match crate::global_motion(&plane(a, side), &plane(b, side)) {
        Some(h) => {
            let p = h.apply([c, c]);
            [p[0] - c, p[1] - c]
        }
        None => [0.0; 2],
    }
}

/// The camera's motion explains the change from thumb `a` to `b`: a global
/// motion warping `a` onto `b` clearly better than none ([`crate::global_motion`]'s test) that
/// moves the frame's centre or a corner by half a thumb pixel or more. Two shots a dissolve mixes
/// have none.
fn camera_explains(a: &[u8], b: &[u8], side: usize) -> bool {
    if a == b {
        return false;
    }
    let Some(h) = crate::global_motion(&plane(a, side), &plane(b, side)) else { return false };
    let s = side as f64;
    [[0.0, 0.0], [s, 0.0], [0.0, s], [s, s], [s / 2.0, s / 2.0]].into_iter().any(|p| {
        let q = h.apply(p);
        (q[0] - p[0]).hypot(q[1] - p[1]) >= 0.5
    })
}

/// Bilinear sample of a thumb at continuous coordinates (pixel centres at +0.5); `None` outside.
fn sample(t: &[u8], side: usize, x: f64, y: f64) -> Option<f32> {
    let (fx, fy) = (x - 0.5, y - 0.5);
    let m = (side as f64) - 1.0;
    if !(fx >= 0.0 && fy >= 0.0 && fx <= m && fy <= m) {
        return None;
    }
    let (x0, y0) = (fx.floor() as usize, fy.floor() as usize);
    let (x1, y1) = ((x0 + 1).min(side - 1), (y0 + 1).min(side - 1));
    let (tx, ty) = ((fx - x0 as f64) as f32, (fy - y0 as f64) as f32);
    let g = |x: usize, y: usize| f32::from(t.get(y * side + x).copied().unwrap_or(0));
    let top = g(x0, y0) + (g(x1, y0) - g(x0, y0)) * tx;
    let bot = g(x0, y1) + (g(x1, y1) - g(x0, y1)) * tx;
    Some(top + (bot - top) * ty)
}

/// Static overlays over the drawings `drawings` (thumbs in order): (first drawing, last drawing,
/// the mask), indices into `drawings`.
pub fn overlay_masks(drawings: &[&[u8]], side: usize, opts: &EventOpts) -> Vec<(usize, usize, OverlayMask)> {
    let nk = drawings.len();
    let npx = side * side;
    if nk < opts.overlay_min.max(2) || side == 0 {
        return vec![];
    }
    // The camera's position at each drawing (the shifts between consecutive drawings summed).
    let shifts: Vec<[f64; 2]> = (0..nk - 1).into_par_iter().map(|k| camera_shift(drawings[k], drawings[k + 1], side)).collect();
    let mut at = vec![[0.0f64; 2]; nk];
    for k in 1..nk {
        at[k] = [at[k - 1][0] + shifts[k - 1][0], at[k - 1][1] + shifts[k - 1][1]];
    }
    let tol = opts.overlay_tol;
    // A pixel static over drawings s..=e that the camera's motion doesn't explain.
    let unexplained = |x: usize, s: usize, e: usize| -> bool {
        let m = [at[e][0] - at[s][0], at[e][1] - at[s][1]];
        if m[0].hypot(m[1]) < opts.overlay_motion {
            return false;
        }
        let (px, py) = ((x % side) as f64 + 0.5 + m[0], (x / side) as f64 + 0.5 + m[1]);
        sample(drawings[e], side, px, py).is_some_and(|v| (f32::from(drawings[s][x]) - v).abs() > UNEXPLAINED)
    };
    // Each pixel's runs of drawings within `tol` of the run's first value.
    let runs: Vec<Vec<(usize, usize)>> = (0..npx)
        .into_par_iter()
        .map(|x| {
            let mut out = vec![];
            let (mut s, mut v) = (0, drawings[0][x]);
            for k in 1..=nk {
                if k == nk || drawings[k][x].abs_diff(v) > tol {
                    if k - s >= opts.overlay_min && unexplained(x, s, k - 1) {
                        out.push((s, k - 1));
                    }
                    if k < nk {
                        (s, v) = (k, drawings[k][x]);
                    }
                }
            }
            out
        })
        .collect();
    let mut groups: std::collections::BTreeMap<(usize, usize), Vec<usize>> = std::collections::BTreeMap::new();
    for (x, rs) in runs.iter().enumerate() {
        for r in rs {
            groups.entry(*r).or_default().push(x);
        }
    }
    let mut out = vec![];
    for ((s, e), all) in groups {
        // Seeds come in clusters (a glyph, a logo): a pixel of texture that happened to stay the
        // same on its own isn't one.
        let mut is = vec![false; npx];
        for &x in &all {
            is[x] = true;
        }
        let seeds: Vec<usize> = all.iter().copied().filter(|x| neighbours(*x, side).filter(|y| is[*y]).count() >= 3).collect();
        if seeds.len() < opts.overlay_seeds {
            continue;
        }
        let stat = |y: usize| drawings[s..=e].iter().all(|t| t[y].abs_diff(drawings[s][y]) <= tol);
        // Grow over the pixels static with the seeds and connected to them (inside a glyph wider
        // than the camera's move only its edges are seeds), then dilate by 1.
        let mut grown = vec![false; npx];
        let mut front: Vec<usize> = seeds.clone();
        for &x in &seeds {
            grown[x] = true;
        }
        while let Some(x) = front.pop() {
            for y in neighbours(x, side) {
                if !grown[y] && stat(y) {
                    grown[y] = true;
                    front.push(y);
                }
            }
        }
        let mut mask = OverlayMask::new(side);
        for x in (0..npx).filter(|x| grown[*x]) {
            mask.set(x);
            for y in neighbours(x, side) {
                mask.set(y);
            }
        }
        out.push((s, e, mask));
    }
    merge_overlays(out)
}

/// One overlay's pixels found in groups that start or end a drawing apart (an outline pixel the
/// background matched for a moment): groups overlapping in time whose masks touch are one overlay.
fn merge_overlays(mut groups: Vec<(usize, usize, OverlayMask)>) -> Vec<(usize, usize, OverlayMask)> {
    let mut out: Vec<(usize, usize, OverlayMask)> = vec![];
    while let Some((s, e, m)) = groups.pop() {
        let touch = out.iter().position(|(s2, e2, m2)| s <= *e2 && *s2 <= e && m.bits.iter().zip(&m2.bits).any(|(a, b)| a & b != 0));
        match touch {
            Some(i) => {
                let (s2, e2, m2) = out.swap_remove(i);
                let bits = m.bits.iter().zip(&m2.bits).map(|(a, b)| a | b).collect();
                // Merged: it may touch others now.
                groups.push((s.min(s2), e.max(e2), OverlayMask { side: m.side, bits }));
            }
            None => out.push((s, e, m)),
        }
    }
    out.sort_by_key(|(s, e, _)| (*s, *e));
    out
}

/// The 8 neighbours of pixel `x` inside a `side`² grid.
fn neighbours(x: usize, side: usize) -> impl Iterator<Item = usize> {
    let (cx, cy) = ((x % side) as i64, (x / side) as i64);
    let s = side as i64;
    (-1i64..=1)
        .flat_map(move |dy| (-1i64..=1).map(move |dx| (cx + dx, cy + dy)))
        .filter(move |&(nx, ny)| (nx, ny) != (cx, cy) && nx >= 0 && ny >= 0 && nx < s && ny < s)
        .map(move |(nx, ny)| (ny * s + nx) as usize)
}

/// Gradient structure tensor along `d` and across it, summed over the pixels of `t` where `on`.
fn tensor(t: &[u8], side: usize, on: &[bool], d: [f32; 2]) -> (f64, f64) {
    let (mut along, mut across) = (0.0f64, 0.0f64);
    let g = |x: usize, y: usize| f32::from(t.get(y * side + x).copied().unwrap_or(0)) / 255.0;
    for (i, _) in on.iter().enumerate().filter(|(_, o)| **o) {
        let (x, y) = (i % side, i / side);
        if x == 0 || y == 0 || x + 1 >= side || y + 1 >= side {
            continue;
        }
        let gx = (g(x + 1, y) - g(x - 1, y)) * 0.5;
        let gy = (g(x, y + 1) - g(x, y - 1)) * 0.5;
        let a = gx * d[0] + gy * d[1];
        let c = -gx * d[1] + gy * d[0];
        along += f64::from(a * a);
        across += f64::from(c * c);
    }
    (along, across)
}

/// How much the gradients across `d` outweigh those along it (0: isotropic or sharper along).
fn anisotropy(t: (f64, f64)) -> f32 {
    let (along, across) = t;
    if along + across <= 1e-12 { 0.0 } else { ((across - along) / (across + along)) as f32 }
}

/// The smear score of the drawing pair `a` → `b` (thumbs): 0 for a still or sharp pair.
pub fn smear_score(a: &[u8], b: &[u8], side: usize) -> f32 {
    if a == b || a.len() != side * side || b.len() != side * side || side < 16 {
        return 0.0;
    }
    let Ok(f) = crate::estimate_draft(&image(a, side), &image(b, side)) else { return 0.0 };
    let n = side * side;
    if f.fw.len() != n || f.conf.len() != n {
        return 0.0;
    }
    let speed: Vec<f32> = f.fw.iter().map(|v| v[0].hypot(v[1])).collect();
    let mut sorted = speed.clone();
    sorted.sort_by(f32::total_cmp);
    let p95 = sorted.get(n * 95 / 100).copied().unwrap_or(0.0).max(1.0);
    let top: Vec<usize> = (0..n).filter(|i| speed[*i] >= p95).collect();
    if top.len() < 16 {
        return 0.0;
    }
    let k = top.len() as f32;
    let vmax = top.iter().map(|i| speed[*i]).sum::<f32>() / k;
    let conf = top.iter().map(|i| f.conf[*i].clamp(0.0, 1.0)).sum::<f32>() / k;
    let sum = top.iter().fold([0.0f32; 2], |s, i| [s[0] + f.fw[*i][0], s[1] + f.fw[*i][1]]);
    let len = sum[0].hypot(sum[1]);
    // A smear is one fast motion: the fastest vectors agree (a boiling texture's don't).
    let coherence = len / (vmax * k).max(1e-6);
    if len <= 1e-6 || coherence < 0.7 {
        return 0.0;
    }
    let d = [sum[0] / len, sum[1] / len];
    // Over the whole frames (where a fast motion's flow lands can be wrong, a pan's at the search
    // range): B is blurred along the motion when it is more anisotropic than A and its gradients
    // along the motion are weaker than A's (a moved sharp picture keeps them).
    let all = vec![true; n];
    let (ta, tb) = (tensor(a, side, &all, d), tensor(b, side, &all, d));
    let lost = if ta.0 > 1e-12 { (1.0 - tb.0 / ta.0) as f32 } else { 0.0 };
    let blur = (anisotropy(tb) - anisotropy(ta)).min(lost).max(0.0);
    (vmax / SMEAR_SPEED).min(1.0) * (1.0 - conf) * blur
}

/// Every event of the frames `frames` (thumbs of the source frames `first`, `first + 1`, …;
/// `None`: a frame that couldn't be decoded, which counts as the one before it) whose drawings are
/// `kept` (source frames, ascending). Sorted by first frame, then kind.
pub fn detect(frames: &[Option<&[u8]>], side: usize, first: u32, kept: &[u32], opts: &EventOpts) -> Vec<Event> {
    let n = side * side;
    // Missing (or malformed) thumbs take the one before (the first valid one at the start).
    let Some(start) = frames.iter().flatten().find(|t| t.len() == n).copied() else { return vec![] };
    let mut last = start;
    let filled: Vec<&[u8]> = frames
        .iter()
        .map(|t| {
            if let Some(t) = t.filter(|t| t.len() == n) {
                last = t;
            }
            last
        })
        .collect();
    let at = |i: usize| first.saturating_add(u32::try_from(i).unwrap_or(u32::MAX));
    let means: Vec<f32> = filled.iter().map(|t| mean(t)).collect();
    let flashes = flash_ranges(&means, opts);
    let dissolves = dissolve_ranges(&filled, side, opts);
    let cuts: Vec<usize> = cut_frames(&filled, side, &opts.cut)
        .into_iter()
        .filter(|c| !flashes.iter().any(|(f0, f1)| *f0 <= *c && *c <= f1 + 1) && !dissolves.iter().any(|(s, e, _)| s < c && c <= e))
        .collect();
    let mut out: Vec<Event> = vec![];
    out.extend(cuts.iter().map(|c| Event { kind: EventKind::Cut, from: at(*c), to: at(*c) }));
    out.extend(flashes.iter().map(|(a, b)| Event { kind: EventKind::Flash, from: at(*a), to: at(*b) }));
    out.extend(dissolves.into_iter().map(|(s, e, alpha)| Event { kind: EventKind::Dissolve { alpha }, from: at(s), to: at(e) }));
    // The drawings, as indices into `frames`.
    let idx: Vec<usize> = kept.iter().filter_map(|k| usize::try_from(k.checked_sub(first)?).ok()).filter(|i| *i < filled.len()).collect();
    let drawings: Vec<&[u8]> = idx.iter().map(|i| filled[*i]).collect();
    out.extend(overlay_masks(&drawings, side, opts).into_iter().map(|(s, e, mask)| Event {
        kind: EventKind::Overlay { mask },
        from: at(idx[s]),
        to: at(idx[e]),
    }));
    // Smears: drawing pairs no cut, flash or dissolve already holds or blends.
    let covered = |a: u32, b: u32| {
        out.iter().any(|e| match e.kind {
            EventKind::Cut => a < e.from && e.from <= b,
            EventKind::Flash => a <= e.to && b >= e.from,
            EventKind::Dissolve { .. } => a < e.to && b > e.from,
            _ => false,
        })
    };
    let pairs: Vec<(usize, usize)> = idx.windows(2).map(|w| (w[0], w[1])).filter(|(a, b)| !covered(at(*a), at(*b))).collect();
    let smears: Vec<(usize, usize)> = pairs.into_par_iter().filter(|(a, b)| smear_score(filled[*a], filled[*b], side) > opts.smear_gate).collect();
    out.extend(smears.into_iter().map(|(a, b)| Event { kind: EventKind::Smear, from: at(a), to: at(b) }));
    out.sort_by_key(|x| (x.from, x.kind.order(), x.to));
    out
}

#[cfg(test)]
#[path = "tests_events.rs"]
mod tests;
