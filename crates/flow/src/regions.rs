//! per-region cadence: the parts of a shot
//! that change on their own schedule (a background pan on 1's, a character on 2's, an effect on
//! 3's), found on the drawings analysis' 8-bit luma thumbs (`side`² values each, the whole frame
//! stretched to a square), each with its own drawings. Pure, deterministic functions of the
//! thumbs: the analysis caches the regions next to the kept drawings (Drawings ▸ Per region).
//!
//! - **Residuals** ([`tile_diffs`]): per consecutive thumb pair the camera's homography
//!   ([`crate::global_motion`]; none: no motion), then per tile ([`Grid`]: 32 × 32 source pixels
//!   mapped to thumb space, at most [`MAX_TILES`]² tiles) the mean absolute difference of the
//!   pair (`raw`) and of the earlier thumb warped by the camera against the later one (`comp`,
//!   0–255). A pan leaves `comp` ≈ 0; a drawing that changes leaves it on its tiles.
//! - **Regions** ([`find`]), per shot (the cuts split the range): with a Follow area (Follow ▸ Box
//!   / Matte layer: its tile weights) two regions, the area and the rest; otherwise the tiles
//!   clustered by their binary "changed" series (`comp` above [`CHANGED`]), Hamming distance,
//!   at most [`MAX_REGIONS`] by a deterministic farthest-point start and a few majority-vote
//!   rounds. Each region's change per frame is the smaller of its raw and camera-compensated
//!   change (a region that moves with the camera and one that stays put while it pans both read
//!   their own drawings), or its raw change where it never changes on its own (a background that
//!   only pans is timed by the camera); its drawings come from `raster::cadence::kept_regions`.
//!   Regions whose drawings come out the same merge; a shot left with one region has none (it
//!   plays as Drawings ▸ Auto). Each mask is the region's tiles feathered by one tile; a region
//!   that changes on its own is dilated by a tile first and the others give way to it there.
//!
//! Timing ▸ Keep drawn feel: each region's
//! [`Role`] (it moves only with the camera, or it is drawn), and for a drawn region the camera of
//! every frame of its shot ([`Region::camera`], from the per-pair cameras of the residuals), so
//! its held drawing can be moved by the camera between its drawings ([`Region::held_map`]).
//!
//! [`REGIONS_VERSION`] is part of the analysis key: bump it when this changes what it finds
//! (2: the roles and the drawn regions' cameras).

use effectcraft_raster::cadence;
use effectcraft_track::Plane;
use effectcraft_track::solve::Homography;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

/// Part of the drawings analysis key. 3: the camera search accepts a fit the
/// half-size copy rejected (the `FLOW_VERSION` 2: `tile_diffs` finds a pair's own camera).
pub const REGIONS_VERSION: u32 = 3;
/// The most regions a shot is split into.
pub const MAX_REGIONS: usize = 4;
/// The most tiles across (and down) the thumb.
pub const MAX_TILES: usize = 28;
/// A tile's side in source pixels.
pub const TILE_PX: u32 = 32;
/// A tile changed on its own: its camera-compensated difference is above this (0–255).
pub const CHANGED: f32 = 3.0;
/// The farthest-point start adds a centre while the farthest tile differs from every centre in at
/// least this share of the frames (and in 2 frames).
pub const SPLIT: f32 = 0.3;
/// A region whose tiles changed on their own in less than this share of the frames moves only with
/// the camera: its raw change times it.
pub const CAMERA_ONLY: f32 = 0.05;
/// Shots shorter than this many frames aren't split.
pub const MIN_SHOT: usize = 4;
/// A pair without a camera of its own borrows one from a pair at most this many frames away …
pub const BORROW: usize = 2;
/// … that leaves at most this share of its raw difference.
pub const EXPLAIN: f32 = 0.5;
/// Majority-vote rounds after the farthest-point start.
const ROUNDS: usize = 3;
/// A region is [`Role::Camera`] when its camera-compensated change stays at most
/// [`CHANGED`] on at least this share of its frames …
pub const CAMERA_STILL: f32 = 0.9;
/// … and the camera moves a frame corner at least this far (thumb pixels) somewhere
/// in its shot (a still shot has nothing to smooth: its regions are drawn).
pub const CAMERA_MOVES: f64 = 1.0;

/// The tile grid over the thumb for a source of `w × h` pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Grid {
    pub cols: usize,
    pub rows: usize,
}

impl Grid {
    /// 32 × 32-pixel tiles of the source, at most [`MAX_TILES`] each way.
    pub fn for_source(w: u32, h: u32) -> Grid {
        let n = |s: u32| (s.div_ceil(TILE_PX) as usize).clamp(1, MAX_TILES);
        Grid { cols: n(w), rows: n(h) }
    }
    pub fn tiles(&self) -> usize {
        self.cols * self.rows
    }
    /// The tile of thumb pixel (`x`, `y`) of a `side`² thumb.
    pub fn tile_of(&self, x: usize, y: usize, side: usize) -> usize {
        let s = side.max(1);
        let (c, r) = ((x * self.cols / s).min(self.cols - 1), (y * self.rows / s).min(self.rows - 1));
        r * self.cols + c
    }
    /// Thumb pixels per tile (the last row / column can be smaller).
    fn pixels(&self, side: usize) -> Vec<f32> {
        let mut n = vec![0.0f32; self.tiles()];
        for y in 0..side {
            for x in 0..side {
                if let Some(v) = n.get_mut(self.tile_of(x, y, side)) {
                    *v += 1.0;
                }
            }
        }
        n
    }
}

/// A region's mask: one weight (0–255) per tile, row by row, feathered by one tile.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RegionMask {
    pub cols: u32,
    pub rows: u32,
    pub weights: Vec<u8>,
}

impl RegionMask {
    /// Well formed: `cols × rows` weights.
    pub fn valid(&self) -> bool {
        self.cols >= 1 && self.rows >= 1 && self.weights.len() == self.cols as usize * self.rows as usize
    }
    fn w(&self, c: usize, r: usize) -> f32 {
        let (cols, rows) = (self.cols as usize, self.rows as usize);
        f32::from(self.weights.get(r.min(rows.saturating_sub(1)) * cols + c.min(cols.saturating_sub(1))).copied().unwrap_or(0)) / 255.0
    }
    /// The weight (0–1) at the normalised frame position (`u`, `v` in 0..1), bilinear between the
    /// tile centres (clamped at the edges); 0 for a malformed mask.
    pub fn at(&self, u: f64, v: f64) -> f32 {
        if !self.valid() || !u.is_finite() || !v.is_finite() {
            return 0.0;
        }
        let fx = (u * f64::from(self.cols) - 0.5).clamp(0.0, f64::from(self.cols - 1));
        let fy = (v * f64::from(self.rows) - 0.5).clamp(0.0, f64::from(self.rows - 1));
        let (c0, r0) = (fx.floor() as usize, fy.floor() as usize);
        let (tx, ty) = ((fx - c0 as f64) as f32, (fy - r0 as f64) as f32);
        let top = self.w(c0, r0) + (self.w(c0 + 1, r0) - self.w(c0, r0)) * tx;
        let bot = self.w(c0, r0 + 1) + (self.w(c0 + 1, r0 + 1) - self.w(c0, r0 + 1)) * tx;
        top + (bot - top) * ty
    }
    /// Whether tile (`c`, `r`) belongs to the region (weight at least half; outside: no).
    pub fn inside(&self, c: i64, r: i64) -> bool {
        c >= 0 && r >= 0 && (c as usize) < self.cols as usize && (r as usize) < self.rows as usize && self.w(c as usize, r as usize) >= 0.5
    }
}

/// What a region is to Timing ▸ Keep drawn feel.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum Role {
    /// It changes only because the camera moves (a background the camera pans across): smoothed.
    Camera,
    /// It changes on its own (a character, an effect; Follow's area always): its drawings are
    /// held and moved by the camera.
    #[default]
    Drawn,
}

impl Role {
    /// The word `layer.flowRetimeInfo` reports.
    pub fn name(self) -> &'static str {
        match self {
            Role::Camera => "camera",
            Role::Drawn => "drawn",
        }
    }
}

/// A part of the shot `from..=to` (source frames) with its own drawings.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Region {
    pub from: u32,
    pub to: u32,
    pub mask: RegionMask,
    /// The region's drawings (source frames, ascending, inside `from..=to`).
    pub kept: Vec<u32>,
    /// Camera or Drawn (missing in lists from earlier versions: Drawn).
    #[serde(default)]
    pub role: Role,
    /// A Drawn region's camera: per frame `from..=to`, the homography taking frame
    /// `from`'s normalised coordinates (0..1 across the frame) to that frame's, row by row; empty
    /// for a Camera region.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub camera: Vec<[f64; 9]>,
}

impl Region {
    /// Well formed (a cache entry read back is checked with it).
    pub fn valid(&self) -> bool {
        self.from <= self.to
            && self.mask.valid()
            && self.kept.windows(2).all(|w| w[0] < w[1])
            && self.kept.iter().all(|k| (self.from..=self.to).contains(k))
            && (self.camera.is_empty()
                || (self.camera.len() as u64 == u64::from(self.to - self.from) + 1 && self.camera.iter().flatten().all(|v| v.is_finite())))
    }

    /// The camera at frame `f` ([`Region::camera`]; `None` outside or without one).
    fn camera_of(&self, f: u32) -> Option<Homography> {
        let m = self.camera.get(usize::try_from(f.checked_sub(self.from)?).ok()?)?;
        Some(Homography([[m[0], m[1], m[2]], [m[3], m[4], m[5]], [m[6], m[7], m[8]]]))
    }

    /// The camera at source position `p` (clamped to the shot), linear between its
    /// frames' (one frame's step is small).
    pub fn camera_at(&self, p: f64) -> Option<Homography> {
        if !p.is_finite() {
            return None;
        }
        let p = p.clamp(f64::from(self.from), f64::from(self.to));
        let f = p.floor();
        let a = self.camera_of(f as u32)?;
        let t = p - f;
        if t <= 1e-9 {
            return Some(a);
        }
        Some(a.lerp(&self.camera_of(f as u32 + 1).unwrap_or(a), t))
    }

    /// Where a pixel of the frame shown at source position `p` (normalised
    /// coordinates) was in the region's drawing `d`: the camera carries the held drawing from its
    /// own time to `p`. `None` without a camera, or for a drawing outside the shot.
    pub fn held_map(&self, d: u32, p: f64) -> Option<Homography> {
        if !(self.from..=self.to).contains(&d) {
            return None;
        }
        Some(self.camera_of(d)?.then_after(&self.camera_at(p)?.inverse()?))
    }
}

/// Per frame (index into the thumbs; `[0]` is zeros) and tile: (raw, camera-compensated) mean
/// absolute differences (0–255).
pub struct TileDiffs {
    pub raw: Vec<Vec<f32>>,
    pub comp: Vec<Vec<f32>>,
    /// The camera each pair was compensated with (found, or borrowed from a
    /// neighbour), in thumb pixels; `None`: none (no motion).
    pub cams: Vec<Option<Homography>>,
}

fn plane(t: &[u8], side: usize) -> Plane {
    Plane { w: side, h: side, ch: 1, data: t.iter().map(|v| f32::from(*v) / 255.0).collect() }
}

/// Bilinear sample of a thumb at continuous coordinates (pixel centres at +0.5); `None` outside.
fn sample(t: &[u8], side: usize, x: f64, y: f64) -> Option<f32> {
    let (fx, fy) = (x - 0.5, y - 0.5);
    let m = (side as f64) - 1.0;
    if !(fx >= -0.5 && fy >= -0.5 && fx <= m + 0.5 && fy <= m + 0.5) {
        return None;
    }
    let (fx, fy) = (fx.clamp(0.0, m), fy.clamp(0.0, m));
    let (x0, y0) = (fx.floor() as usize, fy.floor() as usize);
    let (x1, y1) = ((x0 + 1).min(side - 1), (y0 + 1).min(side - 1));
    let (tx, ty) = ((fx - x0 as f64) as f32, (fy - y0 as f64) as f32);
    let g = |x: usize, y: usize| f32::from(t.get(y * side + x).copied().unwrap_or(0));
    let top = g(x0, y0) + (g(x1, y0) - g(x0, y0)) * tx;
    let bot = g(x0, y1) + (g(x1, y1) - g(x0, y1)) * tx;
    Some(top + (bot - top) * ty)
}

/// The (raw, compensated) tile differences of thumb `b` against the thumb before it, `a`.
fn pair_diffs(a: &[u8], b: &[u8], side: usize, grid: Grid, pixels: &[f32], cam: Option<&Homography>) -> (Vec<f32>, Vec<f32>) {
    let n = grid.tiles();
    let (mut raw, mut comp, mut cnt) = (vec![0.0f32; n], vec![0.0f32; n], vec![0.0f32; n]);
    if a == b {
        return (raw, comp);
    }
    // Where each pixel of `b` was in `a` under the camera (none: it stayed).
    let back = cam.and_then(Homography::inverse);
    for y in 0..side {
        for x in 0..side {
            let t = grid.tile_of(x, y, side);
            let (Some(pa), Some(pb)) = (a.get(y * side + x), b.get(y * side + x)) else { continue };
            let pb = f32::from(*pb);
            if let Some(r) = raw.get_mut(t) {
                *r += (f32::from(*pa) - pb).abs();
            }
            let q = match &back {
                Some(h) => {
                    let p = h.apply([x as f64 + 0.5, y as f64 + 0.5]);
                    sample(a, side, p[0], p[1])
                }
                None => Some(f32::from(*pa)),
            };
            if let (Some(q), Some(c), Some(k)) = (q, comp.get_mut(t), cnt.get_mut(t)) {
                *c += (q - pb).abs();
                *k += 1.0;
            }
        }
    }
    for t in 0..n {
        let px = pixels.get(t).copied().unwrap_or(0.0).max(1.0);
        raw[t] /= px;
        // Tiles the camera brings in from outside the frame: their raw change.
        comp[t] = if cnt[t] >= px * 0.5 { comp[t] / cnt[t] } else { raw[t] };
    }
    (raw, comp)
}

/// The tile differences of every frame of `frames` (thumbs, `side`² values each) against the one
/// before, in parallel (gathered by index: deterministic).
///
/// A pair the camera search finds nothing for (it misses some pairs of a steady pan over fine
/// texture at thumb scale) borrows the camera of a pair within [`BORROW`] frames that explains it:
/// it leaves at most [`EXPLAIN`] of the pair's raw difference (camera motion is smooth in time).
pub fn tile_diffs(frames: &[&[u8]], side: usize, grid: Grid) -> TileDiffs {
    let pixels = grid.pixels(side);
    let pair = |i: usize| match (i.checked_sub(1).and_then(|j| frames.get(j)), frames.get(i)) {
        (Some(a), Some(b)) if a.len() == side * side && b.len() == side * side && a != b => Some((*a, *b)),
        _ => None,
    };
    let cams: Vec<Option<Homography>> =
        (0..frames.len()).into_par_iter().map(|i| pair(i).and_then(|(a, b)| crate::global_motion(&plane(a, side), &plane(b, side)))).collect();
    let total = |v: &[f32]| v.iter().zip(&pixels).map(|(d, p)| d * p).sum::<f32>();
    // With the camera each pair used.
    type Pair = (Vec<f32>, Vec<f32>, Option<Homography>);
    let pairs: Vec<Pair> = (0..frames.len())
        .into_par_iter()
        .map(|i| {
            let Some((a, b)) = pair(i) else { return (vec![0.0; grid.tiles()], vec![0.0; grid.tiles()], None) };
            let found = cams.get(i).and_then(Option::as_ref);
            let (raw, comp) = pair_diffs(a, b, side, grid, &pixels, found);
            if found.is_some() {
                return (raw, comp, found.copied());
            }
            // The nearest pairs' cameras, nearest first (ties: the earlier).
            let near = (1..=BORROW).flat_map(|d| [i.checked_sub(d), i.checked_add(d)]).flatten().filter_map(|j| cams.get(j).and_then(Option::as_ref));
            let raw_total = total(&raw);
            near.map(|h| {
                let (r, c) = pair_diffs(a, b, side, grid, &pixels, Some(h));
                (r, c, Some(*h))
            })
            .find(|(_, c, _)| total(c) <= EXPLAIN * raw_total)
            .unwrap_or((raw, comp, None))
        })
        .collect();
    let (mut raw, mut comp, mut used) = (vec![], vec![], vec![]);
    for (r, c, h) in pairs {
        raw.push(r);
        comp.push(c);
        used.push(h);
    }
    TileDiffs { raw, comp, cams: used }
}

/// The tiles' binary "changed" series over the frames `lo..=hi` (bit `i − lo`).
fn series(diffs: &TileDiffs, lo: usize, hi: usize, tiles: usize) -> Vec<Vec<u64>> {
    let n = hi + 1 - lo;
    (0..tiles)
        .map(|t| {
            let mut bits = vec![0u64; n.div_ceil(64)];
            for i in lo..=hi {
                if diffs.comp.get(i).and_then(|c| c.get(t)).is_some_and(|v| *v > CHANGED)
                    && let Some(w) = bits.get_mut((i - lo) / 64)
                {
                    *w |= 1 << ((i - lo) % 64);
                }
            }
            bits
        })
        .collect()
}

fn hamming(a: &[u64], b: &[u64]) -> u32 {
    a.iter().zip(b).map(|(x, y)| (x ^ y).count_ones()).sum()
}

fn ones(a: &[u64]) -> u32 {
    a.iter().map(|w| w.count_ones()).sum()
}

/// Each tile's cluster (0..k) by its series `s` (`bits` frames): farthest-point centres from the
/// tile that changes least, then majority-vote rounds. Ties go to the lower index.
fn cluster(s: &[Vec<u64>], bits: usize) -> Vec<usize> {
    let Some(start) = (0..s.len()).min_by_key(|t| (ones(&s[*t]), *t)) else { return vec![] };
    let gate = ((SPLIT * bits as f32).ceil() as u32).max(2);
    let mut centres: Vec<Vec<u64>> = vec![s[start].clone()];
    while centres.len() < MAX_REGIONS {
        let far = (0..s.len()).map(|t| (centres.iter().map(|c| hamming(&s[t], c)).min().unwrap_or(0), t)).max_by(|a, b| a.0.cmp(&b.0).then(b.1.cmp(&a.1)));
        match far {
            Some((d, t)) if d >= gate => centres.push(s[t].clone()),
            _ => break,
        }
    }
    let assign =
        |centres: &[Vec<u64>]| -> Vec<usize> { s.iter().map(|x| (0..centres.len()).min_by_key(|c| (hamming(x, &centres[*c]), *c)).unwrap_or(0)).collect() };
    let mut labels = assign(&centres);
    for _ in 0..ROUNDS {
        let mut next: Vec<Vec<u64>> = vec![];
        for c in 0..centres.len() {
            let members: Vec<&Vec<u64>> = s.iter().zip(&labels).filter(|(_, l)| **l == c).map(|(x, _)| x).collect();
            if members.is_empty() {
                continue;
            }
            let mut v = vec![0u64; bits.div_ceil(64)];
            for b in 0..bits {
                let on = members.iter().filter(|m| m.get(b / 64).is_some_and(|w| w >> (b % 64) & 1 == 1)).count();
                if on * 2 > members.len()
                    && let Some(w) = v.get_mut(b / 64)
                {
                    *w |= 1 << (b % 64);
                }
            }
            next.push(v);
        }
        let relabelled = assign(&next);
        let done = relabelled == labels && next.len() == centres.len();
        (centres, labels) = (next, relabelled);
        if done {
            break;
        }
    }
    // Number the clusters in order of their first tile.
    let mut order: Vec<usize> = vec![];
    for l in &labels {
        if !order.contains(l) {
            order.push(*l);
        }
    }
    labels.iter().map(|l| order.iter().position(|o| o == l).unwrap_or(0)).collect()
}

/// A mask from per-tile memberships (0–1), feathered by one tile (a 3 × 3 box, clamped at the
/// edges).
fn feathered(member: &[f32], grid: Grid) -> RegionMask {
    let (cols, rows) = (grid.cols, grid.rows);
    let at = |c: i64, r: i64| member.get(r.clamp(0, rows as i64 - 1) as usize * cols + c.clamp(0, cols as i64 - 1) as usize).copied().unwrap_or(0.0);
    let weights = (0..rows * cols)
        .map(|i| {
            let (c, r) = ((i % cols) as i64, (i / cols) as i64);
            let s: f32 = (-1..=1).flat_map(|dy| (-1..=1).map(move |dx| (dx, dy))).map(|(dx, dy)| at(c + dx, r + dy)).sum();
            (s / 9.0 * 255.0).round().clamp(0.0, 255.0) as u8
        })
        .collect();
    RegionMask { cols: u32::try_from(cols).unwrap_or(1), rows: u32::try_from(rows).unwrap_or(1), weights }
}

/// The regions' masks: a region that changes on its own is dilated by one tile and then feathered
/// (its edge pixels, which straddle the tiles, stay its own), the others feathered and kept out of
/// those (a background's in-between never shows a character's border between the wrong drawings).
fn masks_of(regions: &[(Vec<f32>, Vec<u32>, bool)], grid: Grid) -> Vec<RegionMask> {
    let (cols, rows) = (grid.cols as i64, grid.rows as i64);
    let dilate = |m: &[f32]| -> Vec<f32> {
        (0..m.len())
            .map(|i| {
                let (c, r) = ((i as i64) % cols, (i as i64) / cols);
                (-1..=1)
                    .flat_map(|dy| (-1..=1).map(move |dx| (c + dx, r + dy)))
                    .filter(|(x, y)| (0..cols).contains(x) && (0..rows).contains(y))
                    .map(|(x, y)| m.get((y * cols + x) as usize).copied().unwrap_or(0.0))
                    .fold(0.0f32, f32::max)
            })
            .collect()
    };
    let own: Vec<Option<RegionMask>> = regions.iter().map(|(m, _, o)| o.then(|| feathered(&dilate(m), grid))).collect();
    let cover: Vec<f32> =
        (0..grid.tiles()).map(|t| own.iter().flatten().map(|m| f32::from(m.weights.get(t).copied().unwrap_or(0)) / 255.0).sum::<f32>().min(1.0)).collect();
    regions
        .iter()
        .zip(own)
        .map(|((m, _, _), o)| {
            o.unwrap_or_else(|| {
                let mut f = feathered(m, grid);
                for (w, c) in f.weights.iter_mut().zip(&cover) {
                    *w = (f32::from(*w) * (1.0 - c)).round().clamp(0.0, 255.0) as u8;
                }
                f
            })
        })
        .collect()
}

/// Region `member`'s change per frame `lo..=hi` (`[0]` unused): the tile differences weighted
/// by membership and tile size, the smaller of raw and compensated unless the region never
/// changed on its own (`own` false: raw).
fn region_change(diffs: &TileDiffs, member: &[f32], pixels: &[f32], lo: usize, hi: usize, own: bool) -> Vec<f32> {
    let weight: f32 = member.iter().zip(pixels).map(|(m, p)| m * p).sum();
    (lo..=hi)
        .map(|i| {
            if i == lo || weight <= 0.0 {
                return 0.0;
            }
            let mean = |d: &Vec<Vec<f32>>| d.get(i).map_or(0.0, |row| row.iter().zip(member).zip(pixels).map(|((v, m), p)| v * m * p).sum::<f32>() / weight);
            let (raw, comp) = (mean(&diffs.raw), mean(&diffs.comp));
            if own { raw.min(comp) } else { raw }
        })
        .collect()
}

/// The share (0–1) of the frames `lo..=hi` region `member`'s tiles changed on their own in.
fn own_share(s: &[Vec<u64>], member: &[f32], bits: usize) -> f32 {
    let (mut on, mut all) = (0.0f32, 0.0f32);
    for (x, m) in s.iter().zip(member) {
        on += ones(x) as f32 * m;
        all += bits as f32 * m;
    }
    if all > 0.0 { on / all } else { 0.0 }
}

/// The cameras of the pairs `lo + 1..=hi` chained from frame `lo`, one per frame
/// `lo..=hi`: frame `lo`'s normalised coordinates to that frame's (a pair without a camera: none
/// moved).
fn shot_camera(diffs: &TileDiffs, side: usize, lo: usize, hi: usize) -> Vec<Homography> {
    let s = side.max(1) as f64;
    let (to_norm, to_thumb) = (Homography::scale_about(1.0 / s, [0.0; 2]), Homography::scale_about(s, [0.0; 2]));
    let mut c = Homography::IDENTITY;
    let mut out = vec![c];
    for i in lo + 1..=hi {
        if let Some(h) = diffs.cams.get(i).copied().flatten() {
            c = to_norm.then_after(&h.then_after(&to_thumb)).then_after(&c);
        }
        out.push(c);
    }
    out
}

/// Whether the chained camera `cams` moves a frame corner at least
/// [`CAMERA_MOVES`] thumb pixels (`side`² thumbs) somewhere.
fn camera_moves(cams: &[Homography], side: usize) -> bool {
    let reach = CAMERA_MOVES / side.max(1) as f64;
    cams.iter().any(|c| {
        [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]].iter().any(|p| {
            let q = c.apply(*p);
            (q[0] - p[0]).hypot(q[1] - p[1]) >= reach
        })
    })
}

/// The role of region `member` over the frames `lo..=hi`: Camera when its
/// camera-compensated change (membership- and size-weighted over its tiles) is at most
/// [`CHANGED`] on at least [`CAMERA_STILL`] of its frames and the camera `moves`, else Drawn.
fn role(diffs: &TileDiffs, member: &[f32], pixels: &[f32], lo: usize, hi: usize, moves: bool) -> Role {
    let weight: f32 = member.iter().zip(pixels).map(|(m, p)| m * p).sum();
    if !moves || hi <= lo || weight <= 0.0 {
        return Role::Drawn;
    }
    let comp = |i: usize| diffs.comp.get(i).map_or(0.0, |row| row.iter().zip(member).zip(pixels).map(|((v, m), p)| v * m * p).sum::<f32>() / weight);
    let still = (lo + 1..=hi).filter(|i| comp(*i) <= CHANGED).count();
    if still as f32 >= CAMERA_STILL * (hi - lo) as f32 { Role::Camera } else { Role::Drawn }
}

/// [`role`] of region `member` (one weight per tile of `grid`) over the frames
/// `lo..=hi` of `diffs` (`side`² thumbs), the camera from `diffs`' own pairs.
pub fn role_of(diffs: &TileDiffs, member: &[f32], grid: Grid, side: usize, lo: usize, hi: usize) -> Role {
    let cams = shot_camera(diffs, side, lo, hi);
    role(diffs, member, &grid.pixels(side), lo, hi, camera_moves(&cams, side))
}

/// How the drawings are counted (Drawings ▸ Per region's own settings: First Drawing, Keep Extra
/// Drawings; `step` `None`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CadenceOpts {
    pub step: Option<u32>,
    pub first: Option<u32>,
    pub keep_extra: bool,
}

/// What [`find`] is given.
pub struct RegionInput<'a> {
    /// Thumbs of the source frames `first`, `first + 1`, … (`None`: a frame that couldn't be
    /// decoded, which counts as the one before it).
    pub frames: &'a [Option<&'a [u8]>],
    pub side: usize,
    pub first: u32,
    pub grid: Grid,
    /// The whole frame's drawings (with a Follow area: the area's), ascending.
    pub kept: &'a [u32],
    /// Frames that start a new shot (the cuts).
    pub cuts: &'a [u32],
    /// Follow ▸ Box / Matte layer: the area's weight (0–1) per tile; it is one region (its drawings
    /// are `kept`), the rest the other.
    pub subject: Option<&'a [f32]>,
}

/// The regions of every shot of `input` that split into two or more (see the module doc).
pub fn find(input: &RegionInput, opts: &CadenceOpts) -> Vec<Region> {
    let (side, grid) = (input.side, input.grid);
    let n = side * side;
    let Some(start) = input.frames.iter().flatten().find(|t| t.len() == n).copied() else { return vec![] };
    let mut last = start;
    let filled: Vec<&[u8]> = input
        .frames
        .iter()
        .map(|t| {
            if let Some(t) = t.filter(|t| t.len() == n) {
                last = t;
            }
            last
        })
        .collect();
    let diffs = tile_diffs(&filled, side, grid);
    regions_of(&diffs, input, opts, filled.len())
}

/// [`find`] on tile differences already measured (`len` frames).
pub fn regions_of(diffs: &TileDiffs, input: &RegionInput, opts: &CadenceOpts, len: usize) -> Vec<Region> {
    let (side, grid) = (input.side, input.grid);
    let pixels = grid.pixels(side);
    let at = |i: usize| input.first.saturating_add(u32::try_from(i).unwrap_or(u32::MAX));
    // The shots: index ranges split at the cuts.
    let mut bounds: Vec<usize> = input.cuts.iter().filter_map(|c| usize::try_from(c.checked_sub(input.first)?).ok()).filter(|c| *c > 0 && *c < len).collect();
    bounds.sort_unstable();
    bounds.dedup();
    let mut shots = vec![];
    let mut s0 = 0usize;
    for b in bounds.into_iter().chain(std::iter::once(len)) {
        if b > s0 {
            shots.push((s0, b - 1));
        }
        s0 = b;
    }
    let mut out = vec![];
    for (lo, hi) in shots {
        if hi + 1 - lo < MIN_SHOT {
            continue;
        }
        let bits = hi - lo; // frames lo + 1 ..= hi
        let s = series(diffs, lo + 1, hi, grid.tiles());
        // (membership per tile, the drawings if they are given)
        let mut groups: Vec<(Vec<f32>, Option<Vec<u32>>)> = match input.subject {
            Some(w) if w.len() == grid.tiles() => {
                let area: Vec<f32> = w.iter().map(|v| v.clamp(0.0, 1.0)).collect();
                let given: Vec<u32> = std::iter::once(at(lo)).chain(input.kept.iter().copied().filter(|k| (at(lo)..=at(hi)).contains(k))).collect();
                let mut given = given;
                given.sort_unstable();
                given.dedup();
                vec![(area.clone(), Some(given)), (area.iter().map(|v| 1.0 - v).collect(), None)]
            }
            _ => {
                let labels = cluster(&s, bits);
                let k = labels.iter().max().map_or(0, |m| m + 1);
                (0..k).map(|c| (labels.iter().map(|l| if *l == c { 1.0 } else { 0.0 }).collect(), None)).collect()
            }
        };
        groups.retain(|(m, _)| m.iter().any(|v| *v > 0.0));
        // Follow's area, and the regions that change on their own (not only with the camera).
        let owns: Vec<bool> = groups.iter().map(|(m, given)| given.is_some() || own_share(&s, m, bits.max(1)) >= CAMERA_ONLY).collect();
        let changes: Vec<Vec<f32>> = groups.iter().zip(&owns).map(|((m, _), own)| region_change(diffs, m, &pixels, lo, hi, *own)).collect();
        let found = cadence::kept_regions(&changes, opts.step, opts.first, opts.keep_extra, (at(lo), at(hi)));
        let mut merged: Vec<(Vec<f32>, Vec<u32>, bool)> = vec![];
        let mut follow: Vec<bool> = vec![]; // Follow's area: always Drawn
        for (((m, given), kept), own) in groups.into_iter().zip(found).zip(owns) {
            let area = given.is_some();
            let kept = given.unwrap_or(kept);
            match merged.iter().position(|(_, k, _)| *k == kept) {
                Some(i) => {
                    if let (Some((mm, _, o)), Some(f)) = (merged.get_mut(i), follow.get_mut(i)) {
                        mm.iter_mut().zip(&m).for_each(|(a, b)| *a = (*a + b).min(1.0));
                        *o |= own;
                        *f |= area;
                    }
                }
                None => {
                    merged.push((m, kept, own));
                    follow.push(area);
                }
            }
        }
        if merged.len() < 2 {
            continue;
        }
        let masks = masks_of(&merged, grid);
        // Each region's role, and the shot's camera for the drawn ones.
        let cams = shot_camera(diffs, side, lo, hi);
        let moves = camera_moves(&cams, side);
        let camera: Vec<[f64; 9]> = cams
            .iter()
            .map(|c| {
                let m = c.0;
                [m[0][0], m[0][1], m[0][2], m[1][0], m[1][1], m[1][2], m[2][0], m[2][1], m[2][2]]
            })
            .collect();
        out.extend(merged.into_iter().zip(masks).zip(follow).map(|(((m, kept, _), mask), area)| {
            let role = if area { Role::Drawn } else { role(diffs, &m, &pixels, lo, hi, moves) };
            let camera = if role == Role::Drawn { camera.clone() } else { vec![] };
            Region { from: at(lo), to: at(hi), mask, kept, role, camera }
        }));
    }
    out
}

#[cfg(test)]
#[path = "tests_regions.rs"]
mod tests;
