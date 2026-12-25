//! Warp Fix's **loose outline** (FLOW §4.4 item 5):
//! a rough closed stroke around a subject in drawing A, for subjects that aren't cleanly made of cel
//! regions.
//!
//! - **The region** ([`outline`]): the segments with at least [`OUTLINE_SHARE`] of their area
//!   inside the stroke (whole: the region's border follows theirs, in or out, so a sloppy stroke
//!   gives the same region as clicking the cels), plus the stroke's interior where no segment is
//!   (line pixels, a painted area the cels didn't split): there the stroke itself is the border,
//!   snapped to the borders of the segments left out within [`OUTLINE_SNAP`] px ("magnetic to
//!   lines": the lines of a neighbour the stroke grazes stay the neighbour's).
//! - **In B** (`fix::apply` through `effects::flow_fix`): the matched segments as ever, and the
//!   stroke's free part moved by the pair's flow ([`warped`]).
//! - Stored as the stroke (`Fix::outline`, source pixels) next to the fix's seeds; resolved at use
//!   time like the seeds, so a re-analysis resolves it again.

use std::collections::HashMap;

use crate::segments::{LINE, Segments};

/// A segment joins the region with at least this share of its area inside the stroke.
pub const OUTLINE_SHARE: f64 = 0.5;

/// The free part keeps this far (px) from the segments left out (their borders win).
pub const OUTLINE_SNAP: f32 = 6.0;

/// `poly` (source pixels) times `scale` (the grid's pixels per source pixel).
pub fn scaled(poly: &[[f32; 2]], scale: [f32; 2]) -> Vec<[f64; 2]> {
    poly.iter().map(|p| [f64::from(p[0] * scale[0]), f64::from(p[1] * scale[1])]).collect()
}

/// The pixel centres of a `w × h` grid inside the closed polygon `poly` (its pixels; even-odd).
/// Nothing for fewer than three points.
pub fn rasterize(poly: &[[f64; 2]], w: usize, h: usize) -> Vec<bool> {
    let mut out = vec![false; w * h];
    let pts: Vec<[f64; 2]> = poly.iter().copied().filter(|p| p[0].is_finite() && p[1].is_finite()).collect();
    if pts.len() < 3 || w == 0 {
        return out;
    }
    let (lo, hi) = pts.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), p| (lo.min(p[1]), hi.max(p[1])));
    let (y0, y1) = ((lo - 0.5).floor().max(0.0) as usize, ((hi - 0.5).ceil().max(0.0) as usize).min(h.saturating_sub(1)));
    let mut xs = vec![];
    for (y, row) in out.chunks_mut(w).enumerate().take(y1 + 1).skip(y0) {
        let cy = y as f64 + 0.5;
        xs.clear();
        for k in 0..pts.len() {
            let (p, q) = (pts[k], pts[(k + 1) % pts.len()]);
            if (p[1] <= cy) != (q[1] <= cy) {
                xs.push(p[0] + (cy - p[1]) / (q[1] - p[1]) * (q[0] - p[0]));
            }
        }
        xs.sort_by(f64::total_cmp);
        for [x0, x1] in xs.as_chunks::<2>().0 {
            // Pixel centres x + 0.5 in [x0, x1).
            let a = (x0 - 0.5).ceil().max(0.0) as usize;
            let b = (x1 - 0.5).ceil().max(0.0) as usize;
            for v in row.iter_mut().take(b.min(w)).skip(a) {
                *v = true;
            }
        }
    }
    out
}

/// What a loose outline picks on a drawing's segments.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Outlined {
    /// The segments at least [`OUTLINE_SHARE`] inside, ascending.
    pub segments: Vec<u32>,
    /// The stroke's interior where no segment is (the grid's pixels).
    pub free: Vec<bool>,
}

impl Outlined {
    /// Some free pixel.
    pub fn has_free(&self) -> bool {
        self.free.iter().any(|b| *b)
    }
}

/// The region the loose outline `poly` (source pixels; `scale`: to `seg`'s grid) picks on `seg`
/// (see the module docs).
pub fn outline(seg: &Segments, poly: &[[f32; 2]], scale: [f32; 2]) -> Outlined {
    let (w, h) = (seg.w, seg.h);
    if w == 0 || seg.labels.len() != w * h {
        return Outlined::default();
    }
    let inside = rasterize(&scaled(poly, scale), w, h);
    let (mut total, mut within): (HashMap<u32, u64>, HashMap<u32, u64>) = (HashMap::new(), HashMap::new());
    for (l, i) in seg.labels.iter().zip(&inside) {
        if *l == LINE {
            continue;
        }
        *total.entry(*l).or_default() += 1;
        if *i {
            *within.entry(*l).or_default() += 1;
        }
    }
    let mut segments: Vec<u32> =
        within.iter().filter(|(l, n)| **n as f64 >= OUTLINE_SHARE * total.get(l).copied().unwrap_or(u64::MAX) as f64).map(|(l, _)| *l).collect();
    segments.sort_unstable();
    // The free part: line / unsegmented pixels inside, not within OUTLINE_SNAP of a segment left out.
    let picked: std::collections::HashSet<u32> = segments.iter().copied().collect();
    let out: Vec<bool> = seg.labels.iter().map(|l| *l != LINE && !picked.contains(l)).collect();
    let (dist, _) = crate::warp_detect::nearest(&out, w, h);
    let free = seg.labels.iter().zip(&inside).zip(&dist).map(|((l, i), d)| *i && *l == LINE && *d > OUTLINE_SNAP).collect();
    Outlined { segments, free }
}

/// `poly` (a grid's pixels) with each point moved by the field `v` there (bilinear; a point off the
/// grid keeps its place).
pub fn warped(poly: &[[f64; 2]], v: &[[f32; 2]], w: usize, h: usize) -> Vec<[f64; 2]> {
    poly.iter()
        .map(|p| match crate::pins::sample(v, w, h, *p) {
            Some(d) => [p[0] + d[0], p[1] + d[1]],
            None => *p,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A 200 × 160 cel: a background segment (0), a five-cel character (1-5: a head, a body, two
    /// arms, a hat) inside the box 60..140 × 30..130, 2 px lines between all of them.
    fn character() -> (Segments, Vec<[f32; 2]>) {
        let (w, h) = (200usize, 160usize);
        let part = |x: usize, y: usize| -> u32 {
            match (x, y) {
                (80..=119, 30..=44) => 5,
                (80..=119, 47..=74) => 1,
                (80..=119, 77..=129) => 2,
                (60..=77, 77..=110) => 3,
                (122..=139, 77..=110) => 4,
                _ if (58..=141).contains(&x) && (28..=131).contains(&y) => LINE,
                _ => 0,
            }
        };
        let mut labels = vec![LINE; w * h];
        for y in 0..h {
            for x in 0..w {
                labels[y * w + x] = part(x, y);
            }
        }
        // The lines between the background and the parts' bounding area.
        for y in 0..h {
            for x in 0..w {
                if labels[y * w + x] == 0 && ((56..=143).contains(&x) && (26..=133).contains(&y)) {
                    labels[y * w + x] = LINE;
                }
            }
        }
        let anchors = vec![[100.0, 60.0], [100.0, 100.0], [68.0, 90.0], [130.0, 90.0], [100.0, 37.0]];
        (Segments { w, h, labels, segments: vec![] }, anchors)
    }

    /// A sloppy lasso (within ± 8 px of a stroke 8 px outside the character) picks the same cels as
    /// clicking each of them.
    #[test]
    fn a_sloppy_lasso_picks_the_same_region_as_clicking_the_cels() {
        let (seg, anchors) = character();
        let seeds: Vec<crate::fix::Seed> = anchors.iter().map(|p| crate::fix::Seed { point: *p, add: true }).collect();
        let clicked = crate::fix::resolve(&seg, &seeds, [1.0, 1.0]);
        assert_eq!(clicked, vec![1, 2, 3, 4, 5]);
        // Around the box 56..144 × 22..138, wobbling ± 8 px.
        let mut poly = vec![];
        for k in 0..64 {
            let t = k as f32 / 64.0 * std::f32::consts::TAU;
            let wob = 8.0 * (5.0 * t).sin();
            let (cx, cy, rx, ry) = (100.0f32, 80.0f32, 62.0f32, 70.0f32);
            poly.push([cx + (rx + wob) * t.cos(), cy + (ry + wob) * t.sin()]);
        }
        let o = outline(&seg, &poly, [1.0, 1.0]);
        assert_eq!(o.segments, clicked);
        // The free part is the character's lines inside the stroke, never the background, and
        // keeps 6 px from the background (its border with the character's outline).
        assert!(o.has_free());
        assert!(o.free.iter().zip(&seg.labels).all(|(f, l)| !f || *l == LINE));
        assert!(o.free[46 * 200 + 100] && !o.free[27 * 200 + 100], "a line between two cels, not the outer line");
    }

    /// On a painted background without segments the stroke itself is the region.
    #[test]
    fn without_segments_the_stroke_is_the_region() {
        let (w, h) = (120usize, 90usize);
        let seg = Segments { w, h, labels: vec![LINE; w * h], segments: vec![] };
        let poly = vec![[20.0f32, 10.0], [100.0, 20.0], [90.0, 80.0], [15.0, 70.0]];
        let o = outline(&seg, &poly, [1.0, 1.0]);
        assert!(o.segments.is_empty());
        assert_eq!(o.free, rasterize(&scaled(&poly, [1.0, 1.0]), w, h));
        let n = o.free.iter().filter(|b| **b).count();
        // The quadrilateral's area by the shoelace formula: 4725 px².
        assert!((n as f64 - 4725.0).abs() < 120.0, "{n}");
        assert!(o.free[40 * w + 50] && !o.free[5 * w + 5]);
        // At half the scale the stroke covers a quarter of the pixels.
        let half = outline(&Segments { w: 60, h: 45, labels: vec![LINE; 60 * 45], segments: vec![] }, &poly, [0.5, 0.5]);
        assert!((half.free.iter().filter(|b| **b).count() as f64 - 4725.0 / 4.0).abs() < 60.0);
        assert!(outline(&seg, &poly[..2], [1.0, 1.0]).free.iter().all(|b| !b), "two points: nothing");
    }

    /// The stroke follows the flow into B.
    #[test]
    fn the_stroke_is_warped_by_the_flow() {
        let (w, h) = (40usize, 30usize);
        let v = vec![[3.0f32, -2.0]; w * h];
        let p = warped(&[[10.0, 10.0], [50.0, 10.0]], &v, w, h);
        assert_eq!(p, vec![[13.0, 8.0], [50.0, 10.0]], "off the grid: kept");
    }
}
