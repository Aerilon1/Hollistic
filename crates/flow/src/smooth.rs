//! **edge-aware smoothness** (FLOW §4.1 item 3):
//! the per-pixel weight plane [`crate::refine`] scales its smoothness term by, so the flow stays
//! piecewise smooth per cel instead of bleeding across outlines and segment borders.
//!
//! For a pixel `i` with right neighbour `r` and lower neighbour `d` (the two edges whose weight
//! `refine` takes from `i`):
//!
//! `ω(i) = exp(−k · max(line(i), line(r), line(d))) × (ε if label(i) ≠ label(r) or label(i) ≠ label(d), else 1)`
//!
//! with `line` the soft line map ([`crate::lines`], 0..1), `label` the segment labels
//! ([`crate::segments`]; line pixels are the [`crate::LINE`] label, so the edge from a fill into
//! an outline is a border too), `k` = [`SmoothOpts::line_k`] (2) and `ε` = [`SmoothOpts::border`]
//! (0.3). The plan's starting values (`k` 8, `ε` 0.05) cut flat cels off from the outlines their
//! motion comes from: on the retime bench's synthetic set they raised the Lines flow's EPE
//! 4.11 → 5.25 px; a sweep (k 0-8, ε 0.01-1) found 2 / 0.3 best (4.07 px, occlusion F1 0.254
//! vs 0.253 off) while still keeping two cels apart (`no_bleeding_across_an_outline`). Coarser pyramid levels take the **minimum** of each 2 × 2 block ([`weight_pyramid`]), so
//! a 1-2 px outline still cuts the smoothness after downsampling.
//!
//! Used by [`crate::estimate`] for both directions (the forward field on A's weights, the
//! backward on B's) when [`SmoothOpts::edge_aware`] is on: Tracking Prep ▸ Lines
//! ([`crate::FlowOpts::prepped`]). Off, nothing changes (the plane isn't made and the options are
//! not in the key).

use effectcraft_raster::Image;
use effectcraft_track::Plane;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::segments::{Cel, CelOpts};

/// Bumped by any change that moves the weights (part of [`SmoothOpts::fields`] when on).
pub const SMOOTH_VERSION: u32 = 1;

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SmoothOpts {
    /// Weigh the smoothness by lines and segment borders (off: 1 everywhere, the flow in earlier versions).
    pub edge_aware: bool,
    /// `k` of `exp(−k · line)`.
    pub line_k: f32,
    /// The weight across a segment border (`ε`).
    pub border: f32,
}

impl Default for SmoothOpts {
    fn default() -> Self {
        SmoothOpts { edge_aware: false, line_k: 2.0, border: 0.3 }
    }
}

impl SmoothOpts {
    /// Edge-aware, with the measured constants (a later step tunes them further).
    pub fn on() -> SmoothOpts {
        SmoothOpts { edge_aware: true, ..SmoothOpts::default() }
    }

    /// The cache-key fields: **none when off** (so the keys of flows without it didn't move), else
    /// every setting, the cel settings the weights are made with and [`SMOOTH_VERSION`].
    pub fn fields(&self) -> Vec<(&'static str, u64)> {
        if !self.edge_aware {
            return vec![];
        }
        vec![
            ("edgeAware", 1),
            ("lineK", self.line_k.to_bits() as u64),
            ("border", self.border.to_bits() as u64),
            ("cel", CelOpts::default().hash()),
            ("version", u64::from(SMOOTH_VERSION)),
        ]
    }
}

/// The level-0 weight plane of a `w × h` frame from its soft line map `lines` and segment labels
/// `labels` (see the module docs). Inputs of another length give ones (no edge information).
pub fn smooth_weight(lines: &[f32], labels: &[u32], w: usize, h: usize, opts: &SmoothOpts) -> Plane {
    let mut p = Plane::new(w, h, 1);
    let n = w * h;
    if lines.len() != n || labels.len() != n {
        p.data.fill(1.0);
        return p;
    }
    let k = if opts.line_k.is_finite() { opts.line_k.max(0.0) } else { 0.0 };
    let eps = if opts.border.is_finite() { opts.border.clamp(0.0, 1.0) } else { 1.0 };
    let clean = |v: f32| if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 };
    p.data = (0..n)
        .into_par_iter()
        .map(|i| {
            let (x, y) = (i % w, i / w);
            let mut line = clean(lines[i]);
            let mut border = false;
            if x + 1 < w {
                line = line.max(clean(lines[i + 1]));
                border |= labels[i + 1] != labels[i];
            }
            if y + 1 < h {
                line = line.max(clean(lines[i + w]));
                border |= labels[i + w] != labels[i];
            }
            (-k * line).exp() * if border { eps } else { 1.0 }
        })
        .collect();
    p
}

/// The weight plane of a frame's cel ([`crate::cel`] at the frame's size).
pub fn cel_weight(c: &Cel, opts: &SmoothOpts) -> Plane {
    smooth_weight(&c.lines.soft, &c.segments.labels, c.lines.w, c.lines.h, opts)
}

/// The weight plane of `img` (its cel with [`CelOpts::default`]).
pub fn frame_weight(img: &Image, opts: &SmoothOpts) -> Plane {
    cel_weight(&crate::segments::cel(img, &CelOpts::default()), opts)
}

/// `base` brought to every size of `sizes` (finest first, each about half the one before, as
/// [`crate::Pyramid::sizes`]): a level's pixel takes the **minimum** of the 2 × 2 block of the
/// level above (edges clamped). A first size other than `base`'s gives an empty list.
pub fn weight_pyramid(base: Plane, sizes: &[(usize, usize)]) -> Vec<Plane> {
    let Some(&first) = sizes.first() else { return vec![] };
    if first != (base.w, base.h) || base.data.len() != base.w * base.h {
        return vec![];
    }
    let mut out = vec![base];
    for &(cw, ch) in &sizes[1..] {
        let Some(prev) = out.last() else { break };
        let (pw, ph) = (prev.w, prev.h);
        if pw == 0 || ph == 0 {
            break;
        }
        let data: Vec<f32> = (0..cw * ch)
            .into_par_iter()
            .map(|i| {
                let (x, y) = (i % cw, i / cw);
                let (x0, y0) = ((2 * x).min(pw - 1), (2 * y).min(ph - 1));
                let (x1, y1) = ((2 * x + 1).min(pw - 1), (2 * y + 1).min(ph - 1));
                prev.data[y0 * pw + x0].min(prev.data[y0 * pw + x1]).min(prev.data[y1 * pw + x0]).min(prev.data[y1 * pw + x1])
            })
            .collect();
        out.push(Plane { w: cw, h: ch, ch: 1, data });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn borders_and_lines_cut_the_weight() {
        let (w, h) = (6usize, 3usize);
        // Labels: 0 0 L L 1 1 per row; the line pixels have strength 1.
        let labels: Vec<u32> = (0..w * h).map(|i| [0, 0, crate::LINE, crate::LINE, 1, 1][i % w]).collect();
        let lines: Vec<f32> = (0..w * h).map(|i| if (2..4).contains(&(i % w)) { 1.0 } else { 0.0 }).collect();
        let o = SmoothOpts::on();
        let p = smooth_weight(&lines, &labels, w, h, &o);
        // Row 0: inside segment 0, the border into the line, inside the line, out of it, inside 1.
        let r = &p.data[..w];
        let line = (-o.line_k).exp();
        assert_eq!(r[0], 1.0);
        assert!((r[1] - o.border * line).abs() < 1e-7, "{}", r[1]);
        assert!((r[2] - line).abs() < 1e-7);
        assert!((r[3] - o.border * line).abs() < 1e-7);
        assert_eq!(r[4], 1.0);
        assert_eq!(r[5], 1.0);
        // Malformed input: ones.
        assert!(smooth_weight(&[0.0], &labels, w, h, &o).data.iter().all(|v| *v == 1.0));
        // Off adds nothing to the key; on, every setting is in it.
        assert!(SmoothOpts::default().fields().is_empty());
        let mut a = SmoothOpts::on();
        a.line_k = 4.0;
        let mut b = SmoothOpts::on();
        b.border = 0.1;
        assert_ne!(a.fields(), SmoothOpts::on().fields());
        assert_ne!(b.fields(), SmoothOpts::on().fields());
    }

    /// A one-pixel outline survives every level of the pyramid (minimum pooling).
    #[test]
    fn thin_lines_survive_downsampling() {
        let (w, h) = (64usize, 40usize);
        let mut base = Plane::new(w, h, 1);
        base.data.fill(1.0);
        for y in 0..h {
            base.data[y * w + 37] = 0.01;
        }
        let sizes = [(64, 40), (32, 20), (16, 10), (8, 5)];
        let pyr = weight_pyramid(base, &sizes);
        assert_eq!(pyr.len(), 4);
        for (l, p) in pyr.iter().enumerate() {
            assert_eq!((p.w, p.h), sizes[l]);
            let x = 37 >> l;
            assert!((0..p.h).all(|y| p.data[y * p.w + x] == 0.01), "level {l}");
            assert!(p.data.iter().filter(|v| **v == 1.0).count() >= p.w * p.h - 2 * p.h);
        }
        assert!(weight_pyramid(Plane::new(3, 3, 1), &sizes).is_empty());
    }

    /// Two textured cels sliding in opposite directions (left down, right up) on either side of
    /// a 2 px outline: with the edge-aware weights each side's flow stays on its own motion up to
    /// the line (each adjacent column's mean error ≤ 0.3 px; measured 0.15); without them it bleeds
    /// across (1.24 px).
    #[test]
    fn no_bleeding_across_an_outline() {
        use crate::tests_support::{grey, texture};
        use crate::{FlowOpts, Prep, estimate};
        let (w, h) = (160u32, 112u32);
        let (lx, d) = (78.0, 2.0);
        let bright = |v: f32| 0.55 + 0.4 * v;
        let t2 = |x: f64, y: f64| texture(x * 1.3 + 700.0, y * 0.9 + 300.0);
        let scene = |dy: f64| {
            grey(w, h, move |x, y| {
                if x < lx {
                    bright(texture(x, y - dy))
                } else if x < lx + 2.0 {
                    0.05
                } else {
                    bright(t2(x, y + dy))
                }
            })
        };
        let (a, b) = (scene(0.0), scene(d));
        // The worst column mean of the two columns on each side of the line (rows away from the
        // frame's top and bottom).
        let err = |o: &FlowOpts| {
            let f = estimate(&a, &b, o).unwrap();
            let mut worst = 0.0f32;
            for (x, want) in [(76usize, d as f32), (77, d as f32), (80, -d as f32), (81, -d as f32)] {
                let rows = 16..(h as usize - 16);
                let n = rows.len() as f32;
                let s: f32 = rows.map(|y| f.fw[y * w as usize + x]).map(|v| v[0].hypot(v[1] - want)).sum();
                worst = worst.max(s / n);
            }
            worst
        };
        let on = FlowOpts::prepped(Prep::Lines);
        let off = FlowOpts { smooth: SmoothOpts::default(), ..on };
        let (e_on, e_off) = (err(&on), err(&off));
        assert!(e_on <= 0.3, "edge-aware: {e_on} px (plain {e_off})");
        assert!(e_off > 0.5, "plain {e_off} px: the scene must show the bleeding");
    }
}
