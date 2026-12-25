//! Cel Synth's **palette snap** (FLOW §4.2 item 4):
//! flat areas of an in-between snap back to the drawings' own colours instead of staying the
//! in-between colours a misaligned blend makes ("colour mush").
//!
//! - **Palettes** ([`palettes`]): per [`TILE`] × [`TILE`] tile of the output, at most [`SLOTS`]
//!   colours from both drawings: the quantiser ([`crate::quantize`]) on each drawing, the tile's
//!   pixels counted by palette index (A's indices, then B's), the counted colours merged in that
//!   fixed order (a colour within ΔE76 [`MERGE_DE`] of a kept one adds to it), and the [`SLOTS`]
//!   most populous kept (ties to the earlier).
//! - **Snap** ([`snap`]): an output pixel `x` (straight colour `c`) is snapped to the tile's
//!   colour `P` nearest to it when
//!   1. `ΔE(c, P) ≤ tol` (Palette Snap; 0: nothing changes),
//!   2. the drawings are **flat** where it comes from (by the drawings' palette): the
//!      3 × 3 of A's quantisation around `x − t·fw(x)` is one palette index, **or** the 3 × 3 of
//!      B's around `x + (1 − t)·fw(x)` is (the backward positions Motion Weighted gathers from;
//!      nearest pixel; edges repeated). Each sample then sits inside one flat region of its
//!      drawing, even a pixel from a colour boundary, where colour mush forms (the 5 × 5 luma
//!      variance of both, below 6 levels², failed there: one window straddled the boundary), and
//!   3. the snap moves it **toward what the drawings show there**: `P` is nearer to A's or B's
//!      colour at those positions (bilinear) than `c` is, by a margin (`min ΔE²(P, ·) +`
//!      [`SNAP_MARGIN`] `< min ΔE²(c, ·)`). A correctly synthesised soft gradient is already what
//!      the drawings show, so it is never banded into the palette; a blend of two flat colours is
//!      not, so it goes back to one of them. (The margin keeps GPU and CPU rounding from deciding.)
//!
//!   Gradients and textures (above the gate) are left alone; with the line layer on, the outlines
//!   are drawn after the snap, over it.
//!
//! The same per-pixel arithmetic runs on the GPU (`ofl_palette_build`, `ofl_palette_snap`).

use effectcraft_raster::Image;
use rayon::prelude::*;

use crate::quantize::{QuantOpts, Quantized, de2, lab, quantize};

/// Bumped by any change that moves snapped pixels (part of `synth::cel_synth_identity`).
/// 2: the flatness gate by the drawings' palette indices.
pub const PALETTE_VERSION: u32 = 2;

/// The tile side (px of the synthesis).
pub const TILE: usize = 32;

/// Colours per tile.
pub const SLOTS: usize = 8;

/// Counted colours this close (ΔE76) merge.
pub const MERGE_DE: f32 = 4.0;

/// The snap must bring a pixel this much (ΔE²) nearer to what the drawings show.
pub const SNAP_MARGIN: f32 = 1.0;

/// The most palette entries one drawing has (`QuantOpts::max_colours`' ceiling).
pub const MAX_ENTRIES: usize = 64;

/// One tile's palette colour: Lab and straight RGB.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Colour {
    pub lab: [f32; 3],
    pub rgb: [f32; 3],
}

/// The tiles' palettes of a pair at the synthesis size.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Palettes {
    pub w: usize,
    pub h: usize,
    /// Tiles across and down.
    pub tw: usize,
    pub th: usize,
    /// Per tile its colours (most populous first).
    pub tiles: Vec<Vec<Colour>>,
}

/// One drawing's quantisation at the synthesis size (the quantiser, default options).
pub fn quantized(img: &Image) -> Quantized {
    quantize(img, &QuantOpts::default())
}

/// The per-tile palettes of two drawings' quantisations of one size (see the module docs);
/// another size: no palettes.
pub fn palettes(qa: &Quantized, qb: &Quantized) -> Palettes {
    let (w, h) = (qa.w, qa.h);
    let (tw, th) = (w.div_ceil(TILE), h.div_ceil(TILE));
    if (qb.w, qb.h) != (w, h) || qa.index.len() != w * h || qb.index.len() != w * h {
        return Palettes { w, h, tw, th, tiles: vec![vec![]; tw * th] };
    }
    let tiles = (0..tw * th)
        .into_par_iter()
        .map(|t| {
            let (x0, y0) = (t % tw * TILE, t / tw * TILE);
            let mut hist = [0u32; 2 * MAX_ENTRIES];
            for y in y0..(y0 + TILE).min(h) {
                for x in x0..(x0 + TILE).min(w) {
                    let i = y * w + x;
                    let (ia, ib) = (qa.index[i] as usize, qb.index[i] as usize);
                    if ia < qa.lab.len().min(MAX_ENTRIES) {
                        hist[ia] += 1;
                    }
                    if ib < qb.lab.len().min(MAX_ENTRIES) {
                        hist[MAX_ENTRIES + ib] += 1;
                    }
                }
            }
            tile_palette(&hist, qa, qb)
        })
        .collect();
    Palettes { w, h, tw, th, tiles }
}

/// One tile's palette from its counts (`hist[k]`: A's entry `k`, then B's entry `k −`
/// [`MAX_ENTRIES`]): the fixed-order merge, then the [`SLOTS`] most populous.
fn tile_palette(hist: &[u32; 2 * MAX_ENTRIES], qa: &Quantized, qb: &Quantized) -> Vec<Colour> {
    let mut clusters: Vec<(Colour, u32)> = vec![];
    for (k, &n) in hist.iter().enumerate() {
        if n == 0 {
            continue;
        }
        let (q, e) = if k < MAX_ENTRIES { (qa, k) } else { (qb, k - MAX_ENTRIES) };
        let (Some(l), Some(c)) = (q.lab.get(e), q.rgb.get(e)) else { continue };
        match clusters.iter_mut().find(|(c, _)| de2(c.lab, *l) <= MERGE_DE * MERGE_DE) {
            Some((_, m)) => *m += n,
            None => clusters.push((Colour { lab: *l, rgb: *c }, n)),
        }
    }
    let mut out = Vec::with_capacity(SLOTS);
    for _ in 0..SLOTS {
        let mut best: Option<usize> = None;
        for (i, (_, n)) in clusters.iter().enumerate() {
            if *n > 0 && best.is_none_or(|b| *n > clusters[b].1) {
                best = Some(i);
            }
        }
        let Some(b) = best else { break };
        out.push(clusters[b].0);
        clusters[b].1 = 0;
    }
    out
}

/// Straight colour of a premultiplied pixel, clamped to 0..1 (alpha ≤ 0 or non-finite: black).
#[inline]
pub fn straight(p: [f32; 4]) -> [f32; 3] {
    if !p[3].is_finite() || p[3] <= 0.0 {
        return [0.0; 3];
    }
    std::array::from_fn(|k| {
        let v = p[k] / p[3];
        if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 }
    })
}

/// The flatness gate of one drawing: the 3 × 3 of its quantisation `q` around pixel
/// `(x, y)` (edges repeated) is one palette index. A quantisation of another size: not flat.
pub fn one_index(q: &Quantized, x: i64, y: i64) -> bool {
    let (w, h) = (q.w as i64, q.h as i64);
    if w == 0 || h == 0 || q.index.len() != q.w * q.h {
        return false;
    }
    let at = |xx: i64, yy: i64| q.index[(yy.clamp(0, h - 1) * w + xx.clamp(0, w - 1)) as usize];
    let first = at(x, y);
    (-1i64..=1).all(|dy| (-1i64..=1).all(|dx| at(x + dx, y + dy) == first))
}

/// The pixel of a `w × h` grid that continuous position `(px, py)` falls in (clamped).
#[inline]
pub fn cell(px: f32, py: f32, w: usize, h: usize) -> (i64, i64) {
    let c = |v: f32, n: usize| if v.is_finite() { (v.floor() as i64).clamp(0, n as i64 - 1) } else { 0 };
    (c(px, w), c(py, h))
}

/// The snapped value of output pixel `i` (premultiplied `px`) at `t` (see the module docs), or
/// `None` to leave it. `fw` is the forward field at the output's size; `q` the drawings'
/// quantisations (A's, B's; the flatness gate).
#[allow(clippy::too_many_arguments)] // `q`
pub fn snap_pixel(
    px: [f32; 4],
    i: usize,
    a: &Image,
    b: &Image,
    q: (&Quantized, &Quantized),
    fw: &[[f32; 2]],
    t: f32,
    pal: &Palettes,
    tol: f32,
) -> Option<[f32; 4]> {
    let (w, h) = (a.width as usize, a.height as usize);
    let alpha = px[3];
    if !(alpha.is_finite() && alpha > 1e-6) || tol <= 0.0 || !tol.is_finite() {
        return None;
    }
    let (x, y) = (i % w, i / w);
    let colours = pal.tiles.get((y / TILE) * pal.tw + x / TILE)?;
    let c = lab(straight(px));
    let mut best: Option<(f32, &Colour)> = None;
    for p in colours {
        let d = de2(c, p.lab);
        if best.is_none_or(|(bd, _)| d < bd) {
            best = Some((d, p));
        }
    }
    let (d, p) = best?;
    if d > tol * tol {
        return None;
    }
    let v = *fw.get(i)?;
    let (cx, cy) = (x as f32 + 0.5, y as f32 + 0.5);
    let (pax, pay) = (cx - t * v[0], cy - t * v[1]);
    let (pbx, pby) = (cx + (1.0 - t) * v[0], cy + (1.0 - t) * v[1]);
    let (ax, ay) = cell(pax, pay, w, h);
    let (bx, by) = cell(pbx, pby, w, h);
    if !one_index(q.0, ax, ay) && !one_index(q.1, bx, by) {
        return None;
    }
    let finite = |v: f32| if v.is_finite() { f64::from(v) } else { 0.0 };
    let la = lab(straight(a.sample_bilinear_clamped(finite(pax), finite(pay))));
    let lb = lab(straight(b.sample_bilinear_clamped(finite(pbx), finite(pby))));
    let d_out = de2(c, la).min(de2(c, lb));
    let d_p = de2(p.lab, la).min(de2(p.lab, lb));
    (d_p + SNAP_MARGIN < d_out).then(|| [p.rgb[0] * alpha, p.rgb[1] * alpha, p.rgb[2] * alpha, alpha])
}

/// Snap `out` (the in-between `t` of `a` → `b`, one size, with the forward field `fw` at that
/// size) to `pal` within ΔE `tol`, in place, `q` the drawings' quantisations at that size (A's,
/// B's). Malformed input or `tol ≤ 0`: unchanged.
#[allow(clippy::too_many_arguments)] // `q`
pub fn snap(out: &mut Image, a: &Image, b: &Image, q: (&Quantized, &Quantized), fw: &[[f32; 2]], t: f32, pal: &Palettes, tol: f32) {
    let n = out.data.len();
    if tol <= 0.0 || !tol.is_finite() || a.data.len() != n || b.data.len() != n || fw.len() != n || (pal.w, pal.h) != (a.width as usize, a.height as usize) {
        return;
    }
    let snapped: Vec<Option<[f32; 4]>> = out.data.par_iter().enumerate().map(|(i, px)| snap_pixel(*px, i, a, b, q, fw, t, pal, tol)).collect();
    for (px, s) in out.data.iter_mut().zip(snapped) {
        if let Some(s) = s {
            *px = s;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flat(w: u32, h: u32, f: impl Fn(f64, f64) -> [f32; 3]) -> Image {
        let mut img = Image::new(w, h);
        for y in 0..h {
            for x in 0..w {
                let c = f(x as f64 + 0.5, y as f64 + 0.5);
                img.set(x, y, [c[0], c[1], c[2], 1.0]);
            }
        }
        img
    }

    const RED: [f32; 3] = [200.0 / 255.0, 40.0 / 255.0, 30.0 / 255.0];
    const SKY: [f32; 3] = [90.0 / 255.0, 150.0 / 255.0, 230.0 / 255.0];

    /// Two flat colours split at x = 40 (A) / 44 (B): a pixel mixed 90 / 10 of them (ΔE 13.7) snaps back to
    /// exactly the nearer colour.
    #[test]
    fn a_mushy_fill_snaps_back_exactly() {
        let (w, h) = (96u32, 64u32);
        let a = flat(w, h, |x, _| if x < 40.0 { RED } else { SKY });
        let b = flat(w, h, |x, _| if x < 44.0 { RED } else { SKY });
        let (qa, qb) = (quantized(&a), quantized(&b));
        let pal = palettes(&qa, &qb);
        assert!(pal.tiles[0].len() == 1 && pal.tiles[1].len() == 2, "{:?}", pal.tiles.iter().map(Vec::len).collect::<Vec<_>>());
        let mush: [f32; 3] = std::array::from_fn(|k| 0.9 * RED[k] + 0.1 * SKY[k]);
        let mut out = flat(w, h, |x, _| if x < 40.0 { RED } else { SKY });
        // A band of mush deep inside the red (the drawings are flat there).
        for y in 20..40usize {
            for x in 20..30usize {
                out.data[y * w as usize + x] = [mush[0], mush[1], mush[2], 1.0];
            }
        }
        let before = out.clone();
        let fw = vec![[0.0f32; 2]; (w * h) as usize];
        snap(&mut out, &a, &b, (&qa, &qb), &fw, 0.5, &pal, 20.0);
        for y in 20..40usize {
            for x in 20..30usize {
                let p = out.data[y * w as usize + x];
                assert!((0..3).all(|k| (p[k] - RED[k]).abs() < 1e-6) && p[3] == 1.0, "{p:?}");
            }
        }
        // Everything else was already a drawing's colour: unchanged.
        let changed = out.data.iter().zip(&before.data).filter(|(x, y)| x != y).count();
        assert_eq!(changed, 200);
        // A tolerance of 0 (or below the mush's distance) changes nothing.
        let mut z = before.clone();
        snap(&mut z, &a, &b, (&qa, &qb), &fw, 0.5, &pal, 0.0);
        assert_eq!(z, before);
        let mut small = before.clone();
        snap(&mut small, &a, &b, (&qa, &qb), &fw, 0.5, &pal, 2.0);
        assert_eq!(small, before);
    }

    /// The gate (the 5 × 5 luma variance of both drawings below 6 levels²), for the comparison.
    fn old_gate(img: &Image, x: i64, y: i64) -> bool {
        let (w, h) = (img.width as i64, img.height as i64);
        let (mut s, mut s2) = (0.0f32, 0.0f32);
        for dy in -2i64..=2 {
            for dx in -2i64..=2 {
                let (xx, yy) = ((x + dx).clamp(0, w - 1), (y + dy).clamp(0, h - 1));
                let c = straight(img.data[(yy * w + xx) as usize]);
                let l = (0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]) * 255.0;
                s += l;
                s2 += l * l;
            }
        }
        let m = s / 25.0;
        (s2 / 25.0 - m * m).max(0.0) < 6.0
    }

    /// Two flat colours split at x = 40 (A) / 44 (B), the output's mush within 2 px of
    /// A's boundary (x 38-41): the palette gate snaps it back to the nearer colour (each pixel sits
    /// in one flat region of at least one drawing), where the luma-variance gate left it (A's
    /// 5 × 5 straddles the boundary).
    #[test]
    fn a_mushy_band_next_to_a_boundary_snaps() {
        let (w, h) = (96u32, 64u32);
        let a = flat(w, h, |x, _| if x < 40.0 { RED } else { SKY });
        let b = flat(w, h, |x, _| if x < 44.0 { RED } else { SKY });
        let (qa, qb) = (quantized(&a), quantized(&b));
        let pal = palettes(&qa, &qb);
        let mush: [f32; 3] = std::array::from_fn(|k| 0.9 * RED[k] + 0.1 * SKY[k]);
        let mut out = flat(w, h, |x, _| if x < 42.0 { RED } else { SKY });
        let band = |f: &mut dyn FnMut(usize, usize)| {
            for y in 20..40usize {
                for x in 38..42usize {
                    f(x, y);
                }
            }
        };
        band(&mut |x, y| out.data[y * w as usize + x] = [mush[0], mush[1], mush[2], 1.0]);
        band(&mut |x, y| assert!(!old_gate(&a, x as i64, y as i64) || !old_gate(&b, x as i64, y as i64), "1270's gate fails at ({x}, {y})"));
        let fw = vec![[0.0f32; 2]; (w * h) as usize];
        snap(&mut out, &a, &b, (&qa, &qb), &fw, 0.5, &pal, 15.0);
        band(&mut |x, y| {
            let p = out.data[y * w as usize + x];
            assert!((0..3).all(|k| (p[k] - RED[k]).abs() < 1e-6), "({x}, {y}) {p:?}");
        });
        assert!(one_index(&qa, 38, 30) && !one_index(&qa, 39, 30) && one_index(&qb, 39, 30));
    }

    /// A correctly moved grain texture (8.5 levels peak to peak over a flat colour,
    /// the field right) is untouched: the quantiser's median merges the grain into one index, so
    /// the gate passes, and the guard holds (the output already is what the drawings show).
    #[test]
    fn a_moved_grain_is_untouched() {
        let (w, h) = (96u32, 64u32);
        let grain = |x: f64, y: f64| {
            let mut v = ((x - 0.5) as i64 as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ ((y - 0.5) as u64).wrapping_mul(0xc2b2_ae3d_27d4_eb4f);
            v ^= v >> 29;
            v = v.wrapping_mul(0xbf58_476d_1ce4_e5b9);
            v ^= v >> 32;
            ((v % 1024) as f32 / 1023.0 - 0.5) * 8.5 / 255.0
        };
        let draw = |dx: f64| flat(w, h, move |x, y| SKY.map(|c| c + grain(x - dx, y)));
        let (a, b, out) = (draw(0.0), draw(4.0), draw(2.0));
        let (qa, qb) = (quantized(&a), quantized(&b));
        assert!(one_index(&qa, 30, 30), "the grain is one index");
        let pal = palettes(&qa, &qb);
        let fw = vec![[4.0f32, 0.0]; (w * h) as usize];
        for tol in [6.0f32, 12.0, 20.0] {
            let mut o = out.clone();
            snap(&mut o, &a, &b, (&qa, &qb), &fw, 0.5, &pal, tol);
            assert_eq!(o, out, "tol {tol}");
        }
    }

    /// A soft gradient that the in-between reproduces is left alone even with a wide tolerance.
    #[test]
    fn a_soft_gradient_is_untouched() {
        let (w, h) = (128u32, 64u32);
        let g = |x: f64, _: f64| {
            let v = (0.3 + 0.4 * x / 128.0) as f32;
            [v, v * 0.9, v * 0.8]
        };
        let (a, b) = (flat(w, h, g), flat(w, h, g));
        let (qa, qb) = (quantized(&a), quantized(&b));
        let pal = palettes(&qa, &qb);
        let mut out = a.clone();
        let fw = vec![[0.0f32; 2]; (w * h) as usize];
        snap(&mut out, &a, &b, (&qa, &qb), &fw, 0.4, &pal, 20.0);
        assert_eq!(out, a);
    }
}
