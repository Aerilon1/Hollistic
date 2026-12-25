//! Variational refinement of a DIS field, per pyramid level (FLOW §4.1 item 3; the DIS paper
//! §3.3, after Brox et al. 2004 and the normalised data terms of Zimmer et al. 2011).
//!
//! The energy of an increment `d = (du, dv)` on the current field `u` is
//!
//! `Σ δ·ψ(β₀ (I_z + I_x du + I_y dv)²) + γ·ψ(β_x (I_xz + I_xx du + I_xy dv)² + β_y (I_yz + I_xy du + I_yy dv)²)`
//! `+ α·ω(x)·ψ(|∇(u + du)|² + |∇(v + dv)|²)`
//!
//! with the Charbonnier penalty `ψ(s²) = √(s² + ε²)` (ε² = 0.001), brightness constancy (`I_z` =
//! warped B − A, intensities in 8-bit units), gradient constancy, each data term normalised by its
//! own gradient magnitude (`β = 1 / (|∇|² + ζ²)`, ζ² = 0.1), and the per-pixel smoothness weight
//! `ω` (1 everywhere today; a later step lowers it across lines and segment borders). Pixels whose
//! warped position leaves the frame keep only the smoothness term.
//!
//! `outer` fixed-point iterations recompute the penalties' derivatives; each runs `inner` red-black
//! SOR sweeps (relaxation `omega`): the red pixels (`x + y` even) update from the black ones, then
//! the black from the red. A sweep reads only the other colour, so the result does not depend on
//! thread order (and maps 1:1 onto GPU passes).

use effectcraft_track::Plane;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::dis::MAX_CH;
use crate::pyramid::Level;

/// Charbonnier ε².
const EPS2: f32 = 0.001;
/// Data-term normalisation ζ² (8-bit units).
const ZETA2: f32 = 0.1;
/// Intensity scale: structure images are 0..1, the constants are for 8-bit levels.
const SCALE: f32 = 255.0;

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct RefineOpts {
    /// Smoothness weight.
    pub alpha: f32,
    /// Gradient-constancy weight.
    pub gamma: f32,
    /// Brightness-constancy weight.
    pub delta: f32,
    /// Fixed-point iterations.
    pub outer: usize,
    /// Red-black SOR sweeps per fixed-point iteration.
    pub inner: usize,
    /// SOR relaxation.
    pub omega: f32,
}

impl Default for RefineOpts {
    /// Starting values (a later step tunes them).
    fn default() -> Self {
        RefineOpts { alpha: 48.0, gamma: 10.0, delta: 5.0, outer: 5, inner: 5, omega: 1.6 }
    }
}

impl RefineOpts {
    /// Every field in declaration order (the cache-key contract).
    pub fn fields(&self) -> [(&'static str, u64); 6] {
        [
            ("alpha", self.alpha.to_bits() as u64),
            ("gamma", self.gamma.to_bits() as u64),
            ("delta", self.delta.to_bits() as u64),
            ("outer", self.outer as u64),
            ("inner", self.inner as u64),
            ("omega", self.omega.to_bits() as u64),
        ]
    }
}

/// The linearised data terms of one pixel and channel (8-bit units).
#[derive(Clone, Copy, Default)]
struct Data {
    iz: f32,
    ix: f32,
    iy: f32,
    ixz: f32,
    iyz: f32,
    ixx: f32,
    ixy: f32,
    iyy: f32,
    b0: f32,
    bx: f32,
    by: f32,
    /// The channel's weight (0 = no data here).
    wc: f32,
}

/// Second derivatives of a level's gradients: `(gxx, gxy, gyy)`.
fn second(level: &Level) -> (Plane, Plane, Plane) {
    let (gxx, gxy) = level.gx.gradients();
    let (_, gyy) = level.gy.gradients();
    (gxx, gxy, gyy)
}

#[inline]
fn sample_ch(pl: &Plane, x: f64, y: f64, out: &mut [f32; MAX_CH]) {
    let ch = pl.ch.min(MAX_CH);
    pl.sample(x, y, &mut out[..ch]);
}

/// Refine `field` (A → B on this level's grid) in place. `weight` scales the smoothness per pixel
/// (`None` = 1); a malformed input leaves the field unchanged.
pub fn refine(a: &Level, b: &Level, field: &mut [[f32; 2]], opts: &RefineOpts, weights: &[f32], weight: Option<&Plane>) {
    refine_guided(a, b, field, opts, weights, weight, None);
}

/// [`refine`] with the level's guide terms (`crate::guides`: each pixel's
/// `[Σ λw, Σ λw·dx, Σ λw·dy]` adds `Σ λw·|u + du − d|²` to its energy). `None`, or terms of
/// another size: exactly [`refine`].
pub fn refine_guided(
    a: &Level,
    b: &Level,
    field: &mut [[f32; 2]],
    opts: &RefineOpts,
    weights: &[f32],
    weight: Option<&Plane>,
    guides: Option<&crate::guides::LevelGuides>,
) {
    let (w, h, ch) = (a.w(), a.h(), a.img.ch);
    let guides = guides.filter(|g| g.terms.len() == w * h);
    let n = w * h;
    if (b.w(), b.h(), b.img.ch) != (w, h, ch) || ch == 0 || ch > MAX_CH || field.len() != n || n == 0 {
        return;
    }
    if weight.is_some_and(|p| p.w != w || p.h != h || p.data.len() != n * p.ch.max(1)) {
        return;
    }
    let mut wts = [0.0f32; MAX_CH];
    for (c, v) in wts.iter_mut().enumerate().take(ch) {
        *v = weights.get(c).copied().unwrap_or(0.0).max(0.0);
    }
    let (bxx, bxy, byy) = second(b);
    // The data terms at the current field (fixed during this call).
    let data: Vec<[Data; MAX_CH]> = (0..n)
        .into_par_iter()
        .map(|i| {
            let mut d = [Data::default(); MAX_CH];
            let (x, y) = ((i % w) as f64 + 0.5, (i / w) as f64 + 0.5);
            let (qx, qy) = (x + field[i][0] as f64, y + field[i][1] as f64);
            if !(0.0..w as f64).contains(&qx) || !(0.0..h as f64).contains(&qy) {
                // Out of the frame: no data (the weights below stay 0).
                return d;
            }
            let mut s = [[0.0f32; MAX_CH]; 6];
            sample_ch(&b.img, qx, qy, &mut s[0]);
            sample_ch(&b.gx, qx, qy, &mut s[1]);
            sample_ch(&b.gy, qx, qy, &mut s[2]);
            sample_ch(&bxx, qx, qy, &mut s[3]);
            sample_ch(&bxy, qx, qy, &mut s[4]);
            sample_ch(&byy, qx, qy, &mut s[5]);
            let mw = a.data_weight(i); // A layer's matte (1 without one)
            for c in 0..ch {
                let k = i * ch + c;
                let (i0, i0x, i0y) = (a.img.data[k], a.gx.data[k], a.gy.data[k]);
                let ix = 0.5 * (s[1][c] + i0x) * SCALE;
                let iy = 0.5 * (s[2][c] + i0y) * SCALE;
                let (ixx, ixy, iyy) = (s[3][c] * SCALE, s[4][c] * SCALE, s[5][c] * SCALE);
                d[c] = Data {
                    iz: (s[0][c] - i0) * SCALE,
                    ix,
                    iy,
                    ixz: (s[1][c] - i0x) * SCALE,
                    iyz: (s[2][c] - i0y) * SCALE,
                    ixx,
                    ixy,
                    iyy,
                    b0: 1.0 / (ix * ix + iy * iy + ZETA2),
                    bx: 1.0 / (ixx * ixx + ixy * ixy + ZETA2),
                    by: 1.0 / (ixy * ixy + iyy * iyy + ZETA2),
                    wc: if a.mask.is_some() { wts[c] * mw } else { wts[c] },
                };
            }
            d
        })
        .collect();
    let omega_at = |i: usize| weight.map_or(1.0, |p| p.data[i * p.ch.max(1)].max(0.0));
    let mut du = vec![[0.0f32; 2]; n];
    for _ in 0..opts.outer {
        // Penalty derivatives at the current increment: per-pixel system A·d = b, and the
        // smoothness weight of the edges to the right and down.
        let sys: Vec<([f32; 3], [f32; 2], f32)> = (0..n)
            .into_par_iter()
            .map(|i| {
                let (x, y) = (i % w, i / w);
                let d = du[i];
                let (mut a11, mut a12, mut a22, mut b1, mut b2) = (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32);
                for t in data[i].iter().take(ch) {
                    if t.wc <= 0.0 {
                        continue;
                    }
                    let r = t.iz + t.ix * d[0] + t.iy * d[1];
                    let pd = t.wc * opts.delta / (2.0 * (t.b0 * r * r + EPS2).sqrt());
                    let rx = t.ixz + t.ixx * d[0] + t.ixy * d[1];
                    let ry = t.iyz + t.ixy * d[0] + t.iyy * d[1];
                    let pg = t.wc * opts.gamma / (2.0 * (t.bx * rx * rx + t.by * ry * ry + EPS2).sqrt());
                    a11 += pd * t.b0 * t.ix * t.ix + pg * (t.bx * t.ixx * t.ixx + t.by * t.ixy * t.ixy);
                    a12 += pd * t.b0 * t.ix * t.iy + pg * (t.bx * t.ixx * t.ixy + t.by * t.ixy * t.iyy);
                    a22 += pd * t.b0 * t.iy * t.iy + pg * (t.bx * t.ixy * t.ixy + t.by * t.iyy * t.iyy);
                    b1 -= pd * t.b0 * t.ix * t.iz + pg * (t.bx * t.ixx * t.ixz + t.by * t.ixy * t.iyz);
                    b2 -= pd * t.b0 * t.iy * t.iz + pg * (t.bx * t.ixy * t.ixz + t.by * t.iyy * t.iyz);
                }
                // The guide term (quadratic, on the full field u + du).
                if let Some(t) = guides.map(|g| g.terms[i]).filter(|t| t[0] > 0.0) {
                    a11 += t[0];
                    a22 += t[0];
                    b1 += t[1] - t[0] * field[i][0];
                    b2 += t[2] - t[0] * field[i][1];
                }
                // Smoothness on the full field u + du (forward differences, 0 at the far edges).
                let full = |j: usize, k: usize| field[j][k] + du[j][k];
                let (mut gx2, mut gy2) = (0.0f32, 0.0f32);
                if x + 1 < w {
                    gx2 = (full(i + 1, 0) - full(i, 0)).powi(2) + (full(i + 1, 1) - full(i, 1)).powi(2);
                }
                if y + 1 < h {
                    gy2 = (full(i + w, 0) - full(i, 0)).powi(2) + (full(i + w, 1) - full(i, 1)).powi(2);
                }
                let ps = opts.alpha / (2.0 * (gx2 + gy2 + EPS2).sqrt()) * omega_at(i);
                ([a11, a12, a22], [b1, b2], ps)
            })
            .collect();
        for _ in 0..opts.inner {
            for colour in 0..2 {
                let upd: Vec<[f32; 2]> = (0..n)
                    .into_par_iter()
                    .filter(|i| (i % w + i / w) % 2 == colour)
                    .map(|i| {
                        let (x, y) = (i % w, i / w);
                        let ([a11, a12, a22], [b1, b2], ps) = sys[i];
                        // Neighbours: (index, edge weight).
                        let mut nb = [(0usize, 0.0f32); 4];
                        let mut m = 0;
                        if x > 0 {
                            nb[m] = (i - 1, sys[i - 1].2);
                            m += 1;
                        }
                        if x + 1 < w {
                            nb[m] = (i + 1, ps);
                            m += 1;
                        }
                        if y > 0 {
                            nb[m] = (i - w, sys[i - w].2);
                            m += 1;
                        }
                        if y + 1 < h {
                            nb[m] = (i + w, ps);
                            m += 1;
                        }
                        let (mut sw, mut nu, mut nv) = (0.0f32, 0.0f32, 0.0f32);
                        for &(j, wt) in nb.iter().take(m) {
                            sw += wt;
                            nu += wt * (field[j][0] + du[j][0] - field[i][0]);
                            nv += wt * (field[j][1] + du[j][1] - field[i][1]);
                        }
                        let mut d = du[i];
                        let den_u = a11 + sw;
                        if den_u > 1e-12 {
                            let target = (b1 - a12 * d[1] + nu) / den_u;
                            d[0] = (1.0 - opts.omega) * d[0] + opts.omega * target;
                        }
                        let den_v = a22 + sw;
                        if den_v > 1e-12 {
                            let target = (b2 - a12 * d[0] + nv) / den_v;
                            d[1] = (1.0 - opts.omega) * d[1] + opts.omega * target;
                        }
                        if d[0].is_finite() && d[1].is_finite() { d } else { du[i] }
                    })
                    .collect();
                let mut k = 0;
                for i in 0..n {
                    if (i % w + i / w) % 2 == colour {
                        du[i] = upd[k];
                        k += 1;
                    }
                }
            }
        }
    }
    for (f, d) in field.iter_mut().zip(&du) {
        f[0] += d[0];
        f[1] += d[1];
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dis::{DisOpts, coarse_to_fine};
    use crate::pyramid::{MAX_LEVELS, Pyramid};
    use crate::tests_support::{luma_plane, texture};
    use effectcraft_track::solve::Homography;

    fn rot_zoom() -> Homography {
        let (c, s) = (3.0f64.to_radians().cos() * 1.04, 3.0f64.to_radians().sin() * 1.04);
        let (cx, cy) = (160.0, 120.0);
        Homography([[c, -s, cx - c * cx + s * cy + 1.5], [s, c, cy - s * cx - c * cy - 0.75], [0.0, 0.0, 1.0]])
    }

    fn pair(hm: &Homography) -> (Pyramid, Pyramid) {
        let Some(inv) = hm.inverse() else { panic!("invertible") };
        let a = luma_plane(320, 240, texture);
        let b = luma_plane(320, 240, |x, y| {
            let p = inv.apply([x, y]);
            texture(p[0], p[1])
        });
        (Pyramid::build(&a, 16, MAX_LEVELS), Pyramid::build(&b, 16, MAX_LEVELS))
    }

    fn epe(f: &[[f32; 2]], hm: &Homography, w: usize, h: usize, border: usize) -> f64 {
        let (mut s, mut n) = (0.0, 0usize);
        for y in border..h - border {
            for x in border..w - border {
                let p = [x as f64 + 0.5, y as f64 + 0.5];
                let q = hm.apply(p);
                let v = f[y * w + x];
                s += (v[0] as f64 - (q[0] - p[0])).hypot(v[1] as f64 - (q[1] - p[1]));
                n += 1;
            }
        }
        s / n as f64
    }

    #[test]
    fn refinement_lowers_epe_on_rotation_and_zoom() {
        let hm = rot_zoom();
        let (pa, pb) = pair(&hm);
        let opts = DisOpts::default();
        let plain = coarse_to_fine(&pa, &pb, &opts, &[1.0], None, &|_, _, _, _| {});
        let ro = RefineOpts::default();
        let refined = coarse_to_fine(&pa, &pb, &opts, &[1.0], None, &|_, a, b, f| refine(a, b, f, &ro, &[1.0], None));
        let (e0, e1) = (epe(&plain, &hm, 320, 240, 24), epe(&refined, &hm, 320, 240, 24));
        assert!(e1 < e0, "refined {e1} vs DIS {e0}");
    }

    #[test]
    fn red_black_is_thread_independent() {
        let hm = rot_zoom();
        let (pa, pb) = pair(&hm);
        let run = |threads: usize| {
            let Ok(pool) = rayon::ThreadPoolBuilder::new().num_threads(threads).build() else { panic!("pool") };
            pool.install(|| {
                let mut f = vec![[1.0f32, -0.5]; 320 * 240];
                refine(&pa.levels[0], &pb.levels[0], &mut f, &RefineOpts::default(), &[1.0], None);
                f.iter().flat_map(|v| v.map(f32::to_bits)).collect::<Vec<u32>>()
            })
        };
        assert_eq!(run(1), run(8));
    }

    /// With a zero smoothness weight every pixel solves its own data term: a change far away
    /// changes nothing here (with the weight at 1 it does).
    #[test]
    fn a_zero_weight_plane_leaves_the_data_term_alone() {
        let hm = rot_zoom();
        let (pa, pb) = pair(&hm);
        let (w, h) = (320, 240);
        let base = vec![[1.0f32, 0.0]; w * h];
        let mut moved = base.clone();
        for v in moved.iter_mut().take(w * 4) {
            *v = [3.0, 2.0];
        }
        let zero = Plane::new(w, h, 1);
        let ro = RefineOpts::default();
        let run = |f: &[[f32; 2]], wt: Option<&Plane>| {
            let mut f = f.to_vec();
            refine(&pa.levels[0], &pb.levels[0], &mut f, &ro, &[1.0], wt);
            f
        };
        let (r0, r1) = (run(&base, Some(&zero)), run(&moved, Some(&zero)));
        let row = 120 * w + 160;
        assert_eq!(r0[row], r1[row], "independent pixels");
        let (s0, s1) = (run(&base, None), run(&moved, None));
        assert_ne!(s0[6 * w + 160], s1[6 * w + 160], "smoothness couples neighbours");
        // The data term moves a textured pixel towards the true motion.
        let p = [160.5, 120.5];
        let q = hm.apply(p);
        let truth = [(q[0] - p[0]) as f32, (q[1] - p[1]) as f32];
        let err = |v: [f32; 2]| (v[0] - truth[0]).hypot(v[1] - truth[1]);
        assert!(err(r0[row]) < err(base[row]), "{:?} vs {truth:?}", r0[row]);
        // A malformed weight plane leaves the field alone.
        let mut f = base.clone();
        refine(&pa.levels[0], &pb.levels[0], &mut f, &ro, &[1.0], Some(&Plane::new(3, 3, 1)));
        assert_eq!(f, base);
    }
}
