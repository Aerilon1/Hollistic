//! Blurs: separable box passes (exact running sums) approximating Gaussians, a sampled Gaussian
//! kernel for small sigmas, plus directional and radial (spin/zoom) blurs.
//!
//! Box passes run straight on row-major pixels: horizontal passes per row, vertical passes over
//! blocks of rows with a per-column running sum (no transposes), ping-ponging between two
//! buffers so a Gaussian allocates two images regardless of the number of passes.

use rayon::prelude::*;

use crate::{Image, Px};

/// One horizontal box pass of radius `r` (window 2r+1) over each row of `src` (width `w`) into
/// `out`; `repeat` = edge pixels extend, otherwise transparent.
fn box_h_into(src: &[Px], out: &mut [Px], w: usize, r: usize, repeat: bool) {
    if r == 0 {
        out.copy_from_slice(src);
        return;
    }
    let norm = 1.0 / (2 * r + 1) as f32;
    out.par_chunks_mut(w).zip(src.par_chunks(w)).for_each(|(o, row)| {
        let get = |i: isize| -> Px {
            if i < 0 {
                if repeat { row[0] } else { [0.0; 4] }
            } else if i as usize >= w {
                if repeat { row[w - 1] } else { [0.0; 4] }
            } else {
                row[i as usize]
            }
        };
        // The starting window: the pixels inside the row once each, and the repeated edge pixels
        // counted rather than visited (a radius far past the row would otherwise loop over it).
        let mut acc = [0.0f32; 4];
        let inside = r.min(w - 1);
        for p in &row[..=inside] {
            for c in 0..4 {
                acc[c] += p[c];
            }
        }
        if repeat {
            let (left, right) = (r as f32, (r - inside) as f32);
            for c in 0..4 {
                acc[c] += row[0][c] * left;
                // A zero count adds nothing (0 * NaN would be NaN).
                if right > 0.0 {
                    acc[c] += row[w - 1][c] * right;
                }
            }
        }
        for x in 0..w {
            o[x] = acc.map(|v| v * norm);
            let add = get(x as isize + r as isize + 1);
            let sub = get(x as isize - r as isize);
            for c in 0..4 {
                acc[c] += add[c] - sub[c];
            }
        }
    });
}

/// One vertical box pass (same semantics as [`box_h_into`] along columns).
fn box_v_into(src: &[Px], out: &mut [Px], w: usize, h: usize, r: usize, repeat: bool) {
    if r == 0 {
        out.copy_from_slice(src);
        return;
    }
    let norm = 1.0 / (2 * r + 1) as f32;
    let block = (4 * r).clamp(32, 256);
    let row = |i: isize| -> Option<&[Px]> {
        if i < 0 {
            repeat.then(|| &src[0..w])
        } else if i as usize >= h {
            repeat.then(|| &src[(h - 1) * w..h * w])
        } else {
            Some(&src[i as usize * w..(i as usize + 1) * w])
        }
    };
    out.par_chunks_mut(w * block).enumerate().for_each(|(bi, chunk)| {
        let ya = (bi * block) as isize;
        let mut acc = vec![[0.0f32; 4]; w];
        // The starting window: rows inside the image once each, the repeated edge rows counted.
        let (lo, hi) = (ya - r as isize, ya + r as isize);
        let add = |acc: &mut [Px], rw: &[Px], k: f32| {
            // A zero count adds nothing (0 * NaN would be NaN).
            if k == 0.0 {
                return;
            }
            for (a, p) in acc.iter_mut().zip(rw) {
                for c in 0..4 {
                    a[c] += p[c] * k;
                }
            }
        };
        for i in lo.max(0)..=hi.min(h as isize - 1) {
            add(&mut acc, &src[i as usize * w..(i as usize + 1) * w], 1.0);
        }
        if repeat {
            let above = (-lo).max(0) as f32;
            let below = (hi - (h as isize - 1)).max(0) as f32;
            add(&mut acc, &src[0..w], above);
            add(&mut acc, &src[(h - 1) * w..h * w], below);
        }
        for (yy, o) in chunk.chunks_mut(w).enumerate() {
            let y = ya + yy as isize;
            for (o, a) in o.iter_mut().zip(&acc) {
                *o = a.map(|v| v * norm);
            }
            match (row(y + r as isize + 1), row(y - r as isize)) {
                (Some(add), Some(sub)) => {
                    for ((a, p), q) in acc.iter_mut().zip(add).zip(sub) {
                        for c in 0..4 {
                            a[c] += p[c] - q[c];
                        }
                    }
                }
                (Some(add), None) => {
                    for (a, p) in acc.iter_mut().zip(add) {
                        for c in 0..4 {
                            a[c] += p[c];
                        }
                    }
                }
                (None, Some(sub)) => {
                    for (a, q) in acc.iter_mut().zip(sub) {
                        for c in 0..4 {
                            a[c] -= q[c];
                        }
                    }
                }
                (None, None) => {}
            }
        }
    });
}

/// Run horizontal passes with radii `rx` then vertical passes with radii `ry`.
fn box_passes(img: &Image, rx: &[usize], ry: &[usize], repeat: bool) -> Image {
    let (w, h) = (img.width as usize, img.height as usize);
    let passes: Vec<(bool, usize)> = rx.iter().map(|&r| (false, r)).chain(ry.iter().map(|&r| (true, r))).filter(|p| p.1 > 0).collect();
    if passes.is_empty() || w == 0 || h == 0 {
        return img.clone();
    }
    let mut a = Image::new(img.width, img.height);
    let mut b = Image::new(img.width, img.height);
    for (i, &(vertical, r)) in passes.iter().enumerate() {
        let src: &[Px] = if i == 0 { &img.data } else { &a.data };
        if vertical {
            box_v_into(src, &mut b.data, w, h, r, repeat);
        } else {
            box_h_into(src, &mut b.data, w, r, repeat);
        }
        std::mem::swap(&mut a, &mut b);
    }
    a
}

/// Above this sigma (pixels) [`box_radii`] gives this sigma's radii: a numerical cap, since the
/// `i64` arithmetic below overflows near 9e8. It isn't pixel-exact: with transparent edges each
/// pass still divides by `2r + 1`, so a larger sigma would come out fainter. But boxes this wide
/// dwarf any buffer ([`crate::MAX_PADDED_SIDE`]): each pass keeps at most 30 000 / (2e8 + 1) of
/// a line, so three passes leave under 4e-12 of it either way.
const MAX_BOX_SIGMA: f64 = 1e8;

/// Box radii for `n` passes approximating a Gaussian of `sigma` (Kovesi / "boxes for Gauss").
/// A NaN sigma doesn't blur, and a sigma above [`MAX_BOX_SIGMA`] blurs as that.
pub fn box_radii(sigma: f64, n: usize) -> Vec<usize> {
    if sigma.is_nan() || sigma <= 0.0 || n == 0 {
        return vec![0; n];
    }
    let sigma = sigma.min(MAX_BOX_SIGMA);
    let w_ideal = (12.0 * sigma * sigma / n as f64 + 1.0).sqrt();
    let mut wl = w_ideal.floor() as i64;
    if wl <= 0 || wl >= 1 << 30 {
        return vec![1 << 29; n];
    }
    if wl % 2 == 0 {
        wl -= 1;
    }
    let wu = wl + 2;
    let m_ideal = (12.0 * sigma * sigma - (n as i64 * wl * wl) as f64 - 4.0 * n as f64 * wl as f64 - 3.0 * n as f64) / (-4.0 * wl as f64 - 4.0);
    let m = m_ideal.round() as i64;
    (0..n as i64).map(|i| (((if i < m { wl } else { wu }) - 1) / 2).max(0) as usize).collect()
}

/// Separable box blur with given radii, `iterations` passes.
pub fn box_blur(img: &Image, rx: usize, ry: usize, iterations: usize, repeat: bool) -> Image {
    let n = iterations.max(1);
    box_passes(img, &vec![rx; n], &vec![ry; n], repeat)
}

/// Gaussian blur with standard deviations in pixels (3 box passes per axis).
pub fn gaussian_blur(img: &Image, sigma_x: f64, sigma_y: f64, repeat: bool) -> Image {
    let rx = if sigma_x > 0.05 { box_radii(sigma_x, 3) } else { vec![] };
    let ry = if sigma_y > 0.05 { box_radii(sigma_y, 3) } else { vec![] };
    box_passes(img, &rx, &ry, repeat)
}

/// Below this sigma (pixels) three integer-radius box passes are too coarse (sigma under ~0.6 is
/// a no-op and the result steps between a few shapes), so [`gaussian_blur_exact`] is used instead.
const EXACT_SIGMA_BELOW: f64 = 3.0;

/// True when a Gaussian of these per-axis sigmas should use [`gaussian_blur_exact`].
pub fn gaussian_is_exact(sigma_x: f64, sigma_y: f64) -> bool {
    sigma_x.max(sigma_y) < EXACT_SIGMA_BELOW
}

/// Pixels per tile of [`gauss_pass`]'s vertical pass.
const TILE: usize = 128;

/// One separable pass of a sampled Gaussian (radius 3 sigma) along x or y.
fn gauss_pass(img: &Image, sigma: f64, vertical: bool, repeat: bool) -> Image {
    // Below 1e-3 the kernel is the identity in f64; tiny sigmas would also make 2σ² underflow to 0 (NaN taps).
    if sigma.is_nan() || sigma <= 1e-3 || img.is_empty() {
        return img.clone();
    }
    let r = (sigma * 3.0).ceil() as i64;
    let mut k: Vec<f64> = (-r..=r).map(|i| (-((i * i) as f64) / (2.0 * sigma * sigma)).exp()).collect();
    let total: f64 = k.iter().sum();
    k.iter_mut().for_each(|v| *v /= total);
    let (w, h) = (img.width as usize, img.height as usize);
    let mut out = Image::new(img.width, img.height);
    // Every output pixel adds its taps in kernel order, in f64, as a per-pixel loop would: the
    // result is the same to the bit. Taps outside a transparent edge are skipped (adding `+0.0`
    // leaves a sum that started at `+0.0` unchanged).
    if vertical {
        // Row by row: each output row adds whole input rows (contiguous, vectorises), instead of
        // walking a column per pixel (a strided read per tap).
        out.data.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
            // 128 pixels at a time: the f64 sums (4 KB) stay in L1 across the taps.
            for (t, out_tile) in row.chunks_mut(TILE).enumerate() {
                let x0 = t * TILE;
                let mut acc = [[0.0f64; 4]; TILE];
                for (i, &wt) in k.iter().enumerate() {
                    let sy = y as i64 + i as i64 - r;
                    let sy = if repeat {
                        sy.clamp(0, h as i64 - 1)
                    } else if sy < 0 || sy >= h as i64 {
                        continue;
                    } else {
                        sy
                    };
                    let start = sy as usize * w + x0;
                    let Some(src) = img.data.get(start..start + out_tile.len()) else { continue };
                    for (a, p) in acc.iter_mut().zip(src) {
                        for c in 0..4 {
                            a[c] += p[c] as f64 * wt;
                        }
                    }
                }
                for (o, a) in out_tile.iter_mut().zip(acc.iter()) {
                    *o = a.map(|v| v as f32);
                }
            }
        });
        return out;
    }
    let n = k.len();
    out.data.par_chunks_mut(w).zip(img.data.par_chunks(w)).for_each(|(row, src)| {
        for (x, o) in row.iter_mut().enumerate() {
            let mut acc = [0.0f64; 4];
            // Inside the row: the taps are one slice (no per-tap edge checks).
            if let Some(taps) = x.checked_sub(r as usize).and_then(|x0| src.get(x0..x0 + n)) {
                for (p, wt) in taps.iter().zip(&k) {
                    for c in 0..4 {
                        acc[c] += p[c] as f64 * wt;
                    }
                }
            } else {
                for (i, wt) in k.iter().enumerate() {
                    let sx = x as i64 + i as i64 - r;
                    let at = if repeat { Some(sx.clamp(0, w as i64 - 1)) } else { Some(sx) };
                    let Some(p) = at.and_then(|i| usize::try_from(i).ok()).and_then(|i| src.get(i)) else { continue };
                    for c in 0..4 {
                        acc[c] += p[c] as f64 * wt;
                    }
                }
            }
            *o = acc.map(|v| v as f32);
        }
    });
    out
}

/// Gaussian blur as a true sampled kernel, continuous in sigma (for small sigmas, see
/// [`gaussian_is_exact`]).
pub fn gaussian_blur_exact(img: &Image, sigma_x: f64, sigma_y: f64, repeat: bool) -> Image {
    gauss_pass(&gauss_pass(img, sigma_x, false, repeat), sigma_y, true, repeat)
}

/// Samples [`directional_blur`] averages over `length` pixels (the GPU kernel takes the same
/// count): two per pixel up to 257. and never fewer than one per 2
/// pixels: 257 samples of a longer blur stood apart as steps. At most 2049.
pub fn directional_samples(length: f64) -> usize {
    let px = if length.is_finite() { length.max(0.0).ceil().min(4096.0) as usize } else { 0 };
    (px * 2 + 1).clamp(3, 257).max(px.div_ceil(2) + 1).min(2049)
}

/// Motion blur along `angle_deg` (0 = vertical in AE's Directional Blur, measured clockwise from
/// up) over `length` pixels.
pub fn directional_blur(img: &Image, angle_deg: f64, length: f64) -> Image {
    if !(0.5..f64::INFINITY).contains(&length) || !angle_deg.is_finite() {
        return img.clone();
    }
    let a = angle_deg.to_radians();
    let (dx, dy) = (a.sin(), -a.cos());
    let n = directional_samples(length);
    // Every pixel's samples lie at the same offsets from it with the same bilinear
    // weights, so they are worked out once and whole rows added up: a 900 px blur of a
    // 1200 px layer took 12 s sample by sample.
    let taps = directional_taps(n, |i| {
        let t = (i as f64 / (n - 1) as f64 - 0.5) * length;
        (dx * t, dy * t)
    });
    let (w, h) = (img.width as usize, i64::from(img.height));
    let mut out = Image::new(img.width, img.height);
    out.rows_mut().for_each(|(y, row)| {
        for &(oy, ox, k) in &taps {
            let sy = y as i64 + oy;
            if !(0..h).contains(&sy) || ox.unsigned_abs() as usize >= w {
                continue;
            }
            let src = &img.data[sy as usize * w..][..w];
            let by = ox.unsigned_abs() as usize;
            let (to, from) = if ox < 0 { (&mut row[by..], src) } else { (&mut *row, &src[by..]) };
            for (o, p) in to.iter_mut().zip(from) {
                for c in 0..4 {
                    o[c] += p[c] * k;
                }
            }
        }
    });
    out
}

/// The pixels `n` bilinear samples at the offsets `at(i)` read, as (rows down, pixels right,
/// weight) with the weights of a mean, pixels read by several samples merged.
fn directional_taps(n: usize, at: impl Fn(usize) -> (f64, f64)) -> Vec<(i64, i64, f32)> {
    let mut taps = std::collections::BTreeMap::<(i64, i64), f64>::new();
    for i in 0..n {
        let (x, y) = at(i);
        let (x0, y0) = (x.floor(), y.floor());
        let (tx, ty) = (x - x0, y - y0);
        for (ox, oy, k) in [(0, 0, (1.0 - tx) * (1.0 - ty)), (1, 0, tx * (1.0 - ty)), (0, 1, (1.0 - tx) * ty), (1, 1, tx * ty)] {
            if k > 0.0 {
                *taps.entry((y0 as i64 + oy, x0 as i64 + ox)).or_default() += k / n as f64;
            }
        }
    }
    taps.into_iter().map(|((oy, ox), k)| (oy, ox, k as f32)).collect()
}

/// Radial blur around `center`: `spin` (degrees) or zoom (`amount` as a fraction of distance).
pub fn radial_blur(img: &Image, center: (f64, f64), amount: f64, zoom: bool) -> Image {
    if amount.abs() < 1e-6 {
        return img.clone();
    }
    const N: usize = 32;
    let sc: [(f64, f64); N] = std::array::from_fn(|i| {
        let t = i as f64 / (N - 1) as f64 - 0.5;
        if zoom { (1.0 + t * amount, 0.0) } else { (t * amount).to_radians().sin_cos() }
    });
    let max_x = (img.width as f64 - 0.5).max(0.5);
    let max_y = (img.height as f64 - 0.5).max(0.5);
    let mut out = Image::new(img.width, img.height);
    out.rows_mut().for_each(|(y, row)| {
        for (x, px) in row.iter_mut().enumerate() {
            let (vx, vy) = (x as f64 + 0.5 - center.0, y as f64 + 0.5 - center.1);
            let mut acc = [0.0f32; 4];
            for &(a, b) in &sc {
                let (sx, sy) = if zoom { (center.0 + vx * a, center.1 + vy * a) } else { (center.0 + vx * b - vy * a, center.1 + vx * a + vy * b) };
                // Samples outside the image repeat its edge: After Effects' Radial Blur keeps a
                // layer's edges (cases 713, 829) instead of fading them toward transparency.
                let p = img.sample_bilinear(sx.clamp(0.5, max_x), sy.clamp(0.5, max_y));
                for ch in 0..4 {
                    acc[ch] += p[ch];
                }
            }
            *px = acc.map(|v| v / N as f32);
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Adding up whole rows gives what sampling pixel by pixel gave.
    #[test]
    fn directional_blur_is_the_mean_of_its_samples() {
        let (w, h) = (37, 23);
        let mut img = Image::new(w, h);
        for (i, p) in img.data.iter_mut().enumerate() {
            *p = std::array::from_fn(|c| ((i * 7919 + c * 104_729) % 1000) as f32 / 1000.0);
        }
        for (angle, len) in [(0.0, 9.0), (90.0, 60.0), (30.0, 12.5), (-137.0, 300.0), (180.0, 0.5), (45.0, 31.0)] {
            let a = f64::to_radians(angle);
            let n = directional_samples(len);
            let out = directional_blur(&img, angle, len);
            for y in 0..h {
                for x in 0..w {
                    let mut want = [0.0f64; 4];
                    for i in 0..n {
                        let t = (i as f64 / (n - 1) as f64 - 0.5) * len;
                        let p = img.sample_bilinear(f64::from(x) + 0.5 + a.sin() * t, f64::from(y) + 0.5 - a.cos() * t);
                        (0..4).for_each(|c| want[c] += f64::from(p[c]) / n as f64);
                    }
                    let got = out.get(i64::from(x), i64::from(y));
                    assert!((0..4).all(|c| (f64::from(got[c]) - want[c]).abs() < 2e-6), "{angle}° {len} px at {x},{y}: {got:?}, not {want:?}");
                }
            }
        }
    }

    /// A long Directional Blur had 257 samples whatever its length,
    /// so a thin line came out as separate copies.
    #[test]
    fn a_long_directional_blur_has_no_gaps() {
        for len in [1.0, 40.0, 128.0, 512.0, 1000.0, 4000.0] {
            let n = directional_samples(len);
            assert!(len / (n - 1) as f64 <= 2.0, "{len} px: {n} samples");
        }
        assert_eq!((directional_samples(12.0), directional_samples(400.0)), (25, 257), "the lengths that had enough keep their count");
        assert_eq!((directional_samples(1e12), directional_samples(f64::NAN)), (2049, 3));
        // A 2 px line smeared over 1000 px: every pixel of the smear gets some of it.
        let mut img = Image::new(1400, 1);
        for x in 700..702 {
            img.data[x] = [1.0; 4];
        }
        let out = directional_blur(&img, 90.0, 1000.0);
        let row: Vec<f32> = (260..1140).map(|x| out.data[x][3]).collect();
        let (lo, hi) = row.iter().fold((f32::MAX, 0.0f32), |(a, b), v| (a.min(*v), b.max(*v)));
        assert!(lo > 0.0 && hi < lo * 2.5, "even smear: {lo}..{hi}");
    }

    /// The sampled Gaussian pass as it was (one pixel at a time, bounds-checked taps): the
    /// row-wise passes must match it to the bit.
    fn gauss_pass_per_pixel(img: &Image, sigma: f64, vertical: bool, repeat: bool) -> Image {
        let r = (sigma * 3.0).ceil() as i64;
        let mut k: Vec<f64> = (-r..=r).map(|i| (-((i * i) as f64) / (2.0 * sigma * sigma)).exp()).collect();
        let total: f64 = k.iter().sum();
        k.iter_mut().for_each(|v| *v /= total);
        let mut out = Image::new(img.width, img.height);
        for y in 0..img.height as i64 {
            for x in 0..img.width as i64 {
                let mut acc = [0.0f64; 4];
                for (i, wt) in k.iter().enumerate() {
                    let d = i as i64 - r;
                    let (sx, sy) = if vertical { (x, y + d) } else { (x + d, y) };
                    let p = if repeat { img.get_clamped(sx, sy) } else { img.get(sx, sy) };
                    for c in 0..4 {
                        acc[c] += p[c] as f64 * wt;
                    }
                }
                out.set(x as u32, y as u32, acc.map(|v| v as f32));
            }
        }
        out
    }

    #[test]
    fn gauss_pass_is_bit_identical_to_the_per_pixel_kernel() {
        // Sizes narrower and shorter than the kernel too (every tap near an edge), one wider
        // than three tiles (tiles past the first, and a partial last one), with negative, zero
        // and HDR values.
        for (w, h) in [(37, 23), (3, 2), (1, 9), (64, 1), (300, 5)] {
            let mut img = Image::new(w, h);
            for (i, p) in img.data.iter_mut().enumerate() {
                let v = ((i * 7919) % 101) as f32 / 37.0 - 0.6;
                *p = [v, -v * 0.5, if i % 5 == 0 { 0.0 } else { v * 3.0 }, (v + 0.6).min(1.0)];
            }
            for sigma in [0.4, 1.3, 2.9] {
                for vertical in [false, true] {
                    for repeat in [false, true] {
                        let (a, b) = (gauss_pass(&img, sigma, vertical, repeat), gauss_pass_per_pixel(&img, sigma, vertical, repeat));
                        let bits = |i: &Image| i.data.iter().flat_map(|p| p.map(f32::to_bits)).collect::<Vec<_>>();
                        assert!(bits(&a) == bits(&b), "{w}×{h} sigma {sigma} vertical {vertical} repeat {repeat}");
                    }
                }
            }
        }
    }

    #[test]
    fn a_non_finite_edge_pixel_outside_every_window_is_not_counted() {
        // 9 wide, radius 1: the last pixel is in no window of the first pixels; likewise the last row.
        let mut src = vec![[1.0f32; 4]; 81];
        src[80] = [f32::NAN; 4];
        let mut out = vec![[0.0f32; 4]; 81];
        box_h_into(&src, &mut out, 9, 1, true);
        assert!(out[0].iter().all(|v| v.is_finite()), "{:?}", out[0]);
        box_v_into(&src, &mut out, 9, 9, 1, true);
        assert!(out[0].iter().all(|v| v.is_finite()), "{:?}", out[0]);
    }

    #[test]
    fn box_windows_count_repeated_edges_and_take_any_radius() {
        // Against a window summed pixel by pixel, for radii inside and far past the image.
        let (w, h) = (7usize, 5usize);
        let src: Vec<Px> = (0..w * h).map(|i| [i as f32, (i % 3) as f32, 1.0, 0.5]).collect();
        let at = |x: isize, y: isize, repeat: bool| -> Px {
            if !repeat && (x < 0 || y < 0 || x >= w as isize || y >= h as isize) {
                return [0.0; 4];
            }
            src[y.clamp(0, h as isize - 1) as usize * w + x.clamp(0, w as isize - 1) as usize]
        };
        for repeat in [true, false] {
            for r in [1usize, 3, 6, 9, 40] {
                let (mut hx, mut vx) = (vec![[0.0; 4]; w * h], vec![[0.0; 4]; w * h]);
                box_h_into(&src, &mut hx, w, r, repeat);
                box_v_into(&src, &mut vx, w, h, r, repeat);
                for y in 0..h as isize {
                    for x in 0..w as isize {
                        let (mut eh, mut ev) = ([0.0f32; 4], [0.0f32; 4]);
                        for d in -(r as isize)..=r as isize {
                            for c in 0..4 {
                                eh[c] += at(x + d, y, repeat)[c];
                                ev[c] += at(x, y + d, repeat)[c];
                            }
                        }
                        let n = (2 * r + 1) as f32;
                        let i = y as usize * w + x as usize;
                        for c in 0..4 {
                            assert!((hx[i][c] - eh[c] / n).abs() < 1e-3, "h r={r} repeat={repeat}");
                            assert!((vx[i][c] - ev[c] / n).abs() < 1e-3, "v r={r} repeat={repeat}");
                        }
                    }
                }
            }
        }
        // A radius of 2^40 finishes at once.
        let mut out = vec![[0.0; 4]; w * h];
        box_h_into(&src, &mut out, w, 1 << 40, true);
        box_v_into(&src, &mut out.clone(), w, h, 1 << 40, true);
    }

    #[test]
    fn gaussian_preserves_mass() {
        let mut img = Image::new(64, 64);
        img.set(32, 32, [1.0; 4]);
        let b = gaussian_blur(&img, 4.0, 4.0, false);
        let sum: f32 = b.data.iter().map(|p| p[3]).sum();
        assert!((sum - 1.0).abs() < 1e-3, "{sum}");
        assert!(b.get(32, 32)[3] < 0.05);
    }

    #[test]
    fn vanishing_or_nan_sigma_leaves_the_image_unchanged() {
        let mut img = Image::new(5, 5);
        img.set(2, 2, [1.0, 0.5, 0.25, 1.0]);
        for s in [1e-200, f64::MIN_POSITIVE, f64::NAN] {
            let b = gaussian_blur_exact(&img, s, s, false);
            assert!(b.data.iter().all(|p| p.iter().all(|v| v.is_finite())), "sigma {s}");
            assert_eq!(b, img, "sigma {s}");
        }
    }

    #[test]
    fn flat_image_stays_flat_with_repeat() {
        let img = Image::filled(20, 10, [0.5, 0.5, 0.5, 1.0]);
        let b = gaussian_blur(&img, 3.0, 3.0, true);
        assert!(b.data.iter().all(|p| (p[0] - 0.5).abs() < 1e-5));
    }

    /// Direct (windowed sum) box filter along x or y: the definition the passes must match.
    fn box_ref(img: &Image, r: usize, vertical: bool, repeat: bool) -> Image {
        let mut out = Image::new(img.width, img.height);
        let (w, h) = (img.width as i64, img.height as i64);
        for y in 0..h {
            for x in 0..w {
                let mut acc = [0.0f64; 4];
                for k in -(r as i64)..=(r as i64) {
                    let (sx, sy) = if vertical { (x, y + k) } else { (x + k, y) };
                    let p = if repeat { img.get_clamped(sx, sy) } else { img.get(sx, sy) };
                    for c in 0..4 {
                        acc[c] += p[c] as f64;
                    }
                }
                out.set(x as u32, y as u32, acc.map(|v| (v / (2 * r + 1) as f64) as f32));
            }
        }
        out
    }

    #[test]
    fn passes_match_direct_box_filter() {
        let mut img = Image::new(53, 301);
        for y in 0..301 {
            for x in 0..53 {
                let v = crate::hash_noise(x, y, 3);
                img.set(x, y, [v * 0.5, v * 0.25, v, v]);
            }
        }
        for repeat in [false, true] {
            for (rx, ry) in [(0, 3), (2, 0), (5, 9), (40, 70), (1, 200)] {
                let fast = box_passes(&img, &[rx, rx + 1], &[ry, ry / 2], repeat);
                let mut slow = img.clone();
                for r in [rx, rx + 1] {
                    slow = box_ref(&slow, r, false, repeat);
                }
                for r in [ry, ry / 2] {
                    slow = box_ref(&slow, r, true, repeat);
                }
                for (i, (p, q)) in fast.data.iter().zip(&slow.data).enumerate() {
                    for c in 0..4 {
                        assert!((p[c] - q[c]).abs() < 1e-4, "r {rx},{ry} repeat {repeat} px {i}: {p:?} vs {q:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn radii_sane() {
        let r = box_radii(10.0, 3);
        assert_eq!(r.len(), 3);
        assert!(r.iter().all(|&v| (7..=10).contains(&v)), "{r:?}");
    }

    #[test]
    fn huge_blur_parameters_do_not_overflow() {
        let mut img = Image::new(3, 3);
        img.set(1, 1, [1.0; 4]);
        let r = box_radii(2e6, 3);
        assert!(r.iter().all(|&v| (1_999_999..=2_000_001).contains(&v)), "{r:?}");
        for v in [2e9, 1e19, f64::INFINITY] {
            let g = gaussian_blur(&img, v, v, false);
            assert_eq!((g.width, g.height), (3, 3), "gaussian {v}");
            assert!(g.data.iter().flatten().all(|c| c.is_finite()), "gaussian {v}");
            let d = directional_blur(&img, 0.0, v);
            assert_eq!((d.width, d.height), (3, 3), "directional {v}");
            assert!(d.data.iter().flatten().all(|c| c.is_finite()), "directional {v}");
            assert_eq!(img.sample_bilinear(v, v), [0.0; 4], "sample {v}");
        }
        assert_eq!(img.sample_bilinear(f64::NAN, 0.5), [0.0; 4]);
    }

    /// A sigma past what `i64` holds (from an expression or a file value) gives the
    /// radii of the largest sigma that blurs, not an overflow; NaN doesn't blur, and no passes
    /// give no radii.
    #[test]
    fn huge_sigma_radii_are_capped() {
        let cap = box_radii(1e8, 3);
        for sigma in [1e9, 1e300, f64::MAX, f64::INFINITY] {
            assert_eq!(box_radii(sigma, 3), cap, "sigma {sigma}");
        }
        assert_eq!(box_radii(f64::NAN, 3), vec![0; 3]);
        assert!(box_radii(10.0, 0).is_empty());
        let mut img = Image::new(5, 5);
        img.set(2, 2, [1.0; 4]);
        for sigma in [1e9, f64::INFINITY] {
            for repeat in [false, true] {
                let b = gaussian_blur(&img, sigma, sigma, repeat);
                assert!(b.data.iter().flatten().all(|v| v.is_finite()), "sigma {sigma} repeat {repeat}");
            }
        }
    }

    #[test]
    fn radial_blur_matches_naive_formula() {
        let mut img = Image::new(29, 21);
        for y in 0..21 {
            for x in 0..29 {
                let v = crate::hash_noise(x, y, 7);
                img.set(x, y, [v * 0.9, v * 0.4, v * 0.7, 0.8]);
            }
        }
        let center = (14.5, 10.5);
        for (zoom, amount) in [(false, 18.0), (true, 0.25)] {
            let fast = radial_blur(&img, center, amount, zoom);
            let mut naive = Image::new(img.width, img.height);
            for y in 0..img.height {
                for x in 0..img.width {
                    let (vx, vy) = (x as f64 + 0.5 - center.0, y as f64 + 0.5 - center.1);
                    let mut acc = [0.0f32; 4];
                    for i in 0..32usize {
                        let t = i as f64 / 31.0 - 0.5;
                        let (sx, sy) = if zoom {
                            let k = 1.0 + t * amount;
                            (center.0 + vx * k, center.1 + vy * k)
                        } else {
                            let (s, c) = (t * amount).to_radians().sin_cos();
                            (center.0 + vx * c - vy * s, center.1 + vx * s + vy * c)
                        };
                        let p = img.sample_bilinear(sx.clamp(0.5, (img.width as f64 - 0.5).max(0.5)), sy.clamp(0.5, (img.height as f64 - 0.5).max(0.5)));
                        for ch in 0..4 {
                            acc[ch] += p[ch];
                        }
                    }
                    naive.set(x, y, acc.map(|v| v / 32.0));
                }
            }
            assert_eq!(fast.data, naive.data, "zoom={zoom} amount={amount}");
        }
    }
}
