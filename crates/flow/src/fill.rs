//! Hole filling by pull-push (FLOW §4.2 item 1): pixels no splat reached get the
//! average of the covered pixels around them, coarse to fine.
//!
//! **Pull:** a 2× pyramid of covered averages (each coarser pixel: the coverage-weighted mean of
//! its 2 × 2 children, coverage `min(1, Σ children)`) down to one pixel. **Push:** from the
//! coarsest level up, every pixel keeps its own colour by its coverage and takes the rest from the
//! (bilinearly upsampled) filled level above. Fully covered pixels come out unchanged; the order of
//! every sum is fixed, so the fill is deterministic.

use effectcraft_raster::Image;

/// One pyramid level: premultiplied colour (already divided by coverage) and coverage 0..1.
struct Level {
    w: usize,
    h: usize,
    c: Vec<[f32; 4]>,
    k: Vec<f32>,
}

impl Level {
    fn half(&self) -> Level {
        let (w, h) = (self.w.div_ceil(2), self.h.div_ceil(2));
        let mut c = vec![[0.0; 4]; w * h];
        let mut k = vec![0.0; w * h];
        for y in 0..h {
            for x in 0..w {
                let (mut s, mut ks) = ([0.0f64; 4], 0.0f64);
                for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                    let (sx, sy) = (2 * x + dx, 2 * y + dy);
                    if sx >= self.w || sy >= self.h {
                        continue;
                    }
                    let j = sy * self.w + sx;
                    let kk = f64::from(self.k[j]);
                    for (a, v) in s.iter_mut().zip(self.c[j]) {
                        *a += f64::from(v) * kk;
                    }
                    ks += kk;
                }
                let i = y * w + x;
                if ks > 0.0 {
                    c[i] = s.map(|v| (v / ks) as f32);
                }
                k[i] = ks.min(1.0) as f32;
            }
        }
        Level { w, h, c, k }
    }

    /// Bilinear sample at the centre of pixel (x, y) of a level twice this size.
    fn up(&self, x: usize, y: usize) -> [f32; 4] {
        let fx = ((x as f64 + 0.5) / 2.0 - 0.5).clamp(0.0, (self.w - 1) as f64);
        let fy = ((y as f64 + 0.5) / 2.0 - 0.5).clamp(0.0, (self.h - 1) as f64);
        let (x0, y0) = (fx.floor() as usize, fy.floor() as usize);
        let (x1, y1) = ((x0 + 1).min(self.w - 1), (y0 + 1).min(self.h - 1));
        let (tx, ty) = ((fx - x0 as f64) as f32, (fy - y0 as f64) as f32);
        let g = |c: usize, r: usize| self.c[r * self.w + c];
        let mut o = [0.0; 4];
        for (k, v) in o.iter_mut().enumerate() {
            let top = g(x0, y0)[k] + (g(x1, y0)[k] - g(x0, y0)[k]) * tx;
            let bot = g(x0, y1)[k] + (g(x1, y1)[k] - g(x0, y1)[k]) * tx;
            *v = top + (bot - top) * ty;
        }
        o
    }
}

/// Fill `img`'s pixels by their coverage `cover` (0: a hole, 1: known; one per pixel). A plane
/// with no coverage at all, or a `cover` of the wrong length, is left as it is.
pub fn pull_push(img: &mut Image, cover: &[f32]) {
    let (w, h) = (img.width as usize, img.height as usize);
    if w == 0 || h == 0 || cover.len() != w * h || img.data.len() != w * h {
        return;
    }
    let k: Vec<f32> = cover.iter().map(|c| if c.is_finite() { c.clamp(0.0, 1.0) } else { 0.0 }).collect();
    if k.iter().all(|c| *c >= 1.0) || k.iter().all(|c| *c <= 0.0) {
        return;
    }
    let mut levels = vec![Level { w, h, c: img.data.clone(), k }];
    while let Some(last) = levels.last() {
        if last.w <= 1 && last.h <= 1 {
            break;
        }
        let next = last.half();
        levels.push(next);
    }
    // Push: the coarsest level is as it is (its coverage is the total, > 0 here).
    for l in (0..levels.len().saturating_sub(1)).rev() {
        let (lo, hi) = levels.split_at_mut(l + 1);
        let (Some(fine), Some(coarse)) = (lo.last_mut(), hi.first()) else { continue };
        for y in 0..fine.h {
            for x in 0..fine.w {
                let i = y * fine.w + x;
                let kk = fine.k[i];
                if kk >= 1.0 {
                    continue;
                }
                let u = coarse.up(x, y);
                let own = fine.c[i];
                fine.c[i] = std::array::from_fn(|c| own[c] * kk + u[c] * (1.0 - kk));
            }
        }
    }
    if let Some(l0) = levels.into_iter().next() {
        img.data = l0.c;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn covered_pixels_are_untouched_and_holes_take_their_surroundings() {
        let (w, h) = (24u32, 16u32);
        let mut img = Image::filled(w, h, [0.2, 0.4, 0.6, 1.0]);
        let mut cover = vec![1.0f32; (w * h) as usize];
        for y in 5..11 {
            for x in 8..15 {
                let i = (y * w + x) as usize;
                img.data[i] = [9.0, 9.0, 9.0, 9.0];
                cover[i] = 0.0;
            }
        }
        let before = img.clone();
        pull_push(&mut img, &cover);
        for (i, (p, c)) in img.data.iter().zip(&cover).enumerate() {
            if *c >= 1.0 {
                assert_eq!(*p, before.data[i]);
            } else {
                for k in 0..4 {
                    assert!((p[k] - [0.2, 0.4, 0.6, 1.0][k]).abs() < 1e-5, "{i}: {p:?}");
                }
            }
        }
    }

    #[test]
    fn a_hole_between_two_colours_gets_a_ramp() {
        let mut img = Image::new(32, 1);
        let mut cover = vec![0.0f32; 32];
        for x in 0..8 {
            img.data[x] = [1.0, 0.0, 0.0, 1.0];
            cover[x] = 1.0;
        }
        for x in 24..32 {
            img.data[x] = [0.0, 0.0, 1.0, 1.0];
            cover[x] = 1.0;
        }
        pull_push(&mut img, &cover);
        let r: Vec<f32> = (8..24).map(|x| img.data[x][0]).collect();
        assert!(r.windows(2).all(|p| p[0] >= p[1] - 1e-6), "red falls across the hole: {r:?}");
        assert!(img.data[8][0] > 0.5 && img.data[23][0] < 0.5);
        assert!(img.data.iter().all(|p| (p[3] - 1.0).abs() < 1e-5));
        // Nothing covered: left alone.
        let mut empty = Image::new(4, 4);
        pull_push(&mut empty, &[0.0; 16]);
        assert_eq!(empty, Image::new(4, 4));
    }
}
