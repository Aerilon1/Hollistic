//! The fail-safe hold (FLOW §4.2 item 5): never morph something unmatchable.
//!
//! The frame is cut into tiles ([`SynthOpts::tile`](crate::synth::SynthOpts), 16 px at the
//! working size); a tile whose mean confidence is below `hold_below` is unmatchable. Each pixel
//! counts its better direction (`max(conf, conf_bw)`: a true occlusion is hidden one way but its
//! occluder matches the other way; something unmatchable fails both ways), and a direction whose
//! vector leaves the frame doesn't count (out of view, not unmatched). The unmatchable tiles grow by one tile (a 3 × 3 dilation), and there the
//! in-between shows the **nearer drawing** (A for `t < 0.5`, else B) exactly, with a feathered
//! seam ([`SynthOpts::feather`](crate::synth::SynthOpts), 6 px) outside them.

use effectcraft_raster::Image;

use crate::field::FlowField;

/// The hold mask of `field`: per pixel 0 (interpolate) … 1 (hold the nearer drawing); `None`
/// where nothing is held (or the field is malformed).
pub fn hold_mask(field: &FlowField, hold_below: f32, tile: usize, feather: f32) -> Option<Vec<f32>> {
    hold_mask_with(field, hold_below, tile, feather, true)
}

/// [`hold_mask`] with the 3 × 3 dilation on or off (`dilate`: the held tiles grow
/// by one tile before the seam).
pub fn hold_mask_with(field: &FlowField, hold_below: f32, tile: usize, feather: f32, dilate: bool) -> Option<Vec<f32>> {
    let (w, h) = (field.w, field.h);
    let n = w * h;
    if n == 0 || field.conf.len() != n || field.conf_bw.len() != n || hold_below <= 0.0 || !hold_below.is_finite() {
        return None;
    }
    let fits = field.fw.len() == n && field.bw.len() == n;
    // A direction whose vector leaves the frame says nothing about matching (the content went out
    // of view, the consistency stage calls it occluded).
    let inside = |v: Option<&[f32; 2]>, x: usize, y: usize| {
        v.is_some_and(|v| {
            let (px, py) = (x as f32 + 0.5 + v[0], y as f32 + 0.5 + v[1]);
            px >= 0.0 && py >= 0.0 && px <= w as f32 && py <= h as f32
        })
    };
    // The better direction: a true occlusion is hidden one way and seen the other (the occluder
    // matches); something unmatchable fails both ways. NaN: no direction counts.
    let q: Vec<f32> = (0..n)
        .map(|i| {
            let (x, y) = (i % w, i / w);
            let fwd = (!fits || inside(field.fw.get(i), x, y)).then_some(field.conf[i]);
            let bwd = (!fits || inside(field.bw.get(i), x, y)).then_some(field.conf_bw[i]);
            fwd.into_iter().chain(bwd).filter(|q| q.is_finite()).reduce(f32::max).unwrap_or(f32::NAN)
        })
        .collect();
    mask_of(&q, w, h, hold_below, tile, feather, dilate)
}

/// The hold mask from a per-pixel quality `q` (0..1, NaN: no information) at
/// `w × h`: a tile whose mean quality is below `hold_below` is held (then the dilation and the
/// seam as [`hold_mask_with`]). `None` where nothing is held or `q` is of another size.
pub fn hold_mask_of(q: &[f32], w: usize, h: usize, hold_below: f32, tile: usize, feather: f32, dilate: bool) -> Option<Vec<f32>> {
    if w * h == 0 || q.len() != w * h || hold_below <= 0.0 || !hold_below.is_finite() {
        return None;
    }
    mask_of(q, w, h, hold_below, tile, feather, dilate)
}

fn mask_of(q: &[f32], w: usize, h: usize, hold_below: f32, tile: usize, feather: f32, dilate: bool) -> Option<Vec<f32>> {
    let n = w * h;
    let tile = tile.max(1);
    let (tw, th) = (w.div_ceil(tile), h.div_ceil(tile));
    let mut low = vec![false; tw * th];
    let mut qs: Vec<f32> = Vec::with_capacity(tile * tile);
    for ty in 0..th {
        for tx in 0..tw {
            qs.clear();
            for y in ty * tile..((ty + 1) * tile).min(h) {
                for x in tx * tile..((tx + 1) * tile).min(w) {
                    if let Some(v) = q.get(y * w + x).filter(|v| v.is_finite()) {
                        qs.push(*v);
                    }
                }
            }
            low[ty * tw + tx] = mean_of(&qs).is_some_and(|m| m < hold_below);
        }
    }
    if !low.iter().any(|l| *l) {
        return None;
    }
    // 3 × 3 dilation (or none).
    let held: Vec<bool> = if !dilate {
        low
    } else {
        (0..tw * th)
            .map(|i| {
                let (tx, ty) = ((i % tw) as i64, (i / tw) as i64);
                (-1..=1).any(|dy| {
                    (-1..=1).any(|dx| {
                        let (x, y) = (tx + dx, ty + dy);
                        x >= 0 && y >= 0 && x < tw as i64 && y < th as i64 && low[y as usize * tw + x as usize]
                    })
                })
            })
            .collect()
    };
    let feather = if feather.is_finite() { feather.max(0.0) } else { 0.0 };
    let reach = feather.ceil() as i64;
    let mask = (0..n)
        .map(|i| {
            let (x, y) = (i % w, i / w);
            let (tx, ty) = (x / tile, y / tile);
            if held[ty * tw + tx] {
                return 1.0;
            }
            if reach == 0 {
                return 0.0;
            }
            // The nearest held tile within the feather (tiles are at least as wide as the
            // feather in practice; neighbours two tiles away are checked for small tiles).
            let span = (reach as usize).div_ceil(tile) as i64;
            let (cx, cy) = (x as f32 + 0.5, y as f32 + 0.5);
            let mut best = 0.0f32;
            for dy in -span..=span {
                for dx in -span..=span {
                    let (ux, uy) = (tx as i64 + dx, ty as i64 + dy);
                    if ux < 0 || uy < 0 || ux >= tw as i64 || uy >= th as i64 || !held[uy as usize * tw + ux as usize] {
                        continue;
                    }
                    let (x0, y0) = ((ux as usize * tile) as f32, (uy as usize * tile) as f32);
                    let (x1, y1) = (((ux as usize + 1) * tile).min(w) as f32, ((uy as usize + 1) * tile).min(h) as f32);
                    let ddx = (x0 - cx).max(cx - x1).max(0.0);
                    let ddy = (y0 - cy).max(cy - y1).max(0.0);
                    let d = ddx.hypot(ddy);
                    best = best.max((1.0 - d / feather).clamp(0.0, 1.0));
                }
            }
            best
        })
        .collect();
    Some(mask)
}

/// The mean of `q` (`None`: empty).
fn mean_of(q: &[f32]) -> Option<f32> {
    (!q.is_empty()).then(|| (q.iter().map(|v| f64::from(*v)).sum::<f64>() / q.len() as f64) as f32)
}

/// `out` with the nearer drawing (`a` for `t < 0.5`, else `b`) shown where `mask` holds: exactly
/// where the mask is 1, mixed along the seam. Mismatched sizes leave `out` alone.
pub fn apply(out: &mut Image, a: &Image, b: &Image, t: f32, mask: &[f32]) {
    let near = if t < 0.5 { a } else { b };
    if near.data.len() != out.data.len() || mask.len() != out.data.len() {
        return;
    }
    for ((p, q), m) in out.data.iter_mut().zip(&near.data).zip(mask) {
        if *m >= 1.0 {
            *p = *q;
        } else if *m > 0.0 {
            *p = std::array::from_fn(|k| p[k] + (q[k] - p[k]) * m);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_low_tile_is_held_dilated_and_feathered() {
        let mut f = FlowField::zero(96, 64);
        // Tile (2, 1) (x 32..48, y 16..32) unmatchable.
        for y in 16..32 {
            for x in 32..48 {
                f.conf[y * 96 + x] = 0.1;
                f.conf_bw[y * 96 + x] = 0.2;
            }
        }
        let m = hold_mask(&f, 0.35, 16, 6.0).unwrap();
        let at = |x: usize, y: usize| m[y * 96 + x];
        assert_eq!(at(40, 24), 1.0);
        assert_eq!(at(17, 1), 1.0, "the 3 × 3 dilation reaches tile (1, 0)");
        assert_eq!(at(63, 47), 1.0);
        assert!(at(66, 24) > 0.0 && at(66, 24) < 1.0, "feathered seam: {}", at(66, 24));
        assert_eq!(at(80, 24), 0.0);
        assert!(hold_mask(&FlowField::zero(96, 64), 0.35, 16, 6.0).is_none(), "all confident: nothing held");
    }
}
