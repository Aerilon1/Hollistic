//! Camera Lens Blur ▸ Blur Map ▸ Prevent Foreground Bleed.
//!
//! With a blur map, each output pixel averages every source pixel inside its own iris, so a
//! blurred background pixel next to a sharp, in-focus subject picks up the subject's colours
//! and the subject gets a glowing halo outside its outline. With this option a sample `q`
//! counts towards the output pixel `p` only when it could really be seen there through the
//! lens (the usual circle-of-confusion gather rule):
//!
//! - `q` is not in front of `p` (its nearness on the map is at most `p`'s, plus a small
//!   margin), so the background behind a blurred foreground edge still shows through it; or
//! - `q`'s own blur reaches `p` (its circle of confusion covers the distance between them), so
//!   a blurred nearer object still spreads over a farther, blurrier background.
//!
//! Both tests ramp smoothly (no hard cut, so no new aliasing) and the gather is normalised by
//! the weights. The map's nearness follows the depth maps Layer ▸ Depth Blur uses: white is
//! near (Invert Blur Map flips it). Each pixel still gathers over its own iris only, so an
//! in-focus pixel stays exactly sharp and a blurred foreground doesn't spread over a sharp
//! background beyond its outline (as before: this is not a full scatter).
//!
//! Pixels whose neighbourhood (bounded per 4×4 tile) has nothing in front of them, or nothing
//! sharper than their own iris, take the plain prefix-sum gather unchanged
//! ([`Guard::gather`] returns `None`), so only the band around depth edges pays for the
//! per-sample weights.

use effectcraft_raster::Px;
use rayon::prelude::*;

/// How much nearer (in blur-map units: 1 = the map's full range from the focal distance) a
/// sample may be before it counts as in front, and the ramp over which it then fades out.
const FRONT_START: f32 = 0.05;
const FRONT_RAMP: f32 = 0.10;

/// One iris level's samples in span order: distance from the centre (iris space, Aspect Ratio
/// undone), Diffraction Fringe weight, and the weight of the same offset in the level below
/// (0 outside it), so one pass gathers both levels a pixel blends.
struct Iris {
    spans: Vec<(i64, i64, i64)>,
    dist: Vec<f32>,
    weight: Vec<f32>,
    below: Vec<f32>,
    radius: f32,
}

/// Fringe weight of every sample of an iris (outer spans, inner spans), in span order.
fn weights(outer: &[(i64, i64, i64)], inner: &[(i64, i64, i64)], fringe: (f64, f64)) -> Vec<f32> {
    let mut out = Vec::new();
    for &(dy, l, rr) in outer {
        let inn = inner.iter().find(|s| s.0 == dy);
        for dx in l..=rr {
            out.push(match inn {
                _ if inner.is_empty() => 1.0,
                Some(&(_, il, ir)) if (il..=ir).contains(&dx) => fringe.0 as f32,
                _ => fringe.1 as f32,
            });
        }
    }
    out
}

/// The occlusion-aware gather for one Camera Lens Blur render.
pub(crate) struct Guard<'a> {
    /// Nearness with non-finite values at the focal distance.
    near: Vec<f32>,
    blur: &'a [f32],
    w: usize,
    h: usize,
    repeat: bool,
    /// Full blur radius in pixels (blur amount 1).
    r: f32,
    /// Per [`TILE`]² tile: the greatest nearness within reach of the largest iris (at least
    /// its bounding box around any of the tile's pixels).
    front: Vec<f32>,
    /// Per tile: the least blur amount within the same reach.
    least: Vec<f32>,
    /// Tiles per row.
    tw: usize,
    irises: Vec<Iris>,
}

impl<'a> Guard<'a> {
    /// `near`: signed nearness per pixel (0 at the focal distance, positive nearer); `blur`:
    /// blur amount 0…1; `irises`: (outer, inner) spans per level, `radii` their radii;
    /// `fringe`: the inner / ring weights when an iris has inner spans.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        near: &[f32],
        blur: &'a [f32],
        (w, h): (usize, usize),
        repeat: bool,
        r: f64,
        aspect: f64,
        irises: &[(Vec<(i64, i64, i64)>, Vec<(i64, i64, i64)>)],
        radii: &[f64],
        fringe: (f64, f64),
    ) -> Self {
        let asp = if aspect > 0.0 && (aspect - 1.0).abs() > 1e-6 { aspect } else { 1.0 };
        let all: Vec<Vec<f32>> = irises.iter().map(|(o, i)| weights(o, i, fringe)).collect();
        let levels: Vec<Iris> = irises
            .iter()
            .zip(radii)
            .enumerate()
            .map(|(k, ((outer, _), &radius))| {
                // The level below's spans, each with the index of its first sample.
                let below_of = k.checked_sub(1).and_then(|j| irises.get(j).zip(all.get(j)));
                let mut lower = Vec::new();
                if let Some(((o, _), _)) = below_of {
                    let mut at = 0usize;
                    for &(dy, l, rr) in o {
                        lower.push((dy, l, rr, at));
                        at += (rr - l + 1).max(0) as usize;
                    }
                }
                let (mut dist, mut below) = (Vec::new(), Vec::new());
                for &(dy, l, rr) in outer {
                    let low = lower.iter().find(|s| s.0 == dy);
                    for dx in l..=rr {
                        dist.push(((dx as f64 / asp).powi(2) + (dy as f64).powi(2)).sqrt() as f32);
                        below.push(match (low, below_of) {
                            (Some(&(_, ll, lr, at)), Some((_, wl))) if (ll..=lr).contains(&dx) => wl.get(at + (dx - ll) as usize).copied().unwrap_or(0.0),
                            _ => 0.0,
                        });
                    }
                }
                let weight = all.get(k).cloned().unwrap_or_default();
                Iris { spans: outer.clone(), dist, weight, below, radius: radius as f32 }
            })
            .collect();
        let (mut hx, mut hy) = (0i64, 0i64);
        for i in &levels {
            for &(dy, l, rr) in &i.spans {
                hx = hx.max(l.abs()).max(rr.abs());
                hy = hy.max(dy.abs());
            }
        }
        let (dx, dy) = ((hx as usize).div_ceil(TILE), (hy as usize).div_ceil(TILE));
        let near: Vec<f32> = near.par_iter().map(|&v| if v.is_finite() { v } else { 0.0 }).collect();
        let front = tile_reach(&near, w, h, (dx, dy), f32::NEG_INFINITY, f32::max);
        let least = tile_reach(blur, w, h, (dx, dy), f32::INFINITY, f32::min);
        Guard { near, blur, w, h, repeat, r: r as f32, front, least, tw: w.div_ceil(TILE), irises: levels }
    }

    /// Premultiplied, weight-normalised gathers of `src` at (`x`, `y`) over iris level `k` and
    /// the level below, or `None` where every sample would count fully (the plain gather is
    /// exact there).
    pub(crate) fn gather(&self, src: &[Px], k: usize, x: usize, y: usize) -> Option<([f64; 4], [f64; 4])> {
        let iris = self.irises.get(k)?;
        let p = y * self.w + x;
        let np = *self.near.get(p)?;
        let t = y / TILE * self.tw + x / TILE;
        if *self.front.get(t)? <= np + FRONT_START || *self.least.get(t)? * self.r >= iris.radius + 1.0 {
            return None;
        }
        let (w, h) = (self.w as i64, self.h as i64);
        // behind = clamp(1 − (nq − np − FRONT_START) / FRONT_RAMP) = clamp(c0 − nq · inv).
        let (inv, c0) = (1.0 / FRONT_RAMP, 1.0 + (np + FRONT_START) / FRONT_RAMP);
        let r = self.r;
        // Sums for this level and the one below: r, g, b, a, weight.
        let (mut hi, mut lo) = ([0.0f32; 5], [0.0f32; 5]);
        let mut one = |px: &Px, nq: f32, bq: f32, d: f32, fw: f32, fb: f32| {
            let behind = (c0 - nq * inv).clamp(0.0, 1.0);
            // `max` ignores a NaN reach (a NaN blur amount).
            let v = behind.max((bq * r - d + 1.0).clamp(0.0, 1.0));
            let (a, b) = (fw * v, fb * v);
            for c in 0..4 {
                hi[c] += px[c] * a;
                lo[c] += px[c] * b;
            }
            hi[4] += a;
            lo[4] += b;
        };
        // Transparent samples outside the frame (without Repeat Edge Pixels) only weigh.
        let (mut edge_hi, mut edge_lo) = (0.0f32, 0.0f32);
        let mut i = 0usize;
        for &(dy, l, rr) in &iris.spans {
            let n = (rr - l + 1).max(0) as usize;
            let (Some(fws), Some(fbs), Some(ds)) = (iris.weight.get(i..i + n), iris.below.get(i..i + n), iris.dist.get(i..i + n)) else {
                return None;
            };
            i += n;
            let mut yy = y as i64 + dy;
            if yy < 0 || yy >= h {
                if !self.repeat {
                    edge_hi += fws.iter().sum::<f32>();
                    edge_lo += fbs.iter().sum::<f32>();
                    continue;
                }
                yy = yy.clamp(0, h - 1);
            }
            let row = yy as usize * self.w;
            let (Some(srow), Some(nrow), Some(brow)) = (src.get(row..row + self.w), self.near.get(row..row + self.w), self.blur.get(row..row + self.w)) else {
                return None;
            };
            // The samples inside the frame in one run; those outside repeat the edge pixel or
            // are transparent.
            let (x0, x1) = (x as i64 + l, x as i64 + rr);
            let (a, b) = (x0.max(0), x1.min(w - 1));
            if x0 < a || x1 > b {
                for (j, ((&fw, &fb), &d)) in fws.iter().zip(fbs).zip(ds).enumerate() {
                    let xx = x0 + j as i64;
                    if xx >= a && xx <= b {
                        continue;
                    }
                    if !self.repeat {
                        edge_hi += fw;
                        edge_lo += fb;
                        continue;
                    }
                    let e = xx.clamp(0, w - 1) as usize;
                    if let (Some(px), Some(&nq), Some(&bq)) = (srow.get(e), nrow.get(e), brow.get(e)) {
                        one(px, nq, bq, d, fw, fb);
                    }
                }
            }
            if a <= b {
                let (a, b, off) = (a as usize, b as usize, (a - x0) as usize);
                let (Some(sp), Some(nr), Some(br), Some(fw), Some(fb), Some(dd)) =
                    (srow.get(a..=b), nrow.get(a..=b), brow.get(a..=b), fws.get(off..), fbs.get(off..), ds.get(off..))
                else {
                    return None;
                };
                for (((((px, &nq), &bq), &d), &fw), &fb) in sp.iter().zip(nr).zip(br).zip(dd).zip(fw).zip(fb) {
                    one(px, nq, bq, d, fw, fb);
                }
            }
        }
        hi[4] += edge_hi;
        lo[4] += edge_lo;
        let norm = |s: [f32; 5]| -> Option<[f64; 4]> { (s[4] > 1e-6).then(|| std::array::from_fn(|c| f64::from(s[c] / s[4]))) };
        Some((norm(hi)?, norm(lo).unwrap_or([0.0; 4])))
    }
}

/// Tile size of the neighbourhood bounds.
const TILE: usize = 4;

/// `pick` (max or min, starting from `init`) of `v` (`w`×`h`) per [`TILE`]² tile, then over
/// ±`dx`, ±`dy` tiles: a bound for any pixel of a tile over ±`dx`·TILE, ±`dy`·TILE pixels.
fn tile_reach(v: &[f32], w: usize, h: usize, (dx, dy): (usize, usize), init: f32, pick: impl Fn(f32, f32) -> f32 + Copy + Send + Sync) -> Vec<f32> {
    let (tw, th) = (w.div_ceil(TILE), h.div_ceil(TILE));
    let tiles: Vec<f32> = (0..th)
        .into_par_iter()
        .flat_map_iter(|ty| {
            let mut row = vec![init; tw];
            for y in ty * TILE..((ty + 1) * TILE).min(h) {
                for (t, px) in row.iter_mut().zip(v.get(y * w..(y + 1) * w).unwrap_or(&[]).chunks(TILE)) {
                    *t = px.iter().fold(*t, |a, &b| pick(a, b));
                }
            }
            row
        })
        .collect();
    let along = |src: &[f32], x: usize, y: usize, horizontal: bool| {
        let (n, d, at) = if horizontal { (tw, dx, x) } else { (th, dy, y) };
        (at.saturating_sub(d)..(at + d + 1).min(n))
            .filter_map(|i| if horizontal { src.get(y * tw + i) } else { src.get(i * tw + x) })
            .fold(init, |a, &b| pick(a, b))
    };
    let horiz: Vec<f32> = (0..tw * th).into_par_iter().map(|i| along(&tiles, i % tw.max(1), i / tw.max(1), true)).collect();
    (0..tw * th).into_par_iter().map(|i| along(&horiz, i % tw.max(1), i / tw.max(1), false)).collect()
}

#[cfg(test)]
mod tests {
    use crate::util::gen_image;
    use crate::{Buf, EffectEnv, EffectHost, LayerPixels};
    use effectcraft_keyframe::Value;
    use effectcraft_raster::Image;

    /// Hands the effect a fixed blur map as layer 1.
    struct Map(Image);
    impl EffectHost for Map {
        fn layer(&self, _: u64, _: bool) -> Option<LayerPixels> {
            let size = [self.0.width as f64, self.0.height as f64];
            Some(LayerPixels { buf: Buf { img: self.0.clone(), offset: [0.0; 2], scale: 1.0, draw_scale: 1.0 }, size })
        }
        fn audio(&self, _: u64, _: f64, _: usize, _: u32) -> Option<Vec<f32>> {
            None
        }
    }

    fn grey(v: f32) -> [f32; 4] {
        [v, v, v, 1.0]
    }

    /// A dark, finely textured background (mean 0.15).
    fn texture(x: usize, y: usize) -> f32 {
        0.1 + 0.1 * ((x * 7 + y * 13) % 5) as f32 / 4.0
    }

    fn dist(x: usize, y: usize, c: f64) -> f64 {
        ((x as f64 - c).powi(2) + (y as f64 - c).powi(2)).sqrt()
    }

    /// Camera Lens Blur (radius 10, edges repeated) of `img` with blur map `map`.
    fn blur(img: &Image, map: &Image, focal: f64, prevent: Option<bool>) -> Image {
        blur_with(img, map, focal, prevent, &[])
    }

    fn blur_with(img: &Image, map: &Image, focal: f64, prevent: Option<bool>, more: &[(&str, Value)]) -> Image {
        let mut vals = vec![
            ("blurRadius", crate::num(10.0)),
            ("repeatEdge", Value::Bool(true)),
            ("blurMap/blurMapLayer", Value::Layer(Some(1))),
            ("blurMap/blurFocalDistance", crate::num(focal)),
        ];
        if let Some(p) = prevent {
            vals.push(("blurMap/preventBleed", Value::Bool(p)));
        }
        vals.extend(more.iter().cloned());
        let host = Map(map.clone());
        crate::run_fx("ec.blur.cameralens", &vals, img.clone(), 0.0, EffectEnv { host: Some(&host), ..Default::default() }).img
    }

    /// A bright disc (radius 20) on the textured background, and a map with the disc at
    /// nearness `disc` and the background at `bg`.
    fn scene(disc: f32, bg: f32) -> (Image, Image) {
        let img = gen_image(96, 96, |x, y| if dist(x, y, 48.0) < 20.0 { grey(1.0) } else { grey(texture(x, y)) });
        let map = gen_image(96, 96, |x, y| grey(if dist(x, y, 48.0) < 20.0 { disc } else { bg }));
        (img, map)
    }

    /// Mean brightness of the pixels at distance `lo`…`hi` from the disc's centre.
    fn mean(img: &Image, lo: f64, hi: f64) -> f32 {
        let (mut s, mut n) = (0.0, 0.0);
        for y in 0..96 {
            for x in 0..96 {
                if (lo..hi).contains(&dist(x, y, 48.0)) {
                    s += img.get(x as i64, y as i64)[0];
                    n += 1.0;
                }
            }
        }
        s / n
    }

    /// The reported halo: a sharp, in-focus subject in front of a blurred background. With the
    /// option the background just outside the subject keeps its own blurred brightness; the
    /// subject stays sharp either way.
    #[test]
    fn sharp_subject_does_not_glow_into_the_blurred_background() {
        let (img, map) = scene(1.0, 0.0);
        let off = blur(&img, &map, 255.0, None);
        let on = blur(&img, &map, 255.0, Some(true));
        let halo = |o: &Image| mean(o, 21.0, 28.0) - mean(o, 40.0, 1e9);
        let (h_off, h_on) = (halo(&off), halo(&on));
        eprintln!("halo (ring 1-8 px outside the disc minus far background): off {h_off:.4}, on {h_on:.4}");
        assert!(h_off > 0.1, "the plain gather glows: {h_off}");
        assert!(h_on.abs() < 0.01, "no glow with Prevent Foreground Bleed: {h_on}");
        for y in 0..96 {
            for x in 0..96 {
                if dist(x, y, 48.0) < 19.0 {
                    assert_eq!(on.get(x as i64, y as i64), img.get(x as i64, y as i64), "in focus stays sharp at {x},{y}");
                }
            }
        }
        // Off is the plain gather: the same as a project saved before the option existed.
        assert_eq!(blur(&img, &map, 255.0, Some(false)).data, off.data);
        // The same with a stretched, rounded iris with Diffraction Fringe in linear light.
        let more = [
            ("irisProperties/diffractionFringe", crate::num(200.0)),
            ("irisProperties/irisAspectRatio", crate::num(1.5)),
            ("irisProperties/irisRoundness", crate::num(50.0)),
            ("useLinear", Value::Bool(true)),
        ];
        let (off, on) = (blur_with(&img, &map, 255.0, None, &more), blur_with(&img, &map, 255.0, Some(true), &more));
        let (h_off, h_on) = (halo(&off), halo(&on));
        eprintln!("halo with fringe / aspect / linear: off {h_off:.4}, on {h_on:.4}");
        assert!(h_off > 0.1 && h_on.abs() < 0.01, "{h_off} {h_on}");
    }

    /// A blurred subject in front of a blurred background still spreads over it (its circle of
    /// confusion reaches the background pixels), like the plain gather.
    #[test]
    fn blurred_foreground_still_spreads_over_the_background() {
        let (img, map) = scene(1.0, 0.0);
        let off = blur(&img, &map, 127.5, None);
        let on = blur(&img, &map, 127.5, Some(true));
        let (r_off, r_on) = (mean(&off, 21.0, 28.0), mean(&on, 21.0, 28.0));
        assert!(r_on > mean(&on, 40.0, 1e9) + 0.1, "spreads: {r_on}");
        assert!((r_on - r_off).abs() < 0.02, "{r_on} vs {r_off}");
    }

    /// Nothing nearer and sharper around a pixel: the plain gather, bit for bit (a blurred
    /// foreground over a sharp background, a gentle depth ramp).
    #[test]
    fn without_occluders_the_result_is_unchanged() {
        let (img, map) = scene(1.0, 0.0);
        assert_eq!(blur(&img, &map, 0.0, Some(true)).data, blur(&img, &map, 0.0, None).data);
        let ramp = gen_image(96, 96, |x, _| grey(0.3 + 0.0005 * x as f32));
        assert_eq!(blur(&img, &ramp, 200.0, Some(true)).data, blur(&img, &ramp, 200.0, None).data);
    }

    /// The tile bound covers every pixel's reach: at least the direct maximum over ±reach,
    /// at most the maximum over ±(reach + a tile).
    #[test]
    fn tile_reach_bounds_every_pixels_neighbourhood() {
        let (w, h) = (37usize, 23usize);
        let v: Vec<f32> = (0..w * h).map(|i| ((i * 7919) % 101) as f32).collect();
        let direct = |x: usize, y: usize, rx: usize, ry: usize| {
            let mut m = f32::NEG_INFINITY;
            for yy in y.saturating_sub(ry)..(y + ry + 1).min(h) {
                for xx in x.saturating_sub(rx)..(x + rx + 1).min(w) {
                    m = m.max(v[yy * w + xx]);
                }
            }
            m
        };
        for (hx, hy) in [(0, 0), (1, 2), (3, 3), (5, 1), (40, 30)] {
            let (dx, dy) = (usize::div_ceil(hx, super::TILE), usize::div_ceil(hy, super::TILE));
            let tiles = super::tile_reach(&v, w, h, (dx, dy), f32::NEG_INFINITY, f32::max);
            for y in 0..h {
                for x in 0..w {
                    let t = tiles[y / super::TILE * w.div_ceil(super::TILE) + x / super::TILE];
                    assert!(t >= direct(x, y, hx, hy), "{hx},{hy} at {x},{y}");
                    assert!(t <= direct(x, y, hx + 2 * super::TILE, hy + 2 * super::TILE), "{hx},{hy} at {x},{y}");
                }
            }
        }
    }

    /// 4K timing (radius 14, three in-focus subjects on a blurred background): run with
    /// `cargo test -p effectcraft-effects --lib lens_bleed -- --ignored --nocapture`.
    #[test]
    #[ignore = "bench: prints timings, run with --ignored --nocapture"]
    fn timing_4k() {
        let (w, h) = (3840usize, 2160usize);
        let subjects = [(1000.0, 1300.0, 380.0, 820.0), (1900.0, 1250.0, 420.0, 900.0), (2900.0, 1400.0, 360.0, 760.0)];
        let inside = |x: usize, y: usize| subjects.iter().any(|&(cx, cy, rx, ry)| ((x as f64 - cx) / rx).powi(2) + ((y as f64 - cy) / ry).powi(2) < 1.0);
        let img = gen_image(w as u32, h as u32, |x, y| if inside(x, y) { grey(0.9 - 0.3 * (x % 3) as f32 / 2.0) } else { grey(texture(x, y)) });
        let map = gen_image(w as u32, h as u32, |x, y| grey(if inside(x, y) { 0.95 } else { 0.1 + 0.3 * y as f32 / h as f32 }));
        let host = Map(map);
        let time = |prevent: bool| {
            let vals = [
                ("blurRadius", crate::num(14.0)),
                ("repeatEdge", Value::Bool(true)),
                ("blurMap/blurMapLayer", Value::Layer(Some(1))),
                ("blurMap/blurFocalDistance", crate::num(242.0)),
                ("blurMap/preventBleed", Value::Bool(prevent)),
            ];
            let t = std::time::Instant::now();
            let _ = crate::run_fx("ec.blur.cameralens", &vals, img.clone(), 0.0, EffectEnv { host: Some(&host), ..Default::default() });
            t.elapsed().as_secs_f64()
        };
        // Interleaved, best of five each (the machine may be busy).
        let (mut off, mut on) = (f64::INFINITY, f64::INFINITY);
        for _ in 0..5 {
            off = off.min(time(false));
            on = on.min(time(true));
        }
        eprintln!("4K radius 14: off {off:.3} s, on {on:.3} s ({:.2}x)", on / off);
    }
}
