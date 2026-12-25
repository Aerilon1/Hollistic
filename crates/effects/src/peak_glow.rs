//! Peak Glow (`ec.stylize.peakglow`): a long, intense glow computed in a
//! squared space, so small and thin bright things glow almost as strongly as large ones.
//!
//! A linear glow (a sum of blurs) gives every bright pixel the same share of light, so a thin
//! line or a small spark glows faintly next to a large bright area. Here the glow is the blur of
//! the squared source, taken back to the square root: `G = Exposure × (K ∗ src²)^½`, with an
//! inverse-square kernel `K(r) = c / max(r, r0)² × T(r / Radius)`. Bright pixels dominate their
//! neighbourhood, so a 4 px spark and a 200 px disc throw glows of similar brightness just
//! outside their edges, while the effect stays linear in Exposure and in the source's brightness
//! (a uniform field of value `v` glows `≈ 1.55 v` at Radius 150; the plug-in 1.39 v).
//!
//! The model was fitted on a deep glow plug-in's response (After Effects 2020 renders of dots
//! from 2 to 64 px, a bar, discs, edges and uniform fields at Radius 50 to 610 and Spread 10 to
//! 100): the glow reaches about half of Radius; Spread shapes the taper `T` ([`fit::taper`]):
//! below 33 the reach shortens (0.25 × Radius at Spread 10), at 33 it fades linearly to 0.55 ×
//! Radius, at 100 the light stays strong almost to the end of its reach (0.56 × Radius).
//!
//! The source is the layer's premultiplied colour and alpha, gated by Threshold on the largest
//! straight colour channel: at or above it a pixel glows fully; below it Threshold Smooth lets
//! `min(1, k × value)` of it through ([`fit::smooth_factor`], measured), else nothing. Composite
//! ▸ Screen (`s + G − s·min(G, 1)` per premultiplied channel) or Add. The glow stays within the
//! layer's bounds (no padding).
//!
//! The convolution runs by FFT on a buffer padded by the kernel's reach (no wrap-around), the
//! four channels packed into two complex planes.

use std::sync::Arc;

use effectcraft_keyframe::Value;
use effectcraft_raster::{Image, Px};
use rayon::prelude::*;
use rustfft::num_complex::Complex32;
use rustfft::{Fft, FftPlanner};

use crate::util::unpremul;
use crate::{Buf, EffectCtx, EffectSpec, Params, num, p, popup, slider};

pub const ID: &str = "ec.stylize.peakglow";

/// Composite popup (append-only).
pub const COMPOSITES: [&str; 2] = ["Screen", "Add"];

/// The largest padded FFT plane (pixels): 48 Mpx (two complex planes of 384 MB each).
pub const MAX_FFT_PX: usize = 48_000_000;

pub fn specs() -> Vec<EffectSpec> {
    vec![EffectSpec {
        id: ID,
        name: "Peak Glow",
        category: "Stylize",
        params: vec![
            p("radius", "Radius", num(150.0), slider(0.0, 2000.0, 0.0, 1000.0, 1)),
            p("exposure", "Exposure", num(1.0), slider(0.0, 10.0, 0.0, 5.0, 2)),
            p("threshold", "Threshold", num(0.0), slider(0.0, 500.0, 0.0, 200.0, 1)),
            p("thresholdSmooth", "Threshold Smooth", num(0.0), slider(0.0, 100.0, 0.0, 100.0, 1)),
            p("spread", "Spread", num(33.0), slider(0.01, 100.0, 0.01, 100.0, 1)),
            p("composite", "Composite", Value::Enum(0), popup(&COMPOSITES)),
        ],
        render,
        gpu: false,
        float: true,
    }]
}

/// The fitted model (see the module docs and `aep-work` notes for the data).
pub mod fit {
    /// Kernel amplitude `c` (per squared value and pixel², at r ≥ r0) and its core radius.
    pub const C: f64 = 0.10;
    pub const R0: f64 = 1.2;

    /// The taper's reach `H` (× Radius), steepness `n` and power `m` for Spread `s`.
    pub fn taper_shape(s: f64) -> (f64, f64, f64) {
        const PTS: [(f64, f64, f64, f64); 5] =
            [(0.01, 0.03, 1.0, 2.5), (10.0, 0.25, 1.0, 2.5), (20.0, 0.42, 2.0, 2.5), (33.0, 0.55, 1.0, 1.0), (100.0, 0.56, 8.0, 0.5)];
        let s = if s.is_finite() { s.clamp(0.01, 100.0) } else { 33.0 };
        for w in PTS.windows(2) {
            let (a, b) = (w[0], w[1]);
            if s <= b.0 {
                let t = (s - a.0) / (b.0 - a.0);
                return (a.1 + (b.1 - a.1) * t, a.2 + (b.2 - a.2) * t, a.3 + (b.3 - a.3) * t);
            }
        }
        (PTS[4].1, PTS[4].2, PTS[4].3)
    }

    /// `T(u)` for `u = r / Radius` with the shape of [`taper_shape`].
    pub fn taper(u: f64, shape: (f64, f64, f64)) -> f64 {
        let (h, n, m) = shape;
        if h <= 0.0 {
            return 0.0;
        }
        let x = (u / h).clamp(0.0, 1.0);
        (1.0 - x.powf(n)).max(0.0).powf(m)
    }

    /// Threshold Smooth (0..1) as the factor `k` below the threshold (`min(1, k × value)`):
    /// measured 0.28 at 20 %, 0.69 at 50 %, 1.07 at 100 %.
    pub fn smooth_factor(s: f64) -> f64 {
        let s = s.clamp(0.0, 1.0);
        if s <= 0.2 {
            s / 0.2 * 0.28
        } else if s <= 0.5 {
            0.28 + (s - 0.2) / 0.3 * 0.41
        } else {
            0.69 + (s - 0.5) / 0.5 * 0.38
        }
    }
}

/// What one render needs.
#[derive(Clone, Debug, PartialEq)]
pub struct Plan {
    /// Radius in buffer pixels.
    pub radius: f64,
    /// The taper (reach × Radius, steepness, power).
    pub shape: (f64, f64, f64),
    /// Buffer pixels per layer pixel.
    pub scale: f64,
    /// Exposure (a gain).
    pub gain: f32,
    /// Threshold (a fraction of white) and the smooth factor below it.
    pub threshold: f32,
    pub smooth: f32,
    /// Composite ▸ Add.
    pub add: bool,
}

impl Plan {
    /// The kernel's reach in buffer pixels.
    pub fn reach(&self) -> usize {
        let r = (self.shape.0 * self.radius).ceil();
        if r.is_finite() && r > 0.0 { r as usize } else { 0 }
    }

    /// The kernel at buffer offset (`dx`, `dy`): the layer-pixel kernel at `d / scale`, times
    /// the layer pixels one buffer pixel stands for (`1 / scale²`).
    pub fn kernel(&self, dx: f64, dy: f64) -> f64 {
        let d = (dx * dx + dy * dy).sqrt() / self.scale;
        let r_layer = self.radius / self.scale;
        if r_layer <= 0.0 {
            return 0.0;
        }
        fit::C / d.max(fit::R0).powi(2) * fit::taper(d / r_layer, self.shape) / (self.scale * self.scale)
    }
}

fn finite_or_zero(v: f64) -> f64 {
    if v.is_finite() { v } else { 0.0 }
}

/// The plan for parameters `pr` at buffer scale `scale`.
pub fn plan(pr: &Params, scale: f64) -> Plan {
    let scale = if scale.is_finite() && scale > 0.0 { scale } else { 1.0 };
    let radius = pr.f("radius").clamp(0.0, 2000.0) * scale;
    Plan {
        radius: if radius.is_finite() { radius } else { 0.0 },
        shape: fit::taper_shape(pr.f("spread")),
        scale,
        // A non-finite Exposure or Threshold Smooth is 0 (NaN made
        // every pixel NaN).
        gain: finite_or_zero(pr.f("exposure")).clamp(0.0, 10.0) as f32,
        threshold: (pr.f("threshold") / 100.0).max(0.0) as f32,
        smooth: fit::smooth_factor(finite_or_zero(pr.f("thresholdSmooth")) / 100.0) as f32,
        add: pr.e("composite") == 1,
    }
}

/// The squared, gated source of one pixel.
pub fn raise(pl: &Plan, px: Px) -> Px {
    let mut f = 1.0f32;
    if pl.threshold > 0.0 {
        let (c, _) = unpremul(px);
        let v = c[0].max(c[1]).max(c[2]);
        if v < pl.threshold {
            f = (pl.smooth * v).clamp(0.0, 1.0);
        }
    }
    px.map(|c| {
        let v = c.max(0.0) * f;
        v * v
    })
}

/// The smallest `n' ≥ n` of the form 2^a 3^b 5^c (fast FFT sizes).
pub fn fft_size(n: usize) -> usize {
    let mut m = n.max(1);
    loop {
        let mut k = m;
        for f in [2, 3, 5] {
            while k.is_multiple_of(f) {
                k /= f;
            }
        }
        if k == 1 {
            return m;
        }
        m += 1;
    }
}

/// In-place 2-D FFT of a `w` × `h` row-major plane (rows, then columns through a transpose).
fn fft2(data: &mut [Complex32], w: usize, h: usize, rows: &Arc<dyn Fft<f32>>, cols: &Arc<dyn Fft<f32>>) {
    data.par_chunks_mut(w).for_each(|row| rows.process(row));
    let mut t = vec![Complex32::new(0.0, 0.0); w * h];
    t.par_chunks_mut(h).enumerate().for_each(|(x, col)| {
        for (y, v) in col.iter_mut().enumerate() {
            *v = data[y * w + x];
        }
    });
    t.par_chunks_mut(h).for_each(|col| cols.process(col));
    data.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        for (x, v) in row.iter_mut().enumerate() {
            *v = t[x * h + y];
        }
    });
}

/// `K ∗ y` for the four channels of `y` (zero outside), `K` from `pl`. `None` when the padded
/// plane would exceed [`MAX_FFT_PX`].
pub fn convolve(pl: &Plan, y: &Image) -> Option<Image> {
    use std::collections::VecDeque;
    use std::sync::{Mutex, OnceLock, PoisonError};

    #[derive(Clone, Copy, PartialEq, Eq)]
    struct KernelKey {
        pw: usize,
        ph: usize,
        radius: u64,
        shape: (u64, u64, u64),
        scale: u64,
    }
    type KernelCache = Mutex<VecDeque<(KernelKey, Arc<Vec<Complex32>>)>>;
    type Plans = (Arc<dyn Fft<f32>>, Arc<dyn Fft<f32>>, Arc<dyn Fft<f32>>, Arc<dyn Fft<f32>>);

    static PLANNER: OnceLock<Mutex<FftPlanner<f32>>> = OnceLock::new();
    static KERNELS: OnceLock<KernelCache> = OnceLock::new();

    let (w, h) = (y.width as usize, y.height as usize);
    let reach = pl.reach();
    let (pw, ph) = (fft_size(w + reach + 1), fft_size(h + reach + 1));
    if pw.checked_mul(ph)? > MAX_FFT_PX {
        return None;
    }
    let (fr, fc, ir, ic): Plans = {
        let mut p = PLANNER.get_or_init(|| Mutex::new(FftPlanner::new())).lock().unwrap_or_else(PoisonError::into_inner);
        (p.plan_fft_forward(pw), p.plan_fft_forward(ph), p.plan_fft_inverse(pw), p.plan_fft_inverse(ph))
    };
    let kkey =
        KernelKey { pw, ph, radius: pl.radius.to_bits(), shape: (pl.shape.0.to_bits(), pl.shape.1.to_bits(), pl.shape.2.to_bits()), scale: pl.scale.to_bits() };
    let cache = KERNELS.get_or_init(|| Mutex::new(VecDeque::with_capacity(4)));
    let k: Arc<Vec<Complex32>> = {
        let mut c = cache.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(pos) = c.iter().position(|(key, _)| *key == kkey) {
            let entry = c.remove(pos)?;
            let arc = entry.1.clone();
            c.push_back(entry);
            arc
        } else {
            drop(c);
            // The kernel, centred on (0, 0) with wrap-around offsets.
            let mut k = vec![Complex32::new(0.0, 0.0); pw * ph];
            let reach_i = reach as isize;
            k.par_chunks_mut(pw).enumerate().for_each(|(yy, row)| {
                let dy = if yy <= ph / 2 { yy as isize } else { yy as isize - ph as isize };
                if dy.abs() > reach_i {
                    return;
                }
                for (xx, v) in row.iter_mut().enumerate() {
                    let dx = if xx <= pw / 2 { xx as isize } else { xx as isize - pw as isize };
                    if dx.abs() <= reach_i {
                        *v = Complex32::new(pl.kernel(dx as f64, dy as f64) as f32, 0.0);
                    }
                }
            });
            fft2(&mut k, pw, ph, &fr, &fc);
            let arc = Arc::new(k);
            let mut c = cache.lock().unwrap_or_else(PoisonError::into_inner);
            c.retain(|(key, _)| *key != kkey);
            if c.len() >= 4 {
                c.pop_front();
            }
            c.push_back((kkey, arc.clone()));
            arc
        }
    };
    let plane = |a: usize, b: usize| {
        let mut p = vec![Complex32::new(0.0, 0.0); pw * ph];
        p.par_chunks_mut(pw).enumerate().for_each(|(yy, row)| {
            if yy < h {
                for x in 0..w {
                    let s = y.data[yy * w + x];
                    row[x] = Complex32::new(s[a], s[b]);
                }
            }
        });
        p
    };
    let mut out = Image::new(y.width, y.height);
    let norm = 1.0 / (pw * ph) as f32;
    for (pair, (a, b)) in [(0usize, 1usize), (2, 3)].into_iter().enumerate() {
        let mut p = plane(a, b);
        fft2(&mut p, pw, ph, &fr, &fc);
        p.par_iter_mut().zip(k.par_iter()).for_each(|(v, kk)| *v *= *kk);
        fft2(&mut p, pw, ph, &ir, &ic);
        out.data.par_chunks_mut(w).enumerate().for_each(|(yy, row)| {
            for (x, o) in row.iter_mut().enumerate() {
                let v = p[yy * pw + x] * norm;
                o[2 * pair] = v.re;
                o[2 * pair + 1] = v.im;
            }
        });
    }
    Some(out)
}

/// The glow of `src` (premultiplied, the working values) composited over it; `None` when the
/// buffer is too large for the FFT plane budget.
pub fn glow_image(pl: &Plan, src: &Image) -> Option<Image> {
    let mut y = Image::new(src.width, src.height);
    y.data.par_iter_mut().zip(src.data.par_iter()).for_each(|(o, s)| *o = raise(pl, *s));
    let u = convolve(pl, &y)?;
    let mut out = src.clone();
    out.data.par_iter_mut().zip(u.data.par_iter()).for_each(|(o, g)| {
        let s = *o;
        let gl = g.map(|v| pl.gain * v.max(0.0).sqrt());
        *o = if pl.add {
            let mut r: Px = std::array::from_fn(|i| s[i] + gl[i]);
            r[3] = r[3].clamp(0.0, 1.0);
            r
        } else {
            // Screen; a glow above 1 replaces the pixel (s + g − s·1 = g); alpha stays ≤ 1.
            let mut r: Px = std::array::from_fn(|i| s[i] + gl[i] - s[i] * gl[i].min(1.0));
            r[3] = r[3].clamp(0.0, 1.0);
            r
        };
    });
    Some(out)
}

fn render(ctx: &EffectCtx, mut b: Buf) -> Buf {
    if b.img.is_empty() {
        return b;
    }
    let pl = plan(ctx.params, b.scale);
    if pl.gain <= 0.0 || pl.reach() == 0 {
        return b;
    }
    if let Some(img) = glow_image(&pl, &b.img) {
        b.img = img;
    }
    b
}

#[cfg(test)]
mod tests {
    use super::*;

    fn params(vals: &[(&str, f64)]) -> Params {
        let mut pr = Params::default();
        for s in specs() {
            for ps in s.params {
                pr.values.insert(ps.id.to_string(), ps.default);
            }
        }
        for (k, v) in vals {
            pr.values.insert((*k).to_string(), Value::Scalar(*v));
        }
        pr
    }

    #[test]
    fn fft_sizes_are_smooth() {
        assert_eq!(fft_size(1), 1);
        assert_eq!(fft_size(7), 8);
        assert_eq!(fft_size(3841), 3888);
    }

    #[test]
    fn the_fft_convolution_matches_a_direct_sum() {
        let pl = plan(&params(&[("radius", 30.0)]), 1.0);
        let mut y = Image::new(40, 30);
        y.data[15 * 40 + 20] = [1.0, 0.5, 0.25, 1.0];
        y.data[5 * 40 + 3] = [0.3, 0.3, 0.3, 1.0];
        let u = convolve(&pl, &y).unwrap();
        for (x, yy) in [(20usize, 15usize), (25, 15), (0, 0), (39, 29), (10, 20)] {
            let mut want = [0.0f64; 4];
            for (i, s) in y.data.iter().enumerate() {
                let (sx, sy) = ((i % 40) as f64, (i / 40) as f64);
                let k = pl.kernel(x as f64 - sx, yy as f64 - sy);
                for c in 0..4 {
                    want[c] += k * f64::from(s[c]);
                }
            }
            let got = u.data[yy * 40 + x];
            for c in 0..4 {
                assert!((f64::from(got[c]) - want[c]).abs() < 1e-4, "({x}, {yy}) {c}: {} vs {}", got[c], want[c]);
            }
        }
    }

    #[test]
    fn half_scale_buffers_glow_like_full_size() {
        // A 16 px white square on black: the glow 20 layer px from its edge agrees between a full
        // and a half-size buffer.
        let run = |scale: f64| {
            let n = (200.0 * scale) as u32;
            let mut img = Image::new(n, n);
            let (a, b) = ((92.0 * scale) as usize, (108.0 * scale) as usize);
            for y in a..b {
                for x in a..b {
                    img.data[y * n as usize + x] = [1.0; 4];
                }
            }
            let pl = plan(&params(&[("radius", 150.0)]), scale);
            let out = glow_image(&pl, &img).unwrap();
            out.data[(100.0 * scale) as usize * n as usize + (128.0 * scale) as usize][1]
        };
        let (full, half) = (run(1.0), run(0.5));
        assert!((full - half).abs() < 0.03, "{full} vs {half}");
    }
}
