//! Match Colour: one clip's white balance, exposure, contrast and saturation set to
//! match a reference clip's, as Lumetri Color's Basic Correction values (so they stay editable in
//! Effect Controls and the effect switch is the before / after toggle).
//!
//! The match is statistical (the two shots need not show the same thing): both frames are read in
//! CIELAB, the reference gives its mean L / a / b (exposure and a gray-world white balance), the
//! spread of its L (contrast) and the spread of its chroma around its mean (saturation). The
//! target's values are solved by running the real Lumetri Color on a small sample of the target's
//! frame (with every other setting of the target's own Lumetri kept) and moving Temperature, Tint,
//! Exposure, Contrast and Saturation until its statistics meet the reference's (damped
//! Gauss-Newton). The engine's `color.match` command renders the frames and writes the values.

use effectcraft_color::ColorSpace;
use effectcraft_keyframe::Value;
use effectcraft_raster::Image;

use crate::{Buf, EffectCtx, EffectEnv, Params};

/// Lumetri Color's effect id.
pub const LUMETRI: &str = "ec.color.lumetri";
/// The Basic Correction parameters a match sets, in [`Basic::values`] order.
pub const TEMPERATURE: &str = "basicCorrection/whiteBalance/temperature";
pub const TINT: &str = "basicCorrection/whiteBalance/tint";
pub const EXPOSURE: &str = "basicCorrection/tone/exposure";
pub const CONTRAST: &str = "basicCorrection/tone/contrast";
pub const SATURATION: &str = "basicCorrection/saturation";

/// The long side (pixels) of the sample a frame is read through: a strided grid of its pixels
/// (statistics, not a picture: point samples keep the true spread a filtered copy would lose).
pub const SAMPLE_SIDE: u32 = 128;

/// Below this spread (CIELAB units) a frame is flat: the spread it doesn't have is not matched
/// (Contrast or Saturation keeps its value), as a solid's colour gives no contrast to copy.
const FLAT: f64 = 1.0;

/// How a frame's pixels are encoded: the project's working space (unmanaged = sRGB) and whether
/// working-space pixels are linear light (`EffectEnv::working_space` / `working_linear`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Encoding {
    pub space: ColorSpace,
    pub linear: bool,
}

impl Default for Encoding {
    fn default() -> Self {
        Encoding { space: ColorSpace::Srgb, linear: false }
    }
}

impl Encoding {
    pub fn of(space: Option<ColorSpace>, linear: bool) -> Encoding {
        Encoding { space: space.unwrap_or(ColorSpace::Srgb), linear }
    }

    /// CIELAB (D65) of a straight working-space colour.
    pub fn lab(&self, c: [f32; 3]) -> [f64; 3] {
        let lin = if self.linear { c } else { c.map(|v| self.space.decode(v)) };
        let m = self.space.to_xyz();
        let x = |row: usize| m[row][0] * f64::from(lin[0].max(0.0)) + m[row][1] * f64::from(lin[1].max(0.0)) + m[row][2] * f64::from(lin[2].max(0.0));
        let white = |row: usize| m[row][0] + m[row][1] + m[row][2];
        let f = |t: f64| if t > 216.0 / 24389.0 { t.cbrt() } else { (24389.0 / 27.0 * t + 16.0) / 116.0 };
        let (fx, fy, fz) = (f(x(0) / white(0)), f(x(1) / white(1)), f(x(2) / white(2)));
        [116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)]
    }
}

/// A frame's colour statistics in CIELAB (alpha-weighted).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stats {
    /// Mean L*, a*, b*.
    pub mean: [f64; 3],
    /// Standard deviation of L*.
    pub l_spread: f64,
    /// RMS distance of (a*, b*) from their mean.
    pub chroma_spread: f64,
}

impl Stats {
    fn vector(&self) -> [f64; 5] {
        [self.mean[0], self.mean[1], self.mean[2], self.l_spread, self.chroma_spread]
    }
}

/// A strided grid of `img`'s pixels, at most [`SAMPLE_SIDE`] on its long side (the image itself
/// when it is that small already).
pub fn sample(img: &Image) -> Image {
    let (w, h) = (img.width.max(1), img.height.max(1));
    let step = w.max(h).div_ceil(SAMPLE_SIDE).max(1);
    if step == 1 {
        return img.clone();
    }
    let (sw, sh) = (w.div_ceil(step), h.div_ceil(step));
    let mut out = Image::new(sw, sh);
    for y in 0..sh {
        for x in 0..sw {
            // The centre of each step × step cell.
            let (px, py) = ((x * step + step / 2).min(w - 1), (y * step + step / 2).min(h - 1));
            out.set(x, y, img.get(i64::from(px), i64::from(py)));
        }
    }
    out
}

/// The statistics of `img` (premultiplied), `None` when it has no visible pixel.
pub fn stats(img: &Image, enc: Encoding) -> Option<Stats> {
    let mut wsum = 0.0f64;
    let mut sum = [0.0f64; 3];
    let mut labs = Vec::with_capacity(img.data.len());
    for px in &img.data {
        let a = px[3];
        if a <= 1e-3 {
            continue;
        }
        let c = [px[0] / a, px[1] / a, px[2] / a];
        let lab = enc.lab(c);
        let wt = f64::from(a.min(1.0));
        (0..3).for_each(|k| sum[k] += lab[k] * wt);
        wsum += wt;
        labs.push((lab, wt));
    }
    if wsum <= 1e-9 {
        return None;
    }
    let mean = sum.map(|v| v / wsum);
    let (mut l2, mut c2) = (0.0, 0.0);
    for (lab, wt) in &labs {
        l2 += (lab[0] - mean[0]).powi(2) * wt;
        c2 += ((lab[1] - mean[1]).powi(2) + (lab[2] - mean[2]).powi(2)) * wt;
    }
    Some(Stats { mean, l_spread: (l2 / wsum).sqrt(), chroma_spread: (c2 / wsum).sqrt() })
}

/// Lumetri Color's Basic Correction values a match sets (in the parameters' own units).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Basic {
    pub temperature: f64,
    pub tint: f64,
    pub exposure: f64,
    pub contrast: f64,
    pub saturation: f64,
}

impl Default for Basic {
    fn default() -> Self {
        Basic { temperature: 0.0, tint: 0.0, exposure: 0.0, contrast: 0.0, saturation: 100.0 }
    }
}

/// The solver's variables: each parameter scaled to about one unit of range, and its bounds.
const SCALE: [f64; 5] = [100.0, 100.0, 1.0, 100.0, 100.0];
const LOW: [f64; 5] = [-1.0, -1.0, -5.0, -0.9, 0.0];
const HIGH: [f64; 5] = [1.0, 1.0, 5.0, 1.0, 2.0];
/// The decimals Effect Controls shows for each (the result is rounded to them).
const DECIMALS: [i32; 5] = [1, 1, 2, 1, 1];

impl Basic {
    /// (parameter id, value) pairs, ready to write into a Lumetri Color instance.
    pub fn values(&self) -> [(&'static str, f64); 5] {
        [(TEMPERATURE, self.temperature), (TINT, self.tint), (EXPOSURE, self.exposure), (CONTRAST, self.contrast), (SATURATION, self.saturation)]
    }

    fn to_vars(self) -> [f64; 5] {
        let v = self.values();
        std::array::from_fn(|i| v[i].1 / SCALE[i])
    }

    fn from_vars(x: [f64; 5]) -> Basic {
        let v: [f64; 5] = std::array::from_fn(|i| {
            let p = 10f64.powi(DECIMALS[i]);
            (x[i].clamp(LOW[i], HIGH[i]) * SCALE[i] * p).round() / p
        });
        Basic { temperature: v[0], tint: v[1], exposure: v[2], contrast: v[3], saturation: v[4] }
    }

    /// `params` with these values in place of its Basic Correction ones.
    pub fn applied_to(&self, params: &Params) -> Params {
        let mut p = params.clone();
        for (id, v) in self.values() {
            p.values.insert(id.to_string(), Value::Scalar(v));
        }
        p
    }
}

/// Lumetri Color's default parameters on a `size` layer, with `own` (an instance's evaluated
/// values) laid over them.
pub fn lumetri_params(own: Option<&Params>, size: [f64; 2]) -> Params {
    let mut p = Params::default();
    if let Some(spec) = crate::find(LUMETRI) {
        p.values = spec.params.iter().map(|ps| (ps.id.to_string(), crate::default_value(ps, size))).collect();
    }
    if let Some(own) = own {
        p.values.extend(own.values.iter().map(|(k, v)| (k.clone(), v.clone())));
    }
    p
}

/// Lumetri Color with `params` on `img` (premultiplied; layer size = the image's size).
pub fn lumetri(img: &Image, params: &Params, enc: Encoding) -> Image {
    let Some(spec) = crate::find(LUMETRI) else { return img.clone() };
    let env = EffectEnv { working_space: Some(enc.space), working_linear: enc.linear, ..EffectEnv::default() };
    let ctx = EffectCtx { params, time: 0.0, layer_size: [f64::from(img.width), f64::from(img.height)], seed: 1, adjustment: false, env };
    crate::apply(spec, &ctx, Buf { img: img.clone(), offset: [0.0; 2], scale: 1.0, draw_scale: 1.0 }).img
}

/// A solved match.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Solved {
    pub basic: Basic,
    /// The target's statistics before the match (the frame the solve read).
    pub before: Stats,
    /// The target's statistics with the solved values.
    pub after: Stats,
    /// Contrast / Saturation were left alone: one of the frames has no spread to match.
    pub flat_tone: bool,
    pub flat_colour: bool,
}

/// Solve the Basic Correction values that give `target` (a frame before its Lumetri Color,
/// premultiplied; any size, it is sampled) the statistics `reference`, through a Lumetri Color
/// with `params`' other settings. `None` when the target has no visible pixel.
pub fn solve(target: &Image, params: &Params, reference: &Stats, enc: Encoding) -> Option<Solved> {
    let img = sample(target);
    let own = stats(&img, enc)?;
    let flat_tone = own.l_spread < FLAT || reference.l_spread < FLAT;
    let flat_colour = own.chroma_spread < FLAT || reference.chroma_spread < FLAT;
    // Which variables move and which statistics count (a flat one's spread is left alone).
    let start = Basic {
        contrast: if flat_tone { params.f(CONTRAST) } else { 0.0 },
        saturation: if flat_colour { params.f(SATURATION) } else { 100.0 },
        ..Basic::default()
    };
    let active = [true, true, true, !flat_tone, !flat_colour];
    let goal = reference.vector();
    let eval = |x: [f64; 5]| -> Option<([f64; 5], Stats)> {
        let p = Basic::from_vars_exact(x).applied_to(params);
        let s = stats(&lumetri(&img, &p, enc), enc)?;
        let v = s.vector();
        Some((std::array::from_fn(|i| if active[i] { v[i] - goal[i] } else { 0.0 }), s))
    };
    let cost = |r: &[f64; 5]| r.iter().map(|v| v * v).sum::<f64>();
    let mut x = start.to_vars();
    let (mut r, mut s) = eval(x)?;
    let mut lambda = 1e-3;
    for _ in 0..60 {
        if cost(&r) < 1e-8 {
            break;
        }
        // Forward-difference Jacobian.
        let h = 1e-3;
        let mut jac = [[0.0f64; 5]; 5]; // jac[stat][var]
        for v in 0..5 {
            if !active[v] {
                continue;
            }
            let mut xp = x;
            xp[v] = if xp[v] + h > HIGH[v] { xp[v] - h } else { xp[v] + h };
            let d = xp[v] - x[v];
            let (rp, _) = eval(xp)?;
            for (row, (a, b)) in jac.iter_mut().zip(rp.iter().zip(r.iter())) {
                row[v] = (a - b) / d;
            }
        }
        let mut improved = false;
        for _ in 0..12 {
            let Some(step) = lm_step(&jac, &r, &active, lambda) else { break };
            let xn: [f64; 5] = std::array::from_fn(|i| (x[i] + step[i]).clamp(LOW[i], HIGH[i]));
            let Some((rn, sn)) = eval(xn) else { break };
            if cost(&rn) < cost(&r) {
                let small = (0..5).all(|i| (xn[i] - x[i]).abs() < 1e-6);
                (x, r, s) = (xn, rn, sn);
                lambda = (lambda / 3.0).max(1e-9);
                improved = !small;
                break;
            }
            lambda *= 4.0;
        }
        if !improved {
            break;
        }
    }
    let basic = Basic::from_vars(x);
    // The statistics with the rounded values the instance gets.
    let after = stats(&lumetri(&img, &basic.applied_to(params), enc), enc).unwrap_or(s);
    Some(Solved { basic, before: own, after, flat_tone, flat_colour })
}

impl Basic {
    /// [`Basic::from_vars`] without rounding (the solver's own steps).
    fn from_vars_exact(x: [f64; 5]) -> Basic {
        let v: [f64; 5] = std::array::from_fn(|i| x[i].clamp(LOW[i], HIGH[i]) * SCALE[i]);
        Basic { temperature: v[0], tint: v[1], exposure: v[2], contrast: v[3], saturation: v[4] }
    }
}

/// One Levenberg-Marquardt step: solve (JᵀJ + λ·diag(JᵀJ)) δ = −Jᵀr over the active variables.
fn lm_step(jac: &[[f64; 5]; 5], r: &[f64; 5], active: &[bool; 5], lambda: f64) -> Option<[f64; 5]> {
    let idx: Vec<usize> = (0..5).filter(|&i| active[i]).collect();
    let n = idx.len();
    let mut a = vec![vec![0.0f64; n + 1]; n];
    for (ri, &i) in idx.iter().enumerate() {
        for (ci, &j) in idx.iter().enumerate() {
            a[ri][ci] = (0..5).map(|k| jac[k][i] * jac[k][j]).sum();
        }
        a[ri][n] = -(0..5).map(|k| jac[k][i] * r[k]).sum::<f64>();
    }
    for (ri, row) in a.iter_mut().enumerate() {
        row[ri] += lambda * row[ri].max(1e-9) + 1e-12;
    }
    // Gaussian elimination with partial pivoting.
    for c in 0..n {
        let pivot = (c..n).max_by(|&p, &q| a[p][c].abs().total_cmp(&a[q][c].abs()))?;
        if a[pivot][c].abs() < 1e-15 {
            return None;
        }
        a.swap(c, pivot);
        let pivot_row = a[c].clone();
        for row in a.iter_mut().skip(c + 1) {
            let f = row[c] / pivot_row[c];
            for (v, p) in row.iter_mut().zip(&pivot_row).skip(c) {
                *v -= f * p;
            }
        }
    }
    let mut sol = vec![0.0f64; n];
    for c in (0..n).rev() {
        let tail: f64 = (c + 1..n).map(|k| a[c][k] * sol[k]).sum();
        sol[c] = (a[c][n] - tail) / a[c][c];
    }
    let mut out = [0.0f64; 5];
    for (k, &i) in idx.iter().enumerate() {
        out[i] = sol[k];
    }
    out.iter().all(|v| v.is_finite()).then_some(out)
}

/// Mean CIE76 ΔE between two images of one size (premultiplied; pixels visible in both).
pub fn mean_delta_e(a: &Image, b: &Image, enc: Encoding) -> Option<f64> {
    let (mut sum, mut n) = (0.0, 0usize);
    for (p, q) in a.data.iter().zip(&b.data) {
        if p[3] <= 1e-3 || q[3] <= 1e-3 {
            continue;
        }
        let la = enc.lab([p[0] / p[3], p[1] / p[3], p[2] / p[3]]);
        let lb = enc.lab([q[0] / q[3], q[1] / q[3], q[2] / q[3]]);
        sum += ((la[0] - lb[0]).powi(2) + (la[1] - lb[1]).powi(2) + (la[2] - lb[2]).powi(2)).sqrt();
        n += 1;
    }
    (n > 0).then(|| sum / n as f64)
}
