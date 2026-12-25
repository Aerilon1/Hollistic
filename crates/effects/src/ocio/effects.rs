use super::space::{ACES_CG, ACES2065_1, D65, IDENTITY, P3, REC709, REC2020, Space, Tf, matrix, sp};
use super::{Buf, ColorSpace, EffectCtx, EffectSpec, IntoParallelRefMutIterator, ParallelIterator, invert, mul, mul_vec, unpremul};

// ---------------------------------------------------------------- effects

pub(super) fn spec(id: &'static str, name: &'static str, cat: &'static str, params: Vec<crate::ParamSpec>, render: crate::RenderFn) -> EffectSpec {
    EffectSpec { id, name, category: cat, params, render, gpu: false, float: true }
}

fn map_px(b: &mut Buf, f: impl Fn([f32; 3]) -> [f32; 3] + Sync) {
    b.img.data.par_iter_mut().for_each(|px| {
        let (c, a) = unpremul(*px);
        if a <= 0.0 {
            return;
        }
        let o = f(c);
        *px = [o[0] * a, o[1] * a, o[2] * a, a];
    });
}

// ---- Color Profile Converter (Utility)

pub const PROFILES: &[&str] = &["Project Working Space", "sRGB IEC61966-2.1", "HDTV (Rec. 709)", "Rec. 2020", "Display P3", "ACEScg", "ACES2065-1"];

pub(super) fn profile(ctx: &EffectCtx, i: u32) -> (Space, bool) {
    let ws = |cs: ColorSpace| match cs {
        ColorSpace::Srgb => sp("sRGB", REC709, D65, Tf::Srgb),
        ColorSpace::Rec709 => sp("Rec.709", REC709, D65, Tf::Gamma(2.4)),
        ColorSpace::Rec2020 => sp("Rec.2020", REC2020, D65, Tf::Gamma(2.4)),
        ColorSpace::DisplayP3 => sp("Display P3", P3, D65, Tf::Srgb),
        ColorSpace::AcesCg => ACES_CG,
        ColorSpace::Aces2065 => ACES2065_1,
        // HDR encodings are output spaces, never a working space.
        ColorSpace::Rec2100Pq | ColorSpace::Rec2100Hlg => sp("Rec.2020", REC2020, D65, Tf::Gamma(2.4)),
    };
    match i {
        0 => (ws(ctx.env.working_space.unwrap_or(ColorSpace::Srgb)), ctx.env.working_linear),
        1 => (ws(ColorSpace::Srgb), false),
        2 => (ws(ColorSpace::Rec709), false),
        3 => (ws(ColorSpace::Rec2020), false),
        4 => (ws(ColorSpace::DisplayP3), false),
        5 => (ACES_CG, true),
        _ => (ACES2065_1, true),
    }
}

/// Gamut compression for the perceptual intent: pull out-of-gamut (negative) colours toward
/// their luminance just enough to bring every channel to ≥ 0, rolling off smoothly.
fn compress_gamut(c: [f64; 3], luma: [f64; 3]) -> [f64; 3] {
    let l = c[0] * luma[0] + c[1] * luma[1] + c[2] * luma[2];
    if l <= 0.0 {
        return c.map(|v| v.max(0.0));
    }
    let mn = c.iter().cloned().fold(f64::INFINITY, f64::min);
    if mn >= 0.0 {
        return c;
    }
    // Fraction of the way toward grey that reaches zero on the most negative channel.
    let t = (l / (l - mn)).clamp(0.0, 1.0);
    c.map(|v| l + (v - l) * t)
}

pub(super) fn profile_converter(ctx: &EffectCtx, mut b: Buf) -> Buf {
    let (inp, in_lin_default) = profile(ctx, ctx.params.e("inputProfile"));
    let (out, out_lin_default) = profile(ctx, ctx.params.e("outputProfile"));
    let in_lin = ctx.params.b("linearizeInputProfile") || in_lin_default && ctx.params.e("inputProfile") == 0;
    let out_lin = ctx.params.b("linearizeOutputProfile") || out_lin_default && ctx.params.e("outputProfile") == 0;
    let intent = ctx.params.e("intent");
    let dec = if in_lin { Tf::Linear } else { inp.tf };
    let enc = if out_lin { Tf::Linear } else { out.tf };
    // Absolute colorimetric keeps the source white (no adaptation); the others adapt.
    let m = if intent == 3 { mul(&invert(&out.to_ref(false)), &inp.to_ref(false)) } else { matrix(&inp, &out) };
    let identity = dec == enc && (0..3).all(|i| (0..3).all(|j| (m[i][j] - IDENTITY[i][j]).abs() < 1e-9));
    if identity {
        return b;
    }
    let out_luma = out.to_ref(true)[1];
    map_px(&mut b, |c| {
        let l = c.map(|v| dec.decode(v as f64));
        let mut o = mul_vec(&m, l);
        match intent {
            0 => o = compress_gamut(o, out_luma),
            2 => o = o.map(|v| v.max(0.0)),
            _ => {}
        }
        o.map(|v| enc.encode(v) as f32)
    });
    b
}

// ---- Color Stabilizer

/// Mean straight colour of Color Stabilizer's sampled area for layer point `pt`, as After Effects
/// 2026 samples it: a square `size` layer pixels wide (Sample Size is the full width)
/// centred on the middle of the pixel the point names, i.e. half a pixel right of and below the
/// layer point (After Effects' point (x, y) is the centre of pixel (x, y)). Each pixel counts
/// with the share of it the square covers, so the mean changes smoothly with a sub-pixel point
/// or a fractional size. At least one buffer pixel wide.
fn sample_mean(b: &Buf, pt: [f64; 2], size: f64) -> [f64; 3] {
    let (cx, cy) = b.to_px([pt[0] + 0.5, pt[1] + 0.5]);
    let h = (size * 0.5 * b.scale).max(0.5);
    // The share of pixel `i` (covering [i, i + 1]) inside [c − h, c + h].
    let cover = |i: i64, c: f64| ((i as f64 + 1.0).min(c + h) - (i as f64).max(c - h)).max(0.0);
    let (x0, x1) = ((cx - h).floor().max(0.0) as i64, ((cx + h).ceil() as i64).min(b.img.width as i64));
    let (y0, y1) = ((cy - h).floor().max(0.0) as i64, ((cy + h).ceil() as i64).min(b.img.height as i64));
    let mut acc = [0.0f64; 4];
    for y in y0..y1 {
        let wy = cover(y, cy);
        for x in x0..x1 {
            let w = wy * cover(x, cx);
            if w <= 0.0 {
                continue;
            }
            let p = b.img.get(x, y);
            for k in 0..4 {
                acc[k] += w * p[k] as f64;
            }
        }
    }
    if acc[3] <= 1e-9 {
        return [0.0; 3];
    }
    [acc[0] / acc[3], acc[1] / acc[3], acc[2] / acc[3]]
}

/// Monotone piecewise-quadratic curve through (0,0), three samples and (1,1) (linear between
/// them is enough for a stabiliser and stays monotone).
fn curve3(xs: [f64; 3], ys: [f64; 3], v: f64) -> f64 {
    let mut pts = vec![(0.0, 0.0)];
    let mut pairs: Vec<(f64, f64)> = xs.iter().cloned().zip(ys.iter().cloned()).collect();
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
    for (x, y) in pairs {
        if pts.last().is_some_and(|l| x > l.0 + 1e-4) && x < 1.0 - 1e-4 {
            pts.push((x, y));
        }
    }
    pts.push((1.0, 1.0));
    let i = pts.partition_point(|p| p.0 < v).clamp(1, pts.len() - 1);
    let (a, c) = (pts[i - 1], pts[i]);
    a.1 + (c.1 - a.1) * (v - a.0) / (c.0 - a.0).max(1e-9)
}

/// The Black, Mid and White Point parameters.
const STABILIZER_POINTS: [&str; 3] = ["blackPoint", "midPoint", "whitePoint"];

/// Color Stabilizer's samples: the current frame's means at the points' current positions and
/// the reference frame's means at the positions the points had at the reference time (After
/// Effects samples the reference where the points were when it was set: with keyframed points a
/// static picture is corrected). The points fall back to their current positions when
/// the host can't evaluate them at the reference time. `None` without a host or reference frame.
fn stabilizer_samples(ctx: &EffectCtx, b: &Buf) -> Option<([[f64; 3]; 3], [[f64; 3]; 3])> {
    let host = ctx.env.host?;
    let t_ref = ctx.params.f("referenceFrame");
    let reference = host.self_at(t_ref, ctx.env.effect_index)?;
    // Sample Size is the full width of the sampled square in layer pixels.
    let r = ctx.params.f("sampleSize").max(1.0);
    let pts = STABILIZER_POINTS.map(|id| ctx.params.v2(id));
    let ref_params = host.params_at(t_ref);
    let ref_pts = match &ref_params {
        Some(p) => STABILIZER_POINTS.map(|id| p.v2(id)),
        None => pts,
    };
    let cur = pts.map(|pt| sample_mean(b, pt, r));
    let mut refv = [[0.0; 3]; 3];
    for (o, pt) in refv.iter_mut().zip(ref_pts) {
        *o = sample_mean(&reference, pt, r);
    }
    Some((cur, refv))
}

/// Color Stabilizer's correction of buffer `b` as one piecewise-linear map per channel (points
/// with increasing x; the end segments extend), the same maps `color_stabilizer` applies.
/// `None` without a host or reference frame (the layer passes through). (The GPU effect.)
pub fn color_stabilizer_maps(ctx: &EffectCtx, b: &Buf) -> Option<[Vec<(f64, f64)>; 3]> {
    let (cur, refv) = stabilizer_samples(ctx, b)?;
    let mode = ctx.params.e("stabilize");
    Some([0, 1, 2].map(|k| {
        let offset = |c0: f64, r0: f64| vec![(0.0, r0 - c0), (1.0, 1.0 + r0 - c0)];
        match mode {
            0 => offset(cur[0][k], refv[0][k]),
            1 => {
                let (c0, c1, r0, r1) = (cur[0][k], cur[2][k], refv[0][k], refv[2][k]);
                if (c1 - c0).abs() < 1e-6 {
                    offset(c0, r0)
                } else if c0 < c1 {
                    vec![(c0, r0), (c1, r1)]
                } else {
                    vec![(c1, r1), (c0, r0)]
                }
            }
            _ => {
                let mut v = vec![(0.0, 0.0)];
                let mut pairs: Vec<(f64, f64)> = (0..3).map(|i| (cur[i][k], refv[i][k])).collect();
                pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
                for (x, y) in pairs {
                    if v.last().is_some_and(|l| x > l.0 + 1e-4) && x < 1.0 - 1e-4 {
                        v.push((x, y));
                    }
                }
                v.push((1.0, 1.0));
                v
            }
        }
    }))
}

pub(super) fn color_stabilizer(ctx: &EffectCtx, mut b: Buf) -> Buf {
    let Some((cur, refv)) = stabilizer_samples(ctx, &b) else { return b };
    let mode = ctx.params.e("stabilize");
    map_px(&mut b, |c| {
        [0, 1, 2].map(|k| {
            let v = c[k] as f64;
            let o = match mode {
                // Brightness: one sample (black point) — offset each channel.
                0 => v + refv[0][k] - cur[0][k],
                // Levels: black and white samples — linear map per channel.
                1 => {
                    let (c0, c1, r0, r1) = (cur[0][k], cur[2][k], refv[0][k], refv[2][k]);
                    if (c1 - c0).abs() < 1e-6 { v + r0 - c0 } else { r0 + (v - c0) * (r1 - r0) / (c1 - c0) }
                }
                // Curves: three samples — a curve through them per channel.
                _ => curve3([cur[0][k], cur[1][k], cur[2][k]], [refv[0][k], refv[1][k], refv[2][k]], v),
            };
            o as f32
        })
    });
    b
}
