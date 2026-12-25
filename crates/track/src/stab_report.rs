//! Numbers to judge a stabilization by without watching it (`warp.status` with `curves: true`):
//! the per-frame correction a [`crate::stabilize::Plan`] applies, the scene's path through the
//! frame before and after it, and summary shake figures.
//!
//! Every transform is reduced to its similarity about the frame centre: a shift (pixels), a
//! rotation (degrees) and a uniform zoom. The scene's path is the frame-to-frame motion summed
//! over the clip (before: the analysed motion; after: the same motion seen through the
//! corrections). A smooth camera move draws a smooth path; shake is the path's frame-to-frame
//! change of speed (its second difference), so **jitter** stays near 0 for a steady pan or zoom
//! and grows with shake. Zoom *pulsing* (a chest-mounted camera breathing towards the subject)
//! shows as `jitterZoomPct` and `zoomRangePct`.

use serde::Serialize;

use crate::Homography;
use crate::stabilize::{Method, WarpAnalysis};

/// Per-frame curves (one value per analysed frame).
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Curves {
    /// Horizontal / vertical position, pixels.
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    /// Rotation, degrees (clockwise on screen).
    pub rotation: Vec<f64>,
    /// Zoom, percent (100 = unchanged).
    pub scale: Vec<f64>,
}

/// How shaky a path is (see the module docs).
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Shake {
    /// Mean change of the picture's speed from frame to frame, pixels per frame per frame.
    pub jitter_px: f64,
    /// The same for rotation, degrees.
    pub jitter_deg: f64,
    /// The same for zoom, percent: zoom pulsing.
    pub jitter_zoom_pct: f64,
    /// Largest minus smallest zoom over the clip, percent.
    pub zoom_range_pct: f64,
    /// Largest minus smallest rotation over the clip, degrees.
    pub rotation_range_deg: f64,
}

/// [`report`]'s result.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct MotionReport {
    pub frames: usize,
    /// The correction applied to each frame (source → output about the frame centre).
    pub correction: Curves,
    /// The scene's path through the frame before stabilization ...
    pub raw: Curves,
    /// ... and after it.
    pub stabilized: Curves,
    pub before: Shake,
    pub after: Shake,
}

fn fin(v: f64) -> f64 {
    if v.is_finite() { v } else { 0.0 }
}

/// 3 decimals: the curves are for reading, and JSON of a long clip stays small.
fn round(v: f64) -> f64 {
    (fin(v) * 1000.0).round() / 1000.0
}

/// The similarity part of `h` about `c` (sampled `r` pixels around it): shift, rotation in
/// degrees, zoom factor.
fn similarity(h: &Homography, c: [f64; 2], r: f64) -> ([f64; 2], f64, f64) {
    let p0 = h.apply(c);
    let px = h.apply([c[0] + r, c[1]]);
    let py = h.apply([c[0], c[1] + r]);
    let u = [(px[0] - p0[0]) / r, (px[1] - p0[1]) / r];
    let v = [(py[0] - p0[0]) / r, (py[1] - p0[1]) / r];
    let a = (u[0] + v[1]) / 2.0;
    let b = (u[1] - v[0]) / 2.0;
    let k = a.hypot(b);
    let rot = b.atan2(a).to_degrees();
    ([fin(p0[0] - c[0]), fin(p0[1] - c[1])], fin(rot), if k.is_finite() && k > 1e-9 { k } else { 1.0 })
}

/// Sum frame-to-frame steps into a path (frame 0 at the origin, zoom 100 %).
fn path(steps: impl Iterator<Item = ([f64; 2], f64, f64)>) -> Curves {
    let mut c = Curves::default();
    let (mut x, mut y, mut rot, mut ln_k) = (0.0, 0.0, 0.0, 0.0f64);
    for (k, (d, r, s)) in steps.enumerate() {
        if k > 0 {
            x += d[0];
            y += d[1];
            rot += r;
            ln_k += s.ln();
        }
        c.x.push(round(x));
        c.y.push(round(y));
        c.rotation.push(round(rot));
        c.scale.push(round(ln_k.exp() * 100.0));
    }
    c
}

fn second_diff_mean(n: usize, at: impl Fn(usize) -> f64) -> f64 {
    if n < 3 {
        return 0.0;
    }
    (1..n - 1).map(|k| (at(k + 1) - 2.0 * at(k) + at(k - 1)).abs()).sum::<f64>() / (n - 2) as f64
}

fn range(v: &[f64]) -> f64 {
    let lo = v.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if hi >= lo { hi - lo } else { 0.0 }
}

fn shake(c: &Curves) -> Shake {
    let n = c.x.len();
    let g = |v: &[f64], k: usize| v.get(k).copied().unwrap_or(0.0);
    let jitter_px = if n < 3 {
        0.0
    } else {
        (1..n - 1)
            .map(|k| {
                let ax = g(&c.x, k + 1) - 2.0 * g(&c.x, k) + g(&c.x, k - 1);
                let ay = g(&c.y, k + 1) - 2.0 * g(&c.y, k) + g(&c.y, k - 1);
                ax.hypot(ay)
            })
            .sum::<f64>()
            / (n - 2) as f64
    };
    Shake {
        jitter_px: round(jitter_px),
        jitter_deg: round(second_diff_mean(n, |k| g(&c.rotation, k))),
        jitter_zoom_pct: round(second_diff_mean(n, |k| g(&c.scale, k))),
        zoom_range_pct: round(range(&c.scale)),
        rotation_range_deg: round(range(&c.rotation)),
    }
}

/// The report for analysis `a` stabilized by per-frame transforms `warps` (source → output,
/// [`crate::stabilize::Plan::warps`]). Frames past the shorter of the two are left out.
pub fn report(a: &WarpAnalysis, warps: &[Homography]) -> MotionReport {
    let n = a.frames.len().min(warps.len());
    let c = [a.size[0] / 2.0, a.size[1] / 2.0];
    let r = (a.size[0].min(a.size[1]) / 4.0).max(1.0);
    let motion: Vec<Homography> = a.frames.iter().take(n).map(|f| f.motion(Method::Perspective)).collect();
    let mut correction = Curves::default();
    for w in warps.iter().take(n) {
        let (d, rot, k) = similarity(w, c, r);
        correction.x.push(round(d[0]));
        correction.y.push(round(d[1]));
        correction.rotation.push(round(rot));
        correction.scale.push(round(k * 100.0));
    }
    let raw = path(motion.iter().map(|m| similarity(m, c, r)));
    // Output frame k−1 → source k−1 → (the analysed motion) source k → output k.
    let stabilized = path((0..n).map(|k| {
        if k == 0 {
            return ([0.0; 2], 0.0, 1.0);
        }
        let (Some(w0), Some(w1), Some(m)) = (warps.get(k - 1), warps.get(k), motion.get(k)) else { return ([0.0; 2], 0.0, 1.0) };
        let back = w0.inverse().unwrap_or(Homography::IDENTITY);
        let step = w1.then_after(&m.then_after(&back));
        // The output's centre stays the reference point: measure there.
        similarity(&step, c, r)
    }));
    let (before, after) = (shake(&raw), shake(&stabilized));
    MotionReport { frames: n, correction, raw, stabilized, before, after }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stabilize::{FrameMotion, StabResult, StabSettings, plan};

    /// A slow pan with shake and a zoom that pulses in and out (a chest-mounted camera).
    fn pulsing(n: usize) -> WarpAnalysis {
        let mut a = WarpAnalysis { version: 1, start: 0.0, frame_duration: 1.0 / 30.0, size: [640.0, 360.0], detailed: false, frames: vec![], tracks: vec![] };
        let zoom = |k: usize| 1.0 + 0.04 * (k as f64 * 0.9).sin();
        let pos = |k: usize| [2.0 * k as f64 + ((k * 7919) % 13) as f64 - 6.0, ((k * 104729) % 11) as f64 - 5.0];
        let c = [320.0, 180.0];
        for k in 0..n {
            let mut f = FrameMotion::default();
            if k > 0 {
                let s = zoom(k) / zoom(k - 1);
                let d = [pos(k - 1)[0] - pos(k)[0], pos(k - 1)[1] - pos(k)[1]];
                // Scale about the centre, then shift.
                let t = [c[0] * (1.0 - s) + d[0], c[1] * (1.0 - s) + d[1]];
                f.t = d;
                f.s = [s, 0.0, t[0], t[1]];
                f.h = [s, 0.0, t[0], 0.0, s, t[1], 0.0, 0.0];
            }
            a.frames.push(f);
        }
        a
    }

    #[test]
    fn identity_warps_leave_the_raw_path_and_shake_unchanged() {
        let a = pulsing(60);
        let r = report(&a, &vec![Homography::IDENTITY; 60]);
        assert_eq!(r.frames, 60);
        assert_eq!(r.raw, r.stabilized);
        assert_eq!(r.before, r.after);
        assert!(r.before.jitter_px > 1.0, "{:?}", r.before);
        assert!(r.before.zoom_range_pct > 5.0, "{:?}", r.before);
        assert!(r.correction.scale.iter().all(|s| (*s - 100.0).abs() < 1e-9));
    }

    #[test]
    fn preserve_scale_keeps_the_zoom_pulsing_and_correcting_it_removes_it() {
        let a = pulsing(120);
        let fps = 30.0;
        let psr = |preserve_scale| {
            let s = StabSettings { method: Method::Similarity, preserve_scale, fps, result: StabResult::SmoothMotion, ..Default::default() };
            report(&a, &plan(&a, &s).warps)
        };
        let corrected = psr(false);
        let preserved = psr(true);
        // Both remove most of the positional shake.
        assert!(corrected.after.jitter_px < corrected.before.jitter_px * 0.5, "{:?} → {:?}", corrected.before, corrected.after);
        assert!(preserved.after.jitter_px < preserved.before.jitter_px * 0.5, "{:?} → {:?}", preserved.before, preserved.after);
        // Correcting zoom flattens the pulse; Preserve Scale leaves it in the picture.
        assert!(corrected.after.jitter_zoom_pct < corrected.before.jitter_zoom_pct * 0.5, "{:?}", corrected.after);
        assert!(preserved.after.jitter_zoom_pct > corrected.after.jitter_zoom_pct * 2.0, "{:?} vs {:?}", preserved.after, corrected.after);
        // ... because Preserve Scale's correction never zooms beyond the framing's fixed scale.
        let spread = |c: &Curves| range(&c.scale);
        assert!(spread(&preserved.correction) < 0.01, "{:?}", &preserved.correction.scale[..8]);
        assert!(spread(&corrected.correction) > 1.0);
    }

    #[test]
    fn hostile_input_stays_finite() {
        let mut a = pulsing(5);
        a.frames[2].h = [f64::NAN, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let warps = vec![Homography([[0.0; 3]; 3]); 3];
        let r = report(&a, &warps);
        assert_eq!(r.frames, 3);
        let all = [&r.correction, &r.raw, &r.stabilized];
        assert!(all.iter().all(|c| c.x.iter().chain(&c.y).chain(&c.rotation).chain(&c.scale).all(|v| v.is_finite())));
        assert_eq!(report(&WarpAnalysis::default(), &[]).frames, 0);
    }
}
