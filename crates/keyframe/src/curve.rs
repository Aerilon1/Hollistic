//! Cubic-bezier easing curves for the Curve Editor: conversion between a CSS-style
//! `cubic-bezier(x1, y1, x2, y2)` and a segment's temporal eases (both ways), the progress curve a
//! segment actually plays, curve fitting, the interchange text forms (CSS `cubic-bezier()` and
//! `linear()`, GSAP `CustomEase`), curve transforms and the Bounce / Elastic easing functions.
//!
//! **Units.** A [`Bezier`] lives in the normalised progress square: x is the fraction of the
//! segment's duration (0..1), y the fraction of its value change (it may overshoot below 0 or
//! above 1). An [`Ease`] keeps the keyframe's own units: `speed` in value units per second (pixels
//! per second along the motion path for spatial properties, progress per second for shapes and
//! gradients) and `influence` as a **0..1 fraction** of the segment's duration. The commands
//! (`keys.setEase`, `curves.read`) show influence in **percent** like the Keyframe Velocity
//! dialog; that conversion belongs to the engine, never to this module.
//!
//! The bezier's handles map to the eases as `x1 = out influence`, `y1 = out speed / average speed
//! × x1`, `x2 = 1 − in influence`, `y2 = 1 − in speed / average speed × (1 − x2)`, where the
//! average speed is the segment's value change over its duration ([`bezier_to_eases`],
//! [`ease_to_bezier`]).

use crate::{Ease, Interp, Keyframe, LINEAR_SIDE_INFLUENCE, Value, bez, ease_progress, effective_ease, secs, solve_u, spatial_segment_length};

/// `[x1, y1, x2, y2]`: the two handles of a progress curve from (0, 0) to (1, 1).
pub type Bezier = [f64; 4];

/// A straight progress curve with handles at one third. A Linear key side plays at one sixth
/// ([`crate::LINEAR_SIDE_INFLUENCE`]), so a fully linear segment's handles sit at 1/6 and 5/6.
pub const LINEAR: Bezier = [1.0 / 3.0, 1.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0];

/// The smallest influence a bezier handle converts to (0.1 %, as in After Effects).
pub const MIN_INFLUENCE: f64 = 0.001;

/// A bezier → the temporal eases of a segment that changes by `dv` over `dt` seconds: (out ease of
/// its first key, in ease of its second). `x1` is kept within 0.001..1 and `x2` within
/// 0.001..0.999 (the influences After Effects allows). The same formula as the engine's
/// `keys.easePreset` (`ai_retime::bezier_eases`).
pub fn bezier_to_eases(b: Bezier, dv: f64, dt: f64) -> (Ease, Ease) {
    let x1 = b[0].clamp(MIN_INFLUENCE, 1.0);
    let x2 = b[2].clamp(MIN_INFLUENCE, 1.0 - MIN_INFLUENCE);
    let avg = if dt > 0.0 { dv / dt } else { 0.0 };
    (Ease { speed: b[1] * avg / x1, influence: x1 }, Ease { speed: (1.0 - b[3]) * avg / (1.0 - x2), influence: 1.0 - x2 })
}

/// The exact inverse of [`bezier_to_eases`]: a segment's (out, in) eases → its bezier. `dv` is the
/// value change of one dimension, or the motion-path length for a spatial property (see
/// [`segment_ease`]); `dt` the duration in seconds. `None` when the segment doesn't move
/// (`dv` = 0) or has no duration: its progress curve is undefined.
pub fn ease_to_bezier(out: Ease, inn: Ease, dv: f64, dt: f64) -> Option<Bezier> {
    let avg = dv / dt;
    if dt.is_nan() || dt <= 0.0 || !avg.is_finite() || avg.abs() < 1e-12 {
        return None;
    }
    let x1 = out.influence.clamp(0.0, 1.0);
    let i1 = inn.influence.clamp(0.0, 1.0);
    let b = [x1, out.speed * x1 / avg, 1.0 - i1, 1.0 - inn.speed * i1 / avg];
    b.iter().all(|v| v.is_finite()).then_some(b)
}

/// One segment's temporal eases as it plays, in keyframe units.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SegmentEase {
    /// Out side of the first key.
    pub out: Ease,
    /// In side of the second key.
    pub inn: Ease,
    /// Value change of the dimension (motion-path length for spatial values; 1 for values eased
    /// as overall progress, such as shapes and gradients).
    pub dv: f64,
    /// Duration in (layer) seconds.
    pub dt: f64,
}

/// The eases of the segment `keys[i]` → `keys[i + 1]` for dimension `d`, exactly as
/// [`crate::segment_value`] plays it: Linear sides become their equivalent ease (the segment's
/// average speed at [`crate::LINEAR_SIDE_INFLUENCE`]), auto-Bezier keys their neighbour slope. Spatial values
/// (`spatial` and a 2D/3D value) have one ease along the motion path and ignore `d` (the
/// path-length variant). `None` for hold segments, values that don't interpolate, a missing
/// segment or dimension, or a segment without duration.
pub fn segment_ease(keys: &[Keyframe], i: usize, d: usize, spatial: bool) -> Option<SegmentEase> {
    let a = keys.get(i)?;
    let b = keys.get(i.checked_add(1)?)?;
    if a.out_interp == Interp::Hold || !a.value.interpolates() {
        return None;
    }
    let dt = secs(b.time) - secs(a.time);
    if dt.is_nan() || dt <= 0.0 {
        return None;
    }
    let is_spatial = spatial && matches!(a.value, Value::Vec2(_) | Value::Vec3(_));
    let (ca, cb) = (a.value.components(), b.value.components());
    let progress_only = !is_spatial && (ca.is_empty() || ca.len() != cb.len());
    let (dv, dd) = if is_spatial {
        (spatial_segment_length(keys, i), 0)
    } else if progress_only {
        (1.0, 0)
    } else {
        (cb.get(d)? - ca.get(d)?, d)
    };
    // Playback measures a Linear side at LINEAR_SIDE_INFLUENCE (1/6), not 33.3%.
    let lin = Ease { speed: dv / dt, influence: LINEAR_SIDE_INFLUENCE };
    let out = if a.out_interp == Interp::Linear { lin } else { effective_ease(keys, i, dd, is_spatial, true) };
    // A Hold in-side plays like a linear one (the out side decides the segment).
    let inn = if b.in_interp != Interp::Bezier { lin } else { effective_ease(keys, i + 1, dd, is_spatial, false) };
    Some(SegmentEase { out, inn, dv, dt })
}

/// The bezier the segment `keys[i]` → `keys[i + 1]` plays for dimension `d` (exact; for spatial
/// values the curve of the progress along the motion path). `None` when [`segment_ease`] is or
/// the segment doesn't move.
pub fn segment_bezier(keys: &[Keyframe], i: usize, d: usize, spatial: bool) -> Option<Bezier> {
    let s = segment_ease(keys, i, d, spatial)?;
    ease_to_bezier(s.out, s.inn, s.dv, s.dt)
}

/// The progress curve the segment actually plays, sampled at `n + 1` evenly spaced times:
/// `[time fraction, value fraction]` pairs (via [`ease_progress`]). `None` when the segment holds
/// or doesn't move.
pub fn segment_progress(keys: &[Keyframe], i: usize, d: usize, spatial: bool, n: usize) -> Option<Vec<[f64; 2]>> {
    let s = segment_ease(keys, i, d, spatial)?;
    if s.dv.abs() < 1e-12 {
        return None;
    }
    let k = s.dt / s.dv;
    let n = n.clamp(1, 4096);
    Some(
        (0..=n)
            .map(|j| {
                let x = j as f64 / n as f64;
                [x, ease_progress(s.out.speed * k, s.out.influence, s.inn.speed * k, s.inn.influence, x)]
            })
            .collect(),
    )
}

/// Progress (y) of bezier `b` at time fraction `x` (0..1). Handles' x are kept within 0..1.
pub fn bezier_progress(b: Bezier, x: f64) -> f64 {
    let (x1, x2) = (b[0].clamp(0.0, 1.0), b[2].clamp(0.0, 1.0));
    let u = solve_u(0.0, x1, x2, 1.0, x.clamp(0.0, 1.0));
    bez(0.0, b[1], b[3], 1.0, u)
}

/// `n + 1` evenly spaced `[x, y]` samples of bezier `b`.
pub fn sample(b: Bezier, n: usize) -> Vec<[f64; 2]> {
    let n = n.clamp(1, 4096);
    (0..=n).map(|j| j as f64 / n as f64).map(|x| [x, bezier_progress(b, x)]).collect()
}

/// Whether `b` plays exactly like a straight line (both handles on the diagonal).
pub fn is_linear(b: Bezier) -> bool {
    (b[1] - b[0]).abs() < 1e-9 && (b[3] - b[2]).abs() < 1e-9
}

// ---------------------------------------------------------------- transforms

/// The motion played backwards: ease-in becomes ease-out (the curve turned half a turn about its
/// centre).
pub fn reverse(b: Bezier) -> Bezier {
    [1.0 - b[2], 1.0 - b[3], 1.0 - b[0], 1.0 - b[1]]
}

/// The curve mirrored across its diagonal (time and progress swap: the inverse curve, so
/// ease-in-out becomes fast-slow-fast). Handles whose x would leave 0..1 are clamped when applied.
pub fn mirror(b: Bezier) -> Bezier {
    [b[1], b[0], b[3], b[2]]
}

/// The handles flipped vertically about the middle (y → 1 − y), ends kept at (0, 0) and (1, 1).
pub fn flip_y(b: Bezier) -> Bezier {
    [b[0], 1.0 - b[1], b[2], 1.0 - b[3]]
}

// ---------------------------------------------------------------- fitting

/// Least-squares cubic bezier through `points` (`[x, y]` in the progress square, ends at (0, 0)
/// and (1, 1)): a grid search over the handles' x refined four times, with the handles' y solved
/// exactly for each. Returns the bezier and its largest error in y. `None` with fewer than two
/// usable points. Long inputs (pasted or imported text) are fitted on [`FIT_POINTS`] evenly
/// picked points, so the work stays bounded; the error is measured on all of them.
pub fn fit_bezier(points: &[[f64; 2]]) -> Option<(Bezier, f64)> {
    let all: Vec<[f64; 2]> = points.iter().copied().filter(|p| p[0].is_finite() && p[1].is_finite()).collect();
    if all.len() < 2 {
        return None;
    }
    let pts: Vec<[f64; 2]> = if all.len() > FIT_POINTS {
        let last = all.len() - 1;
        (0..FIT_POINTS).filter_map(|k| all.get(k * last / (FIT_POINTS - 1)).copied()).collect()
    } else {
        all.clone()
    };
    // y1, y2 for given x1, x2 (y is linear in them), with the RMS error.
    let solve = |x1: f64, x2: f64| -> Option<(f64, f64, f64)> {
        let (mut aa, mut ac, mut cc, mut ar, mut cr) = (0.0, 0.0, 0.0, 0.0, 0.0);
        let us: Vec<f64> = pts.iter().map(|p| solve_u(0.0, x1, x2, 1.0, p[0].clamp(0.0, 1.0))).collect();
        for (p, u) in pts.iter().zip(&us) {
            let v = 1.0 - u;
            let (a, c, r) = (3.0 * v * v * u, 3.0 * v * u * u, p[1] - u * u * u);
            aa += a * a;
            ac += a * c;
            cc += c * c;
            ar += a * r;
            cr += c * r;
        }
        let det = aa * cc - ac * ac;
        let (y1, y2) = if det.abs() > 1e-14 {
            ((ar * cc - cr * ac) / det, (aa * cr - ac * ar) / det)
        } else if aa > 1e-14 {
            (ar / aa, x2)
        } else if cc > 1e-14 {
            (x1, cr / cc)
        } else {
            // Only the ends (x = 0 and 1, such as CSS `linear(0, 1)`): a straight line.
            (x1, x2)
        };
        let mut se = 0.0;
        for (p, u) in pts.iter().zip(&us) {
            se += (bez(0.0, y1, y2, 1.0, *u) - p[1]).powi(2);
        }
        Some((y1, y2, se / pts.len() as f64))
    };
    let mut best: Option<(f64, f64, f64, f64, f64)> = None;
    let consider = |x1: f64, x2: f64, best: &mut Option<(f64, f64, f64, f64, f64)>| {
        if let Some((y1, y2, e)) = solve(x1, x2)
            && e.is_finite()
            && best.is_none_or(|b| e < b.4)
        {
            *best = Some((x1, y1, x2, y2, e));
        }
    };
    let steps = 20;
    for i in 0..=steps {
        for j in 0..=steps {
            consider(i as f64 / steps as f64, j as f64 / steps as f64, &mut best);
        }
    }
    let mut h = 1.0 / steps as f64;
    for _ in 0..5 {
        h /= 5.0;
        let Some((cx1, _, cx2, _, _)) = best else { break };
        for i in -5..=5 {
            for j in -5..=5 {
                consider((cx1 + i as f64 * h).clamp(0.0, 1.0), (cx2 + j as f64 * h).clamp(0.0, 1.0), &mut best);
            }
        }
    }
    let (x1, y1, x2, y2, _) = best?;
    let b = [x1, y1, x2, y2];
    let max = all.iter().map(|p| (bezier_progress(b, p[0]) - p[1]).abs()).fold(0.0, f64::max);
    Some((b, max))
}

/// The most points [`fit_bezier`] solves with (a 20 000-stop `linear()` took
/// seconds and froze the panel).
const FIT_POINTS: usize = 512;

// ---------------------------------------------------------------- interchange

/// A number for curve text: at most 4 decimals, no trailing zeros.
fn num(v: f64) -> String {
    let r = (v * 10_000.0).round() / 10_000.0;
    let s = format!("{:.4}", if r == 0.0 { 0.0 } else { r });
    let s = s.trim_end_matches('0').trim_end_matches('.');
    s.to_string()
}

/// `cubic-bezier(x1, y1, x2, y2)` (CSS).
pub fn format_cubic_bezier(b: Bezier) -> String {
    format!("cubic-bezier({}, {}, {}, {})", num(b[0]), num(b[1]), num(b[2]), num(b[3]))
}

/// Numbers of a list such as `0.4, 0, 0.2, 1` or `[0.4 0 0.2 1]`.
fn numbers(s: &str) -> Option<Vec<f64>> {
    let v: Vec<&str> = s.split(|c: char| c == ',' || c.is_whitespace() || c == '[' || c == ']').filter(|t| !t.is_empty()).collect();
    v.iter().map(|t| t.parse::<f64>().ok().filter(|x| x.is_finite())).collect()
}

/// A CSS timing keyword (`linear`, `ease`, `ease-in`, `ease-out`, `ease-in-out`), `cubic-bezier(…)`
/// or four bare numbers. Handles' x outside 0..1 are accepted (clamped when applied).
pub fn parse_cubic_bezier(s: &str) -> Option<Bezier> {
    let t = s.trim().trim_end_matches(';').trim();
    match t.to_ascii_lowercase().as_str() {
        "linear" => return Some(LINEAR),
        "ease" => return Some([0.25, 0.1, 0.25, 1.0]),
        "ease-in" => return Some([0.42, 0.0, 1.0, 1.0]),
        "ease-out" => return Some([0.0, 0.0, 0.58, 1.0]),
        "ease-in-out" => return Some([0.42, 0.0, 0.58, 1.0]),
        _ => {}
    }
    let inner = match t.get(..12) {
        Some(head) if head.eq_ignore_ascii_case("cubic-bezier") => t.get(12..)?.trim().strip_prefix('(')?.strip_suffix(')')?,
        _ => t,
    };
    numbers(inner)?.try_into().ok()
}

/// CSS `linear(…)` with `n + 1` stops sampled evenly in time: `linear(0, 0.0123 5%, …, 1)`.
pub fn format_css_linear(b: Bezier, n: usize) -> String {
    let n = n.clamp(2, 1000);
    let stops: Vec<String> =
        sample(b, n).iter().enumerate().map(|(j, p)| if j == 0 || j == n { num(p[1]) } else { format!("{} {}%", num(p[1]), num(p[0] * 100.0)) }).collect();
    format!("linear({})", stops.join(", "))
}

/// The stops of a CSS `linear(…)` easing as `[x, y]` points, with the CSS rules for missing
/// positions (first 0 %, last 100 %, runs spread evenly, never going back in time). `None`
/// unless it has at least two stops.
pub fn parse_css_linear(s: &str) -> Option<Vec<[f64; 2]>> {
    let t = s.trim().trim_end_matches(';').trim();
    let inner = t.get(..6).filter(|h| h.eq_ignore_ascii_case("linear")).and_then(|_| t.get(6..))?.trim().strip_prefix('(')?.strip_suffix(')')?;
    let mut stops: Vec<(f64, Option<f64>)> = vec![];
    for part in inner.split(',') {
        let toks: Vec<&str> = part.split_whitespace().collect();
        let (first, rest) = toks.split_first()?;
        let y: f64 = first.parse().ok().filter(|v: &f64| v.is_finite())?;
        let pcts: Vec<f64> = rest.iter().map(|p| p.strip_suffix('%')?.parse::<f64>().ok().filter(|v| v.is_finite())).collect::<Option<_>>()?;
        match pcts.as_slice() {
            [] => stops.push((y, None)),
            [a] => stops.push((y, Some(a / 100.0))),
            [a, b] => {
                stops.push((y, Some(a / 100.0)));
                stops.push((y, Some(b / 100.0)));
            }
            _ => return None,
        }
    }
    if stops.len() < 2 {
        return None;
    }
    let last = stops.len() - 1;
    if stops[0].1.is_none() {
        stops[0].1 = Some(0.0);
    }
    if stops[last].1.is_none() {
        stops[last].1 = Some(1.0);
    }
    // Never back in time.
    let mut hi = f64::NEG_INFINITY;
    for s in stops.iter_mut() {
        if let Some(x) = s.1.as_mut() {
            *x = x.max(hi);
            hi = *x;
        }
    }
    // Spread runs without positions evenly between their neighbours.
    let mut j = 0;
    while j < stops.len() {
        if stops[j].1.is_some() {
            j += 1;
            continue;
        }
        let start = j - 1;
        let end = (j..stops.len()).find(|&k| stops[k].1.is_some())?;
        let (xa, xb) = (stops[start].1?, stops[end].1?);
        for k in j..end {
            stops[k].1 = Some(xa + (xb - xa) * (k - start) as f64 / (end - start) as f64);
        }
        j = end;
    }
    stops.iter().map(|(y, x)| x.map(|x| [x, *y])).collect()
}

/// GSAP: `CustomEase.create("name", "M0,0 C0.42,0 0.58,1 1,1")`.
pub fn format_gsap(b: Bezier, name: &str) -> String {
    let name: String = name.chars().filter(|c| !matches!(c, '"' | '\\') && !c.is_control()).collect();
    format!("CustomEase.create(\"{}\", \"M0,0 C{},{} {},{} 1,1\")", name, num(b[0]), num(b[1]), num(b[2]), num(b[3]))
}

/// Path tokens: command letters and numbers.
fn path_tokens(s: &str) -> Option<Vec<PathTok>> {
    let mut out = vec![];
    let b: Vec<char> = s.chars().collect();
    let mut i = 0;
    while i < b.len() {
        let c = b[i];
        if c.is_ascii_alphabetic() && !matches!(c, 'e' | 'E') {
            out.push(PathTok::Cmd(c));
            i += 1;
        } else if c.is_ascii_digit() || matches!(c, '-' | '+' | '.') {
            let start = i;
            i += 1;
            while i < b.len() {
                let d = b[i];
                let exp_sign = matches!(d, '-' | '+') && matches!(b.get(i - 1), Some('e' | 'E'));
                if d.is_ascii_digit() || d == '.' && !b[start..i].contains(&'.') || matches!(d, 'e' | 'E') || exp_sign {
                    i += 1;
                } else {
                    break;
                }
            }
            let t: String = b[start..i].iter().collect();
            out.push(PathTok::Num(t.parse().ok().filter(|v: &f64| v.is_finite())?));
        } else if c == ',' || c.is_whitespace() {
            i += 1;
        } else {
            return None;
        }
    }
    Some(out)
}

#[derive(Clone, Copy, Debug)]
enum PathTok {
    Cmd(char),
    Num(f64),
}

/// Cubic segments (absolute points) of an SVG-style path with `M`, `C`, `L` (and their relative
/// forms).
fn path_segments(s: &str) -> Option<Vec<[[f64; 2]; 4]>> {
    let toks = path_tokens(s)?;
    let mut segs = vec![];
    let mut cur = [0.0, 0.0];
    let mut cmd = 'M';
    let mut i = 0;
    let mut started = false;
    let take = |i: &mut usize, n: usize| -> Option<Vec<f64>> {
        let v: Option<Vec<f64>> = (0..n)
            .map(|k| match toks.get(*i + k) {
                Some(PathTok::Num(v)) => Some(*v),
                _ => None,
            })
            .collect();
        if v.is_some() {
            *i += n;
        }
        v
    };
    while i < toks.len() {
        if let Some(PathTok::Cmd(c)) = toks.get(i) {
            cmd = *c;
            i += 1;
            continue;
        }
        let rel = cmd.is_ascii_lowercase();
        let base = if rel { cur } else { [0.0, 0.0] };
        match cmd.to_ascii_uppercase() {
            'M' => {
                let v = take(&mut i, 2)?;
                cur = [base[0] + v[0], base[1] + v[1]];
                started = true;
                // Further pairs after a moveto are lines.
                cmd = if rel { 'l' } else { 'L' };
            }
            'C' => {
                let v = take(&mut i, 6)?;
                let p = [cur, [base[0] + v[0], base[1] + v[1]], [base[0] + v[2], base[1] + v[3]], [base[0] + v[4], base[1] + v[5]]];
                segs.push(p);
                cur = p[3];
            }
            'L' => {
                let v = take(&mut i, 2)?;
                let e = [base[0] + v[0], base[1] + v[1]];
                segs.push([
                    cur,
                    [cur[0] + (e[0] - cur[0]) / 3.0, cur[1] + (e[1] - cur[1]) / 3.0],
                    [cur[0] + (e[0] - cur[0]) * 2.0 / 3.0, cur[1] + (e[1] - cur[1]) * 2.0 / 3.0],
                    e,
                ]);
                cur = e;
            }
            _ => return None,
        }
    }
    (started && !segs.is_empty()).then_some(segs)
}

/// The quoted strings of `t`, each closed by the quote that opened it (so a name such as
/// `"Bob's ease"` is one string); an unterminated one ends the list.
fn quoted_strings(t: &str) -> Vec<&str> {
    let mut out = vec![];
    let mut rest = t;
    while let Some(i) = rest.find(['"', '\'', '`']) {
        let Some(q) = rest.get(i..).and_then(|r| r.chars().next()) else { break };
        let Some(after) = rest.get(i + q.len_utf8()..) else { break };
        let Some(j) = after.find(q) else { break };
        out.extend(after.get(..j));
        rest = after.get(j + q.len_utf8()..).unwrap_or("");
    }
    out
}

/// The curve of a GSAP `CustomEase`: `CustomEase.create("name", "M0,0 C…")`, its path data alone,
/// or its four-number form (`"0.42,0,0.58,1"`). The path is normalised from its first to its last
/// point. A path of several segments is accepted only when one cubic bezier plays it (within
/// 0.002); `None` otherwise or when it doesn't parse.
pub fn parse_gsap(s: &str) -> Option<Bezier> {
    let t = s.trim().trim_end_matches(';').trim();
    // The path is the last quoted argument of CustomEase.create(…), else the text itself.
    let quoted = quoted_strings(t);
    let data = if t.contains("CustomEase") || t.contains('(') { *quoted.last()? } else { quoted.last().copied().unwrap_or(t) };
    if !data.chars().any(|c| c.is_ascii_alphabetic() && !matches!(c, 'e' | 'E')) {
        return numbers(data)?.try_into().ok();
    }
    let segs = path_segments(data)?;
    let (p0, pn) = (segs.first()?[0], segs.last()?[3]);
    let (w, h) = (pn[0] - p0[0], pn[1] - p0[1]);
    if w.abs() < 1e-12 || h.abs() < 1e-12 {
        return None;
    }
    let norm = |p: [f64; 2]| [(p[0] - p0[0]) / w, (p[1] - p0[1]) / h];
    if let [s0] = segs.as_slice() {
        let (a, b) = (norm(s0[1]), norm(s0[2]));
        return Some([a[0], a[1], b[0], b[1]]);
    }
    // Several segments: sample them (time must run forwards) and fit one cubic.
    let mut pts = vec![];
    let mut last_x = f64::NEG_INFINITY;
    for sg in &segs {
        let n: Vec<[f64; 2]> = sg.iter().map(|p| norm(*p)).collect();
        for k in 0..=32 {
            let u = k as f64 / 32.0;
            let x = bez(n[0][0], n[1][0], n[2][0], n[3][0], u);
            if x < last_x - 1e-9 {
                return None;
            }
            last_x = last_x.max(x);
            pts.push([x, bez(n[0][1], n[1][1], n[2][1], n[3][1], u)]);
        }
    }
    let (b, err) = fit_bezier(&pts)?;
    (err <= 0.002).then_some(b)
}

/// A pasted curve in any of the forms above: `cubic-bezier(…)` / CSS keyword / four numbers,
/// GSAP `CustomEase`, or CSS `linear(…)` (fitted; `approximate` is its largest error, 0 for the
/// exact forms).
pub fn parse_curve(s: &str) -> Option<(Bezier, f64)> {
    if let Some(b) = parse_cubic_bezier(s) {
        return Some((b, 0.0));
    }
    if let Some(pts) = parse_css_linear(s) {
        return fit_bezier(&pts);
    }
    parse_gsap(s).map(|b| (b, 0.0))
}

// ---------------------------------------------------------------- Bounce / Elastic

/// easings.net `easeOutBounce`.
pub fn ease_out_bounce(x: f64) -> f64 {
    let (n1, d1) = (7.5625, 2.75);
    if x < 1.0 / d1 {
        n1 * x * x
    } else if x < 2.0 / d1 {
        let x = x - 1.5 / d1;
        n1 * x * x + 0.75
    } else if x < 2.5 / d1 {
        let x = x - 2.25 / d1;
        n1 * x * x + 0.9375
    } else {
        let x = x - 2.625 / d1;
        n1 * x * x + 0.984375
    }
}

/// easings.net `easeInBounce`.
pub fn ease_in_bounce(x: f64) -> f64 {
    1.0 - ease_out_bounce(1.0 - x)
}

/// easings.net `easeInOutBounce`.
pub fn ease_in_out_bounce(x: f64) -> f64 {
    if x < 0.5 { (1.0 - ease_out_bounce(1.0 - 2.0 * x)) / 2.0 } else { (1.0 + ease_out_bounce(2.0 * x - 1.0)) / 2.0 }
}

const C4: f64 = 2.0 * std::f64::consts::PI / 3.0;
const C5: f64 = 2.0 * std::f64::consts::PI / 4.5;

/// easings.net `easeInElastic`.
pub fn ease_in_elastic(x: f64) -> f64 {
    if x <= 0.0 {
        0.0
    } else if x >= 1.0 {
        1.0
    } else {
        -(2f64.powf(10.0 * x - 10.0)) * ((x * 10.0 - 10.75) * C4).sin()
    }
}

/// easings.net `easeOutElastic`.
pub fn ease_out_elastic(x: f64) -> f64 {
    if x <= 0.0 {
        0.0
    } else if x >= 1.0 {
        1.0
    } else {
        2f64.powf(-10.0 * x) * ((x * 10.0 - 0.75) * C4).sin() + 1.0
    }
}

/// easings.net `easeInOutElastic`.
pub fn ease_in_out_elastic(x: f64) -> f64 {
    if x <= 0.0 {
        0.0
    } else if x >= 1.0 {
        1.0
    } else if x < 0.5 {
        -(2f64.powf(20.0 * x - 10.0) * ((20.0 * x - 11.125) * C5).sin()) / 2.0
    } else {
        2f64.powf(-20.0 * x + 10.0) * ((20.0 * x - 11.125) * C5).sin() / 2.0 + 1.0
    }
}

/// One piece of a curve split into keyframe segments: from `(x0, y0)` to `(x1, y1)` in the
/// progress square, playing `bezier` in its own normalised square.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Piece {
    pub x0: f64,
    pub y0: f64,
    pub x1: f64,
    pub y1: f64,
    pub bezier: Bezier,
}

/// An easing function (f(0) = 0, f(1) = 1) as keyframe segments: split at its turning points and
/// kinks (local extremes, refined), dropping turns smaller than 0.2 % of the motion, and each
/// piece fitted with one cubic bezier. Returns the pieces and the largest fitting error (in
/// the whole curve's units). Used for Bounce and Elastic, which one cubic can't play.
pub fn piecewise(f: fn(f64) -> f64) -> (Vec<Piece>, f64) {
    const N: usize = 2000;
    let ys: Vec<f64> = (0..=N).map(|k| f(k as f64 / N as f64)).collect();
    let mut breaks = vec![0.0];
    for k in 1..N {
        let (d0, d1) = (ys[k] - ys[k - 1], ys[k + 1] - ys[k]);
        if d0 * d1 < 0.0 || (d0 != 0.0 && d1 == 0.0) {
            // Refine the extreme within the neighbouring samples (golden-section search).
            let max = d0 > 0.0;
            let (mut lo, mut hi) = ((k - 1) as f64 / N as f64, (k + 1) as f64 / N as f64);
            for _ in 0..60 {
                let m1 = lo + (hi - lo) * 0.382;
                let m2 = lo + (hi - lo) * 0.618;
                if (f(m1) < f(m2)) == max {
                    lo = m1;
                } else {
                    hi = m2;
                }
            }
            breaks.push((lo + hi) * 0.5);
        }
    }
    breaks.push(1.0);
    // Turns smaller than 0.2 % of the motion aren't worth a keyframe.
    let mut kept: Vec<f64> = vec![0.0];
    for &x in &breaks[1..] {
        let last = *kept.last().unwrap_or(&0.0);
        if x <= last + 1e-6 || x >= 1.0 - 1e-6 || (f(x) - f(last)).abs() < 0.002 {
            continue;
        }
        kept.push(x);
    }
    kept.push(1.0);
    let mut pieces = vec![];
    let mut err: f64 = 0.0;
    // A piece one cubic plays worse than 0.5 % of the motion is halved (at most three times).
    let mut todo: Vec<(f64, f64, u8)> = kept.windows(2).rev().map(|w| (w[0], w[1], 0)).collect();
    while let Some((x0, x1, depth)) = todo.pop() {
        let (y0, y1) = (f(x0), f(x1));
        let (dx, dy) = (x1 - x0, y1 - y0);
        let xs: Vec<f64> = (0..=64).map(|k| x0 + dx * k as f64 / 64.0).collect();
        let fit = if dy.abs() < 1e-12 { None } else { fit_bezier(&xs.iter().map(|x| [(x - x0) / dx, (f(*x) - y0) / dy]).collect::<Vec<_>>()) };
        let (bezier, e) = match fit {
            Some((b, e)) => (b, e * dy.abs()),
            None => (LINEAR, xs.iter().map(|x| (f(*x) - y0).abs()).fold(0.0, f64::max)),
        };
        if e > 0.005 && depth < 3 {
            let m = (x0 + x1) * 0.5;
            todo.push((m, x1, depth + 1));
            todo.push((x0, m, depth + 1));
            continue;
        }
        err = err.max(e);
        pieces.push(Piece { x0, y0, x1, y1, bezier });
    }
    (pieces, err)
}

/// The part of bezier `b` between time fractions `xa` and `xb` (0 ≤ xa < xb ≤ 1) as a bezier of
/// its own normalised square, with the progress at both ends: `(bezier, ya, yb)`. Exact
/// (de Casteljau split). `None` when the part doesn't move.
pub fn sub_curve(b: Bezier, xa: f64, xb: f64) -> Option<(Bezier, f64, f64)> {
    let (x1, x2) = (b[0].clamp(0.0, 1.0), b[2].clamp(0.0, 1.0));
    let ua = solve_u(0.0, x1, x2, 1.0, xa.clamp(0.0, 1.0));
    let ub = solve_u(0.0, x1, x2, 1.0, xb.clamp(0.0, 1.0));
    let px = [0.0, x1, x2, 1.0];
    let py = [0.0, b[1], b[3], 1.0];
    let split = |p: [f64; 4]| -> [f64; 4] {
        // Control points of the part u in [ua, ub] of a 1-D cubic: values and scaled derivatives.
        let (a, d) = (bez(p[0], p[1], p[2], p[3], ua), bez(p[0], p[1], p[2], p[3], ub));
        let s = ub - ua;
        let da = crate::bez_d(p[0], p[1], p[2], p[3], ua) * s / 3.0;
        let dd = crate::bez_d(p[0], p[1], p[2], p[3], ub) * s / 3.0;
        [a, a + da, d - dd, d]
    };
    let (sx, sy) = (split(px), split(py));
    let (w, h) = (sx[3] - sx[0], sy[3] - sy[0]);
    if w.abs() < 1e-12 || h.abs() < 1e-12 {
        return None;
    }
    Some(([(sx[1] - sx[0]) / w, (sy[1] - sy[0]) / h, (sx[2] - sx[0]) / w, (sy[2] - sy[0]) / h], sy[0], sy[3]))
}

/// The time fraction where bezier `b` first reaches progress `y` (curves that overshoot reach
/// some progress more than once). `None` when it never does.
pub fn time_of_progress(b: Bezier, y: f64) -> Option<f64> {
    const N: usize = 512;
    let mut prev = (0.0, bezier_progress(b, 0.0));
    if (prev.1 - y).abs() < 1e-12 {
        return Some(0.0);
    }
    for k in 1..=N {
        let x = k as f64 / N as f64;
        let v = bezier_progress(b, x);
        if (prev.1 - y) * (v - y) <= 0.0 {
            let (mut lo, mut hi) = (prev.0, x);
            let up = v >= prev.1;
            for _ in 0..60 {
                let m = (lo + hi) * 0.5;
                if (bezier_progress(b, m) < y) == up {
                    lo = m;
                } else {
                    hi = m;
                }
            }
            return Some((lo + hi) * 0.5);
        }
        prev = (x, v);
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use effectcraft_time::Tick;

    /// xorshift64*: a fixed-seed generator so the "random" curves are the same on every run.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> f64 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            (self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 / (1u64 << 53) as f64
        }
        fn range(&mut self, a: f64, b: f64) -> f64 {
            a + (b - a) * self.next()
        }
    }

    fn s(x: f64) -> Tick {
        Tick::from_seconds_f64(x)
    }

    #[test]
    fn ease_to_bezier_inverts_bezier_to_eases_on_random_curves() {
        let mut r = Rng(0x5eed_cafe_f00d_0006);
        for _ in 0..20_000 {
            let b = [r.range(MIN_INFLUENCE, 1.0), r.range(-2.0, 3.0), r.range(MIN_INFLUENCE, 1.0 - MIN_INFLUENCE), r.range(-2.0, 3.0)];
            let dv = r.range(-500.0, 500.0);
            let dt = r.range(0.01, 20.0);
            if dv.abs() < 1e-3 {
                continue;
            }
            let (o, i) = bezier_to_eases(b, dv, dt);
            let back = ease_to_bezier(o, i, dv, dt).unwrap();
            for k in 0..4 {
                assert!((back[k] - b[k]).abs() < 1e-9, "{b:?} → {back:?} (dv {dv}, dt {dt})");
            }
            // And the other way round: eases → bezier → the same eases.
            let (o2, i2) = bezier_to_eases(back, dv, dt);
            assert!((o2.speed - o.speed).abs() <= 1e-9 * o.speed.abs().max(1.0) && (o2.influence - o.influence).abs() < 1e-12);
            assert!((i2.speed - i.speed).abs() <= 1e-9 * i.speed.abs().max(1.0) && (i2.influence - i.influence).abs() < 1e-12);
        }
        assert_eq!(ease_to_bezier(Ease::EASY, Ease::EASY, 0.0, 1.0), None);
        assert_eq!(ease_to_bezier(Ease::EASY, Ease::EASY, 1.0, 0.0), None);
    }

    #[test]
    fn segment_bezier_reads_back_what_was_applied_and_plays_it() {
        let mut r = Rng(42);
        for _ in 0..200 {
            let b = [r.range(0.01, 0.99), r.range(-0.5, 1.5), r.range(0.01, 0.99), r.range(-0.5, 1.5)];
            let (v0, v1, dur) = (r.range(-100.0, 100.0), r.range(-100.0, 100.0), r.range(0.1, 5.0));
            let mut a = Keyframe::new(s(1.0), Value::Scalar(v0));
            let mut z = Keyframe::new(s(1.0 + dur), Value::Scalar(v1));
            let dt = secs(z.time) - secs(a.time);
            let (o, i) = bezier_to_eases(b, v1 - v0, dt);
            a.out_interp = Interp::Bezier;
            z.in_interp = Interp::Bezier;
            a.out_ease = vec![o];
            z.in_ease = vec![i];
            let keys = [a, z];
            let back = segment_bezier(&keys, 0, 0, false).unwrap();
            for k in 0..4 {
                assert!((back[k] - b[k]).abs() < 1e-9, "{b:?} {back:?}");
            }
            // The sampled progress is what the segment plays.
            for p in segment_progress(&keys, 0, 0, false, 16).unwrap() {
                let t = Tick(keys[0].time.0 + ((keys[1].time.0 - keys[0].time.0) as f64 * p[0]).round() as i64);
                let v = crate::evaluate(&keys, t, false).unwrap().as_f64();
                assert!((v - (v0 + p[1] * (v1 - v0))).abs() < 1e-6, "{p:?}");
                assert!((p[1] - bezier_progress(b, p[0])).abs() < 1e-6);
            }
        }
    }

    /// A Linear side was measured at 33.3% influence while playback uses 16.7%, so an eased side into a Linear side did not match the played value.
    #[test]
    fn a_linear_in_side_matches_playback() {
        let mut a = Keyframe::new(s(0.0), Value::Scalar(0.0));
        let b = Keyframe::new(s(1.0), Value::Scalar(100.0));
        a.out_interp = Interp::Bezier;
        a.out_ease = vec![Ease { speed: 0.0, influence: 0.5 }];
        let keys = [a, b];
        let progress = segment_progress(&keys, 0, 0, false, 4).expect("segment");
        let bezier = segment_bezier(&keys, 0, 0, false).expect("bezier");
        for frac in [0.25, 0.5, 0.75] {
            let sample = progress.iter().find(|p| (p[0] - frac).abs() < 1e-9).expect("sample");
            let t = Tick(keys[0].time.0 + ((keys[1].time.0 - keys[0].time.0) as f64 * frac).round() as i64);
            let played = crate::evaluate(&keys, t, false).expect("value").as_f64();
            let from_progress = sample[1] * 100.0;
            let from_bezier = bezier_progress(bezier, frac) * 100.0;
            assert!((from_progress - played).abs() < 1e-6, "progress {frac}: curve {from_progress} play {played}");
            assert!((from_bezier - played).abs() < 1e-6, "bezier {frac}: curve {from_bezier} play {played}");
        }
    }

    #[test]
    fn linear_sides_read_as_a_straight_curve_and_holds_as_none() {
        let keys = [Keyframe::new(s(0.0), Value::Scalar(0.0)), Keyframe::new(s(2.0), Value::Scalar(10.0))];
        let b = segment_bezier(&keys, 0, 0, false).unwrap();
        assert!(is_linear(b), "{b:?}");
        let held = [Keyframe::new(s(0.0), Value::Scalar(0.0)).hold(), Keyframe::new(s(2.0), Value::Scalar(10.0))];
        assert_eq!(segment_bezier(&held, 0, 0, false), None);
        assert_eq!(segment_bezier(&keys, 1, 0, false), None);
        assert_eq!(segment_bezier(&keys, usize::MAX, 0, false), None);
        let flat = [Keyframe::new(s(0.0), Value::Scalar(3.0)), Keyframe::new(s(2.0), Value::Scalar(3.0))];
        assert_eq!(segment_bezier(&flat, 0, 0, false), None);
    }

    #[test]
    fn spatial_segments_use_the_path_length() {
        let mut a = Keyframe::new(s(0.0), Value::Vec2([0.0, 0.0]));
        let mut z = Keyframe::new(s(1.0), Value::Vec2([300.0, 400.0]));
        a.spatial_auto = false;
        z.spatial_auto = false;
        let b = [0.3, 0.0, 0.6, 1.0];
        let len = 500.0;
        let (o, i) = bezier_to_eases(b, len, 1.0);
        a.out_interp = Interp::Bezier;
        z.in_interp = Interp::Bezier;
        a.out_ease = vec![o];
        z.in_ease = vec![i];
        let keys = [a, z];
        let se = segment_ease(&keys, 0, 1, true).unwrap();
        assert!((se.dv - len).abs() < 1e-6);
        let back = segment_bezier(&keys, 0, 7, true).unwrap();
        for k in 0..4 {
            assert!((back[k] - b[k]).abs() < 1e-6, "{back:?}");
        }
        // Played along the path: progress at mid time.
        let p = crate::evaluate(&keys, s(0.5), true).unwrap().as_vec2();
        let f = (p[0] * p[0] + p[1] * p[1]).sqrt() / len;
        assert!((f - bezier_progress(b, 0.5)).abs() < 2e-3, "{f}");
    }

    #[test]
    fn transforms_keep_the_ends_and_invert_themselves() {
        let b = [0.42, 0.0, 1.0, 1.0];
        let near = |a: Bezier, e: Bezier| a.iter().zip(e).all(|(a, e)| (a - e).abs() < 1e-12);
        assert!(near(reverse(b), [0.0, 0.0, 0.58, 1.0]));
        assert!(near(reverse(reverse(b)), b));
        assert!(near(mirror(mirror(b)), b));
        assert!(near(flip_y(flip_y(b)), b));
        assert!(near(flip_y(b), [0.42, 1.0, 1.0, 0.0]));
        // The reverse plays the motion backwards.
        for k in 0..=10 {
            let x = k as f64 / 10.0;
            assert!((bezier_progress(reverse(b), x) - (1.0 - bezier_progress(b, 1.0 - x))).abs() < 1e-9);
        }
    }

    #[test]
    fn cubic_bezier_text_round_trips() {
        let mut r = Rng(7);
        for _ in 0..500 {
            let b = [r.range(0.0, 1.0), r.range(-1.0, 2.0), r.range(0.0, 1.0), r.range(-1.0, 2.0)];
            let t = format_cubic_bezier(b);
            let back = parse_cubic_bezier(&t).unwrap();
            for k in 0..4 {
                assert!((back[k] - b[k]).abs() <= 5e-5, "{t}");
            }
        }
        assert_eq!(format_cubic_bezier([0.4, 0.0, 0.2, 1.0]), "cubic-bezier(0.4, 0, 0.2, 1)");
        assert_eq!(parse_cubic_bezier("CUBIC-BEZIER( .25,.1 , .25,1 );"), Some([0.25, 0.1, 0.25, 1.0]));
        assert_eq!(parse_cubic_bezier("[0.1 0.2 0.3 0.4]"), Some([0.1, 0.2, 0.3, 0.4]));
        assert_eq!(parse_cubic_bezier("ease-in-out"), Some([0.42, 0.0, 0.58, 1.0]));
        assert_eq!(parse_cubic_bezier("cubic-bezier(1, 2, 3)"), None);
        assert_eq!(parse_cubic_bezier("cubic-bezier(1, nan, 3, 4)"), None);
        assert_eq!(parse_cubic_bezier("cubic-bezier"), None);
    }

    #[test]
    fn css_linear_round_trips_through_a_fit() {
        for b in [[0.42, 0.0, 0.58, 1.0], [0.34, 1.56, 0.64, 1.0], [0.05, 0.7, 0.1, 1.0], [0.7, 0.0, 0.84, 0.0]] {
            let t = format_css_linear(b, 40);
            assert!(t.starts_with("linear(0, ") && t.ends_with(", 1)") && t.contains("%, "), "{t}");
            let pts = parse_css_linear(&t).unwrap();
            assert_eq!(pts.len(), 41);
            for p in &pts {
                assert!((p[1] - bezier_progress(b, p[0])).abs() < 1e-4, "{p:?}");
            }
            let (fit, err) = parse_curve(&t).unwrap();
            assert!(err < 2e-3, "{b:?} → {fit:?}: {err}");
        }
        // CSS position rules: missing positions spread evenly, never back in time, two-position stops.
        let pts = parse_css_linear("linear(0, 0.25, 1 75%, 1 50%, 0.5 80% 90%, 1)").unwrap();
        let xs: Vec<f64> = pts.iter().map(|p| p[0]).collect();
        assert_eq!(xs.len(), 7);
        for (x, e) in xs.iter().zip([0.0, 0.375, 0.75, 0.75, 0.8, 0.9, 1.0]) {
            assert!((x - e).abs() < 1e-12, "{xs:?}");
        }
        // The shortest form, just the two ends, is a straight line.
        let (b, err) = parse_curve("linear(0, 1)").unwrap();
        assert!(is_linear(b) && err < 1e-12, "{b:?}");
        assert_eq!(parse_css_linear("linear(0)"), None);
        assert_eq!(parse_css_linear("linear(0, x 5%, 1)"), None);
        assert_eq!(parse_css_linear("cubic-bezier(0, 0, 1, 1)"), None);
    }

    #[test]
    fn gsap_custom_ease_round_trips() {
        let b = [0.42, 0.0, 0.58, 1.0];
        let t = format_gsap(b, "my \"ease\"");
        assert_eq!(t, "CustomEase.create(\"my ease\", \"M0,0 C0.42,0 0.58,1 1,1\")");
        assert_eq!(parse_gsap(&t), Some(b));
        assert_eq!(parse_curve(&t).map(|c| c.0), Some(b));
        // Path data alone, relative commands, other boxes (SVG coordinates with y down).
        assert_eq!(parse_gsap("M0,0 c0.42,0 0.58,1 1,1"), Some(b));
        let flipped = parse_gsap("M0,100 C42,100 58,0 100,0").unwrap();
        for k in 0..4 {
            assert!((flipped[k] - b[k]).abs() < 1e-12, "{flipped:?}");
        }
        assert_eq!(parse_gsap("CustomEase.create('x', '0.1,0.2,0.3,0.4')"), Some([0.1, 0.2, 0.3, 0.4]));
        // A name with another quote character in it (a user preset called
        // "Bob's ease") still round trips.
        for name in ["Bob's ease", "`tick`", "it's \"quoted\""] {
            let t = format_gsap(b, name);
            assert_eq!(parse_gsap(&t), Some(b), "{t}");
        }
        assert_eq!(parse_gsap("CustomEase.create(\"a\", 'M0,0 C0.42,0 0.58,1 1,1')"), Some(b));
        assert_eq!(parse_gsap("CustomEase.create(\"unterminated, \"M0,0 C0.42,0 0.58,1 1,1"), None);
        // Two segments that split one cubic are representable; a bounce isn't.
        let (l, r) = split_half(b);
        let two = format!("M0,0 C{},{} {},{} {},{} C{},{} {},{} 1,1", l[1][0], l[1][1], l[2][0], l[2][1], l[3][0], l[3][1], r[1][0], r[1][1], r[2][0], r[2][1]);
        let fit = parse_gsap(&two).unwrap();
        for k in 0..=20 {
            let x = k as f64 / 20.0;
            assert!((bezier_progress(fit, x) - bezier_progress(b, x)).abs() < 2e-3);
        }
        assert_eq!(parse_gsap("M0,0 C0.2,0 0.3,1 0.4,1 C0.5,1 0.6,0.5 0.7,0.5 C0.8,0.5 0.9,1 1,1"), None);
        assert_eq!(parse_gsap("M0,0 C0.42,0 0.58,1"), None);
        assert_eq!(parse_gsap("M0,0 Q0.5,0 1,1"), None);
        assert_eq!(parse_gsap("M0,0 C0.4,0 0.6,0 1,0"), None);
    }

    /// The two halves (u = 0.5) of a progress bezier, as point lists.
    fn split_half(b: Bezier) -> ([[f64; 2]; 4], [[f64; 2]; 4]) {
        let p = [[0.0, 0.0], [b[0], b[1]], [b[2], b[3]], [1.0, 1.0]];
        let mid = |a: [f64; 2], c: [f64; 2]| [(a[0] + c[0]) / 2.0, (a[1] + c[1]) / 2.0];
        let (p01, p12, p23) = (mid(p[0], p[1]), mid(p[1], p[2]), mid(p[2], p[3]));
        let (p012, p123) = (mid(p01, p12), mid(p12, p23));
        let m = mid(p012, p123);
        ([p[0], p01, p012, m], [m, p123, p23, p[3]])
    }

    #[test]
    fn fitting_recovers_a_bezier() {
        let b = [0.25, 0.1, 0.25, 1.0];
        let (fit, err) = fit_bezier(&sample(b, 64)).unwrap();
        assert!(err < 5e-4, "{fit:?} {err}");
        assert_eq!(fit_bezier(&[[0.0, 0.0]]), None);
    }

    /// Pasted or imported curve text can be huge: fitting it stays fast and still recovers the
    /// curve (a 20 000-stop `linear()` took 3 s and a 2 000-segment path 10 s before).
    #[test]
    fn huge_pasted_curves_fit_quickly() {
        let b = [0.42, 0.0, 0.58, 1.0];
        let start = std::time::Instant::now();
        let (fit, err) = parse_curve(&format_css_linear(b, 1000)).unwrap();
        assert!(err < 2e-3 && near4(fit, b, 0.02), "{fit:?} {err}");
        let stops: Vec<String> = (0..=20_000).map(|k| format!("{}", bezier_progress(b, k as f64 / 20_000.0))).collect();
        let (fit, err) = parse_curve(&format!("linear({})", stops.join(", "))).unwrap();
        assert!(err < 2e-3 && near4(fit, b, 0.02), "{fit:?} {err}");
        let mut path = String::from("M0,0");
        for k in 0..2000 {
            let (a, z) = (k as f64 / 2000.0, (k + 1) as f64 / 2000.0);
            path.push_str(&format!(" C{a},{a} {z},{z} {z},{z}"));
        }
        assert!(parse_gsap(&path).is_some_and(is_linear_ish));
        assert!(start.elapsed() < std::time::Duration::from_secs(3), "{:?}", start.elapsed());
    }

    fn near4(a: Bezier, b: Bezier, tol: f64) -> bool {
        a.iter().zip(b).all(|(x, y)| (x - y).abs() <= tol)
    }

    fn is_linear_ish(b: Bezier) -> bool {
        (0..=10).all(|k| (bezier_progress(b, k as f64 / 10.0) - k as f64 / 10.0).abs() < 2e-3)
    }

    #[test]
    fn sub_curves_are_exact_parts() {
        let b = [0.34, 1.56, 0.64, 1.0];
        let (sb, ya, yb) = sub_curve(b, 0.2, 0.7).unwrap();
        for k in 0..=10 {
            let f = k as f64 / 10.0;
            let x = 0.2 + 0.5 * f;
            let whole = bezier_progress(b, x);
            let part = ya + (yb - ya) * bezier_progress(sb, f);
            assert!((whole - part).abs() < 1e-7, "{x}: {whole} {part}");
        }
        let x = time_of_progress(b, 0.5).unwrap();
        assert!((bezier_progress(b, x) - 0.5).abs() < 1e-9);
        assert_eq!(time_of_progress([0.4, 0.0, 0.6, 1.0], 2.0), None);
    }

    #[test]
    fn bounce_and_elastic_split_into_fitted_pieces() {
        for (f, min, max) in [
            (ease_out_bounce as fn(f64) -> f64, 6, 8),
            (ease_in_bounce, 6, 8),
            (ease_in_out_bounce, 8, 16),
            (ease_out_elastic, 4, 12),
            (ease_in_elastic, 4, 12),
            (ease_in_out_elastic, 4, 14),
        ] {
            let (pieces, err) = piecewise(f);
            assert!((min..=max).contains(&pieces.len()), "{} pieces", pieces.len());
            assert!(err < 0.01, "{err}");
            assert_eq!(pieces.first().map(|p| p.x0), Some(0.0));
            assert_eq!(pieces.last().map(|p| p.x1), Some(1.0));
            for w in pieces.windows(2) {
                assert_eq!(w[0].x1, w[1].x0);
            }
            // The pieces play the function.
            for p in &pieces {
                for k in 0..=8 {
                    let fr = k as f64 / 8.0;
                    let x = p.x0 + (p.x1 - p.x0) * fr;
                    let y = p.y0 + (p.y1 - p.y0) * bezier_progress(p.bezier, fr);
                    assert!((y - f(x)).abs() < 0.012, "{x}: {y} vs {}", f(x));
                }
            }
        }
        // Bounce impacts land exactly on 1.
        let (pieces, _) = piecewise(ease_out_bounce);
        assert!((pieces[0].x1 - 1.0 / 2.75).abs() < 1e-6 && (pieces[0].y1 - 1.0).abs() < 1e-9, "{:?}", pieces[0]);
    }
}
