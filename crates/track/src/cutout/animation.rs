//! Remove Background on animation:
//! the animation matte model's foreground (isnet-anime, a `w × h` probability plane of the
//! frame) as SAM 2.1's mask prompt for one anchor ([`prior`]), and its characters as objects for
//! **Auto ▾ All Characters** ([`characters`]).
//!
//! The mask prompt is SAM's `256 × 256` logits stretched over the whole frame (as the rest of
//! Remove Background uses it): inside the anchor's boxes (else the matte's parts under its positive
//! points) the matte's probability, elsewhere background. The logits stay within
//! ±[`ASSIST_LOGIT`], a hint the user's points still override.

/// The side of SAM's mask prompt.
pub const LOW: usize = 256;
/// The largest logit the hint gives (probability 0.88). Kept low: the matte often takes the
/// background between two characters for a character, and a surer hint makes SAM keep it.
pub const ASSIST_LOGIT: f32 = 2.0;
/// Auto ▾ All Characters keeps the matte's parts covering at least this share of the frame.
pub const MIN_SHARE: f32 = 0.02;
/// The interior points each character gets as prompts (with its box).
pub const CHARACTER_POINTS: usize = 3;
/// The long side the characters are found at (the matte is reduced to it).
const WORK_SIDE: usize = 512;

/// The connected parts (≥ 0.5, 4-connected) of a `w × h` plane: each pixel's label (`u32::MAX`:
/// background) and each label's pixel count.
fn label(on: &[bool], w: usize, h: usize) -> (Vec<u32>, Vec<usize>) {
    let n = w * h;
    let mut lab = vec![u32::MAX; n];
    let mut sizes = vec![];
    let mut stack = vec![];
    for start in 0..n.min(on.len()) {
        if lab[start] != u32::MAX || !on[start] {
            continue;
        }
        let id = sizes.len() as u32;
        let mut count = 0usize;
        lab[start] = id;
        stack.push(start);
        while let Some(i) = stack.pop() {
            count += 1;
            let (x, y) = (i % w, i / w);
            let mut visit = |j: usize| {
                if lab[j] == u32::MAX && on[j] {
                    lab[j] = id;
                    stack.push(j);
                }
            };
            if x > 0 {
                visit(i - 1);
            }
            if x + 1 < w {
                visit(i + 1);
            }
            if y > 0 {
                visit(i - w);
            }
            if y + 1 < h {
                visit(i + w);
            }
        }
        sizes.push(count);
    }
    (lab, sizes)
}

/// The part of `matte` (`w × h`, a frame of `size` source pixels) an anchor points at: the
/// matte inside the union of `boxes` (source pixels) when there are any, else its connected parts
/// under the `positives` (source pixels). `None`: no box and no positive point on the matte.
pub fn region(matte: &[f32], w: usize, h: usize, boxes: &[[f32; 4]], positives: &[[f32; 2]], size: (u32, u32)) -> Option<Vec<f32>> {
    if w == 0 || h == 0 || matte.len() != w * h || size.0 == 0 || size.1 == 0 {
        return None;
    }
    let (sx, sy) = (w as f32 / size.0 as f32, h as f32 / size.1 as f32);
    let boxes: Vec<[f32; 4]> = boxes
        .iter()
        .filter(|b| b.iter().all(|v| v.is_finite()))
        .map(|b| [b[0].min(b[2]) * sx, b[1].min(b[3]) * sy, b[0].max(b[2]) * sx, b[1].max(b[3]) * sy])
        .collect();
    if !boxes.is_empty() {
        let inside = |x: usize, y: usize| {
            let (px, py) = (x as f32 + 0.5, y as f32 + 0.5);
            boxes.iter().any(|b| px >= b[0] && px < b[2] && py >= b[1] && py < b[3])
        };
        return Some((0..w * h).map(|i| if inside(i % w, i / w) { matte[i].clamp(0.0, 1.0) } else { 0.0 }).collect());
    }
    let on: Vec<bool> = matte.iter().map(|v| *v >= 0.5).collect();
    let (lab, _) = label(&on, w, h);
    let keep: Vec<u32> = positives
        .iter()
        .filter(|p| p[0].is_finite() && p[1].is_finite())
        .filter_map(|p| {
            let (x, y) = ((p[0] * sx).floor(), (p[1] * sy).floor());
            if x < 0.0 || y < 0.0 || x as usize >= w || y as usize >= h {
                return None;
            }
            lab.get(y as usize * w + x as usize).copied().filter(|l| *l != u32::MAX)
        })
        .collect();
    if keep.is_empty() {
        return None;
    }
    // The kept parts with their soft edge: a pixel below 0.5 stays when a kept part touches it.
    let near = |i: usize| {
        let (x, y) = (i % w, i / w);
        let mut n = [Some(i), None, None, None, None];
        if x > 0 {
            n[1] = Some(i - 1);
        }
        if x + 1 < w {
            n[2] = Some(i + 1);
        }
        if y > 0 {
            n[3] = Some(i - w);
        }
        if y + 1 < h {
            n[4] = Some(i + w);
        }
        n.into_iter().flatten().any(|j| keep.contains(&lab[j]))
    };
    Some((0..w * h).map(|i| if near(i) { matte[i].clamp(0.0, 1.0) } else { 0.0 }).collect())
}

/// A probability plane (`w × h`) as SAM's `256 × 256` mask prompt: each cell's mean probability
/// as a logit within ±[`ASSIST_LOGIT`].
pub fn logits(p: &[f32], w: usize, h: usize) -> Option<Vec<f32>> {
    if w == 0 || h == 0 || p.len() != w * h {
        return None;
    }
    let cap = 1.0 / (1.0 + (-ASSIST_LOGIT).exp());
    let mut out = vec![0.0; LOW * LOW];
    for gy in 0..LOW {
        let (y0, y1) = (gy * h / LOW, ((gy + 1) * h).div_ceil(LOW).max(gy * h / LOW + 1).min(h));
        for gx in 0..LOW {
            let (x0, x1) = (gx * w / LOW, ((gx + 1) * w).div_ceil(LOW).max(gx * w / LOW + 1).min(w));
            let (mut s, mut n) = (0.0f32, 0usize);
            for y in y0..y1 {
                for v in &p[y * w + x0..y * w + x1] {
                    s += v.clamp(0.0, 1.0);
                    n += 1;
                }
            }
            let v = if n == 0 { 0.0 } else { s / n as f32 }.clamp(1.0 - cap, cap);
            out[gy * LOW + gx] = (v / (1.0 - v)).ln().clamp(-ASSIST_LOGIT, ASSIST_LOGIT);
        }
    }
    Some(out)
}

/// The animation assist's mask prompt for one anchor ([`region`], then [`logits`]); `None`: the
/// anchor points at no part of the matte.
pub fn prior(matte: &[f32], w: usize, h: usize, boxes: &[[f32; 4]], positives: &[[f32; 2]], size: (u32, u32)) -> Option<Vec<f32>> {
    let r = region(matte, w, h, boxes, positives, size)?;
    r.iter().any(|v| *v >= 0.5).then(|| logits(&r, w, h)).flatten()
}

/// A character Auto ▾ All Characters found: its box and interior points (source pixels) and the
/// share of the frame it covers.
#[derive(Clone, Debug, PartialEq)]
pub struct Character {
    pub bbox: [f32; 4],
    pub points: Vec<[f32; 2]>,
    pub share: f32,
}

/// Squared Euclidean distance of every pixel to the nearest `false` one of `inside` (`w × h`);
/// outside the plane counts as `false`.
fn depth(inside: &[bool], w: usize, h: usize) -> Vec<f32> {
    // Two passes of the 1-D lower envelope (Felzenszwalb & Huttenlocher), padded by one pixel so
    // the plane's border counts as outside. "Far" is finite (larger than any distance here) so
    // the parabolas' sums keep their precision.
    let (pw, ph) = (w + 2, h + 2);
    let far = ((pw + ph) as f64).powi(2) + 1.0;
    let mut g: Vec<f64> = (0..pw * ph)
        .map(|i| {
            let (x, y) = (i % pw, i / pw);
            let on = x > 0 && y > 0 && x <= w && y <= h && inside.get((y - 1) * w + (x - 1)).copied().unwrap_or(false);
            if on { far } else { 0.0 }
        })
        .collect();
    let mut col = vec![0.0f64; ph.max(pw)];
    let mut out = vec![0.0f64; ph.max(pw)];
    for x in 0..pw {
        for y in 0..ph {
            col[y] = g[y * pw + x];
        }
        envelope(&col[..ph], &mut out[..ph]);
        for y in 0..ph {
            g[y * pw + x] = out[y];
        }
    }
    for y in 0..ph {
        col[..pw].copy_from_slice(&g[y * pw..(y + 1) * pw]);
        envelope(&col[..pw], &mut out[..pw]);
        g[y * pw..(y + 1) * pw].copy_from_slice(&out[..pw]);
    }
    (0..w * h).map(|i| g[(i / w + 1) * pw + i % w + 1] as f32).collect()
}

/// The 1-D squared distance transform of `f` into `d` (same length; Felzenszwalb & Huttenlocher).
fn envelope(f: &[f64], d: &mut [f64]) {
    let n = f.len().min(d.len());
    if n == 0 {
        return;
    }
    let mut v = vec![0usize; n];
    let mut z = vec![0.0f64; n + 1];
    let mut k = 0usize;
    z[0] = f64::NEG_INFINITY;
    z[1] = f64::INFINITY;
    let cross = |q: usize, p: usize| ((f[q] + (q * q) as f64) - (f[p] + (p * p) as f64)) / (2.0 * (q as f64 - p as f64));
    for q in 1..n {
        let mut s = cross(q, v[k]);
        // z[0] is -inf, so k never drops below 0.
        while k > 0 && s <= z[k] {
            k -= 1;
            s = cross(q, v[k]);
        }
        k += 1;
        v[k] = q;
        z[k] = s;
        z[k + 1] = f64::INFINITY;
    }
    k = 0;
    for (q, out) in d.iter_mut().take(n).enumerate() {
        while z[k + 1] < q as f64 {
            k += 1;
        }
        let p = v[k];
        *out = (q as f64 - p as f64).powi(2) + f[p];
    }
}

/// The squared distance of every pixel inside `inside` to the nearest pixel outside
/// it (the plane's border counts as outside); public for the bench's scripted user.
pub fn inner_depth(inside: &[bool], w: usize, h: usize) -> Vec<f32> {
    if w == 0 || h == 0 || inside.len() != w * h {
        return vec![];
    }
    depth(inside, w, h)
}

/// `n` points well inside a part: the deepest pixel first, then each next one the deepest of
/// those at least half as deep, farthest from the ones chosen (pixel centres of the `w`-wide grid).
fn interior_points(depth: &[f32], members: &[usize], w: usize, n: usize) -> Vec<[f32; 2]> {
    let Some(best) = members.iter().copied().max_by(|a, b| depth[*a].total_cmp(&depth[*b]).then(b.cmp(a))) else { return vec![] };
    let deep: Vec<usize> = members.iter().copied().filter(|i| depth[*i] >= depth[best] * 0.25).collect();
    let mut chosen = vec![best];
    while chosen.len() < n {
        let far =
            |i: usize| chosen.iter().map(|c| ((i % w) as f32 - (c % w) as f32).powi(2) + ((i / w) as f32 - (c / w) as f32).powi(2)).fold(f32::MAX, f32::min);
        match deep.iter().copied().filter(|i| !chosen.contains(i)).max_by(|a, b| far(*a).total_cmp(&far(*b)).then(b.cmp(a))) {
            Some(i) if far(i) > 0.0 => chosen.push(i),
            _ => break,
        }
    }
    chosen.into_iter().map(|i| [(i % w) as f32 + 0.5, (i / w) as f32 + 0.5]).collect()
}

/// The characters on a frame: `matte`'s (`w × h`, the frame's `size` in source pixels) connected
/// parts ≥ 0.5 covering at least `min_share` of the frame, largest first, each with its box and
/// [`CHARACTER_POINTS`] interior points (source pixels).
pub fn characters(matte: &[f32], w: usize, h: usize, size: (u32, u32), min_share: f32) -> Vec<Character> {
    if w == 0 || h == 0 || matte.len() != w * h || size.0 == 0 || size.1 == 0 {
        return vec![];
    }
    // Reduced so a 4K matte stays quick: each cell is on when its mean is.
    let div = w.max(h).div_ceil(WORK_SIDE).max(1);
    let (rw, rh) = (w.div_ceil(div), h.div_ceil(div));
    let mut on = vec![false; rw * rh];
    for ry in 0..rh {
        for rx in 0..rw {
            let (mut s, mut n) = (0.0f32, 0usize);
            for y in ry * div..((ry + 1) * div).min(h) {
                for x in rx * div..((rx + 1) * div).min(w) {
                    s += matte[y * w + x];
                    n += 1;
                }
            }
            on[ry * rw + rx] = n > 0 && s / n as f32 >= 0.5;
        }
    }
    let (lab, sizes) = label(&on, rw, rh);
    let total = (rw * rh) as f32;
    let dep = depth(&on, rw, rh);
    let (kx, ky) = (size.0 as f32 / rw as f32, size.1 as f32 / rh as f32);
    let mut out: Vec<(usize, Character)> = vec![];
    for (id, count) in sizes.iter().enumerate() {
        let share = *count as f32 / total;
        if share < min_share {
            continue;
        }
        let members: Vec<usize> = (0..rw * rh).filter(|i| lab[*i] == id as u32).collect();
        let (mut x0, mut y0, mut x1, mut y1) = (usize::MAX, usize::MAX, 0, 0);
        for i in &members {
            let (x, y) = (i % rw, i / rw);
            (x0, y0, x1, y1) = (x0.min(x), y0.min(y), x1.max(x), y1.max(y));
        }
        let points = interior_points(&dep, &members, rw, CHARACTER_POINTS).into_iter().map(|p| [p[0] * kx, p[1] * ky]).collect();
        let bbox = [x0 as f32 * kx, y0 as f32 * ky, ((x1 + 1) as f32 * kx).min(size.0 as f32), ((y1 + 1) as f32 * ky).min(size.1 as f32)];
        out.push((*count, Character { bbox, points, share }));
    }
    out.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.bbox[0].total_cmp(&b.1.bbox[0])));
    out.into_iter().map(|(_, c)| c).collect()
}
