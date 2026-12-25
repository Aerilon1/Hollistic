//! Distort: Dual Lens Warp, Liquify and Rolling Shutter Repair.
//!
//! * **Dual Lens Warp** — two knots that pull the image toward themselves (positive amount) or
//!   push it away (negative), with a falloff exponent, optional tiling and supersampled
//!   antialiasing.
//! * **Liquify** — brush strokes build a displacement mesh (a grid of layer-space offsets). The
//!   strokes are the effect's data (the hidden `distortionMesh` text, one stroke per line, so it
//!   animates with hold keyframes and is written by the `liquify.stroke` command); replaying
//!   them is deterministic and cached. Tools: warp, turbulence, twirl clockwise / counter-
//!   clockwise, pucker, bloat, shift pixels, reflection, clone, reconstruction and freeze / thaw.
//!   Distortion Percentage scales the mesh and Distortion Mesh Offset moves it.
//! * **Rolling Shutter Repair** — every scanline of a CMOS frame is exposed a little later than
//!   the previous one, so moving content shears. Motion is measured between the neighbouring
//!   frames with pyramidal Lucas–Kanade (`effectcraft-track`) on a grid of points; each pixel is
//!   then resampled from where it was at the frame's mid-exposure time:
//!   `out(p) = in(p + v(p)·rate·(s(p) − ½))`, with `s` the scan position (0…1 along the scan
//!   direction) and `v` the per-frame velocity (Warp: one smooth velocity per scanline band;
//!   Pixel Motion: a dense interpolated field).

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use effectcraft_keyframe::Value;
use effectcraft_project::ParamUi;
use rayon::prelude::*;

use crate::util::{hash1, point_in_poly};
use crate::{Buf, EffectCtx, EffectSpec, num, p, popup, slider};

fn spec(id: &'static str, name: &'static str, params: Vec<crate::ParamSpec>, render: crate::RenderFn) -> EffectSpec {
    EffectSpec { id, name, category: "Distort", params, render, gpu: false, float: true }
}

// ---------------------------------------------------------------- Dual Lens Warp

fn flo_motion(ctx: &EffectCtx, mut b: Buf) -> Buf {
    let knots = [(ctx.params.v2("knot1"), ctx.params.f("amount1") / 100.0), (ctx.params.v2("knot2"), ctx.params.f("amount2") / 100.0)];
    if knots.iter().all(|k| k.1 == 0.0) {
        return b;
    }
    let tile = ctx.params.b("tileEdges");
    let ss = match ctx.params.e("antialiasing") {
        0 => 1,
        1 => 2,
        _ => 3,
    };
    let falloff = ctx.params.f("falloff").max(0.01);
    let (lw, lh) = (ctx.layer_size[0].max(1.0), ctx.layer_size[1].max(1.0));
    let radius = (lw * lw + lh * lh).sqrt() * 0.5;
    let src = b.img.clone();
    let (scale, off) = (b.scale, b.offset);
    let map = |lx: f64, ly: f64| -> (f64, f64) {
        let (mut x, mut y) = (lx, ly);
        for (k, a) in knots {
            if a == 0.0 {
                continue;
            }
            let (dx, dy) = (x - k[0], y - k[1]);
            let r = (dx * dx + dy * dy).sqrt() / radius;
            // Weight 1 at the knot, falling off with distance.
            let w = (1.0 - r.min(1.0)).powf(falloff);
            // Pull: sample closer to the knot (content flows out of it); push: farther.
            let s = (1.0 - a.clamp(-4.0, 0.95) * w).max(0.02);
            x = k[0] + dx * s;
            y = k[1] + dy * s;
        }
        (x, y)
    };
    b.img.rows_mut().for_each(|(y, row)| {
        for (x, o) in row.iter_mut().enumerate() {
            let mut acc = [0.0f32; 4];
            for sy in 0..ss {
                for sx in 0..ss {
                    let px = x as f64 + (sx as f64 + 0.5) / ss as f64;
                    let py = y as f64 + (sy as f64 + 0.5) / ss as f64;
                    let (lx, ly) = map((px - off[0]) / scale, (py - off[1]) / scale);
                    let (lx, ly) = if tile { (lx.rem_euclid(lw), ly.rem_euclid(lh)) } else { (lx, ly) };
                    let q = src.sample_bilinear(lx * scale + off[0], ly * scale + off[1]);
                    for c in 0..4 {
                        acc[c] += q[c];
                    }
                }
            }
            let n = (ss * ss) as f32;
            *o = acc.map(|v| v / n);
        }
    });
    b
}

// ---------------------------------------------------------------- Liquify

/// Liquify tools (the stroke text uses these names).
pub const LIQUIFY_TOOLS: [&str; 12] = [
    "warp",
    "turbulence",
    "twirlClockwise",
    "twirlCounterclockwise",
    "pucker",
    "bloat",
    "shiftPixels",
    "reflection",
    "clone",
    "reconstruction",
    "freeze",
    "thaw",
];

/// Display labels of [`LIQUIFY_TOOLS`] (the Tool popup), in the same order.
pub const LIQUIFY_TOOL_LABELS: [&str; 12] = [
    "Warp",
    "Turbulence",
    "Twirl Clockwise",
    "Twirl Counterclockwise",
    "Pucker",
    "Bloat",
    "Shift Pixels",
    "Reflection",
    "Clone",
    "Reconstruction",
    "Freeze",
    "Thaw",
];

/// One recorded Liquify stroke.
#[derive(Clone, Debug, PartialEq)]
pub struct LiquifyStroke {
    pub tool: usize,
    /// Brush size (diameter) and pressure (0–100), turbulent jitter (0–100), layer pixels.
    pub size: f64,
    pub pressure: f64,
    pub jitter: f64,
    /// Clone offset (source − destination).
    pub clone_offset: [f64; 2],
    pub points: Vec<[f64; 2]>,
}

impl LiquifyStroke {
    /// Text form: `tool size pressure jitter cloneX cloneY x,y x,y …`.
    pub fn to_line(&self) -> String {
        let mut s = format!("{} {} {} {} {} {}", LIQUIFY_TOOLS[self.tool], self.size, self.pressure, self.jitter, self.clone_offset[0], self.clone_offset[1]);
        for p in &self.points {
            s.push_str(&format!(" {},{}", p[0], p[1]));
        }
        s
    }
    pub fn parse(line: &str) -> Option<LiquifyStroke> {
        let mut it = line.split_whitespace();
        let name = it.next()?;
        let tool = LIQUIFY_TOOLS.iter().position(|t| t.eq_ignore_ascii_case(name))?;
        let mut f = || -> Option<f64> { it.next()?.parse().ok() };
        let (size, pressure, jitter, cx, cy) = (f()?, f()?, f()?, f()?, f()?);
        let points: Vec<[f64; 2]> = it
            .filter_map(|t| {
                let (a, b) = t.split_once(',')?;
                Some([a.parse().ok()?, b.parse().ok()?])
            })
            .collect();
        (!points.is_empty()).then_some(LiquifyStroke { tool, size, pressure, jitter, clone_offset: [cx, cy], points })
    }
}

/// Parse the `distortionMesh` text into strokes (bad lines are skipped).
pub fn parse_strokes(s: &str) -> Vec<LiquifyStroke> {
    s.lines().filter_map(LiquifyStroke::parse).collect()
}

/// Displacement mesh: offsets (layer pixels) at grid nodes spaced `cell` apart.
#[derive(Clone, Debug, PartialEq)]
pub struct Mesh {
    pub nx: usize,
    pub ny: usize,
    pub cell: f64,
    pub d: Vec<[f64; 2]>,
    pub freeze: Vec<f64>,
}

impl Mesh {
    fn new(w: f64, h: f64, cell: f64) -> Mesh {
        let nx = (w / cell).ceil() as usize + 1;
        let ny = (h / cell).ceil() as usize + 1;
        Mesh { nx, ny, cell, d: vec![[0.0; 2]; nx * ny], freeze: vec![0.0; nx * ny] }
    }
    /// Bilinear displacement at a layer point (zero outside the mesh).
    pub fn at(&self, x: f64, y: f64) -> [f64; 2] {
        let fx = x / self.cell;
        let fy = y / self.cell;
        if fx < 0.0 || fy < 0.0 || fx > (self.nx - 1) as f64 || fy > (self.ny - 1) as f64 {
            return [0.0; 2];
        }
        let (x0, y0) = ((fx.floor() as usize).min(self.nx - 2), (fy.floor() as usize).min(self.ny - 2));
        let (x1, y1) = ((x0 + 1).min(self.nx - 1), (y0 + 1).min(self.ny - 1));
        let (tx, ty) = (fx - x0 as f64, fy - y0 as f64);
        let g = |i: usize, j: usize| self.d[j * self.nx + i];
        let l = |a: [f64; 2], b: [f64; 2], t: f64| [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
        l(l(g(x0, y0), g(x1, y0), tx), l(g(x0, y1), g(x1, y1), tx), ty)
    }
}

/// Replay strokes into a displacement mesh over a `w`×`h` layer. `frozen(x, y)` reports
/// mask-frozen points (Freeze Area Mask).
pub fn build_mesh(strokes: &[LiquifyStroke], w: f64, h: f64, frozen: &(dyn Fn(f64, f64) -> bool + Sync)) -> Mesh {
    let cell = (w.max(h) / 128.0).clamp(2.0, 16.0);
    let mut m = Mesh::new(w, h, cell);
    for (i, f) in m.freeze.iter_mut().enumerate() {
        let (x, y) = ((i % m.nx) as f64 * cell, (i / m.nx) as f64 * cell);
        if frozen(x, y) {
            *f = 1.0;
        }
    }
    for (si, s) in strokes.iter().enumerate() {
        let r = (s.size * 0.5).max(1.0);
        let pr = (s.pressure / 100.0).clamp(0.0, 1.0);
        // Dabs every r/4 along the stroke; each dab knows the local motion of the brush.
        let mut dabs: Vec<([f64; 2], [f64; 2])> = vec![];
        if s.points.len() == 1 {
            dabs.push((s.points[0], [0.0; 2]));
        }
        for seg in s.points.windows(2) {
            let (a, b) = (seg[0], seg[1]);
            let len = ((b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2)).sqrt();
            let n = ((len / (r * 0.25)).ceil() as usize).max(1);
            let step = [(b[0] - a[0]) / n as f64, (b[1] - a[1]) / n as f64];
            for k in 1..=n {
                dabs.push(([a[0] + step[0] * k as f64, a[1] + step[1] * k as f64], step));
            }
        }
        for (di, (c, mv)) in dabs.iter().enumerate() {
            let (gx0, gx1) = (((c[0] - r) / cell).floor().max(0.0) as usize, (((c[0] + r) / cell).ceil() as usize).min(m.nx - 1));
            let (gy0, gy1) = (((c[1] - r) / cell).floor().max(0.0) as usize, (((c[1] + r) / cell).ceil() as usize).min(m.ny - 1));
            let prev = m.d.clone();
            for gy in gy0..=gy1 {
                for gx in gx0..=gx1 {
                    let (x, y) = (gx as f64 * cell, gy as f64 * cell);
                    let (dx, dy) = (x - c[0], y - c[1]);
                    let dist = (dx * dx + dy * dy).sqrt();
                    if dist >= r {
                        continue;
                    }
                    let i = gy * m.nx + gx;
                    // Smooth brush falloff.
                    let fall = {
                        let t = 1.0 - dist / r;
                        t * t * (3.0 - 2.0 * t)
                    };
                    let tool = LIQUIFY_TOOLS[s.tool];
                    if tool == "freeze" || tool == "thaw" {
                        let v = pr * fall;
                        m.freeze[i] = if tool == "freeze" { m.freeze[i].max(v) } else { (m.freeze[i] - v).max(0.0) };
                        continue;
                    }
                    let w = pr * fall * (1.0 - m.freeze[i]) * 0.5;
                    if w <= 0.0 {
                        continue;
                    }
                    let d = &mut m.d[i];
                    match tool {
                        "warp" => {
                            d[0] -= mv[0] * w * 2.0;
                            d[1] -= mv[1] * w * 2.0;
                        }
                        "turbulence" => {
                            let j = s.jitter / 100.0 * r * 0.1;
                            let seed = (si as u32).wrapping_mul(7919) ^ di as u32;
                            d[0] += (hash1(gx as u32, gy as u32, seed) as f64 * 2.0 - 1.0) * j * w;
                            d[1] += (hash1(gx as u32, gy as u32, seed ^ 0x55) as f64 * 2.0 - 1.0) * j * w;
                            d[0] -= mv[0] * w;
                            d[1] -= mv[1] * w;
                        }
                        "twirlClockwise" | "twirlCounterclockwise" => {
                            let sgn = if tool == "twirlClockwise" { -1.0 } else { 1.0 };
                            let a = sgn * 0.08 * w;
                            let (sn, cs) = a.sin_cos();
                            d[0] += dx * cs - dy * sn - dx;
                            d[1] += dx * sn + dy * cs - dy;
                        }
                        "pucker" => {
                            d[0] += dx * 0.05 * w;
                            d[1] += dy * 0.05 * w;
                        }
                        "bloat" => {
                            d[0] -= dx * 0.05 * w;
                            d[1] -= dy * 0.05 * w;
                        }
                        "shiftPixels" => {
                            // Perpendicular to the stroke (to its left).
                            d[0] -= mv[1] * w * 2.0;
                            d[1] += mv[0] * w * 2.0;
                        }
                        "reflection" => {
                            // Mirror across the stroke line through the dab.
                            let l = (mv[0] * mv[0] + mv[1] * mv[1]).sqrt();
                            if l > 1e-9 {
                                let n = [-mv[1] / l, mv[0] / l];
                                let k = dx * n[0] + dy * n[1];
                                let tgt = [-2.0 * k * n[0], -2.0 * k * n[1]];
                                d[0] += (tgt[0] - d[0]) * w;
                                d[1] += (tgt[1] - d[1]) * w;
                            }
                        }
                        "clone" => {
                            // Copy the distortion found at the clone source.
                            let sx = x + s.clone_offset[0];
                            let sy = y + s.clone_offset[1];
                            let fx = (sx / cell).round().clamp(0.0, (m.nx - 1) as f64) as usize;
                            let fy = (sy / cell).round().clamp(0.0, (m.ny - 1) as f64) as usize;
                            let src = prev[fy * m.nx + fx];
                            let tgt = [src[0] + s.clone_offset[0], src[1] + s.clone_offset[1]];
                            d[0] += (tgt[0] - d[0]) * w;
                            d[1] += (tgt[1] - d[1]) * w;
                        }
                        // Reconstruction: relax toward no distortion.
                        _ => {
                            d[0] *= 1.0 - w;
                            d[1] *= 1.0 - w;
                        }
                    }
                }
            }
        }
    }
    m
}

type MeshCache = Mutex<HashMap<u64, Arc<Mesh>>>;

/// Liquify's displacement mesh for the instance (replayed strokes, cached; also used by the
/// GPU kernels).
pub fn liquify_mesh(ctx: &EffectCtx) -> Arc<Mesh> {
    use std::hash::{Hash, Hasher};
    let text = ctx.params.s("distortionMesh");
    let mask = ctx.params.f("freezeAreaMask").round() as usize;
    let poly = ctx.env.mask(mask).cloned();
    let mut h = std::collections::hash_map::DefaultHasher::new();
    text.hash(&mut h);
    ctx.layer_size[0].to_bits().hash(&mut h);
    ctx.layer_size[1].to_bits().hash(&mut h);
    if let Some(p) = &poly {
        for q in &p.points {
            q[0].to_bits().hash(&mut h);
            q[1].to_bits().hash(&mut h);
        }
        p.inverted.hash(&mut h);
    }
    let key = h.finish();
    static CACHE: OnceLock<MeshCache> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(m) = cache.lock().ok().and_then(|c| c.get(&key).cloned()) {
        return m;
    }
    let strokes = parse_strokes(text);
    let frozen = |x: f64, y: f64| match &poly {
        Some(p) => point_in_poly(&p.points, x, y) != p.inverted,
        None => false,
    };
    let m = Arc::new(build_mesh(&strokes, ctx.layer_size[0].max(1.0), ctx.layer_size[1].max(1.0), &frozen));
    if let Ok(mut c) = cache.lock() {
        if c.len() > 32 {
            c.clear();
        }
        c.insert(key, m.clone());
    }
    m
}

// ---------------------------------------------------------------- Rolling Shutter Repair

pub fn specs() -> Vec<EffectSpec> {
    vec![spec(
        "ec.distort.ccflomotion",
        "Dual Lens Warp",
        vec![
            p("knot1", "Knot 1", Value::Vec2([0.25, 0.5]), ParamUi::Point),
            p("amount1", "Amount 1", num(50.0), slider(-400.0, 100.0, -100.0, 100.0, 1)),
            p("knot2", "Knot 2", Value::Vec2([0.75, 0.5]), ParamUi::Point),
            p("amount2", "Amount 2", num(-50.0), slider(-400.0, 100.0, -100.0, 100.0, 1)),
            p("tileEdges", "Tile Edges", Value::Bool(false), ParamUi::Checkbox),
            p("antialiasing", "Antialiasing", Value::Enum(1), popup(&["Low", "Medium", "High"])),
            p("falloff", "Falloff", num(2.0), slider(0.01, 10.0, 0.1, 5.0, 2)),
        ],
        flo_motion,
    )]
}

#[cfg(test)]
mod tests {
    use effectcraft_raster::Image;

    use super::*;
    use crate::{EffectEnv, run_fx};

    fn grid_img(w: u32, h: u32) -> Image {
        crate::util::gen_image(w, h, |x, y| {
            let v = if x % 8 == 0 || y % 8 == 0 { 1.0 } else { 0.2 };
            [v, v * 0.5, x as f32 / w as f32, 1.0]
        })
    }

    #[test]
    fn flo_motion_pulls_and_pushes() {
        let img = grid_img(64, 64);
        let out = run_fx(
            "ec.distort.ccflomotion",
            &[("knot1", Value::Vec2([32.0, 32.0])), ("amount1", num(80.0)), ("amount2", num(0.0))],
            img.clone(),
            0.0,
            EffectEnv::default(),
        );
        // The knot itself is fixed; pixels near it are magnified (sampled closer to the knot).
        assert!((out.img.get(32, 32)[2] - img.get(32, 32)[2]).abs() < 0.01);
        assert!((out.img.get(40, 32)[2] - img.get(40, 32)[2]).abs() > 0.01);
        assert!(out.img.get(40, 32)[2] < img.get(40, 32)[2]);
        let none = run_fx("ec.distort.ccflomotion", &[("amount1", num(0.0)), ("amount2", num(0.0))], img.clone(), 0.0, EffectEnv::default());
        assert_eq!(none.img.data, img.data);
        let again = run_fx(
            "ec.distort.ccflomotion",
            &[("knot1", Value::Vec2([32.0, 32.0])), ("amount1", num(80.0)), ("amount2", num(0.0))],
            img,
            0.0,
            EffectEnv::default(),
        );
        assert_eq!(out.img.data, again.img.data);
    }
}
