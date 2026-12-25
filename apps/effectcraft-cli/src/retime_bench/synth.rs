//! The built-in synthetic cel set: no downloads, analytic ground truth.
//!
//! Each scene is a few flat-colour shapes (circles, boxes, rounded boxes) with 2-3 px dark
//! outlines over a panning gradient or a flat background. Every shape moves by a translation, a
//! rotation and a scale that are linear in the scene time `τ` (A = 0, the ground-truth middle
//! frame = 0.5, B = 1), so the forward / backward flow and the occlusion masks follow exactly from
//! the motion: a pixel's surface point is mapped through its shape's transforms (or the
//! background's pan), and it is occluded when another surface (or the frame edge) covers it at
//! the other time. Scenes cycle through five motion kinds: sub-pixel translation, rotation,
//! scaling, large jumps (40-120 px) and occluding crossings.
//!
//! Frames are rendered with 3 × 3 supersampling (anti-aliased outlines, like real cels). Every
//! number comes from a seeded generator and per-pixel arithmetic in a fixed order, so two
//! generations are byte-identical on any thread count.

use effectcraft_raster::Image;
use rayon::prelude::*;

/// Bumped whenever a scene's pixels or ground truth change (recorded in the report).
pub const SYNTH_VERSION: u32 = 1;
/// Number of triplet scenes in the set.
pub const SCENES: usize = 40;
/// A pixel whose supersamples don't all hit the same surface part.
pub const MIXED: u16 = u16::MAX;
/// The timing clips' frame count.
#[cfg_attr(not(test), allow(dead_code))]
const CLIP_FRAMES: usize = 12;

/// FNV-1a 64 of a string: scene seeds and the train / test split.
pub fn fnv(s: &str) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for b in s.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// splitmix64.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// Uniform in `[lo, hi)`.
    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n.max(1)
    }
    fn sign(&mut self) -> f64 {
        if self.next() & 1 == 0 { -1.0 } else { 1.0 }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum ShapeKind {
    Circle,
    Box,
    RoundBox,
}

#[derive(Clone, Debug)]
struct Shape {
    kind: ShapeKind,
    /// Half extents in the shape's own space (a circle uses `half[0]`).
    half: [f64; 2],
    corner: f64,
    fill: [f32; 3],
    line: [f32; 3],
    /// Outline width in frame pixels.
    line_w: f64,
    centre0: [f64; 2],
    /// Centre displacement from τ = 0 to τ = 1.
    disp: [f64; 2],
    /// Rotation (radians) at τ = 1.
    rot: f64,
    /// Scale at τ = 1 (1 at τ = 0).
    scale: f64,
}

/// Which part of which surface a point shows: 0 = background, `2·i + 1` = shape `i`'s fill,
/// `2·i + 2` = its outline.
type Code = u16;

impl Shape {
    fn k(&self, t: f64) -> f64 {
        1.0 + t * (self.scale - 1.0)
    }
    fn to_local(&self, p: [f64; 2], t: f64) -> [f64; 2] {
        let c = [self.centre0[0] + t * self.disp[0], self.centre0[1] + t * self.disp[1]];
        let (s, co) = (-t * self.rot).sin_cos();
        let d = [p[0] - c[0], p[1] - c[1]];
        let k = self.k(t);
        [(d[0] * co - d[1] * s) / k, (d[0] * s + d[1] * co) / k]
    }
    fn to_world(&self, q: [f64; 2], t: f64) -> [f64; 2] {
        let c = [self.centre0[0] + t * self.disp[0], self.centre0[1] + t * self.disp[1]];
        let (s, co) = (t * self.rot).sin_cos();
        let k = self.k(t);
        let q = [q[0] * k, q[1] * k];
        [q[0] * co - q[1] * s + c[0], q[0] * s + q[1] * co + c[1]]
    }
    /// Signed distance (shape space) to the outline: negative inside.
    fn sdf(&self, q: [f64; 2]) -> f64 {
        match self.kind {
            ShapeKind::Circle => (q[0] * q[0] + q[1] * q[1]).sqrt() - self.half[0],
            ShapeKind::Box | ShapeKind::RoundBox => {
                let r = if self.kind == ShapeKind::RoundBox { self.corner } else { 0.0 };
                let dx = q[0].abs() - (self.half[0] - r);
                let dy = q[1].abs() - (self.half[1] - r);
                let out = (dx.max(0.0).powi(2) + dy.max(0.0).powi(2)).sqrt();
                out + dx.max(dy).min(0.0) - r
            }
        }
    }
    /// 1 = fill, 2 = outline, 0 = outside, at frame point `p` and time `t`.
    fn part(&self, p: [f64; 2], t: f64) -> u16 {
        let d = self.sdf(self.to_local(p, t)) * self.k(t);
        if d > 0.0 {
            0
        } else if d > -self.line_w {
            2
        } else {
            1
        }
    }
}

#[derive(Clone, Debug)]
struct Background {
    flat: bool,
    base: [f32; 3],
    slope: [f32; 3],
    /// Gradient direction and the bands' direction (radians), band period (px).
    dir: f64,
    band_dir: f64,
    period: f64,
    /// Background displacement from τ = 0 to τ = 1.
    pan: [f64; 2],
    width: f64,
}

impl Background {
    fn colour(&self, p: [f64; 2], t: f64) -> [f32; 3] {
        if self.flat {
            return self.base;
        }
        let q = [p[0] - t * self.pan[0], p[1] - t * self.pan[1]];
        let lin = (q[0] * self.dir.cos() + q[1] * self.dir.sin()) / self.width;
        let band = (std::f64::consts::TAU * (q[0] * self.band_dir.cos() + q[1] * self.band_dir.sin()) / self.period).sin();
        let u = (0.15 * lin + 0.05 * band) as f32;
        [self.base[0] + self.slope[0] * u, self.base[1] + self.slope[1] * u, self.base[2] + self.slope[2] * u]
    }
}

/// One scene: frame size, background and shapes (drawn in order, later on top).
#[derive(Clone, Debug)]
pub struct Scene {
    pub name: String,
    pub w: u32,
    pub h: u32,
    bg: Background,
    shapes: Vec<Shape>,
}

/// The analytic flow between the scene's A (τ = 0) and B (τ = 1) frames, in pixels.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SynthFlow {
    pub fw: Vec<[f32; 2]>,
    pub bw: Vec<[f32; 2]>,
    pub occ_fw: Vec<bool>,
    pub occ_bw: Vec<bool>,
}

/// A rendered triplet with its ground truth.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SynthItem {
    pub name: String,
    pub a: Image,
    /// The middle frame (τ = 0.5).
    pub gt: Image,
    pub b: Image,
    pub flow: SynthFlow,
    /// Surface code per pixel of A and B ([`MIXED`] where the supersamples disagree).
    pub codes_a: Vec<u16>,
    pub codes_b: Vec<u16>,
}

pub fn scene_name(i: usize) -> String {
    format!("cel-{i:03}")
}

fn random_colour(rng: &mut Rng) -> [f32; 3] {
    // Saturated-ish cel colours, kept away from the outline's darkness.
    let mut c = [0.0f32; 3];
    for v in c.iter_mut() {
        *v = rng.range(0.3, 0.95) as f32;
    }
    let dim = rng.below(3) as usize;
    c[dim] = rng.range(0.2, 0.5) as f32;
    c
}

/// Scene `i` (deterministic).
pub fn scene(i: usize) -> Scene {
    let name = scene_name(i);
    let mut rng = Rng(fnv(&name));
    let (w, h) = if i % 4 == 3 { (1920u32, 1080u32) } else { (960, 540) };
    let sc = w as f64 / 960.0;
    let kind = i % 5;
    let flat = i % 2 == 1;
    let pan_mag = if kind == 3 { 20.0 } else { 4.0 };
    let bg = Background {
        flat,
        base: [rng.range(0.35, 0.65) as f32, rng.range(0.35, 0.65) as f32, rng.range(0.35, 0.65) as f32],
        slope: [rng.range(0.5, 1.0) as f32, rng.range(0.5, 1.0) as f32, rng.range(0.5, 1.0) as f32],
        dir: rng.range(0.0, std::f64::consts::TAU),
        band_dir: rng.range(0.0, std::f64::consts::TAU),
        period: rng.range(150.0, 300.0) * sc,
        pan: if flat { [0.0, 0.0] } else { [rng.range(-pan_mag, pan_mag), rng.range(-pan_mag, pan_mag)] },
        width: w as f64,
    };
    let n = 3 + rng.below(3) as usize;
    let mut shapes = Vec::with_capacity(n);
    for s in 0..n {
        let kind_s = match rng.below(3) {
            0 => ShapeKind::Circle,
            1 => ShapeKind::Box,
            _ => ShapeKind::RoundBox,
        };
        let half = [rng.range(40.0, 110.0) * sc, rng.range(40.0, 110.0) * sc];
        let centre0 = [rng.range(0.15, 0.85) * w as f64, rng.range(0.2, 0.8) * h as f64];
        let mut disp = [0.0, 0.0];
        let (mut rot, mut scale) = (0.0, 1.0);
        match kind {
            0 => disp = [rng.sign() * rng.range(0.3, 3.0), rng.sign() * rng.range(0.3, 3.0)],
            1 => {
                disp = [rng.range(-2.0, 2.0), rng.range(-2.0, 2.0)];
                rot = rng.sign() * rng.range(5.0, 20.0).to_radians();
            }
            2 => {
                disp = [rng.range(-2.0, 2.0), rng.range(-2.0, 2.0)];
                scale = rng.range(0.85, 1.15);
            }
            3 => {
                let (m, a) = (rng.range(40.0, 120.0), rng.range(0.0, std::f64::consts::TAU));
                disp = [m * a.cos(), m * a.sin()];
            }
            _ => {
                // Crossing: the second shape and later ones sweep across the first.
                if s > 0 {
                    let m = rng.range(20.0, 60.0) * sc;
                    let a = rng.range(0.0, std::f64::consts::TAU);
                    disp = [m * a.cos(), m * a.sin()];
                }
            }
        }
        if kind_s == ShapeKind::Circle {
            rot = 0.0;
        }
        let mut sh = Shape {
            kind: kind_s,
            half,
            corner: half[0].min(half[1]) * rng.range(0.2, 0.5),
            fill: random_colour(&mut rng),
            line: {
                let g = rng.range(0.04, 0.14) as f32;
                [g, g, g * 1.1]
            },
            line_w: rng.range(2.0, 3.0),
            centre0,
            disp,
            rot,
            scale,
        };
        if kind == 4 && s == 1 {
            // Put the crossing shape next to the first one so they overlap during the move.
            let first = shapes.first().map_or(centre0, |f: &Shape| f.centre0);
            sh.centre0 = [first[0] - sh.disp[0] * 0.5, first[1] - sh.disp[1] * 0.5];
        }
        shapes.push(sh);
    }
    Scene { name, w, h, bg, shapes }
}

impl Scene {
    /// The surface code at point `p` and time `t`.
    fn code(&self, p: [f64; 2], t: f64) -> Code {
        for (i, s) in self.shapes.iter().enumerate().rev() {
            let part = s.part(p, t);
            if part != 0 {
                return (2 * i + part as usize) as Code;
            }
        }
        0
    }

    fn colour(&self, code: Code, p: [f64; 2], t: f64) -> [f32; 3] {
        if code == 0 {
            return self.bg.colour(p, t);
        }
        let i = (code as usize - 1) / 2;
        match self.shapes.get(i) {
            Some(s) if code % 2 == 1 => s.fill,
            Some(s) => s.line,
            None => [0.0; 3],
        }
    }

    /// Frame at time `t` (opaque) and its surface codes.
    pub fn render(&self, t: f64) -> (Image, Vec<u16>) {
        let (w, h) = (self.w as usize, self.h as usize);
        let px: Vec<([f32; 4], u16)> = (0..w * h)
            .into_par_iter()
            .map(|i| {
                let (x, y) = ((i % w) as f64, (i / w) as f64);
                let mut acc = [0.0f32; 3];
                let mut first: Option<Code> = None;
                let mut mixed = false;
                for sy in 0..3 {
                    for sx in 0..3 {
                        let p = [x + (sx as f64 + 0.5) / 3.0, y + (sy as f64 + 0.5) / 3.0];
                        let c = self.code(p, t);
                        match first {
                            None => first = Some(c),
                            Some(f) if f != c => mixed = true,
                            _ => {}
                        }
                        let col = self.colour(c, p, t);
                        for k in 0..3 {
                            acc[k] += col[k];
                        }
                    }
                }
                let code = if mixed { MIXED } else { first.unwrap_or(0) };
                ([acc[0] / 9.0, acc[1] / 9.0, acc[2] / 9.0, 1.0], code)
            })
            .collect();
        let mut img = Image::new(self.w, self.h);
        let mut codes = vec![0u16; w * h];
        for (i, (p, c)) in px.into_iter().enumerate() {
            img.data[i] = p;
            codes[i] = c;
        }
        (img, codes)
    }

    /// Where the surface seen at `p` at time `from` is at time `to`, and its code.
    fn carry(&self, p: [f64; 2], from: f64, to: f64) -> ([f64; 2], Code) {
        let c = self.code(p, from);
        if c == 0 {
            let d = [(to - from) * self.bg.pan[0], (to - from) * self.bg.pan[1]];
            return ([p[0] + d[0], p[1] + d[1]], 0);
        }
        let i = (c as usize - 1) / 2;
        match self.shapes.get(i) {
            Some(s) => (s.to_world(s.to_local(p, from), to), c),
            None => (p, c),
        }
    }

    /// Flow from time `from` to time `to` per pixel centre, and the occlusion mask (the surface
    /// isn't the visible one at the target, or it left the frame).
    fn flow(&self, from: f64, to: f64) -> (Vec<[f32; 2]>, Vec<bool>) {
        let (w, h) = (self.w as usize, self.h as usize);
        let v: Vec<([f32; 2], bool)> = (0..w * h)
            .into_par_iter()
            .map(|i| {
                let p = [(i % w) as f64 + 0.5, (i / w) as f64 + 0.5];
                let (q, c) = self.carry(p, from, to);
                let inside = q[0] >= 0.0 && q[1] >= 0.0 && q[0] < w as f64 && q[1] < h as f64;
                // Same surface (shape, either part) visible at the target?
                let same = |a: Code, b: Code| if a == 0 || b == 0 { a == b } else { (a - 1) / 2 == (b - 1) / 2 };
                let occ = !inside || !same(self.code(q, to), c);
                ([(q[0] - p[0]) as f32, (q[1] - p[1]) as f32], occ)
            })
            .collect();
        v.into_iter().unzip()
    }

    /// The triplet A (τ 0), ground truth (τ 0.5), B (τ 1) with the analytic flow.
    pub fn triplet(&self) -> SynthItem {
        let (a, codes_a) = self.render(0.0);
        let (gt, _) = self.render(0.5);
        let (b, codes_b) = self.render(1.0);
        let (fw, occ_fw) = self.flow(0.0, 1.0);
        let (bw, occ_bw) = self.flow(1.0, 0.0);
        SynthItem { name: self.name.clone(), a, gt, b, flow: SynthFlow { fw, bw, occ_fw, occ_bw }, codes_a, codes_b }
    }
}

/// Triplet scene `i` rendered.
pub fn triplet(i: usize) -> SynthItem {
    scene(i).triplet()
}

/// Scenes in the `jumps` set.
pub const JUMP_SCENES: usize = 12;

pub fn jump_name(i: usize) -> String {
    format!("jump-{i:03}")
}

/// large-jump scene `i` (deterministic; the `jumps` set): 5-7 small cels (half
/// extents 14-40 px at 960 × 540) in three colours, so every cel has same-coloured decoys; 2-3 of
/// them jump 60-120 px (the rest move ≤ 3 px), every third scene with a crossing (a jumper's path
/// over a cel of its own colour). The `synthetic` set is left as it is so the earlier packages'
/// numbers stay comparable.
pub fn jump_scene(i: usize) -> Scene {
    let name = jump_name(i);
    let mut rng = Rng(fnv(&name));
    let (w, h) = if i % 4 == 3 { (1920u32, 1080u32) } else { (960, 540) };
    let sc = w as f64 / 960.0;
    let flat = i.is_multiple_of(2);
    let bg = Background {
        flat,
        base: [rng.range(0.35, 0.65) as f32, rng.range(0.35, 0.65) as f32, rng.range(0.35, 0.65) as f32],
        slope: [rng.range(0.5, 1.0) as f32, rng.range(0.5, 1.0) as f32, rng.range(0.5, 1.0) as f32],
        dir: rng.range(0.0, std::f64::consts::TAU),
        band_dir: rng.range(0.0, std::f64::consts::TAU),
        period: rng.range(150.0, 300.0) * sc,
        pan: [0.0, 0.0],
        width: w as f64,
    };
    let palette = [random_colour(&mut rng), random_colour(&mut rng), random_colour(&mut rng)];
    let n = 5 + rng.below(3) as usize;
    let jumpers = 2 + rng.below(2) as usize;
    let mut shapes: Vec<Shape> = Vec::with_capacity(n);
    for s in 0..n {
        let kind = match rng.below(3) {
            0 => ShapeKind::Circle,
            1 => ShapeKind::Box,
            _ => ShapeKind::RoundBox,
        };
        let half = [rng.range(14.0, 40.0) * sc, rng.range(14.0, 40.0) * sc];
        let mut centre0 = [rng.range(0.15, 0.85) * w as f64, rng.range(0.2, 0.8) * h as f64];
        let mut disp = [rng.range(-3.0, 3.0), rng.range(-3.0, 3.0)];
        if s < jumpers {
            let (m, a) = (rng.range(60.0, 120.0) * sc, rng.range(0.0, std::f64::consts::TAU));
            disp = [m * a.cos(), m * a.sin()];
            // Keep the jump inside the frame: flip a component that would leave it.
            for (k, lim) in [w as f64, h as f64].into_iter().enumerate() {
                let to = centre0[k] + disp[k];
                if to < 0.1 * lim || to > 0.9 * lim {
                    disp[k] = -disp[k];
                }
            }
        }
        if i.is_multiple_of(3) && s == jumpers {
            // A crossing: a still cel of the first jumper's colour half way along its path.
            if let Some(f) = shapes.first() {
                centre0 = [f.centre0[0] + f.disp[0] * 0.5, f.centre0[1] + f.disp[1] * 0.5];
            }
        }
        let fill = if i.is_multiple_of(3) && s == jumpers { palette[0] } else { palette[s % 3] };
        let line = {
            let g = rng.range(0.04, 0.14) as f32;
            [g, g, g * 1.1]
        };
        shapes.push(Shape {
            kind,
            half,
            corner: half[0].min(half[1]) * rng.range(0.2, 0.5),
            fill,
            line,
            line_w: rng.range(2.0, 3.0),
            centre0,
            disp,
            rot: 0.0,
            scale: 1.0,
        });
    }
    // Jumpers drawn last (on top), so a crossing hides the still cel, not the jumper.
    let first = jumpers.min(shapes.len());
    shapes.rotate_left(first);
    Scene { name, w, h, bg, shapes }
}

/// Jump scene `i` rendered.
pub fn jump_triplet(i: usize) -> SynthItem {
    jump_scene(i).triplet()
}

/// Scenes in the `warps` set.
pub const WARP_SCENES: usize = 8;

pub fn warp_name(i: usize) -> String {
    format!("warp-{i:03}")
}

/// Hard scene `i` (deterministic; the `warps` set): a still fixture and a cel moving close by, where a smooth flow bends
/// the fixture with the cel (a lamp post or a building dragged by a passing character) and tears
/// the cel at the fixture. Even scenes: a lamp post (a tall box 12-20 px wide) with the cel sliding
/// 30-60 px along it, 4-10 px away, over a gradient that pans ≤ 2 px; odd scenes: a building (a
/// box 90-140 px wide) with the cel jumping 60-100 px from beside it across its front, over a flat
/// background. 960 × 540. The `synthetic` and `jumps` sets are left as they are.
pub fn warp_scene(i: usize) -> Scene {
    let name = warp_name(i);
    let mut rng = Rng(fnv(&name));
    let (w, h) = (960u32, 540u32);
    let post = i.is_multiple_of(2);
    let bg = Background {
        flat: !post,
        base: [rng.range(0.35, 0.65) as f32, rng.range(0.35, 0.65) as f32, rng.range(0.35, 0.65) as f32],
        slope: [rng.range(0.5, 1.0) as f32, rng.range(0.5, 1.0) as f32, rng.range(0.5, 1.0) as f32],
        dir: rng.range(0.0, std::f64::consts::TAU),
        band_dir: rng.range(0.0, std::f64::consts::TAU),
        period: rng.range(150.0, 300.0),
        pan: if post { [rng.range(-2.0, 2.0), rng.range(-2.0, 2.0)] } else { [0.0, 0.0] },
        width: w as f64,
    };
    let line = |rng: &mut Rng| {
        let g = rng.range(0.04, 0.14) as f32;
        [g, g, g * 1.1]
    };
    let fx = rng.range(0.4, 0.6) * w as f64;
    let fixture_half = if post { [rng.range(6.0, 10.0), rng.range(150.0, 200.0)] } else { [rng.range(45.0, 70.0), rng.range(90.0, 140.0)] };
    let fixture = Shape {
        kind: ShapeKind::Box,
        half: fixture_half,
        corner: 0.0,
        fill: random_colour(&mut rng),
        line: line(&mut rng),
        line_w: rng.range(2.0, 3.0),
        centre0: [fx, 0.5 * h as f64 + rng.range(-20.0, 20.0)],
        disp: [0.0, 0.0],
        rot: 0.0,
        scale: 1.0,
    };
    let r = rng.range(50.0, 80.0);
    let kind = if rng.below(2) == 0 { ShapeKind::Circle } else { ShapeKind::RoundBox };
    let side = rng.sign();
    let (centre0, disp) = if post {
        let gap = rng.range(4.0, 10.0);
        let m = rng.range(30.0, 60.0) * rng.sign();
        ([fx + side * (fixture_half[0] + gap + r), fixture.centre0[1] - 0.5 * m], [0.0, m])
    } else {
        let m = rng.range(60.0, 100.0);
        ([fx + side * (fixture_half[0] + r + 6.0), fixture.centre0[1] + rng.range(-40.0, 40.0)], [-side * m, rng.range(-6.0, 6.0)])
    };
    let cel = Shape {
        kind,
        half: [r, r * rng.range(0.8, 1.0)],
        corner: r * rng.range(0.2, 0.5),
        fill: random_colour(&mut rng),
        line: line(&mut rng),
        line_w: rng.range(2.0, 3.0),
        centre0,
        disp,
        rot: 0.0,
        scale: 1.0,
    };
    Scene { name, w, h, bg, shapes: vec![fixture, cel] }
}

/// Warp scene `i` rendered.
pub fn warp_triplet(i: usize) -> SynthItem {
    warp_scene(i).triplet()
}

/// A timing clip: a sub-pixel-motion scene drawn on `drawn_on`s (each drawing held for
/// `drawn_on` frames), [`CLIP_FRAMES`] frames.
/// Not measured yet: the drawing-timeline packages (1200+) read the timing clips.
#[cfg_attr(not(test), allow(dead_code))]
pub fn timing_clip(drawn_on: u32) -> (String, Vec<Image>) {
    let drawn_on = drawn_on.max(1) as usize;
    let sc = scene(0);
    let frames = (0..CLIP_FRAMES).map(|f| sc.render((f / drawn_on * drawn_on) as f64 * 0.5).0).collect();
    (format!("clip-{drawn_on}s"), frames)
}

// ---------------------------------------------------------------- event clips

/// The event clips' frame size (16:9, about a drawings-analysis thumb wide).
pub const EVENT_W: u32 = 224;
pub const EVENT_H: u32 = 126;

/// A clip with shot events and what the analysis must find in it.
#[derive(Clone, Debug)]
pub struct EventClip {
    pub name: &'static str,
    pub frames: Vec<Image>,
    /// The drawings (as the analysis keeps them).
    pub kept: Vec<u32>,
    /// The events (kind, first frame, last frame) the detector must find, exactly.
    pub expected: Vec<(&'static str, u32, u32)>,
    /// A static overlay's pixels (x0..x1, y0..y1) that must stay exact.
    pub overlay: Option<(u32, u32, u32, u32)>,
}

/// Scene `i` at time `t`, reduced to `w × h`.
fn small(i: usize, t: f64, w: u32, h: u32) -> Image {
    effectcraft_raster::resample(&scene(i).render(t).0, w, h)
}

/// The `EVENT_W × EVENT_H` window of `img` starting `dx` pixels in (wrapping around).
fn window(img: &Image, dx: u32) -> Image {
    let mut out = Image::new(EVENT_W, EVENT_H);
    for y in 0..EVENT_H {
        for x in 0..EVENT_W {
            out.set(x, y, img.get(i64::from((x + dx) % img.width.max(1)), i64::from(y)));
        }
    }
    out
}

/// A smooth value-noise texture in 0.1..0.9 (features 4 to 16 px), deterministic.
fn noise(x: f64, y: f64) -> f32 {
    let hash = |i: i64, j: i64, o: u64| {
        let mut v = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (j as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F) ^ o.wrapping_mul(0x1656_67B1_9E37_79F9);
        v ^= v >> 29;
        v = v.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        v ^= v >> 32;
        (v % 10_000) as f64 / 10_000.0
    };
    let mut acc = 0.0;
    for (o, period) in [16.0f64, 8.0, 4.0].into_iter().enumerate() {
        let (fx, fy) = (x / period, y / period);
        let (i, j) = (fx.floor(), fy.floor());
        let s = |t: f64| t * t * (3.0 - 2.0 * t);
        let (sx, sy) = (s(fx - i), s(fy - j));
        let (i, j, o) = (i as i64, j as i64, o as u64);
        let a = hash(i, j, o) + (hash(i + 1, j, o) - hash(i, j, o)) * sx;
        let b = hash(i, j + 1, o) + (hash(i + 1, j + 1, o) - hash(i, j + 1, o)) * sx;
        acc += (a + (b - a) * sy) / 3.0;
    }
    (0.1 + 0.8 * acc) as f32
}

/// `a` mixed with `b`: `alpha` of `a`.
fn mix(a: &Image, b: &Image, alpha: f32) -> Image {
    effectcraft_raster::flow::mix(b, a, alpha)
}

/// The event clips: a cut, a dissolve (held ends), a flash (an impact drawing held
/// two frames), a smeared drawing between two sharp ones and a hard subtitle over a pan.
pub fn event_clips() -> Vec<EventClip> {
    let (w, h) = (EVENT_W, EVENT_H);
    let twos = |n: u32| (0..n).step_by(2).collect::<Vec<u32>>();
    // A cut after 12 frames on 2's.
    let cut: Vec<Image> = (0..24).map(|k| if k < 12 { small(0, f64::from(k / 2) * 0.25, w, h) } else { small(2, f64::from(k / 2) * 0.25, w, h) }).collect();
    // A dissolve from a held drawing of scene 4 (frames 4-5) to one of scene 6 (11-12) over 5 mixes.
    let (a, b) = (small(4, 0.5, w, h), small(6, 0.0, w, h));
    let dissolve: Vec<Image> = (0..16u32)
        .map(|k| match k {
            0..=3 => small(4, f64::from(k / 2) * 0.25, w, h),
            4 | 5 => a.clone(),
            6..=10 => mix(&a, &b, 1.0 - (k - 5) as f32 / 6.0),
            11 | 12 => b.clone(),
            _ => small(6, f64::from((k - 11) / 2) * 0.25, w, h),
        })
        .collect();
    // An impact drawing (frames 8-9) much brighter than the shot.
    let flash: Vec<Image> = (0..16u32)
        .map(|k| {
            let f = small(2, f64::from(k / 2) * 0.25, w, h);
            if k / 2 == 4 {
                Image { data: f.data.iter().map(|p| [(p[0] + 0.45).min(1.0), (p[1] + 0.45).min(1.0), (p[2] + 0.45).min(1.0), p[3]]).collect(), ..f }
            } else {
                f
            }
        })
        .collect();
    // A textured disc that moves 48 px in two drawings: the middle one smeared along the move.
    let disc = |cx: f64, blur: u32| {
        let sharp = |x: f64, y: f64| {
            let (dx, dy) = (x - cx, y - 63.0);
            if dx * dx + dy * dy < 30.0 * 30.0 { noise(x - cx, y) } else { 0.5 }
        };
        let mut img = Image::new(w, h);
        for y in 0..h {
            for x in 0..w {
                let n = blur.max(1);
                let v = (0..n).map(|k| sharp(f64::from(x) + 0.5 + f64::from(k) - f64::from(n) / 2.0, f64::from(y) + 0.5)).sum::<f32>() / n as f32;
                img.set(x, y, [v, v, v, 1.0]);
            }
        }
        img
    };
    let smear = vec![disc(60.0, 1), disc(60.0, 1), disc(84.0, 24), disc(84.0, 24), disc(108.0, 1), disc(108.0, 1)];
    // A hard subtitle (white, outlined) over a pan of 3 px a frame on 1's.
    let bar = (60u32, 164u32, 100u32, 110u32);
    let wide = small(10, 0.0, w * 2, h);
    let subtitled: Vec<Image> = (0..16u32)
        .map(|k| {
            let mut f = window(&wide, 3 * k);
            for y in bar.2 - 1..bar.3 + 1 {
                for x in bar.0 - 1..bar.1 + 1 {
                    let inside = (bar.0..bar.1).contains(&x) && (bar.2..bar.3).contains(&y);
                    f.set(x, y, if inside { [1.0, 1.0, 1.0, 1.0] } else { [0.02, 0.02, 0.02, 1.0] });
                }
            }
            f
        })
        .collect();
    vec![
        EventClip { name: "event-cut", frames: cut, kept: twos(24), expected: vec![("cut", 12, 12)], overlay: None },
        EventClip {
            name: "event-dissolve",
            frames: dissolve,
            kept: vec![0, 2, 4, 6, 7, 8, 9, 10, 11, 13, 15],
            expected: vec![("dissolve", 5, 11)],
            overlay: None,
        },
        EventClip { name: "event-flash", frames: flash, kept: twos(16), expected: vec![("flash", 8, 9)], overlay: None },
        EventClip { name: "event-smear", frames: smear, kept: vec![0, 2, 4], expected: vec![("smear", 0, 2)], overlay: None },
        EventClip { name: "event-subtitle", frames: subtitled, kept: (0..16).collect(), expected: vec![("overlay", 0, 15)], overlay: Some(bar) },
    ]
}

// ---------------------------------------------------------------- mixed timing

/// The mixed-timing clips' frame size (16:9: 14 × 8 region tiles).
pub const MIXED_W: u32 = 448;
pub const MIXED_H: u32 = 252;
/// The subject's rows (the background's are measured above them).
pub const SUBJECT_Y: (f64, f64) = (110.0, 206.0);

/// A shot with two timings in it: a grey background the camera pans across 2 px a
/// frame (on 1's) and a red subject drawn on `step`s, carried by the camera and moved on each of
/// its drawings by as much as the camera moved since the last (on screen it stays about put).
#[derive(Clone, Debug)]
pub struct MixedClip {
    pub name: &'static str,
    pub frames: Vec<Image>,
    /// The subject's step (it is drawn on `step`s, from frame 0).
    pub step: u32,
}

/// The mixed-timing clips' camera: it pans this many px a frame to the left.
pub const MIXED_PAN: f64 = 2.0;

/// mixed-timing clip `name` of `n` frames: the subject on `step`s, a square (`disc`
/// false) or a disc.
pub fn mixed_clip(name: &'static str, n: usize, step: u32, disc: bool) -> MixedClip {
    let (w, h) = (MIXED_W, MIXED_H);
    let step_f = f64::from(step.max(1));
    let frames = (0..n)
        .into_par_iter()
        .map(|k| {
            let k = k as f64;
            let own = 2.0 * step_f * (k / step_f).floor();
            let (cx, cy) = (176.0 - 2.0 * k + own, SUBJECT_Y.0);
            let side = SUBJECT_Y.1 - SUBJECT_Y.0;
            let mut img = Image::new(w, h);
            for y in 0..h {
                for x in 0..w {
                    let (px, py) = (f64::from(x) + 0.5, f64::from(y) + 0.5);
                    let (dx, dy) = (px - cx, py - cy);
                    let inside = if disc {
                        let r = side / 2.0;
                        (dx - r).hypot(dy - r) < r
                    } else {
                        (0.0..side).contains(&dx) && (0.0..side).contains(&dy)
                    };
                    let p = if inside {
                        let v = noise(dx - own + 700.0, dy + 700.0);
                        [0.35 + 0.65 * v, 0.12 * v, 0.12 * v, 1.0]
                    } else {
                        // A painted background: features of 12 to 48 px (6 to 24 thumb pixels).
                        let v = noise((px + 2.0 * k) / 3.0, py / 3.0);
                        [v, v, v, 1.0]
                    };
                    img.set(x, y, p);
                }
            }
            img
        })
        .collect();
    MixedClip { name, frames, step: step.max(1) }
}

/// The mixed-timing clips (`n` frames each): a pan on 1's with a character on 2's,
/// and with an effect on 3's.
pub fn mixed_clips(n: usize) -> Vec<MixedClip> {
    vec![mixed_clip("mixed-pan-twos", n, 2, false), mixed_clip("mixed-pan-threes", n, 3, true)]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bits(img: &Image) -> Vec<u32> {
        img.data.iter().flat_map(|p| p.map(f32::to_bits)).collect()
    }

    #[test]
    fn synthetic_set_is_deterministic() {
        for i in [0, 4] {
            let (x, y) = (triplet(i), triplet(i));
            assert_eq!((bits(&x.a), bits(&x.gt), bits(&x.b)), (bits(&y.a), bits(&y.gt), bits(&y.b)));
            assert_eq!(x.flow, y.flow);
            assert_eq!((x.codes_a, x.codes_b), (y.codes_a, y.codes_b));
        }
        assert_eq!(scene_name(SCENES - 1), "cel-039");
    }

    /// Backward-warping A by the ground-truth B → A flow reproduces B within 1/255 wherever the
    /// surface is visible in both and the samples hit one surface part (outside occlusions).
    #[test]
    fn synthetic_flow_is_exact() {
        for i in 0..5 {
            let it = triplet(i);
            let (w, h) = (it.a.width as usize, it.a.height as usize);
            let mut checked = 0usize;
            for y in 0..h {
                for x in 0..w {
                    let k = y * w + x;
                    let code = it.codes_b[k];
                    if it.flow.occ_bw[k] || code == MIXED {
                        continue;
                    }
                    let (sx, sy) = (x as f64 + 0.5 + it.flow.bw[k][0] as f64, y as f64 + 0.5 + it.flow.bw[k][1] as f64);
                    let (x0, y0) = ((sx - 0.5).floor() as i64, (sy - 0.5).floor() as i64);
                    let taps = [(x0, y0), (x0 + 1, y0), (x0, y0 + 1), (x0 + 1, y0 + 1)];
                    let pure = taps
                        .iter()
                        .all(|&(tx, ty)| tx >= 0 && ty >= 0 && (tx as usize) < w && (ty as usize) < h && it.codes_a[ty as usize * w + tx as usize] == code);
                    if !pure {
                        continue;
                    }
                    let s = it.a.sample_bilinear(sx, sy);
                    let d = (0..3).map(|c| (s[c] - it.b.data[k][c]).abs()).fold(0.0f32, f32::max);
                    assert!(d <= 1.0 / 255.0, "scene {i} pixel ({x}, {y}): warp error {d}");
                    checked += 1;
                }
            }
            assert!(checked > w * h / 2, "scene {i}: only {checked} pixels checked");
        }
    }

    #[test]
    fn scenes_have_motion_and_occlusions() {
        let it = triplet(4);
        assert!(it.flow.occ_fw.iter().any(|o| *o), "the crossing scene occludes");
        let big = triplet(3);
        let max = big.flow.fw.iter().map(|v| v[0].hypot(v[1])).fold(0.0f32, f32::max);
        assert!(max >= 40.0, "the large-jump scene moves 40+ px ({max})");
    }

    /// The jump scenes jump 60-120 px (× the frame's scale) and stay deterministic.
    #[test]
    fn jump_scenes_jump() {
        for i in 0..JUMP_SCENES {
            let sc = jump_scene(i);
            let k = sc.w as f64 / 960.0;
            let jumps = sc.shapes.iter().filter(|s| s.disp[0].hypot(s.disp[1]) >= 60.0 * k - 1e-9).count();
            assert!((2..=3).contains(&jumps), "{}: {jumps} jumpers", sc.name);
            assert!(sc.shapes.iter().all(|s| s.disp[0].hypot(s.disp[1]) <= 120.0 * k + 1e-9));
        }
        let (x, y) = (jump_triplet(0), jump_triplet(0));
        assert_eq!((bits(&x.a), bits(&x.b)), (bits(&y.a), bits(&y.b)));
        let max = x.flow.fw.iter().map(|v| v[0].hypot(v[1])).fold(0.0f32, f32::max);
        assert!(max >= 60.0, "{max}");
    }

    #[test]
    fn timing_clips_repeat_drawings() {
        let (name, f) = timing_clip(2);
        assert_eq!((name.as_str(), f.len()), ("clip-2s", CLIP_FRAMES));
        assert_eq!(bits(&f[0]), bits(&f[1]));
        assert_ne!(bits(&f[1]), bits(&f[2]));
    }
}
