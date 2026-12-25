//! Pin Field 3D (`ec.generate.pinfield`): the layer as a 3D field of glowing
//! **lines** or **points**, lifted by its brightness, a channel, another layer or the music, seen
//! through its own orbit camera.
//!
//! **Grid**. The height source is sampled at the grid resolution (Columns × Rows,
//! each at most [`MAX_CELLS`]): cell `(i, j)` is the mean of the buffer's pixels
//! `[⌊i·w / cols⌋, ⌊(i+1)·w / cols⌋) × …` ([`cell_bounds`]). The GPU path sums the cells in a
//! kernel (`pf_grid`, the same loop order) and reads back that small image; both paths then divide
//! on the CPU ([`grid_from_sums`]) and run the same [`plan`], so the plan only depends on the
//! readback. Another layer (Map To ▸ Layer) is fitted and summed on the CPU on both paths.
//!
//! **Heights.** A vertex's lift (layer pixels, up the screen at Tilt 0) is
//! `Base Offset + Height × h + Noise × n`: `h` is the mapped source (luma, a channel, saturation,
//! the other layer's luma, the spectrum, or luma × the level), after Smoothing (a Gaussian of the
//! grid, sigma in layer pixels), Invert (`1 − h`) and Clamp (`0…1`); `n` is a smooth −1…1 noise,
//! [`crate::signal::sig`] on a coarse lattice of the grid ([`NOISE_CELL`] cells), bilinear between.
//!
//! **Audio** ([`crate::audio_feat`]). Spectrum across X: column `i` reads band
//! `i · (bands − 1) / (cols − 1)` of the 32 log bands, linear between bands. Audio × Luminance:
//! `h = luma × level` (the smoothed RMS in dB, 0 dB = a full-scale sine, −60 dB = 0). With
//! Travel, **travel row** `k` (counted from the front row, `k = rows − 1 − j`) shows the sound at
//! `t − k × Travel / rows`, read from the cache at that past time: stateless. Audio Layer empty on
//! an audio layer reads the layer's own sound (the id is in
//! [`crate::smooth_spectrum::AUDIO_VISUALISERS`]).
//!
//! **Camera.** World = layer pixels: X right, Y down, Z towards the viewer; the grid spans the
//! layer (`X ∈ ±w/2`, `Z ∈ ±h/2`, row 0 at the back) and lifts towards −Y. The camera looks at
//! the grid's centre from Distance (% of the focal length `F = (h/2) / tan(FOV/2)`, so 100 %
//! top-down shows the grid at the layer's size) at azimuth Orbit and elevation Tilt (0 = edge on,
//! 90 = top down); the centre lands on Target. Widths shrink with depth (`× d / z`).
//!
//! **Items, not a render pass** (SG1, B21). Lines are anti-aliased capsules, one per grid edge;
//! points are discs, one per vertex: a [`SpritePlan`] ([`Shape::Line`] / [`Shape::Disc`],
//! premultiplied Over), sorted back to front by the camera depth of the item's **ground** point
//! (so the order never changes as heights move; ties by index). The CPU draws it with the sprite
//! rasteriser, the GPU with `fxm_raster` (`fx_sim::sprite_layer`), the same items in the same
//! order. Shading: Lambert from the height field's normal and one light at Light Angle (45° up),
//! normalised so a flat field keeps its colour; Depth Fade fades opacity towards the back
//! (the background shows through: fog towards it); Glow is Radiant Glow's pyramid pass over the
//! items (Whole Layer, [`glow_plan`]); Background puts the items over nothing, the layer or black.
//!
//! **Pins** (a box, cylinder or sphere per vertex, standing on the ground plane up
//! to its lift; grid cap [`MAX_PINS`]) and **Mesh** (Wireframe: every grid edge once, as Lines ▸
//! Both; Solid: two triangles per cell). Solid geometry is **solid items** ([`Solids`],
//! B21): convex polygons of one colour (a box's visible faces, a cylinder's side band and cap, a
//! mesh triangle) and sphere discs lit per pixel, sorted back to front by their pin's / cell's
//! ground depth (ties by index) and drawn with the sprite rasteriser's band loop on the CPU and
//! `pf_raster` on the GPU (the same items, the same order, the same f32 coverage), so no adapter
//! needs the Advanced 3D raster pipeline. Polygon coverage reaches half a pixel past each edge so
//! abutting faces leave no seams (as `sim2::draw_pieces`). **Lighting**: Lambert + Blinn specular
//! (Specular, Shininess) from the face (or height-field) normal and the one light; Specular 0 is
//! the earlier Lambert. (Map To ▸ Depth, which read an AI depth map, is gone in Hollistic: a saved
//! instance set to it maps Luminance, [`MAP_DEPTH`].) **Use Comp Camera**: the comp's active camera layer
//! ([`crate::EffectHost::comp_scene`]; the id is in `READS_COMP_SCENE`) looks at the field lying
//! on the layer's plane, lifted towards the viewer; without a camera layer the orbit camera.

use effectcraft_keyframe::Value;
use effectcraft_project::ParamUi;
use effectcraft_raster::{Image, Px};
use rayon::prelude::*;

use crate::radiant_glow as rg;
use crate::signal::{self, SignalParams};
use crate::util::unpremul;
use crate::{Acc, Buf, EffectCtx, EffectSpec, Params, Post, Shape, Sprite, SpritePlan, col, num, p, popup, slider};

pub const ID: &str = "ec.generate.pinfield";

// Popups: append-only from the first release (`pinfield_popups_are_append_only`). A later step appends
// Pins and Mesh to MODES (and appended Depth to MAP_TO, removed with the depth maps: [`MAP_DEPTH`]).
pub const MODES: [&str; 4] = ["Lines", "Points", "Pins", "Mesh"];
pub const LINES: [&str; 3] = ["Horizontal", "Vertical", "Both"];
pub const MAP_TO: [&str; 9] = ["Luminance", "Red", "Green", "Blue", "Alpha", "Saturation", "Layer", "Spectrum across X", "Audio × Luminance"];
pub const COLOURS: [&str; 3] = ["Source", "Gradient by Height", "Solid"];
pub const BACKGROUNDS: [&str; 3] = ["Transparent", "Source", "Black"];
// append-only too.
pub const PIN_SHAPES: [&str; 3] = ["Box", "Cylinder", "Sphere"];
pub const MESH_STYLES: [&str; 2] = ["Wireframe", "Solid"];

pub const MODE_LINES: u32 = 0;
pub const MODE_POINTS: u32 = 1;
pub const MODE_PINS: u32 = 2;
pub const MODE_MESH: u32 = 3;
pub const PIN_BOX: u32 = 0;
pub const PIN_CYLINDER: u32 = 1;
pub const PIN_SPHERE: u32 = 2;
pub const MESH_WIRE: u32 = 0;
pub const MESH_SOLID: u32 = 1;
/// The removed Map To ▸ Depth (a saved instance set to it maps Luminance.
pub const MAP_DEPTH: u32 = 9;
pub const LINES_H: u32 = 0;
pub const LINES_V: u32 = 1;
pub const LINES_BOTH: u32 = 2;
pub const MAP_LUMA: u32 = 0;
pub const MAP_RED: u32 = 1;
pub const MAP_GREEN: u32 = 2;
pub const MAP_BLUE: u32 = 3;
pub const MAP_ALPHA: u32 = 4;
pub const MAP_SATURATION: u32 = 5;
pub const MAP_LAYER: u32 = 6;
pub const MAP_SPECTRUM: u32 = 7;
pub const MAP_AUDIO_LUMA: u32 = 8;
pub const COLOUR_SOURCE: u32 = 0;
pub const COLOUR_GRADIENT: u32 = 1;
pub const COLOUR_SOLID: u32 = 2;
pub const BG_TRANSPARENT: u32 = 0;
pub const BG_SOURCE: u32 = 1;
pub const BG_BLACK: u32 = 2;

/// Columns and rows at most (B22: the grid is read back at this size). Mesh keeps this cap.
pub const MAX_CELLS: u32 = 512;
/// Columns and rows at most with Mode ▸ Pins (each pin is up to three items).
pub const MAX_PINS: u32 = 256;
/// The segments of a cylinder pin's circles.
pub const CIRCLE: usize = 12;
/// The camera parameter Use Comp Camera.
pub const USE_COMP_CAMERA: &str = "useCompCamera";
/// The noise lattice's spacing in grid cells.
pub const NOISE_CELL: usize = 8;
/// The parameter ids of the camera (the viewer's `Orbit` handle edits the first three).
pub const ORBIT: &str = "camera/orbit";
pub const TILT: &str = "camera/tilt";
pub const DISTANCE: &str = "camera/distance";
pub const FOV: &str = "camera/fov";
pub const TARGET: &str = "camera/target";
/// Points closer to the camera than this (layer pixels) are not drawn.
const NEAR: f64 = 1.0;
/// The largest perspective width factor (an item right in front of the lens).
const MAX_PERSPECTIVE: f64 = 64.0;
/// The light's elevation (degrees).
const LIGHT_ELEVATION: f64 = 45.0;
/// The random stream of the noise lattice ([`signal::hash_unit`]).
const S_NOISE: u64 = 0x1110;

pub fn specs() -> Vec<EffectSpec> {
    let mut params = vec![
        p("mode", "Mode", Value::Enum(MODE_LINES), popup(&MODES)),
        p("lines", "Lines", Value::Enum(LINES_H), popup(&LINES)),
        p("pinShape", "Pin Shape", Value::Enum(PIN_BOX), popup(&PIN_SHAPES)),
        p("pinSize", "Pin Size (%)", num(70.0), slider(0.0, 400.0, 0.0, 100.0, 0)),
        p("meshStyle", "Mesh Style", Value::Enum(MESH_SOLID), popup(&MESH_STYLES)),
    ];
    params.extend(field_params());
    vec![EffectSpec { id: ID, name: "Pin Field 3D", category: "Generate", params, render, gpu: true, float: true }]
}

/// The parameters after Mode, Lines and the earlier shape rows.
fn field_params() -> Vec<crate::ParamSpec> {
    let mut v = vec![
        p("columns", "Columns", num(96.0), slider(2.0, f64::from(MAX_CELLS), 2.0, 256.0, 0)),
        p("rows", "Rows", num(54.0), slider(2.0, f64::from(MAX_CELLS), 2.0, 256.0, 0)),
        p("height", "Height (px)", num(120.0), slider(-4000.0, 4000.0, 0.0, 500.0, 1)),
        p("mapTo", "Map To", Value::Enum(MAP_LUMA), popup(&MAP_TO)),
        p("heightLayer", "Height Layer", Value::Layer(None), ParamUi::Layer),
        p("audioLayer", "Audio Layer", Value::Layer(None), ParamUi::Layer),
        p("travel", "Travel", Value::Bool(false), ParamUi::Checkbox),
        p("travelSeconds", "Travel (s)", num(2.0), slider(0.0, 60.0, 0.0, 10.0, 2)),
    ];
    v.extend([
        p("smoothing", "Smoothing (px)", num(0.0), slider(0.0, 1000.0, 0.0, 100.0, 1)),
        p("invert", "Invert", Value::Bool(false), ParamUi::Checkbox),
        p("clamp", "Clamp", Value::Bool(true), ParamUi::Checkbox),
        p("baseOffset", "Base Offset (px)", num(0.0), slider(-4000.0, 4000.0, -200.0, 200.0, 1)),
        p("noise", "Noise (px)", num(0.0), slider(0.0, 4000.0, 0.0, 200.0, 1)),
        p("noiseSpeed", "Noise Speed (Hz)", num(0.5), slider(0.0, 60.0, 0.0, 5.0, 2)),
        p("seed", "Seed", num(0.0), slider(0.0, 1_000_000.0, 0.0, 1000.0, 0)),
        p("colour", "Colour", Value::Enum(COLOUR_SOURCE), popup(&COLOURS)),
        p("gradientLow", "Low Colour", col(0.05, 0.2, 0.9), ParamUi::Color),
        p("gradientHigh", "High Colour", col(1.0, 0.25, 0.7), ParamUi::Color),
        p("solidColour", "Solid Colour", col(1.0, 1.0, 1.0), ParamUi::Color),
        p("lineWidth", "Line Width (px)", num(1.5), slider(0.0, 200.0, 0.0, 10.0, 2)),
        p("pointSize", "Point Size (px)", num(3.0), slider(0.0, 400.0, 0.0, 20.0, 2)),
        p("glow", "Glow (%)", num(0.0), slider(0.0, 400.0, 0.0, 200.0, 0)),
        p("glowRadius", "Glow Radius (px)", num(40.0), slider(0.0, 4000.0, 0.0, 400.0, 1)),
        p("depthFade", "Depth Fade (%)", num(30.0), slider(0.0, 100.0, 0.0, 100.0, 0)),
        p("light", "Light (%)", num(50.0), slider(0.0, 100.0, 0.0, 100.0, 0)),
        p("lightAngle", "Light Angle", num(-45.0), ParamUi::Angle),
        // Blinn specular (0 = Lambert only, as 1110).
        p("specular", "Specular (%)", num(0.0), slider(0.0, 100.0, 0.0, 100.0, 0)),
        p("shininess", "Shininess", num(24.0), slider(1.0, 512.0, 1.0, 128.0, 0)),
        p("background", "Background", Value::Enum(BG_TRANSPARENT), popup(&BACKGROUNDS)),
        p(USE_COMP_CAMERA, "Use Comp Camera", Value::Bool(false), ParamUi::Checkbox),
        p(ORBIT, "Orbit", num(0.0), ParamUi::Angle),
        p(TILT, "Tilt (°)", num(35.0), slider(-90.0, 90.0, -90.0, 90.0, 1)),
        p(DISTANCE, "Distance (%)", num(140.0), slider(1.0, 1000.0, 20.0, 400.0, 1)),
        p(FOV, "Field of View (°)", num(40.0), slider(1.0, 170.0, 10.0, 120.0, 1)),
        p(TARGET, "Target", Value::Vec2([0.5, 0.5]), ParamUi::Point),
    ]);
    v
}

/// Effect Controls shows only the rows the current settings use.
pub fn shown(param: &str, e: &dyn Fn(&str) -> u32, b: &dyn Fn(&str) -> bool) -> bool {
    let map = e("mapTo");
    let audio = map == MAP_SPECTRUM || map == MAP_AUDIO_LUMA;
    let mode = e("mode");
    let wire = mode == MODE_MESH && e("meshStyle") == MESH_WIRE;
    match param {
        "lines" => mode == MODE_LINES,
        "lineWidth" => mode == MODE_LINES || wire,
        "pointSize" => mode == MODE_POINTS,
        "pinShape" | "pinSize" => mode == MODE_PINS,
        "meshStyle" => mode == MODE_MESH,
        ORBIT | TILT | DISTANCE | FOV | TARGET => !b(USE_COMP_CAMERA),
        "heightLayer" => map == MAP_LAYER,
        "audioLayer" | "travel" => audio,
        "travelSeconds" => audio && b("travel"),
        "gradientLow" | "gradientHigh" => e("colour") == COLOUR_GRADIENT,
        "solidColour" => e("colour") == COLOUR_SOLID,
        _ => true,
    }
}

fn fin(v: f64) -> f64 {
    if v.is_finite() { v } else { 0.0 }
}

// ---------------------------------------------------------------- settings

/// The parameters of one frame, read once (both paths).
#[derive(Clone, Debug, PartialEq)]
pub struct Settings {
    pub mode: u32,
    pub lines: u32,
    pub cols: usize,
    pub rows: usize,
    /// Layer pixels at h = 1.
    pub height: f64,
    pub map: u32,
    pub travel: bool,
    pub travel_s: f64,
    /// Layer pixels (Gaussian sigma).
    pub smoothing: f64,
    pub invert: bool,
    pub clamp: bool,
    pub base: f64,
    pub noise: f64,
    pub noise_speed: f64,
    pub seed: u64,
    pub colour: u32,
    pub low: [f32; 3],
    pub high: [f32; 3],
    pub solid: [f32; 3],
    /// Layer pixels.
    pub line_width: f64,
    pub point_size: f64,
    /// 0…4 (Glow % / 100).
    pub glow: f64,
    pub glow_radius: f64,
    /// 0…1.
    pub depth_fade: f64,
    /// 0…1.
    pub light: f64,
    pub light_angle: f64,
    pub background: u32,
    pub orbit: f64,
    pub tilt: f64,
    /// Percent of the focal length.
    pub distance: f64,
    pub fov: f64,
    /// Layer pixels.
    pub target: [f64; 2],
    /// Pins: the shape and its footprint (fraction of the grid spacing).
    pub pin_shape: u32,
    pub pin_size: f64,
    pub mesh_style: u32,
    /// 0…1.
    pub specular: f64,
    pub shininess: f64,
    pub comp_camera: bool,
}

impl Settings {
    pub fn new(ctx: &EffectCtx) -> Settings {
        let pr = ctx.params;
        let mode = pr.e("mode").min(MODE_MESH);
        // Pins keep a smaller grid (each pin is up to three items).
        let cap = if mode == MODE_PINS { MAX_PINS } else { MAX_CELLS };
        let cells = |id: &str| fin(pr.f(id)).round().clamp(2.0, f64::from(cap)) as usize;
        let rgb = |id: &str| {
            let c = pr.color(id);
            [c[0], c[1], c[2]]
        };
        Settings {
            mode,
            lines: pr.e("lines").min(LINES_BOTH),
            cols: cells("columns"),
            rows: cells("rows"),
            height: fin(pr.f("height")).clamp(-1e6, 1e6),
            map: match pr.e("mapTo") {
                m if m >= MAP_DEPTH => MAP_LUMA,
                m => m,
            },
            travel: pr.b("travel"),
            travel_s: fin(pr.f("travelSeconds")).clamp(0.0, 3600.0),
            smoothing: fin(pr.f("smoothing")).clamp(0.0, 1e5),
            invert: pr.b("invert"),
            clamp: pr.b("clamp"),
            base: fin(pr.f("baseOffset")).clamp(-1e6, 1e6),
            noise: fin(pr.f("noise")).clamp(0.0, 1e6),
            noise_speed: fin(pr.f("noiseSpeed")).clamp(0.0, 1000.0),
            seed: signal::seed(pr.f("seed"), ctx.seed),
            colour: pr.e("colour").min(COLOUR_SOLID),
            low: rgb("gradientLow"),
            high: rgb("gradientHigh"),
            solid: rgb("solidColour"),
            line_width: fin(pr.f("lineWidth")).clamp(0.0, 1e4),
            point_size: fin(pr.f("pointSize")).clamp(0.0, 1e4),
            glow: fin(pr.f("glow") / 100.0).clamp(0.0, 4.0),
            glow_radius: fin(pr.f("glowRadius")).clamp(0.0, 1e5),
            depth_fade: fin(pr.f("depthFade") / 100.0).clamp(0.0, 1.0),
            light: fin(pr.f("light") / 100.0).clamp(0.0, 1.0),
            light_angle: fin(pr.f("lightAngle")),
            background: pr.e("background").min(BG_BLACK),
            orbit: fin(pr.f(ORBIT)),
            tilt: fin(pr.f(TILT)).clamp(-90.0, 90.0),
            distance: fin(pr.f(DISTANCE)).clamp(0.01, 1e6),
            fov: fin(pr.f(FOV)).clamp(0.5, 175.0),
            target: {
                let t = pr.v2(TARGET);
                [fin(t[0]), fin(t[1])]
            },
            pin_shape: pr.e("pinShape").min(PIN_SPHERE),
            pin_size: fin(pr.f("pinSize") / 100.0).clamp(0.0, 4.0),
            mesh_style: pr.e("meshStyle").min(MESH_SOLID),
            specular: fin(pr.f("specular") / 100.0).clamp(0.0, 1.0),
            shininess: fin(pr.f("shininess")).clamp(1.0, 4096.0),
            comp_camera: pr.b(USE_COMP_CAMERA),
        }
    }

    /// Is the height an audio mode?
    pub fn audio(&self) -> bool {
        self.map == MAP_SPECTRUM || self.map == MAP_AUDIO_LUMA
    }

    /// Lines ▸ Both edges are drawn (Mesh ▸ Wireframe draws every grid edge too).
    pub fn edges(&self) -> u32 {
        if self.mode == MODE_MESH { LINES_BOTH } else { self.lines }
    }

    /// The frame draws solid items (Pins, Mesh ▸ Solid), not sprites.
    pub fn solid(&self) -> bool {
        self.mode == MODE_PINS || (self.mode == MODE_MESH && self.mesh_style == MESH_SOLID)
    }

    /// Does the plan read the own layer's grid (heights or colours from it)? `layer` = the other
    /// layer's grid is there.
    pub fn needs_own(&self, layer: bool) -> bool {
        self.colour == COLOUR_SOURCE || matches!(self.map, MAP_LUMA..=MAP_SATURATION | MAP_AUDIO_LUMA) || (self.map == MAP_LAYER && !layer)
    }
}

// ---------------------------------------------------------------- the grid

/// The pixel span `[lo, hi)` of cell `i` of `n` along a side of `len` pixels (never empty when
/// `len > 0`; `pf_grid` computes the same in `u32`).
pub fn cell_bounds(i: usize, n: usize, len: u32) -> (u32, u32) {
    let len64 = u64::from(len);
    let n = n.max(1) as u64;
    let lo = ((i as u64 * len64) / n).min(len64.saturating_sub(1)) as u32;
    let hi = (((i as u64 + 1) * len64) / n).max(u64::from(lo) + 1).min(len64.max(1)) as u32;
    (lo, hi.max(lo + 1))
}

/// The per-cell sums of `img` over [`cell_bounds`], rows then columns, each summed row by row and
/// left to right (`pf_grid`'s order).
pub fn grid_sums(img: &Image, cols: usize, rows: usize) -> Vec<Px> {
    let (w, h) = (img.width, img.height);
    if w == 0 || h == 0 {
        return vec![[0.0; 4]; cols * rows];
    }
    (0..cols * rows)
        .into_par_iter()
        .map(|k| {
            let (i, j) = (k % cols, k / cols);
            let (x0, x1) = cell_bounds(i, cols, w);
            let (y0, y1) = cell_bounds(j, rows, h);
            let mut s = [0.0f32; 4];
            for y in y0..y1 {
                let row = y as usize * w as usize;
                for x in x0..x1 {
                    let q = img.data[row + x as usize];
                    s = [s[0] + q[0], s[1] + q[1], s[2] + q[2], s[3] + q[3]];
                }
            }
            s
        })
        .collect()
}

/// The cell means of a `w` × `h` buffer from its per-cell sums.
pub fn grid_from_sums(sums: &[Px], cols: usize, rows: usize, w: u32, h: u32) -> Vec<Px> {
    sums.iter()
        .enumerate()
        .map(|(k, s)| {
            let (i, j) = (k % cols, k / cols);
            let (x0, x1) = cell_bounds(i, cols, w);
            let (y0, y1) = cell_bounds(j, rows, h);
            let n = (f64::from(x1 - x0) * f64::from(y1 - y0)).max(1.0) as f32;
            [s[0] / n, s[1] / n, s[2] / n, s[3] / n]
        })
        .collect()
}

/// The cell means of `img` (the CPU path of the readback).
pub fn grid(img: &Image, cols: usize, rows: usize) -> Vec<Px> {
    grid_from_sums(&grid_sums(img, cols, rows), cols, rows, img.width, img.height)
}

/// A buffer's geometry: its size, offset and scale (its pixels are not needed by the plan).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Geo {
    pub w: u32,
    pub h: u32,
    pub offset: [f64; 2],
    pub scale: f64,
}

impl Geo {
    pub fn of(b: &Buf) -> Geo {
        Geo { w: b.img.width, h: b.img.height, offset: b.offset, scale: b.scale }
    }
}

/// The other layer's grid (Map To ▸ Layer), fitted to the buffer `geo` and averaged on the CPU on
/// both paths. `None`: no layer chosen or nothing rendered.
pub fn layer_grid(ctx: &EffectCtx, s: &Settings, geo: Geo) -> Option<Vec<Px>> {
    if s.map != MAP_LAYER {
        return None;
    }
    let other = ctx.layer_param("heightLayer", true)?;
    // `fit_layer` reads only the target's geometry, so the pixels stay unallocated.
    let target = Buf { img: Image { width: geo.w, height: geo.h, data: Vec::new() }, offset: geo.offset, scale: geo.scale, draw_scale: 1.0 };
    let fitted = crate::util::fit_layer(ctx, &target, &other, false);
    Some(grid(&fitted, s.cols, s.rows))
}

/// A separable Gaussian of the grid, sigma `sx` / `sy` cells (edges repeat).
fn blur_grid(g: &[Px], cols: usize, rows: usize, sx: f64, sy: f64) -> Vec<Px> {
    let kernel = |sigma: f64| -> Vec<f32> {
        if sigma.is_nan() || sigma <= 0.05 {
            return vec![1.0];
        }
        let r = (sigma * 3.0).ceil().min(256.0) as i64;
        let w: Vec<f64> = (-r..=r).map(|d| (-(d * d) as f64 / (2.0 * sigma * sigma)).exp()).collect();
        let sum: f64 = w.iter().sum();
        w.iter().map(|v| (v / sum) as f32).collect()
    };
    let pass = |src: &[Px], k: &[f32], horizontal: bool| -> Vec<Px> {
        let r = (k.len() / 2) as i64;
        (0..cols * rows)
            .into_par_iter()
            .map(|idx| {
                let (i, j) = ((idx % cols) as i64, (idx / cols) as i64);
                let mut s = [0.0f32; 4];
                for (t, w) in k.iter().enumerate() {
                    let d = t as i64 - r;
                    let (x, y) = if horizontal { ((i + d).clamp(0, cols as i64 - 1), j) } else { (i, (j + d).clamp(0, rows as i64 - 1)) };
                    let q = src[y as usize * cols + x as usize];
                    s = [s[0] + q[0] * w, s[1] + q[1] * w, s[2] + q[2] * w, s[3] + q[3] * w];
                }
                s
            })
            .collect()
    };
    let (kx, ky) = (kernel(sx), kernel(sy));
    let h = if kx.len() > 1 { pass(g, &kx, true) } else { g.to_vec() };
    if ky.len() > 1 { pass(&h, &ky, false) } else { h }
}

fn luma(p: Px) -> f32 {
    (0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]).max(0.0)
}

fn saturation(p: Px) -> f32 {
    let (c, a) = unpremul(p);
    if a <= 0.0 {
        return 0.0;
    }
    let (mx, mn) = (c[0].max(c[1]).max(c[2]), c[0].min(c[1]).min(c[2]));
    if mx <= 0.0 { 0.0 } else { ((mx - mn) / mx).clamp(0.0, 1.0) }
}

// ---------------------------------------------------------------- audio

/// The sound the audio modes read: per travel row (front row first) the bands and the level.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct AudioRows {
    /// `rows` entries with travel, else one.
    pub bands: Vec<Vec<f32>>,
    pub levels: Vec<f32>,
}

/// The layer times the travel rows read (front row first): `t − k × Travel / rows`, or just `t`.
pub fn travel_times(s: &Settings, t: f64) -> Vec<f64> {
    if !s.travel || s.travel_s <= 0.0 {
        return vec![t];
    }
    let step = s.travel_s / s.rows as f64;
    (0..s.rows).map(|k| t - k as f64 * step).collect()
}

/// The RMS level in dB mapped to 0…1 (0 dB = a full-scale sine, −60 dB = 0).
pub fn level_of(rms: f32) -> f32 {
    let v = f64::from(rms) * std::f64::consts::SQRT_2;
    if v.is_nan() || v <= 1e-9 {
        return 0.0;
    }
    ((20.0 * v.log10() + 60.0) / 60.0).clamp(0.0, 1.0) as f32
}

/// The audio rows of this frame from Audio Layer's sound (`None`: no audio mode, no host or no
/// footage layer with sound: the audio heights are 0).
pub fn audio_rows(ctx: &EffectCtx, s: &Settings) -> Option<AudioRows> {
    use crate::audio_feat::{self as af, Feature, Layout, Smooth};
    if !s.audio() {
        return None;
    }
    let host = ctx.env.host?;
    let id = ctx.params.get("audioLayer")?.as_layer()?;
    // Layer time → comp time on the effect's own layer at any Stretch (as Jolt).
    let own = af::OwnTime::of(ctx);
    let times = travel_times(s, ctx.time);
    // The comp times the rows stand for: an expression Time Remap is read there.
    let span = times
        .iter()
        .map(|t| own.comp(*t))
        .filter(|c| c.is_finite())
        .fold(None, |a: Option<[f64; 2]>, c| Some(a.map_or([c, c], |a| [a[0].min(c), a[1].max(c)])));
    let (src, fetch) = af::fetch_from_host_over(host, id, span)?;
    let key = src.key(Layout::default());
    let smooth = Smooth { attack: 0.005, release: 0.12, window: None };
    let mut out = AudioRows::default();
    for t in times {
        let c = own.comp(t);
        // Nothing is heard outside the audio layer's in / out points or in a held
        // stretch of its Time Remap: quiet rows there.
        if !src.plays_at(c) {
            out.bands.push(Vec::new());
            out.levels.push(0.0);
            continue;
        }
        let st = src.source_time(c);
        let fr = af::at(&key, st, &fetch).unwrap_or_default();
        out.bands.push(fr.bands);
        // As heard: backwards along the source on a reversed layer.
        out.levels.push(src.smoothed(af::cache(), Layout::default(), c, Feature::Rms, smooth, &fetch).map_or(0.0, level_of));
    }
    Some(out)
}

/// Band position `u` (0…bands − 1) of `bands`, linear between bands.
fn band_at(bands: &[f32], u: f64) -> f32 {
    if bands.is_empty() {
        return 0.0;
    }
    let u = u.clamp(0.0, (bands.len() - 1) as f64);
    let i = u.floor() as usize;
    let f = (u - i as f64) as f32;
    let a = bands[i];
    let b = bands.get(i + 1).copied().unwrap_or(a);
    a + (b - a) * f
}

// ---------------------------------------------------------------- depth

/// The cell means of a `w` × `h` plane `n` (row-major) over [`cell_bounds`].
pub fn plane_grid(n: &[f32], w: u32, h: u32, cols: usize, rows: usize) -> Vec<f32> {
    if w == 0 || h == 0 || n.len() != w as usize * h as usize {
        return vec![0.0; cols * rows];
    }
    (0..cols * rows)
        .into_par_iter()
        .map(|k| {
            let (x0, x1) = cell_bounds(k % cols, cols, w);
            let (y0, y1) = cell_bounds(k / cols, rows, h);
            let mut sum = 0.0f64;
            for y in y0..y1 {
                let row = y as usize * w as usize;
                sum += n[row + x0 as usize..row + x1 as usize].iter().map(|v| f64::from(*v)).sum::<f64>();
            }
            (sum / (f64::from(x1 - x0) * f64::from(y1 - y0)).max(1.0)) as f32
        })
        .collect()
}

// ---------------------------------------------------------------- heights

/// The grids and sound a frame's [`plan`] reads.
#[derive(Clone, Debug, Default)]
pub struct Inputs {
    /// The own layer's cell means (`cols × rows`, row-major), when [`Settings::needs_own`].
    pub own: Option<Vec<Px>>,
    /// The other layer's (Map To ▸ Layer).
    pub layer: Option<Vec<Px>>,
    pub audio: Option<AudioRows>,
}

/// The smooth noise (−1…1) of every vertex at layer time `t`.
fn noise_field(s: &Settings, t: f64) -> Vec<f32> {
    let (cols, rows) = (s.cols, s.rows);
    let (lc, lr) = ((cols - 1) / NOISE_CELL + 2, (rows - 1) / NOISE_CELL + 2);
    let sp = SignalParams { frequency: s.noise_speed, min: -1.0, max: 1.0, octaves: 2, ..Default::default() };
    let lattice: Vec<f32> = (0..lc * lr)
        .into_par_iter()
        .map(|k| {
            let seed = (signal::hash_unit(s.seed, k as i64, S_NOISE) * 9_007_199_254_740_992.0) as u64;
            signal::sig(seed, t, &sp)
        })
        .collect();
    (0..cols * rows)
        .into_par_iter()
        .map(|k| {
            let (i, j) = (k % cols, k / cols);
            let (li, lj) = (i / NOISE_CELL, j / NOISE_CELL);
            let fx = (i % NOISE_CELL) as f32 / NOISE_CELL as f32;
            let fy = (j % NOISE_CELL) as f32 / NOISE_CELL as f32;
            let sm = |f: f32| f * f * (3.0 - 2.0 * f);
            let (fx, fy) = (sm(fx), sm(fy));
            let at = |a: usize, b: usize| lattice[b * lc + a];
            let top = at(li, lj) + (at(li + 1, lj) - at(li, lj)) * fx;
            let bot = at(li, lj + 1) + (at(li + 1, lj + 1) - at(li, lj + 1)) * fx;
            top + (bot - top) * fy
        })
        .collect()
}

/// The mapped height `h` of every vertex (before Height, Base Offset and Noise), and the
/// colours of the own grid after Smoothing (for Colour ▸ Source).
fn mapped(s: &Settings, inp: &Inputs, layer_size: [f64; 2]) -> (Vec<f32>, Option<Vec<Px>>) {
    let (cols, rows) = (s.cols, s.rows);
    let n = cols * rows;
    let (cw, ch) = (layer_size[0].max(1e-9) / cols as f64, layer_size[1].max(1e-9) / rows as f64);
    let smooth = |g: &Vec<Px>| if s.smoothing > 0.0 { blur_grid(g, cols, rows, s.smoothing / cw, s.smoothing / ch) } else { g.clone() };
    let own = inp.own.as_ref().filter(|g| g.len() == n).map(smooth);
    let layer = inp.layer.as_ref().filter(|g| g.len() == n).map(smooth);
    let at = |g: &Option<Vec<Px>>, k: usize| g.as_ref().map_or([0.0; 4], |g| g[k]);
    let audio = inp.audio.as_ref();
    // The travel row of grid row j (front row = 0).
    let row_of = |j: usize| -> usize { if s.travel { rows - 1 - j } else { 0 } };
    let bands = |j: usize| audio.and_then(|a| a.bands.get(row_of(j)).or_else(|| a.bands.first()));
    let level = |j: usize| audio.and_then(|a| a.levels.get(row_of(j)).or_else(|| a.levels.first())).copied().unwrap_or(0.0);
    let h: Vec<f32> = (0..n)
        .into_par_iter()
        .map(|k| {
            let (i, j) = (k % cols, k / cols);
            let v = match s.map {
                MAP_LUMA => luma(at(&own, k)),
                MAP_RED => at(&own, k)[0],
                MAP_GREEN => at(&own, k)[1],
                MAP_BLUE => at(&own, k)[2],
                MAP_ALPHA => at(&own, k)[3],
                MAP_SATURATION => saturation(at(&own, k)),
                MAP_LAYER => luma(if layer.is_some() { at(&layer, k) } else { at(&own, k) }),
                MAP_SPECTRUM => bands(j).map_or(0.0, |b| {
                    let u = if cols > 1 { i as f64 * (b.len().max(1) - 1) as f64 / (cols - 1) as f64 } else { 0.0 };
                    band_at(b, u)
                }),
                _ => luma(at(&own, k)) * level(j),
            };
            let v = if v.is_finite() { v } else { 0.0 };
            let v = if s.invert { 1.0 - v } else { v };
            if s.clamp { v.clamp(0.0, 1.0) } else { v }
        })
        .collect();
    (h, own)
}

/// Every vertex's lift in layer pixels (`Base Offset + Height × h + Noise × n`), row-major, and
/// the mapped `h`.
pub fn heights(s: &Settings, inp: &Inputs, layer_size: [f64; 2], t: f64) -> (Vec<f64>, Vec<f32>) {
    let (h, _) = mapped(s, inp, layer_size);
    (lifts_of(s, &h, t), h)
}

/// The lifts of the mapped heights `h` at layer time `t`.
fn lifts_of(s: &Settings, h: &[f32], t: f64) -> Vec<f64> {
    let noise = (s.noise > 0.0).then(|| noise_field(s, t));
    h.par_iter().enumerate().map(|(k, v)| s.base + s.height * f64::from(*v) + noise.as_ref().map_or(0.0, |n| s.noise * f64::from(n[k]))).collect()
}

// ---------------------------------------------------------------- the camera

/// The orbit camera in layer pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera {
    pub pos: [f64; 3],
    pub right: [f64; 3],
    pub down: [f64; 3],
    pub fwd: [f64; 3],
    /// Focal length (layer pixels).
    pub focal: f64,
    /// Distance to the grid's centre.
    pub dist: f64,
    pub target: [f64; 2],
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

impl Camera {
    pub fn new(s: &Settings, layer_size: [f64; 2]) -> Camera {
        let (o, t) = (s.orbit.to_radians(), s.tilt.to_radians());
        let focal = (layer_size[1].max(1.0) * 0.5) / (s.fov.to_radians() * 0.5).tan().max(1e-6);
        let dist = s.distance / 100.0 * focal;
        let (so, co) = o.sin_cos();
        let (st, ct) = t.sin_cos();
        Camera {
            pos: [so * ct * dist, -st * dist, co * ct * dist],
            right: [co, 0.0, -so],
            down: [so * st, ct, co * st],
            fwd: [-so * ct, st, -co * ct],
            focal,
            dist,
            target: s.target,
        }
    }

    /// Camera-space `(x, y, depth)` of world point `p`.
    pub fn view(&self, p: [f64; 3]) -> [f64; 3] {
        let v = [p[0] - self.pos[0], p[1] - self.pos[1], p[2] - self.pos[2]];
        [dot(v, self.right), dot(v, self.down), dot(v, self.fwd)]
    }

    /// Layer-pixel screen point of world point `p` (`None` behind [`NEAR`]) and its depth.
    pub fn project(&self, p: [f64; 3]) -> Option<([f64; 2], f64)> {
        let [x, y, z] = self.view(p);
        if z.is_nan() || z < NEAR {
            return None;
        }
        Some(([self.target[0] + self.focal * x / z, self.target[1] + self.focal * y / z], z))
    }
}

/// The world position of vertex `(i, j)` of a `cols × rows` grid over a `layer_size` layer,
/// lifted by `lift`.
pub fn vertex(i: usize, j: usize, cols: usize, rows: usize, layer_size: [f64; 2], lift: f64) -> [f64; 3] {
    let u = if cols > 1 { i as f64 / (cols - 1) as f64 } else { 0.5 };
    let v = if rows > 1 { j as f64 / (rows - 1) as f64 } else { 0.5 };
    [(u - 0.5) * layer_size[0], -lift, (v - 0.5) * layer_size[1]]
}

// ---------------------------------------------------------------- the view

/// How the field is seen: the orbit camera, or the comp's camera layer (Use Comp Camera).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum View {
    Orbit(Camera),
    /// [`crate::CompScene::camera`]: layer pixels `(x, y, z)` (z away from the viewer) → layer
    /// pixels `(X, Y, W)`. The field lies on the layer's plane: world `(X, Y, Z)` is the layer point
    /// `(X + w/2, Z + h/2, Y)`, so a lift moves towards the viewer. `wc`: W at the layer's centre.
    Comp {
        m: [[f64; 4]; 3],
        ls: [f64; 2],
        wc: f64,
    },
}

fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn norm(v: [f64; 3]) -> Option<[f64; 3]> {
    let l = dot(v, v).sqrt();
    (l > 1e-12 && l.is_finite()).then(|| [v[0] / l, v[1] / l, v[2] / l])
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

/// A world vector in the lighting frame (Y up, as the earlier height-field normals), and back.
fn up(v: [f64; 3]) -> [f64; 3] {
    [v[0], -v[1], v[2]]
}

impl View {
    /// The view of a frame: the comp's camera layer with Use Comp Camera (when the host knows
    /// one), else the orbit camera.
    pub fn new(ctx: &EffectCtx, s: &Settings, layer_size: [f64; 2]) -> View {
        if s.comp_camera
            && let Some(m) = ctx.env.host.and_then(|h| h.comp_scene()).filter(|sc| sc.camera_layer).and_then(|sc| sc.camera)
            && let Some(v) = View::comp(m, layer_size)
        {
            return v;
        }
        View::Orbit(Camera::new(s, layer_size))
    }

    /// The comp camera `m` over a `layer_size` layer (`None`: the layer's centre is behind it).
    pub fn comp(m: [[f64; 4]; 3], layer_size: [f64; 2]) -> Option<View> {
        let wc = m[2][0] * layer_size[0] * 0.5 + m[2][1] * layer_size[1] * 0.5 + m[2][3];
        (wc.is_finite() && wc > 0.0 && m.iter().flatten().all(|v| v.is_finite())).then_some(View::Comp { m, ls: layer_size, wc })
    }

    /// The layer point of world point `p` (Use Comp Camera).
    pub fn layer_point(p: [f64; 3], layer_size: [f64; 2]) -> [f64; 3] {
        [p[0] + layer_size[0] * 0.5, p[2] + layer_size[1] * 0.5, p[1]]
    }

    fn rows(m: &[[f64; 4]; 3], p: [f64; 3], ls: [f64; 2]) -> [f64; 3] {
        let q = View::layer_point(p, ls);
        std::array::from_fn(|i| m[i][0] * q[0] + m[i][1] * q[1] + m[i][2] * q[2] + m[i][3])
    }

    /// The camera depth of world point `p` (the sort key and the fog).
    pub fn depth(&self, p: [f64; 3]) -> f64 {
        match self {
            View::Orbit(c) => c.view(p)[2],
            View::Comp { m, ls, .. } => View::rows(m, p, *ls)[2],
        }
    }

    /// Layer-pixel screen point of world point `p` (`None` behind the near plane) and its depth.
    pub fn project(&self, p: [f64; 3]) -> Option<([f64; 2], f64)> {
        match self {
            View::Orbit(c) => c.project(p),
            View::Comp { m, ls, wc } => {
                let r = View::rows(m, p, *ls);
                if r[2].is_nan() || r[2] < wc * 0.02 {
                    return None;
                }
                Some(([r[0] / r[2], r[1] / r[2]], r[2]))
            }
        }
    }

    /// The width factor of an item at depth `z` (1 at the grid's centre).
    pub fn persp(&self, z: f64) -> f64 {
        match self {
            View::Orbit(c) => (c.dist / z).min(MAX_PERSPECTIVE),
            View::Comp { wc, .. } => (wc / z).min(MAX_PERSPECTIVE),
        }
    }

    /// The camera's world position.
    pub fn eye(&self) -> [f64; 3] {
        match self {
            View::Orbit(c) => c.pos,
            View::Comp { m, ls, .. } => {
                // Where the projection collapses: A·q = −t (Cramer's rule).
                let col = |k: usize| [m[0][k], m[1][k], m[2][k]];
                let (c0, c1, c2) = (col(0), col(1), col(2));
                let t = [-m[0][3], -m[1][3], -m[2][3]];
                let det = dot(c0, cross3(c1, c2));
                if det.abs() < 1e-18 || !det.is_finite() {
                    return [0.0, -1e9, 0.0];
                }
                let q = [dot(t, cross3(c1, c2)) / det, dot(c0, cross3(t, c2)) / det, dot(c0, cross3(c1, t)) / det];
                [q[0] - ls[0] * 0.5, q[2], q[1] - ls[1] * 0.5]
            }
        }
    }

    /// The camera's world axes: right and down on the screen, and forward.
    pub fn basis(&self) -> [[f64; 3]; 3] {
        match self {
            View::Orbit(c) => [c.right, c.down, c.fwd],
            View::Comp { m, .. } => {
                // A layer vector (x, y, z) is the world vector (x, z, y).
                let w = |v: [f64; 3]| [v[0], v[2], v[1]];
                let row = |i: usize| [m[i][0], m[i][1], m[i][2]];
                let f = norm(row(2)).unwrap_or([0.0, 0.0, 1.0]);
                let ortho = |v: [f64; 3], d: [f64; 3]| {
                    let k = dot(v, f);
                    norm([v[0] - k * f[0], v[1] - k * f[1], v[2] - k * f[2]]).unwrap_or(d)
                };
                [w(ortho(row(0), [1.0, 0.0, 0.0])), w(ortho(row(1), [0.0, 1.0, 0.0])), w(f)]
            }
        }
    }
}

// ---------------------------------------------------------------- solid items

/// A convex polygon of one colour.
pub const SOLID_POLY: u32 = 0;
/// A sphere disc lit per pixel.
pub const SOLID_SPHERE: u32 = 1;

/// One solid item in buffer pixels (Pins, Mesh ▸ Solid).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Solid {
    pub kind: u32,
    /// Its vertices in [`Solids::verts`]: `first .. first + n` (a sphere: its centre).
    pub first: u32,
    pub n: u32,
    /// A polygon's premultiplied colour; a sphere's straight colour and opacity.
    pub c: [f32; 4],
    /// A sphere's radius (buffer pixels).
    pub r: f32,
    /// A sphere's light in screen space (x right, y down, z into the screen), unit.
    pub l: [f32; 3],
    /// A sphere's Light, 1 / the flat field's Lambert term, Specular, Shininess.
    pub k: [f32; 4],
}

/// The solid items of a frame, back to front, and their vertices.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Solids {
    pub items: Vec<Solid>,
    pub verts: Vec<[f32; 2]>,
    /// The most vertices of one item (the GPU's record stride).
    pub max_n: usize,
}

impl Solids {
    /// Add a convex polygon (any winding; fewer than 3 vertices or no area: nothing).
    fn poly(&mut self, pts: &[[f32; 2]], c: [f32; 4]) {
        let n = pts.len();
        if n < 3 || c[3].is_nan() || c[3] <= 0.0 || pts.iter().flatten().any(|v| !v.is_finite()) {
            return;
        }
        let area: f32 = (0..n).map(|i| pts[i][0] * pts[(i + 1) % n][1] - pts[(i + 1) % n][0] * pts[i][1]).sum();
        if area.is_nan() || area.abs() <= 1e-6 {
            return;
        }
        let first = self.verts.len() as u32;
        if area < 0.0 {
            self.verts.extend(pts.iter().rev());
        } else {
            self.verts.extend_from_slice(pts);
        }
        self.max_n = self.max_n.max(n);
        self.items.push(Solid { kind: SOLID_POLY, first, n: n as u32, c, r: 0.0, l: [0.0; 3], k: [0.0; 4] });
    }
}

/// The float bounds of solid `it` (as `sim::sprite_bbox`).
pub fn solid_bbox(it: &Solid, verts: &[[f32; 2]]) -> Option<[f32; 4]> {
    let v = verts.get(it.first as usize..(it.first as usize).saturating_add(it.n as usize))?;
    if it.kind == SOLID_SPHERE {
        let c = v.first()?;
        let r = it.r.max(0.5) + 1.0;
        return Some([c[0] - r, c[1] - r, c[0] + r, c[1] + r]);
    }
    let mut b = [f32::INFINITY, f32::INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY];
    for q in v {
        b = [b[0].min(q[0]), b[1].min(q[1]), b[2].max(q[0]), b[3].max(q[1])];
    }
    Some([b[0] - 1.5, b[1] - 1.5, b[2] + 1.5, b[3] + 1.5])
}

/// Solid `it`'s premultiplied colour at pixel centre `(x, y)` (`pf_raster`'s order of operations).
pub fn solid_shade(it: &Solid, verts: &[[f32; 2]], x: f32, y: f32) -> Option<Px> {
    let v = verts.get(it.first as usize..(it.first as usize).saturating_add(it.n as usize))?;
    if it.kind == SOLID_SPHERE {
        let c = v.first()?;
        let r = it.r.max(0.5);
        let (dx, dy) = (x - c[0], y - c[1]);
        let cov = (r - (dx * dx + dy * dy).sqrt() + 0.5).clamp(0.0, 1.0);
        if cov <= 0.0 {
            return None;
        }
        let (nx, ny) = (dx / r, dy / r);
        let nz = -(1.0 - nx * nx - ny * ny).max(0.0).sqrt();
        let ndl = (nx * it.l[0] + ny * it.l[1] + nz * it.l[2]).max(0.0);
        let shade = 1.0 - it.k[0] + it.k[0] * ndl * it.k[1];
        // Blinn: the half vector of the light and the view (0, 0, −1).
        let (hx, hy, hz) = (it.l[0], it.l[1], it.l[2] - 1.0);
        let hl = (hx * hx + hy * hy + hz * hz).sqrt().max(1e-6);
        let ndh = ((nx * hx + ny * hy + nz * hz) / hl).max(0.0);
        let sp = if it.k[2] > 0.0 && ndh > 0.0 { it.k[2] * ndh.powf(it.k[3]) } else { 0.0 };
        let a = cov * it.c[3];
        if a <= 1e-6 {
            return None;
        }
        return Some([(it.c[0] * shade + sp) * a, (it.c[1] * shade + sp) * a, (it.c[2] * shade + sp) * a, a]);
    }
    let n = v.len();
    let mut md = f32::INFINITY;
    for i in 0..n {
        let a = v[i];
        let b = v[(i + 1) % n];
        let (ex, ey) = (b[0] - a[0], b[1] - a[1]);
        let l = (ex * ex + ey * ey).sqrt().max(1e-6);
        md = md.min((ex * (y - a[1]) - ey * (x - a[0])) / l);
    }
    // Coverage reaches half a pixel past the edge so abutting faces leave no seams.
    let cov = (md + 1.0).clamp(0.0, 1.0);
    if cov <= 0.0 {
        return None;
    }
    Some([it.c[0] * cov, it.c[1] * cov, it.c[2] * cov, it.c[3] * cov])
}

/// Draw solids over a transparent `w` × `h` frame (back to front, Over).
pub fn draw_solids(w: u32, h: u32, so: &Solids) -> Image {
    let mut img = Image::new(w, h);
    crate::sim::raster(&mut img, &so.items, |it| solid_bbox(it, &so.verts), |it, x, y| solid_shade(it, &so.verts, x, y), Acc::Over);
    img
}

/// The convex hull of `pts` (monotone chain; collinear points dropped).
fn hull(mut pts: Vec<[f64; 2]>) -> Vec<[f64; 2]> {
    pts.retain(|p| p[0].is_finite() && p[1].is_finite());
    pts.sort_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
    pts.dedup();
    if pts.len() < 3 {
        return pts;
    }
    let turn = |o: [f64; 2], a: [f64; 2], b: [f64; 2]| (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
    let chain = |it: &mut dyn Iterator<Item = &[f64; 2]>| {
        let mut c: Vec<[f64; 2]> = vec![];
        for p in it {
            while c.len() >= 2 && turn(c[c.len() - 2], c[c.len() - 1], *p) <= 0.0 {
                c.pop();
            }
            c.push(*p);
        }
        c.pop();
        c
    };
    let mut lower = chain(&mut pts.iter());
    lower.extend(chain(&mut pts.iter().rev()));
    lower
}

// ---------------------------------------------------------------- the plan

/// What a frame draws: the items, their glow and how they meet the layer.
#[derive(Clone, Debug)]
pub struct Plan {
    /// Lines and points (empty for a solid frame; its `post` is always the frame's).
    pub sprites: SpritePlan,
    /// Pins and Mesh ▸ Solid.
    pub solids: Option<Solids>,
    pub glow: Option<rg::Plan>,
    /// The vertices' lifts (layer pixels), row-major.
    pub lifts: Vec<f64>,
}

/// Radiant Glow's plan for the items' glow (Whole Layer, no pad); `None` at Glow 0.
pub fn glow_plan(s: &Settings, curve: u32, scale: f64, w: u32, h: u32) -> Option<rg::Plan> {
    if s.glow <= 0.0 {
        return None;
    }
    let mut pr = Params::default();
    for spec in rg::specs() {
        for ps in spec.params {
            pr.values.insert(ps.id.to_string(), ps.default);
        }
    }
    pr.values.insert("amount".into(), num(100.0));
    pr.values.insert("exposure".into(), num(s.glow.log2()));
    pr.values.insert("radius".into(), num(s.glow_radius));
    pr.values.insert("advanced/source".into(), Value::Enum(rg::SOURCE_WHOLE));
    pr.values.insert("advanced/padEdges".into(), Value::Enum(1));
    let pl = rg::plan_from(&pr, curve, scale, w, h);
    (pl.gain > 0.0).then_some(pl)
}

/// The lighting of a frame: the light (lighting frame, Y up), Light, Specular,
/// Shininess.
struct Light {
    l: [f64; 3],
    light: f64,
    specular: f64,
    shininess: f64,
}

impl Light {
    fn new(s: &Settings) -> Light {
        let la = s.light_angle.to_radians();
        let (le_s, le_c) = LIGHT_ELEVATION.to_radians().sin_cos();
        Light { l: [la.sin() * le_c, le_s, -la.cos() * le_c], light: s.light, specular: s.specular, shininess: s.shininess }
    }

    /// Blinn's specular term for unit normal `n` and unit view vector `v` (lighting frame).
    fn spec(&self, n: [f64; 3], v: [f64; 3]) -> f64 {
        if self.specular <= 0.0 {
            return 0.0;
        }
        let Some(h) = norm([self.l[0] + v[0], self.l[1] + v[1], self.l[2] + v[2]]) else { return 0.0 };
        let v = self.specular * dot(n, h).max(0.0).powf(self.shininess);
        if v.is_finite() { v } else { 0.0 }
    }

    /// The colour of a face of straight colour `rgb` and unit normal `n` (world), seen from `eye`
    /// at world point `at`: Lambert (normalised so a flat field keeps its colour) + specular.
    fn face(&self, rgb: [f32; 3], n: [f64; 3], at: [f64; 3], eye: [f64; 3]) -> [f32; 3] {
        let (n, v) = (up(n), norm(up(sub3(eye, at))).unwrap_or([0.0, 1.0, 0.0]));
        let k = if self.light > 0.0 {
            let ndl = dot(n, self.l);
            let ndl = if ndl.is_finite() { ndl.max(0.0) } else { 0.0 };
            1.0 - self.light + self.light * ndl / self.l[1]
        } else {
            1.0
        };
        let sp = self.spec(n, v);
        [(f64::from(rgb[0]) * k + sp) as f32, (f64::from(rgb[1]) * k + sp) as f32, (f64::from(rgb[2]) * k + sp) as f32]
    }
}

/// The lit colour of a face of straight colour `rgb` and unit world normal `n` at
/// world point `at`, seen from `eye` (the solids' rule).
pub fn face_colour(s: &Settings, rgb: [f32; 3], n: [f64; 3], at: [f64; 3], eye: [f64; 3]) -> [f32; 3] {
    Light::new(s).face(rgb, n, at, eye)
}

/// The unit world direction towards the light (world Y points down).
pub fn light_dir(s: &Settings) -> [f64; 3] {
    up(Light::new(s).l)
}

/// What the solid builders share.
struct Scene<'a> {
    s: &'a Settings,
    view: View,
    ls: [f64; 2],
    lifts: &'a [f64],
    ground: &'a [f64],
    base: &'a [([f32; 3], f32)],
    light: Light,
    zmin: f64,
    zspan: f64,
    scale: f64,
    offset: [f64; 2],
}

impl Scene<'_> {
    /// Depth Fade's opacity factor at ground depth `key`.
    fn fade(&self, key: f64) -> f32 {
        let f = if self.zspan > 1e-9 { ((key - self.zmin) / self.zspan).clamp(0.0, 1.0) } else { 0.0 };
        (1.0 - self.s.depth_fade * f) as f32
    }

    /// The buffer pixel of world point `p`.
    fn proj(&self, p: [f64; 3]) -> Option<[f32; 2]> {
        self.view.project(p).map(|(q, _)| [(q[0] * self.scale + self.offset[0]) as f32, (q[1] * self.scale + self.offset[1]) as f32])
    }

    fn world(&self, k: usize) -> [f64; 3] {
        vertex(k % self.s.cols, k / self.s.cols, self.s.cols, self.s.rows, self.ls, self.lifts[k])
    }
}

/// The frame's plan for a buffer of geometry `b`: heights, camera, items sorted back to front,
/// glow and background. Pure: the same inputs give the same plan.
pub fn plan(s: &Settings, inp: &Inputs, ctx: &EffectCtx, b: Geo) -> Plan {
    let ls = [ctx.layer_size[0].max(0.0), ctx.layer_size[1].max(0.0)];
    let (cols, rows) = (s.cols, s.rows);
    let n = cols * rows;
    let (h, own) = mapped(s, inp, ls);
    let lifts = lifts_of(s, &h, ctx.time);
    let view = View::new(ctx, s, ls);
    let scale = if b.scale.is_finite() && b.scale > 0.0 { b.scale } else { 1.0 };
    // Ground depth of every vertex (sort key and fog), and its range.
    let ground: Vec<f64> = (0..n).into_par_iter().map(|k| view.depth(vertex(k % cols, k / cols, cols, rows, ls, 0.0))).collect();
    let (zmin, zmax) = ground.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, c), z| (a.min(*z), c.max(*z)));
    let zspan = zmax - zmin;
    // Per-vertex straight colour and opacity.
    let base: Vec<([f32; 3], f32)> = (0..n)
        .into_par_iter()
        .map(|k| match s.colour {
            COLOUR_SOURCE => {
                let (c, a) = unpremul(own.as_ref().map_or([0.0; 4], |g| g[k]));
                (c, a.clamp(0.0, 1.0))
            }
            COLOUR_GRADIENT => {
                let f = h[k].clamp(0.0, 1.0);
                ([s.low[0] + (s.high[0] - s.low[0]) * f, s.low[1] + (s.high[1] - s.low[1]) * f, s.low[2] + (s.high[2] - s.low[2]) * f], 1.0)
            }
            _ => (s.solid, 1.0),
        })
        .collect();
    let post = match s.background {
        BG_SOURCE => Post::Combine(0),
        BG_BLACK => Post::OverBlack,
        _ => Post::Replace,
    };
    let glow = glow_plan(s, rg::curve(ctx), scale, b.w.max(1), b.h.max(1));
    let sc = Scene { s, view, ls, lifts: &lifts, ground: &ground, base: &base, light: Light::new(s), zmin, zspan, scale, offset: b.offset };
    if s.solid() {
        let solids = if s.mode == MODE_PINS { pins(&sc) } else { mesh(&sc) };
        let sprites = SpritePlan { sprites: vec![], tints: vec![], acc: Acc::Over, post };
        return Plan { sprites, solids: Some(solids), glow, lifts };
    }
    // Projected vertices (buffer pixels) and their depth.
    let proj: Vec<Option<([f64; 2], f64)>> = (0..n)
        .into_par_iter()
        .map(|k| view.project(vertex(k % cols, k / cols, cols, rows, ls, lifts[k])).map(|(q, z)| ([q[0] * scale + b.offset[0], q[1] * scale + b.offset[1]], z)))
        .collect();
    // Per-vertex colour × shade (from the height field's normal), and opacity.
    let (dx, dz) = (ls[0] / (cols - 1).max(1) as f64, ls[1] / (rows - 1).max(1) as f64);
    let l = sc.light.l;
    let eye = view.eye();
    let colours: Vec<[f32; 4]> = (0..n)
        .into_par_iter()
        .map(|k| {
            let (i, j) = (k % cols, k / cols);
            let (rgb, a) = base[k];
            let li = |ii: usize, jj: usize| lifts[jj * cols + ii];
            let (i0, i1, j0, j1) = (i.saturating_sub(1), (i + 1).min(cols - 1), j.saturating_sub(1), (j + 1).min(rows - 1));
            let normal = || {
                let gx = (li(i1, j) - li(i0, j)) / (dx * (i1 - i0).max(1) as f64);
                let gz = (li(i, j1) - li(i, j0)) / (dz * (j1 - j0).max(1) as f64);
                [-gx, 1.0, -gz]
            };
            let shade = if s.light > 0.0 {
                let nrm = normal();
                let len = dot(nrm, nrm).sqrt();
                let ndl = if len > 0.0 { dot(nrm, l) / len } else { l[1] };
                let ndl = if ndl.is_finite() { ndl.max(0.0) } else { 0.0 };
                (1.0 - s.light + s.light * ndl / l[1]) as f32
            } else {
                1.0
            };
            // Specular (0: the earlier colours, bit for bit).
            let sp = if s.specular > 0.0 {
                match (norm(normal()), norm(up(sub3(eye, sc.world(k))))) {
                    (Some(nn), Some(v)) => sc.light.spec(nn, v) as f32,
                    _ => 0.0,
                }
            } else {
                0.0
            };
            [rgb[0] * shade + sp, rgb[1] * shade + sp, rgb[2] * shade + sp, a]
        })
        .collect();
    // Items by index: points are vertices; lines are the horizontal edges `(k, k + 1)` first, then
    // the vertical ones `(k, k + cols)`.
    let n_h = rows * (cols - 1);
    let ends = |idx: usize| -> (usize, usize) {
        if s.mode == MODE_POINTS {
            (idx, idx)
        } else if idx < n_h {
            let (i, j) = (idx % (cols - 1), idx / (cols - 1));
            (j * cols + i, j * cols + i + 1)
        } else {
            let e = idx - n_h;
            (e, e + cols)
        }
    };
    let ids: Vec<usize> = match (s.mode, s.edges()) {
        (MODE_POINTS, _) => (0..n).collect(),
        (_, LINES_H) => (0..n_h).collect(),
        (_, LINES_V) => (n_h..n_h + cols * (rows - 1)).collect(),
        _ => (0..n_h + cols * (rows - 1)).collect(),
    };
    // Back to front: the farthest ground depth first, ties by index (the keys only: small to sort).
    let mut order: Vec<(f64, u32)> = ids
        .into_par_iter()
        .map(|idx| {
            let (a, c) = ends(idx);
            ((ground[a] + ground[c]) * 0.5, idx as u32)
        })
        .collect();
    order.par_sort_unstable_by(|a, c| c.0.total_cmp(&a.0).then(a.1.cmp(&c.1)));
    let sprites: Vec<Sprite> = order
        .into_par_iter()
        .filter_map(|(key, idx)| {
            let (a, c) = ends(idx as usize);
            let ((qa, za), (qb, zb)) = (proj[a]?, proj[c]?);
            let (size, shape) = match s.mode {
                MODE_POINTS => (s.point_size, Shape::Disc),
                _ => (s.line_width, Shape::Line { dx: (qb[0] - qa[0]) as f32, dy: (qb[1] - qa[1]) as f32 }),
            };
            let r = (size * 0.5 * scale * view.persp((za + zb) * 0.5)) as f32;
            let (ca, cb) = (colours[a], colours[c]);
            let op = (ca[3] + cb[3]) * 0.5 * sc.fade(key);
            if r.is_nan() || r <= 0.0 || op.is_nan() || op <= 0.0 {
                return None;
            }
            let col = [(ca[0] + cb[0]) * 0.5, (ca[1] + cb[1]) * 0.5, (ca[2] + cb[2]) * 0.5, op];
            Some(Sprite { x: qa[0] as f32, y: qa[1] as f32, r, c: col, shape, rot: 0.0 })
        })
        .collect();
    let sprites = SpritePlan { sprites, tints: vec![], acc: Acc::Over, post };
    Plan { sprites, solids: None, glow, lifts }
}

/// A premultiplied colour from straight `rgb` and opacity `a`.
fn premul(rgb: [f32; 3], a: f32) -> [f32; 4] {
    [rgb[0] * a, rgb[1] * a, rgb[2] * a, a]
}

/// Pins: per vertex a box (its faces towards the eye), a cylinder (its side band,
/// then the cap the eye sees) or a lit sphere, from the ground plane to the lift (a sphere rests
/// on it); pins back to front by their ground depth, ties by index.
fn pins(sc: &Scene) -> Solids {
    let s = sc.s;
    let (cols, rows) = (s.cols, s.rows);
    let spacing = (sc.ls[0] / (cols - 1).max(1) as f64).min(sc.ls[1] / (rows - 1).max(1) as f64);
    let a = s.pin_size * spacing * 0.5;
    let eye = sc.view.eye();
    let axes = sc.view.basis();
    // The sphere's light in screen space.
    let lw = up(sc.light.l);
    let l_screen = norm([dot(lw, axes[0]), dot(lw, axes[1]), dot(lw, axes[2])]).unwrap_or([0.0, -1.0, 0.0]);
    let mut order: Vec<(f64, u32)> = (0..cols * rows).map(|k| (sc.ground[k], k as u32)).collect();
    order.par_sort_unstable_by(|x, y| y.0.total_cmp(&x.0).then(x.1.cmp(&y.1)));
    let per: Vec<Solids> = order
        .par_iter()
        .map(|&(key, k)| {
            let k = k as usize;
            let mut out = Solids::default();
            let (rgb, op) = sc.base[k];
            let op = op * sc.fade(key);
            if a.is_nan() || a <= 0.0 || op.is_nan() || op <= 0.0 {
                return out;
            }
            let g = vertex(k % cols, k / cols, cols, rows, sc.ls, 0.0);
            let (x, z) = (g[0], g[2]);
            let lift = sc.lifts[k];
            let (top, bottom) = ((-lift).min(0.0), (-lift).max(0.0));
            match s.pin_shape {
                PIN_SPHERE => {
                    let c = [x, -lift - a, z];
                    let r_ax = axes[0];
                    let (Some(q), Some(e)) = (sc.proj(c), sc.proj([c[0] + r_ax[0] * a, c[1] + r_ax[1] * a, c[2] + r_ax[2] * a])) else { return out };
                    let r = ((e[0] - q[0]).powi(2) + (e[1] - q[1]).powi(2)).sqrt();
                    if !(r.is_finite() && r > 0.0) {
                        return out;
                    }
                    out.verts.push(q);
                    out.max_n = 1;
                    out.items.push(Solid {
                        kind: SOLID_SPHERE,
                        first: 0,
                        n: 1,
                        c: [rgb[0], rgb[1], rgb[2], op],
                        r,
                        l: [l_screen[0] as f32, l_screen[1] as f32, l_screen[2] as f32],
                        k: [sc.light.light as f32, (1.0 / sc.light.l[1]) as f32, sc.light.specular as f32, sc.light.shininess as f32],
                    });
                }
                PIN_CYLINDER => {
                    let ring = |yy: f64| -> Option<Vec<[f32; 2]>> {
                        (0..CIRCLE)
                            .map(|m| {
                                let t = m as f64 * std::f64::consts::TAU / CIRCLE as f64;
                                sc.proj([x + a * t.cos(), yy, z + a * t.sin()])
                            })
                            .collect()
                    };
                    let (Some(lo), Some(hi)) = (ring(bottom), ring(top)) else { return out };
                    // The side band: the outline of both circles, lit from the eye's side.
                    let side: Vec<[f32; 2]> =
                        hull(lo.iter().chain(&hi).map(|q| [f64::from(q[0]), f64::from(q[1])]).collect()).iter().map(|q| [q[0] as f32, q[1] as f32]).collect();
                    let n_side = norm([eye[0] - x, 0.0, eye[2] - z]).unwrap_or([0.0, 0.0, 1.0]);
                    let mid = [x + n_side[0] * a, (top + bottom) * 0.5, z + n_side[2] * a];
                    out.poly(&side, premul(sc.light.face(rgb, n_side, mid, eye), op));
                    let cap = if eye[1] < top {
                        Some((&hi, [0.0, -1.0, 0.0], top))
                    } else if eye[1] > bottom {
                        Some((&lo, [0.0, 1.0, 0.0], bottom))
                    } else {
                        None
                    };
                    if let Some((pts, nrm, yy)) = cap {
                        out.poly(pts, premul(sc.light.face(rgb, nrm, [x, yy, z], eye), op));
                    }
                }
                _ => {
                    // Box: the faces whose outward normal points at the eye (at most three).
                    let faces: [([f64; 3], [[f64; 3]; 4]); 6] = [
                        ([0.0, -1.0, 0.0], [[x - a, top, z - a], [x + a, top, z - a], [x + a, top, z + a], [x - a, top, z + a]]),
                        ([0.0, 1.0, 0.0], [[x - a, bottom, z - a], [x + a, bottom, z - a], [x + a, bottom, z + a], [x - a, bottom, z + a]]),
                        ([1.0, 0.0, 0.0], [[x + a, top, z - a], [x + a, top, z + a], [x + a, bottom, z + a], [x + a, bottom, z - a]]),
                        ([-1.0, 0.0, 0.0], [[x - a, top, z - a], [x - a, top, z + a], [x - a, bottom, z + a], [x - a, bottom, z - a]]),
                        ([0.0, 0.0, 1.0], [[x - a, top, z + a], [x + a, top, z + a], [x + a, bottom, z + a], [x - a, bottom, z + a]]),
                        ([0.0, 0.0, -1.0], [[x - a, top, z - a], [x + a, top, z - a], [x + a, bottom, z - a], [x - a, bottom, z - a]]),
                    ];
                    for (nrm, quad) in faces {
                        let c = [(quad[0][0] + quad[2][0]) * 0.5, (quad[0][1] + quad[2][1]) * 0.5, (quad[0][2] + quad[2][2]) * 0.5];
                        if dot(nrm, sub3(eye, c)) <= 0.0 {
                            continue;
                        }
                        let Some(qs) = quad.iter().map(|p| sc.proj(*p)).collect::<Option<Vec<_>>>() else { continue };
                        out.poly(&qs, premul(sc.light.face(rgb, nrm, c, eye), op));
                    }
                }
            }
            out
        })
        .collect();
    concat(per)
}

/// The solids of several parts, in order.
fn concat(parts: Vec<Solids>) -> Solids {
    let mut out = Solids { items: Vec::with_capacity(parts.iter().map(|p| p.items.len()).sum()), ..Default::default() };
    for p in parts {
        let off = out.verts.len() as u32;
        out.verts.extend(p.verts);
        out.items.extend(p.items.into_iter().map(|it| Solid { first: it.first + off, ..it }));
        out.max_n = out.max_n.max(p.max_n);
    }
    out
}

/// Mesh ▸ Solid: two triangles per cell (`(i, j) (i+1, j) (i+1, j+1)` and
/// `(i, j) (i+1, j+1) (i, j+1)`), lit by their face normal (turned towards the eye), back to front
/// by their vertices' mean ground depth, ties by index.
fn mesh(sc: &Scene) -> Solids {
    let (cols, rows) = (sc.s.cols, sc.s.rows);
    let eye = sc.view.eye();
    let tri = |idx: usize| -> [usize; 3] {
        let (cell, t) = (idx / 2, idx % 2);
        let (i, j) = (cell % (cols - 1), cell / (cols - 1));
        let k = j * cols + i;
        if t == 0 { [k, k + 1, k + cols + 1] } else { [k, k + cols + 1, k + cols] }
    };
    let n_tri = 2 * (cols - 1) * (rows - 1);
    let mut order: Vec<(f64, u32)> = (0..n_tri)
        .into_par_iter()
        .map(|idx| {
            let v = tri(idx);
            ((sc.ground[v[0]] + sc.ground[v[1]] + sc.ground[v[2]]) / 3.0, idx as u32)
        })
        .collect();
    order.par_sort_unstable_by(|x, y| y.0.total_cmp(&x.0).then(x.1.cmp(&y.1)));
    let proj: Vec<Option<[f32; 2]>> = (0..cols * rows).into_par_iter().map(|k| sc.proj(sc.world(k))).collect();
    let items: Vec<Option<([[f32; 2]; 3], [f32; 4])>> = order
        .par_iter()
        .map(|&(key, idx)| {
            let v = tri(idx as usize);
            let q = [proj[v[0]]?, proj[v[1]]?, proj[v[2]]?];
            let (p0, p1, p2) = (sc.world(v[0]), sc.world(v[1]), sc.world(v[2]));
            let mut nrm = norm(cross3(sub3(p1, p0), sub3(p2, p0)))?;
            let c = [(p0[0] + p1[0] + p2[0]) / 3.0, (p0[1] + p1[1] + p2[1]) / 3.0, (p0[2] + p1[2] + p2[2]) / 3.0];
            if dot(nrm, sub3(eye, c)) < 0.0 {
                nrm = [-nrm[0], -nrm[1], -nrm[2]];
            }
            let (b0, b1, b2) = (sc.base[v[0]], sc.base[v[1]], sc.base[v[2]]);
            let rgb: [f32; 3] = std::array::from_fn(|i| (b0.0[i] + b1.0[i] + b2.0[i]) / 3.0);
            let op = (b0.1 + b1.1 + b2.1) / 3.0 * sc.fade(key);
            (op > 0.0).then(|| (q, premul(sc.light.face(rgb, nrm, c, eye), op)))
        })
        .collect();
    let mut out = Solids { items: Vec::with_capacity(items.len()), verts: Vec::with_capacity(items.len() * 3), max_n: 3 };
    for (q, c) in items.into_iter().flatten() {
        out.poly(&q, c);
    }
    out
}

/// The plan of a frame on the CPU: the grids from `b`'s pixels and the other layer, the sound,
/// the depth map.
pub fn cpu_plan(ctx: &EffectCtx, b: &Buf) -> Plan {
    let s = Settings::new(ctx);
    let layer = layer_grid(ctx, &s, Geo::of(b));
    let own = s.needs_own(layer.is_some()).then(|| grid(&b.img, s.cols, s.rows));
    let inp = Inputs { own, layer, audio: audio_rows(ctx, &s) };

    plan(&s, &inp, ctx, Geo::of(b))
}

/// Draw a plan over `b` (the CPU twin of the GPU's item pass, glow and post).
pub fn draw(plan: &Plan, b: Buf) -> Buf {
    let mut fx = match &plan.solids {
        Some(so) => draw_solids(b.img.width, b.img.height, so),
        None => crate::sim::splat(b.img.width, b.img.height, &plan.sprites.sprites, plan.sprites.acc),
    };
    if let Some(gl) = &plan.glow {
        fx = rg::glow_image(gl, &fx, None);
    }
    plan.sprites.finish_with(b, fx)
}

fn render(ctx: &EffectCtx, b: Buf) -> Buf {
    if b.img.is_empty() {
        return b;
    }
    let plan = cpu_plan(ctx, &b);
    draw(&plan, b)
}
