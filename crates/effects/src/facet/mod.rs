//! Facet Trace (`ec.stylize.facettrace`): footage as animated low-poly
//! **Triangles** or **Crystals** (Voronoi cells), each filled with its average colour (or the
//! centroid's, a gradient, or the nearest palette colour), with optional fake 3D shading, strokes
//! and vertex points, Evolution / Jitter and a Hold for the on-2s look.
//!
//! - [`plan`]: the ¼-resolution integer luma, the points, the Delaunay triangulation
//!   ([`delaunay`]) and the per-cell data, one plan for the CPU and the GPU path, cached.
//! - [`cells`]: the per-pixel stages (cell ids, fixed-point sums, resolve, draw): the CPU render
//!   and the oracle of the GPU kernels (`effectcraft-gpu` `fx_sig/facet.rs`).
//!
//! **Time.** The output depends on time only through Evolution / Jitter (points move with the
//! hold time) and Hold: with Hold N > 1 a frame renders the layer at its hold frame (the first
//! of its group of N, [`EffectHost::self_at`] with the effects before this one), so N frames show
//! one picture and share one plan. Everything is a function of the time: any frame order gives
//! the same frames.
//!
//! The **Contours** style ([`contours`]), Build / Extrude / Shatter-out
//! ([`animate`]) and Stable points ([`stable`]).
//!
//! [`EffectHost::self_at`]: crate::EffectHost::self_at

pub mod animate;
pub mod cells;
pub mod contours;
pub mod delaunay;
pub mod plan;
pub mod stable;

use effectcraft_keyframe::Value;
use effectcraft_project::ParamUi;
use effectcraft_raster::Px;

use crate::{Buf, EffectCtx, EffectSpec, num, p, popup, slider};

pub const ID: &str = "ec.stylize.facettrace";

// Popups: append-only from the first release (`facet_popups_are_append_only`); an earlier version appended
// "Contours" to STYLES.
pub const STYLES: [&str; 3] = ["Triangles", "Crystals", "Contours"];
pub const FILLS: [&str; 4] = ["Average", "Centroid", "Gradient", "Palette"];
pub const STROKE_COLOURS: [&str; 2] = ["Source", "Solid"];

pub const STYLE_TRIANGLES: u32 = 0;
pub const STYLE_CRYSTALS: u32 = 1;
pub const STYLE_CONTOURS: u32 = 2;
pub const FILL_AVERAGE: u32 = 0;
pub const FILL_CENTROID: u32 = 1;
pub const FILL_GRADIENT: u32 = 2;
pub const FILL_PALETTE: u32 = 3;

/// Palette colours at most.
pub const MAX_PALETTE: usize = 6;
/// The largest buffer side the GPU path takes (its edge functions and distances stay inside
/// `i32`); larger buffers render on the CPU.
pub const GPU_MAX_SIDE: u32 = 8192;

const PALETTE_DEFAULT: [[f64; 3]; MAX_PALETTE] =
    [[0.10, 0.12, 0.20], [0.85, 0.30, 0.25], [0.95, 0.75, 0.30], [0.30, 0.60, 0.70], [0.92, 0.90, 0.85], [0.35, 0.25, 0.45]];

fn colour(c: [f64; 3]) -> Value {
    Value::Color([c[0], c[1], c[2], 1.0])
}

pub fn specs() -> Vec<EffectSpec> {
    let mut params = vec![
        p("style", "Style", Value::Enum(0), popup(&STYLES)),
        p("detail", "Detail (points / MP)", num(1500.0), slider(10.0, 50_000.0, 50.0, 10_000.0, 0)),
        p("edgeFocus", "Edge Focus", num(60.0), slider(0.0, 100.0, 0.0, 100.0, 1)),
        p("importanceLayer", "Importance Layer", Value::Layer(None), ParamUi::Layer),
        p("fill", "Fill", Value::Enum(0), popup(&FILLS)),
        p("fillOpacity", "Fill Opacity (%)", num(100.0), slider(0.0, 100.0, 0.0, 100.0, 1)),
        p("palette/colours", "Colours", num(4.0), slider(2.0, MAX_PALETTE as f64, 2.0, MAX_PALETTE as f64, 0)),
    ];
    let names = ["Colour 1", "Colour 2", "Colour 3", "Colour 4", "Colour 5", "Colour 6"];
    let ids = ["palette/colour1", "palette/colour2", "palette/colour3", "palette/colour4", "palette/colour5", "palette/colour6"];
    for i in 0..MAX_PALETTE {
        params.push(p(ids[i], names[i], colour(PALETTE_DEFAULT[i]), ParamUi::Color));
    }
    params.extend([
        p("shading", "Shading", num(0.0), slider(0.0, 100.0, 0.0, 100.0, 1)),
        p("lightAngle", "Light Angle", num(135.0), ParamUi::Angle),
        p("stroke/width", "Stroke (px)", num(0.0), slider(0.0, 100.0, 0.0, 10.0, 2)),
        p("stroke/colourMode", "Stroke Colour", Value::Enum(1), popup(&STROKE_COLOURS)),
        p("stroke/colour", "Solid Colour", Value::Color([0.05, 0.05, 0.06, 1.0]), ParamUi::Color),
        p("stroke/points", "Points (px)", num(0.0), slider(0.0, 100.0, 0.0, 12.0, 2)),
        p("motion/evolution", "Evolution (Hz)", num(0.0), slider(0.0, 60.0, 0.0, 10.0, 2)),
        p("motion/jitter", "Jitter (px)", num(0.0), slider(0.0, 500.0, 0.0, 30.0, 1)),
        p("motion/hold", "Hold (frames)", num(1.0), slider(1.0, 60.0, 1.0, 8.0, 0)),
        p("motion/seed", "Seed", num(0.0), slider(0.0, 1_000_000.0, 0.0, 1000.0, 0)),
        // Stable points, Contours, Build, Extrude, Shatter-out.
        p("motion/stablePoints", "Stable Points", Value::Bool(false), ParamUi::Checkbox),
        p("contours/mode", "Contour Mode", Value::Enum(0), popup(&contours::MODES)),
        p("contours/levels", "Levels", num(5.0), slider(2.0, 16.0, 2.0, 16.0, 0)),
        p("contours/smoothness", "Smoothness", num(50.0), slider(0.0, 100.0, 0.0, 100.0, 1)),
        p("build/order", "Build", Value::Enum(0), popup(&animate::BUILDS)),
        p("build/progress", "Build Progress (%)", num(100.0), slider(0.0, 100.0, 0.0, 100.0, 1)),
        p("build/softness", "Softness (%)", num(20.0), slider(0.0, 100.0, 0.0, 100.0, 1)),
        p("build/in", "Build In", Value::Enum(0), popup(&animate::BUILD_INS)),
        p("extrude/amount", "Extrude", num(0.0), slider(0.0, 100.0, 0.0, 100.0, 1)),
        p("extrude/sideLight", "Side Light (%)", num(45.0), slider(0.0, 100.0, 0.0, 100.0, 1)),
        p("shatter/progress", "Shatter (%)", num(0.0), slider(0.0, 100.0, 0.0, 100.0, 1)),
        p("shatter/centre", "Shatter Centre", Value::Vec2([0.5, 0.5]), ParamUi::Point),
        p("shatter/force", "Force (px/s)", num(400.0), slider(0.0, 10_000.0, 0.0, 2000.0, 0)),
        p("shatter/gravity", "Gravity (px/s²)", num(600.0), slider(-10_000.0, 10_000.0, -2000.0, 2000.0, 0)),
        p("shatter/spin", "Spin (°/s)", num(180.0), slider(0.0, 3600.0, 0.0, 720.0, 0)),
        p("mix", "Mix (%)", num(100.0), slider(0.0, 100.0, 0.0, 100.0, 1)),
    ]);
    vec![EffectSpec { id: ID, name: "Facet Trace", category: "Stylize", params, render, gpu: true, float: true }]
}

/// The per-frame settings (pixel sizes already in buffer pixels).
#[derive(Clone, Debug, PartialEq)]
pub struct Settings {
    pub style: u32,
    pub fill: u32,
    /// Straight rgb + 1.
    pub palette: Vec<[f32; 4]>,
    pub fill_opacity: f32,
    pub stroke_px: f32,
    /// Premultiplied; `None` = the source pixel.
    pub stroke_solid: Option<Px>,
    pub dot_px: f32,
    pub mix: f32,
    /// Frames per hold (≥ 1).
    pub hold: u32,
    pub plan: plan::PlanParams,
    /// Stable points (with Hold > 1).
    pub stable: bool,
    /// Build / Extrude / Shatter-out (inactive for Contours).
    pub anim: animate::Anim,
}

/// `v` % as 0..=1.
fn pct(v: f64) -> f64 {
    if v.is_finite() { (v / 100.0).clamp(0.0, 1.0) } else { 0.0 }
}

fn px(v: f64, scale: f64) -> f64 {
    if v.is_finite() { (v * scale).max(0.0) } else { 0.0 }
}

/// The hold frame's time for `hold` frames at `fps` (the first frame of its group).
pub fn hold_time(t: f64, fps: f64, hold: u32) -> f64 {
    if hold <= 1 || !t.is_finite() || fps <= 0.0 {
        return t;
    }
    let f = (t * fps + 1e-6).floor();
    let start = (f / f64::from(hold)).floor() * f64::from(hold);
    if start == f { t } else { start / fps }
}

impl Settings {
    /// The settings at `ctx` for a `w × h` buffer at `scale` (the matte isn't sampled here).
    pub fn of(ctx: &EffectCtx, w: u32, h: u32, scale: f64) -> Settings {
        let pr = ctx.params;
        let hold = pr.f("motion/hold").round().clamp(1.0, 600.0) as u32;
        let count = (pr.f("palette/colours").round() as i64).clamp(2, MAX_PALETTE as i64) as usize;
        let palette = (1..=count)
            .map(|i| {
                let c = pr.color(&format!("palette/colour{i}"));
                [c[0], c[1], c[2], 1.0]
            })
            .collect();
        let solid = pr.color("stroke/colour");
        let a = solid[3].clamp(0.0, 1.0);
        let scale = if scale.is_finite() && scale > 0.0 { scale } else { 1.0 };
        let hold_t = hold_time(ctx.time, ctx.fps(), hold);
        // Contours have no edges or points to stroke, no centroid pixel (Centroid
        // fills like Average) and no polygons to animate.
        let style = pr.e("style").min(STYLES.len() as u32 - 1);
        let contours = style == STYLE_CONTOURS;
        let fill = pr.e("fill").min(FILLS.len() as u32 - 1);
        let anim = if contours { animate::Anim::default() } else { anim_of(ctx, scale) };
        Settings {
            style,
            fill: if contours && fill == FILL_CENTROID { FILL_AVERAGE } else { fill },
            palette,
            fill_opacity: pct(pr.f("fillOpacity")) as f32,
            stroke_px: if contours { 0.0 } else { px(pr.f("stroke/width"), scale) as f32 },
            stroke_solid: (pr.e("stroke/colourMode") == 1).then_some([solid[0] * a, solid[1] * a, solid[2] * a, a]),
            dot_px: if contours { 0.0 } else { px(pr.f("stroke/points"), scale) as f32 },
            mix: pct(pr.f("mix")) as f32,
            hold,
            plan: plan::PlanParams {
                style: pr.e("style").min(STYLES.len() as u32 - 1),
                detail: pr.f("detail").clamp(0.0, 1e6),
                edge_focus: pct(pr.f("edgeFocus")),
                seed: crate::signal::seed(pr.f("motion/seed"), ctx.seed),
                jitter_px: px(pr.f("motion/jitter"), scale),
                evolution: pr.f("motion/evolution").clamp(0.0, 1000.0),
                hold_t,
                shading: pct(pr.f("shading")),
                light_angle: if pr.f("lightAngle").is_finite() { pr.f("lightAngle") } else { 0.0 },
                layer_area: f64::from(w) * f64::from(h) / (scale * scale),
                matte: None,
                levels: (pr.f("contours/levels").round() as i64).clamp(2, 16) as u32,
                contour_colour: pr.e("contours/mode") == contours::MODE_COLOUR,
                smoothness: pct(pr.f("contours/smoothness")),
            },
            stable: pr.b("motion/stablePoints"),
            anim,
        }
    }
}

/// The animation settings at `ctx` at preview `scale`, positions relative to the
/// layer's origin in buffer pixels ([`anim_in`] adds the buffer's offset).
fn anim_of(ctx: &EffectCtx, scale: f64) -> animate::Anim {
    let pr = ctx.params;
    let fin = |v: f64| if v.is_finite() { v } else { 0.0 };
    let c = pr.v2("shatter/centre");
    animate::Anim {
        build: pr.e("build/order").min(animate::BUILDS.len() as u32 - 1),
        progress: pct(pr.f("build/progress")),
        softness: pct(pr.f("build/softness")),
        build_in: pr.e("build/in").min(animate::BUILD_INS.len() as u32 - 1),
        extrude: pct(pr.f("extrude/amount")),
        side_light: pct(pr.f("extrude/sideLight")) as f32,
        shatter: pct(pr.f("shatter/progress")),
        centre: [fin(c[0]) * scale, fin(c[1]) * scale],
        force: fin(pr.f("shatter/force")).clamp(0.0, 1e5) * scale,
        gravity: fin(pr.f("shatter/gravity")).clamp(-1e5, 1e5) * scale,
        spin: fin(pr.f("shatter/spin")).clamp(0.0, 36_000.0),
        seed: crate::signal::seed(pr.f("motion/seed"), ctx.seed),
        layer_centre: [0.5 * fin(ctx.layer_size[0]) * scale, 0.5 * fin(ctx.layer_size[1]) * scale],
    }
}

/// `a` with its layer positions moved by the buffer's `offset`.
pub fn anim_in(a: &animate::Anim, offset: [f64; 2]) -> animate::Anim {
    let mut a = a.clone();
    a.centre = [a.centre[0] + offset[0], a.centre[1] + offset[1]];
    a.layer_centre = [a.layer_centre[0] + offset[0], a.layer_centre[1] + offset[1]];
    a
}

/// The frame's moved pieces, `None` when nothing moves.
pub fn frame_pieces(s: &Settings, g: &Geom, plan: &plan::Plan, l: &plan::Luma) -> Option<Vec<animate::Piece>> {
    s.anim.active().then(|| animate::pieces(plan, l, &anim_in(&s.anim, g.offset)))
}

/// The importance matte's alpha at each plan cell of `l` (the layer stretched over this layer),
/// `None` without one.
fn matte(ctx: &EffectCtx, g: &Geom, l: &plan::Luma) -> Option<Vec<f32>> {
    let m = ctx.layer_param("importanceLayer", false)?;
    matte_of(ctx, g, l, &m)
}

/// [`matte`] at comp time `comp_time` (Stable points' hold frame); the current
/// one when the host can't read a layer at another time.
fn matte_at(ctx: &EffectCtx, g: &Geom, l: &plan::Luma, comp_time: f64) -> Option<Vec<f32>> {
    let lid = ctx.params.get("importanceLayer")?.as_layer()?;
    let host = ctx.env.host?;
    let source = ctx.params.get(&crate::layer_source_id("importanceLayer")).map_or(0, Value::as_enum);
    match host.layer_param_at(lid, comp_time, source) {
        Some(m) => matte_of(ctx, g, l, &m),
        None => matte(ctx, g, l),
    }
}

/// The alpha of importance layer pixels `m` at each plan cell of `l`.
fn matte_of(ctx: &EffectCtx, g: &Geom, l: &plan::Luma, m: &crate::LayerPixels) -> Option<Vec<f32>> {
    if m.buf.img.is_empty() || ctx.layer_size[0] <= 0.0 || ctx.layer_size[1] <= 0.0 {
        return None;
    }
    let cell = f64::from(l.g);
    let scale = if g.scale > 0.0 { g.scale } else { 1.0 };
    Some(
        (0..l.w * l.h)
            .map(|i| {
                let (bx, by) = ((f64::from(i % l.w) + 0.5) * cell, (f64::from(i / l.w) + 0.5) * cell);
                let (lx, ly) = ((bx - g.offset[0]) / scale, (by - g.offset[1]) / scale);
                let (mx, my) = (lx / ctx.layer_size[0] * m.size[0], ly / ctx.layer_size[1] * m.size[1]);
                let (px, py) = (mx * m.buf.scale + m.buf.offset[0], my * m.buf.scale + m.buf.offset[1]);
                m.buf.img.get(px.floor() as i64, py.floor() as i64)[3]
            })
            .collect(),
    )
}

/// A buffer's geometry (size, offset, preview scale).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Geom {
    pub w: u32,
    pub h: u32,
    pub offset: [f64; 2],
    pub scale: f64,
}

impl Geom {
    pub fn of(buf: &Buf) -> Geom {
        Geom { w: buf.img.width, h: buf.img.height, offset: buf.offset, scale: buf.scale }
    }
}

/// The pixels a frame renders from: the hold frame's (Hold > 1, when the host has it at this
/// buffer's geometry), else the buffer's own (`None`).
pub fn held_source(ctx: &EffectCtx, s: &Settings, g: &Geom) -> Option<Buf> {
    // Stable points render every frame from its own source.
    if s.hold <= 1 || s.plan.hold_t == ctx.time || (s.stable && s.plan.style != STYLE_CONTOURS) {
        return None;
    }
    let held = ctx.env.host?.self_at(s.plan.hold_t, usize::MAX)?;
    (Geom::of(&held) == *g).then_some(held)
}

/// The plan of a frame from its luma (the matte sampled, the cache consulted).
pub fn frame_plan(ctx: &EffectCtx, s: &Settings, g: &Geom, l: &plan::Luma) -> std::sync::Arc<plan::Plan> {
    let mut pp = s.plan.clone();
    pp.matte = matte(ctx, g, l);
    // Stable points: the hold frame's points carried to this frame.
    if let Some((pts, spacing)) = stable::points_at(ctx, s, g, l.g, &pp) {
        return plan::plan_cached_with(l, g.w, g.h, &pp, Some((&pts, spacing)));
    }
    plan::plan_cached(l, g.w, g.h, &pp)
}

fn render(ctx: &EffectCtx, buf: Buf) -> Buf {
    if buf.img.is_empty() {
        return buf;
    }
    let s = Settings::of(ctx, buf.img.width, buf.img.height, buf.scale);
    let geom = Geom::of(&buf);
    let held = held_source(ctx, &s, &geom);
    let src = held.as_ref().unwrap_or(&buf);
    let l = plan::luma_of(&src.img, plan::grid(buf.scale));
    let plan = frame_plan(ctx, &s, &geom, &l);
    let pieces = frame_pieces(&s, &geom, &plan, &l);
    let img = cells::render_with(&plan, &s, &src.img, pieces.as_deref());
    Buf { img, ..buf }
}

#[cfg(test)]
#[path = "facet_tests.rs"]
mod tests;
