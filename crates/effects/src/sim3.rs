//! Simulation: Particle Playground and Surface Fibers.
//!
//! **Particle Playground** is a deterministic 2D particle system stepped from layer time 0 at
//! [`SPS`] steps per second through [`SimCache`] (seeking anywhere gives the same frame as
//! playing up to it). Producers: **Cannon** (a stream from a barrel with angle, radius, rate,
//! velocity and random spreads), **Grid** (particles placed on a grid at time 0) and **Layer
//! Exploder** (another layer broken into particles at time 0). Forces: **Gravity** (force,
//! random spread, direction), **Repel** (particles push each other apart within a radius),
//! **Wall** (a mask of the layer the particles bounce off) and the **Persistent Property
//! Mapper** (a map layer's red / green / blue drive particle properties at the particle's
//! position each step) and the **Ephemeral Property Mapper** (the same with an operator per
//! channel, holding for one step only). **Particle Exploder** bursts particles into smaller
//! ones. **Layer Map** draws each particle as a copy of another layer, at a time set by its Time
//! Offset Type. Every producer / force / mapper has an **Affects** group (particles from which
//! producer, a selection map, characters, age with feather). The Options' cannon / grid text
//! turns particles into characters (the built-in stroke font). Map layers are read at the frame
//! being rendered (their pixels are part of the cache key). Particles replace the layer's own
//! pixels, as in After Effects.
//!
//! **Surface Fibers** grows strands from the layer's opaque pixels (Density per 1 000 px²), each a
//! quadratic curve of Length that droops with Weight, optionally steered and scaled by a hairfall
//! map layer (luminance → length, horizontal/vertical gradient → lean), and shades them with a
//! Kajiya–Kay-style strand model (diffuse ∝ sin(tangent, light), specular from the half vector).

use effectcraft_keyframe::Value;
use effectcraft_project::ParamUi;
use effectcraft_raster::{Image, Px};
use rayon::prelude::*;

use crate::sim::{Acc, Post, Shape, Sprite, SpritePlan, Tint};
use crate::util::{hash1, unpremul};
use crate::{Buf, EffectCtx, EffectSpec, col, num, p, popup, slider};

fn spec(id: &'static str, name: &'static str, params: Vec<crate::ParamSpec>, render: crate::RenderFn) -> EffectSpec {
    EffectSpec { id, name, category: "Simulation", params, render, gpu: false, float: true }
}

// ---------------------------------------------------------------- Particle Playground

/// A map layer sampled in layer coordinates.
struct MapImg {
    img: Image,
    /// Layer point → pixel: (x · k₀ + o₀, y · k₁ + o₁).
    k: [f64; 2],
    o: [f64; 2],
}

impl MapImg {
    fn from(ctx: &EffectCtx, lp: crate::LayerPixels) -> MapImg {
        // Fit the map layer to this layer (stretch), like AE's layer maps.
        let (ls, os) = (ctx.layer_size, lp.size);
        let sx = if ls[0] > 0.0 { os[0] / ls[0] } else { 1.0 };
        let sy = if ls[1] > 0.0 { os[1] / ls[1] } else { 1.0 };
        MapImg { img: lp.buf.img, k: [lp.buf.scale * sx, lp.buf.scale * sy], o: lp.buf.offset }
    }
    fn at(&self, x: f32, y: f32) -> Px {
        let (c, a) = unpremul(self.img.sample_bilinear_clamped(x as f64 * self.k[0] + self.o[0], y as f64 * self.k[1] + self.o[1]));
        [c[0], c[1], c[2], a]
    }
}

/// Particle properties a Property Mapper channel can drive, in After Effects' order.
pub const MAP_TARGETS: [&str; 27] = [
    "None",
    "Red",
    "Green",
    "Blue",
    "Kinetic Friction",
    "Static Friction",
    "Angle",
    "Angular Velocity",
    "Torque",
    "Scale",
    "X Scale",
    "Y Scale",
    "X",
    "Y",
    "Gradient Velocity",
    "X Speed",
    "Y Speed",
    "Gradient Force",
    "X Force",
    "Y Force",
    "Opacity",
    "Mass",
    "Lifespan",
    "Character",
    "Font Size",
    "Time Offset",
    "Scale Speed",
];

/// Ephemeral Property Mapper operators.
pub const MAP_OPERATORS: [&str; 7] = ["Set", "Add", "Difference", "Subtract", "Multiply", "Min", "Max"];

/// Affects ▸ Particles From options.
pub const PARTICLES_FROM: [&str; 8] =
    ["All", "Cannon", "Grid", "Layer Exploder", "Particle Exploder", "Grid & Layer Exploder", "Cannon & Grid", "Cannon & Particle Exploder"];

/// Layer Map ▸ Time Offset Type options.
pub const TIME_OFFSET_TYPES: [&str; 4] = ["Relative", "Absolute", "Relative Random", "Absolute Random"];

// ---------------------------------------------------------------- Surface Fibers

fn cc_hair(ctx: &EffectCtx, b: Buf) -> Buf {
    let Some(mut plan) = hair_plan(ctx, &b) else { return b };
    plan.resolve(&b.img);
    plan.finish(b)
}

/// Surface Fibers's strands as line sprites (each coloured from its root, see [`Tint::Root`]);
/// `None` = no hair (the layer passes through).
pub(crate) fn hair_plan(ctx: &EffectCtx, b: &Buf) -> Option<SpritePlan> {
    let pr = ctx.params;
    let len = pr.f("length").max(0.0) as f32;
    let density = pr.f("density").max(0.0) as f32 / 100.0;
    if len <= 0.0 || density <= 0.0 {
        return None;
    }
    let thick = pr.f("thickness").max(0.05) as f32;
    let weight = pr.f("weight") as f32;
    let const_mass = pr.b("constantMass");
    let map = ctx.layer_param("hairfallMap/mapLayer", true).map(|lp| MapImg::from(ctx, lp));
    let map_strength = (pr.f("hairfallMap/mapStrength") / 100.0) as f32;
    let map_soft = pr.f("hairfallMap/mapSoftness").max(0.0) as f32;
    let noise = (pr.f("hairfallMap/addNoise") / 100.0) as f32;
    let hc = pr.color("hairColor/hairColor");
    let bright = (pr.f("hairColor/brightness") / 100.0) as f32;
    let opacity = (pr.f("hairColor/opacity") / 100.0) as f32;
    let inherit = (pr.f("hairColor/colorInheritance") / 100.0) as f32;
    let light_i = (pr.f("light/lightIntensity") / 100.0) as f32;
    let ld = (pr.f("light/lightDirection") as f32).to_radians();
    let light = [ld.sin(), -ld.cos()];
    let (amb, dif, spe) = ((pr.f("shading/ambient") / 100.0) as f32, (pr.f("shading/diffuse") / 100.0) as f32, (pr.f("shading/specular") / 100.0) as f32);
    let rough = (pr.f("shading/roughness") / 100.0).clamp(0.01, 1.0) as f32;
    let seed = ctx.seed ^ (pr.f("randomSeed") as u32).wrapping_mul(0x85eb_ca6b);
    let (lw, lh) = (ctx.layer_size[0] as f32, ctx.layer_size[1] as f32);
    // Roots: a jittered grid over the layer, density per 1 000 px².
    let count = ((lw * lh / 1000.0) * density * 10.0).min(200_000.0) as u32;
    let segs = 6u32;
    let strands: Vec<Vec<(Sprite, Tint)>> = (0..count)
        .into_par_iter()
        .map(|i| {
            let rx = hash1(i, 1, seed) * lw;
            let ry = hash1(i, 2, seed) * lh;
            let (bx, by) = b.to_px([rx as f64, ry as f64]);
            let mut l = len * (0.75 + 0.5 * hash1(i, 3, seed));
            // Lean: random, plus the map's local gradient (hairfall map).
            let mut lean = [(hash1(i, 4, seed) * 2.0 - 1.0) * 0.6, -1.0 + hash1(i, 5, seed) * 0.4];
            if let Some(m) = &map {
                let lum = |x: f32, y: f32| {
                    let c = m.at(x, y);
                    (0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]) * c[3]
                };
                let d = map_soft.max(1.0);
                let (gx, gy) = (lum(rx + d, ry) - lum(rx - d, ry), lum(rx, ry + d) - lum(rx, ry - d));
                l *= 1.0 - map_strength + map_strength * lum(rx, ry);
                lean = [lean[0] + gx * map_strength * 4.0, lean[1] + gy * map_strength * 4.0];
                if noise > 0.0 {
                    lean[0] += (hash1(i, 6, seed) * 2.0 - 1.0) * noise;
                }
            }
            let ll = (lean[0] * lean[0] + lean[1] * lean[1]).sqrt().max(1e-4);
            let dir = [lean[0] / ll, lean[1] / ll];
            // Droop: heavier (or thinner with Constant Mass off) hair bends more.
            let droop = weight * if const_mass { 1.0 } else { 1.0 / thick.max(0.2) } * l;
            let pt = |s: f32| [rx + dir[0] * l * s, ry + dir[1] * l * s + droop * s * s];
            let mut out = Vec::with_capacity(segs as usize);
            for k in 0..segs {
                let (s0, s1) = (k as f32 / segs as f32, (k + 1) as f32 / segs as f32);
                let (a, c) = (pt(s0), pt(s1));
                let t = {
                    let (tx, ty) = (c[0] - a[0], c[1] - a[1]);
                    let tl = (tx * tx + ty * ty).sqrt().max(1e-6);
                    [tx / tl, ty / tl]
                };
                // Strand shading (Kajiya–Kay): diffuse ∝ sin(T, L), specular from T·L.
                let tl = t[0] * light[0] + t[1] * light[1];
                let diff = (1.0 - tl * tl).max(0.0).sqrt();
                let spec = (1.0 - tl.abs()).powf(1.0 / rough) * spe;
                let shade = (amb + dif * diff * light_i) * bright;
                let tip = 1.0 - 0.6 * s1;
                let (pa, pc) = (b.to_px([a[0] as f64, a[1] as f64]), b.to_px([c[0] as f64, c[1] as f64]));
                let sp = Sprite {
                    x: pa.0 as f32,
                    y: pa.1 as f32,
                    r: thick * 0.5 * b.scale as f32 * tip,
                    c: [0.0, 0.0, 0.0, opacity],
                    shape: Shape::Line { dx: (pc.0 - pa.0) as f32, dy: (pc.1 - pa.1) as f32 },
                    rot: 0.0,
                };
                // The root's colour mixed with the hair colour (no strand where it is clear).
                out.push((sp, Tint::Root { x: bx, y: by, hair: [hc[0], hc[1], hc[2]], inherit, shade, spec: spec * light_i }));
            }
            out
        })
        .collect();
    let (sprites, tints) = strands.into_iter().flatten().unzip();
    Some(SpritePlan { sprites, tints, acc: Acc::Over, post: Post::Combine(0) })
}

pub fn specs() -> Vec<EffectSpec> {
    let pt = |x: f64, y: f64| Value::Vec2([x, y]);
    let px = |d: f64, max: f64| (num(d), slider(0.0, max * 10.0, 0.0, max, 1));
    let sp = |id: &'static str, name: &'static str, v: (Value, ParamUi)| p(id, name, v.0, v.1);
    let leak = |s: String| -> &'static str { Box::leak(s.into_boxed_str()) };
    // An Affects twirl-down inside `group`.
    let affects = |group: &str| -> Vec<crate::ParamSpec> {
        let id = |s: &str| leak(format!("{group}/affects/{s}"));
        vec![
            p(id("particlesFrom"), "Particles From", Value::Enum(0), popup(&PARTICLES_FROM)),
            p(id("selectionMap"), "Selection Map", Value::Layer(None), ParamUi::Layer),
            p(id("characters"), "Characters", Value::Str(String::new()), ParamUi::Text),
            p(id("olderYoungerThan"), "Older/Younger than", num(0.0), slider(-1000.0, 1000.0, -10.0, 10.0, 2)),
            p(id("ageFeather"), "Age Feather", num(0.0), slider(0.0, 1000.0, 0.0, 10.0, 2)),
        ]
    };
    let mut pg = vec![
        // Options (the Options dialog): text fired by the cannon / placed on the grid.
        p("options/cannonText", "Cannon Text", Value::Str(String::new()), ParamUi::Text),
        p("options/gridText", "Grid Text", Value::Str(String::new()), ParamUi::Text),
        p("options/autoOrientRotation", "Auto-Orient Rotation", Value::Bool(false), ParamUi::Checkbox),
        // Generator switches (kept for saved projects; After Effects turns a generator off with
        // its rate / counts instead).
        p("cannonEnabled", "Cannon Enabled", Value::Bool(true), ParamUi::Hidden),
        p("gridEnabled", "Grid Enabled", Value::Bool(true), ParamUi::Hidden),
        p("exploderEnabled", "Layer Exploder Enabled", Value::Bool(true), ParamUi::Hidden),
        p("layerMapEnabled", "Layer Map Enabled", Value::Bool(true), ParamUi::Hidden),
        p("mapperEnabled", "Persistent Property Mapper Enabled", Value::Bool(true), ParamUi::Hidden),
        // Cannon
        p("cannon/cannonPosition", "Position", pt(0.5, 0.9), ParamUi::Point),
        p("cannon/barrelRadius", "Barrel Radius", num(0.0), slider(-1000.0, 1000.0, -100.0, 100.0, 1)),
        sp("cannon/particlesPerSecond", "Particles Per Second", px(60.0, 500.0)),
        p("cannon/barrelAngle", "Direction", num(0.0), ParamUi::Angle),
        sp("cannon/directionRandomSpread", "Direction Random Spread", px(20.0, 360.0)),
        sp("cannon/velocity", "Velocity", px(130.0, 1000.0)),
        sp("cannon/velocityRandomSpread", "Velocity Random Spread", px(20.0, 500.0)),
        p("cannon/cannonColor", "Color", col(1.0, 0.0, 0.0), ParamUi::Color),
        sp("cannon/cannonParticleRadius", "Particle Radius", px(2.0, 50.0)),
        // Grid
        p("grid/gridPosition", "Position", pt(0.5, 0.5), ParamUi::Point),
        sp("grid/gridWidth", "Width", px(100.0, 2000.0)),
        sp("grid/gridHeight", "Height", px(100.0, 2000.0)),
        sp("grid/particlesAcross", "Particles Across", px(0.0, 100.0)),
        sp("grid/particlesDown", "Particles Down", px(0.0, 100.0)),
        p("grid/gridColor", "Color", col(1.0, 1.0, 1.0), ParamUi::Color),
        sp("grid/gridParticleRadius", "Particle Radius", px(2.0, 50.0)),
        // Layer Exploder
        p("layerExploder/explodeLayer", "Explode Layer", Value::Layer(None), ParamUi::Layer),
        sp("layerExploder/radiusOfNewParticles", "Radius of New Particles", px(2.0, 50.0)),
        sp("layerExploder/velocityDispersion", "Velocity Dispersion", px(20.0, 500.0)),
    ];
    pg.extend([
        sp("particleExploder/radiusOfNewParticles", "Radius of New Particles", px(0.0, 50.0)),
        sp("particleExploder/velocityDispersion", "Velocity Dispersion", px(20.0, 500.0)),
    ]);
    pg.extend(affects("particleExploder"));
    pg.extend([
        p("layerMap/layerMapLayer", "Use Layer", Value::Layer(None), ParamUi::Layer),
        p("layerMap/timeOffsetType", "Time Offset Type", Value::Enum(0), popup(&TIME_OFFSET_TYPES)),
        p("layerMap/timeOffset", "Time Offset", num(0.0), slider(-1000.0, 1000.0, -10.0, 10.0, 2)),
    ]);
    pg.extend(affects("layerMap"));
    pg.extend([
        // Gravity
        sp("gravity/gravityForce", "Force", px(108.0, 1000.0)),
        sp("gravity/gravityForceRandomSpread", "Force Random Spread", px(0.0, 100.0)),
        p("gravity/gravityDirection", "Direction", num(180.0), ParamUi::Angle),
    ]);
    pg.extend(affects("gravity"));
    pg.extend([
        // Repel
        p("repel/repelForce", "Force", num(0.0), slider(-100.0, 100.0, -10.0, 10.0, 2)),
        sp("repel/repelForceRadius", "Force Radius", px(0.0, 100.0)),
    ]);
    pg.extend(affects("repel"));
    pg.extend([
        // Wall
        p("wall/wallBoundary", "Boundary", num(0.0), ParamUi::Mask),
    ]);
    pg.extend(affects("wall"));
    pg.extend([
        // Persistent Property Mapper
        p("persistentPropertyMapper/useLayerAsMap", "Use Layer As Map", Value::Layer(None), ParamUi::Layer),
    ]);
    for (to, mn, mx, n_to) in [
        ("persistentPropertyMapper/mapRedTo", "persistentPropertyMapper/redMin", "persistentPropertyMapper/redMax", "Map Red To"),
        ("persistentPropertyMapper/mapGreenTo", "persistentPropertyMapper/greenMin", "persistentPropertyMapper/greenMax", "Map Green To"),
        ("persistentPropertyMapper/mapBlueTo", "persistentPropertyMapper/blueMin", "persistentPropertyMapper/blueMax", "Map Blue To"),
    ] {
        pg.push(p(to, n_to, Value::Enum(0), popup(&MAP_TARGETS)));
        pg.push(p(mn, "Min", num(0.0), slider(-10000.0, 10000.0, -100.0, 100.0, 2)));
        pg.push(p(mx, "Max", num(1.0), slider(-10000.0, 10000.0, -100.0, 100.0, 2)));
    }
    pg.extend(affects("persistentPropertyMapper"));
    // Ephemeral Property Mapper: like the persistent one, with an operator per channel; the
    // values hold for one frame.
    pg.push(p("ephemeralPropertyMapper/useLayerAsMap", "Use Layer As Map", Value::Layer(None), ParamUi::Layer));
    for c in ["Red", "Green", "Blue"] {
        let l = c.to_lowercase();
        pg.push(p(leak(format!("ephemeralPropertyMapper/map{c}To")), leak(format!("Map {c} To")), Value::Enum(0), popup(&MAP_TARGETS)));
        pg.push(p(leak(format!("ephemeralPropertyMapper/{l}Operator")), "Operator", Value::Enum(0), popup(&MAP_OPERATORS)));
        pg.push(p(leak(format!("ephemeralPropertyMapper/{l}Min")), "Min", num(0.0), slider(-10000.0, 10000.0, -100.0, 100.0, 2)));
        pg.push(p(leak(format!("ephemeralPropertyMapper/{l}Max")), "Max", num(1.0), slider(-10000.0, 10000.0, -100.0, 100.0, 2)));
    }
    pg.extend(affects("ephemeralPropertyMapper"));
    pg.push(p("randomSeed", "Random Seed", num(0.0), slider(0.0, 10000.0, 0.0, 1000.0, 0)));
    let pc = |d: f64| (num(d), slider(0.0, 100.0, 0.0, 100.0, 1));
    vec![spec(
        "ec.sim.cchair",
        "Surface Fibers",
        vec![
            sp("length", "Length", px(30.0, 200.0)),
            p("thickness", "Thickness", num(1.0), slider(0.05, 20.0, 0.1, 5.0, 2)),
            p("weight", "Weight", num(0.2), slider(-10.0, 10.0, -2.0, 2.0, 2)),
            p("constantMass", "Constant Mass", Value::Bool(false), ParamUi::Checkbox),
            sp("density", "Density", px(100.0, 1000.0)),
            // Hairfall Map
            sp("hairfallMap/mapStrength", "Map Strength", pc(0.0)),
            p("hairfallMap/mapLayer", "Map Layer", Value::Layer(None), ParamUi::Layer),
            sp("hairfallMap/mapSoftness", "Map Softness", px(0.0, 100.0)),
            sp("hairfallMap/addNoise", "Add Noise", pc(0.0)),
            // Hair Color
            p("hairColor/hairColor", "Color", col(0.35, 0.25, 0.15), ParamUi::Color),
            sp("hairColor/brightness", "Brightness", px(100.0, 400.0)),
            sp("hairColor/opacity", "Opacity", pc(100.0)),
            sp("hairColor/colorInheritance", "Color Inheritance", pc(0.0)),
            // Light
            sp("light/lightIntensity", "Light Intensity", px(100.0, 400.0)),
            p("light/lightDirection", "Light Direction", num(-45.0), ParamUi::Angle),
            // Shading
            sp("shading/ambient", "Ambient", pc(40.0)),
            sp("shading/diffuse", "Diffuse", pc(60.0)),
            sp("shading/specular", "Specular", pc(30.0)),
            sp("shading/roughness", "Roughness", pc(20.0)),
            p("randomSeed", "Random Seed", num(0.0), slider(0.0, 10000.0, 0.0, 1000.0, 0)),
        ],
        cc_hair,
    )]
}

#[cfg(test)]
mod tests;
