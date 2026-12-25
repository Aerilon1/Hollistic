use super::engine::{PS2, PState, PW_EFFECT_CAMERA, Phys, particle_look, pw_state, type_sprite};
use super::sprites::{Acc, Post, Sprite, SpritePlan, aa, raster, splat, sprite_bbox};
use super::{Buf, EffectCtx, Image, IntoParallelRefIterator, ParallelIterator, SimCache, Value};

// ------------------------------------------------------------------ CC Particle World

pub(super) static PW_CACHE: SimCache<PState> = SimCache::new(6);

/// Particles per second per unit of CC Particle World's Birth Rate.
pub(super) const PW_RATE: f64 = 120.0;

/// CC Particle World's physics.
pub(super) fn pw_phys(ctx: &EffectCtx) -> Phys {
    let pr = ctx.params;
    Phys {
        rate: pr.f("birthRate").max(0.0) * PW_RATE,
        life: pr.f("longevity").max(0.0) as f32,
        producer: [pr.f("producer/producerX") as f32, pr.f("producer/producerY") as f32, pr.f("producer/producerZ") as f32],
        radius: [pr.f("producer/radiusX").max(0.0) as f32, pr.f("producer/radiusY").max(0.0) as f32, pr.f("producer/radiusZ").max(0.0) as f32],
        anim: pr.e("physics/animation"),
        speed: pr.f("physics/velocity") as f32 * 0.5,
        gravity: {
            let g = pr.f("physics/gravity") as f32;
            let gv =
                [pr.f("physics/gravityVector/gravityX") as f32, pr.f("physics/gravityVector/gravityY") as f32, pr.f("physics/gravityVector/gravityZ") as f32];
            [gv[0] * g, gv[1] * g, gv[2] * g]
        },
        resistance: pr.f("physics/resistance").max(0.0) as f32,
        axis: [pr.f("physics/directionAxis/axisX") as f32, pr.f("physics/directionAxis/axisY") as f32, pr.f("physics/directionAxis/axisZ") as f32],
        extra: pr.f("physics/extra") as f32,
        extra_angle: pr.f("physics/extraAngle") as f32,
        seed: (pr.f("extras/randomSeed") as u32).wrapping_mul(0x9e3779b9) ^ ctx.seed,
        max: 40_000,
        flat: false,
    }
}

/// CC Particle World's Particle Type ▸ Textured Square.
const PW_TEXTURED_SQUARE: u32 = 8;
/// CC Particle World's Particle ▸ Texture ▸ Texture Layer.
pub(super) const PW_TEXTURE_LAYER: &str = "particle/texture/textureLayer";

/// Whether CC Particle World draws its Texture Layer on the particles (Textured Square with a
/// layer chosen). Only the CPU does: `catalog::gpu_supported` keeps this case off the GPU.
pub(crate) fn particle_world_textured(ctx: &EffectCtx) -> bool {
    ctx.params.e("particle/particleType") == PW_TEXTURED_SQUARE && ctx.params.get(PW_TEXTURE_LAYER).and_then(Value::as_layer).is_some()
}

pub(super) fn particle_world(ctx: &EffectCtx, b: Buf) -> Buf {
    // The texture at the current comp time, shared by every shutter sample. A layer the host
    // can't give (the effect's own layer with its effects, a reference cycle) leaves the
    // squares in the particle colour. Authored buffers (text, shapes) span only their content:
    // covering the whole layer keeps the clamped sampling from stretching their edge pixels.
    let tex = particle_world_textured(ctx).then(|| ctx.layer_param(PW_TEXTURE_LAYER, true)).flatten().map(|mut t| {
        t.buf.cover(t.size);
        t
    });
    let (w, h) = (b.img.width, b.img.height);
    // Hide Behind 3D Layers: each sprite is tested at its depth against the comp's
    // other 3D layers (`depth3d`).
    let behind = crate::depth3d::particle_world_depth(ctx, w, h, b.offset, b.scale);
    let draw = |plan: &SpritePlan, z: &[f32]| match (&tex, &behind) {
        (_, Some(sd)) => super::behind3d::splat_behind(w, h, plan, z, sd, tex.as_ref()),
        (Some(t), None) => splat_textured(w, h, &plan.sprites, plan.acc, t),
        (None, None) => splat(w, h, &plan.sprites, plan.acc),
    };
    // With the comp's motion-blur shutter open, particles draw as motion trails: the
    // sprite fields of samples across the shutter are averaged, as Transform averages its
    // matrix samples. (The GPU compositor runs this case on the CPU: catalog::gpu_supported.)
    if let Some((angle, phase, n)) = ctx.env.shutter.filter(|(a, _, _)| *a > 0.0) {
        let n = (n.clamp(2, 64) as usize).max(2);
        let fd = 1.0 / ctx.fps().max(0.001);
        let mut acc = Image::new(w, h);
        let mut post: Option<Post> = None;
        for k in 0..n {
            let t = ctx.time + (phase + angle * k as f64 / (n - 1) as f64) / 360.0 * fd;
            let sub = EffectCtx { params: ctx.params, time: t, layer_size: ctx.layer_size, seed: ctx.seed, adjustment: ctx.adjustment, env: ctx.env };
            if let Some((plan, z)) = particle_world_plan_z(&sub, &b) {
                let fx = draw(&plan, &z);
                acc.data.iter_mut().zip(&fx.data).for_each(|(a, o)| (0..4).for_each(|c| a[c] += o[c]));
                post.get_or_insert(plan.post);
            }
        }
        acc.data.iter_mut().for_each(|p| p.iter_mut().for_each(|v| *v /= n as f32));
        return match post {
            Some(p) => p.apply(b, acc),
            None => b,
        };
    }
    match particle_world_plan_z(ctx, &b) {
        Some((plan, z)) => {
            let fx = draw(&plan, &z);
            plan.finish_with(b, fx)
        }
        None => b,
    }
}

/// Draw square sprites into a new transparent image of `w`×`h`, each showing the layer `tex`
/// stretched over the square (turned with it) at the sprite's opacity.
fn splat_textured(w: u32, hgt: u32, sprites: &[Sprite], acc: Acc, tex: &crate::LayerPixels) -> Image {
    let mut img = Image::new(w, hgt);
    raster(&mut img, sprites, sprite_bbox, |s: &Sprite, x: f32, y: f32| textured_shade(s, x, y, tex), acc);
    img
}

/// A textured square's premultiplied colour at buffer point (x, y) (shared with
/// `behind3d`).
pub(super) fn textured_shade(s: &Sprite, x: f32, y: f32, tex: &crate::LayerPixels) -> Option<super::Px> {
    let (tw, th) = (tex.size[0], tex.size[1]);
    // As [`sprite_shade`]'s Square, sub-pixel sprites included.
    let (r, fade) = if s.r < 0.5 { (0.5, s.r / 0.5) } else { (s.r, 1.0) };
    let (sn, cs) = s.rot.sin_cos();
    let (dx, dy) = (x - s.x, y - s.y);
    let (ux, uy) = (dx * cs + dy * sn, -dx * sn + dy * cs);
    let e = r * 0.75;
    let a = aa(e - ux.abs()) * aa(e - uy.abs()) * s.c[3] * fade;
    if a <= 1e-6 {
        return None;
    }
    let (u, v) = (((ux / e + 1.0) * 0.5).clamp(0.0, 1.0) as f64, ((uy / e + 1.0) * 0.5).clamp(0.0, 1.0) as f64);
    let (px, py) = tex.buf.to_px([u * tw, v * th]);
    Some(tex.buf.img.sample_bilinear_clamped(px, py).map(|c| c * a))
}

/// Effect Camera ▸ FOV's default (degrees).
pub(super) const PW_FOV: f64 = 50.0;

/// What CC Particle World sees its particles through.
enum PwCamera {
    /// Extras ▸ Effect Camera, in world units (layer widths): `dist` from the world origin (the
    /// layer centre) along −z, the world turned by `rot` (`None` = not turned) about the origin,
    /// `focal` the scale at unit depth; particles nearer than `near` aren't drawn.
    Effect { rot: Option<[[f32; 3]; 3]>, dist: f32, focal: f32, near: f32 },
    /// The comp's active camera layer, on buffer-world points (After Effects then ignores the
    /// Effect Camera).
    Comp(crate::card3d::Proj),
}

/// A particle as the camera sees it: depth (larger is farther), buffer pixel, size scale `k`
/// (buffer pixels per world unit = `k · layer width · buffer scale`) and velocity in world units
/// on screen (× the same factor for buffer pixels).
struct PwSeen {
    depth: f32,
    x: f32,
    y: f32,
    k: f32,
    v: [f32; 2],
}

impl PwCamera {
    fn new(ctx: &EffectCtx, b: &Buf) -> PwCamera {
        let [lw, lh] = ctx.layer_size;
        // A Layer (3D) emitter's particles leave the layer where the comp draws it:
        // through the comp's camera, its default view without a camera layer.
        let comp_cam = |sc: &crate::CompScene| sc.camera_layer || crate::emit3d::pw_layer_emitter(ctx).is_some();
        if let Some(cam) = ctx.env.host.and_then(|h| h.comp_scene()).filter(comp_cam).and_then(|sc| sc.camera) {
            let c = [b.offset[0] + lw * 0.5 * b.scale, b.offset[1] + lh * 0.5 * b.scale];
            return PwCamera::Comp(crate::card3d::comp_proj(&cam, c, b));
        }
        let f = |id: &str, d: f64| ctx.params.get(&format!("{PW_EFFECT_CAMERA}{id}")).map(Value::as_f64).filter(|v| v.is_finite()).unwrap_or(d);
        // The camera keeps the origin's plane at the scale Distance gives it as FOV changes
        // (moving in for a wider view), so FOV sets how strong the perspective is. Distance 2
        // shows the origin's plane at the layer's own scale.
        let half = |fov: f64| (fov.clamp(1.0, 179.0).to_radians() * 0.5).tan();
        let zoom = half(PW_FOV) / half(f("fov", PW_FOV));
        let dist = f("distance", 2.0).max(0.01) * zoom;
        let a = [f("rotationX", 0.0), f("rotationY", 0.0), f("rotationZ", 0.0)];
        let rot = (a != [0.0; 3]).then(|| {
            let r = crate::card3d::rot_ordered(a[0].to_radians(), a[1].to_radians(), a[2].to_radians(), 0);
            r.map(|row| row.map(|v| v as f32))
        });
        PwCamera::Effect { rot, dist: dist as f32, focal: (2.0 * zoom) as f32, near: (0.025 * dist) as f32 }
    }

    /// How the camera sees world point `p` moving at `v`; `None` behind or too close to it.
    fn see(&self, p: [f32; 3], v: [f32; 3], lw: f32, lh: f32, b: &Buf) -> Option<PwSeen> {
        match self {
            PwCamera::Effect { rot, dist, focal, near } => {
                let turn = |r: &[[f32; 3]; 3], q: [f32; 3]| r.map(|row| row[0] * q[0] + row[1] * q[1] + row[2] * q[2]);
                let (p, v) = match rot {
                    Some(r) => (turn(r, p), turn(r, v)),
                    None => (p, v),
                };
                let zc = dist + p[2];
                if zc.is_nan() || zc <= *near {
                    return None;
                }
                let k = focal / zc;
                let (x, y) = b.to_px([(lw * 0.5 + p[0] * lw * k) as f64, (lh * 0.5 + p[1] * lw * k) as f64]);
                Some(PwSeen { depth: zc, x: x as f32, y: y as f32, k, v: [v[0], v[1]] })
            }
            PwCamera::Comp(proj) => {
                let (s, lw, lh) = (b.scale, lw as f64, lh as f64);
                let u = lw * s;
                let at = [b.offset[0] + lw * 0.5 * s + p[0] as f64 * u, b.offset[1] + lh * 0.5 * s + p[1] as f64 * u, p[2] as f64 * u];
                let seen = proj.view(at, [v[0] as f64, v[1] as f64, v[2] as f64])?;
                let k = seen.scale;
                Some(PwSeen {
                    depth: seen.depth as f32,
                    x: seen.at[0] as f32,
                    y: seen.at[1] as f32,
                    k: k as f32,
                    v: [(seen.vel[0] / k) as f32, (seen.vel[1] / k) as f32],
                })
            }
        }
    }
}

/// CC Particle World's sprites (far to near), `None` before anything is born.
pub(super) fn particle_world_plan(ctx: &EffectCtx, b: &Buf) -> Option<SpritePlan> {
    particle_world_plan_z(ctx, b).map(|(plan, _)| plan)
}

/// [`particle_world_plan`] with each sprite's camera depth (the effect camera's W).
fn particle_world_plan_z(ctx: &EffectCtx, b: &Buf) -> Option<(SpritePlan, Vec<f32>)> {
    let pr = ctx.params;
    let (lw, lh) = (ctx.layer_size[0] as f32, ctx.layer_size[1] as f32);
    let phys = pw_phys(ctx);
    if phys.rate <= 0.0 && ctx.time <= 0.0 {
        return None;
    }
    let st = pw_state(ctx, &phys);
    let kind = pr.e("particle/particleType");
    let birth = pr.color("particle/birthColor");
    let death = pr.color("particle/deathColor");
    let (bs, ds) = (pr.f("particle/birthSize") as f32, pr.f("particle/deathSize") as f32);
    let svar = pr.f("particle/sizeVariation") as f32 / 100.0;
    let max_op = pr.f("particle/maxOpacity") as f32 / 100.0;
    let s = b.scale as f32;
    let cam = PwCamera::new(ctx, b);
    let mut list: Vec<(f32, Sprite)> = st
        .parts
        .par_iter()
        .filter_map(|q| {
            let PwSeen { depth, x, y, k, v } = cam.see(q.p, q.v, lw, lh, b)?;
            let (c, size) = particle_look(q, birth, death, bs, ds, svar, max_op);
            let r = size * 0.5 * lw * k * s * 0.25;
            let sp = type_sprite(kind, x, y, r, c, [v[0] * lw * k * s, v[1] * lw * k * s], (q.id % 628) as f32 * 0.01 + q.age * 2.0);
            Some((depth, sp))
        })
        .collect();
    list.sort_by(|a, b| b.0.total_cmp(&a.0));
    let (depths, sprites): (Vec<f32>, Vec<Sprite>) = list.into_iter().unzip();
    Some((particle_sprites(sprites, pr.e("particle/transferMode")), depths))
}

/// The CC particle systems' sprites with their Transfer Mode (Composite, Screen, Add, Black
/// Background).
fn particle_sprites(sprites: Vec<Sprite>, mode: u32) -> SpritePlan {
    // The particles replace the layer (After Effects shows no trace of the source in any
    // Transfer Mode, which sets how the particles meet each other).
    SpritePlan { sprites, tints: vec![], acc: if mode == 2 { Acc::Add } else { Acc::Over }, post: Post::Replace }
}

// ------------------------------------------------------------------ CC Particle Systems II

pub(super) static PS2_CACHE: SimCache<PState> = SimCache::new(6);

/// Particles per second per unit of CC Particle Systems II's Birth Rate.
pub(super) const PS2_RATE: f64 = 60.0;

/// Particle Emitter 2D's Spread (0 the radii, 1 the layer's whole width at Position's
/// height, 2 the whole layer).
pub(super) const PS2_SPREAD: &str = "producer/spread";

/// CC Particle Systems II's physics.
pub(super) fn ps2_phys(ctx: &EffectCtx) -> Phys {
    let pr = ctx.params;
    let lh = ctx.layer_size[1] as f32;
    let unit = lh.max(1.0);
    let mut pos = pr.v2("producer/position");
    let mut radius = [pr.f("producer/radiusX").max(0.0), pr.f("producer/radiusY").max(0.0)];
    let spread = pr.e(PS2_SPREAD);
    if spread >= 1 {
        (pos[0], radius[0]) = (ctx.layer_size[0] * 0.5, ctx.layer_size[0] * 0.5);
    }
    if spread == 2 {
        (pos[1], radius[1]) = (ctx.layer_size[1] * 0.5, ctx.layer_size[1] * 0.5);
    }
    let dir = (pr.f("physics/direction") as f32).to_radians();
    Phys {
        rate: pr.f("birthRate").max(0.0) * PS2_RATE,
        life: pr.f("longevity").max(0.0) as f32,
        producer: [pos[0] as f32 / unit, pos[1] as f32 / unit, 0.0],
        radius: [radius[0] as f32 / unit, radius[1] as f32 / unit, 0.0],
        anim: [0u32, 1, 2, 3, 4, 5, 6, 7, 8, 9][pr.e("physics/animation").min(9) as usize],
        speed: pr.f("physics/velocity") as f32 * 0.25,
        gravity: [0.0, pr.f("physics/gravity") as f32 * 0.5, 0.0],
        resistance: pr.f("physics/resistance").max(0.0) as f32,
        // AE angles: 0° = up, clockwise.
        axis: [dir.sin(), -dir.cos(), 0.0],
        extra: pr.f("physics/extra") as f32,
        extra_angle: 45.0 * pr.f("physics/extra") as f32,
        seed: (pr.f("randomSeed") as u32).wrapping_mul(0x85ebca6b) ^ ctx.seed,
        max: 40_000,
        flat: true,
    }
}

pub(super) fn particle_systems2(ctx: &EffectCtx, b: Buf) -> Buf {
    particle_systems2_plan(ctx, &b).finish(b)
}

/// CC Particle Systems II's sprites.
pub(super) fn particle_systems2_plan(ctx: &EffectCtx, b: &Buf) -> SpritePlan {
    let pr = ctx.params;
    let lh = ctx.layer_size[1] as f32;
    let unit = lh.max(1.0);
    let st = PS2.state(ctx, &ps2_phys(ctx));
    let kind = pr.e("particle/particleType");
    let birth = pr.color("particle/birthColor");
    let death = pr.color("particle/deathColor");
    let (bs, ds) = (pr.f("particle/birthSize") as f32, pr.f("particle/deathSize") as f32);
    let svar = pr.f("particle/sizeVariation") as f32 / 100.0;
    let max_op = pr.f("particle/maxOpacity") as f32 / 100.0;
    let s = b.scale as f32;
    let sprites: Vec<Sprite> = st
        .parts
        .iter()
        .map(|q| {
            let (bx, by) = b.to_px([(q.p[0] * unit) as f64, (q.p[1] * unit) as f64]);
            let (c, size) = particle_look(q, birth, death, bs, ds, svar, max_op);
            let r = size * unit * 0.02 * s;
            type_sprite(kind, bx as f32, by as f32, r, c, [q.v[0] * unit * s, q.v[1] * unit * s], (q.id % 628) as f32 * 0.01 + q.age * 2.0)
        })
        .collect();
    particle_sprites(sprites, pr.e("particle/transferMode"))
}

// ------------------------------------------------------------------ CC Mr. Mercury
