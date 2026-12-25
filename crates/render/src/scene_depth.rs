//! [`effectcraft_effects::EffectHost::scene_depth`]: the comp's other visible 3D
//! layers as a depth buffer on the running effect's buffer grid, so CC Particle World
//! hides what it draws behind a 3D product (`effectcraft_effects::depth3d`).
//!
//! The occluders (every layer the comp draws with its 3D switch on, a model or a primitive;
//! not cameras, lights, environment or adjustment layers, the running layer, the `behind` layer,
//! or a layer that itself runs a depth-tested effect, which keeps the renders acyclic) are built
//! into one Advanced 3D scene through the comp camera (`three_d::adv::scene_of`), unlit (only
//! depth and coverage are read), rasterised by the accelerator when it has `raster_3d`, else on
//! the CPU, and resolved at the scene's supersampling. Each buffer pixel then reads the comp
//! pixel its effect space lands on (the running layer's transform
//! maps it to the comp): the nearest opaque depth (nearest sample: depths don't blend), the coverage
//! (bilinear) and, for a 3D running layer, the factor from the effect camera's W to camera depth.
//! The layer cache's term is [`hash_occluders`].

use effectcraft_effects::depth3d::{self, SceneDepth};
use effectcraft_project::{GroupKind, Layer, LayerId};

use crate::EvalCtx;
use crate::fx_host::{FxHost, MAX_FX_DEPTH};

/// `layer` runs (among its first `effects` effects, all when `None`) an enabled CC Particle World
/// with Hide Behind 3D Layers on.
pub(crate) fn runs_depth_test(ctx: &EvalCtx, layer: &Layer, effects: Option<usize>) -> bool {
    layer.switches.effects
        && layer.effects().is_some_and(|fx| {
            fx.groups().take(effects.unwrap_or(usize::MAX)).filter(|g| g.enabled).any(|g| {
                let id = match &g.kind {
                    GroupKind::Effect { effect } if effect == "ec.sim.ccparticleworld" => depth3d::PW_BEHIND_3D,
                    _ => return false,
                };
                g.prop(id).is_some_and(|p| ctx.value(layer, p).as_bool())
            })
        })
}

/// A layer the comp draws in 3D: its 3D switch on (or a model / primitive), not a camera, light,
/// environment or adjustment layer, video on, active and not fully transparent now.
fn drawn_3d(ctx: &EvalCtx, l: &Layer) -> bool {
    (l.switches.three_d || l.source.is_model())
        && !l.is_camera()
        && !l.is_light()
        && !l.environment
        && !l.environment_background
        && !l.switches.adjustment
        && l.has_video()
        && l.is_active_at(ctx.time)
        && ctx.opacity(l) > 0.0
}

/// The occluders of `running` (see the module docs); `guides`: guide layers render.
fn occluders<'c>(ctx: &EvalCtx<'c>, running: &Layer, behind: Option<u64>, guides: bool) -> Vec<&'c Layer> {
    let any_solo = ctx.comp.any_solo();
    ctx.comp
        .layers
        .iter()
        .filter(|l| {
            l.id != running.id
                && Some(l.id.0) != behind
                && (!any_solo || l.switches.solo)
                && (guides || !l.switches.guide)
                && drawn_3d(ctx, l)
                && !runs_depth_test(ctx, l, None)
        })
        .collect()
}

/// The camera depth of `l`'s anchor (`None` for a 2D layer).
fn anchor_depth(ctx: &EvalCtx, l: &Layer) -> Option<f32> {
    let z = (l.switches.three_d || l.source.is_model()).then(|| ctx.layer_to_comp(l).1)?;
    (z.is_finite() && z > 0.0).then_some(z as f32)
}

/// [`effectcraft_effects::EffectHost::scene_depth`] for the effect host `h`.
pub(crate) fn scene_depth(h: &FxHost, w: u32, hh: u32, offset: [f64; 2], scale: f64, behind: Option<u64>) -> Option<SceneDepth> {
    use effectcraft_geom::{Mat3, vec2};
    use rayon::prelude::*;
    let ctx = h.ctx;
    if h.r.depth > MAX_FX_DEPTH || crate::three_d::active_camera(ctx).ortho {
        return None;
    }
    let (behind_z, behind_drawn) = match behind {
        Some(id) => {
            let l = ctx.layer(LayerId(id)).filter(|l| l.id != h.layer.id)?;
            (Some(anchor_depth(ctx, l)?), drawn_3d(ctx, l) && (!ctx.comp.any_solo() || l.switches.solo))
        }
        None => (None, false),
    };
    let occ = occluders(ctx, h.layer, behind, h.r.opts.guides);
    if occ.is_empty() && !behind_drawn {
        return None;
    }
    let mut sd = SceneDepth { width: w, height: hh, behind: behind_z, behind_drawn, ..SceneDepth::default() };
    if w == 0 || hh == 0 || occ.is_empty() {
        return Some(sd);
    }
    let sub = h.r.nested();
    let s = h.r.opts.scale;
    let out = (((ctx.comp.width as f64 * s).ceil() as u32).max(1), ((ctx.comp.height as f64 * s).ceil() as u32).max(1));
    let mut scene = crate::three_d::adv::scene_of(&sub, ctx, &occ, out);
    if scene.indices.is_empty() {
        return Some(sd);
    }
    // Only depth and coverage are read: no lights, shadows or environment to shade.
    scene.lights.clear();
    scene.shadows.clear();
    scene.shadow_texels.clear();
    scene.env = None;
    let target = sub
        .active_accel()
        .and_then(|a| a.raster_3d(&scene))
        .filter(|t| t.width == scene.width && t.height == scene.height)
        .unwrap_or_else(|| crate::three_d::adv::raster::render(&scene));
    let (img, depth) = crate::three_d::adv::resolve(&target, scene.ssaa.max(1));
    let (cw, ch) = (img.width as i64, img.height as i64);
    if cw == 0 || ch == 0 || depth.len() != img.data.len() {
        return Some(sd);
    }
    let to_comp = if h.layer.switches.adjustment { Mat3::IDENTITY } else { ctx.layer_to_comp(h.layer).0 * Mat3::translate(vec2(h.origin[0], h.origin[1])) };
    let m = to_comp.0;
    let affine = m[2][0] == 0.0 && m[2][1] == 0.0 && m[2][2] == 1.0;
    let inv = if scale.is_finite() && scale > 0.0 { 1.0 / scale } else { 1.0 };
    let n = (w as usize) * (hh as usize);
    let mut d = vec![f32::INFINITY; n];
    let mut c = vec![0.0f32; n];
    let mut q = if affine { vec![] } else { vec![1.0f32; n] };
    let rows = d.par_chunks_mut(w as usize).zip(c.par_chunks_mut(w as usize)).enumerate();
    let sample = |y: usize, x: usize| -> Option<(f32, f32, f32)> {
        let ey = (y as f64 + 0.5 - offset[1]) * inv;
        let ex = (x as f64 + 0.5 - offset[0]) * inv;
        let qq = m[2][0] * ex + m[2][1] * ey + m[2][2];
        if !(qq.is_finite() && qq > 1e-9) {
            return None;
        }
        let px = (m[0][0] * ex + m[0][1] * ey + m[0][2]) / qq * s;
        let py = (m[1][0] * ex + m[1][1] * ey + m[1][2]) / qq * s;
        if !(px.is_finite() && py.is_finite()) {
            return None;
        }
        let (xi, yi) = (px.floor() as i64, py.floor() as i64);
        if xi < 0 || yi < 0 || xi >= cw || yi >= ch {
            return None;
        }
        let i = (yi * cw + xi) as usize;
        let z = *depth.get(i)?;
        let a = img.sample_bilinear(px, py)[3];
        Some((z, if a.is_finite() { a.clamp(0.0, 1.0) } else { 0.0 }, qq as f32))
    };
    rows.for_each(|(y, (drow, crow))| {
        for x in 0..drow.len() {
            if let Some((z, a, _)) = sample(y, x) {
                drow[x] = z;
                crow[x] = a;
            }
        }
    });
    if !affine {
        q.par_chunks_mut(w as usize).enumerate().for_each(|(y, row)| {
            for (x, v) in row.iter_mut().enumerate() {
                if let Some((_, _, qq)) = sample(y, x) {
                    *v = qq;
                }
            }
        });
    }
    sd.depth = d;
    sd.cover = c;
    sd.w_to_depth = q;
    Some(sd)
}

/// The layer cache's term for `layer` when it runs a depth-tested effect (among its first
/// `effects`): its occluders as the comp draws them now and the camera. `None` when it runs
/// none (keys stay as they were). Each occluder is hashed by `hash_one` (the dependencies walk,
/// which declines what it can't key).
pub(crate) fn hash_occluders<H: std::hash::Hasher>(
    ctx: &EvalCtx,
    layer: &Layer,
    effects: Option<usize>,
    h: &mut H,
    mut hash_one: impl FnMut(&Layer, &mut H) -> Option<()>,
) -> Option<()> {
    use std::hash::Hash;
    if !runs_depth_test(ctx, layer, effects) {
        return Some(());
    }
    0x2466_de97_u64.hash(h);
    format!("{:?}", ctx.camera()).hash(h);
    crate::three_d::active_camera(ctx).ortho.hash(h);
    // Guide layers counted either way (the render's option isn't known here).
    for l in occluders(ctx, layer, None, true) {
        l.id.hash(h);
        hash_one(l, h)?;
    }
    Some(())
}
