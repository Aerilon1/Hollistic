//! [`effectcraft_effects::EffectHost::layer_mesh`] and `layer_mesh_keys`: CC
//! Particle World's Layer (3D) emitter (`effectcraft_effects::emit3d`).
//!
//! The emitter's triangles are the ones the Advanced 3D scene builds for it
//! (`three_d::adv::scene::geometry_of`: a model or primitive, an extruded shape or text, a 3D
//! card, a collapsed precomp's layers), in world space at the step's comp time, brought into the
//! running layer's effect space through the inverse of its own world transform then (as
//! [`crate::comp_scene`] reads the comp camera) less the effect space's origin. Any 3D layer
//! emits, drawn or hidden (video off, Opacity 0); not cameras, lights, environment or adjustment
//! layers, nor the running layer itself, nor outside its in / out points.
//! A rigid emitter (a primitive, or a model without an animation clip, animating only its
//! transform) is built once in its own layer space and only transformed at each step.
//!
//! The keys: the definition key hashes the emitter, its parents and the running layer's
//! placement (transform, parents, timing) as edited, at every time; a step's key is what moves
//! then (both world transforms and the emitter's animated values, or the layer time itself
//! when its geometry plays on its own: a model's animation clip, a precomp). A still emitter
//! has one key at every step inside its in / out points. The layer cache folds the definition key
//! in ([`hash_emitters`]): a cached frame's particles depend on where the emitter was before.

use std::hash::{Hash, Hasher};
use std::sync::{Arc, Mutex};

use effectcraft_effects::emit3d::{self, Mesh};
use effectcraft_geom::{Mat4, vec3};
use effectcraft_project::{GroupKind, Layer, LayerId, LayerSource, Node, PropGroup};
use effectcraft_time::Tick;

use crate::EvalCtx;
use crate::fx_host::{FxHost, MAX_FX_DEPTH};

/// FNV-1a over `Debug` output.
struct Fnv(u64);

impl Hasher for Fnv {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 ^= b as u64;
            self.0 = self.0.wrapping_mul(0x0100_0000_01b3);
        }
    }
}

impl std::fmt::Write for Fnv {
    fn write_str(&mut self, s: &str) -> std::fmt::Result {
        Hasher::write(self, s.as_bytes());
        Ok(())
    }
}

fn debug(h: &mut Fnv, v: &impl std::fmt::Debug) {
    use std::fmt::Write;
    let _ = write!(h, "{v:?}");
    h.write_u8(0xff);
}

/// A layer that emits at comp time `t`: 3D (its switch, or a model / primitive), with pixels, not
/// a camera, light, environment or adjustment layer, inside its in / out points.
fn emits(l: &Layer, t: Tick) -> bool {
    (l.switches.three_d || l.source.is_model())
        && l.source.is_av()
        && !l.is_camera()
        && !l.is_light()
        && !l.environment
        && !l.environment_background
        && !l.switches.adjustment
        && l.is_active_at(t)
}

/// [`effectcraft_effects::EffectHost::layer_mesh`] for the effect host `h`.
pub(crate) fn layer_mesh(h: &FxHost, id: u64, layer_time: f64) -> Option<Mesh> {
    if h.r.depth > MAX_FX_DEPTH || !layer_time.is_finite() {
        return None;
    }
    let ctx = h.ctx.at(h.layer.comp_time(Tick::from_seconds_f64(layer_time)));
    let other = ctx.layer(LayerId(id)).filter(|l| l.id != h.layer.id && emits(l, ctx.time))?;
    let world = ctx.world_matrix(other);
    // Into the effect space: the running layer's inverse world transform, less the origin.
    let to_fx = ctx.world_matrix(h.layer).inverse()?;
    let o = h.origin;
    let fx = |m: &Mat4, p: &[f64; 3]| {
        let q = m.apply(vec3(p[0], p[1], p[2]));
        [(q.x - o[0]) as f32, (q.y - o[1]) as f32, q.z as f32]
    };
    let Some(key) = rigid_key(ctx.project, other) else {
        let (pts, triangles) = world_triangles(h, &ctx, other)?;
        return Some(Mesh { positions: pts.iter().map(|p| fx(&to_fx, p)).collect(), triangles });
    };
    let local = rigid_mesh(key, || {
        let inv = world.inverse()?;
        let (pts, tris) = world_triangles(h, &ctx, other)?;
        Some((pts.iter().map(|p| inv.apply(vec3(p[0], p[1], p[2]))).map(|q| [q.x, q.y, q.z]).collect(), tris))
    })?;
    let m = to_fx * world;
    Some(Mesh { positions: local.0.iter().map(|p| fx(&m, p)).collect(), triangles: local.1.clone() })
}

/// `other`'s triangles in world space at `ctx`'s time (`None`: none). Built at Full (2468
/// review): a 3D card's quad is its rendered buffer, whose size rounds up at a lower render
/// scale, and the simulation key has no render scale (a preview's births must be the export's).
fn world_triangles(h: &FxHost, ctx: &EvalCtx, other: &Layer) -> Option<(Vec<[f64; 3]>, Vec<[u32; 3]>)> {
    let mut sub = h.r.nested();
    sub.opts.scale = 1.0;
    let scene = crate::three_d::adv::scene::geometry_of(&sub, ctx, other);
    if scene.indices.len() < 3 {
        return None;
    }
    let pts = scene.vertices.iter().map(|v| v.pos.map(|c| c as f64)).collect();
    Some((pts, scene.indices.as_chunks::<3>().0.to_vec()))
}

/// A rigid emitter's points (its own layer space) and triangles.
type Rigid = Arc<(Vec<[f64; 3]>, Vec<[u32; 3]>)>;

/// The last few rigid emitters by [`rigid_key`]: a moving primitive or model is built once, then
/// only transformed at each step.
static RIGID: Mutex<Vec<(u64, Rigid)>> = Mutex::new(Vec::new());
const RIGID_CAP: usize = 4;

/// A key of `l`'s mesh in its own layer space when only its transform (and its parents') moves
/// it: a primitive, or a model without an animation clip, none of whose properties outside
/// Transform animate. `None`: its mesh is built at each step.
fn rigid_key(project: &effectcraft_project::Project, l: &Layer) -> Option<u64> {
    let kind = match l.source {
        LayerSource::Primitive { .. } => true,
        LayerSource::Model { .. } => !plays(l),
        _ => false,
    };
    let still = l.props.children.iter().all(|c| match c {
        Node::Group(g) if g.match_id == "transform" => true,
        Node::Group(g) => !animated(g, 0),
        Node::Prop(p) => p.keys.is_empty() && !p.has_expression(),
    });
    if !(kind && still) {
        return None;
    }
    let mut k = Fnv(0x2468_7161_d000_0001);
    debug(&mut k, l);
    if let Some(item) = l.source.item() {
        debug(&mut k, &project.item(item));
    }
    Some(k.finish())
}

/// The rigid mesh under `key`, made by `make` when it isn't kept.
fn rigid_mesh(key: u64, make: impl FnOnce() -> Option<(Vec<[f64; 3]>, Vec<[u32; 3]>)>) -> Option<Rigid> {
    let kept = RIGID.lock().unwrap_or_else(std::sync::PoisonError::into_inner).iter().find(|(k, _)| *k == key).map(|(_, m)| m.clone());
    if let Some(m) = kept {
        return Some(m);
    }
    let m: Rigid = Arc::new(make()?);
    let mut g = RIGID.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if g.len() >= RIGID_CAP {
        g.remove(0);
    }
    g.push((key, m.clone()));
    Some(m)
}

/// Any property of `g` animates (keyframes or an expression).
fn animated(g: &PropGroup, depth: usize) -> bool {
    depth < 64
        && g.children.iter().any(|c| match c {
            Node::Prop(p) => !p.keys.is_empty() || p.has_expression(),
            Node::Group(sub) => animated(sub, depth + 1),
        })
}

/// Feed the value at `ctx`'s time of every animated property of `g`.
fn hash_animated(h: &mut Fnv, ctx: &EvalCtx, layer: &Layer, g: &PropGroup, depth: usize) {
    if depth >= 64 {
        return;
    }
    for c in &g.children {
        match c {
            Node::Prop(p) if !p.keys.is_empty() || p.has_expression() => {
                p.uid.hash(h);
                debug(h, &ctx.value(layer, p));
            }
            Node::Prop(_) => {}
            Node::Group(sub) => hash_animated(h, ctx, layer, sub, depth + 1),
        }
    }
}

/// `l`'s parents, nearest first (a cycle or a missing parent ends the chain).
fn parents<'a>(ctx: &EvalCtx<'a>, l: &Layer) -> Vec<&'a Layer> {
    let mut out: Vec<&Layer> = vec![];
    let mut next = l.parent;
    while let Some(id) = next {
        let Some(p) = ctx.layer(id).filter(|p| p.id != l.id && !out.iter().any(|q| q.id == p.id)) else { break };
        out.push(p);
        if out.len() > 64 {
            break;
        }
        next = p.parent;
    }
    out
}

/// The emitter's geometry plays on its own clock (a model's animation clip, a precomp's layers).
fn plays(l: &Layer) -> bool {
    match l.source {
        LayerSource::Comp { .. } => true,
        LayerSource::Model { .. } => {
            l.props.sub("geometryOptions").and_then(|g| g.get("animation")).is_some_and(|p| p.value.as_enum() != 0 || !p.keys.is_empty())
        }
        _ => false,
    }
}

/// The definition key of emitter `id` for the effect layer `running` (see the module docs).
fn definition_key(ctx: &EvalCtx, running: &Layer, id: u64) -> u64 {
    let mut h = Fnv(0x2468_def1_u64.wrapping_mul(0x9e37_79b9));
    id.hash(&mut h);
    match ctx.layer(LayerId(id)) {
        Some(l) => {
            debug(&mut h, l);
            if let Some(item) = l.source.item() {
                debug(&mut h, &ctx.project.item(item));
            }
            for p in parents(ctx, l) {
                debug(&mut h, p);
            }
        }
        None => 0u8.hash(&mut h),
    }
    debug(&mut h, &running.transform());
    debug(&mut h, &(running.start_time, running.stretch, running.switches.three_d, running.parent));
    for p in parents(ctx, running) {
        debug(&mut h, p);
    }
    h.finish()
}

/// `effectcraft_effects::EffectHost::layer_mesh_keys` for the effect host `h`.
pub(crate) fn layer_mesh_keys(h: &FxHost, id: u64, layer_times: &[f64]) -> Option<(u64, Vec<u64>)> {
    let ctx = h.ctx;
    let mut def = Fnv(definition_key(ctx, h.layer, id));
    debug(&mut def, &h.origin);
    let def = def.finish();
    let Some(other) = ctx.layer(LayerId(id)).filter(|l| l.id != h.layer.id) else {
        return Some((def, vec![0; layer_times.len()]));
    };
    let chain = |l: &Layer| parents(ctx, l);
    let still = !plays(other)
        && !animated(&other.props, 0)
        && chain(other).iter().all(|p| !animated(&p.props, 0))
        && !h.layer.transform().is_some_and(|t| animated(t, 0))
        && chain(h.layer).iter().all(|p| !animated(&p.props, 0));
    let keys = layer_times
        .iter()
        .map(|&lt| {
            if !lt.is_finite() {
                return 0;
            }
            let at = ctx.at(h.layer.comp_time(Tick::from_seconds_f64(lt)));
            if !emits(other, at.time) {
                return 0;
            }
            let mut k = Fnv(0x2468_57e9);
            if !still {
                debug(&mut k, &at.world_matrix(other));
                debug(&mut k, &at.world_matrix(h.layer));
                hash_animated(&mut k, &at, other, &other.props, 0);
                if plays(other) {
                    other.layer_time(at.time).0.hash(&mut k);
                }
            }
            k.finish() | 1
        })
        .collect();
    Some((def, keys))
}

/// The layer cache's term for `layer` (among its first `effects` effects, all when `None`): the
/// definition key of each Layer (3D) emitter its CC Particle World instances emit from. Keys stay
/// as they were for a layer running none.
pub(crate) fn hash_emitters<H: Hasher>(ctx: &EvalCtx, layer: &Layer, effects: Option<usize>, h: &mut H) {
    if !layer.switches.effects {
        return;
    }
    let Some(fx) = layer.effects() else { return };
    for g in fx.groups().take(effects.unwrap_or(usize::MAX)).filter(|g| g.enabled) {
        if !matches!(&g.kind, GroupKind::Effect { effect } if effect == "ec.sim.ccparticleworld") {
            continue;
        }
        let on = g.prop(emit3d::PW_EMITTER).is_some_and(|p| ctx.value(layer, p).as_enum() == emit3d::EMITTER_LAYER);
        if let Some(id) = g.prop(emit3d::PW_EMITTER_LAYER).and_then(|p| ctx.value(layer, p).as_layer()).filter(|_| on) {
            0x2468_u64.hash(h);
            definition_key(ctx, layer, id).hash(h);
        }
    }
}
