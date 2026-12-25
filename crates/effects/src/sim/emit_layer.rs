//! CC Particle World's Layer (3D) emitter (`crate::emit3d`): the simulation steps
//! on the CPU from layer time 0 as ever, each step's births placed on the emitter layer's mesh as
//! the host gives it at that step's end (so a frame's newest particles sit on the layer where it
//! is drawn then). The cache key adds the emitter's definition key; each checkpoint's history
//! (`PState::hist`) folds every step's emitter key after its birth rate, so a checkpoint is
//! resumed only when the emitter moved the same way up to it. A step whose key equals the
//! previous one reuses its mesh (a still emitter is fetched once per run).

use std::sync::Arc;

use super::common::h;
use super::engine::{PState, PW_EFFECT_CAMERA, Phys, SPS, rate_history, rates_hash};
use super::particle_fx::{PW_CACHE, PW_RATE};
use super::{Buf, EffectCtx, Image, params_key_except};
use crate::emit3d::{self, EmitFrom, Mesh, Sampler};

/// The simulation key's salt (CC Particle World's producer simulation uses 1).
const SALT: u64 = 0x2468_e317_0000_0001;

/// The first random stream of a birth's point (the spawn uses streams 1-12).
const STREAM: u32 = 40;

/// `hist` after a step whose emitter key is `key`.
fn mix(hist: u64, key: u64) -> u64 {
    (hist ^ key).wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_left(29)
}

/// `mesh` (effect pixels) in CC Particle World's units: layer widths from the layer centre.
fn to_world(mesh: Mesh, layer_size: [f64; 2]) -> Mesh {
    let lw = if layer_size[0].is_finite() && layer_size[0] > 0.0 { layer_size[0] } else { 1.0 };
    let (cx, cy) = (layer_size[0] * 0.5, layer_size[1] * 0.5);
    let positions = mesh.positions.iter().map(|p| [((p[0] as f64 - cx) / lw) as f32, ((p[1] as f64 - cy) / lw) as f32, (p[2] as f64 / lw) as f32]).collect();
    Mesh { positions, triangles: mesh.triangles }
}

/// The particles at `ctx.time` born on the Emitter Layer, `None` when the instance emits from its
/// Producer (Emitter ▸ Producer, no layer chosen, or a host without meshes).
pub(super) fn state(ctx: &EffectCtx, phys: &Phys) -> Option<Arc<PState>> {
    let id = emit3d::pw_layer_emitter(ctx)?;
    let host = ctx.env.host?;
    let rates = rate_history(ctx, "birthRate", PW_RATE);
    // Each step's births are placed at the step's end (the state's time after it).
    let times: Vec<f64> = (0..rates.len()).map(|i| (i + 1) as f64 / SPS).collect();
    let (def, keys) = host.layer_mesh_keys(id, &times)?;
    if keys.len() != times.len() {
        return None;
    }
    let mode = EmitFrom::from_index(ctx.params.e(emit3d::PW_EMIT_FROM));
    let key =
        params_key_except(ctx, &Buf { img: Image::new(0, 0), offset: [0.0; 2], scale: 1.0, draw_scale: 1.0 }, SALT ^ def, &[PW_EFFECT_CAMERA, "birthRate"]);
    let mut prefix = Vec::with_capacity(rates.len() + 1);
    prefix.push(0u64);
    for (r, k) in rates.iter().zip(&keys) {
        prefix.push(mix(rates_hash(prefix.last().copied().unwrap_or(0), *r), *k));
    }
    let seed = phys.seed;
    let size = ctx.layer_size;
    // The last step's emitter key and its sampler (`None`: no mesh then, no births).
    let mut cur: Option<(u64, Option<Sampler>)> = None;
    let step = |st: &mut PState, i: u64| {
        let ix = i as usize;
        let k = keys.get(ix).copied().unwrap_or(0);
        if cur.as_ref().is_none_or(|(c, _)| *c != k) {
            let mesh = times.get(ix).and_then(|t| host.layer_mesh(id, *t));
            cur = Some((k, mesh.and_then(|m| Sampler::new(&to_world(m, size), mode))));
        }
        let sampler = cur.as_ref().and_then(|(_, s)| s.as_ref());
        let emit = |pid: u32| sampler.map(|s| s.point(|r| h(pid, STREAM + r, seed)));
        phys.step_emitting(st, i, rates.get(ix).copied().unwrap_or(0.0), Some(&emit));
        st.hist = mix(st.hist, k);
    };
    Some(PW_CACHE.run_where(key, rates.len() as u64, PState::default, step, |s, st| prefix.get(s as usize) == Some(&st.hist)))
}
