//! What Flicker and Jolt read of their layer's timing
//! ([`effectcraft_effects::on_beat`]): the comp markers inside the layer's span
//! ([`effectcraft_effects::EffectHost::span_markers`]), and the layer cache's term for them and
//! the in point ([`key`]: a trim or a marker edit re-renders a cached layer).

use std::hash::{Hash, Hasher};

use effectcraft_project::Layer;

use crate::eval::EvalCtx;

/// The start times of `ctx.comp`'s markers inside `layer`'s in / out span, as layer times
/// (seconds), in the comp's order.
pub(crate) fn span_markers(ctx: &EvalCtx, layer: &Layer) -> Vec<f64> {
    ctx.comp.markers.iter().filter(|m| m.time >= layer.in_point && m.time < layer.out_point).map(|m| layer.layer_time(m.time).seconds()).collect()
}

/// The layer cache's term for `layer` among its first `effects` effects (all when `None`): its in
/// point and the markers inside its span while an enabled Flicker or Jolt may read them (`None`:
/// none does).
pub(crate) fn key(ctx: &EvalCtx, layer: &Layer, effects: Option<usize>) -> Option<u64> {
    if !layer.switches.effects {
        return None;
    }
    let fx = layer.effects()?;
    let mut reads = fx.groups().take(effects.unwrap_or(usize::MAX)).filter(|g| effectcraft_effects::on_beat::reads_layer_timing(g)).peekable();
    reads.peek()?;
    let markers = reads.any(effectcraft_effects::on_beat::reads_markers);
    let mut h = std::collections::hash_map::DefaultHasher::new();
    layer.in_point.0.hash(&mut h);
    layer.out_point.0.hash(&mut h);
    if markers {
        for t in span_markers(ctx, layer) {
            t.to_bits().hash(&mut h);
        }
    }
    Some(h.finish())
}
