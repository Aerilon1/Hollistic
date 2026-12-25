//! The renderer's side of the audio visualisers' Audio Source
//! (`effectcraft_effects::visualiser`): the comp's sound an effect hears
//! ([`effectcraft_effects::EffectHost::comp_audio`]), its term in the layer cache key, and the
//! frame edges "Fit to Frame Width" (`effect.fitToFrame`) fits a visualiser's line to.

use effectcraft_effects::EffectHost;
use effectcraft_project::mix_heard::{FROM_ALL_LAYERS, FROM_MIX, hears_comp};
use effectcraft_project::{Layer, LayerSource};
use effectcraft_time::Tick;

use crate::EvalCtx;
use crate::fx_host::FxHost;

/// Most stereo frames one read returns (the visualisers ask for at most 2^16).
const MAX_FRAMES: usize = 1 << 17;

/// What Audio Source `from` hears of `host`'s comp from comp time `start` (seconds): the comp's
/// mix ([`crate::audio::mix_comp`], nested comps bounded by its depth limit), or every layer's
/// own sound summed (each read as an Audio Layer pick reads it). `None` for another choice.
pub(crate) fn comp_audio(host: &FxHost, from: u32, start: f64, frames: usize, rate: u32) -> Option<Vec<f32>> {
    if frames == 0 || frames > MAX_FRAMES || rate == 0 || !start.is_finite() {
        return None;
    }
    match from {
        FROM_MIX => {
            // A cached audio effect whose chunks aren't built yet plays dry
            // here (and queues them): the frame is provisional, drawn again once they land, not
            // kept with the unprocessed sound under a key that never moves.
            let before = crate::audio::processed_audio::misses().0;
            let mix = crate::audio::mix_comp(host.r.project, host.r.footage, host.r.expr, host.ctx.comp_id, Tick::from_seconds_f64(start), frames, rate);
            if crate::audio::processed_audio::misses().0 != before {
                crate::ai::mark_provisional();
            }
            Some(mix)
        }
        FROM_ALL_LAYERS => {
            let mut out = vec![0.0f32; frames * 2];
            for l in host.ctx.comp.layers.iter().filter(|l| l.switches.audio && matches!(l.source, LayerSource::Footage { .. })) {
                // A layer is heard inside its in / out span only (a cut
                // sequence's clips each play a part of a longer file).
                let at = |t: Tick| ((t.seconds() - start) * f64::from(rate)).ceil().clamp(0.0, frames as f64) as usize;
                let (a, b) = (at(l.in_point), at(l.out_point));
                if a >= b {
                    continue;
                }
                let Some(s) = host.audio(l.id.0, start, frames, rate) else { continue };
                if let (Some(o), Some(s)) = (out.get_mut(a * 2..b * 2), s.get(a * 2..b * 2)) {
                    o.iter_mut().zip(s).for_each(|(o, v)| *o += v);
                }
            }
            Some(out)
        }
        _ => None,
    }
}

/// The layer cache's term for `layer` of `ctx`'s comp: the comp's sound
/// (`processed_audio::comp_sound_key`) while one of its effects hears it. `None`: none does.
pub(crate) fn key(ctx: &EvalCtx, layer: &Layer) -> Option<u128> {
    (layer.switches.effects && hears_comp(layer)).then(|| crate::audio::processed_audio::comp_sound_key(ctx.project, ctx.comp_id))
}

/// "Fit to Frame Width": the comp frame's left and right edges in `layer`'s effect space on the
/// horizontal line at effect-space height `y` (where that line crosses the frame's left and right
/// sides, through the layer's transform at `ctx`'s time). `None`: the layer can't be inverted
/// (scaled to zero) or the line is vertical in the comp.
pub fn frame_edges(ctx: &EvalCtx, layer: &Layer, y: f64) -> Option<[f64; 2]> {
    let to_comp = ctx.effect_to_comp(layer);
    let to_fx = to_comp.inverse()?;
    let w = f64::from(ctx.comp.width);
    // Two points of the baseline in the comp; the frame's sides are x = 0 and x = w.
    let (p, q) = (to_comp.apply(effectcraft_geom::vec2(0.0, y)), to_comp.apply(effectcraft_geom::vec2(1.0, y)));
    let dx = q.x - p.x;
    if !dx.is_finite() || dx.abs() < 1e-9 {
        return None;
    }
    let at = |x: f64| {
        let t = (x - p.x) / dx;
        to_fx.apply(effectcraft_geom::vec2(x, p.y + (q.y - p.y) * t)).x
    };
    Some([at(0.0), at(w)])
}
