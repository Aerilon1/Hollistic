//! What an effect receives, for the histograms in Effect Controls (Levels,
//! Curves, the Auto effects).

use std::sync::Arc;

use effectcraft_engine::Session;
use effectcraft_engine::project::{ItemId, Layer, LayerId, Project};
use effectcraft_engine::render::RenderOpts;
use effectcraft_engine::time::Tick;

use crate::ai_retry;

/// The longer side a histogram's picture is rendered at, at least (or full size when smaller).
const SIDE: f64 = 480.0;

/// The render scale for a `w` × `h` picture: the smallest of the preview's resolutions that keeps
/// [`SIDE`] pixels, so the layer cache's frames can serve.
fn scale_for(w: f64, h: f64) -> f64 {
    let side = w.max(h).max(1.0);
    [0.125, 0.25, 0.5].into_iter().find(|s| side * s >= SIDE).unwrap_or(1.0)
}

/// `project` as the adjustment layer `layer` of `cid` sees it before its effect `index`: that effect,
/// the ones after it and every layer in front of it are off. `None` when the layer is gone.
fn below_adjustment(project: &Project, cid: ItemId, layer: LayerId, index: usize) -> Option<Project> {
    let mut p = project.clone();
    let comp = p.comp_mut(cid)?;
    let at = comp.layers.iter().position(|l| l.id == layer)?;
    for l in comp.layers.iter_mut().take(at) {
        l.switches.video = false;
    }
    let fx = comp.layers.iter_mut().nth(at)?.props.sub_mut("effects")?;
    for g in fx.children.iter_mut().filter_map(|c| c.as_group_mut()).skip(index) {
        g.enabled = false;
    }
    Some(p)
}

/// The input of effect `index` of `layer` at comp time `time`, small, as a job that owns what it
/// reads: the layer's masked source with the effects before it, or the comp below an adjustment
/// layer. `None` when there is no picture.
pub(crate) fn job(
    s: &Session,
    cid: ItemId,
    layer: &Layer,
    index: usize,
    time: Tick,
) -> impl FnOnce() -> Option<effectcraft_engine::raster::Image> + Send + 'static {
    let comp = s.project.comp_arc(cid);
    let size = comp
        .as_ref()
        .map(|c| if layer.switches.adjustment { [c.width as f64, c.height as f64] } else { effectcraft_engine::render::effect_bounds(&s.project, c, layer).0 });
    let scale = size.map_or(1.0, |[w, h]| scale_for(w, h));
    let below = layer.switches.adjustment.then(|| below_adjustment(&s.project, cid, layer.id, index)).flatten().map(|p| {
        let opts = RenderOpts { scale, ..Default::default() };
        ai_retry::project_job(s, Arc::new(p), cid, time, opts)
    });
    let plain = (!layer.switches.adjustment).then_some(()).and(comp).map(|comp| ai_retry::layer_job(s, cid, comp, layer.clone(), time, index, scale));
    move || match (below, plain) {
        (Some(render), _) => Some(render()),
        (None, Some(render)) => render().map(|buf| buf.img.clone()),
        (None, None) => None,
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    /// The mean straight red of the input of effect `index`, 0–255.
    fn red(s: &Session, layer: u64, index: usize) -> f32 {
        let cid = s.active_comp_id().unwrap();
        let l = s.active_comp().unwrap().layer(LayerId(layer)).unwrap().clone();
        let img = job(s, cid, &l, index, Tick::ZERO)().expect("a picture");
        let (sum, n) = img.data.iter().filter(|p| p[3] > 0.5).fold((0.0, 0.0), |(a, n), p| (a + p[0] / p[3], n + 1.0));
        sum / n * 255.0
    }

    /// The Levels and Curves histograms showed the finished
    /// composition, so they moved with the very controls they are there to set.
    #[test]
    fn an_effects_input_has_the_effects_before_it_only() {
        let mut s = Session::default();
        s.execute("comp.new", json!({"width": 64, "height": 64, "duration": 1})).unwrap();
        let solid = s.execute("layer.newSolid", json!({"color": "#404040", "width": 64, "height": 64})).unwrap()["layer"].as_u64().unwrap();
        for _ in 0..2 {
            s.execute("effect.apply", json!({"effect": "Invert", "layers": [solid]})).unwrap();
        }
        assert!((red(&s, solid, 0) - 64.0).abs() < 2.0, "the source: {}", red(&s, solid, 0));
        assert!((red(&s, solid, 1) - 191.0).abs() < 2.0, "after the first Invert: {}", red(&s, solid, 1));
        // An adjustment layer's effects work on the layers below it, not on the ones in front.
        let adj = s.execute("layer.newAdjustment", json!({})).unwrap()["layer"].as_u64().unwrap();
        s.execute("effect.apply", json!({"effect": "Invert", "layers": [adj]})).unwrap();
        s.execute("effect.apply", json!({"effect": "Levels", "layers": [adj]})).unwrap();
        let top = s.execute("layer.newSolid", json!({"color": "#ffffff", "width": 64, "height": 64})).unwrap()["layer"].as_u64().unwrap();
        s.execute("layer.arrange", json!({"layers": [top], "to": "front"})).unwrap();
        assert!((red(&s, adj, 0) - 64.0).abs() < 2.0, "the comp below: {}", red(&s, adj, 0));
        assert!((red(&s, adj, 1) - 191.0).abs() < 2.0, "and the adjustment's first effect: {}", red(&s, adj, 1));
    }

    #[test]
    fn the_histogram_renders_at_the_smallest_preview_size_that_is_enough() {
        assert_eq!([scale_for(3840.0, 2160.0), scale_for(1920.0, 1080.0), scale_for(1280.0, 720.0), scale_for(640.0, 360.0)], [0.125, 0.25, 0.5, 1.0]);
        assert_eq!(scale_for(0.0, f64::NAN), 1.0);
    }
}
