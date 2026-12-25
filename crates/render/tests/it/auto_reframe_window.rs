//! Auto Reframe keeps only its window: a 16:9 clip reframed in a 9:16 comp
//! and moved half a comp width (what a Push or an In / Out slide does) leaves the half of the
//! frame it moved out of empty. Before, the effect only moved the picture, so the rest of the
//! 16:9 clip came across the frame with it.

use effectcraft_color::Label;
use effectcraft_keyframe::Value;
use effectcraft_project::build::{self, Ids};
use effectcraft_project::{BitDepth, Comp, ItemKind, LayerSource, Project, Solid};
use effectcraft_render::render_frame;
use effectcraft_time::{FrameRate, Tick};

const CW: u32 = 90;
const CH: u32 = 160;
const LW: u32 = 160;
const LH: u32 = 90;

/// A 9:16 comp with a 16:9 solid filled to its height, Auto Reframe on it (analysed: a face at
/// 70 % across), its position moved right by `dx` comp pixels.
fn frame(dx: f64, reframe: bool) -> effectcraft_render::Image {
    let mut p = Project::default();
    p.settings.bit_depth = BitDepth::Bpc32;
    let comp = Comp::new(CW, CH, FrameRate::FPS_30, Tick::from_seconds_f64(2.0));
    let cid = p.add_item("Comp", Label::Sandstone, None, ItemKind::Comp(comp.clone().into()));
    let sid = p.add_item("Solid", Label::Red, None, ItemKind::Solid(Solid { color: [1.0, 0.5, 0.0], width: LW, height: LH, pixel_aspect: 1.0 }));
    let mut l = build::layer(&mut p, &comp, "Solid", LayerSource::Solid { item: sid }, (LW, LH), None);
    let k = CH as f64 / LH as f64 * 100.0;
    l.props.prop_mut("transform/scale").expect("scale").value = Value::Vec3([k, k, 100.0]);
    l.props.prop_mut("transform/position").expect("position").value = Value::Vec3([CW as f64 / 2.0 + dx, CH as f64 / 2.0, 0.0]);
    if reframe {
        let frames: Vec<String> = (0..60).map(|i| format!(r#"{{"t":{},"faces":[{{"b":[0.65,0.3,0.75,0.5],"s":0.9}}]}}"#, i as f64 / 30.0)).collect();
        let analysis = format!(r#"{{"w":{LW},"h":{LH},"frames":[{}],"faces":true}}"#, frames.join(","));
        let spec = effectcraft_effects::find(effectcraft_effects::autoreframe::ID).expect("registered");
        let mut next = p.next_id;
        let mut g = effectcraft_effects::instantiate(spec, &mut Ids(&mut next), spec.name, [LW as f64, LH as f64]);
        p.next_id = next;
        g.prop_mut(effectcraft_effects::autoreframe::ANALYSIS).expect("analysis").value = Value::Str(analysis);
        l.props.sub_mut("effects").expect("effects").children.push(g.into());
    }
    p.comp_mut(cid).expect("comp").layers.push(l);
    render_frame(&p, cid, Tick::from_seconds_f64(1.0), 1.0)
}

/// The fraction of the columns `xs` of `img` that are covered (alpha over a half).
fn covered(img: &effectcraft_render::Image, xs: std::ops::Range<u32>) -> f64 {
    let n = xs.len() as f64 * img.height as f64;
    let on = xs.flat_map(|x| (0..img.height).map(move |y| (x, y))).filter(|&(x, y)| img.get(x as i64, y as i64)[3] > 0.5).count();
    on as f64 / n
}

#[test]
fn a_reframed_clip_moved_half_a_frame_leaves_that_half_empty() {
    // Untransformed, the window is the frame: the clip covers it all.
    let still = frame(0.0, true);
    assert!(covered(&still, 0..CW) > 0.999, "{}", covered(&still, 0..CW));
    // Moved right half a frame: only the right half shows the clip.
    let moved = frame(CW as f64 / 2.0, true);
    let half = CW / 2;
    assert!(covered(&moved, 0..half - 1) < 0.001, "the left half is empty: {}", covered(&moved, 0..half - 1));
    assert!(covered(&moved, half + 1..CW) > 0.999, "the right half shows the clip: {}", covered(&moved, half + 1..CW));
    // Without Auto Reframe the whole 16:9 layer moves (it still covers the frame).
    assert!(covered(&frame(CW as f64 / 2.0, false), 0..CW) > 0.999);
}
