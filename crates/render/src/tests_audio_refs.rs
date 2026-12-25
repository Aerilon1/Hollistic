//! An effect that reads another layer (Audio Spectrum's Audio Layer) re-renders when
//! that layer is moved along the timeline, instead of returning stale cached frames.

use std::sync::Arc;

use effectcraft_keyframe::Value;
use effectcraft_project::build::{self, Ids};
use effectcraft_project::{Comp, Footage, FootageKind, ItemId, ItemKind, LayerSource, Project, Solid};
use effectcraft_time::{FrameRate, Tick};

use crate::{FootageSource, Image};

/// A 1 kHz tone from source time 0.5 s to 2 s, silent before.
struct LateTone;
impl FootageSource for LateTone {
    fn frame(&self, _: ItemId, _: &Footage, _: Tick) -> Option<Arc<Image>> {
        None
    }
    fn audio(&self, _: ItemId, _: &Footage, start: Tick, frames: usize, rate: u32) -> Option<Vec<f32>> {
        let t0 = start.seconds();
        Some(
            (0..frames)
                .flat_map(|i| {
                    let t = t0 + i as f64 / rate as f64;
                    let v = if (0.5..2.0).contains(&t) { (2.0 * std::f64::consts::PI * 1000.0 * t).sin() as f32 } else { 0.0 };
                    [v, v]
                })
                .collect(),
        )
    }
}

fn audio_footage() -> Footage {
    Footage {
        path: "x.wav".into(),
        kind: FootageKind::Audio,
        frame_rate: FrameRate::new(25, 1),
        duration: Tick::from_seconds_f64(2.0),
        has_audio: true,
        loop_count: 1,
        pixel_aspect: 1.0,
        ..Default::default()
    }
}

/// A solid running effect `id` on an audio layer that starts at `audio_start` seconds.
fn project(id: &str, audio_start: f64) -> (Project, ItemId) {
    let mut p = Project::default();
    let comp = Comp::new(64, 64, FrameRate::new(25, 1), Tick::from_seconds_f64(4.0));
    let audio = p.add_item("x.wav", effectcraft_color::Label::SeaFoam, None, ItemKind::Footage(audio_footage()));
    let mut a = build::layer(&mut p, &comp, "a", LayerSource::Footage { item: audio }, (64, 64), None);
    a.start_time = Tick::from_seconds_f64(audio_start);
    let sid = p.add_item("S", effectcraft_color::Label::Red, None, ItemKind::Solid(Solid { color: [0.0; 3], width: 64, height: 64, pixel_aspect: 1.0 }));
    let mut s = build::layer(&mut p, &comp, "s", LayerSource::Solid { item: sid }, (64, 64), None);
    let spec = effectcraft_effects::find(id).unwrap();
    let mut next = p.next_id;
    let mut g = effectcraft_effects::instantiate(spec, &mut Ids(&mut next), spec.name, [64.0, 64.0]);
    p.next_id = next;
    g.prop_mut("audioLayer").unwrap().value = Value::Layer(Some(a.id.0));
    s.props.sub_mut("effects").unwrap().children.push(g.into());
    let mut comp = comp;
    comp.layers = vec![s, a].into();
    let cid = p.add_item("C", effectcraft_color::Label::Sandstone, None, ItemKind::Comp(comp.into()));
    (p, cid)
}

fn render(p: &Project, cid: ItemId, t: f64, cache: Option<&crate::LayerCache>) -> Image {
    let mut r = crate::Renderer::new(p, &LateTone, crate::RenderOpts::default());
    r.cache = cache;
    r.comp_frame(cid, Tick::from_seconds_f64(t))
}

fn lit(img: &Image) -> usize {
    img.data.iter().filter(|px| px[0] + px[1] + px[2] > 0.1).count()
}

#[test]
fn moving_the_audio_layer_re_renders_the_spectrum() {
    for id in ["ec.generate.audiospectrum", effectcraft_effects::smooth_spectrum::ID] {
        let cache = crate::LayerCache::default();
        // At 0.8 s the tone plays; after sliding the audio 0.6 s later it hasn't started yet.
        let (before, cid) = project(id, 0.0);
        let loud = render(&before, cid, 0.8, Some(&cache));
        let (after, cid2) = project(id, 0.6);
        assert_eq!(cid, cid2);
        let moved = render(&after, cid, 0.8, Some(&cache));
        let fresh = render(&after, cid, 0.8, None);
        assert!(lit(&loud) > lit(&fresh), "{id}: the tone draws more than silence: {} vs {}", lit(&loud), lit(&fresh));
        assert_eq!(moved.data, fresh.data, "{id}: stale cached frame after moving the audio ({} px vs {} px)", lit(&moved), lit(&fresh));
    }
}
