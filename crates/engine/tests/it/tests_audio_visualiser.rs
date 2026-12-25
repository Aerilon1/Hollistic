//! Audio Spectrum, Audio Waveform and Smooth Spectrum applied straight to an audio
//! layer draw that layer's sound on it, as if it were a comp-sized solid.

use std::sync::Arc;

use effectcraft_keyframe::Value as KV;
use effectcraft_project::{Footage, FootageKind, ItemId, ItemKind, LayerId};
use effectcraft_render::{FootageSource, Image};
use effectcraft_time::{FrameRate, Tick};
use serde_json::json;

use effectcraft_engine::Session;

/// A 600 Hz tone, both channels.
struct Tone;
impl FootageSource for Tone {
    fn frame(&self, _: ItemId, _: &Footage, _: Tick) -> Option<Arc<Image>> {
        None
    }
    fn audio(&self, _: ItemId, _: &Footage, start: Tick, frames: usize, rate: u32) -> Option<Vec<f32>> {
        let t0 = start.seconds();
        Some(
            (0..frames)
                .flat_map(|i| {
                    let v = (0.6 * (2.0 * std::f64::consts::PI * 600.0 * (t0 + i as f64 / rate as f64)).sin()) as f32;
                    [v, v]
                })
                .collect(),
        )
    }
}

/// A 160×90 comp holding one audio layer; returns (session, comp, layer).
fn scene() -> (Session, ItemId, u64) {
    let mut s = Session { footage: Arc::new(Tone), ..Default::default() };
    let cid = s.execute("comp.new", json!({"name": "Main", "width": 160, "height": 90, "duration": 4})).unwrap()["comp"].as_u64().unwrap();
    s.execute("sequence.convert", json!({"on": false})).unwrap(); // comp.new makes a sequence; Duplicate copies a layer in place
    let f = Footage {
        path: "engine-visualiser-tone.wav".into(),
        kind: FootageKind::Audio,
        frame_rate: FrameRate::new(25, 1),
        duration: Tick::from_seconds_f64(4.0),
        has_audio: true,
        loop_count: 1,
        ..Default::default()
    };
    let item = Arc::make_mut(&mut s.project).add_item("Tone", effectcraft_color::Label::SeaFoam, None, ItemKind::Footage(f));
    let layer = s.execute("layer.addItem", json!({"item": item.0})).unwrap()["layer"].as_u64().unwrap();
    (s, ItemId(cid), layer)
}

fn lit(img: &Image) -> usize {
    img.data.iter().filter(|p| p[3] > 0.5).count()
}

fn frame(s: &Session, cid: ItemId) -> Image {
    s.render(cid, Tick::from_seconds_f64(1.0), Default::default())
}

#[test]
fn a_visualiser_on_an_audio_layer_draws_its_own_sound() {
    for id in ["ec.generate.audiospectrum", "ec.generate.audiowaveform", effectcraft_effects::smooth_spectrum::ID] {
        let (mut s, cid, layer) = scene();
        assert_eq!(lit(&frame(&s, cid)), 0, "{id}: a plain audio layer has no pixels");
        let r = s.execute("effect.apply", json!({"effect": id, "layers": [layer]})).unwrap();
        let uid = r["effects"][0].as_u64().unwrap();
        let l = s.project.comp(cid).unwrap().layer(LayerId(layer)).unwrap().clone();
        let fx = l.props.find_group(uid).unwrap();
        assert_eq!(fx.prop("audioLayer").unwrap().value, KV::Layer(None), "{id}: no stored id; the renderer reads the layer itself");
        let anchor = l.props.sub("transform").and_then(|t| t.prop("anchor")).unwrap().value.as_vec2();
        assert_eq!(anchor, [80.0, 45.0], "{id}: the canvas is centred like a comp-sized solid");
        assert_eq!(effectcraft_render::source_size(&s.project, &l), (160, 90));
        let img = frame(&s, cid);
        assert!(lit(&img) > 20, "{id}: draws the tone ({} px)", lit(&img));

        // One undo removes the effect and restores the layer.
        s.execute("edit.undo", json!({})).unwrap();
        let l = s.project.comp(cid).unwrap().layer(LayerId(layer)).unwrap();
        assert!(l.effects().is_some_and(|fx| fx.groups().next().is_none()), "{id}");
        assert_eq!(l.props.sub("transform").and_then(|t| t.prop("anchor")).unwrap().value.as_vec2(), [0.0, 0.0]);
        assert_eq!(lit(&frame(&s, cid)), 0, "{id}");
    }
}

#[test]
fn turning_the_visualiser_off_hides_the_canvas_and_other_layers_are_unchanged() {
    let (mut s, cid, layer) = scene();
    let r = s.execute("effect.apply", json!({"effect": effectcraft_effects::smooth_spectrum::ID, "layers": [layer]})).unwrap();
    let uid = r["effects"][0].as_u64().unwrap();
    assert!(lit(&frame(&s, cid)) > 20);
    s.execute("effect.toggle", json!({"layer": layer, "effect": uid})).unwrap();
    assert_eq!(lit(&frame(&s, cid)), 0, "a disabled visualiser leaves a plain audio layer");
    // A visualiser on a solid keeps the solid's own anchor; and reads the
    // comp's only sound (it started at None).
    s.execute("layer.newSolid", json!({"name": "S", "color": [0.0, 0.0, 0.0, 1.0]})).unwrap();
    let solid = s.project.comp(cid).unwrap().layers.iter().find(|l| l.name == "S").unwrap().id;
    let r = s.execute("effect.apply", json!({"effect": "ec.generate.audiospectrum", "layers": [solid.0]})).unwrap();
    let l = s.project.comp(cid).unwrap().layer(solid).unwrap();
    let fx = l.props.find_group(r["effects"][0].as_u64().unwrap()).unwrap();
    assert_eq!(fx.prop("audioLayer").unwrap().value, KV::Layer(Some(layer)));
}

/// A duplicate of the audio layer visualises its own copy of the sound: deleting the original
/// leaves it drawing.
#[test]
fn a_duplicated_audio_visualiser_layer_reads_its_own_audio() {
    let (mut s, cid, layer) = scene();
    s.execute("effect.apply", json!({"effect": effectcraft_effects::smooth_spectrum::ID, "layers": [layer]})).unwrap();
    s.execute("layer.select", json!({"layers": [layer]})).unwrap();
    s.execute("edit.duplicate", json!({})).unwrap();
    assert_eq!(s.project.comp(cid).unwrap().layers.len(), 2);
    s.execute("edit.clear", json!({"layers": [layer]})).unwrap();
    let left = s.project.comp(cid).unwrap().layers.clone();
    assert_eq!(left.len(), 1);
    assert_ne!(left[0].id.0, layer);
    assert!(lit(&frame(&s, cid)) > 20, "the copy still draws its sound");
}

/// However the audio layer was placed (its transform never showed before), the first visualiser
/// centres it: the canvas covers the comp exactly, the spectrum's baseline at 75 % height.
#[test]
fn the_first_visualiser_centres_a_moved_audio_layer() {
    let (mut s, cid, layer) = scene();
    s.execute("prop.set", json!({"layer": layer, "path": "transform/position", "value": [0.0, 0.0]})).unwrap();
    s.execute("prop.set", json!({"layer": layer, "path": "transform/anchor", "value": [7.0, 3.0]})).unwrap();
    s.execute("effect.apply", json!({"effect": effectcraft_effects::smooth_spectrum::ID, "layers": [layer], "comp": cid.0})).unwrap();
    let l = s.project.comp(cid).unwrap().layer(LayerId(layer)).unwrap().clone();
    let tr = l.props.sub("transform").unwrap();
    assert_eq!(tr.prop("anchor").unwrap().value.as_vec2(), [80.0, 45.0]);
    assert_eq!(tr.prop("position").unwrap().value.as_vec2(), [80.0, 45.0]);
    let img = frame(&s, cid);
    let rows: Vec<u32> = (0..img.height).filter(|&y| (0..img.width).any(|x| img.get(x as i64, y as i64)[3] > 0.5)).collect();
    let cols: Vec<u32> = (0..img.width).filter(|&x| (0..img.height).any(|y| img.get(x as i64, y as i64)[3] > 0.5)).collect();
    let (top, bottom) = (rows.first().copied().unwrap(), rows.last().copied().unwrap());
    let (left, right) = (cols.first().copied().unwrap(), cols.last().copied().unwrap());
    assert!((66..=68).contains(&bottom), "the baseline sits at 75 % of 90 px: {top}..{bottom}");
    assert!(left >= 16 && right <= 144, "inside the 10 %..90 % span: {left}..{right}");
    // A second visualiser keeps a transform the user has set since.
    s.execute("prop.set", json!({"layer": layer, "path": "transform/position", "value": [10.0, 20.0]})).unwrap();
    s.execute("effect.apply", json!({"effect": "ec.generate.audiowaveform", "layers": [layer], "comp": cid.0})).unwrap();
    let l = s.project.comp(cid).unwrap().layer(LayerId(layer)).unwrap();
    assert_eq!(l.props.sub("transform").unwrap().prop("position").unwrap().value.as_vec2(), [10.0, 20.0]);
}

/// The second visualiser on a layer ticks Composite On Original, because
/// both draw on transparent and the second would otherwise erase the first. The first stays off.
#[test]
fn a_second_visualiser_on_a_layer_composites_on_the_original() {
    let (mut s, cid, layer) = scene();
    let mut applied = vec![];
    for id in ["ec.generate.audiowaveform", "ec.generate.audiowaveform", "ec.generate.audiospectrum"] {
        let r = s.execute("effect.apply", json!({"effect": id, "layers": [layer], "comp": cid.0})).unwrap();
        applied.push(r["effects"][0].as_u64().unwrap());
    }
    let l = s.project.comp(cid).unwrap().layer(LayerId(layer)).unwrap();
    let on: Vec<KV> = applied.iter().map(|u| l.props.find_group(*u).unwrap().prop("compositeOnOriginal").unwrap().value.clone()).collect();
    assert_eq!(on, vec![KV::Bool(false), KV::Bool(true), KV::Bool(true)]);
}
