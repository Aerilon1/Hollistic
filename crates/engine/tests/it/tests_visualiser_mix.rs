//! The audio visualisers' Audio Source (Sequence Mix, All Audio Layers), the
//! podcast audiogram and music-reactive looks, and Fit to Frame Width (`effect.fitToFrame`).

use std::sync::{Arc, Mutex};

use effectcraft_keyframe::Value as KV;
use effectcraft_project::mix_heard::{FROM_ALL_LAYERS, FROM_LAYER, FROM_MIX, PARAM};
use effectcraft_project::{Footage, FootageKind, ItemId, ItemKind, LayerId, Project};
use effectcraft_render::{FootageSource, Image};
use effectcraft_time::{FrameRate, Tick};
use serde_json::{Value, json};

use effectcraft_engine::Session;

/// What `mix.wav` plays: the mix of comp `.1` in project `.0` (a snapshot taken by the test).
type MixOf = Arc<Mutex<Option<(Arc<Project>, ItemId)>>>;

/// Two voices (`a.wav` 300 Hz, `b.wav` 1100 Hz), their raw sum (`sum.wav`) and `mix.wav`.
#[derive(Clone, Default)]
struct Voices(MixOf);

fn tone(hz: f64, amp: f64, start: Tick, frames: usize, rate: u32) -> Vec<f32> {
    let t0 = start.seconds();
    (0..frames)
        .flat_map(|i| {
            let v = (amp * (2.0 * std::f64::consts::PI * hz * (t0 + i as f64 / f64::from(rate))).sin()) as f32;
            [v, v]
        })
        .collect()
}

impl FootageSource for Voices {
    fn frame(&self, _: ItemId, _: &Footage, _: Tick) -> Option<Arc<Image>> {
        None
    }
    fn audio(&self, _: ItemId, f: &Footage, start: Tick, frames: usize, rate: u32) -> Option<Vec<f32>> {
        match f.path.as_str() {
            "a.wav" | "vis-pa.wav" => Some(tone(300.0, 0.5, start, frames, rate)),
            "b.wav" => Some(tone(1100.0, 0.4, start, frames, rate)),
            "sum.wav" => Some(tone(300.0, 0.5, start, frames, rate).into_iter().zip(tone(1100.0, 0.4, start, frames, rate)).map(|(a, b)| a + b).collect()),
            "mix.wav" => {
                let (p, cid) = self.0.lock().unwrap().clone()?;
                Some(effectcraft_render::audio::mix_comp(&p, &Voices::default(), None, cid, start, frames, rate))
            }
            _ => None,
        }
    }
}

fn add_audio(s: &mut Session, path: &str) -> u64 {
    let f = Footage {
        path: path.into(),
        kind: FootageKind::Audio,
        frame_rate: FrameRate::new(25, 1),
        duration: Tick::from_seconds_f64(4.0),
        has_audio: true,
        loop_count: 1,
        ..Default::default()
    };
    let item = Arc::make_mut(&mut s.project).add_item(path, effectcraft_color::Label::SeaFoam, None, ItemKind::Footage(f));
    s.execute("layer.addItem", json!({"item": item.0})).unwrap()["layer"].as_u64().unwrap()
}

/// A 160×90 comp with voices A and B (B at −6 dB) and a solid; returns (session, comp, a, b, solid, mix-of).
fn scene() -> (Session, ItemId, u64, u64, u64, MixOf) {
    let voices = Voices::default();
    let mix = voices.0.clone();
    let mut s = Session { footage: Arc::new(voices), ..Default::default() };
    let cid = ItemId(s.execute("comp.new", json!({"name": "Pod", "width": 160, "height": 90, "duration": 4})).unwrap()["comp"].as_u64().unwrap());
    let a = add_audio(&mut s, "a.wav");
    let b = add_audio(&mut s, "b.wav");
    s.execute("prop.set", json!({"layer": b, "path": "audio/levels", "value": [-6.0, -6.0]})).unwrap();
    let solid = s.execute("layer.newSolid", json!({"name": "Wave", "color": "#000000"})).unwrap()["layer"].as_u64().unwrap();
    (s, cid, a, b, solid, mix)
}

fn apply(s: &mut Session, layer: u64, effect: &str) -> u64 {
    s.execute("effect.apply", json!({"effect": effect, "layers": [layer]})).unwrap()["effects"][0].as_u64().unwrap()
}

fn param(s: &Session, cid: ItemId, layer: u64, uid: u64, id: &str) -> KV {
    s.project.comp(cid).unwrap().layer(LayerId(layer)).unwrap().props.find_group(uid).unwrap().prop(id).unwrap().value.clone()
}

fn set(s: &mut Session, layer: u64, uid: u64, id: &str, v: Value) {
    let i = {
        let l = s.active_comp().unwrap().layer(LayerId(layer)).unwrap();
        l.effects().unwrap().groups().position(|g| g.uid == uid).unwrap() + 1
    };
    s.execute("prop.set", json!({"layer": layer, "path": format!("effects/#{i}/{id}"), "value": v})).unwrap();
}

fn frame(s: &Session, cid: ItemId) -> Image {
    s.render(cid, Tick::from_seconds_f64(1.0), Default::default())
}

fn lit(img: &Image) -> usize {
    img.data.iter().filter(|p| p[3] > 0.1 && (p[0] > 0.1 || p[1] > 0.1 || p[2] > 0.1)).count()
}

/// A new visualiser on a layer without sound follows the comp's mix; on a sound layer it keeps
/// drawing that layer (Audio Layer ▸ None, the renderer reads the layer itself).
#[test]
fn a_new_visualiser_follows_the_mix_unless_its_layer_has_sound() {
    let (mut s, cid, a, _, solid, _) = scene();
    for id in ["ec.generate.audiospectrum", "ec.generate.audiowaveform", effectcraft_effects::smooth_spectrum::ID] {
        let on_solid = apply(&mut s, solid, id);
        assert_eq!(param(&s, cid, solid, on_solid, PARAM), KV::Enum(FROM_MIX), "{id} on a solid");
        let on_voice = apply(&mut s, a, id);
        assert_eq!(param(&s, cid, a, on_voice, PARAM), KV::Enum(FROM_LAYER), "{id} on a voice layer");
    }
    // The spec default is Audio Layer: an instance saved in earlier versions reads what it read.
    for id in effectcraft_effects::visualiser::WITH_SOURCE {
        let spec = effectcraft_effects::find(id).unwrap();
        let ps = spec.params.iter().find(|p| p.id == PARAM).unwrap_or_else(|| panic!("{id} has no Audio Source"));
        assert_eq!(ps.default, KV::Enum(FROM_LAYER), "{id}");
        assert_eq!(spec.params.last().map(|p| p.id), Some(PARAM), "{id}: appended, so scripting numbers stay");
    }
}

/// Sequence Mix draws exactly the comp's mix (`render::audio::mix_comp`: B's −6 dB included), and
/// All Audio Layers every layer's own sound summed: the same pixels as an Audio Layer pick of a
/// file holding those samples.
#[test]
fn sequence_mix_draws_the_comps_mix_and_all_layers_the_raw_sum() {
    let (mut s, cid, _, _, solid, mix_of) = scene();
    let uid = apply(&mut s, solid, "ec.generate.audiowaveform");
    set(&mut s, solid, uid, "maximumHeight", json!(40.0));
    *mix_of.lock().unwrap() = Some((s.project.clone(), cid));
    let mix = frame(&s, cid);
    assert!(lit(&mix) > 20, "the mix draws ({} px)", lit(&mix));
    set(&mut s, solid, uid, PARAM, json!(FROM_ALL_LAYERS));
    let all = frame(&s, cid);
    assert_ne!(mix.data, all.data, "B's −6 dB is in the mix, not in the raw sum");

    // The same waveform reading one layer that plays those samples (`mix.wav` plays the snapshot's
    // mix, taken before the layer existed; it goes again before the next round).
    for (file, want, name) in [("mix.wav", &mix, "Sequence Mix"), ("sum.wav", &all, "All Audio Layers")] {
        let m = add_audio(&mut s, file);
        set(&mut s, solid, uid, PARAM, json!(FROM_LAYER));
        set(&mut s, solid, uid, "audioLayer", json!(m));
        assert_eq!(frame(&s, cid).data, want.data, "{name}");
        s.execute("edit.clear", json!({"layers": [m]})).unwrap();
        set(&mut s, solid, uid, PARAM, json!(FROM_ALL_LAYERS));
    }
}

/// The layer cache keys a visualiser hearing the comp by the comp's sound: changing a voice's
/// gain renders the frame again (before the key term it kept the cached waveform).
#[test]
fn changing_a_voices_gain_renders_the_mix_again() {
    for id in ["ec.generate.audiowaveform", "ec.generate.audiospectrum", effectcraft_effects::smooth_spectrum::ID] {
        let (mut s, cid, a, _, solid, _) = scene();
        apply(&mut s, solid, id);
        let before = frame(&s, cid);
        assert_eq!(frame(&s, cid).data, before.data, "{id}: steady");
        s.execute("prop.set", json!({"layer": a, "path": "audio/levels", "value": [-30.0, -30.0]})).unwrap();
        assert_ne!(frame(&s, cid).data, before.data, "{id}: a quieter voice A redraws");
    }
}

/// A comp with a visualiser hearing it counts every layer as heard, so its sound-only layers are
/// never "silent" to the frame caches (a music edit must change the frames' keys).
#[test]
fn a_mix_visualiser_hears_every_layer_of_its_comp() {
    let (mut s, cid, a, b, solid, _) = scene();
    let silent = |s: &Session| s.project.silent_layers(cid, s.project.comp(cid).unwrap(), &s.project.heard_layers());
    assert!(silent(&s).contains(&LayerId(a)) && silent(&s).contains(&LayerId(b)), "nothing draws the voices yet");
    let uid = apply(&mut s, solid, "ec.generate.audiowaveform");
    assert!(silent(&s).is_empty(), "{:?}", silent(&s));
    set(&mut s, solid, uid, PARAM, json!(FROM_LAYER));
    assert!(silent(&s).contains(&LayerId(a)), "Audio Layer ▸ None hears nothing");
}

/// Applying a look keeps Audio Source (a context parameter, like Audio Layer); each built-in
/// visualiser look applies to a solid and draws the voices.
#[test]
fn the_audiogram_and_music_reactive_looks_apply_and_draw() {
    let looks = [
        "ec.generate.audiowaveform/podcast-audiogram",
        "ec.generate.audiospectrum/music-reactive-bars",
        "ec.generate.smoothspectrum/music-reactive-pulse",
        "ec.generate.smoothspectrum/music-reactive-rings",
    ];
    for look in looks {
        let (mut s, cid, _, _, solid, _) = scene();
        assert_eq!(lit(&frame(&s, cid)), 0, "{look}: a black solid");
        let r = s.execute("effect.applyWithLook", json!({"layers": [solid], "look": look})).unwrap();
        let applied = &r["applied"][0];
        assert_eq!(applied["skipped"], json!([]), "{look}: {r}");
        let uid = applied["effect"].as_u64().unwrap();
        assert_eq!(param(&s, cid, solid, uid, PARAM), KV::Enum(FROM_MIX), "{look}: still the mix");
        assert!(lit(&frame(&s, cid)) > 30, "{look}: draws ({} px)", lit(&frame(&s, cid)));
    }
}

/// The audiogram's waveform stays above the captions' default place at full scale in 16:9, 1:1 and
/// 9:16 (bottom-anchored captions: their margin and two lines; a vertical comp's at 65 %).
#[test]
fn the_audiogram_sits_above_the_captions() {
    use effectcraft_project::captions::{Anchor, Mode, Placement, Rules, Style};
    let look = effectcraft_engine::looks::find_builtin("ec.generate.audiowaveform/podcast-audiogram").unwrap();
    let params = look.params();
    let get = |id: &str| params.iter().find(|p| p.path == id).map(|p| p.value.clone()).unwrap();
    let y = get("startPoint").as_vec2()[1];
    assert_eq!(get("endPoint").as_vec2()[1], y);
    assert_eq!((get("startPoint").as_vec2()[0], get("endPoint").as_vec2()[0]), (0.0, 1.0), "frame-wide");
    let reach = get("maximumHeight").as_f64() / look.reference_height().unwrap();
    for (w, h) in [(1920u32, 1080u32), (1080, 1080), (1080, 1920)] {
        let at = Placement::for_comp(w, h);
        let st = Style::for_comp(Mode::Long, w, h);
        let band = f64::from(Rules::for_mode(Mode::Long).lines) * st.size * st.leading;
        let top = match at.anchor {
            Anchor::Bottom => 1.0 - at.margin_y - band,
            Anchor::Custom(c) => c - band * 0.5,
            _ => 0.5,
        };
        assert!(y + reach < top, "{w}×{h}: the waveform reaches {} below the captions' top {top}", y + reach);
    }
}

/// Fit to Frame Width puts the line across the frame at its height: a frame-sized solid's edges,
/// and on a wider solid (a 16:9 layer left in a 1:1 copy) the frame's edges inside it.
#[test]
fn fit_to_frame_width_spans_the_frame_at_the_lines_height() {
    let mut s = Session::default();
    let cid = ItemId(s.execute("comp.new", json!({"name": "Square", "width": 108, "height": 108, "duration": 2})).unwrap()["comp"].as_u64().unwrap());
    for (w, want) in [(108u32, [0.0, 108.0]), (192, [42.0, 150.0])] {
        let solid = s.execute("layer.newSolid", json!({"name": "Wave", "width": w, "height": 108})).unwrap()["layer"].as_u64().unwrap();
        let uid = apply(&mut s, solid, "ec.generate.audiowaveform");
        set(&mut s, solid, uid, "startPoint", json!([20.0, 60.0]));
        set(&mut s, solid, uid, "endPoint", json!([50.0, 80.0]));
        let undo = s.history.undo.len();
        let r = s.execute("effect.fitToFrame", json!({"layer": solid, "effect": uid})).unwrap();
        assert_eq!(s.history.undo.len(), undo + 1, "one undo step");
        assert_eq!(param(&s, cid, solid, uid, "startPoint"), KV::Vec2([want[0], 70.0]), "{w}: {r}");
        assert_eq!(param(&s, cid, solid, uid, "endPoint"), KV::Vec2([want[1], 70.0]), "{w}: {r}");
    }
    // Not a visualiser: an error, nothing changed.
    let solid = s.execute("layer.newSolid", json!({"name": "Blur"})).unwrap()["layer"].as_u64().unwrap();
    let blur = apply(&mut s, solid, "ec.blur.gaussian");
    assert!(s.execute("effect.fitToFrame", json!({"layer": solid, "effect": blur})).is_err());
}

/// All Audio Layers hears a layer inside its in / out span only: a cut
/// sequence's clips each play a part of a longer file (before the review every clip's whole
/// source was summed, trimmed or not).
#[test]
fn all_audio_layers_hears_a_clip_only_inside_its_span() {
    let (mut s, cid, a, b, solid, _) = scene();
    let uid = apply(&mut s, solid, "ec.generate.audiowaveform");
    set(&mut s, solid, uid, "maximumHeight", json!(40.0));
    set(&mut s, solid, uid, PARAM, json!(FROM_ALL_LAYERS));
    let voices = |s: &mut Session, out: f64, audio: bool| {
        let p = Arc::make_mut(&mut s.project);
        for id in [a, b] {
            let l = p.comp_mut(cid).unwrap().layer_mut(LayerId(id)).unwrap();
            (l.out_point, l.switches.audio) = (Tick::from_seconds_f64(out), audio);
        }
        s.bump();
    };
    let heard = frame(&s, cid);
    voices(&mut s, 0.5, false);
    let flat = frame(&s, cid);
    assert_ne!(heard.data, flat.data, "the voices draw at 1 s");
    // Both voices end at 0.5 s: at 1 s nothing plays (as Sequence Mix hears it too).
    voices(&mut s, 0.5, true);
    assert_eq!(frame(&s, cid).data, flat.data, "All Audio Layers: trimmed voices are silent at 1 s");
    set(&mut s, solid, uid, PARAM, json!(FROM_MIX));
    assert_eq!(frame(&s, cid).data, flat.data, "Sequence Mix: the same");
}

/// A visualiser hearing a mix whose cached audio effect isn't built yet
/// draws the dry sound for now: that frame is provisional (the viewer draws it again, the caches
/// don't keep it), and once the chunks land the processed sound draws.
#[test]
fn a_mix_frame_waiting_for_processed_audio_is_provisional() {
    use effectcraft_effects::audio_rack::RackEffect;
    use effectcraft_effects::audio_rack::cached::{TEST_CACHED, install_test_effects};
    use effectcraft_render::ai::{Ticket, with_ticket};
    let _turn = crate::tests_audio_cache::pa_turn();
    install_test_effects();
    let (mut s, cid, _, _, solid, _) = scene();
    // A voice of its own file (its own processed-audio entries) through the cached test effect.
    let v = add_audio(&mut s, "vis-pa.wav");
    let spec = TEST_CACHED.spec();
    let p = Arc::make_mut(&mut s.project);
    let mut next = p.next_id;
    let mut g = effectcraft_effects::instantiate(&spec, &mut effectcraft_project::build::Ids(&mut next), spec.name, [160.0, 90.0]);
    p.next_id = next;
    g.prop_mut("cutoff").unwrap().value = KV::Scalar(150.0);
    p.comp_mut(cid).unwrap().layer_mut(LayerId(v)).unwrap().props.sub_mut("effects").unwrap().children.push(g.into());
    s.bump();
    let uid = apply(&mut s, solid, "ec.generate.audiowaveform");
    assert_eq!(param(&s, cid, solid, uid, PARAM), KV::Enum(FROM_MIX));
    let render = |s: &Session| {
        let t = Arc::new(Ticket::default());
        let img = with_ticket(t.clone(), || frame(s, cid));
        (img, t.is_provisional())
    };
    let (dry, provisional) = render(&s);
    assert!(provisional, "the mix played the voice dry: the frame is provisional");
    s.execute("audio.buildCache", json!({"wait": true, "rate": 48_000})).unwrap();
    let (wet, provisional) = render(&s);
    assert!(!provisional, "every chunk is there");
    assert_ne!(dry.data, wet.data, "the low-passed voice draws");
}
