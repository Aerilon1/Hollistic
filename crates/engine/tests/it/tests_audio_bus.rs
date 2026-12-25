//! `audio.bus.*`, `tracks.set {pan}` and the bus layers' hygiene in sequences (lanes,
//! track add / delete, clip commands, Pre-compose, Alt-click switches, Trim to Content, the
//! loudness measurement).

use std::sync::Arc;

use effectcraft_project::audio_mix::AudioBus;
use effectcraft_project::edit_sequence::{self, BarKind};
use effectcraft_project::{Footage, FootageKind, Layer, LayerId};
use effectcraft_time::{FrameRate, Tick};
use serde_json::{Value, json};

use effectcraft_engine::Session;

/// `*.wav`: 10 s of sound; anything else: 10 s of picture and sound.
struct Media;
impl effectcraft_engine::Importer for Media {
    fn probe(&self, path: &str) -> std::result::Result<Footage, String> {
        let audio_only = path.ends_with(".wav");
        Ok(Footage {
            path: path.to_string(),
            kind: if audio_only { FootageKind::Audio } else { FootageKind::Video },
            width: 64,
            height: 36,
            frame_rate: FrameRate::FPS_30,
            duration: Tick::from_seconds_f64(10.0),
            has_video: !audio_only,
            has_audio: true,
            loop_count: 1,
            ..Default::default()
        })
    }
}

/// A 60 s master sequence with two audio tracks and a 10 s sound clip on each (A1 at 0 s, A2 at
/// 2 s): (session, the A1 clip, the A2 clip).
fn session() -> (Session, LayerId, LayerId) {
    let mut s = Session { importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("project.setup", json!({"name": "Master", "width": 64, "height": 36, "frameRate": 30, "duration": 60, "videoTracks": 1, "audioTracks": 2}))
        .unwrap();
    let item = s.execute("file.import", json!({"paths": ["/m/voice.wav"]})).unwrap()["items"][0].as_u64().unwrap();
    let a = LayerId(s.execute("clip.add", json!({"item": item, "lane": 0, "time": 0})).unwrap()["layer"].as_u64().unwrap());
    let b = LayerId(s.execute("clip.add", json!({"item": item, "lane": 1, "time": 2})).unwrap()["layer"].as_u64().unwrap());
    (s, a, b)
}

fn layer(s: &Session, id: LayerId) -> Option<Layer> {
    s.active_comp().and_then(|c| c.layer(id)).cloned()
}

fn bus_of(s: &Session, key: AudioBus) -> Option<Layer> {
    s.active_comp().and_then(|c| c.layers.iter().find(|l| l.audio_bus == Some(key)).cloned())
}

fn undo_len(s: &Session) -> usize {
    s.history.undo.len()
}

fn id_of(v: &Value) -> LayerId {
    LayerId(v["layer"].as_u64().unwrap())
}

#[test]
fn add_effect_is_one_undo_step_with_stable_ids() {
    let (mut s, _, _) = session();
    let n = undo_len(&s);
    let r = s.execute("audio.bus.addEffect", json!({"track": 0, "effect": "ec.audio.limiter"})).unwrap();
    assert_eq!(undo_len(&s), n + 1, "one step");
    let id = id_of(&r);
    let uid = r["effects"][0].as_u64().unwrap();
    let bus = layer(&s, id).unwrap();
    assert_eq!(bus.audio_bus, Some(AudioBus::Track(0)));
    assert_eq!(bus.name, "A1 Bus");
    assert!(bus.switches.shy);
    assert_eq!(bus.label, effectcraft_color::Label::SeaFoam);
    assert!(bus.props.sub("audio").is_some(), "the bus has Audio Levels");
    assert_eq!(s.active_comp().unwrap().layers.last().map(|l| l.id), Some(id), "at the bottom of the stack");
    assert!(bus.effects().unwrap().groups().any(|g| g.uid == uid));
    s.execute("edit.undo", json!({})).unwrap();
    assert!(layer(&s, id).is_none(), "undo removes the bus and its effect");
    s.execute("edit.redo", json!({})).unwrap();
    let bus = layer(&s, id).expect("redo brings the bus back with its id");
    assert!(bus.effects().unwrap().groups().any(|g| g.uid == uid), "and the effect with its id");
}

#[test]
fn ensure_returns_the_same_bus_and_adds_one_step_once() {
    let (mut s, _, _) = session();
    let n = undo_len(&s);
    let a = id_of(&s.execute("audio.bus.ensure", json!({"master": true})).unwrap());
    let b = id_of(&s.execute("audio.bus.ensure", json!({"master": true})).unwrap());
    assert_eq!(a, b);
    assert_eq!(undo_len(&s), n + 1);
    assert_eq!(layer(&s, a).unwrap().name, "Master Audio");
    let c = id_of(&s.execute("audio.bus.select", json!({"master": true})).unwrap());
    assert_eq!(c, a);
    assert_eq!(s.state.selected_layers, vec![a]);
}

#[test]
fn bus_errors() {
    let (mut s, _, _) = session();
    let e = s.execute("audio.bus.ensure", json!({"track": 2})).unwrap_err().to_string();
    assert!(e.contains("no audio track 3"), "{e}");
    let e = s.execute("audio.bus.ensure", json!({})).unwrap_err().to_string();
    assert!(e.contains("master"), "{e}");
    let e = s.execute("audio.bus.ensure", json!({"track": 0, "master": true})).unwrap_err().to_string();
    assert!(e.contains("not both"), "{e}");
    let e = s.execute("audio.bus.addEffect", json!({"master": true, "effect": "Gaussian Blur"})).unwrap_err().to_string();
    assert!(e.contains("not an audio effect"), "{e}");
    let e = s.execute("audio.bus.remove", json!({"master": true})).unwrap_err().to_string();
    assert!(e.contains("no Master Audio"), "{e}");
    s.execute("comp.new", json!({"name": "Plain", "width": 64, "height": 36, "duration": 2, "frameRate": 30})).unwrap();
    s.execute("sequence.convert", json!({"on": false})).unwrap(); // comp.new makes a sequence; this tests a plain comp
    let e = s.execute("audio.bus.ensure", json!({"track": 0})).unwrap_err().to_string();
    assert!(e.contains("sequences"), "{e}");
    assert!(s.execute("audio.bus.ensure", json!({"master": true})).is_ok(), "a composition has a master bus");
}

#[test]
fn a_pan_drag_with_merge_is_one_step() {
    let (mut s, _, _) = session();
    let n = undo_len(&s);
    for v in [-10.0, -40.0, -250.0] {
        s.execute("tracks.set", json!({"audio": true, "index": 1, "pan": v, "merge": "pan-drag"})).unwrap();
    }
    assert_eq!(undo_len(&s), n + 1);
    let pan = |s: &Session| s.active_comp().unwrap().edit.as_ref().unwrap().audio_tracks[1].pan;
    assert_eq!(pan(&s), -100.0, "clamped");
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(pan(&s), 0.0);
    let e = s.execute("tracks.set", json!({"index": 0, "pan": 10})).unwrap_err().to_string();
    assert!(e.contains("audio tracks"), "{e}");
}

#[test]
fn adding_an_audio_track_below_moves_the_bus_with_its_clips() {
    let (mut s, a, _) = session();
    s.execute("audio.bus.ensure", json!({"track": 0})).unwrap();
    s.execute("audio.bus.ensure", json!({"track": 1})).unwrap();
    let b0 = bus_of(&s, AudioBus::Track(0)).unwrap().id;
    s.execute("tracks.add", json!({"audio": true, "at": 0})).unwrap();
    assert_eq!(layer(&s, a).unwrap().clip.unwrap().audio, Some(1));
    assert_eq!(layer(&s, b0).unwrap().audio_bus, Some(AudioBus::Track(1)), "the A1 bus follows its track to A2");
    assert_eq!(bus_of(&s, AudioBus::Track(2)).map(|l| l.name), Some("A2 Bus".to_string()));
    assert!(bus_of(&s, AudioBus::Track(0)).is_none());
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(layer(&s, b0).unwrap().audio_bus, Some(AudioBus::Track(0)));
}

#[test]
fn deleting_an_audio_track_deletes_its_bus_and_moves_the_next_down() {
    let (mut s, _, _) = session();
    let a1 = id_of(&s.execute("audio.bus.ensure", json!({"track": 0})).unwrap());
    let a2 = id_of(&s.execute("audio.bus.ensure", json!({"track": 1})).unwrap());
    s.execute("tracks.delete", json!({"audio": true, "index": 0, "clips": true})).unwrap();
    assert!(layer(&s, a1).is_none(), "the A1 bus goes with A1");
    assert_eq!(layer(&s, a2).unwrap().audio_bus, Some(AudioBus::Track(0)));
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(layer(&s, a1).unwrap().audio_bus, Some(AudioBus::Track(0)));
    assert_eq!(layer(&s, a2).unwrap().audio_bus, Some(AudioBus::Track(1)));
}

#[test]
fn a_bus_is_never_a_clip() {
    let (mut s, a, _) = session();
    let bus = id_of(&s.execute("audio.bus.ensure", json!({"track": 0})).unwrap());
    let comp = s.active_comp().unwrap();
    let lay = edit_sequence::layout(&s.project, comp);
    assert!(lay.bars_of(bus).next().is_none(), "no bar, no FX bar");
    assert!(lay.bars_of(a).any(|b| b.kind == BarKind::Audio));
    let sel = s.execute("tracks.selectAll", json!({"audio": true, "lane": 0})).unwrap();
    assert_eq!(sel["layers"], json!([a.0]), "Select All on the track leaves the bus alone");
    let e = s.execute("clip.delete", json!({"layers": [bus.0]}));
    assert!(e.is_err(), "clip commands refuse a bus");
    assert!(layer(&s, bus).is_some());
}

#[test]
fn trim_to_content_ignores_the_master_bus() {
    let (mut s, _, _) = session();
    s.execute("audio.bus.ensure", json!({"master": true})).unwrap();
    let r = s.execute("sequence.trimToContent", json!({})).unwrap();
    assert!((r["duration"].as_f64().unwrap() - 12.0).abs() < 1e-6, "{r}");
    let master = bus_of(&s, AudioBus::Master).unwrap();
    assert_eq!(master.out_point, s.active_comp().unwrap().duration, "the bus follows the new end");
}

#[test]
fn a_duplicated_master_bus_is_inert() {
    let (mut s, _, _) = session();
    let m = id_of(&s.execute("audio.bus.addEffect", json!({"master": true, "effect": "ec.audio.limiter"})).unwrap());
    s.state.selected_props.clear();
    s.execute("edit.duplicate", json!({"layers": [m.0]})).unwrap();
    let list = s.execute("audio.bus.list", json!({})).unwrap();
    let buses = list["buses"].as_array().unwrap();
    assert_eq!(buses.len(), 2, "{list}");
    // Listed in stack order: the first one is used, the other is inert.
    assert_eq!(buses[0]["live"], json!(true), "{list}");
    assert_eq!(buses[1]["live"], json!(false), "{list}");
    assert!(buses[1]["inert"].as_str().is_some_and(|w| w.contains("duplicate")), "{list}");
    assert_eq!(buses[0]["effects"][0]["effect"], json!("ec.audio.limiter"));
    // The commands address the live one.
    let live = LayerId(buses[0]["layer"].as_u64().unwrap());
    assert_eq!(id_of(&s.execute("audio.bus.ensure", json!({"master": true})).unwrap()), live);
}

/// `audio.bus.removeInert` deletes the duplicates the mixdown skips (one undo step),
/// leaves the live bus and its effects, and is a no-op without any.
#[test]
fn remove_inert_deletes_only_the_duplicates_in_one_step() {
    let (mut s, _, _) = session();
    let n = undo_len(&s);
    let r = s.execute("audio.bus.removeInert", json!({})).unwrap();
    assert_eq!(r["removed"], json!([]));
    assert_eq!(undo_len(&s), n, "nothing inert: no undo step");
    let m = id_of(&s.execute("audio.bus.addEffect", json!({"master": true, "effect": "ec.audio.limiter"})).unwrap());
    s.state.selected_props.clear();
    s.execute("edit.duplicate", json!({"layers": [m.0]})).unwrap();
    let list = s.execute("audio.bus.list", json!({})).unwrap();
    let live = list["buses"][0]["layer"].as_u64().unwrap();
    let dup = list["buses"][1]["layer"].as_u64().unwrap();
    assert_eq!(list["buses"][1]["live"], json!(false), "{list}");
    let n = undo_len(&s);
    let r = s.execute("audio.bus.removeInert", json!({})).unwrap();
    assert_eq!(r["removed"], json!([dup]));
    assert_eq!(undo_len(&s), n + 1, "one undo step");
    assert!(layer(&s, LayerId(live)).is_some() && layer(&s, LayerId(dup)).is_none());
    assert_eq!(bus_of(&s, AudioBus::Master).map(|l| l.id.0), Some(live));
    s.execute("edit.undo", json!({})).unwrap();
    assert!(layer(&s, LayerId(dup)).is_some(), "undo brings the duplicate back");
}

/// A comp converted back from a sequence keeps its track buses inert; removing the
/// inert buses takes them and leaves the master working.
#[test]
fn remove_inert_takes_the_track_buses_of_a_converted_back_comp() {
    let (mut s, _, _) = session();
    s.execute("audio.bus.ensure", json!({"track": 0})).unwrap();
    s.execute("audio.bus.ensure", json!({"master": true})).unwrap();
    s.execute("sequence.convert", json!({"on": false})).unwrap();
    let r = s.execute("audio.bus.removeInert", json!({})).unwrap();
    assert_eq!(r["removed"].as_array().map(Vec::len), Some(1), "{r}");
    assert!(bus_of(&s, AudioBus::Track(0)).is_none() && bus_of(&s, AudioBus::Master).is_some());
}

#[test]
fn pre_compose_refuses_a_bus_and_changes_nothing() {
    let (mut s, a, _) = session();
    let bus = id_of(&s.execute("audio.bus.ensure", json!({"master": true})).unwrap());
    let before = s.project.clone();
    let n = undo_len(&s);
    let e = s.execute("layer.precompose", json!({"layers": [a.0, bus.0], "name": "Inner"})).unwrap_err().to_string();
    assert!(e.contains("Bus layers stay in their comp"), "{e}");
    assert!(Arc::ptr_eq(&s.project, &before) || *s.project == *before, "nothing changed");
    assert_eq!(undo_len(&s), n);
}

#[test]
fn alt_click_solo_leaves_buses_alone() {
    let (mut s, a, _) = session();
    let t = id_of(&s.execute("audio.bus.ensure", json!({"track": 1})).unwrap());
    let m = id_of(&s.execute("audio.bus.ensure", json!({"master": true})).unwrap());
    for sw in ["audio", "solo"] {
        s.execute("layer.setSwitch", json!({"layers": [a.0], "switch": sw, "others": true})).unwrap();
        for id in [t, m] {
            let l = layer(&s, id).unwrap();
            assert!(l.switches.audio && !l.switches.solo, "{sw}: the bus switches are unchanged");
        }
    }
}

#[test]
fn converting_back_to_a_composition_keeps_track_buses_inert_and_the_master_working() {
    let (mut s, _, _) = session();
    s.execute("audio.bus.ensure", json!({"track": 0})).unwrap();
    s.execute("audio.bus.ensure", json!({"master": true})).unwrap();
    let r = s.execute("sequence.convert", json!({"on": false})).unwrap();
    assert!(r["note"].as_str().is_some_and(|n| n.contains("1 track bus")), "{r}");
    let list = s.execute("audio.bus.list", json!({})).unwrap();
    let buses = list["buses"].as_array().unwrap();
    assert_eq!(buses.len(), 2);
    for b in buses {
        assert_eq!(b["live"].as_bool().unwrap(), b["bus"] == json!("master"), "{list}");
    }
}

#[test]
fn remove_deletes_the_bus_as_one_step() {
    let (mut s, _, _) = session();
    let m = id_of(&s.execute("audio.bus.addEffect", json!({"master": true, "effect": "ec.audio.limiter"})).unwrap());
    s.state.selected_layers = vec![m];
    let n = undo_len(&s);
    s.execute("audio.bus.remove", json!({"master": true})).unwrap();
    assert!(layer(&s, m).is_none());
    assert!(s.state.selected_layers.is_empty());
    assert_eq!(undo_len(&s), n + 1);
    s.execute("edit.undo", json!({})).unwrap();
    assert!(layer(&s, m).is_some());
}

#[test]
fn ripple_all_moves_fx_layers_past_a_bus_and_leaves_the_bus() {
    let (mut s, a, b) = session();
    let bus = id_of(&s.execute("audio.bus.ensure", json!({"master": true})).unwrap());
    // A Null (FX lane) starting at 15 s.
    let null = LayerId(s.execute("layer.newNull", json!({"name": "Ctl"})).unwrap()["layer"].as_u64().unwrap());
    s.edit("place", None, |p, st| {
        let l = p.comp_mut(st.active_comp.unwrap()).unwrap().layer_mut(null).unwrap();
        l.start_time = Tick::from_seconds_f64(15.0);
        l.in_point = Tick::from_seconds_f64(15.0);
        l.out_point = Tick::from_seconds_f64(20.0);
        Ok(())
    })
    .unwrap();
    s.execute("sequence.settings", json!({"ripple": "all"})).unwrap();
    s.execute("clip.delete", json!({"layers": [a.0]})).unwrap();
    let span = |s: &Session, id: LayerId| layer(s, id).map(|l| (l.in_point.seconds(), l.out_point.seconds())).unwrap();
    assert!((span(&s, b).0 - 0.0).abs() < 1e-6, "the A2 clip closes up: {:?}", span(&s, b));
    assert!((span(&s, null).0 - 5.0).abs() < 1e-6, "the bus doesn't hold the FX lane back: {:?}", span(&s, null));
    let end = s.active_comp().unwrap().duration.seconds();
    assert_eq!(span(&s, bus), (0.0, end), "the bus stays put, spanning the sequence");
}

/// `audio.bus.select` with neither `track` nor `master` opens the bus of the selected
/// clip's audio lane; with no such clip selected it says what to do and changes nothing.
#[test]
fn select_without_a_target_opens_the_selected_clips_track() {
    let (mut s, _, b) = session();
    // `clip.add` selects the clip it adds: start with nothing selected.
    s.state.selected_layers.clear();
    let n = undo_len(&s);
    let e = s.execute("audio.bus.select", json!({})).unwrap_err().to_string();
    assert!(e.contains("select a clip on an audio track"), "{e}");
    assert_eq!(undo_len(&s), n, "nothing changed");
    s.execute("layer.select", json!({"layers": [b.0]})).unwrap();
    let id = id_of(&s.execute("audio.bus.select", json!({})).unwrap());
    assert_eq!(layer(&s, id).unwrap().audio_bus, Some(AudioBus::Track(1)), "the A2 bus");
    assert_eq!(s.state.selected_layers, vec![id]);
    // The bus itself is selected now: no clip, so the next call errors again.
    assert!(s.execute("audio.bus.select", json!({})).is_err());
}

/// The first move of the Master fader makes the bus and sets the level in one undo
/// step; a drag with a `merge` key stays that one step; the level is a constant.
#[test]
fn set_level_makes_the_bus_and_sets_it_in_one_step() {
    let (mut s, _, _) = session();
    let n = undo_len(&s);
    let r = s.execute("audio.bus.setLevel", json!({"master": true, "db": -6.0, "merge": "mixer.master.fader"})).unwrap();
    assert_eq!(undo_len(&s), n + 1, "making the bus and setting it is one step");
    let bus = layer(&s, id_of(&r)).unwrap();
    assert_eq!(bus.audio_bus, Some(AudioBus::Master));
    assert_eq!(edit_sequence::level_db(&bus), Some(-6.0));
    for db in [-9.0, -12.5, -20.0] {
        s.execute("audio.bus.setLevel", json!({"master": true, "db": db, "merge": "mixer.master.fader"})).unwrap();
    }
    assert_eq!(undo_len(&s), n + 1, "the drag folds into the first step");
    assert_eq!(edit_sequence::level_db(&bus_of(&s, AudioBus::Master).unwrap()), Some(-20.0));
    assert!(!bus_of(&s, AudioBus::Master).unwrap().props.prop(edit_sequence::LEVELS).unwrap().is_animated(), "a constant level (the render fast path)");
    s.execute("edit.undo", json!({})).unwrap();
    assert!(bus_of(&s, AudioBus::Master).is_none(), "one undo removes the bus again");
    // A track bus, and values beyond the fader's range are clamped.
    let r = s.execute("audio.bus.setLevel", json!({"track": 1, "db": 40.0})).unwrap();
    assert_eq!(edit_sequence::level_db(&layer(&s, id_of(&r)).unwrap()), Some(12.0));
    let e = s.execute("audio.bus.setLevel", json!({"track": 1})).unwrap_err().to_string();
    assert!(e.contains("db"), "{e}");
}

/// A bus level with keyframes is refused and left alone.
#[test]
fn set_level_refuses_keyed_levels() {
    let (mut s, _, _) = session();
    let id = id_of(&s.execute("audio.bus.ensure", json!({"master": true})).unwrap());
    let cid = s.active_comp_id().unwrap();
    s.edit("test: key the master level", None, |p, _| {
        let l = p.comp_mut(cid).and_then(|c| c.layers.iter_mut().find(|l| l.id == id)).ok_or(effectcraft_engine::EngineError::NoComp)?;
        l.props.prop_mut(edit_sequence::LEVELS).ok_or(effectcraft_engine::EngineError::NoComp)?.keys =
            vec![effectcraft_engine::keyframe::Keyframe::new(Tick::ZERO, effectcraft_engine::keyframe::Value::Vec2([0.0, 0.0]))];
        Ok(())
    })
    .unwrap();
    let n = undo_len(&s);
    let e = s.execute("audio.bus.setLevel", json!({"master": true, "db": -3.0})).unwrap_err().to_string();
    assert!(e.contains("has keyframes: edit it in the Timeline"), "{e}");
    assert_eq!(undo_len(&s), n, "nothing changed");
}

/// Split with nothing selected cuts every clip under the playhead, never a
/// bus (a bus spans the sequence: splitting it made an inert duplicate holding its effects).
#[test]
fn split_with_nothing_selected_leaves_the_buses_whole() {
    let (mut s, _, _) = session();
    s.execute("audio.bus.addEffect", json!({"master": true, "effect": "ec.audio.limiter"})).unwrap();
    s.execute("audio.bus.addEffect", json!({"track": 0, "effect": "ec.audio.limiter"})).unwrap();
    s.state.selected_layers.clear();
    s.state.selected_props.clear();
    s.execute("clip.split", json!({"time": 5})).unwrap();
    let comp = s.active_comp().unwrap();
    assert_eq!(comp.layers.iter().filter(|l| l.audio_bus.is_some()).count(), 2, "one bus each, none split");
    for l in comp.layers.iter().filter(|l| l.audio_bus.is_some()) {
        assert_eq!((l.in_point, l.out_point), (Tick::ZERO, comp.duration), "{} spans the sequence", l.name);
    }
    assert_eq!(comp.layers.iter().filter(|l| l.clip.is_some()).count(), 4, "both clips are split");
}

/// No other cut splits a bus either: Lift / Extract Work Area with
/// nothing selected (every unlocked layer in the work area), an insert under Ripple All (every
/// unlocked layer crossing the insert point) and Auto Clip's cuts all go through `split_at`.
#[test]
fn work_area_cuts_and_ripple_all_inserts_leave_the_buses_whole() {
    let whole = |s: &Session| {
        let comp = s.active_comp().unwrap();
        let buses: Vec<&Layer> = comp.layers.iter().filter(|l| l.audio_bus.is_some()).collect();
        assert_eq!(buses.len(), 2, "one bus each, none split or removed");
        for l in buses {
            assert_eq!((l.in_point, l.out_point), (Tick::ZERO, comp.duration), "{} spans the sequence", l.name);
        }
    };
    for extract in [false, true] {
        let (mut s, _, _) = session();
        s.execute("audio.bus.addEffect", json!({"master": true, "effect": "ec.audio.limiter"})).unwrap();
        s.execute("audio.bus.addEffect", json!({"track": 0, "effect": "ec.audio.limiter"})).unwrap();
        s.state.selected_layers.clear();
        s.state.selected_props.clear();
        s.execute("comp.workArea", json!({"start": 4.0, "end": 6.0})).unwrap();
        s.execute(if extract { "edit.extractWorkArea" } else { "edit.liftWorkArea" }, json!({})).unwrap();
        whole(&s);
        // The whole sequence as the work area: the buses aren't "inside" it either.
        let end = s.active_comp().unwrap().duration.seconds();
        s.execute("comp.workArea", json!({"start": 0.0, "end": end})).unwrap();
        s.execute(if extract { "edit.extractWorkArea" } else { "edit.liftWorkArea" }, json!({})).unwrap();
        whole(&s);
    }
    let (mut s, _, _) = session();
    s.execute("audio.bus.addEffect", json!({"master": true, "effect": "ec.audio.limiter"})).unwrap();
    s.execute("audio.bus.addEffect", json!({"track": 0, "effect": "ec.audio.limiter"})).unwrap();
    s.execute("sequence.settings", json!({"ripple": "all"})).unwrap();
    let item = s.execute("file.import", json!({"paths": ["/m/more.wav"]})).unwrap()["items"][0].as_u64().unwrap();
    s.execute("clip.add", json!({"item": item, "lane": 0, "time": 5, "mode": "insert"})).unwrap();
    whole(&s);
}

/// A selected bus is no clip selection. The track header's FX button
/// and the Audio Mixer's slots select the bus, which the Edit timeline doesn't draw: Split and
/// Lift / Extract Work Area then said "no unlocked clip" instead of cutting what they cut with
/// nothing selected.
#[test]
fn a_selected_bus_alone_is_no_clip_selection_for_the_cuts() {
    let (mut s, _, _) = session();
    let bus = id_of(&s.execute("audio.bus.select", json!({"track": 0})).unwrap());
    assert_eq!(s.state.selected_layers, vec![bus]);
    s.execute("clip.split", json!({"time": 5})).unwrap();
    assert_eq!(s.active_comp().unwrap().layers.iter().filter(|l| l.clip.is_some()).count(), 4, "both clips are split");
    for extract in [false, true] {
        let (mut s, _, _) = session();
        let bus = id_of(&s.execute("audio.bus.select", json!({"track": 0})).unwrap());
        s.execute("comp.workArea", json!({"start": 4.0, "end": 6.0})).unwrap();
        assert_eq!(s.state.selected_layers, vec![bus]);
        s.execute(if extract { "edit.extractWorkArea" } else { "edit.liftWorkArea" }, json!({})).unwrap();
        let comp = s.active_comp().unwrap();
        assert_eq!(comp.layers.iter().filter(|l| l.clip.is_some()).count(), 4, "extract {extract}: both clips lose 4–6 s");
        let b = layer(&s, bus).unwrap();
        assert_eq!((b.in_point, b.out_point), (Tick::ZERO, comp.duration), "extract {extract}: the bus spans the sequence");
    }
}

/// Lift / Extract Work Area in a composition (the Layer view's cut)
/// leaves a bus alone too: a work area over the whole comp removed the master bus with its
/// effects, a shorter one split it (and Extract moved the live half's automation).
#[test]
fn layer_view_work_area_cuts_leave_the_master_bus_whole() {
    for extract in [false, true] {
        let (mut s, _, _) = session();
        let m = id_of(&s.execute("audio.bus.addEffect", json!({"master": true, "effect": "ec.audio.limiter"})).unwrap());
        s.execute("sequence.convert", json!({"on": false})).unwrap();
        s.state.selected_layers.clear();
        let cmd = if extract { "edit.extractWorkArea" } else { "edit.liftWorkArea" };
        s.execute("comp.workArea", json!({"start": 4.0, "end": 6.0})).unwrap();
        s.execute(cmd, json!({})).unwrap();
        let end = s.active_comp().unwrap().duration;
        s.execute("comp.workArea", json!({"start": 0.0, "end": end.seconds()})).unwrap();
        s.execute(cmd, json!({})).unwrap();
        let comp = s.active_comp().unwrap();
        let buses: Vec<&Layer> = comp.layers.iter().filter(|l| l.audio_bus.is_some()).collect();
        assert_eq!(buses.iter().map(|l| l.id).collect::<Vec<_>>(), vec![m], "extract {extract}: one master bus, kept");
        assert_eq!((buses[0].start_time, buses[0].in_point, buses[0].out_point), (Tick::ZERO, Tick::ZERO, end), "extract {extract}: unmoved");
    }
}

/// Layer view's Split Layer leaves a selected bus whole (the copy was an inert duplicate
/// holding its effects); a selection of buses alone splits nothing, and a bus among clips is
/// skipped while the clips split.
#[test]
fn split_layer_skips_a_selected_bus() {
    let (mut s, a, _) = session();
    let m = id_of(&s.execute("audio.bus.addEffect", json!({"master": true, "effect": "ec.audio.limiter"})).unwrap());
    s.execute("sequence.convert", json!({"on": false})).unwrap();
    s.execute("time.set", json!({"time": 5.0})).unwrap();
    let count = |s: &Session| s.active_comp().unwrap().layers.len();
    let before = count(&s);
    let r = s.execute("edit.splitLayer", json!({"layers": [m.0]})).unwrap();
    assert_eq!(r, json!([]), "nothing to split");
    assert_eq!(count(&s), before, "the bus is not duplicated");
    let b = layer(&s, m).unwrap();
    assert_eq!((b.in_point, b.out_point), (Tick::ZERO, s.active_comp().unwrap().duration), "the bus spans the comp");
    // Selected: the same.
    s.state.selected_layers = vec![m];
    s.execute("edit.splitLayer", json!({})).unwrap();
    assert_eq!(count(&s), before);
    // A clip next to the bus splits; the bus doesn't.
    let r = s.execute("edit.splitLayer", json!({"layers": [m.0, a.0]})).unwrap();
    assert_eq!(r.as_array().unwrap().len(), 1, "{r}");
    assert_eq!(count(&s), before + 1);
    assert_eq!(layer(&s, m).unwrap().out_point, s.active_comp().unwrap().duration);
}

/// `edit.applyCuts {layers}` leaves a named bus alone: a range over the whole sequence made
/// it a middle that Delete removed and Disable switched off.
#[test]
fn apply_cuts_leaves_a_named_bus_whole() {
    for apply in ["delete", "disable"] {
        let (mut s, a, _) = session();
        s.execute("audio.bus.addEffect", json!({"master": true, "effect": "ec.audio.limiter"})).unwrap();
        let m = id_of(&s.execute("audio.bus.addEffect", json!({"track": 0, "effect": "ec.audio.limiter"})).unwrap());
        let end = s.active_comp().unwrap().duration.seconds();
        let layers_before = s.active_comp().unwrap().layers.len();
        let before = layer(&s, m).unwrap();
        let r = s.execute("edit.applyCuts", json!({"layers": [m.0], "ranges": [[0.0, end]], "apply": apply})).unwrap();
        assert_eq!(r["cuts"], 0, "{apply}: {r}");
        assert_eq!(s.active_comp().unwrap().layers.len(), layers_before, "{apply}: no layer removed");
        let b = layer(&s, m).unwrap();
        assert_eq!(
            (b.in_point, b.out_point, b.switches.video, b.switches.audio),
            (before.in_point, before.out_point, before.switches.video, before.switches.audio),
            "{apply}: the bus is unchanged"
        );
        // A clip named with it is still cut.
        let r = s.execute("edit.applyCuts", json!({"layers": [m.0, a.0], "ranges": [[1.0, 2.0]], "apply": apply})).unwrap();
        assert_eq!(r["cuts"], 1, "{apply}: {r}");
    }
}

// ---------------------------------------------------------------- `audio.duck`

const AUTODUCK: &str = "ec.audio.autoduck";

/// The Auto Duck groups of layer `l`: (uid, sidechain key, amount).
fn ducks(l: &Layer) -> Vec<(u64, Option<u64>, f64)> {
    l.effects()
        .into_iter()
        .flat_map(|fx| fx.groups())
        .filter(|g| g.match_id == AUTODUCK)
        .map(|g| (g.uid, g.get("sidechain").and_then(|p| p.value.as_layer()), g.get("amount").map_or(f64::NAN, |p| p.value.as_f64())))
        .collect()
}

#[test]
fn duck_is_one_undo_step_and_redo_restores_the_same_ids() {
    let (mut s, _, _) = session();
    let n = undo_len(&s);
    let r = s.execute("audio.duck", json!({"track": 1, "key": 0, "amount": -18})).unwrap();
    assert_eq!(undo_len(&s), n + 1, "one step");
    let (bus, key, uid) = (id_of(&r), LayerId(r["keyLayer"].as_u64().unwrap()), r["effect"].as_u64().unwrap());
    let a1 = bus_of(&s, AudioBus::Track(0)).expect("the dialogue bus is made");
    let a2 = bus_of(&s, AudioBus::Track(1)).expect("the music bus is made");
    assert_eq!((a1.id, a2.id), (key, bus));
    assert_eq!(ducks(&a2), vec![(uid, Some(key.0), -18.0)], "Auto Duck on A2 listening to the A1 bus");
    // The Effect Controls Layer picker lists the comp's layers (shy buses too): the key is one of them.
    let comp = s.active_comp().unwrap();
    assert!(comp.layers.iter().any(|l| l.id == key && l.switches.shy), "the picker can show the A1 bus");
    s.execute("edit.undo", json!({})).unwrap();
    assert!(bus_of(&s, AudioBus::Track(0)).is_none() && bus_of(&s, AudioBus::Track(1)).is_none(), "undo removes both buses and the effect");
    s.execute("edit.redo", json!({})).unwrap();
    let a2 = bus_of(&s, AudioBus::Track(1)).expect("redo");
    assert_eq!((a2.id, ducks(&a2)), (bus, vec![(uid, Some(key.0), -18.0)]), "the same ids");
    assert_eq!(bus_of(&s, AudioBus::Track(0)).map(|l| l.id), Some(key));
    // The mixdown sees a working key: no note.
    let list = s.execute("audio.bus.list", json!({})).unwrap();
    assert_eq!(list["sidechainNotes"], json!([]));
}

#[test]
fn duck_errors_and_existing_buses() {
    let (mut s, _, _) = session();
    let n = undo_len(&s);
    assert!(s.execute("audio.duck", json!({"track": 0, "key": 0})).is_err(), "a track can't duck under itself");
    assert!(s.execute("audio.duck", json!({"track": 0})).is_err(), "no key");
    assert!(s.execute("audio.duck", json!({"track": 5, "key": 0})).is_err(), "no such track");
    assert!(s.execute("audio.duck", json!({"track": 1, "key": 0, "amount": "loud"})).is_err());
    assert_eq!(undo_len(&s), n, "errors change nothing");
    // An existing bus is reused (its effects stay), still one step.
    let a2 = id_of(&s.execute("audio.bus.addEffect", json!({"track": 1, "effect": "ec.audio.limiter"})).unwrap());
    let n = undo_len(&s);
    let r = s.execute("audio.duck", json!({"track": 1, "key": 0})).unwrap();
    assert_eq!((id_of(&r), undo_len(&s)), (a2, n + 1));
    let bus = layer(&s, a2).unwrap();
    assert_eq!(bus.effects().unwrap().groups().count(), 2, "the Limiter stays, Auto Duck after it");
    assert_eq!(ducks(&bus)[0].2, -12.0, "the default amount");
}

#[test]
fn duck_on_layers_listens_to_a_layer_and_cycles_get_a_note() {
    let (mut s, a, b) = session();
    let n = undo_len(&s);
    let r = s.execute("audio.duck", json!({"layers": [b.0], "keyLayer": a.0, "threshold": -30})).unwrap();
    assert_eq!(undo_len(&s), n + 1);
    assert_eq!(ducks(&layer(&s, b).unwrap())[0].1, Some(a.0));
    assert_eq!(r["effects"].as_array().map(Vec::len), Some(1));
    assert!(s.execute("audio.duck", json!({"layers": [a.0], "keyLayer": a.0})).is_err(), "only the key itself");
    let a1 = id_of(&s.execute("audio.bus.ensure", json!({"track": 0})).unwrap());
    assert!(s.execute("audio.duck", json!({"layers": [b.0], "keyLayer": a1.0})).is_err(), "a layer can't listen to a bus");
    // A listens back to B: a cycle, listed with a note on both.
    s.execute("audio.duck", json!({"layers": [a.0], "keyLayer": b.0})).unwrap();
    let list = s.execute("audio.bus.list", json!({})).unwrap();
    let notes = list["sidechainNotes"].as_array().unwrap();
    assert_eq!(notes.len(), 2, "{list}");
    assert!(notes.iter().all(|x| x["note"].as_str().unwrap().contains("cycle")));
}

/// Remove Inert Buses after the key bus was duplicated: the original (the
/// layer Auto Duck's key names) is the inert one, and the key follows to the live copy instead of
/// pointing at a deleted layer (the ducking stopped with a "gone" note).
#[test]
fn remove_inert_keeps_a_duck_key_on_the_live_bus() {
    let (mut s, _, _) = session();
    let r = s.execute("audio.duck", json!({"track": 1, "key": 0})).unwrap();
    let (bus, key) = (id_of(&r), LayerId(r["keyLayer"].as_u64().unwrap()));
    s.state.selected_props.clear();
    s.execute("edit.duplicate", json!({"layers": [key.0]})).unwrap();
    let live = bus_of(&s, AudioBus::Track(0)).expect("a live A1 bus").id;
    let r = s.execute("audio.bus.removeInert", json!({})).unwrap();
    let removed: Vec<u64> = r["removed"].as_array().unwrap().iter().filter_map(Value::as_u64).collect();
    assert!(removed.contains(&key.0), "the duplicate goes above: the original key bus is the inert one ({removed:?})");
    let survivor = bus_of(&s, AudioBus::Track(0)).expect("the A1 bus stays").id;
    assert_eq!(survivor, live);
    assert_eq!(ducks(&layer(&s, bus).unwrap())[0].1, Some(survivor.0), "the key names the A1 bus that stayed (removed {removed:?})");
    let list = s.execute("audio.bus.list", json!({})).unwrap();
    assert_eq!(list["sidechainNotes"], json!([]), "{list}");
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(ducks(&layer(&s, bus).unwrap())[0].1, Some(key.0), "undo puts the key back");
}
