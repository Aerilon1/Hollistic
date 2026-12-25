use std::sync::Arc;

use effectcraft_audio::Fault;
use effectcraft_audio::bus::{
    bus_key, buses_of, clamp_level, create, duck_settings, existing, inert_buses, level_is_keyed, list_json, remove_layers, set_level,
};
use effectcraft_project::audio_mix::AudioBus;
use effectcraft_project::edit_sequence::{self, EditLayout};
use effectcraft_project::{Comp, ItemId, ItemKind, Project};
use effectcraft_time::{FrameRate, Tick};
use serde_json::json;

/// A project with one comp; `sequence`: with an Edit layout (two audio tracks).
fn project(sequence: bool) -> (Project, ItemId) {
    let mut p = Project::default();
    let mut comp = Comp::new(64, 36, FrameRate::FPS_30, Tick::from_seconds_f64(10.0));
    if sequence {
        comp.edit = Some(EditLayout::default());
    }
    let id = p.add_item("Main", Default::default(), None, ItemKind::Comp(Arc::new(comp)));
    (p, id)
}

#[test]
fn a_bus_is_addressed_by_master_or_a_track_of_a_sequence() {
    let (seq, sid) = project(true);
    let (plain, pid) = project(false);
    assert_eq!(bus_key(&seq, sid, true, None), Ok(AudioBus::Master));
    assert_eq!(bus_key(&seq, sid, true, Some(&json!(null))), Ok(AudioBus::Master), "null is absent");
    assert_eq!(bus_key(&seq, sid, false, Some(&json!(1))), Ok(AudioBus::Track(1)));
    assert!(matches!(bus_key(&seq, sid, true, Some(&json!(0))), Err(Fault::Bad(m)) if m.contains("not both")));
    assert!(matches!(bus_key(&seq, sid, false, None), Err(Fault::Bad(m)) if m.contains("pass `track: n`")));
    assert!(matches!(bus_key(&seq, sid, false, Some(&json!("a"))), Err(Fault::Bad(m)) if m.contains("0-based audio track index")));
    assert_eq!(bus_key(&seq, sid, false, Some(&json!(2))), Err(Fault::bad("no audio track 3 (the sequence has 2)")));
    assert!(matches!(bus_key(&plain, pid, false, Some(&json!(0))), Err(Fault::Bad(m)) if m.contains("for sequences")));
    assert_eq!(bus_key(&plain, pid, true, None), Ok(AudioBus::Master));
    assert_eq!(bus_key(&seq, ItemId(9999), false, Some(&json!(0))), Err(Fault::NoComp));
}

#[test]
fn creating_a_bus_twice_gives_the_same_layer_and_removing_it_leaves_none() {
    let (mut p, cid) = project(true);
    let key = AudioBus::Track(0);
    assert_eq!(existing(&p, cid, key), None);
    let a = create(&mut p, cid, key).unwrap();
    assert_eq!(create(&mut p, cid, key), Ok(a), "an existing bus is reused");
    assert_eq!(existing(&p, cid, key), Some(a));
    let comp = p.comp(cid).unwrap();
    let layer = comp.layer(a).unwrap();
    assert!(layer.switches.shy && layer.audio_bus == Some(key));
    assert_eq!((layer.in_point, layer.out_point), (Tick::ZERO, comp.duration));
    assert_eq!(buses_of(comp, key), vec![a]);
    assert!(inert_buses(comp).is_empty(), "a bus of an existing track is live");
    let gone = buses_of(comp, key);
    remove_layers(&mut p, cid, &gone).unwrap();
    assert_eq!(existing(&p, cid, key), None);
}

#[test]
fn a_bus_whose_track_is_gone_is_inert_and_listed_with_why() {
    let (mut p, cid) = project(true);
    let b = create(&mut p, cid, AudioBus::Track(1)).unwrap();
    create(&mut p, cid, AudioBus::Master).unwrap();
    p.comp_mut(cid).unwrap().edit.as_mut().unwrap().audio_tracks.truncate(1);
    let comp = p.comp(cid).unwrap();
    assert_eq!(inert_buses(comp), vec![b]);
    let v = list_json(comp, cid);
    let rows = v["buses"].as_array().unwrap();
    assert_eq!(rows.len(), 2);
    let row = rows.iter().find(|r| r["layer"] == json!(b.0)).unwrap();
    assert_eq!((row["live"].clone(), row["inert"].clone()), (json!(false), json!("its audio track no longer exists")));
    assert!(rows.iter().any(|r| r["bus"] == json!("master") && r["live"] == json!(true)));
    assert_eq!(v["comp"], json!(cid.0));
}

#[test]
fn the_bus_level_is_clamped_set_on_both_channels_and_refused_when_keyed() {
    assert_eq!(clamp_level(Some(100.0)), Some(12.0));
    assert_eq!(clamp_level(Some(-500.0)), Some(edit_sequence::SILENT_DB));
    assert_eq!(clamp_level(Some(-6.0)), Some(-6.0));
    assert_eq!(clamp_level(Some(f64::NAN)), None);
    assert_eq!(clamp_level(None), None);
    let (mut p, cid) = project(true);
    let key = AudioBus::Master;
    assert!(!level_is_keyed(&p, cid, key), "no bus yet");
    let id = set_level(&mut p, cid, key, -6.0).unwrap();
    let levels = p.comp(cid).unwrap().layer(id).unwrap().props.prop(edit_sequence::LEVELS).unwrap().value.clone();
    assert_eq!(levels, effectcraft_keyframe::Value::Vec2([-6.0, -6.0]));
    assert!(!level_is_keyed(&p, cid, key));
}

#[test]
fn duck_settings_are_clamped_and_must_be_numbers() {
    let s = duck_settings(&json!({"amount": -60, "threshold": -30.5, "attack": 5000, "release": 0, "hold": null})).unwrap();
    assert_eq!(s, vec![("amount", -48.0), ("threshold", -30.5), ("attack", 2000.0), ("release", 1.0)]);
    assert_eq!(duck_settings(&json!({})).unwrap(), vec![]);
    assert!(matches!(duck_settings(&json!({"amount": "loud"})), Err(Fault::Bad(m)) if m.starts_with("`amount`: a number")));
}

/// A clip of `secs` on audio lane `lane` of comp `cid`.
fn add_clip(p: &mut Project, cid: ItemId, lane: u16, secs: f64) {
    let id = create(p, cid, AudioBus::Track(lane)).unwrap();
    let l = p.comp_mut(cid).unwrap().layers.iter_mut().find(|l| l.id == id).unwrap();
    l.audio_bus = None;
    l.clip = Some(edit_sequence::ClipMeta { audio: Some(lane), ..Default::default() });
    l.in_point = Tick::ZERO;
    l.out_point = Tick::from_seconds_f64(secs);
}

#[test]
fn the_longest_clip_names_the_music_lane() {
    use effectcraft_audio::bus::longest_audio_lane as longest;
    let (mut p, cid) = project(true);
    assert_eq!(longest(&p, cid, 0), None);
    add_clip(&mut p, cid, 1, 4.0);
    add_clip(&mut p, cid, 2, 9.0);
    add_clip(&mut p, cid, 0, 2.0);
    assert_eq!(longest(&p, cid, 0), Some(2));
    assert_eq!(longest(&p, cid, 2), Some(1), "the dialogue's lane is never the music");
}

#[test]
fn duck_defaults_take_the_selected_clip_as_dialogue_and_the_longest_as_music() {
    use effectcraft_audio::bus::duck_default_lanes as d;
    let to = |m: u16| move |_| Some(m);
    assert_eq!(d(3, Some(1), to(2)), (2, 1), "the walk: dialogue on A2, music on A3");
    assert_eq!(d(3, None, to(2)), (2, 0));
    assert_eq!(d(2, Some(0), |_| None), (1, 0));
    assert_eq!(d(2, None, |_| None), (1, 0), "nothing to go on: music A2, dialogue A1");
    assert_eq!(d(2, Some(5), to(7)), (1, 0), "lanes the sequence lacks are ignored");
    assert_eq!(d(3, None, to(0)), (1, 0), "never the dialogue's lane");
}

/// The dialogue's own track holding the longest clip (one long take under
/// short music cues) never makes it the music: with nothing selected the dialogue is A1, and with
/// the dialogue clip selected the music is the longest clip of another track.
#[test]
fn the_dialogue_track_is_never_the_music_even_with_the_longest_clip() {
    use effectcraft_audio::bus::{duck_default_lanes as d, longest_audio_lane as longest};
    let (mut p, cid) = project(true);
    add_clip(&mut p, cid, 0, 9.0);
    add_clip(&mut p, cid, 1, 3.0);
    assert_eq!(d(2, None, |x| longest(&p, cid, x)), (1, 0), "nothing selected: dialogue A1, music A2");
    let (mut p, cid) = project(true);
    p.comp_mut(cid).unwrap().edit.as_mut().unwrap().audio_tracks.push(edit_sequence::Track::new("A3"));
    add_clip(&mut p, cid, 1, 9.0);
    add_clip(&mut p, cid, 2, 3.0);
    assert_eq!(d(3, Some(1), |x| longest(&p, cid, x)), (2, 1), "dialogue A2 selected: music on A3, not the empty A1");
}

#[test]
fn equally_long_clips_on_two_lanes_name_no_music_lane() {
    let (mut p, cid) = project(true);
    add_clip(&mut p, cid, 0, 4.0);
    add_clip(&mut p, cid, 1, 4.0);
    assert_eq!(effectcraft_audio::bus::longest_audio_lane(&p, cid, 2), None);
    assert_eq!(effectcraft_audio::bus::longest_audio_lane(&p, cid, 0), Some(1));
    add_clip(&mut p, cid, 1, 6.0);
    assert_eq!(effectcraft_audio::bus::longest_audio_lane(&p, cid, 2), Some(1));
}
