//! The `clip.*` aliases of the layer commands (commands/edit_aliases.rs).

use std::sync::Arc;

use effectcraft_project::{Footage, FootageKind};
use effectcraft_time::{FrameRate, Tick};
use serde_json::{Value, json};

use effectcraft_engine::{EngineError, Session};

/// `*.mp4`: 10 s of picture and sound at 30 fps.
struct Media;
impl effectcraft_engine::Importer for Media {
    fn probe(&self, path: &str) -> std::result::Result<Footage, String> {
        Ok(Footage {
            path: path.to_string(),
            kind: FootageKind::Video,
            width: 64,
            height: 36,
            frame_rate: FrameRate::FPS_30,
            duration: Tick::from_seconds_f64(10.0),
            has_video: true,
            has_audio: true,
            loop_count: 1,
            ..Default::default()
        })
    }
}

/// A sequence with one 10 s clip at 0 s, selected.
fn sequence() -> (Session, u64) {
    let mut s = Session { importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("project.setup", json!({"name": "Master", "width": 64, "height": 36, "frameRate": 30, "duration": 60})).unwrap();
    let item = s.execute("file.import", json!({"paths": ["/m/a.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    let id = s.execute("clip.add", json!({"item": item, "lane": 0, "time": 0.0})).unwrap()["layer"].as_u64().unwrap();
    s.execute("layer.select", json!({"layers": [id]})).unwrap();
    (s, id)
}

fn comp_json(s: &Session) -> Value {
    serde_json::to_value(s.active_comp().unwrap()).unwrap()
}

fn last_label(s: &Session) -> String {
    s.history.undo.last().map(|u| u.0.clone()).unwrap_or_default()
}

#[test]
fn reverse_gives_the_layer_commands_project_and_a_clip_label() {
    let (mut a, _) = sequence();
    let (mut b, _) = sequence();
    a.execute("layer.timeReverse", json!({})).unwrap();
    b.execute("clip.reverse", json!({})).unwrap();
    assert_eq!(comp_json(&a), comp_json(&b));
    assert_eq!(last_label(&b), "Reverse Clip");
    // One undo step brings the clip back.
    let before = comp_json(&sequence().0);
    b.execute("edit.undo", json!({})).unwrap();
    assert_eq!(comp_json(&b), before);
}

#[test]
fn the_retiming_aliases_run_the_layer_commands() {
    let (mut a, _) = sequence();
    let (mut b, _) = sequence();
    a.set_time(Tick::from_seconds_f64(20.0));
    b.set_time(Tick::from_seconds_f64(20.0));
    let ra = a.execute("layer.retimeToTime", json!({})).unwrap();
    let rb = b.execute("clip.retimeToTime", json!({})).unwrap();
    assert_eq!(ra, rb);
    assert_eq!(comp_json(&a), comp_json(&b));
    assert_eq!(last_label(&b), "Stretch Clip to Playhead");
    a.set_time(Tick::from_seconds_f64(5.0));
    b.set_time(Tick::from_seconds_f64(5.0));
    a.execute("layer.addSpeedPoint", json!({})).unwrap();
    b.execute("clip.addSpeedPoint", json!({})).unwrap();
    assert_eq!(comp_json(&a), comp_json(&b));
    assert_eq!(last_label(&b), "Add Clip Speed Point");
    a.execute("layer.resetTime", json!({})).unwrap();
    b.execute("clip.resetTime", json!({})).unwrap();
    assert_eq!(comp_json(&a), comp_json(&b));
    assert_eq!(last_label(&b), "Reset Clip Time");
}

#[test]
fn the_other_aliases_are_labelled_and_run() {
    let (mut s, id) = sequence();
    s.execute("clip.speedDuration", json!({"percent": 200.0})).unwrap();
    assert_eq!(last_label(&s), "Clip Speed / Duration");
    // Time remapping first: a freeze turns it on, so enabling it after one changes nothing.
    s.execute("clip.enableTimeRemap", json!({"value": true})).unwrap();
    assert_eq!(last_label(&s), "Enable Clip Time Remapping");
    s.execute("clip.freezeFrame", json!({})).unwrap();
    assert_eq!(last_label(&s), "Freeze Clip Frame");
    let n = s.history.undo.len();
    s.execute("clip.revealSource", json!({"layer": id})).unwrap();
    assert_eq!(s.history.undo.len(), n, "revealing changes no project data, so there is no undo step");
}

#[test]
fn errors_say_clip_not_layer() {
    let (mut s, _) = sequence();
    s.execute("layer.select", json!({"layers": []})).unwrap();
    let e = s.execute("clip.reverse", json!({})).unwrap_err();
    let text = e.to_string();
    assert!(text.contains("clip") && !text.contains("layer"), "{text}");
    assert!(matches!(&e, EngineError::Disabled(c, _) if c == "clip.reverse"), "{e:?}");
    // A refusal of the underlying command: the command and its words are the alias's.
    let (mut s, _) = sequence();
    let e = s.execute("clip.speedDuration", json!({"percent": 0.0})).unwrap_err();
    let text = e.to_string();
    assert!(text.contains("clip.speedDuration") && !text.contains("layer.timeStretch"), "{text}");
}

#[test]
fn the_aliases_are_refused_outside_a_sequence() {
    let mut s = Session::default();
    s.execute("project.setup", json!({"kind": "comp"})).unwrap();
    // A classic composition is a sequence on its tracks now; a plain composition
    // (what only `sequence.convert {on: false}` makes) refuses the aliases.
    s.execute("sequence.convert", json!({"on": false})).unwrap();
    for id in [
        "clip.speedDuration",
        "clip.freezeFrame",
        "clip.reverse",
        "clip.enableTimeRemap",
        "clip.precompose",
        "clip.revealSource",
        "clip.retimeToTime",
        "clip.addSpeedPoint",
        "clip.resetTime",
    ] {
        let e = s.execute(id, json!({})).unwrap_err();
        assert!(matches!(&e, EngineError::Disabled(..)) && e.to_string().contains("works in a sequence"), "{id}: {e}");
    }
}

/// Delete with a whole Time Remap selected plus keys on another property is one
/// undo step: one Undo brings back the remap and the key.
#[test]
fn deleting_a_whole_time_remap_and_other_keys_is_one_undo_step() {
    use effectcraft_engine::KeyRef;
    use effectcraft_project::LayerId;
    let (mut s, id) = sequence();
    let lid = LayerId(id);
    s.execute("layer.enableTimeRemap", json!({"layers": [id], "value": true})).unwrap();
    s.execute("prop.addKey", json!({"layer": id, "path": "transform/opacity", "time": 1.0, "value": 40})).unwrap();
    let layer = s.active_comp().unwrap().layer(lid).unwrap();
    let remap = layer.props.get("timeRemap").unwrap().clone();
    let opacity = layer.props.prop("transform/opacity").unwrap().clone();
    s.state.selected_props = vec![(lid, remap.uid)];
    s.state.selected_keys = remap
        .keys
        .iter()
        .map(|k| KeyRef { layer: lid, prop: remap.uid, time: k.time })
        .chain(opacity.keys.iter().map(|k| KeyRef { layer: lid, prop: opacity.uid, time: k.time }))
        .collect();
    let before = comp_json(&s);
    let n = s.history.undo.len();
    s.execute("edit.clear", json!({})).unwrap();
    let after = s.active_comp().unwrap().layer(lid).unwrap();
    assert!(after.props.get("timeRemap").is_none(), "time remapping is off");
    assert!(after.props.prop("transform/opacity").unwrap().keys.is_empty(), "the other key went too");
    assert_eq!(s.history.undo.len(), n + 1, "one undo step");
    assert_eq!(s.history.undo.last().map(|(l, _)| l.as_str()), Some("Clear"), "named as Edit ▸ Clear");
    let cleared = comp_json(&s);
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(comp_json(&s), before, "one Undo restores both");
    s.execute("edit.redo", json!({})).unwrap();
    assert_eq!(comp_json(&s), cleared, "one Redo removes both again");
}

/// Slowing the only clip down lengthens the timeline (and its work area, so the export) to fit
/// it, as a clip moved or trimmed past the end does; speeding it up never shortens a timeline
/// whose length was set by hand.
#[test]
fn a_slower_clip_lengthens_the_timeline() {
    let mut s = Session { importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("project.setup", json!({"name": "Master", "width": 64, "height": 36, "frameRate": 30, "duration": 10})).unwrap();
    let item = s.execute("file.import", json!({"paths": ["/m/a.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    let id = s.execute("clip.add", json!({"item": item, "lane": 0, "time": 0.0})).unwrap()["layer"].as_u64().unwrap();
    s.execute("layer.select", json!({"layers": [id]})).unwrap();
    let c = s.active_comp().unwrap();
    assert_eq!((c.duration.seconds(), c.work_area.1.seconds()), (10.0, 10.0));
    s.execute("clip.speedDuration", json!({"percent": 50.0})).unwrap();
    let c = s.active_comp().unwrap();
    let out = c.layer(effectcraft_project::LayerId(id)).unwrap().out_point;
    assert_eq!(out.seconds(), 20.0, "half speed: twice as long");
    assert_eq!(c.duration, out, "the timeline grows to fit the clip");
    assert_eq!(c.work_area.1, out, "and the work area (the export) with it");
    // Back to full speed: the clip is 10 s again; the timeline keeps the length it has.
    s.execute("clip.speedDuration", json!({"percent": 100.0})).unwrap();
    assert!(s.active_comp().unwrap().duration.seconds() >= 10.0);
    // A timeline set longer on purpose stays as it is.
    let (mut s, _) = sequence();
    s.execute("clip.speedDuration", json!({"percent": 200.0})).unwrap();
    assert_eq!(s.active_comp().unwrap().duration.seconds(), 60.0);
}
