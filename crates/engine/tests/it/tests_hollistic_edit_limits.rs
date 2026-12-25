//! Hollistic: editing commands refuse absurd values, a negative speed reverses without losing
//! footage, `clip.speedDuration {percent}` is a playback speed, repeated speed changes don't
//! creep, and a slide that can't move says why.

use std::sync::Arc;

use effectcraft_project::{Footage, FootageKind};
use effectcraft_time::{FrameRate, Tick};
use serde_json::{Value, json};

use effectcraft_engine::Session;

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

/// A sequence with one 10 s clip at 0 s, selected; (session, item, clip).
fn sequence() -> (Session, u64, u64) {
    let mut s = Session { importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("project.setup", json!({"name": "Master", "width": 64, "height": 36, "frameRate": 30, "duration": 60})).unwrap();
    let item = s.execute("file.import", json!({"paths": ["/m/a.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    let id = s.execute("clip.add", json!({"item": item, "lane": 0, "time": 0.0})).unwrap()["layer"].as_u64().unwrap();
    s.execute("layer.select", json!({"layers": [id]})).unwrap();
    (s, item, id)
}

fn comp_json(s: &Session) -> Value {
    serde_json::to_value(s.active_comp().unwrap()).unwrap()
}

fn layer(s: &Session, id: u64) -> effectcraft_project::Layer {
    s.active_comp().unwrap().layer(effectcraft_project::LayerId(id)).unwrap().clone()
}

/// The source seconds the clip shows from its in point to its out point.
fn source_span(l: &effectcraft_project::Layer) -> f64 {
    (l.layer_time(l.out_point) - l.layer_time(l.in_point)).seconds().abs()
}

#[test]
fn a_negative_speed_reverses_the_same_footage_and_undoes() {
    let (mut s, _, id) = sequence();
    let before = comp_json(&s);
    s.execute("clip.speedDuration", json!({"layers": [id], "percent": -100})).unwrap();
    let l = layer(&s, id);
    assert_eq!((l.in_point, l.out_point), (Tick::ZERO, Tick::from_seconds_f64(10.0)), "same place, same length");
    assert!(l.stretch < 0.0, "plays backwards");
    assert!((source_span(&l) - 10.0).abs() < 0.05, "the whole 10 s of footage: {}", source_span(&l));
    // The in point shows the end of the footage.
    assert!(l.layer_time(l.in_point).seconds() > 9.9, "{}", l.layer_time(l.in_point).seconds());
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(comp_json(&s), before);
    // Half speed backwards: twice as long, still all of it.
    s.execute("clip.speedDuration", json!({"layers": [id], "speed": -50})).unwrap();
    let l = layer(&s, id);
    assert_eq!(l.out_point - l.in_point, Tick::from_seconds_f64(20.0));
    assert!((source_span(&l) - 10.0).abs() < 0.05, "{}", source_span(&l));
}

#[test]
fn a_duration_of_nothing_or_less_is_refused() {
    let (mut s, _, id) = sequence();
    let before = comp_json(&s);
    for d in [-5.0, 0.0] {
        let e = s.execute("clip.speedDuration", json!({"layers": [id], "duration": d})).unwrap_err().to_string();
        assert!(e.contains("duration"), "{e}");
    }
    assert_eq!(comp_json(&s), before);
}

#[test]
fn speed_percent_is_a_playback_speed_and_stretch_has_its_own_name() {
    let (mut s, _, id) = sequence();
    s.execute("clip.speedDuration", json!({"layers": [id], "percent": 200})).unwrap();
    let l = layer(&s, id);
    assert_eq!(l.out_point - l.in_point, Tick::from_seconds_f64(5.0), "200 % speed is half as long");
    assert_eq!(effectcraft_project::edit_sequence::speed_percent(&l), 200.0);
    s.execute("clip.speedDuration", json!({"layers": [id], "stretch": 200})).unwrap();
    let l = layer(&s, id);
    assert_eq!(l.out_point - l.in_point, Tick::from_seconds_f64(20.0), "a 200 % Stretch Factor is twice as long");
    // The layer command keeps After Effects' meaning of `percent`.
    let (mut s, _, id) = sequence();
    s.execute("layer.timeStretch", json!({"layers": [id], "percent": 200})).unwrap();
    assert_eq!(layer(&s, id).out_point, Tick::from_seconds_f64(20.0));
}

#[test]
fn repeated_speed_changes_come_back_to_the_same_length() {
    // Through Speed / Duration…
    let (mut s, _, id) = sequence();
    for v in [70.0, 69.0, 73.0, 67.0, 71.0, 66.0, 100.0] {
        s.execute("clip.speedDuration", json!({"layers": [id], "speed": v})).unwrap();
    }
    let l = layer(&s, id);
    assert_eq!(l.out_point - l.in_point, Tick::from_seconds_f64(10.0), "back to 300 frames");
    assert_eq!(l.stretch, 100.0);
    // …and through the clip inspector's Speed field (`clip.stretch {speed}`).
    let (mut s, _, id) = sequence();
    for v in [70.0, 69.0, 73.0, 67.0, 71.0, 66.0, 100.0] {
        s.execute("clip.stretch", json!({"layers": [id], "edge": "out", "speed": v})).unwrap();
        let l = layer(&s, id);
        assert!((effectcraft_project::edit_sequence::speed_percent(&l) - v).abs() < 1e-9, "the exact speed {v}");
    }
    let l = layer(&s, id);
    assert_eq!(l.out_point - l.in_point, Tick::from_seconds_f64(10.0));
}

#[test]
fn absurd_values_are_refused_and_change_nothing() {
    let (mut s, item, id) = sequence();
    let before = comp_json(&s);
    let tracks = |s: &Session| s.active_comp().unwrap().edit.as_ref().unwrap().tracks(false).len();
    let n = tracks(&s);
    for (cmd, p) in [
        ("clip.add", json!({"item": item, "time": 1e18})),
        ("clip.add", json!({"item": null})),
        ("clip.move", json!({"layers": [id], "delta": 1e15})),
        ("clip.nudge", json!({"layers": [id], "frames": 4_611_686_018_427_387_904_i64})),
        ("clip.move", json!({"layers": [id], "lanes": 100_000})),
        ("clip.move", json!({"layers": [id], "lanes": 40})),
        ("clip.split", json!({"layers": "x", "time": 5.0})),
        ("clip.fade", json!({"layers": [id], "edge": "in", "length": -5})),
        ("markers.set", json!({"new": true, "time": 1e300})),
        ("markers.set", json!({"new": true, "time": -50})),
        ("comp.addMarker", json!({"time": -50})),
        ("time.set", json!({"timecode": "99:99:99:99"})),
    ] {
        assert!(s.execute(cmd, p.clone()).is_err(), "{cmd} {p}");
    }
    assert_eq!(comp_json(&s), before);
    assert_eq!(tracks(&s), n, "no tracks were made");
    // One new track past the last is still a normal move.
    s.execute("clip.move", json!({"layers": [id], "lanes": 1})).unwrap();
    for p in [json!({"width": 0}), json!({"duration": 1e12}), json!({"height": 1e9}), json!({"duration": -1})] {
        assert!(s.execute("project.setup", p.clone()).is_err(), "{p}");
    }
}

#[test]
fn render_bitrates_out_of_range_are_refused() {
    let (mut s, _, _) = sequence();
    s.execute("renderQueue.add", json!({"output": "/tmp/x.mp4"})).unwrap();
    for b in [-5.0, 1e12] {
        let e = s.execute("renderQueue.setOutputModule", json!({"index": 1, "bitrate": b})).unwrap_err().to_string();
        assert!(e.contains("bitrate"), "{e}");
    }
    s.execute("renderQueue.setOutputModule", json!({"index": 1, "bitrate": 8000})).unwrap();
}

#[test]
fn a_folder_as_the_output_is_a_file_named_after_the_sequence_in_it() {
    let (mut s, _, _) = sequence();
    s.execute("renderQueue.add", json!({})).unwrap();
    let dir = std::env::temp_dir();
    for given in [dir.to_string_lossy().into_owned(), format!("{}{}", dir.to_string_lossy().trim_end_matches(['/', '\\']), std::path::MAIN_SEPARATOR)] {
        let r = s.execute("renderQueue.setOutput", json!({"index": 1, "path": given})).unwrap();
        let out = r["outputPath"].as_str().unwrap().to_string();
        assert_eq!(std::path::Path::new(&out), dir.join("Master.mp4"), "{given} → {out}");
    }
}

#[test]
fn undo_levels_out_of_range_are_refused_not_stored_as_99() {
    let mut s = Session::default();
    let e = s.execute("prefs.set", json!({"key": "general.undoLevels", "value": 200})).unwrap_err().to_string();
    assert!(e.contains("1 to 99"), "{e}");
    s.execute("prefs.set", json!({"key": "general.undoLevels", "value": 60})).unwrap();
    assert_eq!(s.prefs.general.undo_levels, 60);
}

#[test]
fn the_macos_application_menu_commands_exist_only_on_macos() {
    let mut s = Session::default();
    for id in ["app.hide", "app.hideOthers", "app.showAll"] {
        assert_eq!(s.execute(id, json!({})).is_ok(), cfg!(target_os = "macos"), "{id}");
    }
}

#[test]
fn reset_all_shortcuts_goes_back_to_the_default_preset() {
    let mut s = Session::default();
    let r = s.execute("shortcuts.set", json!({"command": "edit.undo", "keys": ["Ctrl+Shift+F11"]})).unwrap();
    assert_eq!(r["preset"], json!("Custom"), "a first change makes the Custom preset");
    let r = s.execute("shortcuts.reset", json!({})).unwrap();
    assert_eq!(r["preset"], json!(effectcraft_engine::shortcuts::DEFAULT_PRESET), "{r}");
    assert!(!s.keymaps.names().iter().any(|n| n == "Custom"));
    // A preset named by the user stays, now matching the default.
    s.execute("shortcuts.preset", json!({"op": "new", "name": "Mine"})).unwrap();
    s.execute("shortcuts.preset", json!({"op": "select", "name": "Mine"})).unwrap();
    let r = s.execute("shortcuts.reset", json!({})).unwrap();
    assert_eq!(r["preset"], json!("Mine"));
}

#[test]
fn auto_save_defaults_to_every_five_minutes() {
    assert_eq!(Session::default().prefs.auto_save.interval_minutes, 5);
}

#[test]
fn a_slide_that_cannot_move_says_why() {
    // Two clips that use all of their footage, end to end: there is nothing to trim to.
    let (mut s, item, a) = sequence();
    let b = s.execute("clip.add", json!({"item": item, "lane": 0, "time": 10.0})).unwrap()["layer"].as_u64().unwrap();
    s.execute("layer.select", json!({"layers": [b]})).unwrap();
    let before = comp_json(&s);
    let e = s.execute("clip.slide", json!({"layers": [b], "delta": 1.0})).unwrap_err().to_string();
    assert!(e.contains("can't slide") && e.contains("no more footage"), "{e}");
    assert_eq!(comp_json(&s), before);
    // With footage to spare (the first clip trimmed), it slides.
    s.execute("clip.trim", json!({"layers": [a], "edge": "out", "delta": -2.0, "unlinked": false})).unwrap();
    let r = s.execute("clip.slide", json!({"layers": [b], "delta": 1.0})).unwrap();
    assert_eq!(r["delta"], json!(1.0), "{r}");
}
