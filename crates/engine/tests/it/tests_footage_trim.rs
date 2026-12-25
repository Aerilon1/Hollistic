//! The Footage panel as a trim window: `footage.step` / `go` / `close`, the marked
//! duration, `file.importAndTrim` and Settings ▸ Import ▸ Open the trim window after importing
//! video (commands/footage_trim.rs, prefs.rs).

use std::sync::Arc;

use effectcraft_color::Label;
use effectcraft_project::{Footage, FootageKind, ItemId, ItemKind};
use effectcraft_time::FrameRate;
use serde_json::{Value, json};

use effectcraft_engine::commands::footage_marks::marked_frames;
use effectcraft_engine::prefs::Prefs;
use effectcraft_engine::{Event, Session};

/// 23.976 fps, the rate of the package's example media.
const FPS: FrameRate = FrameRate { num: 24000, den: 1001 };

fn movie(name: &str, frames: i64) -> Footage {
    Footage {
        path: format!("/media/{name}"),
        kind: FootageKind::Video,
        width: 64,
        height: 36,
        frame_rate: FPS,
        duration: FPS.tick_of(frames),
        has_video: true,
        codec: "SYN".into(),
        ..Default::default()
    }
}

/// A session with one 96-frame, 23.976 fps movie shown in the Footage panel.
fn session() -> (Session, ItemId) {
    let mut s = Session::default();
    let item = s.edit("add", None, |p, _| Ok(p.add_item("clip.mov", Label::Aqua, None, ItemKind::Footage(movie("clip.mov", 96))))).unwrap();
    s.execute("footage.open", json!({"item": item.0})).unwrap();
    (s, item)
}

fn frame(s: &mut Session) -> i64 {
    s.execute("footage.info", json!({})).unwrap()["frame"].as_i64().unwrap()
}

#[test]
fn step_moves_by_whole_frames_and_stays_inside_the_footage() {
    let (mut s, _) = session();
    let r = s.execute("footage.step", json!({"frames": 5})).unwrap();
    assert_eq!(r["frame"], json!(5));
    assert_eq!(frame(&mut s), 5);
    s.execute("footage.step", json!({"frames": 10})).unwrap();
    assert_eq!(frame(&mut s), 15);
    s.execute("footage.step", json!({"frames": -1})).unwrap();
    assert_eq!(frame(&mut s), 14);
    s.execute("footage.step", json!({"frames": -500})).unwrap();
    assert_eq!(frame(&mut s), 0, "not before the first frame");
    s.execute("footage.step", json!({"frames": 500})).unwrap();
    assert_eq!(frame(&mut s), 95, "not past the last frame");
    assert!(s.execute("footage.step", json!({})).is_err(), "`frames` is required");
}

#[test]
fn go_reaches_the_ends_and_the_marks() {
    let (mut s, item) = session();
    s.execute("footage.go", json!({"to": "end"})).unwrap();
    assert_eq!(frame(&mut s), 95);
    s.execute("footage.go", json!({"to": "start"})).unwrap();
    assert_eq!(frame(&mut s), 0);
    // Unmarked: In is the start, Out the last frame.
    s.execute("footage.go", json!({"to": "out"})).unwrap();
    assert_eq!(frame(&mut s), 95);
    s.execute("footage.go", json!({"to": "in"})).unwrap();
    assert_eq!(frame(&mut s), 0);
    // Marked 12..=47: In goes to 12, Out to its last frame (47, not the frame after).
    s.execute("footage.setIn", json!({"item": item.0, "frame": 12})).unwrap();
    s.execute("footage.setOut", json!({"item": item.0, "frame": 47})).unwrap();
    s.execute("footage.go", json!({"to": "in"})).unwrap();
    assert_eq!(frame(&mut s), 12);
    s.execute("footage.go", json!({"to": "out"})).unwrap();
    assert_eq!(frame(&mut s), 47);
    assert!(s.execute("footage.go", json!({"to": "sideways"})).is_err());
    assert!(s.execute("footage.go", json!({})).is_err());
}

#[test]
fn frame_37_and_timecodes_jump_exactly() {
    let (mut s, item) = session();
    s.execute("footage.setTime", json!({"frame": 37})).unwrap();
    assert_eq!(frame(&mut s), 37, "typing frame 37 lands on frame 37 of a 23.976 file");
    // 23.976 counts timecode in 24ths: 0:00:01:02 is frame 26.
    s.execute("footage.go", json!({"timecode": "0:00:01:02"})).unwrap();
    assert_eq!(frame(&mut s), 26);
    // Relative: +12 frames on, -2 back.
    s.execute("footage.go", json!({"timecode": "+12"})).unwrap();
    assert_eq!(frame(&mut s), 38);
    s.execute("footage.go", json!({"timecode": "-2"})).unwrap();
    assert_eq!(frame(&mut s), 36);
    assert!(s.execute("footage.go", json!({"timecode": "soon"})).is_err());
    // Start Timecode applies: with the file starting at 100 frames, frame 0 reads 0:00:04:04.
    s.edit("start timecode", None, |p, _| {
        if let Some(ItemKind::Footage(f)) = p.item_mut(item).map(|i| &mut i.kind) {
            f.start_timecode = Some(100);
        }
        Ok(())
    })
    .unwrap();
    s.execute("footage.go", json!({"timecode": "0:00:04:04"})).unwrap();
    assert_eq!(frame(&mut s), 0);
    assert_eq!(s.execute("footage.info", json!({})).unwrap()["timecode"], json!("0:00:04:04"));
}

#[test]
fn in_12_out_47_spans_36_frames() {
    let (mut s, item) = session();
    s.execute("footage.setIn", json!({"item": item.0, "frame": 12})).unwrap();
    s.execute("footage.setOut", json!({"item": item.0, "frame": 47})).unwrap();
    let Some(ItemKind::Footage(f)) = s.project.item(item).map(|i| &i.kind) else { panic!("not footage") };
    let (a, b) = marked_frames(f).unwrap();
    assert_eq!((a, b), (12, 47));
    assert_eq!(b - a + 1, 36, "both ends are inclusive");
    // The panel's own view: Out is exclusive (the frame after).
    let v = s.state.footage_panel.clone().unwrap();
    assert_eq!((v.in_point, v.out_point), (Some(FPS.tick_of(12)), Some(FPS.tick_of(48))));
    // Clear In/Out forgets both.
    s.execute("footage.clearInOut", json!({})).unwrap();
    let v = s.state.footage_panel.clone().unwrap();
    assert_eq!((v.in_point, v.out_point), (None, None));
}

#[test]
fn close_empties_the_panel_and_keeps_the_marks() {
    let (mut s, item) = session();
    s.execute("footage.setIn", json!({"item": item.0, "frame": 10})).unwrap();
    s.execute("footage.close", json!({})).unwrap();
    assert!(s.state.footage_panel.is_none());
    let Some(ItemKind::Footage(f)) = s.project.item(item).map(|i| &i.kind) else { panic!("not footage") };
    assert_eq!(marked_frames(f).map(|m| m.0), Some(10), "the marks stay with the item");
    assert_eq!(s.execute("footage.info", json!({})).unwrap(), Value::Null);
    assert!(s.execute("footage.step", json!({"frames": 1})).is_err(), "nothing to step with the panel closed");
}

// ---------------------------------------------------------------- Import and Trim, the pref

/// Reports every path as a 30 s, 23.976 fps movie.
struct Probe;
impl effectcraft_engine::Importer for Probe {
    fn probe(&self, path: &str) -> Result<Footage, String> {
        Ok(Footage { path: path.into(), duration: FPS.tick_of(720), ..movie("x.mov", 720) })
    }
}

fn importing() -> Session {
    Session { importer: Some(Arc::new(Probe)), ..Default::default() }
}

/// The trim-window offers the session queued for the frontend.
fn offers(s: &mut Session) -> Vec<Value> {
    s.drain_events()
        .into_iter()
        .filter_map(|e| match e {
            Event::Frontend { command, params } if command == "file.importAndTrim" => Some(params),
            _ => None,
        })
        .collect()
}

#[test]
fn import_and_trim_offers_what_arrived_whatever_settings_say() {
    let mut s = importing();
    assert_eq!(s.prefs.import.open_trim_window, "off");
    let r = s.execute("file.importAndTrim", json!({"paths": ["/media/a.mov", "/media/b.mov"]})).unwrap();
    assert_eq!(r["items"].as_array().map(Vec::len), Some(2));
    let o = offers(&mut s);
    assert_eq!(o.len(), 1, "one offer for the whole import, not one for the command and one for file.import");
    assert_eq!(o[0]["always"], json!(true));
    assert_eq!(o[0]["items"], r["items"]);
    // In the background the offer names the job; the frontend waits for it.
    let r = s.execute("file.importAndTrim", json!({"paths": ["/media/c.mov"], "background": true})).unwrap();
    let job = r["job"].as_str().unwrap().to_string();
    let o = offers(&mut s);
    assert_eq!((o.len(), o[0]["job"].as_str()), (1, Some(job.as_str())));
    s.execute("jobs.wait", json!({})).unwrap();
    let rec = s.job_log.last().unwrap();
    assert_eq!((rec.id.as_str(), rec.status.as_str()), (job.as_str(), "done"));
    assert_eq!(rec.result["items"].as_array().map(Vec::len), Some(1), "the finished job names the items to open");
}

#[test]
fn plain_imports_offer_the_trim_window_only_when_settings_ask() {
    let mut s = importing();
    s.execute("file.import", json!({"paths": ["/media/a.mov"]})).unwrap();
    assert!(offers(&mut s).is_empty(), "Off is the default");
    s.execute("prefs.set", json!({"key": "import.openTrimWindow", "value": "longer"})).unwrap();
    s.execute("file.import", json!({"paths": ["/media/b.mov"]})).unwrap();
    let o = offers(&mut s);
    assert_eq!((o.len(), o[0]["always"].clone()), (1, json!(false)), "the frontend applies the length threshold");
    // Files that also go into a comp are not offered.
    s.execute("comp.new", json!({"name": "Main", "width": 320, "height": 180, "frameRate": 30, "duration": 4})).unwrap();
    s.execute("file.import", json!({"paths": ["/media/c.mov"], "addToComp": true})).unwrap();
    assert!(offers(&mut s).is_empty());
    s.execute("prefs.set", json!({"key": "import.openTrimWindow", "value": "always"})).unwrap();
    s.execute("file.import", json!({"paths": ["/media/d.mov"]})).unwrap();
    assert_eq!(offers(&mut s).len(), 1);
}

#[test]
fn the_trim_window_pref_round_trips_and_applies_its_threshold() {
    let mut p = Prefs::default();
    assert_eq!((p.import.open_trim_window.as_str(), p.import.trim_longer_than), ("off", 60.0));
    assert!(!p.trim_after_import(3600.0), "Off: never");
    p.set("import.openTrimWindow", json!("longer")).unwrap();
    p.set("import.trimLongerThan", json!(90)).unwrap();
    assert_eq!((p.get("import.openTrimWindow"), p.get("import.trimLongerThan")), (Some(json!("longer")), Some(json!(90.0))));
    assert!(!p.trim_after_import(90.0), "longer than 90 s means more than 90 s");
    assert!(p.trim_after_import(90.5));
    assert!(!p.trim_after_import(12.0));
    p.set("import.openTrimWindow", json!("always")).unwrap();
    assert!(p.trim_after_import(0.5));
    let back = Prefs::from_json(&p.to_json());
    assert_eq!(back, p, "saved and loaded again");
    assert_eq!((back.import.open_trim_window.as_str(), back.import.trim_longer_than), ("always", 90.0));
    // A settings file from before the pref existed loads with the defaults.
    let old = Prefs::from_json(r#"{"version": 2, "import": {"sequenceFps": 25.0}}"#);
    assert_eq!((old.import.open_trim_window.as_str(), old.import.trim_longer_than, old.import.sequence_fps), ("off", 60.0, 25.0));
}
