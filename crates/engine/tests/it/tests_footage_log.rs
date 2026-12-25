//! Markers logged on footage (`footage.addMarker` …), kept beside the file's own cue
//! points, and subclips (selects) made from them.

use effectcraft_color::Label;
use effectcraft_engine::Session;
use effectcraft_project::{Footage, FootageKind, ItemId, ItemKind, Marker, Project};
use effectcraft_time::FrameRate;
use serde_json::json;

const FPS24: FrameRate = FrameRate::FPS_24;

fn movie() -> Footage {
    Footage {
        path: "/media/take.mov".into(),
        kind: FootageKind::Video,
        width: 64,
        height: 36,
        frame_rate: FPS24,
        duration: FPS24.tick_of(240),
        has_video: true,
        codec: "SYN".into(),
        ..Default::default()
    }
}

fn session() -> (Session, ItemId) {
    let mut s = Session::default();
    let id = s.edit("add", None, |p, _| Ok(p.add_item("take.mov", Label::Aqua, None, ItemKind::Footage(movie())))).unwrap();
    (s, id)
}

fn footage_of(p: &Project, item: ItemId) -> Footage {
    match p.item(item).map(|i| &i.kind) {
        Some(ItemKind::Footage(f)) => f.clone(),
        _ => panic!("not footage"),
    }
}

fn footage(s: &Session, item: ItemId) -> Footage {
    footage_of(&s.project, item)
}

fn add(s: &mut Session, item: ItemId, frame: i64, secs: f64, note: &str) {
    s.execute("footage.addMarker", json!({"item": item.0, "frame": frame, "duration": secs, "comment": note})).unwrap();
}

#[test]
fn markers_are_added_sorted_and_edited() {
    let (mut s, item) = session();
    add(&mut s, item, 48, 0.0, "late");
    add(&mut s, item, 24, 2.0, "early");
    let l = s.execute("footage.markers", json!({"item": item.0})).unwrap();
    assert_eq!(l[0]["comment"], "early");
    assert_eq!((l[0]["inFrame"].as_i64(), l[0]["outFrame"].as_i64()), (Some(24), Some(71)));
    assert!(l[1]["inFrame"].is_null(), "a point marker has no range");
    s.execute("footage.setMarker", json!({"item": item.0, "index": 1, "frame": 5, "comment": "moved"})).unwrap();
    assert_eq!(footage(&s, item).user_markers.0[0].comment, "moved");
    s.execute("footage.removeMarker", json!({"item": item.0, "index": 0})).unwrap();
    assert_eq!(footage(&s, item).user_markers.0.len(), 1);
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(footage(&s, item).user_markers.0.len(), 2);
    assert!(s.execute("footage.removeMarker", json!({"item": item.0, "index": 9})).is_err());
}

#[test]
fn the_default_time_is_the_footage_panels() {
    let (mut s, item) = session();
    s.execute("footage.open", json!({"item": item.0})).unwrap();
    s.execute("footage.setTime", json!({"frame": 30})).unwrap();
    s.execute("footage.addMarker", json!({})).unwrap();
    assert_eq!(footage(&s, item).user_markers.0[0].time, FPS24.tick_of(30));
}

#[test]
fn markers_survive_save_open_and_an_old_project_has_none() {
    let (mut s, item) = session();
    let old = s.project.to_json();
    assert!(!old.contains("userMarkers") && !old.contains("user_markers"), "no markers: nothing saved");
    assert!(footage_of(&Project::from_json(&old).unwrap(), item).user_markers.0.is_empty());
    add(&mut s, item, 24, 1.0, "keep");
    let text = s.project.to_json();
    let back = Project::from_json(&text).unwrap();
    assert_eq!(footage_of(&back, item).user_markers.0.len(), 1);
    assert_eq!(back.to_json(), text);
}

/// Reload Footage replaces `markers` with the probed cue points but keeps the logged ones.
#[test]
fn reload_footage_keeps_the_logged_markers() {
    struct Probe;
    impl effectcraft_engine::Importer for Probe {
        fn probe(&self, path: &str) -> std::result::Result<Footage, String> {
            Ok(Footage { path: path.into(), markers: vec![Marker { comment: "cue".into(), ..Default::default() }], ..movie() })
        }
    }
    let (mut s, item) = session();
    s.importer = Some(std::sync::Arc::new(Probe));
    add(&mut s, item, 24, 1.0, "mine");
    let r = s.execute("file.reloadFootage", json!({"item": item.0})).unwrap();
    assert_eq!(r["reloaded"], 1, "{r}");
    let f = footage(&s, item);
    assert_eq!(f.markers.len(), 1, "the file's cue points are the probed ones");
    assert_eq!(f.user_markers.0.len(), 1);
    assert_eq!(f.user_markers.0[0].comment, "mine");
}

#[test]
fn three_range_markers_make_three_named_subclips_in_a_selects_bin() {
    let (mut s, item) = session();
    add(&mut s, item, 24, 2.0, "Intro\nsecond line");
    add(&mut s, item, 96, 1.0, "Answer");
    add(&mut s, item, 150, 0.5, "");
    add(&mut s, item, 200, 0.0, "just a point");
    let r = s.execute("footage.makeSubclipsFromMarkers", json!({"item": item.0})).unwrap();
    let bin = ItemId(r["bin"].as_u64().unwrap());
    assert_eq!(s.project.item(bin).unwrap().name, "Selects");
    let items = r["items"].as_array().unwrap();
    assert_eq!(items.len(), 3, "the point marker makes none");
    let names: Vec<_> = items.iter().map(|i| i["name"].as_str().unwrap().to_string()).collect();
    assert_eq!(&names[..2], ["Intro", "Answer"]);
    assert!(names[2].starts_with("take.mov ["), "{names:?}");
    let spans: Vec<_> = items.iter().map(|i| (i["inFrame"].as_i64().unwrap(), i["outFrame"].as_i64().unwrap())).collect();
    assert_eq!(spans, [(24, 71), (96, 119), (150, 161)]);
    for i in items {
        let sub = ItemId(i["item"].as_u64().unwrap());
        assert_eq!(s.project.item(sub).unwrap().parent, Some(bin));
        let f = footage(&s, sub);
        assert!(f.marks.0.is_some_and(|m| m.subclip) && f.user_markers.0.is_empty());
    }
    // A second run reuses the bin; one undo step per run.
    let again = s.execute("footage.makeSubclipsFromMarkers", json!({"item": item.0})).unwrap();
    assert_eq!(again["bin"], r["bin"]);
    assert_eq!(again["items"][0]["name"], "Intro 2");
    s.execute("edit.undo", json!({})).unwrap();
    assert!(s.project.find_by_name("Intro 2").is_none() && s.project.find_by_name("Intro").is_some());
}

#[test]
fn make_subclip_from_one_marker_and_a_point_marker_is_refused() {
    let (mut s, item) = session();
    add(&mut s, item, 24, 2.0, "Intro");
    add(&mut s, item, 100, 0.0, "point");
    let r = s.execute("footage.makeSubclipFromMarker", json!({"item": item.0, "index": 0})).unwrap();
    assert_eq!((r["name"].as_str(), r["inFrame"].as_i64(), r["outFrame"].as_i64()), (Some("Intro"), Some(24), Some(71)));
    assert!(s.execute("footage.makeSubclipFromMarker", json!({"item": item.0, "index": 1})).is_err());
    let (mut e, it2) = session();
    add(&mut e, it2, 100, 0.0, "point");
    assert!(e.execute("footage.makeSubclipsFromMarkers", json!({"item": it2.0})).is_err());
}

#[test]
fn set_in_out_to_marker_sets_the_marks() {
    let (mut s, item) = session();
    add(&mut s, item, 24, 2.0, "range");
    add(&mut s, item, 150, 0.0, "point");
    let r = s.execute("footage.markerToInOut", json!({"item": item.0, "index": 0})).unwrap();
    assert_eq!((r["inFrame"].as_i64(), r["outFrame"].as_i64()), (Some(24), Some(71)));
    assert_eq!(footage(&s, item).marks.0.map(|m| (m.in_frame, m.out_frame)), Some((24, 71)));
    let r = s.execute("footage.markerToInOut", json!({"item": item.0, "index": 1, "which": "out"})).unwrap();
    assert_eq!((r["inFrame"].as_i64(), r["outFrame"].as_i64()), (Some(24), Some(150)));
    s.execute("footage.markerToInOut", json!({"item": item.0, "index": 1, "which": "in"})).unwrap();
    assert_eq!(footage(&s, item).marks.0.map(|m| (m.in_frame, m.out_frame)), Some((150, 150)));
}

/// Review: the end Set In/Out to Marker leaves alone follows Set In / Set Out: an Out before the
/// marker goes to the last frame, an In after it to the first (not a one-frame range).
#[test]
fn set_in_or_out_to_marker_moves_a_crossed_end_as_set_in_and_set_out_do() {
    let (mut s, item) = session();
    add(&mut s, item, 30, 0.0, "early");
    add(&mut s, item, 150, 0.0, "late");
    let marks = |s: &Session| footage(s, item).marks.0.map(|m| (m.in_frame, m.out_frame));
    s.execute("footage.setIn", json!({"item": item.0, "frame": 40})).unwrap();
    s.execute("footage.setOut", json!({"item": item.0, "frame": 100})).unwrap();
    s.execute("footage.markerToInOut", json!({"item": item.0, "index": 1, "which": "in"})).unwrap();
    assert_eq!(marks(&s), Some((150, 239)), "In past the Out: the Out goes to the end");
    s.execute("footage.setIn", json!({"item": item.0, "frame": 40})).unwrap();
    s.execute("footage.setOut", json!({"item": item.0, "frame": 100})).unwrap();
    s.execute("footage.markerToInOut", json!({"item": item.0, "index": 1})).unwrap();
    assert_eq!(marks(&s), Some((150, 239)), "a point marker (both) sets In the same way");
    s.execute("footage.setIn", json!({"item": item.0, "frame": 40})).unwrap();
    s.execute("footage.setOut", json!({"item": item.0, "frame": 100})).unwrap();
    s.execute("footage.markerToInOut", json!({"item": item.0, "index": 0, "which": "out"})).unwrap();
    assert_eq!(marks(&s), Some((0, 30)), "Out before the In: the In goes to the start");
    // An end on the right side stays.
    s.execute("footage.setIn", json!({"item": item.0, "frame": 10})).unwrap();
    s.execute("footage.markerToInOut", json!({"item": item.0, "index": 0, "which": "in"})).unwrap();
    assert_eq!(marks(&s), Some((30, 30)));
}

/// Make Subclip (In / Out) is named after a logged marker inside the range.
#[test]
fn make_subclip_is_named_from_a_logged_marker_inside_the_range() {
    let (mut s, item) = session();
    add(&mut s, item, 60, 0.0, "Great answer");
    s.execute("footage.setIn", json!({"item": item.0, "frame": 40})).unwrap();
    s.execute("footage.setOut", json!({"item": item.0, "frame": 90})).unwrap();
    let r = s.execute("footage.makeSubclip", json!({"item": item.0})).unwrap();
    assert_eq!(r["name"], "Great answer");
}

/// Interpret Footage and Apply Interpretation keep the logged markers on their
/// frames (their times follow the new frame rate).
#[test]
fn conforming_the_frame_rate_keeps_the_logged_markers_on_their_frames() {
    let (mut s, item) = session();
    add(&mut s, item, 120, 2.0, "take");
    let at_30 = FrameRate::FPS_30;
    s.execute("file.interpretFootage", json!({"items": [item.0], "frameRate": 30})).unwrap();
    assert_eq!(footage(&s, item).frame_rate, at_30);
    let m = s.execute("footage.markers", json!({"item": item.0})).unwrap();
    assert_eq!((m[0]["frame"].as_i64(), m[0]["inFrame"].as_i64()), (Some(120), Some(120)), "{m}");
    assert_eq!(footage(&s, item).user_markers.0[0].duration, at_30.tick_of(48), "2 s at 24 fps is 48 frames");
    // Undo puts the rate and the markers back exactly.
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!((footage(&s, item).frame_rate, footage(&s, item).user_markers.0[0].time), (FPS24, FPS24.tick_of(120)));
    // Apply Interpretation: the remembered interpretation is a 12 fps conform.
    let (mut s, item) = session();
    add(&mut s, item, 120, 0.0, "take");
    let other = s.edit("add", None, |p, _| Ok(p.add_item("o.mov", Label::Aqua, None, ItemKind::Footage(movie())))).unwrap();
    s.execute("file.interpretFootage", json!({"items": [other.0], "frameRate": 12})).unwrap();
    s.execute("file.rememberInterpretation", json!({"items": [other.0]})).unwrap();
    s.execute("file.applyInterpretation", json!({"items": [item.0]})).unwrap();
    assert_eq!(footage(&s, item).frame_rate, FrameRate::new(12, 1));
    let m = s.execute("footage.markers", json!({"item": item.0})).unwrap();
    assert_eq!(m[0]["frame"].as_i64(), Some(120), "{m}");
}
