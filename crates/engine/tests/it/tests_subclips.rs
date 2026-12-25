//! the Markers panel in the
//! Window menu, Make Subclip named after a logged marker and marked as a subclip, a subclip
//! opening at its In point, and a new sequence that takes its first clip's size and frame rate.

use effectcraft_color::Label;
use effectcraft_project::{Footage, FootageKind, ItemId, ItemKind};
use effectcraft_time::{FrameRate, Tick};
use serde_json::json;

use effectcraft_engine::Session;

const FPS24: FrameRate = FrameRate::FPS_24;

fn movie(name: &str, rate: FrameRate, frames: i64, size: (u32, u32)) -> Footage {
    Footage {
        path: format!("/media/{name}"),
        kind: FootageKind::Video,
        width: size.0,
        height: size.1,
        frame_rate: rate,
        duration: rate.tick_of(frames),
        has_video: true,
        has_audio: true,
        codec: "SYN".into(),
        ..Default::default()
    }
}

fn add(s: &mut Session, name: &str, f: Footage) -> ItemId {
    s.edit("add", None, |p, _| Ok(p.add_item(name, Label::Aqua, None, ItemKind::Footage(f)))).unwrap()
}

fn footage(s: &Session, item: ItemId) -> Footage {
    match s.project.item(item).map(|i| &i.kind) {
        Some(ItemKind::Footage(f)) => f.clone(),
        _ => panic!("item {} is not footage", item.0),
    }
}

fn mark(s: &mut Session, item: ItemId, a: i64, b: i64) {
    s.execute("footage.setIn", json!({"item": item.0, "frame": a})).unwrap();
    s.execute("footage.setOut", json!({"item": item.0, "frame": b})).unwrap();
}

/// Whether the item's saved marks say it is a subclip (read from the saved JSON).
fn is_subclip(s: &Session, item: ItemId) -> bool {
    serde_json::to_value(footage(s, item).marks).unwrap()["subclip"] == json!(true)
}

/// Window ▸ Markers opens the Markers panel (it was only in the Review and All
/// Panels workspaces).
#[test]
fn the_window_menu_lists_the_markers_panel() {
    let row = effectcraft_engine::menus::entries()
        .into_iter()
        .find(|(path, e)| path.first().map(String::as_str) == Some("Window") && e.label == "Markers")
        .map(|(_, e)| (e.command.clone(), e.params.clone()));
    assert_eq!(row, Some(("window.panel".to_string(), json!({"panel": "markers"}))));
}

/// Make Subclip without a name takes the first line of the comment of the earliest
/// marker logged inside the In / Out (here on the logging sequence over the footage), and the new
/// item is marked as a subclip (the master is not); with no marker inside, the old
/// `name [in–out]`.
#[test]
fn make_subclip_is_named_after_a_logged_marker_and_is_marked_as_a_subclip() {
    let mut s = Session::default();
    let item = add(&mut s, "interview.mov", movie("interview.mov", FPS24, 240, (1920, 1080)));
    s.execute("sequence.fromFootage", json!({"item": item.0})).unwrap();
    for (t, c) in [(0.5, "Intro"), (3.5, "S1 how they met\nshe laughs"), (2.0, ""), (6.0, "S2 later")] {
        s.execute("markers.set", json!({"new": true, "time": t, "comment": c})).unwrap();
    }
    mark(&mut s, item, 36, 120); // 1.5 s .. 5 s
    let one = s.execute("footage.makeSubclip", json!({"item": item.0})).unwrap();
    assert_eq!(one["name"], json!("S1 how they met"));
    let sub = ItemId(one["item"].as_u64().unwrap());
    assert!(is_subclip(&s, sub), "{:?}", serde_json::to_value(footage(&s, sub).marks));
    assert!(!is_subclip(&s, item), "the master is not a subclip");
    // In / Out on the subclip keep it a subclip.
    s.execute("footage.setIn", json!({"item": sub.0, "frame": 40})).unwrap();
    assert!(is_subclip(&s, sub));
    // Nothing logged inside: the source name and the range.
    mark(&mut s, item, 200, 230);
    let two = s.execute("footage.makeSubclip", json!({"item": item.0})).unwrap();
    let f = footage(&s, item);
    assert_eq!(two["name"], json!(format!("interview.mov [{}–{}]", f.timecode(200), f.timecode(230))));
}

/// A subclip opened in the Footage panel starts at its In point (it showed 0:00 of
/// the master, outside the subclip); the master still opens at its start.
#[test]
fn a_subclip_opens_at_its_in_point() {
    let mut s = Session::default();
    let item = add(&mut s, "interview.mov", movie("interview.mov", FPS24, 240, (1920, 1080)));
    mark(&mut s, item, 36, 120);
    let sub = ItemId(s.execute("footage.makeSubclip", json!({"item": item.0})).unwrap()["item"].as_u64().unwrap());
    s.execute("footage.open", json!({"item": sub.0})).unwrap();
    assert_eq!(s.state.footage_panel.as_ref().map(|v| v.time), Some(FPS24.tick_of(36)));
    s.execute("footage.open", json!({"item": item.0})).unwrap();
    assert_eq!(s.state.footage_panel.as_ref().map(|v| v.time), Some(Tick::ZERO));
}

fn comp_format(s: &Session, comp: u64) -> (u32, u32, FrameRate) {
    let c = s.project.comp(ItemId(comp)).unwrap();
    (c.width, c.height, c.frame_rate)
}

/// A sequence made by the Project panel's button (`matchFirstClip`) takes the size
/// and frame rate of the first clip put into it, in the clip's undo step; later clips change
/// nothing, and a sequence made with its own settings keeps them.
#[test]
fn a_new_sequence_takes_the_size_and_rate_of_its_first_clip() {
    let mut s = Session::default();
    s.execute("project.setup", json!({"name": "Master", "width": 1920, "height": 1080, "frameRate": 30, "duration": 60})).unwrap();
    let a = add(&mut s, "a.mov", movie("a.mov", FPS24, 240, (1280, 720)));
    let b = add(&mut s, "b.mov", movie("b.mov", FrameRate::FPS_25, 250, (640, 360)));
    let cut = s.execute("sequence.new", json!({"name": "Cut", "matchFirstClip": true})).unwrap()["comp"].as_u64().unwrap();
    assert_eq!(comp_format(&s, cut), (1920, 1080, FrameRate::FPS_30), "the defaults until a clip comes");
    s.execute("clip.add", json!({"item": a.0, "time": 0})).unwrap();
    assert_eq!(comp_format(&s, cut), (1280, 720, FPS24));
    let c = s.project.comp(ItemId(cut)).unwrap();
    let l = &c.layers[0];
    assert_eq!((l.in_point, l.out_point), (Tick::ZERO, Tick::from_seconds_f64(10.0)), "the clip on the new frame grid");
    s.execute("clip.add", json!({"item": b.0, "time": 10})).unwrap();
    assert_eq!(comp_format(&s, cut), (1280, 720, FPS24), "the second clip changes nothing");
    // Undo the second and the first clip: the defaults come back with the first.
    assert!(s.undo());
    assert!(s.undo());
    assert_eq!(comp_format(&s, cut), (1920, 1080, FrameRate::FPS_30));
    // A sequence with its own settings keeps them.
    let own = s.execute("sequence.new", json!({"name": "Own"})).unwrap()["comp"].as_u64().unwrap();
    s.execute("clip.add", json!({"item": a.0, "time": 0})).unwrap();
    assert_eq!(comp_format(&s, own), (1920, 1080, FrameRate::FPS_30));
}
