//! New Comp from Selection's name and rate for stills, and the import
//! warning when an image sequence's rate differs from the open composition's.

use std::sync::Arc;

use effectcraft_color::Label;
use effectcraft_engine::{Importer, Session};
use effectcraft_project::{Footage, FootageKind, ItemId, ItemKind};
use effectcraft_time::FrameRate;
use serde_json::{Value, json};

fn still() -> ItemKind {
    ItemKind::Footage(Footage { kind: FootageKind::Still, width: 200, height: 100, has_video: true, ..Default::default() })
}

fn comp_named(s: &Session, id: &Value) -> (String, FrameRate) {
    let it = s.project.item(ItemId(id.as_u64().unwrap())).unwrap();
    let ItemKind::Comp(c) = &it.kind else { panic!("comp") };
    (it.name.clone(), c.frame_rate)
}

/// One comp from several items of one Project folder is named after the folder; stills take the
/// open comp's frame rate, not 29.97.
#[test]
fn new_comp_from_selection_names_after_the_folder_and_uses_the_open_rate() {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "Scene", "width": 320, "height": 180, "duration": 4, "frameRate": 24})).unwrap();
    let p = Arc::make_mut(&mut s.project);
    let folder = p.add_item("Speaker B", Label::None, None, ItemKind::Folder);
    let head = p.add_item("head.png", Label::None, Some(folder), still());
    let body = p.add_item("body.png", Label::None, Some(folder), still());
    let loose = p.add_item("loose.png", Label::None, None, still());
    s.state.project_selection = vec![head, body];
    let r = s.execute("file.newCompFromSelection", json!({"single": true})).unwrap();
    assert_eq!(comp_named(&s, &r["comps"][0]), ("Speaker B".to_string(), FrameRate::FPS_24));
    // Items from different places keep the first item's name.
    s.state.project_selection = vec![head, loose];
    let r = s.execute("file.newCompFromSelection", json!({"single": true})).unwrap();
    assert_eq!(comp_named(&s, &r["comps"][0]).0, "head");
}

struct Stills;
impl Importer for Stills {
    fn probe(&self, path: &str) -> Result<Footage, String> {
        Ok(Footage { path: path.into(), kind: FootageKind::Still, width: 64, height: 32, has_video: true, ..Default::default() })
    }
}

/// An image sequence imported while a 24 fps comp is open says it came in at the Settings rate.
#[test]
fn a_sequence_import_names_the_rate_when_it_differs_from_the_open_comp() {
    let dir = std::env::temp_dir().join(format!("ec-stills-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let files: Vec<String> = (1..=3)
        .map(|n| {
            let f = dir.join(format!("mouth_{n:04}.png"));
            std::fs::write(&f, b"").unwrap();
            f.to_string_lossy().to_string()
        })
        .collect();
    let mut s = Session { importer: Some(Arc::new(Stills)), ..Default::default() };
    s.prefs.import.sequence_fps = 30.0;
    let r = s.execute("file.import", json!({"paths": files, "sequence": true})).unwrap();
    assert!(r["warnings"].as_array().is_some_and(|w| w.is_empty()), "no comp open: {r}");
    s.execute("comp.new", json!({"name": "Scene", "width": 320, "height": 180, "duration": 4, "frameRate": 24})).unwrap();
    let r = s.execute("file.import", json!({"paths": files, "sequence": true})).unwrap();
    let w = r["warnings"][0].as_str().unwrap_or_default();
    assert!(w.contains("30 fps") && w.contains("24.000 fps"), "{r}");
    // An explicit rate is what the caller asked for: no warning.
    let r = s.execute("file.import", json!({"paths": files, "sequence": true, "frameRate": 30})).unwrap();
    assert!(r["warnings"].as_array().is_some_and(|w| w.is_empty()), "{r}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// One comp per item keeps each item's name, even from one folder.
#[test]
fn one_comp_per_item_keeps_the_items_names() {
    let mut s = Session::default();
    let p = Arc::make_mut(&mut s.project);
    let folder = p.add_item("Speaker B", Label::None, None, ItemKind::Folder);
    let head = p.add_item("head.png", Label::None, Some(folder), still());
    let body = p.add_item("body.png", Label::None, Some(folder), still());
    s.state.project_selection = vec![head, body];
    let r = s.execute("file.newCompFromSelection", json!({"single": false})).unwrap();
    let names: Vec<String> = r["comps"].as_array().unwrap().iter().map(|c| comp_named(&s, c).0).collect();
    assert_eq!(names, ["head", "body"]);
    // No comp open: a still keeps the 29.97 default.
    assert_eq!(comp_named(&s, &r["comps"][0]).1, FrameRate::FPS_29_97);
}

/// No warning when the open comp runs at the sequence's rate.
#[test]
fn a_sequence_import_at_the_open_comps_rate_says_nothing() {
    let dir = std::env::temp_dir().join(format!("ec-stills-same-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let files: Vec<String> = (1..=3)
        .map(|n| {
            let f = dir.join(format!("mouth_{n:04}.png"));
            std::fs::write(&f, b"").unwrap();
            f.to_string_lossy().to_string()
        })
        .collect();
    let mut s = Session { importer: Some(Arc::new(Stills)), ..Default::default() };
    s.prefs.import.sequence_fps = 24.0;
    s.execute("comp.new", json!({"name": "Scene", "width": 320, "height": 180, "duration": 4, "frameRate": 24})).unwrap();
    let r = s.execute("file.import", json!({"paths": files, "sequence": true})).unwrap();
    assert!(r["warnings"].as_array().is_some_and(|w| w.is_empty()), "{r}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// The sequence rate note is an information toast, not an error toast.
#[test]
fn the_sequence_rate_note_is_not_an_error_toast() {
    let dir = std::env::temp_dir().join(format!("ec-stills-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let files: Vec<String> = (1..=3)
        .map(|n| {
            let f = dir.join(format!("mouth_{n:04}.png"));
            std::fs::write(&f, b"").unwrap();
            f.to_string_lossy().to_string()
        })
        .collect();
    let mut s = Session { importer: Some(Arc::new(Stills)), ..Default::default() };
    s.prefs.import.sequence_fps = 30.0;
    s.execute("comp.new", json!({"name": "Scene", "width": 320, "height": 180, "duration": 4, "frameRate": 24})).unwrap();
    s.drain_events();
    s.execute("file.import", json!({"paths": files, "sequence": true})).unwrap();
    let toasts: Vec<(String, bool)> = s
        .drain_events()
        .into_iter()
        .filter_map(|e| match e {
            effectcraft_engine::Event::Toast { message, error } if message.contains("Image sequence imported at") => Some((message, error)),
            _ => None,
        })
        .collect();
    assert_eq!(toasts.len(), 1, "{toasts:?}");
    assert!(!toasts[0].1, "an info toast: {toasts:?}");
    let _ = std::fs::remove_dir_all(&dir);
}
