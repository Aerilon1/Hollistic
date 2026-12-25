//! Renaming a Project item renames the layers that carry its old name or a numbered
//! copy of it, in every composition, in one undo step; layers named otherwise keep their names.

use std::sync::Arc;

use effectcraft_project::{Footage, FootageKind};
use effectcraft_time::{FrameRate, Tick};
use serde_json::json;

use effectcraft_engine::Session;

struct Movies;
impl effectcraft_engine::Importer for Movies {
    fn probe(&self, path: &str) -> std::result::Result<Footage, String> {
        Ok(Footage {
            path: path.to_string(),
            kind: FootageKind::Video,
            width: 64,
            height: 48,
            frame_rate: FrameRate::new(10, 1),
            duration: Tick::from_seconds_f64(2.0),
            has_video: true,
            loop_count: 1,
            ..Default::default()
        })
    }
}

fn names(s: &Session, comp: &str) -> Vec<String> {
    let (_, c) = s.project.comps().find(|(id, _)| s.project.item(**id).is_some_and(|i| i.name == comp)).expect("comp");
    let mut v: Vec<String> = c.layers.iter().map(|l| l.name.clone()).collect();
    v.sort();
    v
}

#[test]
fn renaming_an_item_renames_its_layers_in_every_comp_in_one_undo_step() {
    let mut s = Session { importer: Some(Arc::new(Movies)), ..Default::default() };
    s.execute("comp.new", json!({"name": "Main", "width": 64, "height": 48, "duration": 2, "frameRate": 10})).unwrap();
    let item = s.execute("file.import", json!({"paths": ["/m/a.mkv"]})).unwrap()["items"][0].as_u64().unwrap();
    let mut ids = vec![];
    for _ in 0..3 {
        ids.push(s.execute("layer.addItem", json!({"item": item})).unwrap()["layer"].as_u64().unwrap());
    }
    // The newest layer is the first in the stack: rename the last one added by hand.
    s.execute("layer.rename", json!({"layer": ids[2], "name": "Hero"})).unwrap();
    s.execute("comp.new", json!({"name": "Other", "width": 64, "height": 48, "duration": 2, "frameRate": 10})).unwrap();
    s.execute("layer.addItem", json!({"item": item})).unwrap();
    assert_eq!(names(&s, "Main"), ["Hero", "a.mkv", "a.mkv 2"]);

    let steps = s.history.undo.len();
    s.execute("project.rename", json!({"item": item, "name": "b"})).unwrap();
    assert_eq!(names(&s, "Main"), ["Hero", "b", "b 2"]);
    assert_eq!(names(&s, "Other"), ["b"]);
    assert_eq!(s.project.item(effectcraft_project::ItemId(item)).unwrap().name, "b");
    assert_eq!(s.history.undo.len(), steps + 1, "one undo step");

    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(names(&s, "Main"), ["Hero", "a.mkv", "a.mkv 2"]);
    assert_eq!(names(&s, "Other"), ["a.mkv"]);
}
