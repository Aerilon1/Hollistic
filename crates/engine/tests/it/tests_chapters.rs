//! Output Module ▸ Chapters over the command API (`renderQueue.setOutputModule`
//! param `chapters`).

use effectcraft_project::render_queue::ChapterMode;
use serde_json::json;

use effectcraft_engine::Session;

#[test]
fn chapters_are_set_saved_and_undone_and_bad_values_refused() {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "C", "width": 64, "height": 36, "frameRate": 24, "duration": 2})).unwrap();
    let id = s.execute("renderQueue.add", json!({"comp": "C", "format": "h264"})).unwrap()["item"].clone();
    assert_eq!(s.project.render_queue[0].output.chapters, ChapterMode::ChapterMarkers, "chapter markers by default");
    s.execute("renderQueue.setOutputModule", json!({"item": id, "chapters": "allMarkers"})).unwrap();
    assert_eq!(s.project.render_queue[0].output.chapters, ChapterMode::AllMarkers);
    let p = effectcraft_project::Project::from_json(&s.project.to_json()).unwrap();
    assert_eq!(p.render_queue[0].output.chapters, ChapterMode::AllMarkers);
    assert!(s.project.render_queue[0].output.describe().iter().any(|(k, v)| *k == "Chapters" && v == "All Markers"));
    s.execute("renderQueue.setOutputModule", json!({"item": id, "chapters": "off"})).unwrap();
    assert_eq!(s.project.render_queue[0].output.chapters, ChapterMode::Off);
    assert!(s.undo());
    assert_eq!(s.project.render_queue[0].output.chapters, ChapterMode::AllMarkers);
    let e = s.execute("renderQueue.setOutputModule", json!({"item": id, "chapters": "some"})).unwrap_err().to_string();
    assert!(e.contains("chapters: off|chapterMarkers|allMarkers"), "{e}");
    // A project saved without the field loads with the default; the default is not written.
    let mut fresh = Session::default();
    fresh.execute("comp.new", json!({"name": "C", "width": 64, "height": 36, "frameRate": 24, "duration": 2})).unwrap();
    fresh.execute("renderQueue.add", json!({"comp": "C", "format": "h264"})).unwrap();
    assert!(!fresh.project.to_json().contains("\"chapters\""));
}
