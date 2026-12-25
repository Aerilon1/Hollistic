//! An export's notes reach the Render Queue: `renderQueue.render {wait: true}` and
//! `renderQueue.list` show a finished item's notes and its warning (footage that failed to
//! decode), a clean render has no `notes` key, and the offload's `ItemUpdate::Finished` reads
//! an older worker's JSON without them.

use std::sync::Arc;

use effectcraft_project::render_queue::{OutputFormat, RenderStatus};
use serde_json::json;

use effectcraft_engine::render_queue::{CANCELLED, ItemNotes, ItemUpdate};
use effectcraft_engine::{ExportJob, ExportResult, Exporter, Session};

const FAILED: &str = "3 frames of D:\\clips\\a.mp4 failed to decode and rendered without it";

/// Finishes every export with `notes` (and `warning`).
struct Noted {
    notes: Vec<&'static str>,
    warning: bool,
}

impl Exporter for Noted {
    fn formats(&self) -> Vec<OutputFormat> {
        OutputFormat::ALL.to_vec()
    }
    fn export(&self, job: &ExportJob, progress: &mut dyn FnMut(u64, u64) -> bool) -> Result<ExportResult, String> {
        if !progress(1, 1) {
            return Err(CANCELLED.into());
        }
        Ok(ExportResult {
            path: job.path.to_string(),
            frames: 1,
            notes: self.notes.iter().map(|s| s.to_string()).collect(),
            warning: self.warning,
            ..Default::default()
        })
    }
}

fn session(exporter: Noted) -> Session {
    let mut s = Session::default();
    s.execute("file.openDemoProject", json!({})).unwrap();
    s.exporter = Some(Arc::new(exporter));
    s
}

#[test]
fn the_list_shows_a_finished_items_notes_and_warning() {
    let mut s = session(Noted { notes: vec![FAILED, "Rendered on the CPU"], warning: true });
    s.execute("renderQueue.add", json!({"output": effectcraft_engine::test_support::tmp_out("notes/a.mp4")})).unwrap();
    let r = s.execute("renderQueue.render", json!({"wait": true})).unwrap();
    // The item finished (a decode failure is a warning, not a stop) ...
    assert_eq!(s.project.render_queue[0].status, RenderStatus::Done);
    // ... and `render {wait: true}` returns its notes.
    assert_eq!(r["items"][0]["warning"], json!(true), "{r}");
    assert_eq!(r["items"][0]["notes"], json!([FAILED, "Rendered on the CPU"]), "{r}");
    let l = s.execute("renderQueue.list", json!({})).unwrap();
    let item = &l["items"][0];
    assert_eq!(item["warning"], json!(true), "{l}");
    assert_eq!(item["notes"][0], json!(FAILED), "{l}");
    let id = s.project.render_queue[0].id;
    assert_eq!(s.render_notes.get(&id).map(|n| n.notes.len()), Some(2));
}

#[test]
fn informational_notes_are_not_a_warning() {
    let mut s = session(Noted { notes: vec!["Rendered on the CPU"], warning: false });
    s.execute("renderQueue.add", json!({"output": effectcraft_engine::test_support::tmp_out("notes/b.mp4")})).unwrap();
    s.execute("renderQueue.render", json!({"wait": true})).unwrap();
    let l = s.execute("renderQueue.list", json!({})).unwrap();
    assert_eq!(l["items"][0]["warning"], json!(false), "{l}");
    assert_eq!(l["items"][0]["notes"], json!(["Rendered on the CPU"]), "{l}");
}

#[test]
fn a_clean_render_has_no_notes_key() {
    let mut s = session(Noted { notes: vec![], warning: false });
    s.execute("renderQueue.add", json!({"output": effectcraft_engine::test_support::tmp_out("notes/c.mp4")})).unwrap();
    s.execute("renderQueue.render", json!({"wait": true})).unwrap();
    let l = s.execute("renderQueue.list", json!({})).unwrap();
    let item = l["items"][0].as_object().expect("an item");
    assert!(!item.contains_key("notes") && !item.contains_key("warning"), "{l}");
    assert!(s.render_notes.is_empty());
}

#[test]
fn finished_updates_read_old_json_and_keep_new_fields() {
    // The render offload sends `ItemUpdate`s between processes: an older worker's JSON has no
    // notes, and empty notes aren't written.
    let plain = ItemUpdate::Finished { id: 3, status: RenderStatus::Done, seconds: 1.5, output: Some("/a.mp4".into()), notes: ItemNotes::default() };
    let old = serde_json::to_string(&plain).unwrap();
    assert!(!old.contains("notes"), "{old}");
    match serde_json::from_str::<ItemUpdate>(&old).unwrap() {
        ItemUpdate::Finished { id: 3, notes, .. } => assert!(notes.is_empty()),
        other => panic!("{other:?}"),
    }
    let noted = ItemNotes { notes: vec![FAILED.into()], warning: true };
    let with = ItemUpdate::Finished { id: 4, status: RenderStatus::Done, seconds: 2.0, output: None, notes: noted.clone() };
    let text = serde_json::to_string(&with).unwrap();
    match serde_json::from_str::<ItemUpdate>(&text).unwrap() {
        ItemUpdate::Finished { id: 4, notes, .. } => assert_eq!(notes, noted),
        other => panic!("{other:?}"),
    }
    // An `ExportResult` without notes serialises as before.
    let r = serde_json::to_value(ExportResult { path: "/a.mp4".into(), ..Default::default() }).unwrap();
    assert!(r.get("notes").is_none() && r.get("warning").is_none(), "{r}");
}

/// Item ids are reused, so a note must not outlive its item or its project.
fn with_note(s: &mut Session) -> u64 {
    s.execute("renderQueue.add", json!({"output": effectcraft_engine::test_support::tmp_out("notes/d.mp4")})).unwrap();
    let id = s.project.render_queue[0].id;
    s.render_notes.insert(id, ItemNotes { notes: vec![FAILED.into()], warning: true });
    id
}

#[test]
fn opening_another_project_clears_the_notes() {
    let mut s = session(Noted { notes: vec![], warning: false });
    with_note(&mut s);
    s.execute("file.openDemoProject", json!({})).unwrap();
    assert!(s.render_notes.is_empty(), "{:?}", s.render_notes);
    s.execute("renderQueue.add", json!({"output": effectcraft_engine::test_support::tmp_out("notes/e.mp4")})).unwrap();
    let l = s.execute("renderQueue.list", json!({})).unwrap();
    assert!(l["items"][0].get("notes").is_none(), "{l}");
}

#[test]
fn removing_an_item_drops_its_notes() {
    let mut s = session(Noted { notes: vec![], warning: false });
    let id = with_note(&mut s);
    s.execute("renderQueue.remove", json!({"item": id})).unwrap();
    assert!(!s.render_notes.contains_key(&id));
    s.execute("renderQueue.add", json!({"output": effectcraft_engine::test_support::tmp_out("notes/f.mp4")})).unwrap();
    let l = s.execute("renderQueue.list", json!({})).unwrap();
    assert!(l["items"][0].get("notes").is_none() && l["items"][0].get("warning").is_none(), "{l}");
}

/// An undone add (or a deleted comp's items) takes the notes with it: the
/// next item gets the same id and must not show them.
#[test]
fn undoing_an_add_drops_its_notes() {
    let mut s = session(Noted { notes: vec![], warning: false });
    let id = with_note(&mut s);
    s.execute("edit.undo", json!({})).unwrap();
    assert!(s.project.render_queue.is_empty());
    assert!(!s.render_notes.contains_key(&id), "{:?}", s.render_notes);
    s.execute("renderQueue.add", json!({"output": effectcraft_engine::test_support::tmp_out("notes/g.mp4")})).unwrap();
    assert_eq!(s.project.render_queue[0].id, id, "the id is reused");
    let l = s.execute("renderQueue.list", json!({})).unwrap();
    assert!(l["items"][0].get("notes").is_none() && l["items"][0].get("warning").is_none(), "{l}");
}

/// An edit elsewhere keeps a still-queued item's notes.
#[test]
fn an_unrelated_edit_keeps_a_queued_items_notes() {
    let mut s = session(Noted { notes: vec![], warning: false });
    let id = with_note(&mut s);
    s.execute("comp.new", json!({"name": "Other", "width": 64, "height": 64, "duration": 1, "open": false})).unwrap();
    assert!(s.render_notes.contains_key(&id), "{:?}", s.render_notes);
}
