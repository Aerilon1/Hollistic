//! `file.import {newSequence, newComp}`: Home's Import Footage makes a sequence, the empty viewer's New Composition
//! From Footage a composition, each matching the footage, once the import has finished.

use effectcraft_engine::Session;
use effectcraft_engine::project::{Footage, FootageKind};
use effectcraft_engine::time::{FrameRate, Tick};
use serde_json::json;
use std::sync::Arc;

struct Probe;
impl effectcraft_engine::Importer for Probe {
    fn probe(&self, path: &str) -> Result<Footage, String> {
        if path.ends_with(".xyz") {
            return Err("unsupported file".into());
        }
        let (width, height, rate, secs) = if path.ends_with("b.mp4") { (640, 360, FrameRate::FPS_30, 2.0) } else { (1280, 544, FrameRate::FPS_24, 3.0) };
        Ok(Footage {
            path: path.into(),
            kind: FootageKind::Video,
            width,
            height,
            frame_rate: rate,
            duration: Tick::from_seconds_f64(secs),
            has_video: true,
            loop_count: 1,
            ..Default::default()
        })
    }
}

/// A real data file: the engine reads those itself, without the importer.
fn csv() -> String {
    let dir = std::env::temp_dir().join(format!("ec-import-new-comp-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("notes.csv");
    std::fs::write(
        &path, "a,b
1,2
",
    )
    .unwrap();
    path.to_string_lossy().into_owned()
}

fn session() -> Session {
    Session { importer: Some(Arc::new(Probe)), ..Default::default() }
}

#[test]
fn a_background_import_makes_a_comp_matching_the_footage() {
    let mut s = session();
    s.execute("file.import", json!({"paths": ["/m/a.mp4"], "background": true, "newComp": true})).unwrap();
    assert!(s.active_comp().is_none(), "nothing until the import has finished");
    s.execute("jobs.wait", json!({})).unwrap();
    let c = s.active_comp().expect("the new comp is open");
    assert_eq!((c.width, c.height, c.frame_rate, c.duration), (1280, 544, FrameRate::FPS_24, Tick::from_seconds_f64(3.0)));
    assert_eq!(c.layers.iter().map(|l| l.name.as_str()).collect::<Vec<_>>(), ["a.mp4"]);
}

#[test]
fn several_files_make_one_comp_matching_the_first() {
    let mut s = session();
    let r = s.execute("file.import", json!({"paths": ["/m/a.mp4", "/m/b.mp4", csv()], "newComp": true})).unwrap();
    assert_eq!(r["comps"].as_array().map(Vec::len), Some(1), "{r}");
    let c = s.active_comp().unwrap();
    assert_eq!((c.width, c.height), (1280, 544));
    assert_eq!(c.layers.iter().map(|l| l.name.as_str()).collect::<Vec<_>>(), ["a.mp4", "b.mp4"], "the data file is no layer");
}

#[test]
fn nothing_usable_makes_no_comp_and_a_plain_import_still_makes_none() {
    let mut s = session();
    let r = s.execute("file.import", json!({"paths": ["/m/d.xyz", csv()], "newComp": true})).unwrap();
    assert!(s.project.comps().next().is_none() && r["errors"].as_array().is_some_and(|e| e.len() == 1), "{r}");
    s.execute("file.import", json!({"paths": ["/m/a.mp4"]})).unwrap();
    assert!(s.project.comps().next().is_none());
}

#[test]
fn import_footage_makes_a_sequence_matching_the_footage() {
    let mut s = session();
    s.execute("file.import", json!({"paths": ["/m/a.mp4"], "background": true, "newSequence": true})).unwrap();
    assert!(s.active_comp().is_none(), "nothing until the import has finished");
    s.execute("jobs.wait", json!({})).unwrap();
    assert!(effectcraft_engine::commands::edit_tracks::edit_view(&s), "opened in Edit view");
    let c = s.active_comp().expect("the new sequence is open");
    assert!(c.edit.is_some(), "a sequence");
    assert_eq!((c.width, c.height, c.frame_rate, c.duration), (1280, 544, FrameRate::FPS_24, Tick::from_seconds_f64(3.0)));
    assert_eq!(c.layers.len(), 1);
}

#[test]
fn several_files_go_end_to_end_in_one_sequence() {
    let mut s = session();
    let r = s.execute("file.import", json!({"paths": ["/m/a.mp4", "/m/b.mp4", csv()], "newSequence": true})).unwrap();
    assert_eq!(r["comps"].as_array().map(Vec::len), Some(1), "{r}");
    assert!(r["errors"].as_array().is_some_and(Vec::is_empty), "{r}");
    let c = s.active_comp().unwrap();
    assert!(c.edit.is_some());
    assert_eq!((c.width, c.height, c.frame_rate), (1280, 544, FrameRate::FPS_24), "the first file's");
    assert_eq!(c.layers.len(), 2, "the data file is no clip");
    let mut spans: Vec<(f64, f64)> = c.layers.iter().map(|l| (l.in_point.seconds(), l.out_point.seconds())).collect();
    spans.sort_by(|a, b| a.0.total_cmp(&b.0));
    assert_eq!(spans, [(0.0, 3.0), (3.0, 5.0)], "end to end");
    assert_eq!(c.duration, Tick::from_seconds_f64(5.0), "as long as its clips");
    // One undo removes the sequence, and leaves the footage.
    s.execute("edit.undo", json!({})).unwrap();
    assert!(s.project.comps().next().is_none());
    assert_eq!(s.project.items.len(), 3);
}

#[test]
fn nothing_usable_makes_no_sequence() {
    let mut s = session();
    let r = s.execute("file.import", json!({"paths": ["/m/d.xyz", csv()], "newSequence": true})).unwrap();
    assert!(s.project.comps().next().is_none() && r["errors"].as_array().is_some_and(|e| e.len() == 1), "{r}");
}
