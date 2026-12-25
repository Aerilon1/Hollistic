//! M13.7 menu items: File ▸ Watch Folder and Help ▸ In-App / Online Tutorials.

use std::sync::Arc;

use serde_json::json;

use crate::rq_tests::MockExporter;
use crate::{Event, Session};

fn out_dir(name: &str) -> std::path::PathBuf {
    let d = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/test-out").join(name);
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

#[test]
fn watch_folder_renders_queued_projects_and_writes_status() {
    let dir = out_dir("watch-folder");
    let ex = Arc::new(MockExporter { log: Default::default() });
    // A project with a queued render, and one (in a subfolder) with nothing queued.
    let mut a = Session { exporter: Some(ex.clone()), ..Default::default() };
    a.execute("comp.new", json!({"name": "Shot", "width": 32, "height": 32, "frameRate": 10, "duration": 0.5})).unwrap();
    a.execute("renderQueue.add", json!({})).unwrap();
    let pa = dir.join("a.ecproj");
    a.execute("file.saveAs", json!({"path": pa.to_string_lossy()})).unwrap();
    std::fs::create_dir_all(dir.join("collected")).unwrap();
    let mut b = Session::default();
    b.execute("comp.new", json!({"name": "Idle", "width": 32, "height": 32, "duration": 1})).unwrap();
    let pb = dir.join("collected/b.ecproj");
    b.execute("file.saveAs", json!({"path": pb.to_string_lossy()})).unwrap();

    let mut host = Session { exporter: Some(ex.clone()), ..Default::default() };
    assert!(!host.is_enabled("file.watchFolder.poll"));
    let r = host.execute("file.watchFolder", json!({"folder": dir.to_string_lossy()})).unwrap();
    let done = r["rendered"].as_array().unwrap();
    assert_eq!(done.len(), 2, "{r}");
    assert_eq!(host.state.watch_folder.as_deref(), Some(dir.to_string_lossy().as_ref()));
    let st: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("a.ecproj.status.json")).unwrap()).unwrap();
    assert_eq!(st["state"], "done", "{st}");
    assert_eq!(st["items"][0]["comp"], "Shot");
    assert_eq!(st["items"][0]["status"], "Done");
    assert_eq!(ex.log.lock().unwrap().len(), 1);
    let st: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("collected/b.ecproj.status.json")).unwrap()).unwrap();
    assert_eq!(st["note"], "nothing queued");
    // Rendered projects are not picked up again; deleting the status file re-renders.
    assert!(host.execute("file.watchFolder.poll", json!({})).unwrap()["rendered"].as_array().unwrap().is_empty());
    std::fs::remove_file(dir.join("a.ecproj.status.json")).unwrap();
    assert_eq!(host.execute("file.watchFolder.poll", json!({})).unwrap()["rendered"].as_array().unwrap().len(), 1);
    assert_eq!(ex.log.lock().unwrap().len(), 2);
    // A broken project fails with a status, not an error.
    std::fs::write(dir.join("broken.ecproj"), b"not a project").unwrap();
    let r = host.execute("file.watchFolder.poll", json!({})).unwrap();
    assert_eq!(r["rendered"][0]["state"], "failed");
    host.execute("file.watchFolder", json!({"stop": true})).unwrap();
    assert!(host.state.watch_folder.is_none());
    assert!(host.execute("file.watchFolder", json!({"folder": "/no/such/folder"})).is_err());
}

#[test]
fn help_tutorials() {
    let mut s = Session::default();
    s.drain_events();
    s.execute("help.inAppTutorials", json!({})).unwrap();
    let ev = s.drain_events();
    assert!(ev.iter().any(|e| matches!(e, Event::Frontend { command, .. } if command == "help.inAppTutorials")));
}
