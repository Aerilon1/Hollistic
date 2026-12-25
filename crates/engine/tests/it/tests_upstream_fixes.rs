//! Fixes for upstream bugs found while reviewing upstream updates before merging them.

use effectcraft_project::LayerId;
use serde_json::json;

use effectcraft_engine::Session;

fn mask_points(s: &Session, layer: u64, mask: u64) -> Option<usize> {
    let l = s.active_comp()?.layer(LayerId(layer))?;
    Some(l.masks()?.find_group(mask)?.get("path")?.value.as_path()?.vertices.len())
}

/// Selecting a mask selects all its points; picking some of them afterwards in the viewer
/// and pressing Delete removes those points, not the whole mask.
#[test]
fn delete_after_picking_points_of_a_selected_mask_removes_only_those_points() {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "Main", "width": 640, "height": 360, "frameRate": 30, "duration": 10})).unwrap();
    let sol = s.execute("layer.newSolid", json!({"color": "#ffffff"})).unwrap()["layer"].as_u64().unwrap();
    let m =
        s.execute("mask.new", json!({"layer": sol, "vertices": [[0, 0], [100, 0], [100, 100], [0, 100]], "closed": true})).unwrap()["mask"].as_u64().unwrap();
    // Timeline click on the mask: the mask and its four points are selected.
    s.execute("prop.select", json!({"layer": sol, "prop": m})).unwrap();
    assert_eq!(s.state.selected_vertices.len(), 4);
    // Viewer click on one point, then Delete: that point goes, the mask stays.
    s.execute("mask.selectVertices", json!({"vertices": [{"layer": sol, "mask": m, "index": 2}]})).unwrap();
    s.execute("edit.clear", json!({})).unwrap();
    assert_eq!(mask_points(&s, sol, m), Some(3), "only the picked point is deleted");
    // With every point still selected, Delete removes the whole mask as before.
    s.execute("prop.select", json!({"layer": sol, "prop": m})).unwrap();
    s.execute("edit.clear", json!({})).unwrap();
    assert_eq!(mask_points(&s, sol, m), None, "the selected mask is removed");
    assert!(s.active_comp().unwrap().layer(LayerId(sol)).is_some(), "the layer stays");
}

/// Delete with the Mask Path row selected removes the whole mask (not just its points, which
/// left an empty mask behind), and keeps the layer.
#[test]
fn delete_with_the_mask_path_row_selected_removes_the_mask() {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "Main", "width": 640, "height": 360, "frameRate": 30, "duration": 10})).unwrap();
    let sol = s.execute("layer.newSolid", json!({"color": "#ffffff"})).unwrap()["layer"].as_u64().unwrap();
    let m = s.execute("mask.new", json!({"layer": sol, "vertices": [[0, 0], [100, 0], [100, 100]], "closed": true})).unwrap()["mask"].as_u64().unwrap();
    let path = s.active_comp().unwrap().layer(LayerId(sol)).unwrap().masks().unwrap().find_group(m).unwrap().get("path").unwrap().uid;
    s.execute("prop.select", json!({"layer": sol, "prop": path})).unwrap();
    s.execute("edit.clear", json!({})).unwrap();
    assert_eq!(mask_points(&s, sol, m), None, "the mask is removed");
    assert!(s.active_comp().unwrap().layer(LayerId(sol)).is_some(), "the layer stays");
    s.undo();
    assert_eq!(mask_points(&s, sol, m), Some(3), "undo brings the mask back");
    // Picking one of its points first still deletes just that point.
    s.execute("prop.select", json!({"layer": sol, "prop": path})).unwrap();
    s.execute("mask.selectVertices", json!({"vertices": [{"layer": sol, "mask": m, "index": 0}]})).unwrap();
    s.execute("edit.clear", json!({})).unwrap();
    assert_eq!(mask_points(&s, sol, m), Some(2));
}

/// Double-clicking a mask in the viewer selects all its points  without the mask
/// itself; Delete then removes the mask, as in After Effects, instead of leaving it empty.
#[test]
fn delete_after_double_clicking_a_mask_removes_it() {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "Main", "width": 640, "height": 360, "frameRate": 30, "duration": 10})).unwrap();
    let sol = s.execute("layer.newSolid", json!({"color": "#ffffff"})).unwrap()["layer"].as_u64().unwrap();
    let m = s.execute("mask.new", json!({"layer": sol, "vertices": [[0, 0], [100, 0], [100, 100]], "closed": true})).unwrap()["mask"].as_u64().unwrap();
    s.execute("layer.select", json!({"layers": [sol]})).unwrap();
    let all: Vec<_> = (0..3).map(|i| json!({"layer": sol, "mask": m, "index": i})).collect();
    s.execute("mask.selectVertices", json!({"vertices": all})).unwrap();
    s.execute("edit.clear", json!({})).unwrap();
    assert_eq!(mask_points(&s, sol, m), None, "the mask is removed");
    assert!(s.active_comp().unwrap().layer(LayerId(sol)).is_some(), "the layer stays");
}

/// Enable Time Remapping on looped footage (Interpret Footage ▸ Loop) ends at the last loop's
/// end, so the layer keeps looping instead of freezing after the first pass (upstream #290
/// clamped to one pass).
#[test]
fn time_remap_on_looped_footage_ends_after_its_last_loop() {
    use effectcraft_color::Label;
    use effectcraft_project::{Footage, FootageKind, ItemKind, LayerSource, build};
    use effectcraft_time::{FrameRate, Tick};
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "Main", "width": 320, "height": 180, "frameRate": 30, "duration": 10})).unwrap();
    let cid = s.active_comp_id().unwrap();
    let lid = s
        .edit("clip", None, |p, _| {
            let f = Footage {
                path: "loop.mov".into(),
                kind: FootageKind::Video,
                width: 320,
                height: 180,
                frame_rate: FrameRate::FPS_30,
                duration: Tick::from_seconds_f64(2.0),
                has_video: true,
                loop_count: 3,
                ..Default::default()
            };
            let item = p.add_item("loop", Label::Aqua, None, ItemKind::Footage(f));
            let comp = p.comp(cid).unwrap().clone();
            let l = build::layer(p, &comp, "loop", LayerSource::Footage { item }, (320, 180), Some(Tick::from_seconds_f64(6.0)));
            let id = l.id;
            p.comp_mut(cid).unwrap().layers.insert(0, l);
            Ok(id)
        })
        .unwrap();
    s.execute("layer.enableTimeRemap", json!({"layers": [lid.0]})).unwrap();
    let l = s.active_comp().unwrap().layer(lid).unwrap();
    let keys: Vec<f64> = l.props.get("timeRemap").unwrap().keys.iter().map(|k| k.time.seconds()).collect();
    assert_eq!(keys, vec![0.0, 6.0]);
}

/// Reload Footage keeps how an image sequence was imported (upstream the reload re-probed
/// every item as a default numbered import).
#[test]
fn reload_footage_keeps_how_a_sequence_was_imported() {
    use effectcraft_project::{Footage, FootageKind, ItemId, ItemKind};
    struct Stills;
    impl effectcraft_engine::Importer for Stills {
        fn probe(&self, path: &str) -> Result<Footage, String> {
            if !std::path::Path::new(path).is_file() {
                return Err(format!("{path}: no such file"));
            }
            Ok(Footage { path: path.into(), kind: FootageKind::Still, width: 64, height: 32, has_video: true, ..Default::default() })
        }
    }
    let d = std::env::temp_dir().join(format!("ec-reload-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    for n in ["a.png", "b.png", "s_01.png", "s_02.png", "s_03.png", "s_04.png"] {
        std::fs::write(d.join(n), b"").unwrap();
    }
    let at = |n: &str| d.join(n).to_string_lossy().to_string();
    let mut s = Session { importer: Some(std::sync::Arc::new(Stills)), ..Default::default() };
    let foot = |s: &Session, item: &serde_json::Value| match &s.project.item(ItemId(item.as_u64().unwrap())).unwrap().kind {
        ItemKind::Footage(f) => f.clone(),
        _ => panic!("footage"),
    };
    let import = |s: &mut Session, p: serde_json::Value| s.execute("file.import", p).unwrap()["items"][0].clone();
    let alpha = import(&mut s, json!({"paths": [at("a.png")], "alphabetical": true}));
    let still = import(&mut s, json!({"paths": [at("s_02.png")], "sequence": false}));
    // Without `sequence` a numbered still imports as itself since upstream's #2018.
    let range = import(&mut s, json!({"paths": [at("s_02.png"), at("s_03.png")], "sequence": true}));
    let before = (foot(&s, &alpha).sequence.len(), foot(&s, &range).sequence.len());
    s.execute("file.reloadFootage", json!({"items": [alpha, still, range]})).unwrap();
    assert_eq!(foot(&s, &alpha).kind, FootageKind::Sequence, "the alphabetical sequence stays one");
    assert_eq!(foot(&s, &alpha).sequence.len(), before.0, "with its files");
    assert_eq!(foot(&s, &still).kind, FootageKind::Still, "a still imported without Sequence stays a still");
    let r = foot(&s, &range);
    assert_eq!((before.1, r.sequence.len()), (2, 3), "the range keeps its first frame (2) and picks up 4");
    let _ = std::fs::remove_dir_all(&d);
}

/// Delete with all of Time Remap's keys selected (its row) and keys on another property turns
/// time remapping off and deletes the other keys too (the Delete returned after the first).
#[test]
fn delete_with_time_remap_and_other_keys_selected_deletes_both() {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "Inner", "width": 100, "height": 100, "frameRate": 30, "duration": 4})).unwrap();
    s.execute("comp.new", json!({"name": "Outer", "width": 100, "height": 100, "frameRate": 30, "duration": 4})).unwrap();
    let l = s.execute("layer.addItem", json!({"item": "Inner"})).unwrap()["layer"].as_u64().unwrap();
    s.execute("layer.enableTimeRemap", json!({"layers": [l]})).unwrap();
    for t in [0.0, 1.0] {
        s.execute("prop.addKey", json!({"layer": l, "path": "transform/opacity", "time": t, "value": 50.0 + t * 10.0})).unwrap();
    }
    s.execute("prop.select", json!({"layer": l, "path": "timeRemap", "selectKeys": true})).unwrap();
    s.execute("prop.select", json!({"layer": l, "path": "transform/opacity", "add": true, "selectKeys": true})).unwrap();
    assert!(s.state.selected_keys.len() >= 4, "{:?}", s.state.selected_keys);
    s.execute("edit.clear", json!({})).unwrap();
    let layer = s.active_comp().unwrap().layer(LayerId(l)).unwrap();
    assert!(layer.props.get("timeRemap").is_none(), "time remapping is off");
    assert!(layer.props.prop("transform/opacity").unwrap().keys.is_empty(), "the opacity keys are deleted too");
}

// ---------------------------------------------------------------- P8a grouped undo steps

fn solid_names(s: &Session) -> Vec<String> {
    s.active_comp().map(|c| c.layers.iter().map(|l| l.name.clone()).collect()).unwrap_or_default()
}

/// A grouped command (Change Property) kept the History panel's branches only when
/// they grew from the state right before it: every other branch was pruned.
#[test]
fn a_grouped_command_keeps_the_history_branches() {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "H", "width": 64, "height": 64, "duration": 2})).unwrap();
    for n in ["A", "B", "C"] {
        s.execute("layer.newSolid", json!({"name": n, "color": "#ff0000", "width": 10, "height": 10})).unwrap();
    }
    assert!(s.undo() && s.undo());
    s.execute("layer.newSolid", json!({"name": "D", "color": "#ff0000", "width": 10, "height": 10})).unwrap();
    s.execute("layer.newSolid", json!({"name": "E", "color": "#ff0000", "width": 10, "height": 10})).unwrap();
    assert_eq!(s.history.branches.len(), 1);
    let undo = s.history.undo.len();
    s.execute("prop.set", json!({"layer": "#1", "path": "transform/opacity", "value": 50})).unwrap();
    assert_eq!(s.history.undo.len(), undo + 1, "one step");
    assert_eq!(s.history.branches.len(), 1, "B and C are still on their branch");
    let states = s.execute("edit.history.list", json!({})).unwrap()["states"].as_array().cloned().unwrap();
    assert_eq!(states.iter().filter(|n| n["depth"] == 1).count(), 2, "{states:?}");
}

/// A grouped command that panics after one of its steps (a bug outside an
/// inner command's own guard) is an error that rolls back, and the History (undo, redo,
/// branches) it set aside comes back.
#[test]
fn a_panicking_grouped_command_keeps_the_history() {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "H", "width": 64, "height": 64, "duration": 2})).unwrap();
    for n in ["A", "B", "C"] {
        s.execute("layer.newSolid", json!({"name": n, "color": "#ff0000", "width": 10, "height": 10})).unwrap();
    }
    assert!(s.undo() && s.undo());
    s.execute("layer.newSolid", json!({"name": "D", "color": "#ff0000", "width": 10, "height": 10})).unwrap();
    assert!(s.undo());
    let (before, undo) = (s.project.clone(), s.history.undo.len());
    assert_eq!((s.history.redo.len(), s.history.branches.len()), (1, 1));
    let r: effectcraft_engine::Result<()> = effectcraft_engine::test_support::grouped(&mut s, "Broken", |s| {
        s.execute("layer.newSolid", json!({"name": "E", "color": "#ff0000", "width": 10, "height": 10}))?;
        panic!("bug in the middle of a grouped command")
    });
    let e = r.unwrap_err().to_string();
    assert!(e.contains("Broken") && e.contains("internal error"), "{e}");
    assert!(std::sync::Arc::ptr_eq(&s.project, &before), "rolled back");
    assert_eq!(s.history.undo.len(), undo);
    assert_eq!((s.history.redo.len(), s.history.branches.len()), (1, 1));
    assert!(s.redo());
    assert_eq!(solid_names(&s), ["D", "A"]);
}

/// A step made right after a grouped command with the same merge key as the
/// gesture before it is a step of its own (the group ends any merge).
#[test]
fn a_merged_edit_after_a_grouped_command_is_its_own_step() {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "H", "width": 64, "height": 64, "duration": 2})).unwrap();
    let edit = |s: &mut Session, n: u64| {
        s.edit("Drag", Some("drag"), |p, _| {
            p.next_id += n;
            Ok(())
        })
        .unwrap()
    };
    edit(&mut s, 1);
    let undo = s.history.undo.len();
    effectcraft_engine::test_support::grouped(&mut s, "Group", |s| {
        edit(s, 1);
        Ok(())
    })
    .unwrap();
    assert_eq!(s.history.undo.len(), undo + 1, "the group is a step even though its edit merged");
    edit(&mut s, 1);
    assert_eq!(s.history.undo.len(), undo + 2, "the next drag doesn't fold into the group");
    assert_eq!(s.history.undo.last().map(|u| u.0.as_str()), Some("Drag"));
}

/// Reload Footage has the footage source forget the file (its open decoder and decoded
/// frames): a movie is read from disk on demand, so the index it was opened with read a changed
/// file's new bytes, and a changed still kept showing its old decoded frame.
#[test]
fn reload_footage_forgets_the_open_file() {
    use effectcraft_project::{Footage, FootageKind};
    use std::sync::{Arc, Mutex};
    struct Movies;
    impl effectcraft_engine::Importer for Movies {
        fn probe(&self, path: &str) -> Result<Footage, String> {
            Ok(Footage { path: path.into(), kind: FootageKind::Video, width: 64, height: 32, has_video: true, ..Default::default() })
        }
    }
    #[derive(Default)]
    struct Forgets(Mutex<Vec<String>>);
    impl effectcraft_engine::render::FootageSource for Forgets {
        fn frame(&self, _: effectcraft_project::ItemId, _: &Footage, _: effectcraft_time::Tick) -> Option<Arc<effectcraft_engine::render::Image>> {
            None
        }
        fn forget(&self, path: &str) {
            self.0.lock().unwrap().push(path.to_string());
        }
    }
    let src = Arc::new(Forgets::default());
    let mut s = Session { importer: Some(Arc::new(Movies)), footage: src.clone(), ..Default::default() };
    let item = s.execute("file.import", json!({"paths": ["clip.mov"]})).unwrap()["items"][0].clone();
    // (since v0.10.0 an import may already have the source forget what it held of the file)
    src.0.lock().unwrap().clear();
    s.execute("file.reloadFootage", json!({"items": [item]})).unwrap();
    assert_eq!(*src.0.lock().unwrap(), vec!["clip.mov".to_string()]);
}

/// Hollistic: closing a project (File ▸ New Project, Open) lets go of its media: the footage
/// source forgets its files and empties its frame cache, and the viewers are told to drop their
/// RAM preview. Before, a new empty project kept the 8 GB the old one had decoded.
#[test]
fn a_replaced_project_releases_its_caches() {
    use effectcraft_project::{Footage, FootageKind};
    use std::sync::{Arc, Mutex};
    struct Movies;
    impl effectcraft_engine::Importer for Movies {
        fn probe(&self, path: &str) -> Result<Footage, String> {
            Ok(Footage { path: path.into(), kind: FootageKind::Video, width: 64, height: 32, has_video: true, ..Default::default() })
        }
    }
    #[derive(Default)]
    struct Calls(Mutex<Vec<String>>);
    impl effectcraft_engine::render::FootageSource for Calls {
        fn frame(&self, _: effectcraft_project::ItemId, _: &Footage, _: effectcraft_time::Tick) -> Option<Arc<effectcraft_engine::render::Image>> {
            None
        }
        fn forget(&self, path: &str) {
            self.0.lock().unwrap().push(format!("forget {path}"));
        }
        fn purge(&self) {
            self.0.lock().unwrap().push("purge".into());
        }
    }
    let src = Arc::new(Calls::default());
    let mut s = Session { importer: Some(Arc::new(Movies)), footage: src.clone(), ..Default::default() };
    s.execute("file.import", json!({"paths": ["old.mov"]})).unwrap();
    src.0.lock().unwrap().clear();
    s.drain_events();
    s.execute("file.newProject", json!({})).unwrap();
    let calls = src.0.lock().unwrap().clone();
    assert!(calls.contains(&"forget old.mov".to_string()) && calls.contains(&"purge".to_string()), "{calls:?}");
    assert!(s.drain_events().iter().any(|e| matches!(e, effectcraft_engine::Event::PurgeCaches)), "the viewers drop their frames");
}

fn merge_test_dir(name: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!("ec-0040-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// A project the fork saved before v0.10.0 (`openComps` / `activeComp` written
/// at the top by the retired `with_open_comps`) reopens at its active comp with its tabs, through
/// upstream's `SavedView`, which reads the same keys.
#[test]
fn fork_saved_open_comps_reopen_with_upstreams_view() {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "A", "width": 64, "height": 64, "duration": 1})).unwrap();
    let a = s.state.active_comp.unwrap();
    s.execute("comp.new", json!({"name": "B", "width": 64, "height": 64, "duration": 1})).unwrap();
    let b = s.state.active_comp.unwrap();
    let json = s.project.to_file_json().unwrap();
    let rest = json.strip_prefix('{').unwrap();
    let text = format!("{{\n  \"openComps\": [{}, {}],\n  \"activeComp\": {},{rest}", a.0, b.0, a.0);
    let path = merge_test_dir("fork-view").join("old.ecproj");
    std::fs::write(&path, text).unwrap();
    let mut o = Session::default();
    o.execute("file.open", json!({"path": path.to_string_lossy()})).unwrap();
    assert_eq!(o.state.active_comp, Some(a));
    assert!(o.state.open_comps.contains(&a) && o.state.open_comps.contains(&b), "{:?}", o.state.open_comps);
}

/// File ▸ Import ▸ Hollistic Project repairs values past the limits as File ▸
/// Open does (a corrupt or hostile file allocated without bounds), and an imported image
/// sequence's own path resolves next to the project too (it stayed relative: missing).
#[test]
fn imported_projects_are_repaired_and_their_sequences_resolve() {
    use effectcraft_project::{Footage, FootageKind, ItemKind};
    let dir = merge_test_dir("import-limits");
    std::fs::create_dir_all(dir.join("seq")).unwrap();
    for n in [1, 2] {
        std::fs::write(dir.join("seq").join(format!("f_000{n}.png")), b"x").unwrap();
    }
    let mut src = Session::default();
    src.execute("comp.new", json!({"name": "Huge", "width": 64, "height": 64, "duration": 1})).unwrap();
    let cid = src.state.active_comp.unwrap();
    let p = std::sync::Arc::make_mut(&mut src.project);
    p.comp_mut(cid).unwrap().width = 100_000;
    let seq = Footage {
        path: "seq/f_0001.png".into(),
        kind: FootageKind::Sequence,
        sequence: vec!["seq/f_0001.png".into(), "seq/f_0002.png".into()],
        width: 8,
        height: 8,
        has_video: true,
        ..Default::default()
    };
    p.add_item("f_[0001-0002].png", Default::default(), None, ItemKind::Footage(seq));
    let path = dir.join("Hostile.ecproj");
    std::fs::write(&path, src.project.to_file_json().unwrap()).unwrap();
    let mut t = Session::default();
    let r = t.execute("file.importProject", json!({"path": path.to_string_lossy()})).unwrap();
    assert!(r["warnings"].as_array().unwrap().iter().any(|w| w.as_str().unwrap().contains("limits")), "{r}");
    let huge = t.project.comps().find(|(_, c)| c.width > 64).map(|(_, c)| c.width).unwrap();
    assert!(huge <= 30_000, "the comp kept {huge} px");
    let f = t.project.items.values().find_map(|i| match &i.kind {
        ItemKind::Footage(f) if f.kind == FootageKind::Sequence => Some(f.clone()),
        _ => None,
    });
    let f = f.unwrap();
    assert_eq!(std::path::Path::new(&f.path), dir.join("seq/f_0001.png"));
    assert!(r["missingMedia"].as_array().unwrap().is_empty(), "{r}");
}

/// Convert Expression to Keyframes on the selected properties is one undo step.
#[test]
fn converting_selected_expressions_is_one_undo_step() {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "C", "width": 64, "height": 64, "duration": 1})).unwrap();
    let l = s.execute("layer.newSolid", json!({"color": "#808080"})).unwrap()["layer"].as_u64().unwrap();
    for path in ["transform/opacity", "transform/rotation"] {
        s.execute("prop.setExpression", json!({"layer": l, "path": path, "expression": "time * 10"})).unwrap();
    }
    let uid = |s: &Session, path: &str| s.active_comp().unwrap().layer(LayerId(l)).unwrap().props.prop(path).unwrap().uid;
    let (o, r) = (uid(&s, "transform/opacity"), uid(&s, "transform/rotation"));
    s.execute("prop.select", json!({"layer": l, "prop": o})).unwrap();
    s.execute("prop.select", json!({"layer": l, "prop": r, "add": true})).unwrap();
    let before = s.history.undo.len();
    s.execute("prop.convertExpressionToKeyframes", json!({})).unwrap();
    assert_eq!(s.history.undo.len(), before + 1, "one step");
    let keys = |s: &Session, path: &str| s.active_comp().unwrap().layer(LayerId(l)).unwrap().props.prop(path).unwrap().keys.len();
    assert!(keys(&s, "transform/opacity") > 0 && keys(&s, "transform/rotation") > 0);
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!((keys(&s, "transform/opacity"), keys(&s, "transform/rotation")), (0, 0), "one undo restores both");
}

/// upstream's Reload Footage keeps what was analysed from the file; the fork keeps
/// it only while the file runs as long (other content would get the wrong duplicate frames).
#[test]
fn reload_drops_analysis_of_a_file_whose_length_changed() {
    use effectcraft_project::{DedupMap, Footage, FootageKind, ItemId, ItemKind};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicI64, Ordering};
    struct Movie(Arc<AtomicI64>);
    impl effectcraft_engine::Importer for Movie {
        fn probe(&self, path: &str) -> Result<Footage, String> {
            let duration = effectcraft_time::Tick(self.0.load(Ordering::SeqCst));
            Ok(Footage { path: path.into(), kind: FootageKind::Video, width: 64, height: 32, has_video: true, duration, ..Default::default() })
        }
    }
    let len = Arc::new(AtomicI64::new(effectcraft_time::Tick::from_seconds_f64(2.0).0));
    let mut s = Session { importer: Some(Arc::new(Movie(len.clone()))), ..Default::default() };
    let item = ItemId(s.execute("file.import", json!({"paths": ["take.mov"]})).unwrap()["items"][0].as_u64().unwrap());
    let set_dedup = |s: &mut Session| {
        if let Some(ItemKind::Footage(f)) = Arc::make_mut(&mut s.project).item_mut(item).map(|i| &mut i.kind) {
            f.dedup = Some(DedupMap { kept: vec![0, 2], total: 4, method: "ssim".into(), sensitivity: 50.0, ..Default::default() });
        }
    };
    let dedup = |s: &Session| matches!(s.project.item(item).map(|i| &i.kind), Some(ItemKind::Footage(f)) if f.dedup.is_some());
    set_dedup(&mut s);
    s.execute("file.reloadFootage", json!({"items": [item.0]})).unwrap();
    assert!(dedup(&s), "same length: kept");
    len.store(effectcraft_time::Tick::from_seconds_f64(3.0).0, Ordering::SeqCst);
    s.execute("file.reloadFootage", json!({"items": [item.0]})).unwrap();
    assert!(!dedup(&s), "another length: dropped");
}

/// Reload Footage reads a movie's audio tracks again (the fork's reload
/// took the fresh probe; upstream's keeps the item's old fields), so Audio ▸ Audio Track lists
/// the tracks the file has now, and the layers' popups follow.
#[test]
fn reload_refreshes_a_movies_audio_tracks() {
    use effectcraft_project::{Footage, FootageKind, ItemId, ItemKind};
    use std::sync::{Arc, Mutex};
    struct Movie(Arc<Mutex<Vec<String>>>);
    impl effectcraft_engine::Importer for Movie {
        fn probe(&self, path: &str) -> Result<Footage, String> {
            let audio_tracks = self.0.lock().map(|t| t.clone()).unwrap_or_default();
            let duration = effectcraft_time::Tick::from_seconds_f64(2.0);
            Ok(Footage {
                path: path.into(),
                kind: FootageKind::Video,
                width: 64,
                height: 32,
                has_video: true,
                has_audio: true,
                duration,
                audio_tracks,
                ..Default::default()
            })
        }
    }
    let tracks = Arc::new(Mutex::new(vec![]));
    let mut s = Session { importer: Some(Arc::new(Movie(tracks.clone()))), ..Default::default() };
    let item = ItemId(s.execute("file.import", json!({"paths": ["take.mp4"]})).unwrap()["items"][0].as_u64().unwrap());
    let listed = |s: &Session| match s.project.item(item).map(|i| &i.kind) {
        Some(ItemKind::Footage(f)) => f.audio_tracks.clone(),
        _ => vec![],
    };
    assert!(listed(&s).is_empty());
    *tracks.lock().unwrap() = vec!["Track 1".into(), "Track 2".into()];
    s.execute("file.reloadFootage", json!({"items": [item.0]})).unwrap();
    assert_eq!(listed(&s), ["Track 1", "Track 2"], "the file's tracks now");
}

/// With several layers selected, an effect parameter edit reaches the same
/// parameter of the other layers' same effect. Effect match ids hold dots
/// (`ec.color.cctoner`), which the text path the twins were found by split on: an effect
/// colour (and every other effect parameter) changed on the edited layer only.
#[test]
fn effect_edits_reach_every_selected_layer() {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "C", "width": 64, "height": 64, "frameRate": 30, "duration": 2})).unwrap();
    let a = s.execute("layer.newSolid", json!({"name": "A", "color": "#808080"})).unwrap()["layer"].as_u64().unwrap();
    let b = s.execute("layer.newSolid", json!({"name": "B", "color": "#808080"})).unwrap()["layer"].as_u64().unwrap();
    s.execute("effect.apply", json!({"layers": [a, b], "effect": "ec.color.cctoner"})).unwrap();
    s.execute("layer.select", json!({"layers": [a, b]})).unwrap();
    let prop = |s: &Session, l: u64, m: &str| {
        let fx = s.active_comp().unwrap().layer(LayerId(l)).unwrap().effects().unwrap().groups().next().unwrap().clone();
        fx.get(m).unwrap().clone()
    };
    let midtones = prop(&s, a, "midtones").uid;
    // A picked colour (the picker sends it without `offset`): both layers get that colour.
    let pick = [0.2, 0.6, 0.9, 1.0];
    s.execute("prop.set", json!({"layer": a, "prop": midtones, "value": pick, "selected": true, "merge": "ec-pick"})).unwrap();
    for l in [a, b] {
        assert_eq!(prop(&s, l, "midtones").value.components(), pick.to_vec(), "layer {l}");
    }
    // A scrub on an effect slider moves the other layer's by the same change.
    let blend = prop(&s, a, "blend").uid;
    s.execute("prop.set", json!({"layer": b, "path": "effects/#1/blend", "value": 10})).unwrap();
    s.execute("prop.set", json!({"layer": a, "prop": blend, "value": 25, "selected": true, "offset": true})).unwrap();
    assert_eq!(prop(&s, a, "blend").value.as_f64(), 25.0);
    assert_eq!(prop(&s, b, "blend").value.as_f64(), 35.0);
}

/// Undo and redo of Interpret Footage ▸ Conform Frame Rate change a movie's
/// duration, not its file: the next look doesn't reload it (a reload measured the conformed movie
/// at the file's own rate, so a redone conform came back with the file's length).
#[test]
fn undo_and_redo_of_a_conform_reload_nothing() {
    use effectcraft_engine::footage_reload::apply_stamps;
    use effectcraft_project::{Footage, FootageKind, ItemKind};
    use effectcraft_time::{FrameRate, Tick};
    use std::sync::Arc;
    struct Movies;
    impl effectcraft_engine::Importer for Movies {
        fn probe(&self, path: &str) -> Result<Footage, String> {
            Ok(Footage {
                path: path.into(),
                kind: FootageKind::Video,
                width: 64,
                height: 32,
                has_video: true,
                frame_rate: FrameRate::FPS_30,
                duration: FrameRate::FPS_30.tick_of(12),
                ..Default::default()
            })
        }
    }
    let mut s = Session { importer: Some(Arc::new(Movies)), ..Default::default() };
    let item = s.execute("file.import", json!({"paths": ["clip.mov"]})).unwrap()["items"][0].clone();
    let duration = |s: &Session| match s.project.item(effectcraft_project::ItemId(item.as_u64().unwrap())).map(|i| &i.kind) {
        Some(ItemKind::Footage(f)) => f.duration,
        _ => Tick::ZERO,
    };
    let look = |s: &mut Session| apply_stamps(s, vec![("clip.mov".to_string(), Some((1, 1)))]).unwrap()["reloaded"].as_u64();
    look(&mut s);
    s.execute("file.interpretFootage", json!({"items": [item], "frameRate": 12})).unwrap();
    let conformed = duration(&s);
    assert_eq!(conformed, Tick::from_seconds_f64(1.0), "12 frames at 12 fps");
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(look(&mut s), Some(0), "the undo changed no file");
    assert_eq!(duration(&s), FrameRate::FPS_30.tick_of(12));
    s.execute("edit.redo", json!({})).unwrap();
    assert_eq!(look(&mut s), Some(0), "the redo changed no file");
    assert_eq!(duration(&s), conformed, "the conformed length stays");
}
/// The "opens this project without" save note names exactly the registered effects
/// upstream Hollistic doesn't have. `upstream_effect_ids.txt` is upstream's effect ids (the
/// `"ec.…"` literals of its `crates/effects/src` at bb2d2005c); every one must be a registered
/// effect here (a stray non-id literal would hide a fork effect of that id). A new fork effect
/// without a `fork_compat::EFFECTS` row fails, and so does a row for an upstream effect. After an
/// upstream merge, regenerate the list (in `effectcraft`, `<rev>` = the merged upstream):
/// `git grep -h -o -E '"ec\.[A-Za-z0-9_.]*[A-Za-z0-9_]"' <rev> -- crates/effects/src | tr -d '"' | sort -u > crates/engine/tests/it/upstream_effect_ids.txt`
/// and delete any line this test reports as not registered that upstream doesn't register either.
#[test]
fn every_fork_effect_is_named_by_the_upstream_compat_note() {
    use effectcraft_project::build::{self, Ids};
    use effectcraft_project::{Comp, ItemKind, LayerSource, Project, Solid};
    use effectcraft_time::{FrameRate, Tick};

    fn with_effect(spec: &effectcraft_effects::EffectSpec) -> Project {
        let mut p = Project::default();
        let mut comp = Comp::new(64, 64, FrameRate::new(25, 1), Tick::from_seconds_f64(2.0));
        let solid =
            p.add_item("s", effectcraft_color::Label::Red, None, ItemKind::Solid(Solid { color: [1.0, 0.0, 0.0], width: 64, height: 64, pixel_aspect: 1.0 }));
        let mut l = build::layer(&mut p, &comp, "a", LayerSource::Solid { item: solid }, (64, 64), None);
        let mut next = p.next_id;
        let g = effectcraft_effects::instantiate(spec, &mut Ids(&mut next), spec.name, [64.0, 64.0]);
        p.next_id = next;
        l.props.sub_mut("effects").unwrap().children.push(g.into());
        comp.layers = vec![l].into();
        p.add_item("C", effectcraft_color::Label::Sandstone, None, ItemKind::Comp(comp.into()));
        p
    }

    let upstream: std::collections::HashSet<&str> = include_str!("upstream_effect_ids.txt").lines().map(str::trim).filter(|l| !l.is_empty()).collect();
    // The upstream effects Hollistic removed are left out on purpose.
    let mut unregistered: Vec<_> =
        upstream.iter().filter(|id| effectcraft_effects::find(id).is_none() && !effectcraft_effects::curation::REMOVED.contains(id)).collect();
    unregistered.sort();
    assert!(unregistered.is_empty(), "upstream_effect_ids.txt lists ids no effect registers: {unregistered:?}");
    let (mut fork, mut missing, mut wrong) = (0, vec![], vec![]);
    for spec in effectcraft_effects::registry() {
        let named = !effectcraft_engine::fork_compat::features(&with_effect(spec)).1.is_empty();
        match (upstream.contains(spec.id), named) {
            (false, false) => missing.push(spec.id),
            (true, true) => wrong.push(spec.id),
            _ => {}
        }
        fork += usize::from(!upstream.contains(spec.id));
    }
    assert!(fork > 30, "the upstream id list looks wrong: {fork} fork effects");
    assert!(missing.is_empty(), "fork effects with no fork_compat::EFFECTS row: {missing:?}");
    assert!(wrong.is_empty(), "upstream effects named by the save note: {wrong:?}");

    // The note names a Remove Background.
    let p = with_effect(effectcraft_effects::find(effectcraft_effects::autocutout::ID).unwrap());
    let (blocking, dropped) = effectcraft_engine::fork_compat::features(&p);
    let note = effectcraft_engine::fork_compat::save_note(&blocking, &dropped, true).unwrap_or_default();
    assert!(note.contains("the Remove Background effect"), "{note}");
}
