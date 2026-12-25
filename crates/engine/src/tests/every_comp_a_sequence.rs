//! Hollistic: every place that makes a composition makes a sequence, its layers
//! clips on tracks in their stack order (`edit_sequence::adopt_comp`).

use effectcraft_project::edit_sequence::{self, BarKind};
use effectcraft_project::{Comp, ItemId, ItemKind, Project};
use serde_json::{Value, json};

use crate::Session;

fn ex(s: &mut Session, c: &str, p: Value) -> Value {
    s.execute(c, p.clone()).unwrap_or_else(|e| panic!("{c} {p}: {e}"))
}

fn tmp(name: &str) -> String {
    let d = std::env::temp_dir().join(format!("hollistic-every-comp-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d.join(name).to_string_lossy().to_string()
}

/// A sequence whose every layer is a clip on a stored track or sits on the FX lane (none is on
/// a virtual lane but a layer whose sound plays: see `adopt_comp`), with its stack in lane
/// order (`normalise` changes nothing).
#[track_caller]
fn assert_tracked(p: &Project, id: ItemId) {
    let name = p.item(id).map(|i| i.name.clone()).unwrap_or_default();
    let c = p.comp(id).unwrap();
    assert!(c.edit.is_some(), "{name} is a sequence");
    let lay = edit_sequence::layout(p, c);
    for b in &lay.bars {
        let sounds = c.layer(b.layer).is_some_and(|l| l.switches.audio && edit_sequence::source_has_audio(p, l));
        assert!(!b.virtual_lane || b.kind == BarKind::Fx || sounds, "{name}: {:?} on a virtual lane", c.layer(b.layer).map(|l| &l.name));
    }
    let mut n = c.clone();
    edit_sequence::normalise(&mut n);
    assert!(n.layers == c.layers, "{name}: the stack follows the lanes");
}

fn every_comp(p: &Project) -> Vec<ItemId> {
    p.comps().map(|(id, _)| *id).collect()
}

fn active(s: &Session) -> &Comp {
    s.active_comp().unwrap()
}

/// A plain composition made the old way (`sequence.convert off`), active.
fn plain(s: &mut Session, name: &str) -> ItemId {
    let id = ItemId(ex(s, "comp.new", json!({"name": name, "width": 320, "height": 180, "duration": 4}))["comp"].as_u64().unwrap());
    ex(s, "sequence.convert", json!({"comp": id.0, "on": false}));
    assert!(s.project.comp(id).unwrap().edit.is_none());
    id
}

#[test]
fn comp_new_makes_a_sequence_that_opens_in_the_edit_view() {
    let mut s = Session::default();
    let r = ex(&mut s, "comp.new", json!({"name": "Mine"}));
    let id = ItemId(r["comp"].as_u64().unwrap());
    let e = s.project.comp(id).unwrap().edit.clone().unwrap();
    assert!(e.length_by_hand, "its length is the composition's own");
    assert_eq!(s.project.comp(id).unwrap().duration.seconds().round(), 10.0);
    assert!(crate::commands::edit_tracks::edit_view(&s), "it opens in the Edit view");
    // Layers made in it become clips.
    ex(&mut s, "layer.newSolid", json!({"name": "A", "color": "#ff0000"}));
    ex(&mut s, "layer.newCamera", json!({}));
    assert_tracked(&s.project, id);
}

#[test]
fn a_classic_composition_project_is_a_sequence_on_tracks() {
    let mut s = Session::default();
    let r = ex(&mut s, "project.setup", json!({"kind": "comp"}));
    assert_eq!(r["sequence"], json!(true));
    let id = ItemId(r["comp"].as_u64().unwrap());
    assert!(s.project.comp(id).unwrap().edit.is_some());
    // No Layer view; it shows on tracks like any sequence.
    assert!(crate::commands::edit_tracks::edit_view(&s));
}

#[test]
fn the_demo_project_and_templates_are_sequences() {
    let mut s = Session::default();
    ex(&mut s, "file.openDemoProject", json!({}));
    assert_eq!(every_comp(&s.project).len(), 3);
    for id in every_comp(&s.project) {
        assert_tracked(&s.project, id);
    }
    assert!(!s.is_dirty(), "the demo opens unmodified");
    for t in ["title-card", "text-orbit-3d"] {
        let mut s = Session::default();
        ex(&mut s, "templates.create", json!({"id": t}));
        for id in every_comp(&s.project) {
            assert!(s.project.comp(id).unwrap().edit.is_some(), "{t}: {:?}", s.project.item(id).map(|i| &i.name));
        }
    }
}

#[test]
fn learn_tutorials_make_sequences() {
    for id in ["animate-title", "3d-scene"] {
        let mut s = Session::default();
        ex(&mut s, "learn.start", json!({"id": id}));
        ex(&mut s, "learn.step", json!({"action": "showMe"}));
        assert!(active(&s).edit.is_some(), "{id}");
    }
}

#[test]
fn precompose_from_a_plain_comp_makes_a_sequence_both_ways() {
    let mut s = Session::default();
    let outer = plain(&mut s, "Outer");
    let a = ex(&mut s, "layer.newSolid", json!({"name": "A", "color": "#ff0000"}))["layer"].clone();
    let b = ex(&mut s, "layer.newSolid", json!({"name": "B", "color": "#00ff00"}))["layer"].clone();
    let moved = ItemId(ex(&mut s, "layer.precompose", json!({"layers": [a, b], "name": "Moved", "mode": "move"}))["comp"].as_u64().unwrap());
    assert_tracked(&s.project, moved);
    let solid = ex(&mut s, "layer.newSolid", json!({"name": "C", "color": "#0000ff"}))["layer"].clone();
    let left = ItemId(ex(&mut s, "layer.precompose", json!({"layers": [solid], "name": "Left", "mode": "leave"}))["comp"].as_u64().unwrap());
    assert_tracked(&s.project, left);
    assert!(s.project.comp(outer).unwrap().edit.is_none(), "the plain comp itself isn't touched by an edit");
}

#[test]
fn make_versions_of_a_sequence_makes_sequences_that_are_still_versions() {
    let mut s = Session::default();
    let master = ItemId(ex(&mut s, "comp.new", json!({"name": "Ad", "width": 1920, "height": 1080, "duration": 4}))["comp"].as_u64().unwrap());
    ex(&mut s, "layer.newSolid", json!({"name": "Bg", "color": "#202020"}));
    ex(&mut s, "layer.newText", json!({"text": "Sale"}));
    ex(&mut s, "layer.newCamera", json!({}));
    let r = ex(&mut s, "comp.makeVersions", json!({"comp": master.0, "ratios": ["9:16", "1:1"]}));
    let made: Vec<ItemId> = r["versions"].as_array().unwrap().iter().map(|v| ItemId(v["comp"].as_u64().unwrap())).collect();
    assert_eq!(made.len(), 2);
    for v in &made {
        assert_tracked(&s.project, *v);
        assert_eq!(effectcraft_comp_tools::versions::master_of(&s.project, *v), Some(master));
    }
    assert_eq!(effectcraft_comp_tools::versions::versions_of(&s.project, master), made);
    let info = ex(&mut s, "comp.versionsInfo", json!({"comp": master.0}));
    assert_eq!(info["versions"].as_array().map(Vec::len), Some(2));
}

#[test]
fn replace_with_precomposition_and_new_comp_from_selection_make_sequences() {
    let mut s = Session::default();
    ex(&mut s, "comp.new", json!({"name": "Host", "width": 320, "height": 180, "duration": 4}));
    ex(&mut s, "layer.newSolid", json!({"name": "Red", "color": "#ff0000"}));
    ex(&mut s, "layer.newSolid", json!({"name": "Green", "color": "#00ff00"}));
    let solids: Vec<ItemId> = s.project.items.values().filter(|i| matches!(i.kind, ItemKind::Solid(_))).map(|i| i.id).collect();
    assert_eq!(solids.len(), 2);
    let r = ex(&mut s, "file.replaceWithPrecomp", json!({"item": solids[0].0}));
    assert_tracked(&s.project, ItemId(r["comp"].as_u64().unwrap()));
    s.state.project_selection = solids.clone();
    for p in [json!({"single": true}), json!({"single": true, "sequence": true, "overlap": true, "overlapDuration": 0.5}), json!({})] {
        let r = ex(&mut s, "file.newCompFromSelection", p.clone());
        for c in r["comps"].as_array().unwrap() {
            assert_tracked(&s.project, ItemId(c.as_u64().unwrap()));
        }
        s.state.project_selection = solids.clone();
    }
}

#[test]
fn photoshop_and_pdf_imports_make_sequences_in_one_undo_step() {
    let path = tmp("sample.psd");
    std::fs::write(&path, super::vector_import::sample_psd()).unwrap();
    let mut s = Session::default();
    let r = ex(&mut s, "file.import", json!({"paths": [path], "importAs": "composition"}));
    let cid = ItemId(r["comps"][0].as_u64().unwrap());
    let comps = every_comp(&s.project);
    assert!(comps.len() >= 2, "the document and its group");
    for id in &comps {
        assert_tracked(&s.project, *id);
    }
    // The stack is the document's (the names, top first, as the plain import made them).
    let names: Vec<String> = s.project.comp(cid).unwrap().layers.iter().map(|l| l.name.clone()).collect();
    assert_eq!(names, ["Title", "Hue Shift", "Vector Masked", "Clipped", "Base", "Group A", "Background"]);
    ex(&mut s, "edit.undo", json!({}));
    assert!(s.project.comp(cid).is_none());

    // A two-layer PDF.
    let content = "/OC /MC0 BDC\n0 1 0 rg 0 0 200 100 re f\nEMC\n/OC /MC1 BDC\n1 0 0 rg 20 20 50 50 re f\nEMC\n";
    let objs = vec![
        (1, "<< /Type /Catalog /Pages 2 0 R >>".to_string(), None),
        (2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(), None),
        (
            3,
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 100] /Resources << /Properties << /MC0 5 0 R /MC1 6 0 R >> >> /Contents 4 0 R >>".to_string(),
            None,
        ),
        (4, "<< >>".to_string(), Some(content.as_bytes().to_vec())),
        (5, "<< /Type /OCG /Name (Back) >>".to_string(), None),
        (6, "<< /Type /OCG /Name (Art) >>".to_string(), None),
    ];
    let pdf = tmp("two.pdf");
    std::fs::write(&pdf, effectcraft_pdf::write::pdf(&objs, 1)).unwrap();
    let r = ex(&mut s, "file.import", json!({"paths": [pdf], "importAs": "composition"}));
    let cid = ItemId(r["comps"][0].as_u64().unwrap());
    assert_eq!(s.project.comp(cid).unwrap().layers.len(), 2);
    assert_tracked(&s.project, cid);
}

#[test]
fn the_perf_harness_project_is_sequences() {
    let p = crate::perf::large_project(&crate::perf::LargeSpec::small());
    for id in every_comp(&p) {
        assert_tracked(&p, id);
    }
}

#[test]
fn an_imported_project_brings_its_compositions_in_as_sequences() {
    let mut other = Session::default();
    let id = plain(&mut other, "Old");
    ex(&mut other, "layer.newSolid", json!({"name": "A", "color": "#ff0000"}));
    ex(&mut other, "layer.newSolid", json!({"name": "B", "color": "#00ff00"}));
    assert!(other.project.comp(id).unwrap().edit.is_none());
    let path = tmp("old.ecproj");
    std::fs::write(&path, other.project.to_json()).unwrap();
    let mut s = Session::default();
    ex(&mut s, "comp.new", json!({"name": "Here"}));
    ex(&mut s, "file.importProject", json!({"path": path}));
    let old = s.project.items.values().find(|i| i.name == "Old").map(|i| i.id).unwrap();
    assert_tracked(&s.project, old);
}

/// Group into One Clip on either half of a "Use Clip Above as Mask" pair takes the other half
/// along: the matte link survives and the picture is the same (before, grouping the matte left
/// an invisible clip in the new timeline and the video unmasked).
#[test]
fn group_into_one_clip_keeps_a_track_matte_with_its_clip() {
    let picture = |s: &Session, id: ItemId| effectcraft_render::render_frame(&s.project, id, effectcraft_time::Tick::from_seconds_f64(1.0), 0.25);
    for group_matte in [true, false] {
        let mut s = Session::default();
        let outer = ItemId(ex(&mut s, "comp.new", json!({"name": "Seq", "width": 320, "height": 180, "duration": 4}))["comp"].as_u64().unwrap());
        let video = ex(&mut s, "layer.newSolid", json!({"name": "Video", "color": "#ff8000"}))["layer"].as_u64().unwrap();
        let title = ex(&mut s, "layer.newSolid", json!({"name": "Title", "color": "#ffffff", "width": 80, "height": 60}))["layer"].as_u64().unwrap();
        // The title sits above the video; the video uses it as its mask.
        let order: Vec<u64> = active(&s).layers.iter().map(|l| l.id.0).collect();
        assert!(order.iter().position(|x| *x == title) < order.iter().position(|x| *x == video), "{order:?}");
        ex(&mut s, "layer.trackMatte", json!({"layers": [video], "op": "above"}));
        assert_eq!(active(&s).layer(effectcraft_project::LayerId(video)).unwrap().track_matte.map(|m| m.layer.0), Some(title));
        let before = picture(&s, outer);
        let pick = if group_matte { title } else { video };
        let inner = ItemId(ex(&mut s, "layer.precompose", json!({"layers": [pick], "name": "Group", "mode": "move"}))["comp"].as_u64().unwrap());
        let nested = s.project.comp(inner).unwrap();
        let ids: Vec<u64> = nested.layers.iter().map(|l| l.id.0).collect();
        assert!(ids.contains(&title) && ids.contains(&video), "grouping {pick} takes its matte partner along: {ids:?}");
        let v = nested.layer(effectcraft_project::LayerId(video)).unwrap();
        assert_eq!(v.track_matte.map(|m| m.layer.0), Some(title), "the mask link is kept");
        let after = picture(&s, outer);
        assert_eq!((before.width, before.height), (after.width, after.height));
        let diff = before.data.iter().zip(&after.data).map(|(a, b)| (0..4).map(|k| (a[k] - b[k]).abs()).fold(0f32, f32::max)).fold(0f32, f32::max);
        assert!(diff < 0.01, "grouping {pick} changed the picture (max difference {diff})");
        // The picture really is masked (an unmasked video would fill the frame).
        let clear = before.data.iter().filter(|p| p[3] < 0.01).count();
        assert!(clear > before.data.len() / 2, "the mask hides most of the video");
    }
}

/// Group into One Clip (Pre-compose) with no `layers` takes every selected clip, on any
/// track, into the one new composition.
#[test]
fn group_into_one_clip_takes_the_whole_selection() {
    let mut s = Session::default();
    let outer = ItemId(ex(&mut s, "comp.new", json!({"name": "Edit", "width": 64, "height": 36, "duration": 4}))["comp"].as_u64().unwrap());
    let ids: Vec<Value> =
        ["#ff0000", "#00ff00", "#0000ff", "#ffffff"].iter().map(|c| ex(&mut s, "layer.newSolid", json!({"color": c}))["layer"].clone()).collect();
    ex(&mut s, "layer.select", json!({"layers": [ids[0], ids[1], ids[3]]}));
    let inner = ItemId(ex(&mut s, "clip.precompose", json!({}))["comp"].as_u64().unwrap());
    let moved: Vec<u64> = s.project.comp(inner).unwrap().layers.iter().map(|l| l.id.0).collect();
    assert_eq!(moved.len(), 3, "every selected clip: {moved:?}");
    let left: Vec<u64> = s.project.comp(outer).unwrap().layers.iter().map(|l| l.id.0).collect();
    assert_eq!(left.len(), 2, "the unselected clip and the new one: {left:?}");
    assert!(left.contains(&ids[2].as_u64().unwrap()));
}
