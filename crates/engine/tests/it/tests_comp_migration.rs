//! Hollistic: a project saved with plain compositions (`edit: None`) opens with
//! every composition a sequence, its layers clips on tracks in their stack order, rendering the
//! same frames, with no undo step and without being marked modified.

use std::sync::Arc;

use effectcraft_engine::Session;
use effectcraft_engine::render::RenderOpts;
use effectcraft_project::edit_sequence::{self, BarKind};
use effectcraft_project::{ItemId, LayerId, Project};
use effectcraft_time::Tick;
use serde_json::json;

use super::tests_golden_renders::{build_golden, ex, session};

/// `p` as an older Hollistic saved it: no comp is a sequence and no layer has clip metadata.
fn as_old_file(p: &Project) -> Project {
    let mut p = p.clone();
    let ids: Vec<ItemId> = p.comps().map(|(id, _)| *id).collect();
    for id in ids {
        let c = p.comp_mut(id).unwrap();
        c.edit = None;
        for l in c.layers.iter_mut_where(|l| l.clip.is_some()) {
            l.clip = None;
        }
    }
    p
}

/// Save `p` to a project file and open it with File ▸ Open in a fresh session.
fn save_and_open(p: &Project, name: &str) -> Session {
    let dir = std::env::temp_dir().join(format!("hollistic-comp-migration-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(format!("{name}.ecproj")).to_string_lossy().to_string();
    std::fs::write(&path, p.to_json()).unwrap();
    let mut s = session();
    ex(&mut s, "file.open", json!({"path": path}));
    s
}

fn comp_named(p: &Project, name: &str) -> ItemId {
    p.items.values().find(|i| i.name == name).map(|i| i.id).unwrap_or_else(|| panic!("no comp {name}"))
}

fn order(p: &Project, id: ItemId) -> Vec<LayerId> {
    p.comp(id).unwrap().layers.iter().map(|l| l.id).collect()
}

/// Same stack, same frames; the opened comp is a sequence whose stack follows its lanes.
fn assert_migrated_same(old: &Session, new: &Session, name: &str, times: &[f64]) {
    let (a, b) = (comp_named(&old.project, name), comp_named(&new.project, name));
    assert!(old.project.comp(a).unwrap().edit.is_none(), "{name} was plain");
    let c = new.project.comp(b).unwrap();
    assert!(c.edit.is_some(), "{name} opened as a sequence");
    assert_eq!(order(&old.project, a), order(&new.project, b), "{name}: the stack order is kept");
    let mut n = c.clone();
    edit_sequence::normalise(&mut n);
    assert!(n.layers == c.layers, "{name}: normalising changes nothing");
    let opts = RenderOpts { scale: 0.5, ..Default::default() };
    for t in times {
        let tt = Tick::from_seconds_f64(*t);
        assert!(old.render(a, tt, opts) == new.render(b, tt, opts), "{name} renders differently after opening, at {t} s");
    }
}

/// The golden plain comps (masks, parenting, alpha and luma track mattes, a 3D camera and light
/// with a 2D layer between 3D layers, an adjustment layer over the stack, a precomp nest, time
/// remapping, expressions, paint) saved by an older version open as sequences rendering the same
/// frames as the plain comps did.
#[test]
fn old_golden_plain_comps_open_as_sequences_with_the_same_frames() {
    let built = build_golden();
    let mut old = session();
    old.project = Arc::new(as_old_file(&built.project));
    let new = save_and_open(&old.project, "golden");
    for name in ["Golden", "Golden 3D", "Golden Nest"] {
        assert_migrated_same(&old, &new, name, &[0.0, 0.5, 1.4, 2.2, 3.5]);
    }
    // The lanes are stored: every layer but the cameras, lights and nulls is a clip.
    let p = &new.project;
    for name in ["Golden", "Golden 3D", "Golden Nest"] {
        let c = p.comp(comp_named(p, name)).unwrap();
        let lay = edit_sequence::layout(p, c);
        for b in lay.bars.iter().filter(|b| b.kind != BarKind::Fx) {
            assert!(!b.virtual_lane, "{name}: {:?} has no stored lane", c.layer(b.layer).map(|l| &l.name));
        }
    }
    // The matte stays directly above its target.
    let g = p.comp(comp_named(p, "Golden")).unwrap();
    for (i, l) in g.layers.iter().enumerate() {
        if let Some(m) = l.track_matte {
            assert_eq!(g.layers.iter().position(|x| x.id == m.layer), i.checked_sub(1), "{}'s matte", l.name);
        }
    }
    // The adjustment layer is an adjustment clip now.
    assert!(g.layers.iter().any(edit_sequence::is_adjustment_clip));
}

/// The demo project, saved by an older version (plain comps), opens rendering the same.
#[test]
fn the_old_demo_project_opens_with_the_same_frames() {
    let mut old = session();
    old.project = Arc::new(as_old_file(&effectcraft_engine::demo::demo_project()));
    let new = save_and_open(&old.project, "demo");
    for name in ["Hollistic Intro", "3D Showcase", "Lower Third"] {
        assert_migrated_same(&old, &new, name, &[0.5, 2.5, 5.5, 8.0]);
    }
}

/// Layers that overlap in a criss-cross (an early layer over a late one over a middle one) keep
/// their stack: they go up a track instead of being reordered.
#[test]
fn interleaved_overlapping_layers_keep_their_stack() {
    let mut s = session();
    let id = ItemId(ex(&mut s, "comp.new", json!({"name": "Criss", "width": 320, "height": 180, "duration": 10}))["comp"].as_u64().unwrap());
    let spans = [(0.0, 3.0, "#ff0000"), (6.0, 9.0, "#00ff00"), (2.0, 7.0, "#0000ff"), (5.0, 10.0, "#ffff00"), (0.0, 4.0, "#00ffff")];
    let mut ids = vec![];
    for (k, (_, _, color)) in spans.iter().enumerate() {
        let size = 200 - 30 * k as i64;
        ids.push(ex(&mut s, "layer.newSolid", json!({"name": format!("S{k}"), "color": color, "width": size, "height": size}))["layer"].as_u64().unwrap());
    }
    // newSolid puts each on top: the first one made is at the bottom.
    let mut p = as_old_file(&s.project);
    let c = p.comp_mut(id).unwrap();
    for (lid, (a, b, _)) in ids.iter().zip(spans.iter()) {
        let l = c.layer_mut(LayerId(*lid)).unwrap();
        l.start_time = Tick::from_seconds_f64(*a);
        l.in_point = Tick::from_seconds_f64(*a);
        l.out_point = Tick::from_seconds_f64(*b);
    }
    let mut old = session();
    old.project = Arc::new(p);
    let new = save_and_open(&old.project, "criss");
    assert_migrated_same(&old, &new, "Criss", &[0.5, 2.5, 3.5, 5.5, 6.5, 8.0, 9.5]);
}

/// Opening an older project is not an edit: nothing to undo, nothing to save; the old
/// `layerView` key (the sequences shown in the Layer view, which is gone) is ignored.
#[test]
fn opening_an_old_project_adds_no_undo_step_and_is_not_modified() {
    let built = build_golden();
    let old = as_old_file(&built.project);
    let golden = comp_named(&old, "Golden");
    let three = comp_named(&old, "Golden 3D");
    // An older file that kept "Golden 3D" in the Layer view.
    let mut v: serde_json::Value = serde_json::from_str(&old.to_json()).unwrap();
    v["layerView"] = json!([three.0]);
    v["activeComp"] = json!(golden.0);
    let dir = std::env::temp_dir().join(format!("hollistic-comp-migration-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("view.ecproj").to_string_lossy().to_string();
    std::fs::write(&path, v.to_string()).unwrap();
    let mut s = session();
    ex(&mut s, "file.open", json!({"path": path}));
    assert!(s.history.undo.is_empty() && s.history.redo.is_empty(), "no undo step");
    assert!(!s.is_dirty(), "not modified");
    assert!(s.project.comps().all(|(_, c)| c.edit.is_some()), "every comp is a sequence");
    assert_eq!(s.active_comp_id(), Some(golden), "the rest of the saved view is read");
    assert!(effectcraft_engine::commands::edit_tracks::edit_view(&s), "on tracks");
    // Undo has nothing to take back: the comps stay sequences.
    let _ = s.execute("edit.undo", json!({}));
    assert!(s.project.comps().all(|(_, c)| c.edit.is_some()));
    // Saving writes the sequences; opening that file again changes nothing.
    let again = save_and_open(&s.project, "again");
    assert!(*again.project == *s.project, "a migrated project opens as it was saved");
}
