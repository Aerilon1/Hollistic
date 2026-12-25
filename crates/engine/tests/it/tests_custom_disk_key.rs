//! The disk cache's comp key ignores edits that can't change pixels (the work
//! area; names, labels, comments and markers unless something reads them), and keeps every one
//! that can. One test per excluded field and per kept field.

use std::sync::Arc;

use effectcraft_project::{Comp, ItemId, ItemKind, Marker};
use effectcraft_time::Tick;
use serde_json::json;

use effectcraft_engine::Session;

fn key(s: &Session, cid: ItemId) -> u128 {
    effectcraft_render::disk_cache::comp_content_key(&s.project, cid)
}

/// A comp with a solid under a blur; with `effect`, that effect on the solid too.
fn project(effect: Option<&str>) -> (Session, ItemId) {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "D", "width": 160, "height": 90, "frameRate": 30, "duration": 2})).unwrap();
    s.execute("layer.newSolid", json!({"color": "#3080ff", "width": 80, "height": 40})).unwrap();
    s.execute("effect.apply", json!({"layer": "#1", "effect": "Gaussian Blur"})).unwrap();
    if let Some(e) = effect {
        s.execute("effect.apply", json!({"layer": "#1", "effect": e})).unwrap();
    }
    let cid = s.active_comp_id().unwrap();
    (s, cid)
}

fn comp_mut(s: &mut Session, cid: ItemId) -> &mut Comp {
    match &mut Arc::make_mut(&mut s.project).items.get_mut(&cid).unwrap().kind {
        ItemKind::Comp(c) => Arc::make_mut(c),
        _ => panic!("not a comp"),
    }
}

/// Gives the solid's opacity an expression (`thisLayer.name` and markers are readable then).
fn add_expression(s: &mut Session, cid: ItemId) {
    let l = &mut comp_mut(s, cid).layers[0];
    l.props.walk_mut(&mut |p| {
        if p.match_id == "opacity" {
            p.expr = Some(effectcraft_project::props::Expression { text: "100".into(), enabled: true });
        }
    });
}

fn changes_key(s: &mut Session, cid: ItemId, edit: impl FnOnce(&mut Session)) -> bool {
    let before = key(s, cid);
    edit(s);
    key(s, cid) != before
}

fn marker(t: f64) -> Marker {
    Marker { time: Tick::from_seconds_f64(t), comment: "m".into(), ..Default::default() }
}

// ---------------------------------------------------------------- excluded

#[test]
fn a_work_area_change_keeps_the_disk_key() {
    let (mut s, cid) = project(None);
    assert!(!changes_key(&mut s, cid, |s| {
        s.execute("comp.workArea", json!({"start": 0.5, "end": 1.0})).unwrap();
    }));
    assert!(!changes_key(&mut s, cid, |s| comp_mut(s, cid).work_area = (Tick::ZERO, Tick::from_seconds_f64(0.2))));
}

#[test]
fn a_layer_rename_keeps_the_disk_key() {
    let (mut s, cid) = project(None);
    assert!(!changes_key(&mut s, cid, |s| {
        s.execute("layer.rename", json!({"layer": "#1", "name": "Renamed"})).unwrap();
    }));
}

#[test]
fn a_layer_label_or_comment_keeps_the_disk_key() {
    let (mut s, cid) = project(None);
    assert!(!changes_key(&mut s, cid, |s| comp_mut(s, cid).layers[0].label = effectcraft_color::Label::Lavender));
    assert!(!changes_key(&mut s, cid, |s| comp_mut(s, cid).layers[0].comment = "a note".into()));
}

#[test]
fn markers_keep_the_disk_key() {
    let (mut s, cid) = project(None);
    assert!(!changes_key(&mut s, cid, |s| comp_mut(s, cid).markers.push(marker(0.5))), "a comp marker");
    assert!(!changes_key(&mut s, cid, |s| comp_mut(s, cid).layers[0].markers.push(marker(0.3))), "a layer marker");
    assert!(!changes_key(&mut s, cid, |s| comp_mut(s, cid).layers[0].markers_locked = true), "Lock Markers");
}

#[test]
fn an_item_rename_keeps_the_disk_key() {
    let (mut s, cid) = project(None);
    assert!(!changes_key(&mut s, cid, |s| Arc::make_mut(&mut s.project).items.get_mut(&cid).unwrap().name = "Other name".into()));
}

// ---------------------------------------------------------------- kept

#[test]
fn a_pixel_edit_changes_the_disk_key() {
    let (mut s, cid) = project(None);
    assert!(changes_key(&mut s, cid, |s| {
        s.execute("prop.set", json!({"layer": "#1", "path": "transform/opacity", "value": 50})).unwrap();
    }));
}

#[test]
fn a_protected_region_marker_changes_the_disk_key() {
    // Responsive Design: a protected time marker with a duration sets the timing.
    let (mut s, cid) = project(None);
    let protected = Marker { duration: Tick::from_seconds_f64(0.5), protected: true, ..marker(0.2) };
    assert!(changes_key(&mut s, cid, |s| comp_mut(s, cid).markers.push(protected.clone())));
    assert!(changes_key(&mut s, cid, |s| comp_mut(s, cid).markers[0].duration = Tick::from_seconds_f64(0.7)), "its length");
    assert!(!changes_key(&mut s, cid, |s| comp_mut(s, cid).markers[0].comment = "renamed".into()), "but not its comment");
}

#[test]
fn a_rename_under_an_expression_changes_the_disk_key() {
    let (mut s, cid) = project(None);
    add_expression(&mut s, cid);
    assert!(changes_key(&mut s, cid, |s| {
        s.execute("layer.rename", json!({"layer": "#1", "name": "Renamed"})).unwrap();
    }));
    assert!(changes_key(&mut s, cid, |s| comp_mut(s, cid).layers[0].comment = "a note".into()), "a comment");
    assert!(changes_key(&mut s, cid, |s| Arc::make_mut(&mut s.project).items.get_mut(&cid).unwrap().name = "Other".into()), "an item name");
}

#[test]
fn markers_under_an_expression_change_the_disk_key() {
    let (mut s, cid) = project(None);
    add_expression(&mut s, cid);
    assert!(changes_key(&mut s, cid, |s| comp_mut(s, cid).markers.push(marker(0.5))), "a comp marker");
    assert!(changes_key(&mut s, cid, |s| comp_mut(s, cid).layers[0].markers.push(marker(0.3))), "a layer marker");
}

#[test]
fn a_nested_comps_expression_counts_for_the_outer_key() {
    // An expression inside a precomp makes its names count for every comp that draws it.
    let (mut s, outer) = project(None);
    add_expression(&mut s, outer);
    s.execute("layer.precompose", json!({"layers": ["#1"]})).unwrap();
    let inner = match s.project.comp(outer).unwrap().layers[0].source {
        effectcraft_project::LayerSource::Comp { item } => item,
        ref other => panic!("{other:?}"),
    };
    assert!(changes_key(&mut s, outer, |s| comp_mut(s, inner).layers[0].name = "Renamed".into()));
    // Without the expression, the precomp's names don't count.
    comp_mut(&mut s, inner).layers[0].props.walk_mut(&mut |p| p.expr = None);
    assert!(!changes_key(&mut s, outer, |s| comp_mut(s, inner).layers[0].name = "Again".into()));
}
