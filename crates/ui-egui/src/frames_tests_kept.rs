//! Edits that change no pixels keep the viewer's cached frames.

use effectcraft_engine::Session;
use effectcraft_engine::project::ItemId;
use serde_json::{Value, json};

use super::Frames;

/// A session with an 8 × 8 comp holding a red solid: (session, comp, solid layer).
fn comp_with_solid() -> (Session, ItemId, u64) {
    let mut s = Session::default();
    let id = |v: Value, k: &str| v[k].as_u64().unwrap();
    let comp = ItemId(id(s.execute("comp.new", json!({"name": "Outer", "width": 8, "height": 8, "duration": 1})).unwrap(), "comp"));
    let solid = id(s.execute("layer.newSolid", json!({"comp": comp.0, "color": "#ff0000"})).unwrap(), "layer");
    (s, comp, solid)
}

#[test]
fn a_work_area_change_keeps_every_frame() {
    let (mut s, comp, _) = comp_with_solid();
    let f = Frames::default();
    let at = |s: &Session| f.content_of(&s.project, s.revision, comp);
    let before = at(&s);
    s.execute("comp.workArea", json!({"comp": comp.0, "start": 0.25, "end": 0.75})).unwrap();
    assert_eq!(s.project.comp(comp).unwrap().work_area.0.seconds(), 0.25, "the work area moved");
    assert_eq!(at(&s), before, "the work area changes no pixels");
}

#[test]
fn a_layer_rename_keeps_every_frame() {
    let (mut s, comp, solid) = comp_with_solid();
    let f = Frames::default();
    let at = |s: &Session| f.content_of(&s.project, s.revision, comp);
    let before = at(&s);
    s.execute("layer.rename", json!({"comp": comp.0, "layer": solid, "name": "Renamed"})).unwrap();
    s.execute("layer.setComment", json!({"comp": comp.0, "layers": [solid], "comment": "note"})).unwrap();
    s.execute("edit.label", json!({"comp": comp.0, "layers": [solid], "label": "Aqua"})).unwrap();
    let l = &s.project.comp(comp).unwrap().layers[0];
    assert_eq!((l.name.as_str(), l.comment.as_str()), ("Renamed", "note"));
    assert_eq!(at(&s), before, "a name, comment or label changes no pixels without expressions");
    // A real change still renders again.
    s.execute("layer.rename", json!({"comp": comp.0, "layer": solid, "name": "Again"})).unwrap();
    s.execute("prop.set", json!({"comp": comp.0, "layer": solid, "path": "transform/opacity", "value": 50})).unwrap();
    assert_ne!(at(&s), before, "an opacity change renders again");
}

#[test]
fn a_layer_rename_counts_when_an_expression_reads_the_name() {
    let (mut s, comp, solid) = comp_with_solid();
    s.execute("prop.setExpression", json!({"comp": comp.0, "layer": solid, "path": "transform/opacity", "expression": "thisLayer.name.length * 10"})).unwrap();
    let f = Frames::default();
    let at = |s: &Session| f.content_of(&s.project, s.revision, comp);
    let before = at(&s);
    s.execute("layer.rename", json!({"comp": comp.0, "layer": solid, "name": "A longer name"})).unwrap();
    assert_ne!(at(&s), before, "the expression reads the name, so the frames change");
}
