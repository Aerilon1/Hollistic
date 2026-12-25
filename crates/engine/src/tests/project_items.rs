//! Project panel item edits: move into folders, rename, label, comment, with undo.

use effectcraft_project::{ItemId, LayerId};
use serde_json::json;

use crate::Session;

#[test]
fn move_into_folder_rename_label_comment_with_undo() {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "A", "width": 64, "height": 64, "frameRate": 24, "duration": 1})).unwrap();
    let comp = s.active_comp_id().unwrap();
    let f = ItemId(s.execute("project.newFolder", json!({"name": "Shots"})).unwrap()["item"].as_u64().unwrap());
    let g = ItemId(s.execute("project.newFolder", json!({"name": "Inner", "parent": f.0})).unwrap()["item"].as_u64().unwrap());

    s.execute("project.move", json!({"items": [comp.0], "folder": "Shots"})).unwrap();
    assert_eq!(s.project.item(comp).unwrap().parent, Some(f));
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(s.project.item(comp).unwrap().parent, None);
    s.execute("edit.redo", json!({})).unwrap();
    // Out of the folder (to the root) via the selection.
    s.execute("project.select", json!({"items": [comp.0]})).unwrap();
    s.execute("project.move", json!({"folder": null})).unwrap();
    assert_eq!(s.project.item(comp).unwrap().parent, None);
    // A folder can't go into itself or its descendants.
    assert!(s.execute("project.move", json!({"items": [f.0], "folder": g.0})).is_err());
    assert!(s.execute("project.move", json!({"items": [comp.0], "folder": comp.0})).is_err());

    s.execute("project.rename", json!({"item": comp.0, "name": "Hero"})).unwrap();
    assert_eq!(s.project.item(comp).unwrap().name, "Hero");
    assert!(s.execute("project.rename", json!({"item": comp.0, "name": "  "})).is_err());
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(s.project.item(comp).unwrap().name, "A");

    s.execute("project.setLabel", json!({"items": [comp.0], "label": "Pink"})).unwrap();
    assert_eq!(s.project.item(comp).unwrap().label.name(), "Pink");
    s.execute("project.setComment", json!({"item": comp.0, "comment": "final"})).unwrap();
    assert_eq!(s.project.item(comp).unwrap().comment, "final");
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(s.project.item(comp).unwrap().comment, "");
}

#[test]
fn delete_and_duplicate_items() {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "Inner", "width": 64, "height": 64, "duration": 1})).unwrap();
    let inner = s.active_comp_id().unwrap();
    s.execute("layer.newNull", json!({})).unwrap();
    s.execute("comp.new", json!({"name": "Outer", "width": 64, "height": 64, "duration": 1})).unwrap();
    let outer = s.active_comp_id().unwrap();
    s.execute("layer.addItem", json!({"item": inner.0})).unwrap();
    s.execute("renderQueue.add", json!({"comp": inner.0})).unwrap();
    // Duplicate: a new comp with fresh layer ids.
    let r = s.execute("project.duplicate", json!({"items": [inner.0]})).unwrap();
    let dup = ItemId(r["items"][0].as_u64().unwrap());
    assert_eq!(s.project.item(dup).unwrap().name, "Inner 2");
    let a = s.project.comp(inner).unwrap().layers[0].id;
    let b = s.project.comp(dup).unwrap().layers[0].id;
    assert_ne!(a, b);
    // Delete: layers that use the item and its render items go too; undoable.
    s.execute("project.delete", json!({"items": ["Inner"]})).unwrap();
    assert!(s.project.item(inner).is_none());
    assert!(s.project.comp(outer).unwrap().layers.is_empty());
    assert!(s.project.render_queue.is_empty());
    s.undo();
    assert!(s.project.item(inner).is_some());
    assert_eq!(s.project.comp(outer).unwrap().layers.len(), 1);
    // Folders take their contents.
    let f = ItemId(s.execute("project.newFolder", json!({"name": "F"})).unwrap()["item"].as_u64().unwrap());
    s.execute("project.move", json!({"items": [dup.0], "folder": f.0})).unwrap();
    s.execute("project.delete", json!({"items": [f.0]})).unwrap();
    assert!(s.project.item(dup).is_none());
}

/// A new layer takes its Project item's label; layers made before keep their own when the
/// item's label changes. Layers with no item keep their type's default.
#[test]
fn new_layers_take_their_items_label() {
    use crate::color::Label;
    use effectcraft_project::{Footage, FootageKind, ItemKind};
    let mut s = Session::default();
    let inner = s.execute("comp.new", json!({"name": "Inner", "width": 64, "height": 64, "duration": 1})).unwrap()["comp"].as_u64().unwrap();
    s.execute("comp.new", json!({"name": "Main", "width": 64, "height": 64, "duration": 1})).unwrap();
    s.execute("file.importPlaceholder", json!({"name": "Clip"})).unwrap();
    let clip = s.state.project_selection[0].0;
    let model = std::sync::Arc::make_mut(&mut s.project)
        .add_item("Model", Label::Aqua, None, ItemKind::Footage(Footage { kind: FootageKind::Model, path: "missing.glb".into(), ..Default::default() }))
        .0;
    let solid = s.execute("layer.newSolid", json!({"name": "Solid", "color": "#406080"})).unwrap()["layer"].as_u64().unwrap();
    let solid_item = s.active_comp().unwrap().layer(LayerId(solid)).unwrap().source.item().unwrap().0;
    let label = |s: &Session, layer: &serde_json::Value| s.active_comp().unwrap().layer(LayerId(layer["layer"].as_u64().unwrap())).unwrap().label;
    for (item, lab) in [(inner, "Blue"), (clip, "Green"), (model, "Orange"), (solid_item, "Fuchsia")] {
        let before = s.execute("layer.addItem", json!({"item": item})).unwrap();
        s.execute("project.setLabel", json!({"items": [item], "label": lab})).unwrap();
        let after = s.execute("layer.addItem", json!({"item": item})).unwrap();
        assert_eq!(label(&s, &after).name(), lab, "a new layer takes item {item}'s label");
        assert_ne!(label(&s, &before).name(), lab, "a layer made before keeps its own");
    }
    let text = s.execute("layer.newText", json!({"text": "Hi"})).unwrap();
    assert_eq!(label(&s, &text), Label::Red, "no item: the type's default");
}

#[test]
fn property_group_edits() {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "C", "width": 64, "height": 64, "duration": 1})).unwrap();
    let l = s.execute("layer.newSolid", json!({})).unwrap()["layer"].as_u64().unwrap();
    let a = s.execute("effect.apply", json!({"layer": l, "effect": "Gaussian Blur"})).unwrap()["effects"][0].as_u64().unwrap();
    let b = s.execute("effect.apply", json!({"layer": l, "effect": "Invert"})).unwrap()["effects"][0].as_u64().unwrap();
    let fx = |s: &Session| -> Vec<(u64, String, bool)> {
        s.active_comp().unwrap().layers[0].props.sub("effects").unwrap().groups().map(|g| (g.uid, g.name.clone(), g.enabled)).collect()
    };
    s.execute("prop.renameGroup", json!({"layer": l, "prop": a, "name": "Soft"})).unwrap();
    s.execute("prop.setGroupEnabled", json!({"layer": l, "prop": a, "value": false})).unwrap();
    s.execute("prop.moveGroup", json!({"layer": l, "prop": b, "index": 1})).unwrap();
    let d = s.execute("prop.duplicateGroup", json!({"layer": l, "prop": a})).unwrap()["prop"].as_u64().unwrap();
    let v = fx(&s);
    assert_eq!(v.iter().map(|x| x.0).collect::<Vec<_>>(), [b, a, d]);
    assert_eq!(v[1].1, "Soft");
    assert!(!v[1].2);
    s.execute("prop.removeGroup", json!({"layer": l, "prop": a})).unwrap();
    assert_eq!(fx(&s).len(), 2);
    // Fixed groups can't be removed.
    let tr = s.active_comp().unwrap().layers[0].props.sub("transform").unwrap().uid;
    assert!(s.execute("prop.removeGroup", json!({"layer": l, "prop": tr})).is_err());
}

struct NestedShapeMove {
    session: Session,
    layer: LayerId,
    root_contents: u64,
    group: u64,
    nested_contents: u64,
    trim: effectcraft_project::PropGroup,
}

fn nested_shape_move_fixture(trim_inside: bool) -> NestedShapeMove {
    use effectcraft_keyframe::{Keyframe, Value};
    use effectcraft_project::build::{self, Ids};
    use effectcraft_time::Tick;
    let mut session = Session::default();
    session.execute("comp.new", json!({"name": "Nested Trim", "width": 64, "height": 64, "duration": 2, "frameRate": 30})).unwrap();
    let layer = LayerId(session.execute("layer.newShape", json!({})).unwrap()["layer"].as_u64().unwrap());
    let cid = session.active_comp_id().unwrap();
    let root_contents = session.active_comp().unwrap().layer(layer).unwrap().props.sub("contents").unwrap().uid;
    let mut next = session.project.next_id;
    let mut ids = Ids(&mut next);
    let path = build::shape_rect(&mut ids, [40.0, 40.0], [0.0; 2], 0.0);
    let stroke = build::shape_stroke(&mut ids, [1.0, 0.0, 0.0, 1.0], 4.0);
    let mut group = build::shape_group(&mut ids, "Path and Stroke", vec![path, stroke]);
    let nested_contents = group.sub("contents").unwrap().uid;
    let mut trim = build::shape_trim(&mut ids, 100.0, 100.0, 0.0);
    trim.get_mut("start").unwrap().keys =
        vec![Keyframe::new(Tick::ZERO, Value::Scalar(100.0)).eased(), Keyframe::new(Tick::from_seconds_f64(1.0), Value::Scalar(0.0)).eased()];
    if trim_inside {
        group.sub_mut("contents").unwrap().children.push(trim.clone().into());
    }
    let group_uid = group.uid;
    let mut items = vec![group.into()];
    if !trim_inside {
        items.push(trim.clone().into());
    }
    let project = std::sync::Arc::make_mut(&mut session.project);
    project.comp_mut(cid).unwrap().layers[0].props.sub_mut("contents").unwrap().children = items;
    project.next_id = next + 1;
    session.state.selected_props = vec![(layer, trim.uid)];
    NestedShapeMove { session, layer, root_contents, group: group_uid, nested_contents, trim }
}

#[test]
fn trim_group_move_preserves_keys_uid_and_undo() {
    let mut f = nested_shape_move_fixture(false);
    let undo = f.session.history.undo.len();
    f.session.execute_checked("prop.moveGroup", json!({"layer": f.layer.0, "prop": f.trim.uid, "parent": f.nested_contents, "index": 3})).unwrap();
    assert_eq!(f.session.history.undo.len(), undo + 1, "one move is one undo step");
    let props = &f.session.active_comp().unwrap().layer(f.layer).unwrap().props;
    assert_eq!(props.parent_of(f.trim.uid).unwrap().uid, f.nested_contents);
    assert!(props.find_group(f.trim.uid) == Some(&f.trim), "the whole animated group keeps its identity and properties");
    assert_eq!(f.session.state.selected_props, [(f.layer, f.trim.uid)]);
    f.session.execute("edit.undo", json!({})).unwrap();
    assert_eq!(f.session.active_comp().unwrap().layer(f.layer).unwrap().props.parent_of(f.trim.uid).unwrap().uid, f.root_contents);
    f.session.execute("edit.redo", json!({})).unwrap();
    assert_eq!(f.session.active_comp().unwrap().layer(f.layer).unwrap().props.parent_of(f.trim.uid).unwrap().uid, f.nested_contents);
}

#[test]
fn shape_group_moves_reject_cycles_and_non_shape_containers() {
    let mut f = nested_shape_move_fixture(false);
    let effect = f.session.execute("effect.apply", json!({"layer": f.layer.0, "effect": "Gaussian Blur"})).unwrap()["effects"][0].as_u64().unwrap();
    let props = &f.session.active_comp().unwrap().layer(f.layer).unwrap().props;
    let transform = props.find_group(f.group).unwrap().sub("transform").unwrap().uid;
    let before = props.clone();
    let undo = f.session.history.undo.len();
    for (source, parent) in [(f.group, f.nested_contents), (f.trim.uid, transform), (effect, f.nested_contents)] {
        assert!(f.session.execute_checked("prop.moveGroup", json!({"layer": f.layer.0, "prop": source, "parent": parent, "index": 1})).is_err());
        assert!(f.session.active_comp().unwrap().layer(f.layer).unwrap().props == before, "a refused move is atomic");
        assert_eq!(f.session.history.undo.len(), undo);
    }
}

#[test]
fn shape_group_moves_without_parent_keep_sibling_reorder() {
    let mut f = nested_shape_move_fixture(false);
    f.session.execute_checked("prop.moveGroup", json!({"layer": f.layer.0, "prop": f.trim.uid, "index": 1})).unwrap();
    let contents = f.session.active_comp().unwrap().layer(f.layer).unwrap().props.sub("contents").unwrap();
    assert_eq!(contents.groups().map(|group| group.uid).collect::<Vec<_>>(), [f.trim.uid, f.group]);
    assert!(contents.find_group(f.trim.uid) == Some(&f.trim));
}

#[test]
fn shape_group_moves_outward_and_reject_bad_indices_layers_and_locks() {
    let mut f = nested_shape_move_fixture(true);
    let other = LayerId(f.session.execute("layer.newShape", json!({})).unwrap()["layer"].as_u64().unwrap());
    let other_contents = f.session.active_comp().unwrap().layer(other).unwrap().props.sub("contents").unwrap().uid;
    let before = f.session.active_comp().unwrap().layer(f.layer).unwrap().props.clone();
    let undo = f.session.history.undo.len();
    for (parent, index) in [(other_contents, 1), (u64::MAX, 1), (f.root_contents, 0), (f.root_contents, 3), (f.nested_contents, 4)] {
        assert!(f.session.execute_checked("prop.moveGroup", json!({"layer": f.layer.0, "prop": f.trim.uid, "parent": parent, "index": index})).is_err());
        assert!(f.session.active_comp().unwrap().layer(f.layer).unwrap().props == before);
        assert_eq!(f.session.history.undo.len(), undo);
    }
    let cid = f.session.active_comp_id().unwrap();
    std::sync::Arc::make_mut(&mut f.session.project).comp_mut(cid).unwrap().layer_mut(f.layer).unwrap().switches.locked = true;
    assert!(f.session.execute_checked("prop.moveGroup", json!({"layer": f.layer.0, "prop": f.trim.uid, "parent": f.root_contents, "index": 2})).is_err());
    assert_eq!(f.session.history.undo.len(), undo);
    std::sync::Arc::make_mut(&mut f.session.project).comp_mut(cid).unwrap().layer_mut(f.layer).unwrap().switches.locked = false;
    f.session.execute_checked("prop.moveGroup", json!({"layer": f.layer.0, "prop": f.trim.uid, "parent": f.root_contents, "index": 2})).unwrap();
    let props = &f.session.active_comp().unwrap().layer(f.layer).unwrap().props;
    assert_eq!(props.parent_of(f.trim.uid).unwrap().uid, f.root_contents);
    assert!(props.find_group(f.trim.uid) == Some(&f.trim));
    assert_eq!(f.session.history.undo.len(), undo + 1);
}

/// Delete with a text animator, mask or shape group selected removes just those groups, in one
/// undo step, and keeps their layers. A fixed group selected still deletes the layer.
#[test]
fn delete_removes_selected_groups_not_their_layer() {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "C", "width": 64, "height": 64, "duration": 1})).unwrap();
    let t = s.execute("layer.newText", json!({"text": "ABCD"})).unwrap()["layer"].as_u64().unwrap();
    s.execute("layer.addTextAnimator", json!({"layer": t, "properties": ["tracking"]})).unwrap();
    let sh = s.execute("layer.newShape", json!({"kind": "star"})).unwrap()["layer"].as_u64().unwrap();
    s.execute("layer.addMask", json!({"layer": sh, "shape": "ellipse"})).unwrap();
    let groups = |s: &Session, l: u64, path: &str| -> Vec<u64> {
        s.active_comp().unwrap().layer(LayerId(l)).map_or(vec![], |l| l.props.group(path).unwrap().groups().map(|g| g.uid).collect())
    };
    let anim = groups(&s, t, "text/animators")[0];
    let (mask, shape) = (groups(&s, sh, "masks")[0], groups(&s, sh, "contents")[0]);
    let delete = |s: &mut Session| {
        let undo = s.history.undo.len();
        s.execute("edit.clear", json!({})).unwrap();
        assert_eq!(s.history.undo.len(), undo + 1, "one undo step");
    };

    s.execute("prop.select", json!({"layer": t, "prop": anim, "selectKeys": false})).unwrap();
    let before = s.project.clone();
    delete(&mut s);
    assert!(groups(&s, t, "text/animators").is_empty(), "the animator is gone");
    assert_eq!(s.active_comp().unwrap().layers.len(), 2, "its layer stays");
    assert!(s.state.selected_props.is_empty());
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(s.project, before);

    s.execute("prop.select", json!({"layer": sh, "prop": mask, "selectKeys": false})).unwrap();
    s.execute("prop.select", json!({"layer": sh, "prop": shape, "selectKeys": false, "add": true})).unwrap();
    delete(&mut s);
    assert!(groups(&s, sh, "masks").is_empty());
    assert!(!groups(&s, sh, "contents").contains(&shape));
    assert_eq!(s.active_comp().unwrap().layers.len(), 2);

    let tr = s.active_comp().unwrap().layer(LayerId(t)).unwrap().props.sub("transform").unwrap().uid;
    s.execute("prop.select", json!({"layer": t, "prop": tr, "selectKeys": false})).unwrap();
    delete(&mut s);
    assert!(s.active_comp().unwrap().layer(LayerId(t)).is_none(), "a fixed group selected: the layer goes");
}

/// Text animators, masks and shape groups rename like effects, with undo; fixed groups and
/// empty names are refused.
#[test]
fn text_animators_masks_and_shape_groups_rename() {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "C", "width": 64, "height": 64, "duration": 1})).unwrap();
    let t = s.execute("layer.newText", json!({"text": "ABCD"})).unwrap()["layer"].as_u64().unwrap();
    s.execute("layer.addTextAnimator", json!({"layer": t, "properties": ["tracking"]})).unwrap();
    let sh = s.execute("layer.newShape", json!({"kind": "star"})).unwrap()["layer"].as_u64().unwrap();
    s.execute("layer.addMask", json!({"layer": sh, "shape": "ellipse"})).unwrap();
    let uid = |s: &Session, l: u64, path: &str| s.active_comp().unwrap().layer(LayerId(l)).unwrap().props.group(path).unwrap().groups().next().unwrap().uid;
    let name = |s: &Session, l: u64, u: u64| s.active_comp().unwrap().layer(LayerId(l)).unwrap().props.find_group(u).unwrap().name.clone();
    for (l, path, new) in [(t, "text/animators", "Wiggle In"), (sh, "masks", "Reveal"), (sh, "contents", "Star Body")] {
        let u = uid(&s, l, path);
        let old = name(&s, l, u);
        s.execute("prop.renameGroup", json!({"layer": l, "prop": u, "name": new})).unwrap();
        assert_eq!(name(&s, l, u), new, "{path}");
        s.execute("edit.undo", json!({})).unwrap();
        assert_eq!(name(&s, l, u), old, "{path} undone");
        assert!(s.execute("prop.renameGroup", json!({"layer": l, "prop": u, "name": "  "})).is_err());
    }
}

/// `project.usedIn`: the Project panel's "used N times" and its ▾ list of comps, by name.
#[test]
fn used_in_counts_layers_across_comps() {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "Inner", "width": 64, "height": 64, "duration": 1})).unwrap();
    let inner = s.active_comp_id().unwrap();
    s.execute("comp.new", json!({"name": "Outer", "width": 64, "height": 64, "duration": 1})).unwrap();
    let outer = s.active_comp_id().unwrap();
    s.execute("layer.addItem", json!({"item": inner.0})).unwrap();
    s.execute("layer.addItem", json!({"item": inner.0})).unwrap();
    let r = s.execute("project.usedIn", json!({"item": "Inner"})).unwrap();
    assert_eq!(r["count"], 2);
    assert_eq!(r["comps"], json!([{"id": outer.0, "name": "Outer", "layers": 2}]));
    // Default: the selected item; an unused one is used 0 times.
    s.execute("project.select", json!({"items": [outer.0]})).unwrap();
    let r = s.execute("project.usedIn", json!({})).unwrap();
    assert_eq!((r["item"].as_u64(), r["count"].as_u64()), (Some(outer.0), Some(0)));
    assert_eq!(r["comps"], json!([]));
    assert!(s.execute("project.usedIn", json!({"item": "Nope"})).is_err());
}
