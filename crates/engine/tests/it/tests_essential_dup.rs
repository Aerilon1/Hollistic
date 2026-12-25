//! duplicating a comp keeps its Essential Graphics controls on the copy.

use effectcraft_project::essential::{EgKind, EgLink};
use effectcraft_project::{Footage, FootageKind, ItemId, ItemKind, LayerId};
use serde_json::json;

use effectcraft_engine::Session;

#[test]
fn a_duplicated_comp_exposes_its_own_layers_and_properties() {
    let mut s = Session::default();
    let item = s
        .edit("x", None, |proj, _| {
            let f = Footage { path: "a.png".into(), kind: FootageKind::Still, width: 16, height: 16, has_video: true, ..Default::default() };
            Ok(proj.add_item("a.png", Default::default(), None, ItemKind::Footage(f)))
        })
        .unwrap();
    s.execute("comp.new", json!({"name": "Slot", "width": 16, "height": 16, "frameRate": 30, "duration": 1})).unwrap();
    let orig = s.active_comp_id().unwrap();
    let solid = s.execute("layer.newSolid", json!({"name": "S", "color": "#ffffff"})).unwrap()["layer"].as_u64().unwrap();
    let foot = s.execute("layer.addItem", json!({"item": item.0})).unwrap()["layer"].as_u64().unwrap();
    let prop = s.execute("essential.addProperty", json!({"layer": solid, "path": "transform/opacity", "name": "Op"})).unwrap()["controls"][0]
        .as_u64()
        .or_else(|| s.execute("essential.list", json!({})).unwrap()["controls"][0]["id"].as_u64())
        .unwrap();
    let media = s.execute("essential.addMedia", json!({"layer": foot})).unwrap()["control"].as_u64().unwrap();
    let group = s.execute("essential.addGroup", json!({"name": "G"})).unwrap()["control"].as_u64().unwrap();
    s.execute("essential.addProperty", json!({"layer": solid, "path": "transform/rotation", "group": group})).unwrap();
    s.execute("essential.addMirror", json!({"control": prop})).unwrap();
    // A link: the opacity control also drives the footage layer's opacity.
    let uid = s.project.comp(orig).unwrap().layer(LayerId(foot)).unwrap().props.prop("transform/opacity").unwrap().uid;
    s.edit("link", None, |proj, _| {
        let eg = proj.comp_mut(orig).unwrap().essential.as_mut().unwrap();
        let EgKind::Property { links, .. } = &mut eg.find_mut(prop).unwrap().kind else { panic!("not a property") };
        links.push(EgLink { layer: LayerId(foot), prop: uid });
        Ok(())
    })
    .unwrap();
    let before = s.project.comp(orig).unwrap().essential.clone();

    let r = s.execute("project.duplicate", json!({"items": [orig.0]})).unwrap();
    let copy = ItemId(r["items"][0].as_u64().unwrap());

    assert_eq!(s.project.comp(orig).unwrap().essential, before, "the original's controls moved");
    let c = s.project.comp(copy).unwrap();
    let eg = c.essential.as_ref().unwrap();
    let mut seen = 0;
    for ctl in eg.flat() {
        match &ctl.kind {
            EgKind::Property { layer, prop, links } => {
                let l = c.layer(*layer).unwrap_or_else(|| panic!("control {} names a layer outside the copy", ctl.id));
                assert!(l.props.find(*prop).is_some(), "control {} names a property the copy's layer lacks", ctl.id);
                for k in links {
                    assert!(c.layer(k.layer).is_some_and(|l| l.props.find(k.prop).is_some()), "link of control {}", ctl.id);
                }
                seen += 1;
            }
            EgKind::Media { layer } => {
                assert!(c.layer(*layer).is_some(), "media control names a layer outside the copy");
                seen += 1;
            }
            _ => {}
        }
    }
    assert_eq!(seen, 3, "a property in a group, a linked property and a media control are checked");
    assert!(eg.flat().iter().any(|c| matches!(c.kind, EgKind::Mirror { .. })), "the mirror is kept");
    assert!(eg.find(media).is_some() && eg.find(group).is_some(), "control ids are kept");
    // Undo removes the copy and leaves the original; redo brings the remapped copy back.
    let after = c.essential.clone();
    s.execute("edit.undo", json!({})).unwrap();
    assert!(s.project.comp(copy).is_none(), "undo removes the copy");
    assert_eq!(s.project.comp(orig).unwrap().essential, before, "undo leaves the original");
    s.execute("edit.redo", json!({})).unwrap();
    assert_eq!(s.project.comp(copy).unwrap().essential, after, "redo restores the remapped controls");
}

/// A duplicated comp that nests a template keeps the instance's overrides (the
/// Essential Properties group lists its overridden properties by uid, which the copy re-assigns).
#[test]
fn a_duplicated_comp_keeps_its_instances_overrides() {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "Card", "width": 16, "height": 16, "frameRate": 30, "duration": 1})).unwrap();
    let card = s.active_comp_id().unwrap();
    let solid = s.execute("layer.newSolid", json!({"name": "S", "color": "#ffffff"})).unwrap()["layer"].as_u64().unwrap();
    let op = s.execute("essential.addProperty", json!({"layer": solid, "path": "transform/opacity"})).unwrap()["controls"][0].as_u64().unwrap();
    s.execute("comp.new", json!({"name": "Main", "width": 16, "height": 16, "frameRate": 30, "duration": 1})).unwrap();
    let main = s.active_comp_id().unwrap();
    let inst = s.execute("layer.addItem", json!({"item": card.0})).unwrap()["layer"].as_u64().unwrap();
    s.execute("essential.set", json!({"layer": inst, "control": op, "value": 25.0})).unwrap();

    let r = s.execute("project.duplicate", json!({"items": [main.0]})).unwrap();
    let copy = ItemId(r["items"][0].as_u64().unwrap());
    // One more edit runs the Essential Graphics sync over the whole project.
    s.execute("comp.new", json!({"name": "Other", "width": 16, "height": 16, "frameRate": 30, "duration": 1})).unwrap();

    for (name, cid) in [("original", main), ("copy", copy)] {
        let l = &s.project.comp(cid).unwrap().layers[0];
        let g = effectcraft_project::essential::group(l).unwrap_or_else(|| panic!("{name}: no Essential Properties"));
        let p = g.prop(&effectcraft_project::essential::match_id(op)).unwrap_or_else(|| panic!("{name}: no control property"));
        assert_eq!(p.value.to_json(), json!(25.0), "{name}: the override's value");
        assert!(effectcraft_project::essential::overridden(l).contains(&p.uid), "{name}: the override is marked");
    }
}

/// Flow Retime's source identity (`SourcePos::id`) of a precomp layer follows its
/// Essential Properties overrides, as the AI detector's source content does: two instances of a
/// template comp with different values shared one cached flow and its in-betweens.
#[test]
fn flow_retime_keys_a_precomp_by_its_essential_overrides() {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "Inner", "width": 32, "height": 16, "frameRate": 10, "duration": 1})).unwrap();
    let inner = s.active_comp_id().unwrap();
    s.execute("layer.newSolid", json!({"name": "Paint", "color": "#ff0000", "width": 32, "height": 16})).unwrap();
    let paint = s.project.comp(inner).unwrap().layers[0].id;
    let r = s.execute("essential.addProperty", json!({"layer": paint.0, "path": "transform/opacity", "name": "Fade"})).unwrap();
    let control = r["controls"][0].clone();
    s.execute("comp.new", json!({"name": "Outer", "width": 32, "height": 16, "frameRate": 10, "duration": 1})).unwrap();
    let outer = s.active_comp_id().unwrap();
    let add = |s: &mut Session| LayerId(s.execute("layer.addItem", json!({"item": inner.0})).unwrap()["layer"].as_u64().unwrap());
    let (a, b) = (add(&mut s), add(&mut s));
    let ids = |s: &Session, l: LayerId| effectcraft_render::flow_drawings::motion::source_ids(&s.project, s.footage.as_ref(), outer, l);
    let plain = ids(&s, a);
    assert!(!plain.is_empty());
    assert_eq!(plain, ids(&s, b), "no overrides: one source");
    s.execute("essential.set", json!({"layer": a.0, "control": control, "value": 50.0})).unwrap();
    s.execute("essential.set", json!({"layer": b.0, "control": control, "value": 20.0})).unwrap();
    assert_ne!(ids(&s, a), ids(&s, b), "different overrides: each instance its own source");
    assert_ne!(ids(&s, a), plain);
    s.execute("essential.set", json!({"layer": b.0, "control": control, "value": 50.0})).unwrap();
    assert_eq!(ids(&s, a), ids(&s, b), "the same overrides: one source");
}
