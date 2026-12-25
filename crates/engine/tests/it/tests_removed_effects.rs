//! Projects saved before an effect was removed from this build still open. Lip Flap
//! (`ec.control.lipflap`) is gone: a layer that carries it opens, keeps rendering as if the
//! effect were not there, and saves again.

use effectcraft_keyframe::Value;
use effectcraft_project::{GroupKind, Node, PropGroup, Property};
use effectcraft_time::Tick;
use serde_json::json;

use effectcraft_engine::Session;

const LIP_FLAP: &str = "ec.control.lipflap";

fn scratch(name: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!("ec-lite-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// A Lip Flap group as an older build saved it (its controls with the ids it used).
fn old_lip_flap(uid: u64, voices: &str) -> PropGroup {
    let mut fx = PropGroup::new(uid, LIP_FLAP, "Lip Flap");
    fx.kind = GroupKind::Effect { effect: LIP_FLAP.into() };
    fx.children.push(Property::new(uid + 1, "voices", "Voices", Value::Str(voices.into())).into());
    fx.children.push(Property::new(uid + 2, "closedBelow", "Closed Below", Value::Scalar(20.0)).into());
    fx
}

#[test]
fn a_project_with_the_removed_lip_flap_effect_still_opens_and_renders() {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "Mouth", "width": 32, "height": 16, "duration": 2, "frameRate": 10})).unwrap();
    let cid = s.active_comp_id().unwrap();
    s.execute("layer.newSolid", json!({"name": "Mouth", "color": "#ff8040", "width": 32, "height": 16})).unwrap();
    let plain = effectcraft_render::render_frame(&s.project, cid, Tick::ZERO, 1.0);
    {
        let p = std::sync::Arc::make_mut(&mut s.project);
        let uid = p.next_id + 100;
        p.next_id = uid + 10;
        let l = &mut p.comp_mut(cid).unwrap().layers[0];
        let id = l.id.0;
        l.props.sub_mut("effects").unwrap().children.push(Node::Group(old_lip_flap(uid, &format!("{id}, 5:12"))));
    }
    let dir = scratch("lipflap");
    let path = dir.join("old-lip-flap.ecproj");
    s.execute("file.saveAs", json!({"path": path.to_string_lossy()})).unwrap();
    let text = std::fs::read_to_string(&path).unwrap();
    assert!(text.contains(LIP_FLAP), "the file carries the old effect");

    let mut s = Session::default();
    s.execute("file.open", json!({"path": path.to_string_lossy()})).unwrap();
    let cid = s.active_comp_id().or_else(|| s.project.comps().next().map(|(id, _)| *id)).unwrap();
    let img = effectcraft_render::render_frame(&s.project, cid, Tick::from_seconds_f64(0.5), 1.0);
    assert_eq!((img.width, img.height), (plain.width, plain.height));
    assert_eq!(img.data, plain.data, "the unknown effect draws nothing");
    // The layer and its other commands keep working; the project saves again.
    s.execute("time.set", json!({"comp": cid.0, "time": 1.0})).unwrap();
    s.execute("file.saveAs", json!({"path": dir.join("again.ecproj").to_string_lossy()})).unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}

/// Puppet (`ec.distort.puppet`) is gone too. A Puppet instance as an older build saved it
/// (a mesh with its hidden seed, a Deform group holding a pin with its rest and keyed Position)
/// opens, draws as if the effect were not there, and saves again.
#[test]
fn a_project_with_the_removed_puppet_effect_still_opens_and_renders() {
    const PUPPET: &str = "ec.distort.puppet";
    assert!(effectcraft_engine::effects::find(PUPPET).is_none(), "Puppet is out of the build");
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "Rig", "width": 40, "height": 24, "duration": 2, "frameRate": 10})).unwrap();
    let cid = s.active_comp_id().unwrap();
    s.execute("layer.newSolid", json!({"name": "Arm", "color": "#40a0ff", "width": 40, "height": 24})).unwrap();
    let plain = effectcraft_render::render_frame(&s.project, cid, Tick::ZERO, 1.0);
    {
        let p = std::sync::Arc::make_mut(&mut s.project);
        let uid = p.next_id + 100;
        p.next_id = uid + 20;
        let mut fx = PropGroup::new(uid, PUPPET, "Puppet");
        fx.kind = GroupKind::Effect { effect: PUPPET.into() };
        let mut mesh = PropGroup::new(uid + 1, "mesh", "Mesh 1");
        mesh.children.push(Property::new(uid + 2, "seed", "Seed", Value::Vec2([20.0, 12.0])).into());
        let mut deform = PropGroup::new(uid + 3, "deform", "Deform");
        let mut pin = PropGroup::new(uid + 4, "pin", "Puppet Pin 1");
        pin.children.push(Property::new(uid + 5, "rest", "Rest", Value::Vec2([10.0, 12.0])).into());
        let mut position = Property::new(uid + 6, "position", "Position", Value::Vec2([10.0, 12.0]));
        position.keys.push(effectcraft_keyframe::Keyframe::new(Tick::ZERO, Value::Vec2([10.0, 12.0])));
        position.keys.push(effectcraft_keyframe::Keyframe::new(Tick::from_seconds_f64(1.0), Value::Vec2([30.0, 4.0])));
        pin.children.push(position.into());
        deform.children.push(Node::Group(pin));
        mesh.children.push(Node::Group(deform));
        fx.children.push(Node::Group(mesh));
        p.comp_mut(cid).unwrap().layers[0].props.sub_mut("effects").unwrap().children.push(Node::Group(fx));
    }
    let dir = scratch("puppet");
    let path = dir.join("old-puppet.ecproj");
    s.execute("file.saveAs", json!({"path": path.to_string_lossy()})).unwrap();
    assert!(std::fs::read_to_string(&path).unwrap().contains(PUPPET), "the file carries the old effect");

    let mut s = Session::default();
    s.execute("file.open", json!({"path": path.to_string_lossy()})).unwrap();
    let cid = s.active_comp_id().or_else(|| s.project.comps().next().map(|(id, _)| *id)).unwrap();
    for t in [0.0, 0.5, 1.5] {
        let img = effectcraft_render::render_frame(&s.project, cid, Tick::from_seconds_f64(t), 1.0);
        assert_eq!((img.width, img.height), (plain.width, plain.height));
        assert_eq!(img.data, plain.data, "the unknown effect draws nothing at {t} s");
    }
    let (w, h, px) = s.render_rgba8(cid, Tick::from_seconds_f64(0.5), 64).unwrap();
    assert_eq!((w, h, px.len()), (40, 24, 40 * 24 * 4));
    s.execute("time.set", json!({"comp": cid.0, "time": 1.0})).unwrap();
    s.execute("file.saveAs", json!({"path": dir.join("again.ecproj").to_string_lossy()})).unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}
