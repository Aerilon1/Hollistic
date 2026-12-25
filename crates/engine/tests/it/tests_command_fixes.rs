//! Engine command fixes from (Duplicate keeps layer references,
//! a comp resize moves Point of Interest, Make Comp Size keeps the anchor, documented params
//! pass, Media Browser up at a root, shapes from a vector layer get Geometry Options).

use effectcraft_color::Label;
use effectcraft_keyframe::Value as KV;
use effectcraft_project::build;
use effectcraft_project::{GroupKind, ItemId, ItemKind, LayerId, LayerSource, LightKind, Node, Project, PropGroup, Solid};
use serde_json::json;

use effectcraft_engine::Session;

fn session(w: u32, h: u32) -> (Session, ItemId) {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "Main", "width": w, "height": h, "frameRate": 24, "duration": 4})).unwrap();
    let cid = s.active_comp_id().unwrap();
    (s, cid)
}

fn solid(s: &mut Session, w: u32, h: u32) -> ItemId {
    s.edit("solid", None, |p, _| {
        Ok(p.add_item("solid", Label::Red, None, ItemKind::Solid(Solid { color: [1.0, 0.0, 0.0], width: w, height: h, pixel_aspect: 1.0 })))
    })
    .unwrap()
}

fn add(s: &mut Session, cid: ItemId, name: &str, source: LayerSource, size: (u32, u32), f: impl FnOnce(&mut effectcraft_project::Layer)) -> LayerId {
    s.edit("add", None, |p, _| {
        let comp = p.comp(cid).unwrap().clone();
        let mut l = build::layer(p, &comp, name, source, size, None);
        f(&mut l);
        let id = l.id;
        p.comp_mut(cid).unwrap().layers.insert(0, l);
        Ok(id)
    })
    .unwrap()
}

fn v3(p: &Project, cid: ItemId, l: LayerId, path: &str) -> [f64; 3] {
    match &p.comp(cid).unwrap().layer(l).unwrap().props.prop(path).unwrap().value {
        KV::Vec3(v) => *v,
        KV::Vec2(v) => [v[0], v[1], 0.0],
        other => panic!("{other:?}"),
    }
}

fn layer_param(p: &Project, cid: ItemId, l: LayerId, path: &str) -> Option<u64> {
    match &p.comp(cid).unwrap().layer(l).unwrap().props.prop(path).unwrap().value {
        KV::Layer(v) => *v,
        other => panic!("{other:?}"),
    }
}

fn set_layer_param(s: &mut Session, cid: ItemId, l: LayerId, v: Option<u64>) {
    s.edit("link", None, |p, _| {
        p.comp_mut(cid).unwrap().layer_mut(l).unwrap().props.prop_mut("effects/#1/audioLayer").unwrap().value = KV::Layer(v);
        Ok(())
    })
    .unwrap();
}

fn tracker_target(g: &PropGroup) -> Option<Option<LayerId>> {
    if let GroupKind::Tracker { settings } = &g.kind {
        return Some(settings.target);
    }
    g.children.iter().find_map(|n| match n {
        Node::Group(sub) => tracker_target(sub),
        Node::Prop(_) => None,
    })
}

/// Duplicating a comp: an effect's Layer parameter and a tracker target name the copy's layers,
/// a reference outside the comp stays, and "None" stays "None".
#[test]
fn duplicate_keeps_layer_references_inside_the_copy() {
    let (mut s, cid) = session(1920, 1080);
    let red = solid(&mut s, 100, 100);
    let audio = add(&mut s, cid, "audio", LayerSource::Solid { item: red }, (100, 100), |_| {});
    let wave = add(&mut s, cid, "wave", LayerSource::Solid { item: red }, (100, 100), |_| {});
    let other = add(&mut s, cid, "other", LayerSource::Solid { item: red }, (100, 100), |_| {});
    let none = add(&mut s, cid, "none", LayerSource::Solid { item: red }, (100, 100), |_| {});
    for l in [wave, other, none] {
        s.execute("effect.apply", json!({"layers": [l.0], "effect": "ec.generate.audiowaveform"})).unwrap();
    }
    set_layer_param(&mut s, cid, wave, Some(audio.0));
    let outside = 987_654_321u64;
    set_layer_param(&mut s, cid, other, Some(outside));
    set_layer_param(&mut s, cid, none, Some(effectcraft_project::NO_LAYER));
    s.execute("track.motion", json!({"layer": wave.0})).unwrap();
    s.execute("track.setTarget", json!({"layer": wave.0, "target": audio.0})).unwrap();
    let r = s.execute("project.duplicate", json!({"items": [cid.0]})).unwrap();
    let copy = ItemId(r["items"][0].as_u64().unwrap());
    let c = s.project.comp(copy).unwrap();
    let find = |name: &str| c.layers.iter().find(|l| l.name == name).unwrap().id;
    let (a2, w2, o2, n2) = (find("audio"), find("wave"), find("other"), find("none"));
    assert_ne!(a2, audio);
    assert_eq!(layer_param(&s.project, copy, w2, "effects/#1/audioLayer"), Some(a2.0), "points at the copy's audio layer");
    assert_eq!(layer_param(&s.project, copy, o2, "effects/#1/audioLayer"), Some(outside), "outside the comp: unchanged");
    assert_eq!(layer_param(&s.project, copy, n2, "effects/#1/audioLayer"), Some(effectcraft_project::NO_LAYER), "None stays None");
    assert_eq!(tracker_target(&c.layer(w2).unwrap().props), Some(Some(a2)), "the tracker targets the copy's layer");
    assert_eq!(layer_param(&s.project, cid, wave, "effects/#1/audioLayer"), Some(audio.0), "the original is untouched");
    assert_eq!(tracker_target(&s.project.comp(cid).unwrap().layer(wave).unwrap().props), Some(Some(audio)));
}

/// A comp resize keeps a spot light / two-node camera aimed: Point of Interest moves with Position.
#[test]
fn a_comp_resize_moves_point_of_interest() {
    let (mut s, cid) = session(1920, 1080);
    let cam = add(&mut s, cid, "cam", LayerSource::Camera, (0, 0), |_| {});
    let light = add(&mut s, cid, "light", LayerSource::Light { kind: LightKind::Spot }, (0, 0), |_| {});
    let before: Vec<([f64; 3], [f64; 3])> =
        [cam, light].iter().map(|&l| (v3(&s.project, cid, l, "transform/position"), v3(&s.project, cid, l, "transform/poi"))).collect();
    s.execute("comp.settings", json!({"width": 1080, "height": 1920})).unwrap();
    for (i, l) in [cam, light].into_iter().enumerate() {
        let (pos, poi) = (v3(&s.project, cid, l, "transform/position"), v3(&s.project, cid, l, "transform/poi"));
        assert_ne!(pos, before[i].0, "the layer moved with the comp");
        for k in 0..3 {
            assert!((poi[k] - pos[k] - (before[i].1[k] - before[i].0[k])).abs() < 1e-9, "layer {i} axis {k}: POI - Position changed");
        }
    }
}

/// Layer Settings ▸ Make Comp Size: the anchor follows the solid's new size (all users, or only
/// this layer when it takes its own copy).
#[test]
fn solid_settings_scale_the_anchor() {
    let (mut s, cid) = session(1920, 1080);
    let sol = solid(&mut s, 1920, 1080);
    let centre = |l: &mut effectcraft_project::Layer| l.props.prop_mut("transform/anchor").unwrap().value = KV::Vec2([960.0, 540.0]);
    let a = add(&mut s, cid, "a", LayerSource::Solid { item: sol }, (1920, 1080), centre);
    let b = add(&mut s, cid, "b", LayerSource::Solid { item: sol }, (1920, 1080), centre);
    // Keys scale too, and the change is one undo step.
    s.execute("prop.addKey", json!({"layer": a.0, "path": "transform/anchor", "time": 1.0, "value": [960.0, 540.0]})).unwrap();
    s.execute("prop.addKey", json!({"layer": a.0, "path": "transform/anchor", "time": 2.0, "value": [480.0, 270.0]})).unwrap();
    let steps = s.history.undo.len();
    s.execute("layer.settings", json!({"layer": a.0, "width": 1080, "height": 1920})).unwrap();
    assert_eq!(s.history.undo.len(), steps + 1, "one undo step");
    let keys: Vec<[f64; 3]> =
        s.project.comp(cid).unwrap().layer(a).unwrap().props.prop("transform/anchor").unwrap().keys.iter().map(|k| k.value.as_vec3()).collect();
    assert_eq!(keys.iter().map(|k| [k[0], k[1]]).collect::<Vec<_>>(), [[540.0, 960.0], [270.0, 480.0]], "the keys scale");
    s.undo();
    assert_eq!(v3(&s.project, cid, b, "transform/anchor")[..2], [960.0, 540.0], "Undo restores every layer");
    s.redo();
    assert_eq!(v3(&s.project, cid, b, "transform/anchor")[..2], [540.0, 960.0]);
    assert_eq!(v3(&s.project, cid, b, "transform/anchor")[..2], [540.0, 960.0], "a second layer on the same solid follows");
    s.execute("layer.settings", json!({"layer": a.0, "width": 540, "height": 960, "affectAll": false})).unwrap();
    assert_eq!(v3(&s.project, cid, a, "transform/anchor")[..2], [270.0, 480.0], "this layer, on its own copy");
    assert_eq!(v3(&s.project, cid, b, "transform/anchor")[..2], [540.0, 960.0], "the other layer keeps its solid and its anchor");
}

/// Every alternative group of a `{…} | {…}` params doc is accepted.
#[test]
fn documented_params_of_every_alternative_pass() {
    let mut checked = 0;
    for spec in effectcraft_engine::commands::command_specs() {
        let doc = spec.params;
        if !doc.trim_start().starts_with('{') {
            continue;
        }
        // The top-level `{…}` groups of the doc, in order.
        let (mut depth, mut start, mut prev_end, mut groups) = (0i32, 0usize, 0usize, vec![]);
        for (i, c) in doc.char_indices() {
            match c {
                '{' | '[' | '(' => {
                    if depth == 0 && c == '{' {
                        start = i;
                    }
                    depth += 1;
                }
                '}' | ']' | ')' => {
                    depth -= 1;
                    if depth == 0 && c == '}' {
                        let alternative = groups.is_empty() || doc[prev_end..start].trim() == "|";
                        if alternative {
                            groups.push(&doc[start..=i]);
                            prev_end = i + 1;
                        }
                    }
                }
                _ => {}
            }
        }
        if groups.len() < 2 {
            continue;
        }
        for g in groups {
            let Some(keys) = effectcraft_engine::commands::accepted_params(g) else { continue };
            let params: serde_json::Map<String, serde_json::Value> = keys.into_iter().map(|k| (k, json!(null))).collect();
            effectcraft_engine::commands::check_params(spec, &serde_json::Value::Object(params)).unwrap_or_else(|e| panic!("{}: {e}", spec.id));
            checked += 1;
        }
    }
    assert!(checked >= 3, "the docs with alternatives were found ({checked})");
}

/// `text.setSelection {select: "all"}` is documented and works through the checked path.
#[test]
fn text_set_selection_select_all_passes_the_param_check() {
    let mut s = Session::default();
    s.execute("project.setup", json!({"name": "Master", "frameRate": 30, "duration": 10})).unwrap();
    let id = s.execute("clip.addTitle", json!({"time": 0.0, "duration": 3.0})).unwrap()["layer"].as_u64().unwrap();
    s.execute_checked("text.setSelection", json!({"layer": id, "select": "all"})).unwrap();
}

/// `mediaBrowser.go {path: ".."}` at a drive root stays on the root.
#[test]
fn media_browser_up_at_a_root_stays() {
    let mut s = Session::default();
    let root = std::env::temp_dir().ancestors().last().unwrap().to_string_lossy().to_string();
    s.execute("mediaBrowser.go", json!({"path": root})).unwrap();
    s.execute("mediaBrowser.go", json!({"path": ".."})).unwrap();
    assert_eq!(s.state.media_browser.folder.as_deref(), Some(root.as_str()));
}

fn runs_of(s: &Session, id: u64) -> Vec<(usize, String)> {
    let l = s.active_comp().unwrap().layer(LayerId(id)).unwrap().clone();
    let KV::Text(d) = &l.props.prop("text/sourceText").unwrap().value else { panic!("text") };
    d.runs().iter().map(|r| (r.len, r.style.style.clone())).collect()
}

/// A style picked in Properties with a caret in an open edit is the insertion style (the text is
/// untouched); once the edit has ended the same change applies to the whole title, and a later
/// text change keeps it, so an export has no mixed weights.
#[test]
fn a_properties_style_after_the_edit_ended_covers_the_whole_title() {
    let mut s = Session::default();
    s.execute("project.setup", json!({"name": "Master", "frameRate": 30, "duration": 10})).unwrap();
    let id = s.execute("clip.addTitle", json!({"time": 0.0, "duration": 3.0})).unwrap()["layer"].as_u64().unwrap();
    s.execute("layer.setText", json!({"layer": id, "text": "Hello world"})).unwrap();
    s.execute("text.edit", json!({"layer": id, "caret": 5})).unwrap();
    s.execute("layer.setText", json!({"layer": id, "range": [5, 5], "style": "Bold"})).unwrap();
    assert_eq!(runs_of(&s, id), [(11, "Regular".to_string())], "a caret only stages the insertion style");
    s.execute("text.endEdit", json!({})).unwrap();
    s.execute("layer.setText", json!({"layer": id, "style": "Bold"})).unwrap();
    assert_eq!(runs_of(&s, id), [(11, "Bold".to_string())]);
    s.execute("layer.setText", json!({"layer": id, "text": "Another title entirely"})).unwrap();
    assert_eq!(runs_of(&s, id), [(22, "Bold".to_string())], "every run is Bold");
}
