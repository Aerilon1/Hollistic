//! `comp.makeVersions`: 9:16 / 1:1 / 4:5 versions that
//! nest the master (an edit to a shared layer shows in all of them), keep their own place for the
//! layers given a role (Essential Properties of the nesting layer), refit full-frame solids, hold
//! linked, re-aimed copies of the master's lights, and go into the Render Queue in one action.

use std::sync::Arc;

use effectcraft_engine::Session;
use effectcraft_engine::raster::Image;
use effectcraft_engine::render::{Backend, EvalCtx, NoFootage, RenderOpts, Renderer};
use effectcraft_project::ItemId;
use effectcraft_time::Tick;
use serde_json::{Value, json};

fn session() -> Session {
    Session { expr: Some(Arc::new(effectcraft_expr::Expressions)), expr_check: Some(effectcraft_expr::check_syntax), ..Default::default() }
}

fn run(s: &mut Session, id: &str, p: Value) -> Value {
    s.execute(id, p).unwrap_or_else(|e| panic!("{id}: {e}"))
}

fn solid(s: &mut Session, name: &str, w: u32, h: u32, color: &str) -> u64 {
    run(s, "layer.newSolid", json!({"name": name, "width": w, "height": h, "color": color}))["layer"].as_u64().unwrap()
}

fn set(s: &mut Session, layer: u64, path: &str, v: Value) {
    run(s, "prop.set", json!({"layer": layer, "path": path, "value": v}));
}

/// A 160x90 master: a full-frame blue "BG", a red 10x10 "Box" (shared) at the centre and a green
/// 20x20 "Logo" at (30, 20). Returns (session, master, bg, box, logo).
fn master() -> (Session, ItemId, u64, u64, u64) {
    let mut s = session();
    run(&mut s, "comp.new", json!({"name": "Ad", "width": 160, "height": 90, "duration": 2, "frameRate": 30}));
    let m = s.active_comp_id().unwrap();
    let bg = solid(&mut s, "BG", 160, 90, "#0000ff");
    let bx = solid(&mut s, "Box", 10, 10, "#ff0000");
    let logo = solid(&mut s, "Logo", 20, 20, "#00ff00");
    set(&mut s, logo, "transform/position", json!([30.0, 20.0]));
    (s, m, bg, bx, logo)
}

fn render(s: &Session, comp: ItemId) -> Image {
    let mut r = Renderer::new(&s.project, &NoFootage, RenderOpts { backend: Backend::Cpu, motion_blur: false, ..Default::default() });
    r.expr = s.expr.as_deref();
    r.comp_frame_cpu(comp, Tick::from_seconds_f64(0.5))
}

fn px(i: &Image, x: u32, y: u32) -> [f32; 4] {
    i.data[(y * i.width + x) as usize]
}

/// Which of red / green / blue the pixel is.
fn hue(i: &Image, x: u32, y: u32) -> char {
    let p = px(i, x, y);
    if p[0] > 0.5 && p[1] < 0.3 && p[2] < 0.3 {
        'r'
    } else if p[1] > 0.5 && p[0] < 0.3 && p[2] < 0.3 {
        'g'
    } else if p[2] > 0.5 && p[0] < 0.3 && p[1] < 0.3 {
        'b'
    } else {
        '?'
    }
}

fn make(s: &mut Session, p: Value) -> Vec<(ItemId, String, u32, u32)> {
    let r = run(s, "comp.makeVersions", p);
    r["versions"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| {
            (
                ItemId(v["comp"].as_u64().unwrap()),
                v["aspect"].as_str().unwrap().to_string(),
                v["width"].as_u64().unwrap() as u32,
                v["height"].as_u64().unwrap() as u32,
            )
        })
        .collect()
}

fn find<'a>(v: &'a [(ItemId, String, u32, u32)], aspect: &str) -> &'a (ItemId, String, u32, u32) {
    v.iter().find(|x| x.1 == aspect).unwrap()
}

#[test]
fn three_versions_in_one_undo_step_and_the_master_renders_as_before() {
    let (mut s, m, bg, _, logo) = master();
    let before = render(&s, m);
    let info = run(&mut s, "comp.versionsInfo", json!({}));
    let role = |l: u64| info["layers"].as_array().unwrap().iter().find(|x| x["layer"] == json!(l)).unwrap()["role"].clone();
    assert_eq!(role(bg), json!("fill"), "a full-frame solid fills by default: {info}");
    assert_eq!(role(logo), json!("shared"));
    let steps = s.history.undo.len();
    let v = make(&mut s, json!({"layers": [{"layer": logo, "role": "fit"}, {"layer": bg, "role": "fill"}]}));
    assert_eq!(s.history.undo.len(), steps + 1, "one undo step");
    let sizes: Vec<_> = v.iter().map(|x| (x.1.as_str(), x.2, x.3)).collect();
    assert_eq!(sizes, vec![("9:16", 90, 160), ("1:1", 90, 90), ("4:5", 90, 112)]);
    assert_eq!(s.project.item(find(&v, "9:16").0).unwrap().name, "Ad 9x16");
    let after = render(&s, m);
    assert!(before.data == after.data, "the master renders exactly as before (sliders 0 / 0 / 100 %)");
    // Undo takes all of it back.
    run(&mut s, "edit.undo", json!({}));
    assert!(s.project.comp(v[0].0).is_none());
    assert!(s.project.comp(m).unwrap().essential.is_none());
}

#[test]
fn an_edit_to_a_shared_layer_shows_in_every_version() {
    let (mut s, _m, _, bx, _) = master();
    let v = make(&mut s, json!({}));
    // Moved in the master after the versions were made: (120, 45) of the master's frame.
    set(&mut s, bx, "transform/position", json!([120.0, 45.0]));
    for (id, aspect, w, h) in &v {
        let img = render(&s, *id);
        let (x, y) = (120.0 + (*w as f64 - 160.0) / 2.0, 45.0 + (*h as f64 - 90.0) / 2.0);
        if x >= 0.0 && x < *w as f64 {
            assert_eq!(hue(&img, x as u32, y as u32), 'r', "{aspect}: the shared box moved with the master");
        }
        let (cx, cy) = (w / 2, h / 2);
        assert_ne!(hue(&img, cx, cy), 'r', "{aspect}: the box left the centre");
    }
}

#[test]
fn an_override_keeps_its_own_place_in_each_version() {
    let (mut s, _m, bg, _, logo) = master();
    let v = make(&mut s, json!({"layers": [{"layer": logo, "role": "fit"}, {"layer": bg, "role": "fill"}]}));
    let mut spots = vec![];
    for (id, aspect, w, h) in &v {
        let img = render(&s, *id);
        // The logo's spot of the frame: (30 / 160, 20 / 90) of the version's size.
        let (x, y) = ((30.0 / 160.0 * *w as f64) as u32, (20.0 / 90.0 * *h as f64) as u32);
        assert_eq!(hue(&img, x, y), 'g', "{aspect}: the logo sits at its own spot ({x}, {y})");
        // Fit: 56.25 % of 20 px = 11 px wide, centred on its spot.
        assert_ne!(hue(&img, x + 8, y), 'g', "{aspect}: the logo is scaled to fit the version");
        spots.push((x, y));
    }
    assert_ne!(spots[0], spots[1], "each version has its own position");
    // The values are the nesting layer's Essential Properties: the user can change one version.
    let nine = find(&v, "9:16").0;
    let nest = s.project.comp(nine).unwrap().layers.iter().find(|l| l.switches.collapse).unwrap().id;
    let inst = run(&mut s, "essential.instance", json!({"comp": nine.0, "layer": nest.0}));
    assert!(inst.to_string().contains("Logo X"), "{inst}");
    run(&mut s, "essential.set", json!({"comp": nine.0, "layer": nest.0, "control": "Logo X", "value": 40.0}));
    let img = render(&s, nine);
    let (x, y) = ((30.0 / 160.0 * 90.0) as u32, (20.0 / 90.0 * 160.0) as u32);
    assert_ne!(hue(&img, x, y), 'g', "the 9:16 logo moved by its own override");
    let one = render(&s, find(&v, "1:1").0);
    assert_eq!(hue(&one, spots[1].0, spots[1].1), 'g', "the 1:1 version kept its place");
}

#[test]
fn a_full_frame_solid_fills_each_size() {
    let (mut s, _m, ..) = master();
    let v = make(&mut s, json!({}));
    for (id, aspect, w, h) in &v {
        let img = render(&s, *id);
        for (x, y) in [(0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1), (w / 2, 1), (1, h / 2)] {
            assert_eq!(hue(&img, x, y), 'b', "{aspect}: the background covers ({x}, {y})");
        }
    }
}

#[test]
fn a_lights_aim_stays_on_the_subject_in_9_16() {
    let mut s = session();
    run(&mut s, "comp.new", json!({"name": "Shot", "width": 160, "height": 90, "duration": 2, "frameRate": 30}));
    let m = s.active_comp_id().unwrap();
    let floor = solid(&mut s, "Floor", 400, 300, "#ffffff");
    run(&mut s, "layer.setSwitch", json!({"layers": [floor], "switch": "threeD", "value": true}));
    let light = run(&mut s, "layer.newLight", json!({"kind": "spot", "coneAngle": 40.0, "coneFeather": 0.0}))["layer"].as_u64().unwrap();
    // Aimed at the subject on the left of the frame.
    set(&mut s, light, "transform/position", json!([40.0, 45.0, -100.0]));
    set(&mut s, light, "transform/poi", json!([40.0, 45.0, 0.0]));
    let v = make(&mut s, json!({"ratios": ["9:16"]}));
    let (vid, _, w, h) = v[0].clone();
    assert_eq!((w, h), (90, 160));
    let (dx, dy) = ((w as f64 - 160.0) / 2.0, (h as f64 - 90.0) / 2.0);
    let c = s.project.comp(vid).unwrap();
    let copy = c.layers.iter().find(|l| l.is_light()).expect("the version has the light");
    let mut ctx = EvalCtx::new(&s.project, vid, c, Tick::from_seconds_f64(0.5));
    ctx.expr = s.expr.as_deref();
    let tr = copy.transform().unwrap();
    let pos = ctx.value(copy, tr.get("position").unwrap()).as_vec3();
    let poi = ctx.value(copy, tr.get("poi").unwrap()).as_vec3();
    assert!((pos[0] - (40.0 + dx)).abs() < 1e-6 && (pos[1] - (45.0 + dy)).abs() < 1e-6 && (pos[2] + 100.0).abs() < 1e-6, "{pos:?}");
    assert!((poi[0] - (40.0 + dx)).abs() < 1e-6 && (poi[1] - (45.0 + dy)).abs() < 1e-6, "{poi:?}");
    // Rendered: the pool of light is on the subject's spot, not on the frame's other side.
    let lum = |i: &Image, x: f64, y: f64| {
        let p = px(i, x as u32, y as u32);
        p[0] + p[1] + p[2]
    };
    let mi = render(&s, m);
    assert!(lum(&mi, 40.0, 45.0) > lum(&mi, 120.0, 45.0) + 0.3, "the master is lit on the left");
    let vi = render(&s, vid);
    assert!(lum(&vi, 40.0 + dx, 45.0 + dy) > lum(&vi, 120.0 + dx, 45.0 + dy) + 0.3, "the 9:16 version is lit on the subject");
    // A later change to the master's light follows (the copy is linked).
    set(&mut s, light, "transform/poi", json!([60.0, 45.0, 0.0]));
    let c = s.project.comp(vid).unwrap();
    let copy = c.layers.iter().find(|l| l.is_light()).unwrap();
    let mut ctx = EvalCtx::new(&s.project, vid, c, Tick::from_seconds_f64(0.5));
    ctx.expr = s.expr.as_deref();
    let poi = ctx.value(copy, copy.transform().unwrap().get("poi").unwrap()).as_vec3();
    assert!((poi[0] - (60.0 + dx)).abs() < 1e-6, "{poi:?}");
}

#[test]
fn refusals_leave_the_project_alone() {
    let (mut s, m, _, _, logo) = master();
    // A Position expression of the user's own can't take the offset.
    run(&mut s, "prop.setExpression", json!({"layer": logo, "path": "transform/position", "expression": "[30, 20]"}));
    let before = s.project.clone();
    let e = s.execute("comp.makeVersions", json!({"layers": [{"layer": logo, "role": "fit"}]})).unwrap_err().to_string();
    assert!(e.contains("expression"), "{e}");
    assert!(Arc::ptr_eq(&before, &s.project), "nothing changed");
    // Every version exists: nothing to make.
    let ok = make(&mut s, json!({}));
    assert_eq!(ok.len(), 3);
    let e = s.execute("comp.makeVersions", json!({"comp": m.0})).unwrap_err().to_string();
    assert!(e.contains("nothing to make"), "{e}");
}

#[test]
fn a_later_version_reuses_the_masters_controls() {
    let (mut s, m, bg, _, logo) = master();
    let roles = json!([{"layer": logo, "role": "fit"}, {"layer": bg, "role": "fill"}]);
    make(&mut s, json!({"ratios": ["9:16"], "layers": roles}));
    let sliders = |s: &Session| {
        let c = s.project.comp(m).unwrap();
        c.layers.iter().find(|l| l.name == "Version Controls").unwrap().effects().unwrap().groups().count()
    };
    assert_eq!(sliders(&s), 6, "X, Y and Scale for the logo and the background");
    let v = make(&mut s, json!({"ratios": ["1:1"], "layers": roles}));
    assert_eq!(sliders(&s), 6, "the second run reads the same sliders");
    let (id, _, w, h) = v[0].clone();
    let img = render(&s, id);
    let (x, y) = ((30.0 / 160.0 * w as f64) as u32, (20.0 / 90.0 * h as f64) as u32);
    assert_eq!(hue(&img, x, y), 'g', "the 1:1 logo sits at its own spot");
    assert_eq!(hue(&img, 0, 0), 'b');
}

/// A lit 3D master with a spot light aimed at (40, 45), and its 9:16 version.
fn lit_master() -> (Session, ItemId, u64, ItemId) {
    let mut s = session();
    run(&mut s, "comp.new", json!({"name": "Shot", "width": 160, "height": 90, "duration": 2, "frameRate": 30}));
    let m = s.active_comp_id().unwrap();
    let floor = solid(&mut s, "Floor", 400, 300, "#ffffff");
    run(&mut s, "layer.setSwitch", json!({"layers": [floor], "switch": "threeD", "value": true}));
    let light = run(&mut s, "layer.newLight", json!({"kind": "spot", "name": "Light 1"}))["layer"].as_u64().unwrap();
    set(&mut s, light, "transform/position", json!([40.0, 45.0, -100.0]));
    set(&mut s, light, "transform/poi", json!([40.0, 45.0, 0.0]));
    let v = make(&mut s, json!({"ratios": ["9:16"]}));
    (s, m, light, v[0].0)
}

fn copy_poi(s: &Session, vid: ItemId) -> ([f64; 3], String) {
    let c = s.project.comp(vid).unwrap();
    let copy = c.layers.iter().find(|l| l.is_light()).unwrap();
    let mut ctx = EvalCtx::new(&s.project, vid, c, Tick::from_seconds_f64(0.5));
    ctx.expr = s.expr.as_deref();
    (ctx.value(copy, copy.transform().unwrap().get("poi").unwrap()).as_vec3(), copy.name.clone())
}

#[test]
fn the_links_follow_a_renamed_master_and_light() {
    let (mut s, m, light, vid) = lit_master();
    let dx = (90.0 - 160.0) / 2.0;
    run(&mut s, "project.rename", json!({"item": m.0, "name": "Shot Final"}));
    run(&mut s, "layer.rename", json!({"comp": m.0, "layer": light, "name": "Key"}));
    // A change to the master's light after both renames still reaches the version.
    set(&mut s, light, "transform/poi", json!([60.0, 45.0, 0.0]));
    let (poi, name) = copy_poi(&s, vid);
    assert!((poi[0] - (60.0 + dx)).abs() < 1e-6, "the renamed light's copy follows it: {poi:?}");
    assert_eq!(name, "Key", "the copy takes the light's new name");
    // Undo takes the rename and the rewritten links back together.
    run(&mut s, "edit.undo", json!({}));
    run(&mut s, "edit.undo", json!({}));
    let (poi, name) = copy_poi(&s, vid);
    assert_eq!(name, "Light 1");
    assert!((poi[0] - (40.0 + dx)).abs() < 1e-6, "{poi:?}");
}

#[test]
fn a_rig_name_that_isnt_unique_is_refused() {
    let mut s = session();
    run(&mut s, "comp.new", json!({"name": "Shot", "width": 160, "height": 90, "duration": 2, "frameRate": 30}));
    let floor = solid(&mut s, "Floor", 400, 300, "#ffffff");
    run(&mut s, "layer.setSwitch", json!({"layers": [floor], "switch": "threeD", "value": true}));
    run(&mut s, "layer.newLight", json!({"kind": "spot", "name": "Light 1"}));
    let other = run(&mut s, "layer.newLight", json!({"kind": "point", "name": "Fill"}))["layer"].as_u64().unwrap();
    run(&mut s, "layer.rename", json!({"layer": other, "name": "Light 1"}));
    let c = s.project.comp(s.active_comp_id().unwrap()).unwrap();
    assert_eq!(c.layers.iter().filter(|l| l.name == "Light 1").count(), 2);
    let before = s.project.clone();
    let e = s.execute("comp.makeVersions", json!({"ratios": ["9:16"]})).unwrap_err().to_string();
    assert!(e.contains("Light 1"), "{e}");
    assert!(Arc::ptr_eq(&before, &s.project), "nothing changed");
}

#[test]
fn a_layer_under_an_overridden_parent_is_placed_once() {
    let (mut s, _m, bg, _, logo) = master();
    run(&mut s, "layer.setParent", json!({"layers": [logo], "parent": bg, "compensate": true}));
    let v = make(&mut s, json!({"layers": [{"layer": logo, "role": "fit"}, {"layer": bg, "role": "fill"}]}));
    for (id, aspect, w, h) in &v {
        let img = render(&s, *id);
        let k = (*w as f64 / 160.0).min(*h as f64 / 90.0);
        let (x, y) = (30.0 / 160.0 * *w as f64, 20.0 / 90.0 * *h as f64);
        assert_eq!(hue(&img, x as u32, y as u32), 'g', "{aspect}: the logo sits at its own spot ({x}, {y})");
        // Fit: 20 px × k wide (not the background's fill scale on top of it).
        let half = 10.0 * k;
        assert_eq!(hue(&img, (x + half - 1.5) as u32, y as u32), 'g', "{aspect}: the logo's right edge is inside");
        assert_ne!(hue(&img, (x + half + 1.5) as u32, y as u32), 'g', "{aspect}: the logo isn't scaled twice");
    }
}

/// The 9:16 version's copies of the master's lights, by name.
fn copies(s: &Session, vid: ItemId) -> Vec<String> {
    s.project.comp(vid).unwrap().layers.iter().filter(|l| l.is_light()).map(|l| l.name.clone()).collect()
}

#[test]
fn a_light_added_or_deleted_after_make_versions_reaches_the_versions() {
    let (mut s, m, _light, vid) = lit_master();
    assert_eq!(copies(&s, vid), ["Light 1"]);
    let fill = run(&mut s, "layer.newLight", json!({"comp": m.0, "kind": "point", "name": "Fill"}))["layer"].as_u64().unwrap();
    set(&mut s, fill, "transform/position", json!([100.0, 20.0, -50.0]));
    assert_eq!(copies(&s, vid).len(), 2, "the new light has a linked copy: {:?}", copies(&s, vid));
    let c = s.project.comp(vid).unwrap();
    assert!(c.layers.iter().last().unwrap().switches.collapse, "the nesting layer stays last");
    let copy = c.layers.iter().find(|l| l.name == "Fill").unwrap();
    let dx = (90.0 - 160.0) / 2.0;
    let mut ctx = EvalCtx::new(&s.project, vid, c, Tick::from_seconds_f64(0.5));
    ctx.expr = s.expr.as_deref();
    let pos = ctx.value(copy, copy.transform().unwrap().get("position").unwrap()).as_vec3();
    assert!((pos[0] - (100.0 + dx)).abs() < 1e-6, "the copy is in the version's frame: {pos:?}");
    run(&mut s, "edit.clear", json!({"layers": [fill]}));
    assert_eq!(copies(&s, vid), ["Light 1"], "the deleted light's copy is gone");
    run(&mut s, "edit.undo", json!({}));
    assert_eq!(copies(&s, vid).len(), 2, "undo brings the light and its copy back");
    run(&mut s, "edit.undo", json!({}));
    run(&mut s, "edit.undo", json!({}));
    assert_eq!(copies(&s, vid), ["Light 1"], "undoing the add takes the copy away with it");
}

fn logo_spot_is_green(s: &Session, v: &[(ItemId, String, u32, u32)], what: &str) {
    let (id, _, w, h) = find(v, "9:16").clone();
    let img = render(s, id);
    let (x, y) = ((30.0 / 160.0 * w as f64) as u32, (20.0 / 90.0 * h as f64) as u32);
    assert_eq!(hue(&img, x, y), 'g', "{what}: the 9:16 logo stays at its own spot ({x}, {y})");
}

#[test]
fn a_renamed_controls_null_or_slider_keeps_the_overrides() {
    let (mut s, m, bg, _, logo) = master();
    let roles = json!([{"layer": logo, "role": "fit"}, {"layer": bg, "role": "fill"}]);
    let v = make(&mut s, json!({"ratios": ["9:16"], "layers": roles}));
    logo_spot_is_green(&s, &v, "before");
    let null = s.project.comp(m).unwrap().layer_by_name("Version Controls").unwrap().id;
    let nid = null.0;
    run(&mut s, "layer.rename", json!({"comp": m.0, "layer": nid, "name": "Ad Controls"}));
    logo_spot_is_green(&s, &v, "null renamed");
    let uid = s.project.comp(m).unwrap().layer(null).unwrap().effects().unwrap().groups().find(|g| g.name == "Logo X").unwrap().uid;
    run(&mut s, "prop.renameGroup", json!({"comp": m.0, "layer": nid, "prop": uid, "name": "Logo Left"}));
    logo_spot_is_green(&s, &v, "slider renamed");
    // Making versions again reuses the renamed null and its sliders.
    make(&mut s, json!({"ratios": ["1:1"], "layers": roles}));
    let c = s.project.comp(m).unwrap();
    assert!(c.layer_by_name("Version Controls").is_none(), "no second controls null");
    assert_eq!(c.layer(null).unwrap().effects().unwrap().groups().count(), 6, "the same sliders");
    // Undo takes the slider rename (and the rewritten expressions) back with it.
    run(&mut s, "edit.undo", json!({}));
    run(&mut s, "edit.undo", json!({}));
    logo_spot_is_green(&s, &v, "after undo");
}

/// The expression on a layer's property, if any.
fn expr_of(s: &Session, comp: ItemId, layer: u64, path: &str) -> Option<String> {
    let c = s.project.comp(comp).unwrap();
    let l = c.layers.iter().find(|l| l.id.0 == layer).unwrap();
    let (group, id) = path.split_once('/').unwrap();
    l.props.sub(group).and_then(|g| g.get(id)).and_then(|p| p.expr.as_ref()).map(|e| e.text.clone())
}

#[test]
fn a_users_own_null_expression_isnt_taken_for_a_version_one() {
    let (mut s, m, bg, bx, logo) = master();
    let ctrl = run(&mut s, "layer.newNull", json!({"name": "Ctrl"}))["layer"].as_u64().unwrap();
    let own = "value * thisComp.layer(\"Ctrl\").effect(\"Fade\")(\"Slider\") / 100";
    run(&mut s, "prop.setExpression", json!({"layer": bx, "path": "transform/opacity", "expression": own}));
    let mine = "value + thisComp.layer(\"Ctrl\").effect(\"Drift\")(\"Slider\")";
    run(&mut s, "prop.setExpression", json!({"layer": logo, "path": "transform/position", "expression": mine}));
    // The logo's Position expression is the user's: refused, not overwritten.
    let e = s.execute("comp.makeVersions", json!({"layers": [{"layer": logo, "role": "fit"}]})).unwrap_err().to_string();
    assert!(e.contains("expression"), "{e}");
    // The sliders go on a null of Make Versions' own, not on the user's.
    make(&mut s, json!({"ratios": ["9:16"], "layers": [{"layer": bg, "role": "fill"}]}));
    let c = s.project.comp(m).unwrap();
    assert!(c.layer_by_name("Version Controls").is_some(), "a controls null of its own");
    assert_eq!(c.layers.iter().find(|l| l.id.0 == ctrl).unwrap().effects().map(|e| e.groups().count()).unwrap_or(0), 0, "the user's null is untouched");
    // Renaming the user's null leaves the user's expressions as typed.
    run(&mut s, "layer.rename", json!({"comp": m.0, "layer": ctrl, "name": "Rig"}));
    assert_eq!(expr_of(&s, m, bx, "transform/opacity").as_deref(), Some(own));
    assert_eq!(expr_of(&s, m, logo, "transform/position").as_deref(), Some(mine));
}

/// The 9:16 version's copy of the master's layer `name` (by its links).
fn copy_linking(s: &Session, vid: ItemId, name: &str) -> Vec<String> {
    let at = format!("comp(\"Shot\").layer({name:?})(");
    let c = s.project.comp(vid).unwrap();
    c.layers
        .iter()
        .filter(|l| l.transform().and_then(|t| t.get("position")).and_then(|p| p.expr.as_ref()).is_some_and(|e| e.text.starts_with(&at)))
        .map(|l| l.name.clone())
        .collect()
}

#[test]
fn a_renamed_copy_still_follows_the_masters_rig() {
    let (mut s, m, light, vid) = lit_master();
    let copy = s.project.comp(vid).unwrap().layers.iter().find(|l| l.is_light()).unwrap().id.0;
    run(&mut s, "layer.rename", json!({"comp": vid.0, "layer": copy, "name": "Key (9:16)"}));
    // A new light elsewhere in the rig doesn't duplicate the renamed copy.
    run(&mut s, "layer.newLight", json!({"comp": m.0, "kind": "point", "name": "Fill"}));
    assert_eq!(copy_linking(&s, vid, "Light 1"), ["Key (9:16)"]);
    assert_eq!(copy_linking(&s, vid, "Fill").len(), 1);
    // Deleting the master's light takes the renamed copy away too.
    run(&mut s, "edit.clear", json!({"comp": m.0, "layers": [light]}));
    assert!(copy_linking(&s, vid, "Light 1").is_empty(), "no stale copy");
    assert_eq!(s.project.comp(vid).unwrap().layers.iter().filter(|l| l.is_light()).count(), 1);
}

/// The layer the version's topmost camera links to, if it is a linked copy.
fn top_camera_links(s: &Session, vid: ItemId) -> Option<String> {
    let c = s.project.comp(vid).unwrap();
    let cam = c.layers.iter().find(|l| l.is_camera())?;
    cam.transform()?.get("position")?.expr.as_ref().map(|e| e.text.clone())
}

#[test]
fn a_camera_added_to_the_master_is_the_versions_camera() {
    let (mut s, m, _, vid) = lit_master();
    // The 3D master has no camera: the version has the default one, unlinked.
    assert_eq!(top_camera_links(&s, vid), None);
    let a = run(&mut s, "layer.newCamera", json!({"comp": m.0, "name": "Cam A", "type": "oneNode"}))["layer"].as_u64().unwrap();
    assert!(top_camera_links(&s, vid).is_some_and(|t| t.contains("\"Cam A\"")), "{:?}", top_camera_links(&s, vid));
    // A second camera above the first in the master is the master's camera, and the version's.
    run(&mut s, "layer.newCamera", json!({"comp": m.0, "name": "Cam B", "type": "oneNode"}));
    let c = s.project.comp(m).unwrap();
    let top = c.layers.iter().find(|l| l.is_camera()).unwrap().name.clone();
    assert!(top_camera_links(&s, vid).is_some_and(|t| t.contains(&format!("{top:?}"))), "{top}: {:?}", top_camera_links(&s, vid));
    let _ = a;
}

#[test]
fn a_light_parented_or_unparented_after_make_versions_keeps_its_place() {
    let (mut s, m, light, vid) = lit_master();
    let (dx, dy) = ((90.0 - 160.0) / 2.0, (160.0 - 90.0) / 2.0);
    let world = |s: &Session| {
        let c = s.project.comp(vid).unwrap();
        let copy = c.layers.iter().find(|l| l.is_light()).unwrap();
        let mut ctx = EvalCtx::new(&s.project, vid, c, Tick::from_seconds_f64(0.5));
        ctx.expr = s.expr.as_deref();
        let mut p = ctx.value(copy, copy.transform().unwrap().get("position").unwrap()).as_vec3();
        // Its parent's copy carries it (a null at (px, py) with no rotation or scale).
        if let Some(parent) = copy.parent.and_then(|id| c.layer(id)) {
            let q = ctx.value(parent, parent.transform().unwrap().get("position").unwrap()).as_vec3();
            let a = ctx.value(parent, parent.transform().unwrap().get("anchor").unwrap()).as_vec3();
            p = [p[0] + q[0] - a[0], p[1] + q[1] - a[1], p[2] + q[2] - a[2]];
        }
        (p, copy.parent.is_some(), c.layers.iter().filter(|l| l.parent.is_some_and(|p| c.layer(p).is_none())).count())
    };
    let dolly = run(&mut s, "layer.newNull", json!({"comp": m.0, "name": "Dolly"}))["layer"].as_u64().unwrap();
    set(&mut s, dolly, "transform/position", json!([10.0, 5.0]));
    run(&mut s, "layer.setParent", json!({"comp": m.0, "layers": [light], "parent": dolly, "compensate": true}));
    let (p, parented, dangling) = world(&s);
    assert!(parented, "the copy hangs under the null's copy");
    assert!((p[0] - (40.0 + dx)).abs() < 1e-6 && (p[1] - (45.0 + dy)).abs() < 1e-6, "the copy stays at its place in the version: {p:?}");
    assert_eq!(dangling, 0);
    run(&mut s, "edit.clear", json!({"comp": m.0, "layers": [dolly]}));
    let (p, parented, dangling) = world(&s);
    assert!(!parented && dangling == 0, "the null's copy is gone and nothing points at it");
    // The master's light is a root layer again: its copy is its Position moved to the version's frame.
    let mc = s.project.comp(m).unwrap();
    let ml = mc.layers.iter().find(|l| l.id.0 == light).unwrap();
    assert!(ml.parent.is_none());
    let mut ctx = EvalCtx::new(&s.project, m, mc, Tick::from_seconds_f64(0.5));
    ctx.expr = s.expr.as_deref();
    let q = ctx.value(ml, ml.transform().unwrap().get("position").unwrap()).as_vec3();
    assert!((p[0] - (q[0] + dx)).abs() < 1e-6 && (p[1] - (q[1] + dy)).abs() < 1e-6, "the copy keeps the light's place in the version: {p:?} vs {q:?}");
}

/// A comp of the user's own nesting `master` collapsed at 90x90.
fn users_square(s: &mut Session, master: ItemId) -> ItemId {
    run(s, "comp.new", json!({"name": "Mine", "width": 90, "height": 90, "duration": 2, "frameRate": 30}));
    let mine = s.active_comp_id().unwrap();
    let l = run(s, "layer.addItem", json!({"comp": mine.0, "item": master.0, "time": 0.0}))["layer"].as_u64().unwrap();
    run(s, "layer.setSwitch", json!({"comp": mine.0, "layers": [l], "switch": "collapse", "value": true}));
    mine
}

#[test]
fn a_users_own_comp_nesting_the_master_isnt_a_version_and_gets_no_light() {
    let (mut s, m, ..) = lit_master();
    let v = s.project.comps().map(|(id, _)| *id).filter(|id| *id != m).collect::<Vec<_>>();
    let mine = users_square(&mut s, m);
    let versions = effectcraft_comp_tools::versions::versions_of(&s.project, m);
    assert_eq!(versions, v, "only Make Versions' comp is a version");
    assert_eq!(effectcraft_comp_tools::versions::master_of(&s.project, mine), None);
    assert!(effectcraft_comp_tools::versions::master_of(&s.project, v[0]).is_some());
    run(&mut s, "layer.newLight", json!({"comp": m.0, "kind": "point", "name": "Fill"}));
    assert!(copies(&s, mine).is_empty(), "no light copy in the user's comp: {:?}", copies(&s, mine));
    assert_eq!(copies(&s, v[0]).len(), 2, "the real version still gets it");
}

#[test]
fn an_unmarked_old_version_with_a_linked_copy_still_counts() {
    let (mut s, m, _, vid) = lit_master();
    // A version made before the mark: the nesting layer has no comment.
    let vc = Arc::make_mut(&mut s.project).comp_mut(vid).unwrap();
    for l in vc.layers.iter_mut_where(|l| l.switches.collapse) {
        l.comment.clear();
    }
    assert_eq!(effectcraft_comp_tools::versions::versions_of(&s.project, m), [vid]);
    assert_eq!(effectcraft_comp_tools::versions::master_of(&s.project, vid), Some(m));
    run(&mut s, "layer.newLight", json!({"comp": m.0, "kind": "point", "name": "Fill"}));
    assert_eq!(copies(&s, vid).len(), 2);
}

/// The layer the version's Environment light copy names as its Source.
fn env_source(s: &Session, vid: ItemId) -> Option<u64> {
    let c = s.project.comp(vid).unwrap();
    let mut out = None;
    for l in c.layers.iter().filter(|l| l.is_light()) {
        l.props.walk("", &mut |_, p| {
            if let effectcraft_project::Value::Layer(Some(id)) = p.value {
                out = Some(id);
            }
        });
    }
    out
}

fn copy_of_named(s: &Session, vid: ItemId, name: &str) -> Option<u64> {
    let at = format!("comp(\"Env\").layer({name:?})(");
    s.project
        .comp(vid)?
        .layers
        .iter()
        .find(|l| l.transform().and_then(|t| t.get("position")).and_then(|p| p.expr.as_ref()).is_some_and(|e| e.text.starts_with(&at)))
        .map(|l| l.id.0)
}

#[test]
fn an_environment_lights_source_follows_the_master() {
    let mut s = session();
    run(&mut s, "comp.new", json!({"name": "Env", "width": 160, "height": 90, "duration": 2, "frameRate": 30}));
    let m = s.active_comp_id().unwrap();
    solid(&mut s, "BG", 160, 90, "#0000ff");
    let a = solid(&mut s, "Sky A", 100, 50, "#ffffff");
    let b = solid(&mut s, "Sky B", 100, 50, "#888888");
    // Environment Layers as an older build set them (the switch's command is gone).
    for l in [a, b] {
        let l = std::sync::Arc::make_mut(&mut s.project).comp_mut(m).unwrap().layer_mut(effectcraft_project::LayerId(l)).unwrap();
        l.environment = true;
        l.switches.three_d = true;
    }
    let light = run(&mut s, "layer.newLight", json!({"kind": "environment", "name": "Env Light"}))["layer"].as_u64().unwrap();
    set(&mut s, light, "lightOptions/source", json!(a));
    let v = make(&mut s, json!({"ratios": ["9:16"]}));
    let vid = v[0].0;
    let (ca, cb) = (copy_of_named(&s, vid, "Sky A"), copy_of_named(&s, vid, "Sky B"));
    assert!(ca.is_some() && cb.is_some());
    assert_eq!(env_source(&s, vid), ca, "made with A");
    set(&mut s, light, "lightOptions/source", json!(b));
    assert_eq!(env_source(&s, vid), cb, "the Source follows the master to B");
    set(&mut s, light, "lightOptions/source", json!(a));
    run(&mut s, "layer.newNull", json!({"comp": m.0, "name": "Rig"}));
    let rig = s.project.comp(m).unwrap().layers.iter().find(|l| l.name == "Rig").unwrap().id.0;
    run(&mut s, "layer.setParent", json!({"comp": m.0, "layers": [a], "parent": rig}));
    let new_a = copy_of_named(&s, vid, "Sky A");
    assert!(new_a.is_some() && new_a != ca, "the moved layer's copy is made again");
    assert_eq!(env_source(&s, vid), new_a, "the light copy names the new copy, not the removed one");
    // Undo takes the rebuilt copy and the re-pointed Source back together.
    run(&mut s, "edit.undo", json!({}));
    assert_eq!(copy_of_named(&s, vid, "Sky A"), ca);
    assert_eq!(env_source(&s, vid), ca, "after undo the light copy names A's first copy again");
}

#[test]
fn a_users_own_essential_override_doesnt_make_their_comp_a_version() {
    // Only a Versions control's override counts for an unmarked version.
    let (mut s, m, ..) = lit_master();
    let v = s.project.comps().map(|(id, _)| *id).filter(|id| *id != m).collect::<Vec<_>>();
    let floor = s.project.comp(m).unwrap().layers.iter().find(|l| l.name == "Floor").unwrap().id.0;
    let ctl = run(&mut s, "essential.addProperty", json!({"comp": m.0, "layer": floor, "path": "transform/opacity"}))["controls"][0].as_u64().unwrap();
    let mine = users_square(&mut s, m);
    let nest = s.project.comp(mine).unwrap().layers.iter().find(|l| l.switches.collapse).unwrap().id.0;
    run(&mut s, "essential.set", json!({"comp": mine.0, "layer": nest, "control": ctl, "value": 50.0}));
    assert!(!effectcraft_project::essential::overridden(s.project.comp(mine).unwrap().layers.iter().find(|l| l.id.0 == nest).unwrap()).is_empty());
    assert_eq!(effectcraft_comp_tools::versions::versions_of(&s.project, m), v, "the user's comp isn't a version");
    assert_eq!(effectcraft_comp_tools::versions::master_of(&s.project, mine), None);
    run(&mut s, "layer.newLight", json!({"comp": m.0, "kind": "point", "name": "Fill"}));
    assert!(copies(&s, mine).is_empty(), "no light copy in the user's comp: {:?}", copies(&s, mine));
}
