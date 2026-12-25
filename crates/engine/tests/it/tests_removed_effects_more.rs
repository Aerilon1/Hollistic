//! Hollistic removed some effects (AI Depth Map, AI Depth Blur, AI Depth Reveal, Vapor Trail,
//! Jolt, Flow Retime, Puppet). A project saved by an older build can still hold their ids: it must open and render a
//! frame (an unknown effect draws nothing; Flow Retime's engine stays for Fill frames, so an old
//! instance still renders).
//!
//! The load test for any effect id this build doesn't know. The
//! project opens, the layer draws exactly as without the effect, and saving again keeps the
//! unknown effect (its id and its saved values), so a newer or older build still finds it.

use effectcraft_engine::Session;
use effectcraft_engine::time::Tick;
use serde_json::json;

/// The effect ids Hollistic no longer has.
const REMOVED: [&str; 7] =
    ["ec.ai.depth", "ec.ai.depthBlur", "ec.ai.depthReveal", "ec.sim.vaportrail", "ec.distort.jolt", "ec.time.flowRetime", "ec.distort.puppet"];

/// A project whose only layer holds effect `id` (a Gaussian Blur group saved under that id, with
/// its Blurriness at 7) opens, renders and saves again. Returns (the pixels, the plain layer's
/// pixels, the file saved again).
fn open_render_resave(dir: &std::path::Path, id: &str) -> (Vec<u8>, Vec<u8>, String) {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "Removed", "width": 32, "height": 18, "frameRate": 10, "duration": 1})).unwrap();
    s.execute("layer.newSolid", json!({"name": "S", "color": "#808080", "width": 24, "height": 12})).unwrap();
    let cid = s.active_comp_id().unwrap();
    let (_, _, plain) = s.render_rgba8(cid, Tick::ZERO, 64).unwrap();
    s.execute("effect.apply", json!({"effect": "ec.blur.gaussian"})).unwrap();
    let layer = s.project.comp(cid).unwrap().layers[0].id.0;
    s.execute("prop.set", json!({"layer": layer, "path": "effects/#1/blurriness", "value": 7})).unwrap();
    let base = dir.join("base.ecproj");
    s.execute("file.save", json!({"path": base.to_string_lossy()})).unwrap();
    let text = std::fs::read_to_string(&base).unwrap();
    assert!(text.contains("\"ec.blur.gaussian\""), "the saved project names the effect");
    // The same project with the blur's id swapped for `id`.
    let path = dir.join(format!("{}.ecproj", id.replace('.', "_")));
    std::fs::write(&path, text.replace("\"ec.blur.gaussian\"", &format!("\"{id}\""))).unwrap();
    let mut o = Session::default();
    o.execute("file.open", json!({"path": path.to_string_lossy()})).unwrap_or_else(|e| panic!("{id}: the project doesn't open: {e}"));
    let cid = o.active_comp_id().or_else(|| o.project.comps().next().map(|(c, _)| *c)).unwrap_or_else(|| panic!("{id}: no comp"));
    let (w, h, px) = o.render_rgba8(cid, Tick::ZERO, 64).unwrap_or_else(|e| panic!("{id}: the frame doesn't render: {e}"));
    assert_eq!((w, h, px.len()), (32, 18, 32 * 18 * 4), "{id}");
    let again = dir.join(format!("{}-again.ecproj", id.replace('.', "_")));
    o.execute("file.saveAs", json!({"path": again.to_string_lossy()})).unwrap_or_else(|e| panic!("{id}: the project doesn't save again: {e}"));
    (px, plain, std::fs::read_to_string(&again).unwrap())
}

#[test]
fn a_project_holding_a_removed_effect_opens_and_renders() {
    let dir = std::env::temp_dir().join(format!("hollistic-removed-effects-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    // And every effect §9 deleted (Obsolete, Immersive Video, 3D Channel, OCIO, …).
    for id in REMOVED.into_iter().chain(effectcraft_engine::effects::curation::REMOVED.iter().copied()) {
        assert!(effectcraft_engine::effects::registry().iter().all(|s| s.id != id), "{id} is out of the registry");
        assert!(effectcraft_engine::effects::lookup(id).is_none(), "{id} can't be applied");
        let mut s = Session::default();
        s.execute("comp.new", json!({"name": "C", "width": 8, "height": 8, "frameRate": 10, "duration": 1})).unwrap();
        s.execute("layer.newSolid", json!({"name": "S", "color": "#808080", "width": 8, "height": 8})).unwrap();
        assert!(s.execute("effect.apply", json!({"effect": id})).is_err(), "{id}: effect.apply refuses it");
        let (px, _, again) = open_render_resave(&dir, id);
        // The solid still shows (the unknown effect draws nothing).
        assert!(px.chunks(4).any(|p| p[3] > 0), "{id}: the layer is drawn");
        assert!(again.contains(&format!("\"{id}\"")), "{id}: saving again keeps the effect");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// §1.3's load test: an effect id no build ever had draws nothing (the layer looks exactly as
/// without it) and survives a save with its values.
#[test]
fn an_unknown_effect_draws_nothing_and_survives_a_save() {
    let dir = std::env::temp_dir().join(format!("hollistic-unknown-effect-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let id = "ec.test.notInThisBuild";
    assert!(effectcraft_engine::effects::find(id).is_none());
    let (px, plain, again) = open_render_resave(&dir, id);
    assert_eq!(px, plain, "the unknown effect draws nothing");
    assert!(again.contains(&format!("\"{id}\"")), "saving again keeps the unknown effect");
    assert!(again.contains("\"blurriness\""), "and its saved values");
    let _ = std::fs::remove_dir_all(&dir);
}

/// lite 12b: the 3D Channel effects' code and the Cryptomatte picker are gone. A project holding a
/// Cryptomatte with a Selection (a text parameter) opens, draws the layer as without it and keeps
/// the effect and its Selection when saved again.
#[test]
fn a_cryptomatte_with_a_selection_opens_and_survives_a_save() {
    /// Rename the property `from` to `to` and give it a text value, wherever it is.
    fn to_text(v: &mut serde_json::Value, from: &str, to: &str, text: &str) -> usize {
        match v {
            serde_json::Value::Object(m) => {
                let mut n = 0;
                if m.values().any(|x| x.as_str() == Some(from)) {
                    for x in m.values_mut().filter(|x| x.as_str() == Some(from)) {
                        *x = json!(to);
                    }
                    if m.get("value").is_some_and(|x| x.get("t").is_some()) {
                        m.insert("value".into(), json!({"t": "Str", "v": text}));
                    }
                    n += 1;
                }
                n + m.values_mut().map(|x| to_text(x, from, to, text)).sum::<usize>()
            }
            serde_json::Value::Array(a) => a.iter_mut().map(|x| to_text(x, from, to, text)).sum(),
            _ => 0,
        }
    }
    let dir = std::env::temp_dir().join(format!("hollistic-cryptomatte-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (_, plain, base) = open_render_resave(&dir, "ec.blur.gaussian");
    let mut doc: serde_json::Value = serde_json::from_str(&base).unwrap();
    let selection = r#"bunny, "Green, Glossy", <0a1b2c3d>"#;
    assert!(to_text(&mut doc, "blurriness", "selection", selection) > 0, "the blur's property was found");
    let text = doc.to_string().replace("\"ec.blur.gaussian\"", "\"ec.3d.cryptomatte\"");
    let path = dir.join("cryptomatte.ecproj");
    std::fs::write(&path, text).unwrap();
    let mut s = Session::default();
    s.execute("file.open", json!({"path": path.to_string_lossy()})).expect("the project opens");
    let cid = s.active_comp_id().or_else(|| s.project.comps().next().map(|(c, _)| *c)).expect("a comp");
    let (_, _, px) = s.render_rgba8(cid, Tick::ZERO, 64).expect("the frame renders");
    assert_eq!(px, plain, "the removed effect draws nothing");
    let again = dir.join("cryptomatte-again.ecproj");
    s.execute("file.saveAs", json!({"path": again.to_string_lossy()})).expect("the project saves again");
    let again = std::fs::read_to_string(&again).unwrap();
    assert!(again.contains("\"ec.3d.cryptomatte\""), "saving again keeps the effect");
    let kept: serde_json::Value = serde_json::from_str(&again).unwrap();
    assert!(kept.to_string().contains(&serde_json::to_string(selection).unwrap()), "and its Selection");
    let _ = std::fs::remove_dir_all(&dir);
}

/// Hidden effects (Roto Brush, Object Matte, AI Matte, the line filters, Detail-
/// preserving Upscale) stay in the build for old projects and scripts: they still apply and
/// render, but no menu offers them.
#[test]
fn hidden_effects_still_apply_but_are_not_offered() {
    let offered: Vec<String> =
        effectcraft_engine::menus::entries().into_iter().filter_map(|(_, e)| e.params.get("effect").and_then(|v| v.as_str()).map(str::to_string)).collect();
    assert!(offered.iter().any(|id| id == "ec.blur.gaussian"), "the Effect menu lists effects");
    for id in effectcraft_engine::effects::curation::HIDDEN {
        assert!(effectcraft_engine::effects::find(id).is_some(), "{id} stays loadable");
        assert!(!offered.iter().any(|o| o == id), "{id} is not in the menus");
    }
    let dir = std::env::temp_dir().join(format!("hollistic-hidden-effects-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (_, _, again) = open_render_resave(&dir, "ec.distort.upscale");
    assert!(again.contains("\"ec.distort.upscale\""));
    let _ = std::fs::remove_dir_all(&dir);
}
