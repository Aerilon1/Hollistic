//! The Curve Editor's commands (commands/curves.rs).

use std::sync::Arc;

use effectcraft_keyframe::curve::{self, Bezier};
use effectcraft_keyframe::{Ease, Interp, Keyframe};
use effectcraft_project::{LayerId, Uid};
use effectcraft_time::Tick;
use serde_json::{Value, json};

use effectcraft_engine::commands::curves::{self as cv, UserPreset};
use effectcraft_engine::config::{ConfigStore, MemoryConfig};
use effectcraft_engine::{KeyRef, Session};

/// A 30 fps comp with a solid whose `path` has keys at `keys` (seconds, value).
fn setup(path: &str, keys: &[(f64, Value)]) -> (Session, LayerId, Uid) {
    let mut s = with_store(Arc::new(MemoryConfig::default()));
    s.execute("comp.new", json!({"name": "C", "width": 320, "height": 180, "frameRate": 30, "duration": 10})).unwrap();
    let l = s.execute("layer.newSolid", json!({"color": "#336699"})).unwrap()["layer"].as_u64().unwrap();
    for (t, v) in keys {
        s.execute("prop.addKey", json!({"layer": l, "path": path, "time": t, "value": v})).unwrap();
    }
    let lid = LayerId(l);
    let uid = s.active_comp().unwrap().layer(lid).unwrap().props.prop(path).unwrap().uid;
    select_all(&mut s, lid, uid);
    (s, lid, uid)
}

fn with_store(store: Arc<dyn ConfigStore>) -> Session {
    Session { config: Some(store), ..Default::default() }
}

fn keys(s: &Session, lid: LayerId, uid: Uid) -> Vec<Keyframe> {
    s.active_comp().unwrap().layer(lid).unwrap().props.find(uid).unwrap().keys.clone()
}

fn select_all(s: &mut Session, lid: LayerId, uid: Uid) {
    s.state.selected_keys = keys(s, lid, uid).iter().map(|k| KeyRef { layer: lid, prop: uid, time: k.time }).collect();
}

fn near(a: Bezier, b: Bezier, tol: f64) -> bool {
    a.iter().zip(b).all(|(x, y)| (x - y).abs() <= tol)
}

fn opacity_at(s: &Session, lid: LayerId, uid: Uid, t: f64) -> f64 {
    effectcraft_keyframe::evaluate(&keys(s, lid, uid), Tick::from_seconds_f64(t), false).unwrap().as_f64()
}

#[test]
fn applies_to_each_selected_pair_and_reads_it_back() {
    let (mut s, lid, uid) = setup("transform/opacity", &[(0.0, json!(0)), (1.0, json!(100)), (2.0, json!(40))]);
    let b = [0.42, 0.0, 0.58, 1.0];
    let r = s.execute("curves.apply", json!({"bezier": "cubic-bezier(0.42, 0, 0.58, 1)"})).unwrap();
    assert_eq!(r["segments"], 2, "{r}");
    let k = keys(&s, lid, uid);
    for i in 0..2 {
        assert!(near(curve::segment_bezier(&k, i, 0, false).unwrap(), b, 1e-9));
    }
    assert_eq!(k[1].in_interp, Interp::Bezier);
    // Reading: the first pair, its eases in keys.setEase units (influence %), the played curve.
    let r = s.execute("curves.read", json!({"samples": 16})).unwrap();
    assert!(near(serde_json::from_value(r["bezier"].clone()).unwrap(), b, 1e-9), "{r}");
    assert_eq!(r["cubicBezier"], "cubic-bezier(0.42, 0, 0.58, 1)");
    assert_eq!(r["pairs"], 2);
    assert!((r["perDim"][0]["out"]["influence"].as_f64().unwrap() - 42.0).abs() < 1e-9);
    assert_eq!(r["samples"].as_array().unwrap().len(), 17);
    assert_eq!(r["time"], 0.0);
    // An explicit pair: the key at or before `time` starts it.
    let r = s.execute("curves.read", json!({"layer": lid.0, "prop": uid, "time": 1.5})).unwrap();
    assert_eq!(r["time"], 1.0);
    // Built-in names compare loosely; Linear makes linear keys.
    s.execute("curves.apply", json!({"preset": "ease-in"})).unwrap();
    assert!(near(curve::segment_bezier(&keys(&s, lid, uid), 1, 0, false).unwrap(), [0.42, 0.0, 0.999, 1.0], 1e-9));
    s.execute("curves.apply", json!({"preset": "Linear"})).unwrap();
    let k = keys(&s, lid, uid);
    assert!(k.iter().all(|k| k.in_interp == Interp::Linear && k.out_interp == Interp::Linear));
    assert!(s.execute("curves.apply", json!({"preset": "nope"})).is_err());
    assert!(s.execute("curves.apply", json!({"preset": "easeOutBounce"})).is_err(), "Bounce is whole-selection only");
    assert!(s.execute("curves.apply", json!({})).is_err());
    assert!(s.execute("curves.apply", json!({"preset": "ease", "scope": "sideways"})).is_err());
}

#[test]
fn every_text_form_and_transform_applies() {
    let (mut s, lid, uid) = setup("transform/opacity", &[(0.0, json!(0)), (1.0, json!(100))]);
    let b = [0.3, 0.1, 0.2, 1.0];
    for (form, tol) in [
        (json!([0.3, 0.1, 0.2, 1.0]), 1e-9_f64),
        (json!({"x1": 0.3, "y1": 0.1, "x2": 0.2, "y2": 1.0}), 1e-9),
        (json!("CustomEase.create(\"x\", \"M0,0 C0.3,0.1 0.2,1 1,1\")"), 1e-9),
        (json!(curve::format_css_linear(b, 48)), 0.03),
    ] {
        s.execute("curves.apply", json!({"bezier": form})).unwrap();
        let got = curve::segment_bezier(&keys(&s, lid, uid), 0, 0, false).unwrap();
        // The fitted linear() form plays the same curve.
        for k in 0..=10 {
            let x = k as f64 / 10.0;
            assert!((curve::bezier_progress(got, x) - curve::bezier_progress(b, x)).abs() < tol.max(1e-9) + 1e-3, "{form}: {got:?}");
        }
        if tol < 1e-6 {
            assert!(near(got, b, tol), "{form}: {got:?}");
        }
    }
    s.execute("curves.apply", json!({"bezier": b, "transform": "reverse"})).unwrap();
    assert!(near(curve::segment_bezier(&keys(&s, lid, uid), 0, 0, false).unwrap(), curve::reverse(b), 1e-9));
    let f = s.execute("curves.format", json!({"preset": "easeInOutCubic", "samples": 4})).unwrap();
    assert_eq!(f["cubicBezier"], "cubic-bezier(0.65, 0, 0.35, 1)");
    assert_eq!(f["gsap"], "CustomEase.create(\"easeInOutCubic\", \"M0,0 C0.65,0 0.35,1 1,1\")");
    assert!(f["linear"].as_str().unwrap().starts_with("linear(0, "), "{f}");
}

#[test]
fn whole_selection_retimes_the_keys_between_to_follow_one_curve() {
    let (mut s, lid, uid) = setup("transform/opacity", &[(0.0, json!(0)), (1.0, json!(50)), (2.0, json!(100))]);
    let b = [0.42, 0.0, 1.0, 1.0];
    let r = s.execute("curves.apply", json!({"bezier": b, "scope": "whole"})).unwrap();
    assert_eq!((r["segments"].as_u64(), r["retimed"].as_u64()), (Some(2), Some(1)), "{r}");
    let k = keys(&s, lid, uid);
    // The middle key moved to where the curve reaches half the motion; the ends stayed.
    let x = curve::time_of_progress(b, 0.5).unwrap();
    assert!((k[1].time.seconds() - 2.0 * x).abs() < 1e-6, "{}", k[1].time.seconds());
    assert_eq!((k[0].time.seconds(), k[2].time.seconds()), (0.0, 2.0));
    for i in 0..=20 {
        let t = i as f64 * 0.1;
        let v = opacity_at(&s, lid, uid, t);
        // Within 0.05 % of the motion: the end handle at x = 1 becomes the smallest influence (0.1 %).
        assert!((v - 100.0 * curve::bezier_progress(b, t / 2.0)).abs() < 0.05, "{t}: {v}");
    }
    // The selection follows the moved key.
    assert!(s.state.selected_keys.iter().any(|r| r.time == k[1].time));
    // A pause can't carry one curve.
    let (mut s, ..) = setup("transform/opacity", &[(0.0, json!(0)), (1.0, json!(50)), (2.0, json!(50)), (3.0, json!(100))]);
    assert!(s.execute("curves.apply", json!({"preset": "ease", "scope": "whole"})).is_err());
}

#[test]
fn dimensions_can_be_eased_separately() {
    let (mut s, lid, uid) = setup("transform/scale", &[(0.0, json!([100, 100, 100])), (1.0, json!([200, 50, 100]))]);
    let (a, b) = ([0.1, 0.6, 0.3, 1.0], [0.7, 0.0, 0.9, 0.4]);
    s.execute("curves.apply", json!({"bezier": a, "dims": [0]})).unwrap();
    s.execute("curves.apply", json!({"bezier": b, "dims": [1]})).unwrap();
    let k = keys(&s, lid, uid);
    assert!(near(curve::segment_bezier(&k, 0, 0, false).unwrap(), a, 1e-9));
    assert!(near(curve::segment_bezier(&k, 0, 1, false).unwrap(), b, 1e-9));
    let r = s.execute("curves.read", json!({})).unwrap();
    assert_eq!(r["separated"], true, "{r}");
    assert_eq!(r["perDim"].as_array().unwrap().len(), 3);
    assert_eq!((r["dim"].as_u64(), r["perDim"][2]["bezier"].is_null()), (Some(0), true), "{r}");
    // `dims: "all"` brings them together again.
    s.execute("curves.apply", json!({"bezier": a, "dims": "all"})).unwrap();
    assert_eq!(s.execute("curves.read", json!({})).unwrap()["separated"], false);
    // Spatial properties ease along the motion path: one curve whatever `dims` says.
    let (mut s, lid, uid) = setup("transform/position", &[(0.0, json!([0, 0])), (1.0, json!([300, 400]))]);
    s.execute("curves.apply", json!({"bezier": a, "dims": [1]})).unwrap();
    let k = keys(&s, lid, uid);
    assert_eq!(k[0].out_ease.len(), 1);
    assert!(near(curve::segment_bezier(&k, 0, 0, true).unwrap(), a, 1e-9));
    assert_eq!(s.execute("curves.read", json!({})).unwrap()["spatial"], true);
}

#[test]
fn one_undo_step_and_drags_fold_into_one() {
    let (mut s, lid, uid) = setup("transform/opacity", &[(0.0, json!(0)), (1.0, json!(100))]);
    let before = keys(&s, lid, uid);
    let steps = s.history.undo.len();
    s.execute("curves.apply", json!({"preset": "easeInOutQuad"})).unwrap();
    assert_eq!(s.history.undo.len(), steps + 1);
    assert!(s.undo());
    assert_eq!(keys(&s, lid, uid), before);
    // A handle drag: many steps, one undo step, the last curve wins.
    for k in 1..=5 {
        s.execute("curves.apply", json!({"bezier": [0.1 * k as f64, 0.0, 0.5, 1.0], "merge": "curve-7"})).unwrap();
    }
    assert_eq!(s.history.undo.len(), steps + 1);
    assert!(near(curve::segment_bezier(&keys(&s, lid, uid), 0, 0, false).unwrap(), [0.5, 0.0, 0.5, 1.0], 1e-9));
    assert!(s.undo());
    assert_eq!(keys(&s, lid, uid), before);
    // Steps of one gesture start from the keys as they were: inserted keys never pile up.
    select_all(&mut s, lid, uid);
    for _ in 0..3 {
        s.execute("curves.apply", json!({"preset": "easeOutBounce", "scope": "whole", "merge": "curve-8"})).unwrap();
    }
    assert_eq!(keys(&s, lid, uid).len(), 8);
    assert!(s.undo());
    assert_eq!(keys(&s, lid, uid), before);
}

#[test]
fn bounce_inserts_keyframes_that_play_it() {
    let (mut s, lid, uid) = setup("transform/opacity", &[(0.0, json!(0)), (1.0, json!(100))]);
    let r = s.execute("curves.apply", json!({"preset": "Bounce Out", "scope": "whole"})).unwrap();
    assert_eq!(r["inserted"], 6, "{r}");
    assert_eq!(r["approximate"], true);
    assert_eq!(keys(&s, lid, uid).len(), 8);
    assert_eq!(s.state.selected_keys.len(), 8);
    for i in 0..=40 {
        let t = i as f64 / 40.0;
        let v = opacity_at(&s, lid, uid, t);
        assert!((v - 100.0 * curve::ease_out_bounce(t)).abs() < 1.5, "{t}: {v}");
    }
    // Only between two neighbouring keys.
    let (mut s, ..) = setup("transform/opacity", &[(0.0, json!(0)), (1.0, json!(50)), (2.0, json!(100))]);
    assert!(s.execute("curves.apply", json!({"preset": "easeOutElastic", "scope": "whole"})).is_err());
}

/// Bounce on one dimension (the panel's dimension buttons): the other
/// dimensions keep playing the motion they had, without stopping at every inserted key.
#[test]
fn bounce_on_one_dimension_keeps_the_others_motion() {
    let (mut s, lid, uid) = setup("transform/scale", &[(0.0, json!([0, 0])), (1.0, json!([100, 200]))]);
    s.execute("curves.apply", json!({"preset": "easeInOutQuad", "dims": [0]})).unwrap();
    select_all(&mut s, lid, uid);
    let x_of = |s: &Session, t: f64| effectcraft_keyframe::evaluate(&keys(s, lid, uid), Tick::from_seconds_f64(t), false).unwrap().components();
    let before: Vec<f64> = (0..=40).map(|i| x_of(&s, i as f64 / 40.0)[0]).collect();
    let r = s.execute("curves.apply", json!({"preset": "easeOutBounce", "scope": "whole", "dims": [1]})).unwrap();
    assert!(r["inserted"].as_u64().unwrap() > 0, "{r}");
    for (i, x0) in before.iter().enumerate() {
        let t = i as f64 / 40.0;
        let v = x_of(&s, t);
        assert!((v[0] - x0).abs() < 0.5, "X keeps its ease at {t}: {} vs {x0}", v[0]);
        assert!((v[1] - 200.0 * curve::ease_out_bounce(t)).abs() < 3.0, "Y bounces at {t}: {}", v[1]);
    }
}

#[test]
fn stretch_to_a_duration() {
    let (mut s, lid, uid) = setup("transform/opacity", &[(0.0, json!(0)), (1.0, json!(100)), (3.0, json!(0))]);
    s.state.selected_keys.truncate(2);
    s.execute("curves.apply", json!({"preset": "easeInOutSine", "stretch": {"frames": 45}})).unwrap();
    let k = keys(&s, lid, uid);
    assert!((k[1].time.seconds() - 1.5).abs() < 1e-9);
    assert!(near(curve::segment_bezier(&k, 0, 0, false).unwrap(), [0.37, 0.0, 0.63, 1.0], 1e-9));
    // Stretch alone keeps the curve's shape.
    s.execute("curves.apply", json!({"stretch": {"seconds": 0.5}})).unwrap();
    let k = keys(&s, lid, uid);
    assert!((k[1].time.seconds() - 0.5).abs() < 1e-9);
    assert!(near(curve::segment_bezier(&k, 0, 0, false).unwrap(), [0.37, 0.0, 0.63, 1.0], 1e-9));
    // Never past the next keyframe.
    assert!(s.execute("curves.apply", json!({"stretch": {"seconds": 5}})).is_err());
}

#[test]
fn user_presets_persist_in_the_settings_store() {
    let (mut s, lid, uid) = setup("transform/opacity", &[(0.0, json!(0)), (1.0, json!(100))]);
    let store = s.config.clone().unwrap();
    let r = s
        .execute("curves.savePreset", json!({"name": "Snap", "bezier": "cubic-bezier(0.2, 0.9, 0.3, 1)", "tags": ["ui", "UI", "fast"], "favourite": true}))
        .unwrap();
    assert_eq!(r["replaced"], false, "{r}");
    assert!(store.read(cv::PRESETS_FILE).unwrap().contains("Snap"));
    // Another session on the same store sees it, and can use it by name.
    let mut t = with_store(store.clone());
    let list = t.execute("curves.presets", json!({"group": "user"})).unwrap();
    let p = &list["presets"][0];
    assert_eq!((p["name"].as_str(), p["favourite"].as_bool()), (Some("Snap"), Some(true)), "{list}");
    assert_eq!(p["tags"], json!(["ui", "fast"]));
    assert_eq!(t.execute("curves.presets", json!({"tag": "fast"})).unwrap()["presets"].as_array().unwrap().len(), 1);
    s.execute("curves.apply", json!({"preset": "snap"})).unwrap();
    assert!(near(curve::segment_bezier(&keys(&s, lid, uid), 0, 0, false).unwrap(), [0.2, 0.9, 0.3, 1.0], 1e-9));
    // Updating keeps the curve; saving without a curve captures the selected pair's.
    s.execute("curves.savePreset", json!({"name": "SNAP", "favourite": false})).unwrap();
    assert_eq!(
        cv::user_presets(&s)[0],
        UserPreset { name: "Snap".into(), bezier: [0.2, 0.9, 0.3, 1.0], tags: vec!["ui".into(), "fast".into()], favourite: false }
    );
    s.execute("curves.apply", json!({"preset": "easeOutCubic"})).unwrap();
    s.execute("curves.savePreset", json!({"name": "Captured"})).unwrap();
    assert!(near(cv::user_presets(&s)[1].bezier, [0.33, 1.0, 0.68, 1.0], 1e-9));
    assert!(s.execute("curves.savePreset", json!({"name": "Ease In Out"})).is_err(), "built-in names are taken");
    assert!(s.execute("curves.savePreset", json!({"name": "B", "preset": "easeOutBounce"})).is_err());
    // Built-ins: every group, Bounce flagged whole-only.
    let all = s.execute("curves.presets", json!({})).unwrap();
    let groups: Vec<&str> = all["groups"].as_array().unwrap().iter().filter_map(Value::as_str).collect();
    for g in ["CSS", "easings.net", "Material 3", "Fluent 2", "Android", "Bounce & Elastic", "User"] {
        assert!(groups.contains(&g), "{groups:?}");
    }
    let bounce = all["presets"].as_array().unwrap().iter().find(|p| p["id"] == "easeOutBounce").unwrap();
    assert_eq!((bounce["wholeOnly"].as_bool(), bounce["approximate"].as_bool()), (Some(true), Some(true)));
    s.execute("curves.deletePreset", json!({"name": "snap"})).unwrap();
    assert_eq!(cv::user_presets(&s).len(), 1);
    assert!(s.execute("curves.deletePreset", json!({"name": "snap"})).is_err());
    assert!(s.execute("curves.deletePreset", json!({"name": "ease"})).is_err());
    // Without a settings store, saving says so instead of losing the preset.
    let mut u = Session::default();
    assert!(u.execute("curves.savePreset", json!({"name": "X", "bezier": [0.1, 0.2, 0.3, 0.4]})).is_err());
}

/// A preset file that no longer parses (hand-edited, cut short) is never
/// overwritten by saving, deleting or importing: that would replace every preset in it.
#[test]
fn a_preset_file_that_does_not_parse_is_never_overwritten() {
    let (mut s, ..) = setup("transform/opacity", &[(0.0, json!(0)), (1.0, json!(100))]);
    let store = s.config.clone().unwrap();
    s.execute("curves.savePreset", json!({"name": "Keep", "bezier": [0.1, 0.2, 0.3, 0.4]})).unwrap();
    let broken = store.read(cv::PRESETS_FILE).unwrap().replace("\"presets\": [", "\"presets\": [,");
    store.write(cv::PRESETS_FILE, &broken).unwrap();
    assert!(cv::user_presets(&s).is_empty(), "nothing usable to list");
    let flow = temp("broken-store").join("lib.flow");
    std::fs::write(&flow, r#"[{"name": "New", "x1": 0.5, "y1": 0, "x2": 0.5, "y2": 1}]"#).unwrap();
    s.script_settings
        .entry("Ease Presets".into())
        .or_default()
        .insert("userPresets".into(), r#"[{"name": "Old", "curve": {"outInfluence": 50, "outSpeed": 0, "inInfluence": 50, "inSpeed": 0}}]"#.into());
    for (cmd, p) in [
        ("curves.savePreset", json!({"name": "Other", "bezier": [0.5, 0.0, 0.5, 1.0]})),
        ("curves.deletePreset", json!({"name": "Keep"})),
        ("curves.import", json!({"path": flow.to_string_lossy()})),
        ("curves.importScriptUi", json!({})),
    ] {
        let e = s.execute(cmd, p).unwrap_err().to_string();
        assert!(e.contains(cv::PRESETS_FILE), "{cmd}: {e}");
        assert_eq!(store.read(cv::PRESETS_FILE).unwrap(), broken, "{cmd} kept the file");
    }
    // An empty or missing file is just an empty library.
    store.write(cv::PRESETS_FILE, "").unwrap();
    s.execute("curves.savePreset", json!({"name": "Other", "bezier": [0.5, 0.0, 0.5, 1.0]})).unwrap();
    assert_eq!(cv::user_presets(&s).len(), 1);
    let _ = std::fs::remove_file(flow);
}

fn temp(name: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!("ec-curves-{}-{name}", std::process::id()));
    let _ = std::fs::create_dir_all(&d);
    d
}

#[test]
fn flow_libraries_import_and_export() {
    // The Flow panel's library: a list of {name, x1, y1, x2, y2}, plus lenient variants.
    let flow = r#"[
      {"id": "1", "name": "Ease", "x1": 0.25, "y1": 0.1, "x2": 0.25, "y2": 1, "created": 1},
      {"name": "Swoosh", "x1": 0.7, "y1": "0", "x2": 0.1, "y2": 1.2},
      {"name": "Swoosh", "x1": 0.5, "y1": 0, "x2": 0.5, "y2": 1},
      {"name": "Pairs", "bezier": [[0.1, 0.2], [0.3, 0.4]]},
      {"title": "Text", "curve": "cubic-bezier(.1,.2,.3,.4)"},
      {"name": "Broken", "x1": "a"},
      [0.5, 0.5, 0.6, 0.6]
    ]"#;
    let found = cv::parse_library(flow);
    let names: Vec<&str> = found.iter().map(|u| u.name.as_str()).collect();
    assert_eq!(names, ["Ease", "Swoosh", "Pairs", "Text", "Curve 7"]);
    assert_eq!(found[1].bezier, [0.7, 0.0, 0.1, 1.2]);
    assert_eq!(found[2].bezier, [0.1, 0.2, 0.3, 0.4]);
    assert_eq!(cv::parse_library(r#"{"presets": {"A": [0.1, 0.2, 0.3, 0.4]}}"#)[0].name, "A");
    assert!(cv::parse_library("not json").is_empty());

    let dir = temp("flow");
    let src = dir.join("lib.flow");
    std::fs::write(&src, flow).unwrap();
    let (mut s, ..) = setup("transform/opacity", &[(0.0, json!(0)), (1.0, json!(100))]);
    let r = s.execute("curves.import", json!({"path": src.to_string_lossy()})).unwrap();
    // "Ease" equals the built-in: skipped.
    assert_eq!((r["added"].as_u64(), r["skipped"].as_u64()), (Some(4), Some(1)), "{r}");
    // Importing again changes nothing; a clashing name gets a number unless `replace`.
    let r = s.execute("curves.import", json!({"path": src.to_string_lossy()})).unwrap();
    assert_eq!((r["added"].as_u64(), r["skipped"].as_u64()), (Some(0), Some(5)), "{r}");
    std::fs::write(&src, r#"[{"name": "Swoosh", "x1": 0.4, "y1": 0, "x2": 0.6, "y2": 1}, {"name": "Ease", "x1": 0.9, "y1": 0, "x2": 0.1, "y2": 1}]"#).unwrap();
    let r = s.execute("curves.import", json!({"path": src.to_string_lossy()})).unwrap();
    assert_eq!(r["renamed"], json!([{"from": "Swoosh", "to": "Swoosh 2"}, {"from": "Ease", "to": "Ease 2"}]), "{r}");
    let r = s.execute("curves.import", json!({"path": src.to_string_lossy(), "replace": true})).unwrap();
    assert_eq!(r["replaced"], 1, "{r}");
    // Export → import into a fresh store round-trips the library.
    let out = dir.join("out");
    let r = s.execute("curves.export", json!({"path": out.to_string_lossy()})).unwrap();
    let written = r["path"].as_str().unwrap().to_string();
    assert!(written.ends_with("out.flow"), "{r}");
    let text = std::fs::read_to_string(&written).unwrap();
    let v: Value = serde_json::from_str(&text).unwrap();
    assert!(v.as_array().unwrap().iter().all(|e| e["x1"].is_number() && e["name"].is_string()));
    let mut t = with_store(Arc::new(MemoryConfig::default()));
    t.execute("curves.import", json!({"path": written})).unwrap();
    assert_eq!(cv::user_presets(&t), cv::user_presets(&s));
    let r = s.execute("curves.export", json!({"path": dir.join("one.flow").to_string_lossy(), "names": ["pairs"]})).unwrap();
    assert_eq!(r["count"], 1);
    assert!(s.execute("curves.import", json!({"path": dir.join("missing.flow").to_string_lossy()})).is_err());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn scriptui_library_imports_as_the_curves_it_applies() {
    let (mut s, lid, uid) = setup("transform/opacity", &[(0.0, json!(0)), (2.0, json!(100))]);
    let lib = r#"{"version": 1, "presets": [
        {"name": "Snappy", "curve": {"outInfluence": 50, "outSpeed": 0, "inInfluence": 20, "inSpeed": 1.5}},
        {"name": "Glide", "curve": {"outInfluence": 12, "outSpeed": 7, "inInfluence": 75, "inSpeed": 0}},
        {"name": "Bad", "curve": {"outInfluence": 50}}
    ]}"#;
    s.script_settings.entry("Ease Presets".into()).or_default().insert("userPresets".into(), lib.into());
    let r = s.execute("curves.importScriptUi", json!({})).unwrap();
    assert_eq!(r["added"], 2, "{r}");
    let got = cv::user_presets(&s);
    assert!(near(got[0].bezier, [0.5, 0.0, 0.8, 0.7], 1e-12), "{:?}", got[0]);
    // What the panel applies (KeyframeEase(speed × average speed, influence %)) plays that bezier.
    let avg = 100.0 / 2.0;
    s.edit("ScriptUI apply", None, |proj, _| {
        let pr = proj.comp_mut(s_cid(proj)).unwrap().layer_mut(lid).unwrap().props.find_mut(uid).unwrap();
        pr.keys[0].out_interp = Interp::Bezier;
        pr.keys[1].in_interp = Interp::Bezier;
        pr.keys[0].out_ease = vec![Ease { speed: 7.0 * avg, influence: cv::influence_fraction(12.0) }];
        pr.keys[1].in_ease = vec![Ease { speed: 0.0, influence: cv::influence_fraction(75.0) }];
        Ok(())
    })
    .unwrap();
    assert!(near(curve::segment_bezier(&keys(&s, lid, uid), 0, 0, false).unwrap(), got[1].bezier, 1e-9));
    assert!(near(got[1].bezier, cv::scriptui_bezier(12.0, 7.0, 75.0, 0.0), 0.0));
    // The legacy file (before Ease Presets became a ScriptUI panel) is read when the settings
    // have nothing.
    let mut t = Session::default();
    let store = Arc::new(MemoryConfig::default());
    store.write("ease_presets.json", lib).unwrap();
    t.config = Some(store);
    let r = t.execute("curves.importScriptUi", json!({})).unwrap();
    assert_eq!(r["added"], 2, "{r}");
    assert!(Session::default().execute("curves.importScriptUi", json!({})).is_err());
}

fn s_cid(p: &effectcraft_project::Project) -> effectcraft_project::ItemId {
    p.comps().map(|(id, _)| *id).next().unwrap()
}

/// Agents get the parameters the docs promise, and nothing else.
#[test]
fn command_docs_list_the_parameters() {
    let keys = |id: &str| effectcraft_engine::commands::accepted_params(effectcraft_engine::commands::find(id).unwrap().params).unwrap();
    assert_eq!(keys("curves.apply"), ["bezier", "preset", "transform", "scope", "dims", "stretch", "merge"]);
    assert_eq!(keys("curves.read"), ["layer", "path", "prop", "time", "samples"]);
    assert_eq!(keys("curves.savePreset"), ["name", "bezier", "preset", "transform", "tags", "favourite"]);
    assert_eq!(keys("curves.format"), ["bezier", "preset", "transform", "name", "samples"]);
    let mut s = Session::default();
    let e = s.execute_checked("curves.presets", json!({"favorites": true})).unwrap_err().to_string();
    assert!(e.contains("unknown parameter"), "{e}");
}

/// `curves.read` names its property by `path` or by `prop` uid, like `prop.get` (the
/// error for a bare `time` asks for either, and the parameter check accepts both).
#[test]
fn read_takes_a_path_or_a_prop_uid() {
    let (mut s, lid, uid) = setup("transform/opacity", &[(0.0, json!(0)), (1.0, json!(100)), (2.0, json!(40))]);
    s.state.selected_keys.clear();
    let by_path = s.execute_checked("curves.read", json!({"layer": lid.0, "path": "transform/opacity", "time": 1.5})).unwrap();
    assert_eq!(by_path["time"], 1.0, "{by_path}");
    assert_eq!(by_path["prop"], uid);
    let by_uid = s.execute_checked("curves.read", json!({"layer": lid.0, "prop": uid, "time": 1.5})).unwrap();
    assert_eq!(by_uid, by_path);
    // `path` alone: the first pair.
    assert_eq!(s.execute_checked("curves.read", json!({"path": "transform/opacity"})).unwrap()["time"], 0.0);
    let e = s.execute_checked("curves.read", json!({"time": 1.5})).unwrap_err().to_string();
    assert!(e.contains("`path`") && e.contains("`prop`"), "{e}");
    let e = s.execute_checked("curves.read", json!({"path": "transform/nope"})).unwrap_err().to_string();
    assert!(e.contains("no property"), "{e}");
}
