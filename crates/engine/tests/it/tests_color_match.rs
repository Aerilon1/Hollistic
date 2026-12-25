//! `color.match` (Match Colour to…): two targets matched to a warm reference in
//! one undo step, a target's own Lumetri Color reused (read before it, so a second match replaces
//! the first), and the refusals.

use effectcraft_engine::Session;
use effectcraft_project::LayerId;
use serde_json::{Value, json};

const TEMP: &str = "basicCorrection/whiteBalance/temperature";
const EXPO: &str = "basicCorrection/tone/exposure";
const SAT: &str = "basicCorrection/saturation";

/// A solid with a 4-Color Gradient (tone and colour spread), optionally graded by a Lumetri Color.
fn shot(s: &mut Session, name: &str, grade: &[(&str, f64)]) -> u64 {
    let l = s.execute("layer.newSolid", json!({"name": name, "color": "#808080"})).unwrap()["layer"].as_u64().unwrap();
    s.execute("effect.apply", json!({"effect": "ec.generate.fourcolor", "layers": [l]})).unwrap();
    if !grade.is_empty() {
        s.execute("effect.apply", json!({"effect": "ec.color.lumetri", "layers": [l]})).unwrap();
        for (id, v) in grade {
            s.execute("prop.set", json!({"layer": l, "path": format!("effects/#2/{id}"), "value": v})).unwrap();
        }
    }
    l
}

fn setup() -> Session {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "C", "width": 160, "height": 90, "frameRate": 30, "duration": 4})).unwrap();
    s
}

/// The value of `id` in layer `l`'s Lumetri Color number `n` (1-based among its Lumetris).
fn lumetri_value(s: &Session, l: u64, n: usize, id: &str) -> Option<f64> {
    let layer = s.active_comp()?.layer(LayerId(l))?;
    let g = layer.effects()?.groups().filter(|g| g.match_id == "ec.color.lumetri").nth(n - 1)?;
    Some(g.prop(id)?.value.as_f64())
}

fn lumetris(s: &Session, l: u64) -> usize {
    s.active_comp().and_then(|c| c.layer(LayerId(l))).and_then(|l| l.effects()).map_or(0, |fx| fx.groups().filter(|g| g.match_id == "ec.color.lumetri").count())
}

fn mean(v: &Value) -> [f64; 3] {
    serde_json::from_value(v["mean"].clone()).unwrap()
}

#[test]
fn two_targets_match_a_warm_reference_in_one_undo_step() {
    let mut s = setup();
    let reference = shot(&mut s, "Warm", &[(TEMP, 45.0), (EXPO, 0.3)]);
    let plain = shot(&mut s, "Plain", &[]);
    // This one has its own Lumetri (cool and dark, with a Faded Film the match works through).
    let graded = shot(&mut s, "Graded", &[(TEMP, -40.0), (EXPO, -0.8), ("creative/adjustments/fadedFilm", 30.0)]);
    let r = s.execute("color.match", json!({"reference": {"layer": reference}, "targets": [plain, graded]})).unwrap();
    let goal = mean(&r["reference"]);
    let rows = r["targets"].as_array().unwrap();
    assert_eq!(rows.len(), 2, "{r}");
    for row in rows {
        let m = mean(row);
        let gap = (0..3).map(|k| (m[k] - goal[k]).powi(2)).sum::<f64>().sqrt();
        assert!(gap < 1.5, "{row} vs {goal:?}");
    }
    assert_eq!(rows[0]["added"], true);
    assert_eq!(rows[1]["added"], false);
    // Plain got a Lumetri Color, warmed; Graded's own Lumetri was set (no second one), warmer and brighter than its grade.
    assert_eq!(lumetris(&s, plain), 1);
    assert_eq!(lumetris(&s, graded), 1);
    assert!(lumetri_value(&s, plain, 1, TEMP).unwrap() > 20.0, "{r}");
    assert!(lumetri_value(&s, graded, 1, TEMP).unwrap() > -40.0 + 20.0, "{r}");
    assert!(lumetri_value(&s, graded, 1, EXPO).unwrap() > 0.0, "{r}");
    assert_eq!(lumetri_value(&s, graded, 1, "creative/adjustments/fadedFilm"), Some(30.0), "other settings stay");
    // The reference is untouched.
    assert_eq!(lumetri_value(&s, reference, 1, TEMP), Some(45.0));
    // One Undo takes both back.
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(lumetris(&s, plain), 0);
    assert_eq!(lumetri_value(&s, graded, 1, TEMP), Some(-40.0));
    assert_eq!(lumetri_value(&s, graded, 1, EXPO), Some(-0.8));
}

#[test]
fn a_second_match_replaces_the_first() {
    let mut s = setup();
    let reference = shot(&mut s, "Ref", &[(TEMP, -30.0), (SAT, 140.0)]);
    let target = shot(&mut s, "T", &[]);
    s.state.selected_layers = vec![LayerId(target)];
    // Targets default to the selection; the reference may be a bare layer reference.
    let a = s.execute("color.match", json!({"reference": reference})).unwrap();
    let b = s.execute("color.match", json!({"reference": {"clip": reference}})).unwrap();
    assert_eq!(lumetris(&s, target), 1, "no Lumetri stacking");
    for id in ["temperature", "tint", "exposure", "contrast", "saturation"] {
        let (x, y) = (a["targets"][0][id].as_f64().unwrap(), b["targets"][0][id].as_f64().unwrap());
        assert!((x - y).abs() < 0.5, "{id}: {x} vs {y}");
    }
    assert_eq!(b["targets"][0]["added"], false);
}

#[test]
fn what_cannot_be_matched_is_refused() {
    let mut s = setup();
    let reference = shot(&mut s, "Ref", &[]);
    let target = shot(&mut s, "T", &[]);
    let empty = s.execute("layer.newNull", json!({})).unwrap()["layer"].as_u64().unwrap();
    // No reference, the reference only, a reference without a picture, a target without one.
    assert!(s.execute("color.match", json!({"targets": [target]})).is_err());
    assert!(s.execute("color.match", json!({"reference": reference, "targets": [reference]})).is_err());
    assert!(s.execute("color.match", json!({"reference": empty, "targets": [target]})).is_err());
    assert!(s.execute("color.match", json!({"reference": reference, "targets": [empty]})).is_err());
    assert!(s.execute("color.match", json!({"reference": {"layer": reference, "time": 99.0}, "targets": [target]})).is_err());
    assert!(s.execute("color.match", json!({"reference": 999, "targets": [target]})).is_err());
    // Nothing was added by the refusals.
    assert_eq!(lumetris(&s, target), 0);
}
