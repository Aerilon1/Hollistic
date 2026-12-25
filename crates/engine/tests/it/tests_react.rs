//! React to (audio-reactive properties) is gone from the UI and the engine's commands
//! (`prop.react`, `prop.reactInfo`, `prop.reactBake`, `prop.reactDialog`). A project an older build
//! saved keeps working: React to wrote an ordinary expression (`// react` then `react(value, {…})`),
//! which the expression engine (`effectcraft-expr`'s `react`, `effectcraft_render::react`'s maths)
//! still evaluates.

use std::sync::Arc;

use effectcraft_project::{Footage, FootageKind, ItemId, LayerId};
use effectcraft_render::react;
use effectcraft_render::{FootageSource, Image};
use effectcraft_time::{FrameRate, Tick};
use serde_json::json;

use effectcraft_engine::Session;

/// Every footage plays a full-scale 440 Hz sine from 1 s to 2 s (silence around it), whichever
/// file: the tests' paths are unique, so the shared feature cache never mixes them up.
struct Burst;
impl FootageSource for Burst {
    fn frame(&self, _: ItemId, _: &Footage, _: Tick) -> Option<Arc<Image>> {
        None
    }
    fn audio(&self, _: ItemId, _: &Footage, start: Tick, frames: usize, rate: u32) -> Option<Vec<f32>> {
        let first = start.to_units_floor(i64::from(rate));
        Some(
            (0..frames as i64)
                .flat_map(|i| {
                    let t = (first + i) as f64 / f64::from(rate);
                    let v = if (1.0..2.0).contains(&t) { (2.0 * std::f64::consts::PI * 440.0 * t).sin() as f32 } else { 0.0 };
                    [v, v]
                })
                .collect(),
        )
    }
}

struct Audio;
impl effectcraft_engine::Importer for Audio {
    fn probe(&self, path: &str) -> std::result::Result<Footage, String> {
        Ok(Footage {
            path: path.to_string(),
            kind: FootageKind::Audio,
            frame_rate: FrameRate::new(30, 1),
            duration: Tick::from_seconds_f64(4.0),
            has_audio: true,
            loop_count: 1,
            ..Default::default()
        })
    }
}

/// A 30 fps, 4 s comp with an audio layer "Music" (`path`) and a solid "S" (returned).
fn setup(path: &str) -> (Session, u64) {
    let mut s = Session {
        footage: Arc::new(Burst),
        importer: Some(Arc::new(Audio)),
        expr: Some(Arc::new(effectcraft_expr::Expressions)),
        expr_check: Some(effectcraft_expr::check_syntax),
        ..Default::default()
    };
    s.execute("comp.new", json!({"name": "C", "width": 64, "height": 64, "duration": 4, "frameRate": 30})).unwrap();
    let item = s.execute("file.import", json!({"paths": [path]})).unwrap()["items"][0].as_u64().unwrap();
    let music = s.execute("layer.addItem", json!({"item": item})).unwrap()["layer"].as_u64().unwrap();
    s.execute("layer.rename", json!({"layer": music, "name": "Music"})).unwrap();
    let solid = s.execute("layer.newSolid", json!({"color": "#ff0000", "name": "S"})).unwrap()["layer"].as_u64().unwrap();
    s.execute("layer.rename", json!({"layer": solid, "name": "S"})).unwrap();
    (s, solid)
}

/// What `prop.react` wrote for "Opacity follows the Music layer's level, amount −50".
const OLD_REACT: &str = "// react
react(value, {\"src\":{\"audio\":{\"layer\":\"Music\",\"feature\":\"level\"}},\"amount\":-50.0})";

fn prop<'a>(s: &'a Session, layer: u64, path: &str) -> &'a effectcraft_project::Property {
    s.active_comp().unwrap().layer(LayerId(layer)).unwrap().props.prop(path).unwrap()
}

/// The opacity at comp time `t` as a render evaluates it: with the footage, so React to's audio
/// analysis runs (a property query without footage only reads what a render already analysed).
fn opacity_at(s: &mut Session, layer: u64, t: f64) -> f64 {
    let cid = s.active_comp_id().unwrap();
    let comp = s.project.comp(cid).unwrap();
    let l = comp.layer(LayerId(layer)).unwrap();
    let ctx = effectcraft_render::EvalCtx {
        project: &s.project,
        comp_id: cid,
        comp,
        time: Tick::from_seconds_f64(t),
        expr: s.expr.as_deref(),
        footage: Some(s.footage.as_ref()),
        property_overrides: &[],
        media_overrides: &[],
        reads: None,
    };
    ctx.value(l, l.props.prop("transform/opacity").unwrap()).as_f64()
}

#[test]
fn react_commands_are_gone() {
    let (mut s, l) = setup("/a/react-gone.wav");
    for id in ["prop.react", "prop.reactInfo", "prop.reactBake", "prop.reactDialog"] {
        assert!(s.execute(id, json!({"layer": l, "path": "transform/opacity"})).is_err(), "{id} still runs");
        assert!(effectcraft_engine::commands::command_specs().iter().all(|c| c.id != id), "{id} is still registered");
    }
}

#[test]
fn an_expression_react_to_wrote_still_evaluates_and_survives_a_save() {
    let (mut s, l) = setup("/a/react-old-expression.wav");
    assert!(react::parse(OLD_REACT).is_some(), "the text is React to's canonical form");
    let fixed = opacity_at(&mut s, l, 1.5);
    s.execute("prop.setExpression", json!({"layer": l, "path": "transform/opacity", "expression": OLD_REACT})).unwrap();
    // The sine plays from 1 s to 2 s: the level pulls the opacity down by about 50 there and not
    // in the silence before it.
    let loud = opacity_at(&mut s, l, 1.5);
    let quiet = opacity_at(&mut s, l, 0.5);
    assert!((fixed - loud - 50.0).abs() <= 1.0, "loud {loud} vs static {fixed}");
    assert!((quiet - fixed).abs() <= 1.0, "quiet {quiet} vs static {fixed}");
    // Saved and opened again, the expression is unchanged and evaluates the same.
    let dir = std::env::temp_dir().join(format!("hollistic-react-compat-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("react.ecproj");
    s.execute("file.saveAs", json!({"path": path.to_string_lossy()})).unwrap();
    let mut o = Session {
        footage: Arc::new(Burst),
        importer: Some(Arc::new(Audio)),
        expr: Some(Arc::new(effectcraft_expr::Expressions)),
        expr_check: Some(effectcraft_expr::check_syntax),
        ..Default::default()
    };
    o.execute("file.open", json!({"path": path.to_string_lossy()})).unwrap();
    let cid = o.active_comp_id().or_else(|| o.project.comps().next().map(|(id, _)| *id)).unwrap();
    o.open_comp(cid);
    assert_eq!(prop(&o, l, "transform/opacity").expr.as_ref().map(|e| e.text.as_str()), Some(OLD_REACT));
    let again = opacity_at(&mut o, l, 1.5);
    assert!((again - loud).abs() < 1e-6, "{again} vs {loud}");
    let _ = std::fs::remove_dir_all(&dir);
}
