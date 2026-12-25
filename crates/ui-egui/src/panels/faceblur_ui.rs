//! Face Blur's Effect Controls header: Analyse Again, Get Face Model (when none is
//! installed, as Auto Reframe's header offers it), the analysis progress and status
//! (`faceblur.info`), and one checkbox per tracked face (`faceblur.setFace`).

use effectcraft_engine::effects::faceblur as fx;
use effectcraft_engine::keyframe::Value as KV;
use effectcraft_engine::project::{Layer, PropGroup};
use effectcraft_engine::render::EvalCtx;
use egui::{Align2, Rect, pos2, vec2};
use serde_json::{Value, json};

use crate::theme::Tokens;
use crate::{EffectcraftApp, widgets};

type Actions = Vec<(String, Value)>;

/// The button row and the status line.
const HEAD: f32 = 50.0;
/// One face row.
const ROW: f32 = 20.0;
/// Rows shown at most (the rest is summed up in one line).
const MAX_ROWS: usize = 12;

/// How many faces `g` has tracked.
fn face_count(g: &PropGroup) -> usize {
    match g.get(fx::TRACKS).map(|p| &p.value) {
        Some(KV::Str(s)) => fx::parse_cached(s).map_or(0, |t| t.tracks.len()),
        _ => 0,
    }
}

/// The header's height: the head, then a row per face (at most [`MAX_ROWS`], plus one line for
/// the rest).
pub fn height(g: &PropGroup, _: f32) -> f32 {
    let n = face_count(g);
    HEAD + ROW * (n.min(MAX_ROWS) as f32 + if n > MAX_ROWS { 1.0 } else { 0.0 })
}

/// `m:ss.s` of `secs`.
fn clock(secs: f64) -> String {
    let s = if secs.is_finite() { secs.max(0.0) } else { 0.0 };
    let m = (s / 60.0).floor();
    format!("{}:{:04.1}", m as u64, s - m * 60.0)
}

/// The status line for a `faceblur.info` reply.
pub fn status(info: &Value) -> String {
    let faces = info["faces"].as_array().map_or(0, Vec::len);
    if info["running"] == true {
        format!("Finding faces… {:.0} %", info["progress"].as_f64().unwrap_or(0.0) * 100.0)
    } else if info["analyzed"] != true {
        if info["faceModel"] == true {
            "Not analysed yet: click Analyse Again".to_string()
        } else {
            "Needs the face finder: get it with the button above".to_string()
        }
    } else if info["stale"] == true {
        "The clip changed: Analyse Again".to_string()
    } else if info["partial"] == true {
        "Trimmed past the analysis: Analyse Again".to_string()
    } else if faces == 0 {
        "No faces found".to_string()
    } else if faces == 1 {
        "1 face found and blurred".to_string()
    } else {
        format!("{faces} faces found")
    }
}

#[allow(clippy::too_many_arguments)]
pub fn editor(app: &mut EffectcraftApp, ui: &mut egui::Ui, p: &egui::Painter, layer: &Layer, g: &PropGroup, _: &EvalCtx, r: Rect, actions: &mut Actions) {
    let t = app.tokens;
    let uid = g.uid;
    let base = json!({"layer": layer.id.0, "effect": uid});
    let info = app.session.execute("faceblur.info", base.clone()).unwrap_or(Value::Null);
    let running = info["running"] == true;
    let b1 = Rect::from_min_size(pos2(r.min.x + 24.0, r.min.y + 4.0), vec2(104.0, 22.0));
    if widgets::text_button(ui, b1, "Analyse Again", false, &t, egui::Id::unique(("faceblur-analyze", uid))).clicked() && !running {
        actions.push(("faceblur.analyze".into(), base.clone()));
    }
    app.auto.add(&format!("effectControls.faceBlur.{uid}.analyze"), b1, "Analyse Again");
    // No face model: offer it (the official MediaPipe model, downloaded only when clicked).
    if info["faceModel"] != true && !running {
        let b2 = Rect::from_min_size(pos2(b1.max.x + 8.0, b1.min.y), vec2(118.0, 22.0));
        let models = app.session.execute("face.models", json!({})).unwrap_or(Value::Null);
        // Not downloaded yet: the Face finder add-on's button (nothing downloads elsewhere).
        if crate::panels::addons::rect_button(app, ui, b2, "faces", &format!("effectControls.faceBlur.{uid}"))
            && let Some(m) = super::reframe_ui::face_model_offer(&models)
        {
            let label = if m["installed"] == true { "Use Face Finder" } else { "Get Face Model" };
            if widgets::text_button(ui, b2, label, false, &t, egui::Id::unique(("faceblur-face", uid))).clicked() {
                if m["installed"] != true {
                    actions.push(("face.model.download".into(), json!({"id": "mediapipe-face"})));
                }
                actions.push(("face.model.select".into(), json!({"id": "mediapipe-face"})));
            }
            app.auto.add(&format!("effectControls.faceBlur.{uid}.faceModel"), b2, label);
        }
    }
    p.text(pos2(r.min.x + 24.0, r.min.y + 38.0), Align2::LEFT_CENTER, status(&info), Tokens::ui(11.5), t.text_dim);
    let faces = info["faces"].as_array().cloned().unwrap_or_default();
    for (i, f) in faces.iter().take(MAX_ROWS).enumerate() {
        let id = f["id"].as_u64().unwrap_or(0);
        let on = f["on"] != false;
        let at = pos2(r.min.x + 24.0, r.min.y + HEAD + i as f32 * ROW + 2.0);
        let text = format!("Face {id}  {}–{}", clock(f["from"].as_f64().unwrap_or(0.0)), clock(f["to"].as_f64().unwrap_or(0.0)));
        let now = super::panel_kit::checkbox(app, ui, at, &format!("effectControls.faceBlur.{uid}.face.{id}"), &text, on);
        if now != on {
            let mut a = base.clone();
            a["face"] = json!(id);
            a["on"] = json!(now);
            actions.push(("faceblur.setFace".into(), a));
        }
    }
    if faces.len() > MAX_ROWS {
        let y = r.min.y + HEAD + MAX_ROWS as f32 * ROW + 10.0;
        p.text(
            pos2(r.min.x + 24.0, y),
            Align2::LEFT_CENTER,
            format!("and {} more (all blurred unless switched off)", faces.len() - MAX_ROWS),
            Tokens::ui(11.5),
            t.text_dim,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_status_says_what_to_do() {
        assert_eq!(status(&json!({"running": true, "progress": 0.42})), "Finding faces… 42 %");
        assert!(status(&json!({"analyzed": false, "faceModel": false})).contains("face finder"));
        assert!(status(&json!({"analyzed": false, "faceModel": true})).contains("Analyse Again"));
        assert_eq!(status(&json!({"analyzed": true, "faces": []})), "No faces found");
        assert_eq!(status(&json!({"analyzed": true, "faces": [{}, {}]})), "2 faces found");
        assert!(status(&json!({"analyzed": true, "stale": true, "faces": [{}]})).contains("changed"));
        assert_eq!(status(&Value::Null), "Needs the face finder: get it with the button above");
        assert_eq!(clock(75.3), "1:15.3");
        assert_eq!(clock(f64::NAN), "0:00.0");
    }
}
