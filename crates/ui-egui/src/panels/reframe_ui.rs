//! Auto Reframe's Effect Controls header: Analyze, Bake / Un-bake and the analysis
//! status (`reframe.info`).

use effectcraft_engine::project::{Layer, PropGroup};
use egui::{Align2, Rect, pos2, vec2};
use serde_json::{Value, json};

use crate::theme::Tokens;
use crate::{EffectcraftApp, widgets};

type Actions = Vec<(String, Value)>;

pub const EDITOR_HEIGHT: f32 = 50.0;

pub fn editor(app: &mut EffectcraftApp, ui: &mut egui::Ui, p: &egui::Painter, layer: &Layer, g: &PropGroup, r: Rect, actions: &mut Actions) {
    let t = app.tokens;
    let uid = g.uid;
    let base = json!({"layer": layer.id.0, "effect": uid});
    let info = app.session.execute("reframe.info", base.clone()).unwrap_or(Value::Null);
    let running = info["running"] == true;
    let baked = info["baked"] == true;
    let analysed = info["analyzed"] == true;
    let b1 = Rect::from_min_size(pos2(r.min.x + 24.0, r.min.y + 4.0), vec2(84.0, 22.0));
    let b2 = Rect::from_min_size(pos2(b1.max.x + 8.0, b1.min.y), vec2(132.0, 22.0));
    if widgets::text_button(ui, b1, "Analyze", false, &t, egui::Id::unique(("reframe-analyze", uid))).clicked() && !running && !baked {
        actions.push(("reframe.analyze".into(), base.clone()));
    }
    app.auto.add(&format!("effectControls.reframe.{uid}.analyze"), b1, "Analyze");
    if analysed {
        let (label, cmd) = if baked { ("Un-bake", "reframe.unbake") } else { ("Bake to Keyframes", "reframe.bake") };
        if widgets::text_button(ui, b2, label, false, &t, egui::Id::unique(("reframe-bake", uid))).clicked() && !running {
            actions.push((cmd.into(), base));
        }
        app.auto.add(&format!("effectControls.reframe.{uid}.bake"), b2, label);
    }
    // No face model: offer Track Face's (the official MediaPipe model, verified on download).
    if info["faceModel"] != true && !running {
        let b3 = Rect::from_min_size(pos2(if analysed { b2.max.x + 8.0 } else { b1.max.x + 8.0 }, b1.min.y), vec2(118.0, 22.0));
        let models = app.session.execute("face.models", json!({})).unwrap_or(Value::Null);
        // The automation entry exists only while the button is drawn.
        // Not downloaded yet: the Face finder add-on's button (nothing downloads elsewhere).
        if crate::panels::addons::rect_button(app, ui, b3, "faces", &format!("effectControls.reframe.{uid}"))
            && let Some(m) = face_model_offer(&models)
        {
            let label = if m["installed"] == true { "Use Face Finder" } else { "Get Face Model" };
            if widgets::text_button(ui, b3, label, false, &t, egui::Id::unique(("reframe-face", uid))).clicked() {
                if m["installed"] != true {
                    actions.push(("face.model.download".into(), json!({"id": "mediapipe-face"})));
                }
                actions.push(("face.model.select".into(), json!({"id": "mediapipe-face"})));
            }
            app.auto.add(&format!("effectControls.reframe.{uid}.faceModel"), b3, label);
        }
    }
    let status = if running {
        format!("Analyzing… {:.0} %", info["progress"].as_f64().unwrap_or(0.0) * 100.0)
    } else if baked {
        "Baked to Anchor Point keys".to_string()
    } else if analysed {
        let faces = info["framesWithFaces"].as_u64().unwrap_or(0);
        let frames = info["frames"].as_u64().unwrap_or(0);
        if info["stale"] == true {
            "The clip changed: Analyze again".to_string()
        } else if info["partial"] == true {
            "Trimmed past the analysis: Analyze again".to_string()
        } else if let Some(n) = info["note"].as_str() {
            // "Faces" without a face model.
            n.to_string()
        } else if info["faces"] != true {
            "Following motion (no face model)".to_string()
        } else if faces > 0 {
            format!("Faces in {} % of frames", faces * 100 / frames.max(1))
        } else {
            "No faces: following motion".to_string()
        }
    } else if let Some(n) = info["note"].as_str() {
        format!("Not analysed. {n}")
    } else {
        "Not analysed: click Analyze".to_string()
    };
    p.text(pos2(r.min.x + 24.0, r.min.y + 38.0), Align2::LEFT_CENTER, status, Tokens::ui(11.5), t.text_dim);
}

/// Track Face's model, when the header should offer it: it is in the list and no model job is running.
pub(crate) fn face_model_offer(models: &Value) -> Option<Value> {
    if !models["busy"].is_null() {
        return None;
    }
    models["models"].as_array()?.iter().find(|m| m["id"] == "mediapipe-face").cloned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_face_model_is_offered_only_when_listed_and_idle() {
        let list = json!([{"id": "classical"}, {"id": "mediapipe-face", "installed": false}]);
        assert_eq!(face_model_offer(&json!({"models": list.clone(), "busy": null})).map(|m| m["id"].clone()), Some(json!("mediapipe-face")));
        assert!(face_model_offer(&json!({"models": list, "busy": "Downloading…"})).is_none());
        assert!(face_model_offer(&json!({"models": [{"id": "classical"}], "busy": null})).is_none());
        assert!(face_model_offer(&Value::Null).is_none());
    }
}
