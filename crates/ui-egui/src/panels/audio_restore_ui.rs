//! The restoration effects' headers in Effect Controls,
//! through `custom_fx_ui`'s table:
//!
//! - Noise Reduction: **Get Noise Profile** (`effectControls.noise.<uid>.profile`:
//!   `audio.noiseProfile`, over the comp's work area when one is set, else the layer's quietest
//!   half second), "Get a noise profile first" until it has one, and the cached status line
//!   (`audio_cache_ui::header`) under it.
//! - Hum Removal: **Detect** (`effectControls.hum.<uid>.detect`: `audio.detectHum`).

use effectcraft_engine::effects::audio_restore::PROFILE;
use effectcraft_engine::project::{Layer, PropGroup, Value};
use effectcraft_engine::render::EvalCtx;
use egui::{Align2, Rect, pos2, vec2};
use serde_json::json;

use super::custom_fx_ui::Actions;
use crate::i18n::tr;
use crate::theme::Tokens;
use crate::{EffectcraftApp, widgets};

/// One button row.
const ROW: f32 = 28.0;

pub fn noise_height(_: &PropGroup, _: f32) -> f32 {
    ROW + super::audio_cache_ui::HEIGHT
}

pub fn hum_height(_: &PropGroup, _: f32) -> f32 {
    ROW
}

/// Does effect `g` hold a noise profile?
fn has_profile(g: &PropGroup) -> bool {
    matches!(g.get(PROFILE).map(|p| &p.value), Some(Value::Str(s)) if !s.is_empty())
}

/// Noise Reduction's header (see the module docs).
#[allow(clippy::too_many_arguments)]
pub fn noise_header(app: &mut EffectcraftApp, ui: &mut egui::Ui, p: &egui::Painter, layer: &Layer, g: &PropGroup, _: &EvalCtx, r: Rect, actions: &mut Actions) {
    let t = app.tokens;
    let uid = g.uid;
    let b = Rect::from_min_size(pos2(r.min.x + 24.0, r.min.y + 3.0), vec2(132.0, 22.0));
    let label = tr("Get Noise Profile");
    if widgets::text_button(ui, b, label, !has_profile(g), &t, egui::Id::unique(("noise-profile", uid))).clicked() {
        let mut params = json!({"layer": layer.id.0, "effect": uid});
        // The work area, when it is narrower than the comp.
        if let Some(c) = app.session.active_comp()
            && (c.work_area.0 > effectcraft_engine::time::Tick::ZERO || c.work_area.1 < c.duration)
        {
            params["start"] = json!(c.work_area.0.seconds());
            params["end"] = json!(c.work_area.1.seconds());
        }
        actions.push(("audio.noiseProfile".into(), params));
    }
    app.auto.add(&format!("effectControls.noise.{uid}.profile"), b, label);
    if !has_profile(g) {
        let text = tr("Get a noise profile first");
        let at = pos2(b.max.x + 10.0, b.center().y);
        p.text(at, Align2::LEFT_CENTER, text, Tokens::ui(11.5), t.warning);
        app.auto.add(&format!("effectControls.noise.{uid}.hint"), Rect::from_min_size(pos2(at.x, b.min.y), vec2((r.max.x - at.x).max(40.0), b.height())), text);
    }
    let status = Rect::from_min_max(pos2(r.min.x, r.min.y + ROW), r.max);
    super::audio_cache_ui::header(app, ui, p, layer, g, status, actions);
}

/// Hum Removal's header: Detect.
#[allow(clippy::too_many_arguments)]
pub fn hum_header(app: &mut EffectcraftApp, ui: &mut egui::Ui, _: &egui::Painter, layer: &Layer, g: &PropGroup, _: &EvalCtx, r: Rect, actions: &mut Actions) {
    let t = app.tokens;
    let uid = g.uid;
    let b = Rect::from_min_size(pos2(r.min.x + 24.0, r.min.y + 3.0), vec2(80.0, 22.0));
    let label = tr("Detect");
    if widgets::text_button(ui, b, label, false, &t, egui::Id::unique(("hum-detect", uid))).clicked() {
        actions.push(("audio.detectHum".into(), json!({"layer": layer.id.0, "effect": uid})));
    }
    app.auto.add(&format!("effectControls.hum.{uid}.detect"), b, label);
}
