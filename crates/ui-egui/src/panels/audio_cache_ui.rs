//! The cached audio effects in the desktop app.
//!
//! - [`watch`] (every frame, from `ai_panel::watch`): when the mixdown queued processed-audio
//!   chunks and no build job runs, `audio.buildCache {}` starts one in the background (it edits
//!   nothing).
//! - [`header`] (Effect Controls, through `custom_fx_ui`'s fall-through for every effect with a
//!   cached class): the status line from `audio.cacheStatus` ("Processing audio… 40 %", "Ready",
//!   "Plays unprocessed: <why>", "Not supported on precomp layers"; automation id
//!   `effectControls.audioCache.<uid>.status`) and, after a failure, Retry
//!   (`effectControls.audioCache.<uid>.retry`: `audio.buildCache` for this effect).

use std::cell::RefCell;
use std::collections::HashMap;

use effectcraft_engine::effects::audio_rack::cached as audio_cached;
use effectcraft_engine::project::{Layer, PropGroup};
use effectcraft_engine::render::audio::processed_audio;
use egui::{Align2, Rect, pos2, vec2};
use serde_json::{Value, json};

use super::custom_fx_ui::Actions;
use crate::i18n::{tr, tr_args};
use crate::theme::Tokens;
use crate::{EffectcraftApp, widgets};

/// The header's height.
pub const HEIGHT: f32 = 28.0;

/// How often the status is asked again (seconds).
const REFRESH: f64 = 0.25;

/// Every frame: start the build job when chunks are queued and none runs.
pub fn watch(app: &mut EffectcraftApp) {
    if processed_audio::has_requests()
        && !app.session.tasks.iter().any(|t| t.kind == effectcraft_engine::audio_cache::JOB_KIND)
        && let Err(err) = app.session.execute("audio.buildCache", json!({}))
    {
        log::warn!("processed audio: {err}");
    }
}

/// The header's height for `effect` (0 when it isn't a cached effect).
pub fn height(effect: &str) -> f32 {
    if audio_cached::is_cached(effect) { HEIGHT } else { 0.0 }
}

thread_local! {
    /// The last status per effect uid and when it was read.
    static SEEN: RefCell<HashMap<u64, (f64, Value)>> = RefCell::new(HashMap::new());
}

/// The effect's `audio.cacheStatus` row, read at most every [`REFRESH`] (missing chunks are
/// requested, so the job starts for an effect just applied).
fn row(app: &mut EffectcraftApp, ui: &egui::Ui, layer: &Layer, uid: u64) -> Value {
    let now = ui.input(|i| i.time);
    if let Some(v) = SEEN.with(|s| s.borrow().get(&uid).filter(|(t, _)| now - t < REFRESH).map(|(_, v)| v.clone())) {
        return v;
    }
    let v = app
        .session
        .execute("audio.cacheStatus", json!({"layers": [layer.id.0], "queue": true}))
        .ok()
        .and_then(|r| r["effects"].as_array().and_then(|a| a.iter().find(|e| e["effect"] == uid).cloned()))
        .unwrap_or(Value::Null);
    SEEN.with(|s| s.borrow_mut().insert(uid, (now, v.clone())));
    v
}

/// The status line of a row (and whether it reports a problem).
pub fn status_text(row: &Value) -> (String, bool) {
    match row["state"].as_str() {
        Some("ready") => (tr("Ready").to_string(), false),
        Some("failed") => (tr_args("Plays unprocessed: {}", &[&row["why"].as_str().unwrap_or("")]), true),
        Some("unsupported") => (tr("Not supported on grouped clips").to_string(), true),
        Some(_) => {
            let pct = format!("{:.0}", row["progress"].as_f64().unwrap_or(0.0) * 100.0);
            (tr_args("Processing audio… {} %", &[&pct]), false)
        }
        None => (String::new(), false),
    }
}

/// The header of cached effect `g` on `layer` (see the module docs).
#[allow(clippy::too_many_arguments)]
pub fn header(app: &mut EffectcraftApp, ui: &mut egui::Ui, p: &egui::Painter, layer: &Layer, g: &PropGroup, r: Rect, actions: &mut Actions) {
    let t = app.tokens;
    let uid = g.uid;
    let st = row(app, ui, layer, uid);
    let (text, problem) = status_text(&st);
    let mut x = r.min.x + 24.0;
    if st["state"] == "failed" {
        let b = Rect::from_min_size(pos2(x, r.min.y + 3.0), vec2(64.0, 22.0));
        let label = tr("Retry");
        if widgets::text_button(ui, b, label, false, &t, egui::Id::unique(("audio-cache-retry", uid))).clicked() {
            actions.push(("audio.buildCache".into(), json!({"layers": [layer.id.0], "effect": uid})));
            SEEN.with(|s| s.borrow_mut().remove(&uid));
        }
        app.auto.add(&format!("effectControls.audioCache.{uid}.retry"), b, label);
        x = b.max.x + 8.0;
    }
    let sr = Rect::from_min_size(pos2(x, r.min.y + 6.0), vec2((r.max.x - x).max(40.0), 16.0));
    p.text(pos2(sr.min.x, sr.center().y), Align2::LEFT_CENTER, &text, Tokens::ui(11.5), if problem { t.warning } else { t.text_dim });
    app.auto.add(&format!("effectControls.audioCache.{uid}.status"), sr, &text);
    if !matches!(st["state"].as_str(), Some("ready" | "failed" | "unsupported")) {
        ui.ctx().request_repaint_after(std::time::Duration::from_millis(250));
    }
}
