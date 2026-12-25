//! Edit ▸ Purge ▸ AI Caches... and AI Engine ▸ Storage ▸ Purge All ask first:
//! the prompt says how much goes, which caches it takes (with their sizes) and which stay, from the
//! command's own dry run (`cache.purge {dryRun: true}`). One kind's Purge button, a purge with
//! nothing to delete, and agents running `cache.purge` with `engine.execute` are never asked
//! (they can ask with `dryRun` first).
//!
//! Automation ids: `dialog.purgeCaches.purge`, `dialog.purgeCaches.cancel`.

use egui::{Color32, RichText, vec2};
use serde_json::Value;

use crate::theme::Tokens;
use crate::{Dialog, EffectcraftApp};

const COMMAND: &str = "cache.purge";

/// The purge waiting on the prompt: its params and its dry run.
#[derive(Clone, Debug, Default)]
pub struct Pending {
    pub command: Option<(Value, Value)>,
}

/// One kind or several: a purge of `ai` (or no kind) or `all` asks.
fn asks(params: &Value) -> bool {
    params.get("dryRun").and_then(Value::as_bool) != Some(true) && matches!(params.get("kind").and_then(Value::as_str), None | Some("ai" | "all"))
}

/// Whether command `id` with `params` needs the prompt first. When it does, the prompt opens
/// holding the command and the caller must not run it. `Err` when the dry run fails (the disk
/// caches are off), with the message.
pub fn guard(app: &mut EffectcraftApp, id: &str, params: &Value) -> Result<bool, String> {
    if id != COMMAND || !asks(params) {
        return Ok(false);
    }
    let mut dry = params.as_object().cloned().unwrap_or_default();
    dry.insert("dryRun".into(), Value::Bool(true));
    let plan = app.session.execute(COMMAND, Value::Object(dry)).map_err(|e| e.to_string())?;
    if plan["total"].as_u64().unwrap_or(0) == 0 {
        return Ok(false);
    }
    app.dialog_state.purge_caches.command = Some((params.clone(), plan));
    app.dialog = Some(Dialog::PurgeCaches);
    Ok(true)
}

/// The prompt's lines: the question, one line per kind with something to delete, what stays.
fn lines(plan: &Value) -> (String, Vec<String>, Option<String>) {
    let what = plan["what"].as_str().unwrap_or("caches");
    let question = format!("Delete {} of {what}?", plan["totalText"].as_str().unwrap_or("?"));
    let kinds = plan["kinds"]
        .as_array()
        .map(|ks| {
            ks.iter()
                .filter(|k| k["bytes"].as_u64().unwrap_or(0) > 0)
                .map(|k| format!("{}: {}", k["label"].as_str().unwrap_or("?"), k["text"].as_str().unwrap_or("?")))
                .collect()
        })
        .unwrap_or_default();
    let kept: Vec<&str> =
        plan["kept"].as_array().map(|ks| ks.iter().filter_map(Value::as_str).filter(|id| *id != "jobs").filter_map(label).collect()).unwrap_or_default();
    let kept = (!kept.is_empty()).then(|| format!("Kept: {}.", kept.join(", ")));
    (question, kinds, kept)
}

fn label(id: &str) -> Option<&'static str> {
    effectcraft_cachestore::Kind::from_id(id).map(|k| k.info().label)
}

pub fn show(app: &mut EffectcraftApp, ctx: &egui::Context, t: &Tokens) {
    let Some((_, plan)) = app.dialog_state.purge_caches.command.clone() else {
        app.dialog = None;
        return;
    };
    let (question, kinds, kept) = lines(&plan);
    let title = if plan["what"] == "all caches" { "Purge All Caches" } else { "Purge AI Caches" };
    let mut answer: Option<bool> = None;
    super::dialogs::modal_vertical(ctx, title, vec2(460.0, 250.0), t, |ui| {
        let r = ui.label(RichText::new(&question).color(t.tab_text_active));
        app.auto.add("dialog.purgeCaches.question", r.rect, &question);
        ui.add_space(6.0);
        egui::ScrollArea::vertical().max_height(150.0).show(ui, |ui| {
            for k in &kinds {
                ui.label(RichText::new(format!("•  {k}")).color(t.tab_text_active));
            }
        });
        if let Some(kept) = &kept {
            ui.add_space(4.0);
            ui.label(RichText::new(kept).color(t.text_dim).size(11.0));
        }
        ui.label(RichText::new("Everything purged is rebuilt when needed; AI results take time to compute again.").color(t.text_dim).size(11.0));
        ui.add_space(14.0);
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let r = ui.add(egui::Button::new(RichText::new("  Purge  ").color(Color32::WHITE)).fill(t.danger));
            app.auto.add("dialog.purgeCaches.purge", r.rect, "Purge");
            if r.clicked() {
                answer = Some(true);
            }
            let r = ui.button("Cancel");
            app.auto.add("dialog.purgeCaches.cancel", r.rect, "Cancel");
            if r.clicked() {
                answer = Some(false);
            }
        });
    });
    if answer.is_none() && ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
        answer = Some(false);
    }
    if let Some(go) = answer {
        finish(app, ctx, go);
    }
}

/// The prompt's answer: Cancel (`false`) deletes nothing, Purge runs the held command.
fn finish(app: &mut EffectcraftApp, ctx: &egui::Context, go: bool) {
    app.dialog = None;
    let Some((params, _)) = app.dialog_state.purge_caches.command.take() else { return };
    if go {
        // An error is already in the status bar.
        let _ = crate::menus::run_engine(app, ctx, COMMAND, params);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn only_multi_kind_purges_ask() {
        assert!(asks(&json!({})) && asks(&json!({"kind": "ai"})) && asks(&json!({"kind": "all", "keepDepth": true})));
        assert!(!asks(&json!({"kind": "depth"})) && !asks(&json!({"kind": "ai", "dryRun": true})));
    }

    #[test]
    fn the_prompt_names_sizes_and_what_stays() {
        let plan = json!({
            "what": "AI caches", "totalText": "7.7 GB", "total": 1,
            "kinds": [{"label": "Depth maps", "bytes": 5, "text": "5 B"}, {"label": "Upscaled frames", "bytes": 0, "text": "0 B"}],
            "kept": ["render", "conformedAudio", "peaks"],
        });
        let (q, kinds, kept) = lines(&plan);
        assert_eq!(q, "Delete 7.7 GB of AI caches?");
        assert_eq!(kinds, ["Depth maps: 5 B"]);
        assert_eq!(kept.as_deref(), Some("Kept: Render cache, Conformed audio, Waveform peaks."));
    }
}
