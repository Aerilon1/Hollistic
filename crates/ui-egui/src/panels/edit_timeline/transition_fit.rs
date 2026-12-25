//! The alignment choice (Centre / Start / End at Cut) of Window ▸ Transitions, and the
//! dialog a refused transition (the handles are too short) opens: Shorten to fit, Use a frame hold.

use egui::vec2;
use serde_json::{Value, json};

use crate::EffectcraftApp;

/// A transition the handles were too short for: its command, to run again with a `fit`.
#[derive(Clone, Debug)]
struct Refused {
    params: Value,
    why: String,
}

fn refused_id() -> egui::Id {
    egui::Id::unique("transition-fit-refused")
}

fn align_id() -> egui::Id {
    egui::Id::unique("transitions-align")
}

/// The alignment the Transitions panel has chosen: `None` centres the transition on the cut as far
/// as the handles allow; `"start"` / `"end"` start / end it at the cut.
pub fn chosen_align(ctx: &egui::Context) -> Option<&'static str> {
    match ctx.data(|d| d.get_temp::<u8>(align_id())).unwrap_or(0) {
        1 => Some("start"),
        2 => Some("end"),
        _ => None,
    }
}

pub fn set_align(ctx: &egui::Context, which: u8) {
    ctx.data_mut(|d| d.insert_temp(align_id(), which.min(2)));
}

/// A tile's command with the panel's alignment on it (a transition only; an explicit `align` stays).
pub fn with_align(ctx: &egui::Context, (id, mut p): (String, Value)) -> (String, Value) {
    if id == "clip.transition"
        && let Some(a) = chosen_align(ctx)
        && let Some(o) = p.as_object_mut()
    {
        o.entry("align").or_insert(json!(a));
    }
    (id, p)
}

/// Called with the result of every `clip.transition` the UI runs: a refusal for short handles (and
/// a many-cut call that skipped some) opens the dialog; the reply's message goes to the status line.
pub fn after(ctx: &egui::Context, app: &mut EffectcraftApp, params: &Value, r: &Result<Value, String>) {
    if params.get("remove").and_then(Value::as_bool) == Some(true) || params.get("fit").is_some() {
        return;
    }
    match r {
        Err(e) if e.contains("no room for the transition without moving clips") => {
            let ask = Refused { params: params.clone(), why: e.clone() };
            ctx.data_mut(|d| d.insert_temp(refused_id(), ask));
        }
        Ok(v) => {
            if let Some(m) = v.get("message").and_then(Value::as_str) {
                app.ui.status = m.to_string();
                let skipped = v.get("skipped").cloned().unwrap_or(Value::Null);
                if skipped.as_array().is_some_and(|a| !a.is_empty()) {
                    let mut p = params.clone();
                    p["layers"] = skipped;
                    if let Some(o) = p.as_object_mut() {
                        o.remove("layer");
                        o.remove("edge"); // the skipped ids are the clips after the cuts already
                    }
                    ctx.data_mut(|d| d.insert_temp(refused_id(), Refused { params: p, why: m.to_string() }));
                }
            }
        }
        Err(_) => {}
    }
}

/// Drawn every frame by [`super::frame`].
pub(super) fn dialog(app: &mut EffectcraftApp, ctx: &egui::Context) {
    let Some(ask) = ctx.data(|d| d.get_temp::<Refused>(refused_id())) else { return };
    let t = app.tokens;
    let mut pick: Option<Option<&'static str>> = None;
    super::dialogs::modal(ctx, "Transition Needs Longer Handles", vec2(480.0, 200.0), &t, |ui| {
        ui.label(&ask.why);
        ui.add_space(10.0);
        ui.horizontal(|ui| {
            for (label, id, fit) in [("Shorten to fit", "transition.fit.shorten", "shorten"), ("Use a frame hold", "transition.fit.hold", "hold")] {
                let b = ui.add(egui::Button::new(label).min_size(vec2(130.0, 28.0)));
                app.auto.add(id, b.rect, label);
                if b.clicked() {
                    pick = Some(Some(fit));
                }
            }
            let cancel = ui.add(egui::Button::new("Cancel").min_size(vec2(90.0, 28.0)));
            app.auto.add("transition.fit.cancel", cancel.rect, "Cancel");
            if cancel.clicked() || ui.input(|i| i.key_pressed(egui::Key::Escape)) {
                pick = Some(None);
            }
        });
    });
    let Some(choice) = pick else { return };
    ctx.data_mut(|d| d.remove::<Refused>(refused_id()));
    if let Some(fit) = choice {
        let mut p = ask.params;
        p["fit"] = json!(fit);
        if let Err(e) = crate::menus::invoke(app, ctx, "clip.transition", p) {
            app.ui.status = e;
        }
    }
}
