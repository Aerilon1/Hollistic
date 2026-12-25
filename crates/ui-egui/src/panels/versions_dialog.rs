//! The Make Versions dialog (Composition ▸ Make Versions…): which aspect ratios to
//! make (the comp's own and the ones it already has a version of are off) and what each layer does
//! in the versions: Shared (the master's placement), Fit (its own place, fitted: titles) or Fill
//! (its own place, covering the frame: backgrounds). The choices come from `comp.versionsInfo`
//! (its defaults pre-set); OK runs `comp.makeVersions` with them.
//!
//! Automation ids: `dialog.versions.ratio.<n>`, `dialog.versions.role.<layer id>` (and
//! `….<layer id>.<role>` for the choices), `dialog.versions.ok`, `dialog.versions.cancel`.

use crate::i18n::tr;
use effectcraft_engine::project::ItemId;
use egui::{Color32, vec2};
use serde_json::{Value, json};

use crate::theme::Tokens;
use crate::{Dialog, EffectcraftApp};

const COMMAND: &str = "comp.makeVersions";
const ROLES: [(&str, &str); 3] = [("shared", "Shared"), ("fit", "Own place, fit"), ("fill", "Own place, fill")];

/// One aspect ratio the dialog offers.
#[derive(Clone, Debug, Default)]
pub struct Ratio {
    pub aspect: String,
    pub size: (u64, u64),
    pub on: bool,
    /// The comp's own aspect or one it has a version of.
    pub taken: bool,
}

/// One layer of the master and its role.
#[derive(Clone, Debug, Default)]
pub struct Row {
    pub layer: u64,
    pub name: String,
    pub role: String,
    pub can: bool,
}

#[derive(Clone, Debug, Default)]
pub struct Draft {
    pub ratios: Vec<Ratio>,
    pub rows: Vec<Row>,
    /// The project (its epoch) and comp the dialog was opened for.
    pub target: Option<(u64, ItemId)>,
}

fn target(app: &EffectcraftApp) -> Option<(u64, ItemId)> {
    Some((app.session.script_ui.project_epoch, app.session.active_comp_id()?))
}

/// The draft for the active comp, from `comp.versionsInfo`.
fn draft(app: &mut EffectcraftApp) -> Result<Draft, String> {
    let t = target(app).ok_or("no sequence or composition is open")?;
    let info = app.session.execute("comp.versionsInfo", json!({"comp": t.1.0})).map_err(|e| e.to_string())?;
    let list = |k: &str| info[k].as_array().cloned().unwrap_or_default();
    let ratios = list("ratios")
        .iter()
        .map(|r| {
            let taken = r["own"] == json!(true) || r["exists"] == json!(true);
            Ratio {
                aspect: r["aspect"].as_str().unwrap_or_default().to_string(),
                size: (r["width"].as_u64().unwrap_or(0), r["height"].as_u64().unwrap_or(0)),
                on: !taken,
                taken,
            }
        })
        .collect();
    let rows = list("layers")
        .iter()
        .map(|l| Row {
            layer: l["layer"].as_u64().unwrap_or(0),
            name: l["name"].as_str().unwrap_or_default().to_string(),
            role: l["role"].as_str().unwrap_or("shared").to_string(),
            can: l["canOverride"] == json!(true),
        })
        .collect();
    Ok(Draft { ratios, rows, target: Some(t) })
}

/// Open the dialog for the active comp.
pub fn open(app: &mut EffectcraftApp) -> Result<(), String> {
    app.dialog_state.versions = draft(app)?;
    app.dialog = Some(Dialog::MakeVersions);
    Ok(())
}

/// The command's parameters for the draft.
pub fn params(d: &Draft) -> Value {
    let ratios: Vec<&str> = d.ratios.iter().filter(|r| r.on && !r.taken).map(|r| r.aspect.as_str()).collect();
    let layers: Vec<Value> = d.rows.iter().filter(|r| r.can && r.role != "shared").map(|r| json!({"layer": r.layer, "role": r.role})).collect();
    json!({"comp": d.target.map(|t| t.1.0), "ratios": ratios, "layers": layers})
}

pub fn dialog(app: &mut EffectcraftApp, ctx: &egui::Context, t: &Tokens) {
    let mut d = app.dialog_state.versions.clone();
    if target(app) != d.target {
        app.ui.status = tr("Make Versions closed: the composition changed").to_string();
        app.dialog = None;
        return;
    }
    let (mut ok, mut close) = (false, false);
    super::dialogs::modal(ctx, "Make Versions", vec2(460.0, 420.0), t, |ui| {
        ui.label(egui::RichText::new(tr("Versions follow this composition: an edit to a shared layer shows in all of them.")).color(t.text_dim).size(11.0));
        ui.add_space(8.0);
        ui.label(egui::RichText::new(tr("Aspect ratios")).color(t.tab_text_active));
        ui.horizontal(|ui| {
            for (i, r) in d.ratios.iter_mut().enumerate() {
                let label = format!("{} ({}×{})", r.aspect, r.size.0, r.size.1);
                let resp = ui.add_enabled(!r.taken, egui::Checkbox::new(&mut r.on, label.as_str()));
                app.auto.add_response(&format!("dialog.versions.ratio.{i}"), &resp, &label);
            }
        });
        ui.add_space(10.0);
        ui.label(egui::RichText::new(tr("Layers")).color(t.tab_text_active));
        egui::ScrollArea::vertical().max_height(250.0).show(ui, |ui| {
            egui::Grid::new("versions-layers").num_columns(2).spacing([14.0, 6.0]).show(ui, |ui| {
                for row in d.rows.iter_mut().filter(|r| r.can) {
                    ui.label(&row.name);
                    let shown = ROLES.iter().find(|(id, _)| *id == row.role).map_or("Shared", |(_, l)| l);
                    let combo = craft_ui::ComboBox::from_id_salt(("versions-role", row.layer)).selected_text(tr(shown)).show_ui(ui, |ui| {
                        for (id, label) in ROLES {
                            let item = ui.selectable_value(&mut row.role, id.to_string(), tr(label));
                            app.auto.add(&format!("dialog.versions.role.{}.{id}", row.layer), item.rect, label);
                        }
                    });
                    app.auto.add_response(&format!("dialog.versions.role.{}", row.layer), &combo.response, &format!("{} role", row.name));
                    ui.end_row();
                }
            });
        });
        ui.add_space(12.0);
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let any = d.ratios.iter().any(|r| r.on && !r.taken);
            let b = ui.add_enabled(any, egui::Button::new(egui::RichText::new(tr("   OK   ")).color(Color32::WHITE)).fill(t.accent));
            app.auto.add_response("dialog.versions.ok", &b, "OK");
            ok |= b.clicked();
            let c = ui.button(tr("Cancel"));
            app.auto.add_response("dialog.versions.cancel", &c, "Cancel");
            close |= c.clicked();
        });
    });
    app.dialog_state.versions = d.clone();
    if ok {
        if let Err(e) = app.session.execute(COMMAND, params(&d)) {
            app.ui.status = e.to_string();
        }
        close = true;
    }
    if close {
        app.dialog = None;
    }
}

/// Menu routing: Make Versions without parameters opens the dialog. Returns true when it did.
pub fn route(app: &mut EffectcraftApp, id: &str, params: &Value) -> Result<bool, String> {
    if id != COMMAND || !params.as_object().is_none_or(|m| m.is_empty()) {
        return Ok(false);
    }
    open(app).map(|_| true)
}
