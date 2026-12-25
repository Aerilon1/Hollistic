//! Edit ▸ Clean Up ▸ Auto Clip… — a floating dialog with a live list of the cuts.
//!
//! Opening it starts the analysis of the open sequence's picture (or, in a classic comp, the
//! selected footage or precomp layer) in the background (`edit.autoClipAnalyze`, Window ▸
//! Progress). The sensitivity slider asks `edit.autoClipPreview` for the cuts at once (the
//! scores are kept); each cut is listed with pictures of the frames before and after it (click
//! one to put the playhead there). Apply runs `edit.autoClip` with the same settings: one undo
//! step.

use std::collections::HashMap;

use effectcraft_engine::commands::auto_clip::{self, Method};
use egui::{Color32, Rect, Sense, pos2, vec2};
use serde_json::{Value, json};

use crate::EffectcraftApp;

const METHODS: [(Method, &str); 2] = [(Method::Fast, "Fast (no model)"), (Method::Model, "Accurate (AI scene-change model)")];
const APPLIES: [(&str, &str); 2] = [("split", "Split the clips"), ("markers", "Add markers")];

/// The open dialog.
#[derive(Clone)]
struct AutoClip {
    comp: u64,
    /// A classic comp's layer (`None`: the sequence's picture).
    layer: Option<u64>,
    /// What is analysed, for the text.
    name: String,
    method: Method,
    sensitivity: f64,
    apply: usize,
    /// Parameters of the last preview (asked again when they change).
    asked: Option<Value>,
    preview: Option<Value>,
    /// The analysis of the current method was started (a failed one isn't restarted by itself).
    started: bool,
    textures: HashMap<usize, egui::TextureHandle>,
}

fn state_id() -> egui::Id {
    egui::Id::unique("cleanup-autoclip")
}

/// Open the dialog on the active sequence, or on the selected footage/precomp layer of a comp.
pub fn open(app: &mut EffectcraftApp, ctx: &egui::Context) -> Result<(), String> {
    let s = &app.session;
    let cid = s.active_comp_id().ok_or("no sequence or composition is open")?;
    let comp = s.project.comp(cid).ok_or("no sequence or composition is open")?;
    let (layer, name) = if comp.edit.is_some() {
        (None, s.project.item(cid).map(|i| i.name.clone()).unwrap_or_default())
    } else {
        let l = s
            .state
            .selected_layers
            .iter()
            .filter_map(|l| comp.layer(*l))
            .find(|l| {
                l.source.item().is_some_and(|i| {
                    s.project.comp(i).is_some()
                        || matches!(s.project.item(i).map(|x| &x.kind), Some(effectcraft_engine::project::ItemKind::Footage(f)) if f.has_video)
                })
            })
            .ok_or("select a media or grouped clip (or open a timeline)")?;
        (Some(l.id.0), l.name.clone())
    };
    let mut st = AutoClip {
        comp: cid.0,
        layer,
        name,
        method: Method::Fast,
        sensitivity: Method::Fast.default_sensitivity(),
        apply: 0,
        asked: None,
        preview: None,
        started: false,
        textures: HashMap::new(),
    };
    analyse(app, &mut st)?;
    ctx.data_mut(|d| d.insert_temp(state_id(), st));
    Ok(())
}

fn target(st: &AutoClip) -> Value {
    let mut p = json!({"comp": st.comp, "method": st.method.name()});
    if let Some(l) = st.layer {
        p["layer"] = json!(l);
    }
    p
}

fn params(st: &AutoClip) -> Value {
    let mut p = target(st);
    p["sensitivity"] = json!(st.sensitivity);
    p
}

fn analyse(app: &mut EffectcraftApp, st: &mut AutoClip) -> Result<(), String> {
    st.started = true;
    // A new analysis (the comp changed) has new pictures for the same frames.
    st.textures.clear();
    app.session.execute("edit.autoClipAnalyze", target(st)).map(|_| ()).map_err(|e| e.to_string())
}

/// `secs` as `m:ss.cc`.
fn clock(secs: f64) -> String {
    let c = (secs.max(0.0) * 100.0).round() as u64;
    format!("{}:{:02}.{:02}", c / 6000, c / 100 % 60, c % 100)
}

/// The picture of `frame`, made into a texture once.
fn texture(ctx: &egui::Context, st: &mut AutoClip, frame: usize) -> Option<egui::TextureHandle> {
    if let Some(t) = st.textures.get(&frame) {
        return Some(t.clone());
    }
    let th = auto_clip::thumbnail(st.comp, st.layer, st.method, frame)?;
    let img = egui::ColorImage::from_rgba_unmultiplied([th.width as usize, th.height as usize], &th.rgba);
    let t = ctx.load_texture(format!("autoclip-{}-{frame}", st.method.name()), img, egui::TextureOptions::LINEAR);
    st.textures.insert(frame, t.clone());
    Some(t)
}

/// Every frame: draw the dialog while it is open.
pub fn frame(app: &mut EffectcraftApp, ctx: &egui::Context) {
    let Some(mut st) = ctx.data(|d| d.get_temp::<AutoClip>(state_id())) else { return };
    if app.session.project.comp(effectcraft_engine::project::ItemId(st.comp)).is_none() {
        ctx.data_mut(|d| d.remove::<AutoClip>(state_id()));
        return;
    }
    // Ask for the cuts when a setting changed, and while the analysis runs.
    let p = params(&st);
    let waiting = st.preview.as_ref().is_some_and(|v| v["analysed"] == false);
    if st.asked.as_ref() != Some(&p) || waiting || st.preview.is_none() {
        match app.session.execute("edit.autoClipPreview", p.clone()) {
            Ok(v) => {
                // Not analysed yet for this method, or the comp changed since: analyse (once;
                // a failed analysis waits for "Analyse again").
                let changed = st.preview.as_ref().is_some_and(|p| p["analysed"] == true);
                if v["analysed"] == false
                    && v["running"] == false
                    && (!st.started || changed)
                    && let Err(e) = analyse(app, &mut st)
                {
                    app.ui.status = e;
                }
                st.preview = Some(v);
            }
            Err(e) => app.ui.status = e.to_string(),
        }
        st.asked = Some(p);
        if waiting {
            ctx.request_repaint_after(std::time::Duration::from_millis(150));
        }
    }
    let t = app.tokens;
    let mut open = true;
    let (mut apply, mut cancel, mut again, mut seek) = (false, false, false, None);
    let method_before = st.method;
    egui::Window::new("Auto Clip")
        .id(egui::Id::unique("cleanup-autoclip-window"))
        .open(&mut open)
        .collapsible(false)
        .resizable(false)
        .default_width(400.0)
        .anchor(egui::Align2::RIGHT_TOP, vec2(-24.0, 64.0))
        .show(ctx, |ui| {
            let what = if st.layer.is_some() { format!("layer “{}”", st.name) } else { format!("sequence “{}”", st.name) };
            ui.label(egui::RichText::new(format!("Finds the scene cuts in {what} and cuts there.")).color(t.text_dim));
            ui.add_space(6.0);
            egui::Grid::new("cleanup-autoclip-grid").num_columns(2).spacing([10.0, 6.0]).show(ui, |ui| {
                ui.label("Method");
                let cur = METHODS.iter().find(|m| m.0 == st.method).map_or("", |m| m.1);
                let r = craft_ui::ComboBox::from_id_salt("cleanup-autoclip-method").selected_text(cur).show_ui(ui, |ui| {
                    for (m, l) in METHODS {
                        ui.selectable_value(&mut st.method, m, l);
                    }
                });
                app.auto.add("autoclip.method", r.response.rect, "Method");
                ui.end_row();
                ui.label("Sensitivity");
                let r = ui
                    .add(egui::Slider::new(&mut st.sensitivity, 0.0..=100.0).step_by(1.0))
                    .on_hover_text("Higher finds more cuts (threshold 1 − sensitivity/100)");
                app.auto.add("autoclip.sensitivity", r.rect, "Sensitivity");
                ui.end_row();
                ui.label("Apply as");
                let r = craft_ui::ComboBox::from_id_salt("cleanup-autoclip-apply").selected_text(APPLIES[st.apply.min(1)].1).show_ui(ui, |ui| {
                    for (i, (_, l)) in APPLIES.iter().enumerate() {
                        ui.selectable_value(&mut st.apply, i, *l);
                    }
                });
                app.auto.add("autoclip.apply", r.response.rect, "Apply as");
                ui.end_row();
            });
            // Accurate needs the Scene cut finder add-on: offered here.
            if st.method == Method::Model {
                crate::panels::addons::feature(app, ui, "scene-cuts", "autoclip");
            }
            ui.add_space(6.0);
            let (status, ready) = match &st.preview {
                Some(v) if v["analysed"] == false && v["running"] == true => match v["fraction"].as_f64() {
                    Some(f) => (format!("Finding cuts… {:.0} %", f * 100.0), false),
                    None => ("Finding cuts…".to_string(), false),
                },
                Some(v) if v["analysed"] == false => ("The analysis stopped (Window > Progress has the message).".to_string(), false),
                Some(v) => match v["count"].as_u64().unwrap_or(0) {
                    0 => ("No cuts at this sensitivity.".to_string(), false),
                    n => (format!("{n} cut{} in {} frames", if n == 1 { "" } else { "s" }, v["frames"].as_u64().unwrap_or(0)), true),
                },
                None => (String::new(), false),
            };
            let r = ui.label(egui::RichText::new(&status).color(t.text));
            app.auto.add("autoclip.status", r.rect, &status);
            if st.preview.as_ref().is_some_and(|v| v["analysed"] == false && v["running"] == false) {
                let b = ui.button("Analyse again");
                app.auto.add("autoclip.again", b.rect, "Analyse again");
                again = b.clicked();
            }
            // The cuts, each with the frames either side of it.
            let cuts: Vec<(usize, f64, f64)> = st
                .preview
                .as_ref()
                .and_then(|v| v["cuts"].as_array())
                .map(|a| a.iter().filter_map(|c| Some((c["frame"].as_u64()? as usize, c["time"].as_f64()?, c["score"].as_f64().unwrap_or(0.0)))).collect())
                .unwrap_or_default();
            if !cuts.is_empty() {
                ui.add_space(4.0);
                egui::ScrollArea::vertical().max_height(240.0).id_salt("cleanup-autoclip-list").show(ui, |ui| {
                    for (i, (f, time, score)) in cuts.iter().enumerate() {
                        let row = ui.horizontal(|ui| {
                            for k in [f.saturating_sub(1), *f] {
                                let (r, _) = ui.allocate_exact_size(vec2(auto_clip::THUMB_W as f32 * 0.75, 40.5), Sense::hover());
                                match texture(ctx, &mut st, k) {
                                    Some(tex) => {
                                        ui.painter().image(tex.id(), r, Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)), Color32::WHITE);
                                    }
                                    None => {
                                        ui.painter().rect_filled(r, 2.0, t.field_bg);
                                    }
                                }
                            }
                            ui.label(egui::RichText::new(format!("{}  ·  {:.2}", clock(*time), score)).monospace());
                        });
                        let r = ui.interact(row.response.rect, egui::Id::unique(("autoclip-cut", i)), Sense::click());
                        app.auto.add(&format!("autoclip.cut.{i}"), r.rect, &clock(*time));
                        if r.clicked() {
                            seek = Some(*time);
                        }
                    }
                });
            }
            ui.add_space(8.0);
            ui.horizontal(|ui| {
                let b = ui.add_enabled(ready, egui::Button::new(egui::RichText::new("Apply").strong()).fill(t.accent).min_size(vec2(96.0, 26.0)));
                app.auto.add("autoclip.ok", b.rect, "Apply");
                apply = b.clicked();
                let c = ui.add(egui::Button::new("Cancel").min_size(vec2(80.0, 26.0)));
                app.auto.add("autoclip.cancel", c.rect, "Cancel");
                cancel = c.clicked();
            });
        });
    if st.method != method_before {
        st.sensitivity = st.method.default_sensitivity();
        st.textures.clear();
        st.preview = None;
        st.asked = None;
        st.started = false;
    }
    if again {
        st.preview = None;
        if let Err(e) = analyse(app, &mut st) {
            app.ui.status = e;
        }
    }
    if let Some(time) = seek {
        let _ = app.session.execute("time.set", json!({"time": time}));
    }
    if apply {
        let mut p = params(&st);
        p["apply"] = json!(APPLIES[st.apply.min(1)].0);
        match crate::menus::invoke(app, ctx, "edit.autoClip", p) {
            Ok(v) => {
                let n = v["cuts"].as_array().map_or(0, Vec::len);
                app.ui.status = if APPLIES[st.apply.min(1)].0 == "markers" { format!("Marked {n} scene cut(s)") } else { format!("Split at {n} scene cut(s)") };
                // Linked clips left whole because one half is on a locked track.
                let skipped = v["skipped"].as_array().map_or(0, Vec::len);
                if skipped > 0 {
                    app.ui.status.push_str(&format!("; {skipped} linked clip group(s) left whole (a locked track)"));
                }
            }
            Err(e) => app.ui.status = e,
        }
        ctx.data_mut(|d| d.remove::<AutoClip>(state_id()));
        return;
    }
    if !open || cancel || ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
        ctx.data_mut(|d| d.remove::<AutoClip>(state_id()));
        return;
    }
    ctx.data_mut(|d| d.insert_temp(state_id(), st));
}

#[cfg(test)]
mod tests {
    use effectcraft_engine::Session;
    use serde_json::json;

    use crate::panels::forms::{self, FieldKind};
    use crate::{Dialog, EffectcraftApp};

    fn choices(app: &EffectcraftApp, key: &str) -> Vec<String> {
        app.dialog_state
            .form
            .fields
            .iter()
            .find(|f| f.key == key)
            .and_then(|f| match &f.kind {
                FieldKind::Choice { options, .. } => Some(options.iter().map(|o| o.0.clone()).collect()),
                _ => None,
            })
            .unwrap_or_default()
    }

    /// Remove Dead Frames offers the four methods; AI Protected Regions offers the
    /// other layers (not the selected one) and sets the chosen one.
    #[test]
    fn dead_frame_and_protected_region_forms_offer_their_choices() {
        let mut s = Session::default();
        s.execute("project.setup", json!({"kind": "comp", "name": "Comp", "width": 64, "height": 36, "frameRate": 30, "duration": 10})).unwrap();
        s.execute("layer.newSolid", json!({"name": "Clip"})).unwrap();
        s.execute("layer.newSolid", json!({"name": "HUD"})).unwrap();
        let comp = s.active_comp().unwrap();
        let clip = comp.layers.iter().find(|l| l.name == "Clip").unwrap().id.0;
        s.execute("layer.select", json!({"layers": [clip]})).unwrap();
        let mut app = EffectcraftApp::new(s);
        assert!(forms::open_form(&mut app, "footage.removeDeadFrames", &json!({})));
        assert_eq!(app.dialog, Some(Dialog::Form));
        assert_eq!(
            choices(&app, "method"),
            ["SSIM (ignores grain)", "MSE (exact holds)", "VMAF-lite (detail and motion)", "FlowNetS (AI optical flow)", "On twos / threes (cadence)"]
        );
        let methods: Vec<serde_json::Value> = match &app.dialog_state.form.fields[0].kind {
            FieldKind::Choice { options, .. } => options.iter().map(|o| o.1.clone()).collect(),
            _ => vec![],
        };
        assert_eq!(methods, [json!("ssim"), json!("mse"), json!("vmaf"), json!("flownets"), json!("cadence")]);
        assert!(forms::open_form(&mut app, "layer.aiProtect", &json!({})));
        let c = choices(&app, "mask");
        assert_eq!(c.first().map(String::as_str), Some("None"));
        assert!(c.iter().any(|x| x.ends_with("HUD")), "{c:?}");
        assert!(!c.iter().any(|x| x.ends_with("Clip")), "the selected layer itself isn't offered: {c:?}");
        let hud = c.iter().position(|x| x.ends_with("HUD")).unwrap();
        if let Some(f) = app.dialog_state.form.fields.iter_mut().find(|f| f.key == "mask")
            && let FieldKind::Choice { sel, .. } = &mut f.kind
        {
            *sel = hud;
        }
        let r = app.session.execute("layer.aiProtect", app.dialog_state.form.params()).unwrap();
        assert!(r["mask"].is_u64(), "{r}");
    }

    /// Picking FlowNetS in Remove Dead Frames moves the untouched sensitivity
    /// to its default (20) and back (35); a typed value stays.
    #[test]
    fn dead_frame_sensitivity_follows_the_method_until_typed() {
        let mut s = Session::default();
        s.execute("project.setup", json!({"kind": "comp", "name": "Comp", "width": 64, "height": 36, "frameRate": 30, "duration": 10})).unwrap();
        let mut app = EffectcraftApp::new(s);
        assert!(forms::open_form(&mut app, "footage.removeDeadFrames", &json!({})));
        let pick = |f: &mut forms::Form, i: usize| {
            if let Some(FieldKind::Choice { sel, .. }) = f.fields.iter_mut().find(|x| x.key == "method").map(|x| &mut x.kind) {
                *sel = i;
            }
        };
        let sens = |f: &forms::Form| match f.fields.iter().find(|x| x.key == "sensitivity").map(|x| &x.kind) {
            Some(FieldKind::Number { value, .. }) => *value,
            _ => f64::NAN,
        };
        let mut before = app.dialog_state.form.clone();
        // A new run starts with VMAF-lite at 2 (SSIM at 35 reduced talking clips to one frame).
        assert_eq!(sens(&before), 2.0);
        let selected = |f: &forms::Form| match f.fields.iter().find(|x| x.key == "method").map(|x| &x.kind) {
            Some(FieldKind::Choice { options, sel }) => options.get(*sel).map(|o| o.1.clone()),
            _ => None,
        };
        assert_eq!(selected(&before), Some(json!("vmaf")));
        let mut f = before.clone();
        pick(&mut f, 3);
        forms::dedup_sensitivity_follows_method(&before, &mut f);
        assert_eq!(sens(&f), 20.0, "FlowNetS");
        before = f.clone();
        pick(&mut f, 2);
        forms::dedup_sensitivity_follows_method(&before, &mut f);
        assert_eq!(sens(&f), 2.0, "VMAF-lite");
        before = f.clone();
        pick(&mut f, 0);
        forms::dedup_sensitivity_follows_method(&before, &mut f);
        assert_eq!(sens(&f), 1.0, "SSIM");
        before = f.clone();
        pick(&mut f, 2);
        forms::dedup_sensitivity_follows_method(&before, &mut f);
        assert_eq!(sens(&f), 2.0, "and back to VMAF-lite");
        if let Some(FieldKind::Number { value, .. }) = f.fields.iter_mut().find(|x| x.key == "sensitivity").map(|x| &mut x.kind) {
            *value = 50.0;
        }
        before = f.clone();
        pick(&mut f, 3);
        forms::dedup_sensitivity_follows_method(&before, &mut f);
        assert_eq!(sens(&f), 50.0, "a typed value stays");
    }

    // The Auto Captions Length test moved to `panels/captions/mod.rs` with the form.
}
