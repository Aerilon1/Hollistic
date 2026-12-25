//! Edit ▸ Clean Up ▸ Remove Filler Words… — a floating dialog listing every hit.
//!
//! Opening it measures the clips' audio (`edit.analyzeSilence`; held "um"s are found in the
//! level envelope) and asks `edit.fillerPreview` for the hits. Clips without a transcript get
//! a Transcribe button (`captions.generate` with `caption: false`). Each hit can be unchecked to
//! keep it; a row click moves the playhead there. The Edit timeline shades what goes in red
//! (through [`super::cleanup::draw_preview`]). Apply runs `edit.removeFillers`: one undo step.

use std::collections::BTreeSet;

use egui::{Color32, RichText, vec2};
use serde_json::{Value, json};

use crate::EffectcraftApp;

#[derive(Clone, Debug)]
struct Fillers {
    comp: u64,
    layers: Vec<u64>,
    fillers: bool,
    stutters: bool,
    discourse: bool,
    pad_ms: f64,
    with_pause: bool,
    join: usize,
    apply: usize,
    /// Hits the user keeps (unchecked), by id.
    keep: BTreeSet<String>,
    asked: Option<Value>,
    preview: Option<Value>,
}

const JOINS: [(&str, &str); 3] = [("jump", "Jump cut"), ("punchIn", "Punch-in (every second piece 108 %)"), ("dissolve", "Short dissolve")];
const APPLIES: [(&str, &str); 3] = [("delete", "Cut and close the gaps"), ("disable", "Disable (keep the gaps)"), ("markers", "Markers only")];

fn state_id() -> egui::Id {
    egui::Id::unique("cleanup-fillers")
}

/// Open the dialog on the active comp's selected clips (all clips with sound when none is).
pub fn open(app: &mut EffectcraftApp, ctx: &egui::Context) -> Result<(), String> {
    let cid = app.session.active_comp_id().ok_or("no sequence or composition is open")?;
    let layers: Vec<u64> = app.session.state.selected_layers.iter().map(|l| l.0).collect();
    let mut st = Fillers {
        comp: cid.0,
        layers,
        fillers: true,
        stutters: true,
        discourse: false,
        pad_ms: 30.0,
        with_pause: true,
        join: 0,
        apply: 0,
        keep: BTreeSet::new(),
        asked: None,
        preview: None,
    };
    let mut p = params(&st);
    if let Some(o) = p.as_object_mut() {
        o.retain(|k, _| k == "comp" || k == "layers" || k == "scope");
    }
    app.session.execute("edit.analyzeSilence", p).map_err(|e| e.to_string())?;
    st.asked = None;
    ctx.data_mut(|d| d.insert_temp(state_id(), st));
    Ok(())
}

fn target(st: &Fillers, p: &mut Value) {
    if st.layers.is_empty() {
        p["scope"] = json!("all");
    } else {
        p["layers"] = json!(st.layers);
    }
}

fn params(st: &Fillers) -> Value {
    let mut p = json!({
        "comp": st.comp,
        "fillers": st.fillers,
        "stutters": st.stutters,
        "discourse": st.discourse,
        "pad": st.pad_ms / 1000.0,
        "withPause": st.with_pause,
        "skip": st.keep.iter().collect::<Vec<_>>(),
        "join": JOINS[st.join.min(2)].0,
        "apply": APPLIES[st.apply.min(2)].0,
    });
    target(st, &mut p);
    p
}

fn clock(secs: f64) -> String {
    let s = secs.max(0.0);
    format!("{}:{:04.1}", (s / 60.0).floor() as u64, s % 60.0)
}

/// The ranges the Edit timeline shades for comp `comp` while the dialog is open.
pub fn preview_ranges(ctx: &egui::Context, comp: u64) -> Vec<(f64, f64)> {
    let Some(st) = ctx.data(|d| d.get_temp::<Fillers>(state_id())) else { return vec![] };
    if st.comp != comp {
        return vec![];
    }
    st.preview
        .as_ref()
        .and_then(|p| p["ranges"].as_array())
        .map(|a| a.iter().filter_map(|r| Some((r.get(0)?.as_f64()?, r.get(1)?.as_f64()?))).collect())
        .unwrap_or_default()
}

/// Every frame: draw the dialog while it is open.
pub fn frame(app: &mut EffectcraftApp, ctx: &egui::Context) {
    let list_open = crate::widgets::any_menu_open(ctx);
    let Some(mut st) = ctx.data(|d| d.get_temp::<Fillers>(state_id())) else { return };
    if app.session.project.comp(effectcraft_engine::project::ItemId(st.comp)).is_none() {
        ctx.data_mut(|d| d.remove::<Fillers>(state_id()));
        return;
    }
    let jobs = app.session.jobs();
    let measuring = jobs.iter().find(|j| j.kind == "silence" && j.running).map(|j| j.fraction);
    let transcribing = jobs.iter().find(|j| j.kind == "captions" && j.running).map(|j| (j.fraction, j.message.clone()));
    let p = params(&st);
    let waiting = st.preview.as_ref().is_some_and(|v| v["analysed"] == false) || transcribing.is_some();
    if st.asked.as_ref() != Some(&p) || waiting || st.preview.is_none() {
        match app.session.execute("edit.fillerPreview", p.clone()) {
            Ok(v) => st.preview = Some(v),
            Err(e) => app.ui.status = e.to_string(),
        }
        st.asked = Some(p);
        if waiting {
            ctx.request_repaint_after(std::time::Duration::from_millis(200));
        }
    }
    let t = app.tokens;
    let mut open = true;
    let mut apply = false;
    let mut cancel = false;
    let mut transcribe = false;
    let mut seek: Option<f64> = None;
    let pv = st.preview.clone().unwrap_or(Value::Null);
    egui::Window::new("Remove Filler Words")
        .id(egui::Id::unique("cleanup-fillers-window"))
        .open(&mut open)
        .collapsible(false)
        .resizable(false)
        .default_width(420.0)
        .anchor(egui::Align2::RIGHT_TOP, vec2(-24.0, 64.0))
        .show(ctx, |ui| {
            let who = if st.layers.is_empty() { "every unlocked clip with sound".to_string() } else { format!("{} selected clip(s)", st.layers.len()) };
            ui.label(RichText::new(format!("Cuts hesitations out of {who}. Uncheck a hit to keep it.")).color(t.text_dim));
            ui.add_space(6.0);
            let missing = pv["untranscribed"].as_array().map(Vec::len).unwrap_or(0);
            if let Some((f, msg)) = &transcribing {
                let pct = f.map(|f| format!(" {:.0} %", f * 100.0)).unwrap_or_default();
                ui.label(RichText::new(format!("Transcribing…{pct} {msg}")).color(t.text));
            } else if missing > 0 {
                ui.horizontal(|ui| {
                    ui.label(RichText::new(format!("{missing} clip(s) have no transcript yet.")).color(Color32::from_rgb(240, 160, 60)));
                    let b = ui.button("Transcribe");
                    app.auto.add("cleanup.fillers.transcribe", b.rect, "Transcribe");
                    if b.clicked() {
                        transcribe = true;
                    }
                });
            }
            let count = |k: &str| pv["counts"][k].as_u64().unwrap_or(0);
            ui.horizontal(|ui| {
                for (id, label, on) in [
                    ("filler", "Fillers", &mut st.fillers),
                    ("stutter", "Stutters", &mut st.stutters),
                    ("discourse", "Discourse words", &mut st.discourse),
                ] {
                    let r = ui.checkbox(on, format!("{label} ({})", count(id)));
                    app.auto.add(&format!("cleanup.fillers.kind.{id}"), r.rect, label);
                }
            })
            .response
            .on_hover_text("Fillers: held \"um\"s and \"uh\"s heard between words, and ones the transcript kept. Stutters: a word said twice (\"the the\", \"th- the\"). Discourse words: \"you know,\", \"like,\", \"basically\".");
            egui::Grid::new("cleanup-fillers-grid").num_columns(2).spacing([10.0, 6.0]).show(ui, |ui| {
                ui.label("Padding");
                let r = ui.add(egui::Slider::new(&mut st.pad_ms, 0.0..=100.0).suffix(" ms").step_by(5.0));
                app.auto.add("cleanup.fillers.pad", r.rect, "Padding");
                ui.end_row();
                ui.label("");
                let r = ui.checkbox(&mut st.with_pause, "Also remove the pause around it");
                app.auto.add("cleanup.fillers.withPause", r.rect, "Also remove the pause around it");
                ui.end_row();
                ui.label("Join");
                let r = craft_ui::ComboBox::from_id_salt("cleanup-fillers-join").selected_text(JOINS[st.join.min(2)].1).show_ui(ui, |ui| {
                    for (i, (_, l)) in JOINS.iter().enumerate() {
                        ui.selectable_value(&mut st.join, i, *l);
                    }
                });
                app.auto.add("cleanup.fillers.join", r.response.rect, "Join");
                ui.end_row();
                ui.label("Apply as");
                let r = craft_ui::ComboBox::from_id_salt("cleanup-fillers-apply").selected_text(APPLIES[st.apply.min(2)].1).show_ui(ui, |ui| {
                    for (i, (_, l)) in APPLIES.iter().enumerate() {
                        ui.selectable_value(&mut st.apply, i, *l);
                    }
                });
                app.auto.add("cleanup.fillers.apply", r.response.rect, "Apply as");
                ui.end_row();
            });
            ui.add_space(6.0);
            // The hits.
            let hits = pv["hits"].as_array().cloned().unwrap_or_default();
            egui::ScrollArea::vertical().max_height(220.0).auto_shrink([false, true]).show(ui, |ui| {
                for (i, h) in hits.iter().enumerate() {
                    let id = h["id"].as_str().unwrap_or("").to_string();
                    let start = h["start"].as_f64().unwrap_or(0.0);
                    ui.horizontal(|ui| {
                        let mut cut = !st.keep.contains(&id);
                        let c = ui.checkbox(&mut cut, "");
                        app.auto.add(&format!("cleanup.fillers.hit.{i}"), c.rect, h["text"].as_str().unwrap_or(""));
                        if c.changed() {
                            if cut {
                                st.keep.remove(&id);
                            } else {
                                st.keep.insert(id.clone());
                            }
                        }
                        let mut job = egui::text::LayoutJob::default();
                        let dim = egui::TextFormat { color: t.text_dim, font_id: egui::FontId::monospace(11.0), ..Default::default() };
                        job.append(&format!("{}  ", clock(start)), 0.0, dim);
                        let plain = egui::TextFormat { color: t.text_dim, font_id: egui::FontId::proportional(12.5), ..Default::default() };
                        let strong = egui::TextFormat {
                            color: if cut { Color32::from_rgb(235, 95, 95) } else { t.text },
                            font_id: egui::FontId::proportional(12.5),
                            strikethrough: if cut { egui::Stroke::new(1.0, Color32::from_rgb(235, 95, 95)) } else { egui::Stroke::NONE },
                            ..Default::default()
                        };
                        let before = h["before"].as_str().unwrap_or("");
                        if !before.is_empty() {
                            job.append(&format!("…{before} "), 0.0, plain.clone());
                        }
                        job.append(h["text"].as_str().unwrap_or(""), 0.0, strong);
                        let after = h["after"].as_str().unwrap_or("");
                        if !after.is_empty() {
                            job.append(&format!(" {after}…"), 0.0, plain);
                        }
                        job.wrap.max_width = (ui.available_width() - 14.0).max(60.0);
                        let r = ui.add(egui::Label::new(job).sense(egui::Sense::click()));
                        if r.clicked() {
                            seek = Some((start - 0.5).max(0.0));
                        }
                        r.on_hover_text(format!("{} — click to jump there", h["kind"].as_str().unwrap_or("")));
                    });
                }
            });
            ui.add_space(6.0);
            let status = if let Some(f) = measuring.filter(|_| pv["analysed"] == false) {
                format!("Measuring the audio…{}", f.map(|f| format!(" {:.0} %", f * 100.0)).unwrap_or_default())
            } else {
                let cuts = pv["cuts"].as_u64().unwrap_or(0);
                if cuts == 0 {
                    if hits.is_empty() && missing == 0 { "No filler words found. Speech recognition drops fillers unless Auto Captions ran with Keep fillers (Advanced).".to_string() } else { "Nothing to cut.".to_string() }
                } else {
                    format!("Removes {:.1} s in {cuts} cut{}", pv["removed"].as_f64().unwrap_or(0.0), if cuts == 1 { "" } else { "s" })
                }
            };
            let r = ui.label(RichText::new(&status).color(t.text));
            app.auto.add("cleanup.fillers.status", r.rect, &status);
            ui.add_space(8.0);
            ui.horizontal(|ui| {
                let ready = pv["cuts"].as_u64().unwrap_or(0) > 0 && transcribing.is_none();
                let b = ui.add_enabled(ready, egui::Button::new(RichText::new("Apply").strong()).fill(t.accent).min_size(vec2(96.0, 26.0)));
                app.auto.add("cleanup.fillers.ok", b.rect, "Apply");
                if b.clicked() {
                    apply = true;
                }
                let c = ui.add(egui::Button::new("Cancel").min_size(vec2(80.0, 26.0)));
                app.auto.add("cleanup.fillers.cancel", c.rect, "Cancel");
                if c.clicked() {
                    cancel = true;
                }
            });
        });
    if let Some(t) = seek
        && let Err(e) = app.session.execute("time.set", json!({"time": t}))
    {
        app.ui.status = e.to_string();
    }
    if transcribe {
        let mut p = json!({"comp": st.comp, "caption": false});
        target(&st, &mut p);
        if let Err(e) = crate::menus::invoke(app, ctx, "captions.generate", p) {
            app.ui.status = e;
        }
    }
    if apply {
        match crate::menus::invoke(app, ctx, "edit.removeFillers", params(&st)) {
            Ok(v) => app.ui.status = format!("Removed {:.1} s in {} cut(s)", v["removed"].as_f64().unwrap_or(0.0), v["cuts"].as_u64().unwrap_or(0)),
            Err(e) => app.ui.status = e,
        }
        ctx.data_mut(|d| d.remove::<Fillers>(state_id()));
        return;
    }
    if !open || cancel || (ctx.input(|i| i.key_pressed(egui::Key::Escape)) && !list_open) {
        ctx.data_mut(|d| d.remove::<Fillers>(state_id()));
        return;
    }
    ctx.data_mut(|d| d.insert_temp(state_id(), st));
}
