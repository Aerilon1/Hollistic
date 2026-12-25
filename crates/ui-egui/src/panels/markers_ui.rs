//! Markers: the Composition/Layer Marker dialog and the pieces the Edit timeline, the Curves
//! graph and the Markers panel draw markers with (tabs on the ruler and on clip bars, their tips,
//! click to jump). the layer timeline's own marker strip (drag to move,
//! Alt-drag a duration, the marker bin, the right-click menu) went with it; the Markers panel
//! and the dialog edit a marker's time, duration and kind. Every change is an engine command.

use crate::i18n::tr;
use effectcraft_engine::project::{Comp, Layer, Marker};
use effectcraft_engine::time::Tick;
use egui::{Color32, Pos2, Rect, Stroke, pos2, vec2};
use serde_json::{Value, json};

use crate::theme::Tokens;
use crate::{Dialog, EffectcraftApp};

/// Which marker a gesture or the dialog refers to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MarkerRef {
    /// `None` = composition marker.
    pub layer: Option<u64>,
    pub index: usize,
}

impl MarkerRef {
    fn params(&self) -> Value {
        match self.layer {
            Some(l) => json!({"layer": l, "index": self.index}),
            None => json!({"index": self.index}),
        }
    }
}

/// Marker dialog fields.
#[derive(Clone, Debug, Default)]
pub struct MarkerDraft {
    pub target: Option<MarkerRef>,
    pub title: String,
    pub time: f64,
    pub duration: f64,
    pub comment: String,
    pub chapter: String,
    pub url: String,
    pub frame_target: String,
    pub cue: bool,
    pub cue_navigation: bool,
    pub cue_name: String,
    pub cue_params: Vec<(String, String)>,
    pub protected: bool,
    pub label: usize,
}

/// One cue-point name/value pair from marker JSON. `None` when the pair is shorter than two elements.
fn cue_param_pair(kv: &Value) -> Option<(String, String)> {
    let kv = kv.as_array()?;
    // first/get skip a short pair so a missing element cannot panic.
    Some((kv.first()?.as_str().unwrap_or_default().to_string(), kv.get(1)?.as_str().unwrap_or_default().to_string()))
}

/// Open the Composition/Layer Marker dialog for `m`.
pub fn open_dialog(app: &mut EffectcraftApp, m: MarkerRef) -> Result<(), String> {
    let mut p = json!({});
    if let Some(l) = m.layer {
        p["layer"] = json!(l);
    }
    let list = app.session.execute("markers.list", p).map_err(|e| e.to_string())?;
    let v = list.get(m.index).ok_or("no such marker")?;
    let s = |k: &str| v[k].as_str().unwrap_or_default().to_string();
    let cue = &v["cuePoint"];
    app.dialog_state.marker = MarkerDraft {
        target: Some(m),
        title: if m.layer.is_some() { "Clip Marker".into() } else { "Timeline Marker".into() },
        time: v["time"].as_f64().unwrap_or(0.0),
        duration: v["duration"].as_f64().unwrap_or(0.0),
        comment: s("comment"),
        chapter: s("chapter"),
        url: s("url"),
        frame_target: s("frameTarget"),
        cue: !cue.is_null(),
        cue_navigation: cue["navigation"].as_bool().unwrap_or(false),
        cue_name: cue["name"].as_str().unwrap_or_default().to_string(),
        cue_params: cue["params"].as_array().map(|a| a.iter().filter_map(cue_param_pair).collect()).unwrap_or_default(),
        protected: v["protected"].as_bool().unwrap_or(false),
        label: effectcraft_engine::color::Label::from_name(&s("label"))
            .and_then(|l| effectcraft_engine::color::Label::ALL.iter().position(|x| *x == l))
            .unwrap_or(0),
    };
    app.dialog = Some(Dialog::Marker);
    Ok(())
}

/// The command parameters of the dialog's current fields.
pub fn draft_params(d: &MarkerDraft) -> Value {
    let mut p = d.target.map(|t| t.params()).unwrap_or_else(|| json!({}));
    p["time"] = json!(d.time);
    p["duration"] = json!(d.duration);
    p["comment"] = json!(d.comment);
    p["chapter"] = json!(d.chapter);
    p["url"] = json!(d.url);
    p["frameTarget"] = json!(d.frame_target);
    p["protected"] = json!(d.protected);
    p["label"] = json!(d.label);
    p["cuePoint"] = if d.cue {
        json!({"name": d.cue_name, "navigation": d.cue_navigation, "params": d.cue_params.iter().filter(|(k, _)| !k.is_empty()).map(|(k, v)| json!([k, v])).collect::<Vec<_>>()})
    } else {
        Value::Null
    };
    p
}

fn text_field(ui: &mut egui::Ui, app: &mut EffectcraftApp, id: &str, v: &mut String, w: f32) {
    let r = ui.add(egui::TextEdit::singleline(v).desired_width(w));
    app.auto.add(id, r.rect, id);
}

/// The Composition/Layer Marker dialog.
pub fn dialog(app: &mut EffectcraftApp, ctx: &egui::Context, t: &Tokens) {
    let mut d = app.dialog_state.marker.clone();
    let (mut ok, mut cancel, mut delete) = (false, false, false);
    // Cmd+Backspace (Ctrl elsewhere) is Delete, in a text field too.
    // Except in a text field on Windows / Linux, where Ctrl+Backspace deletes a word.
    let delete_key = (cfg!(target_os = "macos") || !ctx.egui_wants_keyboard_input()) && super::dialogs::ui_command_key(ctx, egui::Key::Backspace);
    // Cmd+Enter (Ctrl elsewhere) is OK, also in Comment, where Enter types a new line.
    let ok_key = super::dialogs::ui_command_key(ctx, egui::Key::Enter);
    let title = d.title.clone();
    super::dialogs::modal(ctx, &title, vec2(520.0, 560.0), t, |ui| {
        egui::Grid::new("marker-grid").num_columns(2).spacing([12.0, 8.0]).show(ui, |ui| {
            ui.label(tr("Time:"));
            let r = super::log_selects::marker_time_field(ui, &app.session, &mut d.time, false);
            app.auto.add("dialog.marker.time", r.rect, "Time");
            ui.end_row();
            ui.label(tr("Duration:"));
            let r = super::log_selects::marker_time_field(ui, &app.session, &mut d.duration, true);
            app.auto.add("dialog.marker.duration", r.rect, "Duration");
            ui.end_row();
            ui.label(tr("Comment:"));
            let r = ui.add(egui::TextEdit::multiline(&mut d.comment).desired_rows(3).desired_width(320.0));
            crate::widgets::focus_on_open(ui.ctx(), &r, &d.comment);
            app.auto.add("dialog.marker.comment", r.rect, "Comment");
            ui.end_row();
            ui.label(tr("Chapter:"));
            text_field(ui, app, "dialog.marker.chapter", &mut d.chapter, 320.0);
            ui.end_row();
            ui.label(tr("URL:"));
            text_field(ui, app, "dialog.marker.url", &mut d.url, 320.0);
            ui.end_row();
            ui.label(tr("Frame Target:"));
            text_field(ui, app, "dialog.marker.frameTarget", &mut d.frame_target, 320.0);
            ui.end_row();
        });
        ui.add_space(8.0);
        let r = crate::widgets::labelled_checkbox(ui, &mut d.cue, tr("Cue Point"));
        app.auto.add("dialog.marker.cue", r.rect, "Cue Point");
        ui.add_enabled_ui(d.cue, |ui| {
            ui.horizontal(|ui| {
                let r = ui.radio_value(&mut d.cue_navigation, false, tr("Event"));
                app.auto.add("dialog.marker.cue.event", r.rect, "Event");
                let r = ui.radio_value(&mut d.cue_navigation, true, tr("Navigation"));
                app.auto.add("dialog.marker.cue.navigation", r.rect, "Navigation");
                ui.label(tr("Name:"));
                text_field(ui, app, "dialog.marker.cue.name", &mut d.cue_name, 160.0);
            });
            let mut remove = None;
            for (i, (k, v)) in d.cue_params.iter_mut().enumerate() {
                ui.horizontal(|ui| {
                    ui.label(tr("Parameter Name:"));
                    text_field(ui, app, &format!("dialog.marker.cue.param.{i}.name"), k, 110.0);
                    ui.label(tr("Value:"));
                    text_field(ui, app, &format!("dialog.marker.cue.param.{i}.value"), v, 110.0);
                    let r = ui.small_button("−");
                    app.auto.add(&format!("dialog.marker.cue.param.{i}.remove"), r.rect, "Remove");
                    if r.clicked() {
                        remove = Some(i);
                    }
                });
            }
            if let Some(i) = remove {
                d.cue_params.remove(i);
            }
            let r = ui.small_button("+ Parameter");
            app.auto.add("dialog.marker.cue.addParam", r.rect, "Add Parameter");
            if r.clicked() {
                d.cue_params.push((String::new(), String::new()));
            }
        });
        ui.add_space(8.0);
        ui.horizontal(|ui| {
            let r = crate::widgets::labelled_checkbox(ui, &mut d.protected, tr("Protected Region"));
            app.auto.add("dialog.marker.protected", r.rect, "Protected Region");
            ui.add_space(20.0);
            ui.label(tr("Label:"));
            let labels = effectcraft_engine::color::Label::ALL;
            let cur = labels.get(d.label).copied().unwrap_or_default();
            let r = craft_ui::ComboBox::from_id_salt("dialog.marker.label").selected_text(app.session.prefs.label_name(cur)).show_ui(ui, |ui| {
                for (i, l) in labels.into_iter().enumerate() {
                    if crate::widgets::label_entry(ui, l, &app.session.prefs.label_name(l), d.label == i, &app.tokens).clicked() {
                        d.label = i;
                    }
                }
            });
            app.auto.add("dialog.marker.label", r.response.rect, "Label");
        });
        ui.add_space(14.0);
        ui.horizontal(|ui| {
            let r = ui.button(tr("Delete"));
            app.auto.add("dialog.marker.delete", r.rect, "Delete");
            delete = r.clicked();
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let r = ui.add(egui::Button::new(egui::RichText::new(tr("   OK   ")).color(Color32::WHITE)).fill(app.tokens.accent));
                app.auto.add("dialog.marker.ok", r.rect, "OK");
                ok = r.clicked();
                let r = ui.button(tr("Cancel"));
                app.auto.add("dialog.marker.cancel", r.rect, "Cancel");
                cancel = r.clicked();
            });
        });
    });
    app.dialog_state.marker = d.clone();
    delete |= delete_key && !ok && !cancel;
    // Enter is OK, unless a text field has it.
    if ok || (!cancel && !delete && (ok_key || super::dialogs::ui_enter(ctx))) {
        if let Err(e) = app.session.execute("markers.set", draft_params(&d)) {
            app.ui.status = e.to_string();
        }
        cancel = true;
    }
    if delete && let Some(m) = d.target {
        if let Err(e) = app.session.execute("markers.delete", m.params()) {
            app.ui.status = e.to_string();
        }
        cancel = true;
    }
    if cancel {
        app.dialog = None;
    }
}

// ---------------------------------------------------------------- colours

/// A marker's colour: its label's, pale yellow without one.
pub(crate) fn marker_color(t: &Tokens, label: effectcraft_engine::color::Label) -> Color32 {
    if label == effectcraft_engine::color::Label::None { Color32::from_rgb(0xd8, 0xd8, 0x60) } else { t.label(label) }
}

/// The marker glyph at `x` from `y0`, `h` points tall: a tab pointing down at the time.
fn marker_shape(x: f32, y0: f32, h: f32) -> Vec<Pos2> {
    let ym = y0 + h * 0.6;
    vec![pos2(x - 4.0, y0), pos2(x + 4.0, y0), pos2(x + 4.0, ym), pos2(x, y0 + h), pos2(x - 4.0, ym)]
}

// ---------------------------------------------------------------- click to jump

/// Move the playhead to `secs` (comp time) through `time.set`, as a click on the
/// ruler does: playback stops.
pub(crate) fn jump_to(app: &mut EffectcraftApp, secs: f64) {
    match app.session.execute("time.set", json!({"time": secs})) {
        Ok(_) => app.stop(),
        Err(e) => app.ui.status = e.to_string(),
    }
}

/// A marker's tab is hit within this many points of its time, as in the Timeline.
pub(crate) const TAB_HIT_PX: f32 = 5.0;

/// The tab nearest to screen `x` (index and its x), within [`TAB_HIT_PX`].
pub(crate) fn tab_near(tabs: impl IntoIterator<Item = (usize, f32)>, x: f32) -> Option<usize> {
    tabs.into_iter().map(|(i, tx)| (i, (tx - x).abs())).filter(|(_, d)| *d <= TAB_HIT_PX).min_by(|a, b| a.1.total_cmp(&b.1)).map(|(i, _)| i)
}

/// Paint one marker tab at `x` from `y0`, `h` points tall.
pub(crate) fn paint_tab(p: &egui::Painter, t: &Tokens, label: effectcraft_engine::color::Label, x: f32, y0: f32, h: f32) {
    p.add(egui::Shape::convex_polygon(marker_shape(x, y0, h), marker_color(t, label), Stroke::NONE));
}

/// Hover text of a ruler marker: its comment (or "Marker") and its timecode.
pub(crate) fn marker_tip(app: &EffectcraftApp, comp: &Comp, m: &Marker, comp_t: Tick) -> String {
    let name = if m.comment.is_empty() { tr("Marker").to_string() } else { m.comment.lines().next().unwrap_or_default().to_string() };
    format!("{name} ({})", crate::panels::timecode(&app.session, comp, comp_t))
}

/// Where `layer`'s markers sit (index, comp time, x) with `map` turning a comp time
/// into a screen x: the Edit view draws them on the clip's bar.
pub(crate) fn layer_tabs(layer: &Layer, map: impl Fn(Tick) -> f32) -> Vec<(usize, Tick, f32)> {
    layer.markers.iter().enumerate().map(|(i, m)| (i, layer.comp_time(m.time), m)).map(|(i, t, _)| (i, t, map(t))).collect()
}

/// The composition markers as clickable tabs on any time ruler. `map`
/// turns a comp time into a screen x, `rect` is the ruler and `ruler` its response (the ruler
/// keeps its own press, drag and menu handling: a marker pressed there is the caller's to drag).
/// Draws the tabs, shows the hover text of the one under the pointer and, on a plain click on one,
/// jumps the playhead exactly to it (Shift: to its end) whatever snapping says. Returns that
/// marker's index when the click was on one, so the caller leaves it out of its own click
/// handling. The Graph Editor's Show Markers uses it too.
pub(crate) fn ruler_markers(
    app: &mut EffectcraftApp,
    ui: &egui::Ui,
    comp: &Comp,
    map: impl Fn(Tick) -> f32,
    rect: Rect,
    ruler: &egui::Response,
) -> Option<usize> {
    let t = app.tokens;
    let p = ui.painter().with_clip_rect(rect);
    let xs: Vec<(usize, f32)> = comp.markers.iter().enumerate().map(|(i, m)| (i, map(m.time))).collect();
    for (i, x) in &xs {
        if let Some(m) = comp.markers.get(*i)
            && *x >= rect.min.x - TAB_HIT_PX
            && *x <= rect.max.x + TAB_HIT_PX
        {
            paint_tab(&p, &t, m.label, *x, rect.min.y + 2.0, 8.0);
        }
    }
    if ruler.hovered()
        && let Some(pt) = ui.input(|i| i.pointer.hover_pos())
        && let Some(i) = tab_near(xs.iter().copied(), pt.x)
        && let Some(m) = comp.markers.get(i)
    {
        ruler.clone().on_hover_text_at_pointer(marker_tip(app, comp, m, m.time));
    }
    if ruler.clicked()
        && let Some(pt) = ruler.interact_pointer_pos()
        && let Some(i) = tab_near(xs.iter().copied(), pt.x)
        && let Some(m) = comp.markers.get(i)
    {
        let end = ui.input(|i| i.modifiers.shift);
        jump_to(app, (if end { m.time + m.duration } else { m.time }).seconds());
        return Some(i);
    }
    None
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn marker_dialog_reads_and_writes_every_field() {
        let mut s = effectcraft_engine::Session::default();
        s.execute("comp.new", json!({"name": "M", "width": 100, "height": 100, "frameRate": 30, "duration": 4})).unwrap();
        s.execute("markers.set", json!({"new": true, "time": 1.0, "comment": "hello", "cuePoint": {"name": "c", "params": [["a", "1"]]}, "label": "Blue"}))
            .unwrap();
        let mut app = EffectcraftApp::new(s);
        open_dialog(&mut app, MarkerRef { layer: None, index: 0 }).unwrap();
        assert_eq!(app.dialog, Some(Dialog::Marker));
        let d = &mut app.dialog_state.marker;
        assert_eq!((d.time, d.comment.as_str(), d.cue, d.cue_name.as_str()), (1.0, "hello", true, "c"));
        assert_eq!(d.cue_params, vec![("a".to_string(), "1".to_string())]);
        assert_eq!(effectcraft_engine::color::Label::ALL[d.label].name(), "Blue");
        d.duration = 0.5;
        d.chapter = "Ch".into();
        d.url = "https://example.com".into();
        d.frame_target = "_self".into();
        d.protected = true;
        d.cue = false;
        let p = draft_params(d);
        app.session.execute("markers.set", p).unwrap();
        let m = &app.session.execute("markers.list", json!({})).unwrap()[0];
        assert_eq!(m["duration"], 0.5);
        assert_eq!(m["chapter"], "Ch");
        assert_eq!(m["frameTarget"], "_self");
        assert_eq!(m["protected"], true);
        assert!(m["cuePoint"].is_null());
        assert_eq!(m["label"], "Blue");
        app.session.undo();
        assert_eq!(app.session.execute("markers.list", json!({})).unwrap()[0]["chapter"], "");
        // Enter is OK and Cmd+Backspace is Delete.
        let ctx = egui::Context::default();
        crate::theme::install(&ctx, &app.tokens, crate::i18n::language(&app));
        // The dialog opens with Comment focused, a multi-line field where Enter types a
        // new line; with the focus elsewhere, Enter is OK.
        let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
            app.auto.begin_frame();
            crate::panels::dialogs::show(&mut app, ui.ctx());
        });
        out.textures_delta.clear();
        ctx.memory_mut(|m| m.stop_text_input());
        app.dialog_state.marker.chapter = "Entered".into();
        crate::panels::dialogs::press_key(&mut app, &ctx, egui::Key::Enter, egui::Modifiers::NONE);
        assert!(app.dialog.is_none());
        assert_eq!(app.session.execute("markers.list", json!({})).unwrap()[0]["chapter"], "Entered");
        open_dialog(&mut app, MarkerRef { layer: None, index: 0 }).unwrap();
        // Also from a focused text field: Tab to one, then press the key.
        for _ in 0..40 {
            if ctx.egui_wants_keyboard_input() {
                break;
            }
            crate::panels::dialogs::press_key(&mut app, &ctx, egui::Key::Tab, egui::Modifiers::NONE);
        }
        assert!(ctx.egui_wants_keyboard_input(), "a text field has focus");
        // Cmd+Enter is OK from a focused text field, without typing a new line into it.
        app.dialog_state.marker.chapter = "Cmd".into();
        crate::panels::dialogs::press_key(&mut app, &ctx, egui::Key::Enter, egui::Modifiers::COMMAND);
        assert!(app.dialog.is_none());
        let m = &app.session.execute("markers.list", json!({})).unwrap()[0];
        assert_eq!((m["chapter"].as_str(), m["comment"].as_str()), (Some("Cmd"), Some("hello")));
        open_dialog(&mut app, MarkerRef { layer: None, index: 0 }).unwrap();
        for _ in 0..40 {
            if ctx.egui_wants_keyboard_input() {
                break;
            }
            crate::panels::dialogs::press_key(&mut app, &ctx, egui::Key::Tab, egui::Modifiers::NONE);
        }
        assert!(ctx.egui_wants_keyboard_input(), "a text field has focus");
        crate::panels::dialogs::press_key(&mut app, &ctx, egui::Key::Backspace, egui::Modifiers::COMMAND);
        // On Windows / Linux Ctrl+Backspace in a text field deletes a word there;
        // with no field focused it is Delete.
        if !cfg!(target_os = "macos") {
            assert_eq!(app.dialog, Some(Dialog::Marker), "the field's delete-word, not the marker");
            assert_eq!(app.session.execute("markers.list", json!({})).unwrap().as_array().map(Vec::len), Some(1));
            ctx.memory_mut(|m| m.stop_text_input());
            crate::panels::dialogs::press_key(&mut app, &ctx, egui::Key::Backspace, egui::Modifiers::COMMAND);
        }
        assert!(app.dialog.is_none());
        assert_eq!(app.session.execute("markers.list", json!({})).unwrap().as_array().map(Vec::len), Some(0), "deleted");
    }

    /// A short cue-point pair is skipped; a two-element pair still returns both values.
    #[test]
    fn a_malformed_cue_param_pair_does_not_panic() {
        assert_eq!(cue_param_pair(&json!(["event", "start"])), Some(("event".to_string(), "start".to_string())));
        assert_eq!(cue_param_pair(&json!(["only-a-name"])), None);
        assert_eq!(cue_param_pair(&json!([])), None);
    }
}
