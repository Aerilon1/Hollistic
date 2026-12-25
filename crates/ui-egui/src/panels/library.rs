//! The Library: sound effects and stickers the project makes itself. It
//! is two pages of the Effects panel, Sounds & Stickers and My Assets ([`super::pages`]).
//!
//! Two tabs. Sounds: one row per sound with a preview button (plays it on the app's audio output),
//! its length and what it is for; drag a row onto the Edit view's timeline or viewer (it travels as
//! the sound's WAV file, [`DragPayload::Files`]: the timeline imports and adds it), or double-click
//! it to put it on a free audio track at the playhead (`library.addSound`). Stickers: a tile per
//! vector sticker and emoji sticker; double-click adds it at the playhead (`library.addSticker`).
//! Everything runs `library.*` commands (`engine/src/cmd/edit_tracks/library.rs`).
//! Hollistic: the My Assets page lists the media the user starred ([`super::my_assets`]).
//!
//! Automation ids: `library.tab.{sounds,stickers}`, `library.sound.<id>` (the row),
//! `library.sound.<id>.play` (its preview button), `library.sticker.<id>`.

use std::cell::RefCell;

use egui::{Align2, Rect, Sense, Stroke, StrokeKind, pos2, vec2};
use serde_json::{Value, json};

use super::DragPayload;
use crate::EffectcraftApp;
use crate::player::Player;
use crate::theme::Tokens;

/// What the panel remembers between frames.
#[derive(Default)]
struct State {
    /// 0: Sounds, 1: Stickers, 2: My Assets.
    tab: u8,
    /// `library.sounds`' reply (read once when the panel first draws).
    list: Option<Value>,
    /// The sound being previewed, and its player.
    playing: Option<(String, Player)>,
}

thread_local! {
    static STATE: RefCell<State> = RefCell::new(State::default());
}

const ROW_H: f32 = 34.0;
const TILE: egui::Vec2 = vec2(118.0, 40.0);

/// Whether sound `id` is being previewed (tests read it).
pub fn previewing(id: &str) -> bool {
    STATE.with(|s| s.borrow().playing.as_ref().is_some_and(|(p, pl)| p == id && !pl.finished()))
}

/// Plays sound `id` on the app's audio output, or stops it when it is the one playing.
fn preview(app: &mut EffectcraftApp, id: &str) {
    let was = STATE.with(|s| s.borrow_mut().playing.take());
    if was.is_some_and(|(p, _)| p == id) {
        return;
    }
    let Some(sound) = effectcraft_library::sfx::find(id) else { return };
    let out = crate::audio::AudioOutput::from_prefs(&app.session.prefs);
    let Some(dev) = app.hooks.audio_device.as_ref().and_then(|f| f(&out)) else {
        app.ui.status = "No audio output device.".into();
        return;
    };
    match Player::start(dev, &effectcraft_library::sfx::render(sound), effectcraft_library::sfx::RATE) {
        Ok(p) => STATE.with(|s| s.borrow_mut().playing = Some((id.to_string(), p))),
        Err(e) => app.ui.status = format!("Playback: {e}"),
    }
}

/// The Library as two pages of the Effects panel: Sounds & Stickers (`my_assets` false:
/// the Sounds and Stickers tabs) and My Assets.
pub fn show_page(app: &mut EffectcraftApp, ui: &mut egui::Ui, rect: Rect, my_assets: bool) {
    let t = app.tokens;
    let ctx = ui.ctx().clone();
    ui.painter().rect_filled(rect, 0.0, t.panel_bg);
    // The listing writes the sounds' WAVs on the first call.
    if STATE.with(|s| s.borrow().list.is_none()) {
        match app.session.execute("library.sounds", json!({})) {
            Ok(v) => STATE.with(|s| s.borrow_mut().list = Some(v)),
            Err(e) => app.ui.status = e.to_string(),
        }
    }
    let list = STATE.with(|s| s.borrow().list.clone()).unwrap_or(Value::Null);
    // A finished preview lets go of the audio device.
    STATE.with(|s| {
        let mut s = s.borrow_mut();
        if let Some((_, p)) = s.playing.as_mut() {
            p.pump();
        }
        // A lost output ends the preview with the reason on the status line.
        if let Some(why) = s.playing.as_ref().and_then(|(_, p)| p.failed()) {
            app.ui.status = format!("Sound stopped: {why}.");
        }
        if s.playing.as_ref().is_some_and(|(_, p)| p.finished()) {
            s.playing = None;
        }
    });
    let mut actions: Vec<(&'static str, Value)> = vec![];
    let mut play: Option<String> = None;
    let tab = if my_assets { 2 } else { STATE.with(|s| s.borrow().tab).min(1) };
    ui.scope_builder(egui::UiBuilder::new().max_rect(rect.shrink(8.0)), |ui| {
        ui.horizontal(|ui| {
            for (n, (label, id)) in [("Sounds", "sounds"), ("Stickers", "stickers")].into_iter().enumerate().filter(|_| !my_assets) {
                let r = ui.selectable_label(tab == n as u8, label);
                app.auto.add(&format!("library.tab.{id}"), r.rect, label);
                if r.clicked() {
                    STATE.with(|s| s.borrow_mut().tab = n as u8);
                }
            }
        });
        ui.add_space(4.0);
        ui.small(match tab {
            0 => "Double-click: add at the playhead (Edit view). Drag onto the timeline. The play button previews.",
            1 => "Double-click: add at the playhead (Edit view).",
            _ => "Your own media for every project. Double-click: add at the playhead (Edit view). Drag onto the timeline.",
        });
        ui.add_space(4.0);
        egui::ScrollArea::vertical().id_salt("library-scroll").show(ui, |ui| {
            if tab == 2 {
                super::my_assets::tab(app, ui, &ctx);
            } else if tab == 0 {
                for s in list["sounds"].as_array().into_iter().flatten() {
                    let (id, name) = (s["id"].as_str().unwrap_or_default(), s["name"].as_str().unwrap_or_default());
                    let (r, resp) = ui.allocate_exact_size(vec2(ui.available_width().max(200.0), ROW_H), Sense::click_and_drag());
                    let p = ui.painter();
                    p.rect_filled(r, 4.0, if resp.hovered() { t.hover } else { t.field_bg });
                    // The preview button.
                    let btn = Rect::from_min_size(r.min + vec2(4.0, 5.0), vec2(24.0, 24.0));
                    let on = previewing(id);
                    let bresp = ui.interact(btn, egui::Id::unique(("library-play", id)), Sense::click());
                    // Named for assistive technology (the accessibility audit).
                    bresp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, format!("Preview {name}")));
                    p.rect_filled(btn, 12.0, if bresp.hovered() { t.accent } else { t.accent.gamma_multiply(0.6) });
                    p.text(btn.center(), Align2::CENTER_CENTER, if on { "■" } else { "▶" }, Tokens::ui(11.0), t.text);
                    app.auto.add(&format!("library.sound.{id}.play"), btn, &format!("Preview {name}"));
                    if bresp.clicked() {
                        play = Some(id.to_string());
                    }
                    p.text(pos2(r.min.x + 38.0, r.min.y + 11.0), Align2::LEFT_CENTER, name, Tokens::semibold(12.0), t.text);
                    p.text(pos2(r.min.x + 38.0, r.min.y + 25.0), Align2::LEFT_CENTER, s["note"].as_str().unwrap_or_default(), Tokens::ui(10.5), t.text_dim);
                    p.text(
                        pos2(r.max.x - 8.0, r.center().y),
                        Align2::RIGHT_CENTER,
                        format!("{:.2} s", s["seconds"].as_f64().unwrap_or(0.0)),
                        Tokens::mono(11.0),
                        t.text_dim,
                    );
                    resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, name));
                    app.auto.add(&format!("library.sound.{id}"), r, name);
                    if resp.double_clicked() && !bresp.hovered() {
                        actions.push(("library.addSound", json!({"id": id})));
                    }
                    if resp.drag_started()
                        && !bresp.hovered()
                        && let Some(path) = s["path"].as_str()
                    {
                        egui::DragAndDrop::set_payload(&ctx, DragPayload::Files(vec![path.to_string()]));
                    }
                    ui.add_space(3.0);
                }
            } else {
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = vec2(6.0, 6.0);
                    for s in list["stickers"].as_array().into_iter().flatten() {
                        let (id, name) = (s["id"].as_str().unwrap_or_default(), s["name"].as_str().unwrap_or_default());
                        let (r, resp) = ui.allocate_exact_size(TILE, Sense::click());
                        let p = ui.painter();
                        p.rect_filled(r, 4.0, if resp.hovered() { t.hover } else { t.field_bg });
                        p.rect_stroke(r, 4.0, Stroke::new(1.0, t.accent.gamma_multiply(0.6)), StrokeKind::Inside);
                        match s["emoji"].as_str() {
                            Some(e) => {
                                p.text(pos2(r.min.x + 20.0, r.center().y), Align2::CENTER_CENTER, e, Tokens::ui(20.0), t.text);
                                p.text(pos2(r.min.x + 38.0, r.center().y), Align2::LEFT_CENTER, name, Tokens::ui(11.5), t.text);
                            }
                            None => {
                                p.text(r.center(), Align2::CENTER_CENTER, name, Tokens::ui(11.5), t.text);
                            }
                        }
                        resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, name));
                        app.auto.add(&format!("library.sticker.{id}"), r, name);
                        if resp.double_clicked() {
                            actions.push(("library.addSticker", json!({"id": id})));
                        }
                    }
                });
            }
        });
    });
    if let Some(id) = play {
        preview(app, &id);
    }
    for (id, params) in actions {
        if let Err(e) = crate::menus::invoke(app, &ctx, id, params) {
            app.ui.status = e;
        }
    }
}
