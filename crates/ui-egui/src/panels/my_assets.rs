//! Hollistic: the **My Assets** page of the Effects panel ([`super::pages`]): the media the user starred (a channel intro, end
//! cards, a logo, a music bed), ready in every project. Each row shows a thumbnail (a note for a
//! sound), the name and kind, an "Add to every new project" switch and a ⋯ menu (add at the
//! playhead, import, show in folder, relink, remove). Double-click a row to add it at the playhead
//! (`myAssets.addToTimeline`); drag it onto the timeline like a file. Engine side:
//! `engine/src/cmd/my_assets.rs`.
//!
//! Automation ids: `library.myAssets.add` (Add a file…), `library.myAssets.folder` (Open folder),
//! `library.myAssets.empty`, and per asset `library.myAsset.<id>` (the row), `.auto` (the switch),
//! `.more` (the ⋯ button), `.relink`, and in its menu `.addToTimeline`, `.import`, `.reveal`,
//! `.remove`, `.delete`.

use std::cell::RefCell;
use std::collections::HashSet;
use std::sync::Arc;

use egui::{Align2, Color32, Rect, Sense, pos2, vec2};
use serde_json::{Value, json};

use super::DragPayload;
use crate::EffectcraftApp;
use crate::theme::Tokens;

/// Files the Add a file… dialog offers.
const MEDIA: &[&str] = &[
    "mp4", "mov", "mkv", "webm", "avi", "m4v", "gif", "png", "jpg", "jpeg", "webp", "bmp", "tif", "tiff", "svg", "wav", "mp3", "m4a", "aac", "flac", "ogg",
    "opus", "aif", "aiff",
];

const ROW_H: f32 = 52.0;

#[derive(Default)]
struct State {
    /// `myAssets.list`'s reply and when it was read (read again every two seconds and after a change).
    list: Option<(f64, Value)>,
}

thread_local! {
    static STATE: RefCell<State> = RefCell::new(State::default());
}

/// Read the list again on the next frame (after a star elsewhere).
pub fn refresh() {
    STATE.with(|s| s.borrow_mut().list = None);
}

/// The files that show a star (an asset's file, or the file it was starred from), read at most
/// once a second.
pub fn starred(app: &EffectcraftApp, ctx: &egui::Context) -> Arc<HashSet<String>> {
    let id = egui::Id::unique("my-assets-starred");
    let now = ctx.input(|i| i.time);
    if let Some((at, set)) = ctx.data(|d| d.get_temp::<(f64, Arc<HashSet<String>>)>(id))
        && now - at < 1.0
    {
        return set;
    }
    let set = Arc::new(effectcraft_engine::commands::my_assets::starred_paths(&app.session));
    ctx.data_mut(|d| d.insert_temp(id, (now, set.clone())));
    set
}

/// A star was added or removed: the stars and the list are read again.
pub fn changed(ctx: &egui::Context) {
    ctx.data_mut(|d| d.remove::<(f64, Arc<HashSet<String>>)>(egui::Id::unique("my-assets-starred")));
    refresh();
}

fn list(app: &mut EffectcraftApp, now: f64) -> Value {
    if let Some((at, v)) = STATE.with(|s| s.borrow().list.clone())
        && now - at < 2.0
    {
        return v;
    }
    let v = match app.session.execute("myAssets.list", json!({})) {
        Ok(v) => v,
        Err(e) => {
            app.ui.status = e.to_string();
            json!({"assets": []})
        }
    };
    STATE.with(|s| s.borrow_mut().list = Some((now, v.clone())));
    v
}

/// The tab's contents, drawn in the Library's scroll area.
pub fn tab(app: &mut EffectcraftApp, ui: &mut egui::Ui, ctx: &egui::Context) {
    let t = app.tokens;
    let now = ctx.input(|i| i.time);
    let v = list(app, now);
    let mut actions: Vec<(&'static str, Value)> = vec![];
    let mut pick: Option<Option<String>> = None; // Some(None): add files; Some(Some(id)): relink id
    ui.horizontal(|ui| {
        let add = ui.button("Add a file…").on_hover_text("Copy a video, picture or sound into My Assets");
        app.auto.add("library.myAssets.add", add.rect, "Add a file…");
        if add.clicked() {
            pick = Some(None);
        }
        let folder = ui.button("Open folder").on_hover_text("Show where My Assets are kept");
        app.auto.add("library.myAssets.folder", folder.rect, "Open folder");
        if folder.clicked() {
            actions.push(("myAssets.revealFolder", json!({})));
        }
    });
    ui.add_space(4.0);
    let assets = v["assets"].as_array().cloned().unwrap_or_default();
    if assets.is_empty() {
        let r = ui
            .label(
                egui::RichText::new(
                    "Nothing here yet. Star the things you use in every video (your intro, end card, logo or music): right-click a file in the Project panel or the Media Browser and choose Star to My Assets, or use Add a file… above.",
                )
                .color(t.text_dim),
            )
            .rect;
        app.auto.add("library.myAssets.empty", r, "No assets yet");
    }
    let mut budget = 2u32;
    for a in &assets {
        let (id, name) = (a["id"].as_str().unwrap_or_default(), a["name"].as_str().unwrap_or_default());
        let (path, kind) = (a["path"].as_str().unwrap_or_default(), a["kind"].as_str().unwrap_or_default());
        let (missing, linked, auto) =
            (a["missing"].as_bool().unwrap_or(false), a["linked"].as_bool().unwrap_or(false), a["autoAdd"].as_bool().unwrap_or(false));
        let (r, resp) = ui.allocate_exact_size(vec2(ui.available_width().max(260.0), ROW_H), Sense::click_and_drag());
        let p = ui.painter().clone();
        p.rect_filled(r, 4.0, if resp.hovered() { t.hover } else { t.field_bg });
        // The thumbnail, or a note for a sound.
        let thumb = Rect::from_min_size(r.min + vec2(6.0, 8.0), vec2(64.0, 36.0));
        p.rect_filled(thumb, 3.0, Color32::from_rgb(0x18, 0x18, 0x18));
        let pic = if kind == "audio" || missing {
            None
        } else {
            super::media_panels::browser_thumbnail(app.session.importer.clone(), app.session.footage.clone(), ctx, path, &mut budget)
        };
        match pic {
            Some((tex, [w, h])) => {
                let k = (thumb.width() / w.max(1) as f32).min(thumb.height() / h.max(1) as f32);
                p.image(
                    tex.id(),
                    Rect::from_center_size(thumb.center(), vec2(w as f32 * k, h as f32 * k)),
                    Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)),
                    Color32::WHITE,
                );
            }
            None => {
                let mark = match kind {
                    "audio" => "♪",
                    "image" => "▣",
                    _ => "▶",
                };
                p.text(thumb.center(), Align2::CENTER_CENTER, mark, Tokens::ui(16.0), t.text_faint);
            }
        }
        let x = thumb.max.x + 10.0;
        let what = match (kind, missing, linked) {
            (_, true, _) => "Can't find the file".to_string(),
            ("video", _, l) => format!("Video{}", if l { " · linked" } else { "" }),
            ("image", _, l) => format!("Picture{}", if l { " · linked" } else { "" }),
            (_, _, l) => format!("Sound{}", if l { " · linked" } else { "" }),
        };
        let what_r = p.text(pos2(r.max.x - 40.0, r.min.y + 13.0), Align2::RIGHT_CENTER, &what, Tokens::ui(10.5), if missing { t.danger } else { t.text_dim });
        // Hollistic: the name stops before the kind, however long that is.
        p.with_clip_rect(Rect::from_min_max(r.min, pos2(what_r.min.x - 6.0, r.max.y)).intersect(p.clip_rect())).text(
            pos2(x, r.min.y + 13.0),
            Align2::LEFT_CENTER,
            name,
            Tokens::semibold(12.0),
            t.text,
        );
        resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, name));
        app.auto.add(&format!("library.myAsset.{id}"), r, name);
        // The switch.
        let mut on = auto;
        // Hollistic: in a narrow panel the switch's label is cut before Relink… and ⋯.
        let limit = if missing { r.max.x - 110.0 } else { r.max.x - 34.0 };
        let cb_rect = Rect::from_min_size(pos2(x, r.min.y + 25.0), vec2((limit - x - 6.0).clamp(40.0, 190.0), 20.0));
        let wrap = ui.style_mut().wrap_mode.replace(egui::TextWrapMode::Truncate);
        let cb = ui.put(cb_rect, egui::Checkbox::new(&mut on, "Add to every new project"));
        ui.style_mut().wrap_mode = wrap;
        let cb = if cb_rect.width() < 190.0 { cb.on_hover_text("Add to every new project") } else { cb };
        app.auto.add(&format!("library.myAsset.{id}.auto"), cb.rect, "Add to every new project");
        if on != auto {
            actions.push(("myAssets.setAuto", json!({"id": id, "on": on})));
        }
        let mut busy = cb.hovered();
        if missing {
            let rl = ui.put(Rect::from_min_size(pos2(r.max.x - 110.0, r.min.y + 25.0), vec2(64.0, 20.0)), egui::Button::new("Relink…"));
            app.auto.add(&format!("library.myAsset.{id}.relink"), rl.rect, "Relink…");
            busy |= rl.hovered();
            if rl.clicked() {
                pick = Some(Some(id.to_string()));
            }
        }
        // The ⋯ menu.
        let more_rect = Rect::from_min_size(pos2(r.max.x - 34.0, r.center().y - 12.0), vec2(28.0, 24.0));
        let more = ui.put(more_rect, egui::Button::new("⋯"));
        let more_label = format!("More for {name}");
        more.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, &more_label));
        app.auto.add(&format!("library.myAsset.{id}.more"), more.rect, &more_label);
        busy |= more.hovered();
        let in_sequence = app.session.active_comp().is_some_and(|c| c.edit.is_some());
        egui::Popup::menu(&more).style(crate::widgets::menu_style).show(|ui| {
            let why = if missing { "Can't find the file: use Relink… first" } else { "Open a timeline first" };
            let mut item = |ui: &mut egui::Ui, key: &str, label: &str, enabled: bool| {
                let b = ui.add_enabled(enabled, egui::Button::new(label)).on_disabled_hover_text(why);
                app.auto.add(&format!("library.myAsset.{id}.{key}"), b.rect, label);
                if b.clicked() {
                    ui.close();
                }
                b.clicked()
            };
            if item(ui, "addToTimeline", "Add at the playhead", in_sequence && !missing) {
                actions.push(("myAssets.addToTimeline", json!({"id": id})));
            }
            if item(ui, "import", "Add to this project", !missing) {
                actions.push(("myAssets.import", json!({"id": id})));
            }
            if item(ui, "reveal", "Show in folder", true) {
                actions.push(("myAssets.revealFolder", json!({"id": id})));
            }
            if item(ui, "relinkMenu", "Relink…", true) {
                pick = Some(Some(id.to_string()));
            }
            ui.separator();
            if item(ui, "remove", "Remove from My Assets", true) {
                actions.push(("myAssets.remove", json!({"id": id})));
            }
            if !linked && item(ui, "delete", "Remove and delete the copy", true) {
                actions.push(("myAssets.remove", json!({"id": id, "deleteFile": true})));
            }
        });
        if resp.double_clicked() && !busy {
            actions.push(("myAssets.addToTimeline", json!({"id": id})));
        }
        if resp.drag_started() && !busy && !missing {
            egui::DragAndDrop::set_payload(ctx, DragPayload::Files(vec![path.to_string()]));
        }
        ui.add_space(3.0);
    }
    match pick {
        Some(None) => {
            let files = app.hooks.pick_files.as_ref().map(|f| f(MEDIA)).unwrap_or_default();
            actions.extend(files.into_iter().map(|path| ("myAssets.add", json!({"path": path}))));
        }
        Some(Some(id)) => {
            if let Some(path) = app.hooks.pick_files.as_ref().and_then(|f| f(MEDIA).into_iter().next()) {
                actions.push(("myAssets.relink", json!({"id": id, "path": path})));
            }
        }
        None => {}
    }
    if !actions.is_empty() {
        for (cmd, params) in actions {
            if let Err(e) = crate::menus::invoke(app, ctx, cmd, params) {
                app.ui.status = e;
            }
        }
        changed(ctx);
    }
}
