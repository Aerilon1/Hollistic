//! Settings the desktop frontend applies every frame: dropped files (Import ▸ Default Drag
//! Import As), the memory watch (Memory & CPU ▸ RAM Reserved / Reduce Cache Size When System Is
//! Low on Memory), Startup ▸ Show Home Screen When Opening a Project, and Video ▸ Video Preview
//! output (a second window showing the composition frame, Mercury Transmit-style).

use egui::{Color32, Rect};
use serde_json::Value;
#[cfg(not(target_arch = "wasm32"))]
use serde_json::json;

use crate::EffectcraftApp;
use crate::frames::FrameKey;

/// Settings read once per tick, before any paint (they must keep working while hidden).
pub fn tick(app: &mut EffectcraftApp, ctx: &egui::Context, now: f64) {
    memory_watch(app, ctx, now);
    home_on_open(app, ctx);
}

/// Settings that show or draw something: run in the UI pass, before the panels draw.
pub fn frame(app: &mut EffectcraftApp, ctx: &egui::Context) {
    video_preview(app, ctx);
}

/// Import native file drops through the same command as the file picker. Run after the dock
/// layout to use the current viewer rectangle for drops that also add layers.
#[cfg(not(target_arch = "wasm32"))]
pub fn dropped_files(app: &mut EffectcraftApp, ui: &egui::Ui, bounds: Rect) {
    use egui::{Align2, Stroke, StrokeKind, vec2};

    let ctx = ui.ctx().clone();
    let hovered = ctx.input(|i| i.raw.hovered_files.len());
    if hovered != 0 {
        let label =
            if hovered == 1 { crate::i18n::tr("Drop file to import").to_string() } else { crate::i18n::tr_args("Drop {} files to import", &[&hovered]) };
        let painter = ctx.layer_painter(egui::LayerId::new(egui::Order::Foreground, egui::Id::unique("native-file-drop")));
        painter.rect_stroke(bounds.shrink(8.0), 6.0, Stroke::new(2.0, app.tokens.accent), StrokeKind::Inside);
        let hint = Rect::from_center_size(bounds.center(), vec2(300.0, 46.0));
        painter.rect_filled(hint, 6.0, app.tokens.panel_bg);
        painter.text(hint.center(), Align2::CENTER_CENTER, &label, crate::theme::Tokens::medium(14.0), app.tokens.text);
        app.auto.add("file.dropTarget", hint, &label);
    }

    let (paths, skipped) = ctx.input(|i| {
        let mut paths = Vec::new();
        let mut skipped = 0;
        for file in &i.raw.dropped_files {
            if file.path().is_absolute() {
                paths.push(file.path().to_string_lossy().into_owned());
            } else {
                skipped += 1;
            }
        }
        (paths, skipped)
    });

    // A drop that waited for a pointer position imports now.
    if let Some(params) = crate::panels::project_seq::waiting_drop_import(app, &ctx)
        && let Err(e) = crate::menus::invoke(app, &ctx, "file.import", params)
    {
        app.ui.status = crate::i18n::tr_args("Cannot import dropped files: {}", &[&e]);
    }

    if paths.is_empty() && skipped == 0 {
        return;
    }

    let mut errors = Vec::new();
    if skipped != 0 {
        errors.push(crate::i18n::tr_args("Skipped {} dropped file(s) without a local path. Use File ▸ Import ▸ File…", &[&skipped]));
    }

    // Taken once per drop frame, so a handed-over flag cannot survive into a later, unrelated
    // drop.
    let handed_by_a_floating_window = std::mem::take(&mut app.forwarded.dropped_on_timeline);

    let (proj, rest): (Vec<String>, Vec<String>) = paths.into_iter().partition(|p| {
        let l = p.to_ascii_lowercase();
        l.ends_with(".ecproj") || l.ends_with(".ecprojx") || l.ends_with(".wfp") // Filmora projects open too
    });

    if proj.len() > 1 {
        errors.push(crate::i18n::tr_args("Only one project can be opened per drop; skipped {} more", &[&proj.len().saturating_sub(1)]));
    }
    // A project in the drop changes the active composition: the other files go to the Project
    // panel only, not into a composition.
    let mut rest = rest;
    let has_project = !proj.is_empty();

    // Opened first, so the other files land in the project it opens. While it waits on Save
    // changes? the rest of the drop is skipped with a note: it would land in the project about
    // to be replaced.
    let mut waiting = false;
    if let Some(p) = proj.first() {
        match crate::menus::invoke(app, &ctx, "file.open", json!({"path": p})) {
            Ok(r) => waiting = crate::menus::waits_on_dialog(&r),
            Err(e) => errors.push(crate::i18n::tr_args("Cannot open dropped project {}: {}", &[&p, &e])),
        }
    }
    if waiting {
        let skipped = rest.len();
        if skipped > 0 {
            errors.push(crate::i18n::tr_args("Skipped {} more file(s) while a dialog is open; import them again after it", &[&skipped]));
        }
        rest.clear();
    }

    // Dropped on the Edit timeline, files become clips where they land (not with a
    // dropped project: they'd go into the previous project's timeline).
    if !rest.is_empty() && proj.is_empty() && crate::panels::edit_timeline::drop_files(app, &ctx, &rest) {
        if !errors.is_empty() {
            app.ui.status = errors.join("; ");
        }
        return;
    }
    if !rest.is_empty() {
        let viewer = app
            .auto
            .elements
            .iter()
            .find(|e| e.id == "viewer.area")
            .map(|e| Rect::from_min_size(egui::pos2(e.rect[0], e.rect[1]), egui::vec2(e.rect[2], e.rect[3])));

        // Dropping a file on the Timeline adds it to the composition the panel shows, as it does
        // on the viewer; the import decides the layer's position.
        let over_timeline = handed_by_a_floating_window
            || ctx.input(|i| i.pointer.hover_pos()).is_some_and(|p| {
                app.auto
                    .elements
                    .iter()
                    .find(|e| e.id == "panel.Timeline")
                    .is_some_and(|e| Rect::from_min_size(egui::pos2(e.rect[0], e.rect[1]), egui::vec2(e.rect[2], e.rect[3])).contains(p))
            });

        let at = if !has_project && !over_timeline {
            ctx.input(|i| i.pointer.hover_pos()).filter(|p| viewer.is_some_and(|v| v.contains(*p))).and_then(|p| crate::panels::viewer::screen_to_comp(&ctx, p))
        } else {
            None
        };

        // Dropped files import as stills and folders' numbered stills as sequences; Alt-drag
        // imports a folder's files one by one (After Effects).
        let alt = ctx.input(|i| i.modifiers.alt);
        // A dropped Photoshop file asks how to import it (the Import Photoshop File dialog, its
        // Import Kind starting at Default Drag Import As), as File ▸ Import ▸ File… does.
        let layered = rest.iter().any(|p| p.rsplit('.').next().is_some_and(|e| matches!(e.to_ascii_lowercase().as_str(), "psd" | "psb")));
        let mut params = json!({
            "paths": rest,
            "drag": true,
            "addToComp": !has_project && (at.is_some() || over_timeline),
            "position": at,
            "background": true
        });
        if !layered {
            params["importAs"] = json!(app.session.prefs.drag_import_as());
        }
        if alt {
            params["sequence"] = json!(false);
        }
        // Dropped on the Project panel, files go into its selected folder; on a folder row, into that.
        // Without a pointer position the import waits for one (`waiting_drop_import`).
        if let Some(params) = crate::panels::project_seq::drop_import(app, &ctx, params)
            && let Err(e) = crate::menus::invoke(app, &ctx, "file.import", params)
        {
            errors.push(crate::i18n::tr_args("Cannot import dropped files: {}", &[&e]));
        }
    }

    if !errors.is_empty() {
        app.ui.status = errors.join("; ");
    }
}

/// Hollistic: the memory-pressure watcher's cheap reading once a second (`pressure_tick`: caches
/// shrink, idle caching pauses, a critical level auto-saves), and the power reading once a minute
/// (idle caching pauses on battery). Only when the host installed the reader (the desktop app).
fn pressure_watch(app: &mut EffectcraftApp, ctx: &egui::Context, now: f64) {
    if !effectcraft_engine::pressure::installed() {
        return;
    }
    let id = egui::Id::unique("prefs-pressure-watch");
    let last = ctx.data(|d| d.get_temp::<f64>(id));
    if last.is_none_or(|t| now - t >= 1.0 || now < t) {
        ctx.data_mut(|d| d.insert_temp(id, now));
        app.session.pressure_tick(now);
        // The RAM preview's budget for the level and our own use (reached a few frames at a time
        // while a preview plays, `Frames::trim_step`).
        // Not lowered while a preview plays (its frames ahead are what it shows next): after it.
        let preview = app.session.cache_budgets().preview; // Hollistic: parked while an export runs
        if app.frames.budget() != preview && !(app.playback.playing && preview < app.frames.budget()) {
            app.frames.set_budget(preview);
        }
        if last.is_none_or(|t| (now / 60.0).floor() != (t / 60.0).floor()) {
            effectcraft_engine::sysinfo::poll_power();
        }
    }
    ctx.request_repaint_after(std::time::Duration::from_secs(1));
}

/// Hollistic: the frame an export starts or ends, the RAM preview takes its budget at once
/// (`Session::cache_budgets`: parked at a quarter while an export runs below 24 GB), not at the
/// next once-a-second sync: the export's first frames rendered beside the full preview.
fn export_park_watch(app: &mut EffectcraftApp, ctx: &egui::Context) {
    let exporting = app.session.exporting();
    let id = egui::Id::unique("prefs-export-park");
    if ctx.data(|d| d.get_temp::<bool>(id)) == Some(exporting) {
        return;
    }
    let preview = app.session.cache_budgets().preview;
    // Not lowered while a preview plays (as `pressure_watch`): once it stops.
    if app.playback.playing && preview < app.frames.budget() {
        return;
    }
    ctx.data_mut(|d| d.insert_temp(id, exporting));
    if app.frames.budget() != preview {
        app.frames.set_budget(preview);
    }
}

/// Re-read the system's free memory every 30 s (cache budgets follow it; on Windows each
/// reading starts PowerShell in the background, so it isn't done more often).
pub(crate) fn memory_watch(app: &mut EffectcraftApp, ctx: &egui::Context, now: f64) {
    export_park_watch(app, ctx); // Hollistic
    pressure_watch(app, ctx, now); // Hollistic
    // Hollistic: a lowered RAM preview budget is reached a few frames per UI frame while a preview
    // plays (never one long eviction under the lock the frame workers wait on).
    if !app.frames.trim_step() {
        ctx.request_repaint();
    }
    let id = egui::Id::unique("prefs-memory-watch");
    // While free disk space keeps frames and layers out of the disk cache, the idle passes ask
    // for no repaint (nothing to write): keep a frame coming so its free space is read again and
    // the RAM frames are written once there is room (the reading lands between frames).
    if app.session.disk_cache.as_ref().is_some_and(|dc| !dc.accepts_writes()) {
        ctx.request_repaint_after(std::time::Duration::from_secs(5));
    }
    // The first reading (started at launch) applies the frame it lands, not at the
    // second 30 s tick; the next tick is 30 s after it.
    if app.session.first_memory_reading_landed() {
        ctx.data_mut(|d| d.insert_temp(id, now));
        app.session.memory_tick();
        return;
    }
    let last = ctx.data(|d| d.get_temp::<f64>(id));
    if last.is_some_and(|t| now - t < 30.0) {
        return;
    }
    ctx.data_mut(|d| d.insert_temp(id, now));
    // The first frame only records the time: tests and short runs don't query the system.
    if last.is_some() {
        app.session.memory_tick();
    }
}

/// Startup ▸ Show Home Screen When Opening a Project.
pub(crate) fn home_on_open(app: &mut EffectcraftApp, ctx: &egui::Context) {
    let id = egui::Id::unique("prefs-last-project");
    let path = app.session.path.clone();
    let last = ctx.data(|d| d.get_temp::<Option<String>>(id));
    ctx.data_mut(|d| d.insert_temp(id, path.clone()));
    let Some(last) = last else { return };
    let opened = app.session.journal.last().is_some_and(|(c, _)| matches!(c.as_str(), "file.open" | "file.openRecent" | "file.revert"));
    if path.is_some() && path != last && opened && app.session.prefs.startup.show_home_on_open_project {
        app.ui.start_screen = true;
    }
}

/// Video ▸ Mirror on Computer Monitor off: during playback the Composition panel leaves the
/// frame to the Video Preview window.
pub fn main_viewer_hidden(app: &EffectcraftApp) -> bool {
    let v = &app.session.prefs.video;
    v.enable_output && !v.mirror_on_monitor && app.playback.playing
}

/// Whether the Video Preview window shows now (Disable Video Output When in Background).
pub fn video_preview_active(app: &EffectcraftApp, focused: bool) -> bool {
    let v = &app.session.prefs.video;
    v.enable_output && (focused || !v.disable_when_background)
}

/// Video ▸ Enable Video Preview Output: a second native window with the current composition
/// frame, letterboxed on black. Video Device "Full Screen" opens it full screen (move it to the
/// external display first); Video Output During Playback off holds the last frame while playing.
fn video_preview(app: &mut EffectcraftApp, ctx: &egui::Context) {
    let focused = ctx.input(|i| i.focused);
    if !video_preview_active(app, focused) {
        return;
    }
    let v = app.session.prefs.video.clone();
    let tex_id = egui::Id::unique("video-preview-tex");
    let update = !app.playback.playing || v.output_during_playback;
    let key = app.viewer_shown.as_ref().map(|(_, k)| *k);
    let cur: Option<(FrameKey, egui::TextureHandle)> = ctx.data(|d| d.get_temp(tex_id));
    let tex = match (update, key, cur) {
        (true, Some(k), Some((ck, t))) if ck == k => Some(t),
        (true, Some(k), prev) => match app.viewer_exact_pixels() {
            // (not a stand-in's pixels: the last exact frame stays)
            Some(img) => {
                let opts = crate::panels::viewer::zoom_texture_options(app.session.prefs.viewer_zoom_smooth());
                let t = match prev {
                    Some((_, mut t)) => {
                        t.set(crate::frames::fit_texture((*img).clone(), crate::frames::max_texture_side(ctx)), opts);
                        t
                    }
                    None => crate::frames::load_fitted(ctx, "video-preview", (*img).clone(), opts),
                };
                ctx.data_mut(|d| d.insert_temp(tex_id, (k, t.clone())));
                Some(t)
            }
            None => prev.map(|p| p.1),
        },
        (_, _, prev) => prev.map(|p| p.1),
    };

    let title =
        format!("Video Preview — {}", app.session.active_comp_id().and_then(|c| app.session.project.item(c)).map(|i| i.name.clone()).unwrap_or_default());

    let mut builder = egui::ViewportBuilder::default().with_title(title).with_inner_size([960.0, 540.0]);

    if v.device == "fullscreen" {
        builder = builder.with_fullscreen(true);
    }

    let mut closed = false;
    ctx.show_viewport_immediate(egui::ViewportId::from_hash_of("effectcraft-video-preview"), builder, |vctx, _| {
        egui::CentralPanel::default().frame(egui::Frame::NONE.fill(Color32::BLACK)).show(vctx, |ui| {
            let area = ui.max_rect();
            if let Some(t) = &tex {
                let [w, h] = t.size().map(|x| x.max(1) as f32);
                let s = (area.width() / w).min(area.height() / h);
                let r = Rect::from_center_size(area.center(), egui::vec2(w * s, h * s));
                ui.painter().image(t.id(), r, Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)), Color32::WHITE);
            }
        });
        if vctx.input(|i| i.viewport().close_requested()) {
            closed = true;
        }
    });

    if closed && let Err(e) = app.set_pref("video.enableOutput", Value::Bool(false)) {
        app.ui.status = e;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use effectcraft_engine::Session;
    use effectcraft_engine::sysinfo::SysMemory;

    /// The first reading (started at launch) applies the frame it lands, not at
    /// the second 30 s tick (~60 s after launch).
    #[test]
    fn the_first_memory_reading_applies_the_frame_it_lands() {
        let ctx = egui::Context::default();
        let mut app = EffectcraftApp::new(Session::default());
        let m = SysMemory { total: 8 << 30, available: 3 << 30 };
        app.session.start_memory_reading_with(move || Some(m));
        memory_watch(&mut app, &ctx, 0.0);
        let t0 = std::time::Instant::now();
        while app.session.memory_watch.latest().is_none() {
            assert!(t0.elapsed() < std::time::Duration::from_secs(10), "the injected reading lands");
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        memory_watch(&mut app, &ctx, 0.5);
        assert_eq!(app.session.sys_memory, Some(m), "applied half a second after launch");
        effectcraft_engine::render::frame_budget::global().set_limit(effectcraft_engine::render::frame_budget::DEFAULT_LIMIT);
    }
}
