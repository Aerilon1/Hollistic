use super::{EffectcraftApp, PanelKind, Resolution, Value, json};

/// Run an engine command and perform the frontend events it emitted right away.
/// Commands that fill the internal clipboard.
const COPY_COMMANDS: &[&str] =
    // The Edit view's clip copies too.
    &[
        "edit.copy",
        "edit.cut",
        "edit.copyWithPropertyLinks",
        "edit.copyWithRelativePropertyLinks",
        "edit.copyExpressionOnly",
        "keys.copy",
        "effect.copy",
        "clip.copy",
        "clip.cut",
    ];

/// Text for the system clipboard: copied keyframes and values as After Effects keyframe text,
/// for other applications, else a line naming what Hollistic copied. The system
/// clipboard must hold something: with nothing on it, the windowing layer sends no paste event
/// for Ctrl+V. Paste in Hollistic uses its own clipboard either way.
fn clipboard_text(s: &effectcraft_engine::Session) -> String {
    let st = &s.state;
    if let Some(text) = &st.keyframe_text {
        return text.clone();
    }
    let n = |n: usize, one: &str, many: &str| format!("Hollistic: {n} {}", if n == 1 { one } else { many });
    if st.clip_is_keys && !st.key_clipboard.is_empty() {
        n(st.key_clipboard.iter().map(|c| c.keys.len()).sum(), "keyframe", "keyframes")
    } else if !st.effect_clipboard.is_empty() {
        n(st.effect_clipboard.len(), "effect", "effects")
    } else if !st.contents_clipboard.is_empty() {
        n(st.contents_clipboard.len(), "shape item", "shape items")
    } else if !st.mask_clipboard.is_empty() {
        n(st.mask_clipboard.len(), "mask", "masks")
    } else if st.link_clipboard.is_some() {
        "Hollistic: property links".into()
    } else {
        n(st.clipboard.len(), "layer", "layers")
    }
}

/// What a command is checked against for leaving the Home screen: the active composition and
/// the project (its epoch, which a replaced project steps even when its composition has the same
/// id).
type HomeMark = (Option<effectcraft_project::ItemId>, u64);

/// The [`HomeMark`] of the session now.
fn home_mark(app: &EffectcraftApp) -> HomeMark {
    (app.session.active_comp_id(), app.session.script_ui.project_epoch)
}

/// A command that opened a composition (an imported After Effects project, a new or opened
/// project) leaves the Home screen, as the Home screen's own buttons do: it otherwise stayed
/// over the opened project.
fn leave_home_if_opened(app: &mut EffectcraftApp, before: HomeMark, ok: bool) {
    if ok && app.session.active_comp_id().is_some() && home_mark(app) != before {
        app.ui.start_screen = false;
    }
}

/// Runs engine command `id` from a menu, key or the control channel: the status line shows a
/// failure, Copy commands fill the clipboard, the frontend events it queued run, and a command
/// that opened a composition leaves the Home screen.
pub(crate) fn run_engine(app: &mut EffectcraftApp, ctx: &egui::Context, id: &str, params: Value) -> Result<Value, String> {
    // Events already queued belong to earlier invocations (`engine.execute` defers them).
    let queued = app.session.events.len();
    let before = home_mark(app);
    let mut r = app.session.execute(id, params).map_err(|e| e.to_string());
    if let Err(e) = &r {
        app.ui.status = e.clone();
    } else if COPY_COMMANDS.contains(&id) && app.session.state.text_edit.is_none() {
        ctx.copy_text(clipboard_text(&app.session));
    }
    // Frontend events below may show the Home screen again (Help ▸ In-App Tutorials).
    leave_home_if_opened(app, before, r.is_ok());
    let events = app.session.drain_events();
    for (index, ev) in events.into_iter().enumerate() {
        match ev {
            effectcraft_engine::Event::Frontend { command, params } => {
                if let Err(e) = frontend(app, ctx, &command, params) {
                    app.ui.status = e.clone();
                    // A frontend-only command's own failure is the command's result (a
                    // workspace save that didn't reach disk reported success). An earlier
                    // invocation's failure only sets the status.
                    if index >= queued && command == id && r.is_ok() {
                        r = Err(e);
                    }
                }
            }
            other => app.session.events.push(other),
        }
    }
    r
}

fn toggle(slot: &mut bool, p: &Value) -> Value {
    *slot = p.get("value").and_then(Value::as_bool).unwrap_or(!*slot);
    json!(*slot)
}

/// Perform a frontend command (from `Event::Frontend`).
pub fn frontend(app: &mut EffectcraftApp, ctx: &egui::Context, id: &str, p: Value) -> Result<Value, String> {
    let now = app.now();
    let v = &mut app.ui.viewer;
    Ok(match id {
        "mediaBrowser.copySourcePath" => {
            let path = p.get("path").and_then(Value::as_str).filter(|path| !path.is_empty()).ok_or("A source path is required")?;
            ctx.copy_text(path.to_string());
            json!({"path": path})
        }
        "effects.copyPresetsFolderPath" => {
            if cfg!(target_arch = "wasm32") {
                return Err("The web app has no local presets folder".into());
            }
            let path = crate::panels::effects_presets::presets_dir().filter(|path| !path.as_os_str().is_empty()).ok_or("No presets folder is configured")?;
            let path = std::path::absolute(path).map_err(|e| format!("Cannot resolve the presets folder path: {e}"))?;
            let path = path.to_str().ok_or("The presets folder path is not valid UTF-8")?;
            ctx.copy_text(path.to_string());
            json!({"path": path})
        }
        "setup.guide" | "setup.addons" => return crate::panels::addons::command(app, id),
        "app.about" => {
            app.dialog = Some(crate::Dialog::About);
            Value::Null
        }
        // Composition ▸ Sequence ▸ Zoom to Selection, and the Edit timeline's Select | Razor tools.
        "timeline.zoomToSelection" => {
            crate::panels::edit_timeline::zoom_to_selection(app, ctx);
            Value::Null
        }
        "timeline.editTool" => {
            use crate::panels::edit_timeline::Tool;
            let tool = match p.get("tool").and_then(Value::as_str) {
                Some("razor") => Tool::Razor,
                Some("roll") => Tool::Roll,
                Some("trackForward") => Tool::TrackForward,
                _ => Tool::Select,
            };
            crate::panels::edit_timeline::set_tool_to(ctx, tool);
            Value::Null
        }
        // The Auto Captions popover (entry points send this; agents may too).
        "captions.openPopover" => return crate::panels::captions::open_from_params(app, ctx, &p),
        // Edit ▸ Captions ▸ Export / Import Captions… (file dialogs).
        // The active composition and the Captions panel's current track.
        "captions.exportDialog" => {
            let (comp, track, name) = crate::panels::captions_panel::export_target(app, ctx);
            let track = p.get("track").and_then(Value::as_u64).or(track); // The caption lane's own track
            let path = app.hooks.pick_save_file.as_ref().and_then(|f| f(&name, "srt")).ok_or("cancelled")?;
            let mut q = json!({"path": path});
            if let Some(c) = comp {
                q["comp"] = json!(c);
            }
            if let Some(t) = track {
                q["track"] = json!(t);
            }
            return run_engine(app, ctx, "captions.export", q);
        }
        "captions.importDialog" => {
            // A .txt is a script (one caption per line, timed to the speech).
            let path = app.hooks.pick_files.as_ref().and_then(|f| f(&["srt", "vtt", "txt"]).into_iter().next()).ok_or("cancelled")?;
            let mut q = json!({"path": path});
            if let Some(c) = app.session.active_comp_id() {
                q["comp"] = json!(c.0);
            }
            return run_engine(app, ctx, "captions.import", q);
        }
        // Edit ▸ Clean Up ▸ Remove Silence….
        "edit.removeSilenceDialog" => {
            crate::panels::cleanup::open(app, ctx)?;
            json!({"dialog": "removeSilence"})
        }
        "audio.cleanUpVoiceDialog" => json!({"dialog": crate::panels::voice_cleanup::open(app, ctx).map(|_| "cleanUpVoice")?}), // Hollistic
        "audio.recordVoiceOver" => json!({"dialog": crate::panels::voice_record::open(app, ctx, &p).map(|_| "recordVoiceOver")?}), // Hollistic
        "record.screen" => json!({"dialog": crate::panels::screen_record::open(app, ctx, &p, "screen").map(|_| "recordScreen")?}), // Hollistic
        "record.webcam" => json!({"dialog": crate::panels::screen_record::open(app, ctx, &p, "webcam").map(|_| "recordScreen")?}),
        // Edit ▸ Clean Up ▸ Remove Filler Words….
        "edit.removeFillersDialog" => {
            crate::panels::fillers::open(app, ctx)?;
            json!({"dialog": "removeFillers"})
        }
        // Composition ▸ Sequence ▸ Cut to Active Speaker….
        "edit.cutToSpeakerDialog" => {
            crate::panels::edit_timeline::speaker_cut::open(app, ctx)?;
            json!({"dialog": "cutToSpeaker"})
        }
        // Edit ▸ Clean Up ▸ Auto Clip….
        "edit.autoClipDialog" => {
            crate::panels::auto_clip::open(app, ctx)?;
            json!({"dialog": "autoClip"})
        }
        // Window ▸ <ScriptUI panel>: dock (or bring forward) the panel the script built.
        // Audio scrubbing: one frame of audio at `time` (default the current time).
        "playback.scrubAudio" => {
            let cid = app.session.active_comp_id().ok_or("no composition")?;
            let t = p.get("time").and_then(Value::as_f64).map_or(app.session.time(), effectcraft_engine::time::Tick::from_seconds_f64);
            app.scrub_audio(cid, t, now);
            json!({"playing": app.scrub.is_some()})
        }
        // Reset on the preview loudness meter (play start starts a fresh one anyway).
        "audio.resetLoudness" => {
            if let Some(a) = &app.audio {
                a.reset_loudness();
            }
            json!({"reset": app.audio.is_some()})
        }
        // J / K / L in a sequence's Edit view (`playback.shuttle`).
        "playback.shuttle" => return crate::panels::edit_shuttle::shuttle(app, ctx, &p),
        // View ▸ New Viewer.
        "view.newViewer" => json!({"viewer": crate::panels::viewers::new_viewer(app)}),
        // Reveal Layer Source / Reveal Composition: show the Project panel on the item, opening
        // its folders and clearing the search so the row is visible.
        "project.reveal" => {
            let ids: Vec<effectcraft_engine::project::ItemId> = p
                .get("items")
                .and_then(Value::as_array)
                .map(|items| items.iter().filter_map(Value::as_u64).map(effectcraft_engine::project::ItemId).collect())
                .or_else(|| p.get("item").and_then(Value::as_u64).map(|item| vec![effectcraft_engine::project::ItemId(item)]))
                .unwrap_or_default();
            crate::panels::project::reveal(app, ctx, &ids);
            json!({"items": ids.iter().map(|item| item.0).collect::<Vec<_>>()})
        }
        // Run by id (control channel, MCP): the Project panel's selection, whatever has focus.
        "project.deleteWithoutConfirmation" => crate::panels::delete_items::delete_confirmed(app, ctx, json!({}))?,
        // A gradient property's "Edit Gradient…" (the Timeline's value): the Gradient Editor.
        "prop.editGradient" => crate::panels::gradient_editor::open(app, &p)?,
        // Edit Speed Curve: the Graph Editor's speed graph on a layer's Time Remap.
        "timeline.editSpeedCurve" => crate::panels::graph_menu::edit_speed_curve(app, ctx, &p)?,
        "app.settings" => {
            let page = p.get("page").and_then(Value::as_str).unwrap_or("general");
            crate::panels::settings::open(app, effectcraft_engine::prefs::page_id(page).unwrap_or("general"));
            Value::Null
        }
        "app.gpuInfo" => {
            crate::panels::dialogs::info(
                app,
                "GPU Information",
                &format!(
                    "{}Layer cache: {} MB  •  Preview cache: {} MB.",
                    effectcraft_engine::sysinfo::gpu_summary(&app.session),
                    app.session.layer_cache.budget() >> 20,
                    app.frames.budget() >> 20
                ),
            );
            Value::Null
        }
        "app.hide" | "app.hideOthers" | "app.showAll" => {
            // The desktop app asks macOS (NSApplication hide / hideOtherApplications /
            // unhideAllApplications); elsewhere Hide minimizes and the others don't apply.
            if app.hooks.app_action.as_ref().is_some_and(|f| f(id)) {
                return Ok(Value::Null);
            }
            match id {
                "app.hide" => ctx.send_viewport_cmd(egui::ViewportCommand::Minimized(true)),
                _ => return Err(format!("`{id}` is only available on macOS")),
            }
            Value::Null
        }
        "app.quit" => {
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            Value::Null
        }
        "app.commandPalette" => {
            app.dialog_state.palette_query = p.get("query").and_then(Value::as_str).unwrap_or_default().to_string();
            app.dialog_state.palette_sel = 0;
            app.dialog = Some(crate::Dialog::CommandPalette);
            Value::Null
        }
        "app.keyboardShortcuts" => {
            crate::panels::shortcut_editor::open(app);
            Value::Null
        }
        "file.export" => {
            // Hollistic: File ▸ Export... (Ctrl+M): the Export window for the given or active comp.
            let comp = p.get("comp").and_then(Value::as_u64).or_else(|| app.session.active_comp_id().map(|c| c.0)).ok_or("Open a sequence to export it")?;
            crate::panels::edit_timeline::open_export(&app.session, ctx, comp);
            Value::Null
        }
        "app.templates" => {
            let kind = p.get("kind").and_then(Value::as_str).unwrap_or("renderSettings");
            crate::panels::rq_templates::open(app, ctx, kind);
            Value::Null
        }
        "renderQueue.notify" => {
            // Render finished with Notify on: a toast, the dock/taskbar attention request, and the
            // host's system sound (the desktop app handles `renderQueue.notify`).
            let msg = p.get("message").and_then(Value::as_str).unwrap_or("Render finished").to_string();
            app.toast = Some((msg, now));
            ctx.send_viewport_cmd(egui::ViewportCommand::RequestUserAttention(egui::UserAttentionType::Informational));
            if let Some(f) = app.hooks.app_action.as_ref() {
                f("renderQueue.notify");
            }
            Value::Null
        }
        "app.find" => {
            if let Some(status) = p.get("status").and_then(Value::as_str) {
                app.ui.project_status = match status {
                    "all" => crate::state::ProjectStatus::All,
                    "available" => crate::state::ProjectStatus::Available,
                    "missing" => crate::state::ProjectStatus::Missing,
                    _ => return Err("status must be all, available or missing".into()),
                };
            }
            if let Some(q) = p.get("query").and_then(Value::as_str) {
                app.ui.project_search = q.to_string();
            }
            app.show_page(crate::dock::Page::Project);
            crate::panels::project::focus_search(ctx);
            Value::Null
        }
        "playback.toggle" => {
            // The play button and Spacebar: `{shortcut?}` picks which Preview panel shortcut's
            // options to play with (default Spacebar).
            let sc = match p.get("shortcut").and_then(Value::as_str) {
                Some(k) => effectcraft_engine::preview::PreviewShortcut::parse(k).ok_or_else(|| format!("unknown preview shortcut `{k}`"))?,
                None => effectcraft_engine::preview::PreviewShortcut::Spacebar,
            };
            app.toggle_play_with(now, sc);
            json!({"playing": app.playback.playing, "shortcut": sc.id()})
        }
        "playback.cacheWhenIdle" => {
            let r = toggle(&mut app.ui.cache_when_idle, &p);
            app.set_pref("previews.cacheFramesWhenIdle", r.clone())?;
            r
        }
        "playback.audio" => {
            // Include Audio of the shortcut shown in the Preview panel.
            let mut on = app.session.prefs.preview.active().include_audio;
            let r = toggle(&mut on, &p);
            app.session.execute("playback.settings.set", json!({"includeAudio": on})).map_err(|e| e.to_string())?;
            if !on {
                app.audio = None;
            }
            r
        }
        // Zoom In / Zoom Out act on the focused viewer: the Layer panel when it has focus, else
        // the Composition viewer.
        "view.zoomIn" | "view.zoomOut" if app.ui.focused == PanelKind::Layer => {
            let cur = app.ui.layer_zoom.unwrap_or_else(|| crate::panels::layer_panel::last_fit(ctx));
            // The Layer panel zooms in points (pixels-per-point 1).
            let next = zoom_step(cur, 1.0, id == "view.zoomIn");
            app.ui.layer_zoom = Some(next);
            json!({"zoom": next, "panel": "layer"})
        }
        "view.zoomIn" | "view.zoomOut" => {
            let ppp = ctx.pixels_per_point();
            let cur = v.zoom.unwrap_or_else(|| crate::panels::viewer::last_fit(ctx));
            let next = zoom_step(cur, ppp, id == "view.zoomIn");
            // Pan is screen points from the centre; scale it like wheel zoom so the centre stays.
            let pan = rezoom_pan(egui::vec2(v.pan[0], v.pan[1]), cur, next);
            v.pan = [pan.x, pan.y];
            v.zoom = Some(next);
            json!({"zoom": next})
        }
        // View ▸ Resolution ▸ Custom without a factor (the engine sets the comp's resolution).
        "view.res.custom" => {
            let cur = match app.viewer_res() {
                Resolution::Custom(n) => f64::from(n),
                _ => 2.0,
            };
            crate::panels::dialogs::form(
                app,
                "Custom Resolution",
                "view.res.custom",
                json!({}),
                vec![crate::panels::dialogs::Field::num("factor", "Render every n-th pixel", cur)],
            );
            Value::Null
        }
        "view.rulers" => toggle(&mut v.rulers, &p),
        "view.guides" => toggle(&mut v.guides, &p),
        "view.snapToGuides" => toggle(&mut v.snap_guides, &p),
        "view.lockGuides" => toggle(&mut v.lock_guides, &p),
        "view.grid" => toggle(&mut v.grid, &p),
        "view.snapToGrid" => toggle(&mut v.snap_grid, &p),
        "view.layerControls" => toggle(&mut v.show_layer_controls, &p),
        "view.playbackStats" => toggle(&mut v.playback_stats, &p),
        "view.options" => {
            app.dialog = Some(crate::Dialog::ViewOptions);
            Value::Null
        }
        "view.panelBackground" => {
            if p.get("pick").and_then(Value::as_bool) == Some(true) {
                let [r, g, b] = v.custom_pasteboard;
                crate::panels::dialogs::form(
                    app,
                    "Panel Background Color",
                    "view.panelBackground",
                    json!({}),
                    vec![crate::panels::dialogs::Field::text("color", "Color (#rrggbb)", &format!("#{r:02x}{g:02x}{b:02x}"))],
                );
                return Ok(Value::Null);
            }
            let c = p.get("color").and_then(Value::as_str).unwrap_or("mediumGray");
            v.pasteboard = match c {
                "black" => Some([0, 0, 0]),
                "darkGray" => Some([0x2a, 0x2a, 0x2a]),
                "mediumGray" => None,
                "lightGray" => Some([0xb4, 0xb4, 0xb4]),
                "white" => Some([0xff, 0xff, 0xff]),
                "custom" => Some(v.custom_pasteboard),
                hex => {
                    let c = effectcraft_engine::color::Rgba::from_hex(hex).ok_or_else(|| format!("unknown colour `{hex}`"))?;
                    let rgb = [(c.r * 255.0).round() as u8, (c.g * 255.0).round() as u8, (c.b * 255.0).round() as u8];
                    v.custom_pasteboard = rgb;
                    Some(rgb)
                }
            };
            Value::Null
        }
        // Ctrl+\ / Cmd+\, as in After Effects: `{maximized}`, the window's new state.
        "window.maximizeApp" => {
            let maximized = !ctx.input(|i| i.viewport().maximized.unwrap_or(false));
            ctx.send_viewport_cmd(egui::ViewportCommand::Maximized(maximized));
            json!({"maximized": maximized})
        }
        "view.fullScreen" => {
            let full = ctx.input(|i| i.viewport().fullscreen.unwrap_or(false));
            ctx.send_viewport_cmd(egui::ViewportCommand::Fullscreen(!full));
            json!(!full)
        }
        "window.panel" => {
            let name = p.get("panel").and_then(Value::as_str).unwrap_or_default();
            if name.eq_ignore_ascii_case("tools") {
                app.ui.status = "The Tools panel is the toolbar in the header".into();
                return Ok(Value::Null);
            }
            // The AI Engine panel is gone: its old names open AI Add-ons on Details for experts.
            if ["aiframes", "aiengine"].contains(&name.to_ascii_lowercase().replace([' ', '_', '-'], "").as_str()) {
                crate::panels::addons::open_expert(app);
                return Ok(json!({"dialog": "setup.addons"}));
            }
            // A merged panel's old name opens the panel it went into, on its page.
            if !app.show_named(name) {
                return Err(format!("unknown panel `{name}`"));
            }
            Value::Null
        }
        "window.workspace" => {
            let want = p.get("name").and_then(Value::as_str).unwrap_or("Editing").to_ascii_lowercase().replace(' ', "");
            let name = app
                .workspace_names()
                .into_iter()
                .find(|w| w.to_ascii_lowercase().replace(' ', "") == want)
                .ok_or_else(|| format!("unknown workspace `{want}`"))?;
            app.set_workspace(&name);
            json!({"workspace": name})
        }
        "window.resetWorkspace" => {
            let name = app.ui.workspace.clone();
            app.set_workspace(&name);
            Value::Null
        }
        "window.saveWorkspace" => {
            crate::workspace_state::ensure_positions_ready(&app.ui)?;
            let name = app.ui.workspace.clone();
            app.ui.saved_workspaces.insert(name.clone(), app.ui.dock.clone());
            app.store_saved_workspaces()?;
            json!({"workspace": name})
        }
        "window.saveWorkspaceAs" => {
            let Some(name) = p.get("name").and_then(Value::as_str).map(str::trim).filter(|n| !n.is_empty()).map(str::to_string) else {
                crate::panels::dialogs::form(
                    app,
                    "New Workspace",
                    "window.saveWorkspaceAs",
                    json!({}),
                    vec![crate::panels::dialogs::Field::text("name", "Name", "Untitled Workspace")],
                );
                return Ok(Value::Null);
            };
            crate::workspace_state::ensure_positions_ready(&app.ui)?;
            app.ui.saved_workspaces.insert(name.clone(), app.ui.dock.clone());
            app.ui.workspace = name.clone();
            app.store_saved_workspaces()?;
            json!({"workspace": name})
        }
        "window.editWorkspaces" => {
            let Some(name) = p.get("name").and_then(Value::as_str).map(str::to_string) else {
                let cur = app.ui.workspace.clone();
                crate::panels::dialogs::form(
                    app,
                    "Edit Workspaces",
                    "window.editWorkspaces",
                    json!({}),
                    vec![
                        crate::panels::dialogs::Field::text("name", "Workspace", &cur),
                        crate::panels::dialogs::Field::text("rename", "Rename to", &cur),
                        crate::panels::dialogs::Field::bool("delete", "Delete", false),
                    ],
                );
                return Ok(Value::Null);
            };
            let builtin = crate::dock::WORKSPACES.contains(&name.as_str());
            if p.get("delete").and_then(Value::as_bool) == Some(true) {
                crate::workspace_state::ensure_positions_ready(&app.ui)?;
                if app.ui.saved_workspaces.remove(&name).is_none() && !builtin {
                    return Err(format!("no workspace `{name}`"));
                }
                // Leave the deleted workspace first: a current workspace needs a definition.
                if app.ui.workspace == name {
                    app.set_workspace("Editing");
                }
                app.store_saved_workspaces()?;
                return Ok(json!({"deleted": name}));
            }
            if let Some(new) = p.get("rename").and_then(Value::as_str).map(str::trim).filter(|n| !n.is_empty() && *n != name) {
                if builtin {
                    return Err(format!("`{name}` is a built-in workspace: save it as a new workspace instead"));
                }
                crate::workspace_state::ensure_positions_ready(&app.ui)?;
                let dock = app.ui.saved_workspaces.remove(&name).ok_or_else(|| format!("no workspace `{name}`"))?;
                app.ui.saved_workspaces.insert(new.to_string(), dock);
                if app.ui.workspace == name {
                    app.ui.workspace = new.to_string();
                }
                app.store_saved_workspaces()?;
                return Ok(json!({"renamed": new}));
            }
            json!({"workspaces": app.workspace_names()})
        }
        "view.lookAt" => {
            let r: Vec<f64> = p.get("rect").and_then(Value::as_array).map(|a| a.iter().filter_map(Value::as_f64).collect()).unwrap_or_default();
            if r.len() == 4 {
                let map: Option<crate::panels::viewer::ViewerMap> = ctx.data(|d| d.get_temp(egui::Id::unique("viewer-map")));
                if let Some(m) = map {
                    let (rw, rh) = (((r[2] - r[0]) as f32).max(1.0), ((r[3] - r[1]) as f32).max(1.0));
                    let zoom = ((m.area.width() - 40.0) / rw).min((m.area.height() - 40.0) / rh).clamp(0.015, 32.0);
                    let rc = [(r[0] + r[2]) as f32 / 2.0, (r[1] + r[3]) as f32 / 2.0];
                    let v = &mut app.ui.viewer;
                    v.zoom = Some(zoom);
                    v.pan = [m.comp[0] * zoom / 2.0 - rc[0] * zoom, m.comp[1] * zoom / 2.0 - rc[1] * zoom];
                }
            }
            Value::Null
        }
        // Hollistic: Follow an Object asks for a box in the viewer.
        "track.followObject" => {
            crate::panels::follow_pick::start(app, ctx, &p)?;
            Value::Null
        }
        "track.editTargetDialog" => {
            crate::panels::tracker::open_target(app)?;
            Value::Null
        }
        "track.optionsDialog" => {
            crate::panels::tracker::open_options(app)?;
            Value::Null
        }
        "layer.openLayer" => {
            let id = p.get("layer").and_then(Value::as_u64).or_else(|| app.session.state.selected_layers.first().map(|l| l.0));
            // Another layer opens at Fit.
            if id != app.ui.layer_panel {
                app.ui.layer_zoom = None;
                app.ui.layer_pan = [0.0, 0.0];
            }
            app.ui.layer_panel = id;
            app.ui.layer_view = None;
            app.show_panel(PanelKind::Layer);
            Value::Null
        }
        "app.confirmExecute" => {
            // Settings ▸ Scripting ▸ Warn User When Executing Files.
            let path = p.get("path").and_then(Value::as_str).unwrap_or_default().to_string();
            crate::panels::forms::form(
                app,
                "A script wants to open a file",
                "file.executeFile",
                json!({"path": path, "confirmed": true}),
                vec![crate::panels::forms::Field::text("path", "Open", &path)],
            );
            Value::Null
        }
        "app.showReport" => {
            let title = p.get("title").and_then(Value::as_str).unwrap_or("Report").to_string();
            let text = p.get("text").and_then(Value::as_str).unwrap_or_default().to_string();
            crate::panels::dialogs::info(app, &title, &text);
            Value::Null
        }
        "window.assignWorkspaceShortcut" => {
            let mut q = p.clone();
            q["workspace"] = json!(app.ui.workspace);
            return run_engine(app, ctx, "window.assignWorkspaceShortcut", q);
        }
        "file.interpretFootage" => {
            // A background import finishing while another dialog waits does not replace it: that
            // dialog's work would be lost. The footage keeps the default interpretation; the note
            // says where to change it.
            if app.dialog.is_some() {
                app.ui.status = crate::i18n::tr(
                    "Imported footage has an unlabeled alpha channel: choose how to interpret it in File ▸ Clip Properties ▸ Edit Clip Properties…",
                )
                .to_string();
                return Ok(Value::Null);
            }
            // Import ▸ Interpret Unlabeled Alpha As: Ask User.
            if let Some(i) = p.get("item").and_then(Value::as_u64) {
                app.session.state.project_selection = vec![effectcraft_engine::project::ItemId(i)];
            }
            crate::panels::dialogs::open_form(app, "file.interpretFootage", &json!({}));
            Value::Null
        }
        // Help ▸ Edit View Help...: docs/editing.md in a window.
        "help.editView" => {
            crate::panels::edit_help::open(ctx);
            Value::Null
        }
        // Help ▸ In-App Tutorials: the Home screen's Learn tab.
        "help.inAppTutorials" => {
            app.ui.start_screen = true;
            app.ui.home_learn = true;
            app.ui.home_templates = false;
            Value::Null
        }
        // File ▸ New ▸ New Project from Template…: the Home screen's Templates tab.
        "file.newFromTemplate" => {
            app.ui.start_screen = true;
            app.ui.home_learn = false;
            app.ui.home_templates = true;
            Value::Null
        }
        "effect.manage" => {
            app.show_panel(PanelKind::EffectsPresets);
            Value::Null
        }
        "anim.browsePresets" => {
            app.ui.effects_search.clear();
            app.ui.effects_view.presets = true;
            app.ui.effects_open.insert("presets".into());
            ctx.data_mut(|data| data.insert_temp(egui::Id::unique(crate::panels::effects_presets::REVEAL_PRESETS_ID), true));
            app.show_panel(PanelKind::EffectsPresets);
            Value::Null
        }
        "timeline.revealMask" => {
            let id = |key: &str| p.get(key).and_then(Value::as_u64).ok_or_else(|| format!("timeline.revealMask: need `{key}` as an unsigned integer"));
            let (comp, layer, mask, epoch) = (id("comp")?, id("layer")?, id("mask")?, id("projectEpoch")?);
            if epoch != app.session.script_ui.project_epoch || app.session.active_comp_id().map(|c| c.0) != Some(comp) {
                return Ok(json!({"revealed": false}));
            }
            let masks = app.session.active_comp().and_then(|c| c.layer(effectcraft_engine::project::LayerId(layer))).and_then(|l| l.masks());
            if !masks.is_some_and(|m| m.groups().any(|g| g.uid == mask && matches!(g.kind, effectcraft_engine::project::GroupKind::Mask { .. }))) {
                return Ok(json!({"revealed": false}));
            }
            // In the Edit view, the clip's keyframe lane at the mask's animated settings.
            let props = app.session.active_comp().map(|c| crate::panels::edit_timeline::mask_props(c, layer, mask)).unwrap_or_default();
            crate::panels::edit_timeline::reveal_props(app, &[layer], &props);
            json!({"revealed": true})
        }
        "timeline.revealProps" => {
            let props = p.get("props").and_then(Value::as_array).cloned().unwrap_or_default();
            let uids = |k: &str| -> Vec<u64> { props.iter().filter_map(|x| x.get(k).and_then(Value::as_u64)).collect() };
            let (found, with_props) = (uids("prop"), uids("layer"));
            // In the Edit view, the clips' keyframe lanes at the first property.
            crate::panels::edit_timeline::reveal_props(app, &with_props, &found);
            // Reveal Expression Errors and the viewer's error strip show the
            // first property's expression row in the inspector.
            if p.get("inspector").and_then(Value::as_bool) == Some(true)
                && let Some((layer, prop)) = props.iter().find_map(|x| Some((x.get("layer")?.as_u64()?, x.get("prop")?.as_u64()?)))
            {
                crate::panels::effect_controls::reveal_prop(app, ctx, layer, prop, true);
            }
            json!({"revealed": found.len()})
        }
        // File ▸ Import ▸ Import and Trim...: what the import brings opens in the Footage panel.
        "file.importAndTrim" => {
            crate::panels::trim_window::request(app, ctx, &p);
            Value::Null
        }
        _ => return Err(format!("`{id}` is not a frontend command")),
    })
}

/// Commands that need a file or folder path: ask the host's file dialog when `params` lacks one.
pub(super) fn file_dialog(app: &mut EffectcraftApp, id: &str, params: &Value) -> Option<Result<Value, String>> {
    enum Ask {
        Folder,
        /// Footage, or a file with one of these extensions.
        Import(&'static [&'static str]),
        OpenProject,
        Save(std::borrow::Cow<'static, str>),
        Open(&'static [&'static str]),
        /// A movie, or a file with one of these extensions.
        OpenFootage(&'static [&'static str]),
    }
    // Save As, Save a Copy and Save a Copy As XML start from the open project's file, in its
    // folder, as After Effects does; an untitled project starts from Untitled Project.
    // Save a Copy adds ` copy` (`suffix`): it never writes over the open project's file.
    let project_as = |suffix: &str, ext: &str| -> std::borrow::Cow<'static, str> {
        let Some(path) = app.session.path.as_deref().map(std::path::Path::new) else { return format!("Untitled Project{suffix}.{ext}").into() };
        let stem = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "Untitled Project".into());
        path.with_file_name(format!("{stem}{suffix}.{ext}")).to_string_lossy().into_owned().into()
    };
    let (key, ask) = match id {
        // Projects too: they import as projects
        // (`run_with_picked`, and `file.import` for EffectCraft projects).
        "file.import" | "file.importMultiple" => ("paths", Ask::Import(&["ecproj", "ecprojx"])),
        "file.importAndTrim" => ("paths", Ask::Import(&[])),
        "file.open" => ("path", Ask::OpenProject),
        // Increment and Save asks for a path too: without one it only showed an error.
        "file.save" | "file.incrementAndSave" if app.session.path.is_none() => ("path", Ask::Save(project_as("", "ecproj"))),
        "file.saveAs" => ("path", Ask::Save(project_as("", "ecproj"))),
        "file.saveCopy" => ("path", Ask::Save(project_as(" copy", "ecproj"))),
        "comp.saveFrameAs" => ("path", Ask::Save("Frame.png".into())),
        "comp.saveFrameAsPsd" => ("path", Ask::Save("Frame.psd".into())),
        "comp.saveFrameAsExr" => ("path", Ask::Save("Frame.exr".into())),
        "file.watchFolder" if params.get("stop").is_none() => ("folder", Ask::Save("Watch Folder".into())),
        // In the presets folder (made first), where Effects & Presets lists it.
        "anim.savePreset" => ("path", Ask::Save(preset_save_default(crate::panels::effects_presets::presets_dir()).into())),
        "anim.applyPreset" => ("path", Ask::Open(&["ecpreset", "json"])),
        "view.exportGuides" => ("path", Ask::Save("Guides.json".into())),
        "view.importGuides" => ("path", Ask::Open(&["json"])),
        "file.importProject" => ("path", Ask::Open(&["ecproj", "ecprojx"])),
        "file.importFilmora" => ("path", Ask::Open(&["wfp"])),
        "render.saveCurrentPreview" => ("path", Ask::Save("Preview.mp4".into())),
        "file.runScript" if params.get("name").is_none() && params.get("recent").is_none() => ("path", Ask::Open(&["jsx", "js", "jsonl", "json", "txt"])),
        "file.installScript" | "file.installScriptUIPanel" => ("path", Ask::Open(&["jsx", "js"])),
        "file.replaceFootage" => ("path", Ask::Import(&[])),
        "file.relinkFootage" => ("folder", Ask::Folder),
        "file.collectFiles" => ("folder", Ask::Save("Collected Files".into())),
        // An open XML project gets ` copy` too: the copy never writes over the open file.
        "file.saveCopyAsXml" => {
            let xml = app.session.path.as_deref().and_then(|p| std::path::Path::new(p).extension()).is_some_and(|e| e.eq_ignore_ascii_case("ecprojx"));
            ("path", Ask::Save(project_as(if xml { " copy" } else { "" }, "ecprojx")))
        }
        "keys.rpfCameraImport" => ("path", Ask::Open(&["json", "csv", "txt"])),
        "essential.exportTemplate" => ("path", Ask::Save("Template.ectemplate".into())),
        "essential.importTemplate" => ("path", Ask::Open(&["ectemplate"])),
        // AI Add-ons ▸ Details for experts' folder buttons.
        "ai.chooseRuntimeFolder" | "ai.chooseModelsFolder" => ("folder", Ask::Folder),
        "file.setProxy" => ("path", Ask::OpenFootage(&["png", "jpg", "jpeg", "gif", "webp", "tif", "tiff", "bmp", "tga", "exr"])),
        _ => return None,
    };
    if params.get(key).is_some()
        || params.get("path").is_some()
        || params.get("paths").is_some()
        || params.get("steps").is_some()
        || params.get("preset").is_some()
    {
        return None;
    }
    // Importable files besides movies.
    const MEDIA: &[&str] = &[
        "png", "jpg", "jpeg", "gif", "webp", "tif", "tiff", "bmp", "exr", "dpx", "cin", "wav", "aif", "aiff", "mp3", "flac", "ogg", "opus", "svg", "pdf", "ai",
        "eps", "psd", "psb", "tga", "hdr", "gltf", "glb", "obj", "stl", "fbx", "json", "csv", "tsv",
    ];
    let footage = |more: &[&'static str]| effectcraft_project::VIDEO_EXTENSIONS.iter().chain(more).copied().collect::<Vec<_>>();
    let importable = |more: &[&'static str]| footage(MEDIA).into_iter().chain(more.iter().copied()).collect::<Vec<_>>();
    // A host whose blocking dialogs are unsafe inside this frame shows the dialog without
    // blocking — macOS: the nested event loop re-entered winit's handler on a drag over the
    // window and aborted the app; Linux: the desktop portal's answer never gets pumped,
    // so the compositor marks the window as not responding — and the command continues
    // when the answer arrives.
    if let Some(spawn) = app.hooks.file_dialog_async.as_ref() {
        let request = match ask {
            Ask::Folder => crate::FileDialog::Folder,
            Ask::Import(more) => crate::FileDialog::Open { exts: importable(more).iter().map(|e| e.to_string()).collect(), many: key == "paths" },
            Ask::OpenProject => crate::FileDialog::OpenProject,
            Ask::Open(exts) => crate::FileDialog::Open { exts: exts.iter().map(|e| e.to_string()).collect(), many: false },
            Ask::OpenFootage(more) => crate::FileDialog::Open { exts: footage(more).iter().map(|e| e.to_string()).collect(), many: false },
            Ask::Save(default) => crate::FileDialog::save(&default),
        };
        let tx = app.dialog_answers.0.clone();
        let answer = crate::DialogAnswer { command: id.to_string(), key, params: params.clone(), paths: Vec::new() };
        app.file_dialogs.opened();
        spawn(
            request,
            Box::new(move |paths| {
                let _ = tx.send(crate::DialogAnswer { paths, ..answer });
            }),
        );
        return Some(Ok(json!({"dialog": id})));
    }
    let picked: Option<Value> = match ask {
        Ask::Folder => {
            let Some(f) = app.hooks.pick_folder.as_ref() else { return Some(Err("no folder dialog available (pass `folder`)".into())) };
            f().map(Value::from)
        }
        Ask::Import(more) => {
            let Some(f) = app.hooks.pick_files.as_ref() else { return Some(Err("no file dialog available (pass `paths`)".into())) };
            picked_value(key, f(&importable(more)))
        }
        Ask::OpenProject => {
            let Some(f) = app.hooks.pick_open_project.as_ref() else { return Some(Err("no file dialog available (pass `path`)".into())) };
            f().map(|s| json!(s))
        }
        Ask::Open(exts) => {
            let Some(f) = app.hooks.pick_files.as_ref() else { return Some(Err("no file dialog available (pass `path`)".into())) };
            f(exts).first().map(|s| json!(s))
        }
        Ask::OpenFootage(more) => {
            let Some(f) = app.hooks.pick_files.as_ref() else { return Some(Err("no file dialog available (pass `path`)".into())) };
            f(&footage(more)).first().map(|s| json!(s))
        }
        Ask::Save(default) => {
            let Some(picked) = app.hooks.save_dialog(&default) else { return Some(Err("no file dialog available (pass `path`)".into())) };
            picked.map(|s| json!(s))
        }
    };
    let Some(v) = picked else { return Some(Ok(Value::Null)) };
    // The blocking dialog's callers drop the result: per-file problems (a broken project among
    // the picked files) go to the status line here, as `dialog_answered` does.
    let r = run_with_picked(app, id, key, params, v);
    if let Ok(result) = &r {
        show_result_errors(app, result);
    }
    Some(r)
}

/// Where Save Animation Preset's dialog starts: `Preset.ecpreset` in the presets folder `dir`,
/// which is made first so the dialog opens there (the folder didn't exist); only the file
/// name when there is no folder or it can't be made.
pub(crate) fn preset_save_default(dir: Option<std::path::PathBuf>) -> String {
    match dir.filter(|d| !d.as_os_str().is_empty() && std::fs::create_dir_all(d).is_ok() && d.is_dir()) {
        Some(d) => d.join("Preset.ecpreset").to_string_lossy().into_owned(),
        None => "Preset.ecpreset".into(),
    }
}

/// The dialog's answer as the command's `key` parameter (`None`: cancelled).
fn picked_value(key: &str, paths: Vec<String>) -> Option<Value> {
    match (paths.is_empty(), key) {
        (true, _) => None,
        (false, "paths") => Some(json!(paths)),
        (false, _) => paths.into_iter().next().map(Value::from),
    }
}

/// A file dialog shown without blocking ([`crate::Hooks::file_dialog_async`]) answered: run its
/// command with the picked path (nothing when it was cancelled).
pub(crate) fn dialog_answered(app: &mut EffectcraftApp, answer: crate::DialogAnswer) {
    let Some(v) = picked_value(answer.key, answer.paths) else { return };
    match run_with_picked(app, &answer.command, answer.key, &answer.params, v) {
        Ok(result) => show_result_errors(app, &result),
        Err(e) => app.ui.status = e,
    }
}

/// A successful command can still report per-item problems in an `errors` array (Effect ▸
/// Install Effect Plug-in Bundle does): show a short, readable report in the status line,
/// without turning the success into an error. The full structured array stays in the result
/// for scripts; the status line is single-line and short-lived, so it lists the first few
/// problems and counts the rest instead of printing raw JSON.
pub(crate) fn show_result_errors(app: &mut EffectcraftApp, result: &Value) {
    let Some(errors) = result.get("errors").and_then(Value::as_array).filter(|e| !e.is_empty()) else { return };
    let parts: Vec<String> = errors
        .iter()
        .map(|e| match (e.get("file").and_then(Value::as_str), e.get("error").and_then(Value::as_str)) {
            (Some(file), Some(error)) => format!("{file}: {error}"),
            (_, Some(error)) => error.to_string(),
            // A plain message (`file.import`'s errors) reads as itself, not as quoted JSON.
            _ => e.as_str().map_or_else(|| e.to_string(), str::to_string),
        })
        .collect();
    let mut msg = parts.iter().take(3).cloned().collect::<Vec<_>>().join("; ");
    if parts.len() > 3 {
        msg.push_str(&format!("; +{} more", parts.len() - 3));
    }
    app.ui.status = msg;
}

/// Run command `id` with the path picked for it in parameter `key`.
fn run_with_picked(app: &mut EffectcraftApp, id: &str, key: &str, params: &Value, v: Value) -> Result<Value, String> {
    let mut p = params.as_object().cloned().unwrap_or_default();
    p.insert(key.to_string(), v);
    // Picked files import in the background, with the Importing card showing progress.
    if matches!(id, "file.import" | "file.importMultiple" | "file.importAndTrim") {
        p.insert("background".into(), Value::Bool(true));
    }
    // An import lands in the Project panel's selected folder.
    if matches!(id, "file.import" | "file.importMultiple")
        && !p.contains_key("folder")
        && let Some(folder) = crate::panels::project_seq::import_folder(app)
    {
        p.insert("folder".into(), json!(folder));
    }
    // Photoshop files ask how to import them first; numbered stills whether to import them as an
    // image sequence.
    let picked = Value::Object(p.clone());
    if id == "file.import" && crate::panels::dialogs::open_form(app, id, &picked)
        || matches!(id, "file.import" | "file.importMultiple") && crate::panels::forms::open_import_sequence(app, &picked)
    {
        return Ok(json!({"dialog": id}));
    }
    // Save (untitled) becomes Save As.
    let id = if id == "file.save" { "file.saveAs" } else { id };
    let before = home_mark(app);
    let r = app.session.execute(id, Value::Object(p)).map_err(|e| e.to_string());
    if let Err(e) = &r {
        app.ui.status = e.clone();
    }
    leave_home_if_opened(app, before, r.is_ok());
    r
}

/// View ▸ Zoom In / Zoom Out: the next standard magnification (as a share of screen pixels, so
/// 100 % is one comp pixel per screen pixel at any display scaling) above or below `cur`, which is
/// in points per comp pixel like the result.
pub(super) fn zoom_step(cur: f32, ppp: f32, zoom_in: bool) -> f32 {
    const STEPS: [f32; 16] = [0.015, 0.03, 0.0625, 0.125, 0.25, 0.333, 0.5, 0.66, 1.0, 1.5, 2.0, 3.0, 4.0, 8.0, 16.0, 32.0];
    let ppp = if ppp.is_finite() && ppp > 0.0 { ppp } else { 1.0 };
    let shown = cur * ppp;
    let next = if zoom_in {
        STEPS.iter().copied().find(|s| *s > shown + 1e-3).unwrap_or(32.0)
    } else {
        STEPS.iter().rev().copied().find(|s| *s < shown - 1e-3).unwrap_or(0.015)
    };
    next / ppp
}

/// Keyboard zoom scales pan by new/old so the viewer centre
/// stays on the same point. Pan is screen points from the centre; a zero old zoom keeps pan.
pub(super) fn rezoom_pan(pan: egui::Vec2, old: f32, new: f32) -> egui::Vec2 {
    if old == 0.0 || !old.is_finite() || !new.is_finite() {
        return pan;
    }
    pan * (new / old)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Increment and Save in an untitled project only showed an
    /// error: it asks where to save, as Save does.
    #[test]
    fn increment_and_save_asks_for_a_path_in_an_untitled_project() {
        let path = std::env::temp_dir().join(format!("ec-increment-{}.ecproj", std::process::id()));
        let mut app = EffectcraftApp::new(effectcraft_engine::Session::default());
        app.session.execute("comp.new", json!({"width": 16, "height": 16, "duration": 1})).unwrap();
        let picked = path.to_string_lossy().to_string();
        app.hooks.pick_save_file = Some(Box::new(move |_, _| Some(picked.clone())));
        crate::menus::invoke(&mut app, &egui::Context::default(), "file.incrementAndSave", json!({})).unwrap();
        assert!(path.is_file(), "saved where the dialog said");
        assert!(app.session.path.is_some());
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn rezoom_pan_scales_with_the_zoom_ratio() {
        let pan = egui::vec2(10.0, -4.0);
        assert_eq!(rezoom_pan(pan, 1.0, 2.0), egui::vec2(20.0, -8.0));
        assert_eq!(rezoom_pan(pan, 3.0, 3.0), pan);
        assert_eq!(rezoom_pan(pan, 0.0, 2.0), pan);
    }
}
