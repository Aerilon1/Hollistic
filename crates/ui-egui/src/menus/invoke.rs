use super::frontend::{file_dialog, frontend, run_engine};
use super::shortcuts::system_paste_id;
use super::*;

pub fn panel_command_id(p: PanelKind) -> String {
    format!("window.panel.{}", p.id())
}

/// The reveal shortcuts (P, S, R, T, A, E, M, F, L…): the selected clips' keyframe lanes open at
/// that setting. `add` (Shift+key)
/// says nothing when there is nothing to show.
pub fn reveal(app: &mut EffectcraftApp, kind: &str, now: f64, add: bool) {
    // The double-press shortcuts: the same key again within 0.6 s reveals its second set (LL
    // Waveform, TT Mask Opacity, MM all mask properties, EE Expressions, RR Time Remap, AA
    // Material Options, PP paint / Roto Brush, SS selected properties, FF missing
    // effects). A single M shows Mask Path.
    let double = |k: &str| -> Option<&'static str> {
        Some(match k {
            "levels" => "waveform",
            "opacity" => "maskOpacity",
            "masks" => "masks",
            "effects" => "expressions",
            "rotation" => "timeRemap",
            "anchor" => "material",
            "position" => "paint",
            "scale" => "selected",
            "feather" => "missingEffects",
            _ => return None,
        })
    };
    let pressed = kind;
    let again = !add && matches!(app.last_reveal.take(), Some((k, t)) if k == pressed && now - t < 0.6);
    app.last_reveal = Some((if again { String::new() } else { pressed.to_string() }, now));
    let kind = match (again, double(pressed)) {
        (true, Some(d)) => d,
        _ if pressed == "masks" => "maskPath",
        _ => pressed,
    };
    crate::panels::edit_timeline::reveal_kind(app, kind, add);
}

/// Show Time Remap on the clips of a `layer.enableTimeRemap` (`layers` by id, else the selected
/// ones) that have it now: their keyframe lanes open at it.
fn reveal_time_remap(app: &mut EffectcraftApp, params: &Value) {
    let asked: Vec<u64> = match params.get("layers").and_then(Value::as_array) {
        Some(a) => a.iter().filter_map(Value::as_u64).collect(),
        None => app.session.state.selected_layers.iter().map(|l| l.0).collect(),
    };
    let Some(comp) = app.session.active_comp() else { return };
    let (layers, props): (Vec<u64>, Vec<u64>) =
        comp.layers.iter().filter(|l| asked.contains(&l.id.0)).filter_map(|l| Some((l.id.0, l.props.get("timeRemap")?.uid))).unzip();
    if !layers.is_empty() {
        crate::panels::edit_timeline::reveal_props(app, &layers, &props);
    }
}

/// After Alt+Shift+P (A, S, R, T) the keyframe lanes of the clips it keyed open at the property.
fn reveal_keyed(app: &mut EffectcraftApp, keyed: &Value) {
    let field = |k: &str| -> Vec<u64> { keyed.as_array().into_iter().flatten().filter_map(|x| x.get(k).and_then(Value::as_u64)).collect() };
    let (layers, props) = (field("layer"), field("prop"));
    crate::panels::edit_timeline::reveal_props(app, &layers, &props);
}

/// The arrow keys nudge the selected layers 1 pixel at the viewer's magnification (`up`,
/// `down`, `left`, `right`), 10 with Shift (`up10`…), as After Effects does, so zoomed in
/// they move by fractions of a comp pixel. From any panel except Project, Effects & Presets and Render Queue (which own the
/// arrow keys for its own keyboard navigation); not while typing, with a dialog or
/// menu open. With mask points selected the arrows move the points instead. left
/// and right are Ctrl+arrows; the plain ones step frames.
fn nudge(app: &mut EffectcraftApp, ctx: &egui::Context, dir: &str) -> Result<Value, String> {
    let (side, n) = match dir.strip_suffix("10") {
        Some(side) => (side, 10.0),
        None => (dir, 1.0),
    };
    let (x, y) = match side {
        "up" => (0.0, -n),
        "down" => (0.0, n),
        "left" => (-n, 0.0),
        "right" => (n, 0.0),
        _ => return Err(format!("unknown nudge `{dir}`")),
    };
    let st = &app.session.state;
    if matches!(app.ui.focused, PanelKind::Project | PanelKind::EffectsPresets | PanelKind::RenderQueue)
        || (st.selected_layers.is_empty() && st.selected_vertices.is_empty())
        || st.text_edit.is_some()
    {
        return Ok(Value::Null);
    }
    // Screen pixels per comp pixel.
    let zoom = (app.ui.viewer.zoom.unwrap_or_else(|| crate::panels::viewer::last_fit(ctx)) * ctx.pixels_per_point()) as f64;
    let k = if zoom.is_finite() && zoom > 1e-6 { 1.0 / zoom } else { 1.0 };
    if let Some(&v) = st.selected_vertices.first() {
        return match vertex_delta(app, v, [x * k, y * k]) {
            Some(d) => run_engine(app, ctx, "mask.moveVertices", json!({"delta": d})),
            None => Ok(Value::Null),
        };
    }
    run_engine(app, ctx, "layer.nudge", json!({"x": x * k, "y": y * k}))
}

/// Like a drag, every selected point takes the first one's local-space delta.
fn vertex_delta(app: &EffectcraftApp, v: effectcraft_engine::VertexRef, d: [f64; 2]) -> Option<[f64; 2]> {
    use effectcraft_engine::geom::vec2;
    use effectcraft_engine::render::{EvalCtx, three_d};

    let s = &app.session;
    let (cid, comp) = (s.active_comp_id()?, s.active_comp()?);
    let layer = comp.layer(v.layer)?;
    let ectx = EvalCtx { expr: s.expr.as_deref(), ..EvalCtx::new(&s.project, cid, comp, s.time()) };
    let mut l2c = match s.view_camera(cid) {
        Some(cam) if layer.is_3d() => three_d::layer_to_view(&ectx, layer, &cam),
        _ => ectx.layer_to_comp(layer).0,
    };
    if l2c.is_affine() {
        return crate::panels::viewer::path_vertex_delta(&l2c.inverse()?, [0.0; 2], d);
    }
    let path_group = layer.props.find_group(v.mask)?;
    let value = ectx.value(layer, path_group.get("path")?);
    let point = value.as_path()?.vertices.get(v.index)?;
    if let Some(item) = effectcraft_engine::render::shapes::item_matrix(&ectx, layer, v.mask) {
        l2c = l2c * item;
    }
    let position = l2c.apply(vec2(point[0], point[1]));
    crate::panels::viewer::path_vertex_delta(&l2c.inverse()?, [position.x, position.y], d)
}

pub(super) fn no_params(p: &Value) -> bool {
    p.as_object().is_none_or(|m| m.is_empty())
}

/// `{"comp": id}` and nothing else: Composition Settings opens on that comp instead of
/// applying no settings to it.
fn only_comp(p: &Value) -> Option<effectcraft_engine::project::ItemId> {
    let m = p.as_object().filter(|m| m.len() == 1)?;
    m.get("comp")?.as_u64().map(effectcraft_engine::project::ItemId)
}

/// `{"section": name}` or `{"comp": id, "section": name}` and nothing else: the dialog
/// opens on that tab instead of the command applying no settings.
fn section_hint(p: &Value) -> Option<(Option<effectcraft_engine::project::ItemId>, String)> {
    let m = p.as_object().filter(|m| m.keys().all(|k| k == "comp" || k == "section"))?;
    let section = m.get("section")?.as_str()?.to_string();
    let comp = match m.get("comp") {
        None | Some(Value::Null) => None,
        Some(v) => Some(effectcraft_engine::project::ItemId(v.as_u64()?)),
    };
    Some((comp, section))
}

/// Whether [`invoke`]'s result says the command waits on a dialog (a guard or a form deferred it
/// until the user answers, `{"dialog": …}`).
pub fn waits_on_dialog(result: &Value) -> bool {
    result.get("dialog").is_some()
}

/// Execute a UI or engine command by id.
pub fn invoke(app: &mut EffectcraftApp, ctx: &egui::Context, id: &str, mut params: Value) -> Result<Value, String> {
    // Remove Background's Main Subject / All People picked from the UI (the palette, a
    // menu) run the detector in the background, so a cold worker start doesn't hold the window;
    // scripts calling `cutout.auto` through the engine keep the plain, waiting call.
    if id == "cutout.auto"
        && matches!(params.get("kind").and_then(Value::as_str), Some("mainSubject" | "allPeople"))
        && let Some(o) = params.as_object_mut()
        && !o.contains_key("background")
        && !o.contains_key("wait")
    {
        o.insert("background".into(), json!(true));
    }
    crate::control::check_script_render(app, id)?;
    // The Cut Out menu's AI choices and "Click or Paint It Yourself" go on in the Remove
    // Background tool: the result outlined in the viewer, ready for + / − brush fixes.
    if id == "clip.removeBackground"
        && let Some(kind) = params.get("kind").and_then(Value::as_str)
        && (kind == "hand" || effectcraft_engine::commands::clip_actions::ai_kind(kind).is_some())
    {
        let tool = if kind == "hand" { json!({}) } else { json!({"brush": true}) };
        let r = run_engine(app, ctx, id, params)?;
        invoke(app, ctx, "tool.autoCutout", tool)?;
        return Ok(r);
    }
    // While the Footage panel (the trim window) has the focus, I / O, the arrows,
    // Home / End and J / K / L act on its footage; elsewhere they keep their global meaning.
    if let Some(r) = crate::panels::trim_window::keys(app, ctx, id, &params) {
        return r;
    }
    if matches!(id, "effects.copyPresetsFolderPath" | "mediaBrowser.copySourcePath") {
        return frontend(app, ctx, id, params);
    }
    // The UI frees the video memory in a background task (the worker's
    // `unload` can wait seconds on the device); its toast says what was freed.
    if id == "ai.freeGpuMemory" && no_params(&params) {
        return run_engine(app, ctx, id, json!({"wait": false}));
    }
    // Layer ▸ New ▸ Text (menu, shortcut, context menus) puts an insertion point in the centre of
    // the comp, as After Effects does, so typing goes into Source Text rather than running
    // shortcuts. `engine.execute` keeps the headless default.
    if id == "layer.newText" && no_params(&params) {
        return run_engine(app, ctx, id, json!({"text": "", "edit": true}));
    }
    // Auto Captions without choices (menus, Alt+C, the panel) opens the popover.
    if id == "captions.generate" && crate::panels::captions::route(app, ctx, &params) {
        return Ok(json!({"popover": "captions"}));
    }
    // A new folder (File ▸ New, its shortcut, the Project panel's button and context menu) opens
    // with its name ready to type, as in After Effects. The command selects it.
    // `engine.execute` keeps the headless default.
    if id == "project.newFolder" && no_params(&params) {
        let r = run_engine(app, ctx, id, params);
        if r.is_ok() {
            app.show_page(crate::dock::Page::Project);
            crate::panels::project::begin_rename(app, ctx);
        }
        return r;
    }
    // The Project-panel focus redirects apply only while no text edit is open: creating a text
    // layer leaves focus on Project while the insertion point lives in the comp, so during an
    // edit these commands address the text context — redirected, Deselect All would clear a
    // project selection the user is not looking at and silently swallow the edit's own end.
    if no_params(&params) && crate::panels::pages::focused_on(&app.ui, PanelKind::Project) && app.session.state.text_edit.is_none() {
        match id {
            "edit.duplicate" => return run_engine(app, ctx, "project.duplicate", json!({})),
            "edit.selectAll" => {
                let items: Vec<u64> = crate::panels::project::visible_rows(app)
                    .into_iter()
                    .filter(|(id, _)| app.ui.project_search.is_empty() || app.session.project.item(*id).is_some_and(|it| !it.is_folder()))
                    .map(|(id, _)| id.0)
                    .collect();
                return run_engine(app, ctx, "project.select", json!({"items":items}));
            }
            "edit.deselectAll" => return run_engine(app, ctx, "project.select", json!({"items":[]})),
            "edit.cut" | "edit.copy" | "edit.paste" | "edit.copyWithPropertyLinks" | "edit.copyWithRelativePropertyLinks" | "edit.copyExpressionOnly" => {
                return Err("Project clipboard actions are not supported yet".into());
            }
            _ => {}
        }
    }
    // Close follows panel focus too: with the Render Queue active, Cmd+W closes that panel and
    // leaves the active composition open (it used to close the composition next to it).
    if id == "file.close" && no_params(&params) && app.ui.focused == PanelKind::RenderQueue {
        app.apply_dock(craft_ui::docking::Action::Close { panel: PanelKind::RenderQueue })?;
        // The focus goes to a panel that is still there, so the next Close acts on the composition
        // instead of on the queue that is gone.
        let next = [PanelKind::Timeline, PanelKind::Composition, PanelKind::Project].into_iter().find(|p| panel_shown(app, *p)).unwrap_or(PanelKind::Project);
        app.show_panel(next);
        app.focus_panel(ctx, next);
        // Activating a passive viewer emits OpenComp, which raises Timeline. Finish that routing
        // before restoring the destination panel, including when they share the same tab group.
        app.handle_events(ctx);
        app.show_panel(next);
        return Ok(Value::Null);
    }
    // Edit ▸ Paste with SVG markup on the system clipboard pastes it as a shape layer (After
    // Effects 26.3). Copying in the app replaces the system clipboard with a note naming what
    // was copied, so SVG there was copied after anything copied in the app.
    if id == "edit.paste" && no_params(&params) && app.session.state.text_edit.is_none() {
        let text = ctx.data_mut(|d| d.remove_temp::<String>(system_paste_id())).or_else(|| app.hooks.clipboard_text.as_ref().and_then(|f| f()));
        if let Some(svg) = text.filter(|t| effectcraft_engine::vector::is_svg_text(t)) {
            return run_engine(app, ctx, "edit.pasteSvg", json!({"svg": svg}));
        }
    }
    // Clear follows panel focus, including the Edit menu and keyboard shortcut. An open text
    // edit stands down: the user is working in a composition, and the Project-panel redirect
    // would delete it without asking when nothing uses it.
    if id == "edit.clear" && params.as_object().is_some_and(|p| p.is_empty()) && crate::panels::pages::focused_on(&app.ui, PanelKind::Project) {
        if app.session.state.text_edit.is_some() {
            return Ok(Value::Null);
        }
        // Through `invoke`, so deleting items that compositions use still asks first (M3.16).
        return invoke(app, ctx, "project.delete", json!({}));
    }
    if id == "edit.clear" && params.as_object().is_some_and(|p| p.is_empty()) && app.ui.focused == PanelKind::RenderQueue {
        let selected = ctx.data(|d| d.get_temp::<(Vec<u64>, Option<u64>)>(egui::Id::unique("rq-ui"))).and_then(|(_, id)| id);
        return match selected {
            Some(item) => run_engine(app, ctx, "renderQueue.remove", json!({"item": item})),
            None => Err("select a Render Queue item first".into()),
        };
    }
    // Duplicate (Ctrl+D, Edit menu) with the Render Queue focused copies its selected item,
    // as the row's menu does; it used to duplicate layers and complain none was selected.
    if id == "edit.duplicate" && no_params(&params) && app.ui.focused == PanelKind::RenderQueue {
        let selected = ctx.data(|d| d.get_temp::<(Vec<u64>, Option<u64>)>(egui::Id::unique("rq-ui"))).and_then(|(_, id)| id);
        return match selected {
            Some(item) => run_engine(app, ctx, "renderQueue.duplicate", json!({"item": item})),
            None => Err("select a Render Queue item first".into()),
        };
    }
    // Delete / Clear with Effect Controls focused removes what is selected
    // inside a layer (effects, keys, masks), never the selected clips.
    if id == "edit.clear" && no_params(&params) && crate::panels::pages::focused_on(&app.ui, PanelKind::EffectControls) {
        return run_engine(app, ctx, id, json!({"keepLayers": true}));
    }
    // Select All (Ctrl+A, Edit menu) with Effect Controls focused selects the effects of the
    // layer it shows, as in After Effects, not every layer. A layer without effects falls through.
    if id == "edit.selectAll"
        && no_params(&params)
        && crate::panels::pages::focused_on(&app.ui, PanelKind::EffectControls)
        && app.session.state.text_edit.is_none()
    {
        let shown = app.session.active_comp().and_then(|c| app.session.state.selected_layers.first().and_then(|l| c.layer(*l)));
        let all: Vec<_> = shown
            .and_then(|l| {
                l.effects()
                    .map(|fx| fx.groups().filter(|g| matches!(g.kind, effectcraft_engine::project::GroupKind::Effect { .. })).map(|g| (l.id, g.uid)).collect())
            })
            .unwrap_or_default();
        if !all.is_empty() {
            app.session.state.selected_props = all;
            return Ok(Value::Null);
        }
    }
    // Ease Preset… (menu, Graph Editor) opens the Curve Editor; with a preset or
    // curve in the parameters (automation) the command still runs.
    if id == "keys.easePreset" && no_params(&params) {
        crate::panels::curves::open_on(app, crate::panels::curves::CurvesTab::Ease); // Curves' Ease tab
        return Ok(json!({"panel": "curveEditor"}));
    }
    // Shift+Delete deletes the Project panel's selection without asking; it does nothing in the
    // other panels.
    if id == "project.deleteWithoutConfirmation" {
        if !crate::panels::pages::focused_on(&app.ui, PanelKind::Project) {
            // In a sequence's Edit view Shift+Delete is Ripple Delete.
            if let Some((to, p)) = crate::panels::edit_timeline::reroute(app, id, &params) {
                return invoke(app, ctx, &to, p);
            }
            return Ok(Value::Null);
        }
        return crate::panels::delete_items::delete_confirmed(app, ctx, json!({}));
    }
    let now = app.now();
    // Closing a modified project asks to save it first; the command runs once answered.
    if crate::panels::unsaved::guard(app, id, &params) {
        return Ok(json!({"dialog": "unsavedChanges"}));
    }
    // Deleting Project items that compositions use asks first, as in After Effects.
    if crate::panels::delete_items::guard(app, id, &params) {
        return Ok(json!({"dialog": "deleteItems"}));
    }
    // Un-precompose that would change the picture lists why and asks before unpacking anyway.
    if crate::panels::unprecompose::guard(app, id, &params)? {
        return Ok(json!({"dialog": "unprecompose"}));
    }
    // Purging the AI caches (or all caches) says what goes and asks first.
    if crate::panels::purge_confirm::guard(app, id, &params)? {
        return Ok(json!({"dialog": "purgeCaches"}));
    }
    // Edit mode. Project Setup is a dialog.
    if id == "app.projectSetup" {
        crate::panels::edit_timeline::open_setup(ctx);
        return Ok(json!({"dialog": "projectSetup"}));
    }
    // The Edit-view meanings of S (split), [ ], Up / Down, Alt+Left / Right, M, Delete
    // and the clipboard.
    if let Some((to, p)) = crate::panels::edit_timeline::reroute(app, id, &params) {
        return invoke(app, ctx, &to, p);
    }
    if crate::panels::edit_timeline::edit_only(app, id, &params) {
        return Ok(Value::Null);
    }
    // J / K and Select All Keyframes act on what the keyframe lanes show (their properties).
    if matches!(id, "time.nextKey" | "time.previousKey" | "keys.selectAll")
        && ["visible", "layers", "layer", "prop"].iter().all(|k| params.get(*k).is_none())
        && let Some(c) = app.session.active_comp_arc()
    {
        let visible = crate::panels::edit_timeline::lane_props(app, &c);
        if !visible.is_empty() {
            let mut p = if params.is_object() { params.clone() } else { json!({}) };
            p["visible"] = json!(visible);
            return run_engine(app, ctx, id, p);
        }
    }
    // New Camera/Light and Camera/Light Settings without parameters open their dialogs.
    if crate::panels::dialogs_3d::route(app, id, &params)? {
        return Ok(Value::Null);
    }
    // New 3D Primitive without parameters opens its dialog.
    if crate::panels::primitive_dialog::route(app, id, &params)? {
        return Ok(Value::Null);
    }
    // Layer Settings on a solid, adjustment layer or null opens its settings dialog.
    if crate::panels::dialogs::route_layer_settings(app, id, &params)? {
        return Ok(Value::Null);
    }
    // Interpret Footage ▸ AI Processing… without a chain opens its dialog.
    if crate::panels::ai_process::route(app, id, &params)? {
        return Ok(json!({"dialog": "aiProcessing"}));
    }
    // Composition ▸ Make Versions… without parameters opens its dialog.
    if crate::panels::versions_dialog::route(app, id, &params)? {
        return Ok(json!({"dialog": "makeVersions"}));
    }
    if crate::panels::dub_ui::route(app, id, &params)? {
        return Ok(json!({"dialog": "dub"})); // Dub to English... without settings opens its dialog
    }
    // Layer ▸ Audio ▸ Normalize Audio... without parameters opens its dialog.
    if crate::panels::audio_normalize_ui::route(app, id, &params)? {
        return Ok(json!({"dialog": crate::panels::audio_normalize_ui::opened(app)})); // Or the Auto Duck dialog
    }
    // Shared docking: `window.dockAction`, craft-ui's `window.panel.*` commands, `ui.dock`,
    // `ui.dock.reset` and `window.panelWindow`.
    if let Some(result) = crate::dock_ui::route(app, ctx, id, &params) {
        return result;
    }
    // Legacy per-panel / per-workspace ids (`window.panel.Project`, `window.workspace.default`).
    if let Some(rest) = id.strip_prefix("window.panel.") {
        return frontend(app, ctx, "window.panel", json!({"panel": rest}));
    }
    if let Some(ws) = id.strip_prefix("window.workspace.") {
        if ws == "reset" {
            return frontend(app, ctx, "window.resetWorkspace", json!({}));
        }
        return frontend(app, ctx, "window.workspace", json!({"name": ws}));
    }
    if let Some(t) = id.strip_prefix("tool.") {
        // C cycles through the camera tools.
        if t == "camera" {
            let tools = [Tool::Orbit, Tool::PanCamera, Tool::Dolly];
            let next = match tools.iter().position(|x| *x == app.ui.tool) {
                Some(i) => tools[(i + 1) % tools.len()],
                None => Tool::Orbit,
            };
            app.ui.tool = next;
            return Ok(json!({"tool": next}));
        }
        // Slot shortcuts cycle through the slot's tools.
        let slot = match t {
            "shape" => Some(8),
            "pen" => Some(9),
            "type" => Some(10),
            "brush" => Some(Tool::BRUSH_SLOT),
            "rotoBrush" => Some(Tool::CUTOUT_SLOT),
            _ => None,
        };
        if let Some(si) = slot {
            let tools: Vec<Tool> = crate::state::Tool::SLOTS.get(si).map(|s| s.to_vec()).unwrap_or_default();
            if tools.is_empty() {
                return Err(format!("unknown tool `{t}`"));
            }
            let cur = tools.iter().position(|x| *x == app.ui.tool);
            let next = match cur {
                Some(i) => tools[(i + 1) % tools.len()],
                None => app.ui.slot_tools.get(si).copied().filter(|x| tools.contains(x)).unwrap_or(tools[0]),
            };
            app.ui.tool = next;
            if si < app.ui.slot_tools.len() {
                app.ui.slot_tools[si] = next;
            }
            return Ok(json!({"tool": next}));
        }
        let tool = Tool::from_name(t).ok_or_else(|| format!("unknown tool `{t}`"))?;
        app.ui.tool = tool;
        if tool == Tool::AutoCutout {
            crate::panels::cutout_tool::opened(ctx, &params); // Hollistic: `{brush}` from the clip menu
        }
        return Ok(json!({"tool": tool}));
    }
    if let Some(dir) = id.strip_prefix("viewer.nudge.") {
        return nudge(app, ctx, dir);
    }
    // The arrow keys' frame steps.
    if let Some(step) = id.strip_prefix("time.arrow.") {
        let frames = match step {
            "next" => 1,
            "previous" => -1,
            "forward10" => 10,
            "back10" => -10,
            _ => return Err(format!("unknown frame step `{step}`")),
        };
        // (Not in the Project panel: its keyboard navigation owns the arrows since v0.10.0, #961.)
        if app.session.active_comp().is_none() || app.ui.focused == PanelKind::Project {
            return Ok(Value::Null);
        }
        return run_engine(app, ctx, "time.step", json!({"frames": frames}));
    }
    if let Some(k) = id.strip_prefix("timeline.reveal.") {
        if k == "animated" {
            return run_engine(app, ctx, "anim.reveal", json!({"kind": "keyframes"}));
        }
        reveal(app, k, now, false);
        return Ok(Value::Null);
    }
    if let Some(k) = id.strip_prefix("timeline.keyAt.") {
        let r = run_engine(app, ctx, "keys.toggleTransform", json!({"prop": k}))?;
        reveal_keyed(app, &r);
        return Ok(r);
    }
    if let Some(k) = id.strip_prefix("timeline.revealAdd.") {
        reveal(app, k, now, true);
        return Ok(json!({"revealed": [k]}));
    }
    // U reveals keyframed properties; UU (pressed twice quickly) all modified properties.
    if id == "anim.reveal" && params.get("kind").and_then(Value::as_str) == Some("keyframes") {
        let last = app.last_reveal.take();
        app.last_reveal = Some(("keyframes".into(), now));
        match last {
            Some((k, t)) if k == "keyframes" && now - t < 0.6 => {
                return run_engine(app, ctx, "anim.reveal", json!({"kind": "modified"}));
            }
            _ => {}
        }
    }
    // A UI-only command (not in the engine's menus), so `frontend` gets it from here.
    if id == "window.maximizeApp" {
        return frontend(app, ctx, id, params);
    }
    // Docking: {panel, anchor, zone: center|left|right|top|bottom}, {panel, rect?}, {panel?}.
    if let Some(op) = id.strip_prefix("window.").filter(|o| matches!(*o, "maximizePanel" | "dockPanel" | "floatPanel" | "closePanel")) {
        let panel_of = |k: &str| params.get(k).and_then(Value::as_str).map(|s| PanelKind::from_name(s).ok_or(format!("unknown panel `{s}`")));
        match op {
            "maximizePanel" => {
                let p = match panel_of("panel") {
                    Some(p) => p?,
                    None => app.panel_at(ctx.pointer_hover_pos()),
                };
                app.toggle_maximize(p);
                return Ok(json!({"maximized": app.ui.maximized}));
            }
            "closePanel" => {
                let p = panel_of("panel").ok_or("closePanel: need `panel`")??;
                if app.ui.dock.is_open(p) {
                    app.apply_dock(craft_ui::docking::Action::Close { panel: p })?;
                }
                return Ok(Value::Null);
            }
            "floatPanel" => {
                let p = panel_of("panel").ok_or("floatPanel: need `panel`")??;
                let r = match params.get("rect") {
                    Some(value) => serde_json::from_value::<[f32; 4]>(value.clone()).map_err(|_| "rect must contain four finite numbers")?,
                    None => crate::dock_ui::default_float_rect(ctx.content_rect()),
                };
                app.apply_dock(craft_ui::docking::Action::Float { panel: p, rect: r }).map_err(|e| format!("can't undock {}: {e}", p.title()))?;
                return Ok(Value::Null);
            }
            _ => {
                // craft-ui's `window.panel.dock`: zones center/tab, left/right/top/bottom (a split
                // beside the anchor), above/below; without an anchor a side zone docks along that
                // edge of the whole workspace.
                let p = panel_of("panel").ok_or("dockPanel: need `panel`")??;
                let mut command = json!({"command": "window.panel.dock", "panel": p});
                if let Some(anchor) = panel_of("anchor") {
                    command["anchor"] = json!(anchor?);
                    command["zone"] = json!("center");
                }
                if let Some(zone) = params.get("zone") {
                    let zone = zone.as_str().ok_or("zone: center|tab|left|right|top|bottom|above|below")?.to_ascii_lowercase();
                    if command.get("anchor").is_some() || zone != "center" {
                        command["zone"] = json!(zone);
                    }
                }
                if let Some(before) = panel_of("before") {
                    command["before"] = json!(before?);
                }
                let command: craft_ui::docking::DockCommand<PanelKind> =
                    serde_json::from_value(command).map_err(|e| format!("dockPanel: zone: center|tab|left|right|top|bottom|above|below ({e})"))?;
                app.run_dock_command(ctx, command).map_err(|e| format!("can't dock {}: {e}", p.title()))?;
                app.show_panel(p);
                return Ok(Value::Null);
            }
        }
    }
    if id == "markers.dialog" {
        // The Composition/Layer Marker dialog (double-click a marker): {layer?, index}.
        let index = params.get("index").and_then(Value::as_u64).ok_or("markers.dialog: need `index`")? as usize;
        let layer = params.get("layer").and_then(Value::as_u64);
        crate::panels::markers_ui::open_dialog(app, crate::panels::markers_ui::MarkerRef { layer, index })?;
        return Ok(json!({"dialog": id}));
    }

    if id == "view.theme.toggle" {
        app.cycle_appearance(ctx);
        return Ok(json!({"appearanceMode": app.session.prefs.appearance.appearance_mode}));
    }
    if let Some(th) = id.strip_prefix("view.theme.") {
        let k = crate::theme::ThemeKind::from_name(th).ok_or("unknown theme")?;
        app.set_theme(ctx, k);
        return Ok(Value::Null);
    }
    let timing = |app: &mut EffectcraftApp, op: &str| app.session.execute("layer.timing", json!({"op": op})).map_err(|e| e.to_string());
    match id {
        "playback.ramPreview" => {
            app.toggle_play_with(now, effectcraft_engine::preview::PreviewShortcut::Numpad0);
            return Ok(json!({"playing": app.playback.playing}));
        }
        "playback.preview.shiftSpacebar" | "playback.preview.shiftNumpad0" | "playback.preview.altNumpad0" => {
            let sc = effectcraft_engine::preview::PreviewShortcut::parse(id.trim_start_matches("playback.preview.")).ok_or("unknown preview shortcut")?;
            app.toggle_play_with(now, sc);
            return Ok(json!({"playing": app.playback.playing}));
        }
        "playback.stop" => {
            app.stop();
            return Ok(Value::Null);
        }
        // The focused Layer panel has its own magnification; otherwise the Composition viewer.
        "view.fit" if app.ui.focused == PanelKind::Layer => {
            app.ui.layer_zoom = None;
            app.ui.layer_pan = [0.0, 0.0];
            return Ok(Value::Null);
        }
        "view.fit" => {
            app.ui.viewer.zoom = None;
            app.ui.viewer.fit_up_to_100 = false;
            app.ui.viewer.pan = [0.0, 0.0];
            return Ok(Value::Null);
        }
        "timeline.scrollToTime" => app.ui.timeline.scroll_to = Some(crate::state::ScrollTo::Time),
        "timeline.scrollToLayer" => app.ui.timeline.scroll_to = Some(crate::state::ScrollTo::Layer),
        "view.fitUpTo100" => {
            app.ui.viewer.zoom = None;
            app.ui.viewer.fit_up_to_100 = true;
            app.ui.viewer.pan = [0.0, 0.0];
            return Ok(Value::Null);
        }
        // The second Zoom In / Zoom Out shortcuts (Ctrl+= / Ctrl+-).
        "view.zoomIn.second" => return invoke(app, ctx, "view.zoomIn", json!({})),
        "view.zoomOut.second" => return invoke(app, ctx, "view.zoomOut", json!({})),
        // Shift+, / Shift+.: the previous / next open composition (the viewer's tabs).
        "view.nextItem" | "view.previousItem" => {
            let open = app.session.state.open_comps.clone();
            let Some(i) = app.session.state.active_comp.and_then(|c| open.iter().position(|o| *o == c)) else { return Ok(Value::Null) };
            let step = if id == "view.nextItem" { 1 } else { open.len().saturating_sub(1) };
            let Some(next) = open.get((i + step) % open.len().max(1)).copied().filter(|n| Some(*n) != app.session.state.active_comp) else {
                return Ok(Value::Null);
            };
            return run_engine(app, ctx, "comp.open", json!({"comp": next.0}));
        }
        // \\: between the Composition viewer and the Timeline.
        "window.toggleCompTimeline" => {
            let to = if app.ui.focused == PanelKind::Timeline { crate::panels::viewers::active_panel(app) } else { PanelKind::Timeline };
            app.show_panel(to);
            return Ok(json!({"focused": to.id()}));
        }
        // Alt+Shift+, / Alt+Shift+.: the previous / next tab of the focused panel's group.
        "window.nextPanel" | "window.previousPanel" => {
            let focused = app.ui.focused;
            let group = app.ui.dock.group_of(focused);
            let Some(i) = group.iter().position(|p| *p == focused) else { return Ok(Value::Null) };
            let step = if id == "window.nextPanel" { 1 } else { group.len().saturating_sub(1) };
            if let Some(next) = group.get((i + step) % group.len().max(1)).copied() {
                app.show_panel(next);
            }
            return Ok(json!({"focused": app.ui.focused.id()}));
        }
        // Ctrl+Shift+W: with a viewer or the Timeline active, every open composition closes;
        // any other panel closes itself.
        "window.closeAll" => {
            let focused = app.ui.focused;
            if matches!(focused, PanelKind::Composition | PanelKind::Timeline | PanelKind::Viewer(_)) {
                for c in app.session.state.open_comps.clone() {
                    run_engine(app, ctx, "comp.close", json!({"comp": c.0}))?;
                }
            } else {
                app.close_panel(focused);
            }
            return Ok(Value::Null);
        }
        "view.actualSize" if app.ui.focused == PanelKind::Layer => {
            app.ui.layer_zoom = Some(1.0 / ctx.pixels_per_point());
            app.ui.layer_pan = [0.0, 0.0];
            return Ok(Value::Null);
        }
        "view.actualSize" => {
            app.ui.viewer.zoom = Some(1.0 / ctx.pixels_per_point());
            app.ui.viewer.pan = [0.0, 0.0];
            return Ok(Value::Null);
        }
        "view.safeMargins" => app.ui.viewer.safe_margins = !app.ui.viewer.safe_margins,
        "view.transparencyGrid" => app.ui.viewer.transparency_grid = !app.ui.viewer.transparency_grid,
        "view.fastPreviews" => {
            // With a mode: Fast Previews ▸ Off / Adaptive Resolution / Draft / Fast Draft /
            // Wireframe; without: toggle Draft quality (Settings ▸ Previews).
            if params.get("mode").is_some() {
                return run_engine(app, ctx, "view.fastPreviewMode", params);
            }
            let on = !app.ui.viewer.fast_preview;
            app.set_pref("previews.fastPreviews", json!(on))?;
            app.ui.viewer.fast_preview = on;
        }
        "timeline.zoomIn" | "timeline.zoomOut" => {
            let k = if id == "timeline.zoomIn" { crate::panels::timeline_core::ZOOM_STEP } else { 1.0 / crate::panels::timeline_core::ZOOM_STEP };
            crate::panels::timeline_core::zoom(app, ctx, k);
            return Ok(Value::Null);
        }
        "timeline.zoomFit" => crate::panels::timeline_core::toggle_fit_zoom(app, ctx),
        "timeline.zoomFrameToggle" => crate::panels::timeline_core::toggle_frame_zoom(app, ctx),
        // Shift+F3 opens Curves on its Graph tab.
        "timeline.graphEditor" => crate::panels::curves::open_on(app, crate::panels::curves::CurvesTab::Graph),
        "timeline.workAreaBegin" => return app.session.execute("comp.workArea", json!({"set": "begin"})).map_err(|e| e.to_string()),
        "timeline.workAreaEnd" => return app.session.execute("comp.workArea", json!({"set": "end"})).map_err(|e| e.to_string()),
        "timeline.moveInToTime" => return timing(app, "moveInToTime"),
        "timeline.moveOutToTime" => return timing(app, "moveOutToTime"),
        "timeline.trimInToTime" => return timing(app, "trimInToTime"),
        "timeline.trimOutToTime" => return timing(app, "trimOutToTime"),
        "app.home" => app.ui.start_screen = !app.ui.start_screen,
        "app.newComp" | "comp.new" if no_params(&params) => crate::panels::dialogs::open_new_comp(app),
        "app.compSettings" | "comp.settings" if no_params(&params) => crate::panels::dialogs::open_comp_settings(app)?,
        "app.compSettings" | "comp.settings" if only_comp(&params).is_some() => {
            crate::panels::dialogs::open_comp_settings_for(app, only_comp(&params).ok_or("missing `comp`")?)?
        }
        // Sequence Settings... (`{"section": "sequence"}`, optionally with `comp`) opens the dialog on that tab.
        "app.compSettings" | "comp.settings" if section_hint(&params).is_some() => {
            let (cid, section) = section_hint(&params).ok_or("missing `section`")?;
            crate::panels::dialogs::open_comp_settings_section(app, cid, &section)?
        }
        "app.solidSettings" | "layer.newSolid" if no_params(&params) => crate::panels::dialogs::open_new_solid(app)?,
        "keys.velocity" if no_params(&params) => crate::panels::key_dialogs::open_velocity(app)?,
        "keys.interpolation" if no_params(&params) => crate::panels::key_dialogs::open_interpolation(app)?,
        // `clip.speedDuration` is the Edit view's name for it.
        "layer.timeStretch" | "clip.speedDuration" if no_params(&params) => crate::panels::key_dialogs::open_time_stretch(app)?,
        _ => {
            if id == "renderQueue.render" && params.get("wait").is_none() {
                // The UI renders in the background; the panel shows progress.
                let mut p = params.clone();
                if let Some(m) = p.as_object_mut() {
                    m.insert("wait".into(), json!(false));
                } else {
                    p = json!({"wait": false});
                }
                app.show_panel(PanelKind::RenderQueue);
                return app.session.execute(id, p).map_err(|e| e.to_string());
            }
            if id == "renderQueue.add" {
                let r = app.session.execute(id, params).map_err(|e| e.to_string());
                match &r {
                    Ok(_) => app.show_panel(PanelKind::RenderQueue),
                    Err(e) => app.ui.status = e.clone(),
                }
                return r;
            }
            if let Some(r) = file_dialog(app, id, &params) {
                return r;
            }
            if matches!(id, "layer.precompose" | "clip.precompose") && params.get("name").is_none() {
                crate::panels::precomp::open(app, &params)?;
                return Ok(json!({"dialog": id}));
            }
            if crate::panels::dialogs::open_form(app, id, &params) {
                return Ok(json!({"dialog": id}));
            }
            if id == "renderQueue.render" && params.get("wait").is_none() {
                // The UI renders in the background; the panel shows progress.
                let mut p = params.clone();
                if let Some(m) = p.as_object_mut() {
                    m.insert("wait".into(), json!(false));
                } else {
                    p = json!({"wait": false});
                }
                app.show_panel(PanelKind::RenderQueue);
                return app.session.execute(id, p).map_err(|e| e.to_string());
            }
            if id == "renderQueue.add" {
                let r = app.session.execute(id, params).map_err(|e| e.to_string());
                match &r {
                    Ok(_) => app.show_panel(PanelKind::RenderQueue),
                    Err(e) => app.ui.status = e.clone(),
                }
                return r;
            }
            // An effect added to a layer (Effect menu, Last Effect, dropped on a layer) brings
            // up Effect Controls on that layer, as in After Effects.
            if matches!(id, "effect.apply" | "effect.applyLast") {
                // Hollistic: an effect added by hand starts at values that show it.
                let mut params = params;
                if let Some(o) = params.as_object_mut() {
                    o.entry("starter").or_insert(serde_json::Value::Bool(true));
                } else if params.is_null() {
                    params = serde_json::json!({"starter": true});
                }
                let r = run_engine(app, ctx, id, params.clone());
                if let Ok(applied) = &r {
                    crate::panels::effect_controls::reveal_applied(app, ctx, &params);
                    crate::panels::effect_controls::choose_files_after_apply(app, applied);
                }
                return r;
            }
            // Hollistic: a new title is ready to type in, its words selected, with its font and size
            // showing in the Inspector.
            if id == "clip.addTitle" {
                let r = run_engine(app, ctx, id, params);
                if let Some(layer) = r.as_ref().ok().and_then(|v| v.get("layer")).and_then(serde_json::Value::as_u64) {
                    crate::panels::viewer_text::note_edit_started(ctx);
                    app.raise_page(crate::dock::Page::Properties);
                    if let Err(e) = run_engine(app, ctx, "text.edit", serde_json::json!({"layer": layer})) {
                        app.ui.status = e;
                    }
                }
                return r;
            }
            // Enabling time remapping twirls its layers open on Time Remap and its two keys.
            if id == "layer.enableTimeRemap" {
                let r = run_engine(app, ctx, id, params.clone());
                if r.as_ref().is_ok_and(|on| on.as_bool() == Some(true)) {
                    reveal_time_remap(app, &params);
                }
                return r;
            }
            // Hollistic: the stopwatch's first keyframe opens the clip's keyframe lane on the
            // timeline (if it isn't open already), so the new keyframe shows where it can be moved.
            if id == "prop.toggleAnimation" {
                let r = run_engine(app, ctx, id, params.clone());
                if r.as_ref().is_ok_and(|on| on.as_bool() == Some(true)) {
                    crate::panels::edit_timeline::reveal_new_animation(app, &params);
                }
                return r;
            }
            // A refused transition (short handles) offers a way out; many cuts report the skipped ones.
            if id == "clip.transition" {
                let r = run_engine(app, ctx, id, params.clone());
                crate::panels::edit_timeline::transition_fit::after(ctx, app, &params, &r);
                return r;
            }
            if id == "layer.rename" && params.get("name").is_none() {
                // The clip renames on its bar; a selected group in the inspector.
                crate::panels::timeline_core::begin_rename(app, ctx);
                return Ok(Value::Null);
            }
            return run_engine(app, ctx, id, params);
        }
    }
    Ok(Value::Null)
}
