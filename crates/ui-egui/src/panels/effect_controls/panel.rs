use super::common::{Actions, PARAM_NAME_X, ROW, effect_active, locked_layer, selected_layer, toggle_lock};
use super::editors::{curves_editor, editor_height, histogram_only, levels_editor, object_matte_editor, roto_editor, warp_editor};
use super::rows::{FxScope, group_rows, toggle_closed};
use super::{Align2, Color32, EffectcraftApp, EvalCtx, GroupKind, Icon, Layer, PropGroup, Rect, Sense, Stroke, Tokens, json, pos2, vec2, widgets};
use crate::dock::{PanelKind, WorkspaceExt as _};

/// Plain Right / Left Arrow expand / collapse the selected effects, as in After Effects, before
/// the arrows' layer nudge runs. Only while Effect Controls has the focus and is on screen: the
/// front tab of its frame, drawn last frame (a maximized frame hides every other frame and every
/// floating window), not behind Home. With no effect header selected the arrows still nudge.
/// Plain Down / Up Arrow select the next / previous effect in the same case, stopping at
/// the ends; they change only the selection.
pub(crate) fn handle_disclosure_key(app: &mut EffectcraftApp, ctx: &egui::Context, key: egui::Key) -> bool {
    let panel = PanelKind::EffectControls;
    if app.ui.focused != panel
        || app.ui.start_screen
        || app.session.state.text_edit.is_some()
        || !app.ui.dock.is_visible(panel)
        || !app.dock_rects.iter().any(|(p, _)| *p == panel)
        || !matches!(key, egui::Key::ArrowLeft | egui::Key::ArrowRight | egui::Key::ArrowUp | egui::Key::ArrowDown)
    {
        return false;
    }
    // The layer the panel shows: a locked panel keeps its own, whatever is selected.
    let Some(layer) = locked_layer(app, ctx).or_else(|| selected_layer(app)) else { return false };
    let Some(effects) = layer.effects() else { return false };
    if matches!(key, egui::Key::ArrowUp | egui::Key::ArrowDown) {
        let lid = layer.id;
        let fx: Vec<_> = effects.groups().filter(|g| matches!(&g.kind, GroupKind::Effect { .. })).map(|g| g.uid).collect();
        // From the effect picked last, as a Shift-click range starts there.
        let sel = &app.session.state.selected_props;
        let Some(at) = sel.iter().rev().find_map(|(l, u)| if *l == lid { fx.iter().position(|f| f == u) } else { None }) else {
            return false;
        };
        let to = if key == egui::Key::ArrowDown { at.saturating_add(1).min(fx.len().saturating_sub(1)) } else { at.saturating_sub(1) };
        if let Some(uid) = fx.get(to).copied() {
            // The mask points and keyframes picked before it go, so Delete acts on this effect.
            let st = &mut app.session.state;
            st.selected_props = vec![(lid, uid)];
            st.selected_vertices.clear();
            st.selected_keys.clear();
        }
        return true;
    }
    let mut handled = false;
    for g in effects.groups() {
        if matches!(&g.kind, GroupKind::Effect { .. }) && app.session.state.selected_props.contains(&(layer.id, g.uid)) {
            if key == egui::Key::ArrowLeft {
                app.ui.fx_closed.insert(g.uid);
            } else {
                app.ui.fx_closed.remove(&g.uid);
            }
            handled = true;
        }
    }
    handled
}

// ---------------------------------------------------------------------------------------------

/// Open the rename field on effect `uid` (Enter with the effect selected), name selected.
pub fn start_rename(ctx: &egui::Context, uid: u64, name: &str) {
    let id = egui::Id::unique(("ec-rename", uid));
    ctx.data_mut(|d| d.insert_temp(id, name.to_string()));
    ctx.data_mut(|d| d.insert_temp(id.with("select"), true));
    // The field takes the focus the frame it is first drawn (`rename_field`'s `start`):
    // asked for here, before the field exists, egui dropped it and the typing went nowhere (the
    // next Enter then opened the name again in the Timeline).
    ctx.data_mut(|d| d.insert_temp(id.with("start"), true));
}

/// What Effect Controls says for a layer with no effects: a 3D primitive or model
/// has none and takes none.
pub fn empty_hint(layer: &Layer) -> &'static str {
    if layer.source.is_model() {
        "3D primitives take no effects: group them into one clip or use an adjustment layer"
    } else {
        "No effects. Drag one from the Effects panel."
    }
}

/// The empty-state hint, centred and wrapped to the panel: the primitive's
/// line is longer than a narrow Effect Controls and ran off both sides.
/// Hollistic: under the layer's own groups, which start at `top`.
fn paint_empty_hint(app: &mut EffectcraftApp, bp: &egui::Painter, body: Rect, top: f32, text: &str, color: Color32) {
    let mut job = egui::text::LayoutJob::simple(text.to_string(), Tokens::ui(12.0), color, (body.width() - 24.0).max(40.0));
    job.halign = egui::Align::Center;
    let galley = bp.layout_job(job);
    let at = pos2(body.center().x, top + 36.0 - galley.size().y / 2.0);
    app.auto.add("effectControls.emptyHint", galley.rect.translate(at.to_vec2()), text);
    bp.galley(at, galley, color);
}

/// Where an effect header's parts sit, for its rename field.
struct EffectHdr<'a> {
    g: &'a PropGroup,
    shown: &'a str,
    missing: bool,
    r: Rect,
    tw: Rect,
    rx: f32, // Was `reset: Rect`: the name field ends left of `Look ▾` (Reset's left edge without looks)
    rename_id: egui::Id,
    layer_id: u64,
}

fn describe_header(response: &egui::Response, header: &EffectHdr<'_>, active: bool) {
    response.widget_info(|| {
        let label = if header.missing { crate::i18n::tr_args("{} (effect not installed)", &[&header.shown]) } else { header.shown.to_owned() };
        egui::WidgetInfo::selected(egui::Role::Button, true, active, label)
    });
    if header.missing {
        response.clone().on_hover_text(crate::i18n::tr("Effect not installed"));
    }
}

/// The effect header's name field while renaming: Enter or blur commits, Escape cancels.
fn rename_field(app: &mut EffectcraftApp, ui: &mut egui::Ui, h: &EffectHdr, mut value: String, actions: &mut Actions) {
    let EffectHdr { g, shown, r, tw, rx, rename_id, layer_id, .. } = *h;
    let ctx = ui.ctx().clone();
    let name_rect = Rect::from_min_max(pos2(tw.max.x + 6.0, r.min.y + 2.0), pos2(rx - 6.0, r.max.y - 2.0)); // rx
    let response = ui.put(name_rect, egui::TextEdit::singleline(&mut value).id(rename_id.with("field")).font(Tokens::semibold(12.0)));
    // Focus the field the frame it first exists: focusing an id not yet on screen leaves
    // the accessibility tree with a focus it doesn't contain.
    let started = ctx.data_mut(|d| d.remove_temp::<bool>(rename_id.with("start"))).is_some();
    if started {
        crate::widgets::select_all(&ctx, response.id, &value);
        response.request_focus();
    }
    app.auto.add(&format!("effectControls.effect.{}.nameEdit", g.uid), name_rect, "Effect name");
    if ctx.data_mut(|d| d.remove_temp::<bool>(rename_id.with("select"))).unwrap_or(false) {
        widgets::select_all(&ctx, response.id, &value);
    }
    // Escape cancels. egui drops the field's focus on Escape in the same frame, so the
    // key is checked on the focus being lost as well as held.
    // (Not on the frame it opens: the Enter that opened it is still in this frame's input.)
    let escape = !started && (response.has_focus() || response.lost_focus()) && ui.input(|i| i.key_pressed(egui::Key::Escape));
    let commit = !started && (response.lost_focus() || (response.has_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter))));
    if escape || commit {
        // The Enter that commits the name is not also the Enter shortcut, which renamed the
        // selected effect again in the Timeline (the field reopened there).
        if ui.input(|i| i.key_pressed(egui::Key::Enter)) {
            crate::menus::enter_used(&ctx);
        }
        ctx.data_mut(|d| d.remove::<String>(rename_id));
        // The field opens with the drawn name, so committing it unchanged is not a rename.
        if !escape && !value.trim().is_empty() && value != shown {
            actions.push(("prop.renameGroup".into(), json!({"layer": layer_id, "prop": g.uid, "name": value})));
        }
    } else {
        ctx.data_mut(|d| d.insert_temp(rename_id, value));
    }
}

struct EditorCx<'a> {
    bp: &'a egui::Painter,
    layer: &'a Layer,
    ectx: &'a EvalCtx<'a>,
}

/// An effect's custom editor (curves, levels, roto...), or the histogram-only fallback.
fn effect_editor(app: &mut EffectcraftApp, ui: &mut egui::Ui, cx: &EditorCx, g: &PropGroup, er: Rect, actions: &mut Actions) {
    let GroupKind::Effect { effect } = &g.kind else { return };
    match effect.as_str() {
        "ec.color.curves" => curves_editor(app, ui, cx.bp, cx.layer, g, cx.ectx, er, actions),
        effectcraft_engine::effects::warp_stab::ID => warp_editor(app, ui, cx.bp, cx.layer, g, cx.ectx, er, actions),
        effectcraft_engine::effects::camera_tracker::ID => crate::panels::camera_tracker_ui::editor(app, ui, cx.bp, cx.layer, g, er, actions),
        effectcraft_engine::effects::roto::ID => roto_editor(app, ui, cx.bp, cx.layer, g, er, actions),
        effectcraft_engine::effects::object_matte::ID => object_matte_editor(app, ui, cx.bp, cx.layer, g, er, actions),
        "ec.color.levels" | "ec.color.levelsic" => levels_editor(app, ui, cx.bp, cx.layer, g, effect, cx.ectx, er, actions),
        crate::panels::fx_editors::GLOW | crate::panels::fx_editors::RESHAPE => {
            crate::panels::fx_editors::header_editor(app, ui, cx.bp, cx.layer, g, effect, cx.ectx, er, actions)
        }
        // The fork's header editors (custom_fx_ui's table).
        e if crate::panels::custom_fx_ui::owns(e) => crate::panels::custom_fx_ui::editor(app, ui, cx.bp, cx.layer, g, cx.ectx, er, actions),
        _ => histogram_only(app, ui, cx.bp, cx.layer, g, er),
    }
}

struct ReorderDrag<'a> {
    tops: &'a [(u64, f32)],
    y: f32,
    du: u64,
    drag_id: egui::Id,
    layer_id: u64,
}

/// Drag an effect header to reorder: the insertion line between headers, and the drop.
fn reorder_drag(ctx: &egui::Context, bp: &egui::Painter, body: Rect, t: &Tokens, st: &ReorderDrag, actions: &mut Actions) {
    let ReorderDrag { tops, y, du, drag_id, layer_id } = *st;
    if let Some(pos) = ctx.pointer_interact_pos() {
        let slot = tops.iter().position(|(_, ty)| pos.y < *ty + (ROW + 2.0) / 2.0).unwrap_or(tops.len());
        let ly = tops.get(slot).map(|(_, ty)| *ty).unwrap_or(y - 4.0);
        bp.line_segment([pos2(body.min.x + 4.0, ly), pos2(body.max.x - 4.0, ly)], Stroke::new(2.0, t.accent));
        if ctx.input(|i| i.pointer.any_released()) {
            if let Some(from) = tops.iter().position(|(u, _)| *u == du) {
                let to = if slot > from { slot - 1 } else { slot };
                if to != from {
                    actions.push(("effect.reorder".into(), json!({"layer": layer_id, "effect": du, "index": to + 1})));
                }
            }
            ctx.data_mut(|d| d.remove::<u64>(drag_id));
        }
    }
    if !ctx.input(|i| i.pointer.any_down()) {
        ctx.data_mut(|d| d.remove::<u64>(drag_id));
    }
}

/// 1-based place of a new effect dropped at `slot` among the
/// headers in `shown` (`slot == shown.len()` is below the last). `order` is every effect, top to bottom.
fn drop_line_index(slot: usize, shown: &[(u64, f32)], order: &[u64]) -> u64 {
    let at = match shown.get(slot).map(|(uid, _)| *uid) {
        Some(next) => order.iter().position(|u| *u == next).unwrap_or(slot),
        None => match shown.last().map(|(uid, _)| *uid) {
            Some(last) => order.iter().position(|u| *u == last).map(|i| i.saturating_add(1)).unwrap_or(order.len()),
            None => order.len(),
        },
    };
    u64::try_from(at.saturating_add(1)).unwrap_or(u64::MAX)
}

/// Drop effects and animation presets here. A dropped effect goes on the drop line: its 1-based
/// place is `effect.apply`'s `index`, so the drop is one undo step.
#[allow(clippy::too_many_arguments)]
fn drop_payload(
    ui: &egui::Ui,
    rect: Rect,
    body: Rect,
    line_p: &egui::Painter,
    p: &egui::Painter,
    t: &Tokens,
    layer_id: u64,
    tops: &[(u64, f32)],
    order: &[u64],
    list_bottom: f32,
    actions: &mut Actions,
) {
    let ctx = ui.ctx().clone();
    if let Some(payload) = egui::DragAndDrop::payload::<crate::panels::DragPayload>(&ctx)
        && ui.rect_contains_pointer(rect)
        && let Some((id, params)) = match payload.as_ref() {
            crate::panels::DragPayload::Effect(e) => {
                // The line between headers is where the new effect goes.
                let mut params = json!({"effect": e, "layers": [layer_id]});
                if let Some(pos) = ctx.pointer_interact_pos() {
                    let slot = tops.iter().position(|(_, ty)| pos.y < *ty + (ROW + 2.0) / 2.0).unwrap_or(tops.len());
                    let ly = tops.get(slot).map(|(_, ty)| *ty).unwrap_or(list_bottom - 4.0);
                    line_p.line_segment([pos2(body.min.x + 4.0, ly), pos2(body.max.x - 4.0, ly)], Stroke::new(2.0, t.accent));
                    params["index"] = json!(drop_line_index(slot, tops, order));
                }
                Some(("effect.apply", params))
            }
            crate::panels::DragPayload::Preset { preset, .. } => Some(preset.apply_to(layer_id)),
            _ => None,
        }
    {
        p.rect_stroke(rect, 0.0, Stroke::new(2.0, t.accent), egui::StrokeKind::Inside);
        if ctx.input(|i| i.pointer.any_released()) {
            actions.push((id.into(), params));
            egui::DragAndDrop::clear_payload(&ctx);
        }
    }
}

/// A plug-in effect whose last render failed (an effect helper that stopped, ...): a warning sign
/// at `at`, after the effect's name, with the message on hover. The frame shows the input as is.
fn render_error_mark(app: &mut EffectcraftApp, ui: &mut egui::Ui, bp: &egui::Painter, effect: &str, g: &PropGroup, at: egui::Pos2) {
    let Some(err) = effectcraft_engine::effects::plugin::plugin_error(effect) else { return };
    let wr = bp.text(at, Align2::LEFT_CENTER, "⚠", Tokens::semibold(12.0), app.tokens.warning);
    let resp = ui.interact(wr.expand(2.0), egui::Id::unique(("ec-fx-error", g.uid)), Sense::hover());
    app.auto.add(&format!("effectControls.effect.{}.error", g.uid), wr, &err);
    resp.on_hover_text(err);
    ui.ctx().request_repaint_after(std::time::Duration::from_millis(500));
}

fn about_button(app: &mut EffectcraftApp, ui: &mut egui::Ui, bp: &egui::Painter, t: &Tokens, effect: &str, g: &PropGroup, r: Rect) {
    // About…: the effect's name and category (AE's About dialog).
    let about = Rect::from_min_size(pos2(r.max.x - 50.0, r.center().y - 9.0), vec2(44.0, 18.0));
    let aresp = ui.interact(about, egui::Id::unique(("ec-about", g.uid)), Sense::click());
    bp.text(about.center(), Align2::CENTER_CENTER, crate::i18n::tr("About..."), Tokens::ui(11.5), if aresp.hovered() { t.hot_text } else { t.text_dim });
    app.auto.add(&format!("effectControls.effect.{}.about", g.uid), about, "About");
    let apop = egui::Id::unique(("ec-about-pop", g.uid));
    if aresp.clicked() {
        widgets::open_popup(ui, apop);
    }
    if let Some(spec) = effectcraft_engine::effects::find(effect) {
        let lines = vec![
            crate::i18n::effects::name(spec.id, spec.name),
            format!("Category: {}", crate::i18n::effects::category(spec.category)),
            "Hollistic built-in effect (MIT OR Apache-2.0)".to_string(),
        ];
        let _ = widgets::popup_menu(ui, apop, about.left_bottom(), &lines, None);
    }
}

/// The Effect Controls panel for the selected layer: a header with the comp and layer names, then
/// one header per effect (Fx toggle, twirl, rename, Reset, About, label bar, reorder drag and its
/// right-click menu) followed by that effect's custom editor and its property rows. Dragging
/// effects or presets onto the panel applies them, and an effect lands on the insertion line; a right-click on empty space opens the Effect
/// menu. The rows read from a snapshot of the project, and every edit is queued and run through
/// [`crate::menus::invoke`], with failures reported in `app.ui.status`.
pub fn show(app: &mut EffectcraftApp, ui: &mut egui::Ui, rect: Rect) {
    let t = app.tokens;
    let p = ui.painter().with_clip_rect(rect);
    let ctx = ui.ctx().clone();
    let locked_hit = locked_layer(app, &ctx);
    let locked = locked_hit.is_some();
    let Some(layer) = locked_hit.or_else(|| selected_layer(app)) else {
        p.text(rect.center(), Align2::CENTER_CENTER, crate::i18n::tr("Select a clip to see its effects"), Tokens::ui(12.0), t.text_faint);
        return;
    };
    let Some(cid) = app.session.active_comp_id() else { return };
    let comp = app.session.project.comp_arc(cid).unwrap_or_else(|| effectcraft_engine::project::Comp::new(1, 1, Default::default(), Default::default()).into());
    let comp_name = app.session.project.item(cid).map(|i| i.name.clone()).unwrap_or_default();
    let snap_project = app.session.project.clone();
    let snap_expr = app.session.expr.clone();
    let snap_footage = app.session.footage.clone(); // A value an old React to expression drives shows live (it reads the sound)
    let ectx = EvalCtx {
        project: &snap_project,
        comp_id: cid,
        comp: &comp,
        time: app.session.time(),
        expr: snap_expr.as_deref(),
        footage: Some(snap_footage.as_ref()),
        property_overrides: &[],
        media_overrides: &[],
        reads: None,
    };
    let fx: Vec<PropGroup> = layer.effects().map(|f| f.groups().cloned().collect()).unwrap_or_default();
    let hdr = Rect::from_min_size(rect.min, vec2(rect.width(), 24.0));
    // Hollistic: a search that narrows the rows to the settings named so.
    let sr = Rect::from_min_size(pos2(hdr.max.x - 150.0, hdr.min.y + 3.0), vec2(142.0, 18.0));
    let searching = hdr.width() > 260.0;
    let collapse_rect = (fx.len() > 1).then(|| {
        if searching {
            Rect::from_min_size(pos2(sr.min.x - 22.0, hdr.min.y + 3.0), vec2(18.0, 18.0))
        } else {
            Rect::from_min_size(pos2(hdr.max.x - 24.0, hdr.min.y + 3.0), vec2(18.0, 18.0))
        }
    });
    let right_edge = collapse_rect.filter(|cr| cr.min.x >= hdr.min.x + 2.0).map(|cr| cr.min.x - 6.0).or_else(|| searching.then_some(sr.min.x - 6.0));
    let name_clip = match right_edge {
        Some(x) => Rect::from_min_max(hdr.min, pos2(x.max(hdr.min.x), hdr.max.y)),
        None => hdr,
    };
    // The panel's lock, before the title.
    let lock_rect = Rect::from_min_size(pos2(hdr.min.x + 6.0, hdr.min.y + 3.0), vec2(18.0, 18.0));
    let tip = crate::i18n::tr(if locked { "Unlock: show the selected layer" } else { "Lock: keep showing this layer" });
    let lock =
        widgets::icon_button(ui, lock_rect, if locked { Icon::Lock } else { Icon::LockOpen }, locked, &t, egui::Id::unique("ec-lock")).on_hover_text(tip);
    crate::a11y::button(&lock, tip, true);
    app.auto.add_response("effectControls.lock", &lock, tip);
    if lock.clicked() {
        toggle_lock(app, &ctx);
    }
    let name_clip = Rect::from_min_max(pos2((lock_rect.max.x - 6.0).min(name_clip.max.x), name_clip.min.y), name_clip.max);
    p.with_clip_rect(name_clip.intersect(p.clip_rect())).text(
        pos2(name_clip.min.x + 10.0, hdr.center().y),
        Align2::LEFT_CENTER,
        format!("{} • {}", comp_name, layer.name),
        Tokens::ui(11.5),
        t.text_dim,
    );
    if let Some(cr) = collapse_rect
        && cr.min.x >= hdr.min.x + 2.0
    {
        let any_open = fx.iter().any(|g| !app.ui.fx_closed.contains(&g.uid));
        let icon = if any_open { Icon::CollapseAll } else { Icon::ExpandAll };
        let tip = crate::i18n::tr(if any_open { "Collapse All Effects" } else { "Expand All Effects" });
        let resp = widgets::icon_button(ui, cr, icon, false, &t, egui::Id::unique("ec-collapse-all")).on_hover_text(tip);
        crate::a11y::button(&resp, tip, true);
        app.auto.add_response("effectControls.collapseAll", &resp, tip);
        if resp.clicked() {
            if any_open {
                app.ui.fx_closed.extend(fx.iter().map(|g| g.uid));
            } else {
                for g in &fx {
                    app.ui.fx_closed.remove(&g.uid);
                }
            }
        }
    }
    if searching {
        let fid = super::common::filter_id();
        let mut q: String = ctx.data(|d| d.get_temp(fid)).unwrap_or_default();
        let resp = widgets::search_field(ui, sr, &mut q, crate::i18n::tr("Find a setting"), &t);
        app.auto.add_response("effectControls.filter", &resp, "Find a setting");
        if resp.has_focus() && ui.input(|i| i.key_pressed(egui::Key::Escape)) {
            q.clear();
        }
        ctx.data_mut(|d| d.insert_temp(fid, q));
    } else {
        // Too narrow for the field: no search it would hide.
        ctx.data_mut(|d| d.remove::<String>(super::common::filter_id()));
    }
    let q = super::common::filter(&ctx);
    p.line_segment([hdr.left_bottom(), hdr.right_bottom()], Stroke::new(1.0, t.separator));
    let body = Rect::from_min_max(pos2(rect.min.x, hdr.max.y), rect.max);
    let scroll = widgets::PanelScroll::begin(ui, egui::Id::unique(super::reveal::EC_SCROLL), body);
    let body = scroll.content;
    let mut y = body.min.y + 4.0 - scroll.offset;
    let mut actions: Actions = vec![];
    let bp = p.with_clip_rect(body);
    // Clicking empty space deselects the effects.
    let bg = ui.interact(body, egui::Id::unique("ec-bg"), Sense::click());
    // Named for assistive technology (the accessibility audit reaches it in the Inspector).
    bg.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, "Deselect effects"));
    if bg.clicked() {
        app.session.state.selected_props.retain(|(l, u)| !(*l == layer.id && fx.iter().any(|g| effect_active(g, layer.id, &[(*l, *u)]))));
    }
    // The clip inspector (Edit view, a selected clip). at the top of the
    // scrolled list, scrolling with the settings: above it, it left the settings a sliver of a
    // short panel (about 170 px at 1600×950).
    // Locked to another layer than the selected one: not that one's inspector.
    let mut clip_block = Rect::from_min_size(pos2(body.min.x, y - 4.0), vec2(body.width(), 10_000.0));
    if !locked || app.session.state.selected_layers.first() == Some(&layer.id) {
        if crate::panels::clip_inspector::show(app, ui, &mut clip_block) {
            y = clip_block.min.y + 4.0;
        }
    } else {
        crate::panels::custom_fx_ui::set_panel_layer(Some(&layer));
    }
    // Hollistic: the clip-attributes strip (Blend, 3D, Motion blur, More ▸ parent,
    // mask with, switches, label) at the top of the scrolled list, so the clip inspector above it
    // stays short.
    // (Locked, the strip edits the clip it shows, never the clips selected elsewhere.)
    let attrs_layers = if locked { std::slice::from_ref(&layer.id) } else { app.session.state.selected_layers.as_slice() };
    if crate::panels::edit_timeline::edit_view(app)
        && let Some(a) =
            app.session.active_comp().and_then(|c| crate::panels::clip_attrs::read(&app.session.project, &app.session.prefs, c, &layer, attrs_layers))
    {
        let area = Rect::from_min_max(pos2(body.min.x + 8.0, y), pos2(body.max.x - 8.0, y + 400.0));
        let mut child = ui.new_child(egui::UiBuilder::new().max_rect(area).layout(egui::Layout::top_down(egui::Align::Min)));
        child.set_clip_rect(body.intersect(ui.clip_rect()));
        child.spacing_mut().item_spacing = vec2(6.0, 4.0);
        child.spacing_mut().interact_size.y = 18.0;
        crate::panels::clip_attrs::strip(&mut child, &mut app.auto, &t, &a, &mut actions);
        if crate::panels::clip_attrs::more_open(&ctx) {
            crate::panels::clip_attrs::more_rows(&mut child, &mut app.auto, &t, &a, &mut actions);
        }
        y += child.min_rect().height() + 6.0;
        bp.line_segment([pos2(body.min.x, y - 3.0), pos2(body.max.x, y - 3.0)], Stroke::new(1.0, t.separator));
    }
    // Hollistic: the layer's masks, text animators, shapes and camera options.
    super::layer_groups::draw(app, ui, &bp, &layer, &ectx, body, &mut y, &mut actions);
    if fx.is_empty() {
        paint_empty_hint(app, &bp, body, y, crate::i18n::tr(empty_hint(&layer)), t.text_faint);
    }
    let has_clip = !app.session.state.effect_clipboard.is_empty();
    let drag_id = egui::Id::unique("ec-drag-effect");
    let dragging: Option<u64> = ctx.data(|d| d.get_temp(drag_id));
    // Header tops, for drag-to-reorder.
    let mut tops: Vec<(u64, f32)> = vec![];
    for (fi, g) in fx.iter().enumerate() {
        let GroupKind::Effect { effect } = &g.kind else { continue };
        // The header draws the effect's name in the interface language; the automation labels
        // below keep the property tree's name, which is the registry's English name.
        let shown = crate::i18n::effects::group(effect, &g.name);
        // Hollistic: while searching, the effects with a match, open.
        let name_match = super::common::name_matches(&shown, &q) || super::common::name_matches(&g.name, &q);
        if !name_match && !super::common::group_matches(g, &q, 0) {
            continue;
        }
        let r = Rect::from_min_size(pos2(body.min.x, y), vec2(body.width(), ROW + 2.0));
        tops.push((g.uid, r.min.y));
        y += ROW + 2.0;
        let open = !app.ui.fx_closed.contains(&g.uid) || !q.is_empty();
        let selected = app.session.state.selected_props.iter().any(|(l, u)| *l == layer.id && *u == g.uid);
        let active = effect_active(g, layer.id, &app.session.state.selected_props);
        bp.rect_filled(r, 0.0, if active { t.fx_header_active } else { t.fx_header });
        // The effect's colour label (26.5): a bar on the header's left edge.
        if let Some(lab) = g.label.filter(|l| *l != effectcraft_engine::color::Label::None) {
            let [lr, lg, lb] = app.session.prefs.label_rgb(lab);
            bp.rect_filled(Rect::from_min_size(r.min, vec2(4.0, r.height())), 0.0, Color32::from_rgb(lr, lg, lb));
            app.auto.add(
                &format!("effectControls.effect.{}.label", g.uid),
                Rect::from_min_size(r.min, vec2(4.0, r.height())),
                &app.session.prefs.label_name(lab),
            );
        }
        let fxr = Rect::from_center_size(pos2(r.min.x + 14.0, r.center().y), vec2(16.0, 16.0));
        if widgets::icon_toggle(ui, fxr, Icon::Fx, g.enabled, &t, egui::Id::unique(("ec-fx", g.uid)), Sense::click()).clicked() {
            actions.push(("effect.toggle".into(), json!({"layer": layer.id.0, "effect": g.uid})));
        }
        app.auto.add(&format!("effectControls.effect.{}.fx", g.uid), fxr, &g.name);
        let tw = Rect::from_center_size(pos2(r.min.x + 32.0, r.center().y), vec2(12.0, 12.0));
        if widgets::twirl(ui, tw, open, egui::Id::unique(("ec-tw", g.uid)), &t).clicked() {
            let recursive = ui.input(|i| i.modifiers.alt || i.modifiers.command);
            if selected {
                for eg in &fx {
                    if app.session.state.selected_props.iter().any(|(l, u)| *l == layer.id && *u == eg.uid) {
                        toggle_closed(app, eg, open, recursive);
                    }
                }
            } else {
                toggle_closed(app, g, open, recursive);
            }
        }
        app.auto.add(&format!("effectControls.effect.{}.twirl", g.uid), tw, &g.name);
        let rename_id = egui::Id::unique(("ec-rename", g.uid));
        let editing: Option<String> = ctx.data(|d| d.get_temp(rename_id));
        let reset = Rect::from_min_size(pos2(r.max.x - 96.0, r.center().y - 9.0), vec2(40.0, 18.0));
        let rx = reset.min.x - crate::panels::looks::reserve(app, &ctx, effect); // Room for `Look ▾` left of Reset (0 without looks)
        let missing = effectcraft_engine::effects::find(effect).is_none();
        let hdr_cx = EffectHdr { g, shown: &shown, missing, r, tw, rx, rename_id, layer_id: layer.id.0 };
        if let Some(value) = editing.as_ref().cloned() {
            rename_field(app, ui, &hdr_cx, value, &mut actions);
        } else {
            // Cut at `Look ▾` / Reset in a narrow inspector.
            let name_r = Rect::from_min_max(pos2(tw.max.x + 6.0, r.min.y), pos2((rx - 4.0).max(tw.max.x + 6.0), r.max.y));
            let np = bp.with_clip_rect(name_r.intersect(bp.clip_rect()));
            let mut at = pos2(tw.max.x + 6.0, r.center().y);
            if missing {
                let mark = np.text(at, Align2::LEFT_CENTER, "⚠", Tokens::semibold(12.0), t.warning);
                app.auto.add(&format!("effectControls.effect.{}.missing", g.uid), mark, crate::i18n::tr("Effect not installed"));
                at.x = mark.max.x + 4.0;
            }
            let name = np.text(at, Align2::LEFT_CENTER, &shown, Tokens::semibold(12.0), t.text);
            app.auto.add(&format!("effectControls.effect.{}.name", g.uid), name, &g.name);
            // (The warning sign stays in sight after a name that was cut.)
            let mark_x = (name.max.x + 8.0).min(name_r.max.x - 14.0).max(name_r.min.x);
            if !missing {
                render_error_mark(app, ui, &np, effect, g, pos2(mark_x, r.center().y));
            }
        }
        let rresp = ui.interact(reset, egui::Id::unique(("ec-reset", g.uid)), Sense::click());
        bp.text(reset.center(), Align2::CENTER_CENTER, crate::i18n::tr("Reset"), Tokens::ui(11.5), if rresp.hovered() { t.hot_text } else { t.text_dim });
        app.auto.add(&format!("effectControls.effect.{}.reset", g.uid), reset, "Reset");
        if rresp.clicked() {
            actions.push(("effect.reset".into(), json!({"layer": layer.id.0, "effect": g.uid})));
        }
        about_button(app, ui, &bp, &t, effect, g, r);
        crate::panels::looks::header_button(app, ui, &bp, r, rx, layer.id.0, g.uid, effect, &mut actions);
        let hresp = ui.interact(
            Rect::from_min_max(pos2(tw.max.x, r.min.y), pos2(rx - 4.0, r.max.y)), // rx
            egui::Id::unique(("ec-hdr", g.uid)),
            if editing.is_some() { Sense::hover() } else { Sense::click_and_drag() },
        );
        if hresp.double_clicked() {
            ctx.data_mut(|d| d.insert_temp(rename_id, shown.clone()));
            ctx.data_mut(|d| d.insert_temp(rename_id.with("start"), true));
        }
        describe_header(&hresp, &hdr_cx, active);
        app.auto.add(&format!("effectControls.effect.{}", g.uid), r, &g.name);
        if hresp.clicked() || hresp.drag_started() || hresp.secondary_clicked() {
            let (shift, command) = ui.input(|i| (i.modifiers.shift, i.modifiers.command));
            if shift && hresp.clicked() {
                // A range from the last effect picked, which stays the end the next range starts from.
                let from = app.session.state.selected_props.iter().rev().find_map(|(l, u)| fx.iter().position(|f| *l == layer.id && f.uid == *u));
                let from = from.unwrap_or(fi);
                let range = fx.iter().enumerate().filter(|(i, _)| (from.min(fi)..=from.max(fi)).contains(i));
                let mut picked: Vec<_> = range.filter(|(i, _)| *i != from).map(|(_, f)| (layer.id, f.uid)).collect();
                picked.extend(fx.get(from).map(|f| (layer.id, f.uid)));
                // The range replaces the whole selection, as a plain click does: the mask points
                // and keyframes picked before it go too, so Delete removes these effects.
                let st = &mut app.session.state;
                st.selected_props = picked;
                st.selected_vertices.clear();
                st.selected_keys.clear();
            } else if command && hresp.clicked() {
                // In or out of the effect selection, which keeps its order; the mask points and
                // keyframes picked before go either way, as on a plain click or a Shift-click, so
                // Delete removes the selected effects.
                let st = &mut app.session.state;
                if selected {
                    st.selected_props.retain(|(l, u)| !(*l == layer.id && *u == g.uid));
                } else {
                    st.selected_props.push((layer.id, g.uid));
                }
                st.selected_vertices.clear();
                st.selected_keys.clear();
            } else if !selected || hresp.clicked() {
                // As `prop.select` does: drop the earlier mask points and keyframes too, so
                // Delete and the arrows act on this effect, not on them.
                actions.push(("prop.select".into(), json!({"layer": layer.id.0, "prop": g.uid})));
            }
        }
        if hresp.drag_started() {
            ctx.data_mut(|d| d.insert_temp(drag_id, g.uid));
        }
        crate::widgets::context_menu(&hresp, |ui| {
            let lid = layer.id.0;
            let mut picked_label: Option<usize> = None;
            let mut item = |ui: &mut egui::Ui, label: &str, enabled: bool, cmd: &str, params: serde_json::Value| {
                if ui.add_enabled(enabled, egui::Button::new(crate::i18n::context_item(cmd, &params, label))).clicked() {
                    actions.push((cmd.into(), params));
                    ui.close();
                }
            };
            item(ui, "Copy", true, "effect.copy", json!({"layer": lid, "effect": g.uid}));
            item(ui, "Paste", has_clip, "effect.paste", json!({"layers": [lid]}));
            item(ui, "Duplicate", true, "effect.duplicate", json!({"layer": lid, "effect": g.uid}));
            if ui.button(crate::i18n::tr("Rename")).clicked() {
                ctx.data_mut(|d| d.insert_temp(rename_id, shown.clone()));
                ctx.data_mut(|d| d.insert_temp(rename_id.with("start"), true));
                ui.close();
            }
            ui.separator();
            ui.menu_button(crate::i18n::tr("Label"), |ui| {
                let cur = g.label.unwrap_or(effectcraft_engine::color::Label::None);
                for (i, l) in effectcraft_engine::color::Label::ALL.into_iter().enumerate() {
                    if widgets::label_entry(ui, l, &app.session.prefs.label_name(l), l == cur, &t).clicked() {
                        picked_label = Some(i);
                        ui.close();
                    }
                }
            });
            item(ui, "Reset", true, "effect.reset", json!({"layer": lid, "effect": g.uid}));
            item(ui, "Remove", true, "effect.remove", json!({"layer": lid, "effect": g.uid}));
            ui.separator();
            item(ui, "Move Up", fi > 0, "effect.reorder", json!({"layer": lid, "effect": g.uid, "index": fi.max(1)}));
            item(ui, "Move Down", fi + 1 < fx.len(), "effect.reorder", json!({"layer": lid, "effect": g.uid, "index": fi + 2}));
            crate::panels::looks::context_menu(ui, lid, g.uid, effect, &mut actions); // Look ▸ (after the last `item`, which holds `actions`)
            if let Some(i) = picked_label {
                actions.push(("effect.setLabel".into(), json!({"layer": lid, "effect": g.uid, "label": i})));
            }
        });
        // What the effect can't render as asked (an OCIO config it can't read, transforms it
        // passes through, a Particle Playground grid drawn coarser), under its name.
        if let Some(w) = effectcraft_engine::effects::warning(g, &mut |pr| ectx.value(&layer, pr)) {
            let galley = bp.layout(format!("⚠ {w}"), Tokens::ui(11.0), t.warning, (body.width() - 20.0).max(60.0));
            let wr = Rect::from_min_size(pos2(body.min.x + 10.0, y + 3.0), galley.size());
            bp.galley(wr.min, galley, t.warning);
            app.auto.add(&format!("effectControls.effect.{}.warning", g.uid), wr, &w);
            y += wr.height() + 6.0;
        }
        if open {
            // A header that lays itself out (Flow Retime's) is measured, not guessed.
            let eh = crate::panels::custom_fx_ui::measured(app, ui, &layer, g, &ectx, body.width()).unwrap_or_else(|| editor_height(effect, g, body.width()));
            if eh > 0.0 {
                let er = Rect::from_min_size(pos2(body.min.x, y), vec2(body.width(), eh));
                y += eh;
                if er.max.y >= body.min.y && er.min.y <= body.max.y {
                    // Curves, Levels and other custom editors do not use prop_row.
                    // Clicking their controls must activate the owner as well.
                    if ui.input(|i| i.pointer.primary_pressed()) && ui.rect_contains_pointer(er) {
                        actions.push(("prop.select".into(), json!({"layer":layer.id.0,"prop":g.uid})));
                    }
                    effect_editor(app, ui, &EditorCx { bp: &bp, layer: &layer, ectx: &ectx }, g, er, &mut actions);
                }
            }
            let scope = FxScope { effect: effect.as_str(), root: g, path: String::new(), filter: if name_match { String::new() } else { q.clone() } };
            group_rows(app, ui, &bp, &layer, g, &ectx, body, &mut y, 0, &scope, &mut actions);
            // Gradient Ramp swaps Start and End through Tint's command.
            if effect == "ec.color.tint" || effect == "ec.generate.gradientramp" {
                let r = Rect::from_min_size(pos2(body.min.x + PARAM_NAME_X, y + 2.0), vec2(120.0, ROW));
                let label = crate::i18n::tr("Swap Colors");
                let resp = widgets::text_button(ui, r, label, false, &t, egui::Id::unique(("ec-tint-swap", g.uid)));
                app.auto.add_response(&format!("effectControls.effect.{}.swapColors", g.uid), &resp, label);
                if resp.clicked() {
                    actions.push(("prop.select".into(), json!({"layer": layer.id.0, "prop": g.uid})));
                    actions.push(("effect.swapTintColors".into(), json!({"layer": layer.id.0, "effect": g.uid})));
                }
                y += ROW + 4.0;
            }
        }
        y += 4.0;
        // Hollistic: a new effect comes into view, its header first when it is taller than the page.
        super::reveal::scroll_here(&ctx, g.uid, r.min.y, y.min(r.min.y + body.height()), body, super::reveal::EC_SCROLL);
    }
    if let Some(du) = dragging {
        let queued = actions.len();
        reorder_drag(&ctx, &bp, body, &t, &ReorderDrag { tops: &tops, y, du, drag_id, layer_id: layer.id.0 }, &mut actions);
        if !q.is_empty() {
            super::reveal::reorder_in_full_list(&fx, &tops, actions.get_mut(queued..).unwrap_or_default());
        }
    }
    // Right-click anywhere a control has no menu of its own: the Effect menu, which applies to
    // the selected layers (After Effects). Drawn after the rows, whose menus open first.
    let menu_id = bg.id.with("effect-menu");
    let open = ui.input(|i| i.pointer.secondary_clicked())
        && ui.rect_contains_pointer(body)
        && (!egui::Popup::is_any_open(&ctx) || egui::Popup::is_id_open(&ctx, menu_id));
    egui::Popup::context_menu(&bg).style(crate::widgets::menu_style).id(menu_id).open_memory(open.then_some(egui::SetOpenCommand::Bool(true))).show(|ui| {
        ui.set_min_width(200.0);
        actions.extend(crate::menus::menu_contents(app, ui, "Effects"));
    });
    let content_h = y + scroll.offset - body.min.y;
    scroll.end(ui, &mut app.auto, "effectControls.scroll", content_h, &t);
    super::reveal::apply_scroll(&ctx, super::reveal::EC_SCROLL);
    // An effect dropped on the line is applied there.
    let order: Vec<u64> = fx.iter().map(|g| g.uid).collect();
    drop_payload(ui, rect, body, &bp, &p, &t, layer.id.0, &tops, &order, y, &mut actions);
    if ui.input(|i| i.pointer.primary_down()) && actions.iter().any(|(id, _)| id == "prop.set") {
        app.ui.viewer.property_interacting = true;
        ctx.request_repaint();
    }
    for (id, params) in actions {
        let (id, params) = crate::panels::custom_fx_ui::reroute(app, id, params);
        let r = crate::menus::invoke(app, &ctx, &id, params);
        if let Err(e) = r {
            app.ui.status = e;
        }
    }
}

#[cfg(test)]
mod drop_line_tests {
    use super::drop_line_index;

    /// The drop line's index is the effect under the pointer, and below the last header is the end.
    #[test]
    fn the_drop_line_index_is_the_effect_under_the_pointer() {
        let order = [10_u64, 20, 30];
        let shown = [(10_u64, 0.0), (20, 10.0), (30, 20.0)];
        assert_eq!(drop_line_index(0, &shown, &order), 1);
        assert_eq!(drop_line_index(1, &shown, &order), 2);
        assert_eq!(drop_line_index(3, &shown, &order), 4, "below the last header is the end, after apply");
        // A hidden effect between the shown headers stays above a line drawn before the next shown one.
        let filtered = [(10_u64, 0.0), (30, 10.0)];
        assert_eq!(drop_line_index(1, &filtered, &order), 3);
        assert_eq!(drop_line_index(0, &[], &[]), 1, "an empty list's line is the end once the effect exists");
    }
}
