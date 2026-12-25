//! Hollistic: the layer's own property groups in the inspector, above its effects,
//! so the Edit view edits what only the layer timeline's twirl-downs reached:
//!
//! - **Masks**: one row per mask (eye, name, mode, Invert, lock, delete; right-click to rename,
//!   duplicate or move it), twirled open to its Path, Feather, Opacity and Expansion;
//! - **Text Animators** (a title): each animator and its selectors, with the "Add" menus (property,
//!   selector; a new animator from the section's own "Add");
//! - **Shapes** (a shape clip): the shape groups, fills, strokes, trim paths…, with "Add" (a
//!   stroke's Dashes with + / − to add or remove a dash or gap);
//! - **Camera Options** (a camera): zoom, depth of field, focus distance, aperture…;
//! - **Path Options** and **More Options** (a title): text on a mask path (its settings show once
//!   a path is chosen), anchor grouping, blending of the characters…
//!
//! A mask's row also has its outline colour, and its open contents end with Feather falloff
//! (Smooth / Linear) and Motion blur (Same as clip / On / Off).
//!
//! Sections and their items start collapsed (`UiState::inspector_open` holds the open ones). The
//! property rows are Effect Controls' own ([`super::rows::group_rows`]): stopwatch, ◀ ◆ ▶ and the
//! value editors. Every edit is an engine command, queued on `actions`.
//!
//! Automation ids: `effectControls.section.<key>` (`.twirl`, `.add`, `.count`) with key `masks`,
//! `textAnimators`, `shapes` or `camera`; per group `effectControls.row.<uid>` and
//! `effectControls.group.<uid>.<part>` (`twirl`, `eye`, `name`, `nameEdit`, `mode`, `invert`,
//! `lock`, `color`, `falloff`, `motionBlur`, `addDash`, `removeDash`, `add`, `delete`,
//! `menu.<item>`); properties as everywhere in Effect Controls. Sections `textPath` and
//! `textMore` for a title's Path Options and More Options.

use super::common::{Actions, PARAM_NAME_X, ROW, TREE_INDENT};
use super::rows::{FxScope, group_rows};
use super::{Align2, EffectcraftApp, EvalCtx, GroupKind, Icon, Layer, Node, PropGroup, Rect, Sense, Tokens, icons, json, pos2, vec2, widgets};
use crate::i18n::{tr, tr_args};
use effectcraft_engine::project::{FeatherFalloff, LayerId, LayerSource, MaskMode, MaskMotionBlur};

/// Groups nest this deep at most here (a shape group in a group in a group…).
const MAX_DEPTH: usize = 12;

/// One section: its key, title and group.
struct Section<'a> {
    key: &'static str,
    title: &'static str,
    group: &'a PropGroup,
}

/// The sections `layer` has, in the order they are drawn.
fn sections(layer: &Layer) -> Vec<Section<'_>> {
    let mut out = vec![];
    if let Some(m) = layer.masks().filter(|m| m.groups().next().is_some()) {
        out.push(Section { key: "masks", title: "Masks", group: m });
    }
    if matches!(layer.source, LayerSource::Text)
        && let Some(a) = layer.props.group("text/animators")
    {
        out.push(Section { key: "textAnimators", title: "Text Animators", group: a });
    }
    if matches!(layer.source, LayerSource::Shape)
        && let Some(c) = layer.props.sub("contents")
    {
        out.push(Section { key: "shapes", title: "Shapes", group: c });
    }
    if layer.is_camera()
        && let Some(c) = layer.props.sub("cameraOptions")
    {
        out.push(Section { key: "camera", title: "Camera Options", group: c });
    }
    // Text on a path and the other text options.
    if matches!(layer.source, LayerSource::Text) {
        if let Some(g) = layer.props.group("text/pathOptions") {
            out.push(Section { key: "textPath", title: "Path Options", group: g });
        }
        if let Some(g) = layer.props.group("text/moreOptions") {
            out.push(Section { key: "textMore", title: "More Options", group: g });
        }
    }
    out
}

/// What [`draw`] works on for one layer.
struct Cx<'a> {
    p: &'a egui::Painter,
    layer: &'a Layer,
    ectx: &'a EvalCtx<'a>,
    body: Rect,
}

fn visible(r: Rect, body: Rect) -> bool {
    r.max.y >= body.min.y && r.min.y <= body.max.y
}

/// Draw the sections of `layer` from `*y` (which moves below them).
#[allow(clippy::too_many_arguments)]
pub(super) fn draw(
    app: &mut EffectcraftApp,
    ui: &mut egui::Ui,
    p: &egui::Painter,
    layer: &Layer,
    ectx: &EvalCtx,
    body: Rect,
    y: &mut f32,
    actions: &mut Actions,
) {
    let cx = Cx { p, layer, ectx, body };
    // Hollistic: while searching, only the sections with a match show, open.
    let q = super::common::filter(ui.ctx());
    for s in sections(layer) {
        let title_match = super::common::name_matches(tr(s.title), &q) || super::common::name_matches(s.title, &q);
        if !title_match && !super::common::group_matches(s.group, &q, 0) {
            continue;
        }
        section_header(app, ui, &cx, &s, y, actions);
        if app.ui.inspector_open.contains(&s.group.uid) || !q.is_empty() {
            let q = if title_match { "" } else { q.as_str() };
            tree(app, ui, &cx, s.group, y, 0, q, actions);
        }
        *y += 4.0;
    }
}

/// A section's header: twirl, title, the number of items and, for animators and shapes, "Add".
fn section_header(app: &mut EffectcraftApp, ui: &mut egui::Ui, cx: &Cx, s: &Section, y: &mut f32, actions: &mut Actions) {
    let t = app.tokens;
    let r = Rect::from_min_size(pos2(cx.body.min.x, *y), vec2(cx.body.width(), ROW + 2.0));
    *y += ROW + 2.0;
    if !visible(r, cx.body) {
        return;
    }
    let uid = s.group.uid;
    let base = format!("effectControls.section.{}", s.key);
    let open = app.ui.inspector_open.contains(&uid);
    cx.p.rect_filled(r, 0.0, t.fx_header);
    let tw = Rect::from_center_size(pos2(r.min.x + 32.0, r.center().y), vec2(12.0, 12.0));
    let title = tr(s.title).to_string();
    // The whole header twirls (the twirl itself is the keyboard's).
    let hit = ui.interact(Rect::from_min_max(r.min, pos2(r.max.x - 70.0, r.max.y)), egui::Id::unique(("insp-sec", uid)), Sense::click());
    hit.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, &title));
    let tw_resp = widgets::twirl(ui, tw, open, egui::Id::unique(("insp-sec-tw", uid)), &t);
    app.auto.add(&format!("{base}.twirl"), tw, &title);
    app.auto.add(&base, r, &title);
    if tw_resp.clicked() || hit.clicked() {
        toggle(app, uid, open);
    }
    let name = cx.p.text(pos2(tw.max.x + 6.0, r.center().y), Align2::LEFT_CENTER, &title, Tokens::semibold(12.0), t.text);
    let n = s.group.groups().count();
    if !matches!(s.key, "camera" | "textPath" | "textMore") {
        let cr = cx.p.text(pos2(name.max.x + 8.0, r.center().y), Align2::LEFT_CENTER, n.to_string(), Tokens::ui(11.0), t.text_dim);
        app.auto.add(&format!("{base}.count"), cr, &n.to_string());
    }
    let add = match s.key {
        "textAnimators" => Some(AddMenu::Animate),
        "shapes" => Some(AddMenu::Shape),
        _ => None,
    };
    if let Some(menu) = add {
        let br = Rect::from_min_size(pos2(r.max.x - 62.0, r.center().y - 9.0), vec2(54.0, 18.0));
        add_button(app, ui, cx, br, (uid, &format!("{base}.add")), menu, actions);
    }
}

fn toggle(app: &mut EffectcraftApp, uid: u64, open: bool) {
    if open {
        app.ui.inspector_open.remove(&uid);
    } else {
        app.ui.inspector_open.insert(uid);
    }
}

/// The menus an "Add" button opens.
#[derive(Clone, Copy, PartialEq)]
enum AddMenu {
    /// A new text animator (the Text group's "Animate:").
    Animate,
    /// A selector or property in an animator.
    Animator,
    /// A shape, fill, stroke or path operation.
    Shape,
}

/// "Add ▸" at `br`, opening `menu` for group `uid`.
fn add_button(app: &mut EffectcraftApp, ui: &mut egui::Ui, cx: &Cx, br: Rect, (uid, auto): (u64, &str), menu: AddMenu, actions: &mut Actions) {
    let t = app.tokens;
    let tip = match menu {
        AddMenu::Animate => "Animate text: add an animator",
        AddMenu::Animator => "Add property or selector",
        AddMenu::Shape => "Add a shape, fill, stroke or path operation",
    };
    let resp = widgets::text_button(ui, br, tr("Add ▸"), false, &t, egui::Id::unique(("insp-add", uid))).on_hover_text(tr(tip));
    app.auto.add(auto, br, "Add");
    let pop = egui::Id::unique(("insp-add-pop", uid));
    if resp.clicked() {
        widgets::open_popup(ui, pop);
    }
    if !widgets::popup_is_open(ui, pop) {
        return;
    }
    let layer = cx.layer;
    let (opts, acts): (Vec<String>, Vec<(String, serde_json::Value)>) = match menu {
        AddMenu::Animate => match layer.props.sub("text") {
            Some(text) => text_anim_menu(layer, text.uid, true),
            None => (vec![], vec![]),
        },
        AddMenu::Animator => text_anim_menu(layer, uid, false),
        AddMenu::Shape => {
            let items = SHAPE_ADD_ITEMS;
            let opts = items.iter().map(|(k, l)| if *k == "-" { "-".to_string() } else { tr(l).to_string() }).collect();
            let acts = items
                .iter()
                .map(|(k, _)| if *k == "-" { (String::new(), json!(null)) } else { shape_add_action(&app.session.state.selected_props, layer, k) })
                .collect();
            (opts, acts)
        }
    };
    if let Some(i) = widgets::popup_menu(ui, pop, br.left_bottom(), &opts, None)
        && let Some((id, params)) = acts.get(i).filter(|a| !a.0.is_empty())
    {
        actions.push((id.clone(), params.clone()));
    }
}

/// The children of `g` as the layer timeline lists them: an animator's selectors and properties
/// directly under it, and a shape group's items without its inner "Contents".
fn flat_children(g: &PropGroup) -> Vec<&Node> {
    let mut out = vec![];
    for c in &g.children {
        match c {
            Node::Group(sg)
                if (g.match_id == "animator" && matches!(sg.match_id.as_str(), "selectors" | "properties"))
                    || (g.match_id == "group" && sg.match_id == "contents") =>
            {
                out.extend(sg.children.iter())
            }
            n => out.push(n),
        }
    }
    out
}

/// `g`'s rows from `*y` at `depth`: runs of properties through Effect Controls' rows, groups as
/// an item row each (and their own rows when twirled open).
#[allow(clippy::too_many_arguments)]
fn tree(app: &mut EffectcraftApp, ui: &mut egui::Ui, cx: &Cx, g: &PropGroup, y: &mut f32, depth: usize, q: &str, actions: &mut Actions) {
    if depth > MAX_DEPTH {
        return;
    }
    let mut run: Vec<Node> = vec![];
    // Path Options show only the Path pop-up until a mask path is chosen.
    let no_path = g.match_id == "pathOptions" && g.get("path").is_some_and(|p| p.value.as_enum() == 0 && p.keys.is_empty());
    for c in flat_children(g) {
        match c {
            Node::Prop(p) if no_path && p.match_id != "path" => {}
            Node::Prop(_) => run.push(c.clone()),
            Node::Group(sg) => {
                flush(app, ui, cx, g, &mut run, y, depth, q, actions);
                if !super::common::group_matches(sg, q, 0) {
                    continue;
                }
                item_row(app, ui, cx, sg, y, depth, actions);
                if app.ui.inspector_open.contains(&sg.uid) || !q.is_empty() {
                    let q = if super::common::name_matches(&sg.name, q) { "" } else { q };
                    tree(app, ui, cx, sg, y, depth + 1, q, actions);
                    if q.is_empty() {
                        mask_options(app, ui, cx, sg, y, depth + 1, actions);
                    }
                }
            }
        }
    }
    flush(app, ui, cx, g, &mut run, y, depth, q, actions);
}

/// The property rows of `run` (children of `g`), then empty it.
#[allow(clippy::too_many_arguments)]
fn flush(app: &mut EffectcraftApp, ui: &mut egui::Ui, cx: &Cx, g: &PropGroup, run: &mut Vec<Node>, y: &mut f32, depth: usize, q: &str, actions: &mut Actions) {
    if run.is_empty() {
        return;
    }
    let props = PropGroup { children: std::mem::take(run), ..PropGroup::new(g.uid, &g.match_id, &g.name) };
    let scope = FxScope { effect: "", root: &props, path: String::new(), filter: q.to_string() };
    group_rows(app, ui, cx.p, cx.layer, &props, cx.ectx, cx.body, y, depth, &scope, actions);
}

/// The rename field's buffer for group `uid`.
fn rename_id(uid: u64) -> egui::Id {
    egui::Id::unique(("insp-rename", uid))
}

/// One group's row: twirl, eye, name (or its rename field), and at the right the mask's mode,
/// Invert and lock, an animator's "Add" and the delete button; right-click for its menu.
#[allow(clippy::too_many_arguments)]
fn item_row(app: &mut EffectcraftApp, ui: &mut egui::Ui, cx: &Cx, g: &PropGroup, y: &mut f32, depth: usize, actions: &mut Actions) {
    let t = app.tokens;
    let r = Rect::from_min_size(pos2(cx.body.min.x, *y), vec2(cx.body.width(), ROW));
    *y += ROW;
    if !visible(r, cx.body) {
        return;
    }
    let (lid, uid) = (cx.layer.id.0, g.uid);
    let base = format!("effectControls.group.{uid}");
    let cy = r.center().y;
    let selected = app.session.state.selected_props.contains(&(cx.layer.id, uid));
    if selected {
        cx.p.rect_filled(r, 0.0, t.row_selected);
    }
    app.auto.add(&format!("effectControls.row.{uid}"), r, &g.name);
    let open = app.ui.inspector_open.contains(&uid);
    let tw = Rect::from_center_size(pos2(r.min.x + PARAM_NAME_X - 12.0 + TREE_INDENT * depth as f32, cy), vec2(12.0, 12.0));
    if !g.children.is_empty() {
        if widgets::twirl(ui, tw, open, egui::Id::unique(("insp-tw", uid)), &t).clicked() {
            toggle(app, uid, open);
        }
        app.auto.add(&format!("{base}.twirl"), tw, &g.name);
    }
    let mask = match g.kind {
        GroupKind::Mask { mode, inverted, locked, .. } => Some((mode, inverted, locked)),
        _ => None,
    };
    // The eye: masks, text animators and their selectors, shape items (the renderer skips them
    // when off).
    let has_eye = g.is_instance() && g.match_id != "transform";
    if has_eye {
        let er = Rect::from_center_size(pos2(tw.min.x - 10.0, cy), vec2(15.0, 15.0));
        if widgets::icon_toggle(ui, er, Icon::Eye, g.enabled, &t, egui::Id::unique(("insp-eye", uid)), Sense::click())
            .on_hover_text(tr("Show or hide"))
            .clicked()
        {
            actions.push(("prop.setGroupEnabled".into(), json!({"layer": lid, "prop": uid, "value": !g.enabled})));
        }
        app.auto.add(&format!("{base}.eye"), er, &g.name);
    }
    // Right-hand controls, right to left.
    let mut right = r.max.x - 6.0;
    let deletable = g.is_instance();
    if deletable {
        let dr = Rect::from_center_size(pos2(right - 8.0, cy), vec2(16.0, 16.0));
        let resp = ui.interact(dr, egui::Id::unique(("insp-del", uid)), Sense::click()).on_hover_text(tr("Delete"));
        icons::paint(cx.p, dr.shrink(3.0), Icon::Close, if resp.hovered() { t.text } else { t.text_dim });
        resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, "Delete"));
        app.auto.add(&format!("{base}.delete"), dr, "Delete");
        if resp.clicked() {
            actions.push(delete_action(lid, g, mask.is_some()));
        }
        right = dr.min.x - 4.0;
    }
    if let Some((mode, inverted, locked)) = mask {
        let lr = Rect::from_center_size(pos2(right - 8.0, cy), vec2(15.0, 15.0));
        let lock_icon = if locked { Icon::Lock } else { Icon::LockOpen };
        if widgets::icon_toggle(ui, lr, lock_icon, locked, &t, egui::Id::unique(("insp-lock", uid)), Sense::click())
            .on_hover_text(tr("Lock the mask"))
            .clicked()
        {
            actions.push(("layer.mask.lock".into(), json!({"layer": lid, "mask": uid, "value": !locked})));
        }
        app.auto.add(&format!("{base}.lock"), lr, "Lock");
        let ir = Rect::from_center_size(pos2(lr.min.x - 12.0, cy), vec2(14.0, 14.0));
        if widgets::checkbox(ui, ir, inverted, &t, egui::Id::unique(("insp-inv", uid))).on_hover_text(tr("Invert: mask the outside instead")).changed() {
            actions.push(("layer.mask.invert".into(), json!({"layer": lid, "mask": uid, "value": !inverted})));
        }
        app.auto.add(&format!("{base}.invert"), ir, "Invert");
        let mr = Rect::from_min_size(pos2(ir.min.x - 6.0 - 84.0, cy - 9.0), vec2(84.0, 18.0));
        let pop = egui::Id::unique(("insp-mode-pop", uid));
        if widgets::dropdown(ui, mr, tr(mode.label()), &t, egui::Id::unique(("insp-mode", uid)))
            .on_hover_text(tr("How the mask combines with the masks above it"))
            .clicked()
        {
            widgets::open_popup(ui, pop);
        }
        app.auto.add(&format!("{base}.mode"), mr, "Mask mode");
        let modes: Vec<String> = MaskMode::ALL.iter().map(|m| tr(m.label()).to_string()).collect();
        if let Some(m) =
            widgets::popup_menu(ui, pop, mr.left_bottom(), &modes, MaskMode::ALL.iter().position(|m| *m == mode)).and_then(|i| MaskMode::ALL.get(i))
        {
            actions.push(("layer.mask.mode".into(), json!({"layer": lid, "mask": uid, "mode": m.label()})));
        }
        right = mr.min.x - 4.0;
        // The mask's outline colour in the viewer.
        if let GroupKind::Mask { color, .. } = g.kind {
            let cr = Rect::from_center_size(pos2(right - 8.0, cy), vec2(14.0, 14.0));
            let c = [f32::from(color[0]) / 255.0, f32::from(color[1]) / 255.0, f32::from(color[2]) / 255.0, 1.0];
            let resp = widgets::swatch(ui, cr, c, egui::Id::unique(("insp-mcol", uid)), &t).on_hover_text(tr("Mask colour in the viewer"));
            app.auto.add(&format!("{base}.color"), cr, "Mask colour");
            let pop = egui::Id::unique(("insp-mcol-pop", uid));
            if resp.clicked() {
                widgets::open_popup(ui, pop);
            }
            let names: Vec<String> = MASK_COLOR_NAMES.iter().map(|n| tr(n).to_string()).collect();
            let palette = effectcraft_engine::project::build::MASK_COLORS;
            let current = palette.iter().position(|m| *m == color);
            if let Some(rgb) = widgets::popup_menu(ui, pop, cr.left_bottom(), &names, current).and_then(|i| palette.get(i)) {
                let hex = format!("#{:02x}{:02x}{:02x}", rgb[0], rgb[1], rgb[2]);
                actions.push(("layer.setMask".into(), json!({"layer": lid, "mask": uid, "color": hex})));
            }
            right = cr.min.x - 4.0;
        }
    }
    // A stroke's Dashes add and remove a dash or gap.
    if g.match_id == "dashes"
        && matches!(cx.layer.source, LayerSource::Shape)
        && let Some(stroke) = cx.layer.props.parent_of(uid).map(|p| p.uid)
    {
        for (key, sym, cmd, tip) in
            [("addDash", "+", "shape.dashes.add", "Add a dash or gap"), ("removeDash", "\u{2212}", "shape.dashes.remove", "Remove a dash or gap")]
        {
            let br = Rect::from_center_size(pos2(right - 9.0, cy), vec2(16.0, 16.0));
            let resp = widgets::text_button(ui, br, sym, false, &t, egui::Id::unique(("insp-dash", uid, key))).on_hover_text(tr(tip));
            app.auto.add(&format!("{base}.{key}"), br, tip);
            if resp.clicked() {
                actions.push((cmd.into(), json!({"layer": lid, "prop": stroke})));
            }
            right = br.min.x - 4.0;
        }
    }
    if g.match_id == "animator" {
        let br = Rect::from_min_size(pos2(right - 54.0, cy - 9.0), vec2(54.0, 18.0));
        add_button(app, ui, cx, br, (uid, &format!("{base}.add")), AddMenu::Animator, actions);
        right = br.min.x - 4.0;
    }
    // The name, or its rename field.
    let name_r = Rect::from_min_max(pos2(tw.max.x + 6.0, r.min.y), pos2(right.max(tw.max.x + 40.0), r.max.y));
    let ctx = ui.ctx().clone();
    let editing: Option<String> = ctx.data(|d| d.get_temp(rename_id(uid)));
    if let Some(mut buf) = editing {
        let field = name_r.shrink2(vec2(0.0, 1.0));
        let resp = ui.put(field, egui::TextEdit::singleline(&mut buf).id(rename_id(uid).with("field")).font(Tokens::ui(12.0)));
        app.auto.add_response(&format!("{base}.nameEdit"), &resp, &g.name);
        // Focused the frame it is first drawn (asked for before, egui drops it); Enter or leaving
        // the field commits, Escape cancels.
        let started = ctx.data_mut(|d| d.remove_temp::<bool>(rename_id(uid).with("start"))).is_some();
        if started {
            widgets::select_all(&ctx, resp.id, &buf);
            resp.request_focus();
        }
        let escape = !started && (resp.has_focus() || resp.lost_focus()) && ui.input(|i| i.key_pressed(egui::Key::Escape));
        let commit = !started && (resp.lost_focus() || (resp.has_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter))));
        if escape || commit {
            if ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                crate::menus::enter_used(&ctx);
            }
            if !escape && !buf.trim().is_empty() && buf != g.name {
                actions.push(("prop.renameGroup".into(), json!({"layer": lid, "prop": uid, "name": buf.trim()})));
            }
            ctx.data_mut(|d| d.remove::<String>(rename_id(uid)));
            return;
        }
        ctx.data_mut(|d| d.insert_temp(rename_id(uid), buf));
        return;
    }
    let np = cx.p.with_clip_rect(name_r.intersect(cx.p.clip_rect()));
    np.text(pos2(name_r.min.x, cy), Align2::LEFT_CENTER, &g.name, Tokens::ui(12.0), if g.enabled { t.text } else { t.text_dim });
    let nresp = ui.interact(name_r, egui::Id::unique(("insp-name", uid)), Sense::click_and_drag());
    nresp.widget_info(|| egui::WidgetInfo::selected(egui::Role::Button, true, selected, &g.name));
    app.auto.add(&format!("{base}.name"), name_r, &g.name);
    if nresp.clicked() {
        let add = ui.input(|i| i.modifiers.shift || i.modifiers.command);
        actions.push(("prop.select".into(), json!({"layer": lid, "prop": uid, "selectKeys": false, "add": add})));
    }
    if nresp.double_clicked() {
        start_rename(&ctx, uid, &g.name);
    }
    // Its place among its real siblings, as `prop.moveGroup` counts them: a shape item sits in its
    // group's Contents and a selector in Selectors, which the rows leave out.
    let siblings = cx.layer.props.parent_of(uid).map(|p| p.children.as_slice()).unwrap_or_default();
    let index = siblings.iter().position(|c| c.uid() == uid).unwrap_or(0);
    let count = siblings.len();
    crate::widgets::context_menu(&nresp, |ui| {
        let mut item = |ui: &mut egui::Ui, key: &str, label: &str, enabled: bool, act: Option<(String, serde_json::Value)>| {
            let resp = ui.add_enabled(enabled, egui::Button::new(tr(label)));
            app.auto.add(&format!("{base}.menu.{key}"), resp.rect, label);
            if resp.clicked() {
                match act {
                    Some(a) => actions.push(a),
                    None => start_rename(&ctx, uid, &g.name),
                }
                ui.close();
            }
        };
        item(ui, "rename", "Rename", true, None);
        if g.is_instance() {
            item(ui, "duplicate", "Duplicate", true, Some(("prop.duplicateGroup".into(), json!({"layer": lid, "prop": uid}))));
            item(ui, "moveUp", "Move Up", index > 0, Some(("prop.moveGroup".into(), json!({"layer": lid, "prop": uid, "index": index.max(1)}))));
            item(ui, "moveDown", "Move Down", index + 1 < count, Some(("prop.moveGroup".into(), json!({"layer": lid, "prop": uid, "index": index + 2}))));
            item(ui, "delete", "Delete", true, Some(delete_action(lid, g, mask.is_some())));
        }
    });
}

/// Open the rename field of group `uid` (a mask, animator, shape item…), its whole name selected.
pub(crate) fn start_rename(ctx: &egui::Context, uid: u64, name: &str) {
    ctx.data_mut(|d| {
        d.insert_temp(rename_id(uid), name.to_string());
        d.insert_temp(rename_id(uid).with("start"), true);
    });
}

/// Delete group `g`: a mask through `mask.remove`, anything else through `prop.removeGroup`.
fn delete_action(layer: u64, g: &PropGroup, mask: bool) -> (String, serde_json::Value) {
    if mask { ("mask.remove".into(), json!({"layer": layer, "mask": g.uid})) } else { ("prop.removeGroup".into(), json!({"layer": layer, "prop": g.uid})) }
}

/// The mask colours' names, in [`effectcraft_engine::project::build::MASK_COLORS`]' order.
const MASK_COLOR_NAMES: [&str; 8] = ["Yellow", "Blue", "Pink", "Green", "Orange", "Purple", "Cyan", "Red"];

/// One of [`mask_options`]' rows: (automation key, label, command, tip, its modes as (parameter,
/// label), the current one).
type OptionRow<'a> = (&'a str, &'a str, &'a str, &'a str, Vec<(&'a str, &'a str)>, Option<usize>);

/// Under an open mask's settings, its Feather falloff and Motion blur.
#[allow(clippy::too_many_arguments)]
fn mask_options(app: &mut EffectcraftApp, ui: &mut egui::Ui, cx: &Cx, g: &PropGroup, y: &mut f32, depth: usize, actions: &mut Actions) {
    let GroupKind::Mask { feather_falloff, motion_blur, .. } = g.kind else { return };
    let t = app.tokens;
    let (lid, uid) = (cx.layer.id.0, g.uid);
    let base = format!("effectControls.group.{uid}");
    let falloffs = [(FeatherFalloff::Smooth, "smooth", "Smooth"), (FeatherFalloff::Linear, "linear", "Linear")];
    let blurs = [(MaskMotionBlur::SameAsLayer, "sameAsLayer", "Same as clip"), (MaskMotionBlur::On, "on", "On"), (MaskMotionBlur::Off, "off", "Off")];
    let rows: [OptionRow; 2] = [
        (
            "falloff",
            "Feather falloff",
            "layer.mask.featherFalloff",
            "How the feathered edge fades: smoothly or in a straight ramp",
            falloffs.iter().map(|f| (f.1, f.2)).collect(),
            falloffs.iter().position(|f| f.0 == feather_falloff),
        ),
        (
            "motionBlur",
            "Motion blur",
            "layer.mask.motionBlur",
            "Blur the mask's edge when it moves",
            blurs.iter().map(|b| (b.1, b.2)).collect(),
            blurs.iter().position(|b| b.0 == motion_blur),
        ),
    ];
    for (key, label, cmd, tip, opts, current) in rows {
        let r = Rect::from_min_size(pos2(cx.body.min.x, *y), vec2(cx.body.width(), ROW));
        *y += ROW;
        if !visible(r, cx.body) {
            continue;
        }
        let cy = r.center().y;
        let name_x = r.min.x + PARAM_NAME_X + TREE_INDENT * depth as f32;
        cx.p.text(pos2(name_x, cy), Align2::LEFT_CENTER, tr(label), Tokens::ui(12.0), t.text);
        let dr = Rect::from_min_size(pos2((name_x + 120.0).min(r.max.x - 130.0), cy - 9.0), vec2(120.0, 18.0));
        let shown = current.and_then(|i| opts.get(i)).map_or("", |o| o.1);
        let pop = egui::Id::unique(("insp-mopt-pop", uid, key));
        if widgets::dropdown(ui, dr, tr(shown), &t, egui::Id::unique(("insp-mopt", uid, key))).on_hover_text(tr(tip)).clicked() {
            widgets::open_popup(ui, pop);
        }
        app.auto.add(&format!("{base}.{key}"), dr, label);
        let names: Vec<String> = opts.iter().map(|o| tr(o.1).to_string()).collect();
        if let Some((mode, _)) = widgets::popup_menu(ui, pop, dr.left_bottom(), &names, current).and_then(|i| opts.get(i)) {
            actions.push((cmd.into(), json!({"layer": lid, "mask": uid, "mode": mode})));
        }
    }
}

// ---------------------------------------------------------------- Add menus (moved from the layer timeline)

/// The shape items the Contents row's "Add:" menu offers, as `layer.addShapeItem` kinds ("-" is
/// a separator), in After Effects' order.
const SHAPE_ADD_ITEMS: &[(&str, &str)] = &[
    ("group", "Group (empty)"),
    ("-", ""),
    ("rect", "Rectangle"),
    ("ellipse", "Ellipse"),
    ("star", "Polystar"),
    ("path", "Path"),
    ("-", ""),
    ("fill", "Fill"),
    ("stroke", "Stroke"),
    ("gfill", "Gradient Fill"),
    ("gstroke", "Gradient Stroke"),
    ("-", ""),
    ("frontColor", "Front: Color"),
    ("bevelColor", "Bevel: Color"),
    ("sideColor", "Side: Color"),
    ("backColor", "Back: Color"),
    ("-", ""),
    ("merge", "Merge Paths"),
    ("offset", "Offset Paths"),
    ("pucker", "Pucker & Bloat"),
    ("repeater", "Repeater"),
    ("round", "Round Corners"),
    ("trim", "Trim Paths"),
    ("twist", "Twist"),
    ("wiggle", "Wiggle Paths"),
    ("wiggler", "Wiggle Transform"),
    ("zigzag", "Zig Zag"),
];

/// The `layer.addShapeItem` that adds `kind` to `layer`: into the selected shape group (as After
/// Effects does), else the layer's contents. Shared with the inspector's Shapes "Add" menu.
fn shape_add_action(selected: &[(LayerId, u64)], layer: &Layer, kind: &str) -> (String, serde_json::Value) {
    let mut params = json!({"layer": layer.id.0, "kind": kind});
    let group = selected.iter().filter(|(l, _)| *l == layer.id).find_map(|(_, u)| {
        let g = layer.props.find_group(*u)?;
        (g.match_id == "group" && g.sub("contents").is_some()).then_some(g.uid)
    });
    if let Some(g) = group {
        params["group"] = json!(g);
    }
    ("layer.addShapeItem".into(), params)
}

/// The entries of the Text group's "Animate:" menu (`animate`) or animator `uid`'s "Add:" menu,
/// and the command each runs (`""` for a separator, which reads `-`). Shared with the
/// inspector's Text Animators section.
fn text_anim_menu(layer: &Layer, uid: u64, animate: bool) -> (Vec<String>, Vec<(String, serde_json::Value)>) {
    use effectcraft_engine::project::build::TEXT_ANIMATOR_KINDS;
    let per_char = layer.props.prop("text/perChar3d").is_some_and(|q| q.value.as_bool());
    let mut opts: Vec<String> = Vec::new();
    let mut acts: Vec<(String, serde_json::Value)> = Vec::new();
    if animate {
        opts.push(tr(if per_char { "Disable Per-character 3D" } else { "Enable Per-character 3D" }).to_string());
        acts.push(("layer.enablePerChar3D".into(), json!({"layer": layer.id.0, "enabled": !per_char})));
        opts.push("-".into());
        acts.push((String::new(), json!(null)));
        for (k, l) in TEXT_ANIMATOR_KINDS {
            // The engine names these. `command_label` asks the menu for the row Animation ▸ Animate
            // Text uses and falls back to the panel catalog, which holds the split names the menu
            // does not list (`Fill Color: RGB` and the other colour rows), so no item is left in
            // English. A separator is not a label.
            opts.push(if *k == "-" { "-".into() } else { crate::i18n::command_label("layer.addTextAnimator", l).to_string() });
            acts.push(if *k == "-" { (String::new(), json!(null)) } else { ("layer.addTextAnimator".into(), json!({"layer": layer.id.0, "property": k})) });
        }
        // Variable Font Axes of the layer's font.
        if let Some(effectcraft_engine::keyframe::Value::Text(doc)) = layer.props.prop("text/sourceText").map(|p| p.value.clone()) {
            let face = effectcraft_engine::text::resolve(&doc.font, &doc.style).face;
            let axes = effectcraft_engine::text::variable::font_axes(face);
            if !axes.is_empty() {
                opts.push("-".into());
                acts.push((String::new(), json!(null)));
            }
            for a in axes {
                opts.push(tr_args("Variable Font Axes: {}", &[&a.name]));
                acts.push(("text.animatorFontAxes".into(), json!({"layer": layer.id.0, "axis": a.tag})));
            }
        }
    } else {
        for (kind, l) in [("range", "Selector: Range"), ("wiggly", "Selector: Wiggly"), ("expression", "Selector: Expression")] {
            opts.push(tr(l).to_string());
            acts.push(("layer.addTextSelector".into(), json!({"layer": layer.id.0, "animator": uid, "kind": kind})));
        }
        opts.push("-".into());
        acts.push((String::new(), json!(null)));
        for (k, l) in TEXT_ANIMATOR_KINDS {
            opts.push(if *k == "-" { "-".into() } else { tr_args("Property: {}", &[&crate::i18n::command_label("layer.addTextAnimator", l)]) });
            acts.push(if *k == "-" {
                (String::new(), json!(null))
            } else {
                ("layer.addTextAnimatorProperty".into(), json!({"layer": layer.id.0, "animator": uid, "property": k}))
            });
        }
    }
    (opts, acts)
}
