//! The keyframe lane of the Edit timeline. Under the track of each selected
//! clip that has keyframes, a strip reads "▸ Keyframes" with a diamond wherever any of its
//! properties has a key; the twirl opens one row per animated property (transform, effects,
//! masks, text…, labelled "Group · Property"). The diamonds are the layer timeline's
//! (`key_ui`): their halves show the interpolation (linear, ease, hold), a roving key is a dot.
//!
//! - Click selects a key, Shift- or Ctrl-click adds it to the selection or takes it out (as clips
//!   do here), a drag on empty lane space draws a selection box (Shift / Ctrl adds), a drag on a
//!   key moves the selected keys in whole frames, snapping to the playhead, clip edges, markers
//!   and the other keys while Snap is on (Shift drags freely, as clip drags here do).
//! - Right-click: the layer timeline's key menu (Easy Ease, interpolation, velocity, hold, rove,
//!   copy, paste, time-reverse, delete…, and Hollistic's Curve After / Before Keyframe / on Both
//!   Sides presets, `keys.curve`); double-click edits a key's value.
//! - Hollistic: each property row draws a value line under its keys (`value_line.rs`).
//! - A click on a property's name selects all its keys; its ◆ adds or removes a key at the
//!   playhead.
//! - While the lane has focus (it was clicked last), Ctrl+C / Ctrl+X / Ctrl+V, Delete and
//!   Alt+Left / Right act on the selected keys even when clips are selected too (`reroute`). A
//!   click on a clip clears the key selection, so the same keys act on clips again.
//!
//! Keyframe times are layer time; a key is drawn at `Layer::comp_time` (the clip's start and
//! stretch), so trimming a clip leaves its keys where they are and moving it moves them along.
//! Only the keys inside the visible time range are drawn and hit-tested (the keys are sorted).

use std::collections::{BTreeMap, HashSet};

use effectcraft_engine::keyframe::Keyframe;
use effectcraft_engine::project::{Node, PropGroup};

use super::*;
use crate::panels::key_ui;

/// The height of a clip's "▸ Keyframes" strip and of each property row under it (Hollistic: a
/// little taller, for the value line).
pub(super) const STRIP_H: f32 = 18.0;
pub(super) const KEY_ROW_H: f32 = 22.0;
/// At most this many selected clips show a lane (a Select All must not grow the timeline by
/// hundreds of rows).
pub(super) const MAX_BLOCKS: usize = 8;
/// How deep the property tree is walked (a hostile project could nest groups without end).
const MAX_DEPTH: usize = 32;

/// One animated property of a clip: its uid, the group it is shown under and its name.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct PropRow {
    pub uid: u64,
    pub group: String,
    pub name: String,
}

/// A selected clip's lane: the track it sits under and its rows.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Block {
    pub layer: LayerId,
    pub kind: BarKind,
    pub lane: u16,
    pub open: bool,
    pub props: Vec<PropRow>,
}

impl Block {
    pub(super) fn height(&self) -> f32 {
        STRIP_H + if self.open { self.props.len() as f32 * KEY_ROW_H } else { 0.0 }
    }
}

/// A block placed on screen: its top (scrolled).
pub(super) struct Placed {
    pub block: Block,
    pub y0: f32,
}

/// What the lane needs of the panel's layout.
pub(super) struct View<'a> {
    pub comp: &'a Comp,
    pub tm: TMap,
    /// The whole panel.
    pub rect: Rect,
    /// The scrolling region (headers and lanes).
    pub area: Rect,
    /// Where the track headers end: the sound meter lies under them (a strip was written over it).
    pub head_bottom: f32,
    pub lanes_x0: f32,
    pub time: Tick,
}

/// The animated properties of `l` in the order of its property tree. The group is the top group
/// ("Transform", "Text", "Audio"…), or the effect, mask or shape group under "Effects", "Masks"
/// or "Contents".
pub(super) fn animated_props(l: &Layer) -> Vec<PropRow> {
    fn walk(g: &PropGroup, top: Option<&str>, depth: usize, out: &mut Vec<PropRow>) {
        if depth > MAX_DEPTH {
            return;
        }
        for c in &g.children {
            match c {
                Node::Prop(p) if !p.keys.is_empty() => out.push(PropRow { uid: p.uid, group: top.unwrap_or("").to_string(), name: p.name.clone() }),
                Node::Prop(_) => {}
                Node::Group(sub) => {
                    let container = depth == 0 && matches!(sub.match_id.as_str(), "effects" | "masks" | "contents");
                    let group = match top {
                        Some(t) => Some(t),
                        None if container => None,
                        None => Some(sub.name.as_str()),
                    };
                    walk(sub, group, depth + 1, out);
                }
            }
        }
    }
    let mut out = vec![];
    walk(&l.props, None, 0, &mut out);
    out
}

/// The lanes to show: one per selected clip with keyframes (the first [`MAX_BLOCKS`]), under
/// the track of its picture (else its FX row, else its sound).
pub(super) fn blocks(app: &EffectcraftApp, comp: &Comp, lay: &Layout) -> Vec<Block> {
    let mut out = vec![];
    for id in &app.session.state.selected_layers {
        if out.len() >= MAX_BLOCKS {
            break;
        }
        let Some(l) = comp.layer(*id) else { continue };
        let props = animated_props(l);
        if props.is_empty() {
            continue;
        }
        let bar = [BarKind::Video, BarKind::Fx, BarKind::Audio].into_iter().find_map(|k| lay.bars.iter().find(|b| b.layer == *id && b.kind == k));
        let Some(bar) = bar else { continue };
        out.push(Block {
            layer: *id,
            kind: bar.kind,
            lane: if bar.kind == BarKind::Fx { 0 } else { bar.lane },
            open: app.ui.timeline.key_lanes.contains(&id.0),
            props,
        });
    }
    out
}

/// The keys of `keys` whose comp time falls in `[t0, t1]` seconds (the keys are sorted by time;
/// a reversed clip's layer time runs backwards, so the bounds are ordered first).
fn visible_keys<'a>(l: &Layer, keys: &'a [Keyframe], t0: f64, t1: f64) -> &'a [Keyframe] {
    let a = l.layer_time(Tick::from_seconds_f64(t0));
    let b = l.layer_time(Tick::from_seconds_f64(t1));
    let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
    let i = keys.partition_point(|k| k.time < lo);
    let j = keys.partition_point(|k| k.time <= hi).max(i);
    keys.get(i..j).unwrap_or(&[])
}

/// Row backgrounds, drawn with the tracks' (under the clips' bars and the playhead).
pub(super) fn paint_backgrounds(p: &egui::Painter, t: &Tokens, v: &View<'_>, placed: &[Placed]) {
    for pl in placed {
        let Some(l) = v.comp.layer(pl.block.layer) else { continue };
        let r = Rect::from_min_size(pos2(v.rect.min.x, pl.y0), vec2(v.rect.width(), pl.block.height()));
        if r.max.y < v.area.min.y || r.min.y > v.area.max.y {
            continue;
        }
        p.rect_filled(Rect::from_min_max(pos2(v.lanes_x0, r.min.y), r.max), 0.0, t.tl_bg);
        // The clip's span, faintly, so keys outside it read as such.
        let x0 = v.tm.x(l.in_point.seconds()).max(v.lanes_x0);
        let x1 = v.tm.x(l.out_point.seconds());
        if x1 > x0 {
            p.rect_filled(Rect::from_min_max(pos2(x0, r.min.y), pos2(x1, r.max.y)), 0.0, t.row_alt.gamma_multiply(0.6));
        }
        let mut y = r.min.y + STRIP_H;
        p.line_segment([pos2(v.lanes_x0, y - 0.5), pos2(r.max.x, y - 0.5)], Stroke::new(1.0, t.separator));
        if pl.block.open {
            for _ in &pl.block.props {
                y += KEY_ROW_H;
                p.line_segment([pos2(v.lanes_x0, y - 0.5), pos2(r.max.x, y - 0.5)], Stroke::new(1.0, t.separator.gamma_multiply(0.5)));
            }
        }
    }
}

/// A key drag in progress: where the button went down, the grabbed key's comp time (seconds),
/// how many frames the keys have moved and the undo step it merges into.
#[derive(Clone, Debug)]
struct KeyDrag {
    origin_x: f32,
    anchor: f64,
    applied: i64,
    merge: String,
}

/// The lane's gesture state (one per panel).
#[derive(Clone, Debug, Default)]
struct LaneState {
    drag: Option<KeyDrag>,
    /// A selection box from this point (screen).
    marquee: Option<Pos2>,
}

fn state_id() -> egui::Id {
    egui::Id::unique("edit-keys-lane")
}

/// One key (or a strip's merged diamond) on screen: its glyph rect and the keys it stands for
/// (`keys.select` entries).
struct KeyHit {
    glyph: Rect,
    keys: Vec<Value>,
}

fn key_json(layer: LayerId, prop: u64, k: &Keyframe) -> Value {
    json!({"layer": layer.0, "prop": prop, "time": k.time.seconds()})
}

/// Draws the lanes' headers and keys and runs their clicks, drags, menus and the selection box.
/// Called after the tracks' own interaction is registered, so the lane's widgets lie on top.
pub(super) fn show(app: &mut EffectcraftApp, ui: &mut egui::Ui, v: &View<'_>, placed: &[Placed], on_point: bool, actions: &mut Vec<(String, Value)>) {
    let ctx = ui.ctx().clone();
    let t = app.tokens;
    let mut ls: LaneState = ctx.data(|d| d.get_temp(state_id())).unwrap_or_default();
    let lanes_clip = Rect::from_min_max(pos2(v.lanes_x0, v.area.min.y), v.area.max);
    let header_clip = Rect::from_min_max(v.area.min, pos2(v.lanes_x0 - 1.0, v.head_bottom));
    let lp = ui.painter().with_clip_rect(lanes_clip);
    let hp = ui.painter().with_clip_rect(header_clip);
    let fr = v.comp.frame_rate;
    let fd = fr.frame_duration().seconds();
    let pps = v.tm.pps.max(1e-6);
    let mods = ctx.input(|i| i.modifiers);
    let sel: HashSet<(u64, u64, i64)> = app.session.state.selected_keys.iter().map(|k| (k.layer.0, k.prop, k.time.0)).collect();
    // While a selection box is drawn the keys show the selection its release makes (the
    // keys it touches, added to the selection with Shift / Ctrl), not only after the release.
    let live_box =
        ls.marquee.and_then(|o| ctx.input(|i| if i.pointer.primary_down() { i.pointer.latest_pos() } else { None }).map(|p| Rect::from_two_pos(o, p)));
    let adds = mods.shift || mods.command;
    let boxed = |selected: bool, glyph: Rect| match live_box {
        Some(r) => (adds && selected) || glyph.intersects(r),
        None => selected,
    };
    // The visible time range, a glyph wider on each side.
    let t0 = v.tm.t(v.lanes_x0 - 8.0);
    let t1 = v.tm.t(v.rect.max.x + 8.0);
    // Select All Keyframes from a key's menu: the properties the lanes show.
    let shown: Vec<Value> = placed.iter().flat_map(|pl| pl.block.props.iter().map(move |pr| json!({"layer": pl.block.layer.0, "prop": pr.uid}))).collect();
    let select_all = json!({"visible": shown});
    let mut hits: Vec<KeyHit> = vec![];
    let mut block_rects: Vec<Rect> = vec![];
    for pl in placed {
        let b = &pl.block;
        let Some(l) = v.comp.layer(b.layer) else { continue };
        let full = Rect::from_min_size(pos2(v.rect.min.x, pl.y0), vec2(v.rect.width(), b.height()));
        if full.max.y < v.area.min.y || full.min.y > v.area.max.y {
            continue;
        }
        block_rects.push(full.intersect(v.area));
        // Empty lane space: a click deselects the keys, a drag draws a selection box. Registered
        // before the keys so they lie on top.
        let bg_rect = Rect::from_min_max(pos2(v.lanes_x0, full.min.y), full.max).intersect(lanes_clip);
        if bg_rect.is_positive() {
            let bg = ui.interact(bg_rect, egui::Id::unique(("edit-keys-bg", b.layer.0)), Sense::click_and_drag());
            app.auto.add(&format!("edit.keys.{}.lane", b.layer.0), bg_rect, &format!("Keyframes of {}", l.name));
            if bg.clicked() && !(mods.shift || mods.command) {
                actions.push(("keys.select".into(), json!({"keys": []})));
            }
            if bg.drag_started() {
                ls.marquee = ctx.input(|i| i.pointer.press_origin());
            }
        }
        // ---- the strip: twirl, "Keyframes", the clip's name; merged diamonds in the lane.
        let strip = Rect::from_min_size(full.min, vec2(full.width(), STRIP_H));
        let cy = strip.center().y;
        let n_keys: usize = b.props.iter().filter_map(|r| l.props.find(r.uid)).map(|p| p.keys.len()).sum();
        let head = Rect::from_min_max(pos2(v.rect.min.x + 4.0, strip.min.y), pos2(v.lanes_x0 - 4.0, strip.max.y));
        let tw = Rect::from_center_size(pos2(v.rect.min.x + 12.0, cy), vec2(14.0, 14.0));
        if tw.intersect(header_clip).is_positive() {
            let head_resp = ui.interact(head.intersect(header_clip), egui::Id::unique(("edit-keys-head", b.layer.0)), Sense::click());
            let twirl = widgets::twirl(ui, tw, b.open, egui::Id::unique(("edit-keys-twirl", b.layer.0)), &t).on_hover_text(crate::i18n::tr(if b.open {
                "Hide the keyframe rows"
            } else {
                "Show a row per animated setting"
            }));
            app.auto.add(&format!("edit.keys.{}.toggle", b.layer.0), tw, if b.open { "Keyframes (open)" } else { "Keyframes (closed)" });
            if twirl.clicked() || head_resp.clicked() {
                if b.open {
                    app.ui.timeline.key_lanes.remove(&b.layer.0);
                } else {
                    app.ui.timeline.key_lanes.insert(b.layer.0);
                }
            }
            let label = format!("{} {}", crate::i18n::tr("Keyframes"), n_keys);
            let galley_w = hp.text(pos2(tw.max.x + 4.0, cy), Align2::LEFT_CENTER, &label, Tokens::semibold(11.0), t.text).width();
            let name_x = tw.max.x + 4.0 + galley_w + 6.0;
            let room = (v.lanes_x0 - 6.0 - name_x).max(0.0);
            let name = truncate_to(&l.name, room, |s| hp.layout_no_wrap(s.to_string(), Tokens::ui(10.5), t.text_dim).size().x);
            hp.text(pos2(name_x, cy), Align2::LEFT_CENTER, name, Tokens::ui(10.5), t.text_dim);
        }
        app.auto.add(&format!("edit.keys.{}.strip", b.layer.0), Rect::from_min_max(pos2(v.lanes_x0, strip.min.y), strip.max).intersect(lanes_clip), &l.name);
        // Merged diamonds: every key of the clip, one per frame.
        if strip.max.y >= v.area.min.y && strip.min.y <= v.area.max.y {
            let mut merged: BTreeMap<i64, (Tick, &Keyframe, Vec<Value>, bool)> = BTreeMap::new();
            l.props.walk("", &mut |_, pr| {
                for k in visible_keys(l, &pr.keys, t0, t1) {
                    let ct = l.comp_time(k.time);
                    let e = merged.entry(fr.frame_at(ct)).or_insert((ct, k, vec![], true));
                    e.2.push(key_json(l.id, pr.uid, k));
                    e.3 &= sel.contains(&(l.id.0, pr.uid, k.time.0));
                }
            });
            for (frame, (ct, k, keys, all_sel)) in merged {
                let x = v.tm.x(ct.seconds());
                let c = pos2(x, cy);
                let all_sel = boxed(all_sel, key_ui::key_glyph_rect(k, c));
                let col = key_ui::key_color(&t, k, all_sel);
                let col = if all_sel { col } else { col.gamma_multiply(0.7) };
                let kr = key_ui::paint_key_tinted(&lp, k, c, col).intersect(lanes_clip);
                hits.push(KeyHit { glyph: key_ui::key_glyph_rect(k, c), keys: keys.clone() });
                if !kr.is_positive() {
                    continue;
                }
                let resp = ui.interact(kr, egui::Id::unique(("edit-keys-sum", l.id.0, frame)), Sense::click_and_drag());
                app.auto.add(&format!("edit.keys.{}.summary.{frame}", l.id.0), kr, &format!("{} keyframes", keys.len()));
                let add = mods.shift || mods.command;
                if (resp.clicked() || resp.drag_started()) && (!all_sel || add && resp.clicked()) {
                    actions.push(("keys.select".into(), json!({"keys": keys, "add": add, "selectProperties": true})));
                }
                if resp.double_clicked() {
                    app.session.set_time(ct);
                }
                if resp.drag_started() {
                    begin_drag(&ctx, &mut ls, ct.seconds());
                }
            }
        }
        if !b.open {
            continue;
        }
        // ---- one row per animated property.
        let mut last_group: Option<&str> = None;
        for (i, row) in b.props.iter().enumerate() {
            let y0 = full.min.y + STRIP_H + i as f32 * KEY_ROW_H;
            let rr = Rect::from_min_size(pos2(v.rect.min.x, y0), vec2(full.width(), KEY_ROW_H));
            let new_group = last_group != Some(row.group.as_str());
            last_group = Some(row.group.as_str());
            if rr.max.y < v.area.min.y || rr.min.y > v.area.max.y {
                continue;
            }
            let Some(prop) = l.props.find(row.uid) else { continue };
            let cy = rr.center().y;
            // Header: the name (the group's on its first row), a click selects all its keys; ◆
            // adds or removes a key at the playhead.
            let kb = Rect::from_center_size(pos2(v.lanes_x0 - 12.0, cy), vec2(14.0, 14.0));
            let name_rect = Rect::from_min_max(pos2(v.rect.min.x + 22.0, rr.min.y), pos2(kb.min.x - 2.0, rr.max.y)).intersect(header_clip);
            let label = if new_group && !row.group.is_empty() { format!("{} · {}", row.group, row.name) } else { row.name.clone() };
            if name_rect.is_positive() {
                let nr = ui.interact(name_rect, egui::Id::unique(("edit-keys-name", l.id.0, row.uid)), Sense::click());
                let col = if nr.hovered() { t.text } else { t.text_dim };
                let shown = truncate_to(&label, name_rect.width(), |s| hp.layout_no_wrap(s.to_string(), Tokens::ui(10.5), col).size().x);
                hp.text(pos2(name_rect.min.x, cy), Align2::LEFT_CENTER, shown, Tokens::ui(10.5), col);
                app.auto.add(&format!("edit.keys.{}.prop.{}", l.id.0, row.uid), name_rect, &label);
                if nr.clicked() {
                    let keys: Vec<Value> = prop.keys.iter().map(|k| key_json(l.id, row.uid, k)).collect();
                    actions.push(("keys.select".into(), json!({"keys": keys, "add": mods.shift || mods.command, "selectProperties": true})));
                }
            }
            if kb.intersect(header_clip).is_positive() {
                let on_key = prop.keys.iter().any(|k| l.comp_time(k.time) == v.time);
                let kresp = ui
                    .interact(kb, egui::Id::unique(("edit-keys-addkey", l.id.0, row.uid)), Sense::click())
                    .on_hover_text(crate::i18n::tr(if on_key { "Remove the keyframe at the playhead" } else { "Add a keyframe at the playhead" }));
                let col = if kresp.hovered() { t.text } else { t.text_dim };
                crate::icons::keyframe(
                    &hp,
                    kb.center(),
                    9.0,
                    effectcraft_engine::keyframe::KeyHalf::Linear,
                    effectcraft_engine::keyframe::KeyHalf::Linear,
                    if on_key { t.keyframe_selected } else { col },
                );
                app.auto.add(&format!("edit.keys.{}.prop.{}.toggleKey", l.id.0, row.uid), kb, "Add or remove a keyframe at the playhead");
                if kresp.clicked() && !l.switches.locked {
                    actions.push(("prop.toggleKey".into(), json!({"layer": l.id.0, "prop": row.uid})));
                }
            }
            // Hollistic: the value line under the keys (`value_line`).
            super::value_line::paint(&ctx, &lp, &t, &v.tm, l, prop, Rect::from_min_max(pos2(v.lanes_x0, rr.min.y), rr.max));
            // Keys.
            for k in visible_keys(l, &prop.keys, t0, t1) {
                let ct = l.comp_time(k.time);
                let c = pos2(v.tm.x(ct.seconds()), cy);
                let ks = sel.contains(&(l.id.0, row.uid, k.time.0));
                let mut col = key_ui::key_color(&t, k, boxed(ks, key_ui::key_glyph_rect(k, c)));
                if ct < l.in_point || ct > l.out_point {
                    col = col.gamma_multiply(0.55);
                }
                let kr = key_ui::paint_key_tinted(&lp, k, c, col).intersect(lanes_clip);
                let this = key_json(l.id, row.uid, k);
                hits.push(KeyHit { glyph: key_ui::key_glyph_rect(k, c), keys: vec![this.clone()] });
                if !kr.is_positive() {
                    continue;
                }
                let kresp = ui.interact(kr, egui::Id::unique(("edit-key", l.id.0, row.uid, k.time.0)), Sense::click_and_drag());
                app.auto.add(&format!("edit.keys.{}.key.{}.{}", l.id.0, row.uid, fr.frame_at(ct)), kr, &format!("{} key", prop.name));
                let this_key = json!({"keys": [this], "selectProperties": true});
                actions.extend(key_ui::click_actions(k, ks, mods, kresp.clicked(), kresp.drag_started(), &this_key, true));
                if kresp.double_clicked() {
                    match key_ui::double_click_action(l, prop, k) {
                        Some(a) => actions.push(a),
                        None => app.session.set_time(ct),
                    }
                }
                if kresp.drag_started() {
                    begin_drag(&ctx, &mut ls, ct.seconds());
                }
                let app_ro: &EffectcraftApp = app;
                crate::widgets::context_menu(&kresp, |ui| key_ui::key_menu_with(ui, app_ro, l, prop, k, ks, &select_all, actions));
            }
        }
    }
    follow_drag(app, &ctx, v, placed, &mut ls, pps, fd, actions);
    marquee(app, &ctx, &t, lanes_clip, &hits, &mut ls, actions);
    // The lane has focus from a press on it until a press elsewhere in the panel.
    // (A press on a menu or popup over the panel changes nothing.)
    if let Some(p) = ctx.input(|i| if i.pointer.any_pressed() { i.pointer.press_origin() } else { None })
        && ctx.layer_id_at(p) == Some(ui.layer_id())
    {
        if block_rects.iter().any(|r| r.contains(p)) {
            app.ui.timeline.keys_focus = true;
        } else if v.rect.contains(p) && !on_point {
            app.ui.timeline.keys_focus = false;
        }
    }
    // Hollistic: a selected volume point keeps the focus without any lane open (Delete removes the
    // point, not its clip).
    if placed.is_empty() && app.session.state.selected_keys.is_empty() {
        app.ui.timeline.keys_focus = false;
    }
    ctx.data_mut(|d| d.insert_temp(state_id(), ls));
}

fn begin_drag(ctx: &egui::Context, ls: &mut LaneState, anchor: f64) {
    if let Some(p) = ctx.input(|i| i.pointer.press_origin()) {
        ls.drag = Some(KeyDrag { origin_x: p.x, anchor, applied: 0, merge: format!("edit-key-drag-{}", ctx.cumulative_frame_nr()) });
        ls.marquee = None;
    }
}

/// A key drag follows the pointer: the selected keys move by whole frames (`keys.move`, one undo
/// step), snapping while Snap is on and Shift is up.
#[allow(clippy::too_many_arguments)]
fn follow_drag(
    app: &mut EffectcraftApp,
    ctx: &egui::Context,
    v: &View<'_>,
    placed: &[Placed],
    ls: &mut LaneState,
    pps: f64,
    fd: f64,
    actions: &mut Vec<(String, Value)>,
) {
    let Some(mut kd) = ls.drag.clone() else { return };
    let (down, ptr, shift) = ctx.input(|i| (i.pointer.primary_down(), i.pointer.latest_pos(), i.modifiers.shift));
    let Some(ptr) = ptr.filter(|_| down) else {
        ls.drag = None;
        actions.push(("__endMerge".into(), json!({})));
        return;
    };
    let snap = (app.session.state.snapping && !shift).then(|| snap_candidates(app, v, placed));
    let total = key_ui::drag_frames(kd.anchor, kd.origin_x, ptr.x, pps, fd, snap.as_deref());
    if total != kd.applied {
        actions.push(("keys.move".into(), json!({"delta": (total - kd.applied) as f64 * fd, "merge": kd.merge})));
        kd.applied = total;
    }
    ctx.set_cursor_icon(egui::CursorIcon::Grabbing);
    let at = Tick::from_seconds_f64(kd.anchor + kd.applied as f64 * fd);
    app.ui.status = format!("{} {}   {:+} f", crate::i18n::tr("Keyframe at"), timecode(&app.session, v.comp, at), kd.applied);
    ls.drag = Some(kd);
}

/// What a key drag snaps to (comp seconds): the playhead, the start, the work area, markers,
/// every clip's ends and the keys the lanes show that are not moving.
fn snap_candidates(app: &EffectcraftApp, v: &View<'_>, placed: &[Placed]) -> Vec<f64> {
    let comp = v.comp;
    let mut c = vec![0.0, v.time.seconds(), comp.work_area.0.seconds(), comp.work_area.1.seconds()];
    c.extend(comp.markers.iter().map(|m| m.time.seconds()));
    for l in &comp.layers {
        c.push(l.in_point.seconds());
        c.push(l.out_point.seconds());
    }
    let sel = &app.session.state.selected_keys;
    for pl in placed {
        let Some(l) = comp.layer(pl.block.layer) else { continue };
        for row in &pl.block.props {
            let Some(pr) = l.props.find(row.uid) else { continue };
            for k in &pr.keys {
                if !sel.iter().any(|s| s.layer == l.id && s.prop == row.uid && s.time == k.time) {
                    c.push(l.comp_time(k.time).seconds());
                }
            }
        }
    }
    c
}

/// The selection box: drawn while the button is down, it selects the keys it touches on release
/// (Shift or Ctrl adds them to the selection).
fn marquee(app: &mut EffectcraftApp, ctx: &egui::Context, t: &Tokens, clip: Rect, hits: &[KeyHit], ls: &mut LaneState, actions: &mut Vec<(String, Value)>) {
    let Some(origin) = ls.marquee else { return };
    let (down, ptr, mods) = ctx.input(|i| (i.pointer.primary_down(), i.pointer.latest_pos(), i.modifiers));
    let Some(ptr) = ptr else {
        ls.marquee = None;
        return;
    };
    let r = Rect::from_two_pos(origin, ptr);
    if down {
        key_ui::paint_marquee(
            &ctx.layer_painter(egui::LayerId::new(egui::Order::Foreground, egui::Id::unique("edit-keys-marquee"))).with_clip_rect(clip),
            t,
            r,
        );
        app.auto.add("edit.keys.marquee", r.intersect(clip), "Selection box");
        return;
    }
    ls.marquee = None;
    let keys: Vec<Value> = hits.iter().filter(|h| h.glyph.intersects(r)).flat_map(|h| h.keys.iter().cloned()).collect();
    let add = mods.shift || mods.command;
    if keys.is_empty() && !add {
        actions.push(("keys.select".into(), json!({"keys": []})));
    } else if !keys.is_empty() {
        actions.push(("keys.select".into(), json!({"keys": keys, "add": add, "selectProperties": true})));
    }
}

/// The properties the open keyframe lanes show, as `{layer, prop}` (what J / K and Select All
/// Keyframes act on; the layer timeline's revealed properties before).
pub fn lane_props(app: &EffectcraftApp, comp: &Comp) -> Vec<Value> {
    let mut out = vec![];
    for id in app.session.state.selected_layers.iter().filter(|id| app.ui.timeline.key_lanes.contains(&id.0)).take(MAX_BLOCKS) {
        let Some(l) = comp.layer(*id) else { continue };
        out.extend(animated_props(l).into_iter().map(|r| json!({"layer": id.0, "prop": r.uid})));
    }
    out
}

/// Whether the selected properties are only what the lane's key clicks left
/// selected (`keys.select` with `selectProperties`): the lane was clicked last, the Timeline has
/// focus, no key is selected any more and every selected property is a plain animated one (not a
/// group, an effect or Time Remap). Delete then removes the clips as clips (`clip.delete`), not as
/// layers (`edit.clear`, which leaves their linked parts and doesn't ripple).
pub(super) fn only_lane_props(app: &EffectcraftApp) -> bool {
    let st = &app.session.state;
    let Some(comp) = app.session.active_comp() else { return false };
    app.ui.timeline.keys_focus
        && app.ui.focused == crate::dock::PanelKind::Timeline
        && st.selected_keys.is_empty()
        && st.selected_props.iter().all(|(lid, uid)| comp.layer(*lid).and_then(|l| l.props.find(*uid)).is_some_and(|p| p.match_id != "timeRemap"))
}

/// Whether the keyframe lane has the keys now: it was clicked last, the Timeline has focus and
/// keys are selected (`reroute` leaves Ctrl+C / X / V, Delete and Alt+Left / Right to them).
pub fn has_keys(app: &EffectcraftApp) -> bool {
    app.ui.timeline.keys_focus && app.ui.focused == crate::dock::PanelKind::Timeline && !app.session.state.selected_keys.is_empty()
}

#[cfg(test)]
mod tests {
    use super::*;
    use effectcraft_engine::Session;

    /// The animated properties are listed in tree order, under their top group, or the effect
    /// under "Effects".
    #[test]
    fn animated_props_are_grouped_by_top_group_or_effect() {
        let mut s = Session::default();
        s.execute("project.setup", json!({"name": "K", "width": 320, "height": 180, "frameRate": 30, "duration": 4, "kind": "sequence"})).unwrap();
        let a = s.execute("clip.addLayer", json!({"kind": "solid", "color": "#ff0000", "lane": 0, "time": 0.0, "duration": 4.0})).unwrap()["layer"]
            .as_u64()
            .unwrap();
        s.execute("effect.apply", json!({"layers": [a], "effect": "ec.blur.gaussian"})).unwrap();
        for (path, v) in [("transform/opacity", json!(0)), ("effects/#1/blurriness", json!(5))] {
            s.execute("prop.addKey", json!({"layer": a, "path": path, "time": 0.0, "value": v})).unwrap();
        }
        let l = s.active_comp().unwrap().layer(LayerId(a)).unwrap().clone();
        let rows: Vec<(String, String)> = animated_props(&l).into_iter().map(|r| (r.group, r.name)).collect();
        assert_eq!(rows.len(), 2, "{rows:?}");
        for want in [("Transform", "Opacity"), ("Gaussian Blur", "Blurriness")] {
            assert!(rows.iter().any(|(g, n)| (g.as_str(), n.as_str()) == want), "{want:?} in {rows:?}");
        }
    }
}
