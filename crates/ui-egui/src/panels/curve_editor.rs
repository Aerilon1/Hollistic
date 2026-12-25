//! The keyframe ease editor: the Curves panel's Ease tab (`curves.rs`;
//! it was Window ▸ Curve Editor).
//!
//! A 0..1 canvas with the cubic-bezier of the selected keyframes' ease, two draggable handles
//! (Shift snaps; y may overshoot). The progress curve the selected pair really plays is drawn
//! behind the editable one (`curves.read`), so the preset and what's on the keys can be compared.
//! Dragging applies live (`curves.apply` with a `merge` key per gesture: one undo step per drag);
//! Apply / Revert for editing without the live preview.
//!
//! layout. The canvas fills the free space (no square lock). Under it one slim row: the
//! pair (or, for a few seconds, a new message), the curve as text (when it fits), Live, Apply,
//! Revert and the side column's show / hide toggle. The side column has two tabs, remembered for the session, with
//! Reverse / Mirror / Flip Y as icon buttons in their header: **Presets** (the default, below) and
//! **Advanced**: the `x1 y1 x2 y2` fields, scope (each pair / whole selection), the dimension, Read,
//! stretch to a duration, copy as `cubic-bezier()` / CSS `linear()` / GSAP `CustomEase`, the curve
//! text and Paste, `.flow` import / export, the Ease Presets ScriptUI library import, the tag filter
//! and Delete preset.
//!
//! Beside the canvas (panel wider than 1.3× its height, the canvas keeping 160 px) the column is
//! 240–280 px wide and Presets is a list: search and the favourites filter, the Favourites and
//! Recently used sections, the groups, and "Save current curve as preset…" at the foot. Under the
//! canvas (the usual docked size; the canvas keeps at least 55% of the height, less in a short
//! panel so the column keeps a row of presets) Presets is a dense grid of tiles, 128 px and
//! up, in whole rows: the search, the favourites filter, a group list ("All groups / User / CSS /
//! …", `curveEditor.group`) and a "+" for the save form sit in the tab header (in a narrow column
//! the search row is under it, the "+" at its end); the favourites (★)
//! and recent picks (clock) lead the grid, and every preset of the filter follows.
//!
//! Keys 1–9 apply the first nine presets of the current search (the numbered rows of the open
//! groups; in the grid, the numbered tiles: the favourite and recent tiles are extra copies and
//! not numbered, so the numbers never move) on either tab, and with the side column hidden: the
//! list is worked out whether it is drawn or not.
//!
//! Automation: every `curveEditor.*` id resolves whichever tab is shown. An id whose control is
//! not drawn is registered on what reveals it, its label ending "(hidden: …)": a control of the
//! other tab on that tab's button (`curveEditor.tab.presets` / `curveEditor.tab.advanced`), the
//! save form's fields on what opens it (`curveEditor.saveOpen`), the group list's entries
//! (`curveEditor.group.All`, `curveEditor.group.<name>`) on the closed list, and with the side
//! column hidden everything in it on the toggle (`curveEditor.side`). So a click on such an id
//! reveals it, and the same click again reaches the control.
//!
//! The vertical range is fixed while a handle is dragged (the one shown when the drag started) and
//! only grows, following the handle, while it is dragged outside; after the drag that range stays
//! while the curve fits in it (a curve from elsewhere, such as an undo, shows on its own range).
//! It always includes −0.25..1.25, so common overshoot never rescales.
//!
//! Every change runs a `curves.*` command; `keyframe::curve` is only used to draw and to parse
//! pasted text. The Graph Editor and Effect Controls link here ([`open_pair_actions`],
//! [`effect_thumb`], [`shade_pairs`]).

use effectcraft_engine::KeyRef;
use effectcraft_engine::project::{Layer, Property};
use effectcraft_engine::time::Tick;
use effectcraft_keyframe::Value as KV;
use effectcraft_keyframe::curve::{self, Bezier};
use egui::{Align2, Color32, Pos2, Rect, RichText, Sense, Stroke, StrokeKind, pos2, vec2};
use serde_json::{Value, json};

use crate::EffectcraftApp;
use crate::dock::PanelKind;
use crate::theme::Tokens;

/// Handles beyond these y are not offered (the engine refuses much further out).
const Y_MIN: f64 = -3.0;
const Y_MAX: f64 = 4.0;
/// Shift snaps handles to this grid.
const SNAP: f64 = 0.05;
const HANDLE_COLORS: [Color32; 2] = [Color32::from_rgb(0x4f, 0xa8, 0xff), Color32::from_rgb(0xff, 0x8a, 0x4f)];
const DIM_COLORS: [Color32; 4] =
    [Color32::from_rgb(0xe0, 0x55, 0x55), Color32::from_rgb(0x5c, 0xc8, 0x5c), Color32::from_rgb(0x50, 0x8c, 0xf0), Color32::from_rgb(0xe8, 0xc8, 0x40)];
/// The text last copied by the panel (for tests and automation).
pub const COPIED_ID: &str = "curve-editor-copied";

/// A picked Bounce / Elastic preset: no single bezier, so the canvas previews its samples.
#[derive(Clone)]
struct Func {
    id: String,
    samples: Vec<[f64; 2]>,
}

#[derive(Clone)]
struct St {
    /// (composition, project revision, selection) of the last read.
    key: Option<(u64, u64, u64)>,
    sel: u64,
    /// The last `curves.read` (Null when there is no pair).
    read: Value,
    /// The curve being edited.
    bezier: Bezier,
    /// Edited but not applied yet (live preview off).
    dirty: bool,
    live: bool,
    whole: bool,
    /// `Some(d)`: only that dimension of a multi-dimensional property.
    dim: Option<usize>,
    func: Option<Func>,
    /// The merge key of the drag or field edit in progress.
    gesture: Option<String>,
    gestures: u64,
    /// The y range shown when the handle drag in progress started (handles map to values on it).
    frozen: Option<(f64, f64)>,
    /// The range a drag left, kept while the curve fits in it (no jump on release).
    view: Option<(f64, f64)>,
    /// From the pointer to the dragged handle's centre when it was grabbed.
    grab: egui::Vec2,
    /// The handle or field of the open gesture is dragged or has the keyboard this frame
    /// (else the gesture ends: its field may have gone with the other tab).
    busy: bool,
    /// The side column's tab, whether it is hidden, the preset groups opened or closed
    /// against their default, the presets picked lately (names, newest first) and the save form.
    tab: Tab,
    side_hidden: bool,
    toggled_groups: Vec<String>,
    recent: Vec<String>,
    /// The recent picks the grid leads with: they catch up with `recent` once the pointer is off
    /// the tiles, so a click doesn't shift the grid under it.
    recent_shown: Vec<String>,
    /// The tile grid's area last frame.
    tiles_rect: Option<Rect>,
    save_open: bool,
    /// The save form just opened: its name field takes the keyboard once drawn.
    save_focus: bool,
    /// The tile grid's group filter (`None`: all groups).
    group: Option<String>,
    /// The message last seen and since when (the slim row shows a new one for a few seconds).
    note_seen: String,
    note_since: f64,
    /// The project when the selection was read: Revert undoes the `Apply Curve` steps back to
    /// it. (Not the undo depth: with the history full an apply drops the oldest step and the
    /// depth stays the same.)
    baseline: Option<std::sync::Arc<effectcraft_engine::project::Project>>,
    presets: Vec<Value>,
    presets_rev: u64,
    presets_loaded: Option<u64>,
    search: String,
    tag: Option<String>,
    favourites: bool,
    selected_preset: Option<String>,
    text: String,
    /// The curve text was typed in and not applied yet: it stays, and Paste applies it.
    text_typed: bool,
    stretch: f64,
    stretch_frames: bool,
    save_name: String,
    save_tags: String,
    note: String,
}

impl Default for St {
    fn default() -> Self {
        St {
            key: None,
            sel: 0,
            read: Value::Null,
            bezier: curve::LINEAR,
            dirty: false,
            live: true,
            whole: false,
            dim: None,
            func: None,
            gesture: None,
            gestures: 0,
            frozen: None,
            view: None,
            grab: egui::Vec2::ZERO,
            busy: false,
            tab: Tab::Presets,
            side_hidden: false,
            toggled_groups: vec![],
            recent: vec![],
            recent_shown: vec![],
            tiles_rect: None,
            save_open: false,
            save_focus: false,
            group: None,
            note_seen: String::new(),
            note_since: 0.0,
            baseline: None,
            presets: vec![],
            presets_rev: 0,
            presets_loaded: None,
            search: String::new(),
            tag: None,
            favourites: false,
            selected_preset: None,
            text: String::new(),
            text_typed: false,
            stretch: 1.0,
            stretch_frames: false,
            save_name: String::new(),
            save_tags: String::new(),
            note: String::new(),
        }
    }
}

impl St {
    fn begin(&mut self, ctx: &egui::Context) {
        if self.gesture.is_none() {
            self.gestures += 1;
            self.gesture = Some(format!("curve-{}-{}", ctx.cumulative_frame_nr(), self.gestures));
        }
    }
    /// End the drag: the next change is a new undo step.
    fn end(&mut self, app: &mut EffectcraftApp) {
        if self.gesture.take().is_some() {
            app.session.history.merge_key = None;
        }
        // Keep the range the drag showed (it is cleared by a new curve or selection, or a
        // curve changed elsewhere such as an undo).
        if self.frozen.is_some() {
            self.view = Some(y_range(self));
            self.frozen = None;
        }
    }
    fn has_pair(&self) -> bool {
        !self.read.is_null()
    }
    /// A message; the slim row shows it anew even when it is the last one again.
    fn say(&mut self, note: impl Into<String>) {
        self.note = note.into();
        self.note_seen.clear();
    }
}

fn state_id() -> egui::Id {
    egui::Id::unique("curve-editor")
}

/// The identity of the active comp's key selection, whatever order its keys are listed in
/// (applying a curve lists a property's keys again in time order).
fn sel_hash(app: &EffectcraftApp) -> u64 {
    let sel: &[KeyRef] = &app.session.state.selected_keys;
    let mut keys: Vec<[u64; 3]> = sel.iter().map(|k| [k.layer.0, k.prop, k.time.0 as u64]).collect();
    keys.sort_unstable();
    let comp = app.session.active_comp_id().map_or(u64::MAX, |c| c.0);
    keys.iter().fold(0xcbf2_9ce4_8422_2325u64 ^ comp, |h, k| k.iter().fold(h, |h, v| (h ^ v).wrapping_mul(0x0100_0000_01b3)))
}

fn run(app: &mut EffectcraftApp, ctx: &egui::Context, id: &str, p: Value) -> Option<Value> {
    match crate::menus::invoke(app, ctx, id, p) {
        Ok(v) => Some(v),
        Err(e) => {
            app.ui.status = e;
            None
        }
    }
}

fn bezier_of(v: &Value) -> Option<Bezier> {
    let a = v.as_array()?;
    let n = |i: usize| a.get(i).and_then(Value::as_f64);
    (a.len() == 4).then(|| [n(0), n(1), n(2), n(3)]).and_then(|b| Some([b[0]?, b[1]?, b[2]?, b[3]?]))
}

fn clean(b: Bezier) -> Bezier {
    [b[0].clamp(0.0, 1.0), b[1].clamp(Y_MIN, Y_MAX), b[2].clamp(0.0, 1.0), b[3].clamp(Y_MIN, Y_MAX)]
}

// ---------------------------------------------------------------- state upkeep

/// The bezier a read reports for dimension `d` (`None`: the pair's main one).
fn read_bezier(read: &Value, dim: Option<usize>) -> Option<Bezier> {
    match dim {
        Some(d) => read["perDim"].get(d).and_then(|p| bezier_of(&p["bezier"])),
        None => bezier_of(&read["bezier"]),
    }
}

fn reload(app: &mut EffectcraftApp, st: &mut St) {
    st.read = app.session.execute("curves.read", json!({"samples": 64})).unwrap_or(Value::Null);
    if st.dim.is_some_and(|d| d >= st.read["dims"].as_u64().unwrap_or(1) as usize || st.read["dims"].as_u64().unwrap_or(1) < 2) {
        st.dim = None;
    }
    st.func = None;
    if !st.dirty && st.has_pair() {
        let b = read_bezier(&st.read, st.dim).unwrap_or(curve::LINEAR);
        // A curve changed elsewhere (an undo, a script) shows on its own range, not on the
        // one a drag left (the keys a drag eased read back as the curve dragged: that range stays).
        if b.iter().zip(st.bezier).any(|(x, y)| (x - y).abs() > 1e-4) {
            st.view = None;
        }
        st.bezier = b;
    }
}

fn refresh(app: &mut EffectcraftApp, st: &mut St) {
    let Some(cid) = app.session.active_comp_id() else {
        st.read = Value::Null;
        st.key = None;
        return;
    };
    let sel = sel_hash(app);
    let key = (cid.0, app.session.revision, sel);
    if st.gesture.is_none() && st.key != Some(key) {
        if st.sel != sel || st.key.is_none() {
            // Revert's baseline: a new selection only (Read, the dimension buttons and the
            // panel's own Bounce also re-read; Revert still undoes back to the selection's state).
            if st.sel != sel || st.baseline.is_none() {
                st.baseline = Some(app.session.project.clone());
            }
            st.dirty = false;
            st.sel = sel;
            st.view = None;
            // The library may have changed from a script or the control channel.
            st.presets_loaded = None;
        }
        reload(app, st);
        st.key = Some(key);
    }
    if st.presets_loaded != Some(st.presets_rev) {
        st.presets = app.session.execute("curves.presets", json!({})).ok().and_then(|v| v["presets"].as_array().cloned()).unwrap_or_default();
        st.presets_loaded = Some(st.presets_rev);
    }
}

/// Apply the working curve (or the picked Bounce / Elastic) to the selected keys.
fn apply(app: &mut EffectcraftApp, ctx: &egui::Context, st: &mut St, live_step: bool) -> bool {
    let mut p = json!({"scope": if st.whole { "whole" } else { "pairs" }});
    match &st.func {
        Some(f) => {
            p["preset"] = json!(f.id);
            p["scope"] = json!("whole");
        }
        None => p["bezier"] = json!(st.bezier),
    }
    if let Some(d) = st.dim {
        p["dims"] = json!([d]);
    }
    if live_step && let Some(g) = &st.gesture {
        p["merge"] = json!(g);
    }
    // (The same message again still shows anew on the slim row; not for each step of a drag.)
    if !live_step {
        st.note_seen.clear();
    }
    match run(app, ctx, "curves.apply", p) {
        Some(v) => {
            st.dirty = false;
            // A whole-selection apply retimes keys and Bounce inserts some: the selection moved
            // with them, which is still the selection this panel read (Revert keeps its baseline).
            st.sel = sel_hash(app);
            let n = v["segments"].as_u64().unwrap_or(0);
            st.note = if v["approximate"] == true {
                format!("Applied: {n} segments, {} keyframes inserted (approximate)", v["inserted"].as_u64().unwrap_or(0))
            } else {
                format!("Applied to {n} segment{}", if n == 1 { "" } else { "s" })
            };
            true
        }
        None => {
            st.note = app.ui.status.clone();
            false
        }
    }
}

/// The working curve changed by an edit: preview it on the keys when live.
fn changed(app: &mut EffectcraftApp, ctx: &egui::Context, st: &mut St, stepwise: bool) {
    st.dirty = true;
    st.func = None;
    if st.live && st.has_pair() {
        apply(app, ctx, st, stepwise);
    }
}

fn set_curve(app: &mut EffectcraftApp, ctx: &egui::Context, st: &mut St, b: Bezier) {
    st.bezier = clean(b);
    st.view = None;
    // The field shows the curve again (a typed one is applied or replaced).
    st.text_typed = false;
    changed(app, ctx, st, false);
}

// ---------------------------------------------------------------- the panel

/// The side column's tabs.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Tab {
    Presets,
    Advanced,
}

impl Tab {
    fn id(self) -> &'static str {
        match self {
            Tab::Presets => "presets",
            Tab::Advanced => "advanced",
        }
    }
    fn name(self) -> &'static str {
        match self {
            Tab::Presets => "Presets",
            Tab::Advanced => "Advanced",
        }
    }
}

/// The slim row under the canvas.
const ROW_H: f32 = 24.0;
/// The canvas's margins around the 0..1 square (room for the 0 and 1 marks and the handles).
const PAD: egui::Vec2 = vec2(14.0, 8.0);

/// Where the parts go: the canvas, the slim row under it and the side column (`None`: hidden).
struct Layout {
    graph: Rect,
    row: Rect,
    side: Option<Rect>,
    /// The side column is (or would be) beside the canvas, not under it.
    beside: bool,
}

/// The canvas's least width beside the side column, and the column's least height under it.
const MIN_GRAPH_W: f32 = 160.0;
const MIN_SIDE_H: f32 = 90.0;

/// The canvas fills what the side column leaves. The column is 240–280 px wide beside the
/// canvas when the panel is wider than 1.3× its height (and the canvas keeps 160 px), else under
/// it; the canvas keeps at least 55% of the panel's height there, less in a short panel so the
/// column keeps a row of presets (`area` is the panel less its 8 px margin).
fn layout(area: Rect, side: bool) -> Layout {
    let w = (area.width() * 0.25).clamp(240.0, 280.0);
    // (A narrow panel used to put the column beside a sliver of canvas, and past the panel's edge.)
    let beside = area.width() > 1.3 * area.height() && area.width() - w - 12.0 >= MIN_GRAPH_W;
    let split = |r: Rect| {
        let row = Rect::from_min_max(pos2(r.min.x, r.max.y - ROW_H), r.max);
        (Rect::from_min_max(r.min, pos2(r.max.x, (row.min.y - 2.0).max(r.min.y))), row)
    };
    if side && beside {
        let (graph, row) = split(Rect::from_min_max(area.min, pos2(area.max.x - w - 12.0, area.max.y)));
        return Layout { graph, row, side: Some(Rect::from_min_max(pos2(area.max.x - w, area.min.y), area.max)), beside };
    }
    if side {
        // (+4: the panel's frame is a little taller than the rect it draws in.)
        let min = (area.height() + 16.0) * 0.55 + 2.0 * PAD.y + 4.0;
        let graph_h = min.max(area.height() - ROW_H - 8.0 - 360.0).min(area.height() - ROW_H - 2.0 - 8.0 - MIN_SIDE_H);
        // Too short to hold both: as if hidden (the toggle still reveals its ids).
        if graph_h >= 80.0 {
            let (graph, row) = split(Rect::from_min_size(area.min, vec2(area.width(), graph_h + 2.0 + ROW_H)));
            let below = Rect::from_min_max(pos2(area.min.x, row.max.y + 8.0), area.max);
            return Layout { graph, row, side: Some(below), beside };
        }
    }
    let (graph, row) = split(area);
    Layout { graph, row, side: None, beside }
}

pub fn show(app: &mut EffectcraftApp, ui: &mut egui::Ui, rect: Rect) {
    let ctx = ui.ctx().clone();
    let mut st: St = ctx.data(|d| d.get_temp(state_id())).unwrap_or_default();
    refresh(app, &mut st);
    st.busy = false;
    let over_tiles = st.tiles_rect.is_some_and(|r| ui.input(|i| i.pointer.hover_pos().is_some_and(|p| r.contains(p))));
    if !over_tiles {
        st.recent_shown.clone_from(&st.recent);
    }
    st.tiles_rect = None;
    let area = rect.shrink(8.0);
    let lay = layout(area, !st.side_hidden);
    canvas(app, ui, &ctx, &mut st, lay.graph);
    let toggle = slim_row(app, ui, &ctx, &mut st, lay.row, lay.beside, lay.side.is_some());
    // Under the canvas the presets are a tile grid; beside it, a list by group.
    let grid = !lay.beside;
    let mut pick: Option<Value> = None;
    match lay.side {
        Some(side) => side_column(app, ui, &ctx, &mut st, side, grid, &mut pick),
        None => {
            let list = listing(&st, grid);
            let ids = header_ids().into_iter().chain(presets_ids(&st, &list)).chain(advanced_ids(&st));
            for (id, text) in ids {
                proxy(app, &id, toggle, &text, "hidden: click to show the side column");
            }
        }
    }
    // Keys 1–9: the first nine presets of the current search, whichever tab is shown.
    if pick.is_none() && app.ui.focused == PanelKind::CurveEditor && app.dialog.is_none() && !ctx.egui_wants_keyboard_input() {
        let keys = [
            egui::Key::Num1,
            egui::Key::Num2,
            egui::Key::Num3,
            egui::Key::Num4,
            egui::Key::Num5,
            egui::Key::Num6,
            egui::Key::Num7,
            egui::Key::Num8,
            egui::Key::Num9,
        ];
        if let Some(i) = keys.iter().position(|k| ctx.input(|i| i.key_pressed(*k) && !i.modifiers.any())) {
            pick = listing(&st, grid).shown.get(i).cloned();
        }
        // Ctrl+C / Ctrl+V copy and paste the curve (the global handler leaves them to this panel);
        // with Shift or Alt they stay the global shortcuts (Ctrl+Shift+C: Pre-compose).
        let plain = ctx.input(|i| !i.modifiers.shift && !i.modifiers.alt);
        for ev in ctx.input(|i| i.events.clone()).into_iter().filter(|_| plain) {
            match ev {
                egui::Event::Copy => copy(app, &ctx, &mut st, "cubicBezier"),
                egui::Event::Paste(text) => paste(app, &ctx, &mut st, &text),
                _ => {}
            }
        }
    }
    if let Some(p) = pick {
        choose(app, &ctx, &mut st, &p);
    }
    // A gesture whose handle or field is no longer in use ends (a field's edit used to end
    // only when it lost the keyboard: shown on the other tab, or with the column hidden, it never
    // did, and the panel stopped following the keys).
    if st.gesture.is_some() && !st.busy {
        st.end(app);
    }
    ctx.data_mut(|d| d.insert_temp(state_id(), st));
}

fn label(ui: &mut egui::Ui, t: &Tokens, text: &str) {
    ui.label(RichText::new(text).size(11.0).color(t.text_dim));
}

/// A small heading of the Advanced tab.
fn section(ui: &mut egui::Ui, t: &Tokens, text: &str) {
    ui.add_space(6.0);
    ui.label(RichText::new(text).size(10.5).strong().color(t.text_faint));
}

fn reg(app: &mut EffectcraftApp, id: &str, r: &egui::Response, text: &str) {
    app.auto.add(&format!("curveEditor.{id}"), r.rect, text);
}

/// An id whose control isn't drawn, on what reveals it (see the module doc).
fn proxy(app: &mut EffectcraftApp, id: &str, at: Rect, text: &str, how: &str) {
    app.auto.add(&format!("curveEditor.{id}"), at, &format!("{text} ({how})"));
}

/// The pair, the curve as text, Live / Apply / Revert and the side column toggle, whose rect is
/// returned.
fn slim_row(app: &mut EffectcraftApp, ui: &mut egui::Ui, ctx: &egui::Context, st: &mut St, row: Rect, beside: bool, side_shown: bool) -> Rect {
    let t = app.tokens;
    let mut rui = ui.new_child(egui::UiBuilder::new().max_rect(row).layout(egui::Layout::right_to_left(egui::Align::Center)));
    // (A very narrow panel cuts the row at its edge, not past it into the next panel.)
    rui.set_clip_rect(row.intersect(ui.clip_rect()));
    rui.spacing_mut().item_spacing.x = 6.0;
    let (toggle, resp) = rui.allocate_exact_size(vec2(22.0, 22.0), Sense::click());
    side_icon(&rui, toggle, beside, side_shown, if resp.hovered() { t.icon_active } else { t.icon }, if resp.hovered() { Some(t.hover) } else { None });
    let tip = if side_shown { "Hide the presets and settings (the graph takes the whole panel)" } else { "Show the presets and settings" };
    app.auto.add("curveEditor.side", toggle, if side_shown { "Hide the side column" } else { "Show the side column" });
    crate::a11y::disclosure(&resp, crate::i18n::tr("Presets and settings"), side_shown);
    if resp.on_hover_text(tip).clicked() {
        st.side_hidden = side_shown;
    }
    let can_revert = st.dirty || reverting(app, st);
    let r = rui.add_enabled(can_revert, egui::Button::new("Revert")).on_hover_text("Undo the curve changes made since this selection was read");
    reg(app, "revert", &r, "Revert");
    if r.clicked() {
        while reverting(app, st) {
            if !app.session.undo() {
                break;
            }
        }
        st.end(app);
        st.dirty = false;
        st.key = None;
        st.view = None;
    }
    let r = rui.add_enabled(st.has_pair(), egui::Button::new("Apply")).on_hover_text("Apply the curve to the selected keyframes");
    reg(app, "apply", &r, "Apply");
    if r.clicked() {
        apply(app, ctx, st, false);
    }
    let r = rui.checkbox(&mut st.live, "Live").on_hover_text("Preview every drag on the keyframes (one undo step per drag)");
    reg(app, "live", &r, "Live");
    // The curve, compact (Advanced has the fields and every copy format).
    let text = match &st.func {
        Some(_) => st.selected_preset.clone().unwrap_or_else(|| "Bounce / Elastic".into()),
        None => {
            let b = st.bezier;
            format!("{:.2}, {:.2}, {:.2}, {:.2}", b[0], b[1], b[2], b[3])
        }
    };
    // (Only when it fits: the buttons come first.)
    if rui.available_width() >= rui.painter().layout_no_wrap(text.clone(), egui::FontId::monospace(11.5), t.text_dim).size().x + 40.0 {
        rui.add_space(4.0);
        rui.label(RichText::new(text).size(11.5).monospace().color(t.text_dim));
    }
    // The pair, cut short to what's left.
    let left = Rect::from_min_max(row.min, pos2((rui.min_rect().min.x - 10.0).max(row.min.x), row.max.y));
    let line = if st.has_pair() {
        let r = &st.read;
        let n = r["pairs"].as_u64().unwrap_or(0);
        let hold = r["outInterp"] == "hold";
        format!(
            "{}  {:.2}s – {:.2}s{}{}",
            r["name"].as_str().unwrap_or("Property"),
            r["time"].as_f64().unwrap_or(0.0),
            r["endTime"].as_f64().unwrap_or(0.0),
            if n > 1 { format!("  ·  {n} pairs") } else { String::new() },
            if hold { "  ·  Hold (no ease)" } else { "" }
        )
    } else {
        "Select two neighbouring keyframes to edit their ease".to_string()
    };
    // A new message shows here for a few seconds when the side column has no line in view for it
    // (under the canvas, hidden, or the Advanced tab, whose foot may be scrolled away); it stays
    // on hover.
    let now = ctx.input(|i| i.time);
    if st.note != st.note_seen {
        st.note_seen = st.note.clone();
        st.note_since = now;
    }
    let here = !(side_shown && beside && st.tab == Tab::Presets) && !st.note.is_empty();
    let fresh = here && now - st.note_since < 4.0;
    if fresh {
        ctx.request_repaint_after(std::time::Duration::from_secs_f64((4.0 - (now - st.note_since)).max(0.05)));
    }
    let (line, color) = if fresh { (st.note.clone(), t.accent) } else { (line, if st.has_pair() { t.text } else { t.text_dim }) };
    let mut lui = ui.new_child(egui::UiBuilder::new().max_rect(left).layout(egui::Layout::left_to_right(egui::Align::Center)));
    let r = lui.add(egui::Label::new(RichText::new(line).size(11.5).color(color)).truncate());
    if here {
        let _ = r.on_hover_text(&st.note);
    }
    app.auto.add("curveEditor.status", left, "Selected pair");
    toggle
}

/// The side column toggle: a panel outline with the column's part (right, or bottom) filled while
/// it is shown.
fn side_icon(ui: &egui::Ui, r: Rect, beside: bool, shown: bool, color: Color32, bg: Option<Color32>) {
    let p = ui.painter();
    if let Some(bg) = bg {
        p.rect_filled(r, 3.0, bg);
    }
    let b = Rect::from_center_size(r.center(), vec2(14.0, 11.0));
    p.rect_stroke(b, 1.5, Stroke::new(1.2, color), StrokeKind::Inside);
    let part = if beside { Rect::from_min_max(pos2(b.max.x - 5.0, b.min.y), b.max) } else { Rect::from_min_max(pos2(b.min.x, b.max.y - 4.0), b.max) };
    if shown {
        p.rect_filled(part, 1.0, color);
    } else if beside {
        p.line_segment([pos2(part.min.x, b.min.y), pos2(part.min.x, b.max.y)], Stroke::new(1.0, color));
    } else {
        p.line_segment([pos2(b.min.x, part.min.y), pos2(b.max.x, part.min.y)], Stroke::new(1.0, color));
    }
}

/// Revert has a step to undo: the project isn't the one read with the selection and the last
/// step is a curve applied since.
fn reverting(app: &EffectcraftApp, st: &St) -> bool {
    let Some(base) = &st.baseline else { return false };
    let h = &app.session.history;
    !std::sync::Arc::ptr_eq(&app.session.project, base)
        && h.undo.last().is_some_and(|(l, _)| l == "Apply Curve")
        && h.undo.iter().any(|(_, p)| std::sync::Arc::ptr_eq(p, base))
}

/// The lowest and highest y the canvas draws: 0..1, the working curve, the keys' progress and a
/// picked Bounce / Elastic.
fn extent(st: &St) -> (f64, f64) {
    let b = st.bezier;
    let (mut lo, mut hi) = (0.0f64, 1.0f64);
    let mut add = |y: f64| {
        lo = lo.min(y);
        hi = hi.max(y);
    };
    add(b[1]);
    add(b[3]);
    for p in curve::sample(b, 48) {
        add(p[1]);
    }
    if let Some(s) = st.read["samples"].as_array() {
        for y in s.iter().filter_map(|p| p.get(1).and_then(Value::as_f64)) {
            add(y);
        }
    }
    if let Some(f) = &st.func {
        for p in &f.samples {
            add(p[1]);
        }
    }
    (lo, hi)
}

/// The y range shown. at least −0.25..1.25, so common overshoot never rescales; while a
/// handle is dragged, the range of the drag's start, grown (smoothly, to the handle) only while a
/// handle is outside it; after a drag, its range while the curve still fits.
fn y_range(st: &St) -> (f64, f64) {
    if let Some((lo, hi)) = st.frozen {
        let b = st.bezier;
        return (lo.min(b[1]).min(b[3]), hi.max(b[1]).max(b[3]));
    }
    let (lo, hi) = extent(st);
    if let Some(v) = st.view
        && lo >= v.0
        && hi <= v.1
    {
        return v;
    }
    ((((lo - 0.05) / 0.25).floor() * 0.25).min(-0.25), (((hi + 0.05) / 0.25).ceil() * 0.25).max(1.25))
}

struct Map {
    rect: Rect,
    lo: f64,
    hi: f64,
}

impl Map {
    fn pt(&self, x: f64, y: f64) -> Pos2 {
        pos2(self.rect.min.x + x as f32 * self.rect.width(), self.rect.max.y - ((y - self.lo) / (self.hi - self.lo)) as f32 * self.rect.height())
    }
    fn inv(&self, p: Pos2) -> (f64, f64) {
        let x = ((p.x - self.rect.min.x) / self.rect.width()) as f64;
        let y = self.lo + ((self.rect.max.y - p.y) / self.rect.height()) as f64 * (self.hi - self.lo);
        (x, y)
    }
    fn line(&self, pts: &[[f64; 2]]) -> Vec<Pos2> {
        pts.iter().map(|p| self.pt(p[0], p[1])).collect()
    }
}

/// The canvas in `outer`, filling it.
fn canvas(app: &mut EffectcraftApp, ui: &mut egui::Ui, ctx: &egui::Context, st: &mut St, outer: Rect) {
    let t = app.tokens;
    let inner = Rect::from_min_size(outer.min + PAD, (outer.size() - 2.0 * PAD).max(vec2(60.0, 60.0)));
    // The handles first, where they were drawn; then the picture, with the range they leave.
    let (lo, hi) = y_range(st);
    let before = Map { rect: inner, lo, hi };
    let mut moved = false;
    let mut hot = [false; 2];
    if st.func.is_none() {
        for (i, hot) in hot.iter_mut().enumerate() {
            let hp = before.pt(st.bezier[2 * i], st.bezier[2 * i + 1]);
            let resp = ui.interact(Rect::from_center_size(hp, vec2(20.0, 20.0)), egui::Id::unique(("curve-editor-handle", i)), Sense::drag());
            // What the handle is and where it is (time, value of the ease).
            let (hx, hy) = (st.bezier[2 * i], st.bezier[2 * i + 1]);
            let label = format!("{} {}: {hx:.2}, {hy:.2}", crate::i18n::tr("Handle"), i + 1);
            crate::a11y::role_name(&resp, egui::accesskit::Role::Button, &label);
            *hot = resp.hovered() || resp.dragged();
            st.busy |= resp.dragged();
            if resp.drag_started() {
                st.begin(ctx);
                // The range shown now stays (it used to widen by 0.5 each side here and
                // rescale the plot under the pointer).
                st.frozen = Some((lo, hi));
                st.grab = resp.interact_pointer_pos().map_or(egui::Vec2::ZERO, |p| hp - p);
            }
            // (Only when the pointer moved: a press alone changes nothing, not even by rounding.)
            if resp.dragged()
                && resp.drag_delta() != egui::Vec2::ZERO
                && let Some(pos) = resp.interact_pointer_pos()
            {
                // The value under the pointer on the drag's start range, not the range drawn: that
                // one grows while the handle is outside, and mapping on it would run away.
                let (flo, fhi) = st.frozen.unwrap_or((lo, hi));
                let (mut x, mut y) = Map { rect: inner, lo: flo, hi: fhi }.inv(pos + st.grab);
                if ui.input(|i| i.modifiers.shift) {
                    x = (x / SNAP).round() * SNAP;
                    y = (y / SNAP).round() * SNAP;
                }
                let (x, y) = (x.clamp(0.0, 1.0), y.clamp(Y_MIN, Y_MAX));
                if (st.bezier[2 * i] - x).abs() > 1e-9 || (st.bezier[2 * i + 1] - y).abs() > 1e-9 {
                    st.bezier[2 * i] = x;
                    st.bezier[2 * i + 1] = y;
                    moved = true;
                }
            }
            if resp.drag_stopped() {
                st.end(app);
            }
        }
    }
    if moved {
        changed(app, ctx, st, true);
    }
    let (lo, hi) = y_range(st);
    let map = Map { rect: inner, lo, hi };
    app.auto.add("curveEditor.canvas", inner, "Curve canvas");
    let p = ui.painter();
    p.rect_filled(inner, 2.0, t.field_bg);
    let clip = p.with_clip_rect(inner);
    // Grid.
    let grid = |strong: bool| Stroke::new(1.0, if strong { Color32::from_white_alpha(40) } else { Color32::from_white_alpha(14) });
    for k in 0..=4 {
        let x = k as f64 / 4.0;
        clip.line_segment([map.pt(x, lo), map.pt(x, hi)], grid(k == 0 || k == 4));
    }
    let mut y = (lo / 0.25).ceil() * 0.25;
    while y <= hi + 1e-9 {
        let strong = y.abs() < 1e-9 || (y - 1.0).abs() < 1e-9;
        clip.line_segment([map.pt(0.0, y), map.pt(1.0, y)], grid(strong));
        y += 0.25;
    }
    clip.line_segment([map.pt(0.0, 0.0), map.pt(1.0, 1.0)], Stroke::new(1.0, Color32::from_white_alpha(22)));
    p.text(map.pt(0.0, 0.0) + vec2(-3.0, 3.0), Align2::RIGHT_TOP, "0", Tokens::ui(9.0), t.text_faint);
    p.text(map.pt(1.0, 1.0) + vec2(3.0, -2.0), Align2::LEFT_BOTTOM, "1", Tokens::ui(9.0), t.text_faint);
    // What the keys play now: the pair's progress, and each dimension when they differ.
    if st.read["separated"] == true
        && let Some(per) = st.read["perDim"].as_array()
    {
        for (d, pd) in per.iter().enumerate() {
            if let Some(b) = bezier_of(&pd["bezier"]) {
                clip.add(egui::Shape::line(map.line(&curve::sample(b, 48)), Stroke::new(1.0, DIM_COLORS[d % 4].gamma_multiply(0.55))));
            }
        }
    }
    if let Some(s) = st.read["samples"].as_array() {
        let pts: Vec<[f64; 2]> = s.iter().filter_map(|p| Some([p.get(0)?.as_f64()?, p.get(1)?.as_f64()?])).collect();
        if pts.len() > 1 {
            clip.add(egui::Shape::line(map.line(&pts), Stroke::new(1.5, t.text_dim)));
        }
    }
    // The curve being edited (or the picked Bounce / Elastic).
    if let Some(f) = &st.func {
        clip.add(egui::Shape::line(map.line(&f.samples), Stroke::new(2.0, t.warning)));
        return;
    }
    clip.add(egui::Shape::line(map.line(&curve::sample(st.bezier, 64)), Stroke::new(2.5, t.accent)));
    // Handles.
    let b = st.bezier;
    let ends = [map.pt(0.0, 0.0), map.pt(1.0, 1.0)];
    for i in 0..2 {
        let hp = map.pt(b[2 * i], b[2 * i + 1]);
        p.line_segment([ends[i], hp], Stroke::new(1.0, HANDLE_COLORS[i].gamma_multiply(0.8)));
        p.rect_filled(Rect::from_center_size(ends[i], vec2(5.0, 5.0)), 0.0, t.text_dim);
    }
    for (i, hot) in hot.into_iter().enumerate() {
        let hp = map.pt(b[2 * i], b[2 * i + 1]);
        app.auto.add(&format!("curveEditor.handle{}", i + 1), Rect::from_center_size(hp, vec2(20.0, 20.0)), if i == 0 { "Handle 1" } else { "Handle 2" });
        let radius = if hot { 6.5 } else { 5.5 };
        p.circle_filled(hp, radius, HANDLE_COLORS[i]);
        p.circle_stroke(hp, radius, Stroke::new(1.0, Color32::from_black_alpha(160)));
    }
}

fn fields(app: &mut EffectcraftApp, ui: &mut egui::Ui, ctx: &egui::Context, st: &mut St) {
    let t = app.tokens;
    let mut edited = false;
    for pair in [[0, 1], [2, 3]] {
        ui.horizontal(|ui| {
            for i in pair {
                let name = ["x1", "y1", "x2", "y2"][i];
                label(ui, &t, name);
                let mut v = st.bezier[i];
                let range = if i % 2 == 0 { 0.0..=1.0 } else { Y_MIN..=Y_MAX };
                let r = ui.add(egui::DragValue::new(&mut v).range(range).speed(0.005).fixed_decimals(3));
                reg(app, name, &r, name);
                if r.changed() {
                    st.begin(ctx);
                    st.bezier[i] = v;
                    edited = true;
                }
                st.busy |= r.dragged() || r.has_focus();
                if r.drag_stopped() || r.lost_focus() {
                    st.end(app);
                }
            }
        });
    }
    if edited {
        st.view = None;
        changed(app, ctx, st, true);
    }
}

// ---------------------------------------------------------------- the side column

/// The ids of the tab header: (id, text).
fn header_ids() -> Vec<(String, String)> {
    [("tab.presets", "Presets tab"), ("tab.advanced", "Advanced tab"), ("reverse", "Reverse"), ("mirror", "Mirror"), ("flipY", "Flip Y")]
        .into_iter()
        .map(|(i, t)| (i.to_string(), t.to_string()))
        .collect()
}

/// The ids of the Advanced tab: (id, text). Kept in step with `advanced` (a test checks every id
/// drawn there resolves from the Presets tab too).
fn advanced_ids(st: &St) -> Vec<(String, String)> {
    let mut ids: Vec<(String, String)> = [
        ("x1", "x1"),
        ("y1", "y1"),
        ("x2", "x2"),
        ("y2", "y2"),
        ("scope.pairs", "Each pair"),
        ("scope.whole", "Whole selection"),
        ("read", "Read"),
        ("stretch", "Stretch duration"),
        ("stretch.seconds", "seconds"),
        ("stretch.frames", "frames"),
        ("stretchApply", "Stretch"),
        ("copyCubic", "cubic-bezier"),
        ("copyLinear", "linear()"),
        ("copyGsap", "GSAP"),
        ("text", "Curve text"),
        ("paste", "Paste"),
        ("importFlow", "Import .flow"),
        ("exportFlow", "Export .flow"),
        ("importScriptUi", "Import Ease Presets"),
        ("delete", "Delete preset"),
    ]
    .into_iter()
    .map(|(i, t)| (i.to_string(), t.to_string()))
    .collect();
    let dims = st.read["dims"].as_u64().unwrap_or(1) as usize;
    if dims > 1 {
        ids.push(("dim.all".into(), "All dimensions".into()));
        ids.extend((0..dims.min(4)).map(|d| (format!("dim.{d}"), "Dimension".to_string())));
    }
    let tags = tags_of(st);
    if !tags.is_empty() {
        ids.push(("tag.all".into(), "All tags".into()));
        ids.extend(tags.into_iter().map(|t| (format!("tag.{t}"), t)));
    }
    ids
}

/// The ids of the Presets tab: (id, text). Kept in step with `presets`.
fn presets_ids(st: &St, list: &Listing) -> Vec<(String, String)> {
    let mut ids: Vec<(String, String)> = vec![("search".into(), "Search presets".into()), ("favourites".into(), "Favourites".into())];
    if st.tag.is_some() {
        ids.push(("tag.clear".into(), "Clear the tag filter".into()));
    }
    let rows = |prefix: &str, ps: &[Value], ids: &mut Vec<(String, String)>| {
        for p in ps {
            let name = p["name"].as_str().unwrap_or("");
            ids.push((format!("{prefix}.{name}"), name.to_string()));
            if p["builtIn"] == false {
                ids.push((format!("{prefix}.{name}.star"), "Favourite".into()));
            }
        }
    };
    if list.grid {
        ids.push(("group".into(), "Preset group".into()));
        ids.push(("group.All".into(), "All groups".into()));
        ids.extend(list.group_names.iter().map(|g| (format!("group.{g}"), g.clone())));
        ids.push(("tiles".into(), "Preset tiles".into()));
        for (p, fav) in &list.pinned {
            rows(if *fav { "fav" } else { "recent" }, std::slice::from_ref(p), &mut ids);
        }
        rows("preset", &list.shown, &mut ids);
    } else {
        rows("fav", &list.favourites, &mut ids);
        rows("recent", &list.recent, &mut ids);
        for (g, open, ps) in &list.groups {
            ids.push((format!("group.{g}"), g.clone()));
            if *open {
                rows("preset", ps, &mut ids);
            }
        }
    }
    ids.push(("saveOpen".into(), "Save current curve as preset".into()));
    for (i, t) in [("saveName", "Preset name"), ("saveTags", "Preset tags"), ("save", "Save preset"), ("saveCancel", "Cancel")] {
        ids.push((i.into(), t.into()));
    }
    ids
}

/// The tags of the library, each once.
fn tags_of(st: &St) -> Vec<String> {
    let mut tags: Vec<String> = vec![];
    for p in &st.presets {
        for tag in p["tags"].as_array().into_iter().flatten().filter_map(Value::as_str) {
            if !tags.iter().any(|x| x.eq_ignore_ascii_case(tag)) {
                tags.push(tag.to_string());
            }
        }
    }
    tags
}

/// The tab header (tabs, then Reverse / Mirror / Flip Y) and the shown tab; the other tab's ids
/// on its button. `grid`: the column is under the canvas (the presets are tiles).
fn side_column(app: &mut EffectcraftApp, ui: &mut egui::Ui, ctx: &egui::Context, st: &mut St, side: Rect, grid: bool, pick: &mut Option<Value>) {
    let t = app.tokens;
    let head = Rect::from_min_size(side.min, vec2(side.width(), 24.0));
    let p = ui.painter().clone();
    p.line_segment([pos2(head.min.x, head.max.y), pos2(head.max.x, head.max.y)], Stroke::new(1.0, t.separator));
    let mut x = head.min.x;
    let mut tab_rects = [Rect::NOTHING; 2];
    for (k, tab) in [Tab::Presets, Tab::Advanced].into_iter().enumerate() {
        let w = p.layout_no_wrap(tab.name().into(), Tokens::ui(12.0), t.text).size().x + 18.0;
        let r = Rect::from_min_size(pos2(x, head.min.y), vec2(w, head.height()));
        x += w + 2.0;
        tab_rects[k] = r;
        let resp = ui.interact(r, egui::Id::unique(("curve-editor-tab", tab.id())), Sense::click());
        let on = st.tab == tab;
        if resp.hovered() && !on {
            p.rect_filled(r.shrink(1.0), 3.0, t.hover);
        }
        p.text(r.center(), Align2::CENTER_CENTER, tab.name(), Tokens::ui(12.0), if on { t.tab_text_active } else { t.tab_text });
        if on {
            p.rect_filled(Rect::from_min_max(pos2(r.min.x + 4.0, r.max.y - 2.0), pos2(r.max.x - 4.0, r.max.y)), 1.0, t.accent);
        }
        app.auto.add(&format!("curveEditor.tab.{}", tab.id()), r, &format!("{} tab", tab.name()));
        crate::a11y::tab(&resp, tab.name(), on);
        if resp.clicked() {
            st.tab = tab;
        }
    }
    // Reverse / Mirror / Flip Y, right-aligned.
    let transforms: [(&str, &str, &str, fn(Bezier) -> Bezier); 3] = [
        ("reverse", "Reverse", "Reverse: play the curve backwards (ease in becomes ease out)", curve::reverse),
        ("mirror", "Mirror", "Mirror the curve left to right", curve::mirror),
        ("flipY", "Flip Y", "Flip the curve upside down", curve::flip_y),
    ];
    let mut right = head.max.x;
    for (id, text, tip, f) in transforms.into_iter().rev() {
        let r = Rect::from_min_max(pos2(right - 24.0, head.min.y + 1.0), pos2(right, head.max.y - 1.0));
        right -= 25.0;
        let resp = ui.interact(r, egui::Id::unique(("curve-editor-transform", id)), Sense::click());
        let enabled = st.func.is_none();
        if resp.hovered() && enabled {
            p.rect_filled(r, 3.0, t.hover);
        }
        let c = if !enabled {
            t.text_faint
        } else if resp.hovered() {
            t.icon_active
        } else {
            t.icon
        };
        transform_icon(&p, r, id, c);
        app.auto.add(&format!("curveEditor.{id}"), r, text);
        crate::a11y::button(&resp, tip, enabled);
        if resp.on_hover_text(tip).clicked() && enabled {
            let b = f(st.bezier);
            set_curve(app, ctx, st, b);
        }
    }
    // The grid's "save current curve" button (+), on the Presets tab: in the header, or at the end
    // of the search row when the header has no room left for it.
    let mut plus = Rect::from_min_max(pos2(right - 28.0, head.min.y + 1.0), pos2(right - 4.0, head.max.y - 1.0));
    let plus_in_head = plus.min.x >= x + 4.0;
    if grid && plus_in_head {
        right = plus.min.x;
    }
    let mut body = Rect::from_min_max(pos2(side.min.x, head.max.y + 6.0), side.max);
    match st.tab {
        Tab::Presets => {
            // Under the canvas the search, filters and group sit in the header when they fit.
            let mid = Rect::from_min_max(pos2(x + 10.0, head.min.y), pos2(right - 6.0, head.max.y - 2.0));
            let mut search = if grid && mid.width() >= 250.0 {
                mid
            } else {
                let r = Rect::from_min_size(body.min, vec2(body.width(), 24.0));
                body.min.y = r.max.y + 6.0;
                r
            };
            if grid && !plus_in_head {
                plus = Rect::from_min_max(pos2(search.max.x - 24.0, search.min.y), search.max);
                search.max.x = plus.min.x - 4.0;
            }
            if grid {
                presets_grid(app, ui, ctx, st, search, body, plus, pick);
            } else {
                presets(app, ui, ctx, st, search, body, pick);
            }
            for (id, text) in advanced_ids(st) {
                proxy(app, &id, tab_rects[1], &text, "hidden: click to show the Advanced tab");
            }
        }
        Tab::Advanced => {
            let mut aui = ui.new_child(egui::UiBuilder::new().max_rect(body).layout(egui::Layout::top_down(egui::Align::Min)));
            aui.set_clip_rect(body);
            aui.spacing_mut().scroll = egui::style::ScrollStyle::solid();
            let out = egui::ScrollArea::vertical().id_salt("curve-editor-advanced").auto_shrink([false, false]).show(&mut aui, |ui| advanced(app, ui, ctx, st));
            fade_more(ui, &out, t.panel_bg);
            let list = listing(st, grid);
            for (id, text) in presets_ids(st, &list) {
                proxy(app, &id, tab_rects[0], &text, "hidden: click to show the Presets tab");
            }
        }
    }
}

/// A scroll area with more below fades out at its foot instead of ending on a cut row.
fn fade_more<R>(ui: &egui::Ui, out: &egui::scroll_area::ScrollAreaOutput<R>, bg: Color32) {
    if out.state.clamped_offset().y + out.inner_rect.height() >= out.content_size.y - 1.0 {
        return;
    }
    let r = out.inner_rect;
    for i in 0..8 {
        let y = r.max.y - 16.0 + 2.0 * i as f32;
        ui.painter().rect_filled(Rect::from_min_max(pos2(r.min.x, y), pos2(r.max.x, y + 2.0)), 0.0, bg.gamma_multiply((i + 1) as f32 / 8.0));
    }
}

/// Reverse (⇄), Mirror (◁|▷) and Flip Y (the same, turned) glyphs.
fn transform_icon(p: &egui::Painter, r: Rect, id: &str, c: Color32) {
    let s = Stroke::new(1.3, c);
    let o = r.center();
    match id {
        "reverse" => {
            for (y, dir) in [(-2.5f32, 1.0f32), (2.5, -1.0)] {
                let (a, b) = (o + vec2(-5.5 * dir, y), o + vec2(5.5 * dir, y));
                p.line_segment([a, b], s);
                p.line_segment([b, b + vec2(-3.0 * dir, -2.5)], s);
                p.line_segment([b, b + vec2(-3.0 * dir, 2.5)], s);
            }
        }
        _ => {
            // Mirror: a vertical axis with a triangle each side; Flip Y: the same turned a quarter.
            let turn = |v: egui::Vec2| if id == "mirror" { v } else { vec2(v.y, v.x) };
            for k in 0..3 {
                let y = -6.0 + 4.5 * k as f32;
                p.line_segment([o + turn(vec2(0.0, y)), o + turn(vec2(0.0, y + 2.5))], s);
            }
            for dir in [-1.0f32, 1.0] {
                let pts = vec![o + turn(vec2(2.0 * dir, -4.0)), o + turn(vec2(6.5 * dir, 0.0)), o + turn(vec2(2.0 * dir, 4.0))];
                if dir > 0.0 {
                    p.add(egui::Shape::convex_polygon(pts, c, Stroke::NONE));
                } else {
                    p.add(egui::Shape::closed_line(pts, s));
                }
            }
        }
    }
}

// ---------------------------------------------------------------- the Advanced tab

fn advanced(app: &mut EffectcraftApp, ui: &mut egui::Ui, ctx: &egui::Context, st: &mut St) {
    let t = app.tokens;
    section(ui, &t, "CURVE");
    fields(app, ui, ctx, st);
    section(ui, &t, "APPLY TO");
    ui.horizontal_wrapped(|ui| {
        for (whole, text, id) in [(false, "Each pair", "pairs"), (true, "Whole selection", "whole")] {
            let r = ui.selectable_label(st.whole == whole, text).on_hover_text(if whole {
                "One curve over the first to last selected key; the keys between are retimed"
            } else {
                "Ease every pair of neighbouring selected keys with the curve"
            });
            reg(app, &format!("scope.{id}"), &r, text);
            if r.clicked() && st.whole != whole {
                st.whole = whole;
            }
        }
    });
    let dims = st.read["dims"].as_u64().unwrap_or(1) as usize;
    if dims > 1 {
        ui.horizontal_wrapped(|ui| {
            label(ui, &t, "Dimension");
            let r = ui.selectable_label(st.dim.is_none(), "All");
            reg(app, "dim.all", &r, "All dimensions");
            if r.clicked() && st.dim.is_some() {
                st.dim = None;
                st.dirty = false;
                st.key = None;
                st.view = None;
            }
            for d in 0..dims.min(4) {
                let r = ui.selectable_label(st.dim == Some(d), ["X", "Y", "Z", "W"][d]);
                reg(app, &format!("dim.{d}"), &r, "Dimension");
                if r.clicked() && st.dim != Some(d) {
                    st.dim = Some(d);
                    st.dirty = false;
                    st.key = None;
                    st.view = None;
                }
            }
        });
    }
    let r = ui.button("Read from keys").on_hover_text("Take the curve from the selected keyframes");
    reg(app, "read", &r, "Read");
    if r.clicked() {
        st.dirty = false;
        st.key = None;
        st.func = None;
        st.view = None;
    }
    section(ui, &t, "STRETCH");
    ui.horizontal_wrapped(|ui| {
        let r = ui.add(egui::DragValue::new(&mut st.stretch).range(0.0..=100_000.0).speed(0.05).max_decimals(3));
        reg(app, "stretch", &r, "Stretch duration");
        for (frames, text) in [(false, "seconds"), (true, "frames")] {
            let r = ui.selectable_label(st.stretch_frames == frames, text);
            reg(app, &format!("stretch.{text}"), &r, text);
            if r.clicked() {
                st.stretch_frames = frames;
            }
        }
        let r = ui
            .add_enabled(st.has_pair() && st.stretch > 0.0, egui::Button::new("Stretch"))
            .on_hover_text("Scale the selected keys about the first one to this duration");
        reg(app, "stretchApply", &r, "Stretch");
        if r.clicked() {
            let p = json!({"stretch": if st.stretch_frames { json!({"frames": st.stretch}) } else { json!({"seconds": st.stretch}) }});
            if run(app, ctx, "curves.apply", p).is_some() {
                st.sel = sel_hash(app);
                st.say("Stretched the selection");
            }
        }
    });
    section(ui, &t, "COPY AND PASTE");
    ui.horizontal_wrapped(|ui| {
        label(ui, &t, "Copy as");
        for (text, field, id) in [("cubic-bezier", "cubicBezier", "copyCubic"), ("linear()", "linear", "copyLinear"), ("GSAP", "gsap", "copyGsap")] {
            let r = ui.add_enabled(st.func.is_none(), egui::Button::new(text));
            reg(app, id, &r, text);
            if r.clicked() {
                copy(app, ctx, st, field);
            }
        }
    });
    ui.horizontal(|ui| {
        let focused = ui.memory(|m| m.has_focus(egui::Id::unique("curve-editor-text")));
        if !focused && !st.text_typed {
            st.text = curve::format_cubic_bezier(st.bezier);
        }
        let r = ui.add(
            egui::TextEdit::singleline(&mut st.text)
                .id(egui::Id::unique("curve-editor-text"))
                .desired_width((ui.available_width() - 56.0).max(120.0))
                .hint_text("cubic-bezier(…), linear(…), CustomEase"),
        );
        reg(app, "text", &r, "Curve text");
        if r.changed() {
            st.text_typed = true;
        }
        if r.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
            let text = st.text.clone();
            paste(app, ctx, st, &text);
        }
        // A curve typed in the field is what Paste applies (clicking Paste used to read
        // only the clipboard and drop the typed text); else the clipboard.
        let r = ui
            .button("Paste")
            .on_hover_text("Apply the curve typed in the field, or paste a cubic-bezier(), CSS linear() or GSAP CustomEase curve from the clipboard");
        reg(app, "paste", &r, "Paste");
        if r.clicked() {
            let typed = st.text_typed.then(|| st.text.clone());
            match typed.or_else(|| app.hooks.clipboard_text.as_ref().and_then(|f| f())) {
                Some(text) => paste(app, ctx, st, &text),
                None => st.say("Nothing to paste: type a curve in the field or copy one (Ctrl+V with this panel focused)"),
            }
        }
    });
    section(ui, &t, "PRESET LIBRARY");
    ui.horizontal_wrapped(|ui| {
        let r = ui.button("Import .flow…");
        reg(app, "importFlow", &r, "Import .flow");
        if r.clicked()
            && let Some(path) = app.hooks.pick_files.as_ref().and_then(|f| f(&["flow", "json"]).into_iter().next())
            && let Some(v) = run(app, ctx, "curves.import", json!({"path": path}))
        {
            st.say(merged_note(&v));
            st.presets_rev += 1;
        }
        let r = ui.button("Export .flow…");
        reg(app, "exportFlow", &r, "Export .flow");
        if r.clicked()
            && let Some(path) = app.hooks.pick_save_file.as_ref().and_then(|f| f("curve-presets.flow", "flow"))
            && let Some(v) = run(app, ctx, "curves.export", json!({"path": path}))
        {
            st.say(format!("Exported {} presets", v["count"].as_u64().unwrap_or(0)));
        }
        let r = ui.button("Import Ease Presets…").on_hover_text("Import the library of the Ease Presets ScriptUI panel");
        reg(app, "importScriptUi", &r, "Import Ease Presets");
        if r.clicked()
            && let Some(v) = run(app, ctx, "curves.importScriptUi", json!({}))
        {
            st.say(merged_note(&v));
            st.presets_rev += 1;
        }
    });
    let tags = tags_of(st);
    if !tags.is_empty() {
        ui.horizontal_wrapped(|ui| {
            label(ui, &t, "Tags");
            let r = ui.selectable_label(st.tag.is_none(), "All");
            reg(app, "tag.all", &r, "All tags");
            if r.clicked() {
                st.tag = None;
            }
            for tag in tags {
                let r = ui
                    .selectable_label(st.tag.as_deref().is_some_and(|x| x.eq_ignore_ascii_case(&tag)), &tag)
                    .on_hover_text("Show only the presets with this tag");
                reg(app, &format!("tag.{tag}"), &r, &tag);
                if r.clicked() {
                    st.tag = Some(tag);
                }
            }
        });
    }
    let user_pick = st.selected_preset.clone().filter(|n| st.presets.iter().any(|p| p["builtIn"] == false && p["name"].as_str() == Some(n)));
    let r = ui.add_enabled(user_pick.is_some(), egui::Button::new("Delete preset")).on_hover_text(match &user_pick {
        Some(n) => format!("Delete the user preset “{n}”"),
        None => "Pick one of your presets to delete it".into(),
    });
    reg(app, "delete", &r, "Delete preset");
    if r.clicked()
        && let Some(name) = user_pick
        && run(app, ctx, "curves.deletePreset", json!({"name": name})).is_some()
    {
        st.say(format!("Deleted “{name}”"));
        st.selected_preset = None;
        st.presets_rev += 1;
    }
    if !st.note.is_empty() {
        ui.add_space(6.0);
        ui.add(egui::Label::new(RichText::new(&st.note).size(11.0).color(t.text_dim)).truncate());
    }
}

fn merged_note(v: &Value) -> String {
    let n = |k: &str| v[k].as_u64().unwrap_or(0);
    format!("Imported {} new, {} replaced, {} skipped", n("added"), n("replaced"), n("skipped"))
}

fn copy(app: &mut EffectcraftApp, ctx: &egui::Context, st: &mut St, field: &str) {
    if st.func.is_some() {
        st.say("Bounce and Elastic have no single curve to copy");
        return;
    }
    let name = st.selected_preset.clone().unwrap_or_else(|| "custom".into());
    match app.session.execute("curves.format", json!({"bezier": st.bezier, "name": name})) {
        Ok(v) => {
            if let Some(s) = v[field].as_str() {
                ctx.copy_text(s.to_string());
                ctx.data_mut(|d| d.insert_temp(egui::Id::unique(COPIED_ID), s.to_string()));
                st.say(format!("Copied {}", s.chars().take(48).collect::<String>()));
            }
        }
        Err(e) => st.say(e.to_string()),
    }
}

fn paste(app: &mut EffectcraftApp, ctx: &egui::Context, st: &mut St, text: &str) {
    match curve::parse_curve(text.trim()) {
        Some((b, err)) => {
            st.selected_preset = None;
            set_curve(app, ctx, st, b);
            if err > 0.0 {
                st.say(format!("Pasted (fitted to one cubic-bezier, largest error {err:.3})"));
            }
        }
        None => st.say("Not a curve: use cubic-bezier(…), CSS linear(…) or GSAP CustomEase.create(…)"),
    }
}

// ---------------------------------------------------------------- the Presets tab

/// A preset was picked (click or key 1–9).
fn choose(app: &mut EffectcraftApp, ctx: &egui::Context, st: &mut St, p: &Value) {
    st.selected_preset = p["name"].as_str().map(str::to_string);
    // Recently used (this session, newest first).
    if let Some(n) = &st.selected_preset {
        st.recent.retain(|x| x != n);
        st.recent.insert(0, n.clone());
        st.recent.truncate(4);
    }
    st.view = None;
    if let Some(b) = bezier_of(&p["bezier"]) {
        set_curve(app, ctx, st, b);
        return;
    }
    // Bounce / Elastic: previewed, and applied to the whole selection (they insert keyframes).
    let samples: Vec<[f64; 2]> =
        p["samples"].as_array().map(|a| a.iter().filter_map(|s| Some([s.get(0)?.as_f64()?, s.get(1)?.as_f64()?])).collect()).unwrap_or_default();
    st.func = Some(Func { id: p["id"].as_str().unwrap_or_default().to_string(), samples });
    st.dirty = true;
    if st.live && st.has_pair() {
        apply(app, ctx, st, false);
        // The keys now hold the curve: show them again, not the preview.
        st.key = None;
    }
}

fn mini(painter: &egui::Painter, r: Rect, pts: &[[f64; 2]], color: Color32) {
    if pts.len() < 2 {
        return;
    }
    let (mut lo, mut hi) = (0.0f64, 1.0f64);
    for p in pts {
        lo = lo.min(p[1]);
        hi = hi.max(p[1]);
    }
    let map = Map { rect: r, lo, hi };
    painter.add(egui::Shape::line(map.line(pts), Stroke::new(1.3, color)));
}

/// What the Presets tab lists for the current search, worked out whether it is drawn or
/// not (keys 1–9 apply `shown`).
struct Listing {
    /// The tile grid (the column under the canvas), not the list by group.
    grid: bool,
    /// A search, the favourites filter, a tag or (grid) a group: every group opens, the
    /// favourites and recent picks hide.
    filtering: bool,
    favourites: Vec<Value>,
    recent: Vec<Value>,
    /// The grid's lead tiles: the favourites, then the recent picks not among them (`true`: a
    /// favourite). They also keep their place in `shown`, so its numbers don't move.
    pinned: Vec<(Value, bool)>,
    /// Every group of the library, User first (the grid's group filter).
    group_names: Vec<String>,
    /// (group, open, its presets).
    groups: Vec<(String, bool, Vec<Value>)>,
    /// The rows of the open groups in order (the grid: every tile of the filter): the numbered ones.
    shown: Vec<Value>,
}

fn group_of(p: &Value) -> &str {
    p["group"].as_str().unwrap_or("Other")
}

/// Every group of the library, User first.
fn group_names(st: &St) -> Vec<String> {
    let mut names: Vec<String> = vec![];
    for p in &st.presets {
        if !names.iter().any(|g| g == group_of(p)) {
            names.push(group_of(p).to_string());
        }
    }
    names.sort_by_key(|g| g != "User");
    names
}

fn listing(st: &St, grid: bool) -> Listing {
    let q = st.search.trim().to_lowercase();
    let group_names = group_names(st);
    let group = st.group.as_deref().filter(|g| grid && group_names.iter().any(|x| x == g));
    let filtering = !q.is_empty() || st.favourites || st.tag.is_some() || group.is_some();
    let visible: Vec<&Value> = st
        .presets
        .iter()
        .filter(|p| {
            (q.is_empty() || p["name"].as_str().is_some_and(|n| n.to_lowercase().contains(&q)))
                && (!st.favourites || p["favourite"] == true)
                && group.is_none_or(|g| group_of(p) == g)
                && st
                    .tag
                    .as_deref()
                    .is_none_or(|tag| p["tags"].as_array().is_some_and(|a| a.iter().any(|x| x.as_str().is_some_and(|x| x.eq_ignore_ascii_case(tag)))))
        })
        .collect();
    // They and the first built-in group are open unless closed (the grid shows every group).
    let names: Vec<&String> = group_names.iter().filter(|g| visible.iter().any(|p| group_of(p) == g.as_str())).collect();
    let first_built_in = names.iter().position(|g| *g != "User");
    let mut groups = vec![];
    let mut shown = vec![];
    for (gi, g) in names.into_iter().enumerate() {
        let open = grid || filtering || ((g == "User" || Some(gi) == first_built_in) != st.toggled_groups.contains(g));
        let ps: Vec<Value> = visible.iter().filter(|p| group_of(p) == g.as_str()).map(|p| (*p).clone()).collect();
        if open {
            shown.extend(ps.iter().cloned());
        }
        groups.push((g.clone(), open, ps));
    }
    let (favourites, recent): (Vec<Value>, Vec<Value>) = if filtering {
        (vec![], vec![])
    } else {
        (
            st.presets.iter().filter(|p| p["favourite"] == true).cloned().collect(),
            st.recent_shown.iter().filter_map(|n| st.presets.iter().find(|p| p["name"].as_str() == Some(n)).cloned()).collect(),
        )
    };
    let pinned = if grid {
        let mut pinned: Vec<(Value, bool)> = favourites.iter().map(|p| (p.clone(), true)).collect();
        pinned.extend(recent.iter().filter(|p| p["favourite"] != true).map(|p| (p.clone(), false)));
        pinned
    } else {
        vec![]
    };
    Listing { grid, filtering, favourites, recent, pinned, group_names, groups, shown }
}

/// Search (in `row`), then Favourites, Recently used, the groups and the save form at the foot
/// (in `body`).
fn presets(app: &mut EffectcraftApp, ui: &mut egui::Ui, ctx: &egui::Context, st: &mut St, row: Rect, body: Rect, pick: &mut Option<Value>) {
    let t = app.tokens;
    search_row(app, ui, st, row, &[]);
    // The foot: the save button (or form) and the last message.
    // The last message: under the save button, or beside it in a wide column.
    let wide = body.width() >= 420.0;
    let note_h = if st.note.is_empty() || wide { 0.0 } else { 18.0 };
    let foot_h = if st.save_open && !wide { 52.0 } else { 24.0 };
    let foot = Rect::from_min_max(pos2(body.min.x, body.max.y - note_h - foot_h), pos2(body.max.x, body.max.y - note_h));
    let list_r = Rect::from_min_max(body.min, pos2(body.max.x, (foot.min.y - 6.0).max(body.min.y)));
    let list = listing(st, false);
    let mut toggle_fav: Option<(String, bool)> = None;
    let mut toggle_group: Option<String> = None;
    let mut lui = ui.new_child(egui::UiBuilder::new().max_rect(list_r).layout(egui::Layout::top_down(egui::Align::Min)));
    lui.set_clip_rect(list_r);
    lui.spacing_mut().scroll = egui::style::ScrollStyle::solid();
    let out = egui::ScrollArea::vertical().id_salt("curve-editor-presets").max_height(list_r.height()).auto_shrink([false, false]).show(&mut lui, |ui| {
        ui.spacing_mut().item_spacing.y = 1.0;
        // A wide list (under the canvas) lays the rows out in up to three columns.
        let cols = ((ui.available_width() + 6.0) / 186.0).floor().clamp(1.0, 3.0) as usize;
        let col_w = (ui.available_width() - 6.0 * (cols - 1) as f32) / cols as f32;
        let mut rows = |app: &mut EffectcraftApp, ui: &mut egui::Ui, prefix: &str, ps: &[Value], numbered: &mut Option<usize>| {
            for line in ps.chunks(cols) {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 6.0;
                    for p in line {
                        let number = numbered.as_mut().map(|n| {
                            *n += 1;
                            *n
                        });
                        let selected = st.selected_preset.as_deref() == p["name"].as_str();
                        let (clicked, fav) = preset_row(app, ui, &t, p, prefix, col_w, number.filter(|n| *n <= 9), selected);
                        if clicked {
                            *pick = Some(p.clone());
                        }
                        if fav {
                            toggle_fav = Some((p["name"].as_str().unwrap_or_default().to_string(), p["favourite"] != true));
                        }
                    }
                });
            }
        };
        for (title, prefix, ps) in [("FAVOURITES", "fav", &list.favourites), ("RECENTLY USED", "recent", &list.recent)] {
            if !ps.is_empty() {
                ui.label(RichText::new(title).size(10.5).strong().color(t.text_faint));
                rows(app, ui, prefix, ps, &mut None);
                ui.add_space(6.0);
            }
        }
        let mut number = Some(0);
        for (g, open, ps) in &list.groups {
            let (r, _) = ui.allocate_exact_size(vec2(ui.available_width().max(120.0), 22.0), Sense::hover());
            let resp = ui.interact(r, egui::Id::unique(("curve-editor-group", g)), Sense::click());
            if resp.hovered() {
                ui.painter().rect_filled(r, 2.0, t.hover);
            }
            let c = pos2(r.min.x + 9.0, r.center().y);
            let k = 2.6;
            let pts = if *open {
                vec![c + vec2(-1.6 * k, -0.8 * k), c + vec2(0.0, 0.8 * k), c + vec2(1.6 * k, -0.8 * k)]
            } else {
                vec![c + vec2(-0.8 * k, -1.6 * k), c + vec2(0.8 * k, 0.0), c + vec2(-0.8 * k, 1.6 * k)]
            };
            ui.painter().add(egui::Shape::line(pts, Stroke::new(1.4, t.text_dim)));
            ui.painter().text(pos2(r.min.x + 20.0, r.center().y), Align2::LEFT_CENTER, g, Tokens::ui(12.0), t.text);
            ui.painter().text(pos2(r.max.x - 6.0, r.center().y), Align2::RIGHT_CENTER, ps.len().to_string(), Tokens::ui(10.5), t.text_faint);
            app.auto.add(&format!("curveEditor.group.{g}"), r, g);
            crate::a11y::disclosure(&resp, g, *open);
            if resp.clicked() && !list.filtering {
                toggle_group = Some(g.clone());
            }
            if *open {
                rows(app, ui, "preset", ps, &mut number);
            }
        }
        if list.groups.is_empty() {
            ui.label(RichText::new("No presets match").size(11.0).color(t.text_faint));
        }
    });
    fade_more(ui, &out, t.panel_bg);
    if let Some(g) = toggle_group {
        if let Some(i) = st.toggled_groups.iter().position(|x| *x == g) {
            st.toggled_groups.remove(i);
        } else {
            st.toggled_groups.push(g);
        }
    }
    if let Some((name, fav)) = toggle_fav
        && run(app, ctx, "curves.savePreset", json!({"name": name, "favourite": fav})).is_some()
    {
        st.presets_rev += 1;
    }
    let button = save_form(app, ui, ctx, st, foot);
    if !st.note.is_empty() {
        let nr = match button {
            Some(b) if wide => Rect::from_min_max(pos2(b.max.x + 10.0, foot.min.y), foot.max),
            _ => Rect::from_min_max(pos2(body.min.x, body.max.y - note_h + 2.0), body.max),
        };
        if note_h > 0.0 || wide && button.is_some() {
            crate::widgets::text_fit(ui.painter(), nr.left_center(), Align2::LEFT_CENTER, &st.note, Tokens::ui(11.0), nr.width(), t.text_dim);
        }
    }
}

/// The search field, the favourites filter, (the grid) the group list and the tag in use, in `row`.
/// `groups`: the grid's groups (empty: no group list).
fn search_row(app: &mut EffectcraftApp, ui: &mut egui::Ui, st: &mut St, row: Rect, groups: &[String]) {
    let t = app.tokens;
    let tag_w = st.tag.as_ref().map_or(0.0, |tag| ui.painter().layout_no_wrap(format!("{tag}  ✕"), Tokens::ui(11.0), t.text).size().x + 16.0);
    let group_w = if groups.is_empty() { 0.0 } else { (row.width() - 30.0 - tag_w - 90.0).clamp(60.0, 116.0) };
    let search = Rect::from_min_size(row.min, vec2((row.width() - 30.0 - tag_w - group_w).max(80.0), row.height()));
    crate::widgets::search_field(ui, search, &mut st.search, "Search presets", &t);
    app.auto.add("curveEditor.search", search, "Search presets");
    let fr = Rect::from_center_size(pos2(search.max.x + 16.0, search.center().y), vec2(24.0, 24.0));
    let resp = ui.interact(fr, egui::Id::unique("curve-editor-favourites"), Sense::click());
    if st.favourites || resp.hovered() {
        ui.painter().rect_filled(fr, 3.0, if st.favourites { t.row_selected } else { t.hover });
    }
    ui.painter().text(fr.center(), Align2::CENTER_CENTER, "★", Tokens::ui(13.0), if st.favourites { t.warning } else { t.text_dim });
    app.auto.add("curveEditor.favourites", fr, "Favourites");
    crate::a11y::check_box(&resp, "Show only your favourite presets", st.favourites, true);
    if resp.on_hover_text("Show only your favourite presets").clicked() {
        st.favourites = !st.favourites;
    }
    let mut x = fr.max.x;
    if !groups.is_empty() {
        let gr = Rect::from_min_max(pos2(x + 4.0, search.min.y + 1.0), pos2(x + group_w, search.max.y - 1.0));
        x = gr.max.x;
        group_list(app, ui, st, gr, groups);
    }
    if let Some(tag) = st.tag.clone() {
        let tr = Rect::from_center_size(pos2(x + tag_w / 2.0, search.center().y), vec2(tag_w - 8.0, 20.0));
        let resp = ui.interact(tr, egui::Id::unique("curve-editor-tag-clear"), Sense::click());
        ui.painter().rect_filled(tr, 10.0, if resp.hovered() { t.hover } else { t.field_bg });
        ui.painter().text(tr.center(), Align2::CENTER_CENTER, format!("{tag}  ✕"), Tokens::ui(11.0), t.text);
        app.auto.add("curveEditor.tag.clear", tr, "Clear the tag filter");
        if resp.on_hover_text("Show every tag again").clicked() {
            st.tag = None;
        }
    }
}

/// The grid's group filter, "All groups / User / CSS / …" (`curveEditor.group`; its
/// entries are `curveEditor.group.All` and `curveEditor.group.<name>`, on the button while the
/// list is closed).
fn group_list(app: &mut EffectcraftApp, ui: &mut egui::Ui, st: &mut St, r: Rect, groups: &[String]) {
    let t = app.tokens;
    let pop = egui::Id::unique("curve-editor-group-list");
    let current = st.group.clone().filter(|g| groups.contains(g));
    let resp = crate::widgets::dropdown(ui, r, current.as_deref().unwrap_or("All groups"), &t, egui::Id::unique("curve-editor-group"));
    app.auto.add("curveEditor.group", r, "Preset group");
    if resp.on_hover_text("Show the presets of one group").clicked() {
        if crate::widgets::popup_is_open(ui, pop) {
            ui.data_mut(|d| d.insert_temp(pop.with("open"), false));
        } else {
            crate::widgets::open_popup(ui, pop);
        }
    }
    let options: Vec<(String, Option<String>)> =
        std::iter::once(("All".to_string(), None)).chain(groups.iter().map(|g| (g.clone(), Some(g.clone())))).collect();
    if !crate::widgets::popup_is_open(ui, pop) {
        for (id, g) in &options {
            proxy(app, &format!("group.{id}"), r, g.as_deref().unwrap_or("All groups"), "hidden: click to open the group list");
        }
        return;
    }
    let chosen = crate::widgets::popup_list(ui, pop, r.left_bottom() + vec2(0.0, 2.0), r, options.len(), 0, |ui| {
        ui.set_min_width(r.width().max(150.0));
        let mut chosen = None;
        for (id, g) in &options {
            let resp = ui.selectable_label(current == *g, g.as_deref().unwrap_or("All groups"));
            app.auto.add(&format!("curveEditor.group.{id}"), resp.rect, g.as_deref().unwrap_or("All groups"));
            if resp.clicked() {
                chosen = Some(g.clone());
            }
        }
        chosen
    });
    if let Some(g) = chosen {
        st.group = g;
    }
}

/// The Presets tab under the canvas: the search row, the "+" that opens the save form
/// over the tiles, and the tile grid.
#[allow(clippy::too_many_arguments)]
fn presets_grid(app: &mut EffectcraftApp, ui: &mut egui::Ui, ctx: &egui::Context, st: &mut St, row: Rect, body: Rect, plus: Rect, pick: &mut Option<Value>) {
    let t = app.tokens;
    search_row(app, ui, st, row, &group_names(st));
    let resp = ui.interact(plus, egui::Id::unique("curve-editor-save-open"), Sense::click());
    let enabled = st.func.is_none();
    if st.save_open {
        ui.painter().rect_filled(plus, 3.0, t.row_selected);
    } else if resp.hovered() && enabled {
        ui.painter().rect_filled(plus, 3.0, t.hover);
    }
    let c = if !enabled {
        t.text_faint
    } else if resp.hovered() {
        t.icon_active
    } else {
        t.icon
    };
    crate::icons::paint(ui.painter(), Rect::from_center_size(plus.center(), vec2(12.0, 12.0)), crate::icons::Icon::Plus, c);
    app.auto.add("curveEditor.saveOpen", plus, "Save current curve as preset");
    crate::a11y::disclosure(&resp, "Save current curve as preset…", st.save_open);
    if resp.on_hover_text("Save current curve as preset…").clicked() && enabled {
        st.save_open = !st.save_open;
        st.save_focus = st.save_open;
    }
    let mut body = body;
    if st.save_open {
        let form = Rect::from_min_size(body.min, vec2(body.width(), if body.width() >= 420.0 { 24.0 } else { 52.0 }));
        save_fields(app, ui, ctx, st, form, false);
        body.min.y = form.max.y + 6.0;
    } else {
        for (id, text) in [("saveName", "Preset name"), ("saveTags", "Preset tags"), ("save", "Save preset"), ("saveCancel", "Cancel")] {
            proxy(app, id, plus, text, "hidden: click + to open the save form");
        }
    }
    let list = listing(st, true);
    tile_grid(app, ui, ctx, st, body, &list, pick);
}

const TILE_H: f32 = 24.0;
const TILE_GAP: f32 = 4.0;

/// The tiles in whole rows of `body` (no row cut at the foot; beyond, a solid scroll bar): the
/// pinned favourites and recent picks first, then every preset of the filter, numbered 1–9.
fn tile_grid(app: &mut EffectcraftApp, ui: &mut egui::Ui, ctx: &egui::Context, st: &mut St, body: Rect, list: &Listing, pick: &mut Option<Value>) {
    let t = app.tokens;
    let pitch = TILE_H + TILE_GAP;
    let fit = ((body.height() + TILE_GAP) / pitch).floor().max(1.0);
    // (On whole pixels, as egui lays the tiles out: the last row ends exactly at the foot.)
    let view = Rect::from_min_size(body.min.ceil(), vec2(body.width().floor(), fit * pitch - TILE_GAP));
    app.auto.add("curveEditor.tiles", view, "Preset tiles");
    st.tiles_rect = Some(view);
    let tiles: Vec<(&Value, &str, Option<usize>, Option<bool>)> = list
        .pinned
        .iter()
        .map(|(p, fav)| (p, if *fav { "fav" } else { "recent" }, None, Some(*fav)))
        .chain(list.shown.iter().enumerate().map(|(i, p)| (p, "preset", (i < 9).then_some(i + 1), None)))
        .collect();
    if tiles.is_empty() {
        ui.painter().text(view.left_top() + vec2(4.0, 4.0), Align2::LEFT_TOP, "No presets match", Tokens::ui(11.0), t.text_faint);
        return;
    }
    let mut gui = ui.new_child(egui::UiBuilder::new().max_rect(view).layout(egui::Layout::top_down(egui::Align::Min)));
    gui.set_clip_rect(view);
    gui.spacing_mut().scroll = egui::style::ScrollStyle::solid();
    let mut toggle_fav: Option<(String, bool)> = None;
    egui::ScrollArea::vertical().id_salt("curve-editor-tiles").max_height(view.height()).auto_shrink([false, false]).show(&mut gui, |ui| {
        let w = ui.available_width();
        let cols = ((w + TILE_GAP) / (128.0 + TILE_GAP)).floor().max(1.0) as usize;
        let tile_w = (w - TILE_GAP * (cols - 1) as f32) / cols as f32;
        let rows = tiles.len().div_ceil(cols);
        let (all, _) = ui.allocate_exact_size(vec2(w, rows as f32 * pitch - TILE_GAP), Sense::hover());
        for (k, (p, prefix, number, pin)) in tiles.iter().enumerate() {
            let at = all.min + vec2((k % cols) as f32 * (tile_w + TILE_GAP), (k / cols) as f32 * pitch);
            let selected = st.selected_preset.as_deref() == p["name"].as_str();
            let (clicked, fav) = tile(app, ui, &t, p, prefix, Rect::from_min_size(at, vec2(tile_w, TILE_H)), *number, *pin, selected);
            if clicked {
                *pick = Some((*p).clone());
            }
            if fav {
                toggle_fav = Some((p["name"].as_str().unwrap_or_default().to_string(), p["favourite"] != true));
            }
        }
    });
    if let Some((name, fav)) = toggle_fav
        && run(app, ctx, "curves.savePreset", json!({"name": name, "favourite": fav})).is_some()
    {
        st.presets_rev += 1;
    }
}

/// One preset tile: mini curve, name, then (right) its number, a ≈ for an approximation, the
/// recent-pick clock and the star of a user preset. Returns (clicked, star clicked).
#[allow(clippy::too_many_arguments)]
fn tile(
    app: &mut EffectcraftApp,
    ui: &mut egui::Ui,
    t: &Tokens,
    p: &Value,
    prefix: &str,
    r: Rect,
    number: Option<usize>,
    pin: Option<bool>,
    selected: bool,
) -> (bool, bool) {
    let name = p["name"].as_str().unwrap_or("");
    let resp = ui.interact(r, egui::Id::unique(("curve-editor-tile", prefix, p["id"].as_str().unwrap_or(name))), Sense::click());
    let painter = ui.painter();
    painter.rect_filled(
        r,
        3.0,
        if selected {
            t.row_selected
        } else if resp.hovered() {
            t.hover
        } else {
            t.field_bg
        },
    );
    let thumb = Rect::from_min_size(r.min + vec2(5.0, 5.0), vec2(22.0, TILE_H - 10.0));
    if let Some(b) = bezier_of(&p["bezier"]) {
        mini(painter, thumb, &curve::sample(b, 16), t.accent);
    } else if let Some(s) = p["samples"].as_array() {
        let pts: Vec<[f64; 2]> = s.iter().filter_map(|s| Some([s.get(0)?.as_f64()?, s.get(1)?.as_f64()?])).collect();
        mini(painter, thumb, &pts, t.warning);
    }
    let y = r.center().y;
    let mut right = r.max.x - 5.0;
    if let Some(n) = number {
        painter.text(pos2(right, y), Align2::RIGHT_CENTER, n.to_string(), Tokens::ui(10.0), t.text_faint);
        right -= 11.0;
    }
    if p["approximate"] == true {
        painter.text(pos2(right, y), Align2::RIGHT_CENTER, "≈", Tokens::ui(11.0), t.warning);
        right -= 10.0;
    }
    if pin == Some(false) {
        // A recent pick: a small clock.
        let c = pos2(right - 5.0, y);
        let s = Stroke::new(1.1, t.text_dim);
        painter.circle_stroke(c, 4.5, s);
        painter.line_segment([c, c + vec2(0.0, -3.0)], s);
        painter.line_segment([c, c + vec2(2.2, 0.0)], s);
        right -= 13.0;
    }
    let mut star_clicked = false;
    if p["builtIn"] == false {
        let sr = Rect::from_center_size(pos2(right - 6.0, y), vec2(14.0, 14.0));
        let sresp = ui.interact(sr, egui::Id::unique(("curve-editor-star", prefix, name)), Sense::click());
        let fav = p["favourite"] == true;
        ui.painter().text(sr.center(), Align2::CENTER_CENTER, if fav { "★" } else { "☆" }, Tokens::ui(11.5), if fav { t.warning } else { t.text_dim });
        app.auto.add(&format!("curveEditor.{prefix}.{name}.star"), sr, "Favourite");
        crate::a11y::check_box(&sresp, &format!("{name}: {}", crate::i18n::tr("Favourite")), fav, true);
        star_clicked = sresp.clicked();
        right -= 14.0;
    }
    let left = thumb.max.x + 6.0;
    crate::widgets::text_fit(ui.painter(), pos2(left, y), Align2::LEFT_CENTER, name, Tokens::ui(11.5), (right - left - 2.0).max(0.0), t.text);
    let curve_text = match bezier_of(&p["bezier"]) {
        Some(b) => curve::format_cubic_bezier(b),
        None => "Bounce / Elastic: inserts keyframes (needs the whole selection, approximate)".into(),
    };
    let tip = match pin {
        Some(true) => format!("{name}  (favourite)\n{curve_text}"),
        Some(false) => format!("{name}  (recently used)\n{curve_text}"),
        None => format!("{name}\n{curve_text}"),
    };
    app.auto.add(&format!("curveEditor.{prefix}.{name}"), r, name);
    crate::a11y::option(&resp, name, selected);
    let clicked = resp.on_hover_text(tip).clicked() && !star_clicked;
    (clicked, star_clicked)
}

/// "Save current curve as preset…", which opens the name / tags form in its place. Returns the
/// button's rect while the form is closed.
fn save_form(app: &mut EffectcraftApp, ui: &mut egui::Ui, ctx: &egui::Context, st: &mut St, foot: Rect) -> Option<Rect> {
    let mut fui = ui.new_child(egui::UiBuilder::new().max_rect(foot).layout(egui::Layout::top_down(egui::Align::Min)));
    let wide = foot.width() >= 420.0;
    if !st.save_open {
        let w = if wide { 240.0 } else { foot.width() };
        let r = fui.add_enabled(st.func.is_none(), egui::Button::new("Save current curve as preset…").min_size(vec2(w, 22.0)));
        reg(app, "saveOpen", &r, "Save current curve as preset");
        for (id, text) in [("saveName", "Preset name"), ("saveTags", "Preset tags"), ("save", "Save preset"), ("saveCancel", "Cancel")] {
            proxy(app, id, r.rect, text, "hidden: click to open the save form");
        }
        if r.clicked() {
            st.save_open = true;
            st.save_focus = true;
        }
        return Some(r.rect);
    }
    save_fields(app, ui, ctx, st, foot, true);
    None
}

/// The open save form in `area`: one row when there's room, else the name over tags / Cancel /
/// Save. `reg_open`: `curveEditor.saveOpen` is the name field (else a button of its own).
fn save_fields(app: &mut EffectcraftApp, ui: &mut egui::Ui, ctx: &egui::Context, st: &mut St, area: Rect, reg_open: bool) {
    let mut fui = ui.new_child(egui::UiBuilder::new().max_rect(area).layout(egui::Layout::top_down(egui::Align::Min)));
    let wide = area.width() >= 420.0;
    let mut save = false;
    fui.horizontal(|ui| {
        let w = if wide { (ui.available_width() - 130.0) * 0.6 } else { ui.available_width() };
        let r = ui.add(egui::TextEdit::singleline(&mut st.save_name).id(egui::Id::unique("curve-editor-save-name")).desired_width(w).hint_text("Preset name"));
        reg(app, "saveName", &r, "Preset name");
        if reg_open {
            app.auto.add("curveEditor.saveOpen", r.rect, "Save current curve as preset");
        }
        if std::mem::take(&mut st.save_focus) {
            r.request_focus();
        }
        save = r.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
    });
    let mut row = |ui: &mut egui::Ui| {
        let r = ui.add(egui::TextEdit::singleline(&mut st.save_tags).desired_width((ui.available_width() - 120.0).max(60.0)).hint_text("tags, …"));
        reg(app, "saveTags", &r, "Preset tags");
        let r = ui.button("Cancel");
        reg(app, "saveCancel", &r, "Cancel");
        if r.clicked() {
            st.save_open = false;
        }
        let r = ui.add_enabled(st.func.is_none() && !st.save_name.trim().is_empty(), egui::Button::new("Save"));
        reg(app, "save", &r, "Save preset");
        save |= r.clicked();
    };
    if wide {
        // Beside the name: the row continues where it ended.
        let used = fui.min_rect();
        let mut rui = ui.new_child(
            egui::UiBuilder::new()
                .max_rect(Rect::from_min_max(pos2(used.max.x + 6.0, area.min.y), pos2(area.max.x, area.min.y + 24.0)))
                .layout(egui::Layout::left_to_right(egui::Align::Center)),
        );
        row(&mut rui);
    } else {
        fui.horizontal(|ui| row(ui));
    }
    if save && st.func.is_none() && !st.save_name.trim().is_empty() {
        let tags: Vec<String> = st.save_tags.split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect();
        let p = json!({"name": st.save_name.trim(), "bezier": st.bezier, "tags": tags});
        if run(app, ctx, "curves.savePreset", p).is_some() {
            st.say(format!("Saved “{}”", st.save_name.trim()));
            st.selected_preset = Some(st.save_name.trim().to_string());
            st.presets_rev += 1;
            st.save_open = false;
            st.save_name.clear();
            st.save_tags.clear();
        }
    }
}

/// One preset: thumbnail, name, flags, number and star. Returns (clicked, star clicked). Its ids
/// are `curveEditor.{prefix}.{name}` (`preset`, or `fav` / `recent` for the sections).
#[allow(clippy::too_many_arguments)]
fn preset_row(
    app: &mut EffectcraftApp,
    ui: &mut egui::Ui,
    t: &Tokens,
    p: &Value,
    prefix: &str,
    width: f32,
    number: Option<usize>,
    selected: bool,
) -> (bool, bool) {
    let name = p["name"].as_str().unwrap_or("");
    let (r, _) = ui.allocate_exact_size(vec2(width.max(160.0), 22.0), Sense::hover());
    let resp = ui.interact(r, egui::Id::unique(("curve-editor-preset", prefix, p["id"].as_str().unwrap_or(name))), Sense::click());
    let painter = ui.painter();
    if selected {
        painter.rect_filled(r, 2.0, t.row_selected);
    } else if resp.hovered() {
        painter.rect_filled(r, 2.0, t.hover);
    }
    let thumb = Rect::from_min_size(r.min + vec2(4.0, 3.0), vec2(30.0, 16.0)).shrink2(vec2(2.0, 2.0));
    painter.rect_stroke(Rect::from_min_size(r.min + vec2(4.0, 3.0), vec2(30.0, 16.0)), 1.0, Stroke::new(1.0, t.field_border), StrokeKind::Inside);
    if let Some(b) = bezier_of(&p["bezier"]) {
        mini(painter, thumb, &curve::sample(b, 16), t.accent);
    } else if let Some(s) = p["samples"].as_array() {
        let pts: Vec<[f64; 2]> = s.iter().filter_map(|s| Some([s.get(0)?.as_f64()?, s.get(1)?.as_f64()?])).collect();
        mini(painter, thumb, &pts, t.warning);
    }
    let mut right = r.max.x - 6.0;
    let badges = number.map_or(0.0, |_| 14.0)
        + if p["wholeOnly"] == true { 38.0 } else { 0.0 }
        + if p["approximate"] == true { 14.0 } else { 0.0 }
        + if p["builtIn"] == false { 18.0 } else { 0.0 };
    let name_area = Rect::from_min_max(pos2(r.min.x + 42.0, r.min.y), pos2((r.max.x - badges - 8.0).max(r.min.x + 60.0), r.max.y));
    painter.with_clip_rect(name_area).text(pos2(name_area.min.x, r.center().y), Align2::LEFT_CENTER, name, Tokens::ui(12.0), t.text);
    if let Some(n) = number {
        painter.text(pos2(right, r.center().y), Align2::RIGHT_CENTER, n.to_string(), Tokens::ui(10.5), t.text_faint);
        right -= 14.0;
    }
    if p["wholeOnly"] == true {
        let g = painter.text(pos2(right, r.center().y), Align2::RIGHT_CENTER, "whole", Tokens::ui(10.0), t.warning);
        right = g.min.x - 6.0;
    }
    if p["approximate"] == true {
        painter.text(pos2(right, r.center().y), Align2::RIGHT_CENTER, "≈", Tokens::ui(12.0), t.warning);
        right -= 14.0;
    }
    let mut star_clicked = false;
    if p["builtIn"] == false {
        let sr = Rect::from_center_size(pos2(right - 8.0, r.center().y), vec2(16.0, 16.0));
        let sresp = ui.interact(sr, egui::Id::unique(("curve-editor-star", prefix, name)), Sense::click());
        let fav = p["favourite"] == true;
        ui.painter().text(sr.center(), Align2::CENTER_CENTER, if fav { "★" } else { "☆" }, Tokens::ui(12.0), if fav { t.warning } else { t.text_dim });
        app.auto.add(&format!("curveEditor.{prefix}.{name}.star"), sr, "Favourite");
        crate::a11y::check_box(&sresp, &format!("{name}: {}", crate::i18n::tr("Favourite")), fav, true);
        star_clicked = sresp.clicked();
    }
    let tip = match bezier_of(&p["bezier"]) {
        Some(b) => curve::format_cubic_bezier(b),
        None => "Bounce / Elastic: inserts keyframes (needs the whole selection, approximate)".into(),
    };
    app.auto.add(&format!("curveEditor.{prefix}.{name}"), r, name);
    crate::a11y::option(&resp, name, selected);
    let clicked = resp.on_hover_text(tip).clicked() && !star_clicked;
    (clicked, star_clicked)
}

// ---------------------------------------------------------------- links from other panels

/// The adjacent pair `i` (keys `i`, `i + 1`) of `prop` the Curve Editor would show: the first
/// selected pair, else the one around `comp_time`.
pub fn pair_index(layer: &Layer, prop: &Property, comp_time: Tick, selected: &[KeyRef]) -> Option<usize> {
    let keys = &prop.keys;
    if keys.len() < 2 {
        return None;
    }
    // Drawn every frame for every animated property: look the selected times up, don't scan the
    // selection once per key (baked properties have thousands of keys).
    let mut times: Vec<Tick> = selected.iter().filter(|s| s.layer == layer.id && s.prop == prop.uid).map(|s| s.time).collect();
    times.sort_unstable();
    let is_sel = |i: usize| keys.get(i).is_some_and(|k| times.binary_search(&k.time).is_ok());
    if !times.is_empty()
        && let Some(i) = (0..keys.len() - 1).find(|&i| is_sel(i) && is_sel(i + 1))
    {
        return Some(i);
    }
    let lt = layer.layer_time(comp_time);
    Some(keys.partition_point(|k| k.time <= lt).saturating_sub(1).min(keys.len() - 2))
}

/// The bezier pair `i` of `prop` plays (the dimension that changes most; spatial values along
/// their path), `None` for holds and pairs that don't move.
pub fn pair_bezier(prop: &Property, i: usize) -> Option<Bezier> {
    let keys = &prop.keys;
    let a = keys.get(i)?;
    let spatial = prop.spatial && matches!(a.value, KV::Vec2(_) | KV::Vec3(_));
    let n = if spatial { 1 } else { a.value.components().len().max(1) };
    let d = (0..n).filter_map(|d| curve::segment_ease(keys, i, d, prop.spatial).map(|e| (d, e.dv.abs()))).max_by(|x, y| x.1.total_cmp(&y.1))?.0;
    curve::segment_bezier(keys, i, d, prop.spatial)
}

/// Select pair `i` of a property and show the Curve Editor on it (as actions for the caller's
/// command list).
pub fn open_pair_actions(layer: &Layer, prop: &Property, i: usize) -> Vec<(String, Value)> {
    let k = |j: usize| prop.keys.get(j).map(|key| json!({"layer": layer.id.0, "prop": prop.uid, "time": key.time.seconds()}));
    let Some(pair) = k(i).zip(i.checked_add(1).and_then(k)) else { return vec![] };
    vec![("keys.select".into(), json!({"keys": [pair.0, pair.1]})), ("window.panel".into(), json!({"panel": "curveEditor"}))]
}

/// Effect Controls: a 24 × 16 thumbnail of the property's current pair, right-aligned in the name
/// column when the name leaves room; a click selects the pair and shows the Curve Editor.
#[allow(clippy::too_many_arguments)]
pub fn effect_thumb(
    app: &mut EffectcraftApp,
    ui: &mut egui::Ui,
    painter: &egui::Painter,
    layer: &Layer,
    prop: &Property,
    comp_time: Tick,
    name_clip: Rect,
    name_width: f32,
    actions: &mut Vec<(String, Value)>,
) -> Option<Rect> {
    let size = vec2(24.0, 16.0);
    if name_clip.width() < name_width + size.x + 10.0 {
        return None;
    }
    let t = app.tokens;
    let i = pair_index(layer, prop, comp_time, &app.session.state.selected_keys)?;
    let b = pair_bezier(prop, i)?;
    let r = Rect::from_min_size(pos2(name_clip.max.x - size.x - 2.0, name_clip.center().y - size.y / 2.0), size);
    let resp = ui.interact(r, egui::Id::unique(("ec-curve-thumb", prop.uid)), Sense::click());
    let selected =
        app.session.state.selected_keys.iter().any(|s| s.layer == layer.id && s.prop == prop.uid && prop.keys.get(i).is_some_and(|k| s.time == k.time));
    painter.rect_filled(r, 2.0, if resp.hovered() { t.hover } else { t.field_bg });
    painter.rect_stroke(r, 2.0, Stroke::new(1.0, if selected { t.accent } else { t.field_border }), StrokeKind::Inside);
    mini(painter, r.shrink2(vec2(3.0, 3.0)), &curve::sample(b, 16), if selected { t.accent } else { t.text_dim });
    app.auto.add(&format!("effectControls.prop.{}.curve", prop.uid), r, "Open in Curves");
    if resp.on_hover_text(curve::format_cubic_bezier(b)).clicked() {
        // The pair opens on the Curves panel's Ease tab.
        app.ui.curves.tab = super::curves::CurvesTab::Ease;
        actions.extend(open_pair_actions(layer, prop, i));
    }
    // Where it is (Effect Controls doesn't select the property on a press here).
    Some(r)
}

/// Graph Editor: shade the time span of every selected pair while the Curve Editor is open.
pub fn shade_pairs(painter: &egui::Painter, plot: Rect, show: bool, color: Color32, keys: impl Iterator<Item = (bool, f64)>, x_of: impl Fn(f64) -> f32) {
    if !show {
        return;
    }
    let ks: Vec<(bool, f64)> = keys.collect();
    for w in ks.windows(2) {
        if w[0].0 && w[1].0 {
            let r = Rect::from_x_y_ranges(x_of(w[0].1)..=x_of(w[1].1), plot.y_range());
            painter.rect_filled(r, 0.0, color.gamma_multiply(0.14));
        }
    }
}

/// The curve being edited (for automation and tests); `None` before the panel was drawn.
pub fn working_bezier(ctx: &egui::Context) -> Option<Bezier> {
    ctx.data(|d| d.get_temp::<St>(state_id())).map(|s| s.bezier)
}
