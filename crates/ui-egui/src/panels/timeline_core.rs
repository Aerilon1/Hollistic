//! What the Edit timeline, the Curves panel and the panels around them share: the horizontal time
//! mapping, zoom and snapping, bar colours, Alt-drag source replacement, Enter's rename, the
//! Timeline panel without a sequence to show, and `ui.edit.locate` for agents.

use effectcraft_engine::project::{Comp, FootageKind, GroupKind, ItemId, ItemKind, Layer, LayerId, LayerSource};
use egui::{Align2, Color32, Rect, Stroke, StrokeKind, vec2};
use serde_json::json;

use crate::EffectcraftApp;
use crate::theme::Tokens;

/// Timeline horizontal mapping.
#[derive(Clone, Copy, Debug)]
pub(crate) struct TMap {
    pub x0: f32,
    pub start: f64,
    pub pps: f64,
}

impl TMap {
    pub fn x(&self, secs: f64) -> f32 {
        self.x0 + ((secs - self.start) * self.pps) as f32
    }
    pub fn t(&self, x: f32) -> f64 {
        self.start + (x - self.x0) as f64 / self.pps
    }
}

/// The most a time ruler zooms in (pixels per second).
pub(crate) const MAX_PPS: f64 = 4000.0;

/// One `=` / `-` step.
pub(crate) const ZOOM_STEP: f64 = 1.5;

/// Pixels per second that fit `comp` in a time graph `width` points wide.
pub(crate) fn fit_pps(width: f32, comp: &Comp) -> f64 {
    (width - 10.0).max(1.0) as f64 / comp.duration.seconds().max(0.01)
}

/// A time view: the Timeline's ([`crate::state::TimelineState`]) or the Curves panel's graph
/// ([`crate::state::CurvesView`]).
pub(crate) trait TimeView {
    /// The view's start (seconds) and pixels per second (`None`: it fits).
    fn span_mut(&mut self) -> (&mut f64, &mut Option<f64>);
}

impl TimeView for crate::state::TimelineState {
    fn span_mut(&mut self) -> (&mut f64, &mut Option<f64>) {
        (&mut self.start, &mut self.pps)
    }
}

impl TimeView for crate::state::CurvesView {
    fn span_mut(&mut self) -> (&mut f64, &mut Option<f64>) {
        (&mut self.start, &mut self.pps)
    }
}

/// Zoom the time ruler to `pps` pixels per second, keeping comp time `at_t` at `at_px` pixels
/// from the ruler's start. Zooming out stops at `fit`, where the whole comp shows (and the
/// ruler keeps fitting it).
pub(crate) fn set_zoom(tl: &mut impl TimeView, comp: &Comp, pps: f64, fit: f64, at_t: f64, at_px: f64) {
    let (start, view_pps) = tl.span_mut();
    let npps = pps.min(MAX_PPS.max(fit)).max(fit);
    if npps <= fit {
        *view_pps = None;
        *start = 0.0;
        return;
    }
    *start = (at_t - at_px / npps).clamp(0.0, comp.duration.seconds());
    *view_pps = Some(npps);
}

/// Is property `uid` the layer's Position (or, separated, its X, Y or Z Position)?
pub(crate) fn is_position(layer: &Layer, uid: u64) -> bool {
    layer.transform().is_some_and(|tr| ["position", "positionX", "positionY", "positionZ"].iter().any(|m| tr.get(m).is_some_and(|p| p.uid == uid)))
}

/// A clip bar's fill: the label colour muted toward grey (a little brighter when selected).
pub(crate) fn bar_color(label: Color32, selected: bool) -> Color32 {
    let k = if selected { 0.62 } else { 0.45 };
    let g = 0x3a as f32;
    let mix = |c: u8| (c as f32 * k + g * (1.0 - k)).round() as u8;
    Color32::from_rgb(mix(label.r()), mix(label.g()), mix(label.b()))
}

/// Snap a time to the nearest candidate within `tolerance` (all seconds).
pub fn snap_time(candidates: &[f64], t: f64, tolerance: f64) -> f64 {
    candidates.iter().copied().filter(|c| (c - t).abs() <= tolerance).min_by(|a, b| (a - t).abs().total_cmp(&(b - t).abs())).unwrap_or(t)
}

// ---------------------------------------------------------------- zoom (= - ; Shift+;)

/// The Timeline's time area this frame: (left edge, width), recorded by the Edit timeline.
fn graph_area(ctx: &egui::Context) -> Option<(f32, f32)> {
    ctx.data(|d| d.get_temp::<(f32, f32)>(egui::Id::unique("timeline-graph-area")))
}

/// `;`: from the whole comp, zoom in to frame level around the CTI; otherwise show the whole comp.
pub fn toggle_frame_zoom(app: &mut EffectcraftApp, ctx: &egui::Context) {
    let Some((_, w)) = graph_area(ctx) else { return };
    let Some(comp) = app.session.active_comp_arc() else { return };
    let fit = fit_pps(w, &comp);
    if app.ui.timeline.pps.is_some_and(|p| p > fit) {
        set_zoom(&mut app.ui.timeline, &comp, fit, fit, 0.0, 0.0);
        return;
    }
    let cti = app.session.time().seconds();
    set_zoom(&mut app.ui.timeline, &comp, MAX_PPS, fit, cti, w as f64 / 2.0);
}

/// `Shift+;`: show the whole comp; from there, go back to the span it was pressed in.
pub fn toggle_fit_zoom(app: &mut EffectcraftApp, ctx: &egui::Context) {
    let tl = &mut app.ui.timeline;
    if let Some(pps) = tl.pps {
        tl.before_fit = Some((tl.start, pps));
        tl.pps = None;
        tl.start = 0.0;
        return;
    }
    let Some((start, pps)) = tl.before_fit.take() else { return };
    let Some((_, w)) = graph_area(ctx) else { return };
    let Some(comp) = app.session.active_comp_arc() else { return };
    set_zoom(&mut app.ui.timeline, &comp, pps, fit_pps(w, &comp), start, 0.0);
}

/// Zoom the time ruler around the CTI (`=` / `-`).
pub fn zoom(app: &mut EffectcraftApp, ctx: &egui::Context, k: f64) {
    let Some((_, w)) = graph_area(ctx) else { return };
    let Some(comp) = app.session.active_comp_arc() else { return };
    let fit = fit_pps(w, &comp);
    let pps = app.ui.timeline.pps.unwrap_or(fit);
    let cti = app.session.time().seconds();
    let rel = (cti - app.ui.timeline.start) * pps;
    set_zoom(&mut app.ui.timeline, &comp, pps * k, fit, cti, rel);
}

// ---------------------------------------------------------------- agents

/// `ui.edit.locate`: the screen point of clip `layer`'s bar in the Edit timeline (its picture
/// bar, else its sound bar, else its FX-lane bar), at comp time `time` on the ruler or else at the
/// bar's centre, with the bar's automation id.
pub fn locate(app: &EffectcraftApp, layer: u64, time: Option<f64>) -> Option<(f32, f32, String)> {
    let latest = |id: String| app.auto.latest().iter().find(|e| e.id == id);
    let e = ["video", "audio", "fx"].iter().find_map(|k| latest(format!("edit.clip.{layer}.{k}")))?;
    let y = e.rect[1] + e.rect[3] / 2.0;
    let x = match time {
        Some(t) => ruler_x(app, t)?,
        None => e.rect[0] + e.rect[2] / 2.0,
    };
    Some((x, y, e.id.clone()))
}

/// The screen x of comp time `t` (seconds) on the Edit timeline's ruler, as last drawn.
pub fn ruler_x(app: &EffectcraftApp, t: f64) -> Option<f32> {
    // The ruler element's label carries "start,pps"; its time map starts 6 points in.
    let ruler = app.auto.latest().iter().find(|e| e.id == "edit.ruler")?;
    let (start, pps) = ruler.label.split_once(',').and_then(|(a, b)| Some((a.parse::<f64>().ok()?, b.parse::<f64>().ok()?)))?;
    let x = ruler.rect[0] + 6.0 + ((t - start) * pps) as f32;
    x.is_finite().then_some(x)
}

// ---------------------------------------------------------------- Alt-drag replace source

/// Whether a Project item can replace a layer's source (the same set `layer.replaceSource`
/// accepts): compositions, footage and solids; not folders, data files or 3D models.
fn replaceable_item(it: &effectcraft_engine::project::Item) -> bool {
    match &it.kind {
        ItemKind::Comp(_) | ItemKind::Solid(_) => true,
        ItemKind::Footage(f) => !matches!(f.kind, FootageKind::Data | FootageKind::Model),
        ItemKind::Folder => false,
    }
}

/// The Alt/Option-drag target: the layer under the pointer can take this item as its source, and
/// the item wouldn't put the composition inside itself.
pub(crate) fn replace_source_target(app: &EffectcraftApp, cid: ItemId, item: ItemId, lid: LayerId, comp: &Comp) -> bool {
    app.session.project.item(item).is_some_and(replaceable_item)
        && !app.session.project.comp_contains(item, cid)
        && comp
            .layer(lid)
            .is_some_and(|l| !l.switches.locked && matches!(l.source, LayerSource::Footage { .. } | LayerSource::Comp { .. } | LayerSource::Solid { .. }))
}

// ---------------------------------------------------------------- Enter: rename

/// `layer.rename` without a name (Enter): a selected effect, mask, shape group or text animator
/// renames itself in the inspector, where its row is drawn (as in After Effects); else the
/// selected clip renames on its bar.
pub fn begin_rename(app: &mut EffectcraftApp, ctx: &egui::Context) {
    let group = app.session.state.selected_props.iter().rev().find_map(|(lid, uid)| {
        let g = app.session.active_comp()?.layer(*lid)?.props.find_group(*uid).filter(|g| g.is_instance())?;
        // The field opens with the name the row draws (an effect's, translated).
        let shown = match &g.kind {
            GroupKind::Effect { effect } => crate::i18n::effects::group(effect, &g.name),
            _ => g.name.clone(),
        };
        Some((g.uid, shown, matches!(g.kind, GroupKind::Effect { .. })))
    });
    if let Some((uid, name, is_fx)) = group {
        let drawn = |id: String| app.auto.previous.iter().chain(app.auto.elements.iter()).any(|e| e.id == id);
        if is_fx && drawn(format!("effectControls.effect.{uid}.name")) {
            super::effect_controls::start_rename(ctx, uid, &name);
        } else if drawn(format!("effectControls.group.{uid}.name")) {
            super::effect_controls::start_group_rename(ctx, uid, &name);
        }
        return;
    }
    super::edit_timeline::begin_clip_rename(app, ctx);
}

// ---------------------------------------------------------------- the Timeline without a sequence

/// The Timeline panel: the active sequence's Edit timeline; with no composition open, a place to
/// drop footage that makes one; with a plain composition (only scripts and agents make one now,
/// with `sequence.convert {on: false}`), a button that gives it tracks.
pub fn show(app: &mut EffectcraftApp, ui: &mut egui::Ui, rect: Rect) {
    match app.session.active_comp().map(|c| c.edit.is_some()) {
        Some(true) => super::edit_timeline::show(app, ui, rect),
        Some(false) => plain_comp(app, ui, rect),
        None => empty_timeline(app, ui, rect),
    }
}

/// A composition without tracks: say so, and offer to make it a sequence (one undo step; the
/// picture doesn't change).
fn plain_comp(app: &mut EffectcraftApp, ui: &mut egui::Ui, rect: Rect) {
    let t = app.tokens;
    let p = ui.painter().with_clip_rect(rect);
    p.rect_filled(rect, 0.0, t.tl_bg);
    let msg = crate::i18n::tr("This timeline has no tracks yet.");
    p.text(rect.center() - vec2(0.0, 18.0), Align2::CENTER_BOTTOM, msg, Tokens::ui(12.0), t.text_dim);
    let label = crate::i18n::tr("Show it on tracks");
    let w = p.layout_no_wrap(label.to_string(), Tokens::ui(12.0), t.text).size().x + 24.0;
    let br = Rect::from_center_size(rect.center() + vec2(0.0, 4.0), vec2(w.max(120.0), 24.0));
    let resp = crate::widgets::text_button(ui, br, label, true, &t, egui::Id::unique("timeline-plain-convert"))
        .on_hover_text(crate::i18n::tr("Make it a sequence: its layers become clips on tracks, in the same order"));
    app.auto.add("timeline.convertToSequence", br, "Show it on tracks");
    if resp.clicked() {
        let comp = app.session.active_comp_id().map(|c| c.0);
        if let Err(e) = crate::menus::invoke(app, ui.ctx(), "sequence.convert", json!({"comp": comp, "on": true})) {
            app.ui.status = e;
        }
    }
}

/// No composition: a hint, and dropping footage here makes its first sequence, as dropping it on
/// the Project panel's New Composition button does.
fn empty_timeline(app: &mut EffectcraftApp, ui: &mut egui::Ui, rect: Rect) {
    let t = app.tokens;
    let ctx = ui.ctx().clone();
    ui.painter().text(rect.center(), Align2::CENTER_CENTER, crate::i18n::tr("(no timeline)"), Tokens::ui(12.0), t.text_faint);
    if let Some(crate::panels::DragPayload::Item(dragged)) = egui::DragAndDrop::payload::<crate::panels::DragPayload>(&ctx).as_deref()
        && ui.rect_contains_pointer(rect)
    {
        let items: Vec<ItemId> = crate::panels::project_drop_items(app, *dragged, None)
            .into_iter()
            .map(ItemId)
            .filter(|id| {
                app.session.project.item(*id).is_some_and(|item| match &item.kind {
                    ItemKind::Footage(footage) => footage.kind != FootageKind::Data,
                    ItemKind::Solid(_) | ItemKind::Comp(_) => true,
                    _ => false,
                })
            })
            .collect();
        if !items.is_empty() {
            ui.painter().rect_stroke(rect.shrink(2.0), 0.0, Stroke::new(2.0, t.accent), StrokeKind::Inside);
            app.auto.add("timeline.newCompDrop", rect, "Drop footage to create a composition");
            if ctx.input(|i| i.pointer.any_released()) {
                app.session.state.project_selection = items;
                if let Err(e) = crate::menus::invoke(app, &ctx, "file.newCompFromSelection", json!({})) {
                    app.ui.status = e;
                }
                egui::DragAndDrop::clear_payload(&ctx);
            }
        }
    }
}
