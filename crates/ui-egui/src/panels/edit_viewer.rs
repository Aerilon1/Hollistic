//! The Composition viewer as a sequence's program monitor (Edit view).
//!
//! Right-click a clip in the picture for the Edit view's clip menu, a click picks the clip you see
//! (not the adjustment layer above everything, not a caption you didn't click) and its linked
//! parts with it, and footage dropped on the picture becomes a clip at the playhead. The Layer
//! view keeps upstream's behaviour: every function here is a no-op outside Edit view. `viewer.rs`
//! and `viewer_drop.rs` only call in here.

use effectcraft_engine::commands::footage_marks;
use effectcraft_engine::project::edit_sequence::{self, BarKind};
use effectcraft_engine::project::{Comp, FootageKind, ItemId, ItemKind, Layer, LayerId};
use effectcraft_engine::render::EvalCtx;
use effectcraft_engine::time::Tick;
use egui::{Align2, Color32, Pos2, Stroke, StrokeKind, vec2};
use serde_json::{Value, json};

use super::DragPayload;
use super::edit_timeline::{self, edit_view};
use super::viewer::{ViewerMap, layer_quad, layers_at};
use crate::EffectcraftApp;
use crate::theme::Tokens;

fn is_fx(comp: &Comp, id: LayerId) -> bool {
    comp.layer(id).is_some_and(|l| edit_sequence::is_fx(l) || edit_sequence::is_adjustment_clip(l)) // Adjustment clips: picked only over nothing else
}

/// `hits` (layers under a point, front to back) in the order the Edit view picks them: clips and
/// captions in stack order (a caption is only a hit inside its glyph box, [`layers_at`], and a clip
/// above it covers it), then the FX lane's adjustment layers; clips that are only sound are left
/// out. Outside Edit view the order is unchanged. Runs after upstream's vertex-first rule (path vertices are decided before any layer
/// is picked).
pub(crate) fn order_hits(app: &EffectcraftApp, comp: &Comp, hits: Vec<LayerId>) -> Vec<LayerId> {
    if !edit_view(app) {
        return hits;
    }
    // A clip that is only sound has no picture to click.
    let sound_only = |id: &LayerId| comp.layer(*id).and_then(|l| l.clip.as_ref()).is_some_and(|c| c.video.is_none() && c.audio.is_some());
    let (mut front, behind): (Vec<LayerId>, Vec<LayerId>) = hits.into_iter().filter(|id| !sound_only(id)).partition(|id| !is_fx(comp, *id));
    front.extend(behind);
    front
}

/// What a press picks from `hits`: [`order_hits`], and in Edit view an FX layer only when nothing
/// else is under the point (so a selected adjustment layer can't shadow the clip you see).
pub(crate) fn pick_hits(app: &EffectcraftApp, comp: &Comp, hits: Vec<LayerId>) -> Vec<LayerId> {
    let mut ordered = order_hits(app, comp, hits);
    if edit_view(app) && ordered.iter().any(|id| !is_fx(comp, *id)) {
        ordered.retain(|id| !is_fx(comp, *id));
    }
    ordered
}

/// The layers a plain click on `hit` selects: in Edit view the clip with its linked parts (a viewer
/// drag then moves the group); otherwise just the layer. Shift toggles the one layer (callers).
pub(crate) fn with_links(app: &EffectcraftApp, comp: &Comp, hit: LayerId) -> Vec<u64> {
    if edit_view(app) { edit_timeline::linked(comp, &[hit.0]) } else { vec![hit.0] }
}

/// Whether the marquee may select `l`: not captions or FX layers in Edit view (a marquee over the
/// picture selected every caption page and the adjustment layer with the clips).
pub(crate) fn marquee_ok(app: &EffectcraftApp, l: &Layer) -> bool {
    !edit_view(app) || !(edit_sequence::is_fx(l) || edit_sequence::is_adjustment_clip(l) || l.caption.is_some())
}

/// The caption layer a click at comp point `cpt` is on: the first non-FX layer under it, when that
/// is a caption (its glyph box only; a clip in front of it wins). For double-click editing in the
/// viewer, which must not add a hit test of its own.
pub fn caption_at(app: &EffectcraftApp, ectx: &EvalCtx, cpt: [f64; 2]) -> Option<LayerId> {
    let hits = order_hits(app, ectx.comp, layers_at(ectx, cpt).map(|l| l.id).collect());
    hits.into_iter().find(|id| !is_fx(ectx.comp, *id)).filter(|id| ectx.comp.layer(*id).is_some_and(|l| l.caption.is_some()))
}

fn menu_layer_id(comp: u64) -> egui::Id {
    egui::Id::unique(("viewer-menu-layer", comp))
}

/// A right-click in the viewer picked `layer` (None: empty picture); the menu reads it.
pub(crate) fn remember_menu_layer(ui: &egui::Ui, comp: u64, layer: Option<LayerId>) {
    ui.data_mut(|d| d.insert_temp(menu_layer_id(comp), layer.map(|l| l.0)));
}

/// The viewer's right-click menu in Edit view: the clip menu of the clip that was clicked (or of
/// the first selected clip when the picture was empty). False outside Edit view or with no clip
/// to show (the caller draws the Layer menu).
pub(crate) fn clip_menu(ui: &mut egui::Ui, app: &EffectcraftApp, comp: &Comp, cid: u64, selected: &[u64], actions: &mut Vec<(String, Value)>) -> bool {
    if !edit_view(app) {
        return false;
    }
    let clicked = ui.data(|d| d.get_temp::<Option<u64>>(menu_layer_id(cid))).flatten();
    let Some(layer) = clicked.filter(|l| comp.layer(LayerId(*l)).is_some()).or(selected.first().copied()) else { return false };
    // The clip menu is taller than a short window: it scrolls, as the
    // timeline's does, leaving room for the viewer's own rows around it (Select, Copy Frame,
    // Composition Settings).
    let max_h = (ui.ctx().content_rect().height() - 140.0).max(160.0);
    egui::ScrollArea::vertical()
        .max_height(max_h)
        .min_scrolled_height(max_h)
        .show(ui, |ui| edit_timeline::clip_menu_for(ui, app, comp, LayerId(layer), actions));
    true
}

/// The first video lane under a drop at `at`: that of the clip you see there, else V1 (0).
fn drop_lane(app: &EffectcraftApp, ectx: &EvalCtx, at: [f64; 2]) -> u16 {
    let comp = ectx.comp;
    pick_hits(app, comp, layers_at(ectx, at).map(|l| l.id).collect())
        .iter()
        .filter_map(|id| comp.layer(*id))
        .find_map(|l| l.clip.as_ref().and_then(|c| c.video))
        .unwrap_or(0)
}

/// How long `clip.add` makes a clip of `item`: its saved In / Out marks, else the whole source
/// (a still or a solid lasts the import preference's still length).
pub(crate) fn item_span(app: &EffectcraftApp, comp: &Comp, item: u64) -> Tick {
    // pub(crate), the drop ghost
    let project = &app.session.project;
    let id = ItemId(item);
    let still = Tick::from_seconds_f64(app.session.prefs.editing.still_seconds(app.session.prefs.import.still_seconds));
    let full = match project.item(id).map(|i| &i.kind) {
        Some(ItemKind::Comp(c)) => c.duration,
        Some(ItemKind::Footage(f)) if f.kind == FootageKind::Still => still,
        Some(ItemKind::Footage(f)) => Tick(f.play_duration().0.saturating_mul(i64::from(f.loop_count.max(1)))),
        Some(ItemKind::Solid(_)) => still,
        _ => Tick::ZERO,
    }
    .max(Tick::ZERO);
    let (a, b) =
        footage_marks::footage_marks_range(project, id).map_or((Tick::ZERO, full), |(a, b)| (a.max(Tick::ZERO).min(full), b.max(Tick::ZERO).min(full)));
    comp.frame_rate.snap_nearest(b - a).max(comp.frame_rate.frame_duration())
}

/// Where a drop at `at` goes: (video lane, playhead frame, "insert" / "overwrite").
fn target(app: &EffectcraftApp, ectx: &EvalCtx, at: [f64; 2], mods: egui::Modifiers) -> Option<(u16, Tick, &'static str)> {
    let edit = ectx.comp.edit.as_ref()?;
    Some((drop_lane(app, ectx, at), ectx.comp.frame_rate.snap_nearest(ectx.time), edit_timeline::drop_mode(edit, mods)))
}

/// What dropping `payload` at comp point `at` does in Edit view, as commands: a Project item (or
/// every item of a selection that was dragged, in Project order, end to end) becomes a clip at the
/// playhead on the track of the clip under the pointer (V1 over empty picture); an effect goes on
/// the clip you see there. `None`: not in Edit view, or a payload this doesn't handle (files import
/// first: [`drop`]).
pub(crate) fn drop_actions(
    app: &EffectcraftApp,
    ectx: &EvalCtx,
    at: [f64; 2],
    payload: &DragPayload,
    mods: egui::Modifiers,
) -> Option<Vec<(&'static str, Value)>> {
    if !edit_view(app) {
        return None;
    }
    match payload {
        DragPayload::Effect(effect) => {
            let hit = pick_hits(app, ectx.comp, layers_at(ectx, at).map(|l| l.id).collect()).first().copied();
            Some(hit.map(|l| ("effect.apply", json!({"effect": effect, "layers": [l.0]}))).into_iter().collect())
        }
        // upstream's animation preset drag goes on the clip under the pointer too.
        DragPayload::Preset { preset, .. } => {
            let hit = pick_hits(app, ectx.comp, layers_at(ectx, at).map(|l| l.id).collect()).first().copied();
            Some(hit.map(|l| preset.apply_to(l.0)).into_iter().collect())
        }
        DragPayload::Item(item) => {
            let (lane, time, mode) = target(app, ectx, at, mods)?;
            let items = super::droppable_into_active(&app.session, super::project_drop_items(app, *item, app.session.state.active_comp));
            let mut t = time;
            let mut steps = Vec::with_capacity(items.len());
            for it in items {
                steps.push(edit_timeline::add_params(it, BarKind::Video, lane, t.seconds(), mode));
                t += item_span(app, ectx.comp, it);
            }
            if steps.len() == 1 {
                return steps.pop().map(|p| vec![("clip.add", p)]);
            }
            // Several: one undo step.
            let steps: Vec<Value> = steps.into_iter().map(|p| json!({"command": "clip.add", "params": p})).collect();
            Some(vec![("engine.batch", json!({"label": "Add Clips", "steps": steps}))])
        }
        DragPayload::Files(_) | DragPayload::Property { .. } | DragPayload::CutTransition { .. } => None,
    }
}

/// Something dragged over the viewer in Edit view: shows where it goes and, on release, does it
/// ([`drop_actions`]; files import in the background and become clips when the import is done).
/// False when this isn't Edit view's business (the caller does upstream's drop).
pub(crate) fn drop(
    app: &mut EffectcraftApp,
    ui: &egui::Ui,
    painter: &egui::Painter,
    map: &ViewerMap,
    ectx: &EvalCtx,
    payload: &DragPayload,
    ptr: Pos2,
) -> bool {
    if !edit_view(app) || matches!(payload, DragPayload::Property { .. }) {
        return false;
    }
    let ctx = ui.ctx().clone();
    let mods = ctx.input(|i| i.modifiers);
    let released = ctx.input(|i| i.pointer.any_released());
    let at = map.to_comp(ptr);
    let stroke = Stroke::new(2.0, app.tokens.accent);
    if matches!(payload, DragPayload::Effect(_) | DragPayload::Preset { .. }) {
        // The clip you see under the pointer is outlined.
        if let Some(l) = pick_hits(app, ectx.comp, layers_at(ectx, at).map(|l| l.id).collect()).first().and_then(|id| ectx.comp.layer(*id))
            && let Some((_, q, _)) = layer_quad(ectx, l)
        {
            painter.add(egui::Shape::closed_line(q.iter().map(|c| map.to_screen(*c)).collect(), stroke));
        }
    } else if let Some((lane, _, mode)) = target(app, ectx, at, mods) {
        painter.rect_stroke(map.area, 0.0, stroke, StrokeKind::Inside);
        let hint = crate::i18n::tr_args("Adds to V{} at the playhead ({})", &[&(u32::from(lane) + 1), &crate::i18n::tr(mode)]);
        let at_hint = ptr + vec2(14.0, -14.0);
        painter.text(at_hint + vec2(1.0, 1.0), Align2::LEFT_BOTTOM, &hint, Tokens::ui(11.0), Color32::BLACK);
        painter.text(at_hint, Align2::LEFT_BOTTOM, &hint, Tokens::ui(11.0), Color32::WHITE);
    }
    if released {
        egui::DragAndDrop::clear_payload(&ctx);
        if let DragPayload::Files(paths) = payload {
            if let Some((lane, time, mode)) = target(app, ectx, at, mods) {
                edit_timeline::import_and_add(app, &ctx, paths, BarKind::Video, lane, time.seconds(), mode);
            }
        } else {
            for (id, params) in drop_actions(app, ectx, at, payload, mods).unwrap_or_default() {
                if let Err(e) = crate::menus::invoke(app, &ctx, id, params) {
                    app.ui.status = e;
                }
            }
        }
    }
    true
}
