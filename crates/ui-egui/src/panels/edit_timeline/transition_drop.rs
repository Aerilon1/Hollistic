//! A Transitions-panel tile dragged over the Edit timeline: the cut or clip edge
//! under the pointer lights up (`edit.dropTarget`) and the drop puts the tile there.

use super::*;
use crate::panels::transitions_panel::Tile;

/// Where a tile would go: (clip, out edge, the band to light up).
fn target(comp: &Comp, hits: &[(Rect, Bar)], tile: Tile, pos: Pos2) -> Option<(LayerId, bool, Rect)> {
    let (r, b) = hits.iter().rev().find(|(r, b)| b.kind != BarKind::Fx && r.contains(pos))?;
    let l = comp.layer(b.layer)?;
    let out = match tile {
        Tile::FadeIn => false,
        Tile::FadeOut => true,
        Tile::Cut(_) => pos.x >= r.center().x,
    };
    if !tile.is_fade() {
        // A cut: a clip before this one on its track (ending at or over its in point), or after it.
        let cut = if out {
            effectcraft_engine::commands::edit_tracks::next_on_track(comp, l.id).is_some()
        } else {
            hits.iter()
                .filter_map(|(_, o)| (o.kind == b.kind && o.lane == b.lane && o.layer != b.layer).then(|| comp.layer(o.layer)).flatten())
                .any(|o| o.in_point < l.in_point && o.out_point >= l.in_point)
        };
        if !cut {
            return None;
        }
    }
    let x = if out { r.max.x } else { r.min.x };
    Some((l.id, out, Rect::from_min_max(pos2(x - 6.0, r.min.y), pos2(x + 6.0, r.max.y))))
}

pub(super) fn transition_drop(
    app: &mut EffectcraftApp,
    ctx: &egui::Context,
    p: &egui::Painter,
    comp: &Comp,
    hits: &[(Rect, Bar)],
    lanes_rect: Rect,
    accent: Color32,
    actions: &mut Vec<(String, Value)>,
) {
    let Some(payload) = egui::DragAndDrop::payload::<crate::panels::DragPayload>(ctx) else { return };
    let crate::panels::DragPayload::CutTransition { tile, .. } = payload.as_ref() else { return };
    let Some(pos) = ctx.input(|i| i.pointer.hover_pos()).filter(|p| lanes_rect.contains(*p)) else { return };
    let hit = target(comp, hits, *tile, pos);
    if let Some((layer, out, band)) = hit {
        let p = p.with_clip_rect(lanes_rect);
        p.rect_filled(band, 2.0, accent.gamma_multiply(0.45));
        p.rect_stroke(band, 2.0, Stroke::new(2.0, accent), StrokeKind::Inside);
        app.auto.add("edit.dropTarget", band, &format!("{} {}", if out { "out" } else { "in" }, layer.0));
    }
    if ctx.input(|i| i.pointer.any_released()) {
        if let Some((layer, out, _)) = hit {
            actions.push(super::transition_fit::with_align(ctx, tile.command(layer.0, out, app.session.prefs.editing.transition_s)));
        }
        egui::DragAndDrop::clear_payload(ctx);
    }
}
