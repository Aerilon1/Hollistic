//! The Effects panel's Filters tab, a CapCut-style grid of colour
//! filters. Each tile shows a small sample picture through the filter; a click adds the filter to
//! the selected clips (`effect.applyFilter`: Apply Color LUT reading the built-in LUT, named after
//! the filter, so the Inspector shows it and it can be turned off or removed like any effect).
//! Automation ids: `filters.tile.<id>`.

use egui::{Align2, Rect, Sense, Stroke, StrokeKind, pos2, vec2};
use serde_json::json;

use crate::EffectcraftApp;
use crate::i18n::tr;
use crate::theme::Tokens;
use effectcraft_engine::effects::filters::{FILTERS, grade};

const THUMB: egui::Vec2 = vec2(84.0, 52.0);
const NAME_H: f32 = 18.0;
/// The sample picture's size in pixels.
const SAMPLE: [usize; 2] = [84, 52];

/// A small original sample picture (sky, sun, skin tone, grass), straight colour 0-1.
fn sample(x: usize, y: usize) -> [f32; 3] {
    let (w, h) = (SAMPLE[0] as f32, SAMPLE[1] as f32);
    let (u, v) = (x as f32 / w, y as f32 / h);
    let sun = ((u - 0.75).powi(2) + (v - 0.28).powi(2)).sqrt();
    let face = ((u - 0.3).powi(2) * 1.6 + (v - 0.5).powi(2)).sqrt();
    if face < 0.17 {
        [0.86, 0.64, 0.52]
    } else if v > 0.72 {
        let k = (v - 0.72) / 0.28;
        [0.22 + 0.1 * k, 0.5 - 0.15 * k, 0.18]
    } else if sun < 0.09 {
        [1.0, 0.86, 0.45]
    } else {
        [0.35 + 0.45 * v, 0.55 + 0.25 * v, 0.9 - 0.2 * v]
    }
}

/// Filter `id`'s tile picture, made once per id and kept for the session.
fn thumb(ctx: &egui::Context, id: &str) -> Option<egui::TextureHandle> {
    let key = egui::Id::unique(("filters-thumb", id));
    if let Some(t) = ctx.data(|d| d.get_temp::<egui::TextureHandle>(key)) {
        return Some(t);
    }
    let mut px = Vec::with_capacity(SAMPLE[0] * SAMPLE[1]);
    for y in 0..SAMPLE[1] {
        for x in 0..SAMPLE[0] {
            let c = grade(id, sample(x, y))?;
            let b = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
            px.push(egui::Color32::from_rgb(b(c[0]), b(c[1]), b(c[2])));
        }
    }
    let img = egui::ColorImage::new(SAMPLE, px);
    let tex = ctx.load_texture(format!("filter-{id}"), img, egui::TextureOptions::LINEAR);
    ctx.data_mut(|d| d.insert_temp(key, tex.clone()));
    Some(tex)
}

pub fn show(app: &mut EffectcraftApp, ui: &mut egui::Ui, rect: Rect) {
    let t = app.tokens;
    let ctx = ui.ctx().clone();
    ui.painter().rect_filled(rect, 0.0, t.panel_bg);
    let mut picked: Option<&'static str> = None;
    ui.scope_builder(egui::UiBuilder::new().max_rect(rect.shrink(8.0)), |ui| {
        egui::ScrollArea::vertical().id_salt("filters-scroll").show(ui, |ui| {
            ui.small(tr("Click a filter to add it to the selected clips. Change or remove it in the Inspector."));
            ui.add_space(6.0);
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = vec2(6.0, 6.0);
                for (id, name) in FILTERS {
                    let shown = tr(name);
                    let (r, resp) = ui.allocate_exact_size(vec2(THUMB.x, THUMB.y + NAME_H), Sense::click());
                    let p = ui.painter();
                    let pic = Rect::from_min_size(r.min, THUMB);
                    if let Some(tex) = thumb(&ctx, id) {
                        p.image(tex.id(), pic, Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)), egui::Color32::WHITE);
                    }
                    let edge = if resp.hovered() || resp.has_focus() { Stroke::new(2.0, t.accent) } else { Stroke::new(1.0, t.separator) };
                    p.rect_stroke(pic, 4.0, edge, StrokeKind::Inside);
                    p.text(pos2(r.center().x, pic.max.y + NAME_H / 2.0), Align2::CENTER_CENTER, shown, Tokens::ui(11.0), t.text);
                    crate::a11y::button(&resp, shown, true);
                    app.auto.add(&format!("filters.tile.{id}"), r, name);
                    if resp.clicked() {
                        picked = Some(id);
                    }
                }
            });
        });
    });
    let Some(id) = picked else { return };
    let layers: Vec<u64> = app.session.state.selected_layers.iter().map(|l| l.0).collect();
    if layers.is_empty() {
        app.ui.status = tr("Select a clip to add the filter to").to_string();
        return;
    }
    if let Err(e) = crate::menus::invoke(app, &ctx, "effect.applyFilter", json!({"filter": id, "layers": layers})) {
        app.ui.status = e;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_filter_has_a_thumbnail() {
        let ctx = egui::Context::default();
        for (id, _) in FILTERS {
            assert!(thumb(&ctx, id).is_some(), "{id}");
        }
        assert!(thumb(&ctx, "nope").is_none());
    }
}
