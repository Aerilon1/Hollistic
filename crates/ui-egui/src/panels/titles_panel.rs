//! Hollistic — the Effects panel's Titles page: a grid of title and lower-third styles. A click
//! puts the style on the timeline at the playhead (`clip.addTitle`, with its `preset` or `style`):
//! ordinary text and shape clips, linked, that the user edits like any other. Each tile shows the
//! style over a sample picture, rendered by the engine (`effectcraft_engine::previews::title`, one
//! new picture per frame).
//!
//! Automation ids: `titles.tile.<id>` (`plain`, `lowerThird`, then the style ids of
//! `titles.styles`: `boxed`, `ltNews`…).

use egui::{Align2, Color32, Rect, Sense, Stroke, StrokeKind, vec2};
use serde_json::{Value, json};

use effectcraft_engine::previews::title_styles::{STYLES, StyleGroup};
use effectcraft_engine::previews::{PREVIEW_H, PREVIEW_W};

use crate::EffectcraftApp;
use crate::theme::Tokens;

const THUMB: egui::Vec2 = vec2(128.0, 72.0);
const NAME_H: f32 = 18.0;
const TILE: egui::Vec2 = vec2(THUMB.x, THUMB.y + NAME_H);

/// A tile: its id, name and `clip.addTitle`'s parameters.
#[derive(Clone, Debug, PartialEq)]
pub struct TitleTile {
    pub id: &'static str,
    pub name: &'static str,
    pub params: Value,
}

/// The tiles of each section, in order: (section title, tiles).
pub fn sections() -> Vec<(&'static str, Vec<TitleTile>)> {
    let styles = |g: StyleGroup| STYLES.iter().filter(move |s| s.group == g).map(|s| TitleTile { id: s.id, name: s.name, params: json!({"style": s.id}) });
    let mut titles = vec![TitleTile { id: "plain", name: "Plain", params: json!({}) }];
    titles.extend(styles(StyleGroup::Title));
    let mut lower = vec![TitleTile { id: "lowerThird", name: "Name and Title", params: json!({"preset": "lowerThird"}) }];
    lower.extend(styles(StyleGroup::LowerThird));
    vec![("Titles", titles), ("Lower thirds", lower)]
}

/// The tile's picture, made once and kept for the session; at most one per frame (`budget`).
fn thumb(ctx: &egui::Context, tile: &TitleTile, budget: &mut bool) -> Option<egui::TextureHandle> {
    let key = egui::Id::unique(("title-thumb", tile.id));
    if let Some(t) = ctx.data(|d| d.get_temp::<Option<egui::TextureHandle>>(key)) {
        return t;
    }
    if !*budget {
        ctx.request_repaint();
        return None;
    }
    *budget = false;
    let tex = effectcraft_engine::previews::title(&tile.params).ok().map(|rgb| {
        let px = rgb.as_chunks::<3>().0.iter().map(|c| Color32::from_rgb(c[0], c[1], c[2])).collect();
        ctx.load_texture(format!("title-thumb-{}", tile.id), egui::ColorImage::new([PREVIEW_W, PREVIEW_H], px), egui::TextureOptions::LINEAR)
    });
    ctx.data_mut(|d| d.insert_temp(key, tex.clone()));
    ctx.request_repaint();
    tex
}

pub fn show(app: &mut EffectcraftApp, ui: &mut egui::Ui, rect: Rect) {
    let t = app.tokens;
    let ctx = ui.ctx().clone();
    ui.painter().rect_filled(rect, 0.0, t.panel_bg);
    let mut actions: Vec<(String, Value)> = vec![];
    let mut budget = true;
    ui.scope_builder(egui::UiBuilder::new().max_rect(rect.shrink(8.0)), |ui| {
        egui::ScrollArea::vertical().id_salt("titles-scroll").show(ui, |ui| {
            ui.small("Click a style to put it at the playhead. Its words and shapes are ordinary clips: double-click the words in the viewer to type.");
            for (section, tiles) in sections() {
                ui.add_space(6.0);
                ui.label(egui::RichText::new(section).strong());
                ui.add_space(4.0);
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = vec2(6.0, 6.0);
                    for tile in &tiles {
                        let (r, resp) = ui.allocate_exact_size(TILE, Sense::click());
                        let p = ui.painter();
                        p.rect_filled(r, 4.0, if resp.hovered() { t.hover } else { t.field_bg });
                        let pic = Rect::from_min_size(r.min, THUMB).shrink(2.0);
                        match thumb(&ctx, tile, &mut budget) {
                            Some(tex) => {
                                p.image(tex.id(), pic, Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)), Color32::WHITE);
                            }
                            None => {
                                p.rect_filled(pic, 2.0, t.panel_bg);
                            }
                        }
                        p.rect_stroke(r, 4.0, Stroke::new(1.0, if resp.hovered() { t.accent } else { t.accent.gamma_multiply(0.5) }), StrokeKind::Inside);
                        p.text(egui::pos2(r.center().x, r.max.y - NAME_H / 2.0), Align2::CENTER_CENTER, tile.name, Tokens::ui(11.0), t.text);
                        app.auto.add(&format!("titles.tile.{}", tile.id), r, tile.name);
                        // The second click of a double-click adds no second title.
                        if tile_click(&resp) {
                            actions.push(("clip.addTitle".into(), tile.params.clone()));
                        }
                    }
                });
            }
        });
    });
    for (id, params) in actions {
        if let Err(e) = crate::menus::invoke(app, &ctx, &id, params) {
            app.ui.status = e;
        }
    }
}

/// The click rule of the Titles and Transitions tiles: a click applies the
/// tile, the second (and third) click of a double-click doesn't apply it again (egui reports a
/// click for each press; a double-click on a Titles tile added two titles). A slow frame that
/// holds both clicks of a double-click still applies it once (its first click is in it).
pub fn tile_click(resp: &egui::Response) -> bool {
    if !resp.clicked() {
        return false;
    }
    let count = if resp.triple_clicked() {
        3
    } else if resp.double_clicked() {
        2
    } else {
        // A single click (or a screen reader's, which has no pointer events).
        return true;
    };
    let released = resp
        .ctx
        .input(|i| i.events.iter().filter(|e| matches!(e, egui::Event::PointerButton { button: egui::PointerButton::Primary, pressed: false, .. })).count());
    released >= count
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_tile_has_its_own_id_and_the_sections_hold_the_styles() {
        let all: Vec<TitleTile> = sections().into_iter().flat_map(|(_, t)| t).collect();
        assert_eq!(all.len(), STYLES.len() + 2);
        let ids: std::collections::HashSet<&str> = all.iter().map(|t| t.id).collect();
        assert_eq!(ids.len(), all.len());
        let (_, lower) = &sections()[1];
        assert!(lower.len() >= 7 && lower.iter().skip(1).all(|t| t.id.starts_with("lt")));
    }
}
