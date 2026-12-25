//! The caption font picker of the Style tab's Text section (and of the
//! quote look, which the same section edits): a button showing the font, and a searchable list
//! of the installed families (`text::fonts::families()`, read once), each name drawn in its own
//! face. A name is rasterised once per family (the text crate's outlines, filled here into a small
//! alpha texture) and only for the rows on screen. Automation ids: `captions.font` (the button),
//! `captions.font.search`, `captions.font.<family>`.

use std::sync::Arc;

use egui::{Color32, Rect, Sense, Stroke, pos2, vec2};

use crate::EffectcraftApp;
use crate::i18n::tr;

/// A name's image height and baseline (px), and its widest.
const H: usize = 22;
const BASELINE: f64 = 16.0;
const MAX_W: usize = 230;
const ROW_H: f32 = 24.0;

/// The installed families with their styles (read once a session: the system scan is slow).
pub(crate) fn families(ctx: &egui::Context) -> Arc<Vec<(String, Vec<String>)>> {
    let id = egui::Id::unique("captions-font-families");
    if let Some(f) = ctx.data(|d| d.get_temp::<Arc<Vec<(String, Vec<String>)>>>(id)) {
        return f;
    }
    let f = Arc::new(effectcraft_engine::text::fonts::families());
    ctx.data_mut(|d| d.insert_temp(id, f.clone()));
    f
}

/// The styles of `family` (empty when it isn't installed).
pub(crate) fn styles_of(ctx: &egui::Context, family: &str) -> Vec<String> {
    families(ctx).iter().find(|(f, _)| f.eq_ignore_ascii_case(family)).map(|(_, s)| s.clone()).unwrap_or_default()
}

/// The families whose name contains `query` (any case; an empty query keeps all).
pub(crate) fn matching<'a>(all: &'a [(String, Vec<String>)], query: &str) -> Vec<&'a str> {
    let q = query.trim().to_lowercase();
    all.iter().map(|(f, _)| f.as_str()).filter(|f| q.is_empty() || f.to_lowercase().contains(&q)).collect()
}

/// `text` set in `family` at 15 px as a white alpha mask `H` px tall (its baseline at
/// [`BASELINE`]), at most [`MAX_W`] wide; `None` when it draws nothing. Filled with the non-zero
/// rule, four sub-rows a pixel, exact coverage across.
pub(crate) fn raster(family: &str, text: &str) -> Option<egui::ColorImage> {
    use kurbo::PathEl;
    let st = effectcraft_keyframe::text_doc::CharStyle { font: family.to_string(), size: 15.0, ..Default::default() };
    let mut polys: Vec<Vec<(f64, f64)>> = vec![];
    let mut x = 1.0;
    for ch in text.chars() {
        if x > MAX_W as f64 {
            break;
        }
        let (path, adv) = effectcraft_text::char_glyph_style(&st, ch);
        let mut cur: Vec<(f64, f64)> = vec![];
        kurbo::flatten(&path, 0.15, |el| match el {
            PathEl::MoveTo(p) => {
                if cur.len() > 2 {
                    polys.push(std::mem::take(&mut cur));
                }
                cur = vec![(p.x + x, p.y)];
            }
            PathEl::LineTo(p) => cur.push((p.x + x, p.y)),
            PathEl::ClosePath => {
                if cur.len() > 2 {
                    polys.push(std::mem::take(&mut cur));
                }
                cur.clear();
            }
            _ => {}
        });
        if cur.len() > 2 {
            polys.push(cur);
        }
        x += if adv.is_finite() { adv.max(0.0) } else { 0.0 };
    }
    let w = (x.ceil() as usize + 1).clamp(2, MAX_W);
    let mut alpha = vec![0.0f32; w * H];
    let mut xs: Vec<(f64, i32)> = vec![];
    for py in 0..H {
        for sub in 0..4 {
            let yy = py as f64 + (sub as f64 + 0.5) / 4.0 - BASELINE;
            xs.clear();
            for poly in &polys {
                for (i, a) in poly.iter().enumerate() {
                    let Some(b) = poly.get((i + 1) % poly.len()) else { continue };
                    if (a.1 <= yy) != (b.1 <= yy) {
                        let t = (yy - a.1) / (b.1 - a.1);
                        xs.push((a.0 + t * (b.0 - a.0), if b.1 > a.1 { 1 } else { -1 }));
                    }
                }
            }
            xs.sort_by(|a, b| a.0.total_cmp(&b.0));
            let mut wind = 0;
            let mut start = 0.0;
            for (xx, d) in &xs {
                let before = wind;
                wind += d;
                if before == 0 && wind != 0 {
                    start = *xx;
                } else if before != 0 && wind == 0 {
                    let (x0, x1) = (start.max(0.0), xx.min(w as f64));
                    let mut px = x0.floor() as usize;
                    while (px as f64) < x1 && px < w {
                        let cover = (x1.min(px as f64 + 1.0) - x0.max(px as f64)).max(0.0);
                        if let Some(a) = alpha.get_mut(py * w + px) {
                            *a += 0.25 * cover as f32;
                        }
                        px += 1;
                    }
                }
            }
        }
    }
    if alpha.iter().all(|a| *a <= 0.0) {
        return None;
    }
    let px: Vec<Color32> = alpha.iter().map(|a| Color32::from_white_alpha((a.clamp(0.0, 1.0) * 255.0).round() as u8)).collect();
    Some(egui::ColorImage::new([w, H], px))
}

/// `family`'s name in its own face: made the first time it is shown, then kept.
fn sample(ctx: &egui::Context, family: &str) -> Option<egui::TextureHandle> {
    let id = egui::Id::unique(("captions-font-sample", family));
    if let Some(t) = ctx.data(|d| d.get_temp::<Option<egui::TextureHandle>>(id)) {
        return t;
    }
    let tex = raster(family, family).map(|img| ctx.load_texture(format!("captions-font-{family}"), img, egui::TextureOptions::LINEAR));
    ctx.data_mut(|d| d.insert_temp(id, tex.clone()));
    tex
}

/// Draw `family`'s name in its face at the left of `rect` (plain text when it draws nothing).
fn draw_name(ui: &egui::Ui, rect: Rect, family: &str, colour: Color32) {
    let p = ui.painter().with_clip_rect(rect.intersect(ui.clip_rect()));
    match sample(ui.ctx(), family) {
        Some(t) => {
            let size = t.size_vec2();
            let r = Rect::from_min_size(pos2(rect.min.x, rect.center().y - size.y / 2.0), size);
            p.image(t.id(), r, Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)), colour);
        }
        None => {
            p.text(rect.left_center(), egui::Align2::LEFT_CENTER, family, egui::FontId::proportional(12.0), colour);
        }
    }
}

#[derive(Clone, Default)]
struct Picker {
    open: bool,
    query: String,
    /// Just opened: the search takes the keyboard.
    fresh: bool,
}

/// The font button for `current`, and its list while open; the family picked.
pub fn show(app: &mut EffectcraftApp, ui: &mut egui::Ui, current: &str) -> Option<String> {
    let t = app.tokens;
    let id = egui::Id::unique("captions-font-picker");
    let mut st: Picker = ui.data(|d| d.get_temp(id)).unwrap_or_default();
    let (rect, resp) = ui.allocate_exact_size(vec2(180.0, 22.0), Sense::click());
    ui.painter().rect_filled(rect, 3.0, if resp.hovered() { t.hover } else { t.field_bg });
    ui.painter().rect_stroke(rect, 3.0, Stroke::new(1.0, t.field_border), egui::StrokeKind::Inside);
    draw_name(ui, rect.shrink2(vec2(6.0, 0.0)), current, t.text);
    app.auto.add("captions.font", rect, current);
    if resp.clicked() {
        st = Picker { open: !st.open, query: String::new(), fresh: true };
    }
    let mut chosen = None;
    if st.open {
        let all = families(ui.ctx());
        let area = egui::Area::new(id.with("area")).order(egui::Order::Foreground).fixed_pos(rect.left_bottom() + vec2(0.0, 2.0)).show(ui.ctx(), |ui| {
            egui::Frame::popup(ui.style()).show(ui, |ui| {
                ui.set_width(250.0);
                let s = ui.add(egui::TextEdit::singleline(&mut st.query).desired_width(240.0).hint_text(tr("Search fonts")));
                app.auto.add("captions.font.search", s.rect, "Search fonts");
                if std::mem::take(&mut st.fresh) {
                    s.request_focus();
                }
                let shown = matching(&all, &st.query);
                if shown.is_empty() {
                    ui.label(tr("No matching fonts"));
                }
                egui::ScrollArea::vertical().id_salt(id.with("list")).max_height(ROW_H * 10.0).show_rows(ui, ROW_H, shown.len(), |ui, range| {
                    for f in shown.get(range).unwrap_or_default() {
                        let (r, row) = ui.allocate_exact_size(vec2(240.0, ROW_H), Sense::click());
                        if *f == current {
                            ui.painter().rect_filled(r, 2.0, t.row_selected);
                        } else if row.hovered() {
                            ui.painter().rect_filled(r, 2.0, t.hover);
                        }
                        draw_name(ui, r.shrink2(vec2(6.0, 0.0)), f, t.text);
                        app.auto.add(&format!("captions.font.{f}"), r, f);
                        if row.on_hover_text(*f).clicked() {
                            chosen = Some(f.to_string());
                        }
                    }
                });
            });
        });
        let outside = crate::widgets::pressed_outside(ui.ctx(), &area.response) && !ui.input(|i| i.pointer.interact_pos().is_some_and(|p| rect.contains(p)));
        if chosen.is_some() || outside || ui.input(|i| i.key_pressed(egui::Key::Escape)) {
            st.open = false;
        }
    }
    ui.data_mut(|d| d.insert_temp(id, st));
    chosen.filter(|f| f != current)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The bundled Inter draws its name; a filter keeps only the families that contain the query.
    #[test]
    fn a_family_name_rasterises_in_its_face_and_filters() {
        let img = raster("Inter", "Inter").expect("Inter draws");
        assert_eq!(img.size[1], H);
        assert!(img.pixels.iter().any(|p| p.a() > 200), "solid strokes");
        assert!(img.pixels.iter().any(|p| p.a() == 0), "and gaps");
        let all = vec![("Inter".to_string(), vec![]), ("Arial".to_string(), vec![]), ("Noto Sans".to_string(), vec![])];
        assert_eq!(matching(&all, "inter"), ["Inter"]);
        assert_eq!(matching(&all, " "), ["Inter", "Arial", "Noto Sans"]);
        assert!(raster("Inter", " ").is_none(), "a space draws nothing");
    }
}
