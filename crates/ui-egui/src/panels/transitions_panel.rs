//! Window ▸ Transitions: tiles to drop onto the Edit view's cuts and clip edges.
//!
//! Cross Dissolve, Dip (to the background, black or white), Wipe and Push in four directions go
//! onto a cut (`clip.transition`); Fade In / Fade Out onto a clip's start / end (`clip.fade`).
//! Hollistic: then Zoom In / Out, Spin, Blur Dissolve, Slide, Whip Pan, Glitch, Light Flash,
//! Circle Open / Close, the two Splits, Cube, Cross Zoom and Ripple (the directed ones in four
//! directions). Each tile shows its transition half way, rendered from two sample pictures
//! (`effectcraft_engine::previews`, one new picture per frame). Automation ids:
//! `transitions.tile.<id>` ([`Tile::id`]: `zoomIn`, `slide.left`, `dip.black`…).
//! Drag a tile onto the Edit timeline ([`DragPayload::CutTransition`]: the timeline shows the
//! target, `edit.dropTarget`), or double-click it to apply it to the selected clip's in point (a
//! fade to the selected clips). New transitions get the default length (Settings ▸ Editing,
//! editable here). A second group lists upstream's built-in Transitions animation presets, which
//! animate the selected layer instead (`anim.applyBuiltinPreset`). Hollistic (In / Out animations):
//! a button opens the Animations panel (`transitions.animations`).

use egui::{Align2, Color32, Rect, Sense, Stroke, StrokeKind, vec2};
use serde_json::{Value, json};

use effectcraft_engine::project::edit_sequence::{Direction, Transition, TransitionKind};

use super::DragPayload;
use crate::EffectcraftApp;
use crate::theme::Tokens;

/// What a tile puts on a clip.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Tile {
    /// A transition on a cut (its kind, direction and colour).
    Cut(Transition),
    FadeIn,
    FadeOut,
}

impl Tile {
    /// Every tile, in the panel's order (the fades next to the dissolve: the ones used most).
    pub fn all() -> Vec<Tile> {
        let cut = |kind, direction, colour| Tile::Cut(Transition { kind, direction, colour, ..Transition::default() });
        let mut v = vec![
            cut(TransitionKind::Dissolve, Direction::Left, None),
            Tile::FadeIn,
            Tile::FadeOut,
            cut(TransitionKind::DipToColour, Direction::Left, None),
            cut(TransitionKind::DipToColour, Direction::Left, Some([0.0; 3])),
            cut(TransitionKind::DipToColour, Direction::Left, Some([1.0; 3])),
        ];
        // Hollistic: then every other kind, the ones with a direction in all four.
        for kind in TransitionKind::ALL.into_iter().filter(|k| !matches!(k, TransitionKind::Dissolve | TransitionKind::DipToColour)) {
            if kind.directed() {
                v.extend(Direction::ALL.into_iter().map(|d| cut(kind, d, None)));
            } else {
                v.push(cut(kind, Direction::Left, None));
            }
        }
        v
    }

    /// Hollistic: what the tile's picture shows: `clip.transition`'s kind, direction and colour
    /// (`None` for the fades, drawn as a ramp).
    pub fn preview_params(self) -> Option<Value> {
        let Tile::Cut(_) = self else { return None };
        let (_, mut p) = self.command(0, false, 1.0);
        if let Some(o) = p.as_object_mut() {
            o.remove("layer");
            o.remove("length");
        }
        Some(p)
    }

    pub fn name(self) -> String {
        match self {
            Tile::Cut(t) => match (t.kind, t.colour) {
                (TransitionKind::Dissolve, _) => "Cross Dissolve".into(),
                (TransitionKind::DipToColour, None) => "Dip".into(),
                (TransitionKind::DipToColour, Some(c)) if c == [0.0; 3] => "Dip to Black".into(),
                (TransitionKind::DipToColour, Some(_)) => "Dip to White".into(),
                // The arrow only on a kind with a direction (as `id`).
                (k, _) if k.directed() => format!("{} {}", k.label(), t.direction.arrow()),
                (k, _) => k.label().into(),
            },
            Tile::FadeIn => "Fade In".into(),
            Tile::FadeOut => "Fade Out".into(),
        }
    }

    /// The automation id's end (`transitions.tile.<id>`).
    pub fn id(self) -> String {
        match self {
            Tile::Cut(t) => match (t.kind, t.colour) {
                (TransitionKind::DipToColour, None) => "dip".into(),
                (TransitionKind::DipToColour, Some(c)) if c == [0.0; 3] => "dip.black".into(),
                (TransitionKind::DipToColour, Some(_)) => "dip.white".into(),
                (k, _) if k.directed() => format!("{}.{}", k.id(), t.direction.id()),
                (k, _) => k.id().into(),
            },
            Tile::FadeIn => "fadeIn".into(),
            Tile::FadeOut => "fadeOut".into(),
        }
    }

    pub fn is_fade(self) -> bool {
        matches!(self, Tile::FadeIn | Tile::FadeOut)
    }

    /// The command that puts the tile on clip `layer`: a transition on its in edge (`out`: on the
    /// cut at its out edge), a fade on its start / end; `len` seconds.
    pub fn command(self, layer: u64, out: bool, len: f64) -> (String, Value) {
        match self {
            Tile::Cut(t) => {
                let mut p = json!({"layer": layer, "kind": t.kind.id(), "length": len});
                if out {
                    p["edge"] = json!("out");
                }
                if t.kind.directed() {
                    p["direction"] = json!(t.direction.id());
                }
                if t.kind == TransitionKind::DipToColour {
                    p["colour"] = match t.colour {
                        None => json!("background"),
                        Some(c) if c == [0.0; 3] => json!("black"),
                        Some(_) => json!("white"),
                    };
                }
                ("clip.transition".into(), p)
            }
            Tile::FadeIn => ("clip.fade".into(), json!({"layers": [layer], "edge": "in", "length": len})),
            Tile::FadeOut => ("clip.fade".into(), json!({"layers": [layer], "edge": "out", "length": len})),
        }
    }
}

/// Hollistic: a tile is its picture with the name under it.
const THUMB: egui::Vec2 = vec2(96.0, 54.0);
const NAME_H: f32 = 16.0;
const TILE: egui::Vec2 = vec2(THUMB.x, THUMB.y + NAME_H);

/// Hollistic: the tile's picture (`previews::transition`, made once per tile and kept for the
/// session); at most one is made per frame (`budget`), the others wait for the next frames.
fn thumb(ctx: &egui::Context, tile: Tile, budget: &mut bool) -> Option<egui::TextureHandle> {
    use effectcraft_engine::previews::{PREVIEW_H, PREVIEW_W};
    let key = egui::Id::unique(("transition-thumb", tile.id()));
    if let Some(t) = ctx.data(|d| d.get_temp::<Option<egui::TextureHandle>>(key)) {
        return t;
    }
    if !*budget {
        ctx.request_repaint();
        return None;
    }
    *budget = false;
    let tex = tile.preview_params().and_then(|p| effectcraft_engine::previews::transition(&p).ok()).map(|rgb| {
        let px = rgb.as_chunks::<3>().0.iter().map(|c| Color32::from_rgb(c[0], c[1], c[2])).collect();
        ctx.load_texture(format!("transition-thumb-{}", tile.id()), egui::ColorImage::new([PREVIEW_W, PREVIEW_H], px), egui::TextureOptions::LINEAR)
    });
    ctx.data_mut(|d| d.insert_temp(key, tex.clone()));
    ctx.request_repaint();
    tex
}

/// A fade's picture: black into grey (Fade In) or back (Fade Out).
fn fade_ramp(p: &egui::Painter, r: Rect, fade_in: bool) {
    let n = 24;
    for i in 0..n {
        let f = (i as f32 + 0.5) / n as f32;
        let v = (if fade_in { f } else { 1.0 - f } * 200.0) as u8;
        let x0 = r.min.x + r.width() * i as f32 / n as f32;
        let x1 = r.min.x + r.width() * (i + 1) as f32 / n as f32;
        p.rect_filled(Rect::from_min_max(egui::pos2(x0, r.min.y), egui::pos2(x1, r.max.y)), 0.0, Color32::from_gray(v));
    }
}

pub fn show(app: &mut EffectcraftApp, ui: &mut egui::Ui, rect: Rect) {
    let t = app.tokens;
    let ctx = ui.ctx().clone();
    ui.painter().rect_filled(rect, 0.0, t.panel_bg);
    let mut actions: Vec<(String, Value)> = vec![];
    let len = app.session.prefs.editing.transition_s;
    let sel: Vec<u64> = app.session.state.selected_layers.iter().map(|l| l.0).collect();
    let mut open_animations = false;
    ui.scope_builder(egui::UiBuilder::new().max_rect(rect.shrink(8.0)), |ui| {
        egui::ScrollArea::vertical().id_salt("transitions-scroll").show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label("Default length");
                let mut v = len;
                let r = ui.add(egui::DragValue::new(&mut v).range(0.04..=60.0).speed(0.02).max_decimals(2).suffix(" s"));
                app.auto.add("transitions.length", r.rect, &format!("{len}"));
                if r.changed() {
                    actions.push(("prefs.set".into(), json!({"key": "editing.transitionS", "value": v})));
                }
            });
            // Where the transition sits against the cut (the handles give the frames).
            ui.horizontal(|ui| {
                ui.label("At the cut");
                let cur = match crate::panels::edit_timeline::transition_fit::chosen_align(&ctx) {
                    None => 0u8,
                    Some("start") => 1,
                    Some(_) => 2,
                };
                for (n, (label, id)) in [("Centre", "centre"), ("Start", "start"), ("End", "end")].into_iter().enumerate() {
                    let r = ui.selectable_label(cur == n as u8, label);
                    app.auto.add(&format!("transitions.align.{id}"), r.rect, label);
                    if r.clicked() {
                        crate::panels::edit_timeline::transition_fit::set_align(&ctx, n as u8);
                    }
                }
            });
            // Hollistic (In / Out animations): where people look for "animations" first.
            ui.horizontal(|ui| {
                let r = ui.button("Animations");
                app.auto.add("transitions.animations", r.rect, "Animations");
                if r.on_hover_text("Open the Animations panel: In and Out presets for the selected clips").clicked() {
                    open_animations = true;
                }
                ui.small("In / Out animations for clips: slide, zoom, pop, wipe...");
            });
            ui.add_space(6.0);
            ui.label(egui::RichText::new("Cut transitions").strong());
            ui.small("Click: the selected clip's cut; drag onto a cut or clip edge in the Edit view");
            ui.add_space(4.0);
            let mut budget = true;
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = vec2(6.0, 6.0);
                for tile in Tile::all() {
                    let (r, resp) = ui.allocate_exact_size(TILE, Sense::click_and_drag());
                    let p = ui.painter();
                    p.rect_filled(r, 4.0, if resp.hovered() { t.hover } else { t.field_bg });
                    // Hollistic: the picture, then the name under it.
                    let pic = Rect::from_min_size(r.min, THUMB).shrink(2.0);
                    match tile {
                        Tile::FadeIn | Tile::FadeOut => fade_ramp(p, pic, tile == Tile::FadeIn),
                        Tile::Cut(_) => match thumb(&ctx, tile, &mut budget) {
                            Some(tex) => {
                                p.image(tex.id(), pic, Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)), Color32::WHITE);
                            }
                            None => {
                                p.rect_filled(pic, 2.0, t.panel_bg);
                            }
                        },
                    }
                    p.rect_stroke(r, 4.0, Stroke::new(1.0, if tile.is_fade() { t.text_faint } else { t.accent.gamma_multiply(0.6) }), StrokeKind::Inside);
                    let name_at = egui::pos2(r.center().x, r.max.y - NAME_H / 2.0);
                    p.text(name_at, Align2::CENTER_CENTER, tile.name(), Tokens::ui(11.0), t.text);
                    let name = tile.name();
                    app.auto.add(&format!("transitions.tile.{}", tile.id()), r, &name);
                    if resp.drag_started() {
                        egui::DragAndDrop::set_payload(&ctx, DragPayload::CutTransition { tile, name: name.clone() });
                    }
                    // A click (not its double-click's second one) applies it.
                    if crate::panels::titles_panel::tile_click(&resp) {
                        match (tile.is_fade(), sel.first()) {
                            (true, Some(_)) => {
                                let edge = if tile == Tile::FadeIn { "in" } else { "out" };
                                actions.push(("clip.fade".into(), json!({"layers": sel, "edge": edge, "length": len})));
                            }
                            // Every selected clip's cut, with the chosen alignment.
                            (false, Some(l)) => {
                                let (id, mut p) = tile.command(*l, false, len);
                                if sel.len() > 1 {
                                    if let Some(o) = p.as_object_mut() {
                                        o.remove("layer");
                                    }
                                    p["layers"] = json!(sel);
                                }
                                actions.push(crate::panels::edit_timeline::transition_fit::with_align(&ctx, (id, p)));
                            }
                            (_, None) => app.ui.status = "Select a clip in the Edit view first".into(),
                        }
                    }
                }
            });
            ui.add_space(10.0);
            ui.label(egui::RichText::new("Layer presets").strong());
            ui.small("Animate the selected layer (built-in Transitions animation presets)");
            for (id, name, cat) in effectcraft_engine::commands::builtin_preset_list() {
                if cat != "Transitions" {
                    continue;
                }
                let r = ui.add(egui::Button::new(&name).min_size(vec2(220.0, 0.0)));
                app.auto.add(&format!("transitions.preset.{id}"), r.rect, &name);
                if r.clicked() {
                    actions.push(("anim.applyBuiltinPreset".into(), json!({"preset": id})));
                }
            }
        });
    });
    // The drag ghost.
    if let Some(name) = egui::DragAndDrop::payload::<DragPayload>(&ctx).and_then(|p| match p.as_ref() {
        DragPayload::CutTransition { name, .. } => Some(name.clone()),
        _ => None,
    }) && let Some(pos) = ctx.pointer_hover_pos()
    {
        let painter = ctx.layer_painter(egui::LayerId::new(egui::Order::Tooltip, egui::Id::unique("dnd-transition")));
        let g = painter.layout_no_wrap(name, Tokens::ui(12.0), t.text);
        let r = Rect::from_min_size(pos + vec2(12.0, 8.0), g.size() + vec2(16.0, 8.0));
        painter.rect_filled(r, 4.0, Color32::from_rgba_premultiplied(40, 40, 40, 230));
        painter.rect_stroke(r, 4.0, Stroke::new(1.0, t.accent), StrokeKind::Inside);
        painter.galley(r.min + vec2(8.0, 4.0), g, t.text);
    }
    for (id, params) in actions {
        if let Err(e) = crate::menus::invoke(app, &ctx, &id, params) {
            app.ui.status = e;
        }
    }
    if open_animations {
        app.raise_panel(crate::dock::PanelKind::Animations);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_tile_has_its_own_id_and_a_command() {
        let all = Tile::all();
        // Hollistic: 12 more kinds, and Slide, Whip Pan and Cube in four directions.
        assert_eq!(all.len(), 14 + 12 + 3 * 4);
        assert!(all.iter().all(|t| t.is_fade() == t.preview_params().is_none()));
        assert_eq!(Tile::Cut(Transition { kind: TransitionKind::Cube, direction: Direction::Up, ..Transition::default() }).id(), "cube.up");
        let ids: std::collections::HashSet<String> = all.iter().map(|t| t.id()).collect();
        assert_eq!(ids.len(), all.len());
        let (c, p) = Tile::Cut(Transition { kind: TransitionKind::Wipe, direction: Direction::Right, ..Transition::default() }).command(7, true, 0.5);
        assert_eq!((c.as_str(), p), ("clip.transition", json!({"layer": 7, "kind": "wipe", "length": 0.5, "edge": "out", "direction": "right"})));
        assert_eq!(Tile::FadeOut.command(7, false, 1.0).1["edge"], json!("out"));
    }
}
