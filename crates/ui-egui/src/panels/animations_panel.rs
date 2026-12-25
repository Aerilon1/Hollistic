//! Hollistic (In / Out animations): Window ▸ Animations — CapCut-style In and Out animation presets
//! to click onto clips.
//!
//! Two tabs, **In** and **Out**, of tiles (one per preset of `anim.inOutPresets`, `None` first).
//! Each tile shows its animation part way through on a sample card
//! (`effectcraft_engine::previews::inout`, made once per process, at most one new picture per
//! frame) and plays it while the pointer is over it. A click puts the preset on that edge of the
//! selected clips (`anim.applyInOut`, one undo step); `None` removes it. The length is the preset's
//! own (Auto) or the one set here. The tile of what the selected clip has on the edge is
//! outlined, and the line under the tabs names it.
//!
//! Automation ids: `animations.edge.in` / `animations.edge.out` (the tabs), `animations.auto`,
//! `animations.duration`, `animations.tile.<preset id>` (`slideFade.left`, `none`…),
//! `animations.current`.

use egui::{Align2, Color32, Rect, Sense, Stroke, StrokeKind, vec2};
use serde_json::{Value, json};

use effectcraft_engine::project::LayerId;
use effectcraft_engine::project::edit_sequence::anim::{self, Edge, PRESETS};

use crate::EffectcraftApp;
use crate::theme::Tokens;

const THUMB: egui::Vec2 = vec2(96.0, 54.0);
const NAME_H: f32 = 16.0;
const TILE: egui::Vec2 = vec2(THUMB.x, THUMB.y + NAME_H);
/// Where a still tile shows its animation (In: early in it; Out: late).
const STILL_IN: f64 = 0.3;
/// A hovered tile plays its animation in this many steps, then holds the end for a moment.
const STEPS: f64 = 10.0;

/// The panel's own settings (kept for the session).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct State {
    pub edge: Edge,
    /// Use each preset's own length.
    pub auto: bool,
    /// The length when not `auto` (seconds).
    pub duration: f64,
}

impl Default for State {
    fn default() -> Self {
        State { edge: Edge::In, auto: true, duration: 0.6 }
    }
}

fn state_id() -> egui::Id {
    egui::Id::unique("animations-panel-state")
}

pub fn state(ctx: &egui::Context) -> State {
    ctx.data(|d| d.get_temp::<State>(state_id())).unwrap_or_default()
}

pub fn set_state(ctx: &egui::Context, s: State) {
    ctx.data_mut(|d| d.insert_temp(state_id(), s));
}

/// The tile's label: the preset's short name and the arrow of its motion.
pub fn tile_label(p: &anim::InOutPreset, edge: Edge) -> String {
    let arrow = p.arrow(edge);
    if arrow.is_empty() { p.label.to_string() } else { format!("{} {arrow}", p.label) }
}

/// The command a click on preset `id`'s tile runs for `layers`.
pub fn command(id: &str, edge: Edge, layers: &[u64], st: &State) -> (String, Value) {
    let mut p = json!({"layers": layers, "preset": id, "edge": edge.id()});
    if !st.auto && id != anim::NONE {
        p["duration"] = json!(st.duration);
    }
    ("anim.applyInOut".into(), p)
}

/// The picture of `id` on `edge` at `frac` (cached in the egui context); at most one is made per
/// frame (`budget`).
fn thumb(ctx: &egui::Context, edge: Edge, id: &str, frac: f64, budget: &mut bool) -> Option<egui::TextureHandle> {
    use effectcraft_engine::previews::{PREVIEW_H, PREVIEW_W};
    let step = (frac * 100.0).round() as i64;
    let key = egui::Id::unique(("inout-thumb", edge.id(), id, step));
    if let Some(t) = ctx.data(|d| d.get_temp::<Option<egui::TextureHandle>>(key)) {
        return t;
    }
    if !*budget {
        ctx.request_repaint();
        return None;
    }
    *budget = false;
    let tex = effectcraft_engine::previews::inout(edge.id(), id, frac).ok().map(|rgb| {
        let px = rgb.as_chunks::<3>().0.iter().map(|c| Color32::from_rgb(c[0], c[1], c[2])).collect();
        ctx.load_texture(format!("inout-thumb-{}-{id}-{step}", edge.id()), egui::ColorImage::new([PREVIEW_W, PREVIEW_H], px), egui::TextureOptions::LINEAR)
    });
    ctx.data_mut(|d| d.insert_temp(key, tex.clone()));
    ctx.request_repaint();
    tex
}

/// The first selected clip with a picture and the preset id (and length) on each edge.
fn current(app: &EffectcraftApp) -> Option<(LayerId, String, [Option<(String, f64)>; 2])> {
    let comp = app.session.active_comp()?;
    let l = app.session.state.selected_layers.iter().filter_map(|id| comp.layer(*id)).find(|l| l.clip.as_ref().is_some_and(|c| c.video.is_some()))?;
    let c = l.clip.as_ref()?;
    let of = |a: &Option<anim::EdgeAnim>| a.as_ref().map(|a| (a.preset.clone(), a.len.seconds()));
    Some((l.id, l.name.clone(), [of(&c.anim_in), of(&c.anim_out)]))
}

pub fn show(app: &mut EffectcraftApp, ui: &mut egui::Ui, rect: Rect) {
    let t = app.tokens;
    let ctx = ui.ctx().clone();
    ui.painter().rect_filled(rect, 0.0, t.panel_bg);
    let mut st = state(&ctx);
    let mut actions: Vec<(String, Value)> = vec![];
    let sel: Vec<u64> = app.session.state.selected_layers.iter().map(|l| l.0).collect();
    let cur = current(app);
    let now = ctx.input(|i| i.time);
    ui.scope_builder(egui::UiBuilder::new().max_rect(rect.shrink(8.0)), |ui| {
        // The tabs, Auto length and the current line stay above the tiles'
        // scroll area (they scrolled away with the tiles).
        let applied = {
            ui.horizontal(|ui| {
                for (edge, label) in [(Edge::In, "In"), (Edge::Out, "Out")] {
                    let r = ui.selectable_label(st.edge == edge, egui::RichText::new(label).strong());
                    app.auto.add(&format!("animations.edge.{}", edge.id()), r.rect, label);
                    if r.clicked() {
                        st.edge = edge;
                    }
                }
                ui.add_space(12.0);
                let r = ui.checkbox(&mut st.auto, "Auto length").on_hover_text("Each animation's own length (about 0.6 s; wipes 1 s)");
                app.auto.add("animations.auto", r.rect, "Auto length");
                ui.add_enabled_ui(!st.auto, |ui| {
                    let r = ui.add(egui::DragValue::new(&mut st.duration).range(0.1..=60.0).speed(0.02).max_decimals(2).suffix(" s"));
                    app.auto.add("animations.duration", r.rect, &format!("{}", st.duration));
                    r.on_hover_text("Length of the animation (clamped to the clip)");
                });
            });
            let edge = st.edge;
            let applied = cur.as_ref().and_then(|(_, _, a)| a[usize::from(edge == Edge::Out)].clone());
            let line = match (&cur, &applied) {
                (None, _) => "Select a clip in the timeline, then click an animation".to_string(),
                (Some((_, name, _)), None) => format!("{name}: no {} animation", if edge == Edge::In { "In" } else { "Out" }),
                (Some((_, name, _)), Some((id, len))) => {
                    let p = anim::preset(id).map_or(id.as_str(), |p| p.name(edge));
                    format!("{name}: {p}, {len:.2} s")
                }
            };
            let r = ui.small(line.clone());
            app.auto.add("animations.current", r.rect, &line);
            ui.add_space(4.0);
            applied
        };
        let edge = st.edge;
        egui::ScrollArea::vertical().id_salt("animations-scroll").show(ui, |ui| {
            let mut budget = true;
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = vec2(6.0, 6.0);
                for p in PRESETS {
                    let (r, resp) = ui.allocate_exact_size(TILE, Sense::click());
                    let on = applied.as_ref().is_some_and(|(id, _)| id == p.id) || (applied.is_none() && cur.is_some() && p.id == anim::NONE);
                    let painter = ui.painter();
                    painter.rect_filled(r, 4.0, if resp.hovered() { t.hover } else { t.field_bg });
                    let pic = Rect::from_min_size(r.min, THUMB).shrink(2.0);
                    // Still: part way; hovered: the animation playing, then its end held.
                    let still = if edge == Edge::In { STILL_IN } else { 1.0 - STILL_IN };
                    let frac = if resp.hovered() && p.id != anim::NONE {
                        ctx.request_repaint();
                        let cycle = (now * 1.2).rem_euclid(1.5).min(1.0);
                        let f = (cycle * STEPS).floor() / STEPS;
                        if edge == Edge::In { f } else { 1.0 - f }
                    } else {
                        still
                    };
                    let frac = if p.id == anim::NONE { 0.5 } else { frac };
                    // A hovered frame not made yet shows the still one meanwhile.
                    let tex = thumb(&ctx, edge, p.id, frac, &mut budget).or_else(|| {
                        let key = egui::Id::unique(("inout-thumb", edge.id(), p.id, (still * 100.0).round() as i64));
                        ctx.data(|d| d.get_temp::<Option<egui::TextureHandle>>(key)).flatten()
                    });
                    let painter = ui.painter();
                    match tex {
                        Some(tex) => {
                            painter.image(tex.id(), pic, Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)), Color32::WHITE);
                        }
                        None => {
                            painter.rect_filled(pic, 2.0, t.panel_bg);
                        }
                    }
                    let stroke = if on { Stroke::new(2.0, t.accent) } else { Stroke::new(1.0, t.text_faint) };
                    painter.rect_stroke(r, 4.0, stroke, StrokeKind::Inside);
                    let name_at = egui::pos2(r.center().x, r.max.y - NAME_H / 2.0);
                    painter.text(name_at, Align2::CENTER_CENTER, tile_label(p, edge), Tokens::ui(11.0), if on { t.accent } else { t.text });
                    let name = p.name(edge);
                    app.auto.add(&format!("animations.tile.{}", p.id), r, name);
                    let resp = resp.on_hover_text(format!("{name}\n{}", p.about));
                    // A tile is a button that shows whether the clip has it (the screen reader says so).
                    crate::a11y::toggle_button(&resp, name, on);
                    if resp.clicked() {
                        if sel.is_empty() {
                            app.ui.status = "Select a clip in the timeline first".into();
                        } else {
                            actions.push(command(p.id, edge, &sel, &st));
                        }
                    }
                }
            });
        });
    });
    set_state(&ctx, st);
    for (id, params) in actions {
        if let Err(e) = crate::menus::invoke(app, &ctx, &id, params) {
            app.ui.status = e;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiles_name_their_motion_and_commands_carry_the_length() {
        let left = anim::preset("slideFade.left").unwrap();
        assert_eq!(tile_label(left, Edge::In), "Slide + Fade →");
        assert_eq!(tile_label(left, Edge::Out), "Slide + Fade ←");
        assert_eq!(tile_label(anim::preset("pop").unwrap(), Edge::In), "Pop");
        let auto = State::default();
        assert_eq!(command("fade", Edge::Out, &[3], &auto).1, json!({"layers": [3], "preset": "fade", "edge": "out"}));
        let fixed = State { auto: false, duration: 2.5, ..State::default() };
        assert_eq!(command("wipe.left", Edge::In, &[3, 4], &fixed).1["duration"], json!(2.5));
        assert!(command("none", Edge::In, &[3], &fixed).1.get("duration").is_none());
    }
}
