//! The Tracker panel's screen replacement helper: a track-quality strip (red where
//! a track point's confidence fell below the threshold; click it to go there), "Track lost at
//! frame N" with Go to, Re-track from Here and Replace Screen. All of it runs `track.*` commands.
//! One marked call in `tracker.rs` draws it.

use effectcraft_engine::project::track_screen::{self, QualityKey};
use effectcraft_engine::project::tracking::TrackKind;
use effectcraft_engine::project::{Comp, Layer, LayerId, Uid};
use effectcraft_engine::time::Tick;
use egui::{Align2, Color32, Pos2, Rect, Sense, pos2, vec2};
use serde_json::json;

use crate::EffectcraftApp;
use crate::theme::Tokens;

/// The height the drawer takes below its `y`.
pub const HEIGHT: f32 = 96.0;

const OK: Color32 = Color32::from_rgb(0x3c, 0x8c, 0x50);
const LOST: Color32 = Color32::from_rgb(0xd0, 0x3c, 0x3c);

/// What the strip shows for a tracker.
#[derive(Clone, Debug, PartialEq)]
pub struct Quality {
    pub keys: Vec<QualityKey>,
    pub threshold: f64,
}

impl Quality {
    pub fn of(layer: &Layer, tracker: Uid) -> Option<Quality> {
        let (g, st) = layer.tracker(tracker)?;
        Some(Quality { keys: track_screen::quality_keys(g), threshold: st.options.threshold })
    }

    /// Layer time of the first frame below the threshold.
    pub fn first_lost(&self) -> Option<Tick> {
        self.keys.iter().find(|k| k.worst < self.threshold).map(|k| k.time)
    }
}

/// The comp frame number the timeline shows for layer time `lt`.
pub fn frame_of(comp: &Comp, layer: &Layer, lt: Tick) -> i64 {
    comp.frame_rate.frame_at(comp.display_start + layer.comp_time(lt)).max(0)
}

/// "Track lost at frame N" for the first frame below the threshold.
pub fn lost_text(comp: &Comp, layer: &Layer, q: &Quality) -> Option<String> {
    q.first_lost().map(|t| crate::i18n::tr_args("Track lost at frame {}", &[&frame_of(comp, layer, t)]))
}

fn button(app: &mut EffectcraftApp, ui: &mut egui::Ui, r: Rect, text: &str, enabled: bool, id: &str) -> bool {
    let t = app.tokens;
    app.auto.add(id, r, text);
    if !enabled {
        ui.painter().rect_filled(r, r.height() / 2.0, Color32::from_rgb(0x2a, 0x2a, 0x2a));
        ui.painter().text(r.center(), Align2::CENTER_CENTER, text, Tokens::medium(12.0), t.text_faint);
        return false;
    }
    crate::widgets::text_button(ui, r, text, false, &t, egui::Id::unique(id)).clicked()
}

fn run(app: &mut EffectcraftApp, ctx: &egui::Context, cmd: &str, p: serde_json::Value) {
    if let Err(e) = crate::menus::invoke(app, ctx, cmd, p) {
        app.ui.status = e;
    }
}

/// Draws the strip, the status line and the two buttons from `(x0, y)`, `w` wide.
#[allow(clippy::too_many_arguments)]
pub fn draw(app: &mut EffectcraftApp, ui: &mut egui::Ui, ctx: &egui::Context, p: &egui::Painter, x0: f32, y: f32, w: f32, cur: Option<(LayerId, Uid)>) {
    let t = app.tokens;
    let Some(comp) = app.session.active_comp_arc() else { return };
    let (layer, uid) = match cur.and_then(|(l, u)| comp.layer(l).map(|l| (l, u))) {
        Some(x) => x,
        None => return,
    };
    let Some((_, st)) = layer.tracker(uid) else { return };
    let kind = st.kind;
    let q = Quality::of(layer, uid);
    let tracking = app.session.is_tracking();

    // The strip: one cell per analysed frame across the layer's length.
    let strip = Rect::from_min_size(pos2(x0, y), vec2(w, 12.0));
    p.rect_filled(strip, 2.0, t.field_bg);
    let lo = layer.layer_time(layer.in_point).seconds();
    let hi = layer.layer_time(layer.out_point.min(comp.duration)).seconds().max(lo + 1e-6);
    let x_of = |lt: Tick| strip.min.x + ((lt.seconds() - lo) / (hi - lo)).clamp(0.0, 1.0) as f32 * strip.width();
    let cell = (comp.frame_duration().seconds() / (hi - lo)) as f32 * strip.width();
    if let Some(q) = &q {
        for k in &q.keys {
            let x = x_of(k.time);
            let r = Rect::from_min_max(pos2(x, strip.min.y), pos2((x + cell.max(1.0)).min(strip.max.x), strip.max.y));
            p.rect_filled(r, 0.0, if k.worst < q.threshold { LOST } else { OK });
        }
    }
    app.auto.add("tracker.quality", strip, "Track quality");
    let resp = ui
        .interact(strip, egui::Id::unique("tracker-quality"), Sense::click())
        .on_hover_text(crate::i18n::tr("Track quality: red where a point's confidence is below the threshold"));
    if resp.clicked()
        && let Some(pos) = resp.interact_pointer_pos()
        && q.as_ref().is_some_and(|q| !q.keys.is_empty())
    {
        let lt = Tick::from_seconds_f64(lo + ((pos.x - strip.min.x) / strip.width().max(1.0)) as f64 * (hi - lo));
        run(app, ctx, "time.set", json!({"time": layer.comp_time(lt).seconds()}));
    }

    // Status line with Go to.
    let ty = y + 26.0;
    let lost = q.as_ref().and_then(|q| lost_text(&comp, layer, q));
    let text = match (&q, &lost) {
        (_, Some(s)) => s.clone(),
        (Some(q), None) if !q.keys.is_empty() => crate::i18n::tr_args("Track held: every frame is above {} %", &[&format!("{:.0}", q.threshold)]),
        _ => crate::i18n::tr("Not analyzed yet").to_string(),
    };
    let col = if lost.is_some() { LOST } else { t.text_dim };
    p.text(pos2(x0, ty), Align2::LEFT_CENTER, text, Tokens::ui(11.0), col);
    if let Some(first) = q.as_ref().and_then(Quality::first_lost) {
        let gr = Rect::from_min_size(Pos2::new(x0 + w - 56.0, ty - 10.0), vec2(56.0, 20.0));
        if button(app, ui, gr, crate::i18n::tr("Go to"), true, "tracker.goToLost") {
            run(app, ctx, "time.set", json!({"time": layer.comp_time(first).seconds()}));
        }
    }

    // Re-track from Here / Replace Screen.
    let by = y + 48.0;
    let half = (w - 6.0) / 2.0;
    let r1 = Rect::from_min_size(pos2(x0, by), vec2(half, 22.0));
    let r2 = Rect::from_min_size(pos2(x0 + half + 6.0, by), vec2(half, 22.0));
    let addr = json!({"layer": layer.id.0, "tracker": uid});
    if button(app, ui, r1, crate::i18n::tr("Re-track from Here"), !tracking && kind != TrackKind::Raw, "tracker.retrackFromHere") {
        run(app, ctx, "track.retrackFromHere", addr.clone());
    }
    if button(app, ui, r2, crate::i18n::tr("Replace Screen"), !tracking && matches!(kind, TrackKind::Perspective | TrackKind::Affine), "tracker.replaceScreen")
    {
        run(app, ctx, "track.replaceScreen", addr);
    }
}
