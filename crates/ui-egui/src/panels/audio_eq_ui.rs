//! The EQ's header editor in Effect Controls (a `custom_fx_ui` row): the presets
//! menu (`effectControls.eq.<uid>.presets`) and the response graph (`fx_graph`, log 20 Hz – 20
//! kHz, ±24 dB; automation id `effectControls.eq.<uid>.graph`) with one node per enabled band
//! (`….node.<band number>`, coloured by type) over the summed curve (`audio_eq::response_db`).
//!
//! Edits are `prop.set` on the band's flat parameters (`band2Gain`, …) under the merge key
//! `eq.<uid>.<band>.<gesture>`: one drag is one undo step. A double-click enables a free slot as a
//! Bell at the pointer ([`audio_eq::free_slot`]); a node's right-click menu sets its Type, its
//! Slope (cuts) or deletes it (disables the slot); Delete removes the selected node. The band
//! parameters stay editable in the list below. New strings are `tr()` from the start.
//!
//! Both graphs draw the live spectrum of the layer before and after the effect behind
//! their curve ([`super::eq_analyser`]), and the **Graphic EQ** has its own header editor
//! ([`geq_editor`], `effectControls.geq.<uid>…`): one node per slider, locked in x, so a drag edits
//! one slider (`geq.<uid>.<n>.<gesture>`: one undo step per drag); Shift-drag paints a curve over the
//! sliders it crosses (one undo step per gesture); right-click ▸ Flatten sets every slider to 0 dB.

use effectcraft_engine::effects::audio_eq::{self, BAND_IDS, BandType, ENABLE, FREQUENCY, GAIN, MAX_Q, MIN_Q, Q, SLOPE, SLOPES, TYPE, TYPES};
use effectcraft_engine::effects::audio_geq;
use effectcraft_engine::effects::{Params, flatten_params};
use effectcraft_engine::keyframe::Value as KV;
use effectcraft_engine::project::{Layer, PropGroup};
use effectcraft_engine::render::EvalCtx;
use egui::{Color32, Pos2, Rect, Stroke, pos2, vec2};
use serde_json::json;

use super::custom_fx_ui::Actions;
use super::fx_graph::{Axis, Graph, GraphEdit, Node, Second, View};
use crate::EffectcraftApp;
use crate::i18n::tr;
use crate::theme::Tokens;
use crate::widgets;

/// Height of the response graph.
pub const GRAPH_H: f32 = 180.0;
/// The presets row above it.
const ROW_H: f32 = 22.0;
const INSET: f32 = 14.0;
const GAP: f32 = 6.0;
/// The whole header editor.
pub const HEIGHT: f32 = GAP + ROW_H + GAP + GRAPH_H + GAP;

/// The graph's ranges.
pub const MIN_HZ: f64 = 20.0;
pub const MAX_HZ: f64 = 20_000.0;
pub const RANGE_DB: f64 = 24.0;

/// The rate the curve is drawn for (the mixdown's usual rate).
const CURVE_RATE: u32 = 48_000;
/// Points of the drawn curve.
const CURVE_POINTS: usize = 240;

pub fn height(_: &PropGroup, _: f32) -> f32 {
    HEIGHT
}

/// A node's colour by band type.
pub fn type_color(kind: BandType) -> Color32 {
    match kind {
        BandType::LowCut | BandType::HighCut => Color32::from_rgb(0x5a, 0xa0, 0xe6),
        BandType::LowShelf | BandType::HighShelf => Color32::from_rgb(0x6c, 0xc6, 0x7a),
        BandType::Bell => Color32::from_rgb(0xe6, 0xb4, 0x4a),
        BandType::Notch => Color32::from_rgb(0xe0, 0x6c, 0x6c),
        BandType::BandPass => Color32::from_rgb(0xb4, 0x8c, 0xe6),
        BandType::Tilt => Color32::from_rgb(0x5c, 0xc8, 0xc8),
    }
}

/// "80 Hz", "1.2 kHz", "12 kHz".
pub fn hz_text(f: f64) -> String {
    if f >= 10_000.0 {
        format!("{:.0} kHz", f / 1000.0)
    } else if f >= 1000.0 {
        format!("{:.1} kHz", f / 1000.0)
    } else {
        format!("{f:.0} Hz")
    }
}

/// A node's readout: "1.2 kHz · +3.5 dB · Q 0.7" (a cut: "80 Hz · 24 dB/oct"; a notch: "50 Hz ·
/// Q 30.0").
pub fn readout_text(b: &audio_eq::Band, slope: &str) -> String {
    let mut parts = vec![hz_text(b.freq)];
    if b.kind.has_gain() {
        parts.push(format!("{:+.1} dB", b.gain));
    }
    if b.kind.is_cut() {
        parts.push(slope.to_string());
    } else {
        parts.push(format!("Q {:.1}", b.q));
    }
    parts.join(" · ")
}

/// The graph's nodes for `params`: one per enabled band, keyed by slot (0-based), labelled with
/// the band number. A band without gain (cuts, notch) sits on the 0 dB line and moves only sideways.
pub fn nodes(params: &Params) -> Vec<Node> {
    (0..audio_eq::BANDS)
        .filter_map(|k| {
            let b = audio_eq::band(params, k)?;
            Some(Node {
                key: k,
                x: b.freq,
                y: if b.kind.has_gain() { b.gain } else { 0.0 },
                second: b.kind.has_q().then_some(Second { value: b.q, min: MIN_Q, max: MAX_Q }),
                lock_x: false,
                lock_y: !b.kind.has_gain(),
                color: type_color(b.kind),
                label: (k + 1).to_string(),
            })
        })
        .collect()
}

/// The `prop.set` edits (parameter id, value) a graph edit makes on `params`; `None` when it changes
/// nothing (an Add with every slot in use).
pub fn edit_values(params: &Params, e: &GraphEdit) -> Option<Vec<(&'static str, KV)>> {
    let clamp_f = |f: f64| f.clamp(audio_eq::MIN_FREQ, audio_eq::MAX_FREQ);
    // A drag past the graph's edge kept going (a stored +100 dB the effect
    // reads as +48); gains stay in the parameter's range.
    let clamp_g = |g: f64| g.clamp(-audio_eq::MAX_GAIN, audio_eq::MAX_GAIN);
    match *e {
        GraphEdit::Move { node, x, y } => {
            let ids = BAND_IDS.get(node)?;
            let b = audio_eq::band(params, node)?;
            let mut v = vec![(ids[FREQUENCY], KV::Scalar(clamp_f(x)))];
            if b.kind.has_gain() {
                v.push((ids[GAIN], KV::Scalar(clamp_g(y))));
            }
            Some(v)
        }
        GraphEdit::Second { node, value } => Some(vec![(BAND_IDS.get(node)?[Q], KV::Scalar(value.clamp(MIN_Q, MAX_Q)))]),
        GraphEdit::Add { x, y } => {
            let ids = BAND_IDS.get(audio_eq::free_slot(params)?)?;
            Some(vec![
                (ids[ENABLE], KV::Bool(true)),
                (ids[TYPE], KV::Enum(BandType::Bell.index())),
                (ids[FREQUENCY], KV::Scalar(clamp_f(x))),
                (ids[GAIN], KV::Scalar(clamp_g(y))),
                (ids[Q], KV::Scalar(1.0)),
            ])
        }
        GraphEdit::Remove { node } => Some(vec![(BAND_IDS.get(node)?[ENABLE], KV::Bool(false))]),
    }
}

/// The x grid: 20, 50, 100 … 20k, labelled.
fn x_ticks() -> Vec<(f64, String)> {
    [20.0, 50.0, 100.0, 200.0, 500.0, 1000.0, 2000.0, 5000.0, 10_000.0, 20_000.0]
        .into_iter()
        .map(|f: f64| (f, if f >= 1000.0 { format!("{}k", f / 1000.0) } else { format!("{f}") }))
        .collect()
}

/// The y grid: every 6 dB, labelled every 12.
fn y_ticks() -> Vec<(f64, String)> {
    (-4..=4).map(|i| f64::from(i) * 6.0).map(|db: f64| (db, if (db as i32) % 12 == 0 { format!("{db:+.0}") } else { String::new() })).collect()
}

/// An undo-merge key for band `band` of effect `uid`: a new one each time a gesture starts.
fn merge_key(ui: &egui::Ui, uid: u64, band: &str, started: bool) -> String {
    merge_key_in(ui, "eq", uid, band, started)
}

/// [`merge_key`] under another prefix (`geq`: the Graphic EQ has its own gesture counter).
fn merge_key_in(ui: &egui::Ui, prefix: &str, uid: u64, band: &str, started: bool) -> String {
    let id = egui::Id::unique((prefix, "gesture", uid));
    let n: u64 = if started {
        let n = ui.data(|d| d.get_temp::<u64>(id)).unwrap_or(0) + 1;
        ui.data_mut(|d| d.insert_temp(id, n));
        n
    } else {
        ui.data(|d| d.get_temp::<u64>(id)).unwrap_or(0)
    };
    format!("{prefix}.{uid}.{band}.{n}")
}

/// `prop.set` actions for `values` on effect `g` of `layer`, all under `merge`.
fn push_sets(actions: &mut Actions, layer: &Layer, g: &PropGroup, values: &[(&str, KV)], merge: &str) {
    for (id, v) in values {
        if let Some(pr) = g.get(id) {
            actions.push(("prop.set".into(), json!({"layer": layer.id.0, "prop": pr.uid, "value": v.to_json(), "merge": merge})));
        }
    }
}

/// The EQ header editor (the `custom_fx_ui` row for `ec.audio.eq`).
#[allow(clippy::too_many_arguments)]
pub fn editor(app: &mut EffectcraftApp, ui: &mut egui::Ui, p: &egui::Painter, layer: &Layer, g: &PropGroup, ectx: &EvalCtx, r: Rect, actions: &mut Actions) {
    let t = app.tokens;
    let uid = g.uid;
    let params = flatten_params(g, &mut |pr| ectx.value(layer, pr));
    let x0 = r.min.x + INSET;
    let x1 = (r.max.x - 10.0).max(x0 + 120.0);

    // The presets menu.
    let label = format!("{} ▾", tr("Presets"));
    let w = p.layout_no_wrap(label.clone(), Tokens::medium(12.0), t.text).size().x + 20.0;
    let pr_rect = Rect::from_min_size(pos2(x0, r.min.y + GAP), vec2(w, ROW_H));
    let resp = widgets::text_button(ui, pr_rect, &label, false, &t, egui::Id::unique(("eq-presets", uid)));
    app.auto.add(&format!("effectControls.eq.{uid}.presets"), pr_rect, &label);
    egui::Popup::menu(&resp).style(widgets::menu_style).show(|ui| {
        ui.set_min_width(220.0);
        for (i, pr) in audio_eq::PRESETS.iter().enumerate() {
            let row = ui.button(tr(pr.name));
            app.auto.add(&format!("effectControls.eq.{uid}.preset.{}", pr.id), row.rect, pr.name);
            if i == 3 || i == 5 {
                ui.separator();
            }
            if row.clicked() {
                actions.push(("audio.eqPreset".into(), json!({"layers": [layer.id.0], "effect": uid, "preset": pr.id})));
                ui.close();
            }
        }
    });

    // The response graph.
    let gr = Rect::from_min_max(pos2(x0, pr_rect.max.y + GAP), pos2(x1, pr_rect.max.y + GAP + GRAPH_H));
    let view = View { rect: gr, x: Axis::Log { min: MIN_HZ, max: MAX_HZ }, y: Axis::Linear { min: -RANGE_DB, max: RANGE_DB } };
    let list = nodes(&params);
    let (xt, yt) = (x_ticks(), y_ticks());
    let freqs: Vec<f64> = (0..CURVE_POINTS).map(|i| view.x.value(i as f64 / (CURVE_POINTS - 1) as f64)).collect();
    let curve = audio_eq::response_db(&params, &freqs, CURVE_RATE);
    let accent = t.accent;
    let zero = t.text_faint;
    // The live spectrum behind the curve.
    let mut layers = super::eq_analyser::layers(app, ui, ectx, layer, uid, &t);
    let draw_curve = move |pt: &egui::Painter, v: &View| {
        let y0 = v.to_screen(MIN_HZ, 0.0).y;
        pt.line_segment([pos2(v.rect.min.x, y0), pos2(v.rect.max.x, y0)], Stroke::new(1.0, zero));
        let pts: Vec<egui::Pos2> = freqs.iter().zip(&curve).map(|(f, db)| v.to_screen(*f, db.clamp(-RANGE_DB * 2.0, RANGE_DB * 2.0))).collect();
        pt.add(egui::Shape::line(pts, Stroke::new(2.0, accent)));
    };
    let slope_of = |k: usize| SLOPES.get(params.e(BAND_IDS[k][SLOPE]) as usize).copied().unwrap_or("");
    let readout = |k: usize| audio_eq::band(&params, k).map(|b| readout_text(&b, slope_of(k))).unwrap_or_default();
    let out = Graph {
        id: egui::Id::unique(("eq-graph", uid)),
        view,
        nodes: &list,
        x_ticks: &xt,
        y_ticks: &yt,
        layers: {
            layers.push(Box::new(draw_curve));
            layers
        },
        readout: Some(&readout),
    }
    .show(ui, p, &t);
    app.auto.add(&format!("effectControls.eq.{uid}.graph"), gr, tr("EQ response"));
    for (k, rect) in &out.node_rects {
        app.auto.add(&format!("effectControls.eq.{uid}.node.{}", k + 1), *rect, &readout(*k));
    }

    // Edits from the graph.
    for e in &out.edits {
        let Some(values) = edit_values(&params, e) else { continue };
        let merge = match e {
            GraphEdit::Move { node, .. } => merge_key(ui, uid, &(node + 1).to_string(), out.started),
            // Consecutive wheel turns on one node merge (any other edit in between starts a new step).
            GraphEdit::Second { node, .. } => format!("eq.{uid}.{}.q", node + 1),
            GraphEdit::Add { .. } => merge_key(ui, uid, "add", true),
            GraphEdit::Remove { .. } => merge_key(ui, uid, "remove", true),
        };
        push_sets(actions, layer, g, &values, &merge);
    }

    // The right-click menu: a node's Type, Slope and Delete; on empty space, Add Band Here.
    let node = out.menu_node;
    let at = out.menu_at;
    widgets::context_menu(&out.response, |ui| {
        ui.set_min_width(180.0);
        let Some(k) = node else {
            if ui.button(tr("Add Band Here")).clicked() {
                if let Some(values) = edit_values(&params, &GraphEdit::Add { x: at[0], y: at[1] }) {
                    push_sets(actions, layer, g, &values, &merge_key(ui, uid, "add", true));
                }
                ui.close();
            }
            return;
        };
        let Some(b) = audio_eq::band(&params, k) else { return };
        let ids = &BAND_IDS[k];
        ui.menu_button(tr("Type"), |ui| {
            for (i, name) in TYPES.iter().enumerate() {
                if ui.selectable_label(b.kind.index() as usize == i, tr(name)).clicked() {
                    push_sets(actions, layer, g, &[(ids[TYPE], KV::Enum(i as u32))], &merge_key(ui, uid, "type", true));
                    ui.close();
                }
            }
        });
        if b.kind.is_cut() {
            let current = params.e(ids[SLOPE]) as usize;
            ui.menu_button(tr("Slope"), |ui| {
                for (i, name) in SLOPES.iter().enumerate() {
                    if ui.selectable_label(current == i, *name).clicked() {
                        push_sets(actions, layer, g, &[(ids[SLOPE], KV::Enum(i as u32))], &merge_key(ui, uid, "slope", true));
                        ui.close();
                    }
                }
            });
        }
        ui.separator();
        if ui.button(tr("Delete Band")).clicked() {
            push_sets(actions, layer, g, &[(ids[ENABLE], KV::Bool(false))], &merge_key(ui, uid, "remove", true));
            ui.close();
        }
    });
}

// ---------------------------------------------------------------------------------------------
// The Graphic EQ
// ---------------------------------------------------------------------------------------------

/// The Graphic EQ's graph ranges: a little room outside the 20 Hz – 20 kHz centres and the ±12 dB
/// of the sliders.
pub const GEQ_MIN_HZ: f64 = 16.0;
pub const GEQ_MAX_HZ: f64 = 25_000.0;
pub const GEQ_RANGE_DB: f64 = 14.0;
/// The Graphic EQ's header: just the graph.
pub const GEQ_HEIGHT: f32 = GAP + GRAPH_H + GAP;

pub fn geq_height(_: &PropGroup, _: f32) -> f32 {
    GEQ_HEIGHT
}

/// "31.5 Hz", "1.25 kHz", "20 kHz": a centre frequency as the sliders are named.
pub fn centre_text(f: f64) -> String {
    if f >= 1000.0 { format!("{} kHz", f / 1000.0) } else { format!("{f} Hz") }
}

/// The Graphic EQ's nodes for `params`: one per slider of the chosen band layout, keyed by its index
/// in [`audio_geq::CENTRES`], locked in x (a slider only moves up and down).
pub fn geq_nodes(params: &Params, color: Color32) -> Vec<Node> {
    let gains = audio_geq::sliders(params);
    audio_geq::mode(params)
        .slots()
        .iter()
        .map(|&k| Node { key: k, x: audio_geq::CENTRES[k], y: gains[k], second: None, lock_x: true, lock_y: false, color, label: String::new() })
        .collect()
}

/// The `prop.set` edits a graph edit makes on the Graphic EQ: a move sets the slider, Delete sets it
/// to 0 dB. `None` for edits that change nothing (a slot outside the layout, a double-click, a Q).
pub fn geq_edit_values(params: &Params, e: &GraphEdit) -> Option<Vec<(&'static str, KV)>> {
    let slot = |k: usize| audio_geq::mode(params).slots().contains(&k).then(|| audio_geq::IDS.get(k).copied()).flatten();
    match *e {
        GraphEdit::Move { node, y, .. } => Some(vec![(slot(node)?, KV::Scalar(y.clamp(-audio_geq::MAX_DB, audio_geq::MAX_DB)))]),
        GraphEdit::Remove { node } => Some(vec![(slot(node)?, KV::Scalar(0.0))]),
        GraphEdit::Second { .. } | GraphEdit::Add { .. } => None,
    }
}

/// The sliders (index into [`audio_geq::CENTRES`], dB) a Shift-drag paints when the pointer goes from
/// `prev` (`None` on the first point of the gesture) to `now`: every slider whose column (the stretch
/// of the graph nearer to it than to its neighbours) the movement crosses, at the pointer's height
/// where the movement is nearest to the slider.
pub fn paint_values(view: &View, slots: &[usize], prev: Option<Pos2>, now: Pos2) -> Vec<(usize, f64)> {
    let prev = prev.unwrap_or(now);
    let (lo, hi) = (prev.x.min(now.x), prev.x.max(now.x));
    let xs: Vec<f32> = slots.iter().map(|k| view.to_screen(audio_geq::CENTRES[*k], 0.0).x).collect();
    let mut out = Vec::new();
    for (i, k) in slots.iter().enumerate() {
        let left = if i == 0 { f32::NEG_INFINITY } else { (xs[i - 1] + xs[i]) / 2.0 };
        let right = if i + 1 == xs.len() { f32::INFINITY } else { (xs[i] + xs[i + 1]) / 2.0 };
        if hi < left || lo > right {
            continue;
        }
        // The pointer's height at the point of its path nearest to the slider's x.
        let x = xs[i].clamp(lo, hi);
        let y = if (now.x - prev.x).abs() < 1e-3 { now.y } else { prev.y + (now.y - prev.y) * (x - prev.x) / (now.x - prev.x) };
        let db = view.from_screen(pos2(view.rect.min.x, y))[1].clamp(-audio_geq::MAX_DB, audio_geq::MAX_DB);
        out.push((*k, db));
    }
    out
}

/// The Graphic EQ header editor (the `custom_fx_ui` row for `ec.audio.graphiceq`).
#[allow(clippy::too_many_arguments)]
pub fn geq_editor(
    app: &mut EffectcraftApp,
    ui: &mut egui::Ui,
    p: &egui::Painter,
    layer: &Layer,
    g: &PropGroup,
    ectx: &EvalCtx,
    r: Rect,
    actions: &mut Actions,
) {
    let t = app.tokens;
    let uid = g.uid;
    let params = flatten_params(g, &mut |pr| ectx.value(layer, pr));
    let x0 = r.min.x + INSET;
    let x1 = (r.max.x - 10.0).max(x0 + 120.0);
    let gr = Rect::from_min_max(pos2(x0, r.min.y + GAP), pos2(x1, r.min.y + GAP + GRAPH_H));
    let view = View { rect: gr, x: Axis::Log { min: GEQ_MIN_HZ, max: GEQ_MAX_HZ }, y: Axis::Linear { min: -GEQ_RANGE_DB, max: GEQ_RANGE_DB } };
    let list = geq_nodes(&params, t.accent);
    let slots = audio_geq::mode(&params).slots();
    let xt: Vec<(f64, String)> = x_ticks();
    let yt: Vec<(f64, String)> = [-12.0, -6.0, 0.0, 6.0, 12.0].into_iter().map(|db: f64| (db, format!("{db:+.0}"))).collect();
    let freqs: Vec<f64> = (0..CURVE_POINTS).map(|i| view.x.value(i as f64 / (CURVE_POINTS - 1) as f64)).collect();
    let curve = audio_geq::response_db(&params, &freqs, CURVE_RATE);
    let (accent, zero) = (t.accent, t.text_faint);
    let mut layers = super::eq_analyser::layers(app, ui, ectx, layer, uid, &t);
    layers.push(Box::new(move |pt: &egui::Painter, v: &View| {
        let y0 = v.to_screen(GEQ_MIN_HZ, 0.0).y;
        pt.line_segment([pos2(v.rect.min.x, y0), pos2(v.rect.max.x, y0)], Stroke::new(1.0, zero));
        let pts: Vec<Pos2> = freqs.iter().zip(&curve).map(|(f, db)| v.to_screen(*f, db.clamp(-GEQ_RANGE_DB * 2.0, GEQ_RANGE_DB * 2.0))).collect();
        pt.add(egui::Shape::line(pts, Stroke::new(2.0, accent)));
    }));
    let gains = audio_geq::sliders(&params);
    let readout = |k: usize| format!("{} · {:+.1} dB", centre_text(audio_geq::CENTRES.get(k).copied().unwrap_or(0.0)), gains.get(k).copied().unwrap_or(0.0));
    let out =
        Graph { id: egui::Id::unique(("geq-graph", uid)), view, nodes: &list, x_ticks: &xt, y_ticks: &yt, layers, readout: Some(&readout) }.show(ui, p, &t);
    app.auto.add(&format!("effectControls.geq.{uid}.graph"), gr, tr("Graphic EQ response"));
    for (k, rect) in &out.node_rects {
        if let Some(n) = slots.iter().position(|s| s == k) {
            app.auto.add(&format!("effectControls.geq.{uid}.band.{}", n + 1), *rect, &readout(*k));
        }
    }

    // A Shift-drag paints a curve over the sliders it crosses; otherwise a drag edits the one slider.
    let painting = ui.input(|i| i.modifiers.shift) && out.response.dragged();
    let paint_id = egui::Id::unique(("geq-paint", uid));
    if painting {
        let prev = if out.response.drag_started() { None } else { ui.data(|d| d.get_temp::<Pos2>(paint_id)) };
        if let Some(now) = out.response.interact_pointer_pos() {
            let merge = merge_key_in(ui, "geq", uid, "paint", out.response.drag_started());
            for (k, db) in paint_values(&view, slots, prev, now) {
                if let Some(id) = audio_geq::IDS.get(k) {
                    push_sets(actions, layer, g, &[(id, KV::Scalar(db))], &merge);
                }
            }
            ui.data_mut(|d| d.insert_temp(paint_id, now));
        }
    } else {
        ui.data_mut(|d| d.remove_temp::<Pos2>(paint_id));
        for e in &out.edits {
            let Some(values) = geq_edit_values(&params, e) else { continue };
            let band = match e {
                GraphEdit::Move { node, .. } | GraphEdit::Remove { node } => (node + 1).to_string(),
                _ => continue,
            };
            let merge = merge_key_in(ui, "geq", uid, &band, out.started || matches!(e, GraphEdit::Remove { .. }));
            push_sets(actions, layer, g, &values, &merge);
        }
    }

    // Right-click ▸ Flatten: every slider back to 0 dB, one undo step.
    widgets::context_menu(&out.response, |ui| {
        ui.set_min_width(140.0);
        let row = ui.button(tr("Flatten"));
        app.auto.add(&format!("effectControls.geq.{uid}.flatten"), row.rect, "Flatten");
        if row.clicked() {
            let merge = merge_key_in(ui, "geq", uid, "flatten", true);
            let zero: Vec<(&str, KV)> = audio_geq::IDS.iter().filter(|id| params.f(id) != 0.0).map(|id| (*id, KV::Scalar(0.0))).collect();
            push_sets(actions, layer, g, &zero, &merge);
            ui.close();
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use effectcraft_engine::effects::audio_eq::Eq;
    use effectcraft_engine::effects::audio_rack::RackEffect;

    fn defaults() -> Params {
        let mut p = Params::default();
        for ps in &Eq.spec().params {
            p.values.insert(ps.id.to_string(), ps.default.clone());
        }
        p
    }

    #[test]
    fn readout_reads_like_the_plan() {
        let b = audio_eq::Band::new(BandType::Bell, 1200.0, 3.5, 0.7, 2);
        assert_eq!(readout_text(&b, ""), "1.2 kHz · +3.5 dB · Q 0.7");
        let c = audio_eq::Band::new(BandType::LowCut, 80.0, 0.0, 0.7, 4);
        assert_eq!(readout_text(&c, "24 dB/oct"), "80 Hz · 24 dB/oct");
        assert_eq!(hz_text(12_000.0), "12 kHz");
    }

    #[test]
    fn nodes_follow_the_enabled_bands() {
        let p = defaults();
        let n = nodes(&p);
        // Bands 2-4 are on by default.
        assert_eq!(n.iter().map(|n| n.key).collect::<Vec<_>>(), vec![1, 2, 3]);
        assert_eq!(n[0].label, "2");
        assert!(n.iter().all(|n| n.second.is_some() && !n.lock_y));
        // A cut sits on the 0 dB line, moves only sideways and has no Q.
        let mut q = p.clone();
        q.values.insert(BAND_IDS[0][ENABLE].into(), KV::Bool(true));
        let cut = nodes(&q).into_iter().find(|n| n.key == 0).unwrap_or_else(|| panic!("band 1"));
        assert!(cut.lock_y && cut.second.is_none() && cut.y == 0.0);
    }

    #[test]
    fn graph_edits_become_band_parameters() {
        let p = defaults();
        let mv = edit_values(&p, &GraphEdit::Move { node: 1, x: 300.0, y: 6.0 }).unwrap_or_default();
        assert_eq!(mv, vec![("band2Frequency", KV::Scalar(300.0)), ("band2Gain", KV::Scalar(6.0))]);
        // Double-click: band 5 (after the last enabled one) as a Bell.
        let add = edit_values(&p, &GraphEdit::Add { x: 100.0, y: 12.0 }).unwrap_or_default();
        assert_eq!(add[0], ("band5Enable", KV::Bool(true)));
        assert!(add.contains(&("band5Type", KV::Enum(BandType::Bell.index()))));
        assert_eq!(edit_values(&p, &GraphEdit::Remove { node: 4 }), Some(vec![("band5Enable", KV::Bool(false))]));
        assert_eq!(edit_values(&p, &GraphEdit::Second { node: 2, value: 1000.0 }), Some(vec![("band3Q", KV::Scalar(MAX_Q))]));
        // A drag far past the graph stops at the gain range (±48 dB).
        let far = edit_values(&p, &GraphEdit::Move { node: 1, x: 300.0, y: 130.0 }).unwrap_or_default();
        assert_eq!(far[1], ("band2Gain", KV::Scalar(audio_eq::MAX_GAIN)));
        let low = edit_values(&p, &GraphEdit::Add { x: 100.0, y: -90.0 }).unwrap_or_default();
        assert!(low.contains(&("band5Gain", KV::Scalar(-audio_eq::MAX_GAIN))), "{low:?}");
        // A disabled band doesn't move.
        assert_eq!(edit_values(&p, &GraphEdit::Move { node: 6, x: 1.0, y: 1.0 }), None);
    }

    // The Graphic EQ.
    fn geq_defaults() -> Params {
        use effectcraft_engine::effects::audio_geq::GraphicEq;
        let mut p = Params::default();
        for ps in &GraphicEq.spec().params {
            p.values.insert(ps.id.to_string(), ps.default.clone());
        }
        p
    }

    fn geq_view() -> View {
        let rect = Rect::from_min_max(pos2(0.0, 0.0), pos2(1000.0, 280.0));
        View { rect, x: Axis::Log { min: GEQ_MIN_HZ, max: GEQ_MAX_HZ }, y: Axis::Linear { min: -GEQ_RANGE_DB, max: GEQ_RANGE_DB } }
    }

    #[test]
    fn geq_nodes_follow_the_band_layout_and_lock_x() {
        use effectcraft_engine::effects::audio_geq::{CENTRES, OCTAVE};
        let mut p = geq_defaults();
        let n = geq_nodes(&p, Color32::WHITE);
        assert_eq!(n.iter().map(|n| n.key).collect::<Vec<_>>(), OCTAVE.to_vec(), "ten bands by default");
        assert!(n.iter().all(|n| n.lock_x && !n.lock_y && n.second.is_none() && n.y == 0.0));
        assert_eq!(n[5].x, CENTRES[17]);
        p.values.insert("bands".into(), KV::Enum(1));
        p.values.insert("g04".into(), KV::Scalar(-5.0));
        let n = geq_nodes(&p, Color32::WHITE);
        assert_eq!(n.len(), 31);
        assert_eq!(n[3].y, -5.0);
        assert_eq!(centre_text(31.5), "31.5 Hz");
        assert_eq!(centre_text(20_000.0), "20 kHz");
        assert_eq!(centre_text(3150.0), "3.15 kHz");
    }

    #[test]
    fn geq_edits_become_slider_parameters() {
        let p = geq_defaults();
        // Band 15 (500 Hz) is an octave centre; dragging past ±12 dB stops at ±12.
        assert_eq!(geq_edit_values(&p, &GraphEdit::Move { node: 14, x: 0.0, y: 4.0 }), Some(vec![("g15", KV::Scalar(4.0))]));
        assert_eq!(geq_edit_values(&p, &GraphEdit::Move { node: 14, x: 0.0, y: 40.0 }), Some(vec![("g15", KV::Scalar(12.0))]));
        assert_eq!(geq_edit_values(&p, &GraphEdit::Remove { node: 14 }), Some(vec![("g15", KV::Scalar(0.0))]));
        // A hidden slot (25 Hz, index 1) is not a node with 10 bands; double-click and Q do nothing.
        assert_eq!(geq_edit_values(&p, &GraphEdit::Move { node: 1, x: 0.0, y: 1.0 }), None);
        assert_eq!(geq_edit_values(&p, &GraphEdit::Add { x: 100.0, y: 1.0 }), None);
        assert_eq!(geq_edit_values(&p, &GraphEdit::Second { node: 14, value: 2.0 }), None);
    }

    #[test]
    fn shift_paint_sets_the_sliders_the_pointer_crosses() {
        use effectcraft_engine::effects::audio_geq::OCTAVE;
        let v = geq_view();
        let at = |k: usize, db: f64| v.to_screen(audio_geq::CENTRES[k], db);
        // From 1 kHz at 0 dB to 4 kHz at +6 dB over the ten octave sliders: 1k, 2k and 4k are crossed,
        // on a straight line in between.
        let painted = paint_values(&v, &OCTAVE, Some(at(17, 0.0)), at(23, 6.0));
        let keys: Vec<usize> = painted.iter().map(|(k, _)| *k).collect();
        assert_eq!(keys, vec![17, 20, 23], "{painted:?}");
        let (a, b, c) = (painted[0].1, painted[1].1, painted[2].1);
        assert!(a.abs() < 0.1 && (b - 3.0).abs() < 0.1 && (c - 6.0).abs() < 0.1, "{painted:?}");
        // The first point of a gesture sets the slider under the pointer only.
        let first = paint_values(&v, &OCTAVE, None, at(14, -8.0));
        assert_eq!(first.len(), 1);
        assert_eq!(first[0].0, 14);
        assert!((first[0].1 + 8.0).abs() < 0.1);
        // Painting beyond the graph stops at ±12 dB; moving backwards paints the same sliders.
        assert!(paint_values(&v, &OCTAVE, None, pos2(500.0, -100.0)).iter().all(|(_, db)| *db == 12.0));
        let back = paint_values(&v, &OCTAVE, Some(at(23, 6.0)), at(17, 0.0));
        assert_eq!(back.iter().map(|(k, _)| *k).collect::<Vec<_>>(), vec![17, 20, 23]);
    }

    /// The band types (the header's Type menu) and the preset names
    /// (its ▾ menu, Effects & Presets) live in the effects crate; this list names them all.
    #[test]
    fn band_type_and_preset_names_are_listed() {
        const NAMES: &[&str] = &[
            "Low Cut",
            "High Cut",
            "Low Shelf",
            "High Shelf",
            "Bell",
            "Notch",
            "Band Pass",
            "Tilt",
            "Voice: Low Rolloff for Speech",
            "Voice: Presence",
            "Voice: De-Mud",
            "Voice: Telephone / Radio",
            "Hum Notch 50 Hz",
            "Hum Notch 60 Hz",
            "Bass Boost",
            "Treble Boost",
            "Rumble Cut (40 Hz)",
        ];
        let mut shipped: Vec<&str> = TYPES.to_vec();
        shipped.extend(audio_eq::PRESETS.iter().map(|p| p.name));
        assert_eq!(NAMES, shipped.as_slice(), "the list follows audio_eq::TYPES and PRESETS");
    }
}
