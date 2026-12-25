//! Window ▸ Audio Mixer: one channel strip per audio track of the active sequence and
//! a Master strip (the only one for a plain composition).
//!
//! A strip has, top to bottom: the name, the FX slots of its audio bus (click opens the bus in
//! Effect Controls with that effect selected, drag reorders, right-click bypasses or removes, "+"
//! adds an audio effect), a row reserved for a sidechain badge, the pan (tracks only: drag,
//! double-click centres), the fader (−96 … +12 dB, double-click = 0 dB) beside the peak / RMS
//! meter, and Mute / Solo (tracks) or the loudness readouts S, I and TP (Master). Every gesture is
//! a command: `tracks.set {gain | pan | off | solo}`, `audio.bus.setLevel {master}` for the Master
//! fader (it makes the master bus on the first move, in the same undo step), `audio.bus.select`,
//! `audio.bus.addEffect`, `effect.reorder`, `effect.toggle`, `effect.remove`; a drag shares one merge
//! key, so it is one undo step.
//!
//! The meters read `AudioPlayback::taps()` (what is audible now, per track and master, from the
//! preview feeder's tapped mix); while the panel is on screen [`shown`] is true and the feeder renders
//! with taps, otherwise playback is unchanged. Master loudness comes from
//! `AudioPlayback::loudness()`. Every drawn string goes through `tr()` (this file is in
//! `i18n::ui::tests::CONVERTED`).
//!
//! Automation ids: `mixer.track.<n>.{fader, pan, mute, solo, fx, fx.add, fx.<k>, meter, meter.rms, duck}`
//! and `mixer.master.{fader, fx, fx.add, fx.<k>, meter, meter.rms, loudness}`; `mixer.track.<n>` and
//! `mixer.master` are the strips themselves.

use effectcraft_engine::project::Comp;
use effectcraft_engine::project::edit_sequence;
use egui::{Align2, Color32, Rect, Sense, Stroke, pos2, vec2};
use serde_json::{Value, json};

use super::audio_bus_ui::{self, BusInfo, Slot};
use super::custom_fx_ui::Actions;
use crate::audio::{METER_FLOOR, Meter};
use crate::i18n::tr;
use crate::theme::Tokens;
use crate::{EffectcraftApp, widgets};

/// Width of a track strip and of the Master strip.
pub const STRIP_W: f32 = 92.0;
pub const MASTER_W: f32 = 132.0;
/// The least height the strips are laid out for (a shorter panel scrolls).
pub const MIN_H: f32 = 340.0;
const HEAD_H: f32 = 22.0;
const SLOT_H: f32 = 18.0;
/// FX slots shown per strip (the "+" row follows).
const FX_ROWS: usize = 5;
/// The row for a sidechain badge (`mixer.track.<n>.duck`).
const SIDE_H: f32 = 14.0;
const PAN_H: f32 = 28.0;
const BTN_H: f32 = 22.0;
const LOUD_H: f32 = 46.0;
const GAP: f32 = 3.0;
/// How long after its last draw the panel still counts as shown (seconds).
const SHOWN_FOR: f64 = 0.5;

/// Which strip.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StripKey {
    /// Audio track `n` (0 = A1).
    Track(u16),
    Master,
}

impl StripKey {
    /// The automation prefix: `mixer.track.0` / `mixer.master`.
    pub fn auto_id(self) -> String {
        match self {
            StripKey::Track(n) => format!("mixer.track.{n}"),
            StripKey::Master => "mixer.master".into(),
        }
    }
    /// The bus parameters of `audio.bus.*`.
    fn bus_params(self) -> Value {
        match self {
            StripKey::Track(n) => json!({"track": n}),
            StripKey::Master => json!({"master": true}),
        }
    }
    fn salt(self) -> u32 {
        match self {
            StripKey::Track(n) => u32::from(n),
            StripKey::Master => u32::MAX,
        }
    }
}

/// What one strip shows (read from the comp).
#[derive(Clone, Debug)]
pub struct Strip {
    pub key: StripKey,
    /// The track's name (`None`: the Master strip).
    pub name: Option<String>,
    pub bus: Option<BusInfo>,
    pub slots: Vec<Slot>,
    /// The fader, dB: the track's volume, or the master bus's Audio Levels (0 without a master bus).
    pub gain_db: f64,
    /// The fader is automated (keyframes or an expression on the master level): it can't be dragged.
    pub keyed: bool,
    pub pan: f64,
    pub off: bool,
    pub solo: bool,
}

/// The strips of `comp`: A1 … An (a sequence) then Master.
pub fn strips(comp: &Comp) -> Vec<Strip> {
    let buses = audio_bus_ui::index(comp);
    let layer_of = |b: Option<BusInfo>| b.and_then(|b| comp.layer(b.layer));
    let mut v = vec![];
    if let Some(edit) = comp.edit.as_ref() {
        for (n, t) in edit.audio_tracks.iter().enumerate() {
            let n = u16::try_from(n).unwrap_or(u16::MAX);
            let bus = buses.track(n);
            let slots = layer_of(bus).map(audio_bus_ui::slots).unwrap_or_default();
            v.push(Strip {
                key: StripKey::Track(n),
                name: Some(t.name.clone()),
                bus,
                slots,
                gain_db: t.gain_db,
                keyed: false,
                pan: t.pan,
                off: t.off,
                solo: t.solo,
            });
        }
    }
    let bus = buses.master();
    let l = layer_of(bus);
    let keyed = l.and_then(|l| l.props.prop(edit_sequence::LEVELS)).is_some_and(|p| p.is_animated() || p.has_expression());
    let gain_db = l.and_then(edit_sequence::level_db).unwrap_or(0.0);
    let slots = l.map(audio_bus_ui::slots).unwrap_or_default();
    v.push(Strip { key: StripKey::Master, name: None, bus, slots, gain_db, keyed, pan: 0.0, off: false, solo: false });
    v
}

/// Fader position (0 = bottom … 1 = top) of `db`: linear over −60 … +12 dB in the top 95 %, the last
/// 5 % down to −96 dB (silence).
pub fn fader_pos(db: f64) -> f32 {
    let db = if db.is_finite() { db.clamp(edit_sequence::SILENT_DB, 12.0) } else { 0.0 };
    let p = if db < -60.0 { 0.05 * (db - edit_sequence::SILENT_DB) / (edit_sequence::SILENT_DB.abs() - 60.0) } else { 0.05 + 0.95 * (db + 60.0) / 72.0 };
    p as f32
}

/// The dB of fader position `pos` (0 … 1), to a tenth of a dB.
pub fn fader_db(pos: f32) -> f64 {
    let p = f64::from(pos.clamp(0.0, 1.0));
    let db = if p < 0.05 { edit_sequence::SILENT_DB + p / 0.05 * (edit_sequence::SILENT_DB.abs() - 60.0) } else { -60.0 + (p - 0.05) / 0.95 * 72.0 };
    (db * 10.0).round() / 10.0
}

/// The fader's readout: `-6.0`, `+3.5`, `-∞` at −96 dB.
pub fn db_text(db: f64) -> String {
    if db <= edit_sequence::SILENT_DB { "-∞".into() } else { format!("{db:+.1}") }
}

/// The strip's parts inside its rect.
#[derive(Clone, Copy, Debug)]
pub struct Parts {
    pub head: Rect,
    pub fx: Rect,
    pub side: Rect,
    pub pan: Rect,
    pub body: Rect,
    pub foot: Rect,
}

/// Lay a strip out inside `r` (the Master strip's foot is taller: three loudness readouts).
pub fn parts(r: Rect, master: bool) -> Parts {
    let inner = r.shrink2(vec2(4.0, 4.0));
    let w = inner.width();
    let head = Rect::from_min_size(inner.min, vec2(w, HEAD_H));
    let fx = Rect::from_min_size(pos2(inner.min.x, head.max.y + GAP), vec2(w, (FX_ROWS as f32 + 1.0) * SLOT_H));
    let side = Rect::from_min_size(pos2(inner.min.x, fx.max.y + GAP), vec2(w, SIDE_H));
    let pan = Rect::from_min_size(pos2(inner.min.x, side.max.y + GAP), vec2(w, PAN_H));
    let foot_h = if master { LOUD_H } else { BTN_H };
    let foot = Rect::from_min_max(pos2(inner.min.x, inner.max.y - foot_h), inner.max);
    let body = Rect::from_min_max(pos2(inner.min.x, pan.max.y + GAP), pos2(inner.max.x, (foot.min.y - GAP).max(pan.max.y + GAP)));
    Parts { head, fx, side, pan, body, foot }
}

fn seen_id() -> egui::Id {
    egui::Id::unique("audio-mixer-seen")
}

/// Is the panel on screen (drawn within the last half second)? The preview feeder renders with taps
/// only then, so playback costs nothing extra while it is closed.
pub fn shown(ctx: &egui::Context) -> bool {
    let now = ctx.input(|i| i.time);
    ctx.data(|d| d.get_temp::<f64>(seen_id())).is_some_and(|t| now - t < SHOWN_FOR)
}

fn green() -> Color32 {
    Color32::from_rgb(0x3c, 0xc8, 0x5a)
}
fn yellow() -> Color32 {
    Color32::from_rgb(0xe6, 0xc8, 0x3c)
}
fn red() -> Color32 {
    Color32::from_rgb(0xe6, 0x46, 0x3c)
}
fn seg_color(db: f32) -> Color32 {
    if db > -3.0 {
        red()
    } else if db > -12.0 {
        yellow()
    } else {
        green()
    }
}

/// The two meters of one strip (peak with its hold, RMS), kept in egui memory across frames.
fn meters(ctx: &egui::Context, key: StripKey) -> (Meter, Meter) {
    let id = egui::Id::unique(("mixer-meter", key.salt()));
    ctx.data(|d| (d.get_temp::<Meter>(id.with("peak")).unwrap_or_default(), d.get_temp::<Meter>(id.with("rms")).unwrap_or_default()))
}

fn store_meters(ctx: &egui::Context, key: StripKey, peak: Meter, rms: Meter) {
    let id = egui::Id::unique(("mixer-meter", key.salt()));
    ctx.data_mut(|d| {
        d.insert_temp(id.with("peak"), peak);
        d.insert_temp(id.with("rms"), rms);
    });
}

/// Draw the L / R bars of a strip's meter: the RMS filled, the peak above it with its hold line.
fn draw_meter(p: &egui::Painter, t: &Tokens, r: Rect, peak: &Meter, rms: &Meter) {
    let y_of = |db: f32| r.min.y + r.height() * (db.clamp(METER_FLOOR, 0.0) / METER_FLOOR);
    let bar_w = ((r.width() - 3.0) / 2.0).max(2.0);
    for c in 0..2 {
        let bar = Rect::from_min_size(pos2(r.min.x + c as f32 * (bar_w + 3.0), r.min.y), vec2(bar_w, r.height()));
        p.rect_filled(bar, 1.0, t.field_bg);
        let mut db = METER_FLOOR;
        let level = peak.level_db[c];
        while db < level.min(0.0) {
            let hi = (db + 1.5).min(level);
            let seg = Rect::from_min_max(pos2(bar.min.x, y_of(hi)), pos2(bar.max.x, y_of(db) - 0.5));
            p.rect_filled(seg, 0.0, seg_color(db).gamma_multiply(0.45));
            db += 1.5;
        }
        // The RMS over it, brighter.
        let r_db = rms.level_db[c];
        if r_db > METER_FLOOR {
            p.rect_filled(Rect::from_min_max(pos2(bar.min.x, y_of(r_db.min(0.0))), pos2(bar.max.x, bar.max.y)), 0.0, seg_color(r_db));
        }
        if peak.peak_db[c] > METER_FLOOR {
            let py = y_of(peak.peak_db[c]);
            p.line_segment([pos2(bar.min.x, py), pos2(bar.max.x, py)], Stroke::new(2.0, seg_color(peak.peak_db[c])));
        }
    }
}

/// What a fader / pan interaction did this frame.
struct Moved {
    /// The new value, when the pointer set one.
    value: Option<f64>,
    /// The drag ended (end the merge).
    ended: bool,
}

/// The vertical fader in `hit` (its track is the middle 6 px): returns the dB the pointer set.
fn fader(ui: &mut egui::Ui, t: &Tokens, hit: Rect, id: egui::Id, label: &str, db: f64, enabled: bool) -> Moved {
    let track = Rect::from_center_size(hit.center(), vec2(6.0, hit.height()));
    let p = ui.painter();
    p.rect_filled(track, 3.0, t.field_bg);
    for tick in [12.0, 0.0, -12.0, -24.0, -48.0] {
        let y = track.max.y - track.height() * fader_pos(tick);
        p.line_segment([pos2(hit.min.x + 2.0, y), pos2(track.min.x - 2.0, y)], Stroke::new(1.0, if tick == 0.0 { t.text_dim } else { t.text_faint }));
    }
    let y = track.max.y - track.height() * fader_pos(db);
    let knob = Rect::from_center_size(pos2(hit.center().x, y), vec2(hit.width().min(22.0), 9.0));
    let col = if enabled { t.accent } else { t.text_faint };
    p.rect_filled(Rect::from_min_max(pos2(track.min.x, y), pos2(track.max.x, track.max.y)), 3.0, col.gamma_multiply(0.35));
    p.rect_filled(knob, 2.0, col);
    p.line_segment([pos2(knob.min.x + 2.0, y), pos2(knob.max.x - 2.0, y)], Stroke::new(1.0, Color32::WHITE.gamma_multiply(0.8)));
    let resp = ui.interact(hit, id, if enabled { Sense::click_and_drag() } else { Sense::hover() });
    crate::a11y::slider(&resp, label, db, enabled);
    let mut value = None;
    if enabled {
        if resp.double_clicked() {
            value = Some(0.0);
        } else if (resp.dragged() || resp.is_pointer_button_down_on())
            && let Some(pos) = resp.interact_pointer_pos()
        {
            value = Some(fader_db(((track.max.y - pos.y) / track.height().max(1.0)).clamp(0.0, 1.0)));
        }
    }
    Moved { value: value.filter(|v| (v - db).abs() > 1e-9), ended: resp.drag_stopped() || resp.clicked() || resp.double_clicked() }
}

/// The pan bar in `r`: a centre mark and a knob; drag sets −100 … 100, double-click centres.
fn pan_bar(ui: &mut egui::Ui, t: &Tokens, r: Rect, id: egui::Id, label: &str, pan: f64) -> Moved {
    let bar = Rect::from_center_size(r.center(), vec2(r.width() - 8.0, 6.0));
    let p = ui.painter();
    p.rect_filled(bar, 3.0, t.field_bg);
    p.line_segment([pos2(bar.center().x, bar.min.y - 3.0), pos2(bar.center().x, bar.max.y + 3.0)], Stroke::new(1.0, t.text_faint));
    let x = bar.center().x + bar.width() / 2.0 * (pan.clamp(-100.0, 100.0) / 100.0) as f32;
    p.rect_filled(Rect::from_center_size(pos2(x, bar.center().y), vec2(9.0, 12.0)), 2.0, if pan == 0.0 { t.text_dim } else { t.accent });
    let resp = ui.interact(r, id, Sense::click_and_drag());
    crate::a11y::slider(&resp, label, pan, true);
    let mut value = None;
    if resp.double_clicked() {
        value = Some(0.0);
    } else if (resp.dragged() || resp.is_pointer_button_down_on())
        && let Some(pos) = resp.interact_pointer_pos()
    {
        value = Some((f64::from((pos.x - bar.center().x) / (bar.width() / 2.0).max(1.0)) * 100.0).round().clamp(-100.0, 100.0));
    }
    Moved { value: value.filter(|v| (v - pan).abs() > 1e-9), ended: resp.drag_stopped() || resp.clicked() || resp.double_clicked() }
}

/// What the panel keeps while a slot is dragged: (strip, effect uid).
fn slot_drag_id() -> egui::Id {
    egui::Id::unique("mixer-slot-drag")
}

/// The FX slots of one strip, the "+" button and the actions they make.
#[allow(clippy::too_many_arguments)]
fn fx_area(app: &mut EffectcraftApp, ui: &mut egui::Ui, t: &Tokens, s: &Strip, area: Rect, actions: &mut Actions) {
    let auto = s.key.auto_id();
    app.auto.add(&format!("{auto}.fx"), area, "FX");
    let drag: Option<(u32, u64)> = ui.ctx().data(|d| d.get_temp(slot_drag_id()));
    for (k, slot) in s.slots.iter().enumerate().take(FX_ROWS) {
        let r = Rect::from_min_size(pos2(area.min.x, area.min.y + k as f32 * SLOT_H), vec2(area.width(), SLOT_H - 1.0));
        let dragging = drag == Some((s.key.salt(), slot.uid));
        let resp = ui.interact(r, egui::Id::unique(("mixer-slot", s.key.salt(), slot.uid)), Sense::click_and_drag());
        let p = ui.painter().with_clip_rect(r);
        let bg = if dragging {
            t.accent.gamma_multiply(0.5)
        } else if resp.hovered() {
            t.hover
        } else {
            t.row_alt
        };
        p.rect_filled(r, 2.0, bg);
        let dot = pos2(r.min.x + 7.0, r.center().y);
        p.circle_filled(dot, 3.0, if slot.enabled { green() } else { t.text_faint });
        let shown = truncate(ui, &slot.name, r.width() - 20.0);
        p.text(pos2(r.min.x + 15.0, r.center().y), Align2::LEFT_CENTER, shown, Tokens::ui(11.0), if slot.enabled { t.text } else { t.text_faint });
        app.auto.add(&format!("{auto}.fx.{k}"), r, &slot.name);
        let resp = resp.on_hover_text(slot.name.clone());
        if resp.clicked() {
            actions.push(("audio.bus.select".into(), s.key.bus_params()));
            if let Some(b) = s.bus {
                actions.push(("prop.select".into(), json!({"layer": b.layer.0, "prop": slot.uid})));
            }
        }
        if resp.drag_started() {
            ui.ctx().data_mut(|d| d.insert_temp(slot_drag_id(), (s.key.salt(), slot.uid)));
        }
        if dragging && resp.drag_stopped() {
            ui.ctx().data_mut(|d| d.remove_temp::<(u32, u64)>(slot_drag_id()));
            let target = resp.interact_pointer_pos().or_else(|| ui.input(|i| i.pointer.interact_pos())).and_then(|pos| {
                let row = ((pos.y - area.min.y) / SLOT_H).floor();
                (row >= 0.0 && area.x_range().contains(pos.x)).then_some(row as usize)
            });
            if let (Some(to), Some(bus)) = (target.and_then(|row| s.slots.get(row)), s.bus)
                && to.uid != slot.uid
                && let Some(index) = app.session.active_comp().and_then(|c| c.layer(bus.layer)).and_then(|layer| audio_bus_ui::position(layer, to.uid))
            {
                actions.push(("effect.reorder".into(), json!({"layer": bus.layer.0, "effect": slot.uid, "index": index})));
            }
        }
        if let Some(b) = s.bus {
            widgets::context_menu(&resp, |ui| {
                let label = if slot.enabled { tr("Bypass") } else { tr("Enable") };
                if ui.button(label).clicked() {
                    actions.push(("effect.toggle".into(), json!({"layer": b.layer.0, "effect": slot.uid})));
                    ui.close();
                }
                if ui.button(tr("Remove")).clicked() {
                    actions.push(("effect.remove".into(), json!({"layer": b.layer.0, "effect": slot.uid})));
                    ui.close();
                }
            });
        }
    }
    // The "+" row: an audio effect onto this strip's bus (made when missing).
    // A bus with more effects than slots: the "+N" chip opens the full list in Effect Controls.
    let more = s.slots.len().saturating_sub(FX_ROWS);
    let chip_w = if more > 0 { 30.0 } else { 0.0 };
    let add = Rect::from_min_size(pos2(area.min.x, area.min.y + FX_ROWS as f32 * SLOT_H), vec2(area.width() - chip_w, SLOT_H));
    if more > 0 {
        let chip = Rect::from_min_size(pos2(add.max.x + 2.0, add.min.y + 1.0), vec2(chip_w - 2.0, SLOT_H - 2.0));
        let text = format!("+{more}");
        let resp = ui.interact(chip, egui::Id::unique(("mixer-fx-more", s.key.salt())), Sense::click());
        let pt = ui.painter().with_clip_rect(chip);
        pt.rect_filled(chip, 8.0, if resp.hovered() { t.accent } else { t.accent.gamma_multiply(0.7) });
        pt.text(chip.center(), Align2::CENTER_CENTER, &text, Tokens::semibold(10.0), Color32::WHITE);
        app.auto.add(&format!("{auto}.fx.more"), chip, &text);
        if resp.on_hover_text(tr("More audio effects: open the bus in Effect Controls")).clicked() {
            actions.push(("audio.bus.select".into(), s.key.bus_params()));
        }
    }
    let inner = ui.scope_builder(egui::UiBuilder::new().max_rect(add), |ui| {
        widgets::menu_button(ui, "+", |ui| {
            for (id, name) in audio_bus_ui::audio_effects() {
                if ui.button(name).clicked() {
                    let mut p = s.key.bus_params();
                    p["effect"] = json!(id);
                    actions.push(("audio.bus.addEffect".into(), p));
                    ui.close();
                }
            }
        })
        .response
    });
    app.auto.add(&format!("{auto}.fx.add"), inner.inner.rect, "Add audio effect");
    inner.inner.on_hover_text(tr("Add audio effect"));
}

/// `text` cut to fit `max_w` with a trailing "…".
fn truncate(ui: &egui::Ui, text: &str, max_w: f32) -> String {
    let font = Tokens::ui(11.0);
    let width = |s: &str| ui.painter().layout_no_wrap(s.to_string(), font.clone(), Color32::WHITE).size().x;
    if width(text) <= max_w {
        return text.to_string();
    }
    let chars: Vec<char> = text.chars().collect();
    let with_dots = |n: usize| format!("{}…", chars[..n].iter().collect::<String>().trim_end());
    let (mut lo, mut hi) = (0, chars.len());
    while lo < hi {
        let mid = (lo + hi).div_ceil(2);
        if width(&with_dots(mid)) <= max_w {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    with_dots(lo)
}

/// What one frame of the panel needs from the app, read before drawing.
struct Frame {
    strips: Vec<Strip>,
    taps: Option<effectcraft_engine::render::audio::Taps>,
    loudness: Option<effectcraft_engine::effects::loudness::Snapshot>,
}

fn read(app: &EffectcraftApp) -> Option<Frame> {
    let comp = app.session.active_comp()?;
    let strips = strips(comp);
    let taps = app.audio.as_ref().and_then(|a| a.taps());
    let loudness = app.audio.as_ref().and_then(|a| a.loudness());
    Some(Frame { strips, taps, loudness })
}

/// Window ▸ Audio Mixer.
pub fn show(app: &mut EffectcraftApp, ui: &mut egui::Ui, rect: Rect) {
    let ctx = ui.ctx().clone();
    let now = ctx.input(|i| i.time);
    ctx.data_mut(|d| d.insert_temp(seen_id(), now));
    let t = app.tokens;
    let Some(f) = read(app) else {
        ui.painter().with_clip_rect(rect).text(rect.center(), Align2::CENTER_CENTER, tr("Open a timeline to mix it."), Tokens::ui(12.0), t.text_faint);
        return;
    };
    let total_w: f32 = f.strips.iter().map(|s| if s.key == StripKey::Master { MASTER_W } else { STRIP_W }).sum();
    let mut actions: Actions = vec![];
    if total_w <= rect.width() && MIN_H <= rect.height() {
        draw_strips(app, ui, &t, &f, rect, now, &mut actions);
    } else {
        // Too many tracks or too short a panel: scroll.
        let mut child = ui.new_child(egui::UiBuilder::new().max_rect(rect));
        egui::ScrollArea::both().id_salt("audio-mixer-scroll").auto_shrink([false, false]).show(&mut child, |ui| {
            let (_, area) = ui.allocate_space(vec2(total_w.max(rect.width() - 2.0), rect.height().max(MIN_H)));
            draw_strips(app, ui, &t, &f, area, now, &mut actions);
        });
    }
    if !ui.input(|i| i.pointer.any_down()) {
        ctx.data_mut(|d| d.remove_temp::<(u32, u64)>(slot_drag_id()));
    }
    if app.audio.is_some()
        || f.strips.iter().any(|s| {
            let (p, q) = meters(&ctx, s.key);
            p.active() || q.active()
        })
    {
        ctx.request_repaint();
    }
    for (id, params) in actions {
        if id == "__endMerge" {
            app.session.history.merge_key = None;
            continue;
        }
        if let Err(e) = crate::menus::invoke(app, &ctx, &id, params) {
            app.ui.status = e;
        }
    }
}

/// The strips side by side from `area`'s left edge, each as tall as `area`.
fn draw_strips(app: &mut EffectcraftApp, ui: &mut egui::Ui, t: &Tokens, f: &Frame, area: Rect, now: f64, actions: &mut Actions) {
    let mut x = area.min.x;
    for s in &f.strips {
        let w = if s.key == StripKey::Master { MASTER_W } else { STRIP_W };
        let r = Rect::from_min_size(pos2(x, area.min.y), vec2(w, area.height()));
        x += w;
        draw_strip(app, ui, t, s, r, f, now, actions);
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_strip(app: &mut EffectcraftApp, ui: &mut egui::Ui, t: &Tokens, s: &Strip, r: Rect, f: &Frame, now: f64, actions: &mut Actions) {
    let master = s.key == StripKey::Master;
    let auto = s.key.auto_id();
    let n = s.key.salt();
    let ctx = ui.ctx().clone();
    let pt = ui.painter().with_clip_rect(r);
    pt.rect_filled(r.shrink2(vec2(1.0, 0.0)), 0.0, if master { t.row_alt } else { t.panel_bg });
    pt.line_segment([pos2(r.max.x - 0.5, r.min.y), pos2(r.max.x - 0.5, r.max.y)], Stroke::new(1.0, t.separator));
    app.auto.add(&auto, r, s.name.as_deref().unwrap_or("Master"));
    let parts = parts(r, master);
    // Name.
    let name = s.name.clone().unwrap_or_else(|| tr("Master").to_string());
    let shown = truncate(ui, &name, parts.head.width() - 4.0);
    pt.text(parts.head.left_center() + vec2(2.0, 0.0), Align2::LEFT_CENTER, shown, Tokens::semibold(11.5), if s.off { t.text_faint } else { t.text });
    app.auto.add(&format!("{auto}.name"), parts.head, &name);
    // FX slots.
    fx_area(app, ui, t, s, parts.fx, actions);
    // The sidechain row: "◂A1" while the strip's bus ducks under another track.
    if let Some(key) = s.bus.and_then(|b| b.duck) {
        let b = egui::Rect::from_min_size(parts.side.min + vec2(2.0, 1.0), vec2(26.0, (parts.side.height() - 2.0).max(8.0)));
        audio_bus_ui::duck_badge(&pt, t, b, key);
        app.auto.add(&format!("{auto}.duck"), b, &format!("Ducks under A{}", u32::from(key) + 1));
    }
    // A bus with inert duplicates below it in the stack.
    if let Some(b) = s.bus.filter(|b| b.inert > 0) {
        let m = Rect::from_min_size(pos2(parts.side.max.x - 16.0, parts.side.min.y + 1.0), vec2(14.0, (parts.side.height() - 2.0).max(8.0)));
        audio_bus_ui::inert_marker(app, ui, t, m, &format!("{auto}.inert"), b.inert, actions);
    }
    // Pan (tracks).
    if let StripKey::Track(lane) = s.key {
        let label = audio_bus_ui::pan_text(s.pan);
        pt.text(pos2(parts.pan.min.x + 2.0, parts.pan.min.y + 3.0), Align2::LEFT_TOP, &label, Tokens::ui(10.0), t.text_dim);
        let bar = Rect::from_min_max(pos2(parts.pan.min.x, parts.pan.min.y + 13.0), parts.pan.max);
        let moved = pan_bar(ui, t, bar, egui::Id::unique(("mixer-pan", n)), &format!("{name}: {}", tr("Pan")), s.pan);
        app.auto.add(&format!("{auto}.pan"), bar, &label);
        if let Some(v) = moved.value {
            actions.push(("tracks.set".into(), json!({"audio": true, "index": lane, "pan": v, "merge": format!("{auto}.pan")})));
        }
        if moved.ended {
            actions.push(("__endMerge".into(), json!({})));
        }
    }
    // Fader and meter.
    let readout = Rect::from_min_size(parts.body.min, vec2(36.0, 14.0));
    let text = db_text(s.gain_db);
    pt.text(readout.center(), Align2::CENTER_CENTER, &text, Tokens::ui(10.5), if s.keyed { t.warning } else { t.hot_text });
    let fader_hit = Rect::from_min_max(pos2(parts.body.min.x, parts.body.min.y + 16.0), pos2(parts.body.min.x + 36.0, parts.body.max.y));
    let moved = fader(ui, t, fader_hit, egui::Id::unique(("mixer-fader", n)), &format!("{name}: {} (dB)", tr("Level")), s.gain_db, !s.keyed);
    app.auto.add(&format!("{auto}.fader"), fader_hit, &text);
    if s.keyed {
        ui.interact(fader_hit, egui::Id::unique(("mixer-fader-tip", n)), Sense::hover())
            .on_hover_text(tr("The master level has keyframes: edit it in the Timeline"));
    }
    if let Some(db) = moved.value {
        let key = format!("{auto}.fader");
        match s.key {
            StripKey::Track(lane) => actions.push(("tracks.set".into(), json!({"audio": true, "index": lane, "gain": db, "merge": key}))),
            StripKey::Master => actions.push(("audio.bus.setLevel".into(), json!({"master": true, "db": db, "merge": key}))),
        }
    }
    if moved.ended {
        actions.push(("__endMerge".into(), json!({})));
    }
    let meter_r = Rect::from_min_max(pos2(fader_hit.max.x + 8.0, parts.body.min.y + 16.0), pos2(parts.body.max.x - 2.0, parts.body.max.y));
    let stats = f.taps.as_ref().and_then(|tp| match s.key {
        StripKey::Track(lane) => tp.tracks.get(usize::from(lane)).copied(),
        StripKey::Master => Some(tp.master),
    });
    let (mut peak, mut rms) = meters(&ctx, s.key);
    peak.update(stats.map_or([0.0; 2], |x| x.peak), now);
    rms.update(stats.map_or([0.0; 2], |x| x.rms()), now);
    store_meters(&ctx, s.key, peak, rms);
    draw_meter(&pt, t, meter_r, &peak, &rms);
    app.auto.add(&format!("{auto}.meter"), meter_r, &format!("{:.1} {:.1}", peak.level_db[0], peak.level_db[1]));
    app.auto.add(&format!("{auto}.meter.rms"), meter_r, &format!("{:.1} {:.1}", rms.level_db[0], rms.level_db[1]));
    // Mute / Solo, or the Master's loudness (S / I / TP, LUFS and dBTP are the meter symbols the
    // Audio panel's readout and its translations keep).
    match s.key {
        StripKey::Track(lane) => {
            let half = (parts.foot.width() - 4.0) / 2.0;
            for (k, (label, field, on, tip)) in
                [(switch_label("Mute"), "off", s.off, "Mute track"), (switch_label("Solo"), "solo", s.solo, "Solo track")].into_iter().enumerate()
            {
                let b = Rect::from_min_size(pos2(parts.foot.min.x + k as f32 * (half + 4.0), parts.foot.min.y), vec2(half, parts.foot.height()));
                let resp = widgets::text_button(ui, b, &label, on, t, egui::Id::unique(("mixer-switch", n, field))).on_hover_text(tr(tip));
                app.auto.add(&format!("{auto}.{}", if field == "off" { "mute" } else { "solo" }), b, tip);
                if resp.clicked() {
                    actions.push(("tracks.set".into(), json!({"audio": true, "index": lane, field: !on})));
                }
            }
        }
        StripKey::Master => {
            let snap = f.loudness.as_ref();
            let cell = |i: f32| Rect::from_min_size(pos2(parts.foot.min.x, parts.foot.min.y + i * 15.0), vec2(parts.foot.width(), 14.0));
            let rows = [
                ("S", snap.and_then(|x| x.short_term), "LUFS"),
                ("I", snap.and_then(|x| x.integrated), "LUFS"),
                ("TP", snap.and_then(|x| x.true_peak), "dBTP"),
            ];
            let mut line = vec![];
            for (i, (name, v, unit)) in rows.into_iter().enumerate() {
                let c = cell(i as f32);
                let value = super::loudness_ui::value_text(v);
                pt.text(c.left_center() + vec2(2.0, 0.0), Align2::LEFT_CENTER, name, Tokens::ui(10.5), t.text_dim);
                pt.text(pos2(c.min.x + 24.0, c.center().y), Align2::LEFT_CENTER, &value, Tokens::ui(10.5), t.hot_text);
                pt.text(pos2(c.max.x - 2.0, c.center().y), Align2::RIGHT_CENTER, unit, Tokens::ui(9.5), t.text_faint);
                line.push(format!("{name} {value}"));
            }
            app.auto.add("mixer.master.loudness", parts.foot, &line.join(" "));
        }
    }
}

/// A strip button's label: the translated word, or the English word's first letter
/// ("M" / "S"). The one-letter strings themselves are never catalog keys: a `tr("S")` elsewhere
/// (Saturation, Short-term) would have read Solo.
fn switch_label(word: &str) -> String {
    let t = tr(word);
    if t == word { word.chars().take(1).collect() } else { t.to_string() }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_fader_taper_round_trips_and_puts_zero_db_near_the_top() {
        assert_eq!(fader_pos(edit_sequence::SILENT_DB), 0.0);
        assert!((fader_pos(12.0) - 1.0).abs() < 1e-6);
        assert!(fader_pos(0.0) > 0.8 && fader_pos(0.0) < 0.9);
        for db in [-96.0, -80.0, -60.0, -48.0, -20.5, -6.0, 0.0, 3.5, 12.0] {
            assert!((fader_db(fader_pos(db)) - db).abs() <= 0.11, "{db}");
        }
        assert_eq!(fader_db(0.0), -96.0);
        assert_eq!(fader_db(1.0), 12.0);
        assert_eq!(fader_db(2.0), 12.0, "clamped");
        assert!(fader_pos(f64::NAN).is_finite());
    }

    #[test]
    fn the_fader_reads_out_signed_tenths_and_minus_infinity() {
        assert_eq!(db_text(-6.0), "-6.0");
        assert_eq!(db_text(0.0), "+0.0");
        assert_eq!(db_text(3.54), "+3.5");
        assert_eq!(db_text(-96.0), "-∞");
    }

    #[test]
    fn a_strip_lays_out_inside_itself_without_overlaps() {
        for master in [false, true] {
            let r = Rect::from_min_size(pos2(10.0, 20.0), vec2(if master { MASTER_W } else { STRIP_W }, MIN_H));
            let p = parts(r, master);
            let all = [p.head, p.fx, p.side, p.pan, p.body, p.foot];
            for a in all {
                assert!(r.contains_rect(a), "{a:?} in {r:?}");
            }
            for (i, a) in all.iter().enumerate() {
                for b in &all[i + 1..] {
                    assert!(!a.intersects(*b), "{a:?} overlaps {b:?}");
                }
            }
            assert!(p.body.height() >= 60.0, "room for a fader: {:?}", p.body);
        }
    }

    /// The Mute / Solo buttons read "M" / "S".
    #[test]
    fn the_mute_and_solo_buttons_read_m_and_s() {
        assert_eq!((switch_label("Mute"), switch_label("Solo")), ("M".to_string(), "S".to_string()));
    }

    #[test]
    fn a_plain_comp_has_only_the_master_strip() {
        let comp = Comp::new(64, 36, Default::default(), Default::default());
        let v = strips(&comp);
        assert_eq!(v.len(), 1);
        assert_eq!(v[0].key, StripKey::Master);
        assert_eq!((v[0].gain_db, v[0].keyed, v[0].bus), (0.0, false, None));
        assert_eq!(StripKey::Master.auto_id(), "mixer.master");
        assert_eq!(StripKey::Track(1).auto_id(), "mixer.track.1");
    }
}
