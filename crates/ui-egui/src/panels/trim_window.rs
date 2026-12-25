//! The Footage panel as a frame-accurate trim window.
//!
//! - **Keys** while the Footage panel has the focus ([`keys`], called first in `menus::invoke`): I / O
//!   mark, Alt+X clears, Shift+I / Shift+O go to the marks, the arrows (and Page Up / Down) step
//!   one frame, Shift 10, Home / End go to the footage's start / end, J / K / L shuttle. Anywhere
//!   else the keys keep their global meaning.
//! - **Rows** under the ruler ([`rows`]): a thumbnail strip, the frame number and timecode as
//!   fields, the marked duration, and the buttons Add to Composition, New Composition, Make
//!   Subclip and Import Whole Clip.
//! - **Playback** of the panel ([`playback`], Play and the shuttle): whole frames at the source
//!   rate, from the wall clock, with the rate steps of the Edit view's shuttle.
//! - **Import and Trim** ([`request`], [`frame`]): footage that arrives from File ▸ Import ▸ Import
//!   and Trim... (or any video import, when Settings ▸ Import ▸ Open the trim window after
//!   importing video says so) opens here one clip after another; "Skip the rest" ends the queue.
//!
//! Everything runs `footage.*` commands (`engine/src/commands/footage_trim.rs`,
//! `footage_marks.rs`, `footage_panel.rs`). New strings are `tr()` from the start.

use std::collections::VecDeque;

use effectcraft_engine::commands::footage_panel::FootageView;
use effectcraft_engine::project::{FootageKind, Item, ItemId, ItemKind};
use effectcraft_engine::time::{FrameRate, Tick};
use egui::{Align2, Color32, Rect, Sense, Stroke, pos2, vec2};
use serde_json::{Value, json};

use super::panel_kit as kit;
use super::timeline_core::TMap;
use crate::EffectcraftApp;
use crate::dock::PanelKind;
use crate::i18n::{tr, tr_args};
use crate::theme::Tokens;

/// Height of the thumbnail strip and of each row of fields / buttons.
const STRIP_H: f32 = 40.0;
const ROW_H: f32 = 28.0;

// ---------------------------------------------------------------- shuttle and playback

/// The panel's playback, saved between frames (egui temp data).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Shuttle {
    /// Frames per frame period: > 0 forward, < 0 backwards (up to 4×), 0 stopped.
    rate: i64,
    /// The footage it plays.
    item: u64,
    start_wall: f64,
    start_frame: i64,
    /// The frame it set last: anything else moving the panel's time (a scrub, a typed frame) stops it.
    last: Option<i64>,
    /// Play wraps from the end to the start; a shuttle stops at the ends.
    looping: bool,
}

fn shuttle_id() -> egui::Id {
    egui::Id::unique("footage-shuttle")
}

fn shuttle(ctx: &egui::Context) -> Shuttle {
    ctx.data(|d| d.get_temp(shuttle_id())).unwrap_or_default()
}

fn put_shuttle(ctx: &egui::Context, st: Shuttle) {
    ctx.data_mut(|d| d.insert_temp(shuttle_id(), st));
}

/// Whether the panel plays or shuttles now.
pub fn playing(ctx: &egui::Context) -> bool {
    shuttle(ctx).rate != 0
}

/// The shuttle rate after J (`reverse`), L (`forward`) or K (`stop`) from rate `cur`: again goes
/// 1×, 2×, 4×; the other direction restarts at 1×.
pub fn next_rate(cur: i64, direction: &str) -> i64 {
    match direction {
        "reverse" if cur < 0 => (cur * 2).max(-4),
        "reverse" => -1,
        "forward" if cur > 0 => (cur * 2).min(4),
        "forward" => 1,
        _ => 0,
    }
}

/// The frame a playback that started at `start` reaches after `elapsed` seconds at `rate`× the
/// frame rate `fps`: whole frames only.
pub fn frame_after(start: i64, rate: i64, elapsed: f64, fps: f64) -> i64 {
    let n = (elapsed.max(0.0) * fps * rate.unsigned_abs() as f64).floor() as i64;
    if rate < 0 { start.saturating_sub(n) } else { start.saturating_add(n) }
}

/// The frame rate the panel's footage is timed at (a solid takes the active comp's).
fn rate_of(app: &EffectcraftApp, item: ItemId) -> FrameRate {
    match app.session.project.item(item).map(|i| &i.kind) {
        Some(ItemKind::Footage(f)) => f.frame_rate,
        _ => app.session.active_comp().map(|c| c.frame_rate).unwrap_or(FrameRate::FPS_30),
    }
}

/// The last frame of a panel `dur` long.
fn last_frame(dur: Tick, fr: FrameRate) -> i64 {
    fr.frame_at((dur - fr.frame_duration()).max(Tick::ZERO)).max(0)
}

/// Start playing (`looping`: Play) or shuttling at `rate` from the panel's frame.
fn start(app: &EffectcraftApp, ctx: &egui::Context, rate: i64, looping: bool) -> Result<(), String> {
    let view = app.session.state.footage_panel.clone().ok_or("open footage in the Footage panel first")?;
    let fr = rate_of(app, view.item);
    let dur = app.session.project.item(view.item).and_then(|i| i.duration()).filter(|d| *d > Tick::ZERO).unwrap_or(Tick::from_seconds_f64(10.0));
    let last = last_frame(dur, fr);
    let mut frame = fr.frame_at(view.time).clamp(0, last);
    // Forward from the very end starts over; backwards from the very start has nowhere to go.
    if rate > 0 && frame >= last {
        frame = 0;
    }
    let now = ctx.input(|i| i.time);
    put_shuttle(ctx, Shuttle { rate, item: view.item.0, start_wall: now, start_frame: frame, last: None, looping });
    // (`playback` puts the panel on `frame` at its next step: `last` None is "not moved by anything else".)
    ctx.request_repaint();
    Ok(())
}

/// The Play button: stops, or plays from the panel's frame at 1× and wraps at the end.
pub fn toggle_play(app: &EffectcraftApp, ctx: &egui::Context) {
    if playing(ctx) {
        put_shuttle(ctx, Shuttle::default());
    } else {
        let _ = start(app, ctx, 1, true);
    }
}

/// `footage.panelShuttle {direction: forward|reverse|stop}`: J, K and L in the Footage panel.
fn shuttle_cmd(app: &mut EffectcraftApp, ctx: &egui::Context, p: &Value) -> Result<Value, String> {
    let dir = p.get("direction").and_then(Value::as_str).unwrap_or("forward");
    // K held, J / L step a frame back / forward, as in the Edit view (`edit_shuttle`).
    if dir != "stop" && ctx.input(|i| i.key_down(egui::Key::K)) {
        put_shuttle(ctx, Shuttle::default());
        let frames = if dir == "reverse" { -1 } else { 1 };
        app.session.execute("footage.step", json!({"frames": frames})).map_err(|e| e.to_string())?;
        return Ok(json!({"rate": 0}));
    }
    let want = next_rate(shuttle(ctx).rate, dir);
    if want == 0 {
        put_shuttle(ctx, Shuttle::default());
    } else {
        start(app, ctx, want, false)?;
    }
    Ok(json!({"rate": want}))
}

/// Every frame the Footage panel shows: advance the playback by whole frames, wrapping (Play) or
/// stopping at the ends. True while it plays. `dur`: the panel's length.
pub fn playback(app: &mut EffectcraftApp, ctx: &egui::Context, view: &FootageView, dur: Tick, fr: FrameRate) -> bool {
    let st = shuttle(ctx);
    if st.rate == 0 {
        return false;
    }
    let cur = fr.frame_at(view.time);
    // Another footage, or the time moved by something else (a scrub, a typed frame): stop.
    if st.item != view.item.0 || st.last.is_some_and(|l| l != cur) {
        put_shuttle(ctx, Shuttle::default());
        return false;
    }
    let last = last_frame(dur, fr);
    let now = ctx.input(|i| i.time);
    let target = frame_after(st.start_frame, st.rate, now - st.start_wall, fr.as_f64());
    let mut next = st;
    let (frame, keep) = if target > last {
        if st.looping {
            next.start_wall = now;
            next.start_frame = 0;
            (0, true)
        } else {
            (last, false)
        }
    } else if target < 0 {
        (0, false)
    } else {
        (target, true)
    };
    if frame != cur {
        let _ = app.session.execute("footage.setTime", json!({"frame": frame}));
    }
    next.last = Some(frame);
    if keep {
        put_shuttle(ctx, next);
        ctx.request_repaint();
    } else {
        put_shuttle(ctx, Shuttle::default());
    }
    keep
}

// ---------------------------------------------------------------- keys

/// The commands of the panel's own keys (`footage.panel*`), whatever the focus.
fn direct(id: &str) -> Option<(&'static str, Value)> {
    Some(match id {
        "footage.panelClearInOut" => ("footage.clearInOut", json!({})),
        "footage.panelGoToIn" => ("footage.go", json!({"to": "in"})),
        "footage.panelGoToOut" => ("footage.go", json!({"to": "out"})),
        _ => return None,
    })
}

/// What a global key command means while the Footage panel has the focus.
fn global(id: &str) -> Option<(&'static str, Value)> {
    Some(match id {
        "time.layerIn" => ("footage.setIn", json!({})),
        "time.layerOut" => ("footage.setOut", json!({})),
        "time.arrow.next" | "time.nextFrame" => ("footage.step", json!({"frames": 1})),
        "time.arrow.previous" | "time.previousFrame" => ("footage.step", json!({"frames": -1})),
        "time.arrow.forward10" | "time.forward10" => ("footage.step", json!({"frames": 10})),
        "time.arrow.back10" | "time.back10" => ("footage.step", json!({"frames": -10})),
        "time.start" => ("footage.go", json!({"to": "start"})),
        "time.end" => ("footage.go", json!({"to": "end"})),
        "time.workAreaStart" => ("footage.go", json!({"to": "in"})),
        "time.workAreaEnd" => ("footage.go", json!({"to": "out"})),
        "time.previousKey" => ("footage.panelShuttle", json!({"direction": "reverse"})),
        "time.nextKey" => ("footage.panelShuttle", json!({"direction": "stop"})),
        "timeline.reveal.levels" => ("footage.panelShuttle", json!({"direction": "forward"})),
        // M (and the numpad *, which marks the selected layers when there are some)
        // logs a marker on the footage.
        "timeline.reveal.masks" | "comp.addMarker" | "layer.addMarker" => ("footage.addMarker", json!({})),
        // Space plays / pauses the footage, not the comp preview.
        "playback.toggle" => ("footage.panelPlay", json!({})),
        _ => return None,
    })
}

/// The command `keys` would run for `id` now (the Footage panel focused and showing
/// footage), for the Footage scope's dispatch (`scope_keys`).
pub fn target(app: &EffectcraftApp, id: &str, params: &Value) -> Option<(&'static str, Value)> {
    if app.ui.focused != PanelKind::Footage || app.session.state.footage_panel.is_none() {
        return None;
    }
    // Edit view Insert (,) and Overwrite (.) from the trim window.
    if super::edit_timeline::edit_view(app) && params.as_object().is_none_or(|m| m.is_empty()) {
        match id {
            "view.zoomOut" => return Some(("footage.rippleInsertEdit", json!({}))),
            "view.zoomIn" => return Some(("footage.overlayEdit", json!({}))),
            _ => {}
        }
    }
    direct(id).or_else(|| params.as_object().is_none_or(|m| m.is_empty()).then(|| global(id)).flatten())
}

/// The Footage panel's keys, tried first by `menus::invoke`: `Some(result)` when the command is one
/// of the trim window's own (`footage.panel*`) or a global key that means something else while the
/// Footage panel has the focus; `None` leaves the command alone.
pub fn keys(app: &mut EffectcraftApp, ctx: &egui::Context, id: &str, params: &Value) -> Option<Result<Value, String>> {
    let panel = app.ui.focused == PanelKind::Footage && app.session.state.footage_panel.is_some();
    let run = |app: &mut EffectcraftApp, to: &str, p: Value| Some(crate::menus::invoke(app, ctx, to, p));
    if id == "footage.panelShuttle" {
        return Some(shuttle_cmd(app, ctx, params));
    }
    if id == "footage.panelPlay" {
        if panel {
            toggle_play(app, ctx);
        }
        return Some(Ok(Value::Null));
    }
    // Keys of the panel only: elsewhere they do nothing.
    if let Some((to, p)) = direct(id) {
        return if panel { run(app, to, p) } else { Some(Ok(Value::Null)) };
    }
    // A call that carries parameters (an agent asked for the global command) is left alone.
    if !panel || !params.as_object().is_none_or(|m| m.is_empty()) {
        return None;
    }
    let (to, p) = global(id)?;
    run(app, to, p)
}

// ---------------------------------------------------------------- the queue (Import and Trim)

/// Footage that arrived from an import and waits to be trimmed (egui temp data).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Queue {
    /// Background imports still running: (job, trim every video whatever Settings say).
    pub waiting: Vec<(String, bool)>,
    /// Footage still to open after the one on screen.
    pub next: VecDeque<u64>,
    /// The footage the queue opened last (on screen now).
    pub current: Option<u64>,
}

impl Queue {
    /// Whether something is still to come after the clip on screen.
    pub fn pending(&self) -> bool {
        !self.next.is_empty() || !self.waiting.is_empty()
    }
}

fn queue_id() -> egui::Id {
    egui::Id::unique("trim-queue")
}

/// The queue (tests).
pub fn queue(ctx: &egui::Context) -> Queue {
    ctx.data(|d| d.get_temp(queue_id())).unwrap_or_default()
}

fn put_queue(ctx: &egui::Context, q: Queue) {
    ctx.data_mut(|d| d.insert_temp(queue_id(), q));
}

fn ids_of(v: &Value) -> Vec<u64> {
    v.as_array().into_iter().flatten().filter_map(Value::as_u64).collect()
}

/// Whether `id` is footage worth a trim window: a video or an image sequence with a length, and
/// (unless `always`) long enough for Settings ▸ Import ▸ Open the trim window after importing video.
fn eligible(app: &EffectcraftApp, id: u64, always: bool) -> bool {
    let Some(ItemKind::Footage(f)) = app.session.project.item(ItemId(id)).map(|i| &i.kind) else { return false };
    matches!(f.kind, FootageKind::Video | FootageKind::Sequence)
        && (f.has_video || f.kind == FootageKind::Sequence)
        && f.duration > Tick::ZERO
        && (always || app.session.prefs.trim_after_import(f.duration.seconds()))
}

fn enqueue(app: &EffectcraftApp, q: &mut Queue, ids: &[u64], always: bool) {
    for id in ids {
        if eligible(app, *id, always) && q.current != Some(*id) && !q.next.contains(id) {
            q.next.push_back(*id);
        }
    }
}

/// `file.importAndTrim` (Event::Frontend `{job?, items?, always}`): trim what an import brings.
pub fn request(app: &mut EffectcraftApp, ctx: &egui::Context, params: &Value) {
    let always = params.get("always").and_then(Value::as_bool).unwrap_or(false);
    let mut q = queue(ctx);
    match params.get("job").and_then(Value::as_str) {
        Some(job) => match q.waiting.iter_mut().find(|(j, _)| j == job) {
            Some(w) => w.1 |= always,
            None => q.waiting.push((job.to_string(), always)),
        },
        None => enqueue(app, &mut q, &ids_of(&params["items"]), always),
    }
    put_queue(ctx, q);
    ctx.request_repaint();
}

/// Every frame: footage of finished imports joins the queue, and the next clip opens when none is
/// on screen. Opening something else in the Footage panel ends the queue.
pub fn frame(app: &mut EffectcraftApp, ctx: &egui::Context) {
    let mut q = queue(ctx);
    if q.waiting.is_empty() && q.next.is_empty() && q.current.is_none() {
        return;
    }
    for (job, always) in std::mem::take(&mut q.waiting) {
        let rec = app.session.job_log.iter().rev().find(|r| r.id == job).cloned();
        if rec.is_none() && app.session.tasks.iter().any(|t| format!("task:{}", t.id) == job) {
            q.waiting.push((job, always));
            continue;
        }
        if let Some(rec) = rec.filter(|r| r.status == "done") {
            enqueue(app, &mut q, &ids_of(&rec.result["items"]), always);
        }
    }
    if let Some(cur) = q.current
        && app.session.state.footage_panel.as_ref().map(|v| v.item.0) != Some(cur)
    {
        q = Queue { waiting: std::mem::take(&mut q.waiting), ..Queue::default() };
    }
    if q.current.is_none()
        && let Some(id) = q.next.pop_front()
    {
        match crate::menus::invoke(app, ctx, "footage.open", json!({"item": id})) {
            Ok(_) => q.current = Some(id),
            Err(e) => app.ui.status = e,
        }
    }
    if !q.waiting.is_empty() {
        ctx.request_repaint_after(std::time::Duration::from_millis(100));
    }
    put_queue(ctx, q);
}

/// The clip on screen is done: the next one opens (when there is one).
fn advance(ctx: &egui::Context) {
    let mut q = queue(ctx);
    q.current = None;
    put_queue(ctx, q);
    ctx.request_repaint();
}

/// "Skip the rest": nothing more is opened; the clip on screen stays.
pub fn skip_rest(ctx: &egui::Context) {
    let mut q = queue(ctx);
    q.next.clear();
    q.waiting.clear();
    put_queue(ctx, q);
}

// ---------------------------------------------------------------- the rows

/// Height of the rows [`rows`] adds under the ruler in a panel `rect`: the strip, then the fields
/// and the buttons; none in a panel too short for them.
pub fn extra_height(rect: Rect) -> f32 {
    if rect.height() >= 330.0 {
        STRIP_H + 2.0 * ROW_H
    } else if rect.height() >= 240.0 {
        2.0 * ROW_H
    } else {
        0.0
    }
}

/// The marked frames of the panel as (In, Out), both inclusive source frames; the whole file when
/// unmarked. `last`: the footage's last frame.
pub fn marked_frames(view: &FootageView, fr: FrameRate, last: i64) -> (i64, i64) {
    let a = view.in_point.map_or(0, |t| fr.frame_at(t)).clamp(0, last);
    let b = view.out_point.map_or(last, |t| fr.frame_at(t) - 1).clamp(a, last);
    (a, b)
}

/// The text of the frame field once Enter is pressed: a frame number (`+12` / `-12`: that many
/// frames on / back). Moves the panel there.
pub fn commit_frame(app: &mut EffectcraftApp, text: &str) -> Result<(), String> {
    let t = text.trim();
    let n: i64 = t.parse().map_err(|_| format!("not a frame number: `{t}`"))?;
    let (id, p) = if t.starts_with(['+', '-']) { ("footage.step", json!({"frames": n})) } else { ("footage.setTime", json!({"frame": n})) };
    app.session.execute(id, p).map(|_| ()).map_err(|e| e.to_string())
}

/// The text of the timecode field once Enter is pressed (the footage's rate and Start Timecode).
pub fn commit_timecode(app: &mut EffectcraftApp, text: &str) -> Result<(), String> {
    app.session.execute("footage.go", json!({"timecode": text.trim()})).map(|_| ()).map_err(|e| e.to_string())
}

/// A one-line field showing `current` until it is edited; `Some(text)` when Enter commits it.
fn text_cell(app: &mut EffectcraftApp, ui: &mut egui::Ui, rect: Rect, name: &str, current: &str) -> Option<String> {
    let t = app.tokens;
    let key = egui::Id::unique(("trim-field", name));
    let (mut buf, editing): (String, bool) = ui.data(|d| d.get_temp(key)).unwrap_or_default();
    if !editing {
        buf = current.to_owned();
    }
    let resp = crate::widgets::text_field(ui, rect, &mut buf, "", &t);
    app.auto.add(&format!("footage.{name}"), rect, current);
    let enter = ui.input(|i| i.key_pressed(egui::Key::Enter));
    let mut commit = None;
    if resp.has_focus() {
        ui.data_mut(|d| d.insert_temp(key, (buf, true)));
    } else {
        if resp.lost_focus() && enter {
            commit = Some(buf);
        }
        ui.data_mut(|d| d.insert_temp(key, (String::new(), false)));
    }
    commit
}

/// Width of a button with label `s`.
fn button_width(s: &str) -> f32 {
    (s.chars().count() as f32 * 7.0 + 26.0).max(72.0)
}

/// Draw the rows under the Footage panel's ruler into `area` (see [`extra_height`]).
#[allow(clippy::too_many_arguments)]
pub fn rows(app: &mut EffectcraftApp, ui: &mut egui::Ui, area: Rect, ruler: Rect, item: &Item, view: &FootageView, dur: Tick, fr: FrameRate) {
    let t = app.tokens;
    let ctx = ui.ctx().clone();
    let p = ui.painter().with_clip_rect(area);
    let id = view.item;
    let last = last_frame(dur, fr);
    let cur = fr.frame_at(view.time);
    let (fin, fout) = marked_frames(view, fr, last);
    let mut y = area.min.y;
    // Thumbnail strip: the footage across the ruler's width; click or drag scrubs.
    if area.height() > 2.0 * ROW_H + 1.0 {
        let strip = Rect::from_min_max(pos2(ruler.min.x, y + 2.0), pos2(ruler.max.x, y + STRIP_H - 2.0));
        p.rect_filled(strip, 2.0, t.tl_ruler_bg);
        if let ItemKind::Footage(f) = &item.kind
            && f.kind != FootageKind::Still
            && f.duration > Tick::ZERO
            && f.width > 0
            && f.height > 0
        {
            let tm = TMap { x0: strip.min.x, start: 0.0, pps: strip.width() as f64 / dur.seconds().max(1e-6) };
            super::edit_thumbs::draw_item(app, &ctx, &p, id, f, strip, strip, &tm, !playing(&ctx));
            // The unmarked parts dim; the current frame is a line.
            let x_of = |frame: i64| tm.x(frame as f64 / fr.as_f64());
            let shade = Color32::from_black_alpha(130);
            if fin > 0 {
                p.rect_filled(Rect::from_min_max(strip.min, pos2(x_of(fin).clamp(strip.min.x, strip.max.x), strip.max.y)), 0.0, shade);
            }
            if fout < last {
                p.rect_filled(Rect::from_min_max(pos2(x_of(fout + 1).clamp(strip.min.x, strip.max.x), strip.min.y), strip.max), 0.0, shade);
            }
        }
        let cx = strip.min.x + (view.time.seconds() / dur.seconds().max(1e-9)) as f32 * strip.width();
        p.line_segment([pos2(cx, strip.min.y), pos2(cx, strip.max.y)], Stroke::new(1.5, t.cti));
        let resp = ui.interact(strip, egui::Id::unique("footage-strip"), Sense::click_and_drag());
        app.auto.add("footage.strip", strip, "Thumbnail strip");
        if (resp.clicked() || resp.dragged())
            && let Some(pt) = resp.interact_pointer_pos()
        {
            let s = ((pt.x - strip.min.x) / strip.width()).clamp(0.0, 1.0) as f64 * dur.seconds();
            kit::exec(app, "footage.setTime", json!({"time": s}));
        }
        y += STRIP_H;
    }
    // Fields: frame number, timecode, the marked span.
    let fields = Rect::from_min_size(pos2(area.min.x, y), vec2(area.width(), ROW_H));
    let (fy, fh) = (fields.min.y + 4.0, 20.0);
    let mut x = fields.min.x + 10.0;
    let label = |p: &egui::Painter, x: f32, s: &str| p.text(pos2(x, fields.center().y), Align2::LEFT_CENTER, tr(s), Tokens::ui(11.0), t.text_dim).max.x + 6.0;
    x = label(&p, x, "Frame");
    if let Some(text) = text_cell(app, ui, Rect::from_min_size(pos2(x, fy), vec2(64.0, fh)), "frameField", &cur.to_string())
        && let Err(e) = commit_frame(app, &text)
    {
        app.ui.status = e;
    }
    x += 64.0 + 12.0;
    x = label(&p, x, "Timecode");
    let tc = effectcraft_engine::commands::footage_panel::timecode(Some(item), fr, cur);
    if let Some(text) = text_cell(app, ui, Rect::from_min_size(pos2(x, fy), vec2(100.0, fh)), "timecodeField", &tc)
        && let Err(e) = commit_timecode(app, &text)
    {
        app.ui.status = e;
    }
    x += 100.0 + 12.0;
    let clear = tr("Clear In/Out");
    let w = button_width(clear);
    if kit::button(app, ui, Rect::from_min_size(pos2(x, fy), vec2(w, fh)), "footage.clearInOut", clear, false) {
        kit::exec(app, "footage.clearInOut", json!({}));
    }
    x += w + 12.0;
    if x + 160.0 < fields.max.x {
        let n = fout - fin + 1;
        let tc_of = |frame: i64| effectcraft_engine::commands::footage_panel::timecode(Some(item), fr, frame);
        let span = effectcraft_engine::time::format_timecode_ae(n, fr, false);
        let text = tr_args("In {}  Out {}  Duration {} frames ({})", &[&tc_of(fin), &tc_of(fout), &n, &span]);
        p.text(pos2(x, fields.center().y), Align2::LEFT_CENTER, text, Tokens::mono(11.0), t.text_dim);
    }
    y += ROW_H;
    // Buttons.
    let row = Rect::from_min_size(pos2(area.min.x, y), vec2(area.width(), ROW_H));
    let by = row.min.y + 4.0;
    let mut x = row.min.x + 10.0;
    let current = queue(&ctx).current == Some(id.0);
    let button = |app: &mut EffectcraftApp, ui: &mut egui::Ui, x: &mut f32, auto: &str, label: &str, primary: bool| -> bool {
        let label = tr(label);
        let w = button_width(label);
        let hit = kit::button(app, ui, Rect::from_min_size(pos2(*x, by), vec2(w, 20.0)), auto, label, primary);
        *x += w + 6.0;
        hit
    };
    if button(app, ui, &mut x, "footage.addToComp", "Add to Timeline", true) {
        add_to_comp(app, id);
        if current {
            advance(&ctx);
        }
    }
    if button(app, ui, &mut x, "footage.newComp", "New Timeline", false) {
        new_comp(app, id);
        if current {
            advance(&ctx);
        }
    }
    if button(app, ui, &mut x, "footage.makeSubclip", "Make Subclip", false) {
        // Through its name prompt.
        if let Err(e) = crate::menus::invoke(app, &ctx, "footage.makeSubclip", json!({"item": id.0})) {
            app.ui.status = e;
        }
    }
    if button(app, ui, &mut x, "footage.importWhole", "Import Whole Clip", false) {
        kit::exec(app, "footage.clearInOut", json!({"item": id.0}));
        kit::exec(app, "footage.close", json!({}));
        advance(&ctx);
    }
    // The queue: how many clips follow, skip this one, or end the queue.
    let q = queue(&ctx);
    if current && q.pending() {
        let skip = tr("Skip the rest");
        let next = tr("Next clip");
        let (ws, wn) = (button_width(skip), button_width(next));
        let more = tr_args("{} more to trim", &[&(q.next.len() + q.waiting.len())]);
        let mut rx = row.max.x - 10.0 - ws;
        if rx > x + wn + 120.0 {
            if kit::button(app, ui, Rect::from_min_size(pos2(rx, by), vec2(ws, 20.0)), "footage.skipRest", skip, false) {
                skip_rest(&ctx);
            }
            rx -= wn + 6.0;
            if kit::button(app, ui, Rect::from_min_size(pos2(rx, by), vec2(wn, 20.0)), "footage.nextClip", next, false) {
                advance(&ctx);
            }
            p.text(pos2(rx - 8.0, row.center().y), Align2::RIGHT_CENTER, more, Tokens::ui(11.0), t.text_dim);
        }
    }
}

/// Add to Composition: the footage, honouring its In / Out marks, into the active composition at
/// its current time (an Edit-view sequence takes it as a clip).
pub fn add_to_comp(app: &mut EffectcraftApp, item: ItemId) {
    let id = if super::edit_timeline::edit_view(app) { "clip.add" } else { "layer.addItem" };
    kit::exec(app, id, json!({"item": item.0}));
}

/// New Composition: a composition of the footage's size and rate, as long as its marked range.
pub fn new_comp(app: &mut EffectcraftApp, item: ItemId) {
    if kit::exec(app, "project.select", json!({"items": [item.0]})).is_some() {
        kit::exec(app, "file.newCompFromSelection", json!({}));
    }
}

#[cfg(test)]
mod tests {
    use effectcraft_engine::Session;

    use super::*;

    /// Comma and period from the focused trim window insert and
    /// overwrite in Edit view.
    #[test]
    fn edit_view_trim_window_insert_and_overwrite() {
        let mut app = EffectcraftApp::new(Session::default());
        app.session.execute("sequence.new", json!({})).unwrap();
        app.ui.focused = PanelKind::Footage;
        app.session.state.footage_panel = Some(FootageView { item: ItemId(1), time: Tick::ZERO, in_point: None, out_point: None });

        assert_eq!(target(&app, "view.zoomOut", &json!({})), Some(("footage.rippleInsertEdit", json!({}))));
        assert_eq!(target(&app, "view.zoomIn", &Value::Null), Some(("footage.overlayEdit", json!({}))));
        assert_eq!(target(&app, "view.zoomOut", &json!({"scale": 2})), None);
        assert_eq!(target(&app, "time.layerIn", &json!({})), Some(("footage.setIn", json!({}))));
    }
}
