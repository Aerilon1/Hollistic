//! The one dispatch point for the fork's own effect header editors in Effect Controls.
//!
//! Upstream's `effect_controls.rs` picks an effect's header editor (the custom UI under the
//! effect's name) by effect id twice: `editor_height` and the draw match. The fork's effects add
//! a row to [`EDITORS`] instead, so `effect_controls.rs` keeps just two `// custom:` lines (its
//! fall-through arms call [`height`] and [`editor`]) and never grows another arm.
//!
//! A row is `Editor { id, height, draw }`. `draw` gets everything the upstream editors get
//! (`&ectx` included: an editor that doesn't need it ignores it) and registers its own automation
//! ids. [`READOUTS`] is the second table: providers for a viewer `Pick` handle's "depth 0.42
//! here" text (see `fx_handles`).
//!
//! "works on layers only" ([`bus_note`]): an effect that passes through on an audio bus
//! (`audio_rack::layers_only`) gets a note under its name while the shown layer is a bus.
//!
//! Auto Duck's note ([`sidechain_note`]) when its sidechain gives no key.

use effectcraft_engine::effects::{audio_rack, autoreframe};
use effectcraft_engine::project::{GroupKind, Layer, PropGroup};
use effectcraft_engine::render::EvalCtx;
use egui::{Align2, Rect, pos2, vec2};
use serde_json::Value;

use crate::i18n::tr;
use crate::theme::Tokens;
use crate::{EffectcraftApp, widgets};

pub type Actions = Vec<(String, serde_json::Value)>;

/// Draws one effect's header editor into `r` (below the effect's name, `height` tall).
pub type DrawFn = fn(&mut EffectcraftApp, &mut egui::Ui, &egui::Painter, &Layer, &PropGroup, &EvalCtx, Rect, &mut Actions);

/// One effect's header editor.
pub struct Editor {
    /// The effect id (`EffectSpec::id`).
    pub id: &'static str,
    /// Height of the editor for this instance at this panel width.
    pub height: fn(&PropGroup, f32) -> f32,
    pub draw: DrawFn,
    /// An editor whose height depends on text only the layout knows (Flow Retime's
    /// wrapped readout and notes) lays itself out without drawing: it gets the same arguments as
    /// `draw` and the width, and returns the height. Effect Controls asks it before it places the
    /// rows below, so the first frame is right; `None`: `height` is the height.
    pub measure: Option<MeasureFn>,
}

/// [`Editor::measure`].
pub type MeasureFn = fn(&mut EffectcraftApp, &mut egui::Ui, &Layer, &PropGroup, &EvalCtx, f32) -> f32;

/// The fork's header editors, one row per effect.
pub const EDITORS: &[Editor] = &[
    // Blur Faces — Analyse Again, the progress and the face list.
    Editor { id: effectcraft_engine::effects::faceblur::ID, height: super::faceblur_ui::height, draw: super::faceblur_ui::editor, measure: None },
    Editor { id: autoreframe::ID, height: auto_reframe_height, draw: auto_reframe_draw, measure: None },
    // The EQ's presets menu and response graph.
    Editor { id: effectcraft_engine::effects::audio_eq::ID, height: super::audio_eq_ui::height, draw: super::audio_eq_ui::editor, measure: None },
    // The Graphic EQ's slider graph.
    Editor { id: effectcraft_engine::effects::audio_geq::ID, height: super::audio_eq_ui::geq_height, draw: super::audio_eq_ui::geq_editor, measure: None },
    // Remove Background's status line ("Tracking…").
    Editor { id: effectcraft_engine::effects::autocutout::ID, height: cutout_height, draw: cutout_header, measure: None },
    // Auto Duck's note when its sidechain gives no key (a cycle, a missing layer, …).
    Editor { id: effectcraft_engine::effects::audio_side::AUTODUCK_ID, height: no_height, draw: sidechain_note, measure: Some(sidechain_note_height) },
    // Voice Isolation's Restore warning while Restore is on.
    Editor { id: effectcraft_engine::effects::audio_voice::ID, height: restore_note_height, draw: restore_note, measure: None },
    // Get Noise Profile (with the cached status line) and Hum Removal's Detect.
    Editor {
        id: effectcraft_engine::effects::audio_restore::NOISE_ID,
        height: super::audio_restore_ui::noise_height,
        draw: super::audio_restore_ui::noise_header,
        measure: None,
    },
    Editor {
        id: effectcraft_engine::effects::audio_restore::HUM_ID,
        height: super::audio_restore_ui::hum_height,
        draw: super::audio_restore_ui::hum_header,
        measure: None,
    },
];

// ---------------------------------------------------------------- the sidechain note

/// Voice Isolation's Restore is on in `g`.
fn restore_on(g: &PropGroup) -> bool {
    g.prop("restore").is_some_and(|p| p.value.as_enum() == 1)
}

/// Voice Isolation's notes in `g` (the Fast hint, the Restore warning).
fn voice_notes(g: &PropGroup) -> Vec<&'static str> {
    let mode = g.prop("mode").map_or(0, |p| p.value.as_enum());
    effectcraft_engine::effects::audio_voice::notes(mode, if restore_on(g) { 1 } else { 0 })
}

/// The notes' height (0 with none). No `tr()`: translations are tabled outside
/// captions and voice generation. every note (the Fast hint too).
fn restore_note_height(g: &PropGroup, width: f32) -> f32 {
    let notes = voice_notes(g);
    // The add-on's button row while the mode's model isn't there.
    let addon = if crate::panels::addons::ready_now(voice_addon(g)) == Some(false) { 28.0 } else { 0.0 };
    if notes.is_empty() {
        return addon;
    }
    let lines: f32 = notes.iter().map(|n| (n.chars().count() as f32 * 5.6 / (width - 28.0).max(60.0)).ceil().clamp(1.0, 6.0)).sum();
    4.0 + 14.0 * lines + addon
}

/// The AI add-on Voice Isolation's mode needs (Fast: `voice-isolation`; Best and Music:
/// `voice-isolation-best`).
fn voice_addon(g: &PropGroup) -> &'static str {
    if g.prop("mode").map_or(0, |p| p.value.as_enum()) == 0 { "voice-isolation" } else { "voice-isolation-best" }
}

/// The warning under Voice Isolation's name (automation id
/// `effectControls.restoreNote.<uid>`). above it while Mode is Fast, the Fast hint
/// (`effectControls.voiceModeHint.<uid>`).
#[allow(clippy::too_many_arguments)]
fn restore_note(app: &mut EffectcraftApp, ui: &mut egui::Ui, p: &egui::Painter, _: &Layer, g: &PropGroup, _: &EvalCtx, r: Rect, _: &mut Actions) {
    let t = app.tokens;
    let mut y = r.min.y + 2.0;
    for text in voice_notes(g) {
        let (color, key) =
            if text == effectcraft_engine::effects::audio_voice::RESTORE_HELP { (t.warning, "restoreNote") } else { (t.text_dim, "voiceModeHint") };
        let galley = p.layout(text.to_string(), Tokens::ui(11.0), color, (r.width() - 28.0).max(60.0));
        let at = pos2(r.min.x + 24.0, y);
        let size = galley.size();
        p.galley(at, galley, color);
        app.auto.add(&format!("effectControls.{key}.{}", g.uid), Rect::from_min_size(at, size), text);
        y += size.y;
    }
    // The mode's model as an AI add-on (Best: "Not available" unless it came with the app).
    if crate::panels::addons::ready_now(voice_addon(g)) == Some(false) {
        let b = Rect::from_min_size(pos2(r.min.x + 24.0, y + 3.0), egui::vec2((r.width() - 48.0).clamp(80.0, 220.0), 22.0));
        crate::panels::addons::rect_button(app, ui, b, voice_addon(g), &format!("effectControls.voice.{}", g.uid));
    }
}

/// An Effect Controls action as it is dispatched: setting a Voice Isolation's
/// Restore goes through `audio.isolateVoice.restore` (De-ess turns on with it, one undo step).
pub fn reroute(app: &EffectcraftApp, id: String, params: Value) -> (String, Value) {
    if id != "prop.set" {
        return (id, params);
    }
    let (Some(layer), Some(prop), Some(value)) = (params.get("layer").and_then(Value::as_u64), params.get("prop").and_then(Value::as_u64), params.get("value"))
    else {
        return (id, params);
    };
    match effectcraft_engine::audio_cache::restore_action(&app.session, layer, prop, value) {
        Some(r) => r,
        None => (id, params),
    }
}

fn no_height(_: &PropGroup, _: f32) -> f32 {
    0.0
}

/// Why effect `g` of `layer` gets no sidechain key (`audio.bus.list`'s note), if it gets none.
fn sidechain_note_text(layer: &Layer, g: &PropGroup, ectx: &EvalCtx) -> Option<&'static str> {
    effectcraft_engine::render::audio::sidechain_notes(ectx.comp).into_iter().find(|n| n.layer == layer.id && n.effect == g.uid).map(|n| tr(n.note))
}

fn sidechain_note_height(_: &mut EffectcraftApp, _: &mut egui::Ui, layer: &Layer, g: &PropGroup, ectx: &EvalCtx, width: f32) -> f32 {
    let Some(text) = sidechain_note_text(layer, g, ectx) else { return 0.0 };
    let lines = (text.chars().count() as f32 * 5.6 / (width - 28.0).max(60.0)).ceil().clamp(1.0, 5.0);
    4.0 + 14.0 * lines
}

/// The note under Auto Duck's name (automation id `effectControls.sidechainNote.<uid>`).
#[allow(clippy::too_many_arguments)]
fn sidechain_note(app: &mut EffectcraftApp, _: &mut egui::Ui, p: &egui::Painter, layer: &Layer, g: &PropGroup, ectx: &EvalCtx, r: Rect, _: &mut Actions) {
    let Some(text) = sidechain_note_text(layer, g, ectx) else { return };
    let t = app.tokens;
    let galley = p.layout(text.to_string(), Tokens::ui(11.0), t.warning, (r.width() - 28.0).max(60.0));
    let at = pos2(r.min.x + 24.0, r.min.y + 2.0);
    let size = galley.size();
    p.galley(at, galley, t.warning);
    app.auto.add(&format!("effectControls.sidechainNote.{}", g.uid), Rect::from_min_size(at, size), text);
}

/// A `Pick` handle's readout provider: the text to draw beside a picked point (layer-space point
/// of the effect), or `None` for no text. Keyed by effect id.
pub type Readout = fn(&EffectcraftApp, &Layer, &PropGroup, [f64; 2]) -> Option<String>;

/// Readout providers for `Show::Value` picks (Bokeh Blur's "map 0.42 here").
pub const READOUTS: &[(&str, Readout)] = &[(effectcraft_engine::effects::bokeh::ID, map_here)];

/// "map 0.42 here": the Blur Map value Bokeh Blur's last render of this instance
/// read under its Focus Point (nothing before a first render, or once the point moved). No `tr()`:
/// translations are tabled outside captions and voice.
fn map_here(_: &EffectcraftApp, _: &Layer, g: &PropGroup, p: [f64; 2]) -> Option<String> {
    effectcraft_engine::effects::bokeh_map::map_here(g.uid as u32, p).map(map_text)
}

/// The Blur Map readout's text for map value `v`.
pub fn map_text(v: f32) -> String {
    format!("map {v:.2} here")
}

fn auto_reframe_height(_: &PropGroup, _: f32) -> f32 {
    super::reframe_ui::EDITOR_HEIGHT
}

#[allow(clippy::too_many_arguments)]
fn auto_reframe_draw(
    app: &mut EffectcraftApp,
    ui: &mut egui::Ui,
    p: &egui::Painter,
    layer: &Layer,
    g: &PropGroup,
    _: &EvalCtx,
    r: Rect,
    actions: &mut Actions,
) {
    super::reframe_ui::editor(app, ui, p, layer, g, r, actions)
}

// ---------------------------------------------------------------- Remove Background

fn cutout_height(g: &PropGroup, width: f32) -> f32 {
    // The span bar row once something is prompted.
    let prompted = matches!(g.get(effectcraft_engine::effects::autocutout::DATA).map(|p| &p.value), Some(effectcraft_engine::keyframe::Value::Str(s)) if s.contains("\"anchors\":[{"));
    if prompted { 22.0 + super::cutout_tool::SPAN_BAR + 2.0 + chip_rows(cutout_chips(g).len(), width) as f32 * CHIP.y } else { 22.0 }
}

/// The space one of the header's Show chips takes.
const CHIP: egui::Vec2 = vec2(118.0, 22.0);

/// How many Show chips a header `width` wide has side by side.
fn chips_across(width: f32) -> usize {
    (((width - 18.0) / CHIP.x) as usize).max(1)
}

fn chip_rows(chips: usize, width: f32) -> usize {
    chips.div_ceil(chips_across(width))
}

/// The separate cutouts the header lists (id, name, shown), to show or hide each: with two or more
/// (Isolate Each Person / Character), and not over frames the user froze (they are finished).
fn cutout_chips(g: &PropGroup) -> Vec<(u32, String, bool)> {
    use effectcraft_engine::effects::autocutout::{CutoutData, DATA, frozen};
    use effectcraft_engine::keyframe::Value;
    let text = |id: &str| match g.get(id).map(|p| &p.value) {
        Some(Value::Str(s)) => s.as_str(),
        _ => "",
    };
    if frozen::Frozen::from_json(text(frozen::FROZEN)).is_some_and(|f| !f.auto) {
        return vec![];
    }
    let d = CutoutData::from_json(text(DATA));
    let v: Vec<_> = d.objects.iter().filter(|o| !d.segments(o.id).is_empty()).map(|o| (o.id, o.name.clone(), o.visible)).collect();
    if v.len() > 1 { v } else { vec![] }
}

/// Remove Background's header line for instance `uid` with `objects` prompted objects (translations
/// tabled: not captions or voice).
pub fn cutout_line(uid: u64, objects: usize) -> String {
    use effectcraft_engine::effects::autocutout::{Status, last_status};
    match (objects, last_status(uid as u32)) {
        (_, Some(Status::ExcludeNeedsSubject)) => "Exclude needs a subject: the layer is untouched".to_string(),
        // A running propagation's count (ahead of the 0-objects hint).
        _ if super::cutout_tool::progress_line(uid).is_some() => super::cutout_tool::progress_line(uid).unwrap_or_default(),
        (0, _) => "Paint over the subject with the Remove Background tool (Alt+W)".to_string(), // Hollistic
        (_, Some(Status::Propagating)) => "Tracking…".to_string(),
        // The refine job failed: its reason, not "Refining edges…" for ever.
        // The job's own failed renders leave Ready, and the viewer may not render
        // again before the playhead moves: Ready with Soft edges chosen says so too.
        (_, Some(st @ (Status::RefiningEdges | Status::Ready)))
            if effectcraft_engine::cutout_job::refine_failure(uid).is_some()
                && (st == Status::RefiningEdges
                    || effectcraft_engine::effects::autocutout::edges::last_resolved(uid as u32)
                        .is_some_and(|r| r.mode == effectcraft_engine::effects::autocutout::edges::Mode::Soft)) =>
        {
            format!("Soft edges failed: {}", effectcraft_engine::cutout_job::refine_failure(uid).unwrap_or_default())
        }
        // The soft edges' job and Edge Mode's choice.
        _ if super::cutout_tool::refine_line(uid).is_some() => super::cutout_tool::refine_line(uid).unwrap_or_default(),
        (_, Some(Status::RefiningEdges)) => "Refining edges…".to_string(),
        (_, Some(Status::NeedsMattingModel)) => "Soft edges need the matting model (vitmatte-small): showing Hard edges".to_string(),
        (n, _) => {
            let objects = format!("{n} object{}", if n == 1 { "" } else { "s" });
            match effectcraft_engine::effects::autocutout::edges::last_resolved(uid as u32) {
                Some(r) => format!("{objects} · {}", r.line()),
                None => objects,
            }
        }
    }
}

/// A frozen Remove Background's header line (translations tabled).
pub fn frozen_line(uid: u64) -> String {
    use effectcraft_engine::effects::autocutout::{Status, last_status};
    match last_status(uid as u32) {
        Some(Status::FrozenLive) => "Frozen frames unusable: rendering live (see the log)".to_string(),
        _ => "Frozen".to_string(),
    }
}

#[allow(clippy::too_many_arguments)]
fn cutout_header(app: &mut EffectcraftApp, ui: &mut egui::Ui, p: &egui::Painter, layer: &Layer, g: &PropGroup, ectx: &EvalCtx, r: Rect, _: &mut Actions) {
    use effectcraft_engine::effects::autocutout;
    let pr = effectcraft_engine::effects::flatten_params(g, &mut |pp| ectx.value(layer, pp));
    let d = autocutout::data(&pr);
    let objects = d.objects.iter().filter(|o| !d.segments(o.id).is_empty()).count();
    // frozen: the line says so, with Unfreeze.
    let frozen = autocutout::frozen::is_frozen(&pr);
    let text = if frozen { frozen_line(g.uid) } else { cutout_line(g.uid, objects) };
    if text.starts_with("Tracking…") || text.starts_with("Refining edges…") {
        ui.ctx().request_repaint_after(std::time::Duration::from_millis(250));
    }
    // A running propagation can be cancelled.
    let running = !frozen && effectcraft_engine::cutout_job::progress(g.uid).is_some();
    let sr = Rect::from_min_size(pos2(r.min.x + 24.0, r.min.y + 3.0), vec2((r.width() - if frozen || running { 110.0 } else { 24.0 }).max(40.0), 16.0));
    if running {
        let br = Rect::from_min_size(pos2(r.max.x - 82.0, r.min.y + 2.0), vec2(76.0, 18.0));
        let id = format!("effectControls.autoCutout.{}.cancel", g.uid);
        if crate::widgets::text_button(ui, br, crate::i18n::tr("Cancel"), false, &app.tokens, egui::Id::unique(id.as_str())).clicked() {
            app.ui.status = match app.session.execute("cutout.cancel", serde_json::json!({"effect": g.uid})) {
                Ok(_) => String::new(),
                Err(e) => e.to_string(),
            };
        }
        app.auto.add(&id, br, "Cancel");
    }
    if frozen {
        let br = Rect::from_min_size(pos2(r.max.x - 82.0, r.min.y + 2.0), vec2(76.0, 18.0));
        let id = format!("effectControls.autoCutout.{}.unfreeze", g.uid);
        if crate::widgets::text_button(ui, br, crate::i18n::tr("Unfreeze"), false, &app.tokens, egui::Id::unique(id.as_str())).clicked() {
            app.ui.status = match app.session.execute("cutout.unfreeze", serde_json::json!({"layer": layer.id.0, "effect": g.uid})) {
                Ok(_) => String::new(),
                Err(e) => e.to_string(),
            };
        }
        app.auto.add(&id, br, "Unfreeze");
    }
    p.text(pos2(sr.min.x, sr.center().y), Align2::LEFT_CENTER, &text, Tokens::ui(11.5), app.tokens.text_dim);
    app.auto.add(&format!("effectControls.autoCutout.{}.status", g.uid), sr, &text);
    // The separate cutouts under the span bar: click one to show or hide it.
    let across = chips_across(r.width());
    for (i, (id, name, shown)) in cutout_chips(g).into_iter().enumerate() {
        let at = pos2(r.min.x + 18.0 + (i % across) as f32 * CHIP.x, r.min.y + 24.0 + super::cutout_tool::SPAN_BAR + (i / across) as f32 * CHIP.y);
        let cr = Rect::from_min_size(at, vec2((CHIP.x - 6.0).min(r.max.x - at.x).max(20.0), 18.0));
        let auto = format!("effectControls.autoCutout.{}.show.{id}", g.uid);
        let label = crate::widgets::check_label(shown, &name);
        let tip = if shown { "Shown: click to hide this cutout" } else { "Hidden: click to show this cutout" };
        if crate::widgets::text_button(ui, cr, &label, false, &app.tokens, egui::Id::unique(auto.as_str())).on_hover_text(crate::i18n::tr(tip)).clicked() {
            let q = serde_json::json!({"layer": layer.id.0, "effect": g.uid, "action": "visible", "object": id, "visible": !shown});
            app.ui.status = match app.session.execute("cutout.objects", q) {
                Ok(_) => String::new(),
                Err(e) => e.to_string(),
            };
        }
        app.auto.add(&auto, cr, &name);
    }
    // The span bar with Previous / Next Problem.
    if r.height() >= 22.0 + super::cutout_tool::SPAN_BAR {
        let br = Rect::from_min_size(pos2(r.min.x + 18.0, r.min.y + 22.0), vec2((r.width() - 18.0).max(60.0), super::cutout_tool::SPAN_BAR));
        super::cutout_tool::span_bar(app, ui, p, br, layer, Some(g.uid), &format!("effectControls.cutout.{}.span", g.uid));
    }
}

/// What [`watch_cutout`] saw, per app. was process-wide (one app's
/// re-key put another's off, and one landed in the next test's app). An app is its session's
/// layer cache (a `Weak` keeps the address from being reused while the entry lives).
struct CutoutSeen {
    app: std::sync::Weak<effectcraft_engine::render::LayerCache>,
    /// The last mask epoch re-keyed for.
    epoch: u64,
    /// When it last re-keyed, and whether a re-key waits for the throttle.
    last: Option<std::time::Instant>,
    late: bool,
}

static CUTOUT_SEEN: std::sync::Mutex<Vec<CutoutSeen>> = std::sync::Mutex::new(Vec::new());

/// Every frame (`ai_panel::watch`): when Remove Background masks landed, cached viewer
/// frames are keyed anew (a revision bump re-reads content keys, as for Flow Retime's drawings).
pub fn watch_cutout(app: &mut EffectcraftApp) {
    let e = effectcraft_engine::render::cutout_store::epoch();
    let me = std::sync::Arc::downgrade(&app.session.layer_cache);
    let mut seen = CUTOUT_SEEN.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    seen.retain(|s| s.app.strong_count() > 0);
    // An app's first look takes the masks there are as seen (its frames were
    // never keyed with an older epoch), as a fresh process did.
    let Some(s) = seen.iter_mut().find(|s| s.app.ptr_eq(&me)) else {
        seen.push(CutoutSeen { app: me, epoch: e, last: None, late: false });
        return;
    };
    if s.epoch == e {
        return;
    }
    // While masks stream in (propagation), at most four re-keys a second: each
    // re-keys every Remove Background frame of the comp (the epoch is comp-wide).
    let bump = !s.last.is_some_and(|t| t.elapsed() < std::time::Duration::from_millis(250));
    if bump {
        s.last = Some(std::time::Instant::now());
        s.epoch = e;
    }
    s.late = !bump;
    CUTOUT_LATE.store(seen.iter().any(|s| s.late), std::sync::atomic::Ordering::Relaxed);
    drop(seen);
    if bump {
        app.session.bump();
    }
}

/// A mask landed that [`watch_cutout`] hasn't re-keyed for yet.
pub static CUTOUT_LATE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// [`watch_cutout`] takes the masks there are now as seen (as a fresh process
/// does: nothing to re-key), for `ai_panel::forget_seen`.
pub(crate) fn forget_seen_cutout() {
    CUTOUT_SEEN.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clear(); // Every app's
    CUTOUT_LATE.store(false, std::sync::atomic::Ordering::Relaxed);
}

fn row(effect: &str) -> Option<&'static Editor> {
    EDITORS.iter().find(|e| e.id == effect)
}

// ---------------------------------------------------------------- the bus note

thread_local! {
    /// Is the layer Effect Controls shows an audio bus? Set once per draw by [`set_panel_layer`]
    /// (`effect_controls.rs::editor_height` does not see the layer).
    static PANEL_BUS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Record the layer Effect Controls is about to draw (`clip_inspector::show` calls it at the top of
/// each draw): [`height`] and [`editor`] show the "layers only" note only on a bus.
pub fn set_panel_layer(layer: Option<&Layer>) {
    PANEL_BUS.with(|c| c.set(layer.is_some_and(|l| l.audio_bus.is_some())));
}

/// The note's sentence.
fn bus_note_text() -> &'static str {
    tr("Works on layers only: on a track or master bus this effect passes the audio through.")
}

/// The note's height for `effect` at panel `width`: 0 unless it only works on layers and the shown
/// layer is a bus; one text line per ~60 px of width the sentence needs.
fn bus_note_height(effect: &str, width: f32) -> f32 {
    if !audio_rack::layers_only(effect) || !PANEL_BUS.with(std::cell::Cell::get) {
        return 0.0;
    }
    let chars = bus_note_text().chars().count() as f32;
    let lines = (chars * 5.6 / (width - 28.0).max(60.0)).ceil().clamp(1.0, 5.0);
    4.0 + 14.0 * lines
}

/// The note under a layers-only effect's name (automation id `effectControls.busNote.<uid>`).
fn bus_note(app: &mut EffectcraftApp, p: &egui::Painter, g: &PropGroup, r: Rect) {
    let t = app.tokens;
    let text = bus_note_text();
    let galley = p.layout(text.to_string(), Tokens::ui(11.0), t.text_dim, (r.width() - 28.0).max(60.0));
    let at = pos2(r.min.x + 24.0, r.min.y + 2.0);
    let size = galley.size();
    p.galley(at, galley, t.text_dim);
    app.auto.add(&format!("effectControls.busNote.{}", g.uid), Rect::from_min_size(at, size), text);
}

/// Does the fork draw a header editor for `effect`?
pub fn owns(effect: &str) -> bool {
    row(effect).is_some() || audio_rack::layers_only(effect)
}

/// Height of `effect`'s header editor (0.0 when the fork has none).
pub fn height(effect: &str, g: &PropGroup, width: f32) -> f32 {
    // A cached audio effect's status line (the bus note on a bus).
    let fallback = || Some(bus_note_height(effect, width)).filter(|h| *h > 0.0).unwrap_or_else(|| super::audio_cache_ui::height(effect));
    row(effect).map_or_else(fallback, |e| (e.height)(g, width))
}

/// The height of `g`'s header editor measured by its own layout (`None`: the editor
/// has no [`Editor::measure`]; use [`height`]).
pub fn measured(app: &mut EffectcraftApp, ui: &mut egui::Ui, layer: &Layer, g: &PropGroup, ectx: &EvalCtx, width: f32) -> Option<f32> {
    let m = row(&g.match_id)?.measure?;
    Some(m(app, ui, layer, g, ectx, width))
}

/// Draw `effect`'s header editor. Call only when [`owns`] is true.
#[allow(clippy::too_many_arguments)]
pub fn editor(app: &mut EffectcraftApp, ui: &mut egui::Ui, p: &egui::Painter, layer: &Layer, g: &PropGroup, ectx: &EvalCtx, r: Rect, actions: &mut Actions) {
    if let Some(e) = row(&g.match_id) {
        (e.draw)(app, ui, p, layer, g, ectx, r, actions);
    } else if bus_note_height(&g.match_id, r.width()) > 0.0 {
        bus_note(app, p, g, r);
    } else if super::audio_cache_ui::height(&g.match_id) > 0.0 {
        super::audio_cache_ui::header(app, ui, p, layer, g, r, actions);
    }
}

/// The readout provider registered for `effect`, if any.
pub fn readout(effect: &str) -> Option<Readout> {
    READOUTS.iter().find(|(id, _)| *id == effect).map(|(_, f)| *f)
}

/// A viewer badge provider: the text of the chip drawn at the viewer's top left
/// while the effect is selected (Layer Controls on), or `None` for no chip.
pub type Badge = fn(&mut EffectcraftApp, &Layer, &PropGroup) -> Option<String>;

/// The viewer badges (Flow Retime's "drawing 12 · in-between 3/5"), by effect id.
pub const VIEWER_BADGES: &[(&str, Badge)] = &[]; // Hollistic: Flow Retime's badge went with the effect

/// The badge provider registered for `effect`, if any.
pub fn badge(effect: &str) -> Option<Badge> {
    VIEWER_BADGES.iter().find(|(id, _)| *id == effect).map(|(_, f)| *f)
}

// ---------------------------------------------------------------- rates in bpm

/// The rows in Hz that also show and take beats per minute: (effect id, param id).
/// Flicker's Rate reads "2.00 Hz (120 bpm)" and takes "120 bpm" typed.
pub const BPM_ROWS: &[(&str, &str)] = &[(effectcraft_engine::effects::flicker::ID, "rate")];

/// `prop` of effect instance `group` is a [`BPM_ROWS`] row.
pub fn is_bpm_row(group: &PropGroup, prop: &effectcraft_engine::project::Property) -> bool {
    matches!(&group.kind, GroupKind::Effect { effect } if BPM_ROWS.iter().any(|(e, p)| e == effect && *p == prop.match_id))
}

/// A rate's text: "2.00 Hz (120 bpm)" (the bpm whole, or to a tenth when it isn't).
/// No `tr()`: translations are tabled outside captions and voice generation.
pub fn rate_text(hz: f64, decimals: usize) -> String {
    let bpm = hz * 60.0;
    if (bpm - bpm.round()).abs() < 0.05 { format!("{hz:.decimals$} Hz ({bpm:.0} bpm)") } else { format!("{hz:.decimals$} Hz ({bpm:.1} bpm)") }
}

/// A typed rate in Hz: "2", "2 Hz", "120 bpm", "90BPM" (comma decimals too);
/// `None` when it isn't one.
pub fn parse_rate(text: &str) -> Option<f64> {
    let s = text.trim().to_ascii_lowercase().replace(',', ".");
    let (num, per_minute) = match s.strip_suffix("bpm") {
        Some(n) => (n, true),
        None => (s.strip_suffix("hz").unwrap_or(&s), false),
    };
    let v = num.trim().parse::<f64>().ok().filter(|v| v.is_finite())?;
    Some(if per_minute { v / 60.0 } else { v })
}

/// Draws a [`BPM_ROWS`] row's value at `at` (a hot-text field: drag to scrub the
/// Hz, click to type Hz or bpm) and calls `set` with a new value; false (nothing drawn) for any
/// other row. Automation id `effectControls.prop.<uid>.value`, as the plain number row's.
#[allow(clippy::too_many_arguments)]
pub fn bpm_row(
    app: &mut EffectcraftApp,
    ui: &mut egui::Ui,
    group: &PropGroup,
    prop: &effectcraft_engine::project::Property,
    value: f64,
    at: egui::Pos2,
    t: &Tokens,
    set: &mut dyn FnMut(f64),
) -> bool {
    if !is_bpm_row(group, prop) {
        return false;
    }
    let (range, decimals) = match &prop.ui {
        effectcraft_engine::project::ParamUi::Slider { min, max, decimals, .. } => ((*min, *max), (*decimals as usize).max(1)),
        _ => ((0.0, 1e6), 2),
    };
    let speed = widgets::slider_scrub_speed(&prop.ui);
    let (rect, nv) = rate_field(ui, at, egui::Id::unique(("ec-v", prop.uid)), value, range, decimals, speed, t);
    app.auto.add(&format!("effectControls.prop.{}.value", prop.uid), rect, &prop.name);
    if let Some(nv) = nv {
        set(nv);
    }
    true
}

/// The hot-text field of [`bpm_row`] (`widgets::hot_number_at`'s look and drag,
/// with [`rate_text`] shown and [`parse_rate`] reading what is typed). Returns (rect, new value).
#[allow(clippy::too_many_arguments)]
fn rate_field(ui: &mut egui::Ui, at: egui::Pos2, id: egui::Id, value: f64, range: (f64, f64), decimals: usize, speed: f64, t: &Tokens) -> (Rect, Option<f64>) {
    let editing_id = id.with("editing");
    let mut editing: Option<String> = ui.data(|d| d.get_temp(editing_id));
    if !ui.is_enabled() && editing.take().is_some() {
        ui.data_mut(|d| d.remove::<String>(editing_id));
    }
    let galley = ui.painter().layout_no_wrap(rate_text(value, decimals), Tokens::ui(12.0), t.hot_text);
    let rect = Rect::from_min_size(at, galley.size() + vec2(4.0, 4.0));
    if let Some(mut buf) = editing {
        let er = Rect::from_min_size(at - vec2(2.0, 1.0), vec2((galley.size().x + 24.0).max(54.0), 18.0));
        let mut child = ui.new_child(egui::UiBuilder::new().max_rect(er));
        let r = child.add(
            egui::TextEdit::singleline(&mut buf).id(id.with("text")).desired_width(er.width()).font(Tokens::ui(12.0)).margin(egui::Margin::symmetric(2, 1)),
        );
        let mut out = None;
        if r.lost_focus() {
            if !ui.input(|i| i.key_pressed(egui::Key::Escape)) {
                out = parse_rate(&buf).map(|v| v.clamp(range.0, range.1));
            }
            ui.data_mut(|d| d.remove::<String>(editing_id));
        } else {
            widgets::keep_focus(ui.ctx(), &r, &buf);
            ui.data_mut(|d| d.insert_temp(editing_id, buf));
        }
        return (er, out);
    }
    let resp = ui.interact(rect, id, egui::Sense::click_and_drag());
    let col = if resp.hovered() || resp.dragged() { t.accent_hover } else { t.hot_text };
    ui.painter().galley_with_override_text_color(rect.min + vec2(2.0, 2.0), galley, col);
    if resp.hovered() || resp.dragged() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
    }
    let y = rect.max.y - 2.0;
    let line = egui::Stroke::new(1.0, col.gamma_multiply(if resp.hovered() { 0.8 } else { 0.35 }));
    ui.painter().line_segment([pos2(rect.min.x + 2.0, y), pos2(rect.max.x - 2.0, y)], line);
    let mut out = None;
    if resp.dragged() {
        let mult = ui.input(|i| {
            if i.modifiers.shift {
                10.0
            } else if i.modifiers.command {
                0.1
            } else {
                1.0
            }
        });
        let nv = (value + f64::from(resp.drag_delta().x) * speed * mult).clamp(range.0, range.1);
        if (nv - value).abs() > f64::EPSILON {
            out = Some(nv);
        }
    }
    if resp.clicked() {
        ui.data_mut(|d| d.insert_temp(editing_id, format!("{value:.decimals$}")));
    }
    (rect, out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// Every row is a registered effect and appears once.
    #[test]
    fn every_row_is_a_registered_effect() {
        let mut seen = std::collections::HashSet::new();
        for e in EDITORS {
            assert!(effectcraft_engine::effects::find(e.id).is_some(), "{} is not a registered effect", e.id);
            assert!(seen.insert(e.id), "{} has two rows", e.id);
        }
        for (id, _) in READOUTS {
            assert!(effectcraft_engine::effects::find(id).is_some(), "readout for unknown effect {id}");
        }
        for (id, _) in VIEWER_BADGES {
            assert!(effectcraft_engine::effects::find(id).is_some(), "badge for unknown effect {id}");
        }
        assert!(badge("ec.generate.circle").is_none());
    }

    /// Bokeh Blur's Blur Map pick reads out the map under its Focus Point.
    #[test]
    fn bokeh_blur_has_the_readout() {
        assert!(readout(effectcraft_engine::effects::bokeh::ID).is_some());
        assert_eq!(map_text(0.4249), "map 0.42 here");
    }

    #[test]
    fn unlisted_effects_have_no_editor() {
        let g = PropGroup::new(1, "x", "x");
        assert!(!owns("ec.generate.circle"));
        assert_eq!(height("ec.generate.circle", &g, 300.0), 0.0);
        assert!(height(autoreframe::ID, &g, 300.0) > 0.0);
    }

    /// A layers-only audio effect has the note's height only while the panel shows a
    /// bus; other effects never do.
    #[test]
    fn a_layers_only_effect_has_a_note_only_on_a_bus() {
        use effectcraft_engine::effects::audio_rack::{RackEffect, Step, install_test_effect, passthrough};
        use effectcraft_engine::effects::{EffectSpec, Params};
        const ID: &str = "ec.audio.test.uilayersonly";
        struct LayersOnly;
        impl RackEffect for LayersOnly {
            fn spec(&self) -> EffectSpec {
                EffectSpec { id: ID, name: "Layers Only", category: "Audio", params: vec![], render: passthrough, gpu: false, float: true }
            }
            fn preroll(&self, _: &Params, _: u32) -> f64 {
                0.0
            }
            fn layers_only(&self) -> bool {
                true
            }
            fn process(&self, _: &[Step], _: &mut [f32], _: u32, _: f64) {}
        }
        static LAYERS_ONLY: LayersOnly = LayersOnly;
        install_test_effect(&LAYERS_ONLY);
        crate::i18n::set_current("en");
        let mut s = effectcraft_engine::Session::default();
        s.execute("comp.new", json!({"name": "C", "width": 64, "height": 36, "duration": 2, "frameRate": 30})).unwrap();
        let bus = s.execute("audio.bus.ensure", json!({"master": true})).unwrap()["layer"].as_u64().unwrap();
        let solid = s.execute("layer.newSolid", json!({"color": "#102030", "width": 64, "height": 36})).unwrap()["layer"].as_u64().unwrap();
        let comp = s.active_comp().unwrap();
        let (bus, solid) = (comp.layer(effectcraft_engine::project::LayerId(bus)).unwrap(), comp.layer(effectcraft_engine::project::LayerId(solid)).unwrap());
        let g = PropGroup::new(1, ID, "Layers Only");
        assert!(owns(ID), "the fork draws the note");
        set_panel_layer(Some(bus));
        assert!(height(ID, &g, 300.0) > 14.0, "the note's lines on a bus");
        assert!(height(ID, &g, 120.0) > height(ID, &g, 600.0), "narrower panels wrap to more lines");
        assert_eq!(height("ec.audio.compressor", &g, 300.0), 0.0, "an ordinary effect has none");
        set_panel_layer(Some(solid));
        assert_eq!(height(ID, &g, 300.0), 0.0, "none on a clip layer");
        set_panel_layer(None);
        assert_eq!(height(ID, &g, 300.0), 0.0);
    }
}
