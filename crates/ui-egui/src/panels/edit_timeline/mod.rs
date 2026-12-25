//! The Edit timeline — a Vegas/Filmora-style track view of a sequence.
//!
//! Sequences (comps with Edit-mode tracks, `effectcraft_project::edit_sequence`) show here instead of
//! the layer stack: video tracks above, audio tracks below, clips end to end, waveforms and a
//! volume line on audio, fade handles on the top corners, crossfades where clips overlap.
//! Every gesture runs an Edit-mode command (`clip.*`, `tracks.*`, `sequence.*`), so it's one
//! undo step and agents can do the same. The Timeline panel shows this view for a sequence
//!
//! Also here: the Project Setup dialog that follows File ▸ New Project, and file drops onto the
//! tracks.

use effectcraft_engine::color::BlendMode;
use effectcraft_engine::project::edit_sequence::{self, Bar, BarKind, FadeCurve, Layout, RippleMode, Track, TransitionKind};
use effectcraft_engine::project::{Comp, Layer, LayerId, LayerSource};
use effectcraft_engine::time::Tick;
use egui::{Align2, Color32, Pos2, Rect, Sense, Shape, Stroke, StrokeKind, pos2, vec2};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::timeline_core::{TMap, bar_color, snap_time};
use crate::EffectcraftApp;
use crate::icons::{self, Icon};
use crate::theme::Tokens;
use crate::widgets;

// The moved code names these as `super::x` (it sat one level up).
use super::{audio_bus_ui, captions, clip_inspector, dialogs, edit_thumbs, markers_ui, project_seq, seq_settings_ui, timecode, waveform};

mod clip_draw;
pub mod cull;
mod drop;
mod export; // Hollistic: the Export window
mod geometry;
mod gesture;
mod header;
mod key_lane; // C1, the keyframe lane
mod level_keys; // Hollistic: volume points on the level line
pub use key_lane::lane_props;
mod menus;
mod parent_links; // C6, parent links between clips
mod readouts;
mod reveal; // C7, reveals open the keyframe lane
pub use reveal::{mask_props, reveal_for_agent, reveal_kind, reveal_new_animation, reveal_props};
mod ruler;
mod seq_extras;
mod setup;
pub mod speaker_cut;
mod toolbar;
mod tools;
mod transition_drop;
pub mod transition_fit;
mod transitions;
mod value_line; // Hollistic: the value line of a keyframe-lane row

use clip_draw::*;
pub use drop::*;
pub use export::*;
use geometry::*;
use gesture::*;
use header::*;
pub(crate) use menus::*;
use readouts::*;
use ruler::*;
pub use setup::*;
use toolbar::*;
pub use tools::*;
use transitions::*;

#[cfg(test)]
mod tests;

const HEADER_W: f32 = 176.0;
const TOOLBAR_H: f32 = 34.0;
const RULER_H: f32 = 30.0;
const FX_ROW_H: f32 = 22.0;
const DIVIDER_H: f32 = 8.0;
/// The most room the divider drag can add above the video tracks.
const DIVIDER_MAX: f32 = 4000.0;
/// Pointer distance that grabs a clip edge (trim).
const EDGE_PX: f32 = 6.0;
/// Height of the fade-handle band at the top of a clip.
const FADE_BAND: f32 = 10.0;
/// Snapping distance.
const SNAP_PX: f32 = 8.0;
/// Overflow rows (overlapping clips that aren't crossfades) are drawn at this share of the
/// track height.
const OVERFLOW_K: f32 = 0.7;
/// Thickness of the scroll bars (time along the bottom, tracks on the right).
const SCROLL_W: f32 = 10.0;
/// A drag held this close to (or past) the left / right end of the lanes scrolls time.
const EDGE_ZONE: f32 = 28.0;
/// Width of the toolbar's "…" overflow button.
const OVERFLOW_W: f32 = 26.0;
/// Width of an icon button in the toolbar.
const TB_ICON_W: f32 = 26.0;
/// The playhead's pentagon head (the Layer view's size).
const HEAD_W: f32 = 12.0;
const HEAD_H: f32 = 20.0;
/// The grab zone at the bottom of a track header that resizes the track.
const RESIZE_PX: f32 = 5.0;
/// The vertical autoscroll speed of a drag held in the lanes' top or bottom [`EDGE_ZONE`]
/// (points per second at the zone's inner edge; three times that at and past the edge).
const V_SCROLL_PPS: f32 = 400.0;

/// The active comp is a sequence shown in Edit view (the Timeline panel draws this panel).
pub fn edit_view(app: &EffectcraftApp) -> bool {
    effectcraft_engine::commands::edit_tracks::edit_view(&app.session)
}

/// `layer_cmd` as the Edit view says it: the `clip.*` alias when a sequence is shown
/// in Edit view (History and errors say "clip"), else the command itself.
pub fn clip_command(app: &EffectcraftApp, layer_cmd: &'static str) -> &'static str {
    if edit_view(app) { effectcraft_engine::commands::edit_aliases::alias_of(layer_cmd).unwrap_or(layer_cmd) } else { layer_cmd }
}

/// The current time in the toolbar, as in the Layer view: a click types a time (the
/// text starts selected, so Ctrl+C copies it), a drag scrubs frames, Ctrl+click toggles Timecode /
/// Frames, and right-click copies the timecode or the frame number.
#[allow(clippy::too_many_arguments)]
fn timecode_field(app: &mut EffectcraftApp, ui: &mut egui::Ui, p: &egui::Painter, t: &Tokens, comp: &Comp, time: Tick, r: Rect) {
    let ctx = ui.ctx().clone();
    let edit_id = egui::Id::unique("edit-tc-edit");
    let fr = comp.frame_rate;
    let tc = super::timecode(&app.session, comp, time);
    let timecode = effectcraft_engine::time::format_timecode_ae(fr.frame_at(time + comp.display_start), fr, false);
    let frame = (fr.frame_at(time) + app.session.project.settings.frame_start).to_string();
    app.auto.add("edit.timecode", r, &tc);
    let editing = ctx.data(|d| d.get_temp::<String>(edit_id));
    let resp = ui
        .interact(r, egui::Id::unique("edit-timecode"), Sense::click_and_drag())
        .on_hover_text(crate::i18n::tr("Current time: click to type a time, drag to scrub, right-click to copy (Ctrl+click: timecode / frames)"));
    if editing.is_none() {
        let hot = resp.hovered() || resp.dragged();
        p.text(pos2(r.min.x + 4.0, r.center().y), Align2::LEFT_CENTER, &tc, Tokens::semibold(15.0), if hot { t.hot_text } else { t.timecode });
    }
    super::toggle_time_display(app, &resp);
    if resp.dragged() {
        let f = fr.frame_at(time) + (resp.drag_delta().x as f64 * 0.5).round() as i64;
        if let Err(e) = app.session.execute("time.set", json!({"frame": f.max(0)})) {
            app.ui.status = e.to_string();
        }
        app.stop();
    }
    if (resp.clicked() || resp.double_clicked()) && !ctx.input(|i| i.modifiers.command) {
        ctx.data_mut(|d| d.insert_temp(edit_id, tc.clone()));
    }
    resp.context_menu(|ui| {
        if ui.button(crate::i18n::tr_args("Copy Timecode ({})", &[&timecode])).clicked() {
            ui.ctx().copy_text(timecode.clone());
            ui.close();
        }
        if ui.button(crate::i18n::tr_args("Copy Frame Number ({})", &[&frame])).clicked() {
            ui.ctx().copy_text(frame.clone());
            ui.close();
        }
    });
    if let Some(mut buf) = editing {
        let mut child = ui.new_child(egui::UiBuilder::new().max_rect(r));
        let er = child.add(egui::TextEdit::singleline(&mut buf).font(Tokens::semibold(15.0)).desired_width(r.width()));
        if er.lost_focus() {
            if !ui.input(|i| i.key_pressed(egui::Key::Escape))
                && buf.trim() != tc
                && let Err(e) = app.session.execute("time.set", json!({"timecode": buf}))
            {
                app.ui.status = e.to_string();
            }
            // The Enter that commits the time is not also a shortcut.
            if ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                crate::menus::enter_used(&ctx);
            }
            ctx.data_mut(|d| d.remove::<String>(edit_id));
        } else {
            widgets::keep_focus(&ctx, &er, &buf);
            ctx.data_mut(|d| d.insert_temp(edit_id, buf));
        }
    }
}

/// Autoscroll speed (seconds of time per second) of a drag held at `x`, within
/// [`EDGE_ZONE`] of the lanes' ends `x0`..`x1` or past them: faster the deeper (left negative).
fn edge_scroll(x: f32, x0: f32, x1: f32, pps: f64) -> f64 {
    let depth = if x < x0 + EDGE_ZONE {
        x - (x0 + EDGE_ZONE)
    } else if x > x1 - EDGE_ZONE {
        x - (x1 - EDGE_ZONE)
    } else {
        return 0.0;
    };
    // Up to 1200 px/s, as the Layer view's vertical autoscroll.
    (depth / EDGE_ZONE).clamp(-3.0, 3.0) as f64 * 400.0 / pps.max(1e-6)
}

/// Vertical autoscroll speed (points per second, up negative) of a drag held at `y`,
/// within [`EDGE_ZONE`] of the lanes' top `y0` or bottom `y1`, or past them.
fn v_edge_scroll(y: f32, y0: f32, y1: f32) -> f32 {
    let depth = if y < y0 + EDGE_ZONE {
        y - (y0 + EDGE_ZONE)
    } else if y > y1 - EDGE_ZONE {
        y - (y1 - EDGE_ZONE)
    } else {
        return 0.0;
    };
    (depth / EDGE_ZONE).clamp(-3.0, 3.0) * V_SCROLL_PPS
}

/// The view start (seconds) that brings `t` back into a view `span` seconds wide: paged
/// (a little in from the left) while playing, centred otherwise; None while `t` is in view.
/// `rate` is the playback rate (`edit_shuttle::rate`): playing backwards pages the
/// other way, a little in from the right.
fn follow_start(t: f64, start: f64, span: f64, duration: f64, rate: i64) -> Option<f64> {
    if span <= 0.0 || (t >= start && t <= start + span) {
        return None;
    }
    let s = match rate {
        0 => t - span * 0.5,
        r if r < 0 => t - span * 0.95,
        _ => t - span * 0.05,
    };
    Some(s.clamp(0.0, (duration - span).max(0.0)))
}

/// Move a gesture's anchor by `dx` points (the view scrolled under it), so the clip keeps
/// following the pointer.
fn shift_anchor(d: &mut Drag, dx: f32) {
    match d {
        Drag::Move { anchor, .. } => anchor.x += dx,
        Drag::Trim { anchor_x, .. }
        | Drag::Slip { anchor_x, .. }
        | Drag::Slide { anchor_x, .. }
        | Drag::Fade { anchor_x, .. }
        | Drag::Transition { anchor_x, .. } => *anchor_x += dx,
        Drag::Marquee { origin, .. } => origin.x += dx,
        Drag::Gain { .. } | Drag::Scrub => {}
    }
}

/// The same for the tracks scrolling vertically under a move or a selection box.
fn shift_anchor_y(d: &mut Drag, dy: f32) {
    match d {
        Drag::Move { anchor, .. } => anchor.y += dy,
        Drag::Marquee { origin, .. } => origin.y += dy,
        _ => {}
    }
}

/// The merge key of a gesture that edits the sequence (None for a scrub or a
/// selection box).
fn edit_key(d: &Drag) -> Option<&str> {
    match d {
        Drag::Move { key, .. }
        | Drag::Trim { key, .. }
        | Drag::Slip { key, .. }
        | Drag::Slide { key, .. }
        | Drag::Fade { key, .. }
        | Drag::Transition { key, .. }
        | Drag::Gain { key, .. } => Some(key),
        Drag::Scrub | Drag::Marquee { .. } => None,
    }
}

/// Escape during a gesture in the Edit view cancels it: its merged step is undone,
/// only while it is the last step (a gesture that changed nothing would undo the step before it),
/// and the gesture ends. Run from [`frame`], before the shortcuts: Shift+Escape
/// (Shift held to drag without snapping) ran Activate Most Recent Composition first.
fn escape_cancels(app: &mut EffectcraftApp, ctx: &egui::Context) {
    let Some(cid) = app.session.active_comp_id() else { return };
    if !edit_view(app) || !ctx.input(|i| i.pointer.primary_down()) {
        return;
    }
    let Some(mut st) = ctx.data(|d| d.get_temp::<PanelState>(state_id(cid.0))) else { return };
    let Some(key) = st.drag.as_ref().and_then(edit_key).map(str::to_string) else { return };
    if !ctx.input_mut(take_escape) {
        return;
    }
    if app.session.history.merge_key.as_deref() == Some(key.as_str())
        && let Err(e) = app.session.execute("edit.undo", json!({}))
    {
        app.ui.status = e.to_string();
    }
    app.session.history.merge_key = None;
    st.drag = None;
    ctx.data_mut(|d| d.insert_temp(state_id(cid.0), st));
}

/// Whether Escape was pressed this frame (with any modifiers held for the gesture),
/// taking it out of the input so nothing else acts on it.
fn take_escape(i: &mut egui::InputState) -> bool {
    if !i.key_pressed(egui::Key::Escape) {
        return false;
    }
    i.events.retain(|e| !matches!(e, egui::Event::Key { key: egui::Key::Escape, pressed: true, .. }));
    true
}

/// What a rippled trim of `edited` (the trimmed clips, with their linked parts
/// unless Alt is held) moves along with its edge, as the engine's `ripple_shift` picks it: the
/// unlocked clips on the edited clips' tracks (every track with ripple All) starting at or after
/// an edited clip's out point or crossfading from inside it past it, and their linked parts that
/// end after it; markers from the returned time on move too (ripple All). They stay out of the
/// snapping: the clip after the edge sat under it and held it until the pointer was a snapping
/// distance away, then let it jump (one a little after it pulled the edge along). Only these are
/// left out: leaving out every candidate under the edge also left out the playhead the
/// edge had just snapped to, and the edge flickered between it and the pointer.
fn ripple_movers(comp: &Comp, edited: &[u64], all: bool) -> (Vec<u64>, f64) {
    let lanes = |l: &Layer| -> Vec<(bool, u16)> {
        l.clip.as_ref().map(|c| c.video.map(|v| (false, v)).into_iter().chain(c.audio.map(|a| (true, a))).collect()).unwrap_or_default()
    };
    let ed: Vec<(&Layer, Vec<(bool, u16)>)> = comp.layers.iter().filter(|l| edited.contains(&l.id.0)).map(|l| (l, lanes(l))).collect();
    let free = |o: &Layer| !edited.contains(&o.id.0) && !o.switches.locked && o.caption.is_none();
    let first = ed.iter().map(|(e, _)| e.out_point).min().unwrap_or(Tick::MAX);
    let movers: Vec<u64> = comp
        .layers
        .iter()
        .filter(|o| free(o))
        .filter(|o| {
            let ln = lanes(o);
            ed.iter().any(|(e, el)| {
                let same = ln.iter().any(|k| el.contains(k));
                let later = o.in_point >= e.out_point || (same && o.in_point > e.in_point && o.out_point > e.out_point);
                later && (all || same)
            })
        })
        .map(|o| o.id.0)
        .collect();
    let parts = linked(comp, &movers).into_iter().filter(|id| comp.layers.iter().any(|o| o.id.0 == *id && free(o) && o.out_point > first)).collect();
    (parts, if all { first.seconds() } else { f64::INFINITY })
}

/// Where the clip bars' part tips wait for the lanes' response (`show_bar_tip`).
fn bar_tip_id() -> egui::Id {
    egui::Id::unique("edit-timeline-bar-tip")
}

/// Show the tip a bar's part registered this frame, on the lanes' own response.
fn show_bar_tip(resp: &egui::Response, ctx: &egui::Context) {
    if let Some(tip) = ctx.data_mut(|d| d.remove_temp::<String>(bar_tip_id()))
        && resp.hovered()
    {
        resp.clone().on_hover_text_at_pointer(tip);
    }
}

/// Saved between frames: the panel's vertical scroll and the current gesture.
#[derive(Clone, Debug, Default)]
struct PanelState {
    scroll: f32,
    drag: Option<Drag>,
    /// Hollistic: the room the open keyframe lanes took before a clip drag began: kept (empty) while
    /// clips are dragged, so no track moves under the pointer.
    drag_gaps: Vec<(BarKind, u16, f32)>,
    /// What the last right-click hit (the context menu shows for it).
    menu: Option<Hit>,
    /// A track being renamed: (audio, lane, text).
    rename: Option<(bool, u16, String)>,
    /// A clip being renamed on its bar: (layer, text).
    clip_rename: Option<(LayerId, String)>,
    /// The current time last frame (the view follows a playhead that moved off screen).
    last_time: Option<Tick>,
    /// The gap clicked in a track (section, lane, comp seconds); Delete closes it.
    gap: Option<(BarKind, u16, f64)>,
    /// A sequence marker dragged along the ruler.
    marker_drag: Option<MarkerDrag>,
    /// The marker the last right-click on the ruler hit (its menu shows for it).
    ruler_menu: Option<usize>,
    /// The layer marker's tab the last right-click on a clip bar hit (its Colour row shows).
    marker_menu: Option<(LayerId, usize)>,
    /// The session's revision after the gesture's own last step: anything else
    /// changing the project mid-gesture (Ctrl+Z, Delete, an agent) ends it.
    drag_rev: u64,
    /// [`history_mark`] with `drag_rev`: a gesture that applied nothing yet ends only
    /// when the history changed, not on any revision bump.
    drag_hist: (usize, usize, usize),
    /// The bar under the pointer last frame (drawn with a lighter outline this one).
    hover: Option<(LayerId, BarKind)>,
    /// A track header's bottom edge being dragged.
    resize: Option<TrackResize>,
    /// Free room (points) above the video tracks: how far the divider between the
    /// video and audio sections was dragged down from its default place (0).
    divider: f32,
    /// The divider drag: `divider` and the pointer's y when the button went down.
    divider_drag: Option<(f32, f32)>,
}

/// A track header's bottom edge being dragged: the track, where the pointer was and the
/// track's height (points) when the button went down.
#[derive(Clone, Debug)]
struct TrackResize {
    audio: bool,
    lane: u16,
    y0: f32,
    h0: f32,
}

/// A marker dragged on the ruler: its index now, where the drag started (screen x)
/// and the marker's time then.
#[derive(Clone, Debug)]
struct MarkerDrag {
    index: usize,
    anchor_x: f32,
    t0: f64,
    key: String,
}

/// Open the inline name field on the first selected clip (Enter, Rename in the clip menu).
pub fn begin_clip_rename(app: &EffectcraftApp, ctx: &egui::Context) {
    let Some(cid) = app.session.active_comp_id() else { return };
    let Some(l) = app.session.state.selected_layers.first().and_then(|id| app.session.active_comp().and_then(|c| c.layer(*id))) else { return };
    if l.clip.is_none() {
        return;
    }
    let mut st: PanelState = ctx.data(|d| d.get_temp(state_id(cid.0))).unwrap_or_default();
    st.clip_rename = Some((l.id, l.name.clone()));
    ctx.data_mut(|d| d.insert_temp(state_id(cid.0), st));
}

/// A selected effect, mask or other group (Effect Controls) renames itself on
/// Enter (`timeline_core::begin_rename`), not its clip.
pub fn renames_a_group(app: &EffectcraftApp) -> bool {
    let Some(comp) = app.session.active_comp() else { return false };
    app.session.state.selected_props.iter().any(|(lid, uid)| comp.layer(*lid).and_then(|l| l.props.find_group(*uid)).is_some_and(|g| g.is_instance()))
}

/// The name field over the label of clip `l`'s bar `r` while it is being renamed;
/// the new name is sent as `layer.rename`. Escape cancels.
/// Returns the field, which the caller registers as `edit.clip.<id>.nameEdit`.
fn clip_rename_field(ui: &mut egui::Ui, st: &mut PanelState, l: &Layer, r: Rect, lanes: Rect, actions: &mut Vec<(String, Value)>) -> Option<egui::Response> {
    let (id, buf) = st.clip_rename.as_mut()?;
    if *id != l.id {
        return None;
    }
    let x0 = (r.min.x + 18.0).max(lanes.min.x + 2.0);
    let w = (r.max.x - x0 - 2.0).clamp(140.0, 360.0).min((lanes.max.x - x0 - 2.0).max(60.0));
    let er = Rect::from_min_size(pos2(x0, r.min.y + 1.0), vec2(w, 18.0));
    let mut child = ui.new_child(egui::UiBuilder::new().max_rect(er));
    let resp = child.add(egui::TextEdit::singleline(buf).desired_width(w));
    let lost = resp.lost_focus(); // before any request: a request this frame would hide it
    if !lost && !resp.has_focus() {
        resp.request_focus();
    }
    if resp.gained_focus() {
        let text = buf.clone();
        crate::widgets::select_all(ui.ctx(), resp.id, &text); // the old name is replaced by typing
    }
    if lost {
        let name = buf.trim().to_string();
        if !ui.input(|i| i.key_pressed(egui::Key::Escape)) && !name.is_empty() && name != l.name {
            actions.push(("layer.rename".into(), json!({"layer": l.id.0, "name": name})));
        }
        crate::menus::enter_used(ui.ctx());
        st.clip_rename = None;
    }
    Some(resp)
}

/// The clicked gap Delete closes (`clip.closeGap` parameters), if one is selected.
pub fn selected_gap(app: &EffectcraftApp, ctx: &egui::Context) -> Option<Value> {
    let st: PanelState = ctx.data(|d| d.get_temp(state_id(app.session.active_comp_id()?.0)))?;
    let (kind, lane, time) = st.gap?;
    Some(json!({"lane": lane, "audio": kind == BarKind::Audio, "time": time}))
}

/// How many clips a track header counts: the bars drawn on the track. A
/// layer no edit has placed yet has no stored track, only the one the layout shows it on, so the
/// stored tracks read "0 clips" beside its bar.
fn clips_on_track(lay: &Layout, kind: BarKind, lane: u16) -> usize {
    lay.bars.iter().filter(|b| b.kind == kind && b.lane == lane).count()
}

/// The gap on track (`kind`, `lane`) around `t`: (end of the clip before, start of the
/// clip after); None inside a clip or after the last one.
fn gap_at(comp: &Comp, lay: &Layout, kind: BarKind, lane: u16, t: Tick) -> Option<(Tick, Tick)> {
    let on: Vec<&Layer> = lay.bars.iter().filter(|b| b.kind == kind && b.lane == lane).filter_map(|b| comp.layer(b.layer)).collect();
    if on.iter().any(|l| l.in_point <= t && l.out_point > t) {
        return None;
    }
    let prev = on.iter().map(|l| l.out_point).filter(|e| *e <= t).max().unwrap_or(Tick::ZERO);
    let next = on.iter().map(|l| l.in_point).filter(|i| *i > t).min()?;
    (next > prev).then_some((prev, next))
}

/// Edit-view meanings of shortcuts and Edit menu commands (Layer view keeps the
/// upstream ones): `[` / `]` (Alt too) trim to the playhead, Up / Down go to edit points, Alt+Left
/// / Right nudge clips, M adds a marker, and Copy / Cut / Paste / Duplicate work on clips at the
/// playhead; A3: J / K / L shuttle. None: the command runs as it is.
/// Delete / Clear in the Edit view removes the selected clips when the Timeline or
/// the viewer has focus (never the Project panel, which keeps its own Delete) and no text is being
/// edited. A selected mask vertex, puppet pin, effect or property group (`selected_props`; picking
/// a clip clears them) keeps `edit.clear`'s own handling, and so do selected keyframes outside the
/// Timeline.
pub fn clips_delete_here(app: &EffectcraftApp) -> bool {
    use crate::dock::PanelKind;
    let st = &app.session.state;
    let focused = app.ui.focused;
    let viewer = matches!(focused, PanelKind::Composition | PanelKind::Viewer(_));
    edit_view(app)
        && (focused == PanelKind::Timeline || viewer)
        && st.text_edit.is_none()
        && !st.selected_layers.is_empty()
        && st.selected_vertices.is_empty()
        && (st.selected_props.is_empty() || key_lane::only_lane_props(app))
        && (focused == PanelKind::Timeline || st.selected_keys.is_empty())
        && !key_lane::has_keys(app) // C1
}

pub fn reroute(app: &EffectcraftApp, id: &str, params: &Value) -> Option<(String, Value)> {
    use crate::dock::PanelKind;
    if !edit_view(app) || !params.as_object().is_none_or(|m| m.is_empty()) {
        return None;
    }
    let st = &app.session.state;
    let focused = app.ui.focused;
    let viewer = matches!(focused, PanelKind::Composition | PanelKind::Viewer(_));
    // Clip clipboard work happens over the tracks or the picture, not in Effect Controls.
    let clips_here = (focused == PanelKind::Timeline || viewer) && st.text_edit.is_none() && st.selected_keys.is_empty();
    let shuttle_here = (focused == PanelKind::Timeline || viewer) && st.text_edit.is_none();
    let delete_here = clips_delete_here(app);
    // The keyframe lane, clicked last, keeps the keys' meanings (`key_lane::has_keys`).
    let lane_keys = key_lane::has_keys(app);
    let to = |id: &str, p: Value| Some((id.to_string(), p));
    // Layer ▸ Time, Pre-compose and Reveal Source run in clip wording (History says "Reverse Clip"):
    // one table with the aliases (`edit_aliases::alias_of`), for the menu bar, the keys and the toolbar.
    if let Some(alias) = effectcraft_engine::commands::edit_aliases::alias_of(id) {
        return to(alias, json!({}));
    }
    match id {
        "timeline.moveInToTime" | "timeline.trimInToTime" => to("clip.trimToTime", json!({"edge": "in"})),
        "timeline.moveOutToTime" | "timeline.trimOutToTime" => to("clip.trimToTime", json!({"edge": "out"})),
        // Over the Timeline only (the viewer keeps its nudge; elsewhere the arrows do nothing).
        "viewer.nudge.up" if focused == PanelKind::Timeline => to("time.previousEdit", json!({})),
        "viewer.nudge.down" if focused == PanelKind::Timeline => to("time.nextEdit", json!({})),
        "keys.nudgeForward" | "keys.nudgeBackward" | "keys.nudgeForward10" | "keys.nudgeBackward10"
            if (st.selected_keys.is_empty() || focused == PanelKind::Timeline) && !lane_keys =>
        {
            let n = if id.ends_with("10") { 10 } else { 1 };
            to("clip.nudge", json!({"frames": if id.contains("Backward") { -n } else { n }}))
        }
        // M (marker) and S (split) over the tracks or the picture only, and not for a
        // call that carries parameters (an agent asked for the Layer-view command).
        "timeline.reveal.masks" if shuttle_here => to("comp.addMarker", json!({})),
        "timeline.reveal.scale" if shuttle_here => to("clip.split", json!({})),
        "timeline.reveal.feather" if shuttle_here => to("clip.matchFrame", json!({})),
        // Shift+M / Cmd+Shift+M step through markers while the Timeline has focus
        // (Alt+K / Alt+J do everywhere); the Layer-view meanings stay outside the Edit timeline.
        "timeline.revealAdd.masks" if focused == PanelKind::Timeline && st.text_edit.is_none() => to("time.nextMarker", json!({})),
        "layer.mask.shape" if focused == PanelKind::Timeline && st.text_edit.is_none() => to("time.previousMarker", json!({})),
        // Delete and Edit ▸ Clear remove clips (with their linked parts, rippling) from
        // the tracks or the picture, as long as no mask vertex, pin, effect or property group is the target.
        "edit.clear" if delete_here => to("clip.delete", json!({})),
        // J / K / L shuttle over the tracks or the picture (`edit_shuttle`).
        "time.previousKey" if shuttle_here => to("playback.shuttle", json!({"direction": "reverse"})),
        "time.nextKey" if shuttle_here => to("playback.shuttle", json!({"direction": "stop"})),
        "timeline.reveal.levels" if shuttle_here => to("playback.shuttle", json!({"direction": "forward"})),
        // Ctrl+Shift+D (Split Layer) splits clips like S: the right piece keeps no fade
        // in, the detached sound is cut too, one undo step.
        "edit.splitLayer" if clips_here && !st.selected_layers.is_empty() => to("clip.split", json!({})),
        "edit.copy" if clips_here && !st.selected_layers.is_empty() => to("clip.copy", json!({})),
        "edit.cut" if clips_here && !st.selected_layers.is_empty() => to("clip.cut", json!({})),
        "edit.duplicate" if clips_here && !st.selected_layers.is_empty() => to("clip.duplicate", json!({})),
        // Shift+Delete (upstream's Delete Without Confirmation, a Project panel key) and
        // Cmd+Shift+V (upstream's Paste Reversed Keyframes) keep their Edit view meanings.
        "project.deleteWithoutConfirmation" if focused == PanelKind::Timeline && st.text_edit.is_none() => to("clip.rippleDelete", json!({})),
        "edit.pasteReversedKeyframes" if clips_here && !st.clip_is_keys => to("clip.pasteInsert", json!({})),
        "edit.paste"
            if clips_here
                && !st.clipboard.is_empty()
                && !st.clip_is_keys
                && st.effect_clipboard.is_empty()
                && st.contents_clipboard.is_empty()
                && st.link_clipboard.is_none() =>
        {
            to("clip.paste", json!({}))
        }
        _ => None,
    }
}

/// The key to show beside a menu row that runs `command` (+ `params`, the bound
/// ones: `{"op":"center"}`), in this OS's notation: the Edit Timeline scope's own key for it
/// (what the Edit view answers to, changeable in the shortcut editor), else the shortcut table's
/// first key (upstream's `entry_shortcut` reads the same table, which also knows `alt_shortcuts`).
pub(crate) fn key_hint_with(app: &EffectcraftApp, command: &str, params: &Value) -> Option<String> {
    let table = app.session.shortcuts();
    let key = effectcraft_engine::shortcuts_edit::shortcut_in(table, effectcraft_engine::shortcuts_edit::EDIT_SCOPE, command, params)
        .or_else(|| table.shortcut_of(command, params))?;
    Some(crate::menus::shortcut_text(key))
}

pub(crate) fn key_hint(app: &EffectcraftApp, command: &str) -> Option<String> {
    key_hint_with(app, command, &Value::Null)
}

/// A key for prose ("Alt+Left", not "Alt+ArrowLeft").
fn key_words(k: String) -> String {
    k.replace("Arrow", "")
}

/// A menu row for `command` with its key on the right.
fn hinted<'a>(app: &EffectcraftApp, label: &'a str, command: &str) -> egui::Button<'a> {
    let b = egui::Button::new(crate::i18n::tr(label));
    match key_hint(app, command) {
        Some(k) => b.shortcut_text(k),
        None => b,
    }
}

/// The same for a command bound with parameters (`bound`: `{"op":"center"}`).
fn hinted_with<'a>(app: &EffectcraftApp, label: &'a str, command: &str, bound: &Value) -> egui::Button<'a> {
    let b = egui::Button::new(crate::i18n::tr(label));
    match key_hint_with(app, command, bound) {
        Some(k) => b.shortcut_text(k),
        None => b,
    }
}

/// What the playhead snaps to while scrubbing: clip edges, markers (`skip_marker`
/// left out: the one being dragged), the work area and the start.
fn scrub_candidates(comp: &Comp, skip_marker: Option<usize>) -> Vec<f64> {
    let mut v = vec![0.0, comp.work_area.0.seconds(), comp.work_area.1.seconds()];
    v.extend(comp.markers.iter().enumerate().filter(|(i, _)| Some(*i) != skip_marker).map(|(_, m)| m.time.seconds()));
    for l in &comp.layers {
        v.push(l.in_point.seconds());
        v.push(l.out_point.seconds());
    }
    v
}

/// An Edit-view-only shortcut (Shift+[ / Shift+], Ctrl+Shift+V) pressed outside Edit
/// view does nothing, as before it was bound (instead of a "works in Edit view" notice).
pub fn edit_only(app: &EffectcraftApp, id: &str, params: &Value) -> bool {
    matches!(id, "clip.rippleTrimIn" | "clip.rippleTrimOut" | "clip.pasteInsert") && params.as_object().is_none_or(|m| m.is_empty()) && !edit_view(app)
}

/// What the panel draws from: the layout of `comp` and its bars in drawing order
/// (earlier in points first, a later clip overlapping one draws, and hits, on top).
pub(crate) struct Laid {
    pub lay: Layout,
    pub sorted: Vec<Bar>,
}

/// The layout of `comp`, computed again only when the project changed (it is
/// O(clips²) and the panel repaints every frame while playing). Shared (`Arc`, nothing is
/// cloned per frame) with the sorted bar list; while clips are dragged (`dragged`) the others are
/// laid out without them and the dragged ones sit on their tracks' own rows (no jumping between
/// overflow rows mid-drag), cached the same way: the project revision moves with every drag step,
/// so a frame where the pointer didn't move does no work.
fn cached_layout(ctx: &egui::Context, app: &EffectcraftApp, cid: u64, comp: &Comp, dragged: &[u64]) -> std::sync::Arc<Laid> {
    use std::hash::{Hash, Hasher};
    type Cached = ((usize, u64, u64, u64, u64), std::sync::Arc<Laid>);
    let id = egui::Id::unique("edit-timeline-layout");
    // The clips' places too: a few project changes don't go through an undo step.
    let mut h = std::collections::hash_map::DefaultHasher::new();
    for l in &comp.layers {
        (l.id.0, l.in_point.0, l.out_point.0, l.clip.as_ref().map(|c| (c.video, c.audio)), l.switches.video, l.switches.audio).hash(&mut h);
    }
    let mut dh = std::collections::hash_map::DefaultHasher::new();
    dragged.hash(&mut dh);
    let key = (std::sync::Arc::as_ptr(&app.session.project) as usize, app.session.revision, cid, h.finish(), dh.finish());
    if let Some((k, laid)) = ctx.data(|d| d.get_temp::<Cached>(id))
        && k == key
    {
        return laid;
    }
    let lay = if dragged.is_empty() { edit_sequence::layout(&app.session.project, comp) } else { drag_layout(&app.session.project, comp, dragged) };
    let by_id: std::collections::HashMap<LayerId, &Layer> = comp.layers.iter().map(|l| (l.id, l)).collect();
    let mut sorted = lay.bars.clone();
    sorted.sort_by_key(|b| (by_id.get(&b.layer).map(|l| l.in_point).unwrap_or(Tick::ZERO), b.layer));
    let laid = std::sync::Arc::new(Laid { lay, sorted });
    ctx.data_mut(|d| d.insert_temp::<Cached>(id, (key, laid.clone())));
    laid
}

/// The layout while `dragged` clips are being moved: the others without them, the
/// dragged ones on their own tracks' first rows.
fn drag_layout(project: &effectcraft_engine::project::Project, comp: &Comp, dragged: &[u64]) -> Layout {
    let mut c = comp.clone();
    let moving: Vec<Layer> = c.layers.iter().filter(|l| dragged.contains(&l.id.0)).cloned().collect();
    c.layers.retain(|l| !dragged.contains(&l.id.0));
    let mut lay = edit_sequence::layout(project, &c);
    for l in &moving {
        let m = l.clip.clone().unwrap_or_default();
        if edit_sequence::is_fx(l) {
            lay.bars.push(Bar { layer: l.id, kind: BarKind::Fx, lane: 0, row: 0, virtual_lane: false });
            lay.fx_rows = lay.fx_rows.max(1);
        }
        for (kind, lane) in [(BarKind::Video, m.video), (BarKind::Audio, m.audio)] {
            if let Some(lane) = lane {
                lay.bars.push(Bar { layer: l.id, kind, lane, row: 0, virtual_lane: false });
                let r = if kind == BarKind::Audio { &mut lay.audio_rows } else { &mut lay.video_rows };
                if r.len() <= lane as usize {
                    r.resize(lane as usize + 1, 1);
                }
            }
        }
    }
    lay
}

/// One per sequence (a gap, a rename or the scroll of one showed in the next).
fn state_id(comp: u64) -> egui::Id {
    egui::Id::unique(("edit-timeline-state", comp))
}

#[derive(Clone, Debug)]
enum Drag {
    Move {
        anchor: Pos2,
        kind: BarKind,
        applied: f64,
        lanes: i64,
        layers: Vec<u64>,
        /// Clips whose edges move with the gesture (left out of snapping).
        skip: Vec<u64>,
        unlinked: bool,
        key: String,
    },
    /// An edge: trim, rate stretch (Ctrl) or roll (the seam between touching clips, Rolling Edit tool).
    Trim {
        mode: EdgeMode,
        out: bool,
        anchor_x: f32,
        edge: f64,
        applied: f64,
        layers: Vec<u64>,
        skip: Vec<u64>,
        unlinked: bool,
        key: String,
    },
    /// Slip (Alt-drag): the clip and its linked parts.
    Slip {
        anchor_x: f32,
        applied: f64,
        layers: Vec<u64>,
        key: String,
    },
    /// Slide (Ctrl+Alt-drag): the clips move, the clips around them trim.
    Slide {
        anchor_x: f32,
        applied: f64,
        layers: Vec<u64>,
        key: String,
    },
    Fade {
        out: bool,
        layer: u64,
        anchor_x: f32,
        len0: f64,
        video: Option<bool>,
        audio: Option<bool>,
        key: String,
        /// The length sent last (a pointer held still sends nothing).
        last: Option<f64>,
    },
    Gain {
        layer: u64,
        key: String,
        /// The level sent last.
        last: Option<f64>,
        /// Hollistic: the comp time (s) the line was grabbed at: with volume points the line
        /// moves by the change there.
        at: f64,
    },
    /// A transition's overlap dragged: the clip's in point follows the pointer (left
    /// lengthens it), as far as `max` seconds.
    Transition {
        layer: u64,
        anchor_x: f32,
        len0: f64,
        max: f64,
        key: String,
        /// The length sent last (a pointer held still sends nothing).
        last: Option<f64>,
        /// The pointer asked for more than `max`.
        clamped: bool,
    },
    Scrub,
    /// A selection box from `origin` (`base`: the clips selected before, kept with
    /// Shift).
    Marquee {
        origin: Pos2,
        base: Vec<u64>,
    },
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum EdgeMode {
    Trim,
    Stretch,
    Roll,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Part {
    Body,
    InEdge,
    OutEdge,
    FadeIn,
    FadeOut,
    Level,
    /// The overlap of a transition on the clip's in edge.
    Transition,
}

/// The cursor over a clip's part: the edges resize, the corner handles and the level
/// line have their own, the body can be grabbed.
fn part_cursor(part: Part) -> egui::CursorIcon {
    match part {
        Part::InEdge | Part::OutEdge | Part::Transition => egui::CursorIcon::ResizeHorizontal,
        Part::FadeIn | Part::FadeOut => egui::CursorIcon::Crosshair,
        Part::Level => egui::CursorIcon::ResizeVertical,
        Part::Body => egui::CursorIcon::Grab,
    }
}

/// The cursor while a gesture runs (it used to go back to the arrow once the
/// button was down): None for a scrub or a selection box, which keep the default.
fn drag_cursor(d: &Drag) -> Option<egui::CursorIcon> {
    Some(match d {
        Drag::Move { .. } => egui::CursorIcon::Grabbing,
        Drag::Trim { .. } | Drag::Slip { .. } | Drag::Slide { .. } | Drag::Transition { .. } => egui::CursorIcon::ResizeHorizontal,
        Drag::Fade { .. } => egui::CursorIcon::Crosshair,
        Drag::Gain { .. } => egui::CursorIcon::ResizeVertical,
        Drag::Scrub | Drag::Marquee { .. } => return None,
    })
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Hit {
    Clip { layer: LayerId, kind: BarKind, part: Part },
    Empty { kind: BarKind, lane: u16, time: f64 },
}

/// What the panel drew last frame, for OS file drops (`prefs_live`).
#[derive(Clone, Debug)]
struct Geometry {
    lanes: Rect,
    tm: (f32, f64, f64),
    rows: Vec<Row>,
}

fn geometry_id() -> egui::Id {
    egui::Id::unique("edit-timeline-geometry")
}

// ---------------------------------------------------------------- panel

pub fn show(app: &mut EffectcraftApp, ui: &mut egui::Ui, rect: Rect) {
    let t = app.tokens;
    let ctx = ui.ctx().clone();
    let Some(cid) = app.session.active_comp_id() else { return };
    let Some(comp) = app.session.project.comp_arc(cid) else { return };
    let Some(edit) = comp.edit.clone() else { return };
    let p = ui.painter().clone();
    let time = app.session.time();
    let fr = comp.frame_rate;
    let mut st: PanelState = ctx.data(|d| d.get_temp(state_id(cid.0))).unwrap_or_default();
    let tool = current_tool(&ctx);
    let razor = tool == Tool::Razor;
    // A gesture left behind when the sequence was switched mid-drag.
    if st.drag.is_some() && !ctx.input(|i| i.pointer.primary_down() || i.pointer.primary_released()) {
        st.drag = None;
    }
    let mut actions: Vec<(String, Value)> = vec![];
    let mut end_merge = false;
    // A track resize whose button went up out of sight ends here.
    if st.resize.is_some() && !ctx.input(|i| i.pointer.primary_down()) {
        st.resize = None;
        end_merge = true;
    }

    p.rect_filled(rect, 0.0, t.tl_bg);
    let lanes_x0 = rect.min.x + HEADER_W;
    let lanes_x1 = rect.max.x - SCROLL_W;
    let fit = ((lanes_x1 - lanes_x0 - 12.0).max(1.0) as f64) / comp.duration.seconds().max(0.5);
    let pps = app.ui.timeline.pps.unwrap_or(fit).max(1e-3);
    if app.ui.timeline.pps.is_none() {
        app.ui.timeline.start = 0.0;
    }
    // D (Scroll to Current Time) centres the playhead here too; X below.
    let scroll_to = app.ui.timeline.scroll_to.take();
    if scroll_to == Some(crate::state::ScrollTo::Time) && app.ui.timeline.pps.is_some() {
        let span = (lanes_x1 - lanes_x0 - 6.0).max(0.0) as f64 / pps;
        app.ui.timeline.start = (time.seconds() - span / 2.0).min(comp.duration.seconds() - span).max(0.0);
    }
    let tm = TMap { x0: lanes_x0 + 6.0, start: app.ui.timeline.start, pps };

    // ---- toolbar
    let bar = Rect::from_min_max(rect.min, pos2(rect.max.x, rect.min.y + TOOLBAR_H));
    p.rect_filled(bar, 0.0, t.panel_bg);
    timecode_field(app, ui, &p, &t, &comp, time, Rect::from_min_size(pos2(rect.min.x + 8.0, bar.min.y + 4.0), vec2(HEADER_W - 16.0, TOOLBAR_H - 8.0)));
    // What the Captions button would caption (the selected clips, else the whole sequence).
    let captions_target = super::captions::target_from(app, &json!({}));
    // The right end first (Export, the gear): the buttons on the left use the room that
    // is left and move into the "…" menu when it runs out.
    // Export: the whole sequence (never just the work area Mark Clip leaves) through a small
    // dialog, rendered at once while the timeline stays in view. while it renders
    // the button reads "Exporting 42 %" and a click raises the Render Queue.
    let rendering = app.session.is_rendering();
    let export_text = if rendering { export_label(app.session.render_progress().map(|p| (p.done, p.total))) } else { crate::i18n::tr("Export").to_string() };
    let ex_w = if rendering { 116.0 } else { 76.0 };
    let ex = Rect::from_min_size(pos2(rect.max.x - ex_w - 8.0, bar.min.y + 5.0), vec2(ex_w, TOOLBAR_H - 10.0));
    let tip = if rendering { "Exporting: click to see the progress" } else { "Export the video" };
    if widgets::text_button(ui, ex, &export_text, true, &t, egui::Id::unique("edit-export")).on_hover_text(crate::i18n::tr(tip)).clicked() {
        // Hollistic: while it renders, the Export window shows the progress (no Render Queue tab).
        open_export(&app.session, &ctx, cid.0);
    }
    app.auto.add("edit.toolbar.export", ex, "Export");
    // Sequence Settings (Composition Settings on the Sequence tab).
    let gear = Rect::from_min_size(pos2(ex.min.x - 28.0, bar.min.y + 5.0), vec2(22.0, TOOLBAR_H - 10.0));
    let gear_resp =
        widgets::icon_button(ui, gear, Icon::Gear, false, &t, egui::Id::unique("edit-sequence-settings")).on_hover_text(crate::i18n::tr("Sequence Settings…"));
    app.auto.add("edit.toolbar.settings", gear, "Sequence Settings");
    if gear_resp.clicked() {
        actions.push(("comp.settings".into(), json!({"section": "sequence"})));
    }
    // Grouped, with icons where the Layer view has them, and an overflow menu.
    let title_len = app.session.prefs.editing.still_seconds(app.session.prefs.import.still_seconds);
    // Hollistic: the `more` entries are only in the "…" menu, after what does not fit.
    let (mut items, more): (Vec<TbItem>, Vec<TbItem>) =
        toolbar_items(&edit, app.session.state.snapping, app.ui.timeline.pps.is_none(), tool, ToolKeys::of(app), title_len)
            .into_iter()
            .partition(|it| !it.more);
    let entries: Vec<(f32, f32)> = items.iter().enumerate().map(|(i, it)| (it.lead_room(i.checked_sub(1).and_then(|j| items.get(j))), it.width())).collect();
    let fit_n = if more.is_empty() { toolbar_fit(&entries, lanes_x0, gear.min.x - 8.0) } else { toolbar_fit_with_menu(&entries, lanes_x0, gear.min.x - 8.0) };
    items.extend(more);
    let mut x = lanes_x0;
    for (i, it) in items.iter().enumerate().take(fit_n) {
        let before = i.checked_sub(1).and_then(|j| items.get(j));
        if it.group && i > 0 {
            let sx = (x + 5.0).round();
            p.line_segment([pos2(sx, bar.min.y + 9.0), pos2(sx, bar.max.y - 9.0)], Stroke::new(1.0, t.separator));
            x += 12.0;
        }
        if let (Some(cap), true) = (it.prefix, it.starts_prefix(before)) {
            p.text(pos2(x, bar.center().y), Align2::LEFT_CENTER, crate::i18n::tr(cap), Tokens::ui(11.0), t.text_dim);
            x += 44.0;
        }
        if let Some(r) = tb_button(app, ui, &p, &t, bar, &mut x, it, &mut actions) {
            // The Captions popover opens under its button.
            tb_run(app, &ctx, it, r, &captions_target, &mut actions);
        }
    }
    if fit_n < items.len() {
        let r = Rect::from_min_size(pos2(x, bar.min.y + 5.0), vec2(OVERFLOW_W, TOOLBAR_H - 10.0));
        let resp = ui.interact(r, egui::Id::unique("edit-tb-overflow"), Sense::click()).on_hover_text(crate::i18n::tr("More tools"));
        p.rect_filled(r, 4.0, if resp.hovered() { t.hover } else { t.field_bg });
        p.text(r.center(), Align2::CENTER_CENTER, "…", Tokens::ui(13.0), t.text);
        let hidden: Vec<&str> = items[fit_n..].iter().map(|it| it.id).collect();
        app.auto.add("edit.toolbar.overflow", r, &hidden.join(","));
        egui::Popup::menu(&resp).style(widgets::menu_style).show(|ui| {
            ui.set_min_width(180.0);
            for (j, it) in items.iter().enumerate().skip(fit_n) {
                if it.group && j > fit_n {
                    ui.separator();
                }
                let name = match it.prefix {
                    Some(cap) => format!("{}: {}", crate::i18n::tr(cap), crate::i18n::tr(it.label)),
                    None => crate::i18n::tr(it.label).to_string(),
                };
                let row = ui.selectable_label(it.on, name).on_hover_text(crate::i18n::tr(&it.tip));
                app.auto.add(&format!("edit.toolbar.overflow.{}", it.id), row.rect, it.label);
                if row.clicked() {
                    tb_run(app, &ctx, it, r, &captions_target, &mut actions);
                    ui.close();
                }
            }
        });
    }

    // A nested sequence's breadcrumb under the toolbar.
    let crumb_h = seq_extras::breadcrumb(app, ui, &p, &t, cid, Rect::from_min_max(pos2(rect.min.x, bar.max.y), rect.max), &mut actions);
    // ---- ruler
    let ruler = Rect::from_min_max(pos2(lanes_x0, bar.max.y + crumb_h), pos2(rect.max.x, bar.max.y + crumb_h + RULER_H));
    p.rect_filled(Rect::from_min_max(pos2(rect.min.x, ruler.min.y), ruler.max), 0.0, t.tl_ruler_bg);
    app.auto.add("edit.ruler", ruler, &format!("{},{}", tm.start, tm.pps));
    draw_ruler(&p, &t, &app.session, &comp, &tm, ruler);
    ruler::cache_bars(app, &p, &comp, cid, &tm, ruler); // The layer timeline's cache bars
    // The selection's In / Out / Duration in the corner over the track headers.
    selection_readout(app, &p, &t, &comp, Rect::from_min_max(pos2(rect.min.x + 6.0, ruler.min.y), pos2(lanes_x0 - 4.0, ruler.max.y)));
    // Work area (thin bar along the bottom of the ruler) and markers.
    let wa = Rect::from_min_max(pos2(tm.x(comp.work_area.0.seconds()), ruler.max.y - 4.0), pos2(tm.x(comp.work_area.1.seconds()), ruler.max.y - 1.0));
    p.with_clip_rect(ruler).rect_filled(wa, 0.0, t.work_area);
    let rresp = ui.interact(ruler, egui::Id::unique("edit-ruler"), Sense::click_and_drag());
    // Scrubbing snaps the playhead to clip edges, markers and the work area (Shift,
    // or Snap off, scrubs freely).
    let snap_scrub = app.session.state.snapping && !ui.input(|i| i.modifiers.shift);
    let scrub_tol = SNAP_PX as f64 / tm.pps;
    let scrub_edges = if snap_scrub { scrub_candidates(&comp, None) } else { vec![] };
    let scrub_to = |x: f32| {
        let raw = tm.t(x).max(0.0);
        Tick::from_seconds_f64(if snap_scrub { snap_time(&scrub_edges, raw, scrub_tol) } else { raw })
    };
    let marker_at = |x: f32| {
        comp.markers
            .iter()
            .enumerate()
            .map(|(i, m)| (i, (tm.x(m.time.seconds()) - x).abs()))
            .filter(|(_, d)| *d <= 5.0)
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(i, _)| i)
    };
    // A marker pressed on the ruler drags (whole frames, snapping like the playhead);
    // double-click opens Marker Settings, right-click renames or deletes it.
    if st.marker_drag.is_none()
        && rresp.is_pointer_button_down_on()
        && ui.input(|i| i.pointer.primary_pressed())
        && let Some(pt) = ui.input(|i| i.pointer.press_origin())
        && let Some(i) = marker_at(pt.x)
        && let Some(m) = comp.markers.get(i)
    {
        st.marker_drag = Some(MarkerDrag { index: i, anchor_x: pt.x, t0: m.time.seconds(), key: format!("edit-marker-{}", ctx.cumulative_frame_nr()) });
    }
    if let Some(md) = st.marker_drag.clone() {
        if !ui.input(|i| i.pointer.primary_down()) {
            st.marker_drag = None;
            end_merge = true;
        } else if let Some(pt) = ui.input(|i| i.pointer.interact_pos()) {
            let raw = (md.t0 + (pt.x - md.anchor_x) as f64 / tm.pps).max(0.0);
            let mut c = scrub_candidates(&comp, Some(md.index));
            c.push(time.seconds());
            let want = fr.snap_nearest(Tick::from_seconds_f64(if snap_scrub { snap_time(&c, raw, scrub_tol) } else { raw }));
            if comp.markers.get(md.index).is_some_and(|m| m.time != want) {
                match app.session.execute("markers.set", json!({"index": md.index, "time": want.seconds(), "merge": md.key})) {
                    Ok(v) => st.marker_drag = Some(MarkerDrag { index: v["index"].as_u64().map(|i| i as usize).unwrap_or(md.index), ..md }),
                    Err(e) => {
                        app.ui.status = e.to_string();
                        st.marker_drag = None;
                    }
                }
            }
            ctx.set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
        }
    }
    if rresp.secondary_clicked()
        && let Some(pt) = rresp.interact_pointer_pos()
    {
        st.ruler_menu = marker_at(pt.x);
    }
    if rresp.double_clicked()
        && let Some(pt) = rresp.interact_pointer_pos()
        && let Some(i) = marker_at(pt.x)
    {
        actions.push(("markers.dialog".into(), json!({"index": i})));
    }
    let ruler_menu = st.ruler_menu;
    // The selected clips receive a converted marker.
    let clips_selected = !app.session.state.selected_layers.is_empty();
    // The Colour submenu's rows: the label names and the marker's current label.
    let tokens = app.tokens;
    let label_names: Vec<(effectcraft_color::Label, String)> = effectcraft_color::Label::ALL.iter().map(|l| (*l, app.session.prefs.label_name(*l))).collect();
    let marker_label = ruler_menu.and_then(|i| comp.markers.get(i)).map(|m| m.label);
    rresp.context_menu(|ui| {
        ui.set_min_width(200.0);
        if let Some(i) = ruler_menu {
            if ui.button(crate::i18n::tr("Marker Settings...")).clicked() {
                actions.push(("markers.dialog".into(), json!({"index": i})));
                ui.close();
            }
            if ui
                .add_enabled(clips_selected, egui::Button::new(crate::i18n::tr("Convert to Clip Marker (selected clips)")))
                .on_disabled_hover_text(crate::i18n::tr("Select the clip that should receive the marker first"))
                .clicked()
            {
                actions.push(("markers.convert".into(), json!({"index": i})));
                ui.close();
            }
            // Colour ▸ the labels (names from Settings ▸ Labels): `markers.set {index, label}`.
            ui.menu_button(crate::i18n::tr("Color"), |ui| {
                for (lab, name) in &label_names {
                    if crate::widgets::label_entry(ui, *lab, name, marker_label == Some(*lab), &tokens).clicked() {
                        actions.push(("markers.set".into(), json!({"index": i, "label": lab.name()})));
                        ui.close();
                    }
                }
            });
            if ui.button(crate::i18n::tr("Delete Marker")).clicked() {
                actions.push(("markers.delete".into(), json!({"index": i})));
                ui.close();
            }
            ui.separator();
        }
        if ui.add(hinted(app, "Add Marker at Playhead", "comp.addMarker")).clicked() {
            // The key from the scope
            actions.push(("comp.addMarker".into(), json!({})));
            ui.close();
        }
    });
    // The markers are tabs on the ruler (hover text: comment and timecode); a click
    // on one puts the playhead exactly on it, snapping or not.
    let on_marker = super::markers_ui::ruler_markers(app, ui, &comp, |t| tm.x(t.seconds()), ruler, &rresp);
    // Their comments beside the tabs where there is room, and `edit.marker.<index>`.
    let marker_labels = ruler_marker_comments(app, &p, &t, &comp, &tm, ruler);
    // A double-click on a marker's comment opens Marker Settings too
    // (it only scrubbed; the flag is small).
    if rresp.double_clicked()
        && let Some(pt) = rresp.interact_pointer_pos()
        && marker_at(pt.x).is_none()
        && let Some((i, _)) = marker_labels.iter().find(|(_, r)| r.contains(pt))
    {
        actions.push(("markers.dialog".into(), json!({"index": i})));
    }
    // The playhead jumps to the pointer as soon as the button goes down (Layer view).
    let ruler_scrub = st.marker_drag.is_none() && rresp.is_pointer_button_down_on() && ui.input(|i| i.pointer.primary_down());
    if on_marker.is_none()
        && (ruler_scrub || rresp.clicked())
        && let Some(pt) = rresp.interact_pointer_pos()
    {
        app.session.set_time(scrub_to(pt.x));
        app.stop();
    }
    // Ctrl/Cmd-drag on the ruler scrubs the sound too, as in the Layer view (a plain
    // scrub stays silent; the snippets are mixed off the UI thread, see `audio::AudioScrub`).
    if on_marker.is_none() && st.marker_drag.is_none() && rresp.dragged() && ui.input(|i| i.modifiers.command) {
        // The app clock (as the layer timeline used): the scrub's idle timeout compares
        // against it in the tick; egui's input time ran on another clock, so the output never closed.
        let (t_now, now) = (app.session.time(), app.now());
        app.scrub_audio(cid, t_now, now);
    }

    // ---- lanes
    // The time scroll bar runs along the bottom.
    let area = Rect::from_min_max(pos2(rect.min.x, ruler.max.y), pos2(rect.max.x, rect.max.y - SCROLL_W));
    // The zoom shortcuts (= / - / ;) measure this view as they do the Layer view's graph.
    ctx.data_mut(|d| d.insert_temp(egui::Id::unique("timeline-graph-area"), (lanes_x0, lanes_x1 - lanes_x0 - 2.0)));
    let lanes_rect = Rect::from_min_max(pos2(lanes_x0, area.min.y), pos2(rect.max.x, area.max.y));
    app.auto.add("edit.timeline.area", lanes_rect, "Edit timeline tracks");
    // While clips are dragged, lay out the others without them and draw them on their tracks'
    // own rows (no jumping between overflow rows mid-drag).
    let dragged: Vec<u64> = match &st.drag {
        Some(Drag::Move { layers, .. }) => layers.clone(),
        _ => vec![],
    };
    let laid = cached_layout(&ctx, app, cid.0, &comp, &dragged);
    let lay = &laid.lay;
    // The selected clips' keyframe lanes take room under their tracks (not drawn while
    // clips are dragged; Hollistic: their room stays as it was when the drag began, or every track
    // below an open lane would jump under the pointer and the clip land on another track).
    let moving = matches!(st.drag, Some(Drag::Move { .. }));
    let key_blocks = if moving { vec![] } else { key_lane::blocks(app, &comp, lay) };
    if !moving {
        st.drag_gaps = key_blocks.iter().map(|b| (b.kind, b.lane, b.height())).collect();
    }
    let gaps = st.drag_gaps.clone();
    let (all_rows, divider_y0, gap_y) = rows_with(&edit, lay, 0.0, st.divider.clamp(0.0, DIVIDER_MAX), &gaps);
    let gaps_bottom = gap_y.iter().zip(&gaps).map(|(y, g)| y + g.2).fold(0.0f32, f32::max);
    // The master meter takes a band at the bottom of the header column (not when the
    // panel is too short for it); the tracks scroll up above it.
    let band_h = if area.height() >= super::loudness_ui::EDIT_BAND_H + 80.0 { super::loudness_ui::EDIT_BAND_H } else { 0.0 };
    let content_h = all_rows.last().map(|r| r.y0 + r.h).unwrap_or(0.0).max(gaps_bottom) + 24.0 + band_h;
    // X (Scroll Topmost Selected Layer to Top): the topmost selected clip's track.
    if scroll_to == Some(crate::state::ScrollTo::Layer) {
        let sel = &app.session.state.selected_layers;
        let top =
            comp.layers.iter().filter(|l| sel.contains(&l.id)).find_map(|l| {
                lay.bars.iter().filter(|b| b.layer == l.id).filter_map(|b| row_of(&all_rows, b.kind, b.lane, b.row)).map(|r| r.y0).reduce(f32::min)
            });
        if let Some(y) = top {
            st.scroll = y;
        }
    } else if let Some(crate::state::ScrollTo::Property(uid)) = scroll_to
        && let Some(y) = reveal::scroll_for(&all_rows, &key_blocks, &gap_y, uid, area.height() - band_h)
    {
        // A revealed property's row in the keyframe lane, under its clip's track.
        st.scroll = y;
    }
    st.scroll = st.scroll.clamp(0.0, (content_h - area.height()).max(0.0));
    let top = area.min.y - st.scroll;
    let rows_s: Vec<Row> = all_rows.iter().map(|r| Row { y0: r.y0 + top, ..*r }).collect();
    let divider_y = divider_y0 + top;
    let key_placed: Vec<key_lane::Placed> = key_blocks.into_iter().zip(gap_y).map(|(block, y)| key_lane::Placed { block, y0: y + top }).collect();
    let key_view = key_lane::View { comp: &comp, tm, rect, area, head_bottom: area.max.y - band_h, lanes_x0, time };
    // Drops count a keyframe lane's room as its track's (`with_lane_room`).
    let drop_rows = with_lane_room(&rows_s, &gaps);
    ctx.data_mut(|d| d.insert_temp(geometry_id(), Geometry { lanes: lanes_rect, tm: (tm.x0, tm.start, tm.pps), rows: drop_rows.clone() }));
    let lp = p.with_clip_rect(area);
    // Row backgrounds.
    for r in &rows_s {
        let rr = Rect::from_min_size(pos2(rect.min.x, r.y0), vec2(rect.width(), r.h));
        let bg = if r.kind == BarKind::Fx {
            t.row_alt
        } else if r.sub > 0 {
            t.row_alt.gamma_multiply(0.8)
        } else {
            t.row
        };
        lp.rect_filled(Rect::from_min_max(pos2(lanes_x0, rr.min.y), rr.max), 0.0, bg);
        lp.line_segment([pos2(lanes_x0, rr.max.y - 0.5), pos2(rect.max.x, rr.max.y - 0.5)], Stroke::new(1.0, t.separator));
    }
    key_lane::paint_backgrounds(&lp, &t, &key_view, &key_placed); // C1
    lp.rect_filled(Rect::from_min_max(pos2(rect.min.x, divider_y), pos2(rect.max.x, divider_y + DIVIDER_H)), 0.0, t.app_bg);
    // Out-of-sequence area (after the end) darker.
    let end_x = tm.x(comp.duration.seconds());
    if end_x < rect.max.x {
        lp.rect_filled(Rect::from_min_max(pos2(end_x.max(lanes_x0), area.min.y), area.max), 0.0, Color32::from_black_alpha(40));
    }

    // ---- clips
    // One lookup per clip (`comp.layer` searches the stack).
    let by_id: std::collections::HashMap<LayerId, &Layer> = comp.layers.iter().map(|l| (l.id, l)).collect();
    let comp_l = |id: LayerId| by_id.get(&id).copied();
    let sel: Vec<LayerId> = app.session.state.selected_layers.clone();
    let hover = st.hover;
    // The hover tips of a bar's parts (transition, badges, ⚠) are shown on the lanes'
    // response below (`show_bar_tip`): a widget of their own would lie under it and never be hovered.
    // `weak` ones (the whole bar's) give way to a part's.
    let tip_pos = ctx.input(|i| i.pointer.hover_pos()).filter(|_| st.drag.is_none());
    let bar_tip = |app: &mut EffectcraftApp, layer: LayerId, rect: Rect, text: &str, weak: bool| {
        if tip_pos.is_some_and(|p| rect.contains(p)) && !(weak && ctx.data(|d| d.get_temp::<String>(bar_tip_id()).is_some())) {
            app.auto.add(&format!("edit.clip.{}.barTip", layer.0), rect, text);
            ctx.data_mut(|d| d.insert_temp(bar_tip_id(), text.to_string()));
        }
    };
    let mut hits: Vec<(Rect, Bar)> = vec![];
    let mut cover = cull::Cover::default();
    // Earlier clips first: a later clip overlapping one (a crossfade) draws, and hits, on top.
    // Sorted once with the layout (`cached_layout`), not every frame.
    for b in &laid.sorted {
        let Some(l) = comp_l(b.layer) else { continue };
        let Some(row) = row_of(&rows_s, b.kind, b.lane, b.row) else { continue };
        let x0 = tm.x(l.in_point.seconds());
        let x1 = tm.x(l.out_point.seconds()).max(x0 + 2.0);
        let r = Rect::from_min_max(pos2(x0, row.y0 + 1.0), pos2(x1, row.y0 + row.h - 1.0));
        if r.max.x < lanes_x0 || r.min.x > rect.max.x {
            continue;
        }
        hits.push((r, *b));
        // A narrow bar inside the pixels the last one drawn on its row covered
        // isn't drawn (nor registered: zoomed in it is).
        if cover.hidden(b, r, hover == Some((b.layer, b.kind)) || sel.contains(&b.layer)) {
            continue;
        }
        let cp = p.with_clip_rect(Rect::from_min_max(pos2(lanes_x0, area.min.y), area.max));
        let hovered = hover == Some((b.layer, b.kind));
        ctx.data_mut(|d| d.remove::<Rect>(clip_draw::name_rect_id(l.id.0, b.kind)));
        let warning = draw_clip(app, &ctx, &cp, &t, &comp, l, b, r, &tm, sel.contains(&b.layer), hovered);
        if let Some(nr) = ctx.data(|d| d.get_temp::<Rect>(clip_draw::name_rect_id(l.id.0, b.kind))) {
            app.auto.add(&format!("edit.clip.{}.name{}", l.id.0, if b.kind == BarKind::Audio { ".audio" } else { "" }), nr, &l.name);
        }
        // The name field replaces the label on the picture's bar (the sound's, for a
        // sound-only clip; the FX row's, for an adjustment / null clip: review).
        if st.clip_rename.is_some()
            && (b.kind != BarKind::Audio || l.clip.as_ref().is_none_or(|c| c.video.is_none()))
            && let Some(resp) = clip_rename_field(ui, &mut st, l, r, lanes_rect, &mut actions)
        {
            app.auto.add_response(&format!("edit.clip.{}.nameEdit", l.id.0), &resp, &l.name);
        }
        if l.caption.is_some() {
            captions::lane::word_ticks(app, ui, &cp, &comp, l, r, lanes_rect, &tm, hovered, st.drag.is_none()); // A tick at each word
        }
        let id = match b.kind {
            BarKind::Video => "video",
            BarKind::Audio => "audio",
            BarKind::Fx => "fx",
        };
        // The label says what the bar's state is (locked, muted, hidden).
        app.auto.add(&format!("edit.clip.{}.{id}", l.id.0), r.intersect(lanes_rect), &bar_label(l, b.kind));
        if hovered {
            app.auto.add(&format!("edit.clip.{}.hover", l.id.0), r.intersect(lanes_rect), &l.name);
        }
        // The layer markers' tabs on the bar: `edit.clip.<layer>.marker.<index>` (label = comment).
        if marker_bar(l, b.kind) {
            for (i, _, x) in super::markers_ui::layer_tabs(l, |t| tm.x(t.seconds())) {
                let tab = Rect::from_min_max(pos2(x - 4.0, r.min.y + 1.0), pos2(x + 4.0, r.min.y + 8.0)).intersect(r.intersect(lanes_rect));
                if let Some(m) = l.markers.get(i)
                    && tab.is_positive()
                {
                    app.auto.add(&format!("edit.clip.{}.marker.{i}", l.id.0), tab, if m.comment.is_empty() { "Marker" } else { &m.comment });
                }
            }
        }
        // The transition on the clip's in edge: its hover text and automation id
        // `edit.transition.<layer>` (`.audio` on the sound bar), text = "Dissolve · 0:12 · Smooth".
        if b.kind != BarKind::Fx
            && let Some(tr) = l.clip.as_ref().and_then(|m| m.transition_in)
            && let Some((_, ov)) = transition_span(&comp, l, b.kind == BarKind::Audio)
        {
            let end = tm.x(l.in_point.seconds() + ov.seconds()).min(r.max.x);
            let tr_rect = Rect::from_min_max(r.min, pos2(end, r.max.y)).intersect(lanes_rect);
            if tr_rect.is_positive() {
                let text = transition_tip(&app.session, &comp, l, tr, ov);
                app.auto.add(&format!("edit.transition.{}{}", l.id.0, if b.kind == BarKind::Audio { ".audio" } else { "" }), tr_rect, &text);
                bar_tip(app, l.id, tr_rect, &text, false);
            }
        }
        // The ⚠ badge's tooltip (hover only: clicks still reach the clip).
        let warned = warning.is_some();
        if let Some((badge, text)) = warning
            && let Some(badge) = Some(badge.intersect(lanes_rect)).filter(|b| b.is_positive())
        {
            app.auto.add(&format!("edit.clip.{}.{id}.warning", l.id.0), badge, &text);
            bar_tip(app, l.id, badge, &text, false);
        }
        // Parent / track matte / 3D badges next to the ⚠, and the virtual-lane
        // tooltip (hover only: clicks still reach the clip).
        if b.kind != BarKind::Audio {
            for (key, rect, text) in draw_layer_badges(&cp, &t, &comp, l, r, warned) {
                let Some(rect) = Some(rect.intersect(lanes_rect)).filter(|b| b.is_positive()) else { continue };
                app.auto.add(&format!("edit.clip.{}.badge.{key}", l.id.0), rect, &text);
                bar_tip(app, l.id, rect, &text, false);
            }
        }
        if b.virtual_lane
            && let Some(vr) = Some(r.intersect(lanes_rect)).filter(|b| b.is_positive())
        {
            bar_tip(app, l.id, vr, crate::i18n::tr("Not on a track: drag it onto a track to make it a clip"), true);
        }
    }
    cover.finish();
    // Remove Silence's live preview (the spans it would cut).
    super::cleanup::draw_preview(&p.with_clip_rect(lanes_rect), &ctx, cid.0, lanes_rect, |s| tm.x(s));
    // The selected gap (it goes once it is no longer a gap).
    if let Some((kind, lane, gt)) = st.gap {
        match gap_at(&comp, lay, kind, lane, Tick::from_seconds_f64(gt)) {
            Some((g0, g1)) if !sel.iter().any(|l| comp_l(*l).is_some()) => {
                if let Some(row) = row_of(&rows_s, kind, lane, 0) {
                    let r = Rect::from_min_max(pos2(tm.x(g0.seconds()), row.y0 + 1.0), pos2(tm.x(g1.seconds()), row.y0 + row.h - 1.0));
                    let gp = p.with_clip_rect(lanes_rect);
                    gp.rect_filled(r, 2.0, t.accent.gamma_multiply(0.18));
                    gp.rect_stroke(r, 2.0, Stroke::new(1.0, t.accent), StrokeKind::Inside);
                    app.auto.add("edit.gap", r.intersect(lanes_rect), "Selected gap (Delete closes it)");
                }
            }
            _ => st.gap = None,
        }
    }
    // Playhead across the lanes and the ruler.
    let cx = tm.x(time.seconds());
    if cx >= lanes_x0 && cx <= rect.max.x {
        // The Layer view's pentagon head (12 x 20 px, tip 2 px above the ruler's
        // bottom) with the line under it; `edit.cti` is its rect.
        let top = ruler.max.y - 2.0 - HEAD_H;
        p.line_segment([pos2(cx, top), pos2(cx, area.max.y)], Stroke::new(1.0, t.cti));
        let head = vec![
            pos2(cx - HEAD_W / 2.0, top),
            pos2(cx + HEAD_W / 2.0, top),
            pos2(cx + HEAD_W / 2.0, ruler.max.y - 8.0),
            pos2(cx, ruler.max.y - 2.0),
            pos2(cx - HEAD_W / 2.0, ruler.max.y - 8.0),
        ];
        p.add(Shape::convex_polygon(head, t.cti, Stroke::NONE));
        app.auto.add("edit.cti", Rect::from_center_size(pos2(cx, ruler.center().y), vec2(HEAD_W, HEAD_H)), "Current time indicator");
    }

    // ---- track headers
    let hp = p.with_clip_rect(Rect::from_min_max(area.min, pos2(lanes_x0, area.max.y - band_h)));
    hp.rect_filled(Rect::from_min_max(area.min, pos2(lanes_x0 - 1.0, area.max.y)), 0.0, t.panel_bg);
    if lay.fx_rows > 0
        && let Some(r) = rows_s.iter().find(|r| r.kind == BarKind::Fx)
    {
        hp.text(pos2(rect.min.x + 10.0, r.y0 + FX_ROW_H / 2.0), Align2::LEFT_CENTER, crate::i18n::tr("FX"), Tokens::semibold(11.0), t.text_dim);
        // The section's stripe (video blue, audio green, FX violet).
        hp.rect_filled(Rect::from_min_size(pos2(rect.min.x, r.y0), vec2(3.0, FX_ROW_H * lay.fx_rows as f32)), 0.0, FX_STRIPE);
    }
    // The headers' widgets live in a child ui clipped to the header column of the lane
    // area: a half-scrolled header's buttons used to stay clickable above the lanes.
    let header_area = Rect::from_min_max(area.min, pos2(lanes_x0, area.max.y - band_h));
    // The track buses, found once per frame.
    let buses = super::audio_bus_ui::index(&comp);
    let mut hui = ui.new_child(egui::UiBuilder::new().max_rect(header_area));
    hui.set_clip_rect(header_area.intersect(ui.clip_rect()));
    for audio in [false, true] {
        let kind = if audio { BarKind::Audio } else { BarKind::Video };
        let tracks = edit.tracks(audio);
        for (lane, tr) in tracks.iter().enumerate() {
            let lane = lane as u16;
            let mine: Vec<&Row> = rows_s.iter().filter(|r| r.kind == kind && r.lane == lane).collect();
            let (Some(first), Some(last)) = (mine.first(), mine.last()) else { continue };
            let hr = Rect::from_min_max(pos2(rect.min.x, first.y0), pos2(lanes_x0 - 1.0, last.y0 + last.h));
            if hr.max.y < area.min.y || hr.min.y > area.max.y {
                continue;
            }
            // The clip count and the bottom of the track's own row (its resize edge).
            let clips = clips_on_track(lay, kind, lane);
            let info = HeaderInfo { clips, own_bottom: first.y0 + first.h, bus: if audio { buses.track(lane) } else { None } };
            track_header(app, &mut hui, &hp, &t, hr, audio, lane, tr, info, &mut st, &mut actions);
        }
    }
    // The master meter; a click opens the Audio panel.
    if band_h > 0.0 {
        let band = Rect::from_min_max(pos2(rect.min.x, area.max.y - band_h), pos2(lanes_x0 - 1.0, area.max.y));
        if super::loudness_ui::edit_meter(app, ui, band) {
            actions.push(("window.panel".into(), json!({"panel": "audio"})));
        }
    }

    // ---- interaction over the lanes
    let resp = ui.interact(lanes_rect, egui::Id::unique("edit-lanes"), Sense::click_and_drag());
    // The divider between the video and audio sections drags (the video section gains
    // the room, above its tracks); a double-click puts it back. Registered after the lanes so it wins
    // its own 8 points.
    {
        let band = Rect::from_min_max(pos2(rect.min.x, divider_y), pos2(rect.max.x, divider_y + DIVIDER_H)).intersect(area);
        if band.is_positive() {
            let dr = ui.interact(band, egui::Id::unique("edit-divider"), Sense::click_and_drag());
            app.auto.add("edit.divider", band, "Divider between the video and audio tracks");
            let dr = dr.on_hover_cursor(egui::CursorIcon::ResizeVertical);
            let py = ctx.input(|i| i.pointer.interact_pos().map(|p| p.y));
            if dr.drag_started() {
                st.divider_drag = ctx.input(|i| i.pointer.press_origin().map(|o| o.y)).or(py).map(|y| (st.divider, y));
            }
            if dr.dragged()
                && let Some((e0, y0)) = st.divider_drag
                && let Some(y) = py
            {
                st.divider = (e0 + (y - y0)).clamp(0.0, DIVIDER_MAX);
            }
            if dr.drag_stopped() {
                st.divider_drag = None;
            }
            if dr.double_clicked() {
                st.divider = 0.0;
                st.divider_drag = None;
            }
        }
    }
    parent_links::paint(app, &p, &t, &comp, &hits, hover.map(|h| h.0), lanes_rect); // C6
    seq_extras::opacity_line(app, ui, &p, &comp, &hits, &tm, lanes_rect);
    let on_point = level_keys::show(app, ui, &p, &comp, &hits, &tm, lanes_rect); // Hollistic: volume points
    key_lane::show(app, ui, &key_view, &key_placed, on_point, &mut actions); // C1 (on top of the lanes' own widgets)
    let ptr = ctx.input(|i| i.pointer.interact_pos().or(i.pointer.hover_pos()));
    let mods = ctx.input(|i| i.modifiers);
    let hit_at = |pos: Pos2| -> Option<Hit> {
        if !lanes_rect.contains(pos) {
            return None;
        }
        // Topmost first (later bars draw over earlier ones).
        for (r, b) in hits.iter().rev() {
            if !r.expand2(vec2(EDGE_PX * 0.5, 0.0)).contains(pos) {
                continue;
            }
            let l = comp_l(b.layer)?;
            let m = l.clip.clone().unwrap_or_default();
            let fade_x = |out: bool| {
                let f = if out { m.fade_out } else { m.fade_in };
                // Hollistic: where `draw_clip` draws the handle: a fade of the other part (sound /
                // picture) is not this bar's, and none is longer than the bar.
                let f = f.filter(|f| if b.kind == BarKind::Audio { f.audio } else { f.video });
                let len = ((f.map(|f| f.len.seconds()).unwrap_or(0.0) * pps) as f32).min(r.width());
                if out { r.max.x - len } else { r.min.x + len }
            };
            // No fade-in handle on an edge with a transition (a fade in there is
            // refused: it would drop the transition).
            // The overlap of a transition on the clip's in edge (it stands in for the
            // edge: trimming the edge would only drop the transition).
            let in_transition = b.kind != BarKind::Fx
                && transition_span(&comp, l, b.kind == BarKind::Audio).is_some_and(|(_, ov)| {
                    let end = tm.x(l.in_point.seconds() + ov.seconds()).min(r.max.x);
                    pos.x >= r.min.x - EDGE_PX * 0.5 && pos.x <= end.max(r.min.x + EDGE_PX * 2.0)
                });
            let part = if in_transition {
                Part::Transition
            } else if b.kind != BarKind::Fx && m.transition_in.is_none() && pos.y < r.min.y + FADE_BAND && (pos.x - fade_x(false)).abs() <= FADE_BAND {
                Part::FadeIn
            } else if b.kind != BarKind::Fx && pos.y < r.min.y + FADE_BAND && (pos.x - fade_x(true)).abs() <= FADE_BAND {
                Part::FadeOut
            } else if (pos.x - r.min.x).abs() <= EDGE_PX {
                Part::InEdge
            } else if (pos.x - r.max.x).abs() <= EDGE_PX {
                Part::OutEdge
            } else if b.kind == BarKind::Audio
                && let Some(db) = level_keys::db_at(l, tm.t(pos.x)) // Hollistic: the line through its points
                && (pos.y - (r.max.y - r.height() * level_frac(db))).abs() <= 4.0
            {
                Part::Level
            } else {
                Part::Body
            };
            return Some(Hit::Clip { layer: b.layer, kind: b.kind, part });
        }
        let row = row_at(&rows_s, pos.y)?;
        Some(Hit::Empty { kind: row.kind, lane: row.lane, time: tm.t(pos.x).max(0.0) })
    };
    // A layer marker's tab under `pos` on a clip's bar: (layer, marker index, comp time).
    let bar_marker_at = |pos: Pos2| -> Option<(LayerId, usize, Tick)> {
        let (_, b) = hits.iter().rev().find(|(r, _)| pos.y >= r.min.y && pos.y <= r.min.y + MARKER_BAND && pos.x >= r.min.x - 5.0 && pos.x <= r.max.x + 5.0)?;
        let l = comp_l(b.layer).filter(|l| marker_bar(l, b.kind))?;
        let tabs = super::markers_ui::layer_tabs(l, |t| tm.x(t.seconds()));
        let i = super::markers_ui::tab_near(tabs.iter().map(|(i, _, x)| (*i, *x)), pos.x)?;
        let (_, at, _) = tabs.into_iter().find(|(j, _, _)| *j == i)?;
        Some((l.id, i, at))
    };
    // The bar under the pointer (next frame it is drawn with a lighter outline).
    st.hover = if st.drag.is_none() && ui.rect_contains_pointer(lanes_rect) {
        ctx.input(|i| i.pointer.hover_pos()).and_then(|pos| match hit_at(pos) {
            Some(Hit::Clip { layer, kind, .. }) => Some((layer, kind)),
            _ => None,
        })
    } else {
        None
    };
    // Hover text of a layer marker's tab: its comment and timecode.
    if resp.hovered()
        && st.drag.is_none()
        && let Some(pos) = ctx.input(|i| i.pointer.hover_pos())
        && let Some((lid, i, at)) = bar_marker_at(pos)
        && let Some(m) = comp_l(lid).and_then(|l| l.markers.get(i))
    {
        resp.clone().on_hover_text_at_pointer(super::markers_ui::marker_tip(app, &comp, m, at));
    }
    captions::lane::show_tip(&resp, &ctx); // The word under the pointer
    show_bar_tip(&resp, &ctx); // The transition, badge or ⚠ under the pointer
    // Cursor feedback: the gesture's own cursor while one runs, else the part under the pointer.
    if let Some(d) = &st.drag {
        if let Some(c) = drag_cursor(d) {
            ctx.set_cursor_icon(c);
        }
    } else if let Some(pos) = ctx.input(|i| i.pointer.hover_pos())
        && let Some(Hit::Clip { part, .. }) = hit_at(pos)
    {
        ctx.set_cursor_icon(part_cursor(part));
    }
    // Snapping candidates (comp seconds), the dragged clips' own edges left out.
    let snap_on = app.session.state.snapping && !mods.shift;
    // Markers from `markers_to` on left out too (they move with a Ripple All trim).
    let cands = |skip: &[u64], markers_to: f64| -> Vec<f64> {
        let mut v = vec![0.0, time.seconds(), comp.work_area.0.seconds(), comp.work_area.1.seconds()];
        v.extend(comp.markers.iter().map(|m| m.time.seconds()).filter(|t| *t < markers_to));
        for l in comp.layers.iter().filter(|l| !skip.contains(&l.id.0)) {
            v.push(l.in_point.seconds());
            v.push(l.out_point.seconds());
        }
        v
    };
    let tol = SNAP_PX as f64 / pps;
    let merge_key = |what: &str| format!("edit-{what}-{}", ctx.cumulative_frame_nr());
    // Where the Razor splits for a pointer at `x`: the nearest edge, marker or the
    // playhead within reach while Snap is on, then a whole frame.
    let snapping = app.session.state.snapping;
    let razor_time = |x: f32| -> f64 {
        let raw = tm.t(x).max(0.0);
        let at = if snapping { snap_time(&cands(&[], f64::INFINITY), raw, tol) } else { raw };
        fr.snap_nearest(Tick::from_seconds_f64(at)).seconds()
    };
    // The Razor shows a line where a click would cut, with the time beside it.
    if razor
        && st.drag.is_none()
        && ui.rect_contains_pointer(lanes_rect)
        && let Some(pos) = ctx.input(|i| i.pointer.hover_pos()).filter(|p| lanes_rect.contains(*p))
    {
        let at = razor_time(pos.x);
        let gx = tm.x(at);
        let band = Rect::from_min_max(pos2(gx - 0.5, area.min.y), pos2(gx + 0.5, area.max.y));
        let gp = p.with_clip_rect(lanes_rect);
        gp.rect_filled(band, 0.0, t.danger);
        let label = super::timecode(&app.session, &comp, Tick::from_seconds_f64(at));
        gp.text(pos2(gx + 4.0, area.min.y + 3.0), Align2::LEFT_TOP, &label, Tokens::ui(10.5), Color32::WHITE);
        app.auto.add("edit.razor.guide", band, &label);
        ctx.set_cursor_icon(egui::CursorIcon::Crosshair);
    }

    // Gestures measure from where the button went down, not where the drag threshold was crossed.
    if resp.drag_started()
        && let Some(pos) = ctx.input(|i| i.pointer.press_origin()).or(resp.interact_pointer_pos())
        && ctx.input(|i| i.pointer.primary_down())
    {
        st.drag = match hit_at(pos) {
            // The Razor tool cuts on a click; a clip cannot be dragged with it.
            Some(Hit::Clip { .. }) if razor => None,
            // Track Select Forward: the clip and all after it move as one.
            Some(Hit::Clip { layer, kind, .. }) if tool == Tool::TrackForward => {
                let ids = tools::clips_from(&comp, lay, layer, mods.shift);
                let layers: Vec<u64> = ids.iter().map(|l| l.0).collect();
                actions.push(("layer.select".into(), json!({"layers": layers, "clean": true})));
                let skip = linked(&comp, &layers);
                (!layers.is_empty()).then(|| Drag::Move { anchor: pos, kind, applied: 0.0, lanes: 0, layers, skip, unlinked: false, key: merge_key("move") })
            }
            Some(Hit::Clip { layer, kind, part }) => {
                let l = comp_l(layer);
                let locked = l.is_some_and(|l| l.switches.locked);
                if !sel.contains(&layer) {
                    actions.push(("layer.select".into(), json!({"layers": [layer.0]})));
                }
                let layers: Vec<u64> = if sel.contains(&layer) { sel.iter().map(|l| l.0).collect() } else { vec![layer.0] };
                match part {
                    _ if locked => None,
                    // A3.
                    Part::Body if mods.alt && mods.command => {
                        Some(Drag::Slide { anchor_x: pos.x, applied: 0.0, layers: linked(&comp, &layers), key: merge_key("slide") })
                    }
                    Part::Body if mods.alt && !mods.command => {
                        Some(Drag::Slip { anchor_x: pos.x, applied: 0.0, layers: linked(&comp, &[layer.0]), key: merge_key("slip") })
                    }
                    Part::Body => {
                        let skip = if mods.command { layers.clone() } else { linked(&comp, &layers) };
                        Some(Drag::Move { anchor: pos, kind, applied: 0.0, lanes: 0, layers, skip, unlinked: mods.command, key: merge_key("move") })
                    }
                    Part::InEdge | Part::OutEdge => {
                        // An edge is one clip's: the rest of the selection
                        // keeps its length (the clip's linked parts still follow).
                        let layers = vec![layer.0];
                        let out = part == Part::OutEdge;
                        let at = l.map(|l| if out { l.out_point } else { l.in_point }).unwrap_or(Tick::ZERO);
                        // The clip touching this edge on one of its tracks (a roll's other side).
                        let mine: Vec<(BarKind, u16)> = lay.bars.iter().filter(|b| b.layer == layer).map(|b| (b.kind, b.lane)).collect();
                        let touching = lay
                            .bars
                            .iter()
                            .filter(|b| b.layer != layer && mine.contains(&(b.kind, b.lane)))
                            .filter_map(|b| comp_l(b.layer))
                            .find(|o| !o.switches.locked && if out { o.in_point == at } else { o.out_point == at })
                            .map(|o| o.id.0);
                        let (mode, layers) = if mods.command {
                            (EdgeMode::Stretch, layers)
                        } else if tool == Tool::Roll && !mods.alt && touching.is_some() {
                            // Only the Rolling Edit tool rolls; a plain edge drag trims.
                            (EdgeMode::Roll, if out { vec![layer.0] } else { touching.into_iter().collect() })
                        } else {
                            (EdgeMode::Trim, layers)
                        };
                        // Left out of snapping: everything that moves with this edge (linked parts,
                        // a roll's other side).
                        let mut skip = if mods.alt { layers.clone() } else { linked(&comp, &layers) };
                        if mode == EdgeMode::Roll {
                            let other: Vec<u64> = comp.layers.iter().filter(|o| o.in_point == at || o.out_point == at).map(|o| o.id.0).collect();
                            skip.extend(linked(&comp, &other));
                        }
                        Some(Drag::Trim {
                            mode,
                            out,
                            anchor_x: pos.x,
                            edge: at.seconds(),
                            applied: 0.0,
                            layers,
                            skip,
                            unlinked: mods.alt,
                            key: merge_key("trim"),
                        })
                    }
                    Part::FadeIn | Part::FadeOut => {
                        let cur = l.and_then(|l| l.clip.as_ref()).and_then(|m| if part == Part::FadeOut { m.fade_out } else { m.fade_in });
                        let has = cur.is_some();
                        // Video bar: both (Ctrl: picture only); audio bar: sound only for a new fade.
                        let (video, audio) = match (kind, mods.command) {
                            (BarKind::Video, true) => (Some(true), Some(false)),
                            (BarKind::Audio, _) if !has => (Some(false), Some(true)),
                            _ => (None, None),
                        };
                        let len0 = cur.map(|f| f.len.seconds()).unwrap_or(0.0);
                        Some(Drag::Fade { out: part == Part::FadeOut, layer: layer.0, anchor_x: pos.x, len0, video, audio, key: merge_key("fade"), last: None })
                    }
                    Part::Level => Some(Drag::Gain { layer: layer.0, key: merge_key("gain"), last: None, at: tm.t(pos.x) }),
                    // One undo step per drag, as far as the clips allow.
                    Part::Transition => l.and_then(|l| {
                        let (prev, ov) = transition_any(&comp, l)?;
                        Some(Drag::Transition {
                            layer: layer.0,
                            anchor_x: pos.x,
                            len0: ov.seconds(),
                            max: transition_max(&comp, prev, l),
                            key: merge_key("transition"),
                            last: None,
                            clamped: false,
                        })
                    }),
                }
            }
            // Ctrl-drag from empty track space draws a selection box (Shift adds to
            // the selection); a plain drag scrubs.
            Some(Hit::Empty { .. }) if mods.command => {
                Some(Drag::Marquee { origin: pos, base: if mods.shift { sel.iter().map(|l| l.0).collect() } else { vec![] } })
            }
            Some(Hit::Empty { .. }) => Some(Drag::Scrub),
            _ => None,
        };
        st.drag_rev = app.session.revision;
        st.drag_hist = history_mark(app);
    }
    // A change made outside the gesture (Ctrl+Z, Delete, an agent, a reload) ends
    // it: what it applied no longer matches the clips, and a further step started a second undo
    // step. Its own merged step stays the last one unless something else edited (or undid it).
    if let Some(key) = st.drag.as_ref().and_then(edit_key)
        && app.session.revision != st.drag_rev
        && app.session.history.merge_key.as_deref() != Some(key)
        && history_mark(app) != st.drag_hist
    {
        st.drag = None;
    }
    // Escape cancels the gesture (`escape_cancels`, before the shortcuts run).
    if let (Some(drag), Some(pos)) = (st.drag.clone(), ptr)
        && resp.dragged()
    {
        // Where this step snapped to (the guide line).
        let mut guide: Option<f64> = None;
        match drag {
            Drag::Move { anchor, kind, applied, lanes, layers, skip, unlinked, key } => {
                let raw = (pos.x - anchor.x) as f64 / pps;
                let mut want = raw;
                if snap_on {
                    // Snap whichever dragged edge lands closest to a candidate.
                    let c = cands(&skip, f64::INFINITY);
                    // (the move, where the edge lands).
                    let mut best: Option<(f64, f64)> = None;
                    for l in comp.layers.iter().filter(|l| layers.contains(&l.id.0)) {
                        for e in [l.in_point.seconds(), l.out_point.seconds()] {
                            let e0 = e - applied;
                            let s = snap_time(&c, e0 + raw, tol);
                            if s != e0 + raw && best.is_none_or(|b| (s - e0 - raw).abs() < (b.0 - raw).abs()) {
                                best = Some((s - e0, s));
                            }
                        }
                    }
                    want = best.map_or(raw, |b| b.0);
                    guide = best.map(|b| b.1);
                }
                let want = fr.snap_nearest(Tick::from_seconds_f64(want)).seconds();
                let lane_want = match (lane_at(&rows_s, kind, anchor.y), lane_at(&rows_s, kind, pos.y)) {
                    (Some(a), Some(b)) if kind != BarKind::Fx => {
                        // Video lanes are drawn top-down from the highest: moving down is −1.
                        b as i64 - a as i64
                    }
                    _ => 0,
                };
                let step = want - applied;
                let lane_step = lane_want - lanes;
                if step.abs() > 1e-9 || lane_step != 0 {
                    // A joined clip's picture and sound change tracks together (V2 ↔ A2).
                    let (dv, da) = (lane_step, lane_step);
                    let mut r = app
                        .session
                        .execute("clip.move", json!({"layers": layers, "delta": step, "lanes": dv, "audioLanes": da, "unlinked": unlinked, "merge": key}));
                    // A refused track change (onto a locked track) still lets
                    // the clips follow the pointer in time.
                    if let Err(e) = &r
                        && lane_step != 0
                        && step.abs() > 1e-9
                    {
                        app.ui.status = e.to_string();
                        r = app
                            .session
                            .execute("clip.move", json!({"layers": layers, "delta": step, "lanes": 0, "audioLanes": 0, "unlinked": unlinked, "merge": key}));
                    }
                    match r {
                        Ok(v) => {
                            let got = v["delta"].as_f64().unwrap_or(step);
                            // The track change the move really made (it stops at the
                            // first or last track for the whole selection).
                            let got_lanes = v[if kind == BarKind::Audio { "audioLanes" } else { "lanes" }].as_i64().unwrap_or(lane_step);
                            // A caption clip in the drag keeps the selection on its lanes.
                            if v.get("note").is_some() {
                                app.ui.status = crate::i18n::tr("Captions stay on their lane").to_string();
                            }
                            st.drag = Some(Drag::Move { anchor, kind, applied: applied + got, lanes: lanes + got_lanes, layers, skip, unlinked, key });
                        }
                        Err(e) => app.ui.status = e.to_string(),
                    }
                }
            }
            Drag::Trim { mode, out, anchor_x, edge, applied, layers, skip, unlinked, key } => {
                let raw = edge + (pos.x - anchor_x) as f64 / pps;
                // Not onto what moves with a rippled edge (`ripple_movers`).
                let target = if snap_on {
                    let ripples = edit.ripple != RippleMode::Off && (mode == EdgeMode::Trim || (mode == EdgeMode::Stretch && out));
                    let (mut sk, from) = if ripples { ripple_movers(&comp, &skip, edit.ripple == RippleMode::All) } else { (vec![], f64::INFINITY) };
                    sk.extend(skip.iter().copied());
                    let snapped = snap_time(&captions::lane::with_words(app, &ctx, &comp, &layers, cands(&sk, from)), raw, tol); // And to caption words
                    guide = (snapped != raw).then_some(snapped);
                    snapped
                } else {
                    raw
                };
                let want = fr.snap_nearest(Tick::from_seconds_f64(target - edge)).seconds();
                let step = want - applied;
                if step.abs() > 1e-9 {
                    let edge_s = if out { "out" } else { "in" };
                    let (cmd, params) = match mode {
                        EdgeMode::Trim => ("clip.trim", json!({"layers": layers, "edge": edge_s, "delta": step, "unlinked": unlinked, "merge": key})),
                        EdgeMode::Stretch => ("clip.stretch", json!({"layers": layers, "edge": edge_s, "delta": step, "merge": key})),
                        EdgeMode::Roll => ("clip.roll", json!({"layers": layers, "delta": step, "merge": key})),
                    };
                    match app.session.execute(cmd, params) {
                        Ok(v) => {
                            let got = v["delta"].as_f64().unwrap_or(0.0);
                            st.drag = Some(Drag::Trim { mode, out, anchor_x, edge, applied: applied + got, layers, skip, unlinked, key });
                        }
                        Err(e) => app.ui.status = e.to_string(),
                    }
                }
            }
            Drag::Slip { anchor_x, applied, layers, key } => {
                let want = fr.snap_nearest(Tick::from_seconds_f64((pos.x - anchor_x) as f64 / pps)).seconds();
                let step = want - applied;
                if step.abs() > 1e-9 {
                    // What the slip really did (it stops where the source runs out).
                    // `clip.slip`: linked parts by one amount, none while one is locked.
                    let got = match app.session.execute("clip.slip", json!({"layers": layers, "delta": step, "merge": key})) {
                        Ok(v) => v["delta"].as_f64().unwrap_or(0.0),
                        Err(e) => {
                            app.ui.status = e.to_string();
                            0.0
                        }
                    };
                    st.drag = Some(Drag::Slip { anchor_x, applied: applied + got, layers, key });
                }
            }
            // Whole frames, as far as the neighbours' sources allow.
            Drag::Slide { anchor_x, applied, layers, key } => {
                let want = fr.snap_nearest(Tick::from_seconds_f64((pos.x - anchor_x) as f64 / pps)).seconds();
                let step = want - applied;
                if step.abs() > 1e-9 {
                    let got = match app.session.execute("clip.slide", json!({"layers": layers, "delta": step, "merge": key})) {
                        Ok(v) => v["delta"].as_f64().unwrap_or(0.0),
                        Err(e) => {
                            app.ui.status = e.to_string();
                            0.0
                        }
                    };
                    st.drag = Some(Drag::Slide { anchor_x, applied: applied + got, layers, key });
                }
            }
            Drag::Fade { out, layer, anchor_x, len0, video, audio, key, last } => {
                let d = (pos.x - anchor_x) as f64 / pps;
                let len = if out { len0 - d } else { len0 + d }.max(0.0);
                if comp_l(LayerId(layer)).is_some() && last != Some(len) {
                    st.drag = Some(Drag::Fade { out, layer, anchor_x, len0, video, audio, key: key.clone(), last: Some(len) });
                    let mut p = json!({"layers": [layer], "edge": if out { "out" } else { "in" }, "length": len, "unlinked": true, "merge": key});
                    if let Some(v) = video {
                        p["video"] = json!(v);
                    }
                    if let Some(a) = audio {
                        p["audio"] = json!(a);
                    }
                    if let Err(e) = app.session.execute("clip.fade", p) {
                        app.ui.status = e.to_string();
                    }
                }
            }
            // The clip's in point follows the pointer: left lengthens the overlap.
            Drag::Transition { layer, anchor_x, len0, max, key, last, clamped: _ } => {
                let (len, cut) = transition_want(len0, pos.x - anchor_x, pps, comp.frame_duration().seconds().max(1e-9), max);
                let mut next = Drag::Transition { layer, anchor_x, len0, max, key: key.clone(), last, clamped: cut };
                if last != Some(len) && comp_l(LayerId(layer)).is_some() {
                    match app.session.execute("clip.transition", json!({"layer": layer, "length": len, "merge": key})) {
                        Ok(_) => {
                            if let Drag::Transition { last, .. } = &mut next {
                                *last = Some(len);
                            }
                        }
                        Err(e) => app.ui.status = e.to_string(),
                    }
                }
                st.drag = Some(next);
            }
            Drag::Gain { layer, key, last, at } => {
                if let Some((r, _)) = hits.iter().find(|(_, b)| b.layer.0 == layer && b.kind == BarKind::Audio) {
                    let db = frac_level((r.max.y - pos.y) / r.height().max(1.0));
                    let db = if mods.shift { (db * 10.0).round() / 10.0 } else { db.round() };
                    if last != Some(db) {
                        st.drag = Some(Drag::Gain { layer, key: key.clone(), last: Some(db), at });
                        // Hollistic: with volume points, by the change where the line was grabbed (they move along).
                        let keyed = comp_l(LayerId(layer)).filter(|l| !level_keys::hand_keys(l).is_empty());
                        let gain = match keyed.and_then(|l| level_keys::db_at(l, at)) {
                            Some(cur) => json!({"layers": [layer], "delta": db - cur, "unlinked": true, "merge": key}),
                            None => json!({"layers": [layer], "db": db, "unlinked": true, "merge": key}),
                        };
                        if let Err(e) = app.session.execute("clip.gain", gain) {
                            app.ui.status = e.to_string();
                        }
                    }
                    resp.clone().on_hover_text_at_pointer(format!("{db:+.1} dB"));
                }
            }
            Drag::Scrub => {
                app.session.set_time(scrub_to(pos.x));
                app.stop();
            }
            Drag::Marquee { origin, base } => {
                let r = Rect::from_two_pos(origin, pos);
                let mut ids = base.clone();
                for (_, b) in hits.iter().filter(|(br, _)| br.intersects(r)) {
                    if !ids.contains(&b.layer.0) && comp_l(b.layer).is_some_and(|l| !l.switches.locked) {
                        ids.push(b.layer.0);
                    }
                }
                let now: Vec<u64> = sel.iter().map(|l| l.0).collect();
                if ids != now {
                    actions.push(("layer.select".into(), json!({"layers": ids})));
                }
                let mp = p.with_clip_rect(lanes_rect);
                mp.rect_filled(r, 0.0, t.accent.gamma_multiply(0.15));
                mp.rect_stroke(r, 0.0, Stroke::new(1.0, t.accent), StrokeKind::Inside);
            }
        }
        // A 1 px accent line through the ruler and the lanes at the time the drag
        // snapped to, and what the gesture has done so far next to the pointer.
        if let Some(g) = guide {
            let gx = tm.x(g);
            let band = Rect::from_min_max(pos2(gx - 0.5, ruler.min.y), pos2(gx + 0.5, area.max.y));
            p.with_clip_rect(Rect::from_min_max(pos2(lanes_x0, ruler.min.y), pos2(rect.max.x, area.max.y))).rect_filled(band, 0.0, t.accent);
            app.auto.add("edit.snapGuide", band, "Snap guide");
        }
        if let Some(d) = st.drag.as_ref()
            && let Some(text) = app.session.active_comp().and_then(|c| drag_readout(&app.session, c, d))
        {
            paint_readout(&ctx, &mut app.auto, &t, pos, &text);
        }
    }
    // The gesture's own steps (see the check above).
    if st.drag.as_ref().is_some_and(|d| edit_key(d).is_some()) {
        st.drag_rev = app.session.revision;
        st.drag_hist = history_mark(app);
    }
    // A scrub or a clip drag held near (or past) either end of the lanes scrolls time.
    // Not a slip, slide or fade (the view kept scrolling under them, so the slip,
    // slide or fade went on while the pointer stood still).
    let lanes_drag = resp.dragged()
        && st
            .drag
            .as_ref()
            .is_some_and(|d| !matches!(d, Drag::Gain { .. } | Drag::Slip { .. } | Drag::Slide { .. } | Drag::Fade { .. } | Drag::Transition { .. }));
    if (lanes_drag || ruler_scrub)
        && app.ui.timeline.pps.is_some()
        && let Some(pos) = ptr
    {
        let v = edge_scroll(pos.x, tm.x0, lanes_x1, pps);
        if v != 0.0 {
            let dt = ctx.input(|i| i.stable_dt).min(0.1) as f64;
            let old = app.ui.timeline.start;
            // No further than the time scroll bar goes (it pulls the view back, see below): the
            // anchor would move with a scroll that didn't happen.
            let end = (comp.duration.seconds() * pps - (lanes_x1 - tm.x0) as f64 + 24.0).max(0.0) / pps;
            let new = (old + v * dt).clamp(0.0, end);
            if new != old {
                app.ui.timeline.start = new;
                if let Some(d) = st.drag.as_mut() {
                    shift_anchor(d, -((new - old) * pps) as f32);
                }
            }
            ctx.request_repaint();
        }
    }
    // A clip move or a selection box held near the top or bottom edge of the lanes scrolls
    // the tracks (the gesture's anchor moves with them, so the clips keep following the pointer).
    if resp.dragged()
        && matches!(st.drag, Some(Drag::Move { .. } | Drag::Marquee { .. }))
        && content_h > area.height()
        && let Some(pos) = ptr
    {
        let v = v_edge_scroll(pos.y, area.min.y, area.max.y);
        if v != 0.0 {
            let dt = ctx.input(|i| i.stable_dt).min(0.1);
            let new = (st.scroll + v * dt).clamp(0.0, (content_h - area.height()).max(0.0));
            if new != st.scroll {
                if let Some(d) = st.drag.as_mut() {
                    shift_anchor_y(d, st.scroll - new);
                }
                st.scroll = new;
            }
            ctx.request_repaint();
        }
    }
    if resp.drag_stopped() {
        // The drop step, shared with a gesture whose sequence was switched away.
        if let Some(d) = st.drag.clone() {
            // A drag that ended under half a frame from its start still moves a frame.
            if let Some(px) = ctx.input(|i| i.pointer.latest_pos()).map(|p| p.x) {
                let c = match &d {
                    Drag::Move { skip, .. } if snap_on => cands(skip, f64::INFINITY),
                    _ => vec![],
                };
                let min_px = f64::from(ctx.options(|o| o.input_options.max_click_dist));
                gesture::nudge_unmoved_drag(app, &comp, &d, px, pps, fr.frame_duration().seconds(), &c, tol, min_px);
            }
            drop_step(app, &d, None);
        }
        st.drag = None;
        end_merge = true;
    }
    // Clicks: select (Ctrl toggles, Shift adds); empty space deselects and moves the playhead.
    if resp.clicked()
        && let Some(pos) = resp.interact_pointer_pos()
    {
        // A click on a layer marker's tab also puts the playhead on it.
        if let Some((_, _, at)) = bar_marker_at(pos) {
            super::markers_ui::jump_to(app, at.seconds());
        }
        match hit_at(pos) {
            // The Razor splits the clip (and its linked parts) at the pointer's time,
            // Shift: every clip on every track at that time. One `clip.split`, one undo step.
            Some(Hit::Clip { layer, .. }) if razor => {
                let at = razor_time(pos.x);
                let layers: Vec<u64> = if mods.shift { vec![] } else { linked(&comp, &[layer.0]) };
                actions.push(("clip.split".into(), json!({"layers": layers, "time": at})));
            }
            // Track Select Forward (Shift: the clip's own tracks only).
            Some(Hit::Clip { layer, .. }) if tool == Tool::TrackForward => {
                st.gap = None;
                let layers: Vec<u64> = tools::clips_from(&comp, lay, layer, mods.shift).iter().map(|l| l.0).collect();
                actions.push(("layer.select".into(), json!({"layers": layers, "clean": true})));
            }
            // Hollistic: a click on the volume line selects the clip and adds a volume point there.
            Some(Hit::Clip { layer, kind: BarKind::Audio, part: Part::Level }) if !mods.command && !mods.shift => {
                st.gap = None;
                actions.push(("layer.select".into(), json!({"layers": [layer.0], "clean": true})));
                if let Some(add) = comp_l(layer).and_then(|l| level_keys::add_action(&comp, l, tm.t(pos.x))) {
                    level_keys::note_added(&ctx, layer.0, tm.t(pos.x));
                    actions.push(add);
                }
            }
            Some(Hit::Clip { layer, .. }) => {
                st.gap = None;
                // (`clean`: no property, key or vertex stays selected, so Delete removes the clip)
                let p = if mods.command {
                    json!({"layers": [layer.0], "toggle": true, "clean": true})
                } else if mods.shift {
                    json!({"layers": [layer.0], "add": true, "clean": true})
                } else {
                    json!({"layers": [layer.0], "clean": true})
                };
                actions.push(("layer.select".into(), p));
            }
            Some(Hit::Empty { kind, lane, time: tt }) => {
                actions.push(("layer.select".into(), json!({"layers": []})));
                // A click in a gap between clips selects it (Delete closes it).
                st.gap = (kind != BarKind::Fx && gap_at(&comp, lay, kind, lane, Tick::from_seconds_f64(tt)).is_some()).then_some((kind, lane, tt));
                app.session.set_time(scrub_to(pos.x));
                app.stop();
            }
            _ => {}
        }
    }
    if resp.double_clicked()
        && let Some(pos) = resp.interact_pointer_pos()
        && let Some(Hit::Clip { layer, .. }) = hit_at(pos)
        && let Some(l) = comp_l(layer)
    {
        // A double-click on the name label renames the clip (`edit.clip.<layer>.name`).
        let on_name = ["name", "name.audio"].iter().any(|k| {
            app.auto
                .find(&format!("edit.clip.{}.{k}", l.id.0))
                .is_some_and(|e| Rect::from_min_size(pos2(e.rect[0], e.rect[1]), vec2(e.rect[2], e.rect[3])).contains(pos))
        });
        match &l.source {
            _ if on_name => st.clip_rename = Some((l.id, l.name.clone())),
            _ if l.caption.is_some() => captions::lane::open_transcript(app, &ctx, l.id), // The caption in the Transcript tab
            // With a paint or Roto Brush tool, the clip opens in the Layer panel, where they work.
            _ if (app.ui.tool.paint_kind().is_some() || app.ui.tool.roto_kind(false).is_some()) && l.clip.as_ref().is_some_and(|c| c.video.is_some()) => {
                actions.push(("layer.openLayer".into(), json!({"layer": l.id.0})))
            }
            LayerSource::Comp { item } => actions.push(("comp.open".into(), json!({"comp": item.0}))),
            // A Title clip: edit its text (the click's focus must not end it)
            LayerSource::Text => {
                crate::panels::viewer_text::note_edit_started(&ctx);
                actions.push(("text.edit".into(), json!({"layer": l.id.0})))
            }
            _ => actions.push(("window.panel".into(), json!({"panel": "EffectControls"}))),
        }
    }
    if resp.secondary_clicked()
        && let Some(pos) = resp.interact_pointer_pos()
    {
        let h = hit_at(pos);
        if let Some(Hit::Clip { layer, .. }) = h
            && !sel.contains(&layer)
        {
            actions.push(("layer.select".into(), json!({"layers": [layer.0]})));
        }
        st.menu = h;
        st.marker_menu = bar_marker_at(pos).map(|(l, i, _)| (l, i));
    }
    let menu_hit = st.menu;
    let marker_menu = st.marker_menu;
    captions::lane::keep_for_menu(app, &ctx); // The caption clip menu's words
    resp.context_menu(|ui| {
        ui.set_min_width(220.0);
        crate::widgets::menu_scroll(ui, false, |ui| {
            // A menu taller than the window scrolls
            // A layer marker's tab on a clip bar: its Colour (label) first.
            if let Some((ml, mi)) = marker_menu {
                marker_colour_menu(ui, app, &comp, ml, mi, &mut actions);
                ui.separator();
            }
            match menu_hit {
                Some(Hit::Clip { layer, kind, part }) => clip_menu(ui, app, &comp, layer, kind, part, &mut actions),
                // A caption lane's empty space has its own caption rows.
                Some(Hit::Empty { kind: BarKind::Video, lane, time: tt }) if captions::lane::is_caption_lane(&comp, lane) => {
                    captions::lane::empty_menu(ui, &comp, cid.0, lane, tt, &mut actions); // Add Caption Here
                }
                Some(Hit::Empty { kind, lane, time: tt }) => {
                    // New at the pointer's time and track (the FX lane takes the track-less ones).
                    if kind != BarKind::Audio {
                        // On an empty track New ▸ Solid spans the clips (a background).
                        let empty = kind == BarKind::Video && !lay.bars.iter().any(|b| b.kind == BarKind::Video && b.lane == lane);
                        new_menu(ui, kind, lane, tt, empty, &mut actions);
                        ui.separator();
                    }
                    if kind != BarKind::Fx && ui.button(crate::i18n::tr("Close Gap")).clicked() {
                        actions.push(("clip.closeGap".into(), json!({"lane": lane, "audio": kind == BarKind::Audio, "time": tt})));
                        ui.close();
                    }
                    if kind == BarKind::Video {
                        seq_extras::fill_gap_rows(ui, app, &comp, lane, tt, &mut actions);
                    }
                    // A2.
                    if ui.button(crate::i18n::tr("Close All Gaps")).clicked() {
                        actions.push(("clip.closeGaps".into(), json!({})));
                        ui.close();
                    }
                    if kind != BarKind::Fx {
                        let has = !app.session.state.clipboard.is_empty() && !app.session.state.clip_is_keys;
                        let at = json!({"lane": lane, "audio": kind == BarKind::Audio});
                        // With their keys (`key_hint`).
                        if ui.add_enabled(has, hinted(app, "Paste at Playhead", "clip.paste")).clicked() {
                            actions.push(("clip.paste".into(), at.clone()));
                            ui.close();
                        }
                        if ui.add_enabled(has, hinted(app, "Paste Insert at Playhead", "clip.pasteInsert")).clicked() {
                            actions.push(("clip.pasteInsert".into(), at));
                            ui.close();
                        }
                    }
                    if ui.button(crate::i18n::tr("Select Clips After Playhead")).clicked() {
                        actions.push(("tracks.selectAll".into(), json!({"all": true, "from": "playhead"})));
                        ui.close();
                    }
                    if ui.add(hinted(app, "Split All Clips at Playhead", "clip.split")).clicked() {
                        actions.push(("layer.select".into(), json!({"layers": []})));
                        actions.push(("clip.split".into(), json!({})));
                        ui.close();
                    }
                    if ui.button(crate::i18n::tr("Tidy Tracks")).clicked() {
                        actions.push(("sequence.tidy".into(), json!({})));
                        ui.close();
                    }
                    // Opens Composition Settings on the Sequence tab.
                    if ui.button(crate::i18n::tr("Sequence Settings…")).clicked() {
                        actions.push(("comp.settings".into(), json!({"section": "sequence"})));
                        ui.close();
                    }
                }
                _ => {
                    ui.close();
                }
            }
        }); // menu_scroll
    });
    menus::flush_auto(app, &ctx); // Hollistic: the clip-action rows' automation ids

    // Wheel: scroll the tracks; Shift (or a sideways wheel) scrolls time; Ctrl or Alt zooms at the pointer.
    if let Some(pos) = ctx.input(|i| i.pointer.hover_pos())
        && area.contains(pos)
        && ui.rect_contains_pointer(area)
    {
        let (d, zoom) = ctx.input(|i| (i.smooth_scroll_delta, i.zoom_delta()));
        // Alt+wheel zooms like Ctrl+wheel.
        if (zoom - 1.0).abs() > 1e-3 || ((mods.command || mods.alt) && d.y != 0.0) {
            let k = if (zoom - 1.0).abs() > 1e-3 { zoom as f64 } else { (1.0 + d.y as f64 * 0.003).clamp(0.5, 2.0) };
            let at = tm.t(pos.x);
            let npps = (pps * k).clamp(fit, 4000.0f64.max(fit));
            if npps <= fit * 1.0001 {
                app.ui.timeline.pps = None;
                app.ui.timeline.start = 0.0;
            } else {
                app.ui.timeline.pps = Some(npps);
                app.ui.timeline.start = (at - (pos.x - tm.x0) as f64 / npps).max(0.0);
            }
        } else if d.x != 0.0 || (mods.shift && d.y != 0.0) || (d.y != 0.0 && content_h <= area.height()) {
            // With no tracks to scroll, the plain wheel scrolls time.
            let dx = if d.x != 0.0 { d.x } else { d.y };
            if app.ui.timeline.pps.is_some() {
                app.ui.timeline.start = (app.ui.timeline.start - dx as f64 / pps).clamp(0.0, comp.duration.seconds());
            }
        } else if d.y != 0.0 {
            st.scroll = (st.scroll - d.y).clamp(0.0, (content_h - area.height()).max(0.0));
        }
    }

    // Scroll bars: time along the bottom (from the start of the sequence to its end), the
    // tracks on the right while they overflow.
    p.rect_filled(Rect::from_min_max(pos2(rect.min.x, area.max.y), rect.max), 0.0, t.panel_bg);
    let hbar = Rect::from_min_max(pos2(lanes_x0, area.max.y + 1.0), pos2(lanes_x1, rect.max.y - 1.0));
    let span_px = (lanes_x1 - tm.x0) as f64;
    let hmax = (comp.duration.seconds() * pps - span_px + 24.0).max(0.0) as f32;
    let hs = widgets::scroll_bar(ui, &mut app.auto, "edit.timeline.hscroll", hbar, (app.ui.timeline.start * pps) as f32, hmax, &t);
    if app.ui.timeline.pps.is_some() && (hs as f64 - app.ui.timeline.start * pps).abs() > 0.5 {
        app.ui.timeline.start = hs as f64 / pps;
    }
    let overflow = content_h - area.height();
    if overflow > 0.0 {
        let vbar = Rect::from_min_max(pos2(rect.max.x - SCROLL_W + 1.0, area.min.y), pos2(rect.max.x - 1.0, area.max.y));
        st.scroll = widgets::scroll_bar(ui, &mut app.auto, "edit.timeline.vscroll", vbar, st.scroll, overflow, &t);
    }
    // The view follows a playhead that moved off screen (playback, Home / End, a typed
    // time, the Layer view), unless this panel's pointer is moving it.
    let moved = st.last_time.is_some_and(|l| l != time);
    st.last_time = Some(time);
    let pointer_here = st.drag.is_some() || ruler_scrub || resp.is_pointer_button_down_on();
    if moved
        && !pointer_here
        && app.ui.timeline.pps.is_some()
        && let Some(s) = follow_start(time.seconds(), app.ui.timeline.start, span_px / pps, comp.duration.seconds(), super::edit_shuttle::rate(app, &ctx))
    {
        app.ui.timeline.start = s;
        ctx.request_repaint();
    }

    // An effect dragged from Effects & Presets onto a clip is applied to it.
    if let Some(payload) = egui::DragAndDrop::payload::<super::DragPayload>(&ctx)
        && let super::DragPayload::Effect(effect) = payload.as_ref()
        && let Some(pos) = ctx.input(|i| i.pointer.hover_pos()).filter(|p| lanes_rect.contains(*p))
    {
        let target = match hit_at(pos) {
            Some(Hit::Clip { layer, .. }) => Some(layer),
            _ => None,
        };
        for (r, _) in hits.iter().filter(|(_, b)| Some(b.layer) == target) {
            p.with_clip_rect(lanes_rect).rect_stroke(*r, 3.0, Stroke::new(2.0, t.accent), StrokeKind::Inside);
        }
        if ctx.input(|i| i.pointer.any_released()) {
            if let Some(l) = target {
                actions.push(("effect.apply".into(), json!({"effect": effect, "layers": [l.0]})));
            } else if let Some(Hit::Empty { kind: BarKind::Video | BarKind::Fx, time, .. }) = hit_at(pos) {
                // Adjustment clips — dropped on empty picture-track space: an adjustment layer there
                // (above the clips at that time) with the effect, so it changes everything below.
                actions.push(("clip.addAdjustment".into(), json!({"time": time, "effect": effect, "starter": true})));
            }
            egui::DragAndDrop::clear_payload(&ctx);
        }
    }
    transition_drop::transition_drop(app, &ctx, &p, &comp, &hits, lanes_rect, t.accent, &mut actions);
    // ---- drops from the Project panel and the Media Browser
    if let Some(payload) = egui::DragAndDrop::payload::<super::DragPayload>(&ctx)
        && matches!(*payload, super::DragPayload::Item(_) | super::DragPayload::Files(_))
        && let Some(pos) = ctx.input(|i| i.pointer.hover_pos()).filter(|p| lanes_rect.contains(*p))
    {
        let target = drop_target_in(&drop_rows, &tm, pos, fr);
        let released = ctx.input(|i| i.pointer.any_released());
        // An item Alt-dropped on a clip replaces its source (Replace Clip).
        let replace = match (payload.as_ref(), hit_at(pos)) {
            (super::DragPayload::Item(item), Some(Hit::Clip { layer, kind, .. })) if mods.alt && kind != BarKind::Fx => Some((*item, layer)),
            _ => None,
        };
        if let Some((item, layer)) = replace {
            for (r, _) in hits.iter().filter(|(_, b)| b.layer == layer) {
                p.with_clip_rect(lanes_rect).rect_stroke(*r, 3.0, Stroke::new(2.0, t.accent), StrokeKind::Inside);
            }
            p.text(pos + vec2(12.0, -14.0), Align2::LEFT_BOTTOM, crate::i18n::tr("Replace Clip"), Tokens::ui(11.0), Color32::WHITE);
            if released {
                actions.push(("clip.replace".into(), json!({"layers": [layer.0], "item": item})));
            }
        } else if let Some((kind, lane, tt)) = target {
            let x = tm.x(tt);
            // The ghost spans the item's real length at this zoom (80 px for files
            // that are not imported yet) and is red over a locked track.
            let ghost_w = match payload.as_ref() {
                super::DragPayload::Item(item) => (super::edit_viewer::item_span(app, &comp, *item).seconds() * pps) as f32,
                _ => 80.0,
            }
            .max(4.0);
            let locked = edit.tracks(kind == BarKind::Audio).get(lane as usize).is_some_and(|tr| tr.locked);
            let col = if locked { t.danger } else { t.accent };
            let gp = p.with_clip_rect(lanes_rect);
            let ghost = if let Some(r) = row_of(&rows_s, kind, lane, 0) {
                Rect::from_min_max(pos2(x, r.y0), pos2(x + ghost_w, r.y0 + r.h))
            } else if let Some(last) = rows_s.last() {
                // A track that doesn't exist yet (the drop made it): outlined under the last one.
                // The first audio track goes below the divider, not under the last video track.
                let y0 = if kind == BarKind::Audio && last.kind != BarKind::Audio { divider_y + DIVIDER_H } else { last.y0 + last.h };
                Rect::from_min_max(pos2(x, y0), pos2(x + ghost_w, y0 + last.h.min(30.0)))
            } else {
                Rect::NOTHING
            };
            if ghost.is_positive() {
                gp.rect_filled(ghost, 2.0, col.gamma_multiply(if locked { 0.3 } else { 0.12 }));
                gp.rect_stroke(ghost, 2.0, Stroke::new(2.0, col), StrokeKind::Inside);
                app.auto.add(if locked { "edit.dropGhost.locked" } else { "edit.dropGhost" }, ghost, "Drop ghost");
            }
            p.line_segment([pos2(x, area.min.y), pos2(x, area.max.y)], Stroke::new(1.0, t.accent));
            let mode = drop_mode(&edit, mods);
            p.text(
                pos2(x + 4.0, area.min.y + 4.0),
                Align2::LEFT_TOP,
                format!("{} · {}", super::timecode(&app.session, &comp, Tick::from_seconds_f64(tt)), mode),
                Tokens::ui(11.0),
                Color32::WHITE,
            );
            if released {
                match payload.as_ref() {
                    super::DragPayload::Item(id) => {
                        // A dragged selection lands whole.
                        if let Some((cmd, p)) = drop_items_action(app, &comp, *id, kind, lane, tt, mode) {
                            actions.push((cmd.into(), p));
                        }
                    }
                    super::DragPayload::Files(paths) => import_and_add(app, &ctx, paths, kind, lane, tt, mode),
                    _ => {}
                }
            }
        }
        if released {
            egui::DragAndDrop::clear_payload(&ctx);
        }
    }

    // A sequence with no clips says what to do (drawn last, over the empty rows).
    if comp.layers.is_empty() && lanes_rect.width() > 340.0 && lanes_rect.height() > 100.0 {
        empty_hint(app, ui, &t, lanes_rect, &mut actions);
    }
    note_gesture(&ctx, cid.0, &st);
    ctx.data_mut(|d| d.insert_temp(state_id(cid.0), st));
    if end_merge {
        app.session.history.merge_key = None;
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

/// Every frame: open Project Setup right after File ▸ New Project made an empty project (unless
/// turned off), and draw it while open.
pub fn frame(app: &mut EffectcraftApp, ctx: &egui::Context) {
    escape_cancels(app, ctx);
    end_left_gesture(app, ctx);
    reset_tool_outside_edit(app, ctx);
    migrate_setup_memory(app, ctx);
    resolve_pending_adds(app, ctx);
    resolve_pending_drop(app, ctx);
    // J / K / L shuttle.
    super::edit_shuttle::tick(app, ctx);
    // The Editing workspace for a new sequence; the Export dialog.
    open_editing_for_new_sequence(app, ctx);
    export_dialog(app, ctx);
    // The Track Settings form.
    super::seq_settings_ui::track_dialog(app, ctx);
    caption_delete_dialog(app, ctx);
    transition_fit::dialog(app, ctx);
    speaker_cut::dialog(app, ctx);
    let n = app.session.journal.len();
    let fresh = effectcraft_engine::commands::my_assets::only_my_assets(&app.session.project)
        && app.session.journal.last().is_some_and(|(c, _)| c == "file.newProject");
    let seen: Option<usize> = ctx.data(|d| d.get_temp(setup_seen_id()));
    if fresh && seen != Some(n) && app.dialog.is_none() {
        ctx.data_mut(|d| d.insert_temp(setup_seen_id(), n));
        // Settings ▸ Editing ▸ Show Project Setup for New Projects.
        if app.session.prefs.editing.show_setup_for_new {
            open_setup(ctx);
        }
    }
    let list_open = crate::widgets::any_menu_open(ctx); // Escape on an open list closes only the list
    let Some(mut draft) = ctx.data(|d| d.get_temp::<SetupDraft>(setup_id())) else {
        ctx.data_mut(|d| d.remove::<bool>(setup_empty_id()));
        return;
    };
    // Shown over an empty project, it closes (as Cancel) once the project gets content
    // some other way (an import, a composition made by a command or an agent, a project opened):
    // left up, the modal covered the window.
    let empty = effectcraft_engine::commands::my_assets::only_my_assets(&app.session.project); // Hollistic: a new project's My Assets folder
    let shown_empty = ctx.data_mut(|d| *d.get_temp_mut_or_insert_with(setup_empty_id(), || empty));
    if shown_empty && !empty {
        ctx.data_mut(|d| {
            d.remove::<SetupDraft>(setup_id());
            d.remove::<bool>(setup_empty_id());
        });
        return;
    }
    let t = app.tokens;
    let mut done: Option<bool> = None;
    // The editing defaults come from Settings ▸ Editing, and so does the checkbox.
    if !draft.seeded {
        draft.seed(&app.session.prefs.editing);
    }
    let show_before = app.session.prefs.editing.show_setup_for_new;
    let mut show = show_before;
    super::dialogs::modal(ctx, "Project Setup", vec2(460.0, 520.0), &t, |ui| {
        ui.label(egui::RichText::new(crate::i18n::tr("A new project starts with a sequence: tracks and clips like Vegas or Filmora.")).color(t.text_dim));
        ui.add_space(8.0);
        egui::Grid::new("edit-setup-grid").num_columns(2).spacing([12.0, 8.0]).show(ui, |ui| {
            ui.label(crate::i18n::tr("Name"));
            let r = ui.add(egui::TextEdit::singleline(&mut draft.name).desired_width(240.0));
            app.auto.add("edit.setup.name", r.rect, "Name");
            ui.end_row();
            ui.label(crate::i18n::tr("Preset"));
            let cur = PRESETS.iter().position(|(_, w, h, f)| *w == draft.width && *h == draft.height && (*f - draft.fps).abs() < 1e-3);
            let shown = crate::i18n::tr(cur.map(|i| PRESETS[i].0).unwrap_or("Custom"));
            let r = craft_ui::ComboBox::from_id_salt("edit-setup-preset").selected_text(shown).width(240.0).show_ui(ui, |ui| {
                for (label, w, h, f) in PRESETS {
                    if ui.selectable_label(cur.is_some_and(|i| PRESETS[i].0 == *label), crate::i18n::tr(label)).clicked() {
                        draft.width = *w;
                        draft.height = *h;
                        draft.fps = *f;
                    }
                }
            });
            app.auto.add("edit.setup.preset", r.response.rect, "Preset");
            ui.end_row();
            ui.label(crate::i18n::tr("Size"));
            ui.horizontal(|ui| {
                ui.add(egui::DragValue::new(&mut draft.width).range(16..=16384).suffix(" px"));
                ui.label("×");
                ui.add(egui::DragValue::new(&mut draft.height).range(16..=16384).suffix(" px"));
            });
            ui.end_row();
            ui.label(crate::i18n::tr("Frame rate"));
            craft_ui::ComboBox::from_id_salt("edit-setup-fps").selected_text(format!("{} fps", draft.fps)).show_ui(ui, |ui| {
                for r in RATES {
                    ui.selectable_value(&mut draft.fps, *r, format!("{r} fps"));
                }
            });
            ui.end_row();
            ui.label(crate::i18n::tr("Starting length"));
            ui.horizontal(|ui| {
                ui.add(egui::DragValue::new(&mut draft.minutes).range(0.05..=600.0).speed(0.1).suffix(crate::i18n::tr(" min")));
                ui.label(egui::RichText::new(crate::i18n::tr("grows as you add clips")).color(t.text_faint));
            });
            ui.end_row();
            ui.label(crate::i18n::tr("Background"));
            // sRGB, as the comp stores its background (egui's button reads linear).
            let r = crate::widgets::srgb_color_button(ui, &mut draft.background);
            app.auto.add("edit.setup.background", r.rect, "Background");
            ui.end_row();
            ui.label(crate::i18n::tr("Audio sample rate"));
            craft_ui::ComboBox::from_id_salt("edit-setup-rate").selected_text(format!("{} Hz", draft.sample_rate)).show_ui(ui, |ui| {
                for r in SAMPLE_RATES {
                    ui.selectable_value(&mut draft.sample_rate, *r, format!("{r} Hz"));
                }
            });
            ui.end_row();
            // Tracks, ripple and the default transition of the new sequence.
            ui.label(crate::i18n::tr("Video tracks"));
            let r = ui.add(egui::DragValue::new(&mut draft.video_tracks).range(1..=effectcraft_engine::prefs_editing::MAX_TRACKS));
            app.auto.add("edit.setup.videoTracks", r.rect, "Video tracks");
            ui.end_row();
            ui.label(crate::i18n::tr("Audio tracks"));
            let r = ui.add(egui::DragValue::new(&mut draft.audio_tracks).range(1..=effectcraft_engine::prefs_editing::MAX_TRACKS));
            app.auto.add("edit.setup.audioTracks", r.rect, "Audio tracks");
            ui.end_row();
            ui.label(crate::i18n::tr("Ripple"));
            let shown = effectcraft_engine::prefs_editing::RIPPLE_CHOICES.iter().find(|(_, v)| *v == draft.ripple).map_or("Off", |(l, _)| *l);
            let r = craft_ui::ComboBox::from_id_salt("edit-setup-ripple").selected_text(crate::i18n::tr(shown)).show_ui(ui, |ui| {
                for (label, value) in effectcraft_engine::prefs_editing::RIPPLE_CHOICES {
                    if ui.selectable_label(draft.ripple == *value, crate::i18n::tr(label)).clicked() {
                        draft.ripple = (*value).to_string();
                    }
                }
            });
            app.auto.add("edit.setup.ripple", r.response.rect, "Ripple");
            ui.end_row();
            ui.label(crate::i18n::tr("Default transition"));
            let r = ui.add(egui::DragValue::new(&mut draft.transition_s).range(0.04..=60.0).speed(0.05).suffix(crate::i18n::tr(" s")));
            app.auto.add("edit.setup.transition", r.rect, "Default transition");
            ui.end_row();
        });
        ui.add_space(6.0);
        let r = ui.checkbox(&mut show, crate::i18n::tr("Show Project Setup for new projects"));
        app.auto.add("edit.setup.showAgain", r.rect, "Show Project Setup for new projects");
        ui.add_space(10.0);
        ui.horizontal(|ui| {
            let create = ui.add(egui::Button::new(egui::RichText::new(crate::i18n::tr("Create")).strong()).fill(t.accent).min_size(vec2(100.0, 28.0)));
            app.auto.add("edit.setup.create", create.rect, "Create");
            if create.clicked() || ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                done = Some(true);
            }
            let cancel = ui.add(egui::Button::new(crate::i18n::tr("Cancel")).min_size(vec2(90.0, 28.0)));
            app.auto.add("edit.setup.cancel", cancel.rect, "Cancel");
            if cancel.clicked() || (ui.input(|i| i.key_pressed(egui::Key::Escape)) && !list_open) {
                done = Some(false);
            }
        });
    });
    // The checkbox is a setting (`editing.showSetupForNew`), set at once.
    if show != show_before
        && let Err(e) = app.session.execute("prefs.set", json!({"key": "editing.showSetupForNew", "value": show}))
    {
        app.ui.status = e.to_string();
    }
    match done {
        None => {
            ctx.data_mut(|d| d.insert_temp(setup_id(), draft));
        }
        Some(create) => {
            ctx.data_mut(|d| d.remove::<SetupDraft>(setup_id()));
            if create {
                ctx.data_mut(|d| d.insert_persisted(setup_last_id(), draft.clone()));
                // The tracks, ripple and transition chosen here become Settings ▸ Editing.
                let changes = draft.pref_changes(&app.session.prefs.editing);
                if !changes.is_empty()
                    && let Err(e) = app.session.execute("prefs.set", json!({"values": changes}))
                {
                    app.ui.status = e.to_string();
                }
                let [r, g, b] = draft.background;
                let params = json!({
                    "name": draft.name.trim(),
                    "width": draft.width,
                    "height": draft.height,
                    "frameRate": draft.fps,
                    "duration": (draft.minutes * 60.0).max(1.0),
                    "background": [r, g, b],
                    "sampleRate": draft.sample_rate,
                    "kind": if draft.classic { "comp" } else { "sequence" },
                    "videoTracks": draft.video_tracks,
                    "audioTracks": draft.audio_tracks,
                    "ripple": draft.ripple,
                    "defaultTransition": draft.transition_s,
                });
                match crate::menus::invoke(app, ctx, "project.setup", params) {
                    Err(e) => app.ui.status = e,
                    // New Edit on the Home screen: the new project replaces it. (A prompt to save
                    // the open project first leaves Home up until it is answered.)
                    Ok(r) if r.get("dialog").is_none() => app.ui.start_screen = false,
                    Ok(_) => {}
                }
            }
        }
    }
}

/// Arc identity of the open project (tests).
#[cfg(test)]
fn project_ptr(app: &EffectcraftApp) -> usize {
    std::sync::Arc::as_ptr(&app.session.project) as usize
}
