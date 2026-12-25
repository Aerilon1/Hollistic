//! Markers and subclips in the UI: the Marker dialog's timecode
//! fields, the Markers panel's Comment column in the Editing workspace, a double-click on a ruler
//! marker's comment, Make Subclip's name prompt and Type, a dropped Project folder, the Project
//! panel's new sequence matching its first clip, the edit-point buttons, an Escape that ends a
//! rename, plain toasts and the active workspace's header tab. They draw, so they take the turn.

use effectcraft_engine::Session;
use effectcraft_engine::project::{Footage, FootageKind, ItemId};
use effectcraft_engine::time::{FrameRate, Tick};
use effectcraft_ui_egui::dock::{PanelKind, WorkspaceExt};
use effectcraft_ui_egui::{Dialog, EffectcraftApp};
use egui::{Event, Key, Modifiers, PointerButton, Pos2, Rect, pos2, vec2};
use egui_kittest::Harness;
use serde_json::json;

/// `*.wav` is sound only; anything else 10 s of 1280×720 picture at 24 fps with sound.
struct Media;
impl effectcraft_engine::Importer for Media {
    fn probe(&self, path: &str) -> Result<Footage, String> {
        let video = !path.ends_with(".wav");
        Ok(Footage {
            path: path.to_string(),
            kind: if video { FootageKind::Video } else { FootageKind::Audio },
            width: if video { 1280 } else { 0 },
            height: if video { 720 } else { 0 },
            frame_rate: FrameRate::FPS_24,
            duration: Tick::from_seconds_f64(10.0),
            has_video: video,
            has_audio: true,
            loop_count: 1,
            ..Default::default()
        })
    }
}

/// A 30 fps, 60 s master sequence (1600×1000 window), the test media importer in place.
fn harness() -> Harness<'static, EffectcraftApp> {
    harness_w(1600.0)
}

fn harness_w(width: f32) -> Harness<'static, EffectcraftApp> {
    let mut s = Session { importer: Some(std::sync::Arc::new(Media)), ..Default::default() };
    s.execute("project.setup", json!({"name": "Master", "width": 320, "height": 180, "frameRate": 30, "duration": 60})).unwrap();
    let mut h = Harness::builder().with_size(vec2(width, 1000.0)).build_eframe(|_| EffectcraftApp::new(s));
    h.run_steps(4);
    h
}

fn import(h: &mut Harness<'_, EffectcraftApp>, path: &str) -> u64 {
    let id = h.state_mut().session.execute("file.import", json!({"paths": [path]})).unwrap()["items"][0].as_u64().unwrap();
    // The import opens Interpret Footage (unlabeled alpha, Settings say Ask User) on the next
    // frame; close it.
    h.run_steps(3);
    h.state_mut().dialog = None;
    h.run_steps(2);
    id
}

fn find(h: &Harness<'_, EffectcraftApp>, id: &str) -> Option<(Rect, String)> {
    h.state().auto.find(id).map(|e| (Rect::from_min_size(pos2(e.rect[0], e.rect[1]), vec2(e.rect[2], e.rect[3])), e.label.clone()))
}

fn rect(h: &Harness<'_, EffectcraftApp>, id: &str) -> Rect {
    find(h, id).unwrap_or_else(|| panic!("no {id}")).0
}

fn has(h: &Harness<'_, EffectcraftApp>, id: &str) -> bool {
    h.state().auto.find(id).is_some()
}

fn press(h: &mut Harness<'_, EffectcraftApp>, at: Pos2, pressed: bool) {
    h.input_mut().events.push(Event::PointerButton { pos: at, button: PointerButton::Primary, pressed, modifiers: Modifiers::NONE });
}

fn click(h: &mut Harness<'_, EffectcraftApp>, at: Pos2) {
    h.event(Event::PointerMoved(at));
    h.step();
    press(h, at, true);
    h.step();
    press(h, at, false);
    h.run_steps(3);
}

/// Two clicks in two frames, as a person's double-click on a field: the first opens it, the
/// second lands in it.
fn two_clicks(h: &mut Harness<'_, EffectcraftApp>, at: Pos2) {
    h.event(Event::PointerMoved(at));
    h.step();
    press(h, at, true);
    press(h, at, false);
    h.step();
    press(h, at, true);
    press(h, at, false);
    h.run_steps(2);
}

/// A double-click in one frame (as `edit_polish3`'s).
fn double_click(h: &mut Harness<'_, EffectcraftApp>, at: Pos2) {
    h.event(Event::PointerMoved(at));
    h.step();
    for pressed in [true, false, true, false] {
        press(h, at, pressed);
    }
    h.run_steps(3);
}

fn key(h: &mut Harness<'_, EffectcraftApp>, k: Key) {
    h.event(Event::Key { key: k, physical_key: None, pressed: true, repeat: false, modifiers: Modifiers::NONE });
    h.step();
    h.event(Event::Key { key: k, physical_key: None, pressed: false, repeat: false, modifiers: Modifiers::NONE });
    h.run_steps(2);
}

fn type_text(h: &mut Harness<'_, EffectcraftApp>, text: &str) {
    h.event(Event::Text(text.into()));
    h.run_steps(2);
}

fn invoke(h: &mut Harness<'_, EffectcraftApp>, id: &str, params: serde_json::Value) {
    let ctx = h.ctx.clone();
    effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, id, params).unwrap();
    h.run_steps(4);
}

fn marker0(h: &Harness<'_, EffectcraftApp>) -> (f64, f64) {
    let m = &h.state().session.active_comp().unwrap().markers[0];
    (m.time.seconds(), m.duration.seconds())
}

/// (ruler's left x, scroll start, pixels per second) → screen x of comp time `t`.
fn x_of(h: &Harness<'_, EffectcraftApp>, t: f64) -> f32 {
    let e = h.state().auto.find("edit.ruler").unwrap().clone();
    let (start, pps) = e.label.split_once(',').map(|(a, b)| (a.parse::<f64>().unwrap(), b.parse::<f64>().unwrap())).unwrap();
    e.rect[0] + 6.0 + ((t - start) * pps) as f32
}

/// The Marker dialog shows Time and Duration as timecode; a double-click on Duration
/// selects the whole value, so `2500` is 25 s (a double-click selected part of `0.00 s`, so `25`
/// gave 0.25 s), and a typed timecode in Time moves the marker.
#[test]
fn the_marker_dialog_takes_typed_timecode_after_a_double_click() {
    let _turn = crate::common::turn();
    let mut h = harness();
    h.state_mut().session.execute("markers.set", json!({"new": true, "time": 10.0, "comment": "Q1 why she started"})).unwrap();
    invoke(&mut h, "markers.dialog", json!({"index": 0}));
    assert_eq!(h.state().dialog, Some(Dialog::Marker));
    let at = rect(&h, "dialog.marker.duration").center();
    two_clicks(&mut h, at);
    type_text(&mut h, "2500");
    key(&mut h, Key::Tab);
    let at = rect(&h, "dialog.marker.time").center();
    click(&mut h, at);
    type_text(&mut h, "0:00:12:00");
    key(&mut h, Key::Tab);
    let ok = rect(&h, "dialog.marker.ok").center();
    click(&mut h, ok);
    assert_eq!(h.state().dialog, None);
    let (t, d) = marker0(&h);
    assert!((t - 12.0).abs() < 1e-6 && (d - 25.0).abs() < 1e-6, "time {t}, duration {d}");
}

/// `+n` / `-n` in the Marker dialog's Time and Duration count frames
/// from the value shown, as in the Timeline's timecode fields (they counted from 0:00).
#[test]
fn a_relative_time_in_the_marker_dialog_counts_from_the_value_shown() {
    let _turn = crate::common::turn();
    let mut h = harness();
    h.state_mut().session.execute("markers.set", json!({"new": true, "time": 10.0, "duration": 2.0, "comment": "Q2"})).unwrap();
    invoke(&mut h, "markers.dialog", json!({"index": 0}));
    let at = rect(&h, "dialog.marker.duration").center();
    two_clicks(&mut h, at);
    type_text(&mut h, "-15");
    key(&mut h, Key::Tab);
    let at = rect(&h, "dialog.marker.time").center();
    click(&mut h, at);
    type_text(&mut h, "+30");
    key(&mut h, Key::Tab);
    let ok = rect(&h, "dialog.marker.ok").center();
    click(&mut h, ok);
    let (t, d) = marker0(&h);
    assert!((t - 11.0).abs() < 1e-6 && (d - 1.5).abs() < 1e-6, "time {t} (want 11), duration {d} (want 1.5)");
}

/// In the Editing workspace the Markers panel (opened from Window ▸ Markers, it is no
/// longer one of the workspace's tabs) shows the Comment column with room for the log's words.
#[test]
fn the_editing_workspace_shows_the_markers_comments() {
    let _turn = crate::common::turn();
    let mut h = harness();
    h.state_mut().session.execute("markers.set", json!({"new": true, "time": 10.0, "comment": "Q1 why she started"})).unwrap();
    h.state_mut().set_workspace("Editing");
    h.run_steps(3);
    assert!(!h.state().ui.dock.is_docked(PanelKind::Markers), "Markers opens from Window in the Editing workspace");
    invoke(&mut h, "window.panel", json!({"panel": "Markers"}));
    h.run_steps(4);
    assert!(h.state().ui.dock.is_docked(PanelKind::Markers), "Window ▸ Markers opened it");
    let row = rect(&h, "markers.row.comp.0");
    let (comment, label) = find(&h, "markers.row.comp.0.comment").expect("the Comment cell");
    assert_eq!(label, "Q1 why she started");
    assert!(comment.min.x < row.max.x - 100.0 && comment.max.x <= row.max.x + 0.5, "comment {comment:?} in row {row:?}");
}

/// A double-click on a ruler marker's comment (not only its small flag) opens Marker
/// Settings.
#[test]
fn a_double_click_on_a_ruler_markers_comment_opens_marker_settings() {
    let _turn = crate::common::turn();
    let mut h = harness();
    h.state_mut().session.execute("markers.set", json!({"new": true, "time": 2.0, "comment": "Intro shot, the long answer"})).unwrap();
    h.state_mut().ui.timeline.pps = Some(25.0);
    h.state_mut().ui.timeline.start = 0.0;
    h.run_steps(4);
    let area = rect(&h, "edit.marker.0");
    let at = pos2(area.max.x - 6.0, area.center().y);
    assert!(at.x > x_of(&h, 2.0) + 20.0, "on the comment, away from the flag: {area:?}");
    double_click(&mut h, at);
    assert_eq!(h.state().dialog, Some(Dialog::Marker));
}

/// Make Subclip from a menu asks for the name, offering the comment of the marker logged
/// inside the In / Out; the new item's Type says Subclip.
#[test]
fn make_subclip_asks_for_a_name_from_the_log_and_says_subclip() {
    let _turn = crate::common::turn();
    let mut h = harness();
    let item = import(&mut h, "/m/interview.mov");
    h.state_mut().session.execute("sequence.fromFootage", json!({"item": item})).unwrap();
    h.state_mut().session.execute("markers.set", json!({"new": true, "time": 3.0, "comment": "S1 how they met"})).unwrap();
    h.state_mut().session.execute("footage.setIn", json!({"item": item, "frame": 24})).unwrap();
    h.state_mut().session.execute("footage.setOut", json!({"item": item, "frame": 120})).unwrap();
    h.run_steps(2);
    let before = h.state().session.project.items.len();
    invoke(&mut h, "footage.makeSubclip", json!({"item": item}));
    assert!(has(&h, "form.field.name"), "a name prompt");
    assert_eq!(h.state().session.project.items.len(), before, "nothing made yet");
    let ok = rect(&h, "form.ok").center();
    click(&mut h, ok);
    let s = &h.state().session;
    let sub = s.project.items.values().find(|i| i.name == "S1 how they met").expect("the subclip, named from the log");
    assert_eq!(effectcraft_ui_egui::panels::project_seq::type_name(sub), "Subclip");
    let master = s.project.item(ItemId(item)).unwrap();
    assert_ne!(effectcraft_ui_egui::panels::project_seq::type_name(master), "Subclip");
}

fn item_spans(h: &Harness<'_, EffectcraftApp>, items: &[u64]) -> Vec<(u64, f64, f64)> {
    let c = h.state().session.active_comp().unwrap();
    let mut v: Vec<(u64, f64, f64)> = c
        .layers
        .iter()
        .filter(|l| l.clip.as_ref().is_some_and(|m| m.video.is_some()))
        .filter_map(|l| l.source.item().map(|i| i.0).filter(|i| items.contains(i)).map(|i| (i, l.in_point.seconds(), l.out_point.seconds())))
        .collect();
    v.sort_by(|a, b| a.1.total_cmp(&b.1));
    v
}

fn drag(h: &mut Harness<'_, EffectcraftApp>, from: Pos2, to: Pos2) {
    h.event(Event::PointerMoved(from));
    h.step();
    h.event(Event::PointerButton { pos: from, button: PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
    h.step();
    for k in 1..=12 {
        h.event(Event::PointerMoved(from + (to - from) * (k as f32 / 12.0)));
        h.step();
    }
    h.event(Event::PointerButton { pos: to, button: PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
    h.run_steps(3);
}

/// A Project folder dragged to a track brings its clips end to end in Project order (it
/// was refused: "folders can't be clips").
#[test]
fn a_dropped_folder_adds_its_clips_end_to_end_in_project_order() {
    let _turn = crate::common::turn();
    let mut h = harness();
    let items: Vec<u64> = ["/m/S3 end.mov", "/m/S1 start.mov", "/m/S2 middle.mov"].iter().map(|p| import(&mut h, p)).collect();
    let folder = h.state_mut().session.execute("project.newFolder", json!({"name": "Selects"})).unwrap()["item"].as_u64().unwrap();
    h.state_mut().session.execute("project.move", json!({"items": items, "folder": folder})).unwrap();
    h.state_mut().session.state.project_selection = vec![];
    h.run_steps(3);
    let from = rect(&h, &format!("project.item.{folder}.name")).center();
    let v2 = rect(&h, "edit.track.v.1");
    let to = pos2(x_of(&h, 5.0), v2.center().y);
    drag(&mut h, from, to);
    let spans = item_spans(&h, &items);
    assert_eq!(spans.iter().map(|s| s.0).collect::<Vec<_>>(), vec![items[1], items[2], items[0]], "status `{}`: {spans:?}", h.state().ui.status);
    let near = |x: f64, y: f64| (x - y).abs() <= 1.0 / 30.0 + 1e-6;
    assert!(near(spans[0].1, 5.0) && near(spans[1].1, 15.0) && near(spans[2].1, 25.0) && near(spans[2].2, 35.0), "{spans:?}");
}

/// The Project panel's "Create a new Sequence" makes a sequence that takes the frame size
/// and rate of the first clip put into it (24 fps footage made a 30 fps sequence).
#[test]
fn the_project_panels_new_sequence_takes_its_first_clips_format() {
    let _turn = crate::common::turn();
    let mut h = harness();
    let item = import(&mut h, "/m/interview.mov");
    let master = h.state().session.active_comp_id();
    let at = rect(&h, "project.newTimeline").center();
    click(&mut h, at);
    let cut = h.state().session.active_comp_id();
    assert_ne!(cut, master, "a new sequence is open");
    h.state_mut().session.execute("clip.add", json!({"item": item, "time": 0})).unwrap();
    let c = h.state().session.active_comp().unwrap();
    assert_eq!((c.width, c.height, c.frame_rate), (1280, 720, FrameRate::FPS_24));
}

/// The Edit toolbar has Go to Previous / Next Edit Point buttons.
#[test]
fn the_edit_toolbar_steps_through_the_edit_points() {
    let _turn = crate::common::turn();
    // A wide window: a narrow Timeline moves the buttons into the "…" menu.
    let mut h = harness_w(2400.0);
    let item = import(&mut h, "/m/interview.mov");
    h.state_mut().session.execute("clip.add", json!({"item": item, "time": 2})).unwrap();
    h.state_mut().session.set_time(Tick::ZERO);
    h.run_steps(3);
    let next = rect(&h, "edit.toolbar.nextEdit").center();
    click(&mut h, next);
    assert!((h.state().session.time().seconds() - 2.0).abs() < 1e-6, "at the clip's start: {}", h.state().session.time().seconds());
    click(&mut h, next);
    assert!((h.state().session.time().seconds() - 12.0).abs() < 1e-6, "at its end: {}", h.state().session.time().seconds());
    let prev = rect(&h, "edit.toolbar.prevEdit").center();
    click(&mut h, prev);
    assert!((h.state().session.time().seconds() - 2.0).abs() < 1e-6, "back at its start");
}

/// Escape that ends a Project-panel rename runs no shortcut too (it showed "command
/// `view.3d.last` is not available right now").
#[test]
fn escape_that_ends_a_project_rename_runs_no_shortcut() {
    let _turn = crate::common::turn();
    let mut h = Harness::builder()
        .with_size(vec2(1600.0, 1000.0))
        .build_eframe(|_| EffectcraftApp::new(Session { importer: Some(std::sync::Arc::new(Media)), ..Default::default() }));
    h.run_steps(3);
    let item = import(&mut h, "/m/interview.mov");
    h.state_mut().session.state.project_selection = vec![ItemId(item)];
    h.state_mut().ui.focused = PanelKind::Project;
    h.state_mut().ui.start_screen = false;
    h.run_steps(2);
    let ctx = h.ctx.clone();
    effectcraft_ui_egui::panels::project::begin_rename(h.state(), &ctx);
    h.run_steps(3);
    assert!(has(&h, &format!("project.item.{item}.nameEdit")), "renaming");
    h.state_mut().ui.status.clear();
    key(&mut h, Key::Escape);
    h.run_steps(2);
    assert!(!has(&h, &format!("project.item.{item}.nameEdit")), "the rename ended");
    assert!(h.state().ui.status.is_empty(), "no shortcut ran: `{}`", h.state().ui.status);
    assert!(
        !h.state().session.journal.iter().any(|(id, _)| id.starts_with("view.3d")),
        "{:?}",
        h.state().session.journal.iter().rev().take(3).collect::<Vec<_>>()
    );
}

/// A toast never shows a command id.
#[test]
fn a_toast_says_what_is_unavailable_in_words() {
    let _turn = crate::common::turn();
    let mut h = harness();
    h.state_mut().ui.status = "command `view.3d.last` is not available right now: no sequence or composition is open".into();
    h.run_steps(2);
    let (_, text) = find(&h, "toast").expect("a toast");
    assert!(!text.contains('`') && !text.contains("view.3d"), "{text}");
    assert!(text.ends_with("no sequence or composition is open"), "{text}");
    h.state_mut().ui.status = "invalid parameters for `clip.add`: folders can't be clips".into();
    h.run_steps(2);
    let (_, text) = find(&h, "toast").expect("a toast");
    assert!(!text.contains('`') && !text.contains("clip.add"), "{text}");
}

/// The active workspace has a highlighted header tab even when it isn't one of the
/// header's own (Editing hid behind »; the header shows Editing, Effects, Text and Color, so
/// Review stands in for a workspace that is only in Window ▸ Workspace).
#[test]
fn the_active_workspace_has_a_header_tab() {
    let _turn = crate::common::turn();
    let mut h = harness();
    h.state_mut().set_workspace("Review");
    h.run_steps(3);
    assert!(has(&h, "header.workspace.Review"), "a tab for Review");
    h.state_mut().set_workspace("Editing");
    h.run_steps(3);
    assert!(has(&h, "header.workspace.Editing"), "Editing has its own tab");
    assert!(!has(&h, "header.workspace.Review"), "only while it is active");
}
