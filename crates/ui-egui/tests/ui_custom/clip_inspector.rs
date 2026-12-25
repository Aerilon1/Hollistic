//! The clip inspector above Effect Controls, the track-override and frame-rate
//! notices (with the ⚠ on the bar), the Sequence tab of Composition Settings, the toolbar and
//! menu entry points and the Track Settings form (egui_kittest).
//!
//! These draw the viewer, so they take turns (`render_turn`).

use std::sync::Arc;

use effectcraft_engine::Session;
use effectcraft_engine::project::edit_sequence::RippleMode;
use effectcraft_engine::project::{Footage, FootageKind, LayerId};
use effectcraft_engine::time::{FrameRate, Tick};
use effectcraft_ui_egui::{Dialog, EffectcraftApp};
use egui::{Event, Key, Modifiers, PointerButton, Pos2, pos2, vec2};
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use serde_json::json;

fn render_turn() -> std::sync::MutexGuard<'static, ()> {
    crate::common::turn()
}

/// `*.mp4`: 10 s of picture and sound at 30 fps; `*_23976.mp4`: the same at 23.976 fps; `*.png`: a still.
struct Media;
impl effectcraft_engine::Importer for Media {
    fn probe(&self, path: &str) -> std::result::Result<Footage, String> {
        let still = path.ends_with(".png");
        let frame_rate = if path.ends_with("_23976.mp4") { FrameRate::FPS_23_976 } else { FrameRate::FPS_30 };
        Ok(Footage {
            path: path.to_string(),
            kind: if still { FootageKind::Still } else { FootageKind::Video },
            width: 64,
            height: 36,
            frame_rate,
            duration: if still { Tick::ZERO } else { Tick::from_seconds_f64(10.0) },
            has_video: !still,
            has_audio: !still,
            loop_count: 1,
            // `*_tracks.mp4` has two audio tracks.
            audio_tracks: if path.ends_with("_tracks.mp4") { vec!["1: AAC Stereo".into(), "2: AAC Stereo [en] English".into()] } else { vec![] },
            // Opaque test media: Settings > Import > Interpret Unlabeled Alpha As = Ask User would
            // otherwise open the Interpret Footage form over the whole window.
            alpha: effectcraft_engine::project::AlphaMode::Ignore,
            ..Default::default()
        })
    }
}

fn import(s: &mut Session, path: &str) -> u64 {
    s.execute("file.import", json!({"paths": [path]})).unwrap()["items"][0].as_u64().unwrap()
}

/// A sequence at `fps` with one clip of `path` at 0 s, selected, in the Editing workspace (the
/// Effect Controls tab is in front there).
fn harness(fps: f64, path: &str) -> (Harness<'static, EffectcraftApp>, LayerId) {
    let mut s = Session { importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("project.setup", json!({"name": "Master", "width": 320, "height": 180, "frameRate": fps, "duration": 30})).unwrap();
    let item = import(&mut s, path);
    let id = LayerId(s.execute("clip.add", json!({"item": item, "lane": 0, "time": 0})).unwrap()["layer"].as_u64().unwrap());
    s.execute("layer.select", json!({"layers": [id.0]})).unwrap();
    let mut h = Harness::builder().with_size(vec2(1600.0, 1000.0)).build_eframe(|_| EffectcraftApp::new(s));
    h.state_mut().set_workspace("Editing");
    h.run_steps(5);
    (h, id)
}

fn center(h: &Harness<'_, EffectcraftApp>, id: &str) -> Pos2 {
    let e = h.state().auto.find(id).unwrap_or_else(|| panic!("no {id}"));
    pos2(e.rect[0] + e.rect[2] / 2.0, e.rect[1] + e.rect[3] / 2.0)
}

fn has(h: &Harness<'_, EffectcraftApp>, id: &str) -> bool {
    h.state().auto.find(id).is_some()
}

fn click(h: &mut Harness<'_, EffectcraftApp>, id: &str) {
    let p = center(h, id);
    h.input_mut().events.push(Event::PointerMoved(p));
    h.input_mut().events.push(Event::PointerButton { pos: p, button: PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
    h.run_steps(1);
    h.input_mut().events.push(Event::PointerButton { pos: p, button: PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
    // The automation registry still holds the previous frame's elements: more frames.
    h.run_steps(4);
}

fn key(h: &mut Harness<'_, EffectcraftApp>, key: Key, modifiers: Modifiers) {
    h.input_mut().events.push(Event::Key { key, physical_key: None, pressed: true, repeat: false, modifiers });
    h.input_mut().events.push(Event::Key { key, physical_key: None, pressed: false, repeat: false, modifiers });
    h.run_steps(3);
}

/// Click the field `id`, replace its text with `text` and press Enter.
fn type_into(h: &mut Harness<'_, EffectcraftApp>, id: &str, text: &str) {
    click(h, id);
    key(h, Key::A, Modifiers::COMMAND);
    h.input_mut().events.push(Event::Text(text.into()));
    h.run_steps(2);
    key(h, Key::Enter, Modifiers::NONE);
}

fn span(h: &Harness<'_, EffectcraftApp>, id: LayerId) -> (f64, f64) {
    let l = h.state().session.active_comp().unwrap().layer(id).unwrap();
    (l.in_point.seconds(), l.out_point.seconds())
}

fn undo_len(h: &Harness<'_, EffectcraftApp>) -> usize {
    h.state().session.history.undo.len()
}

fn info_clip(h: &mut Harness<'_, EffectcraftApp>, id: LayerId) -> serde_json::Value {
    let v = h.state_mut().session.execute("sequence.info", json!({"layers": [id.0]})).unwrap();
    v["clips"][0].clone()
}

#[test]
fn a_selected_clip_shows_the_inspector_and_layer_view_hides_it() {
    let _turn = render_turn();
    let (mut h, _) = harness(30.0, "/m/a.mp4");
    for id in [
        "clipInspector",
        "clipInspector.in",
        "clipInspector.out",
        "clipInspector.duration",
        "clipInspector.speed",
        "clipInspector.volume",
        "clipInspector.fadeIn",
        "clipInspector.fadeOut",
    ] {
        assert!(has(&h, id), "{id}");
    }
    // A plain composition has no clip inspector.
    h.state_mut().session.execute("sequence.convert", json!({"on": false})).unwrap();
    h.run_steps(4);
    assert!(!has(&h, "clipInspector"), "no inspector in a plain composition");
    h.state_mut().session.execute("edit.undo", json!({})).unwrap();
    h.run_steps(4);
    assert!(has(&h, "clipInspector"));
    // No selection: nothing to inspect.
    h.state_mut().session.execute("layer.select", json!({"layers": []})).unwrap();
    h.run_steps(4);
    assert!(!has(&h, "clipInspector"));
}

/// Hollistic: an adjustment clip has no footage and no sound: no Speed or Volume field, the rest
/// as for any clip.
#[test]
fn an_adjustment_clip_shows_no_speed_or_volume() {
    let _turn = render_turn();
    let (mut h, _) = harness(30.0, "/m/a.mp4");
    let adj = h.state_mut().session.execute("clip.addAdjustment", json!({"time": 1.0, "duration": 2.0})).unwrap()["layer"].as_u64().unwrap();
    h.state_mut().session.execute("layer.select", json!({"layers": [adj]})).unwrap();
    h.run_steps(5);
    for id in ["clipInspector", "clipInspector.in", "clipInspector.duration", "clipInspector.fadeIn"] {
        assert!(has(&h, id), "{id}");
    }
    assert!(!has(&h, "clipInspector.speed"), "no Speed for an adjustment clip");
    assert!(!has(&h, "clipInspector.volume"), "no Volume for an adjustment clip");
}

#[test]
fn editing_duration_moves_the_out_point_in_one_undo_step() {
    let _turn = render_turn();
    let (mut h, id) = harness(30.0, "/m/a.mp4");
    assert_eq!(span(&h, id), (0.0, 10.0));
    let before = undo_len(&h);
    type_into(&mut h, "clipInspector.duration", "2s");
    let (a, b) = span(&h, id);
    assert!((a - 0.0).abs() < 1e-6 && (b - 2.0).abs() <= 1.0 / 30.0 + 1e-6, "{a} {b}");
    assert_eq!(undo_len(&h), before + 1, "one undo step");
    h.state_mut().session.execute("edit.undo", json!({})).unwrap();
    assert_eq!(span(&h, id), (0.0, 10.0));
}

/// An In / Out / Duration typed in the inspector settles like the end of a timeline
/// trim: a transition whose overlap the edit took away goes (it stayed as inert metadata).
#[test]
fn a_typed_out_that_takes_a_transitions_overlap_away_clears_it() {
    let _turn = render_turn();
    let (mut h, first) = harness(30.0, "/m/a.mp4");
    let item = h.state().session.active_comp().unwrap().layer(first).unwrap().source.item().unwrap().0;
    let second = h.state_mut().session.execute("clip.add", json!({"item": item, "lane": 0, "time": 10})).unwrap()["layer"].as_u64().unwrap();
    // The clips have no handles: the transition moves the later clips, as before.
    h.state_mut().session.execute("clip.transition", json!({"layer": second, "length": 1.0, "ripple": true})).unwrap();
    h.state_mut().session.execute("layer.select", json!({"layers": [first.0]})).unwrap();
    h.run_steps(4);
    let has_transition = |h: &Harness<'_, EffectcraftApp>| {
        h.state().session.active_comp().unwrap().layer(LayerId(second)).unwrap().clip.as_ref().unwrap().transition_in.is_some()
    };
    assert!(has_transition(&h), "the clips overlap by a second");
    let before = undo_len(&h);
    // Shorter than the overlap's start (9 s): the second clip no longer overlaps this one.
    type_into(&mut h, "clipInspector.out", "5s");
    assert_eq!(span(&h, first), (0.0, 5.0));
    assert!(!has_transition(&h), "no overlap, no transition");
    assert_eq!(undo_len(&h), before + 1, "one undo step");
    h.state_mut().session.execute("edit.undo", json!({})).unwrap();
    assert!(has_transition(&h), "undo brings it back");
}

#[test]
fn editing_speed_stretches_the_clip_and_sequence_info_reports_it() {
    let _turn = render_turn();
    let (mut h, id) = harness(30.0, "/m/a.mp4");
    let before = undo_len(&h);
    type_into(&mut h, "clipInspector.speed", "50");
    let c = info_clip(&mut h, id);
    assert!((c["speed"].as_f64().unwrap() - 50.0).abs() < 1.0, "{c}");
    assert!(span(&h, id).1 > 19.0, "the clip plays twice as long");
    assert_eq!(undo_len(&h), before + 1);
}

/// Hollistic: the inspector's Smooth Motion picks the clip's frame blending; slowing the clip
/// below 100 % with the Speed field leaves it off (it is only ever the user's pick).
#[test]
fn smooth_motion_in_the_inspector_sets_the_clips_frame_blending() {
    let _turn = render_turn();
    let (mut h, id) = harness(30.0, "/m/a.mp4");
    let blend = |h: &Harness<'_, EffectcraftApp>| h.state().session.active_comp().unwrap().layer(id).unwrap().switches.frame_blend;
    assert_eq!(blend(&h), effectcraft_engine::project::FrameBlend::Off);
    type_into(&mut h, "clipInspector.speed", "50");
    assert_eq!(blend(&h), effectcraft_engine::project::FrameBlend::Off, "slowed down: still off");
    click(&mut h, "clipInspector.smooth");
    h.run_steps(3);
    click(&mut h, "clipInspector.smooth.flow");
    h.run_steps(3);
    assert_eq!(blend(&h), effectcraft_engine::project::FrameBlend::PixelMotion);
}

/// Hollistic: the inspector's Add mask presets mask the clip, one undo step
/// each, and Remove takes the last mask off.
#[test]
fn the_mask_row_adds_and_removes_preset_masks() {
    let _turn = render_turn();
    let (mut h, id) = harness(30.0, "/m/a.mp4");
    let masks = |h: &Harness<'_, EffectcraftApp>| h.state().session.active_comp().unwrap().layer(id).unwrap().masks().map_or(0, |m| m.groups().count());
    assert_eq!(masks(&h), 0);
    assert!(!has(&h, "clipInspector.mask.remove"), "nothing to remove");
    for (shape, n) in [("ellipse", 1), ("star", 2)] {
        let before = undo_len(&h);
        click(&mut h, "clipInspector.mask.add");
        h.run_steps(3);
        click(&mut h, &format!("clipInspector.mask.{shape}"));
        h.run_steps(3);
        assert_eq!(masks(&h), n, "{shape}");
        assert_eq!(undo_len(&h), before + 1, "{shape}: one undo step");
    }
    click(&mut h, "clipInspector.mask.remove");
    h.run_steps(3);
    assert_eq!(masks(&h), 1, "the last one went");
    let left = h.state().session.active_comp().unwrap().layer(id).unwrap().masks().and_then(|m| m.groups().next().map(|g| g.name.clone()));
    assert_eq!(left.as_deref(), Some("Mask 1"));
}

/// Hollistic: the clip menu has Add transition, Track motion and Stabilize, the
/// sound rows in an Audio submenu, and no Extend Precomp Duration or Transition at In / Out Point.
#[test]
fn the_clip_menu_has_the_hollistic_rows() {
    let _turn = render_turn();
    let (mut h, id) = harness(30.0, "/m/a.mp4");
    let at = center(&h, &format!("edit.clip.{}.video", id.0));
    for pressed in [true, false] {
        h.input_mut().events.push(Event::PointerMoved(at));
        h.input_mut().events.push(Event::PointerButton { pos: at, button: PointerButton::Secondary, pressed, modifiers: Modifiers::NONE });
        h.step();
    }
    h.run_steps(3);
    for id in ["edit.clipMenu.addTransition", "edit.clipMenu.trackMotion", "edit.clipMenu.stabilize"] {
        assert!(has(&h, id), "{id}");
    }
    for gone in ["Extend Precomp Duration", "Transition at In Point", "Transition at Out Point", "Normalize Audio…"] {
        assert!(egui_kittest::kittest::Queryable::query_by_label(&h, gone).is_none(), "{gone} is not a top row");
    }
}

#[test]
fn a_muted_track_shows_the_notice_and_the_warning_badge() {
    let _turn = render_turn();
    let (mut h, id) = harness(30.0, "/m/a.mp4");
    assert!(!has(&h, "clipInspector.notice.audioOverride"));
    h.state_mut().session.execute("tracks.set", json!({"audio": true, "index": 0, "off": true})).unwrap();
    h.run_steps(4);
    assert!(has(&h, "clipInspector.notice.audioOverride"));
    assert!(!has(&h, "clipInspector.notice.videoOverride"));
    assert!(has(&h, &format!("edit.clip.{}.audio.warning", id.0)), "the ⚠ on the audio bar");
    assert!(!has(&h, &format!("edit.clip.{}.video.warning", id.0)), "the picture bar is not held");
    assert_eq!(info_clip(&mut h, id)["overridden"]["audio"], true);
    // The track back on: the notice and the badge go.
    h.state_mut().session.execute("tracks.set", json!({"audio": true, "index": 0, "off": false})).unwrap();
    h.run_steps(4);
    assert!(!has(&h, "clipInspector.notice.audioOverride"));
    assert!(!has(&h, &format!("edit.clip.{}.audio.warning", id.0)));
}

#[test]
fn a_mismatched_frame_rate_shows_the_notice_and_blending_clears_it() {
    let _turn = render_turn();
    let (mut h, id) = harness(24.0, "/m/a_23976.mp4");
    // Hollistic: Smooth Motion for mismatched clips is on by default, so nothing to warn about;
    // turned off, the notice comes back.
    assert!(!has(&h, "clipInspector.notice.fps"), "a mismatched clip gets Blend when it is added");
    h.state_mut().session.execute("layer.frameBlending", json!({"layers": [id.0], "mode": "off"})).unwrap();
    h.run_steps(4);
    assert!(has(&h, "clipInspector.notice.fps"));
    assert!(has(&h, &format!("edit.clip.{}.video.warning", id.0)));
    assert!(has(&h, "clipInspector.frameBlend"));
    click(&mut h, "clipInspector.frameBlend");
    assert!(!has(&h, "clipInspector.notice.fps"), "Smooth Motion smooths it, nothing to warn about");
    let blend = h.state().session.active_comp().unwrap().layer(id).unwrap().switches.frame_blend;
    assert_ne!(blend, effectcraft_engine::project::FrameBlend::Off);
    // 30 fps footage in a 30 fps sequence, and a still, have none.
    let (h30, _) = harness(30.0, "/m/a.mp4");
    assert!(!has(&h30, "clipInspector.notice.fps"));
    let (hs, _) = harness(24.0, "/m/still.png");
    assert!(!has(&hs, "clipInspector.notice.fps"));
}

#[test]
fn composition_settings_has_a_sequence_tab_and_ok_is_one_undo_step() {
    let _turn = render_turn();
    let (mut h, _) = harness(30.0, "/m/a.mp4");
    // The clip ends at 10 s; the sequence is 30 s long.
    // upstream's live preview applies the dialog's changes as they are made (one
    // step OK keeps): count from before the dialog opened.
    let before = undo_len(&h);
    let ctx = h.ctx.clone();
    effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, "comp.settings", json!({"section": "sequence"})).unwrap();
    h.run_steps(4);
    assert_eq!(h.state().dialog, Some(Dialog::CompSettings));
    assert!(has(&h, "dialog.comp.tab.sequence"));
    // It opens on Basic (the size and preset), titled Timeline Settings (its menu row's name).
    assert!(has(&h, "dialog.comp.width") && !has(&h, "dialog.comp.sequence.ripple.all"), "opened on the Basic tab");
    assert!(h.query_by_label("Timeline Settings").is_some(), "the dialog's title");
    click(&mut h, "dialog.comp.tab.sequence");
    assert!(has(&h, "dialog.comp.sequence.ripple.all"));
    assert!(!has(&h, "dialog.comp.sequence.warning"), "the duration covers every clip");
    click(&mut h, "dialog.comp.sequence.ripple.all");
    click(&mut h, "dialog.comp.sequence.trim");
    click(&mut h, "dialog.comp.ok");
    assert_eq!(h.state().dialog, None);
    assert_eq!(undo_len(&h), before + 1, "the duration and the ripple mode change together");
    let c = h.state().session.active_comp().unwrap();
    assert_eq!(c.edit.as_ref().unwrap().ripple, RippleMode::All);
    assert!((c.duration.seconds() - 10.0).abs() < 1e-6, "Trim Sequence to Content");
    h.state_mut().session.execute("edit.undo", json!({})).unwrap();
    let c = h.state().session.active_comp().unwrap();
    assert_eq!((c.edit.as_ref().unwrap().ripple, c.duration.seconds()), (RippleMode::Off, 30.0));
}

#[test]
fn a_duration_shorter_than_the_clips_warns() {
    let _turn = render_turn();
    let (mut h, _) = harness(30.0, "/m/a.mp4");
    h.state_mut().session.execute("comp.settings", json!({"duration": 4})).unwrap();
    let ctx = h.ctx.clone();
    effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, "comp.settings", json!({"section": "sequence"})).unwrap();
    h.run_steps(4);
    click(&mut h, "dialog.comp.tab.sequence");
    assert!(has(&h, "dialog.comp.sequence.warning"), "the clip runs to 10 s but the sequence ends at 4 s");
    click(&mut h, "dialog.comp.sequence.trim");
    assert!(!has(&h, "dialog.comp.sequence.warning"));
}

#[test]
fn the_menu_row_and_the_toolbar_gear_open_the_sequence_tab() {
    let _turn = render_turn();
    let (mut h, _) = harness(30.0, "/m/a.mp4");
    assert!(has(&h, "edit.toolbar.settings"));
    click(&mut h, "edit.toolbar.settings");
    assert_eq!(h.state().dialog, Some(Dialog::CompSettings));
    assert!(has(&h, "dialog.comp.width"), "the Basic tab first");
    click(&mut h, "dialog.comp.tab.sequence");
    assert!(has(&h, "dialog.comp.sequence.ripple.off"));
    click(&mut h, "dialog.comp.cancel");
    assert_eq!(h.state().dialog, None);
    // File ▸ Timeline Settings... is the menu's one row for it (the toolbar's gear opens the Sequence tab).
    let listed =
        effectcraft_engine::menus::entries().into_iter().any(|(p, e)| e.command == "comp.settings" && p == ["File"] && e.label == "Timeline Settings...");
    assert!(listed);
    // A plain composition opens the usual Basic tab.
    h.state_mut().session.execute("comp.new", json!({"name": "Plain", "width": 64, "height": 36, "frameRate": 30, "duration": 2})).unwrap();
    h.state_mut().session.execute("sequence.convert", json!({"on": false})).unwrap(); // comp.new makes a sequence; this tests a plain comp
    let ctx = h.ctx.clone();
    effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, "comp.settings", json!({"section": "sequence"})).unwrap();
    h.run_steps(4);
    assert!(!has(&h, "dialog.comp.tab.sequence"));
    assert!(has(&h, "dialog.comp.width"));
}

#[test]
fn track_settings_renames_and_sets_the_volume_in_one_undo_step() {
    let _turn = render_turn();
    let (mut h, _) = harness(30.0, "/m/a.mp4");
    let track = h.state().session.active_comp().unwrap().edit.as_ref().unwrap().audio_tracks[0].clone();
    let ctx = h.ctx.clone();
    effectcraft_ui_egui::panels::seq_settings_ui::open_track(&ctx, true, 0, &track);
    h.run_steps(4);
    assert!(has(&h, "edit.trackSettings.name"));
    assert!(has(&h, "edit.trackSettings.gain"), "audio tracks have a volume");
    click(&mut h, "edit.trackSettings.name");
    key(&mut h, Key::A, Modifiers::COMMAND);
    h.input_mut().events.push(Event::Text("Dialogue".into()));
    h.run_steps(2);
    click(&mut h, "edit.trackSettings.gain");
    key(&mut h, Key::A, Modifiers::COMMAND);
    h.input_mut().events.push(Event::Text("-6".into()));
    h.run_steps(2);
    let before = undo_len(&h);
    click(&mut h, "edit.trackSettings.ok");
    let t = &h.state().session.active_comp().unwrap().edit.as_ref().unwrap().audio_tracks[0];
    assert_eq!((t.name.as_str(), t.gain_db), ("Dialogue", -6.0));
    assert_eq!(undo_len(&h), before + 1, "one undo step");
    assert!(!has(&h, "edit.trackSettings.name"), "the form closed");
    // A video track has no volume field.
    let v = h.state().session.active_comp().unwrap().edit.as_ref().unwrap().video_tracks[0].clone();
    effectcraft_ui_egui::panels::seq_settings_ui::open_track(&ctx, false, 0, &v);
    h.run_steps(4);
    assert!(has(&h, "edit.trackSettings.name"));
    assert!(!has(&h, "edit.trackSettings.gain"));
    click(&mut h, "edit.trackSettings.cancel");
    assert!(!has(&h, "edit.trackSettings.name"));
}

/// A clip whose file has two audio tracks shows an Audio Track row in the inspector;
/// picking track 2 there changes the layer's `audio/track`. A one-track clip shows no row.
#[test]
fn the_inspector_picks_the_audio_track() {
    use effectcraft_engine::project::audio_tracks::{PATH, layer_options, layer_track};
    let _turn = render_turn();
    let (mut h, id) = harness(30.0, "/m/two_tracks.mp4");
    let layer = |h: &Harness<'_, EffectcraftApp>| h.state().session.active_comp().unwrap().layer(id).unwrap().clone();
    assert!(layer(&h).props.prop(PATH).is_some());
    assert_eq!(layer_options(&layer(&h)).len(), 2);
    assert!(has(&h, "clipInspector.audioTrack"));
    click(&mut h, "clipInspector.audioTrack");
    let e = h.state().auto.find("clipInspector.audioTrack").map(|e| e.rect);
    assert!(e.is_some());
    // The popup lists both tracks: pick the second one by its label.
    h.get_by_label("2: AAC Stereo [en] English").click();
    h.run_steps(5);
    assert_eq!(layer_track(&layer(&h)), 1);

    let (h2, _) = harness(30.0, "/m/one.mp4");
    assert!(!has(&h2, "clipInspector.audioTrack"));
}

/// A comp with one layer of a two-track movie, selected, with `panel` shown. Returns the harness, the layer and the Audio
/// Track popup's uid.
fn track_harness(panel: &str) -> (Harness<'static, EffectcraftApp>, LayerId, u64) {
    let mut s = Session { importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("comp.new", json!({"name": "Main", "width": 320, "height": 180, "frameRate": 30, "duration": 4})).unwrap();
    s.execute("sequence.convert", json!({"on": false})).unwrap(); // comp.new makes a sequence; this tests a plain comp
    let item = import(&mut s, "/m/two_tracks.mp4");
    let id = LayerId(s.execute("layer.addItem", json!({"item": item})).unwrap()["layer"].as_u64().unwrap());
    s.execute("layer.select", json!({"layers": [id.0]})).unwrap();
    let l = s.active_comp().unwrap().layer(id).unwrap();
    let track = l.props.prop(effectcraft_engine::project::audio_tracks::PATH).unwrap().uid;
    let mut app = EffectcraftApp::new(s);
    app.show_named(panel);
    let mut h = Harness::builder().with_size(vec2(1600.0, 1000.0)).build_eframe(|_| app);
    h.run_steps(5);
    (h, id, track)
}

fn picked_track(h: &Harness<'_, EffectcraftApp>, id: LayerId) -> u32 {
    effectcraft_engine::project::audio_tracks::layer_track(h.state().session.active_comp().unwrap().layer(id).unwrap())
}

/// A click whose press and release land in the same frame (a quick click in a busy frame, an
/// automation tool's click).
fn quick_click(h: &mut Harness<'_, EffectcraftApp>, p: Pos2) {
    h.input_mut().events.push(Event::PointerMoved(p));
    h.step();
    for pressed in [true, false] {
        h.input_mut().events.push(Event::PointerButton { pos: p, button: PointerButton::Primary, pressed, modifiers: Modifiers::NONE });
    }
    h.run_steps(3);
}

const ENGLISH: &str = "2: AAC Stereo [en] English";

/// Properties shows a movie layer's Audio Track row, and a pick there sets it.
#[test]
fn properties_picks_a_movie_layers_audio_track() {
    let _turn = render_turn();
    let (mut h, id, track) = track_harness("properties");
    assert!(has(&h, "properties.audioTrack"), "the Audio row");
    click(&mut h, &format!("properties.prop.{track}.value"));
    h.get_by_label(ENGLISH).click();
    h.run_steps(3);
    assert_eq!(picked_track(&h, id), 1);
}

/// Layer ▸ Audio ▸ Audio Track… opens a one-choice form on the selected layer
/// at its current track; OK sets the picked one.
#[test]
fn layer_audio_track_form_sets_the_track() {
    let _turn = render_turn();
    let (mut h, id, _) = track_harness("timeline");
    let ctx = h.ctx.clone();
    effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, "audio.setTrack", json!({})).unwrap();
    h.run_steps(3);
    assert!(has(&h, "form.field.track"), "the form is up");
    click(&mut h, "form.field.track");
    h.get_by_label(ENGLISH).click();
    h.run_steps(3);
    click(&mut h, "form.ok");
    assert_eq!(picked_track(&h, id), 1);
    assert!(!has(&h, "form.field.track"), "the form closed");
}

/// The clip menu's Audio Track submenu lists the tracks; a pick sets the
/// clip's track.
#[test]
fn the_clip_menu_picks_the_audio_track() {
    let _turn = render_turn();
    let (mut h, id) = harness(30.0, "/m/two_tracks.mp4");
    let at = center(&h, &format!("edit.clip.{}.video", id.0));
    for pressed in [true, false] {
        h.input_mut().events.push(Event::PointerMoved(at));
        h.input_mut().events.push(Event::PointerButton { pos: at, button: PointerButton::Secondary, pressed, modifiers: Modifiers::NONE });
        h.step();
    }
    h.run_steps(3);
    // Hollistic: in the clip menu's Audio submenu.
    let audio = egui_kittest::kittest::Queryable::query_all_by(&h, |n| n.label().as_deref() == Some("Audio") && n.role() == egui::accesskit::Role::Button)
        .last()
        .map(|n| n.rect().center())
        .expect("the Audio submenu");
    quick_click(&mut h, audio);
    // The inspector's row says "Audio Track" too: the submenu is the one that isn't a plain label.
    let sub = egui_kittest::kittest::Queryable::query_all_by(&h, |n| n.label().as_deref() == Some("Audio Track") && n.role() != egui::accesskit::Role::Label)
        .last()
        .map(|n| n.rect().center())
        .expect("the Audio Track submenu");
    quick_click(&mut h, pos2(sub.x, sub.y));
    h.get_by_label(ENGLISH).click();
    h.run_steps(3);
    assert_eq!(picked_track(&h, id), 1);
}

fn auto_rect(h: &Harness<'_, EffectcraftApp>, id: &str) -> egui::Rect {
    let e = h.state().auto.find(id).unwrap_or_else(|| panic!("no {id}"));
    egui::Rect::from_min_size(pos2(e.rect[0], e.rect[1]), vec2(e.rect[2], e.rect[3]))
}

/// Hollistic: at 1366 × 768 the Fade Out curve was cut to "Smo…" beside the Fade In row:
/// each fade has its own row now, both curve menus the same width and side.
#[test]
fn the_fades_have_a_row_each_at_1366() {
    let _turn = render_turn();
    let (mut h, id) = harness(30.0, "/m/a.mp4");
    h.set_size(vec2(1366.0, 768.0));
    h.state_mut().session.execute("clip.fade", json!({"layers": [id.0], "edge": "in", "length": 1.0})).unwrap();
    h.state_mut().session.execute("clip.fade", json!({"layers": [id.0], "edge": "out", "length": 1.0})).unwrap();
    h.run_steps(4);
    let (a, b) = (auto_rect(&h, "clipInspector.fadeInCurve"), auto_rect(&h, "clipInspector.fadeOutCurve"));
    assert!(b.min.y >= a.max.y - 0.5, "Fade Out has its own row: {a:?} {b:?}");
    assert!((a.max.x - b.max.x).abs() < 40.0, "the two curve menus line up: {a:?} {b:?}");
}

/// Hollistic: in the Edit view Time Stretch speaks of speed and duration, not After
/// Effects' Stretch Factor and Layer In-point.
#[test]
fn time_stretch_in_the_edit_view_says_speed_and_duration() {
    let _turn = render_turn();
    let (mut h, _) = harness(30.0, "/m/a.mp4");
    let ctx = h.ctx.clone();
    effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, "layer.timeStretch", json!({})).unwrap();
    h.run_steps(3);
    assert_eq!(h.state().dialog, Some(Dialog::TimeStretch));
    assert!(!has(&h, "dialog.timeStretch.percent"), "no Stretch Factor field");
    assert!(has(&h, "dialog.timeStretch.speed"));
    let labels: Vec<String> = (0..3).map(|i| h.state().auto.find(&format!("dialog.timeStretch.hold.{i}")).unwrap().label.clone()).collect();
    assert_eq!(labels, ["Keep the start in place", "Keep the frame at the playhead in place", "Keep the end in place"]);
}

// ------------------------------------------------------------------ property groups

fn right_click(h: &mut Harness<'_, EffectcraftApp>, id: &str) {
    let p = center(h, id);
    h.input_mut().events.push(Event::PointerMoved(p));
    h.step();
    for pressed in [true, false] {
        h.input_mut().events.push(Event::PointerButton { pos: p, button: PointerButton::Secondary, pressed, modifiers: Modifiers::NONE });
        h.step();
    }
    h.run_steps(3);
}

fn layer_of(h: &Harness<'_, EffectcraftApp>, id: LayerId) -> effectcraft_engine::project::Layer {
    h.state().session.active_comp().unwrap().layer(id).unwrap().clone()
}

fn tree(h: &mut Harness<'_, EffectcraftApp>, id: LayerId) -> String {
    h.state_mut().session.execute("layer.tree", json!({"layer": id.0})).unwrap().to_string()
}

/// Hollistic: the mask count opens the inspector's mask list, where each mask's
/// mode, Invert, eye, lock, name, order and properties are edited, and ✕ deletes it.
#[test]
fn the_mask_list_edits_each_mask() {
    use effectcraft_engine::project::{GroupKind, MaskMode};
    let _turn = render_turn();
    let (mut h, id) = harness(30.0, "/m/a.mp4");
    for shape in ["rect", "ellipse"] {
        h.state_mut().session.execute("layer.addMask", json!({"layer": id.0, "shape": shape})).unwrap();
    }
    h.run_steps(4);
    let uids = |h: &Harness<'_, EffectcraftApp>| layer_of(h, id).masks().unwrap().groups().map(|g| g.uid).collect::<Vec<_>>();
    let (first, second) = (uids(&h)[0], uids(&h)[1]);
    let g = |h: &Harness<'_, EffectcraftApp>, uid: u64| layer_of(h, id).props.find_group(uid).unwrap().clone();
    assert!(has(&h, "effectControls.section.masks"), "the Masks section");
    assert!(!has(&h, &format!("effectControls.group.{second}.mode")), "closed until asked for");
    click(&mut h, "clipInspector.mask.count");
    assert!(has(&h, &format!("effectControls.group.{second}.mode")), "the count opens the list");

    click(&mut h, &format!("effectControls.group.{second}.mode"));
    h.get_by_label("Subtract").click();
    h.run_steps(3);
    click(&mut h, &format!("effectControls.group.{second}.invert"));
    click(&mut h, &format!("effectControls.group.{second}.eye"));
    click(&mut h, &format!("effectControls.group.{second}.lock"));
    let m = g(&h, second);
    assert!(matches!(m.kind, GroupKind::Mask { mode: MaskMode::Subtract, inverted: true, locked: true, .. }), "{:?}", m.kind);
    assert!(!m.enabled, "the eye hides it");
    assert!(tree(&mut h, id).contains("Subtract"));

    // Its properties: twirled open, Feather is an Effect Controls row with a stopwatch.
    click(&mut h, &format!("effectControls.group.{first}.twirl"));
    let feather = g(&h, first).get("feather").unwrap().uid;
    assert!(has(&h, &format!("effectControls.prop.{feather}.value.0")), "Feather's values");
    click(&mut h, &format!("effectControls.prop.{feather}.stopwatch"));
    assert!(!g(&h, first).get("feather").unwrap().keys.is_empty(), "the stopwatch keys it");

    // Rename and move down (right-click), delete (✕).
    right_click(&mut h, &format!("effectControls.group.{first}.name"));
    click(&mut h, &format!("effectControls.group.{first}.menu.rename"));
    assert!(has(&h, &format!("effectControls.group.{first}.nameEdit")), "the name field");
    key(&mut h, Key::A, Modifiers::COMMAND);
    h.input_mut().events.push(Event::Text("Face".into()));
    h.run_steps(2);
    key(&mut h, Key::Enter, Modifiers::NONE);
    assert_eq!(g(&h, first).name, "Face");
    right_click(&mut h, &format!("effectControls.group.{first}.name"));
    click(&mut h, &format!("effectControls.group.{first}.menu.moveDown"));
    assert_eq!(uids(&h), vec![second, first], "moved below the other mask");
    let before = undo_len(&h);
    click(&mut h, &format!("effectControls.group.{first}.delete"));
    assert_eq!(uids(&h), vec![second]);
    assert_eq!(undo_len(&h), before + 1, "one undo step");
}

/// Hollistic: a title's Text Animators section adds an animator, a property and a
/// selector, and the animator's rows key through Effect Controls' stopwatch.
#[test]
fn a_titles_animator_rows_are_in_the_inspector() {
    let _turn = render_turn();
    let (mut h, _) = harness(30.0, "/m/a.mp4");
    let t = LayerId(h.state_mut().session.execute("clip.addTitle", json!({"text": "Hello", "time": 0.0, "duration": 4.0})).unwrap()["layer"].as_u64().unwrap());
    h.state_mut().session.execute("layer.select", json!({"layers": [t.0]})).unwrap();
    h.run_steps(4);
    let animators = |h: &Harness<'_, EffectcraftApp>| layer_of(h, t).props.group("text/animators").map_or(0, |a| a.groups().count());
    let before = animators(&h);
    click(&mut h, "effectControls.section.textAnimators.add");
    h.get_by_label("Opacity").click();
    h.run_steps(3);
    assert_eq!(animators(&h), before + 1, "Add ▸ Opacity adds an animator");
    click(&mut h, "effectControls.section.textAnimators.twirl");
    let anim = layer_of(&h, t).props.group("text/animators").unwrap().groups().last().unwrap().uid;
    assert!(has(&h, &format!("effectControls.group.{anim}.name")), "the animator's row");
    let sel_count = |h: &Harness<'_, EffectcraftApp>| layer_of(h, t).props.find_group(anim).unwrap().sub("selectors").map_or(0, |s| s.groups().count());
    let sels = sel_count(&h);
    click(&mut h, &format!("effectControls.group.{anim}.add"));
    h.get_by_label("Selector: Wiggly").click();
    h.run_steps(3);
    assert_eq!(sel_count(&h), sels + 1, "a wiggly selector");
    click(&mut h, &format!("effectControls.group.{anim}.twirl"));
    let opacity = layer_of(&h, t).props.find_group(anim).unwrap().sub("properties").unwrap().get("opacity").unwrap().uid;
    assert!(has(&h, &format!("effectControls.prop.{opacity}.value")), "the animator's Opacity row");
    click(&mut h, &format!("effectControls.prop.{opacity}.stopwatch"));
    assert!(layer_of(&h, t).props.find(opacity).unwrap().is_animated());
    assert!(tree(&mut h, t).contains("Wiggly"), "the selector in the layer tree");
}

/// Hollistic: a shape clip's Shapes section adds Trim Paths, whose End keys through
/// the stopwatch, and the eye hides a shape item.
#[test]
fn a_shape_clips_groups_are_in_the_inspector() {
    let _turn = render_turn();
    let (mut h, _) = harness(30.0, "/m/a.mp4");
    let sh = LayerId(
        h.state_mut()
            .session
            .execute("clip.addLayer", json!({"kind": "shape", "shape": "star", "color": "#ffd000", "lane": 1, "time": 0.0, "duration": 4.0}))
            .unwrap()["layer"]
            .as_u64()
            .unwrap(),
    );
    h.state_mut().session.execute("layer.select", json!({"layers": [sh.0]})).unwrap();
    h.run_steps(4);
    let items =
        |h: &Harness<'_, EffectcraftApp>| layer_of(h, sh).props.sub("contents").unwrap().groups().map(|g| (g.uid, g.match_id.clone())).collect::<Vec<_>>();
    let n = items(&h).len();
    click(&mut h, "effectControls.section.shapes.add");
    h.get_by_label("Trim Paths").click();
    h.run_steps(3);
    let after = items(&h);
    assert_eq!(after.len(), n + 1, "{after:?}");
    let trim = after.iter().find(|(_, m)| m == "trim").map(|(u, _)| *u).expect("a Trim Paths item");
    click(&mut h, "effectControls.section.shapes.twirl");
    click(&mut h, &format!("effectControls.group.{trim}.twirl"));
    let end = layer_of(&h, sh).props.find_group(trim).unwrap().get("end").unwrap().uid;
    click(&mut h, &format!("effectControls.prop.{end}.stopwatch"));
    assert!(layer_of(&h, sh).props.find(end).unwrap().is_animated(), "Trim Paths' End keys");
    let first = after[0].0;
    click(&mut h, &format!("effectControls.group.{first}.eye"));
    assert!(!layer_of(&h, sh).props.find_group(first).unwrap().enabled, "the eye hides the item");
    assert!(tree(&mut h, sh).contains("Trim"));
}

/// Hollistic: a camera shows its Camera Options (zoom, depth of field, focus
/// distance, aperture) in the inspector.
#[test]
fn a_camera_shows_its_options_in_the_inspector() {
    let _turn = render_turn();
    let (mut h, _) = harness(30.0, "/m/a.mp4");
    let cam = LayerId(h.state_mut().session.execute("layer.newCamera", json!({"name": "Cam", "preset": "50mm"})).unwrap()["layer"].as_u64().unwrap());
    h.state_mut().session.execute("layer.select", json!({"layers": [cam.0]})).unwrap();
    h.run_steps(4);
    assert!(has(&h, "effectControls.section.camera"));
    click(&mut h, "effectControls.section.camera.twirl");
    let l = layer_of(&h, cam);
    for p in ["zoom", "dof", "focusDistance", "aperture"] {
        let uid = l.props.prop(&format!("cameraOptions/{p}")).unwrap().uid;
        assert!(has(&h, &format!("effectControls.prop.{uid}.value")), "{p}");
    }
    let dof = l.props.prop("cameraOptions/dof").unwrap().uid;
    click(&mut h, &format!("effectControls.prop.{dof}.value"));
    assert!(layer_of(&h, cam).props.prop("cameraOptions/dof").unwrap().value.as_bool(), "Depth of Field on");
}

// ------------------------------------------------------------------ clip attributes

/// The footage clip of [`harness`] on V1, a white colour clip on V2 above it and a blue one on V3,
/// the footage clip selected.
fn three_clips() -> (Harness<'static, EffectcraftApp>, LayerId, LayerId, LayerId) {
    let (mut h, base) = harness(30.0, "/m/a.mp4");
    let solid = |h: &mut Harness<'static, EffectcraftApp>, lane: u32, color: &str| {
        let r = h.state_mut().session.execute("clip.addLayer", json!({"kind": "solid", "color": color, "lane": lane, "time": 0.0, "duration": 5.0}));
        LayerId(r.unwrap()["layer"].as_u64().unwrap())
    };
    let above = solid(&mut h, 1, "#ffffff");
    let top = solid(&mut h, 2, "#0000ff");
    h.state_mut().session.execute("layer.select", json!({"layers": [base.0]})).unwrap();
    h.run_steps(4);
    (h, base, above, top)
}

/// Hollistic: the strip's Blend and 3D, and under More the parent and the track matte
/// ("Use clip above as mask", then its brightness), each one undo step.
#[test]
fn the_clip_strip_sets_blend_3d_parent_and_matte() {
    use effectcraft_engine::project::MatteKind;
    let _turn = render_turn();
    let (mut h, base, above, top) = three_clips();
    click(&mut h, "clipInspector.blend");
    click(&mut h, "clipInspector.blend.Multiply");
    assert_eq!(format!("{:?}", layer_of(&h, base).blend_mode), "Multiply");
    let before = undo_len(&h);
    click(&mut h, "clipInspector.switch.threeD");
    assert!(layer_of(&h, base).is_3d(), "3D on");
    assert_eq!(undo_len(&h), before + 1, "one undo step");

    assert!(!has(&h, "clipInspector.parent"), "parent and matte are folded under More");
    click(&mut h, "clipInspector.more");
    click(&mut h, "clipInspector.parent");
    click(&mut h, &format!("clipInspector.parent.layer.{}", top.0));
    assert_eq!(layer_of(&h, base).parent, Some(top));
    click(&mut h, "clipInspector.parent");
    click(&mut h, "clipInspector.parent.none");
    assert_eq!(layer_of(&h, base).parent, None);

    click(&mut h, "clipInspector.matte.above");
    let m = layer_of(&h, base).track_matte.expect("a track matte");
    assert_eq!((m.layer, m.kind), (above, MatteKind::Alpha), "the clip above, by its shape");
    click(&mut h, "clipInspector.matte");
    click(&mut h, "clipInspector.matte.kind.luma");
    assert_eq!(layer_of(&h, base).track_matte.map(|m| m.kind), Some(MatteKind::Luma), "by its brightness");
    click(&mut h, "clipInspector.matte");
    click(&mut h, &format!("clipInspector.matte.layer.{}", top.0));
    assert_eq!(layer_of(&h, base).track_matte.map(|m| (m.layer, m.kind)), Some((top, MatteKind::Luma)), "another clip, same mode");
    click(&mut h, "clipInspector.matte");
    click(&mut h, "clipInspector.matte.none");
    assert!(layer_of(&h, base).track_matte.is_none());
    assert!(tree(&mut h, base).contains("Multiply"), "the blend mode in the layer tree");
}

/// Hollistic: the parent pick whip, dragged onto a clip on the timeline, parents the
/// clip to it.
#[test]
fn the_parent_pick_whip_drops_on_a_timeline_clip() {
    let _turn = render_turn();
    let (mut h, base, _, top) = three_clips();
    click(&mut h, "clipInspector.more");
    let from = center(&h, "clipInspector.parent.pickWhip");
    let to = center(&h, &format!("edit.clip.{}.video", top.0));
    h.input_mut().events.push(Event::PointerMoved(from));
    h.step();
    h.input_mut().events.push(Event::PointerButton { pos: from, button: PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
    h.step();
    for k in 1..=6 {
        let p = from + (to - from) * (k as f32 / 6.0);
        h.input_mut().events.push(Event::PointerMoved(p));
        h.step();
    }
    h.input_mut().events.push(Event::PointerButton { pos: to, button: PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
    h.run_steps(4);
    assert_eq!(layer_of(&h, base).parent, Some(top));
}

/// Hollistic: Keep sharp when scaled shows for a title, not for footage; an
/// adjustment clip has no Adjustment switch (it is one), a footage clip has.
#[test]
fn the_strips_switches_follow_the_clip() {
    let _turn = render_turn();
    let (mut h, base) = harness(30.0, "/m/a.mp4");
    click(&mut h, "clipInspector.more");
    assert!(has(&h, "clipInspector.switch.adjustment") && !has(&h, "clipInspector.switch.collapse"));
    assert!(!has(&h, "clipInspector.switch.fx"), "no effects, no Effects on");
    h.state_mut().session.execute("effect.apply", json!({"effect": "ec.blur.gaussian", "layers": [base.0]})).unwrap();
    h.run_steps(4);
    click(&mut h, "clipInspector.switch.fx");
    assert!(!layer_of(&h, base).switches.effects, "Effects off");
    let t = LayerId(h.state_mut().session.execute("clip.addTitle", json!({"text": "Hi", "time": 0.0, "duration": 2.0})).unwrap()["layer"].as_u64().unwrap());
    h.state_mut().session.execute("layer.select", json!({"layers": [t.0]})).unwrap();
    h.run_steps(4);
    click(&mut h, "clipInspector.switch.collapse");
    assert!(layer_of(&h, t).switches.collapse, "Keep sharp when scaled");
    let adj = LayerId(h.state_mut().session.execute("clip.addAdjustment", json!({"time": 6.0, "duration": 2.0})).unwrap()["layer"].as_u64().unwrap());
    h.state_mut().session.execute("layer.select", json!({"layers": [adj.0]})).unwrap();
    h.run_steps(4);
    assert!(has(&h, "clipInspector.blend"), "an adjustment clip blends");
    assert!(!has(&h, "clipInspector.switch.adjustment"), "an adjustment clip is one already");
    click(&mut h, "clipInspector.label");
    click(&mut h, "clipInspector.label.1");
    assert_ne!(layer_of(&h, adj).label, effectcraft_engine::color::Label::None, "a label colour");
}
