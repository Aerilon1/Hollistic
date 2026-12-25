//! Preserve Pitch in the UI (egui_kittest): the clip inspector's toggle next to
//! Speed flips the setting in one undo step, and the Time Stretch dialog's "Preserve audio pitch"
//! reaches the command (in the Edit view through `clip.speedDuration`).
//!
//! These draw the viewer, so they take turns.

use std::sync::Arc;

use effectcraft_engine::Session;
use effectcraft_engine::project::audio_pitch::preserve_pitch;
use effectcraft_engine::project::{Footage, FootageKind, LayerId};
use effectcraft_engine::time::{FrameRate, Tick};
use effectcraft_ui_egui::EffectcraftApp;
use egui::{Event, Modifiers, PointerButton, Pos2, pos2, vec2};
use egui_kittest::Harness;
use serde_json::json;

/// `*.mp4`: 10 s of picture and sound at 30 fps.
struct Media;
impl effectcraft_engine::Importer for Media {
    fn probe(&self, path: &str) -> std::result::Result<Footage, String> {
        Ok(Footage {
            path: path.to_string(),
            kind: FootageKind::Video,
            width: 64,
            height: 36,
            frame_rate: FrameRate::FPS_30,
            duration: Tick::from_seconds_f64(10.0),
            has_video: true,
            has_audio: true,
            loop_count: 1,
            alpha: effectcraft_engine::project::AlphaMode::Ignore,
            ..Default::default()
        })
    }
}

/// A sequence with one clip of picture and sound, selected, in the Editing workspace.
fn harness(path: &str) -> (Harness<'static, EffectcraftApp>, LayerId) {
    let mut s = Session { importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("project.setup", json!({"name": "Master", "width": 320, "height": 180, "frameRate": 30, "duration": 30})).unwrap();
    let item = s.execute("file.import", json!({"paths": [path]})).unwrap()["items"][0].as_u64().unwrap();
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

fn click(h: &mut Harness<'_, EffectcraftApp>, id: &str) {
    let p = center(h, id);
    h.input_mut().events.push(Event::PointerMoved(p));
    h.input_mut().events.push(Event::PointerButton { pos: p, button: PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
    h.run_steps(1);
    h.input_mut().events.push(Event::PointerButton { pos: p, button: PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
    h.run_steps(4);
}

fn on(h: &Harness<'_, EffectcraftApp>, id: LayerId) -> bool {
    preserve_pitch(h.state().session.active_comp().unwrap().layer(id).unwrap())
}

#[test]
fn the_inspector_toggle_flips_preserve_pitch_in_one_step() {
    let _turn = crate::common::turn();
    let (mut h, id) = harness("ui-pitch-inspector-1410.mp4");
    assert!(!on(&h, id));
    let undo = h.state().session.history.undo.len();
    click(&mut h, "clipInspector.preservePitch");
    assert!(on(&h, id), "on");
    assert_eq!(h.state().session.history.undo.len(), undo + 1, "one undo step");
    click(&mut h, "clipInspector.preservePitch");
    assert!(!on(&h, id), "off again");
}

#[test]
fn the_time_stretch_dialog_checkbox_reaches_the_command() {
    let _turn = crate::common::turn();
    let (mut h, id) = harness("ui-pitch-dialog-1410.mp4");
    effectcraft_ui_egui::panels::key_dialogs::open_time_stretch(h.state_mut()).unwrap();
    h.run_steps(4);
    click(&mut h, "dialog.timeStretch.preservePitch");
    click(&mut h, "dialog.timeStretch.ok");
    assert!(h.state().dialog.is_none(), "the dialog closed");
    assert!(on(&h, id), "Preserve Pitch is on");
    // Opening it again shows the layer's setting; OK without a change leaves it alone.
    effectcraft_ui_egui::panels::key_dialogs::open_time_stretch(h.state_mut()).unwrap();
    h.run_steps(4);
    click(&mut h, "dialog.timeStretch.ok");
    assert!(on(&h, id));
}
