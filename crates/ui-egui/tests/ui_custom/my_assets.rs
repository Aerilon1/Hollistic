//! Hollistic: My Assets: the Library's My Assets tab (empty state, the row, double-click to add at
//! the playhead, the "Add to every new project" switch) and the Project panel's Star to My Assets.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use effectcraft_engine::Session;
use effectcraft_engine::config::DirConfig;
use effectcraft_engine::project::{Footage, FootageKind, ItemId};
use effectcraft_engine::time::{FrameRate, Tick};
use effectcraft_ui_egui::EffectcraftApp;
use effectcraft_ui_egui::dock::PanelKind;
use egui::{Event, Modifiers, PointerButton, Pos2, pos2, vec2};
use egui_kittest::Harness;
use serde_json::json;

/// `*.wav`: 2 s of sound.
struct Media;
impl effectcraft_engine::Importer for Media {
    fn probe(&self, path: &str) -> std::result::Result<Footage, String> {
        Ok(Footage {
            path: path.to_string(),
            kind: FootageKind::Audio,
            width: 64,
            height: 36,
            frame_rate: FrameRate::FPS_30,
            duration: Tick::from_seconds_f64(2.0),
            has_video: false,
            has_audio: true,
            loop_count: 1,
            ..Default::default()
        })
    }
}

fn scratch() -> PathBuf {
    static N: AtomicUsize = AtomicUsize::new(0);
    let d = std::env::temp_dir().join(format!("hollistic-ui-my-assets-{}-{}", std::process::id(), N.fetch_add(1, Ordering::Relaxed)));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn session(dir: &std::path::Path) -> (Session, String) {
    let mut s = Session { importer: Some(Arc::new(Media)), config: Some(Arc::new(DirConfig::new(dir.join("config")))), ..Default::default() };
    s.execute("project.setup", json!({"name": "Master", "width": 320, "height": 180, "frameRate": 30, "duration": 60})).unwrap();
    s.execute("time.set", json!({"time": 3.0})).unwrap();
    let wav = dir.join("music bed.wav");
    std::fs::write(&wav, b"RIFF").unwrap();
    (s, wav.to_string_lossy().into_owned())
}

fn build(s: Session, panel: Option<PanelKind>) -> Harness<'static, EffectcraftApp> {
    let mut app = EffectcraftApp::new(s);
    if let Some(p) = panel {
        app.show_panel(p);
    }
    let mut h = Harness::builder().with_size(vec2(1400.0, 900.0)).build_eframe(|_| app);
    h.run_steps(5);
    h
}

fn has(h: &Harness<'_, EffectcraftApp>, id: &str) -> bool {
    h.state().auto.find(id).is_some()
}

fn centre(h: &Harness<'_, EffectcraftApp>, id: &str) -> Pos2 {
    let e = h.state().auto.find(id).unwrap_or_else(|| panic!("no {id}")).clone();
    pos2(e.rect[0] + e.rect[2] / 2.0, e.rect[1] + e.rect[3] / 2.0)
}

fn click_at(h: &mut Harness<'_, EffectcraftApp>, at: Pos2, button: PointerButton) {
    h.event(Event::PointerMoved(at));
    h.step();
    h.event(Event::PointerButton { pos: at, button, pressed: true, modifiers: Modifiers::NONE });
    h.step();
    h.event(Event::PointerButton { pos: at, button, pressed: false, modifiers: Modifiers::NONE });
    h.run_steps(3);
}

fn click(h: &mut Harness<'_, EffectcraftApp>, id: &str) {
    let at = centre(h, id);
    click_at(h, at, PointerButton::Primary);
}

fn assets(h: &mut Harness<'_, EffectcraftApp>) -> Vec<serde_json::Value> {
    h.state_mut().session.execute("myAssets.list", json!({})).unwrap()["assets"].as_array().unwrap().clone()
}

#[test]
fn the_my_assets_tab_explains_how_to_star_then_adds_an_asset_at_the_playhead() {
    let dir = scratch();
    let (s, wav) = session(&dir);
    let mut h = build(s, Some(PanelKind::EffectsPresets));
    assert!(has(&h, "page.myAssets"), "lite §5: My Assets is a tab of the Effects panel");
    click(&mut h, "page.myAssets");
    assert!(has(&h, "library.myAssets.empty") && has(&h, "library.myAssets.add") && has(&h, "library.myAssets.folder"));
    let id = h.state_mut().session.execute("myAssets.add", json!({"path": wav})).unwrap()["asset"]["id"].as_str().unwrap().to_string();
    effectcraft_ui_egui::panels::my_assets::refresh();
    h.run_steps(3);
    assert!(!has(&h, "library.myAssets.empty"));
    let row = format!("library.myAsset.{id}");
    assert_eq!(h.state().auto.find(&row).unwrap().label, "music bed");
    assert!(has(&h, &format!("{row}.auto")) && has(&h, &format!("{row}.more")));
    // The switch.
    click(&mut h, &format!("{row}.auto"));
    assert_eq!(assets(&mut h)[0]["autoAdd"], true);
    // Double-click: at the playhead, in one undo step.
    let undo = h.state().session.history.undo.len();
    let at = centre(&h, &row) + vec2(-40.0, -14.0);
    h.event(Event::PointerMoved(at));
    h.step();
    for pressed in [true, false, true, false] {
        h.input_mut().events.push(Event::PointerButton { pos: at, button: PointerButton::Primary, pressed, modifiers: Modifiers::NONE });
    }
    h.run_steps(3);
    let c = h.state().session.active_comp().unwrap();
    assert_eq!(c.layers.len(), 1, "{:?}", h.state().ui.status);
    assert_eq!(c.layers[0].in_point, Tick::from_seconds_f64(3.0));
    assert_eq!(h.state().session.history.undo.len(), undo + 1);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn the_project_panel_stars_a_footage_item() {
    let dir = scratch();
    let (mut s, wav) = session(&dir);
    let item = ItemId(s.execute("file.import", json!({"paths": [wav]})).unwrap()["items"][0].as_u64().unwrap());
    s.execute("project.select", json!({"items": []})).unwrap();
    let mut h = build(s, None);
    let at = centre(&h, &format!("project.item.{}.name", item.0));
    click_at(&mut h, at, PointerButton::Secondary);
    let star = h.state().auto.find("project.context.starToMyAssets").unwrap_or_else(|| panic!("no star item")).clone();
    assert_eq!(star.label, "Star to My Assets");
    click(&mut h, "project.context.starToMyAssets");
    let list = assets(&mut h);
    assert_eq!(list.len(), 1, "{:?}", h.state().ui.status);
    assert_eq!(list[0]["kind"], "audio");
    // The menu now says it is starred.
    h.run_steps(3);
    click_at(&mut h, at, PointerButton::Secondary);
    assert_eq!(h.state().auto.find("project.context.starToMyAssets").map(|e| e.label.clone()).as_deref(), Some("★ In My Assets"));
    let _ = std::fs::remove_dir_all(&dir);
}
