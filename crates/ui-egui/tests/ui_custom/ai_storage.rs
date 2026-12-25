//! AI Add-ons ▸ Details for experts ▸ Disk caches (it was Window ▸ AI Engine ▸ Storage; egui_kittest): the sizes of the caches as the
//! manager last saw them, Purge per kind, the Limit and floor fields (`cache.setLimits`), and the
//! tab's wording when the disk caches are off. The session keeps every cache folder in a temp
//! folder (never the user's real ones).

use std::path::{Path, PathBuf};
use std::sync::Arc;

use effectcraft_cachestore::{Codec, Key, Kind, Store, Stored};
use effectcraft_engine::Session;
use effectcraft_engine::config::MemoryConfig;
use effectcraft_ui_egui::EffectcraftApp;
use egui::{Event, Modifiers, Pos2, Rect, pos2, vec2};
use egui_kittest::Harness;
use serde_json::json;

/// The tests share the process-wide cache manager and cache root: they take turns.
static TURN: crate::common::Turn = crate::common::Turn;

fn rect(h: &Harness<'_, EffectcraftApp>, id: &str) -> Rect {
    let e = h.state().auto.find(id).unwrap_or_else(|| panic!("no {id}")).clone();
    Rect::from_min_size(pos2(e.rect[0], e.rect[1]), vec2(e.rect[2], e.rect[3]))
}

fn label(h: &Harness<'_, EffectcraftApp>, id: &str) -> String {
    h.state().auto.find(id).map(|e| e.label.clone()).unwrap_or_default()
}

fn click_at(h: &mut Harness<'_, EffectcraftApp>, at: Pos2) {
    h.event(Event::PointerMoved(at));
    h.step();
    h.event(Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
    h.step();
    h.event(Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
    h.run_steps(3);
}

fn click(h: &mut Harness<'_, EffectcraftApp>, id: &str) {
    let at = rect(h, id).center();
    click_at(h, at);
}

/// Replace a text field's content and press Enter.
fn type_into(h: &mut Harness<'_, EffectcraftApp>, id: &str, text: &str) {
    click(h, id);
    for pressed in [true, false] {
        h.event(Event::Key { key: egui::Key::A, physical_key: None, pressed, repeat: false, modifiers: Modifiers::COMMAND });
    }
    h.step();
    h.event(Event::Text(text.into()));
    h.step();
    h.key_press(egui::Key::Enter);
    h.run_steps(4);
}

fn folder(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("effectcraft-ui-ai-storage-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// A session with a settings store and every cache folder under `dir`.
fn session(dir: &Path, max_gb: u32) -> Session {
    let mut s = Session { config: Some(Arc::new(MemoryConfig::default())), ..Default::default() };
    let path = |name: &str| dir.join(name).to_string_lossy().into_owned();
    s.execute(
        "prefs.set",
        json!({"values": {
            "disk.diskCacheEnabled": true,
            "disk.diskCacheFolder": path("Disk Cache"),
            "disk.diskCacheMaxGb": max_gb,
            "disk.conformedMediaFolder": path("Conformed Audio"),
            "disk.mediaCacheFolder": path("Media Cache"),
        }}),
    )
    .unwrap();
    s
}

/// The app with AI Add-ons open on Details for experts.
fn harness(s: Session) -> Harness<'static, EffectcraftApp> {
    let mut h = Harness::builder().with_size(vec2(1200.0, 3600.0)).build_eframe(|_| EffectcraftApp::new(s));
    h.run_steps(4);
    crate::common::open_ai_expert(&mut h);
    h
}

/// Run frames until `done`, giving the cache manager's thread time between them.
fn until(h: &mut Harness<'_, EffectcraftApp>, what: &str, done: impl Fn(&Harness<'_, EffectcraftApp>) -> bool) {
    for _ in 0..400 {
        h.step();
        if done(h) {
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(25));
    }
    panic!("timed out waiting for {what}");
}

#[test]
fn storage_lists_sizes_and_purges_one_kind() {
    let _turn = TURN.lock().unwrap_or_else(|p| p.into_inner());
    let dir = folder("sizes");
    let s = session(&dir, 50);
    // Two entries in the depth store (the cache root is the session's Disk Cache folder).
    let depth = effectcraft_cachestore::store(Kind::Depth).expect("a depth store under the session's cache root");
    depth.wait_indexed();
    for key in [1u128, 2] {
        assert!(matches!(depth.put(Key(key), Codec::RAW, &vec![9u8; 4096]), Stored::Written(_)));
    }
    let bytes = depth.usage().bytes;
    assert!((8192..1 << 20).contains(&bytes), "{bytes}");
    let mut h = harness(s);
    let shown = format!("{} KB", bytes / 1024);
    until(&mut h, "the depth size", |h| label(h, "aiFrames.storage.depth.size") == shown);
    assert_eq!(label(&h, "aiFrames.storage.depth.entries"), "2 entries");
    assert!(label(&h, "aiFrames.storage.total").contains(" of 50 GB"), "{}", label(&h, "aiFrames.storage.total"));
    // Every kind has its row; the render cache's says it holds the mattes too.
    for kind in Kind::ALL {
        let id = kind.id();
        for part in ["size", "entries", "floor", "oldest", "purge", "open"] {
            assert!(h.state().auto.find(&format!("aiFrames.storage.{id}.{part}")).is_some(), "no {id}.{part}");
        }
    }
    assert!(h.state().auto.find("aiFrames.storage.purgeAll").is_some());
    assert!(label(&h, "aiFrames.storage.render.purge").starts_with("Purge Render cache"));
    // Purge empties only that kind, right away; the sizes follow with the manager's next pass.
    let other = effectcraft_cachestore::store(Kind::Thumbs).expect("a thumbs store");
    other.wait_indexed();
    assert!(matches!(other.put(Key(7), Codec::RAW, &[1u8; 100]), Stored::Written(_)));
    // (A background refresh of the sizes can move the row between finding it and the click.)
    for _ in 0..20 {
        click(&mut h, "aiFrames.storage.depth.purge");
        if depth.usage().entries == 0 {
            break;
        }
    }
    assert_eq!(depth.usage().entries, 0);
    assert!(other.contains(Key(7)), "another kind was purged too");
    until(&mut h, "the depth size to drop", |h| label(h, "aiFrames.storage.depth.size") == "0 B");
    assert_eq!(label(&h, "aiFrames.storage.depth.entries"), "0 entries");
    drop(h);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn the_limit_and_floor_fields_run_set_limits() {
    let _turn = TURN.lock().unwrap_or_else(|p| p.into_inner());
    let dir = folder("limits");
    let s = session(&dir, 50);
    let mut h = harness(s);
    until(&mut h, "the budget line", |h| label(h, "aiFrames.storage.total").contains(" of 50 GB"));
    // The Limit field is the Maximum Disk Cache Size setting.
    type_into(&mut h, "aiFrames.storage.limit", "20");
    assert_eq!(h.state().session.prefs.disk.disk_cache_max_gb, 20);
    until(&mut h, "the new limit", |h| label(h, "aiFrames.storage.total").contains(" of 20 GB"));
    // A floor goes to cache.json.
    type_into(&mut h, "aiFrames.storage.depth.floor", "3.5");
    let file = h.state().session.config.as_ref().and_then(|c| c.read("cache.json")).expect("cache.json written");
    let v: serde_json::Value = serde_json::from_str(&file).unwrap();
    assert_eq!(v["floorsGb"]["depth"], 3.5, "{file}");
    // A value that is not a number changes nothing; neither does leaving the field as it was.
    type_into(&mut h, "aiFrames.storage.limit", "lots");
    assert_eq!(h.state().session.prefs.disk.disk_cache_max_gb, 20);
    type_into(&mut h, "aiFrames.storage.limit", "20");
    assert_eq!(h.state().session.prefs.disk.disk_cache_max_gb, 20);
    // A limit out of range is refused with the reason in the status bar.
    type_into(&mut h, "aiFrames.storage.limit", "0");
    assert_eq!(h.state().session.prefs.disk.disk_cache_max_gb, 20);
    assert!(h.state().ui.status.contains("totalGb"), "{}", h.state().ui.status);
    drop(h);
    let _ = std::fs::remove_dir_all(&dir);
}

/// The render cache's row says "Trimming…" while its background trimmer deletes
/// the least recently used entries.
#[test]
fn the_render_row_says_when_it_trims() {
    let _turn = TURN.lock().unwrap_or_else(|p| p.into_inner());
    let dir = folder("trim");
    let s = session(&dir, 50);
    let dc = s.disk_cache.clone().expect("a disk cache");
    for k in 0..3000u128 {
        dc.put_frame_now(k, 1, 1, &[1, 2, 3, 4], &effectcraft_engine::render::reads::ReadFiles::default());
    }
    let mut h = harness(s);
    assert!(h.state().auto.find("aiFrames.storage.render.trimming").is_none());
    // 3000 entries go 64 at a time, 20 ms apart: about a second of trimming.
    dc.set_max_bytes(1);
    h.run_steps(2);
    assert_eq!(label(&h, "aiFrames.storage.render.trimming"), "Trimming…");
    dc.flush();
    h.run_steps(2);
    assert!(h.state().auto.find("aiFrames.storage.render.trimming").is_none(), "done trimming");
    drop(h);
    let _ = std::fs::remove_dir_all(&dir);
}
