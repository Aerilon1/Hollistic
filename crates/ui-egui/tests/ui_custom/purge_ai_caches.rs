//! Edit ▸ Purge ▸ AI
//! Caches... asks first, with the sizes, and takes only the AI caches.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::mpsc::{Receiver, Sender, TryRecvError};
use std::time::{Duration, Instant};

use effectcraft_cachestore::{Codec, Key, Kind, Store, Stored};
use effectcraft_engine::Session;
use effectcraft_engine::config::MemoryConfig;
use effectcraft_ui_egui::{ControlRequest, Dialog, EffectcraftApp};
use egui::{Event, Modifiers, Pos2, Rect, pos2, vec2};
use egui_kittest::Harness;
use serde_json::{Value, json};

type H = Harness<'static, EffectcraftApp>;

/// One pass, fed the app's queued synthetic input as eframe does.
fn frame(h: &mut H) {
    let ctx = h.ctx.clone();
    let mut raw = std::mem::take(h.input_mut());
    eframe::App::raw_input_hook(h.state_mut(), &ctx, &mut raw);
    *h.input_mut() = raw;
    h.step();
}

fn frames(h: &mut H, n: usize) {
    for _ in 0..n {
        frame(h);
    }
}

/// Sends a control request and steps the app until it replies.
fn call(h: &mut H, tx: &Sender<ControlRequest>, method: &str, params: Value) -> Value {
    let (req, rx): (ControlRequest, Receiver<Value>) = ControlRequest::new(method, params);
    tx.send(req).unwrap();
    let t0 = Instant::now();
    loop {
        frame(h);
        match rx.try_recv() {
            Ok(v) => {
                frames(h, 3);
                return v;
            }
            Err(TryRecvError::Empty) => {}
            Err(e) => panic!("{e}"),
        }
        assert!(t0.elapsed() < Duration::from_secs(30), "no reply to {method}");
    }
}

fn rect(h: &H, id: &str) -> Rect {
    let e = h.state().auto.find(id).unwrap_or_else(|| panic!("no {id}")).clone();
    Rect::from_min_size(pos2(e.rect[0], e.rect[1]), vec2(e.rect[2], e.rect[3]))
}

fn label(h: &H, id: &str) -> String {
    h.state().auto.find(id).map(|e| e.label.clone()).unwrap_or_default()
}

fn click_at(h: &mut H, at: Pos2) {
    h.event(Event::PointerMoved(at));
    frame(h);
    h.event(Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
    frame(h);
    h.event(Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
    frames(h, 3);
}

fn click(h: &mut H, id: &str) {
    // A dialog opened by the previous input sizes itself on its first frame.
    frames(h, 2);
    let at = rect(h, id).center();
    click_at(h, at);
}

fn folder(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("effectcraft-ui-p7-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// A session whose every cache folder is under `dir` (never the user's real ones).
fn cache_session(dir: &Path) -> Session {
    let mut s = Session { config: Some(Arc::new(MemoryConfig::default())), ..Default::default() };
    let path = |name: &str| dir.join(name).to_string_lossy().into_owned();
    s.execute(
        "prefs.set",
        json!({"values": {
            "disk.diskCacheEnabled": true,
            "disk.diskCacheFolder": path("Disk Cache"),
            "disk.diskCacheMaxGb": 50,
            "disk.conformedMediaFolder": path("Conformed Audio"),
            "disk.mediaCacheFolder": path("Media Cache"),
        }}),
    )
    .unwrap();
    s
}

/// Run frames until `done`, giving the cache manager's thread time between them.
fn until(h: &mut H, what: &str, done: impl Fn(&H) -> bool) {
    for _ in 0..400 {
        frame(h);
        if done(h) {
            return;
        }
        std::thread::sleep(Duration::from_millis(25));
    }
    panic!("timed out waiting for {what}");
}

/// The app over `s` with a control channel.
fn app(s: Session) -> (H, Sender<ControlRequest>) {
    let (tx, rx) = std::sync::mpsc::channel();
    let mut h = Harness::builder().with_size(vec2(1400.0, 900.0)).build_eframe(|_| EffectcraftApp::new(s).with_control(rx));
    frames(&mut h, 4);
    h.state_mut().dialog = None;
    frames(&mut h, 2);
    (h, tx)
}

/// Depth maps (two entries) and a render-cache frame, the manager's sizes up to date.
fn filled(name: &str) -> (H, Sender<ControlRequest>, Arc<effectcraft_cachestore::FileStore>, Arc<effectcraft_engine::render::disk_cache::DiskCache>, PathBuf) {
    let dir = folder(name);
    let s = cache_session(&dir);
    let depth = effectcraft_cachestore::store(Kind::Depth).expect("a depth store under the session's cache root");
    depth.wait_indexed();
    for key in [1u128, 2] {
        assert!(matches!(depth.put(Key(key), Codec::RAW, &vec![9u8; 4096]), Stored::Written(_)));
    }
    let dc = s.disk_cache.clone().expect("a disk cache");
    dc.put_frame_now(1, 1, 1, &[1, 2, 3, 4], &effectcraft_engine::render::reads::ReadFiles::default());
    dc.flush();
    let (mut h, tx) = app(s);
    until(&mut h, "the depth maps' size", |h| {
        effectcraft_engine::cache_budget::status(&h.state().session).is_some_and(|st| st.kinds.iter().any(|k| k.kind == Kind::Depth && k.bytes >= 8192))
    });
    (h, tx, depth, dc, dir)
}

/// Edit ▸ Purge ▸ AI Caches... purged 97.5 GB at once, the render cache, conformed
/// audio and waveform peaks with it. The menu entry now asks first, says what goes and what stays,
/// and its Purge takes the AI caches only; Cancel deletes nothing.
#[test]
fn ai_caches_ask_first_and_keep_the_render_cache() {
    let _turn = crate::common::turn();
    let (mut h, tx, depth, dc, dir) = filled("ask");
    // As the menu runs it (`ui.menu.invoke` with the entry's own parameters).
    let r = call(&mut h, &tx, "ui.menu.invoke", json!({"command": "cache.purge", "params": {"kind": "ai"}}));
    assert_eq!(r["result"], json!({"dialog": "purgeCaches"}), "{r}");
    assert_eq!(h.state().dialog, Some(Dialog::PurgeCaches));
    frames(&mut h, 2);
    let q = label(&h, "dialog.purgeCaches.question");
    assert!(q.starts_with("Delete ") && q.ends_with(" of AI caches?"), "{q}");
    let inspect = call(&mut h, &tx, "ui.inspect", json!({}));
    assert_eq!(inspect["result"]["dialog"], "PurgeCaches");
    assert_eq!(depth.usage().entries, 2, "nothing goes before the answer");
    click(&mut h, "dialog.purgeCaches.cancel");
    assert_eq!(h.state().dialog, None);
    assert_eq!((depth.usage().entries, dc.stats().entries), (2, 1), "Cancel deletes nothing");
    // Purge: the depth maps go, the render cache stays.
    call(&mut h, &tx, "ui.menu.invoke", json!({"command": "cache.purge", "params": {"kind": "ai"}}));
    click(&mut h, "dialog.purgeCaches.purge");
    assert_eq!(h.state().dialog, None);
    until(&mut h, "the depth maps to purge", |_| depth.usage().entries == 0);
    assert_eq!(dc.stats().entries, 1, "the render cache isn't an AI cache");
    // An agent's `engine.execute` is never asked.
    assert!(matches!(depth.put(Key(3), Codec::RAW, &[1u8; 64]), Stored::Written(_)));
    let r = call(&mut h, &tx, "engine.execute", json!({"command": "cache.purge", "params": {"wait": true}}));
    assert!(r["result"]["purged"]["depth"].as_u64().is_some(), "{r}");
    assert_eq!(h.state().dialog, None);
    drop(h);
    let _ = std::fs::remove_dir_all(&dir);
}

/// PNGs of the purge prompt for a look:
/// `P7_SHOTS_DIR=<dir> cargo test -p effectcraft-ui-egui --profile gate --test ui_custom -- --ignored purge_ai_caches::shots`.
#[test]
#[ignore = "writes PNG snapshots for a visual check"]
fn shots() {
    let _turn = crate::common::turn();
    let out = std::env::var("P7_SHOTS_DIR").unwrap_or_else(|_| concat!(env!("CARGO_MANIFEST_DIR"), "/../../target/test-out").into());
    std::fs::create_dir_all(&out).unwrap();
    let (mut h, tx, _depth, _dc, dir) = filled("shots");
    call(&mut h, &tx, "ui.menu.invoke", json!({"command": "cache.purge", "params": {"kind": "ai"}}));
    frames(&mut h, 3);
    h.render().expect("render").save(format!("{out}/p7-purge-ai-caches.png")).unwrap();
    click(&mut h, "dialog.purgeCaches.cancel");
    drop(h);
    let _ = std::fs::remove_dir_all(&dir);
}
