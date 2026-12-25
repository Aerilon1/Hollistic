//! AI add-ons — the setup guide and AI Add-ons view (one dialog), the download control
//! beside a feature (the Auto Captions popover) and the first-launch rule, against a synthetic
//! catalog served by a local HTTP server (never the internet): download with progress, the chip,
//! cancel, a checksum failure with Retry, not enough space (the button off, the sentence shown),
//! an add-on that can't be had (no button), and a feature that becomes usable when its download
//! finishes, without reopening it.

use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use effectcraft_components::catalog::{Base, Component, FileSpec, Item, Registry, Source, Tier};
use effectcraft_components::folders::{Folders, Machine};
use effectcraft_components::manager::Manager;
use effectcraft_components::space::{Space, SpaceFn};
use effectcraft_engine::Session;
use effectcraft_engine::captions::speech::{self, RWord, Recognised, Recognizer, Request};
use effectcraft_engine::commands::setup_components;
use effectcraft_ui_egui::panels::addons;
use effectcraft_ui_egui::{Dialog, EffectcraftApp};
use egui::{Event, Modifiers, Pos2, Rect, pos2, vec2};
use egui_kittest::Harness;
use serde_json::json;

/// 4 KiB of `0..=255` repeated, and its SHA-256.
const SMALL_SHA: &str = "c8f5d0341d54d951a71b136e6e2afcb14d11ed8489a7ae126a8fee0df6ecf193";
/// 2 MiB of the same (served slowly), and its SHA-256.
const BIG_SHA: &str = "91d3beb88a9b2f778a6c44a1c53b63d3c79931845a9aef84b3fb414610bd1938";
const WRONG_SHA: &str = "0000000000000000000000000000000000000000000000000000000000000000";
const BIG: u64 = 2 * 1024 * 1024;

fn body(n: usize) -> Vec<u8> {
    (0..n).map(|i| (i % 256) as u8).collect()
}

/// `/small.bin` at once, `/big.bin` in 16 KiB pieces 40 ms apart.
fn serve() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    std::thread::spawn(move || {
        for stream in listener.incoming().flatten() {
            std::thread::spawn(move || answer(stream));
        }
    });
    port
}

fn answer(mut s: TcpStream) {
    let Ok(clone) = s.try_clone() else { return };
    let mut reader = BufReader::new(clone);
    let mut request = String::new();
    if reader.read_line(&mut request).is_err() {
        return;
    }
    loop {
        let mut h = String::new();
        if reader.read_line(&mut h).unwrap_or(0) == 0 || h == "\r\n" {
            break;
        }
    }
    let (data, pause) = match request.split_whitespace().nth(1).unwrap_or("/") {
        "/small.bin" => (body(4096), Duration::ZERO),
        "/big.bin" => (body(BIG as usize), Duration::from_millis(40)),
        _ => {
            let _ = s.write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
            return;
        }
    };
    let head = format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", data.len());
    if s.write_all(head.as_bytes()).is_err() {
        return;
    }
    for chunk in data.chunks(16 * 1024) {
        if s.write_all(chunk).is_err() {
            return;
        }
        if !pause.is_zero() {
            std::thread::sleep(pause);
        }
    }
}

fn leak(s: String) -> &'static str {
    Box::leak(s.into_boxed_str())
}

fn file(id: &'static str, path: &'static str, size: u64, sha: &'static str, source: Source) -> Item {
    Item::File { file: FileSpec { id, registry: Registry::Worker, path, base: Base::Models, size, sha256: Some(sha) }, source }
}

fn component(id: &'static str, name: &'static str, tier: Tier, needs: &'static [&'static str], items: Vec<Item>) -> Component {
    Component {
        id,
        name,
        what_for: "A test part.",
        features: &[],
        commands: &[],
        tier,
        licence: None,
        needs,
        needs_nvidia: false,
        items: Box::leak(items.into_boxed_slice()),
        small_card_items: None,
    }
}

/// The AI libraries and Auto captions (small), Upscaling (big, slow), Face finder (a wrong
/// checksum), Speaker finder (later) and Auto cutout (no source: can't be had).
fn catalog(port: u16) -> &'static [Component] {
    let url = |p: &str| Source::Url(leak(format!("http://127.0.0.1:{port}/{p}")));
    Box::leak(
        vec![
            component("runtime", "AI libraries", Tier::RequiredForAi, &[], vec![file("rt", "rt/rt.bin", 4096, SMALL_SHA, url("small.bin"))]),
            component("captions", "Auto captions", Tier::Recommended, &["runtime"], vec![file("cap", "cap/model.bin", 4096, SMALL_SHA, url("small.bin"))]),
            component("upscale", "Upscaling", Tier::Recommended, &[], vec![file("up", "up/big.bin", BIG, BIG_SHA, url("big.bin"))]),
            component("faces", "Face finder", Tier::Recommended, &[], vec![file("face", "face/face.bin", 4096, WRONG_SHA, url("small.bin"))]),
            component("speakers", "Speaker finder", Tier::Later, &[], vec![file("spk", "spk/spk.bin", 4096, SMALL_SHA, url("small.bin"))]),
            component("cutout", "Auto cutout", Tier::Later, &[], vec![file("cut", "cut/cut.bin", 4096, SMALL_SHA, Source::Manual)]),
        ]
        .into_boxed_slice(),
    )
}

struct Setup {
    dir: PathBuf,
    models: PathBuf,
    manager: Manager,
    h: Harness<'static, EffectcraftApp>,
}

impl Drop for Setup {
    fn drop(&mut self) {
        self.manager.cancel(None);
        self.manager.wait_idle(Duration::from_secs(10));
        setup_components::install(None);
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

/// A manager over the test catalog (`free` bytes free on a 2 TB drive) installed for the
/// process, and the app at `size`.
fn setup(name: &str, free: u64, size: egui::Vec2) -> Setup {
    let dir = std::env::temp_dir().join(format!("effectcraft-ui-addons-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let models = dir.join("models");
    std::fs::create_dir_all(&models).unwrap();
    let folders = Folders { models: Some(models.clone()), downloads: Some(dir.join("downloads")), ..Folders::default() };
    let space: SpaceFn = Arc::new(move |_: &Path| Some(Space { free, total: 2_000_000_000_000 }));
    let manager = Manager::new(catalog(serve()), folders, Machine { nvidia: Some(true), vram: Some(8 << 30) }, space);
    setup_components::install(Some(manager.clone()));
    let mut s = Session::default();
    s.execute("project.setup", json!({"name": "Add-ons", "width": 320, "height": 180, "frameRate": 30, "duration": 10})).unwrap();
    let mut h = Harness::builder().with_size(size).build_eframe(|_| EffectcraftApp::new(s));
    h.run_steps(4);
    h.state_mut().dialog = None;
    Setup { dir, models, manager, h }
}

fn rect(h: &Harness<'_, EffectcraftApp>, id: &str) -> Rect {
    let e = h.state().auto.find(id).unwrap_or_else(|| panic!("no {id}: {:?}", ids(h, "addons"))).clone();
    Rect::from_min_size(pos2(e.rect[0], e.rect[1]), vec2(e.rect[2], e.rect[3]))
}

fn ids(h: &Harness<'_, EffectcraftApp>, prefix: &str) -> Vec<(String, String)> {
    h.state().auto.previous.iter().filter(|e| e.id.contains(prefix)).map(|e| (e.id.clone(), e.label.clone())).collect()
}

fn has(h: &Harness<'_, EffectcraftApp>, id: &str) -> bool {
    h.state().auto.previous.iter().any(|e| e.id == id)
}

fn label(h: &Harness<'_, EffectcraftApp>, id: &str) -> String {
    h.state().auto.previous.iter().find(|e| e.id == id).map(|e| e.label.clone()).unwrap_or_default()
}

fn click_at(h: &mut Harness<'_, EffectcraftApp>, at: Pos2) {
    h.event(Event::PointerMoved(at));
    h.step();
    h.event(Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
    h.step();
    h.event(Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
    h.run_steps(2);
}

fn click(h: &mut Harness<'_, EffectcraftApp>, id: &str) {
    let at = rect(h, id).center();
    click_at(h, at);
}

fn wait(h: &mut Harness<'_, EffectcraftApp>, what: &str, mut done: impl FnMut(&Harness<'_, EffectcraftApp>) -> bool) {
    let deadline = Instant::now() + Duration::from_secs(60);
    loop {
        h.step();
        if done(h) {
            return;
        }
        assert!(Instant::now() < deadline, "timed out waiting for {what}: {:?}", ids(h, "addons"));
        std::thread::sleep(Duration::from_millis(20));
    }
}

fn invoke(h: &mut Harness<'_, EffectcraftApp>, id: &str) {
    let ctx = h.ctx.clone();
    effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, id, json!({})).unwrap();
    h.run_steps(3);
}

/// The guide: Download recommended asks first (the total and the free space), then downloads
/// the AI libraries and the rest one at a time with progress and the chip; Cancel stops a slow
/// one; a wrong checksum fails with Retry; a part that can't be had has no button; Skip for now
/// marks the guide done.
#[test]
fn the_guide_downloads_cancels_fails_with_retry_and_closes() {
    let _turn = crate::common::turn();
    let mut t = setup("guide", 1_000_000_000_000, vec2(1366.0, 768.0));
    let h = &mut t.h;
    invoke(h, "setup.guide");
    assert_eq!(h.state().dialog, Some(Dialog::Addons));
    for id in ["addons.dialog", "addons.recommended", "addons.skip", "addons.later", "addons.runtime.download", "addons.captions.download"] {
        assert!(has(h, id), "{id}: {:?}", ids(h, "addons"));
    }
    assert_eq!(label(h, "addons.runtime.download"), "Download (5 KB)");
    // Auto captions needs the AI libraries: they come along, in the size and the note.
    assert_eq!(label(h, "addons.captions.download"), "Download (9 KB)");
    assert!(label(h, "addons.captions.state").contains("Also gets AI libraries (5 KB)"), "{}", label(h, "addons.captions.state"));
    // Can't be had: no button, the reason.
    click(h, "addons.later");
    assert!(label(h, "addons.cutout.state").starts_with("Not available: "), "{}", label(h, "addons.cutout.state"));
    assert!(!has(h, "addons.cutout.download"));
    assert!(has(h, "addons.speakers.download"));
    // Download recommended: first the total and the room for it.
    click(h, "addons.recommended");
    assert!(label(h, "addons.recommended.space").contains("enough room"), "{}", label(h, "addons.recommended.space"));
    click(h, "addons.recommended.confirm");
    // The small ones arrive; the slow one shows its progress, the chip and the queue line.
    wait(h, "the libraries and captions", |h| label(h, "addons.runtime.state") == "Installed" && label(h, "addons.captions.state") == "Installed");
    assert_eq!(std::fs::metadata(t.models.join("cap").join("model.bin")).map(|m| m.len()).ok(), Some(4096));
    wait(h, "the slow download", |h| label(h, "addons.upscale.state").starts_with("Downloading ") && has(h, "addons.upscale.cancel"));
    assert!(has(h, "addons.chip") && label(h, "addons.queued").starts_with("Downloading "), "{:?}", ids(h, "addons"));
    click(h, "addons.upscale.cancel");
    wait(h, "the cancel", |h| has(h, "addons.upscale.download"));
    // The wrong checksum: Failed with Retry.
    wait(h, "the failure", |h| label(h, "addons.faces.state").starts_with("Failed: ") && has(h, "addons.faces.retry"));
    wait(h, "the queue to empty", |h| !has(h, "addons.chip"));
    assert!(!t.models.join("up").join("big.bin").exists(), "the cancelled download left its file");
    // Skip for now: closed, and the guide is done.
    click(h, "addons.skip");
    assert_eq!(h.state().dialog, None);
    assert!(!h.state().session.prefs.setup.guide_due());
}

/// Not enough room: the button is off and says why in a sentence; nothing is queued.
#[test]
fn not_enough_space_turns_the_download_off_with_the_sentence() {
    let _turn = crate::common::turn();
    let mut t = setup("space", 1_000, vec2(1920.0, 1080.0));
    let h = &mut t.h;
    invoke(h, "setup.addons");
    let why = label(h, "addons.upscale.state");
    assert!(why.starts_with("Not enough space: Upscaling needs ") && why.contains("Free up space"), "{why}");
    click(h, "addons.upscale.download");
    h.run_steps(3);
    assert!(!t.manager.status().busy, "a download that doesn't fit started");
    // The manager view: the folder and its free space, Change folder… and Close.
    assert!(label(h, "addons.folder").starts_with("Saved in "), "{}", label(h, "addons.folder"));
    assert!(has(h, "addons.folder.change") && has(h, "addons.close") && has(h, "addons.expert"));
    click(h, "addons.close");
    assert_eq!(h.state().dialog, None);
    // (Closing AI Add-ons doesn't count as finishing the guide.)
    assert!(h.state().session.prefs.setup.guide_due());
}

/// The guide shows by itself once, at the first start, and never for agents (`--control`).
#[test]
fn the_guide_shows_once_and_not_for_agents() {
    let _turn = crate::common::turn();
    let mut t = setup("first", 1_000_000_000_000, vec2(1366.0, 768.0));
    let h = &mut t.h;
    assert!(!addons::first_launch(h.state_mut(), true), "an agent got the guide");
    assert_eq!(h.state().dialog, None);
    assert!(addons::first_launch(h.state_mut(), false));
    h.run_steps(3);
    assert_eq!(h.state().dialog, Some(Dialog::Addons));
    h.event(Event::Key { key: egui::Key::Escape, physical_key: None, pressed: true, repeat: false, modifiers: Modifiers::NONE });
    h.run_steps(3);
    assert_eq!(h.state().dialog, None);
    assert!(!addons::first_launch(h.state_mut(), false), "the guide came back");
    // Asked for, it still opens.
    invoke(h, "setup.guide");
    assert_eq!(h.state().dialog, Some(Dialog::Addons));
}

/// A recogniser that works once the captions file is there.
struct NeedsFile(PathBuf);
impl Recognizer for NeedsFile {
    fn check(&self) -> Result<(), String> {
        if self.0.is_file() { Ok(()) } else { Err("the captions model isn't there".into()) }
    }
    fn recognise(&self, _: &Request, _: &dyn Fn(f64, &str) -> bool) -> Result<Recognised, String> {
        Ok(Recognised { words: vec![RWord { text: "Hi.".into(), start: 0.0, end: 0.5, conf: 0.9 }], ..Default::default() })
    }
    fn align(&self, _: &Path, _: &[String], _: &str) -> Result<Vec<Option<(f64, f64, f32)>>, String> {
        Ok(vec![])
    }
    fn models(&self) -> Vec<(String, bool, u32)> {
        vec![]
    }
}

/// The Auto Captions popover offers its download (with the AI libraries) instead of Generate; once
/// it is in, Generate is there without reopening the popover.
#[test]
fn the_captions_popover_offers_its_download_and_follows_it() {
    let _turn = crate::common::turn();
    let mut t = setup("popover", 1_000_000_000_000, vec2(1366.0, 768.0));
    speech::install(Some(Arc::new(NeedsFile(t.models.join("cap").join("model.bin")))));
    let h = &mut t.h;
    let ctx = h.ctx.clone();
    effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, "captions.openPopover", json!({"scope": "all"})).unwrap();
    h.run_steps(4);
    let dl = "captions.popover.addons.captions.download";
    assert!(has(h, dl), "{:?}", ids(h, "captions.popover"));
    assert!(!has(h, "captions.popover.generate"), "Generate before the model is there");
    click(h, dl);
    wait(h, "the download", |h| !has(h, dl) && has(h, "captions.popover.generate"));
    assert!(!has(h, "captions.popover.problem"), "{}", label(h, "captions.popover.problem"));
    speech::install(None);
}

/// A failure that names a missing add-on gets its Download button beside the message.
#[test]
fn a_message_naming_a_missing_add_on_gets_the_button() {
    let _turn = crate::common::turn();
    let mut t = setup("toast", 1_000_000_000_000, vec2(1366.0, 768.0));
    let h = &mut t.h;
    h.state_mut().ui.status = "captions.generate: Auto captions needs a 1.6 GB download first.".into();
    h.run_steps(3);
    assert!(has(h, "toast.addons.captions"), "{:?}", ids(h, "toast"));
    click(h, "toast.addons.captions");
    assert_eq!(h.state().dialog, Some(Dialog::Addons));
    wait(h, "the download", |h| label(h, "addons.captions.state") == "✓ Installed");
}

/// Pictures of the guide and AI Add-ons for a look at the layout:
/// `cargo test -p effectcraft-ui-egui --test ui_custom -- --ignored addons::snapshot`.
#[test]
#[ignore = "writes PNG snapshots for a visual check"]
fn snapshot() {
    let _turn = crate::common::turn();
    for (w, hgt) in [(1366.0, 768.0), (1920.0, 1080.0)] {
        let mut t = setup("snap", 1_000_000_000_000, vec2(w, hgt));
        let h = &mut t.h;
        invoke(h, "setup.guide");
        click(h, "addons.later");
        h.run_steps(4);
        let out = PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../../target/test-out")).join(format!("addons_guide_{w}.png"));
        std::fs::create_dir_all(out.parent().unwrap()).unwrap();
        h.render().expect("render").save(&out).unwrap();
    }
}
