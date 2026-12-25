//! AI Add-ons ▸ Details for experts (it was Window ▸ AI Engine): the frame engine's model table (state from the worker's
//! `check`, Download disabled without a source, Download / Cancel with progress against a local
//! HTTP server), the memory meter and Free GPU Memory (`unload`), all against the CPU build of
//! the ML worker (egui_kittest). Skipped when that build isn't there
//! (`cargo build -p effectcraft-ml-worker`).

#[allow(unused_imports)]
use crate::common::DockTest as _;
#[allow(unused_imports)]
use effectcraft_ui_egui::dock::WorkspaceExt as _;
use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::time::{Duration, Instant};

use effectcraft_aibridge::worker::MlHost;
use effectcraft_engine::Session;
use effectcraft_ui_egui::EffectcraftApp;
use egui::{Event, Modifiers, Pos2, Rect, pos2, vec2};
use egui_kittest::Harness;
use serde_json::json;

/// The tests share the process-wide worker host.
static HOST: crate::common::Turn = crate::common::Turn;

/// 4 KiB of `0..=255` repeated, and its SHA-256.
const SMALL_SHA: &str = "c8f5d0341d54d951a71b136e6e2afcb14d11ed8489a7ae126a8fee0df6ecf193";
/// 2 MiB of the same, and its SHA-256 (served slowly).
const BIG_SHA: &str = "91d3beb88a9b2f778a6c44a1c53b63d3c79931845a9aef84b3fb414610bd1938";

fn body(n: usize) -> Vec<u8> {
    (0..n).map(|i| (i % 256) as u8).collect()
}

/// A tiny HTTP server: `/small.onnx` at once, `/big.onnx` in 16 KiB pieces 40 ms apart.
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
        "/small.onnx" => (body(4096), Duration::ZERO),
        "/big.onnx" => (body(2 * 1024 * 1024), Duration::from_millis(40)),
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

fn rect(h: &Harness<'_, EffectcraftApp>, id: &str) -> Rect {
    let e = h.state().auto.find(id).unwrap_or_else(|| panic!("no {id}")).clone();
    Rect::from_min_size(pos2(e.rect[0], e.rect[1]), vec2(e.rect[2], e.rect[3]))
}

fn label(h: &Harness<'_, EffectcraftApp>, id: &str) -> String {
    h.state().auto.find(id).map(|e| e.label.clone()).unwrap_or_default()
}

fn click(h: &mut Harness<'_, EffectcraftApp>, at: Pos2) {
    h.event(Event::PointerMoved(at));
    h.step();
    h.event(Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
    h.step();
    h.event(Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
    h.run_steps(2);
}

fn click_id(h: &mut Harness<'_, EffectcraftApp>, id: &str) {
    let at = rect(h, id).center();
    click(h, at);
}

/// AI Add-ons ▸ Details for experts, where the model table and the memory meter are (the
/// AI Engine panel's Models and System tabs before).
fn show(h: &mut Harness<'_, EffectcraftApp>, _tab: &str) {
    if h.state().dialog != Some(effectcraft_ui_egui::Dialog::Addons) || !effectcraft_ui_egui::panels::addons::expert_open(h.state()) {
        crate::common::open_ai_expert(h);
    }
}

/// Step the app until `done` holds (the worker answers on its own threads).
fn wait(h: &mut Harness<'_, EffectcraftApp>, what: &str, mut done: impl FnMut(&Harness<'_, EffectcraftApp>) -> bool) {
    let deadline = Instant::now() + Duration::from_secs(60);
    loop {
        h.step();
        if done(h) {
            return;
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for {what}: {:?}",
            h.state()
                .auto
                .query("aiMemory")
                .iter()
                .chain(h.state().auto.query("aiModels.note").iter())
                .map(|e| (e.id.clone(), e.label.clone()))
                .collect::<Vec<_>>()
        );
        std::thread::sleep(Duration::from_millis(15));
    }
}

struct Setup {
    dir: PathBuf,
    models: PathBuf,
    harness: Harness<'static, EffectcraftApp>,
}

/// A runtime folder with a registry of two test models served from `port`, the CPU worker, and
/// AI Add-ons open on Details for experts. `None` without a worker build.
fn setup(name: &str, port: u16, mirror: Option<&str>) -> Option<Setup> {
    setup_idle(name, port, mirror, None)
}

/// [`setup`] with the worker's idle time in seconds (`runtime.json`'s `idleSecs`).
fn setup_idle(name: &str, port: u16, mirror: Option<&str>, idle: Option<u64>) -> Option<Setup> {
    let dir = std::env::temp_dir().join(format!("effectcraft-ui-ai-models-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let (config, runtime, models) = (dir.join("config"), dir.join("runtime"), dir.join("models"));
    for d in [&config, &runtime, &models] {
        std::fs::create_dir_all(d).unwrap();
    }
    let entry = |id: &str, file: &str, url: &str, size: usize, sha: &str| json!({"id": id, "file": file, "sha256": sha, "size": size, "licence": "test-licence", "kind": "onnx", "source": format!("http://127.0.0.1:{port}/{url}"), "base": "frameWeights"});
    let registry = json!([
        entry("anisd_span-fp32", "anisd_span/anisd_span-fp32.onnx", "small.onnx", 4096, SMALL_SHA),
        entry("liveaction_span-fp32", "liveaction_span/liveaction_span-fp32.onnx", "big.onnx", 2 * 1024 * 1024, BIG_SHA)
    ]);
    std::fs::write(dir.join("registry.json"), registry.to_string()).unwrap();
    let mut rt = json!({"root": runtime.to_string_lossy(), "modelsDir": models.to_string_lossy(), "registry": dir.join("registry.json").to_string_lossy()});
    if let Some(m) = mirror {
        rt["weightsMirror"] = json!(m);
    }
    if let Some(i) = idle {
        rt["idleSecs"] = json!(i);
    }
    std::fs::write(config.join("runtime.json"), rt.to_string()).unwrap();
    let host = MlHost::reinstall(Some(&config));
    if host.exe().is_err() {
        eprintln!("skipped: no ML worker build ({:?})", host.exe());
        let _ = std::fs::remove_dir_all(&dir);
        return None;
    }
    let mut s = Session::default();
    s.execute("project.setup", json!({"name": "AI", "width": 320, "height": 180, "frameRate": 30, "duration": 10})).unwrap();
    let mut harness = Harness::builder().with_size(vec2(900.0, 4400.0)).build_eframe(|_| EffectcraftApp::new(s));
    harness.run_steps(6);
    show(&mut harness, "models");
    Some(Setup { dir, models, harness })
}

/// The panel lists every model, checks them against the worker, refuses to download without a
/// source, downloads a model that has one with progress, and can cancel a download.
#[test]
fn the_model_table_checks_downloads_and_cancels() {
    let _g = HOST.lock().unwrap_or_else(|p| p.into_inner());
    let Some(Setup { dir, models, harness: mut h }) = setup("table", serve(), None) else { return };

    // Before the worker is asked: the files on disk. Nothing is installed here, so every model
    // waits in the folded lists.
    // Every interpolation model (2: RIFE 4.22 and 4.25; GMFSS Fortuna is gone).
    assert_eq!(label(&h, "aiModels.more.interpolation"), format!("{} more not installed", effectcraft_ml_protocol::INTERP_MODELS.len()));
    assert_eq!(label(&h, "aiModels.more.upscaling"), format!("{} more not installed", effectcraft_ml_protocol::OFFERED_UPSCALE_MODELS.len()));
    assert_eq!(label(&h, "aiModels.more.restoration"), format!("{} more not installed", effectcraft_ml_protocol::OFFERED_RESTORE_MODELS.len()));
    assert!(label(&h, "aiModels.status").contains("files on disk"), "{}", label(&h, "aiModels.status"));
    assert!(!label(&h, "aiFrames.status").contains("ready"), "{}", label(&h, "aiFrames.status"));

    // Check models: sizes and states come from the worker (started by the check).
    click_id(&mut h, "aiModels.check");
    wait(&mut h, "the check", |h| label(h, "aiModels.status").contains("can't be downloaded here"));
    assert_eq!(label(&h, "aiModels.rife4.22.state"), "missing");
    assert_eq!(label(&h, "aiModels.anisd_span.state"), "missing");
    // All three interpolation models have an export row, so nothing is folded.
    assert!(h.state().auto.find("aiModels.more.interpolation").is_none());
    // Every offered upscaler and restoration model has a built-in export row, so nothing is folded.
    assert!(h.state().auto.find("aiModels.more.upscaling").is_none());
    assert!(h.state().auto.find("aiModels.more.restoration").is_none());

    // The built-in RIFE exports have a relative source and there is no mirror: Download does nothing.
    click_id(&mut h, "aiModels.rife4.22.download");
    h.run_steps(8);
    assert!(h.state().auto.find("aiModels.rife4.22.cancel").is_none(), "a download started without a source");
    assert_eq!(label(&h, "aiModels.rife4.22.state"), "missing");
    // A deleted RIFE version has no row at all, folded or not.
    assert!(h.state().auto.find("aiModels.rife4.25-lite.download").is_none());

    // A model with a full source downloads and shows as installed.
    click_id(&mut h, "aiModels.anisd_span.download");
    wait(&mut h, "the download", |h| label(h, "aiModels.anisd_span.state") == "✓ installed");
    let file = models.join("frame-weights").join("anisd_span").join("anisd_span-fp32.onnx");
    assert_eq!(std::fs::metadata(&file).map(|m| m.len()).ok(), Some(4096), "{}", file.display());
    assert!(h.state().auto.find("aiModels.anisd_span.download").is_none(), "an installed model has nothing to download");

    // A slow download shows its progress and Cancel stops it; the model stays missing and no file is left.
    click_id(&mut h, "aiModels.liveaction_span.download");
    wait(&mut h, "the download to start", |h| {
        h.state().auto.find("aiModels.liveaction_span.cancel").is_some() && label(h, "aiModels.liveaction_span.state") == "downloading"
    });
    click_id(&mut h, "aiModels.liveaction_span.cancel");
    wait(&mut h, "the cancel", |h| h.state().auto.find("aiModels.liveaction_span.cancel").is_none() && label(h, "aiModels.liveaction_span.state") == "missing");
    h.run_steps(4);
    assert!(!models.join("frame-weights").join("liveaction_span").join("liveaction_span-fp32.onnx").exists(), "the cancelled download left its file");
    assert_eq!(label(&h, "aiModels.liveaction_span.state"), "missing");

    drop(h);
    if let Some(host) = MlHost::global() {
        host.stop();
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// A model that is downloadable with a mirror: the panel says a mirror is set and offers Download for a built-in model.
#[test]
fn a_weights_mirror_enables_the_download_of_a_built_in_model() {
    let _g = HOST.lock().unwrap_or_else(|p| p.into_inner());
    let Some(Setup { dir, harness: mut h, .. }) = setup("mirror", serve(), Some("http://127.0.0.1:9/none")) else { return };
    click_id(&mut h, "aiModels.check");
    wait(&mut h, "the check", |h| label(h, "aiModels.status").contains("missing models can be downloaded"));
    assert_eq!(label(&h, "aiModels.rife4.22.state"), "missing");
    // Download starts (the mirror is unreachable: it fails and says so, and the row is back to missing).
    click_id(&mut h, "aiModels.rife4.22.download");
    wait(&mut h, "the failure", |h| label(h, "aiModels.rife4.22.failure").starts_with("failed: "));
    h.run_steps(3);
    assert_eq!(label(&h, "aiModels.rife4.22.state"), "missing");
    assert!(h.state().auto.find("aiModels.rife4.22.cancel").is_none());
    drop(h);
    if let Some(host) = MlHost::global() {
        host.stop();
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// The memory section: the meter says what the worker reports (a CPU worker has no video memory),
/// the loaded models are listed, and Free GPU Memory sends `unload` and reports its answer.
#[test]
fn free_gpu_memory_unloads_through_the_worker() {
    let _g = HOST.lock().unwrap_or_else(|p| p.into_inner());
    let Some(Setup { dir, harness: mut h, .. }) = setup("free", serve(), None) else { return };
    // Nothing runs yet: the meter and the button say so (D — on the System tab).
    show(&mut h, "system");
    assert!(label(&h, "aiMemory.meter").contains("not running"), "{}", label(&h, "aiMemory.meter"));
    assert_eq!(label(&h, "aiMemory.loaded"), "No model loaded");
    show(&mut h, "models");
    click_id(&mut h, "aiModels.check");
    // (The check's answer re-lays the table out: wait for it so the button is where it was found.)
    wait(&mut h, "the worker", |h| {
        label(h, "aiMemory.meter").contains("not reported (cpu)") && label(h, "aiModels.status").contains("can't be downloaded here")
    });
    h.run_steps(3);
    // The worker is up: Free GPU Memory asks it to unload and reports that nothing was loaded.
    show(&mut h, "system");
    click_id(&mut h, "aiMemory.free");
    wait(&mut h, "the unload", |h| label(h, "aiModels.note") == "No model was loaded.");
    drop(h);
    if let Some(host) = MlHost::global() {
        host.stop();
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// Whether process `pid` is still running.
fn alive(pid: u32) -> bool {
    let out = std::process::Command::new("tasklist").args(["/FI", &format!("PID eq {pid}"), "/NH", "/FO", "CSV"]).output();
    out.map(|o| String::from_utf8_lossy(&o.stdout).contains(&format!("\"{pid}\""))).unwrap_or(false)
}

/// The panel's jobs finish while another panel is in front: a download that
/// ends with the AI panel hidden still turns its row to installed, and the worker that ran it
/// idles out (a finished job nobody polled kept it running).
#[cfg(windows)]
#[test]
fn downloads_finish_while_the_panel_is_hidden_and_do_not_pin_the_worker() {
    let _g = HOST.lock().unwrap_or_else(|p| p.into_inner());
    let Some(Setup { dir, models, harness: mut h }) = setup_idle("hidden", serve(), None, Some(1)) else { return };
    click_id(&mut h, "aiModels.check");
    wait(&mut h, "the check", |h| label(h, "aiModels.status").contains("can't be downloaded here"));
    h.run_steps(3);
    let host = MlHost::global().expect("host");
    let pid = host.status().pid.expect("the check started the worker");
    // A slow download, then AI Add-ons closed.
    click_id(&mut h, "aiModels.liveaction_span.download");
    wait(&mut h, "the download to start", |h| label(h, "aiModels.liveaction_span.state") == "downloading");
    h.state_mut().dialog = None;
    h.run_steps(3);
    assert!(h.state().auto.find("aiModels.check").is_none(), "Details for experts is still shown");
    // The download ends unseen; the app keeps running frames.
    let file = models.join("frame-weights").join("liveaction_span").join("liveaction_span-fp32.onnx");
    let deadline = Instant::now() + Duration::from_secs(60);
    while !file.is_file() {
        assert!(Instant::now() < deadline, "the download never finished");
        h.step();
        std::thread::sleep(Duration::from_millis(20));
    }
    // Its job was polled by the app, not the hidden panel: the worker idles out (1 s idle time).
    let deadline = Instant::now() + Duration::from_secs(20);
    while alive(pid) {
        assert!(Instant::now() < deadline, "the worker is still running: the finished download's job pins it");
        h.step();
        std::thread::sleep(Duration::from_millis(100));
    }
    // Back in front: the table shows what the download did (its row turns installed without Check models).
    show(&mut h, "models");
    wait(&mut h, "the row", |h| label(h, "aiModels.liveaction_span.state") == "✓ installed");
    drop(h);
    if let Some(host) = MlHost::global() {
        host.stop();
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// Check models on a worker that isn't running asks once: the check started
/// the worker, and the panel then must not ask it again by itself when the first answer comes.
/// (Requests are numbered per worker: `hello` 1, the check 2, the meter's first `hello` 3; the
/// next one asked here is 4, or 5 after a second check.)
#[test]
fn check_models_on_an_idle_worker_asks_once() {
    let _g = HOST.lock().unwrap_or_else(|p| p.into_inner());
    let Some(Setup { dir, harness: mut h, .. }) = setup("once", serve(), None) else { return };
    // (the Status tab's queue polls a running worker once a second, which numbers
    // requests too: take the worker info away so only the Models tab's requests count here. The
    // next test's `setup` installs it again.)
    effectcraft_engine::render::ai::set_worker_info(None);
    click_id(&mut h, "aiModels.check");
    wait(&mut h, "the check", |h| label(h, "aiModels.status").contains("can't be downloaded here"));
    h.run_steps(5);
    let host = MlHost::global().expect("host");
    let next = host.submit(&effectcraft_ml_protocol::Command::Check(effectcraft_ml_protocol::CheckParams::default())).expect("submit").id();
    assert!(next <= 4, "the panel asked for a second check by itself (next request number {next})");
    drop(h);
    host.stop();
    let _ = std::fs::remove_dir_all(&dir);
}

/// A picture of the panel with a checked table (an installed model, a missing one, a download in
/// progress) for a look at the layout: `AI_PANEL_SNAPSHOT=<png> cargo test -p effectcraft-ui-egui
/// --test ui_custom -- --ignored ai_models::snapshot`.
#[test]
#[ignore = "writes PNG snapshots for a visual check"]
fn snapshot() {
    let _g = HOST.lock().unwrap_or_else(|p| p.into_inner());
    let Some(Setup { dir, harness: mut h, .. }) = setup("snapshot", serve(), None) else { return };
    click_id(&mut h, "aiModels.check");
    wait(&mut h, "the check", |h| label(h, "aiModels.status").contains("can't be downloaded here"));
    click_id(&mut h, "aiModels.anisd_span.download");
    wait(&mut h, "the download", |h| label(h, "aiModels.anisd_span.state") == "✓ installed");
    click_id(&mut h, "aiModels.liveaction_span.download");
    wait(&mut h, "progress", |h| {
        h.state().auto.find("aiModels.liveaction_span.cancel").is_some() && label(h, "aiModels.liveaction_span.state") == "downloading"
    });
    h.run_steps(3);
    let img = h.render().expect("render");
    let out = std::env::var("AI_PANEL_SNAPSHOT").unwrap_or_else(|_| concat!(env!("CARGO_MANIFEST_DIR"), "/../../target/test-out/ai_panel.png").into());
    if let Some(d) = std::path::Path::new(&out).parent() {
        std::fs::create_dir_all(d).unwrap();
    }
    img.save(&out).unwrap();
    drop(h);
    if let Some(host) = MlHost::global() {
        host.stop();
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// Live, against this machine's AI runtime (`%APPDATA%\Hollistic\runtime.json`) and a CUDA build
/// of the worker (`EFFECTCRAFT_ML_WORKER=<exe>`): the table lists what is installed, the meter shows
/// the GPU's memory, Free GPU Memory answers. Nothing is downloaded. Writes a picture to
/// `AI_PANEL_LIVE` (default `target/test-out/ai_panel_live.png`).
#[test]
#[ignore = "needs the CUDA worker and this machine's runtime"]
fn live_meter_and_table() {
    let _g = HOST.lock().unwrap_or_else(|p| p.into_inner());
    if std::env::var_os("EFFECTCRAFT_ML_WORKER").is_none() {
        eprintln!("set EFFECTCRAFT_ML_WORKER to a CUDA build of the worker");
        return;
    }
    let Some(config) = std::env::var_os("APPDATA").map(|a| PathBuf::from(a).join("Hollistic")) else { return };
    let host = MlHost::reinstall(Some(&config));
    // Load the upscaler (a black 64x64 frame through Compact), so the meter has a model to list.
    let scratch = std::env::temp_dir().join(format!("effectcraft-ui-ai-live-{}", std::process::id()));
    std::fs::create_dir_all(&scratch).unwrap();
    let (input, out) = (scratch.join("in.bin"), scratch.join("out.bin"));
    std::fs::write(&input, vec![0u8; 64 * 64 * 3 * 2]).unwrap();
    let up = effectcraft_ml_protocol::UpscaleParams {
        model: Some("compact".into()),
        factor: 2,
        width: 64,
        height: 64,
        channels: 3,
        input: input.to_string_lossy().into(),
        out: out.to_string_lossy().into(),
        ..Default::default()
    };
    let reply: effectcraft_ml_protocol::UpscaleReply = host.call_as(&effectcraft_ml_protocol::Command::Upscale(up), Duration::from_secs(120)).unwrap();
    eprintln!("upscaled with {}", reply.model);
    let _ = std::fs::remove_dir_all(&scratch);
    let mut s = Session::default();
    s.execute("project.setup", json!({"name": "AI", "width": 320, "height": 180, "frameRate": 30, "duration": 10})).unwrap();
    let mut h = Harness::builder().with_size(vec2(900.0, 4400.0)).build_eframe(|_| EffectcraftApp::new(s));
    h.run_steps(6);
    show(&mut h, "system");
    wait(&mut h, "the meter", |h| label(h, "aiMemory.loaded") == "Loaded: compact-fp16");
    eprintln!("loaded: {}", label(&h, "aiMemory.loaded"));
    show(&mut h, "models");
    click_id(&mut h, "aiModels.check");
    wait(&mut h, "the check", |h| label(h, "aiMemory.meter").contains(" in use") && label(h, "aiModels.status").contains("mirror"));
    h.run_steps(4);
    eprintln!("meter: {}", label(&h, "aiMemory.meter"));
    eprintln!("status: {}", label(&h, "aiModels.status"));
    for m in ["rife4.22", "compact", "anisd_span", "liveaction_span", "scunet"] {
        eprintln!("{m}: {}", label(&h, &format!("aiModels.{m}.state")));
    }
    show(&mut h, "system");
    click_id(&mut h, "aiMemory.free");
    wait(&mut h, "the unload", |h| label(h, "aiModels.note").starts_with("Freed"));
    eprintln!("note: {}", label(&h, "aiModels.note"));
    wait(&mut h, "the meter to follow", |h| label(h, "aiMemory.loaded") == "No model loaded");
    h.run_steps(3);
    let img = h.render().expect("render");
    let out = std::env::var("AI_PANEL_LIVE").unwrap_or_else(|_| concat!(env!("CARGO_MANIFEST_DIR"), "/../../target/test-out/ai_panel_live.png").into());
    if let Some(d) = std::path::Path::new(&out).parent() {
        std::fs::create_dir_all(d).unwrap();
    }
    img.save(&out).unwrap();
    drop(h);
    if let Some(host) = MlHost::global() {
        host.stop();
    }
}
