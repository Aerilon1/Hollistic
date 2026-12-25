//! Control channel `wait: true` on the desktop: a command whose wait is a background task
//! (Hollistic: the long job these tests held, Generate Depth Map Layer, is gone with the depth maps)
//! runs in the background and replies when the task ends, with what the blocking call returns
//! (its result, or its error), while the UI keeps answering other requests; a waiting command
//! that starts no job or fails at once replies at once; the render queue's waiting render
//! replies with its finished items (egui_kittest). `render.frame` whose AI step
//! failed says so in a `warning`.

use std::sync::Arc;

use std::sync::mpsc::{Receiver, Sender, TryRecvError};
use std::time::{Duration, Instant};

use effectcraft_engine::Session;
use effectcraft_ui_egui::{ControlRequest, EffectcraftApp};
use egui_kittest::Harness;
use serde_json::{Value, json};

/// The control channel and the render queue are process-wide: the tests take turns.
static TURN: crate::common::Turn = crate::common::Turn;

/// Removes the test's folder when the test ends (passing or not).
struct Scratch(std::path::PathBuf);
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn send(tx: &Sender<ControlRequest>, command: &str, params: Value) -> Receiver<Value> {
    let (req, rx) = ControlRequest::new("engine.execute", json!({"command": command, "params": params}));
    tx.send(req).unwrap();
    rx
}

/// Step the app until `rx` has the reply.
fn reply(h: &mut Harness<'_, EffectcraftApp>, rx: &Receiver<Value>) -> Value {
    let t0 = Instant::now();
    loop {
        h.step();
        match rx.try_recv() {
            Ok(v) => return v,
            Err(TryRecvError::Empty) => {}
            Err(e) => panic!("{e}"),
        }
        assert!(t0.elapsed() < Duration::from_secs(60), "no reply");
        std::thread::sleep(Duration::from_millis(10));
    }
}

fn keys(v: &Value) -> Vec<String> {
    let mut k: Vec<String> = v.as_object().map(|o| o.keys().cloned().collect()).unwrap_or_default();
    k.sort();
    k
}

/// The render queue's waiting render (its default) replies with the finished items, as the
/// blocking call does.
#[test]
fn a_waiting_render_replies_with_its_finished_items() {
    let _turn = TURN.lock().unwrap_or_else(|p| p.into_inner());
    let dir = Scratch(std::env::temp_dir().join(format!("ec-ui-control-render-{}", std::process::id())));
    let _ = std::fs::remove_dir_all(&dir.0);
    std::fs::create_dir_all(&dir.0).unwrap();
    let mut s = Session { exporter: Some(Arc::new(effectcraft_host::FileExporter::default())), ..Default::default() };
    s.execute("comp.new", json!({"name": "R", "width": 32, "height": 24, "frameRate": 10, "duration": 0.5})).unwrap();
    s.execute("layer.newSolid", json!({"color": "#406080"})).unwrap();
    let out = dir.0.join("r.gif").to_string_lossy().to_string();
    s.execute("renderQueue.add", json!({"format": "gif", "output": out})).unwrap();
    let (tx, rx) = std::sync::mpsc::channel();
    let mut h = Harness::builder().with_size(egui::vec2(1280.0, 800.0)).build_eframe(|_| EffectcraftApp::new(s).with_control(rx));
    h.run_steps(3);
    let v = reply(&mut h, &send(&tx, "renderQueue.render", json!({})));
    assert_eq!(v["ok"], true, "{v}");
    assert_eq!(keys(&v["result"]), ["items", "rendering"], "{v}");
    assert_eq!(v["result"]["rendering"], false, "{v}");
    assert_eq!(v["result"]["items"][0]["status"], "Done", "{v}");
    assert!(std::path::Path::new(&out).is_file());
}

/// Hollistic: any command whose `wait: true` is a background task (here Relink Missing Footage,
/// not in [`DESKTOP_DEFERRED`]) runs that task off the UI thread; the reply is what the blocking
/// call returns, once the task ends. (Dub to English, Translate, Isolate Voice and the others ran
/// on the UI thread: the window stopped responding and `jobs.cancel` couldn't get through.)
#[test]
fn any_waited_background_task_runs_off_the_ui_thread() {
    let _turn = TURN.lock().unwrap_or_else(|p| p.into_inner());
    assert!(!effectcraft_ui_egui::control::DESKTOP_DEFERRED.contains(&"file.relinkFootage"));
    let dir = Scratch(std::env::temp_dir().join(format!("hollistic-ui-control-relink-{}", std::process::id())));
    let _ = std::fs::remove_dir_all(&dir.0);
    std::fs::create_dir_all(&dir.0).unwrap();
    let folder = dir.0.to_string_lossy().to_string();
    // What the blocking call returns, run headless.
    let mut blocking = effectcraft_host::session();
    let want = blocking.execute("file.relinkFootage", json!({"folder": folder, "wait": true})).unwrap();
    let (tx, rx) = std::sync::mpsc::channel();
    let mut h = Harness::builder().with_size(egui::vec2(1280.0, 800.0)).build_eframe(|_| EffectcraftApp::new(effectcraft_host::session()).with_control(rx));
    h.run_steps(3);
    let v = reply(&mut h, &send(&tx, "file.relinkFootage", json!({"folder": folder, "wait": true})));
    assert_eq!(v["ok"], true, "{v}");
    assert_eq!(v["result"], want, "the reply is the blocking call's result");
    // In the engine: the waited task was started on its own thread and named.
    let mut s = effectcraft_host::session();
    let (r, started) = s.with_deferred_tasks(|s| s.execute("file.relinkFootage", json!({"folder": folder, "wait": true})));
    let r = r.unwrap();
    assert_eq!(started.len(), 1, "{r}");
    assert_eq!(r["job"], json!(started[0]), "{r}");
    assert_eq!(r["started"], true, "{r}");
}

/// Every command run in the background on the desktop takes `wait` (a rename upstream would
/// quietly make it block again).
#[test]
fn desktop_deferred_commands_take_wait() {
    for id in effectcraft_ui_egui::control::DESKTOP_DEFERRED {
        let spec = effectcraft_engine::commands::find(id).unwrap_or_else(|| panic!("no command {id}"));
        let keys = effectcraft_engine::commands::accepted_params(spec.params).unwrap_or_default();
        assert!(keys.iter().any(|k| k == "wait"), "{id}: {}", spec.params);
    }
    assert!(effectcraft_ui_egui::control::waits_for_job("engine.execute", &json!({"command": "renderQueue.render"})));
    assert!(effectcraft_ui_egui::control::waits_for_job("engine.execute", &json!({"command": "detect.run", "params": {"wait": true}})));
    assert!(!effectcraft_ui_egui::control::waits_for_job("engine.execute", &json!({"command": "detect.run", "params": {}})));
    assert!(!effectcraft_ui_egui::control::waits_for_job("ui.menu.invoke", &json!({"id": "renderQueue.render"})));
    assert!(!effectcraft_ui_egui::control::waits_for_job("engine.execute", &json!({"command": "renderQueue.render", "params": {"wait": false}})));
}

/// Hollistic: a waited Warp Stabilizer (`track.warpStabilizer {wait: true}`) analyses on its own
/// thread and replies when the analysis ends, with the warp status, while other requests still
/// get answers. (It analysed on the UI thread: on a long clip the window and every request, even
/// `warp.status`, stopped for minutes.)
#[test]
fn a_waited_warp_stabilizer_runs_off_the_ui_thread() {
    let _turn = TURN.lock().unwrap_or_else(|p| p.into_inner());
    assert!(effectcraft_ui_egui::control::DESKTOP_DEFERRED.contains(&"track.warpStabilizer"));
    assert!(effectcraft_ui_egui::control::DESKTOP_DEFERRED.contains(&"warp.analyze"));
    let mut s = effectcraft_host::session();
    s.execute("comp.new", json!({"name": "W", "width": 64, "height": 48, "frameRate": 10, "duration": 1.0})).unwrap();
    let solid = s.execute("layer.newSolid", json!({"color": "#406080"})).unwrap();
    let layer = solid["layer"].clone();
    let (tx, rx) = std::sync::mpsc::channel();
    let mut h = Harness::builder().with_size(egui::vec2(1280.0, 800.0)).build_eframe(|_| EffectcraftApp::new(s).with_control(rx));
    h.run_steps(3);
    let warp = send(&tx, "track.warpStabilizer", json!({"layer": layer, "wait": true}));
    let (req, inspect) = ControlRequest::new("ui.inspect", json!({}));
    tx.send(req).unwrap();
    let i = reply(&mut h, &inspect);
    assert_eq!(i["ok"], true, "{i}");
    let v = reply(&mut h, &warp);
    assert_eq!(v["ok"], true, "{v}");
    assert_eq!(v["result"]["running"], false, "{v}");
    assert_eq!(v["result"]["method"], "Position, Scale, Rotation", "{v}");
    assert_eq!(v["result"]["status"]["running"], false, "{v}");
    assert_eq!(v["result"]["status"]["effect"], v["result"]["effect"], "{v}");
    assert!(!h.state().session.is_warp_analyzing());
}
