//! Programmatic control of the running app (agents, tests, MCP bridge).
//!
//! Transport-agnostic: a transport thread (TCP in the desktop app) sends [`ControlRequest`]s; the
//! UI thread handles them between frames and replies with `{"ok":…, "result"|"error":…}`.
//!
//! Methods:
//! - `engine.execute {command, params}` / `ui.menu.invoke {id, params}`: run any engine or UI command
//! - `engine.commands`: list engine commands; `ui.menu.list`: menu tree with enablement
//! - `ui.inspect`: UI state + summary; `ui.elements {prefix?}`: registered widgets (id, label, rect)
//! - `ui.set {tool?, workspace?, theme?, focused?, viewer?: {zoom, res, pan, grid, …}, timeline?: {pps, start, keyLanes, graphEditor}}`
//! - `ui.panel.show {panel}` / `ui.panel.close {panel}`
//! - `ui.click {id | x,y, button?, count?, modifiers?}` / `ui.move {x,y}` / `ui.scroll {x,y,dx,dy,unit?,source?,pinch?}`
//! - `ui.drag {from:{id|x,y}, to:{id|x,y}, steps?, modifiers?}`: synthetic press-move-release
//! - `ui.key {key, command?, shift?, alt?, ctrl?}` / `ui.type {text}`
//! - `ui.viewer.locate {x, y}`: screen point of a comp pixel; `ui.viewer.hit {x, y}`: comp pixel at a screen point
//! - `ui.edit.locate {clip, time?}`: screen point of a clip's bar in the Edit timeline (at a comp time)
//! - `ui.keys.reveal {clip, prop?|path?, time?}`: open the clip's keyframe lane; its strip or a property's row and keys
//! - `ui.inspector.reveal {clip, prop|path}`: the Inspector row of a property (its page shown, scrolled to it)
//! - `ui.curves.show {tab?, clip?, prop?|path?}`: Curves on its Graph or Ease tab, and the graph's keys
//! - (lite) the layer timeline's `ui.timeline.locate` and its `timeline.layer.*`,
//!   `timeline.prop.*`… element ids answer with an error naming their replacement ([`nle::removed`])
//! - `ui.playback {action: play|stop|toggle}`
//! - `ui.screenshot {path?, panel?, id?}`: PNG of the window (or one panel / element, resolved when the capture is issued)
//! - `render.frame {comp?, time?, max_side?, path?, base64?}`: PNG of a comp frame rendered by the session
//! - `ui.resize {width, height}` / `ui.focus` / `app.quit {force?}` (a modified project asks to save first unless `force`)
//!
//! The full reference with examples is `docs/control-protocol.md`.

use std::sync::Arc;
use std::sync::mpsc::Sender;

use serde_json::{Value, json};

use crate::EffectcraftApp;
use crate::dock::PanelKind;
use crate::state::{Resolution, Tool};

mod nle; // The NLE timeline's agent methods
pub use nle::{REMOVED as REMOVED_IDS, removed as removed_id};

/// Prefix marking errors that may resolve after another frame.
pub const RETRY: &str = "\u{1}";

pub struct ControlRequest {
    pub method: String,
    pub params: Value,
    pub reply: Sender<Value>,
}

impl ControlRequest {
    /// Creates a request for `method` with `params`, returning it with the channel that will
    /// receive the UI thread's reply.
    pub fn new(method: impl Into<String>, params: Value) -> (Self, std::sync::mpsc::Receiver<Value>) {
        let (tx, rx) = std::sync::mpsc::channel();
        (Self { method: method.into(), params, reply: tx }, rx)
    }
}

pub enum Outcome {
    Done(Value),
    /// Try again on a later frame (e.g. the element is not on screen yet).
    Retry(String),
    /// Reply once queued synthetic input has been processed.
    AfterInput,
    Screenshot {
        path: Option<String>,
        /// The panel/element identity to capture, resolved again when the capture is issued.
        target: crate::ShotTarget,
    },
    /// Reply once background jobs end (a `wait: true` command whose job runs in a worker).
    AwaitJobs(JobWaiter),
    /// A background thread sends the reply ([`worker_call`]).
    Detached,
    /// A script yielded its session for rendering; reply after its continuation returns.
    AwaitScript(u32),
}

/// A `wait: true` engine command whose job was sent to the session's offload (the browser's
/// Web Workers) instead of blocking the UI thread: the reply goes out when the job ends.
/// Or, on the desktop, to a background thread ([`DESKTOP_DEFERRED`]).
pub struct JobWaiter {
    pub command: String,
    pub params: Value,
    /// The command's own result (with `wait: false`).
    pub result: Value,
    /// Ids of the jobs it started (`jobs.list` ids: `render`, `track`, `roto`…).
    pub jobs: Vec<String>,
    /// Absolute completion-log position when it started (including evicted entries).
    pub log_cursor: usize,
    /// The exact native render, not the reusable `jobs.list` identifier.
    pub render: Option<Arc<effectcraft_engine::render_queue::JobShared>>,
}

/// Commands that block with `wait` (and its default).
fn waits(command: &str, params: &Value) -> bool {
    let default = command == "renderQueue.render";
    params.get("wait").and_then(Value::as_bool).unwrap_or(default)
}

/// Whether a control request may wait for a background job before it replies
/// (`engine.execute` of a command with `wait: true`, or `renderQueue.render`, which waits by
/// default). The transport waits for such a reply however long the job runs.
pub fn waits_for_job(method: &str, params: &Value) -> bool {
    let Some(command) = params.get("command").or_else(|| params.get("id")).and_then(Value::as_str) else { return false };
    let inner = params.get("params").filter(|v| !v.is_null()).cloned().unwrap_or_else(|| json!({}));
    method == "engine.execute" && waits(command, &inner)
}

/// Engine commands whose `wait: true` is one background task returned as the command's
/// value (`Session::spawn_task`) or the render queue. On the desktop they run with
/// `wait: false` too and the reply waits for the job, as in the browser: run with `wait: true`,
/// the job ran on the UI thread and the window and every other control request stopped for
/// as long as it took. Hollistic: the Warp Stabilizer analysis too (`track.warpStabilizer`,
/// `warp.analyze`): its waited reply adds `warp.status` when the analysis ends, as the blocking
/// call's does; a long clip held the window and every other request (even `warp.status`) for
/// minutes. The other analyses (track, camera, roto) and model downloads keep blocking: their
/// waited reply has state only the blocking call computes.
pub const DESKTOP_DEFERRED: &[&str] = &[
    "renderQueue.render",
    "track.warpStabilizer",
    "warp.analyze",
    "footage.removeDeadFrames",
    "captions.generate",
    "detect.run",
    "layer.sceneEditDetection",
    "reframe.analyze",
    "edit.autoClipAnalyze",
    "edit.autoClip",
    "edit.analyzeSilence",
    "edit.removeSilence",
    "edit.cutToSpeaker",
    "contentFill.generate",
    "layer.newContentAwareFill",
    "footage.check",
];

/// Run an engine command. A waiting offloaded command or native render runs with `wait: false`
/// instead, and the reply waits for the job ([`Outcome::AwaitJobs`]), keeping the UI responsive.
fn execute_engine(app: &mut EffectcraftApp, id: &str, params: Value) -> Result<Outcome, String> {
    // And on the desktop, the commands of [`DESKTOP_DEFERRED`] (upstream's native render
    // among them).
    let deferred = app.session.offloads() || DESKTOP_DEFERRED.contains(&id);
    // Params that aren't an object get upstream's error below (a missing `params`
    // is `{}` already): run directly they started a render (`ui_script_render`).
    if !deferred && waits(id, &params) && cfg!(not(target_arch = "wasm32")) {
        // Hollistic: any other command whose `wait: true` is a background task (dub, translate,
        // isolate voice, face blur, reframe, make version…) runs that task on its own thread, and
        // the reply waits for it here: the window keeps drawing and `jobs.cancel` gets through.
        let log_cursor = app.session.offload_log_start.saturating_add(app.session.offload_log.len());
        let (result, started) = app.session.with_deferred_tasks(|s| s.execute_checked(id, params.clone()));
        let result = result.map_err(|e| e.to_string())?;
        if started.is_empty() {
            return Ok(script_outcome(result));
        }
        return Ok(JobWaiter { command: id.to_string(), params, result, jobs: started, log_cursor, render: None }.into_outcome());
    }
    if !deferred || !waits(id, &params) {
        let result = app.session.execute_checked(id, params);
        return result.map(script_outcome).map_err(|e| e.to_string());
    }
    let before: Vec<String> = app.session.jobs().into_iter().map(|j| j.id).collect();
    let log_cursor = app.session.offload_log_start.saturating_add(app.session.offload_log.len());
    let mut p = params.clone();
    p.as_object_mut().ok_or("command params must be an object")?.insert("wait".into(), json!(false));
    let result = app.session.execute_checked(id, p).map_err(|e| e.to_string())?;
    let jobs: Vec<String> = app.session.jobs().into_iter().map(|j| j.id).filter(|j| !before.contains(j)).collect();
    let render = if cfg!(not(target_arch = "wasm32")) && id == "renderQueue.render" && !app.session.offloads() {
        app.session.render_job.as_ref().map(|job| {
            job.shared.retain_reply_items(result["items"].as_array().cloned().unwrap_or_default());
            job.shared.clone()
        })
    } else {
        None
    };
    Ok(JobWaiter { command: id.to_string(), params, result, jobs, log_cursor, render }.into_outcome())
}

fn script_outcome(result: Value) -> Outcome {
    match result.get("renderHost").and_then(Value::as_u64).and_then(|id| u32::try_from(id).ok()) {
        Some(host) => Outcome::AwaitScript(host),
        None => ok(result),
    }
}

/// Suspended scripts retain open undo groups. Let the UI inspect and stop the render, but
/// never fold an unrelated edit, another script or a project replacement into that group.
pub(crate) fn check_script_render(app: &EffectcraftApp, id: &str) -> Result<(), String> {
    if app.session.script_ui.render_host.is_some() && !effectcraft_engine::scriptui::allowed_during_render(id) {
        Err(effectcraft_engine::scriptui::RENDER_WAIT_MESSAGE.into())
    } else {
        Ok(())
    }
}

/// A command that only asks the ML worker and waits for its answer
/// (`ai.queue`, `ai.memory`, `ai.freeGpuMemory`; [`effectcraft_engine::commands::ai_queue::worker_call`])
/// runs on a background thread that sends the reply, so a worker that is slow to answer (an
/// `unload` waiting on the device) doesn't stop the window and the other control requests.
/// `None`: not such a command (or `wait: false`, which is a background task already).
fn worker_call(app: &mut EffectcraftApp, id: &str, params: &Value, reply: &Sender<Value>) -> Option<Outcome> {
    let call = effectcraft_engine::commands::ai_queue::worker_call(id)?;
    if params.get("wait").and_then(Value::as_bool) == Some(false) {
        return None;
    }
    let spec = effectcraft_engine::find_command(id)?;
    if let Err(e) = effectcraft_engine::commands::check_params(spec, params) {
        return Some(err(e));
    }
    if spec.journal {
        app.session.journal.push((id.to_string(), params.clone()));
    }
    let reply = reply.clone();
    let run = move || {
        let v = match call() {
            Ok(v) => json!({"ok": true, "result": v}),
            Err(e) => json!({"ok": false, "error": e.to_string()}),
        };
        let _ = reply.send(v);
    };
    Some(match std::thread::Builder::new().name(format!("control-{id}")).spawn(run) {
        Ok(_) => Outcome::Detached,
        Err(e) => err(e),
    })
}

impl JobWaiter {
    fn into_outcome(self) -> Outcome {
        // A finished but unpolled native worker still needs its completion boundary even
        // when jobs() no longer lists it. Already-polled commands have their final result.
        if self.jobs.is_empty() && self.render.is_none() { ok(self.result) } else { Outcome::AwaitJobs(self) }
    }

    /// Whether its jobs are still running.
    pub fn pending(&self, app: &EffectcraftApp) -> bool {
        if let Some(render) = &self.render {
            return !render.reply_finished() && app.session.render_job.as_ref().is_some_and(|job| Arc::ptr_eq(render, &job.shared));
        }
        app.session.jobs().iter().any(|j| self.jobs.contains(&j.id))
    }

    /// The reply: what the blocking command would have returned (`running: false`, the final
    /// progress, render items and analysis status), or the job's error.
    pub fn finish(self, app: &mut EffectcraftApp) -> Value {
        if let Some(render) = self.render {
            let Some(items) = render.completed_items() else {
                return json!({"ok": false, "error": "render result unavailable: the project or render job was replaced before completion"});
            };
            let mut result = self.result;
            result["items"] = json!(items);
            result["rendering"] = json!(false);
            return json!({"ok": true, "result": result});
        }
        let s = &mut app.session;
        s.poll_render();
        // A finished follow's track lands before the reply, as in the blocking call.
        if self.command == "track.follow" {
            s.poll_track();
            // A follow that stopped or found nothing is an error, not an `ok`.
            if let Some(why) = s.follow_failed.take() {
                return json!({"ok": false, "error": why});
            }
        }
        // A desktop task: what the blocking call returns (the task's own result) or its error.
        if let Some(v) = self.task_reply(s) {
            return v;
        }
        let error = s
            .offload_log
            .iter()
            .skip(self.log_cursor.saturating_sub(s.offload_log_start))
            .filter(|(kind, _)| self.jobs.iter().any(|id| id == kind.job_id()))
            .find_map(|(_, e)| e.as_ref());
        if let Some(e) = error {
            return json!({"ok": false, "error": e});
        }
        let mut r = self.result;
        if r.get("running").is_some() {
            r["running"] = json!(false);
        }
        if self.command == "renderQueue.render" {
            let ids: Vec<Value> = r["items"].as_array().map(|a| a.iter().map(|i| i["id"].clone()).collect()).unwrap_or_default();
            if let Ok(list) = s.execute("renderQueue.list", json!({})) {
                r["items"] =
                    json!(list["items"].as_array().map(|a| a.iter().filter(|i| ids.contains(&i["id"])).cloned().collect::<Vec<_>>()).unwrap_or_default());
            }
            r["rendering"] = json!(s.is_rendering());
        }
        // Hollistic: the one-click Stabilize (`track.warpStabilizer`) answers with the warp status too.
        let prefix = if self.command == "track.warpStabilizer" { "warp" } else { self.command.split('.').next().unwrap_or("") };
        if matches!(prefix, "warp" | "camera" | "roto")
            && r.get("layer").is_some()
            && let Ok(st) = s.execute(&format!("{prefix}.status"), json!({"layer": r["layer"], "effect": r["effect"]}))
        {
            r["status"] = st;
        }
        if r.get("progress").is_some() {
            r["progress"] = Value::Null;
        }
        json!({"ok": true, "result": r})
    }

    /// The reply for a command whose value was its one background task
    /// (`{job: "task:<n>", started: true}`, [`effectcraft_engine::Session::spawn_task`]): the
    /// task's record, as the blocking call answers: its result once done, else its message (or
    /// `cancelled` / `failed`). A task dropped unfinished (a new or opened project) has none.
    fn task_reply(&self, s: &effectcraft_engine::Session) -> Option<Value> {
        let [id] = self.jobs.as_slice() else { return None };
        if !id.starts_with("task:") || self.result.get("job").and_then(Value::as_str) != Some(id.as_str()) {
            return None;
        }
        Some(match s.job_log.iter().rev().find(|r| r.id == *id) {
            Some(r) if r.status == "done" => json!({"ok": true, "result": r.result}),
            Some(r) => json!({"ok": false, "error": if r.message.is_empty() { &r.status } else { &r.message }}),
            None => json!({"ok": false, "error": "the job was stopped before it finished"}),
        })
    }
}

fn ok(v: Value) -> Outcome {
    Outcome::Done(json!({"ok": true, "result": v}))
}
fn err(e: impl std::fmt::Display) -> Outcome {
    Outcome::Done(json!({"ok": false, "error": e.to_string()}))
}

fn modifiers(p: &Value) -> egui::Modifiers {
    let m = p.get("modifiers").unwrap_or(p);
    let b = |k: &str| m.get(k).and_then(Value::as_bool).unwrap_or(false);
    egui::Modifiers { alt: b("alt"), ctrl: b("ctrl"), shift: b("shift"), mac_cmd: cfg!(target_os = "macos") && b("command"), command: b("command") }
}

/// Resolve a point from `{id}` (element centre) or `{x, y}`.
fn point(app: &EffectcraftApp, p: &Value) -> Result<egui::Pos2, String> {
    if let Some(id) = p.get("id").and_then(Value::as_str) {
        if let Some(e) = nle::removed(id) {
            return Err(e);
        }
        let e = app.auto.find(id).ok_or_else(|| format!("{RETRY}no element `{id}` (see ui.elements)"))?;
        let fx = p.get("fx").and_then(Value::as_f64).unwrap_or(0.5) as f32;
        let fy = p.get("fy").and_then(Value::as_f64).unwrap_or(0.5) as f32;
        return Ok(egui::pos2(e.rect[0] + e.rect[2] * fx, e.rect[1] + e.rect[3] * fy));
    }
    let x = p.get("x").and_then(Value::as_f64).ok_or("need `id` or `x`,`y`")?;
    let y = p.get("y").and_then(Value::as_f64).ok_or("need `y`")?;
    Ok(egui::pos2(x as f32, y as f32))
}

/// Dispatches one control request on the UI thread. Replies are `{"ok": true, "result": …}`
/// or `{"ok": false, "error": …}`; an unknown method is an error. Some methods answer with
/// [`Outcome::Retry`], [`Outcome::AfterInput`], [`Outcome::Screenshot`] or
/// [`Outcome::AwaitJobs`] instead of replying in this call.
pub fn handle(app: &mut EffectcraftApp, ctx: &egui::Context, req: &ControlRequest, now: f64) -> Outcome {
    let p = &req.params;
    if app.session.script_ui.render_host.is_some()
        && !matches!(
            req.method.as_str(),
            "engine.execute" | "ui.menu.invoke" | "engine.commands" | "ui.menu.list" | "ui.inspect" | "ui.elements" | "ui.resize" | "ui.focus"
        )
    {
        return err(effectcraft_engine::scriptui::RENDER_WAIT_MESSAGE);
    }
    match req.method.as_str() {
        "engine.execute" | "ui.menu.invoke" => execute_command(app, ctx, &req.method, p, &req.reply),
        "engine.commands" => engine_commands(app, p),
        "ui.menu.list" => ok(serde_json::to_value(crate::menus::menu_items(app)).unwrap_or_default()),
        "ui.inspect" => ok(inspect(app, ctx)),
        "ui.elements" => elements(app, p),
        "ui.set" => set_ui(app, ctx, p),
        "ui.panel.show" | "ui.panel.close" => panel(app, &req.method, p),
        "ui.click" | "ui.move" => click_or_move(app, &req.method, p),
        "ui.drag" => drag(app, p),
        "ui.scroll" => scroll(app, p),
        "ui.key" => key(app, p),
        "ui.type" => type_text(app, p),
        "ui.viewer.locate" => viewer_locate(ctx, p),
        "ui.viewer.hit" => viewer_hit(app, ctx, p),
        "ui.edit.locate" => nle::edit_locate(app, p),
        "ui.keys.reveal" => nle::keys_reveal(app, p),
        "ui.inspector.reveal" => nle::inspector_reveal(app, ctx, p),
        "ui.curves.show" => nle::curves_show(app, p),
        "ui.timeline.locate" => nle::timeline_locate_removed(),
        "ui.playback" => playback(app, p, now),
        "ui.screenshot" => screenshot(app, ctx, p),
        "render.frame" => render_frame(app, p),
        "ui.resize" => resize(ctx, p),
        "ui.focus" => focus(ctx),
        "app.quit" => quit(app, ctx, p),
        m => err(format!("unknown method `{m}`")),
    }
}

/// Runs `engine.execute` or `ui.menu.invoke`. `engine.execute` with a known engine command id
/// goes through [`execute_engine`] (so a `wait: true` job can be offloaded); every other id,
/// and every `ui.menu.invoke`, goes through the menu dispatcher. A failure is copied to the
/// status line.
fn execute_command(app: &mut EffectcraftApp, ctx: &egui::Context, method: &str, p: &Value, reply: &Sender<Value>) -> Outcome {
    let s = |k: &str| p.get(k).and_then(Value::as_str);
    let Some(id) = s("command").or(s("id")) else { return err("missing `command`") };
    if let Err(e) = check_script_render(app, id) {
        return err(e);
    }
    let params = p.get("params").cloned().filter(|v| !v.is_null()).unwrap_or(json!({}));
    // Only this invocation opts in: CLI, lifecycle scripts and the inline console retain
    // their synchronous contract. Its host remembers the opt-in across successive renders.
    let previous = app.session.script_ui.yield_renders;
    app.session.script_ui.yield_renders = cfg!(not(target_arch = "wasm32")) && id == "script.run";
    // `engine.execute` runs engine commands exactly as headless (never opens a dialog, e.g.
    // `comp.new {}` creates a default comp); UI-only ids (`tool.*`, `view.*`, `window.*`,
    // `playback.*` …) and `ui.menu.invoke` go through the menu dispatcher like a click.
    let r = if (method == "engine.execute" && effectcraft_engine::find_command(id).is_some())
        || (id == "renderQueue.render" && params.get("wait").and_then(Value::as_bool) == Some(true))
    {
        if let Some(r) = worker_call(app, id, &params, reply) {
            return r;
        }
        let r = execute_engine(app, id, params);
        // Nor does a new project open Project Setup over the window.
        if id == "file.newProject" && r.is_ok() {
            crate::panels::edit_timeline::skip_setup(app, ctx);
        }
        r
    } else {
        crate::menus::invoke(app, ctx, id, params).map(script_outcome)
    };
    app.session.script_ui.yield_renders = previous;
    match r {
        Ok(o) => o,
        Err(e) => {
            app.ui.status = e.clone();
            err(e)
        }
    }
}

/// Replies with `command.list`'s result, forwarding `filter` and `enabledOnly`.
fn engine_commands(app: &mut EffectcraftApp, p: &Value) -> Outcome {
    match app.session.execute("command.list", json!({"filter": p.get("filter"), "enabledOnly": p.get("enabledOnly")})) {
        Ok(v) => ok(v),
        Err(e) => err(e),
    }
}

/// Replies with the automation elements whose id starts with `prefix` (all when empty), as
/// `{id, label, rect}` records; a prefix of the removed layer timeline's ids is an error naming their replacement.
fn elements(app: &EffectcraftApp, p: &Value) -> Outcome {
    let prefix = p.get("prefix").and_then(Value::as_str).unwrap_or("");
    if let Some(e) = nle::removed(prefix) {
        return err(e);
    }
    ok(serde_json::to_value(app.auto.query(prefix)).unwrap_or_default())
}

/// Explicit request: activate the app and take keyboard focus.
fn focus(ctx: &egui::Context) -> Outcome {
    ctx.send_viewport_cmd(egui::ViewportCommand::Focus);
    ok(Value::Null)
}

/// Applies `ui.set` in order: tool, workspace, theme, focused panel, viewer settings, then the
/// layout fields ([`set_ui_layout`]). An unknown tool, workspace or theme name, or an invalid
/// viewer value, replies with an error after the earlier fields were already applied.
fn set_ui(app: &mut EffectcraftApp, ctx: &egui::Context, p: &Value) -> Outcome {
    let s = |k: &str| p.get(k).and_then(Value::as_str);
    if let Some(t) = s("tool") {
        match Tool::from_name(t) {
            Some(t) => app.ui.tool = t,
            None => return err(format!("unknown tool `{t}`")),
        }
    }
    if let Some(w) = s("workspace") {
        match crate::dock::WORKSPACES.iter().find(|x| x.eq_ignore_ascii_case(w)) {
            Some(w) => app.set_workspace(w),
            None => return err(format!("unknown workspace `{w}`")),
        }
    }
    if let Some(th) = s("theme") {
        match crate::theme::ThemeKind::from_name(th) {
            Some(k) => app.set_theme(ctx, k),
            None => return err("unknown theme (dark, darker, light)"),
        }
    }
    if let Some((f, page)) = s("focused").and_then(crate::panels::pages::resolve) {
        if let Some(page) = page {
            crate::panels::pages::set_front(&mut app.ui, page);
        }
        app.ui.focused = f;
    }
    if let Some(v) = p.get("viewer")
        && let Err(e) = apply_viewer(app, v)
    {
        return err(e);
    }
    set_ui_layout(app, p)
}

/// The remaining `ui.set` fields, applied in the same order after the viewer settings.
fn set_ui_layout(app: &mut EffectcraftApp, p: &Value) -> Outcome {
    if let Some(tl) = p.get("timeline") {
        apply_timeline(app, tl);
    }
    if let Some(b) = p.get("menuBar").and_then(Value::as_bool) {
        app.ui.show_menu_bar = b;
    }
    // Project panel optional columns, e.g. ["type", "duration", "path", "comment"].
    if let Some(Value::Array(a)) = p.get("projectColumns") {
        apply_project_columns(app, a);
    }
    if let Some(b) = p.get("home").and_then(Value::as_bool) {
        app.ui.start_screen = b;
    }
    // Home screen tab: "home", "templates" or "learn".
    if let Some(tab) = p.get("homeTab").and_then(Value::as_str) {
        app.ui.home_learn = tab == "learn";
        app.ui.home_templates = tab == "templates";
    }
    ok(Value::Null)
}

/// Applies viewer `zoom`, the active comp's `res` (stored in the project), `pan` and the
/// `grid`, `rulers`, `safeMargins` and `transparencyGrid` toggles. An unknown resolution name
/// is an error; a resolution change without an active comp is ignored.
fn apply_viewer(app: &mut EffectcraftApp, v: &Value) -> Result<(), String> {
    if let Some(z) = v.get("zoom") {
        app.ui.viewer.zoom = z.as_f64().map(|z| z as f32);
    }
    // The active comp's Resolution (`view.res.*`), saved with the project.
    if let Some(r) = v.get("res").and_then(Value::as_str) {
        let Some(res) = Resolution::ALL.into_iter().find(|x| x.label().eq_ignore_ascii_case(r)) else {
            return Err(format!("unknown resolution `{r}` (auto, full, half, third, quarter)"));
        };
        if let Some(cid) = app.session.active_comp_id()
            && let Err(e) = app.session.set_resolution(cid, res)
        {
            return Err(e.to_string());
        }
    }
    if let Some(Value::Array(a)) = v.get("pan") {
        app.ui.viewer.pan = [a.first().and_then(Value::as_f64).unwrap_or(0.0) as f32, a.get(1).and_then(Value::as_f64).unwrap_or(0.0) as f32];
    }
    for (k, slot) in [
        ("grid", &mut app.ui.viewer.grid),
        ("rulers", &mut app.ui.viewer.rulers),
        ("safeMargins", &mut app.ui.viewer.safe_margins),
        ("transparencyGrid", &mut app.ui.viewer.transparency_grid),
    ] {
        if let Some(b) = v.get(k).and_then(Value::as_bool) {
            *slot = b;
        }
    }
    Ok(())
}

/// Applies timeline `pps`, `start` and `keyLanes` (the clips whose keyframe lanes are open; the
/// old `openLayers` is read as it) to the UI state, leaving absent fields unchanged. lite (plan
/// §14 E): `graphEditor` opens Curves; `showModes` and `openGroups` belonged to the layer timeline
/// and are ignored.
fn apply_timeline(app: &mut EffectcraftApp, tl: &Value) {
    if let Some(v) = tl.get("pps") {
        app.ui.timeline.pps = v.as_f64();
    }
    if let Some(v) = tl.get("start").and_then(Value::as_f64) {
        app.ui.timeline.start = v;
    }
    if tl.get("graphEditor").and_then(Value::as_bool) == Some(true) {
        crate::panels::curves::open_on(app, crate::panels::curves::CurvesTab::Graph);
    }
    if let Some(Value::Array(a)) = tl.get("keyLanes").or_else(|| tl.get("openLayers")) {
        app.ui.timeline.key_lanes = a.iter().filter_map(Value::as_u64).collect();
    }
}

/// Replaces the Project panel's optional columns with the names in `a`, in the canonical
/// `COLUMNS` order; unknown names are kept, sorted after the known ones.
fn apply_project_columns(app: &mut EffectcraftApp, a: &[Value]) {
    let mut cols = vec![];
    for k in a.iter().filter_map(Value::as_str) {
        crate::panels::project::set_column(&mut cols, k, true);
    }
    app.ui.project_columns = cols;
}

/// Shows (`ui.panel.show`) or closes (`ui.panel.close`) the named panel. a merged
/// panel's old name ("Transitions", "Properties") shows the panel it went into on that page, and
/// closes that panel. An unknown panel name
/// is an error.
fn panel(app: &mut EffectcraftApp, method: &str, p: &Value) -> Outcome {
    let s = |k: &str| p.get(k).and_then(Value::as_str);
    let Some(name) = s("panel") else { return err("unknown `panel`") };
    let Some(panel) = PanelKind::from_name(name) else { return err("unknown `panel`") };
    if method == "ui.panel.show" {
        app.show_named(name);
    } else {
        app.close_panel(panel);
    }
    ok(Value::Null)
}

/// The number of synthetic events a gesture queues: `2 * count + 3` for `ui.click` (`count`
/// 1..=512), or 3 for `ui.move`. An out-of-range `count` or an overflow is an error.
fn click_gesture_events(method: &str, p: &Value) -> Result<usize, String> {
    if method != "ui.click" {
        return Ok(3);
    }
    const MAX_CLICK_COUNT: u64 = 512;
    let count = p.get("count").and_then(Value::as_u64).unwrap_or(1);
    if count == 0 || count > MAX_CLICK_COUNT {
        return Err(format!("`count` must be between 1 and {MAX_CLICK_COUNT}"));
    }
    usize::try_from(count).ok().and_then(|n| n.checked_mul(2)).and_then(|n| n.checked_add(3)).ok_or_else(|| "click event count overflow".to_string())
}

/// Queues a click or a plain move at `{id}`'s centre (`fx`/`fy` within its rect, default 0.5)
/// or at `{x, y}`, holding the request's modifiers across the whole gesture. An element that is
/// not on screen returns [`Outcome::Retry`]; the gesture is size-checked against the 4096-event
/// queue limit before anything is pushed. Replies [`Outcome::AfterInput`].
fn click_or_move(app: &mut EffectcraftApp, method: &str, p: &Value) -> Outcome {
    let s = |k: &str| p.get(k).and_then(Value::as_str);
    let pos = match point(app, p) {
        Ok(p) => p,
        Err(e) if e.starts_with(RETRY) => return Outcome::Retry(e.trim_start_matches(RETRY).to_string()),
        Err(e) => return err(e),
    };
    let m = modifiers(p);
    // Validate the complete gesture before mutating the queue; the loopback control
    // channel is externally reachable and must not amplify tiny requests into huge work.
    const MAX_PENDING_EVENTS: usize = 4096;
    let pending = app.synthetic.len();
    let gesture_events = match click_gesture_events(method, p) {
        Ok(events) => events,
        Err(e) => return err(e),
    };
    if pending.checked_add(gesture_events).is_none_or(|n| n > MAX_PENDING_EVENTS) {
        return err("synthetic input queue is full");
    }
    // egui keeps the modifiers from `ModifiersChanged` (not the ones on a pointer event)
    // and the synthetic events arrive one per frame: hold them for the whole gesture.
    app.synthetic.push(egui::Event::ModifiersChanged(m));
    app.synthetic.push(egui::Event::PointerMoved(pos));
    if method == "ui.click" {
        let button = match s("button") {
            Some("right") => egui::PointerButton::Secondary,
            Some("middle") => egui::PointerButton::Middle,
            _ => egui::PointerButton::Primary,
        };
        let count = p.get("count").and_then(Value::as_u64).unwrap_or(1);
        for _ in 0..count {
            app.synthetic.push(egui::Event::PointerButton { pos, button, pressed: true, modifiers: m });
            app.synthetic.push(egui::Event::PointerButton { pos, button, pressed: false, modifiers: m });
        }
    }
    app.synthetic.push(egui::Event::ModifiersChanged(egui::Modifiers::NONE));
    Outcome::AfterInput
}

/// Queues a primary-button drag from `from` to `to` over `steps` interpolated moves (default
/// 12, at least 2, at most 2048), with the request's modifiers. Both endpoints are resolved
/// first (an unseen element returns [`Outcome::Retry`]) and the event count is checked against
/// the 4096-event queue limit. Replies [`Outcome::AfterInput`].
fn drag(app: &mut EffectcraftApp, p: &Value) -> Outcome {
    let (Some(from), Some(to)) = (p.get("from"), p.get("to")) else { return err("need `from` and `to`") };
    let (a, b) = match (point(app, from), point(app, to)) {
        (Ok(a), Ok(b)) => (a, b),
        (Err(e), _) | (_, Err(e)) if e.starts_with(RETRY) => return Outcome::Retry(e.trim_start_matches(RETRY).to_string()),
        (Err(e), _) | (_, Err(e)) => return err(e),
    };
    let steps = p.get("steps").and_then(Value::as_u64).unwrap_or(12).max(2);
    const MAX_PENDING_EVENTS: usize = 4096;
    const MAX_DRAG_STEPS: u64 = 2048;
    if steps > MAX_DRAG_STEPS {
        return err(format!("`steps` must be at most {MAX_DRAG_STEPS}"));
    }
    let Some(gesture_events) = usize::try_from(steps).ok().and_then(|n| n.checked_add(5)) else { return err("drag event count overflow") };
    if app.synthetic.len().checked_add(gesture_events).is_none_or(|n| n > MAX_PENDING_EVENTS) {
        return err("synthetic input queue is full");
    }
    let m = modifiers(p);
    app.synthetic.push(egui::Event::ModifiersChanged(m));
    app.synthetic.push(egui::Event::PointerMoved(a));
    app.synthetic.push(egui::Event::PointerButton { pos: a, button: egui::PointerButton::Primary, pressed: true, modifiers: m });
    for i in 1..=steps {
        let f = i as f32 / steps as f32;
        app.synthetic.push(egui::Event::PointerMoved(a + (b - a) * f));
    }
    app.synthetic.push(egui::Event::PointerButton { pos: b, button: egui::PointerButton::Primary, pressed: false, modifiers: m });
    app.synthetic.push(egui::Event::ModifiersChanged(egui::Modifiers::NONE));
    Outcome::AfterInput
}

/// Queues a move to the target point, a wheel event of `dx`, `dy` (`unit`: points or lines) with
/// the request's modifiers, a pinch's zoom factor, and a released Extra1 button. Replies
/// [`Outcome::AfterInput`].
fn scroll(app: &mut EffectcraftApp, p: &Value) -> Outcome {
    let pos = match point(app, p) {
        Ok(p) => p,
        Err(e) => return err(e),
    };
    let dx = p.get("dx").and_then(Value::as_f64).unwrap_or(0.0) as f32;
    let dy = p.get("dy").and_then(Value::as_f64).unwrap_or(0.0) as f32;
    let line = p.get("unit").and_then(Value::as_str) == Some("line");
    let unit = if line { egui::MouseWheelUnit::Line } else { egui::MouseWheelUnit::Point };
    // Without a `source`, a scroll in lines is a mouse wheel and one in points comes from an
    // unnamed device, as on Windows, Linux and the web.
    let source = match p.get("source").and_then(Value::as_str) {
        Some("trackpad") => egui::MouseWheelSource::Trackpad,
        Some("wheel") => egui::MouseWheelSource::Wheel,
        _ if line => egui::MouseWheelSource::Wheel,
        _ => egui::MouseWheelSource::Unknown,
    };
    app.synthetic.push(egui::Event::PointerMoved(pos));
    if dx != 0.0 || dy != 0.0 {
        app.synthetic.push(egui::Event::MouseWheel { unit, delta: egui::vec2(dx, dy), modifiers: modifiers(p), phase: egui::TouchPhase::Move, source });
    }
    if let Some(pinch) = p.get("pinch").and_then(Value::as_f64).filter(|z| z.is_finite() && *z > 0.0) {
        app.synthetic.push(egui::Event::Zoom(pinch as f32));
    }
    app.synthetic.push(egui::Event::PointerButton {
        pos: egui::pos2(-100.0, -100.0),
        button: egui::PointerButton::Extra1,
        pressed: false,
        modifiers: Default::default(),
    });
    Outcome::AfterInput
}

/// Queues a press and release of `key`, whose name may carry a shortcut (`Cmd+Shift+Z`); the
/// separate `modifiers` flags are added. A `Physical+` prefix makes the key positional. An
/// unknown key name is an error.
fn key(app: &mut EffectcraftApp, p: &Value) -> Outcome {
    let s = |k: &str| p.get(k).and_then(Value::as_str);
    let Some(name) = s("key") else { return err("missing `key`") };
    let Some((mut m, key)) = crate::menus::parse_shortcut(name) else { return err(format!("unknown key `{name}`")) };
    let extra = modifiers(p);
    m |= extra;
    let physical_key = name.starts_with("Physical+").then_some(key);
    app.synthetic.push(egui::Event::Key { key, physical_key, pressed: true, repeat: false, modifiers: m });
    app.synthetic.push(egui::Event::Key { key, physical_key, pressed: false, repeat: false, modifiers: m });
    Outcome::AfterInput
}

/// Queues a text event with `text`, followed by a released F35 key. Missing `text` is an
/// error.
fn type_text(app: &mut EffectcraftApp, p: &Value) -> Outcome {
    let Some(text) = p.get("text").and_then(Value::as_str) else { return err("missing `text`") };
    app.synthetic.push(egui::Event::Text(text.to_string()));
    app.synthetic.push(egui::Event::Key { key: egui::Key::F35, physical_key: None, pressed: false, repeat: false, modifiers: Default::default() });
    Outcome::AfterInput
}

/// Converts comp pixel `x`, `y` to a screen point with the viewer's current transform, or
/// returns [`Outcome::Retry`] while the viewer is not visible.
fn viewer_locate(ctx: &egui::Context, p: &Value) -> Outcome {
    let (Some(x), Some(y)) = (p.get("x").and_then(Value::as_f64), p.get("y").and_then(Value::as_f64)) else {
        return err("need `x`, `y` (comp pixels)");
    };
    match crate::panels::viewer::comp_to_screen(ctx, [x as f32, y as f32]) {
        Some(pt) => ok(json!({"x": pt.x, "y": pt.y})),
        None => Outcome::Retry("the composition viewer is not visible".into()),
    }
}

/// Converts a point (`{id}`, or `{x, y}`) to comp pixels; replies with an error when the
/// viewer is not visible.
fn viewer_hit(app: &mut EffectcraftApp, ctx: &egui::Context, p: &Value) -> Outcome {
    let pos = match point(app, p) {
        Ok(p) => p,
        Err(e) => return err(e),
    };
    match crate::panels::viewer::screen_to_comp(ctx, pos) {
        Some(c) => ok(json!({"x": c[0], "y": c[1]})),
        None => err("the composition viewer is not visible"),
    }
}

/// Applies `action` (`play`, `stop`, `toggle` (the default), `status`; others are refused) at `now` and replies with the
/// playing state, current time in seconds, whether audio is present and the meter's level and
/// peak in dB.
fn playback(app: &mut EffectcraftApp, p: &Value, now: f64) -> Outcome {
    let action = p.get("action").and_then(Value::as_str).unwrap_or("toggle");
    match action {
        "play" => app.play(now),
        "stop" => app.stop(),
        "status" => {}
        "toggle" => app.toggle_play(now),
        other => return err(format!("unknown playback action `{other}`: use play, stop, toggle or status")),
    }
    ok(
        json!({"playing": app.playback.playing, "time": app.session.time().seconds(), "audio": app.audio.is_some(), "levelsDb": app.meter.level_db, "peaksDb": app.meter.peak_db}),
    )
}

/// Resolves the capture target — a named panel, an element id, or the whole window — and
/// returns [`Outcome::Retry`] while a requested panel or element is not registered, so a
/// missing target is never silently captured as the window. Requests a repaint without raising
/// or focusing the window and returns [`Outcome::Screenshot`]; the target is resolved again
/// when the capture is issued.
fn screenshot(app: &mut EffectcraftApp, ctx: &egui::Context, p: &Value) -> Outcome {
    let s = |k: &str| p.get(k).and_then(Value::as_str);
    // A file the project reads is never the output.
    if let Some(path) = s("path")
        && let Err(e) = app.session.refuse_export(path)
    {
        return err(e);
    }
    // The panel/element is an identity, not a rectangle: it is resolved when the capture
    // is issued (after the UI settles), so a panel that moves meanwhile is not cropped
    // with its old rectangle.
    let target = match s("panel") {
        Some(name) => match PanelKind::from_name(name) {
            Some(pk) => crate::ShotTarget::Panel(pk),
            None => return err(format!("unknown panel `{name}`")),
        },
        None => s("id").map_or(crate::ShotTarget::Window, |id| crate::ShotTarget::Id(id.to_string())),
    };
    if let crate::ShotTarget::Id(id) = &target
        && let Some(e) = nle::removed(id)
    {
        return err(e);
    }
    // Asking for one element and silently capturing the whole window would hide a missing
    // panel: wait for it like any other not-yet-laid-out control.
    let missing = match &target {
        crate::ShotTarget::Panel(pk) => app.auto.find(&format!("panel.{}", pk.id())).is_none(),
        crate::ShotTarget::Id(id) => app.auto.find(id).is_none(),
        crate::ShotTarget::Window | crate::ShotTarget::Rect(_) => false,
    };
    if missing {
        return Outcome::Retry(match &target {
            crate::ShotTarget::Panel(pk) => format!("the {} panel is not on screen", pk.title()),
            crate::ShotTarget::Id(id) => format!("no element `{id}` is on screen"),
            crate::ShotTarget::Window | crate::ShotTarget::Rect(_) => "the element is not on screen".into(),
        });
    }
    // Request a repaint without raising the window or taking keyboard focus.
    app.raise_for_control(ctx);
    Outcome::Screenshot { path: s("path").map(str::to_string), target }
}

/// Asks the viewport for an inner size of `width`×`height` pixels (default 1600×1000).
fn resize(ctx: &egui::Context, p: &Value) -> Outcome {
    let w = p.get("width").and_then(Value::as_f64).unwrap_or(1600.0) as f32;
    let h = p.get("height").and_then(Value::as_f64).unwrap_or(1000.0) as f32;
    ctx.send_viewport_cmd(egui::ViewportCommand::InnerSize(egui::vec2(w, h)));
    ok(Value::Null)
}

/// Sends the viewport close request. `force: true` marks the unsaved-changes state as
/// quitting, so a modified project closes without the save prompt.
fn quit(app: &mut EffectcraftApp, ctx: &egui::Context, p: &Value) -> Outcome {
    // A modified project asks to save first unless `force: true`.
    if p.get("force").and_then(Value::as_bool).unwrap_or(false) {
        app.dialog_state.unsaved.quitting = true;
    }
    ctx.send_viewport_cmd(egui::ViewportCommand::Close);
    ok(Value::Null)
}

/// `render.frame {comp?, time?, max_side?, path?, base64?, write?}`: render a comp frame through the session
/// (independent of the viewer zoom/resolution) and return it as PNG, written to `path` (default a
/// temp file) or inline as base64 when `base64: true`. `write: true` with `base64: true` does both.
fn render_frame(app: &EffectcraftApp, p: &Value) -> Outcome {
    let s = &app.session;
    // A file the project reads is never the output (checked before rendering).
    if let Some(path) = p.get("path").and_then(Value::as_str)
        && let Err(e) = s.refuse_export(path)
    {
        return err(e);
    }
    let cid = match s.resolve_comp(p.get("comp")) {
        Ok(c) => c,
        Err(e) => return err(e),
    };
    let (t, max_side) = match frame_params(p) {
        Ok((t, m)) => (t.map(effectcraft_time::Tick::from_seconds_f64).unwrap_or_else(|| s.time()), m),
        Err(e) => return err(e),
    };
    let transparent = p.get("transparent").and_then(Value::as_bool).unwrap_or(false);
    let ai = effectcraft_render::ai::Ticket::local(); // The reply names a failed AI step
    let (w, h, rgba) = match effectcraft_render::ai::with_ticket(ai.clone(), || s.render_rgba8_alpha(cid, t, max_side, transparent)) {
        Ok(r) => r,
        Err(e) => return err(e),
    };
    let png = match encode_png(&rgba, w, h) {
        Ok(p) => p,
        Err(e) => return err(e),
    };
    let mut out = json!({"comp": cid.0, "time": t.seconds(), "width": w, "height": h});
    if let Some(w) = effectcraft_render::ai::frame_warning(&ai) {
        out["warning"] = json!(w);
    }
    // (the web has no file system: inline unless a path is given)
    let inline = p.get("base64").and_then(Value::as_bool).unwrap_or(cfg!(target_arch = "wasm32") && p.get("path").is_none());
    if inline && !p.get("write").and_then(Value::as_bool).unwrap_or(false) {
        out["png"] = json!(base64(&png));
        return ok(out);
    }
    let path = p
        .get("path")
        .and_then(Value::as_str)
        .map(str::to_string)
        .unwrap_or_else(|| std::env::temp_dir().join(format!("hollistic-frame-{}.png", std::process::id())).to_string_lossy().to_string());
    if inline {
        out["png"] = json!(base64(&png));
    }
    match s.write_output(&path, &png) {
        Ok(()) => {
            out["path"] = json!(path);
            ok(out)
        }
        Err(e) => err(format!("cannot write {path}: {e}")),
    }
}

/// Hollistic: `render.frame`'s `time` (seconds; `None`: the current time) and `max_side` (pixels,
/// 0 or absent: the comp's size). Hostile values are errors: a time that isn't a finite number
/// and a `max_side` that isn't a positive whole number of pixels. A float `max_side` (`1e9`) used
/// to become 0, the full size, and a 30000 × 30000 comp then aborted the app; a fraction is
/// rounded now, and the engine refuses a frame too big for the machine.
pub(crate) fn frame_params(p: &Value) -> Result<(Option<f64>, u32), String> {
    let time = match p.get("time").or(p.get("seconds")).filter(|v| !v.is_null()) {
        None => None,
        Some(v) => Some(v.as_f64().filter(|t| t.is_finite() && t.abs() <= 1e9).ok_or_else(|| format!("time must be a number of seconds (got {v})"))?),
    };
    let max_side = match p.get("max_side").or(p.get("maxSide")).filter(|v| !v.is_null()) {
        None => 0,
        Some(v) => match (v.as_u64(), v.as_f64()) {
            (Some(n), _) => u32::try_from(n).unwrap_or(u32::MAX),
            (None, Some(f)) if f.is_finite() && f >= 1.0 => f.round().min(f64::from(u32::MAX)) as u32,
            _ => return Err(format!("max_side must be a whole number of pixels, 1 or more (0: the comp's size); got {v}")),
        },
    };
    Ok((time, max_side))
}

/// Standard base64 (RFC 4648, padded).
pub fn base64(data: &[u8]) -> String {
    const A: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut s = String::with_capacity(data.len().div_ceil(3) * 4);
    for c in data.chunks(3) {
        let n = (c[0] as u32) << 16 | (*c.get(1).unwrap_or(&0) as u32) << 8 | *c.get(2).unwrap_or(&0) as u32;
        for i in 0..4 {
            if i <= c.len() {
                s.push(A[(n >> (18 - 6 * i) & 63) as usize] as char);
            } else {
                s.push('=');
            }
        }
    }
    s
}

/// Builds the `ui.inspect` reply: window size and pixels per point, fps, UI state with the
/// active comp's viewer resolution, playback and time, active comp, selected layer/key counts,
/// registered element count, keyboard focus (egui id, rect, automation ids and rect
/// candidates), fresh window focus, workspace storage error, open dialog and last frame time.
pub fn inspect(app: &EffectcraftApp, ctx: &egui::Context) -> Value {
    // A logic-only tick refreshes the viewport information but not `InputState`'s screen rect.
    let size = ctx.input(|i| i.viewport().inner_rect).map_or_else(|| ctx.content_rect().size(), |r| r.size());
    let keyboard_focus = ctx.memory(|m| m.focused()).map(|id| {
        let response = ctx.read_response(id);
        let rect = response.as_ref().map(|r| [r.rect.min.x, r.rect.min.y, r.rect.width(), r.rect.height()]);
        // The registry names screen elements independently of egui's internal ids. Report
        // exact rectangle matches rather than guessing which enclosing panel owns focus.
        let candidates: Vec<&str> = app
            .auto
            .previous
            .iter()
            .filter(|e| rect.is_some_and(|r| e.rect.iter().zip(r).all(|(a, b)| (*a - b).abs() < 0.01)))
            .map(|e| e.id.as_str())
            .collect();
        let automation_id = app.auto.elements.iter().chain(app.auto.previous.iter()).find(|e| e.response_id == Some(id)).map(|e| e.id.as_str());
        json!({"id": format!("{:016x}", id.value()), "rect": rect, "automationId": automation_id, "registryCandidates": candidates})
    });
    let mut ui = json!(app.ui);
    // The viewer's Resolution is the active comp's (kept in the project).
    if let Some(v) = ui.get_mut("viewer").and_then(Value::as_object_mut) {
        v.insert("res".into(), json!(app.viewer_res()));
    }
    json!({
        "window": [size.x, size.y],
        "pixelsPerPoint": ctx.pixels_per_point(),
        "fps": app.fps,
        "ui": ui,
        "playing": app.playback.playing,
        "time": app.session.time().seconds(),
        "activeComp": app.session.state.active_comp.map(|i| i.0),
        "selectedLayers": app.session.state.selected_layers.iter().map(|c| c.0).collect::<Vec<_>>(),
        "selectedKeys": app.session.state.selected_keys.len(),
        "elements": app.auto.previous.len(),
        "keyboardFocus": keyboard_focus,
        // Fresh viewport focus only: in a logic-only tick `InputState::focused` still holds the
        // previous full pass's value, and the app field is that same fresh value.
        "windowFocused": ctx.input(|i| i.viewport().focused).unwrap_or(app.focused),
        "workspaceStorageError": app.workspace_store.error,
        // Hollistic: the Export dialog keeps its state in egui memory, not `app.dialog`.
        "dialog": app.dialog.map(|d| format!("{d:?}")).or_else(|| crate::panels::edit_timeline::export_dialog_open(ctx).then(|| "ExportSequence".to_string())),
        "renderMs": app.frames.last_ms.lock().map(|v| *v).unwrap_or(0.0),
        "memory": memory_report(app),
    })
}

/// Hollistic: what the editor's caches hold now (MB), for `ui.inspect`: the RAM preview, the
/// layer cache, the footage pool (cached and hot frames), the decoders' own frame caches, the
/// frames rendering, and the budgets they follow.
fn memory_report(app: &EffectcraftApp) -> Value {
    let mb = |b: u64| (b as f64 / f64::from(1 << 20)).round();
    let media = effectcraft_engine::render::footage_memory();
    let budgets = app.session.cache_budgets(); // Hollistic: parked while an export runs
    let ledger = effectcraft_engine::render::frame_budget::global();
    json!({
        "previewMb": mb(app.frames.held_bytes() as u64),
        "layerMb": mb(app.session.layer_cache.stats().bytes as u64),
        "footageMb": media.map(|m| mb(m.cached as u64)),
        "footageHotMb": media.map(|m| mb(m.hot as u64)),
        "openMovies": media.map(|m| m.open_movies),
        "decoderCacheMb": media.map(|m| mb(m.decoder_cache as u64)),
        "liveDecoders": media.map(|m| m.live_decoders),
        "framesRenderingMb": mb(ledger.admitted()),
        "budgetsMb": {"preview": mb(budgets.preview as u64), "layer": mb(budgets.layer as u64), "footage": mb(budgets.media as u64), "frames": mb(ledger.limit())},
        "pressure": effectcraft_engine::pressure::level().name(),
    })
}

/// Save a screenshot (optionally cropped to a rect in points) as PNG; returns the reply JSON.
///
/// `crop` is relative to the image's own origin (the issued surface's top-left corner), and
/// `scale` is the returned image's pixels per point in x and y, derived from the image size and
/// the issued rect. The image can be smaller than requested when the adapter-limit fit (E2)
/// applies, so its own scale — never the issued or current pixels-per-point — cuts the crop:
/// any other scale reads a shifted or rescaled region.
pub fn save_screenshot(image: &egui::ColorImage, path: Option<&str>, crop: Option<[f32; 4]>, scale: [f64; 2]) -> Value {
    let [w, h] = image.size;
    let [sx, sy] = scale;
    if w == 0 || h == 0 || !sx.is_finite() || sx <= 0.0 || !sy.is_finite() || sy <= 0.0 {
        return json!({"ok": false, "error": "the screenshot has no pixels to save"});
    }
    if image.pixels.len() != w.saturating_mul(h) {
        return json!({"ok": false, "error": "the screenshot's pixels do not match its dimensions"});
    }
    let px = |v: f64, s: f64| (v * s).max(0.0) as usize;
    let (x0, y0, cw, ch) = match crop {
        Some([x, y, cw, ch]) if [x, y, cw, ch].iter().all(|v| v.is_finite()) => {
            let x0 = px(x as f64, sx).min(w);
            let y0 = px(y as f64, sy).min(h);
            (x0, y0, px(cw as f64, sx).min(w - x0), px(ch as f64, sy).min(h - y0))
        }
        Some(_) => return json!({"ok": false, "error": "the screenshot crop is not a finite rectangle"}),
        None => (0, 0, w, h),
    };
    let mut rgba = Vec::with_capacity(cw.saturating_mul(ch).saturating_mul(4));
    for y in y0..y0 + ch {
        for x in x0..x0 + cw {
            let Some(c) = image.pixels.get(y * w + x) else {
                return json!({"ok": false, "error": "the screenshot's pixels do not match its dimensions"});
            };
            rgba.extend_from_slice(&[c.r(), c.g(), c.b(), 255]);
        }
    }
    if path.is_none() && cfg!(target_arch = "wasm32") {
        // no file system on the web: inline PNG
        return match encode_png(&rgba, cw as u32, ch as u32) {
            Ok(png) => json!({"ok": true, "result": {"png": base64(&png), "width": cw, "height": ch}}),
            Err(e) => json!({"ok": false, "error": e}),
        };
    }
    let path = path.map(str::to_string).unwrap_or_else(|| std::env::temp_dir().join("effectcraft-screenshot.png").to_string_lossy().to_string());
    match encode_png(&rgba, cw as u32, ch as u32) {
        Ok(png) => match std::fs::write(&path, png) {
            Ok(()) => json!({"ok": true, "result": {"path": path, "width": cw, "height": ch}}),
            Err(e) => json!({"ok": false, "error": e.to_string()}),
        },
        Err(e) => json!({"ok": false, "error": e}),
    }
}

/// Minimal PNG encoder (stored deflate blocks, no compression dependency).
pub fn encode_png(rgba: &[u8], w: u32, h: u32) -> Result<Vec<u8>, String> {
    fn chunk(out: &mut Vec<u8>, ty: &[u8], data: &[u8]) {
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        let mut c = Vec::with_capacity(4 + data.len());
        c.extend_from_slice(ty);
        c.extend_from_slice(data);
        out.extend_from_slice(&c);
        out.extend_from_slice(&crc(&c).to_be_bytes());
    }
    fn crc(d: &[u8]) -> u32 {
        let mut c = 0xFFFF_FFFFu32;
        for &b in d {
            c ^= b as u32;
            for _ in 0..8 {
                c = if c & 1 != 0 { (c >> 1) ^ 0xEDB8_8320 } else { c >> 1 };
            }
        }
        !c
    }
    let mut raw = Vec::with_capacity((w as usize * 4 + 1) * h as usize);
    for y in 0..h as usize {
        raw.push(0);
        raw.extend_from_slice(&rgba[y * w as usize * 4..(y + 1) * w as usize * 4]);
    }
    // zlib stream with stored blocks
    let mut z = vec![0x78, 0x01];
    for (i, block) in raw.chunks(65535).enumerate() {
        let last = (i + 1) * 65535 >= raw.len();
        z.push(last as u8);
        z.extend_from_slice(&(block.len() as u16).to_le_bytes());
        z.extend_from_slice(&(!(block.len() as u16)).to_le_bytes());
        z.extend_from_slice(block);
    }
    let (mut a, mut b) = (1u32, 0u32);
    for &x in &raw {
        a = (a + x as u32) % 65521;
        b = (b + a) % 65521;
    }
    z.extend_from_slice(&((b << 16) | a).to_be_bytes());
    let mut out = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
    let mut ihdr = Vec::new();
    ihdr.extend_from_slice(&w.to_be_bytes());
    ihdr.extend_from_slice(&h.to_be_bytes());
    ihdr.extend_from_slice(&[8, 6, 0, 0, 0]);
    chunk(&mut out, b"IHDR", &ihdr);
    chunk(&mut out, b"IDAT", &z);
    chunk(&mut out, b"IEND", &[]);
    Ok(out)
}

#[cfg(test)]
mod tests {
    /// Hollistic: the tester's `render.frame {"time": 1e300, "max_side": 1e9}` read `max_side` as 0
    /// (full size) and aborted the app on a 30000 × 30000 comp; hostile values are errors now.
    #[test]
    fn render_frame_params_refuse_hostile_values() {
        use serde_json::json;
        let f = |p| super::frame_params(&p);
        assert!(f(json!({"time": 1e300})).is_err());
        assert!(f(json!({"time": "soon"})).is_err());
        assert!(f(json!({"max_side": -5})).is_err());
        assert!(f(json!({"max_side": 0.5})).is_err());
        assert!(f(json!({"max_side": "big"})).is_err());
        assert_eq!(f(json!({"max_side": 1e9})), Ok((None, 1_000_000_000)), "a float is a size, never 0");
        assert_eq!(f(json!({"max_side": 640.4, "time": 2.5})), Ok((Some(2.5), 640)));
        assert_eq!(f(json!({"maxSide": 0})), Ok((None, 0)), "0: the comp's size, as documented");
        assert_eq!(f(json!({})), Ok((None, 0)));
    }

    #[test]
    fn a_native_render_with_no_running_jobs_still_checks_its_own_completion() {
        let waiter = super::JobWaiter {
            command: "renderQueue.render".into(),
            params: serde_json::json!({}),
            result: serde_json::json!({"rendering": true, "items": []}),
            jobs: vec![],
            log_cursor: 0,
            render: Some(std::sync::Arc::new(effectcraft_engine::render_queue::JobShared::default())),
        };
        let super::Outcome::AwaitJobs(waiter) = waiter.into_outcome() else {
            panic!("a finished native render must still pass through completion polling");
        };
        let mut app = crate::EffectcraftApp::new(effectcraft_engine::Session::default());
        assert!(!waiter.pending(&app));
        let reply = waiter.finish(&mut app);
        assert_eq!(reply["ok"], false, "an abandoned render cannot silently report a replacement project's queue");
        assert!(reply["error"].as_str().unwrap().contains("replaced before completion"));
    }

    #[test]
    fn a_waited_follow_that_failed_replies_with_its_error() {
        let waiter = super::JobWaiter {
            command: "track.follow".into(),
            params: serde_json::json!({"wait": true}),
            result: serde_json::json!({"running": true, "frames": 24}),
            jobs: vec![],
            log_cursor: 0,
            render: None,
        };
        let mut app = crate::EffectcraftApp::new(effectcraft_engine::Session::default());
        app.session.follow_failed = Some("Follow an Object: the object couldn't be followed.".into());
        let reply = waiter.finish(&mut app);
        assert_eq!(reply["ok"], false, "{reply}");
        assert!(reply["error"].as_str().unwrap().contains("couldn't be followed"));
        assert!(app.session.follow_failed.is_none());
    }

    #[test]
    fn base64_rfc4648_vectors() {
        for (i, o) in [("", ""), ("f", "Zg=="), ("fo", "Zm8="), ("foo", "Zm9v"), ("foob", "Zm9vYg=="), ("fooba", "Zm9vYmE="), ("foobar", "Zm9vYmFy")] {
            assert_eq!(super::base64(i.as_bytes()), o);
        }
    }
}
