//! `effectcraft-regress __gpu-child …`: one GPU-tier workflow, in a process whose
//! environment the parent ([`crate::gpu`]) pointed into a scratch folder.
//!
//! - The session is the CLI's wired one (`apps/effectcraft-cli/src/main.rs` `session`): the AI
//!   bridge with the scratch `ai.json`, the shared ML worker host, and the GPU compositor
//!   (`Gpu::try_headless`, on the backend `WGPU_BACKEND` names). Like the CPU tier it has no
//!   settings store, no disk cache and NVDEC off, unless the workflow says `gpu.nvdec` (0550,
//!   the export matrix decodes its movies back on NVDEC). A workflow with `requires.nvenc` is
//!   SKIPped on a machine without NVENC ([`nvenc_skip`]).
//! - A workflow that needs AI first asks the worker `hello` (as `ai-check` does: a CUDA build
//!   answering on the CPU, or without ONNX Runtime's CUDA provider, fails the workflow), then
//!   `check {models: requires}`: a missing model skips the workflow (`model missing: <id>`). The
//!   child never sends `download`.
//! - The steps run on the CPU tier's runner (settling between steps), with the real models in the
//!   AI slots, and the project is saved at every checkpoint for the dx12 run.
//! - `--parity` (the dx12 run) opens each saved checkpoint project instead, renders the same frames
//!   and signatures, and writes them beside the Vulkan run's.
//!
//! The results go to `<out>\<workflow>\<sub>\result.json`; the parent compares and reports.

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::time::{Duration, Instant};

use effectcraft_aibridge::worker::MlHost;
use effectcraft_automation::Backend;
use effectcraft_ml_protocol::{CheckParams, CheckReply, Command, HelloReply};
use serde_json::{Map, json};

use crate::gpu::{empty_result, result_to_json};
use crate::refs::Dirs;
use crate::workflow::{self, Check, Checkpoint, CheckpointResult, Outcome, RenderSpec, Step, Workflow, WorkflowResult};

/// How long the worker gets to start and answer (`ai-check` waits as long).
const HELLO: Duration = Duration::from_secs(120);

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChildArgs {
    pub workflow: String,
    /// The run's folder (`regression\out\<run-id>`).
    pub out: PathBuf,
    pub media: PathBuf,
    /// `gpu` or `dx12`.
    pub sub: String,
    pub parity: bool,
}

pub fn parse_args(args: &[String]) -> Result<ChildArgs, String> {
    let (mut workflow, mut out, mut media, mut sub, mut parity) = (None, None, None, "gpu".to_string(), false);
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut val = |what: &str| it.next().cloned().ok_or_else(|| format!("{what} needs a value"));
        match a.as_str() {
            "--workflow" => workflow = Some(val("--workflow")?),
            "--out" => out = Some(PathBuf::from(val("--out")?)),
            "--media" => media = Some(PathBuf::from(val("--media")?)),
            "--sub" => sub = val("--sub")?,
            "--parity" => parity = true,
            other => return Err(format!("__gpu-child: unknown argument {other}")),
        }
    }
    Ok(ChildArgs {
        workflow: workflow.ok_or("__gpu-child: --workflow")?,
        out: out.ok_or("__gpu-child: --out")?,
        media: media.ok_or("__gpu-child: --media")?,
        sub,
        parity,
    })
}

/// What's wrong with the worker's `hello` for the GPU tier (`ai-check`'s rules, and a CPU-only
/// build is wrong too: this tier is the CUDA one).
pub fn hello_problem(h: &HelloReply) -> Option<String> {
    if !h.cuda_build {
        return Some(format!("the ML worker is not a CUDA build (device {}): run build-and-install.ps1 -NoInstall", h.device));
    }
    if !h.device.starts_with("cuda:") {
        return Some(format!("the CUDA worker runs on the CPU: {}", h.device_error.as_deref().unwrap_or("no reason given")));
    }
    if !h.ort.cuda {
        return Some(format!("ONNX Runtime has no CUDA: {}", h.ort.error.as_deref().unwrap_or("ONNX Runtime isn't loaded")));
    }
    None
}

/// The ids of `wanted` that `reply` doesn't report present (absent from the registry counts).
pub fn missing_models(reply: &CheckReply, wanted: &[String]) -> Vec<String> {
    wanted.iter().filter(|id| !reply.models.iter().any(|m| &m.id == *id && m.present)).cloned().collect()
}

/// The adapter this process's compositor opened (`<name> (<Backend>)`): the stamp
/// of the run is that one, not whichever adapter Vulkan lists first.
static OPENED: std::sync::OnceLock<String> = std::sync::OnceLock::new();

/// What the result reports of this process: the adapter it opened and the worker's
/// device (`None`: it opened neither).
fn child_machine(device: Option<String>) -> Option<serde_json::Value> {
    let mut m = match OPENED.get() {
        Some(opened) => crate::machine::opened_json(opened, &crate::machine::rows()),
        None => json!({}),
    };
    if let Some(d) = device {
        m["workerDevice"] = json!(d);
    }
    m.as_object().is_some_and(|o| !o.is_empty()).then_some(m)
}

/// The GPU tier's session (the CLI's wiring, made hermetic like the CPU tier's).
pub fn gpu_session(run_dir: &Path) -> Result<effectcraft_engine::Session, String> {
    session_with(run_dir, false)
}

/// [`gpu_session`] with hardware decode (NVDEC) on, for a workflow that says
/// `gpu.nvdec`: a movie decodes the way the app decodes it. Where NVDEC can't take a stream the
/// pool falls back to the CPU decoder, as in the app.
pub fn gpu_session_nvdec(run_dir: &Path) -> Result<effectcraft_engine::Session, String> {
    session_with(run_dir, true)
}

fn session_with(run_dir: &Path, hardware_decode: bool) -> Result<effectcraft_engine::Session, String> {
    let mut s = effectcraft_host::session();
    effectcraft_media::set_hardware_decode(hardware_decode);
    let config = effectcraft_host::config_dir();
    let ai = config.as_ref().and_then(|d| std::fs::read_to_string(d.join("ai.json")).ok());
    effectcraft_aibridge::install(effectcraft_aibridge::parse_settings(ai.as_deref()));
    MlHost::ensure_installed(config.as_deref());
    let models = run_dir.join("models");
    std::fs::create_dir_all(&models).map_err(|e| format!("{}: {e}", models.display()))?;
    s.models_dir = Some(models);
    s.config = None;
    s.disk_cache = None;
    let g = effectcraft_gpu::Gpu::try_headless().map_err(|e| format!("no usable GPU adapter ({e})"))?;
    let _ = OPENED.set(effectcraft_render::Accelerator::name(&g));
    s.accel = Some(Arc::new(g));
    s.accel_note = None;
    Ok(s)
}

/// Why NVENC can't be used here (`Err`), from the driver's own loader.
#[cfg(all(windows, target_arch = "x86_64"))]
fn nvenc_probe() -> Result<(), String> {
    effectcraft_nvcodec::encoder_available().map_err(|e| e.to_string())
}

/// Why NVENC can't be used here (`Err`): only Windows x64 has it.
#[cfg(not(all(windows, target_arch = "x86_64")))]
fn nvenc_probe() -> Result<(), String> {
    Err("NVENC needs Windows x64 with an NVIDIA GPU".into())
}

/// The SKIP reason of a workflow that `requires.nvenc` when `probe` says NVENC
/// can't be used (never a FAIL: a machine without it just doesn't run those rows), else `None`.
pub fn nvenc_skip(wf: &Workflow, probe: &dyn Fn() -> Result<(), String>) -> Option<String> {
    if !wf.nvenc {
        return None;
    }
    probe().err().map(|why| format!("nvenc unavailable ({why})"))
}

fn needs_ai(wf: &Workflow) -> bool {
    !wf.requires.is_empty() || !wf.gpu_ai.is_null()
}

/// `hello` (and, with `requires`, `check`): the worker's device, or why the workflow fails
/// (`Err`) or is skipped (`Ok(Err)`).
fn worker_ready(wf: &Workflow, check_models: bool) -> Result<Result<String, String>, String> {
    let host = MlHost::ensure_installed(effectcraft_host::config_dir().as_deref());
    let h = host.hello(HELLO).map_err(|e| format!("the ML worker did not answer: {e}"))?;
    if let Some(p) = hello_problem(&h) {
        return Err(p);
    }
    if check_models && !wf.requires.is_empty() {
        let cmd = Command::Check(CheckParams { models: Some(wf.requires.clone()), verify: false });
        let reply: CheckReply = host.call_as(&cmd, HELLO).map_err(|e| format!("the worker's model check failed: {e}"))?;
        if let Some(m) = missing_models(&reply, &wf.requires).first() {
            return Ok(Err(format!("model missing: {m}")));
        }
    }
    Ok(Ok(h.device))
}

fn load(name: &str) -> Result<Workflow, String> {
    let all = workflow::load_dir(&workflow::workflows_dir())?;
    let wf = all.iter().find(|w| w.name == name).ok_or_else(|| format!("no workflow `{name}`"))?;
    wf.for_tier("gpu")
}

/// The Vulkan run: the workflow's steps and checkpoints.
fn tier_run(a: &ChildArgs, dir: &Path) -> WorkflowResult {
    let mut res = empty_result(&a.workflow, "gpu", dir.to_path_buf());
    let wf = match load(&a.workflow) {
        Ok(w) => w,
        Err(e) => {
            res.error = Some(e);
            return res;
        }
    };
    if let Some(why) = nvenc_skip(&wf, &nvenc_probe) {
        res.skipped = Some(why);
        return res;
    }
    let mut device = None;
    if needs_ai(&wf) {
        match worker_ready(&wf, true) {
            Err(e) => {
                res.error = Some(e);
                return res;
            }
            Ok(Err(skip)) => {
                res.skipped = Some(skip);
                return res;
            }
            Ok(Ok(d)) => device = Some(d),
        }
    }
    let mut runner = match crate::hooks::runner() {
        Ok(r) => r,
        Err(e) => {
            res.error = Some(e);
            return res;
        }
    };
    runner.with_session(if wf.gpu_nvdec { gpu_session_nvdec } else { gpu_session }).real_ai(true).save_projects(true);
    let dirs = Dirs { tier: "gpu".into(), refs: None, media: a.media.clone(), out: a.out.clone(), missing_is_skip: false, sub: Some(a.sub.clone()) };
    let mut r = runner.run(&wf, &dirs);
    r.machine = child_machine(device);
    r
}

/// One checkpoint of the dx12 run: open the project the Vulkan run saved there, render its spec.
fn parity_checkpoint(b: &mut Backend, cp: &Checkpoint, vk: &Path, dir: &Path) -> Result<usize, String> {
    let spec_path = vk.join(format!("{}.render.json", cp.name));
    let project = vk.join(format!("{}.ecproj", cp.name));
    let spec_v = workflow::read_json(&spec_path).ok_or_else(|| format!("{}: not saved by the Vulkan run", spec_path.display()))?;
    let spec = RenderSpec::parse(Some(&spec_v))?;
    b.exec("file.open", json!({"path": project.to_string_lossy()})).map_err(|e| format!("file.open {}: {e}", project.display()))?;
    workflow::settle(b);
    let r = workflow::render_checkpoint(b, &spec, &Map::new())?;
    let cp = Checkpoint { render: spec, ..cp.clone() };
    workflow::write_outputs(&dir.join(&cp.name), &cp, "", &r, &[], true)?;
    Ok(r.frames.len())
}

/// The dx12 run: every checkpoint the Vulkan run saved, rendered again on this backend.
fn parity_run(a: &ChildArgs, dir: &Path) -> WorkflowResult {
    let mut res = empty_result(&a.workflow, "dx12", dir.to_path_buf());
    let started = Instant::now();
    let wf = match load(&a.workflow) {
        Ok(w) => w,
        Err(e) => {
            res.error = Some(e);
            return res;
        }
    };
    let _ = std::fs::remove_dir_all(dir);
    if let Err(e) = std::fs::create_dir_all(dir) {
        res.error = Some(format!("{}: {e}", dir.display()));
        return res;
    }
    if needs_ai(&wf) {
        match worker_ready(&wf, false) {
            Ok(Ok(d)) => res.machine = Some(json!({"workerDevice": d})),
            Ok(Err(skip)) => {
                res.skipped = Some(skip);
                return res;
            }
            Err(e) => {
                res.error = Some(e);
                return res;
            }
        }
    }
    let session = match gpu_session(dir) {
        Ok(s) => s,
        Err(e) => {
            res.error = Some(e);
            return res;
        }
    };
    let mut b = Backend::headless(session);
    let vk = a.out.join(&a.workflow).join("gpu");
    for step in &wf.steps {
        let Step::Checkpoint(cp) = step else { continue };
        let t = Instant::now();
        let mut c = CheckpointResult {
            name: cp.name.clone(),
            hash: String::new(),
            outcome: Outcome::Pass,
            checks: vec![],
            exact: false,
            worst: None,
            frames: 0,
            ms: 0.0,
            now_passing: vec![],
            render_time: None,
        };
        match parity_checkpoint(&mut b, cp, &vk, dir) {
            Ok(n) => c.frames = n,
            Err(e) => {
                c.checks.push(Check::structure("render", false, e));
                c.outcome = Outcome::Fail;
            }
        }
        c.ms = t.elapsed().as_secs_f64() * 1000.0;
        res.timings.push(workflow::Timing::whole(format!("dx12 {}", cp.name), c.ms, c.frames));
        res.checkpoints.push(c);
    }
    res.secs = started.elapsed().as_secs_f64();
    res
}

/// `effectcraft-regress __gpu-child --workflow W --out D --media M --sub gpu|dx12 [--parity]`.
pub fn child_main(args: &[String]) -> ExitCode {
    let a = match parse_args(args) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::from(2);
        }
    };
    let dir = a.out.join(&a.workflow).join(&a.sub);
    let r = if a.parity { parity_run(&a, &dir) } else { tier_run(&a, &dir) };
    // The worker is a process of its own: stop it before this one ends.
    if let Some(h) = MlHost::global() {
        h.stop();
    }
    let text = match serde_json::to_string_pretty(&result_to_json(&r)) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("__gpu-child: {e}");
            return ExitCode::FAILURE;
        }
    };
    let path = dir.join("result.json");
    match std::fs::create_dir_all(&dir).and_then(|()| std::fs::write(&path, text)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("__gpu-child: {}: {e}", path.display());
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use effectcraft_ml_protocol::ModelStatus;

    #[test]
    fn a_cuda_worker_on_the_cpu_or_without_onnx_cuda_fails() {
        let mut h = HelloReply { device: "cuda:RTX".into(), cuda_build: true, ..HelloReply::default() };
        h.ort.cuda = true;
        assert_eq!(hello_problem(&h), None);
        let mut cpu = h.clone();
        cpu.device = "cpu".into();
        cpu.device_error = Some("no driver".into());
        assert_eq!(hello_problem(&cpu).as_deref(), Some("the CUDA worker runs on the CPU: no driver"));
        let mut no_ort = h.clone();
        no_ort.ort.cuda = false;
        assert!(hello_problem(&no_ort).is_some_and(|p| p.starts_with("ONNX Runtime has no CUDA")));
        let plain = HelloReply { device: "cpu".into(), ..HelloReply::default() };
        assert!(hello_problem(&plain).is_some_and(|p| p.contains("not a CUDA build")));
    }

    #[test]
    fn a_model_that_isnt_present_or_registered_is_missing() {
        let st = |id: &str, present: bool| ModelStatus { id: id.into(), present, ..ModelStatus::default() };
        let reply = CheckReply { models: vec![st("rife4.25-fp16", true), st("compact-fp16", false)], ..CheckReply::default() };
        let want: Vec<String> = ["rife4.25-fp16", "compact-fp16", "depth-v2-small-fp16"].iter().map(|s| s.to_string()).collect();
        assert_eq!(missing_models(&reply, &want), ["compact-fp16", "depth-v2-small-fp16"]);
        assert!(missing_models(&reply, &want[..1]).is_empty());
    }

    /// A forced `encoder: "nvenc"` workflow on a machine without NVENC is SKIP, never FAIL.
    #[test]
    fn a_workflow_that_needs_nvenc_is_skipped_without_it() {
        let wf = |requires: &str| {
            let text = format!(r#"{{"tiers": ["gpu"], {requires} "steps": [{{"checkpoint": "c", "render": {{"frames": [0]}}}}]}}"#);
            Workflow::parse("nv", &text).unwrap()
        };
        let needs = wf(r#""requires": {"gpu": [], "nvenc": true},"#);
        assert!(needs.nvenc);
        let missing = || -> Result<(), String> { Err("no nvEncodeAPI64.dll".to_string()) };
        assert_eq!(nvenc_skip(&needs, &missing).as_deref(), Some("nvenc unavailable (no nvEncodeAPI64.dll)"));
        assert_eq!(nvenc_skip(&needs, &|| Ok(())), None, "NVENC is there: the workflow runs");
        // A workflow that doesn't need it ignores the probe (it is never even asked).
        let plain = wf("");
        assert!(!plain.nvenc);
        assert_eq!(nvenc_skip(&plain, &|| Err("must not be asked".into())), None);
        // The flag is a boolean; anything else is a mistake at load.
        let bad = r#"{"tiers": ["gpu"], "requires": {"nvenc": "yes"}, "steps": [{"checkpoint": "c"}]}"#;
        assert!(Workflow::parse("nv", bad).unwrap_err().contains("requires.nvenc"));
        // `gpu.nvdec` is read too.
        let dec = Workflow::parse("nv", r#"{"tiers": ["gpu"], "gpu": {"nvdec": true}, "steps": [{"checkpoint": "c"}]}"#).unwrap();
        assert!(dec.gpu_nvdec && !needs.gpu_nvdec);
    }

    #[test]
    fn child_args_parse() {
        let a = |s: &[&str]| parse_args(&s.iter().map(|x| x.to_string()).collect::<Vec<_>>());
        let got = a(&["--workflow", "w", "--out", "o", "--media", "m", "--sub", "dx12", "--parity"]).unwrap();
        assert_eq!(got, ChildArgs { workflow: "w".into(), out: "o".into(), media: "m".into(), sub: "dx12".into(), parity: true });
        assert!(a(&["--workflow", "w"]).is_err());
        assert!(a(&["--workflow"]).is_err());
    }
}
