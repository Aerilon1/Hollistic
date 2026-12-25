//! `effectcraft-regress gpu [WORKFLOW…] [--no-dx12]`: the golden workflows with
//! the real CUDA worker, the GPU compositor and the user's installed models, without reading or writing the user's settings.
//!
//! - **One child per workflow.** No in-process `set_var` (edition 2024, `unsafe_code = "forbid"`),
//!   so each workflow runs as `effectcraft-regress __gpu-child …` ([`crate::gpu_child`]) with
//!   `EFFECTCRAFT_CONFIG_DIR`, `LOCALAPPDATA`, `APPDATA`, `TEMP` and `TMP` pointing into the run's
//!   scratch folder, `EFFECTCRAFT_ML_WORKER` set and `WGPU_BACKEND=vulkan`. The child writes its
//!   outputs and a `result.json` under `out\<run-id>\<workflow>\gpu\`; this process compares them
//!   with the references ([`compare_run`]) and reports.
//! - **The worker**: `EFFECTCRAFT_ML_WORKER`, else the packaged CUDA build that
//!   `build-and-install.ps1 -NoInstall` leaves in the main checkout's
//!   `target\x86_64-pc-windows-msvc\release\` ([`worker_exe`]), else the workflows that need AI
//!   FAIL with "no CUDA worker: run build-and-install.ps1 -NoInstall".
//! - **The scratch config** (`out\<run-id>\scratch\`, pruned with the run): `config\runtime.json`
//!   is a byte copy of the real one (read through `effectcraft_host::config_dir()`, read only),
//!   `config\ai.json` the defaults with the workflow's `gpu.ai` fields. Without a `runtime.json`
//!   the workflows that need AI SKIP "no AI runtime (runtime.json)". The worker puts the runtime's
//!   `cudaBin` and `ortDir` in front of its own `PATH`, so nothing here edits `PATH`, and its logs
//!   go to the scratch `LOCALAPPDATA`.
//! - **References**: `refs\gpu\<workflow>\` (frames above 960×540 stored as a downscale and four
//!   crops, [`crate::stored`]), or for a workflow with `gpu.references: "cpu"` (W2) the CPU tier's
//!   set at the GPU thresholds, so the GPU compositor is checked against the CPU one.
//! - **dx12 parity**: for a workflow with `dx12: true`, a second child with
//!   `WGPU_BACKEND=dx12` opens the project saved at each checkpoint and renders the same frames;
//!   they are compared with this run's Vulkan frames at the GPU thresholds ([`dx12_parity`]). No
//!   dx12 reference is ever stored. `--no-dx12` skips it (reported).
//! - **DRIFT**: a pixel failure on a machine whose GPU or driver differs from the
//!   bless's is reported as DRIFT ([`crate::machine::apply_drift`]).
//!
//! Timings against the last runs are in [`crate::timing`], the failing-frame images in [`crate::triptych`].
//!
//! `gpu --lowend [WORKFLOW…]`: the workflows with AI steps, the sm_75 worker build
//! (`EFFECTCRAFT_ML_WORKER`, else the install's `target\sm75` build) pinned to the card below compute
//! 8.0 (an RTX 2080 Ti; `EFFECTCRAFT_LOWEND_GPU` names another `GPU-…` UUID) through the
//! worker's own `CUDA_VISIBLE_DEVICES`, the compositor on the primary GPU as always. Compared with
//! the GPU references at looser thresholds ([`lowend_thresholds`]); tier `lowend` in the report and
//! the history; no dx12 run; never blessed (`bless` knows only `cpu` and `gpu`).

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

use serde_json::{Value, json};

use crate::compare::Thresholds;
use crate::machine::{self, Machine};
use crate::refs::{self, Store};
use crate::report;
use crate::stored;
use crate::timing;
use crate::workflow::{self, Check, Checkpoint, CheckpointResult, Outcome, Step, Timing, Workflow, WorkflowResult};

pub const USAGE: &str = "usage: effectcraft-regress gpu [WORKFLOW…] [--no-dx12] [--lowend]";
/// Why a workflow that needs AI can't run without the packaged worker.
pub const NO_WORKER: &str = "no CUDA worker: run build-and-install.ps1 -NoInstall";
/// Why a workflow that needs AI is skipped on a machine without the AI runtime.
pub const NO_RUNTIME: &str = "no AI runtime (runtime.json)";

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuArgs {
    /// Empty: every GPU workflow.
    pub workflows: Vec<String>,
    pub dx12: bool,
    /// The `lowend` row (the module docs).
    pub lowend: bool,
}

pub fn parse_args(args: &[String]) -> Result<GpuArgs, String> {
    let mut a = GpuArgs { workflows: vec![], dx12: true, lowend: false };
    for x in args {
        match x.as_str() {
            "--no-dx12" => a.dx12 = false,
            "--lowend" => a.lowend = true,
            o if o.starts_with("--") => return Err(format!("unknown option {o}\n{USAGE}")),
            w => a.workflows.push(w.to_string()),
        }
    }
    Ok(a)
}

/// The repository's main checkout (the folder holding git's common folder), so a worktree such
/// as `..\ec-update` finds the worker the installer built there.
pub fn main_checkout() -> Option<PathBuf> {
    let mut c = Command::new("git");
    c.args(["rev-parse", "--path-format=absolute", "--git-common-dir"]).current_dir(crate::proc::root());
    let common = PathBuf::from(crate::proc::capture(c)?.trim());
    common.parent().map(Path::to_path_buf)
}

/// The CUDA worker the GPU tier uses: `var` (`EFFECTCRAFT_ML_WORKER`), else the packaged build in
/// `checkout`'s `target\x86_64-pc-windows-msvc\release\` (the prune keeps unhashed
/// exes), else [`NO_WORKER`].
pub fn worker_exe(var: Option<OsString>, checkout: Option<&Path>) -> Result<PathBuf, String> {
    if let Some(v) = var.filter(|v| !v.is_empty()) {
        let p = PathBuf::from(v);
        return if p.is_file() { Ok(p) } else { Err(format!("EFFECTCRAFT_ML_WORKER names {}, which is not a file", p.display())) };
    }
    let packaged = checkout.map(|c| c.join("target").join("x86_64-pc-windows-msvc").join("release").join("effectcraft-ml-worker.exe"));
    match packaged {
        Some(p) if p.is_file() => Ok(p),
        _ => Err(NO_WORKER.into()),
    }
}

// ---------------------------------------------------------------- the lowend row

/// Why `--lowend` can't run without the sm_75 worker.
pub const NO_SM75_WORKER: &str = "no sm_75 worker: run build-and-install.ps1 -NoInstall (it builds target\\sm75), or set EFFECTCRAFT_ML_WORKER";

/// The lowend row's settings: its worker and what the children get on top of the scratch's env.
pub struct Lowend {
    pub worker: Result<PathBuf, String>,
    pub env: Vec<(&'static str, Option<OsString>)>,
    /// The card it runs on, for the header.
    pub card: String,
}

/// The sm_75 worker: `var` (`EFFECTCRAFT_ML_WORKER`), else the install's build in `checkout`'s
/// `target\sm75\x86_64-pc-windows-msvc\release\`, else [`NO_SM75_WORKER`].
pub fn lowend_worker(var: Option<OsString>, checkout: Option<&Path>) -> Result<PathBuf, String> {
    if let Some(v) = var.filter(|v| !v.is_empty()) {
        let p = PathBuf::from(v);
        return if p.is_file() { Ok(p) } else { Err(format!("EFFECTCRAFT_ML_WORKER names {}, which is not a file", p.display())) };
    }
    let built = checkout.map(|c| c.join("target").join("sm75").join("x86_64-pc-windows-msvc").join("release").join("effectcraft-ml-worker.exe"));
    match built {
        Some(p) if p.is_file() => Ok(p),
        _ => Err(NO_SM75_WORKER.into()),
    }
}

/// The card the row pins the worker to, from `nvidia-smi --query-gpu=uuid,compute_cap,name
/// --format=csv,noheader`: the lowest compute capability below 8.0, as `(uuid, "name (cc)")`.
pub fn lowend_card(csv: &str) -> Option<(String, String)> {
    csv.lines()
        .filter_map(|l| {
            let mut f = l.splitn(3, ',').map(str::trim);
            let (uuid, cc, name) = (f.next()?, f.next()?, f.next()?);
            let cc: f64 = cc.parse().ok()?;
            (uuid.starts_with("GPU-") && cc < 8.0).then(|| (cc, uuid.to_string(), format!("{name} ({cc:.1})")))
        })
        .min_by(|a, b| a.0.total_cmp(&b.0))
        .map(|(_, uuid, label)| (uuid, label))
}

/// The worker-only environment of the row: device order by PCI bus and the card.
pub fn lowend_env(uuid: &str) -> Vec<(&'static str, Option<OsString>)> {
    vec![("CUDA_DEVICE_ORDER", Some(OsString::from("PCI_BUS_ID"))), (effectcraft_aibridge::runtime::WORKER_DEVICES_VAR, Some(OsString::from(uuid)))]
}

/// The lowend row's thresholds: AI outputs from another card and kernel arch (f16 / f32 instead of
/// bf16) move more than the compositor's rounding, so the GPU tier's limits are loosened; the row
/// says how far the low-end path is from the references, it never makes them.
pub fn lowend_thresholds(t: &Thresholds) -> Thresholds {
    Thresholds {
        psnr: (t.psnr - 10.0).max(20.0),
        ssim: t.ssim.min(0.95),
        changed: (t.changed * 5.0).max(0.05),
        quarter: t.quarter * 2.0,
        signature: t.signature * 2.0,
        rms_db: t.rms_db * 2.0,
        max_diff: t.max_diff.map(|m| m * 2.0),
    }
}

fn lowend_setup() -> Result<Lowend, String> {
    let worker = lowend_worker(std::env::var_os("EFFECTCRAFT_ML_WORKER"), main_checkout().as_deref());
    let (uuid, card) = match std::env::var("EFFECTCRAFT_LOWEND_GPU").ok().filter(|v| !v.is_empty()) {
        Some(u) => (u.clone(), u),
        None => {
            let mut c = Command::new("nvidia-smi");
            c.args(["--query-gpu=uuid,compute_cap,name", "--format=csv,noheader"]);
            let csv = crate::proc::capture(c).unwrap_or_default();
            lowend_card(&csv).ok_or("--lowend: no card below compute 8.0 (nvidia-smi); set EFFECTCRAFT_LOWEND_GPU=GPU-…")?
        }
    };
    Ok(Lowend { worker, env: lowend_env(&uuid), card })
}

// ---------------------------------------------------------------- the scratch config

/// The folders a child sees as its config, local and roaming app data and temp.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Scratch {
    pub root: PathBuf,
    pub config: PathBuf,
    pub local: PathBuf,
    pub roaming: PathBuf,
    pub tmp: PathBuf,
}

impl Scratch {
    pub fn new(root: &Path) -> Scratch {
        Scratch { root: root.to_path_buf(), config: root.join("config"), local: root.join("local"), roaming: root.join("roaming"), tmp: root.join("tmp") }
    }

    pub fn create(&self) -> Result<(), String> {
        for d in [&self.config, &self.local, &self.roaming, &self.tmp] {
            std::fs::create_dir_all(d).map_err(|e| format!("{}: {e}", d.display()))?;
        }
        Ok(())
    }

    /// The environment of a child: every folder the app writes to points into the scratch. The
    /// worker is set, or removed (so an inherited one doesn't leak in); `backend` sets
    /// `WGPU_BACKEND`; `adapter` sets `WGPU_ADAPTER_NAME` (the tier's primary GPU).
    pub fn env(&self, worker: Option<&Path>, backend: Option<&str>, adapter: Option<&str>) -> Vec<(&'static str, Option<OsString>)> {
        let mut v = vec![
            ("EFFECTCRAFT_CONFIG_DIR", Some(self.config.clone().into_os_string())),
            ("LOCALAPPDATA", Some(self.local.clone().into_os_string())),
            ("APPDATA", Some(self.roaming.clone().into_os_string())),
            ("TEMP", Some(self.tmp.clone().into_os_string())),
            ("TMP", Some(self.tmp.clone().into_os_string())),
            ("EFFECTCRAFT_ML_WORKER", worker.map(|w| w.as_os_str().to_os_string())),
            // The tier measures the primary card: no AI job moves to a second one.
            (effectcraft_aibridge::route::ENV_JOBS_GPU, Some(OsString::from("primary"))),
        ];
        if let Some(b) = backend {
            v.push(("WGPU_BACKEND", Some(OsString::from(b))));
        }
        if let Some(a) = adapter {
            v.push(("WGPU_ADAPTER_NAME", Some(OsString::from(a))));
        }
        v
    }
}

/// Copy `runtime.json` from `real_config` (the user's config folder, only read) into the scratch
/// config, byte for byte. `Ok(false)`: there is none (no AI runtime on this machine).
pub fn copy_runtime(real_config: Option<&Path>, scratch: &Scratch) -> Result<bool, String> {
    let Some(src) = real_config.map(|d| d.join(effectcraft_aibridge::runtime::FILE)).filter(|p| p.is_file()) else { return Ok(false) };
    let bytes = std::fs::read(&src).map_err(|e| format!("{}: {e}", src.display()))?;
    // A relative or missing `root` is relative to the folder holding the file: the copy would
    // look for the runtime in the scratch folder.
    let root = serde_json::from_slice::<Value>(&bytes).ok().and_then(|v| v.get("root").and_then(Value::as_str).map(str::to_string));
    if !root.as_deref().is_some_and(|r| Path::new(r).is_absolute()) {
        eprintln!("gpu: {} has no absolute `root`; the scratch copy may not find the runtime", src.display());
    }
    let dest = scratch.config.join(effectcraft_aibridge::runtime::FILE);
    std::fs::write(&dest, bytes).map_err(|e| format!("{}: {e}", dest.display()))?;
    Ok(true)
}

/// The scratch `ai.json` of a workflow: [`effectcraft_aibridge::AiSettings`]'s defaults with the
/// workflow's `gpu.ai` fields over them (an unknown field is an error, not ignored).
pub fn ai_json(gpu_ai: &Value) -> Result<String, String> {
    let mut v = serde_json::to_value(effectcraft_aibridge::AiSettings::default()).map_err(|e| e.to_string())?;
    if let (Some(o), Some(over)) = (v.as_object_mut(), gpu_ai.as_object()) {
        for (k, x) in over {
            if !o.contains_key(k) {
                return Err(format!("gpu.ai.{k}: not an ai.json field (have: {})", o.keys().cloned().collect::<Vec<_>>().join(", ")));
            }
            o.insert(k.clone(), x.clone());
        }
    }
    let settings: effectcraft_aibridge::AiSettings = serde_json::from_value(v).map_err(|e| format!("gpu.ai: {e}"))?;
    serde_json::to_string_pretty(&settings).map_err(|e| e.to_string())
}

/// Write the workflow's `ai.json` into the scratch config.
pub fn write_ai(scratch: &Scratch, gpu_ai: &Value) -> Result<(), String> {
    let p = scratch.config.join("ai.json");
    std::fs::write(&p, ai_json(gpu_ai)?).map_err(|e| format!("{}: {e}", p.display()))
}

// ---------------------------------------------------------------- results as files

fn check_json(c: &Check) -> Value {
    json!({"name": c.name, "structure": c.structure, "pass": c.pass, "detail": c.detail, "known": c.known})
}

fn check_from(v: &Value) -> Check {
    let s = |k: &str| v.get(k).and_then(Value::as_str).unwrap_or_default().to_string();
    Check {
        name: s("name"),
        structure: v.get("structure").and_then(Value::as_bool).unwrap_or(true),
        pass: v.get("pass").and_then(Value::as_bool).unwrap_or(false),
        detail: s("detail"),
        known: v.get("known").and_then(Value::as_str).map(str::to_string),
    }
}

fn outcome_from(label: &str) -> Outcome {
    [Outcome::Pass, Outcome::Skip, Outcome::Unblessed, Outcome::Stale, Outcome::Drift].into_iter().find(|o| o.label() == label).unwrap_or(Outcome::Fail)
}

/// A run as `result.json` (what the child hands to this process).
pub fn result_to_json(r: &WorkflowResult) -> Value {
    let cps: Vec<Value> = r
        .checkpoints
        .iter()
        .map(|c| {
            json!({"name": c.name, "hash": c.hash, "outcome": c.outcome.label(), "checks": c.checks.iter().map(check_json).collect::<Vec<_>>(),
                "exact": c.exact, "worst": c.worst.as_ref().map(|(p, w)| json!([p, w])), "frames": c.frames, "ms": c.ms, "nowPassing": c.now_passing})
        })
        .collect();
    json!({
        "name": r.name, "tier": r.tier, "error": r.error, "skipped": r.skipped, "secs": r.secs,
        "timings": r.timings.iter().map(|t| json!({"stage": t.stage, "ms": t.ms, "frames": t.frames, "loadMs": t.load_ms, "steadyMs": t.steady_ms})).collect::<Vec<_>>(),
        "record": r.record, "notices": r.notices, "machine": r.machine, "checkpoints": cps,
    })
}

/// [`result_to_json`] read back; `dir` is the run's folder.
pub fn result_from_json(v: &Value, dir: PathBuf) -> WorkflowResult {
    let s = |k: &str| v.get(k).and_then(Value::as_str).map(str::to_string);
    let strings =
        |x: Option<&Value>| -> Vec<String> { x.and_then(Value::as_array).into_iter().flatten().filter_map(|n| n.as_str().map(str::to_string)).collect() };
    let checkpoints = v
        .get("checkpoints")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .map(|c| CheckpointResult {
            name: c.get("name").and_then(Value::as_str).unwrap_or_default().to_string(),
            hash: c.get("hash").and_then(Value::as_str).unwrap_or_default().to_string(),
            outcome: outcome_from(c.get("outcome").and_then(Value::as_str).unwrap_or_default()),
            checks: c.get("checks").and_then(Value::as_array).into_iter().flatten().map(check_from).collect(),
            exact: c.get("exact").and_then(Value::as_bool).unwrap_or(false),
            worst: c.get("worst").and_then(|w| Some((w.get(0)?.as_f64()?, w.get(1)?.as_str()?.to_string()))),
            frames: c.get("frames").and_then(Value::as_u64).unwrap_or(0) as usize,
            ms: c.get("ms").and_then(Value::as_f64).unwrap_or(0.0),
            now_passing: strings(c.get("nowPassing")),
            render_time: None,
        })
        .collect();
    WorkflowResult {
        name: s("name").unwrap_or_default(),
        tier: s("tier").unwrap_or_else(|| "gpu".into()),
        dir,
        error: s("error"),
        skipped: s("skipped"),
        checkpoints,
        secs: v.get("secs").and_then(Value::as_f64).unwrap_or(0.0),
        timings: v
            .get("timings")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .map(|t| Timing {
                stage: t.get("stage").and_then(Value::as_str).unwrap_or_default().to_string(),
                ms: t.get("ms").and_then(Value::as_f64).unwrap_or(0.0),
                frames: t.get("frames").and_then(Value::as_u64).unwrap_or(0) as usize,
                load_ms: t.get("loadMs").and_then(Value::as_f64),
                steady_ms: t.get("steadyMs").and_then(Value::as_f64),
            })
            .collect(),
        record: v.get("record").cloned().unwrap_or(Value::Null),
        missing_is_skip: false,
        notices: strings(v.get("notices")),
        machine: v.get("machine").filter(|m| !m.is_null()).cloned(),
    }
}

/// A result that ran nothing (`dir` is where it would have).
pub fn empty_result(name: &str, tier: &str, dir: PathBuf) -> WorkflowResult {
    WorkflowResult {
        name: name.into(),
        tier: tier.into(),
        dir,
        error: None,
        skipped: None,
        checkpoints: vec![],
        secs: 0.0,
        timings: vec![],
        record: Value::Null,
        missing_is_skip: false,
        notices: vec![],
        machine: None,
    }
}

// ---------------------------------------------------------------- comparing

fn checkpoint<'a>(wf: &'a Workflow, name: &str) -> Option<&'a Checkpoint> {
    wf.steps.iter().find_map(|s| match s {
        Step::Checkpoint(c) if c.name == name => Some(c),
        _ => None,
    })
}

/// The references a workflow's GPU tier is compared with: its own (`refs\gpu\<workflow>`), or the
/// CPU tier's for a workflow with `gpu.references: "cpu"` (no GPU references of its own).
/// Returns the tier and the folder.
pub fn reference_set(wf: &Workflow, refs_root: &Path) -> (String, PathBuf) {
    let tier = if wf.gpu_refs == "cpu" { "cpu" } else { "gpu" };
    (tier.to_string(), refs_root.join(tier).join(&wf.name))
}

/// Compare a child's run `res` of `wf` (resolved for the GPU tier) with its references under
/// `refs_root` (`regression\refs`): each checkpoint at its thresholds (R2's GPU values unless the
/// workflow says otherwise), STALE against the reference tier's own hashes, and DRIFT when
/// `now` differs from the machine of a GPU bless.
pub fn compare_run(wf: &Workflow, res: &mut WorkflowResult, refs_root: &Path, now: &Machine) {
    compare_run_with(wf, res, refs_root, now, false);
}

/// [`compare_run`], at [`lowend_thresholds`] when `lowend`.
pub fn compare_run_with(wf: &Workflow, res: &mut WorkflowResult, refs_root: &Path, now: &Machine, lowend: bool) {
    if res.error.is_some() || res.skipped.is_some() {
        return;
    }
    let (ref_tier, ref_dir) = reference_set(wf, refs_root);
    // A checkpoint is STALE when its reference was made from other steps, as the reference's
    // tier resolves the file now.
    let expected: BTreeMap<String, String> = wf.for_tier(&ref_tier).map(|w| workflow::checkpoint_hashes(&w).into_iter().collect()).unwrap_or_default();
    for c in res.checkpoints.iter_mut() {
        let Some(cp) = checkpoint(wf, &c.name) else { continue };
        let new_dir = res.dir.join(&c.name);
        if !new_dir.is_dir() {
            continue;
        }
        let rdir = ref_dir.join(&c.name);
        match workflow::read_json(&rdir.join("checkpoint.json")) {
            None => stored::finish(c, None, false),
            Some(v) => {
                let stale = v.get("hash").and_then(Value::as_str) != expected.get(&c.name).map(String::as_str);
                let th = if lowend { lowend_thresholds(&cp.thresholds) } else { cp.thresholds };
                let cmp = stored::compare_dirs(cp, &rdir, &new_dir, &th, &new_dir);
                stored::finish(c, Some(cmp), stale);
            }
        }
    }
    if ref_tier == "gpu"
        && let Some(m) = workflow::read_json(&ref_dir.join("manifest.json"))
    {
        machine::apply_drift(res, &Machine::from_json(m.get("machine").unwrap_or(&Value::Null)), now);
    }
}

/// The dx12 run `dx` of `wf` against this run's Vulkan outputs in `vk_dir`, at the GPU thresholds
///. It reads only the two run folders: no dx12 reference exists, and `refs\gpu` is
/// never read.
pub fn dx12_parity(wf: &Workflow, vk_dir: &Path, dx: &mut WorkflowResult) {
    if dx.error.is_some() || dx.skipped.is_some() {
        return;
    }
    let th = Thresholds::gpu();
    for c in dx.checkpoints.iter_mut() {
        let Some(cp) = checkpoint(wf, &c.name) else { continue };
        if !c.structure_ok() {
            continue;
        }
        let new_dir = dx.dir.join(&c.name);
        let cmp = stored::compare_dirs(cp, &vk_dir.join(&c.name), &new_dir, &th, &new_dir);
        stored::finish(c, Some(cmp), false);
    }
}

// ---------------------------------------------------------------- running

/// A workflow's GPU run and its dx12 run (when it has one, `None` when not asked about).
pub struct TierRun {
    pub gpu: WorkflowResult,
    pub dx12: Option<WorkflowResult>,
}

/// Whether the dx12 runs happen.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dx12 {
    Run,
    /// `--no-dx12`: a skipped row says so.
    Skip,
    /// Not mentioned (a bless).
    Off,
}

fn needs_ai(wf: &Workflow) -> bool {
    !wf.requires.is_empty() || !wf.gpu_ai.is_null()
}

fn spawn(exe: &Path, args: &[String], env: &[(&'static str, Option<OsString>)], name: &str, tier: &str, dir: PathBuf) -> WorkflowResult {
    let mut c = Command::new(exe);
    c.args(args);
    for (k, v) in env {
        match v {
            Some(v) => c.env(k, v),
            None => c.env_remove(k),
        };
    }
    let code = crate::proc::run_merged(c, |l| println!("    {l}"));
    match workflow::read_json(&dir.join("result.json")) {
        Some(v) => result_from_json(&v, dir),
        None => {
            let mut r = empty_result(name, tier, dir);
            r.error = Some(match code {
                Ok(code) => format!("the {tier} child exited ({code:?}) without a result"),
                Err(e) => format!("the {tier} child didn't start: {e}"),
            });
            r
        }
    }
}

/// The stamp of a child's run: `now` (the detected machine) with what the child
/// reported of the adapter it opened and the worker's device ([`Machine::adopt`]). That machine
/// becomes the result's (the manifest) and `now`'s (the header and the history); `now` keeps the
/// first worker device. A child that opened nothing leaves the detected adapter.
pub fn stamp_run(now: &mut Machine, r: &mut WorkflowResult) -> Machine {
    let child = r.machine.take().unwrap_or(Value::Null);
    let mut m = now.clone();
    m.adopt(&child);
    if now.worker.is_none() {
        now.worker = m.worker.clone();
    }
    (now.gpu, now.backend, now.driver) = (m.gpu.clone(), m.backend.clone(), m.driver.clone());
    r.machine = Some(m.to_json());
    m
}

/// Run `chosen` in the GPU tier: one child per workflow (and one more for its dx12 run), every
/// file under `out` (`regression\out\<run-id>\`), compared with the references in `store`.
/// `now` gets the worker's device from the first run that started it.
pub fn run_tier(chosen: &[&Workflow], store: &Store, out: &Path, dx12: Dx12, now: &mut Machine) -> Result<Vec<TierRun>, String> {
    run_tier_with(chosen, store, out, dx12, now, None)
}

/// [`run_tier`], as the lowend row when `low` is given (its worker and env, AI
/// workflows only, tier `lowend`, [`lowend_thresholds`]).
pub fn run_tier_with(chosen: &[&Workflow], store: &Store, out: &Path, dx12: Dx12, now: &mut Machine, low: Option<&Lowend>) -> Result<Vec<TierRun>, String> {
    let scratch = Scratch::new(&out.join("scratch"));
    scratch.create()?;
    let have_runtime = copy_runtime(effectcraft_host::config_dir().as_deref(), &scratch)?;
    // Every child renders on the primary GPU unless WGPU_ADAPTER_NAME says otherwise.
    let pin = machine::adapter_pin();
    let worker = match low {
        Some(l) => l.worker.clone(),
        None => worker_exe(std::env::var_os("EFFECTCRAFT_ML_WORKER"), main_checkout().as_deref()),
    };
    let exe = std::env::current_exe().map_err(|e| format!("this program's path: {e}"))?;
    let refs_root = store.root.join("refs");
    let mut runs = vec![];
    for wf in chosen {
        let vk_dir = out.join(&wf.name).join("gpu");
        let mut r = empty_result(&wf.name, "gpu", vk_dir.clone());
        if !wf.tiers.iter().any(|t| t == "gpu") {
            r.skipped = Some("not a gpu workflow".into());
            runs.push(TierRun { gpu: r, dx12: None });
            continue;
        }
        let gpu = match wf.for_tier("gpu") {
            Ok(w) => w,
            Err(e) => {
                r.error = Some(e);
                runs.push(TierRun { gpu: r, dx12: None });
                continue;
            }
        };
        let ai = needs_ai(&gpu);
        if low.is_some() && !ai {
            r.skipped = Some("lowend: no AI steps".into());
        } else if ai && !have_runtime {
            r.skipped = Some(NO_RUNTIME.into());
        } else if let (true, Err(e)) = (ai, &worker) {
            r.error = Some(e.clone());
        } else if let Err(e) = write_ai(&scratch, &gpu.gpu_ai) {
            r.error = Some(e);
        }
        if r.error.is_some() || r.skipped.is_some() {
            runs.push(TierRun { gpu: r, dx12: None });
            continue;
        }
        let w = worker.as_ref().ok().map(PathBuf::as_path);
        let args = |sub: &str, parity: bool| -> Vec<String> {
            let mut a = vec!["__gpu-child".to_string(), "--workflow".into(), wf.name.clone(), "--out".into()];
            a.push(out.to_string_lossy().into_owned());
            a.extend(["--media".to_string(), store.media().to_string_lossy().into_owned(), "--sub".into(), sub.into()]);
            if parity {
                a.push("--parity".into());
            }
            a
        };
        println!("running {} (gpu, Vulkan) …", wf.name);
        let mut env = scratch.env(w, Some("vulkan"), pin.as_deref());
        env.extend(low.map(|l| l.env.clone()).unwrap_or_default());
        let mut r = spawn(&exe, &args("gpu", false), &env, &wf.name, "gpu", vk_dir.clone());
        let m = stamp_run(now, &mut r);
        compare_run_with(&gpu, &mut r, &refs_root, &m, low.is_some());
        if low.is_some() {
            r.tier = "lowend".into();
        }
        let ran = r.error.is_none() && r.skipped.is_none();
        let dx = match dx12 {
            _ if !gpu.dx12 => None,
            Dx12::Off => None,
            Dx12::Skip => Some(skipped_dx12(wf, out, "dx12 parity skipped (--no-dx12)")),
            Dx12::Run if !ran => Some(skipped_dx12(wf, out, "dx12 parity: the Vulkan run didn't finish")),
            Dx12::Run => {
                println!("running {} (gpu, Direct3D 12 parity) …", wf.name);
                let mut d = spawn(&exe, &args("dx12", true), &scratch.env(w, Some("dx12"), pin.as_deref()), &wf.name, "dx12", out.join(&wf.name).join("dx12"));
                d.tier = "dx12".into();
                d.machine = r.machine.clone();
                dx12_parity(&gpu, &vk_dir, &mut d);
                Some(d)
            }
        };
        runs.push(TierRun { gpu: r, dx12: dx });
    }
    Ok(runs)
}

fn skipped_dx12(wf: &Workflow, out: &Path, why: &str) -> WorkflowResult {
    let mut d = empty_result(&wf.name, "dx12", out.join(&wf.name).join("dx12"));
    d.skipped = Some(why.into());
    d
}

/// `effectcraft-regress gpu …`.
pub fn gpu_cmd(args: &[String]) -> ExitCode {
    let a = match parse_args(args) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::from(2);
        }
    };
    match gpu_run(&a) {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(e) => {
            eprintln!("gpu: {e}");
            ExitCode::FAILURE
        }
    }
}

fn header(now: &Machine) -> String {
    format!("{}\nmachine: {}", report::header("gpu"), now.line())
}

fn gpu_run(a: &GpuArgs) -> Result<bool, String> {
    let all = workflow::load_dir(&workflow::workflows_dir())?;
    let chosen = refs::bless_selection(&all, &a.workflows, "gpu")?;
    if chosen.is_empty() {
        return Err(format!("no gpu workflows in {}", workflow::workflows_dir().display()));
    }
    let store = Store::locate()?;
    store.ensure()?;
    let out = store.out().join(report::run_id());
    report::claim_run(&out);
    let mut now = Machine::detect();
    // The lowend row: its own worker and card, no dx12 run.
    let low = if a.lowend { Some(lowend_setup()?) } else { None };
    if let Some(l) = &low {
        println!("lowend: the sm_75 worker on {}", l.card);
    }
    let dx = if low.is_some() {
        Dx12::Off
    } else if a.dx12 {
        Dx12::Run
    } else {
        Dx12::Skip
    };
    let runs = run_tier_with(&chosen, &store, &out, dx, &mut now, low.as_ref())?;
    let mut rows: Vec<WorkflowResult> = runs.into_iter().flat_map(|r| std::iter::once(r.gpu).chain(r.dx12)).collect();
    // Each stage against the median of the last five passing runs on this machine
    // (read before this run is appended); a doubled steady frame time twice in a row fails.
    let machine = now.to_json();
    let timings = timing::judge(&timing::load(&store.history()), &mut rows, &machine);
    for r in &rows {
        report::print_findings(r);
    }
    let text = format!("{}\n{}{}", header(&now), report::table_with(&rows, &timing::columns(&rows, &timings)), timing::details(&timings));
    println!("\n{text}");
    report::write_summary(&out, &text);
    println!("outputs: {}", out.display());
    report::append_history_on(&store.history(), &rows, &machine);
    report::prune(&store.out(), report::KEEP_RUNS);
    Ok(rows.iter().all(|r| matches!(r.outcome(), Outcome::Pass | Outcome::Skip)))
}

/// `bless <workflow…>|all --tier gpu --reason "…"`: run the GPU tier (no dx12 run) and make the
/// runs the GPU references, all or nothing, as the CPU tier's bless does. A workflow compared
/// with the CPU tier's references (`gpu.references: "cpu"`) has none to bless.
pub fn bless_cmd(a: &refs::BlessArgs) -> Result<(), String> {
    let all = workflow::load_dir(&workflow::workflows_dir())?;
    let chosen = refs::bless_selection(&all, &a.workflows, "gpu")?;
    if let Some(w) = chosen.iter().find(|w| !a.workflows.is_empty() && w.gpu_refs == "cpu") {
        return Err(format!(
            "{}: its GPU tier is compared with the CPU tier's references (gpu.references: \"cpu\"); it has no GPU references to bless",
            w.name
        ));
    }
    let chosen: Vec<&Workflow> = chosen.into_iter().filter(|w| w.gpu_refs != "cpu").collect();
    if chosen.is_empty() {
        return Err(format!("no gpu workflows with GPU references in {}", workflow::workflows_dir().display()));
    }
    let store = Store::locate()?;
    store.ensure()?;
    let out = store.out().join(report::run_id());
    report::claim_run(&out);
    let mut now = Machine::detect();
    let runs = run_tier(&chosen, &store, &out, Dx12::Off, &mut now)?;
    let results: Vec<WorkflowResult> = runs.into_iter().map(|r| r.gpu).collect();
    let refused: Vec<String> = chosen.iter().zip(&results).filter_map(|(wf, r)| refs::blessable(wf, r, &a.reason, a.force_structure).err()).collect();
    if !refused.is_empty() {
        for r in &results {
            report::print_findings(r);
        }
        return Err(format!("nothing blessed:\n{}", refused.join("\n")));
    }
    let mut lines = vec![];
    for (wf, r) in chosen.iter().zip(&results) {
        lines.push(refs::bless(&store, wf, r, &a.reason, a.force_structure)?);
    }
    let names: Vec<&str> = chosen.iter().map(|w| w.name.as_str()).collect();
    let flag = if a.force_structure { " [--force-structure]" } else { "" };
    store.commit("gpu", &names, &format!("bless {} (gpu): {}{flag}", names.join(", "), a.reason))?;
    for l in lines {
        println!("{l}");
    }
    for r in &results {
        report::print_findings(r);
    }
    let text = format!("{}\nbless: {}\n\n(the table shows each run against the references it replaced)\n{}", header(&now), a.reason, report::table(&results));
    report::write_summary(&out, &text);
    report::prune(&store.out(), report::KEEP_RUNS);
    println!("committed in {}", store.root.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use std::time::SystemTime;

    fn scratch_dir(name: &str) -> crate::refs::Scratch {
        crate::refs::Scratch::new(&format!("gpu-{name}"))
    }

    fn listing(dir: &Path) -> BTreeMap<PathBuf, (u64, Option<SystemTime>, Vec<u8>)> {
        std::fs::read_dir(dir)
            .unwrap()
            .flatten()
            .map(|e| {
                let m = e.metadata().unwrap();
                (e.path(), (m.len(), m.modified().ok(), std::fs::read(e.path()).unwrap_or_default()))
            })
            .collect()
    }

    /// Item 2: with a fake config folder (runtime.json, ai.json, prefs.json) the scratch holds a
    /// byte copy of runtime.json and a generated ai.json, nothing else, and the fake folder's
    /// listing, contents and modification times are unchanged.
    #[test]
    fn scratch_config_holds_only_copies() {
        let base = scratch_dir("scratch-config");
        let real = base.join("real");
        std::fs::create_dir_all(&real).unwrap();
        let runtime = br#"{"root": "C:\\runtime", "ortDir": "ort", "cudaBin": "cuda/bin"}"#;
        std::fs::write(real.join("runtime.json"), runtime).unwrap();
        std::fs::write(real.join("ai.json"), br#"{"enabled": false, "model": "rife4.22"}"#).unwrap();
        std::fs::write(real.join("prefs.json"), b"{}").unwrap();
        let before = listing(&real);
        let s = Scratch::new(&base.join("scratch"));
        s.create().unwrap();
        assert!(copy_runtime(Some(&real), &s).unwrap());
        write_ai(&s, &json!({"model": "rife4.25"})).unwrap();
        assert_eq!(listing(&real), before, "the real config folder changed");
        assert_eq!(std::fs::read(s.config.join("runtime.json")).unwrap(), runtime);
        let mut names: Vec<String> = std::fs::read_dir(&s.config).unwrap().flatten().map(|e| e.file_name().to_string_lossy().into_owned()).collect();
        names.sort();
        assert_eq!(names, ["ai.json", "runtime.json"]);
        // The generated ai.json is the defaults with the workflow's model, not the user's file.
        let ai: Value = serde_json::from_str(&std::fs::read_to_string(s.config.join("ai.json")).unwrap()).unwrap();
        assert_eq!(ai["model"], "rife4.25");
        assert_eq!(ai["enabled"], true, "the user's `enabled: false` didn't leak in");
        assert!(ai_json(&json!({"modle": "x"})).unwrap_err().contains("gpu.ai.modle"));
        // No runtime.json: nothing to copy.
        let empty = base.join("empty");
        std::fs::create_dir_all(&empty).unwrap();
        assert!(!copy_runtime(Some(&empty), &Scratch::new(&base.join("scratch2"))).unwrap());
        assert!(!copy_runtime(None, &s).unwrap());
        // The child's environment points every app folder into the scratch.
        let env = s.env(None, Some("vulkan"), Some("RTX 5060"));
        let get = |k: &str| env.iter().find(|(n, _)| *n == k).map(|(_, v)| v.clone());
        assert_eq!(get("EFFECTCRAFT_CONFIG_DIR"), Some(Some(s.config.clone().into_os_string())));
        assert_eq!(get("LOCALAPPDATA"), Some(Some(s.local.clone().into_os_string())));
        assert_eq!(get("TEMP"), get("TMP"));
        assert_eq!(get("EFFECTCRAFT_ML_WORKER"), Some(None), "an inherited worker is removed");
        assert_eq!(get("EFFECTCRAFT_AI_JOBS_GPU"), Some(Some(OsString::from("primary"))), "every AI job stays on the primary card");
        assert_eq!(get("WGPU_BACKEND"), Some(Some(OsString::from("vulkan"))));
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn the_worker_comes_from_the_variable_then_the_packaged_build() {
        let base = scratch_dir("worker");
        let exe = base.join("target").join("x86_64-pc-windows-msvc").join("release");
        std::fs::create_dir_all(&exe).unwrap();
        assert_eq!(worker_exe(None, Some(&base)).unwrap_err(), NO_WORKER);
        std::fs::write(exe.join("effectcraft-ml-worker.exe"), b"x").unwrap();
        assert_eq!(worker_exe(None, Some(&base)).unwrap(), exe.join("effectcraft-ml-worker.exe"));
        let other = base.join("w.exe");
        std::fs::write(&other, b"x").unwrap();
        assert_eq!(worker_exe(Some(other.clone().into_os_string()), Some(&base)).unwrap(), other);
        assert!(worker_exe(Some(OsString::from(base.join("nope.exe"))), Some(&base)).unwrap_err().contains("not a file"));
        assert_eq!(worker_exe(Some(OsString::new()), None).unwrap_err(), NO_WORKER);
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn gpu_args_parse() {
        let a = |s: &[&str]| parse_args(&s.iter().map(|x| x.to_string()).collect::<Vec<_>>());
        assert_eq!(a(&[]).unwrap(), GpuArgs { workflows: vec![], dx12: true, lowend: false });
        assert_eq!(a(&["animation-pipeline", "--no-dx12"]).unwrap(), GpuArgs { workflows: vec!["animation-pipeline".into()], dx12: false, lowend: false });
        assert_eq!(a(&["--lowend", "dialogue-scene"]).unwrap(), GpuArgs { workflows: vec!["dialogue-scene".into()], dx12: true, lowend: true });
        assert!(a(&["--dx11"]).is_err());
    }

    fn solid(w: u32, h: u32, v: u8) -> image::RgbaImage {
        image::RgbaImage::from_pixel(w, h, image::Rgba([v, v / 2, 255 - v, 255]))
    }

    /// One stored checkpoint folder: frames and signatures (and `checkpoint.json` with `hash`).
    fn store_checkpoint(dir: &Path, frames: &[(i64, image::RgbaImage)], hash: Option<&str>) {
        std::fs::create_dir_all(dir).unwrap();
        for (f, img) in frames {
            stored::save_parts(dir, &workflow::frame_file(*f), img).unwrap();
        }
        let sigs: Vec<Vec<f64>> =
            frames.iter().map(|(_, i)| crate::compare::signature(i).iter().flat_map(|c| c.iter().map(|v| f64::from(*v))).collect()).collect();
        let fr: Vec<i64> = frames.iter().map(|(f, _)| *f).collect();
        workflow::write_json(&dir.join("signatures.json"), &json!({"frames": fr, "signatures": sigs})).unwrap();
        if let Some(h) = hash {
            workflow::write_json(&dir.join("checkpoint.json"), &json!({"name": "a", "hash": h})).unwrap();
        }
    }

    /// `img` with every colour channel moved by `d` levels (`d` = 2: 42.1 dB, inside the GPU
    /// thresholds and outside the CPU tier's 45).
    fn nudged(img: &image::RgbaImage, d: u8) -> image::RgbaImage {
        let mut out = img.clone();
        for p in out.pixels_mut() {
            for c in 0..3 {
                p[c] = p[c].saturating_add(d);
            }
        }
        out
    }

    const PARITY: &str = r##"{
      "tiers": ["cpu", "gpu"],
      "gpu": {"references": "cpu"},
      "dx12": true,
      "steps": [
        {"cmd": "comp.new", "params": {"name": "C", "width": 64, "height": 36, "frameRate": 30, "duration": 0.1}},
        {"checkpoint": "a", "render": {"frames": [0]}}
      ]
    }"##;

    fn run_result(name: &str, dir: PathBuf, hash: &str) -> WorkflowResult {
        let mut r = empty_result(name, "gpu", dir);
        r.checkpoints.push(CheckpointResult {
            name: "a".into(),
            hash: hash.into(),
            outcome: Outcome::Pass,
            checks: vec![],
            exact: false,
            worst: None,
            frames: 1,
            ms: 0.0,
            now_passing: vec![],
            render_time: None,
        });
        r
    }

    /// Item 5: the GPU tier of a workflow without GPU references (`gpu.references: "cpu"`) loads
    /// the CPU set and applies the GPU thresholds: a frame 40 dB from the CPU reference passes
    /// (the CPU tier's 45 dB would fail it), and nothing under `refs\gpu` is read.
    #[test]
    fn gpu_parity_uses_cpu_references() {
        let base = scratch_dir("parity");
        let refs_root = base.join("refs");
        let wf = Workflow::parse("parity", PARITY).unwrap();
        let gpu = wf.for_tier("gpu").unwrap();
        let (tier, dir) = reference_set(&gpu, &refs_root);
        assert_eq!((tier.as_str(), dir.clone()), ("cpu", refs_root.join("cpu").join("parity")));
        let cp = checkpoint(&gpu, "a").unwrap();
        assert_eq!(cp.thresholds, Thresholds::gpu(), "the GPU thresholds apply");
        assert_eq!(checkpoint(&wf, "a").unwrap().thresholds, Thresholds::cpu());
        // The CPU reference, stored with the CPU tier's hash; a decoy GPU set that would fail.
        let cpu_hash = workflow::checkpoint_hashes(&wf)[0].1.clone();
        let reference = solid(64, 36, 120);
        store_checkpoint(&dir.join("a"), &[(0, reference.clone())], Some(&cpu_hash));
        store_checkpoint(&refs_root.join("gpu").join("parity").join("a"), &[(0, solid(64, 36, 0))], Some("decoy"));
        // A GPU render two levels off: 42.1 dB.
        let new = nudged(&reference, 2);
        let m = crate::compare::frame_metrics(&reference, &new).unwrap();
        assert!(m.psnr > 35.0 && m.psnr < 45.0, "{m:?}");
        let run_dir = base.join("out").join("parity").join("gpu");
        store_checkpoint(&run_dir.join("a"), &[(0, new)], None);
        let gpu_hash = workflow::checkpoint_hashes(&gpu)[0].1.clone();
        let mut r = run_result("parity", run_dir, &gpu_hash);
        compare_run(&gpu, &mut r, &refs_root, &Machine::default());
        assert_eq!(r.checkpoints[0].outcome, Outcome::Pass, "{:?}", r.checkpoints[0].checks);
        assert!(r.checkpoints[0].checks.iter().any(|c| c.name == "f0000" && c.pass && c.detail.starts_with("PSNR")), "{:?}", r.checkpoints[0].checks);
        // The same frame at the CPU tier's thresholds fails.
        assert!(!Thresholds::cpu().misses(&m).is_empty());
        let _ = std::fs::remove_dir_all(&base);
    }

    /// Item 7: the dx12 run is compared with this run's Vulkan frames (two synthetic sets); the
    /// report names the worst frame. `dx12_parity` is given only the two run folders, so it can't
    /// read `refs\gpu`.
    #[test]
    fn dx12_parity_compares_against_the_same_run() {
        let base = scratch_dir("dx12");
        let wf = Workflow::parse("dx", &PARITY.replace("[0]", "[0, 1, 2]")).unwrap().for_tier("gpu").unwrap();
        let vk = base.join("dx").join("gpu");
        let (a, b, c) = (solid(64, 36, 40), solid(64, 36, 90), solid(64, 36, 200));
        store_checkpoint(&vk.join("a"), &[(0, a.clone()), (1, b.clone()), (2, c.clone())], None);
        let dxd = base.join("dx").join("dx12");
        store_checkpoint(&dxd.join("a"), &[(0, a.clone()), (1, nudged(&b, 2)), (2, nudged(&c, 1))], None);
        let mut d = run_result("dx", dxd.clone(), "");
        d.tier = "dx12".into();
        dx12_parity(&wf, &vk, &mut d);
        assert_eq!(d.outcome(), Outcome::Pass, "{:?}", d.failures());
        let worst = report::worst_check(&d);
        assert!(worst.contains("f0001"), "the worst frame is named: {worst}");
        // A frame that really differs fails, named.
        store_checkpoint(&dxd.join("a"), &[(0, a), (1, b), (2, solid(64, 36, 10))], None);
        let mut d = run_result("dx", dxd, "");
        dx12_parity(&wf, &vk, &mut d);
        assert_eq!(d.outcome(), Outcome::Fail);
        assert!(report::worst_check(&d).contains("f0002"), "{}", report::worst_check(&d));
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn a_result_round_trips_through_its_file() {
        let mut r = run_result("w", PathBuf::from("x"), "h");
        r.checkpoints[0].checks.push(Check::pixels("f0001", false, "PSNR 30.0 (>= 35)"));
        r.checkpoints[0].outcome = Outcome::Drift;
        r.checkpoints[0].worst = Some((30.0, "a f0001 PSNR 30.0 (>= 35)".into()));
        r.notices.push("DRIFT: machine changed since bless (driver 1 \u{2192} 2)".into());
        r.timings.push(Timing::whole("step 1 comp.new", 2.5, 0));
        r.timings.push(Timing::render("a", 120.0, 4, Some(workflow::RenderTime { first_ms: 60.0, loop_ms: 120.0, rendered: 4 })));
        assert_eq!((r.timings[1].load_ms, r.timings[1].steady_ms), (Some(60.0), Some(20.0)));
        r.machine = Some(json!({"gpu": "G"}));
        r.skipped = Some("model missing: compact-fp16".into());
        let back = result_from_json(&result_to_json(&r), PathBuf::from("x"));
        assert_eq!(back.checkpoints, r.checkpoints);
        assert_eq!((back.notices, back.timings, back.machine, back.skipped), (r.notices, r.timings, r.machine, r.skipped));
    }

    /// A child's result.json naming the adapter it opened decides the stamp of the
    /// result (the manifest) and of `now` (the header and the history), whatever `detect` said.
    #[test]
    fn a_run_is_stamped_with_the_adapter_its_child_opened() {
        let mut now =
            Machine { gpu: Some("NVIDIA GeForce RTX 2080 Ti".into()), backend: Some("Vulkan".into()), driver: Some("621.01".into()), ..Machine::default() };
        let mut child = empty_result("w", "gpu", PathBuf::new());
        child.machine =
            Some(json!({"gpu": "NVIDIA GeForce RTX 5060 Ti", "backend": "Vulkan", "driver": "621.01", "workerDevice": "cuda:NVIDIA GeForce RTX 5060 Ti"}));
        // It goes through result.json like the real thing.
        let mut r = result_from_json(&result_to_json(&child), PathBuf::new());
        let m = stamp_run(&mut now, &mut r);
        assert_eq!(r.machine.as_ref().and_then(|v| v["gpu"].as_str()), Some("NVIDIA GeForce RTX 5060 Ti"));
        assert_eq!(m.worker.as_deref(), Some("cuda:NVIDIA GeForce RTX 5060 Ti"));
        assert_eq!(now.gpu.as_deref(), Some("NVIDIA GeForce RTX 5060 Ti"), "the history and the header name it too");
        assert_eq!(now.worker, m.worker);
        // A child that failed before opening a device keeps the detected adapter.
        let mut failed = empty_result("w", "gpu", PathBuf::new());
        failed.error = Some("no usable GPU adapter".into());
        let m2 = stamp_run(&mut now, &mut failed);
        assert_eq!(m2.gpu.as_deref(), Some("NVIDIA GeForce RTX 5060 Ti"));
        assert_eq!(failed.machine.as_ref().and_then(|v| v["gpu"].as_str()), Some("NVIDIA GeForce RTX 5060 Ti"));
        // The scratch environment pins the adapter when asked, and only then.
        let s = Scratch::new(Path::new("scratch"));
        let pinned = s.env(None, Some("vulkan"), Some("RTX 5060"));
        assert!(pinned.iter().any(|(k, v)| *k == "WGPU_ADAPTER_NAME" && v.as_deref() == Some(OsString::from("RTX 5060").as_os_str())));
        assert!(!s.env(None, Some("vulkan"), None).iter().any(|(k, _)| *k == "WGPU_ADAPTER_NAME"));
    }

    /// The lowend row: the sm_75 worker, the card below compute 8.0, looser
    /// thresholds, and no bless.
    #[test]
    fn the_lowend_row_pins_the_sm75_worker_to_the_turing_card_and_is_never_blessed() {
        let base = scratch_dir("lowend-worker");
        assert_eq!(lowend_worker(None, Some(&base)).unwrap_err(), NO_SM75_WORKER);
        let exe = base.join("target").join("sm75").join("x86_64-pc-windows-msvc").join("release");
        std::fs::create_dir_all(&exe).unwrap();
        std::fs::write(exe.join("effectcraft-ml-worker.exe"), b"x").unwrap();
        assert_eq!(lowend_worker(None, Some(&base)).unwrap(), exe.join("effectcraft-ml-worker.exe"));
        assert!(lowend_worker(Some(OsString::from(base.join("nope.exe"))), Some(&base)).is_err());
        let csv = "GPU-aaaa, 12.0, NVIDIA GeForce RTX 5060 Ti\r\nGPU-bbbb, 7.5, NVIDIA GeForce RTX 2080 Ti\r\n";
        assert_eq!(lowend_card(csv), Some(("GPU-bbbb".into(), "NVIDIA GeForce RTX 2080 Ti (7.5)".into())));
        assert_eq!(lowend_card("GPU-aaaa, 12.0, NVIDIA GeForce RTX 5060 Ti\n"), None, "no low-end card");
        assert_eq!(lowend_card("GPU-a, 7.5, A\nGPU-b, 6.1, B, with a comma\n").map(|c| c.0), Some("GPU-b".into()));
        assert_eq!(lowend_card(""), None);
        let env = lowend_env("GPU-bbbb");
        assert!(env.contains(&("EFFECTCRAFT_ML_CUDA_VISIBLE_DEVICES", Some(OsString::from("GPU-bbbb")))), "{env:?}");
        assert!(!env.iter().any(|(k, _)| *k == "CUDA_VISIBLE_DEVICES"), "the app keeps its cards; only the worker is pinned");
        let g = Thresholds::gpu();
        let l = lowend_thresholds(&g);
        assert!(l.psnr < g.psnr && l.ssim < g.ssim && l.changed > g.changed && l.quarter > g.quarter && l.signature > g.signature);
        assert!(refs::parse_bless(&["all".into(), "--tier".into(), "lowend".into(), "--reason".into(), "x".into()]).is_err());
        let _ = std::fs::remove_dir_all(&base);
    }
}
