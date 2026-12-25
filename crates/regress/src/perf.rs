//! `effectcraft-regress perf`: the playback and export benchmark.
//!
//! One command measures what the user feels while previewing and exporting: held, late, dropped
//! and wrong-time frames, audio underruns and silence, the A/V offset, time to the first frame and
//! sound, UI-thread hitches, the stall after a Resolution change and export speed (with each
//! stage's share). The real app plays each workload ([`workloads`]) headless at a fake vsync with
//! a fake audio device ([`sim`]); the metrics are worked out from what it recorded ([`metrics`]).
//!
//! **Numbers that can be compared.** Each workload plays `--runs` times (default 3, interleaved
//! with the other workloads so a change in the machine's load hits all of them) and every metric
//! is reported as the median with its run-to-run spread (min..max): the spread is the noise a
//! later change has to beat. The machine's state is recorded before and after (CPU load, GPU
//! utilisation and its compute processes, compilers and Hollistic running): a busy machine
//! makes slower, noisier runs. Every run appends one `kind: "perf"` line per workload to
//! `regression\history.jsonl` (the `log` skips them) and `--compare <run id | last>` prints
//! the deltas against an earlier run, marking those within the noise.
//!
//! **No targets.** Nothing here passes or fails on a number (the user set no millisecond
//! targets); the exit code only says whether every workload ran (and, with
//! `--ui-check`, whether every UI frame while playing fit one display interval: no number to
//! tune, the display's own rate). Not part of the gate.

// `perf --ab`: old and new builds alternately.
pub mod ab;
pub mod cuts;
pub mod export_memory; // Hollistic
pub mod fx_rank;
pub mod import;
pub mod lowend;
pub mod metrics;
pub mod play_start;
pub mod settle;
pub mod sim;
pub mod workloads;

use std::collections::BTreeMap;
use std::process::{Command, ExitCode};
use std::sync::{Arc, Mutex};

use effectcraft_engine::Session;
use effectcraft_engine::project::ItemId;
use effectcraft_engine::time::Tick;
use serde_json::{Value, json};

use metrics::{METRICS, Stat, delta};
use workloads::WORKLOADS;

pub const USAGE: &str = "usage: effectcraft-regress perf [--only W1,W2] [--seconds N] [--runs N] [--export-seconds N | --no-export] [--export-nvenc] [--no-prefill] [--gpu] [--compare last|<run id>] [--no-history] [--json-out FILE] [--lowend 8|16] [--ab OLD.exe NEW.exe [--pairs N] [--wait-idle MIN]]";
const DEFAULT_SECONDS: f64 = 10.0;
const DEFAULT_RUNS: usize = 3;
/// The export covers the first seconds only: `fx-1080` exports at under 1 fps on the CPU.
const DEFAULT_EXPORT_SECONDS: f64 = 3.0;
/// Where in a playback (fraction of its length) the Resolution changes and the edit happen; the
/// steady metrics cover the part before the first. The edit comes last: its new frames can take
/// seconds (`captions-2h`), and each event is measured only until the next one.
const RES_FULL_AT: f64 = 0.5;
const RES_AUTO_AT: f64 = 0.65;
const EDIT_AT: f64 = 0.8;
/// The event metrics that are `None` when their event's result never showed in its window.
// The still_* metrics.
const EVENT_METRICS: &[&str] = &[
    "first_frame_ms",
    "first_sound_ms",
    "sharp_after_res_full_ms",
    "sharp_after_res_auto_ms",
    "still_after_res_full_ms",
    "still_after_res_auto_ms",
    "edit_fresh_ms",
    "prefill_playable_s",
    "prefill_sharp_s",
    "kept_after_edit_pct",
    "paused_any_after_res_full_ms",
    "paused_sharp_after_res_full_ms",
    "paused_any_after_zoom_ms",
    "paused_sharp_after_zoom_ms",
];

/// The harness model's version, recorded in every history line (`harness`): 2 adds
/// eframe's per-frame submit to `--gpu` (on by default), a silent preview's clock, per-pass loop
/// counts, the paused events, `seq-4k`'s edit and the display rate. Lines without it are 1.
pub const HARNESS_VERSION: u64 = 2;
/// How long the paused events may wait for their frame.
const PAUSED_TIMEOUT: f64 = 30.0;

/// Cache Frames When Idle's runs (`prefill_run`): the work area
/// `[0, PREFILL_SECONDS)` at Resolution Full, how long the idle wait may take, and how long Play
/// then plays.
const PREFILL_SECONDS: f64 = 1.0;
const PREFILL_TIMEOUT: f64 = 120.0;
const PREFILL_PLAY_SECONDS: f64 = 0.9;

/// `perf --help`: the options, the workloads and the metrics.
pub fn help() -> String {
    let mut s = format!(
        "{USAGE}\n\nPlays each workload in the real app headless (fake 60 Hz vsync, fake 48 kHz audio device), then exports it.\n\
         --seconds N         playback length, default {DEFAULT_SECONDS}\n\
         --runs N            repetitions per workload, default {DEFAULT_RUNS} (the spread is the noise)\n\
         --export-seconds N  export length (from 0), default {DEFAULT_EXPORT_SECONDS}\n\
         --no-export         playback only\n\
         --export-nvenc      the export encodes on NVENC (H.264), not the software encoder (1980)\n\
         --no-prefill        skip the Cache Frames When Idle runs (prefill_*)\n\
         --gpu               the GPU compositor on the GPU (Hollistic must be closed)\n\
         --no-submit         --gpu without eframe's per-frame write_buffer + submit (as runs before 2020;\n\
                             or EFFECTCRAFT_PERF_SUBMIT=0)\n\
         --no-warm           the next clips' warm-ups off (0710), to measure them\n\
         --display-hz N      the fake display's refresh rate, default 60 (its vsync and the UI hitch threshold)\n\
         --default-limits    --gpu on egui's fixed default device limits (8192 px textures), not the adapter's\n\
         --ui-check          fail a run with a UI frame over one display interval while playing (the first\n\
                             after Play left out; each is named in the notes)\n\
         --compare R         deltas against run R (`last`: the previous perf run of this tier)\n\
         --no-history        don't append to history.jsonl (trying the harness out)\n\
         --json-out FILE     also write the results (one history line per workload) to FILE\n\
         --lowend 8|16       emulate a 6-core / 12-thread PC with 8 or 16 GB RAM and a 6 GB card (injected readings, 3420);\n\
                             with --gpu also a VRAM ballast (EFFECTCRAFT_ML_WORKER = a CUDA worker); tier perf-*-lowendN\n"
    );
    s.push_str(ab::HELP);
    s.push_str("\nworkloads:\n");
    for w in WORKLOADS {
        s.push_str(&format!("  {:<12} {}\n", w.name, w.about));
    }
    s.push_str("\nmetrics:\n");
    for (name, unit, about) in METRICS {
        s.push_str(&format!("  {name:<24} {unit:<4} {about}\n"));
    }
    s
}

#[derive(Clone, Debug, PartialEq)]
pub struct Args {
    pub only: Vec<String>,
    pub seconds: f64,
    pub runs: usize,
    pub gpu: bool,
    pub export: bool,
    pub export_seconds: f64,
    /// The Cache Frames When Idle runs (`prefill_*`).
    pub prefill: bool,
    pub history: bool,
    pub compare: Option<String>,
    pub help: bool,
    /// `--json-out`: the history lines also go to this file.
    pub json_out: Option<String>,
    /// `--ab OLD NEW`: run the two builds alternately ([`ab`]).
    pub ab: Option<(String, String)>,
    pub pairs: usize,
    /// How long `--ab` may wait in all for an idle machine before its pairs.
    pub wait_idle_min: u32,
    /// `--no-submit`: `--gpu` without eframe's per-frame submit.
    pub submit: bool,
    /// `--no-warm`: the next clips' warm-ups off.
    pub warm: bool,
    /// `--display-hz`: the fake display's refresh rate.
    pub display_hz: f64,
    /// `--default-limits`: the `--gpu` device on egui's default limits.
    pub default_limits: bool,
    /// `--ui-check`: a run with a UI frame over one display interval while playing
    /// fails (the plan's P0 check; `metrics::Trace::slow_ui_frames`).
    pub ui_check: bool,
    /// `--export-nvenc`: the export encodes H.264 on NVENC.
    pub export_nvenc: bool,
    /// `--lowend 8|16`: the run emulates a low-end PC with this much RAM ([`lowend`]).
    pub lowend: Option<u32>,
}

pub fn parse_args(args: &[String]) -> Result<Args, String> {
    let mut a = Args {
        only: vec![],
        seconds: DEFAULT_SECONDS,
        runs: DEFAULT_RUNS,
        gpu: false,
        export: true,
        export_seconds: DEFAULT_EXPORT_SECONDS,
        prefill: true,
        history: true,
        compare: None,
        help: false,
        json_out: None,
        ab: None,
        pairs: ab::DEFAULT_PAIRS,
        wait_idle_min: ab::DEFAULT_WAIT_IDLE_MIN,
        submit: true,
        warm: true,
        display_hz: 1.0 / sim::VSYNC,
        default_limits: false,
        ui_check: false,
        export_nvenc: false,
        lowend: None,
    };
    // Options that `--ab` refuses or that need it.
    let (mut runs_set, mut pairs_set) = (false, false);
    let mut it = args.iter();
    while let Some(x) = it.next() {
        let mut value = |what: &str| it.next().cloned().ok_or_else(|| format!("{x}: {what}"));
        match x.as_str() {
            "--only" => {
                for w in value("workload names")?.split(',').map(str::trim).filter(|w| !w.is_empty()) {
                    if workloads::find(w).is_none() {
                        return Err(format!("--only: no workload `{w}`"));
                    }
                    a.only.push(w.to_string());
                }
            }
            "--seconds" => a.seconds = value("seconds")?.parse::<f64>().ok().filter(|s| (1.0..=600.0).contains(s)).ok_or("--seconds: 1 to 600")?,
            "--runs" => {
                runs_set = true;
                a.runs = value("a count")?.parse::<usize>().ok().filter(|n| (1..=20).contains(n)).ok_or("--runs: 1 to 20")?
            }
            "--gpu" => a.gpu = true,
            "--no-export" => a.export = false,
            "--no-prefill" => a.prefill = false,
            "--export-seconds" => {
                a.export_seconds = value("seconds")?.parse::<f64>().ok().filter(|s| (0.1..=600.0).contains(s)).ok_or("--export-seconds: 0.1 to 600")?
            }
            "--no-history" => a.history = false,
            "--compare" => a.compare = Some(value("a run id or `last`")?),
            "--help" | "-h" => a.help = true,
            "--json-out" => a.json_out = Some(value("a file")?),
            "--ab" => {
                let old = value("the old and the new build's exe")?;
                a.ab = Some((old, value("the new build's exe")?));
            }
            "--pairs" => {
                pairs_set = true;
                a.pairs = value("a count")?.parse::<usize>().ok().filter(|n| (2..=20).contains(n)).ok_or("--pairs: 2 to 20")?
            }
            "--wait-idle" => a.wait_idle_min = value("minutes")?.parse::<u32>().ok().filter(|n| *n <= 240).ok_or("--wait-idle: 0 to 240 minutes")?,
            "--no-submit" => a.submit = false,
            "--no-warm" => a.warm = false,
            "--display-hz" => a.display_hz = value("Hz")?.parse::<f64>().ok().filter(|h| (24.0..=500.0).contains(h)).ok_or("--display-hz: 24 to 500")?,
            "--default-limits" => a.default_limits = true,
            "--ui-check" => a.ui_check = true,
            "--export-nvenc" => a.export_nvenc = true,
            "--lowend" => a.lowend = Some(value("8 or 16 (GB of RAM)")?.parse::<u32>().ok().filter(|n| lowend::valid_ram(*n)).ok_or("--lowend: 8 or 16")?),
            other => return Err(format!("unknown argument `{other}`")),
        }
    }
    if a.default_limits && !a.gpu {
        return Err("--default-limits: only with --gpu".into());
    }
    if a.ab.is_some() {
        if a.lowend.is_some() {
            return Err("--ab: no --lowend".into());
        }
        if a.compare.is_some() {
            return Err("--ab: no --compare (the old build is the baseline)".into());
        }
        if runs_set {
            return Err("--ab: no --runs (each build runs once per pair; use --pairs)".into());
        }
        if a.json_out.is_some() {
            return Err("--ab: no --json-out (the driver gives one to each child)".into());
        }
        // A child's failed check would read as a failed run.
        if a.ui_check {
            return Err("--ab: no --ui-check (compare `ui_slow_frames` instead)".into());
        }
    } else if pairs_set {
        return Err("--pairs: only with --ab".into());
    }
    Ok(a)
}

// ---------------------------------------------------------------- the machine's state

fn capture(program: &str, args: &[&str]) -> Option<String> {
    let mut c = Command::new(program);
    c.args(args);
    crate::proc::capture(c)
}

/// Processes running per name of interest (`tasklist`): Hollistic, its ML worker and compilers.
fn processes() -> BTreeMap<String, u32> {
    // With the sm_75 build of the worker.
    const WATCH: &[&str] =
        &["effectcraft.exe", "effectcraft-ml-worker.exe", "effectcraft-ml-worker-sm75.exe", "rustc.exe", "cargo.exe", "link.exe", "nvcc.exe"];
    let mut out: BTreeMap<String, u32> = WATCH.iter().map(|n| (n.to_string(), 0)).collect();
    for line in capture("tasklist", &["/FO", "CSV", "/NH"]).unwrap_or_default().lines() {
        let name = line.split(',').next().unwrap_or("").trim_matches('"').to_ascii_lowercase();
        if let Some(n) = out.get_mut(&name) {
            *n += 1;
        }
    }
    out
}

/// Hollistic is running.
pub fn app_running() -> bool {
    processes().get("effectcraft.exe").is_some_and(|n| *n > 0)
}

/// The machine's load now: CPU %, GPU utilisation (five samples over a second), VRAM, the
/// GPU's compute processes and the processes of interest, with a `busy` label (descriptive only:
/// any compiler or Hollistic running, GPU ≥ 10 % or CPU ≥ 20 %).
pub fn machine_state() -> Value {
    let cpu =
        capture("powershell.exe", &["-NoProfile", "-Command", "(Get-CimInstance Win32_Processor | Measure-Object -Property LoadPercentage -Average).Average"])
            .and_then(|s| s.trim().replace(',', ".").parse::<f64>().ok());
    let mut util = vec![];
    let mut vram = None;
    for i in 0..5 {
        if i > 0 {
            std::thread::sleep(std::time::Duration::from_millis(200));
        }
        let Some(o) = capture("nvidia-smi", &["--query-gpu=utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"]) else { break };
        let f: Vec<f64> = o.lines().next().unwrap_or("").split(',').filter_map(|x| x.trim().parse().ok()).collect();
        if let [u, used, total] = f[..] {
            util.push(u);
            vram = Some((used, total));
        }
    }
    let apps: Vec<String> = capture("nvidia-smi", &["--query-compute-apps=process_name,used_memory", "--format=csv,noheader"])
        .unwrap_or_default()
        .lines()
        .filter_map(|l| {
            // `<path>, [N/A]`: the file name (on Windows every app with a graphics context is
            // listed, so this is a record, not a load signal).
            let path = l.split(',').next()?.trim();
            let name = path.rsplit(['\\', '/']).next().unwrap_or(path);
            (!name.is_empty()).then(|| name.to_string())
        })
        .collect();
    let procs = processes();
    let n = |k: &str| procs.get(k).copied().unwrap_or(0);
    let gpu_max = util.iter().copied().reduce(f64::max);
    let busy = n("rustc.exe") > 0
        || n("effectcraft.exe") > 0
        || n("effectcraft-ml-worker.exe") > 0
        || n("effectcraft-ml-worker-sm75.exe") > 0
        || n("nvcc.exe") > 0
        || gpu_max.is_some_and(|u| u >= 10.0)
        || cpu.is_some_and(|c| c >= 20.0);
    json!({
        "cpuLoadPct": cpu,
        "gpuUtilPct": util,
        "gpuUtilMaxPct": gpu_max,
        "vramUsedMiB": vram.map(|v| v.0),
        "vramTotalMiB": vram.map(|v| v.1),
        "gpuComputeApps": apps,
        "processes": procs,
        "busy": busy,
    })
}

/// One line for the report.
pub fn state_line(v: &Value) -> String {
    let f = |k: &str| v.get(k).and_then(Value::as_f64).map_or_else(|| "?".into(), |x| format!("{x:.0}"));
    let procs: Vec<String> = v
        .get("processes")
        .and_then(Value::as_object)
        .map(|o| o.iter().filter(|(_, n)| n.as_u64().unwrap_or(0) > 0).map(|(k, n)| format!("{k}×{n}")).collect())
        .unwrap_or_default();
    format!(
        "{}: CPU {}%, GPU max {}% ({} MiB VRAM used), running: {}",
        if v.get("busy").and_then(Value::as_bool) == Some(true) { "BUSY" } else { "idle" },
        f("cpuLoadPct"),
        f("gpuUtilMaxPct"),
        f("vramUsedMiB"),
        if procs.is_empty() { "-".into() } else { procs.join(", ") }
    )
}

// ---------------------------------------------------------------- one workload

/// Export `[0, seconds)` of `comp` (H.264, the software encoder or NVENC, to memory)
/// and its metrics.
fn export(s: &Session, comp: ItemId, seconds: f64, nvenc: bool) -> Result<BTreeMap<&'static str, Option<f64>>, String> {
    use effectcraft_project::render_queue::{OutputFormat, OutputModule, RenderSettings, TimeSpan, VideoEncoder};
    let settings = RenderSettings { time_span: TimeSpan::Custom { start: Tick::ZERO, end: Tick::from_seconds_f64(seconds) }, ..Default::default() };
    let mut om = OutputModule::for_format(OutputFormat::H264);
    // Software unless asked (a new module's default is Automatic).
    om.encoder = if nvenc { VideoEncoder::Nvenc } else { VideoEncoder::Software };
    let sink: Box<effectcraft_export::Sink> = Box::new(|_: &str, _: Vec<u8>| {});
    let job = effectcraft_export::Job {
        project: &s.project,
        footage: s.footage.as_ref(),
        expr: s.expr.as_deref(),
        accel: s.accel.as_deref(),
        comp,
        settings: &settings,
        output: &om,
        path: "/perf/export.mp4",
        sink: Some(&*sink),
        nested_switches: true,
        options: Default::default(),
    };
    let r = effectcraft_export::export(&job, &mut |_| true).map_err(|e| format!("export: {e}"))?;
    let t = r.timings.ok_or("export: no timings")?;
    let wall = t.wall.max(1e-9);
    let threads = t.threads.max(1) as f64;
    let mut m = BTreeMap::new();
    m.insert("export_fps", Some(r.frames as f64 / wall));
    m.insert("export_wall_s", Some(t.wall));
    for (name, secs) in t.rows() {
        let per_thread = if matches!(name, "render" | "renderIdle" | "pixels") { secs / threads } else { secs };
        let key = match name {
            "render" => "export_render_pct",
            "pixels" => "export_pixels_pct",
            "encode" => "export_encode_pct",
            "encoderIdle" => "export_encoderIdle_pct",
            "audioMix" => "export_audioMix_pct",
            "audioEncode" => "export_audioEncode_pct",
            "mux" => "export_mux_pct",
            _ => continue,
        };
        m.insert(key, Some(per_thread * 100.0 / wall));
    }
    // The decode wait (a share per render thread, as `render`).
    m.insert("export_decodeWait_pct", Some(t.decode_wait / threads * 100.0 / wall));
    Ok(m)
}

/// One playback (and export) of `w`.
fn run_once(
    w: &workloads::Workload,
    ctx: &workloads::Ctx,
    a: &Args,
    adapter: Option<&str>,
) -> Result<(BTreeMap<&'static str, Option<f64>>, Vec<String>), String> {
    // An import workload imports instead of playing.
    if let Some(m) = &w.import {
        return m.run(ctx, a, adapter);
    }
    let built = (w.build)(ctx)?;
    sim::take_uncaptured(); // This run's own (see the end)
    let seconds = a.seconds.min(built.seconds);
    let cut_frames = cuts::cut_frames(&built.session, built.comp);
    let length = built.session.project.comp(built.comp).map_or(0.0, |c| c.duration.seconds()).min(built.seconds);
    let mut notes = vec![];
    if seconds < a.seconds {
        notes.push(format!("played {seconds:.1} s (the workload's length)"));
    }
    let mut actions = vec![];
    if let Some(e) = built.edit {
        actions.push((EDIT_AT, sim::Action::Edit(e)));
    }
    // A play-start run measures the opening only: no Resolution changes.
    let cold = built.cold;
    if cold.is_none() {
        // Full renders every pixel (scale 1000 ‰); Auto goes back to the magnification's scale.
        actions.push((RES_FULL_AT, sim::Action::Scale { cmd: "view.res.full", name: "res_full", target: Some(1000) }));
        actions.push((RES_AUTO_AT, sim::Action::Scale { cmd: "view.res.auto", name: "res_auto", target: None }));
    }
    let clock = sim::Clock::start();
    let log = Arc::new(Mutex::new(sim::DeviceLog::default()));
    let mut h = sim::harness(built.session, adapter.map(str::to_string), log.clone(), clock);
    let played = match cold {
        Some(t) => sim::play_cold(&mut h, clock, &log, built.comp, seconds, actions, t)?,
        None => sim::play(&mut h, clock, &log, built.comp, seconds, actions)?,
    };
    if a.gpu && h.state().gpu_adapter().is_none() {
        return Err("--gpu: the app's GPU compositor didn't start".into());
    }
    notes.extend(played.notes);
    let mut m = played.trace.metrics();
    m.extend(played.extra);
    m.extend(cuts::cut_metrics(&played.trace, &cut_frames));
    // The P0 check names each slow frame.
    if a.ui_check {
        for s in played.trace.slow_ui_frames() {
            notes.push(format!("ui-check: {s}"));
        }
    }
    // Not after a play-start run (the opening is all it measures).
    if cold.is_none() {
        // The paused events (Resolution Full, Zoom In) with the preview stopped.
        let (paused, paused_notes) = sim::paused(&mut h, clock, built.comp, PAUSED_TIMEOUT);
        m.extend(paused);
        notes.extend(paused_notes);
        // Seeks past the played part, paused.
        let (sk, sk_notes) = cuts::seeks(&mut h, clock, built.comp, &cuts::seek_targets(seconds, length));
        m.extend(sk);
        notes.extend(sk_notes);
    }
    // A metric left empty is a finding, not a gap: say so beside the table.
    for k in EVENT_METRICS.iter().filter(|_| cold.is_none()) {
        if m.get(k).is_some_and(Option::is_none) {
            notes.push(format!("{k}: never happened in its window (before the next event or the end of the run)"));
        }
    }
    if a.export {
        m.extend(export(&h.state().session, built.comp, a.export_seconds.min(built.seconds), a.export_nvenc)?);
    }
    // The frames still rendering don't run into the next run.
    sim::drain(&mut h, clock, 120.0);
    drop(h);
    // Not for the variants whose prefill would repeat another workload's
    if a.prefill && w.prefill {
        let (sharp, _) = prefill_run(w, ctx, adapter, true)?;
        m.insert("prefill_sharp_s", sharp.sharp_s);
        notes.extend(sharp.note.map(|n| format!("prefill (until sharp): {n}")));
        let (playable, played) = prefill_run(w, ctx, adapter, false)?;
        m.insert("prefill_playable_s", playable.playable_s);
        if let Some(p) = played {
            let pm = p.trace.metrics();
            for (from, to) in [
                ("holds", "prefill_holds"),
                ("longest_hold_ms", "prefill_longest_hold_ms"),
                ("dropped_frames", "prefill_dropped_frames"),
                ("first_sound_ms", "prefill_first_sound_ms"),
                ("silent_ms", "prefill_silent_ms"),
                ("underruns", "prefill_underruns"),
                ("audio_restarts", "prefill_audio_restarts"),
                ("wrong_time_pct", "prefill_wrong_time_pct"),
            ] {
                m.insert(to, pm.get(from).copied().flatten());
            }
            m.insert("prefill_device_missed_periods", p.extra.get("device_missed_periods").copied().flatten());
            notes.extend(p.notes.into_iter().map(|n| format!("prefill: {n}")));
        }
    }
    // A GPU error nothing scoped (no frame fell back from it): a failed run.
    let uncaptured = sim::take_uncaptured();
    if let Some(first) = uncaptured.first() {
        return Err(format!("{} uncaptured GPU error(s), the first: {first}", uncaptured.len()));
    }
    Ok((m, notes))
}

/// Cache Frames When Idle on a fresh `w`: the work area `[0, PREFILL_SECONDS)` at
/// Resolution Full. Once the viewer settles, the app is left idle until every frame of the work
/// area plays (`until_sharp == false`: then Play plays it for `PREFILL_PLAY_SECONDS`) or is
/// cached at Full.
fn prefill_run(w: &workloads::Workload, ctx: &workloads::Ctx, adapter: Option<&str>, until_sharp: bool) -> Result<(sim::Prefill, Option<sim::Played>), String> {
    let mut built = (w.build)(ctx)?;
    let secs = PREFILL_SECONDS.min(built.seconds);
    let s = &mut built.session;
    s.execute("comp.workArea", json!({"start": 0.0, "end": secs})).map_err(|e| format!("comp.workArea: {e}"))?;
    s.execute("view.res.full", json!({})).map_err(|e| format!("view.res.full: {e}"))?;
    s.set_time(Tick::ZERO);
    let range = {
        let c = s.project.comp(built.comp).ok_or("the workload's comp is gone")?;
        (c.frame_rate.frame_at(c.work_area.0), c.frame_rate.frame_at(c.work_area.1 - c.frame_duration()))
    };
    let clock = sim::Clock::start();
    let log = Arc::new(Mutex::new(sim::DeviceLog::default()));
    let mut h = sim::harness(built.session, adapter.map(str::to_string), log.clone(), clock);
    let start = sim::settle(&mut h, clock, built.comp, 180.0)?;
    // The setting too: a later settings change re-applies it to the flag.
    h.state_mut().session.prefs.previews.cache_frames_when_idle = true;
    h.state_mut().ui.cache_when_idle = true;
    let pf = sim::prefill(&mut h, clock, built.comp, 1.0, range, PREFILL_TIMEOUT, until_sharp);
    if until_sharp || pf.playable_s.is_none() {
        sim::drain(&mut h, clock, 120.0);
        return Ok((pf, None));
    }
    let key = h.state().perf_probe().0.unwrap_or(start);
    let played = sim::play_from(&mut h, clock, &log, built.comp, PREFILL_PLAY_SECONDS.min(secs), vec![], key)?;
    sim::drain(&mut h, clock, 120.0);
    Ok((pf, Some(played)))
}

// ---------------------------------------------------------------- history and compare

/// The history line of one workload's results.
#[allow(clippy::too_many_arguments)]
pub fn history_line(
    run: &str,
    date: &str,
    commit: &str,
    dirty: bool,
    tier: &str,
    workload: &str,
    a: &Args,
    stats: &BTreeMap<String, Stat>,
    notes: &[String],
    state: &Value,
    machine: &Value,
) -> Value {
    let metrics: serde_json::Map<String, Value> = stats
        .iter()
        .map(|(k, s)| (k.clone(), json!({"median": s.median(), "min": s.min(), "max": s.max(), "spread": s.spread(), "values": s.values})))
        .collect();
    let mut line = json!({
        "kind": "perf", "run": run, "date": date, "commit": commit, "dirty": dirty, "tier": tier, "workflow": workload,
        "stage": "perf", "seconds": a.seconds, "runs": a.runs, "export": a.export, "exportSeconds": a.export_seconds,
        "metrics": metrics, "notes": notes, "state": state, "machine": machine,
        "harness": harness_model(a, tier),
    });
    // Only a low-end run says so (the other lines stay as they were); its tier differs too.
    if let Some(n) = a.lowend {
        line["lowend"] = json!(n);
    }
    line
}

/// The harness model a run measured with (its history line's `harness`): the
/// version, eframe's per-frame submit (`--gpu` only), the warm-ups and the fake display's rate.
pub fn harness_model(a: &Args, tier: &str) -> Value {
    let mut m = json!({"version": HARNESS_VERSION, "submit": tier.starts_with("perf-gpu") && a.submit && sim::submit_probe(), "warm": a.warm, "displayHz": a.display_hz});
    // Only when set: older lines (without it) are the adapter's limits.
    if a.default_limits {
        m["defaultLimits"] = json!(true);
    }
    // The export's encoder, only when NVENC (older lines: software), so an
    // NVENC run's export fps isn't compared with a software one's as like for like.
    if a.export_nvenc {
        m["exportNvenc"] = json!(true);
    }
    m
}

/// The model of a run in earlier versions (no `harness` in its lines).
fn harness_v1() -> Value {
    json!({"version": 1, "submit": false, "warm": true, "displayHz": 1.0 / sim::VSYNC})
}

/// What differs between two runs' harness models (`None`: the same), for the
/// `--compare` note: deltas across a model change aren't like for like.
pub fn model_change(base: &Value, this: &Value) -> Option<String> {
    let keys = ["version", "submit", "warm", "displayHz", "defaultLimits", "exportNvenc"];
    let diff: Vec<String> = keys
        .iter()
        .filter(|k| base.get(**k) != this.get(**k))
        .map(|k| format!("{k} {} -> {}", base.get(*k).unwrap_or(&Value::Null), this.get(*k).unwrap_or(&Value::Null)))
        .collect();
    (!diff.is_empty()).then(|| diff.join(", "))
}

/// A perf run's results as read back from the history: workload → metric → its stat.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PastRun {
    pub run: String,
    pub tier: String,
    pub commit: String,
    pub workloads: BTreeMap<String, BTreeMap<String, Stat>>,
    /// Its harness model ([`harness_model`]; v1 for lines without one).
    pub harness: Value,
}

/// The perf runs in a history file's text, oldest first (other lines are skipped).
pub fn parse_runs(text: &str) -> Vec<PastRun> {
    let mut out: Vec<PastRun> = vec![];
    for v in text.lines().filter_map(|l| serde_json::from_str::<Value>(l).ok()) {
        if v.get("kind").and_then(Value::as_str) != Some("perf") {
            continue;
        }
        let s = |k: &str| v.get(k).and_then(Value::as_str).unwrap_or("").to_string();
        let (run, workload) = (s("run"), s("workflow"));
        let stats: BTreeMap<String, Stat> = v
            .get("metrics")
            .and_then(Value::as_object)
            .map(|o| {
                o.iter()
                    .map(|(k, m)| {
                        let values = m.get("values").and_then(Value::as_array).map(|a| a.iter().map(Value::as_f64).collect()).unwrap_or_default();
                        (k.clone(), Stat { values })
                    })
                    .collect()
            })
            .unwrap_or_default();
        match out.iter_mut().find(|r| r.run == run) {
            Some(r) => {
                r.workloads.insert(workload, stats);
            }
            None => out.push(PastRun {
                run,
                tier: s("tier"),
                commit: s("commit"),
                workloads: BTreeMap::from([(workload, stats)]),
                harness: v.get("harness").cloned().unwrap_or_else(harness_v1),
            }),
        }
    }
    out
}

/// The run `which` names (`last`: the newest of `tier`).
pub fn find_run<'a>(runs: &'a [PastRun], which: &str, tier: &str) -> Option<&'a PastRun> {
    if which == "last" { runs.iter().rev().find(|r| r.tier == tier) } else { runs.iter().find(|r| r.run == which) }
}

fn fmt(v: Option<f64>, unit: &str) -> String {
    match v {
        None => "-".into(),
        Some(x) => match unit {
            "fps" | "s" => format!("{x:.2}"),
            "x" => format!("{x:.3}"),
            "" if x.fract() == 0.0 => format!("{x:.0}"),
            _ => format!("{x:.1}"),
        },
    }
}

/// The table of one workload, with deltas against `base` when given.
pub fn table(stats: &BTreeMap<String, Stat>, base: Option<&BTreeMap<String, Stat>>) -> String {
    let mut s = format!("  {:<24} {:>10} {:>24}", "metric", "median", "min..max (spread)");
    if base.is_some() {
        s.push_str(&format!(" {:>10} {:>10}", "base", "delta"));
    }
    s.push('\n');
    for (name, u, _) in METRICS {
        let Some(st) = stats.get(*name) else { continue };
        let range = match (st.min(), st.max()) {
            (Some(lo), Some(hi)) => format!("{}..{} ({})", fmt(Some(lo), u), fmt(Some(hi), u), fmt(Some(hi - lo), u)),
            _ => "-".into(),
        };
        let missing = if st.missing() > 0 { format!(" [{} run(s): never]", st.missing()) } else { String::new() };
        s.push_str(&format!("  {name:<24} {:>10} {range:>24}", fmt(st.median(), u)));
        if let Some(b) = base {
            let empty = Stat { values: vec![] };
            let d = delta(b.get(*name).unwrap_or(&empty), st);
            let dd = d.delta.map_or_else(|| "-".into(), |x| format!("{}{}", if x >= 0.0 { "+" } else { "" }, fmt(Some(x), u)));
            // A 1-run side flags nothing (its spread is 0).
            let mark = match (d.delta.is_some(), d.few, d.noise) {
                (true, true, _) => " ~1 run",
                (true, false, true) => " ~noise",
                _ => "",
            };
            s.push_str(&format!(" {:>10} {dd:>10}{mark}", fmt(d.base, u)));
        }
        s.push_str(&missing);
        s.push('\n');
    }
    s
}

// ---------------------------------------------------------------- the command

pub fn perf_cmd(args: &[String]) -> ExitCode {
    let a = match parse_args(args) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("{e}\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    if a.help {
        println!("{}", help());
        return ExitCode::SUCCESS;
    }
    // `--lowend`: this exe again with the emulation set (read once per process).
    if let Some(n) = a.lowend.filter(|_| std::env::var_os(lowend::CHILD_VAR).is_none()) {
        return lowend::run_parent(&a, n, args).unwrap_or_else(|e| {
            eprintln!("perf: {e}");
            ExitCode::FAILURE
        });
    }
    let r = if a.ab.is_some() { ab::run(&a) } else { run(&a) };
    match r {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(e) => {
            eprintln!("perf: {e}");
            ExitCode::FAILURE
        }
    }
}

fn run(a: &Args) -> Result<bool, String> {
    let store = crate::refs::Store::locate()?;
    store.ensure()?;
    effectcraft_engine::sysinfo::log_emulation(); // The emulated rayon pool, as the app's
    let base_tier = if a.gpu { "perf-gpu" } else { "perf-cpu" };
    let tier_owned = lowend::run_tier(base_tier, a.lowend, &effectcraft_ml_protocol::emulate::Emulation::active()); // A low-end (or emulated) run has its own tier
    let tier = tier_owned.as_str();
    // The switches, for the whole process.
    sim::set_display_hz(a.display_hz);
    sim::set_submit(a.submit);
    sim::set_default_limits(a.default_limits);
    effectcraft_ui_egui::warm_clips::set_enabled(a.warm);
    if a.gpu && app_running() {
        return Err("--gpu: close Hollistic first (it shares the GPU)".into());
    }
    let adapter = if a.gpu { Some(sim::gpu_adapter()?) } else { None };
    let history = std::fs::read_to_string(store.history()).unwrap_or_default();
    let past = parse_runs(&history);
    let base = match &a.compare {
        Some(w) => Some(find_run(&past, w, tier).ok_or_else(|| format!("--compare: no perf run `{w}` ({tier}) in {}", store.history().display()))?),
        None => None,
    };
    // The import workloads run only when named.
    let selected: Vec<&workloads::Workload> = if a.only.is_empty() {
        WORKLOADS.iter().filter(|w| w.import.is_none() && !cuts::named_only(w.name)).collect()
    } else {
        a.only.iter().filter_map(|n| workloads::find(n)).collect()
    };
    let run_id = crate::report::run_id();
    let (commit, dirty) = crate::report::git_head();
    let date = crate::report::date_string();
    let mut machine = crate::report::machine();
    machine["adapter"] = json!(adapter);
    let before = machine_state();
    println!("regress perf ({tier})  @ {commit} ({})  run {run_id}  {date}", if dirty { "dirty" } else { "clean" });
    println!("  machine before: {}", state_line(&before));
    println!("  harness: {}", harness_model(a, tier));

    if let Some(ad) = &adapter {
        println!("  GPU compositor adapter: {ad}");
    }
    if let Some(b) = base {
        println!("  compared with run {} @ {}", b.run, b.commit);
        // A run id names one tier; CPU and GPU numbers don't compare.
        if b.tier != tier {
            println!("  note: run {} is {}, this run is {tier}: the deltas compare different paths", b.run, b.tier);
        }
        // A model change, and a side whose spread is 0.
        if let Some(c) = model_change(&b.harness, &harness_model(a, tier)) {
            println!("  note: the harness model changed ({c}): the deltas aren't like for like");
        }
        let base_runs = b.workloads.values().flat_map(|w| w.values()).map(|s| s.values.len()).max().unwrap_or(0);
        if base_runs < metrics::MIN_RUNS || a.runs < metrics::MIN_RUNS {
            println!("  note: a side has 1 repetition (spread 0), so no delta is flagged (~1 run): use --runs 3 or more on both");
        }
    }
    let ctx = workloads::Ctx { media: store.media(), run_dir: store.out().join(format!("perf-{run_id}")), gpu: a.gpu };
    std::fs::create_dir_all(&ctx.run_dir).map_err(|e| format!("{}: {e}", ctx.run_dir.display()))?;
    let mut results: BTreeMap<&str, (BTreeMap<String, Stat>, Vec<String>)> = BTreeMap::new();
    let mut ok = true;
    // Repetitions interleaved across the workloads: a change in the machine's load during the
    // run lands on all of them.
    for rep in 0..a.runs {
        for w in &selected {
            // A run starts once this process is quiet: what the run before it left
            // going (decoders, rayon jobs, a freed cache) loaded it. before
            // every run (the first too, after the start-up work), so a timed-out wait's note is on
            // the run it may have loaded, and no wait follows the last run.
            let (settled, r) = settle::before(settle::quiet, || {
                eprintln!("perf: {} run {}/{} …", w.name, rep + 1, a.runs);
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run_once(w, &ctx, a, adapter.as_deref()))).unwrap_or_else(|p| {
                    Err(format!(
                        "panicked: {}",
                        p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_default()
                    ))
                })
            });
            let (stats, notes) = results.entry(w.name).or_default();
            notes.extend(settled.map(|n| format!("run {}: {n}", rep + 1)));
            match r {
                Ok((m, n)) => {
                    // `--ui-check`: a UI frame over one display interval fails the run.
                    if a.ui_check && m.get("ui_slow_frames").copied().flatten().is_some_and(|n| n > 0.0) {
                        ok = false;
                        eprintln!("perf: {} run {}: ui-check failed (the slow frames are in the notes)", w.name, rep + 1);
                    }
                    for (k, v) in m {
                        let st = stats.entry(k.to_string()).or_insert_with(|| Stat { values: vec![None; rep] });
                        st.values.resize(rep, None);
                        st.values.push(v);
                    }
                    notes.extend(n.into_iter().map(|x| format!("run {}: {x}", rep + 1)));
                }
                Err(e) => {
                    ok = false;
                    eprintln!("perf: {} run {}: {e}", w.name, rep + 1);
                    notes.push(format!("run {}: ERROR {e}", rep + 1));
                }
            }
            for st in stats.values_mut() {
                st.values.resize(rep + 1, None);
            }
        }
    }
    let after = machine_state();
    let state = json!({"before": before, "after": after});
    let mut lines = vec![];
    for w in &selected {
        let Some((stats, notes)) = results.get(w.name) else { continue };
        println!("\n{} ({}, {} run(s) × {:.0} s)", w.name, tier, a.runs, a.seconds);
        let base_stats = base.and_then(|b| b.workloads.get(w.name));
        print!("{}", table(stats, base_stats));
        for n in notes {
            println!("  note: {n}");
        }
        lines.push(history_line(&run_id, &date, &commit, dirty, tier, w.name, a, stats, notes, &state, &machine));
    }
    println!("\n  machine after: {}", state_line(&after));
    // The results for `perf --ab` (written whatever `--no-history` says).
    if let Some(path) = &a.json_out {
        let text: String = lines.iter().map(|l| format!("{l}\n")).collect();
        std::fs::write(path, text).map_err(|e| format!("--json-out {path}: {e}"))?;
    }
    if a.history {
        crate::timing::append(&store.history(), &lines);
        println!("  history: {} (run {run_id})", store.history().display());
    } else {
        println!("  not recorded (--no-history)");
    }
    let _ = std::fs::remove_dir_all(&ctx.run_dir);
    Ok(ok)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(s: &[&str]) -> Vec<String> {
        s.iter().map(|x| x.to_string()).collect()
    }

    #[test]
    fn perf_help_lists_the_workloads_and_metrics() {
        let h = help();
        for w in WORKLOADS {
            assert!(h.contains(w.name), "{}", w.name);
        }
        for name in ["seq-4k", "fx-1080", "audio-dyn", "captions-2h", "underruns", "av_p99_ms", "export_audioMix_pct", "--compare"] {
            assert!(h.contains(name), "{name}");
        }
        assert!(parse_args(&args(&["--help"])).is_ok_and(|a| a.help));
    }

    #[test]
    fn arguments_parse_and_bad_ones_are_refused() {
        let a = parse_args(&args(&[
            "--only",
            "seq-4k,audio-dyn",
            "--seconds",
            "4",
            "--runs",
            "2",
            "--gpu",
            "--no-export",
            "--compare",
            "last",
            "--export-seconds",
            "2",
            "--no-history",
        ]))
        .unwrap();
        assert_eq!(a.only, vec!["seq-4k", "audio-dyn"]);
        assert_eq!((a.seconds, a.runs, a.gpu, a.export, a.compare.as_deref()), (4.0, 2, true, false, Some("last")));
        assert_eq!((a.export_seconds, a.history), (2.0, false));
        let d = parse_args(&[]).unwrap();
        assert_eq!((d.seconds, d.runs, d.gpu, d.export), (DEFAULT_SECONDS, DEFAULT_RUNS, false, true));
        assert!(d.prefill && !parse_args(&args(&["--no-prefill"])).unwrap().prefill);
        assert!(parse_args(&args(&["--only", "nope"])).is_err());
        assert!(parse_args(&args(&["--seconds", "0"])).is_err());
        assert!(parse_args(&args(&["--runs"])).is_err());
        assert!(parse_args(&args(&["--bogus"])).is_err());
    }

    #[test]
    fn ab_needs_both_builds_a_pair_count_in_range_and_no_compare() {
        let a = parse_args(&args(&["--ab", "old.exe", "new.exe", "--pairs", "7", "--wait-idle", "0", "--only", "seq-4k"])).unwrap();
        assert_eq!((a.ab, a.pairs, a.wait_idle_min), (Some(("old.exe".into(), "new.exe".into())), 7, 0));
        assert_eq!(parse_args(&args(&["--ab", "o", "n"])).unwrap().pairs, 5);
        assert!(parse_args(&args(&["--ab", "old.exe"])).is_err(), "both paths");
        assert!(parse_args(&args(&["--ab"])).is_err());
        assert!(parse_args(&args(&["--ab", "o", "n", "--pairs", "1"])).is_err());
        assert!(parse_args(&args(&["--ab", "o", "n", "--pairs", "21"])).is_err());
        assert!(parse_args(&args(&["--ab", "o", "n", "--compare", "last"])).is_err());
        assert!(parse_args(&args(&["--ab", "o", "n", "--runs", "2"])).is_err());
        assert!(parse_args(&args(&["--ab", "o", "n", "--json-out", "x"])).is_err());
        assert!(parse_args(&args(&["--ab", "o", "n", "--ui-check"])).is_err());
        assert!(parse_args(&args(&["--ui-check"])).unwrap().ui_check && help().contains("--ui-check"));
        assert!(parse_args(&args(&["--pairs", "3"])).is_err(), "--pairs only with --ab");
        assert_eq!(parse_args(&args(&["--json-out", "r.jsonl"])).unwrap().json_out.as_deref(), Some("r.jsonl"));
        assert!(help().contains("--ab OLD.exe NEW.exe") && help().contains("--json-out"));
    }

    /// `--lowend 8|16` parses, is refused with `--ab` and for other sizes, and only a
    /// low-end run's history line says so (with its own tier, so `--compare last` never mixes them).
    #[test]
    fn lowend_is_tagged_and_never_mixes_with_the_normal_runs() {
        assert_eq!(parse_args(&args(&[])).unwrap().lowend, None);
        assert_eq!(parse_args(&args(&["--lowend", "16", "--only", "seq-4k"])).unwrap().lowend, Some(16));
        assert_eq!(parse_args(&args(&["--lowend=8"])).map(|a| a.lowend), Err("unknown argument `--lowend=8`".to_string()));
        for bad in [&["--lowend", "12"][..], &["--lowend"], &["--lowend", "x"], &["--lowend", "8", "--ab", "o", "n"]] {
            assert!(parse_args(&args(bad)).is_err(), "{bad:?}");
        }
        assert!(help().contains("--lowend 8|16") && USAGE.contains("--lowend"));
        let (normal, low) = (parse_args(&args(&[])).unwrap(), parse_args(&args(&["--lowend", "16"])).unwrap());
        let stats = BTreeMap::from([("underruns".to_string(), Stat { values: vec![Some(0.0)] })]);
        let line = |a: &Args, id: &str| {
            let tier = lowend::tier("perf-cpu", a.lowend);
            history_line(id, "2026-11-08 12:00 UTC", "abc1234", false, &tier, "seq-4k", a, &stats, &[], &json!({}), &json!({}))
        };
        let (n, l) = (line(&normal, "1"), line(&low, "2"));
        assert!(n.get("lowend").is_none() && n["tier"] == "perf-cpu", "a normal line is as it was");
        assert!(l["lowend"] == 16 && l["tier"] == "perf-cpu-lowend16");
        let text = format!("{n}\n{l}\n");
        let runs = parse_runs(&text);
        assert_eq!(find_run(&runs, "last", "perf-cpu").map(|r| r.run.as_str()), Some("1"));
        assert_eq!(find_run(&runs, "last", &lowend::tier("perf-cpu", Some(16))).map(|r| r.run.as_str()), Some("2"));
    }

    #[test]
    fn a_history_line_round_trips_and_timing_log_skips_it() {
        let stats = BTreeMap::from([
            ("underruns".to_string(), Stat { values: vec![Some(0.0), Some(2.0), Some(1.0)] }),
            ("sharp_after_res_full_ms".to_string(), Stat { values: vec![Some(120.5), None, Some(130.0)] }),
        ]);
        let a = parse_args(&[]).unwrap();
        let state = json!({"before": {"busy": false}});
        let l1 =
            history_line("20261022-120000-1", "2026-10-22 12:00 UTC", "abc1234", false, "perf-cpu", "seq-4k", &a, &stats, &["n".into()], &state, &json!({}));
        let l2 = history_line("20261022-130000-2", "2026-10-22 13:00 UTC", "def5678", true, "perf-cpu", "seq-4k", &a, &stats, &[], &state, &json!({}));
        let l3 =
            history_line("20261022-130000-2", "2026-10-22 13:00 UTC", "def5678", true, "perf-cpu", "fx-1080", &a, &BTreeMap::new(), &[], &state, &json!({}));
        let gpu = history_line("20261022-140000-3", "2026-10-22 14:00 UTC", "def5678", true, "perf-gpu", "seq-4k", &a, &stats, &[], &state, &json!({}));
        // A timing line in between.
        let timing = json!({"run": "x", "tier": "cpu", "workflow": "w", "stage": "s", "kind": "load", "value": 1.0, "result": "PASS"});
        let text = [l1, timing, l2, l3, gpu].iter().map(|v| v.to_string()).collect::<Vec<_>>().join("\n");
        let runs = parse_runs(&text);
        assert_eq!(runs.len(), 3);
        assert_eq!(runs[0].workloads["seq-4k"], stats, "values round-trip, a missing one stays missing");
        assert_eq!(runs[1].workloads.len(), 2);
        assert_eq!(find_run(&runs, "last", "perf-cpu").map(|r| r.run.as_str()), Some("20261022-130000-2"));
        assert_eq!(find_run(&runs, "last", "perf-gpu").map(|r| r.commit.as_str()), Some("def5678"));
        assert_eq!(find_run(&runs, "20261022-120000-1", "perf-gpu").map(|r| r.tier.as_str()), Some("perf-cpu"));
        assert!(find_run(&runs, "nope", "perf-cpu").is_none());
        // The parser reads the timing line and skips the perf lines.
        let entries = crate::timing::parse_history(&text);
        assert_eq!(entries.len(), 1, "{entries:?}");
        // The table shows the median, the spread, the base and the missing run.
        let t = table(&stats, Some(&runs[0].workloads["seq-4k"]));
        assert!(t.contains("underruns") && t.contains("0..2 (2)") && t.contains("~noise") && t.contains("never"), "{t}");
    }

    /// `--default-limits` (with `--gpu` only) marks the history line's model only
    /// when set (older lines compare as before), `--compare` names it, and `--ab` passes it on.
    #[test]
    fn default_limits_is_a_gpu_switch_marked_in_the_harness_model() {
        assert!(!parse_args(&[]).unwrap().default_limits);
        assert!(parse_args(&args(&["--default-limits"])).is_err(), "only with --gpu");
        let a = parse_args(&args(&["--gpu", "--default-limits"])).unwrap();
        assert!(a.default_limits && help().contains("--default-limits"));
        let plain = parse_args(&args(&["--gpu"])).unwrap();
        assert!(harness_model(&plain, "perf-gpu").get("defaultLimits").is_none());
        let small = harness_model(&a, "perf-gpu");
        assert_eq!(small["defaultLimits"], json!(true));
        assert!(model_change(&harness_model(&plain, "perf-gpu"), &small).is_some_and(|c| c.contains("defaultLimits")));
        assert_eq!(model_change(&harness_model(&plain, "perf-gpu"), &harness_model(&plain, "perf-gpu")), None);
        let ab = parse_args(&args(&["--ab", "o.exe", "n.exe", "--gpu", "--default-limits"])).unwrap();
        assert!(ab::child_args(&ab).iter().any(|x| x == "--default-limits"));
        assert!(!ab::child_args(&plain).iter().any(|x| x == "--default-limits"));
    }

    /// `--export-nvenc` marks the history line's model (only when set), so
    /// `--compare` says an NVENC export isn't like for like with a software one; `--ab` passes it.
    #[test]
    fn export_nvenc_is_marked_in_the_harness_model() {
        let plain = parse_args(&[]).unwrap();
        let nv = parse_args(&args(&["--export-nvenc"])).unwrap();
        assert!(nv.export_nvenc && help().contains("--export-nvenc"));
        assert!(harness_model(&plain, "perf-cpu").get("exportNvenc").is_none(), "older lines compare as before");
        assert_eq!(harness_model(&nv, "perf-cpu")["exportNvenc"], json!(true));
        let change = model_change(&harness_model(&plain, "perf-cpu"), &harness_model(&nv, "perf-cpu"));
        assert!(change.is_some_and(|c| c.contains("exportNvenc")), "--compare names the encoder change");
        let ab = parse_args(&args(&["--ab", "o.exe", "n.exe", "--export-nvenc"])).unwrap();
        assert!(ab::child_args(&ab).iter().any(|x| x == "--export-nvenc"));
    }

    /// The harness switches parse, the history marks the model (a line in earlier versions
    /// reads as v1) and `--compare` names what changed; a 1-run side flags no delta.
    #[test]
    fn the_history_marks_the_harness_model_and_a_one_run_side_flags_nothing() {
        let d = parse_args(&[]).unwrap();
        assert!(d.submit && d.warm && (d.display_hz - 60.0).abs() < 1e-9, "the defaults");
        let a = parse_args(&args(&["--no-submit", "--no-warm", "--display-hz", "144"])).unwrap();
        assert!(!a.submit && !a.warm && (a.display_hz - 144.0).abs() < 1e-9);
        assert!(parse_args(&args(&["--display-hz", "5"])).is_err());
        assert!(help().contains("--no-submit") && help().contains("--no-warm") && help().contains("--display-hz"));
        // The submit is a --gpu model only.
        let gpu = harness_model(&d, "perf-gpu");
        assert_eq!(gpu["version"], json!(HARNESS_VERSION));
        assert_eq!(gpu["submit"], json!(sim::submit_probe()));
        assert_eq!(harness_model(&d, "perf-cpu")["submit"], json!(false));
        let stats = BTreeMap::from([("underruns".to_string(), Stat { values: vec![Some(0.0), Some(2.0), Some(1.0)] })]);
        let state = json!({});
        let mut old = history_line("r1", "d", "c", false, "perf-cpu", "seq-4k", &d, &stats, &[], &state, &json!({}));
        if let Some(o) = old.as_object_mut() {
            o.remove("harness");
        }
        let new = history_line("r2", "d", "c", false, "perf-cpu", "seq-4k", &d, &stats, &[], &state, &json!({}));
        let runs = parse_runs(&format!("{old}\n{new}"));
        assert_eq!(runs[0].harness["version"], json!(1), "a line before 2020");
        let c = model_change(&runs[0].harness, &runs[1].harness);
        assert!(c.as_deref().is_some_and(|c| c.contains("version 1 -> 2") && !c.contains("warm")), "{c:?}");
        assert_eq!(model_change(&runs[1].harness, &harness_model(&d, "perf-cpu")), None);
        assert!(model_change(&runs[1].harness, &harness_model(&a, "perf-cpu")).is_some_and(|c| c.contains("warm") && c.contains("displayHz")));
        // One repetition: the delta is shown, marked, never flagged as a change.
        let one = BTreeMap::from([("underruns".to_string(), Stat { values: vec![Some(9.0)] })]);
        let t = table(&one, Some(&stats));
        assert!(t.contains("+8") && t.contains("~1 run") && !t.contains("~noise"), "{t}");
    }

    #[test]
    fn the_state_line_reads_a_busy_machine() {
        let v = json!({"cpuLoadPct": 35.0, "gpuUtilMaxPct": 4.0, "vramUsedMiB": 1200.0, "gpuComputeApps": [], "processes": {"rustc.exe": 3, "cargo.exe": 0}, "busy": true});
        let l = state_line(&v);
        assert!(l.starts_with("BUSY") && l.contains("CPU 35%") && l.contains("rustc.exe×3") && !l.contains("cargo"), "{l}");
    }
}
