//! Hollistic: `effectcraft-regress export-memory`: the process's peak memory while the real app
//! exports a synthetic 1080p (or `--res 1440`) sequence, the way a user's export runs.
//!
//! The app runs headless in the perf harness ([`super::sim`]) on a session built from commands: the
//! perf harness's generated H.264 take (value noise, speech-like AAC; no user media) in an
//! Edit-view sequence, optionally under `fx-1080`'s heavy looks (`--fx`) or stabilized by the
//! clip menu's one-click Stabilize (`--warp`: `track.warpStabilizer {"wait": true}`, Warp
//! Stabilizer with Position, Scale, Rotation, analysed before playing). It plays for `--play`
//! seconds, then leaves Cache Frames When Idle on at Resolution Full over the work area for `--idle`
//! seconds (default 30), so the RAM preview, layer and footage caches hold what an editing session
//! holds, then exports through the Render Queue (`renderQueue.add` + `renderQueue.render`, in the
//! background) while the harness keeps stepping the UI, as the desktop app does. The memory
//! pressure watcher is installed with the desktop host's reader (`sysinfo`), so its self-trim and
//! levels act as in the app.
//!
//! A sampler thread reads this process's working set and private bytes (commit) every
//! [`SAMPLE_MS`] ms, and with `--gpu` the GPU compositor's device memory (wgpu's allocator,
//! `GpuContext::allocated_bytes`) and the part of it holding uploaded layer and footage textures;
//! the report gives the peaks of each phase (play, export), the budgets in force, the playback's
//! shown frame rate and dropped frames, and the compositor's uploads and readbacks in each phase. `--lowend 16` (or 8) runs it as the 6-core / 12-thread PC with that much RAM
//! (`EFFECTCRAFT_EMULATE`, injected readings as `perf --lowend`).
//!
//! ```text
//! effectcraft-regress export-memory [--lowend 8|16] [--res 1080|1440] [--play S] [--export-seconds S] [--idle S] [--fx] [--warp] [--gpu] [--dir DIR] [--json]
//! ```

use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use effectcraft_engine::project::ItemId;
use serde_json::{Value, json};

use super::sim;
use super::workloads::{self, Built, Ctx};

pub const USAGE: &str = "usage: effectcraft-regress export-memory [--lowend 8|16] [--res 1080|1440] [--play SECONDS] [--export-seconds SECONDS] [--idle SECONDS] [--fx] [--warp] [--gpu] [--dir DIR] [--json]";

/// How often the sampler reads the process's memory (ms).
pub const SAMPLE_MS: u64 = 25;

const MIB: u64 = 1 << 20;

#[derive(Clone, Debug, PartialEq)]
pub struct Args {
    pub lowend: Option<u32>,
    pub play: f64,
    pub export_seconds: f64,
    pub fx: bool,
    /// Stabilize the clip first (the clip menu's one-click Stabilize, analysed before playing).
    pub warp: bool,
    /// The take's height: 1080 (1920 × 1080) or 1440 (2560 × 1440).
    pub res: u32,
    /// Seconds of Cache Frames When Idle at Resolution Full over the work area before the export.
    pub idle: f64,
    /// The GPU compositor (and NVDEC) as `perf --gpu`.
    pub gpu: bool,
    pub dir: Option<PathBuf>,
    pub json: bool,
}

pub fn parse_args(args: &[String]) -> Result<Args, String> {
    let mut a = Args {
        lowend: None,
        play: 8.0,
        export_seconds: workloads::TAKE_SECONDS - 1.0,
        fx: false,
        warp: false,
        res: 1080,
        idle: 30.0,
        gpu: false,
        dir: None,
        json: false,
    };
    let mut it = args.iter();
    while let Some(x) = it.next() {
        let mut value = |what: &str| it.next().cloned().ok_or_else(|| format!("{x}: {what}"));
        match x.as_str() {
            "--lowend" => a.lowend = Some(value("8 or 16")?.parse::<u32>().ok().filter(|n| super::lowend::valid_ram(*n)).ok_or("--lowend: 8 or 16")?),
            "--play" => a.play = value("seconds")?.parse::<f64>().ok().filter(|s| (0.0..=60.0).contains(s)).ok_or("--play: 0 to 60")?,
            "--export-seconds" => {
                a.export_seconds =
                    value("seconds")?.parse::<f64>().ok().filter(|s| (0.5..=workloads::TAKE_SECONDS).contains(s)).ok_or("--export-seconds: 0.5 to 20")?
            }
            "--fx" => a.fx = true,
            "--warp" => a.warp = true,
            "--res" => a.res = value("1080 or 1440")?.parse::<u32>().ok().filter(|r| [1080, 1440].contains(r)).ok_or("--res: 1080 or 1440")?,
            "--gpu" => a.gpu = true,
            "--idle" => a.idle = value("seconds")?.parse::<f64>().ok().filter(|s| (0.0..=600.0).contains(s)).ok_or("--idle: 0 to 600")?,
            "--dir" => a.dir = Some(PathBuf::from(value("a folder")?)),
            "--json" => a.json = true,
            other => return Err(format!("unknown argument `{other}`")),
        }
    }
    Ok(a)
}

/// The peaks of one phase (bytes).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Peak {
    pub working_set: u64,
    pub private: u64,
    /// The GPU compositor's device memory (wgpu's allocator; 0 without `--gpu` or on a backend
    /// that doesn't report it).
    pub gpu: u64,
    /// Of which uploaded layer textures (CPU-rendered layers the compositor keeps).
    pub gpu_uploads: u64,
}

impl Peak {
    /// The larger of each.
    pub fn max(self, o: Peak) -> Peak {
        Peak {
            working_set: self.working_set.max(o.working_set),
            private: self.private.max(o.private),
            gpu: self.gpu.max(o.gpu),
            gpu_uploads: self.gpu_uploads.max(o.gpu_uploads),
        }
    }
}

/// Reads this process's memory on a thread of its own; [`Sampler::phase`] starts a new phase and
/// returns the peaks of the one before.
struct Sampler {
    /// The GPU compositor once the app has built it ([`Sampler::watch_gpu`]).
    gpu: Arc<Mutex<Option<effectcraft_gpu::Gpu>>>,
    peak: Arc<Mutex<Peak>>,
    last: Arc<Mutex<Peak>>,
    stop: Arc<AtomicBool>,
    samples: Arc<AtomicUsize>,
    thread: Option<std::thread::JoinHandle<()>>,
}

fn read_own(system: &mut sysinfo::System, pid: sysinfo::Pid) -> Option<Peak> {
    use sysinfo::{ProcessRefreshKind, ProcessesToUpdate};
    system.refresh_processes_specifics(ProcessesToUpdate::Some(&[pid]), false, ProcessRefreshKind::nothing().with_memory());
    // Windows: a process's virtual memory in `sysinfo` is its private bytes (commit).
    system.process(pid).map(|p| Peak { working_set: p.memory(), private: p.virtual_memory(), gpu: 0, gpu_uploads: 0 })
}

impl Sampler {
    fn start() -> Result<Sampler, String> {
        let (peak, last) = (Arc::new(Mutex::new(Peak::default())), Arc::new(Mutex::new(Peak::default())));
        let stop = Arc::new(AtomicBool::new(false));
        let samples = Arc::new(AtomicUsize::new(0));
        let gpu: Arc<Mutex<Option<effectcraft_gpu::Gpu>>> = Arc::new(Mutex::new(None));
        let (p, l, s, n, gp) = (peak.clone(), last.clone(), stop.clone(), samples.clone(), gpu.clone());
        let thread = std::thread::Builder::new()
            .name("export-memory-sampler".into())
            .spawn(move || {
                let pid = sysinfo::Pid::from_u32(std::process::id());
                let mut system = sysinfo::System::new();
                while !s.load(Ordering::Relaxed) {
                    if let Some(mut r) = read_own(&mut system, pid) {
                        if let Some(g) = gp.lock().unwrap_or_else(PoisonError::into_inner).as_ref() {
                            r.gpu = g.context().allocated_bytes();
                            r.gpu_uploads = g.context().upload_cache_bytes() as u64;
                        }
                        let mut g = p.lock().unwrap_or_else(PoisonError::into_inner);
                        *g = g.max(r);
                        *l.lock().unwrap_or_else(PoisonError::into_inner) = r;
                        n.fetch_add(1, Ordering::Relaxed);
                    }
                    std::thread::sleep(Duration::from_millis(SAMPLE_MS));
                }
            })
            .map_err(|e| format!("sampler thread: {e}"))?;
        Ok(Sampler { gpu, peak, last, stop, samples, thread: Some(thread) })
    }

    /// Sample this GPU compositor's memory from now on.
    fn watch_gpu(&self, g: effectcraft_gpu::Gpu) {
        *self.gpu.lock().unwrap_or_else(PoisonError::into_inner) = Some(g);
    }

    /// The peaks since the last call (a new phase starts at the current reading).
    fn phase(&self) -> Peak {
        let now = *self.last.lock().unwrap_or_else(PoisonError::into_inner);
        std::mem::replace(&mut *self.peak.lock().unwrap_or_else(PoisonError::into_inner), now)
    }

    fn now(&self) -> Peak {
        *self.last.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl Drop for Sampler {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

/// The memory-pressure watcher's reader as the desktop host installs it
/// (`apps/effectcraft/src/memory_pressure.rs`), without the crash reporter.
fn install_pressure_reader() {
    use effectcraft_engine::pressure::Reading;
    use sysinfo::{MemoryRefreshKind, Pid, ProcessRefreshKind, ProcessesToUpdate, System};
    let pid = Pid::from_u32(std::process::id());
    let system = Mutex::new(System::new());
    let reader = move || {
        let mut s = system.lock().unwrap_or_else(PoisonError::into_inner);
        s.refresh_memory_specifics(MemoryRefreshKind::nothing().with_ram().with_swap());
        s.refresh_processes_specifics(ProcessesToUpdate::Some(&[pid]), false, ProcessRefreshKind::nothing().with_memory());
        let total = s.total_memory();
        let windows = cfg!(windows);
        (total > 0).then(|| Reading {
            total,
            available: s.available_memory(),
            commit_free: (windows && s.total_swap() > 0).then(|| s.free_swap()),
            own_private: s.process(pid).filter(|_| windows).map(|p| p.virtual_memory()),
        })
    };
    effectcraft_engine::pressure::set_hooks(reader, None);
}

/// The take (`--res` lines high) in an Edit-view sequence (with `--fx`: under `fx-1080`'s looks;
/// with `--warp`: stabilized by the one-click Stabilize, its analysis finished).
fn build(ctx: &Ctx, a: &Args) -> Result<Built, String> {
    use workloads::{ex, id, open, path_str, session, take};
    let (w, h) = if a.res == 1440 { (2560, 1440) } else { (1920, 1080) };
    let movie = take(&ctx.media, w, h)?;
    let mut s = session(ctx)?;
    let item = id(&ex(&mut s, "file.import", json!({"paths": [path_str(&movie)]}))?, "/items/0")?;
    let seq = id(&ex(&mut s, "sequence.fromFootage", json!({"item": item}))?, "/comp")?;
    if a.fx {
        let layers: Vec<u64> = s.project.comp(ItemId(seq)).map(|c| c.layers.iter().map(|l| l.id.0).collect()).unwrap_or_default();
        for look in workloads::FX_LOOKS {
            ex(&mut s, "effect.applyWithLook", json!({"comp": seq, "layers": layers, "look": crate::sig_looks::look(look)}))?;
        }
    }
    open(&mut s, seq)?;
    if a.warp {
        let clip =
            s.project.comp(ItemId(seq)).and_then(|c| c.layers.iter().find(|l| l.has_video()).map(|l| l.id)).ok_or("--warp: the sequence has no video clip")?;
        s.state.selected_layers = vec![clip];
        let t0 = std::time::Instant::now();
        let r = ex(&mut s, "track.warpStabilizer", json!({"comp": seq, "layer": clip.0, "wait": true}))?;
        eprintln!("export-memory: stabilized in {:.1} s ({} frames, {})", t0.elapsed().as_secs_f64(), r["frames"], r["method"]);
        if s.is_warp_analyzing() {
            return Err(format!("--warp: the analysis didn't finish: {r}"));
        }
    }
    Ok(Built { session: s, comp: ItemId(seq), seconds: workloads::TAKE_SECONDS - 1.0, edit: None, cold: None })
}

fn mb(b: u64) -> u64 {
    b / MIB
}

/// One measured run; the report as JSON.
fn measure(a: &Args) -> Result<Value, String> {
    effectcraft_engine::sysinfo::log_emulation();
    let dir = a.dir.clone().unwrap_or_else(|| std::env::temp_dir().join("effectcraft-export-memory"));
    let run_dir = dir.join(format!("run-{}", std::process::id()));
    std::fs::create_dir_all(&run_dir).map_err(|e| format!("{}: {e}", run_dir.display()))?;
    if a.gpu && super::app_running() {
        return Err("--gpu: close Hollistic first (it shares the GPU)".into());
    }
    let adapter = if a.gpu { Some(sim::gpu_adapter()?) } else { None };
    let ctx = Ctx { media: dir.join("media"), run_dir: run_dir.clone(), gpu: a.gpu };
    let built = build(&ctx, a)?;
    install_pressure_reader();
    let sampler = Sampler::start()?;
    let clock = sim::Clock::start();
    let log = Arc::new(Mutex::new(sim::DeviceLog::default()));
    let comp = built.comp;
    let mut h = sim::harness(built.session, adapter.clone(), log.clone(), clock);
    if a.gpu {
        // The app builds its compositor on a worker after the first frames.
        let until = clock.now() + 60.0;
        while h.state().gpu_compositor().is_none() && clock.now() < until {
            let due = clock.now() + sim::vsync();
            sim::step(&mut h, clock);
            clock.wait_until(due);
        }
        sampler.watch_gpu(h.state().gpu_compositor().ok_or("--gpu: the app built no GPU compositor within 60 s")?);
    }
    let start = sampler.phase();
    let transfers0 = transfers(h.state());
    let mut playback = Value::Null;
    if a.play > 0.0 {
        let p = sim::play(&mut h, clock, &log, comp, a.play.min(built.seconds), vec![])?;
        let m = p.trace.metrics();
        playback = json!({"shownFps": m.get("shown_fps").copied().flatten(), "droppedFrames": m.get("dropped_frames").copied().flatten()});
    } else {
        sim::settle(&mut h, clock, comp, 180.0)?;
    }
    let transfers_play = transfers(h.state());
    // A few UI seconds with the preview stopped: the memory readings and the pressure ticks land.
    step_for(&mut h, clock, 3.0);
    // Cache Frames When Idle at Full over the clip, as an editing session leaves the RAM preview.
    if a.idle > 0.0 {
        let s = &mut h.state_mut().session;
        workloads::ex(s, "comp.workArea", json!({"start": 0.0, "end": built.seconds}))?;
        workloads::ex(s, "view.res.full", json!({}))?;
        s.prefs.previews.cache_frames_when_idle = true;
        h.state_mut().ui.cache_when_idle = true;
        step_for(&mut h, clock, a.idle);
    }
    let before = sampler.now();
    let played = sampler.phase();
    let budgets_before = budgets(h.state());
    let transfers_export0 = transfers(h.state());
    let out = run_dir.join("export.mp4");
    let s = &mut h.state_mut().session;
    workloads::ex(
        s,
        "renderQueue.add",
        json!({"comp": comp.0, "format": "h264", "encoder": "software", "output": workloads::path_str(&out),
               "timeSpan": "custom", "start": 0.0, "end": a.export_seconds}),
    )?;
    workloads::ex(s, "renderQueue.render", json!({"wait": false}))?;
    let t0 = clock.now();
    let mut budgets_during = Value::Null;
    while h.state().session.is_rendering() {
        let due = clock.now() + sim::vsync();
        sim::step(&mut h, clock);
        // The budgets once the export has started and the UI has applied them (two seconds in).
        if budgets_during.is_null() && clock.now() - t0 > 2.0 {
            budgets_during = budgets(h.state());
        }
        clock.wait_until(due);
        if clock.now() - t0 > 1800.0 {
            return Err("the export didn't finish within 30 minutes".into());
        }
    }
    let export_s = clock.now() - t0;
    let exported = sampler.phase();
    let transfers_export = transfers(h.state());
    step_for(&mut h, clock, 3.0);
    let budgets_after = budgets(h.state());
    let status = h.state().session.project.render_queue.last().map(|i| format!("{:?}", i.status)).unwrap_or_default();
    // The export's notes (which compositor rendered it, and why) as `renderQueue.list` gives them.
    let notes = workloads::ex(&mut h.state_mut().session, "renderQueue.list", json!({}))
        .ok()
        .and_then(|v| v.get("items").and_then(Value::as_array).and_then(|a| a.last()).and_then(|i| i.get("notes")).cloned())
        .unwrap_or(Value::Null);
    let samples = sampler.samples.load(Ordering::Relaxed);
    drop(sampler);
    drop(h);
    let _ = std::fs::remove_dir_all(&run_dir);
    let peak = |p: Peak| json!({"workingSetMb": mb(p.working_set), "privateMb": mb(p.private), "gpuMb": mb(p.gpu), "gpuUploadsMb": mb(p.gpu_uploads)});
    Ok(json!({
        "emulate": std::env::var(effectcraft_ml_protocol::emulate::VAR).ok(),
        "fx": a.fx,
        "warp": a.warp,
        "res": a.res,
        "gpu": adapter,
        "playSeconds": a.play,
        "idleSeconds": a.idle,
        "exportSeconds": a.export_seconds,
        "exportWallSeconds": (export_s * 10.0).round() / 10.0,
        "status": status,
        "exportNotes": notes,
        "playback": playback,
        "gpuTransfersPlay": transfer_delta(transfers0, transfers_play),
        "gpuTransfersExport": transfer_delta(transfers_export0, transfers_export),
        "atStart": peak(start),
        "playPeak": peak(played),
        "beforeExport": peak(before),
        "exportPeak": peak(exported),
        "budgetsBefore": budgets_before,
        "budgetsDuringExport": budgets_during,
        "budgetsAfter": budgets_after,
        "samples": samples,
    }))
}

/// The app's GPU compositor's uploads and readbacks so far (`None` without one).
fn transfers(app: &effectcraft_ui_egui::EffectcraftApp) -> Option<effectcraft_gpu::TransferStats> {
    app.gpu_compositor().map(|g| g.context().transfer_stats())
}

/// The uploads and readbacks between two readings (counts and MB).
fn transfer_delta(a: Option<effectcraft_gpu::TransferStats>, b: Option<effectcraft_gpu::TransferStats>) -> Value {
    let (Some(a), Some(b)) = (a, b) else { return Value::Null };
    json!({
        "uploads": b.uploads.saturating_sub(a.uploads),
        "uploadMb": mb(b.upload_bytes.saturating_sub(a.upload_bytes)),
        "readbacks": b.readbacks.saturating_sub(a.readbacks),
        "readbackMb": mb(b.readback_bytes.saturating_sub(a.readback_bytes)),
    })
}

/// Step the UI at the fake vsync for `seconds`.
fn step_for(h: &mut egui_kittest::Harness<'static, effectcraft_ui_egui::EffectcraftApp>, clock: sim::Clock, seconds: f64) {
    let until = clock.now() + seconds;
    while clock.now() < until {
        let due = clock.now() + sim::vsync();
        sim::step(h, clock);
        clock.wait_until(due);
    }
}

/// The caches' budgets and what the RAM preview holds, and the in-flight frame budget (MB).
fn budgets(app: &effectcraft_ui_egui::EffectcraftApp) -> Value {
    let s = &app.session;
    let b = s.cache_budgets();
    let ledger = effectcraft_engine::render::frame_budget::global();
    let media = effectcraft_engine::render::footage_memory();
    json!({
        "footageHeldMb": media.map(|m| mb(m.cached as u64)),
        "decoderCacheMb": media.map(|m| mb(m.decoder_cache as u64)),
        "previewMb": mb(b.preview as u64),
        "previewHeldMb": mb(app.frames.held_bytes() as u64),
        "layerMb": mb(b.layer as u64),
        "layerHeldMb": mb(s.layer_cache.stats().bytes as u64),
        "footageMb": mb(b.media as u64),
        "framesMb": mb(ledger.limit()),
        "pressure": effectcraft_engine::pressure::level().name(),
        "selfTrim": effectcraft_engine::pressure::self_trim(),
    })
}

fn print(r: &Value) {
    let g = |p: &str| r.pointer(p).map_or_else(|| "-".to_string(), Value::to_string);
    println!(
        "export-memory: {} (fx: {}, warp: {}, idle caching {} s, GPU: {})",
        r["emulate"].as_str().map_or("this machine".to_string(), |e| format!("EFFECTCRAFT_EMULATE={e}")),
        r["fx"],
        r["warp"],
        r["idleSeconds"],
        r["gpu"]
    );
    println!("  played {} s, exported {} s of {}p in {} s: {}", g("/playSeconds"), g("/exportSeconds"), g("/res"), g("/exportWallSeconds"), g("/status"));
    for (name, key) in [("at start", "atStart"), ("play peak", "playPeak"), ("before export", "beforeExport"), ("export peak", "exportPeak")] {
        println!(
            "  {name:<14} working set {:>6} MB   private {:>6} MB   GPU {:>6} MB (uploads {:>5} MB)",
            g(&format!("/{key}/workingSetMb")),
            g(&format!("/{key}/privateMb")),
            g(&format!("/{key}/gpuMb")),
            g(&format!("/{key}/gpuUploadsMb"))
        );
    }
    for key in ["playback", "gpuTransfersPlay", "gpuTransfersExport", "budgetsBefore", "budgetsDuringExport", "budgetsAfter"] {
        println!("  {key}: {}", r[key]);
    }
}

pub fn export_memory_cmd(args: &[String]) -> ExitCode {
    let a = match parse_args(args) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("{e}\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    // As `perf --lowend`: this exe again with the emulation set (it is read once per process).
    if let Some(n) = a.lowend.filter(|_| std::env::var_os(super::lowend::CHILD_VAR).is_none()) {
        let run = || -> Result<ExitCode, String> {
            let exe = std::env::current_exe().map_err(|e| format!("current exe: {e}"))?;
            let mut cmd = std::process::Command::new(exe);
            cmd.arg("export-memory").args(args);
            for (k, v) in super::lowend::child_env(n) {
                cmd.env(k, v);
            }
            let status = cmd.status().map_err(|e| format!("starting the run: {e}"))?;
            Ok(if status.success() { ExitCode::SUCCESS } else { ExitCode::FAILURE })
        };
        return run().unwrap_or_else(|e| {
            eprintln!("export-memory: {e}");
            ExitCode::FAILURE
        });
    }
    match measure(&a) {
        Ok(r) => {
            if a.json {
                println!("{r}");
            } else {
                print(&r);
            }
            if r["status"].as_str().is_some_and(|s| s == "Done") { ExitCode::SUCCESS } else { ExitCode::FAILURE }
        }
        Err(e) => {
            eprintln!("export-memory: {e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arguments_parse_and_peaks_combine() {
        let a = parse_args(&["--lowend".into(), "16".into(), "--play".into(), "5".into(), "--fx".into()]).unwrap();
        assert_eq!((a.lowend, a.play, a.fx, a.warp, a.res), (Some(16), 5.0, true, false, 1080));
        let a = parse_args(&["--warp".into(), "--res".into(), "1440".into()]).unwrap();
        assert_eq!((a.warp, a.res), (true, 1440));
        assert!(parse_args(&["--res".into(), "720".into()]).is_err());
        assert!(parse_args(&["--lowend".into(), "12".into()]).is_err());
        assert!(parse_args(&["--nope".into()]).is_err());
        let p = Peak { working_set: 3, private: 9, gpu: 7, gpu_uploads: 0 }.max(Peak { working_set: 5, private: 1, gpu: 2, gpu_uploads: 4 });
        assert_eq!(p, Peak { working_set: 5, private: 9, gpu: 7, gpu_uploads: 4 });
    }
}
