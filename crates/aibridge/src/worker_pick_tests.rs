//! The worker choice: the decision table, and starts with the proc tests' fake child
//! standing in for each build.

use super::*;
use crate::proc::tests::{fake, wait_dead};
use effectcraft_ml_protocol::KernelProbe;
use effectcraft_ml_protocol::kernels::{ProbeKind, judge};
use serde_json::json;
use std::sync::Arc;

const BOTH: Exes = Exes { main: true, sm75: true };

fn k(cc: &str, arch: &str) -> GpuKernels {
    GpuKernels { compute_cap: Some(cc.into()), kernel_arch: Some(arch.into()), gpu_uuid: Some("GPU-1".into()), ..GpuKernels::default() }
}

fn switch(to: Worker, reject: bool) -> Verdict {
    Verdict::Switch { to, reject }
}

#[test]
fn the_kernels_fit_decides_the_worker() {
    use Worker::{Main, Sm75};
    // A Blackwell card (an RTX 5060 Ti): the main build fits.
    assert_eq!(pick(Main, &k("12.0", "sm_120a"), BOTH, &[]), Verdict::Keep);
    // A Turing card: sm_120a can't load there, the sm75 build can.
    assert_eq!(pick(Main, &k("7.5", "sm_120a"), BOTH, &[]), switch(Sm75, true));
    assert_eq!(pick(Main, &k("7.5", "sm_120a"), Exes { main: true, sm75: false }, &[]), Verdict::Keep, "no sm75 build: keep (CPU)");
    assert_eq!(pick(Main, &k("7.5", "sm_120a"), BOTH, &[Sm75]), Verdict::Keep, "sm75 already rejected");
    // A Pascal card: neither build fits; keep the main one (its message says why).
    assert_eq!(pick(Main, &k("6.1", "sm_120a"), BOTH, &[]), Verdict::Keep);
    // sm75 on the Blackwell card: back to the main build, unless it is missing or was rejected here.
    assert_eq!(pick(Sm75, &k("12.0", "sm_75"), BOTH, &[]), switch(Main, false));
    assert_eq!(pick(Sm75, &k("12.0", "sm_75"), Exes { main: false, sm75: true }, &[]), Verdict::Keep);
    assert_eq!(pick(Sm75, &k("8.6", "sm_75"), BOTH, &[Main]), Verdict::Keep);
    // sm75 on Turing: it is the one.
    assert_eq!(pick(Sm75, &k("7.5", "sm_75"), BOTH, &[]), Verdict::Keep);
    // sm75 on a card it can't fit: try the main build.
    assert_eq!(pick(Sm75, &k("6.1", "sm_75"), BOTH, &[]), switch(Main, true));
    // No card facts (a CPU build, no CUDA, an older worker): keep.
    assert_eq!(pick(Main, &GpuKernels::default(), BOTH, &[]), Verdict::Keep);
    assert_eq!(pick(Main, &GpuKernels { compute_cap: Some("7.5".into()), ..GpuKernels::default() }, BOTH, &[]), Verdict::Keep);
}

/// The self-test's error kind never moves the worker: a transient load failure on the card the
/// kernels fit keeps the main build; an old driver on Turing still switches.
#[test]
fn the_error_kind_only_words_the_message() {
    let mut transient = k("12.0", "sm_120a");
    transient.kernel_probe = Some(judge(Some(("corrupt JIT cache", Some(218))), Some((12, 0)), Some("sm_120a")));
    assert_eq!(transient.kernel_probe.as_ref().and_then(|p| p.kind), Some(ProbeKind::Arch));
    assert_eq!(pick(Worker::Main, &transient, BOTH, &[]), Verdict::Keep);
    let mut old_driver = k("7.5", "sm_120a");
    old_driver.kernel_probe = Some(KernelProbe::fail(ProbeKind::Driver, "update the NVIDIA driver"));
    assert_eq!(pick(Worker::Main, &old_driver, BOTH, &[]), switch(Worker::Sm75, true));
}

#[test]
fn the_sessions_choice_is_reused_until_the_card_changes() {
    let sm75 = Chosen { uuid: Some("GPU-1".into()), worker: Worker::Sm75 };
    assert_eq!(first(None, BOTH), Some(Worker::Main));
    assert_eq!(first(Some(&sm75), BOTH), Some(Worker::Sm75));
    assert_eq!(first(Some(&sm75), Exes { main: true, sm75: false }), Some(Worker::Main), "the chosen exe went");
    assert_eq!(first(None, Exes { main: false, sm75: true }), Some(Worker::Sm75));
    assert_eq!(first(None, Exes::default()), None);
    assert!(must_decide(None, BOTH));
    assert!(!must_decide(Some(&sm75), BOTH), "a choice made: no wait");
    assert!(!must_decide(None, Exes { main: true, sm75: false }), "nothing to choose: no wait (as before 3422)");
    assert!(still_holds(&sm75, &k("7.5", "sm_75")));
    assert!(still_holds(&sm75, &GpuKernels { gpu_uuid: Some("gpu-1".into()), ..GpuKernels::default() }));
    assert!(!still_holds(&sm75, &GpuKernels { gpu_uuid: Some("GPU-2".into()), ..GpuKernels::default() }), "a moved card");
    assert!(still_holds(&sm75, &GpuKernels::default()), "an older worker says nothing");
}

fn dir(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("ec-worker-pick-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// Fake exes in a folder, and a spawner that starts the proc tests' fake child as each build,
/// recording the builds started.
struct Rig {
    main: PathBuf,
    started: Arc<Mutex<Vec<(String, u32)>>>,
    /// How long each start takes before the fake worker runs (a slow `ready`).
    delay: Duration,
}

fn rig(name: &str, sm75: bool) -> Rig {
    let d = dir(name);
    let main = d.join(crate::worker::exe_file_name());
    std::fs::write(&main, b"").unwrap();
    if sm75 {
        std::fs::write(d.join(sm75_file_name()), b"").unwrap();
    }
    Rig { main, started: Arc::default(), delay: Duration::ZERO }
}

impl Rig {
    /// Each build on a card of compute capability `cc` named `uuid`: its `ready` carries what the
    /// real worker's self-test would say there.
    fn spawn(&self, cc: &'static str, uuid: &'static str) -> impl Fn(&Path) -> Result<JsonLinesProcess, String> + Send + Sync + 'static {
        let (started, delay) = (self.started.clone(), self.delay);
        move |path: &Path| {
            std::thread::sleep(delay);
            let is_sm75 = path.file_name().is_some_and(|n| n.to_string_lossy() == sm75_file_name());
            let arch = if is_sm75 { "sm_75" } else { "sm_120a" };
            let ccs = parse_compute_cap(cc);
            let fits = ccs.is_some_and(|c| kernel_arch_fits(c, arch));
            let probe = judge((!fits).then_some(("load failed", Some(218))), ccs, Some(arch));
            let mut ready = json!({"computeCap": cc, "kernelArch": arch, "gpuUuid": uuid, "gpuName": "Test GPU", "kernelProbe": probe});
            // The worker decides bf16 from the fit after a passing self-test.
            if let (true, Some(c)) = (fits, ccs) {
                ready["bf16"] = json!(effectcraft_ml_protocol::precision::bf16_fits(c, arch));
            }
            let n = lock(&started).len();
            let spec = fake("plain", &format!("pick-{uuid}-{n}")).env("EC_PROC_FAKE_READY", ready.to_string());
            let p = JsonLinesProcess::spawn(spec)?;
            lock(&started).push((if is_sm75 { "sm75" } else { "main" }.to_string(), p.pid()));
            Ok(p)
        }
    }

    fn builds(&self) -> Vec<String> {
        lock(&self.started).iter().map(|(b, _)| b.clone()).collect()
    }
}

#[test]
fn turing_starts_the_main_build_once_then_the_sm75_one_for_the_session() {
    let r = rig("turing", true);
    let picker = Picker::default();
    picker.enable(true);
    let p = picker.start(&r.main, &r.spawn("7.5", "GPU-T"), READY_WAIT).unwrap();
    assert_eq!(r.builds(), ["main", "sm75"]);
    let rejected = lock(&r.started)[0].1;
    assert!(wait_dead(rejected), "the rejected main worker is gone");
    assert_eq!(picker.chosen(), Some(Chosen { uuid: Some("GPU-T".into()), worker: Worker::Sm75 }));
    assert!(picker.running().is_some_and(|e| e.ends_with(sm75_file_name())));
    assert!(!picker.is_starting());
    assert_eq!(picker.notice(&p), None, "the sm75 build's kernels pass");
    drop(p);
    // The next start (an idle stop, a crash) goes straight to the sm75 build.
    let again = picker.start(&r.main, &r.spawn("7.5", "GPU-T"), READY_WAIT).unwrap();
    assert_eq!(r.builds(), ["main", "sm75", "sm75"]);
    drop(again);
    // A hello from another card forgets the choice.
    picker.recheck(&GpuKernels { gpu_uuid: Some("GPU-X".into()), ..GpuKernels::default() });
    assert_eq!(picker.chosen(), None);
}

#[test]
fn the_main_pc_starts_the_main_build_once() {
    let r = rig("main-pc", true);
    let picker = Picker::default();
    picker.enable(true);
    let p = picker.start(&r.main, &r.spawn("12.0", "GPU-M"), READY_WAIT).unwrap();
    assert_eq!(r.builds(), ["main"]);
    assert_eq!(picker.chosen(), Some(Chosen { uuid: Some("GPU-M".into()), worker: Worker::Main }));
    assert!(picker.running().is_some_and(|e| e == r.main));
    drop(p);
}

/// A moved card: the session's sm75 choice meets a 5060 Ti, which goes back to the main build.
#[test]
fn a_moved_card_is_chosen_for_again() {
    let r = rig("moved", true);
    let picker = Picker::default();
    picker.enable(true);
    drop(picker.start(&r.main, &r.spawn("7.5", "GPU-T"), READY_WAIT).unwrap());
    picker.recheck(&GpuKernels { gpu_uuid: Some("GPU-M".into()), ..GpuKernels::default() });
    drop(picker.start(&r.main, &r.spawn("12.0", "GPU-M"), READY_WAIT).unwrap());
    assert_eq!(r.builds(), ["main", "sm75", "main"]);
    assert_eq!(picker.chosen().map(|c| c.worker), Some(Worker::Main));
}

/// `EFFECTCRAFT_ML_WORKER` (the picker off) or no sm75 build: the located exe, no wait, no choice;
/// a CPU fallback is told to the first job only.
#[test]
fn without_a_choice_the_located_worker_runs_and_says_once_that_it_is_on_the_cpu() {
    for (name, enable, sm75) in [("off", false, true), ("alone", true, false)] {
        let r = rig(name, sm75);
        let picker = Picker::default();
        picker.enable(enable);
        let p = picker.start(&r.main, &r.spawn("7.5", "GPU-T"), READY_WAIT).unwrap();
        assert_eq!(r.builds(), ["main"], "{name}");
        assert_eq!(picker.chosen(), None, "{name}");
        p.wait_ready(Duration::from_secs(30)).unwrap();
        let n = picker.notice(&p);
        assert!(n.as_deref().is_some_and(|n| n.contains("run on the CPU") && n.contains("kernels not built for this GPU")), "{name}: {n:?}");
        assert_eq!(picker.notice(&p), None, "{name}: once per worker");
    }
}

/// Hollistic: a PC without NVIDIA's driver starts the build without CUDA when the package has it.
#[test]
fn a_pc_without_nvidia_starts_the_build_without_cuda() {
    let d = dir("cpu-build");
    let main = d.join(crate::worker::exe_file_name());
    std::fs::write(&main, b"x").unwrap();
    assert_eq!(cpu_instead(&main, false), None, "not in the package");
    let cpu = d.join(format!("{CPU_EXE_NAME}{}", std::env::consts::EXE_SUFFIX));
    std::fs::write(&cpu, b"x").unwrap();
    assert_eq!(cpu_instead(&main, false), Some(cpu));
    assert_eq!(cpu_instead(&main, true), None, "an NVIDIA PC keeps the CUDA builds");
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn the_located_exe_names_the_builds() {
    let r = rig("names", true);
    let sm75 = r.main.with_file_name(sm75_file_name());
    assert_eq!(exes_for(&r.main, true), (Some(r.main.clone()), Some(sm75.clone())));
    assert_eq!(exes_for(&r.main, false), (Some(r.main.clone()), None));
    assert_eq!(exes_for(&sm75, true), (None, Some(sm75.clone())), "only the sm75 build is installed");
    std::fs::remove_file(&sm75).unwrap();
    assert_eq!(exes_for(&r.main, true), (Some(r.main.clone()), None));
}

/// The status line warns when a CUDA build runs the models on the CPU because its kernels failed;
/// `--cpu` and a working GPU don't.
#[test]
fn a_cuda_build_on_the_cpu_warns_in_the_status_line() {
    use crate::worker::{WorkerState, WorkerStatus, cpu_fallback};
    use effectcraft_ml_protocol::HelloReply;
    let mut h = HelloReply { device: "cpu".into(), cuda_build: true, device_error: Some("NVIDIA GeForce RTX 2080 Ti: …".into()), ..HelloReply::default() };
    h.kernels.kernel_probe = Some(KernelProbe::fail(ProbeKind::Arch, "kernels not built for this GPU (compute 7.5; this worker has sm_120a)"));
    let st = WorkerStatus { state: WorkerState::Ready, hello: Some(h.clone()), ..WorkerStatus::default() };
    assert!(st.summary().contains("warning: the AI models run on the CPU (slow): kernels not built for this GPU"), "{}", st.summary());
    let forced = HelloReply { device_error: Some("--cpu".into()), kernels: GpuKernels::default(), ..h.clone() };
    assert_eq!(cpu_fallback(&forced), None, "--cpu is the user's choice");
    let gpu = HelloReply { device: "cuda:RTX 5060 Ti".into(), kernels: GpuKernels { kernel_probe: Some(KernelProbe::pass()), ..GpuKernels::default() }, ..h };
    assert_eq!(cpu_fallback(&gpu), None);
}

/// The UI thread's first request of a session (the choice not made yet) doesn't wait for the
/// workers' `ready`: it is sent from a thread of its own, the status says "starting" meanwhile,
/// and the job then runs on the chosen build.
#[test]
fn the_first_request_from_the_ui_thread_does_not_wait_for_the_choice() {
    use crate::worker::{WorkerState, tests::picking_host};
    use effectcraft_ml_protocol::{CheckParams, Command};
    use std::time::Instant;
    let mut r = rig("ui-thread", true);
    r.delay = Duration::from_millis(1500);
    // A real program as the main build, so the status's DLL check passes (the fake worker runs anyway).
    std::fs::remove_file(&r.main).unwrap();
    let me = std::env::current_exe().unwrap();
    if std::fs::hard_link(&me, &r.main).is_err() {
        std::fs::copy(&me, &r.main).unwrap();
    }
    let pick: Arc<Picker> = Arc::default();
    pick.enable(true);
    let (pk, main, spawn) = (pick.clone(), r.main.clone(), r.spawn("7.5", "GPU-T"));
    let host = picking_host(&dir("ui-thread-host"), r.main.clone(), pick.clone(), move || pk.start(&main, &spawn, READY_WAIT));
    let t = Instant::now();
    let mut job = host.submit(&Command::Check(CheckParams::default())).unwrap();
    assert!(t.elapsed() < Duration::from_millis(1000), "submit waited {:?} for the choice", t.elapsed());
    let (mut events, mut starting) = (vec![], false);
    let until = Instant::now() + Duration::from_secs(120);
    while !job.is_finished() && Instant::now() < until {
        starting |= host.status().state == WorkerState::Starting;
        events.extend(job.poll());
        std::thread::sleep(Duration::from_millis(20));
    }
    assert!(starting, "the status said \"starting\" while the build was chosen");
    assert!(events.iter().any(Event::is_final), "{events:?}");
    assert_eq!(r.builds(), ["main", "sm75"]);
    assert!(pick.running().is_some_and(|e| e.ends_with(sm75_file_name())));
    // The runtime report (system check, Check runtime) names the build that runs.
    let named = host.report().worker;
    assert!(named.as_ref().is_ok_and(|e| e.ends_with(sm75_file_name())), "{named:?}");
    // The choice is made: the next request goes straight to the running worker.
    let t = Instant::now();
    drop(host.submit(&Command::Check(CheckParams::default())).unwrap());
    assert!(t.elapsed() < Duration::from_millis(1000));
    assert_eq!(r.builds(), ["main", "sm75"]);
    host.stop();
}

// ---------------------------------------------------------------------------------------------
// Guard tests
// ---------------------------------------------------------------------------------------------

/// `r`'s main build made a real program, so the status's DLL check passes (the fake worker runs).
fn real_main(r: &Rig) {
    std::fs::remove_file(&r.main).unwrap();
    let me = std::env::current_exe().unwrap();
    if std::fs::hard_link(&me, &r.main).is_err() {
        std::fs::copy(&me, &r.main).unwrap();
    }
}

/// A newer card with an older install (no sm75 build): the main build starts without waiting for its
/// `ready`, as in earlier versions. With both builds and no choice yet the start waits, and a start that
/// fails clears "starting".
#[test]
fn the_main_build_alone_starts_without_waiting_for_ready() {
    use std::time::Instant;
    let alone = rig("alone-nowait", false);
    let picker = Picker::default();
    picker.enable(true);
    assert!(!picker.would_wait(&alone.main));
    let t = Instant::now();
    let p = picker.start(&alone.main, &|_: &Path| JsonLinesProcess::spawn(fake("mute", "pick-mute-alone")), Duration::from_secs(30)).unwrap();
    assert!(t.elapsed() < Duration::from_secs(10), "the start waited {:?}", t.elapsed());
    assert!(p.ready().is_none() && !picker.is_starting() && picker.chosen().is_none());
    drop(p);
    let both = rig("both-wait", true);
    assert!(picker.would_wait(&both.main));
    let t = Instant::now();
    let e = match picker.start(&both.main, &|_: &Path| JsonLinesProcess::spawn(fake("mute", "pick-mute-both")), Duration::from_millis(1500)) {
        Ok(_) => panic!("a worker that never said ready was kept"),
        Err(e) => e,
    };
    assert!(t.elapsed() >= Duration::from_millis(1500) && e.contains("did not start"), "{e} after {:?}", t.elapsed());
    assert!(!picker.is_starting(), "a failed start clears \"starting\"");
    assert_eq!(picker.chosen(), None);
}

/// The worker a switch rejects has exited before the other build starts (both on one card would
/// share its memory), even when it takes a while to quit.
#[test]
fn the_rejected_build_has_exited_before_the_other_starts() {
    use crate::proc::tests::alive;
    let r = rig("handoff", true);
    let picker = Picker::default();
    picker.enable(true);
    let first: Arc<Mutex<Option<u32>>> = Arc::default();
    let alive_then: Arc<Mutex<Option<bool>>> = Arc::default();
    let (f, a) = (first.clone(), alive_then.clone());
    let spawn = move |path: &Path| {
        let is_sm75 = path.file_name().is_some_and(|n| n.to_string_lossy() == sm75_file_name());
        if is_sm75 {
            *lock(&a) = Some(lock(&f).is_some_and(alive));
        }
        let arch = if is_sm75 { "sm_75" } else { "sm_120a" };
        let ready = json!({"computeCap": "7.5", "kernelArch": arch, "gpuUuid": "GPU-H"});
        let mut spec = fake("plain", if is_sm75 { "handoff-sm75" } else { "handoff-main" }).env("EC_PROC_FAKE_READY", ready.to_string());
        if !is_sm75 {
            spec = spec.env("EC_PROC_FAKE_QUIT_MS", "1500");
        }
        let p = JsonLinesProcess::spawn(spec)?;
        if !is_sm75 {
            *lock(&f) = Some(p.pid());
        }
        Ok(p)
    };
    let p = picker.start(&r.main, &spawn, READY_WAIT).unwrap();
    assert_eq!(*lock(&alive_then), Some(false), "the rejected main build still ran when the sm75 build started");
    assert_eq!(picker.chosen().map(|c| c.worker), Some(Worker::Sm75));
    drop(p);
}

/// A start that fails while the build is chosen: the UI thread's waiting job ends with the error and
/// the status leaves "starting".
#[test]
fn a_failed_choice_ends_the_waiting_job_and_the_starting_state() {
    use crate::worker::{WorkerState, tests::picking_host};
    use effectcraft_ml_protocol::{CheckParams, Command};
    use std::time::Instant;
    let r = rig("ui-fail", true);
    real_main(&r);
    let pick: Arc<Picker> = Arc::default();
    pick.enable(true);
    let (pk, main) = (pick.clone(), r.main.clone());
    let silent = |_: &Path| JsonLinesProcess::spawn(fake("mute", "pick-ui-fail"));
    let host = picking_host(&dir("ui-fail-host"), r.main.clone(), pick.clone(), move || pk.start(&main, &silent, Duration::from_millis(1500)));
    let mut job = host.submit(&Command::Check(CheckParams::default())).unwrap();
    let (mut events, mut starting) = (vec![], false);
    let until = Instant::now() + Duration::from_secs(60);
    while !job.is_finished() && Instant::now() < until {
        starting |= host.status().state == WorkerState::Starting;
        events.extend(job.poll());
        std::thread::sleep(Duration::from_millis(20));
    }
    assert!(starting, "\"starting\" while the build was chosen");
    assert!(matches!(events.last(), Some(Event::Error(e)) if e.error.contains("did not start")), "{events:?}");
    assert_ne!(host.status().state, WorkerState::Starting, "a failed start leaves \"starting\"");
}

/// Two requests from the UI thread before the choice is made: neither waits, both run, and the
/// builds are chosen once.
#[test]
fn two_quick_requests_share_one_choice() {
    use crate::worker::tests::picking_host;
    use effectcraft_ml_protocol::{CheckParams, Command};
    use std::time::Instant;
    let mut r = rig("ui-two", true);
    r.delay = Duration::from_millis(1000);
    real_main(&r);
    let pick: Arc<Picker> = Arc::default();
    pick.enable(true);
    let (pk, main, spawn) = (pick.clone(), r.main.clone(), r.spawn("7.5", "GPU-2"));
    let host = picking_host(&dir("ui-two-host"), r.main.clone(), pick.clone(), move || pk.start(&main, &spawn, READY_WAIT));
    let t = Instant::now();
    let mut jobs = [host.submit(&Command::Check(CheckParams::default())).unwrap(), host.submit(&Command::Check(CheckParams::default())).unwrap()];
    assert!(t.elapsed() < Duration::from_millis(1000), "the submits waited {:?}", t.elapsed());
    let mut finals = [false, false];
    let until = Instant::now() + Duration::from_secs(120);
    while !(finals[0] && finals[1]) && Instant::now() < until {
        for (job, fin) in jobs.iter_mut().zip(finals.iter_mut()) {
            *fin |= job.poll().iter().any(Event::is_final);
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    assert_eq!(finals, [true, true]);
    assert_eq!(r.builds(), ["main", "sm75"], "one choice for both requests");
    host.stop();
}

// ---------------------------------------------------------------------------------------------
// The transcript cache's read guess
// ---------------------------------------------------------------------------------------------

/// The precision word of the running worker's Whisper comes from that worker's own `ready`: f16
/// for the sm75 build on Turing, none for the main build on a newer card, none while no worker runs.
#[test]
fn the_whisper_precision_comes_from_the_running_workers_ready() {
    use crate::worker::tests::picking_host;
    use effectcraft_ml_protocol::{CheckParams, Command};
    for (cc, uuid, want) in [("7.5", "GPU-T", "f16"), ("12.0", "GPU-M", "")] {
        let r = rig(&format!("precision-{uuid}"), true);
        real_main(&r);
        let pick: Arc<Picker> = Arc::default();
        pick.enable(true);
        let (pk, main, spawn) = (pick.clone(), r.main.clone(), r.spawn(cc, uuid));
        let host = picking_host(&dir(&format!("precision-host-{uuid}")), r.main.clone(), pick.clone(), move || pk.start(&main, &spawn, READY_WAIT));
        assert_eq!(host.whisper_precision(), "", "no worker runs yet");
        let mut job = host.submit(&Command::Check(CheckParams::default())).unwrap();
        let until = std::time::Instant::now() + Duration::from_secs(120);
        while !job.is_finished() && std::time::Instant::now() < until {
            job.poll();
            std::thread::sleep(Duration::from_millis(20));
        }
        assert_eq!(host.whisper_precision(), want, "on compute {cc}");
        host.stop();
    }
}
