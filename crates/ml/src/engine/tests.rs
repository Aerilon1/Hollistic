use super::*;
use crate::testutil::{engine, spec, temp};
use effectcraft_ml_protocol::{CheckParams, DownloadParams, HelloParams, KeepParams, Params, UnloadParams};

fn last(buf: &crate::testutil::Buf) -> Event {
    buf.events().pop().unwrap()
}

#[test]
fn out_of_memory_messages_are_classified() {
    for m in [
        "CUDA_ERROR_OUT_OF_MEMORY: out of memory",
        "DriverError(CUDA_ERROR_OUT_OF_MEMORY, \"out of memory\")",
        "Failed to allocate memory for requested buffer of size 123",
        "CUBLAS_STATUS_ALLOC_FAILED",
        "cudaErrorMemoryAllocation",
    ] {
        assert_eq!(classify(m), ErrorKind::Oom, "{m}");
    }
    assert_eq!(classify("shape mismatch in matmul"), ErrorKind::Internal);
    assert_eq!(JobError::from_message("out of memory"), JobError::Failed(ErrorKind::Oom, "out of memory".into()));
}

#[test]
fn jobs_register_once_and_cancel() {
    let (e, _) = engine(Config::default(), vec![]);
    let j = e.register(1).unwrap();
    assert!(matches!(e.register(1), Err(JobError::Failed(ErrorKind::BadRequest, _))));
    assert!(!j.cancelled());
    e.cancel(2); // unknown: ignored
    e.cancel(1);
    assert!(j.cancelled());
    assert_eq!(j.check(), Err(JobError::Cancelled));
    assert_eq!(e.running(), vec![1]);
}

#[test]
fn a_cancelled_job_ends_cancelled_and_frees_its_id() {
    let (e, buf) = engine(Config::default(), vec![]);
    let j = e.register(5).unwrap();
    e.cancel(5);
    e.run(&j, Command::Hello(HelloParams::default()));
    assert_eq!(last(&buf), Event::Cancelled(effectcraft_ml_protocol::Cancelled { id: 5 }));
    assert!(e.running().is_empty());
    assert!(e.register(5).is_ok());
}

#[test]
fn a_job_that_never_started_ends_with_an_error_and_frees_its_id() {
    let (e, buf) = engine(Config::default(), vec![]);
    let _j = e.register(6).unwrap();
    // Its I/O thread couldn't start: the id must not stay "already running".
    e.fail_unstarted(6, "could not start a thread");
    assert!(matches!(last(&buf), Event::Error(f) if f.id == Some(6) && f.kind == ErrorKind::Internal));
    assert!(e.running().is_empty());
    assert!(e.register(6).is_ok());
}

#[test]
fn hello_reports_the_worker() {
    let dir = temp("hello");
    let (e, buf) = engine(Config { models_dir: Some(dir.clone()), idle_secs: 42, ..Config::default() }, vec![]);
    let j = e.register(1).unwrap();
    e.run(&j, Command::Hello(HelloParams::default()));
    let Event::Done(d) = last(&buf) else { panic!("{:?}", buf.events()) };
    let h: HelloReply = d.decode().unwrap();
    assert_eq!(h.protocol, PROTOCOL);
    assert_eq!(h.pid, std::process::id());
    assert_eq!(h.device, "cpu");
    assert_eq!(h.idle_secs, 42);
    assert_eq!(h.models_dir.as_deref(), Some(dir.display().to_string().as_str()));
    assert!(!h.ort.available);
    assert_eq!(h.versions.worker, env!("CARGO_PKG_VERSION"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn reserved_commands_are_bad_requests_for_now() {
    let (e, buf) = engine(Config::default(), vec![]);
    let j = e.register(3).unwrap();
    e.run(&j, Command::Moblur(Params::default()));
    let Event::Error(f) = last(&buf) else { panic!() };
    assert_eq!((f.id, f.kind), (Some(3), ErrorKind::BadRequest));
    assert!(f.error.contains("moblur"), "{}", f.error);
}

#[test]
fn models_load_once_unload_and_idle_out_unless_kept() {
    let (e, buf) = engine(Config { idle_secs: 60, ..Config::default() }, vec![]);
    let mut loads = 0;
    let a: Arc<String> = e
        .model("a", || {
            loads += 1;
            Ok(("weights".to_string(), 10))
        })
        .unwrap();
    let again: Arc<String> = e
        .model("a", || {
            loads += 1;
            Ok((String::new(), 0))
        })
        .unwrap();
    assert_eq!(loads, 1);
    assert!(Arc::ptr_eq(&a, &again));
    e.insert_model("b", Arc::new(1u32), 1);
    assert_eq!(e.loaded(), vec!["a", "b"]);
    // A failing loader leaves nothing behind.
    let err = e.model::<u8>("c", || Err(JobError::missing_model("no file")));
    assert_eq!(err.err(), Some(JobError::missing_model("no file")));
    assert_eq!(e.loaded(), vec!["a", "b"]);

    let now = Instant::now();
    assert!(e.idle_tick(now).is_empty(), "not idle yet");
    let later = now + Duration::from_secs(61);
    // keep wins over idle.
    let j = e.register(1).unwrap();
    e.run(&j, Command::Keep(KeepParams { keep: true }));
    assert_eq!(last(&buf).id(), Some(1));
    assert!(e.keep());
    assert!(e.idle_tick(later).is_empty());
    let j = e.register(2).unwrap();
    e.run(&j, Command::Keep(KeepParams { keep: false }));
    assert_eq!(e.idle_tick(Instant::now() + Duration::from_secs(61)), vec!["a", "b"]);
    assert!(e.loaded().is_empty());

    // unload: named, then all.
    e.insert_model("x", Arc::new(()), 0);
    e.insert_model("y", Arc::new(()), 0);
    let j = e.register(3).unwrap();
    e.run(&j, Command::Unload(UnloadParams { models: Some(vec!["x".into(), "nope".into()]), force: false }));
    let Event::Done(d) = last(&buf) else { panic!() };
    assert_eq!(d.decode::<UnloadReply>().unwrap().unloaded, vec!["x"]);
    let j = e.register(4).unwrap();
    e.run(&j, Command::Unload(UnloadParams { models: None, force: false }));
    let Event::Done(d) = last(&buf) else { panic!() };
    assert_eq!(d.decode::<UnloadReply>().unwrap().unloaded, vec!["y"]);
    // `a` is still alive in this test (we hold it) but gone from the table.
    assert_eq!(*a, "weights");
}

#[test]
fn status_queries_do_not_keep_models_alive() {
    let (e, _) = engine(Config { idle_secs: 60, ..Config::default() }, vec![]);
    e.insert_model("a", Arc::new(()), 0);
    let before = *lock(&e.last_work);
    std::thread::sleep(Duration::from_millis(5));
    for (id, cmd) in [(1, Command::Hello(HelloParams::default())), (2, Command::Check(CheckParams::default())), (3, Command::Keep(KeepParams { keep: false }))]
    {
        let j = e.register(id).unwrap();
        e.run(&j, cmd);
    }
    assert_eq!(*lock(&e.last_work), before);
    // Model work does count.
    let j = e.register(4).unwrap();
    e.run(&j, Command::Moblur(Params::default()));
    assert!(*lock(&e.last_work) > before);
}

#[test]
fn idle_secs_zero_never_unloads() {
    let (e, _) = engine(Config { idle_secs: 0, ..Config::default() }, vec![]);
    e.insert_model("a", Arc::new(()), 0);
    assert!(e.idle_tick(Instant::now() + Duration::from_secs(100_000)).is_empty());
}

#[test]
fn check_reports_presence_and_verifies_on_request() {
    let dir = temp("check");
    let good = spec("good", b"hello weights");
    let bad = spec("bad", b"other weights");
    let absent = ModelSpec { source: None, ..spec("absent", b"zzz") };
    std::fs::create_dir_all(dir.join("t")).unwrap();
    std::fs::write(dir.join("t").join("good.bin"), b"hello weights").unwrap();
    std::fs::write(dir.join("t").join("bad.bin"), b"OTHER weights").unwrap();
    let (e, buf) = engine(Config { models_dir: Some(dir.clone()), mirror: Some("http://127.0.0.1:9/".into()), ..Config::default() }, vec![good, bad, absent]);
    let j = e.register(1).unwrap();
    e.run(&j, Command::Check(CheckParams { models: None, verify: false }));
    let Event::Done(d) = last(&buf) else { panic!("{:?}", buf.events()) };
    let r: CheckReply = d.decode().unwrap();
    assert!(r.mirror);
    let by = |id: &str| r.models.iter().find(|m| m.id == id).unwrap().clone();
    assert!(by("good").present && by("bad").present && !by("absent").present);
    assert_eq!(by("good").verified, None);
    assert!(by("good").downloadable && !by("absent").downloadable);

    let j = e.register(2).unwrap();
    e.run(&j, Command::Check(CheckParams { models: Some(vec!["good".into(), "bad".into()]), verify: true }));
    let Event::Done(d) = last(&buf) else { panic!("{:?}", buf.events()) };
    let r: CheckReply = d.decode().unwrap();
    assert_eq!(r.models.len(), 2);
    assert_eq!(r.models[0].verified, Some(true));
    assert_eq!(r.models[1].verified, Some(false));

    let j = e.register(3).unwrap();
    e.run(&j, Command::Check(CheckParams { models: Some(vec!["unknown".into()]), verify: false }));
    let Event::Error(f) = last(&buf) else { panic!() };
    assert_eq!(f.kind, ErrorKind::BadRequest);

    // require: present → path; absent → missing_model naming the file.
    assert!(e.require("good").is_ok());
    let Err(JobError::Failed(kind, m)) = e.require("absent") else { panic!() };
    assert_eq!(kind, ErrorKind::MissingModel);
    assert!(m.contains("absent.bin"), "{m}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// A hand-installed row (no download source) says where the file goes; a sourced row
/// still says "not downloaded"; `download` of a hand-installed row names the path too.
#[test]
fn require_says_where_a_hand_installed_model_goes() {
    let dir = temp("require-manual");
    let manual = ModelSpec { source: None, ..spec("manual", b"zzz") };
    let (e, buf) = engine(Config { models_dir: Some(dir.clone()), ..Config::default() }, vec![manual, spec("sourced", b"abc")]);
    let Err(JobError::Failed(kind, m)) = e.require("manual") else { panic!() };
    assert_eq!(kind, ErrorKind::MissingModel);
    assert!(m.contains("install the model file at") && m.contains("manual.bin"), "{m}");
    assert!(!m.contains("not downloaded"), "{m}");
    let Err(JobError::Failed(kind, m)) = e.require("sourced") else { panic!() };
    assert_eq!(kind, ErrorKind::MissingModel);
    assert!(m.contains("not downloaded") && m.contains("sourced.bin"), "{m}");
    let j = e.register(1).unwrap();
    e.run(&j, Command::Download(DownloadParams { model: "manual".into(), mirror: None }));
    let Event::Error(f) = last(&buf) else { panic!("{:?}", buf.events()) };
    assert!(f.error.contains("install the model file at") && f.error.contains("manual.bin"), "{}", f.error);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn download_refuses_what_it_cannot_do_without_touching_files() {
    let dir = temp("dl-refuse");
    let s = spec("m", b"content");
    let (e, buf) = engine(Config { models_dir: Some(dir.clone()), ..Config::default() }, vec![s.clone()]);
    let dl = |id: u64, model: &str| {
        let j = e.register(id).unwrap();
        e.run(&j, Command::Download(DownloadParams { model: model.into(), mirror: None }));
        last(&buf)
    };
    // Unknown model, no mirror.
    let Event::Error(f) = dl(1, "nope") else { panic!() };
    assert_eq!(f.kind, ErrorKind::BadRequest);
    let Event::Error(f) = dl(2, "m") else { panic!() };
    assert_eq!(f.kind, ErrorKind::BadRequest);
    assert!(f.error.contains("mirror"), "{}", f.error);
    // Already there and verified: nothing fetched.
    std::fs::create_dir_all(dir.join("t")).unwrap();
    std::fs::write(dir.join("t").join("m.bin"), b"content").unwrap();
    let Event::Done(d) = dl(3, "m") else { panic!("{:?}", buf.events()) };
    let r: DownloadReply = d.decode().unwrap();
    assert!(r.already);
    assert_eq!(r.sha256, s.sha256);
    // A different file in its place is never overwritten.
    std::fs::write(dir.join("t").join("m.bin"), b"CONTENT").unwrap();
    let Event::Error(f) = dl(4, "m") else { panic!() };
    assert_eq!(f.kind, ErrorKind::Internal);
    assert!(f.error.contains("move it away"), "{}", f.error);
    assert_eq!(std::fs::read(dir.join("t").join("m.bin")).unwrap(), b"CONTENT");
    // No models folder.
    let (e2, buf2) = engine(Config::default(), vec![s]);
    let j = e2.register(1).unwrap();
    e2.run(&j, Command::Download(DownloadParams { model: "m".into(), mirror: Some("http://127.0.0.1:9".into()) }));
    let Event::Error(f) = last(&buf2) else { panic!() };
    assert!(f.error.contains("models folder"), "{}", f.error);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn progress_is_throttled_but_the_end_always_goes_out() {
    let (e, buf) = engine(Config::default(), vec![]);
    let j = e.register(1).unwrap();
    for i in 0..100 {
        j.progress(i as f64 / 100.0, "x");
    }
    j.progress(1.0, "x");
    let n = buf.events().len();
    assert!((2..10).contains(&n), "{n}");
}

// video-memory pressure, against a fake GPU.

const GB: u64 = 1_000_000_000;

/// A model that holds `.0` bytes of the fake GPU `.1` until dropped.
struct Fake(u64, Arc<std::sync::atomic::AtomicU64>);

impl Drop for Fake {
    fn drop(&mut self) {
        self.1.fetch_sub(self.0, Ordering::SeqCst);
    }
}

/// An engine on a fake 10 GB GPU (the reserve is the 512 MiB margin), with ONNX entries `ids`
/// of 2 GB files (planned at about 4.5 GB each before they are measured).
fn gpu_engine(ids: &[&str]) -> (Arc<Engine>, Arc<std::sync::atomic::AtomicU64>) {
    let (e, used, _) = gpu_engine_counted(ids);
    (e, used)
}

/// [`gpu_engine`] and how many times its probe was read (a test that dips the
/// memory waits for the sampler thread to read the dip, [`wait_for_samples`]).
fn gpu_engine_counted(ids: &[&str]) -> (Arc<Engine>, Arc<std::sync::atomic::AtomicU64>, Arc<std::sync::atomic::AtomicUsize>) {
    let used = Arc::new(std::sync::atomic::AtomicU64::new(0));
    let reads = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let probe_reads = reads.clone();
    let mut r = Registry::default();
    for id in ids {
        r.add(ModelSpec { size: 2 * GB, ..spec(id, b"") }).unwrap();
    }
    let probe_used = used.clone();
    let config = Config { vram_budget: Some(memory::Budget::Permille(1000)), ..Config::default() };
    let e = Engine::new(config, Device::cpu(), r, Sink::new(Box::new(crate::testutil::Buf::default()))).with_vram_probe(Arc::new(move || {
        probe_reads.fetch_add(1, Ordering::SeqCst);
        Some(effectcraft_ml_protocol::Vram { total: 10 * GB, free: (10 * GB).saturating_sub(probe_used.load(Ordering::SeqCst)) })
    }));
    (Arc::new(e), used, reads)
}

/// Returns once the peak sampler has read the probe twice more: the first read may have begun
/// before the change the test just made, the second began after the first was noted.
fn wait_for_samples(reads: &std::sync::atomic::AtomicUsize) {
    let want = reads.load(Ordering::SeqCst) + 2;
    let deadline = Instant::now() + Duration::from_secs(30);
    while reads.load(Ordering::SeqCst) < want {
        assert!(Instant::now() < deadline, "the peak sampler never read the memory");
        std::thread::sleep(Duration::from_millis(2));
    }
}

fn load(e: &Engine, gpu: &Arc<std::sync::atomic::AtomicU64>, id: &str, bytes: u64) -> Arc<Fake> {
    e.model(id, || {
        gpu.fetch_add(bytes, Ordering::SeqCst);
        Ok((Fake(bytes, gpu.clone()), bytes))
    })
    .unwrap()
}

#[test]
fn the_least_recently_used_model_is_unloaded_to_make_room() {
    let (e, gpu) = gpu_engine(&["a", "b", "c"]);
    drop(load(&e, &gpu, "a", 3 * GB));
    drop(load(&e, &gpu, "b", 3 * GB));
    // 4 GB free, c is planned at ~4.5 GB + the reserve: a (used longest ago) goes.
    drop(load(&e, &gpu, "c", 3 * GB));
    assert_eq!(e.loaded(), ["b", "c"]);
    assert_eq!(gpu.load(Ordering::SeqCst), 6 * GB);
    let h = e.hello();
    assert_eq!(h.evictions, 1);
    assert_eq!(h.vram_budget, Some(10 * GB));
    assert!(h.last_eviction.as_deref().is_some_and(|l| l.contains("unloaded a ") && l.contains("gave back 3000 MB")), "{:?}", h.last_eviction);
    // What a gave back is its plan from now on: 3 GB, so loading it again only needs b gone.
    assert_eq!(e.expected_cost("a"), 3 * GB);
    // Another program takes 1 GB: 3 GB free is less than a (3 GB) and the reserve. Using b
    // made c the least recently used: c goes.
    drop(load(&e, &gpu, "b", 3 * GB));
    gpu.fetch_add(GB, Ordering::SeqCst);
    drop(load(&e, &gpu, "a", 3 * GB));
    assert_eq!(e.loaded(), ["a", "b"]);
    assert_eq!(e.hello().evictions, 2);
}

#[test]
fn a_model_a_job_holds_is_never_unloaded_for_room() {
    let (e, gpu) = gpu_engine(&["a", "b", "c"]);
    let a = load(&e, &gpu, "a", 4 * GB);
    let b = load(&e, &gpu, "b", 4 * GB);
    // Both held: c loads anyway (on a real GPU it may spill) and nothing is unloaded.
    let c = load(&e, &gpu, "c", GB);
    assert_eq!(e.loaded(), ["a", "b", "c"]);
    assert_eq!(e.hello().evictions, 0);
    drop((a, c));
    // Using a again leaves c the least recently used idle model; b is still held.
    drop(load(&e, &gpu, "a", 4 * GB));
    let gone = e.make_room(5 * GB, &[], false);
    assert_eq!(gone, ["c", "a"], "least recently used first, never the held b");
    assert_eq!(e.loaded(), ["b"]);
    drop(b);
}

#[test]
fn after_a_job_the_reserve_comes_back_without_unloading_what_it_used() {
    let (e, gpu) = gpu_engine(&["a", "b"]);
    drop(load(&e, &gpu, "a", 4 * GB));
    drop(load(&e, &gpu, "b", 5 * GB));
    // 1 GB free: above the 512 MiB reserve, nothing to do.
    assert!(e.make_room(0, &[], false).is_empty());
    // b's arena grew while it ran: 0.5 GB free, under the reserve. The job used b: a goes.
    gpu.fetch_add(GB / 2, Ordering::SeqCst);
    assert_eq!(e.make_room(0, &["b".to_string()], false), ["a"]);
    // After an out-of-memory error every idle model goes.
    assert_eq!(e.make_room(0, &[], true), ["b"]);
    assert!(e.loaded().is_empty());
}

#[test]
fn without_a_gpu_nothing_is_measured_or_unloaded() {
    let (e, _) = engine(Config::default(), vec![ModelSpec { size: 100 * GB, ..spec("big", b"") }]);
    let gpu = Arc::new(std::sync::atomic::AtomicU64::new(0));
    drop(load(&e, &gpu, "big", 1));
    drop(load(&e, &gpu, "other", 1));
    assert!(e.make_room(u64::MAX, &[], true).is_empty());
    assert_eq!(e.loaded(), ["big", "other"]);
    let h = e.hello();
    assert_eq!((h.vram_budget, h.evictions), (None, 0));
}

/// An out-of-memory error says what to do for its feature; others are unchanged.
#[test]
fn out_of_memory_errors_carry_the_features_advice() {
    let m = with_oom_hint("upscale", ErrorKind::Oom, "CUDA_ERROR_OUT_OF_MEMORY".into());
    assert!(m.starts_with("Out of video memory: pick a lighter upscale model") && m.ends_with("(CUDA_ERROR_OUT_OF_MEMORY)"), "{m}");
    assert_eq!(with_oom_hint("upscale", ErrorKind::Internal, "x".into()), "x");
}

/// What a load took is remembered: a model without a registry entry (the
/// speech models, planned at ~1.25 GB) that took 6 GB is planned at 6 GB when it loads again
/// after an ordinary unload (idle, Free GPU Memory), so room is made instead of overcommitting.
#[test]
fn a_reload_is_planned_at_what_the_last_load_took() {
    let (e, gpu) = gpu_engine(&["a", "b"]);
    drop(load(&e, &gpu, "a", 3 * GB));
    drop(load(&e, &gpu, "speech", 6 * GB));
    assert_eq!(e.unload(Some(&["speech".to_string()])), ["speech"]);
    drop(load(&e, &gpu, "b", 3 * GB));
    drop(load(&e, &gpu, "speech", 6 * GB));
    assert!(gpu.load(Ordering::SeqCst) <= 10 * GB, "overcommitted: {} GB in use", gpu.load(Ordering::SeqCst) / GB);
    assert_eq!(e.loaded(), ["b", "speech"]);
}

/// A job that ran no model (an `interp` answering `miss`) doesn't unload the model a
/// render is using, even when that model's memory pool leaves nothing free.
#[test]
fn a_job_without_a_model_leaves_the_loaded_ones_alone() {
    let (e, gpu) = gpu_engine(&["interp"]);
    drop(load(&e, &gpu, "interp", 8 * GB));
    gpu.store(10 * GB, Ordering::SeqCst); // the pool grew to fill the GPU
    assert!(e.after_job(&[], false).is_empty());
    assert_eq!(e.loaded(), ["interp"]);
    // Its own job protects it too; out of memory still clears everything.
    assert!(e.after_job(&["interp".to_string()], false).is_empty());
    assert_eq!(e.after_job(&[], true), ["interp"]);
}

/// Two models a render alternates between (interpolation and upscaling,
/// every frame) that fit, but leave less free than the reserve because other programs use the
/// GPU: neither is unloaded for the reserve alone (each frame would load both again, seconds
/// each). A model idle for a while still goes for it, and any idle model goes when the next load
/// wouldn't fit at all.
#[test]
fn models_in_use_by_turns_are_not_unloaded_for_the_reserve_alone() {
    let used = Arc::new(std::sync::atomic::AtomicU64::new(0));
    let probe_used = used.clone();
    // A 10 GB GPU with a 3 GB reserve; another program holds 5.5 GB.
    let config = Config { vram_budget: Some(memory::Budget::Permille(700)), ..Config::default() };
    let e =
        Engine::new(config, Device::cpu(), Registry::default(), Sink::new(Box::new(crate::testutil::Buf::default()))).with_vram_probe(Arc::new(move || {
            Some(effectcraft_ml_protocol::Vram { total: 10 * GB, free: (10 * GB).saturating_sub(probe_used.load(Ordering::SeqCst)) })
        }));
    used.fetch_add(5_500_000_000, Ordering::SeqCst);
    for _ in 0..3 {
        drop(load(&e, &used, "interp", GB));
        e.make_room(0, &["interp".to_string()], false);
        drop(load(&e, &used, "upscale", GB));
        e.make_room(0, &["upscale".to_string()], false);
    }
    assert_eq!(e.loaded(), ["interp", "upscale"]);
    assert_eq!(e.hello().evictions, 0);
    // Idle for a while, interp goes to restore the reserve.
    if let Some(m) = lock(&e.models).get_mut("interp") {
        m.last_used = m.last_used.checked_sub(memory::RECENT * 2).unwrap_or(m.last_used);
    }
    assert_eq!(e.make_room(0, &["upscale".to_string()], false), ["interp"]);
    // A load that wouldn't fit at all unloads models just used, only as many as it needs.
    drop(load(&e, &used, "interp", GB));
    let gone = e.make_room(5 * GB / 2, &[], false);
    assert_eq!(gone, ["upscale"]);
}

/// `check` marks the entries without any download source `manual`, and only those.
#[test]
fn check_marks_the_manual_models() {
    let (e, buf) = engine(Config::default(), crate::models::Registry::builtin().all().to_vec());
    let j = e.register(1).unwrap();
    e.run(&j, Command::Check(CheckParams { models: None, verify: false }));
    let Event::Done(d) = last(&buf) else { panic!("{:?}", buf.events()) };
    let r: CheckReply = d.decode().unwrap();
    let manual: Vec<&str> = r.models.iter().filter(|m| m.manual).map(|m| m.id.as_str()).collect();
    let builtin = crate::models::Registry::builtin();
    let none: Vec<&str> = builtin.all().iter().filter(|s| s.source.is_none()).map(|s| s.id.as_str()).collect();
    assert_eq!(manual, none);
}


/// A model job's frame starts (as [`Engine::run`] does for a model command).
fn begin_frame(e: &Engine) {
    lock(&e.job_models).push(Vec::new());
}

/// The clean-up after a nested job restores the reserve without unloading the
/// paused job's models (the old shared list was cleared by the nested job: its clean-up unloaded
/// them); once the paused job ends, its own clean-up may.
#[test]
fn a_nested_after_job_keeps_the_outer_jobs_models() {
    let (e, gpu) = gpu_engine(&["idle", "outer", "inner"]);
    drop(load(&e, &gpu, "idle", GB)); // before any job: in no frame
    begin_frame(&e); // the long job
    drop(load(&e, &gpu, "outer", GB)); // asked for, idle between its steps
    begin_frame(&e); // a job nested at its checkpoint
    drop(load(&e, &gpu, "inner", GB));
    assert_eq!(e.loaded(), ["idle", "inner", "outer"]);
    // Arenas grew: nothing is free. The nested job ends: only the idle model may go.
    gpu.fetch_add(7_800_000_000, Ordering::SeqCst);
    assert_eq!(e.end_frame(false), ["idle"]);
    assert_eq!(e.loaded(), ["inner", "outer"]);
    // The long job ends: what the nested job used goes, never its own.
    assert_eq!(e.end_frame(false), ["inner"]);
    assert_eq!(e.loaded(), ["outer"]);
    assert!(lock(&e.job_models).is_empty());
}

/// A nested job that ran out of memory unloads every idle model except the
/// paused job's.
#[test]
fn a_nested_oom_cleanup_keeps_the_outer_jobs_models() {
    let (e, gpu) = gpu_engine(&["idle", "outer", "inner"]);
    drop(load(&e, &gpu, "idle", GB));
    begin_frame(&e);
    drop(load(&e, &gpu, "outer", GB));
    begin_frame(&e);
    drop(load(&e, &gpu, "inner", GB));
    let mut gone = e.end_frame(true);
    gone.sort();
    assert_eq!(gone, ["idle", "inner"]);
    assert_eq!(e.loaded(), ["outer"]);
    // At the top level an out-of-memory error still clears everything idle.
    assert_eq!(e.end_frame(true), ["outer"]);
}

/// A nested job's load makes room from idle models outside every frame, never
/// from the paused job's (even when that one was used longest ago).
#[test]
fn a_nested_load_never_unloads_the_outer_jobs_models() {
    let (e, gpu) = gpu_engine(&["outer", "idle", "inner"]);
    begin_frame(&e);
    drop(load(&e, &gpu, "outer", 3 * GB));
    let _ = lock(&e.job_models).pop();
    drop(load(&e, &gpu, "idle", 3 * GB)); // in no frame
    lock(&e.job_models).push(vec!["outer".to_string()]); // the long job's frame again
    begin_frame(&e);
    // 4 GB free, inner is planned at ~4.5 GB + the reserve: one model goes, not outer.
    drop(load(&e, &gpu, "inner", 3 * GB));
    assert_eq!(e.loaded(), ["inner", "outer"]);
}

/// At the top level a job's own earlier model still makes room for its next one
/// (only paused jobs' frames are protected).
#[test]
fn a_jobs_own_loads_make_room_as_before() {
    let (e, gpu) = gpu_engine(&["a", "b", "c"]);
    begin_frame(&e);
    drop(load(&e, &gpu, "a", 3 * GB));
    drop(load(&e, &gpu, "b", 3 * GB));
    drop(load(&e, &gpu, "c", 3 * GB));
    assert_eq!(e.loaded(), ["b", "c"]);
}

/// A parsed request's command.
fn command(line: &str) -> Command {
    match effectcraft_ml_protocol::Message::parse(line) {
        Ok(effectcraft_ml_protocol::Message::Request(r)) => r.command,
        other => panic!("{other:?}"),
    }
}

const VIEWER: Option<effectcraft_ml_protocol::Sched> =
    Some(effectcraft_ml_protocol::Sched { class: effectcraft_ml_protocol::Class::Viewer, rank: 0, editor_cap: None });

/// `e` running job 1 (a `user` job, as the queue's main thread would) with a viewer frame
/// (job 2) queued behind it.
fn long_job_and_a_frame(e: &Engine) -> Arc<Job> {
    let now = Instant::now();
    let outer = e.register(1).unwrap();
    assert!(e.sched.push(outer.clone(), command(r#"{"id":1,"cmd":"recognise","audio":"a.wav"}"#), None, now).is_ok());
    assert!(matches!(e.sched.next(Duration::ZERO), crate::sched::Next::Job(j, _) if j.id == 1));
    let frame = command(r#"{"id":2,"cmd":"upscale","input":"f.bin","width":4,"height":4,"out":"o.bin"}"#);
    assert!(e.sched.push(e.register(2).unwrap(), frame, VIEWER, now).is_ok());
    outer
}

/// A checkpoint taken while a model lock is held nests nothing (the frame stays
/// queued), counts the violation and doesn't fail the job; without the lock, the frame runs.
#[test]
fn a_checkpoint_under_a_model_lock_runs_nothing_nested() {
    let (e, buf) = engine(Config::default(), vec![]);
    let outer = long_job_and_a_frame(&e);
    let session = Mutex::new(());
    {
        let _held = ModelGuard::lock(&session);
        assert_eq!(outer.checkpoint(), Ok(()));
        assert_eq!(outer.checkpoint(), Ok(()));
    }
    assert_eq!(e.lock_violations(), 2);
    assert_eq!(e.sched.queued(), [2], "still queued");
    assert!(!buf.events().iter().any(|x| x.id() == Some(2)));
    // Released: the frame runs here (an upscale without a model: it fails at once).
    assert_eq!(outer.checkpoint(), Ok(()));
    assert!(e.sched.queued().is_empty());
    assert_eq!(buf.events().iter().filter(|x| x.id() == Some(2) && x.is_final()).count(), 1);
    assert_eq!(e.sched.running_job().map(|(id, _)| id), Some(1), "the long job runs again");
    assert_eq!(e.lock_violations(), 2);
}

/// While the frame runs nested, `queue` names it as running and the long job as
/// `outer`, and the long job gets the paused heartbeat; afterwards it runs again. A checkpoint
/// with nothing higher waiting runs nothing.
#[test]
fn a_nested_job_shows_as_running_with_the_paused_job_as_outer() {
    let (e, buf) = engine(Config::default(), vec![]);
    let seen: Arc<Mutex<Vec<effectcraft_ml_protocol::QueueReply>>> = Arc::default();
    {
        let seen = seen.clone();
        e.set_runner(Arc::new(move |e: &Engine, job: &Job, cmd: Command| {
            seen.lock().unwrap().push(e.sched.reply(Instant::now()));
            e.sched.beat(e.sink());
            e.run(job, cmd);
        }));
    }
    let outer = long_job_and_a_frame(&e);
    outer.progress(0.5, "Transcribing");
    assert_eq!(outer.checkpoint(), Ok(()));
    let seen = seen.lock().unwrap().clone();
    assert_eq!(seen.len(), 1, "one nested job");
    let r = &seen[0];
    assert_eq!(r.running.as_ref().map(|x| (x.id, x.cmd.as_str(), x.class)), Some((2, "upscale", effectcraft_ml_protocol::Class::Viewer)));
    assert_eq!(r.outer.as_ref().map(|x| (x.id, x.cmd.as_str(), x.fraction)), Some((1, "recognise", Some(0.5))));
    assert!(r.waiting.is_empty());
    assert!(
        buf.events().iter().any(|x| matches!(x, Event::Progress(p) if p.id == 1 && p.message == crate::sched::PAUSED && p.queued.is_none())),
        "{:?}",
        buf.events()
    );
    let after = e.sched.reply(Instant::now());
    assert_eq!((after.running.map(|x| x.id), after.outer), (Some(1), None));
    // Nothing waits: a plain cancel check.
    assert!(!e.sched.preempt_waiting());
    assert_eq!(outer.checkpoint(), Ok(()));
    assert_eq!(e.lock_violations(), 0);
}

/// A checkpoint holding a family's model lock on purpose nests only other
/// families' jobs, and that lock is no violation.
#[test]
fn a_checkpoint_holding_a_lock_nests_only_other_families() {
    let (e, buf) = engine(Config::default(), vec![]);
    let outer = long_job_and_a_frame(&e);
    let handle = outer.handle();
    let model = Mutex::new(());
    let _held = ModelGuard::lock(&model);
    // The frame is Vision: a job holding a Vision model's lock doesn't nest it.
    assert_eq!(handle.checkpoint_holding(effectcraft_ml_protocol::Family::Vision), Ok(()));
    assert_eq!(e.sched.queued(), [2]);
    assert_eq!(handle.checkpoint_holding(effectcraft_ml_protocol::Family::Speech), Ok(()));
    assert!(e.sched.queued().is_empty());
    assert_eq!(buf.events().iter().filter(|x| x.id() == Some(2) && x.is_final()).count(), 1);
    assert_eq!(e.lock_violations(), 0);
}

/// A cancelled job's checkpoint says so and nests nothing; a job that isn't the
/// lane's running one (a transfer, a job run directly) never nests.
#[test]
fn checkpoints_of_cancelled_or_other_jobs_nest_nothing() {
    let (e, _buf) = engine(Config::default(), vec![]);
    let outer = long_job_and_a_frame(&e);
    let other = e.register(9).unwrap();
    assert_eq!(other.checkpoint(), Ok(()));
    assert_eq!(e.sched.queued(), [2]);
    e.cancel(1);
    assert_eq!(outer.checkpoint(), Err(JobError::Cancelled));
    assert_eq!(e.sched.queued(), [2]);
}


use crate::testutil::Buf;

/// An engine on a fake 10 GB GPU (reserve: the 512 MiB margin) whose models folder `dir` holds
/// a tiny `compact-fp32` export (what an `upscale` plans), plus ONNX entries `ids` of 2 GB files.
fn gpu_engine_with_upscaler(dir: &Path, ids: &[&str]) -> (Arc<Engine>, Arc<std::sync::atomic::AtomicU64>, Buf) {
    let used = Arc::new(std::sync::atomic::AtomicU64::new(0));
    let content = b"compact export";
    let up = spec("compact-fp32", content);
    std::fs::create_dir_all(dir.join("t")).unwrap();
    std::fs::write(dir.join(&up.file), content).unwrap();
    let mut r = Registry::default();
    r.add(up).unwrap();
    for id in ids {
        r.add(ModelSpec { size: 2 * GB, ..spec(id, b"") }).unwrap();
    }
    let probe_used = used.clone();
    let config = Config { models_dir: Some(dir.to_path_buf()), vram_budget: Some(memory::Budget::Permille(1000)), ..Config::default() };
    let buf = Buf::default();
    let e = Engine::new(config, Device::cpu(), r, Sink::new(Box::new(buf.clone()))).with_vram_probe(Arc::new(move || {
        Some(effectcraft_ml_protocol::Vram { total: 10 * GB, free: (10 * GB).saturating_sub(probe_used.load(Ordering::SeqCst)) })
    }));
    (Arc::new(e), used, buf)
}

fn upscale_1080() -> Command {
    command(r#"{"id":1,"cmd":"upscale","input":"f.bin","width":1920,"height":1080,"out":"o.bin","half":false}"#)
}

/// A job whose peak was measured at its size gets room for its weights and that
/// peak before it starts: the idle model goes first (the job then fails here: no ONNX Runtime).
#[test]
fn a_job_with_a_measured_peak_unloads_an_idle_model_before_it_starts() {
    let dir = temp("admit-peak");
    let (e, gpu, buf) = gpu_engine_with_upscaler(&dir, &["idle"]);
    drop(load(&e, &gpu, "idle", 6 * GB));
    lock(&e.costs).note_peak("compact-fp32", memory::Bucket::P1080, 5 * GB, 30, true, 1);
    let plan = crate::plan::plan(&e, &upscale_1080()).unwrap();
    assert_eq!((plan.models.as_slice(), plan.bucket), (&["compact-fp32".to_string()][..], memory::Bucket::P1080));
    assert_eq!(plan.need, 5 * GB + e.expected_cost("compact-fp32"), "weights not measured yet: the estimate, plus the peak");
    let job = e.register(1).unwrap();
    e.run(&job, upscale_1080());
    assert!(e.loaded().is_empty(), "{:?}", e.loaded());
    assert_eq!(e.hello().evictions, 1);
    assert!(matches!(last(&buf), Event::Error(_)), "{:?}", buf.events());
    let _ = std::fs::remove_dir_all(&dir);
}

/// A loaded model adds only its peak, less what its grown arena already holds; a
/// model not loaded adds its measured weights too; no measured peak: the estimate, as before.
#[test]
fn a_loaded_model_adds_only_its_peak() {
    let dir = temp("admit-loaded");
    let (e, gpu, _) = gpu_engine_with_upscaler(&dir, &[]);
    let cmd = upscale_1080();
    let estimate = e.expected_cost("compact-fp32");
    assert_eq!(crate::plan::plan(&e, &cmd).unwrap().need, estimate, "nothing measured: as before");
    drop(load(&e, &gpu, "compact-fp32", GB));
    assert_eq!(crate::plan::plan(&e, &cmd).unwrap().need, 0, "loaded, no peak known: nothing more");
    lock(&e.costs).note_peak("compact-fp32", memory::Bucket::P1080, 5 * GB, 30, true, 1);
    assert_eq!(crate::plan::plan(&e, &cmd).unwrap().need, 5 * GB);
    if let Some(m) = lock(&e.models).get_mut("compact-fp32") {
        m.grown = 2 * GB;
    }
    assert_eq!(crate::plan::plan(&e, &cmd).unwrap().need, 3 * GB, "the arena kept 2 GB of it");
    e.unload(None);
    assert_eq!(crate::plan::plan(&e, &cmd).unwrap().need, 6 * GB, "measured weights (1 GB) + the peak");
    // Another size: no peak there yet.
    let uhd = command(r#"{"id":1,"cmd":"upscale","input":"f.bin","width":3840,"height":2160,"out":"o.bin","half":false}"#);
    assert_eq!(crate::plan::plan(&e, &uhd).unwrap().need, e.expected_cost("compact-fp32"));
    let _ = std::fs::remove_dir_all(&dir);
}

/// A job without a plan makes no room before it runs, and (using no model) none
/// after: a loaded model filling the GPU stays.
#[test]
fn a_job_without_a_plan_behaves_as_before() {
    let (e, gpu) = gpu_engine(&["idle"]);
    drop(load(&e, &gpu, "idle", 9 * GB));
    gpu.store(10 * GB - GB / 10, Ordering::SeqCst);
    let job = e.register(1).unwrap();
    e.run(&job, Command::Moblur(Params::default()));
    assert_eq!(e.loaded(), ["idle"]);
    assert_eq!(e.hello().evictions, 0);
    assert!(lock(&e.costs).models.keys().all(|k| k == "idle"), "no peak recorded for a job without models");
}

/// A job's peak is the deepest dip of free memory while it ran, less the weights
/// it loaded; what it left allocated grows its model's arena; a job with a nested job inside
/// isn't recorded, nor a failed one.
#[test]
fn a_jobs_peak_is_measured_without_its_weights() {
    let (e, gpu, reads) = gpu_engine_counted(&["m"]);
    let start = |e: &Engine| {
        begin_frame(e);
        lock(&e.job_loads).push(0);
        e.gpu_runs.fetch_add(1, Ordering::SeqCst);
        e.admit(&Command::Moblur(Params::default())).expect("a GPU: watched")
    };
    let end = |e: &Engine| {
        lock(&e.job_models).pop();
        lock(&e.job_loads).pop();
    };
    let w = start(&e);
    drop(load(&e, &gpu, "m", 2 * GB));
    gpu.fetch_add(3 * GB, Ordering::SeqCst);
    wait_for_samples(&reads);
    gpu.fetch_sub(3 * GB, Ordering::SeqCst);
    gpu.fetch_add(GB, Ordering::SeqCst); // an arena that kept 1 GB
    e.record(w, true);
    end(&e);
    let p = lock(&e.costs).peak("m", memory::Bucket::One).expect("a peak");
    assert_eq!((p.bytes, p.runs), (3 * GB, 1), "5 GB dip less the 2 GB load");
    assert_eq!(lock(&e.costs).weights("m"), Some(2 * GB));
    assert_eq!(lock(&e.models).get("m").map(|m| (m.grown, m.buckets.clone())), Some((GB, vec![memory::Bucket::One])));
    // A warm run that dips less only adds a run; the arena gives 1 GB back.
    let w = start(&e);
    drop(load(&e, &gpu, "m", 0));
    gpu.fetch_sub(GB, Ordering::SeqCst);
    e.record(w, true);
    end(&e);
    let p = lock(&e.costs).peak("m", memory::Bucket::One).unwrap();
    assert_eq!((p.bytes, p.runs), (3 * GB, 2));
    assert_eq!(lock(&e.models).get("m").map(|m| m.grown), Some(0));
    // A nested job ran inside: not recorded. A failed job: not recorded.
    let w = start(&e);
    drop(load(&e, &gpu, "m", 0));
    e.gpu_runs.fetch_add(1, Ordering::SeqCst);
    e.record(w, true);
    end(&e);
    let w = start(&e);
    drop(load(&e, &gpu, "m", 0));
    e.record(w, false);
    end(&e);
    assert_eq!(lock(&e.costs).peak("m", memory::Bucket::One).map(|p| p.runs), Some(2));
    // No GPU: nothing is watched.
    let (cpu, _) = engine(Config::default(), vec![]);
    assert!(cpu.admit(&Command::Moblur(Params::default())).is_none());
}

/// The cost table outlives the worker: a second engine on the same file plans the
/// first one's weights and peaks; an engine without a file writes nothing.
#[test]
fn the_cost_table_survives_a_restart() {
    let dir = temp("costs-restart");
    let path = dir.join("ml-costs.json");
    let (e1, gpu) = gpu_engine(&["a"]);
    let e1 = Arc::into_inner(e1).unwrap().with_costs_file(path.clone());
    drop(load(&e1, &gpu, "a", 3 * GB));
    lock(&e1.costs).note_peak("a", memory::Bucket::P1080, 2 * GB, 40, true, costs::now_secs());
    e1.save_costs(false);
    assert!(!path.exists(), "within 30 s of the start: not yet");
    e1.save_costs(true);
    assert!(path.exists());
    let (e2, _) = gpu_engine(&["a"]);
    let e2 = Arc::into_inner(e2).unwrap().with_costs_file(path.clone());
    assert_eq!(lock(&e2.costs).weights("a"), Some(3 * GB));
    assert_eq!(e2.expected_cost("a"), e1.expected_cost("a"));
    assert_eq!(e2.planned_need(&["a".to_string()], memory::Bucket::P1080), 5 * GB);
    let reply = e2.memory();
    assert_eq!(reply.costs_file.as_deref(), Some(path.display().to_string().as_str()));
    assert_eq!(reply.costs.iter().map(|c| (c.id.as_str(), c.weights)).collect::<Vec<_>>(), [("a", 3 * GB)]);
    // Without a file: nothing written.
    let (e3, gpu3) = gpu_engine(&["b"]);
    drop(load(&e3, &gpu3, "b", GB));
    e3.save_costs(true);
    assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1);
    let _ = std::fs::remove_dir_all(&dir);
}

/// `memory` names the budget, the reserve, free and total memory, what each loaded
/// model holds and the measured table; off the GPU only the table.
#[test]
fn memory_reports_the_plan_and_the_table() {
    let (e, gpu) = gpu_engine(&["a", "b"]);
    drop(load(&e, &gpu, "b", 2 * GB));
    drop(load(&e, &gpu, "a", GB));
    lock(&e.costs).note_peak("a", memory::Bucket::P720, GB / 2, 12, true, 5);
    let r = e.memory();
    assert_eq!((r.budget, r.reserve, r.free, r.total), (Some(10 * GB), Some(memory::MARGIN), Some(7 * GB), Some(10 * GB)));
    assert_eq!(r.loaded.iter().map(|m| m.id.as_str()).collect::<Vec<_>>(), ["a", "b"]);
    assert!(r.loaded.iter().all(|m| m.cost > 0));
    let a = r.costs.iter().find(|c| c.id == "a").unwrap();
    assert_eq!(a.weights, GB);
    assert_eq!((a.peaks[0].bucket.as_str(), a.peaks[0].bytes, a.peaks[0].run_ms), ("720p", GB / 2, 12));
    assert_eq!(r.costs_file, None);
    let (cpu, buf) = engine(Config::default(), vec![]);
    let job = cpu.register(4).unwrap();
    cpu.run(&job, Command::Memory(effectcraft_ml_protocol::MemoryParams {}));
    let Event::Done(d) = last(&buf) else { panic!("{:?}", buf.events()) };
    let r: effectcraft_ml_protocol::MemoryReply = d.decode().unwrap();
    assert_eq!((r.budget, r.free), (None, None));
    assert!(r.loaded.is_empty() && r.costs.is_empty());
    assert_eq!(lane(&Command::Memory(effectcraft_ml_protocol::MemoryParams {})), Lane::Control);
}

/// The eviction for a load takes the idle model that frees enough alone and
/// reloads fastest, not the least recently used.
#[test]
fn eviction_prefers_the_model_that_reloads_fastest() {
    let (e, gpu) = gpu_engine(&["slow", "fast", "c"]);
    drop(load(&e, &gpu, "slow", 3 * GB));
    drop(load(&e, &gpu, "fast", 3 * GB));
    {
        let mut t = lock(&e.costs);
        t.note_load("slow", 3 * GB, 9_000, 1);
        t.note_load("fast", 3 * GB, 300, 1);
    }
    // 4 GB free; c is planned at about 4.5 GB + the reserve: one of them must go. `slow` was used
    // longer ago, but `fast` comes back sooner.
    drop(load(&e, &gpu, "c", 3 * GB));
    assert_eq!(e.loaded(), ["c", "slow"]);
}


/// The retry levels of an `upscale` of `compact-fp32` at 4K.
fn upscale_levels() -> crate::plan::Levels {
    crate::plan::Levels { cmd: "upscale", count: 3, key: "compact-fp32".into(), bucket: memory::Bucket::P2160 }
}

fn oom() -> JobError {
    JobError::Failed(ErrorKind::Oom, "CUDA_ERROR_OUT_OF_MEMORY".into())
}

/// An `oom` at level 0 runs once more at level 1, which works and is recorded;
/// the next job of that size starts at level 1.
#[test]
fn an_oom_retries_once_smaller_and_the_level_sticks() {
    let (e, gpu) = gpu_engine(&["idle"]);
    drop(load(&e, &gpu, "idle", GB));
    let levels = upscale_levels();
    for _ in 0..3 {
        lock(&e.spill).note("compact-fp32", memory::Bucket::P2160, 100, false, 5 * GB, memory::MARGIN);
    }
    let job = e.register(1).unwrap();
    let mut seen = vec![];
    let r = e.run_levels(&job, &levels, &mut None, || {
        seen.push(job.level());
        if job.level() == 0 { Err(oom()) } else { Ok(job.level()) }
    });
    assert_eq!(r, Ok(1));
    assert_eq!(seen, [0, 1], "exactly one retry, one level smaller");
    assert!(e.loaded().is_empty(), "the idle model went before the retry");
    assert_eq!(lock(&e.costs).level("compact-fp32", memory::Bucket::P2160), 1);
    assert_eq!(e.oom_retries(), 1);
    assert_eq!(lock(&e.spill).average("compact-fp32", memory::Bucket::P2160), None, "tiles run slower: the old average is forgotten");
    let report = e.memory();
    assert_eq!(report.oom_retries, 1);
    let last = report.last_oom_retry.expect("the last retry");
    assert_eq!((last.cmd.as_str(), last.level, last.detail.as_str(), last.ok), ("upscale", 1, "1024 px tiles", true));
    // The next job starts there.
    let job = e.register(2).unwrap();
    let mut seen = vec![];
    let r = e.run_levels(&job, &levels, &mut None, || {
        seen.push(job.level());
        Ok::<u8, JobError>(7)
    });
    assert_eq!(r, Ok(7));
    assert_eq!(seen, [1]);
    assert_eq!(e.oom_retries(), 1, "no retry needed");
    // Another size starts whole.
    let at_1080 = crate::plan::Levels { bucket: memory::Bucket::P1080, ..upscale_levels() };
    let job = e.register(3).unwrap();
    assert_eq!(e.run_levels(&job, &at_1080, &mut None, || Ok::<u8, JobError>(job.level())), Ok(0));
}

/// regression: a `restore` of SCUNet retried after an `oom` runs in 256 px tiles
/// (`restore::tile_of`), and the Memory report's last retry says so (it said "1024 px tiles").
#[test]
fn a_capped_restores_retry_reports_its_real_tiles() {
    let (e, _) = gpu_engine(&[]);
    let levels = crate::plan::Levels { cmd: "restore", count: 3, key: "scunet-fp32".into(), bucket: memory::Bucket::P1080 };
    let job = e.register(1).unwrap();
    let r = e.run_levels(&job, &levels, &mut None, || if job.level() == 0 { Err(oom()) } else { Ok(job.level()) });
    assert_eq!(r, Ok(1));
    let last = e.memory().last_oom_retry.expect("the last retry");
    assert_eq!((last.cmd.as_str(), last.level, last.detail.as_str(), last.ok), ("restore", 1, "256 px tiles", true));
}

/// A second `oom` ends the job with that error (no third run, no level recorded);
/// a job already at its last level isn't retried; other errors and cancels aren't either.
#[test]
fn a_second_oom_or_no_level_left_fails_once() {
    let (e, _) = gpu_engine(&[]);
    let levels = upscale_levels();
    let job = e.register(1).unwrap();
    let mut runs = 0;
    let r: Result<(), JobError> = e.run_levels(&job, &levels, &mut None, || {
        runs += 1;
        Err(oom())
    });
    assert_eq!((r, runs), (Err(oom()), 2));
    assert_eq!(lock(&e.costs).level("compact-fp32", memory::Bucket::P2160), 0);
    assert!(e.memory().last_oom_retry.is_some_and(|l| !l.ok));
    // At the last level: one run.
    lock(&e.costs).note_level("compact-fp32", memory::Bucket::P2160, 3, 1);
    let mut runs = 0;
    let r: Result<(), JobError> = e.run_levels(&job, &levels, &mut None, || {
        runs += 1;
        Err(oom())
    });
    assert_eq!((r, runs), (Err(oom()), 1));
    // Not out of memory: one run.
    let fresh = crate::plan::Levels { bucket: memory::Bucket::P720, ..upscale_levels() };
    let mut runs = 0;
    let r: Result<(), JobError> = e.run_levels(&job, &fresh, &mut None, || {
        runs += 1;
        Err(JobError::internal("shape"))
    });
    assert_eq!((r, runs), (Err(JobError::internal("shape")), 1));
    // Cancelled meanwhile: no retry.
    e.cancel(1);
    let mut runs = 0;
    let r: Result<(), JobError> = e.run_levels(&job, &fresh, &mut None, || {
        runs += 1;
        Err(oom())
    });
    assert_eq!((r, runs), (Err(oom()), 1));
    assert_eq!(e.oom_retries(), 1);
}

/// Commands without levels have none to retry at (they fail with the advice as
/// before, `out_of_memory_errors_carry_the_features_advice`); `upscale` has three.
#[test]
fn only_commands_with_levels_retry() {
    let dir = temp("levels-for");
    let (e, _, _) = gpu_engine_with_upscaler(&dir, &[]);
    assert_eq!(e.levels_for(&command(r#"{"id":2,"cmd":"cuts","input":"f.bin","width":4,"height":4,"count":1}"#), None), None);
    let uhd = command(r#"{"id":3,"cmd":"upscale","input":"f.bin","width":3840,"height":2160,"out":"o.bin","half":false}"#);
    assert_eq!(e.levels_for(&uhd, None), Some(upscale_levels()));
    let _ = std::fs::remove_dir_all(&dir);
}

/// A nested job's retry unloads idle models but never the paused job's.
#[test]
fn a_nested_retry_never_unloads_the_outer_jobs_models() {
    let (e, gpu) = gpu_engine(&["outer", "idle", "inner"]);
    drop(load(&e, &gpu, "idle", GB)); // in no frame
    begin_frame(&e); // the long job
    drop(load(&e, &gpu, "outer", GB)); // idle between its steps
    begin_frame(&e); // the nested job
    let job = e.register(9).unwrap();
    let mut first = true;
    let r = e.run_levels(&job, &upscale_levels(), &mut None, || {
        drop(load(&e, &gpu, "inner", GB));
        if std::mem::take(&mut first) { Err(oom()) } else { Ok(()) }
    });
    assert_eq!(r, Ok(()));
    assert_eq!(e.loaded(), ["inner", "outer"], "idle and the first attempt's inner went, never outer");
}

/// What other programs use is sampled between jobs only: a 3 GB editor spike with
/// no model loaded raises the reserve while the editor is back down, and room is then made for
/// it; a sample taken while a model job runs is ignored.
#[test]
fn the_editors_peak_raises_the_reserve_between_jobs() {
    let (e, gpu) = gpu_engine(&["a"]);
    let t = Instant::now();
    assert_eq!(e.reserve(10 * GB), memory::MARGIN, "nothing sampled: the budget's");
    e.sample_others(t);
    gpu.fetch_add(3 * GB, Ordering::SeqCst); // the editor plays a 4K comp
    e.sample_others(t + Duration::from_secs(1));
    gpu.fetch_sub(3 * GB, Ordering::SeqCst); // and stops
    e.sample_others(t + Duration::from_secs(2));
    let (r, why) = e.reserve_why(10 * GB, t + Duration::from_secs(3));
    assert_eq!(r, 3 * GB + memory::MARGIN);
    assert_eq!(why.text(), "editor peak 3.0 GB");
    let h = e.hello();
    assert_eq!(h.reserve, Some(3 * GB + memory::MARGIN));
    assert_eq!(h.reserve_why.as_deref(), Some("editor peak 3.0 GB"));
    assert_eq!(e.memory().others_peak, Some(3 * GB));
    // A model leaving less than that free goes after the next job, though 512 MiB would do.
    drop(load(&e, &gpu, "a", 7 * GB));
    if let Some(m) = lock(&e.models).get_mut("a") {
        m.last_used = Instant::now().checked_sub(Duration::from_secs(10)).unwrap();
    }
    assert_eq!(e.make_room(0, &[], false), ["a"]);
    // A loaded model isn't another program: sampled with `a` loaded, nothing changes.
    let (e, gpu) = gpu_engine(&["a"]);
    drop(load(&e, &gpu, "a", 2 * GB));
    e.sample_others(t);
    assert_eq!(e.reserve(10 * GB), memory::MARGIN);
    // During a job: ignored.
    e.busy.fetch_add(1, Ordering::SeqCst);
    gpu.fetch_add(5 * GB, Ordering::SeqCst);
    e.sample_others(t + Duration::from_secs(1));
    gpu.fetch_sub(5 * GB, Ordering::SeqCst);
    e.busy.fetch_sub(1, Ordering::SeqCst);
    e.sample_others(t + Duration::from_secs(2));
    assert_eq!(e.reserve_why(10 * GB, t + Duration::from_secs(3)).0, memory::MARGIN, "the job's own dip isn't the editor's");
    // Ten minutes after a spike: back to the budget's.
    gpu.fetch_add(3 * GB, Ordering::SeqCst);
    e.sample_others(t + Duration::from_secs(4));
    gpu.fetch_sub(3 * GB, Ordering::SeqCst);
    e.sample_others(t + Duration::from_secs(5));
    assert!(e.reserve_why(10 * GB, t + Duration::from_secs(6)).0 > memory::MARGIN);
    assert_eq!(e.reserve_why(10 * GB, t + Duration::from_secs(5) + memory::OTHERS_WINDOW).0, memory::MARGIN);
}

/// Hollistic: a request whose editor yields (`sched.editorCap`) plans with the cap instead of the
/// editor's peak, while a job runs and for a while after; a request without a cap ends it.
#[test]
fn a_yielding_editors_cap_replaces_its_peak_for_a_while() {
    let (e, gpu) = gpu_engine(&["a"]);
    let t = Instant::now();
    e.sample_others(t);
    gpu.fetch_add(3 * GB, Ordering::SeqCst); // the editor plays a 4K comp
    e.sample_others(t + Duration::from_secs(1));
    gpu.fetch_sub(3 * GB, Ordering::SeqCst); // and shrinks for an AI job
    e.sample_others(t + Duration::from_secs(2));
    let at = t + Duration::from_secs(3);
    assert_eq!(e.reserve_why(10 * GB, at).0, 3 * GB + memory::MARGIN);
    e.note_editor_cap(Some(GB / 2), at);
    assert_eq!(e.reserve_why(10 * GB, at).0, GB / 2 + memory::MARGIN, "the cap, not the 3 GB peak");
    let late = at + super::pressure::EDITOR_CAP_HOLD;
    assert_eq!(e.reserve_why(10 * GB, late).0, 3 * GB + memory::MARGIN, "the cap expires");
    e.busy.fetch_add(1, Ordering::SeqCst);
    assert_eq!(e.reserve_why(10 * GB, late).0, GB / 2 + memory::MARGIN, "while its job runs it holds");
    e.busy.fetch_sub(1, Ordering::SeqCst);
    e.note_editor_cap(None, at);
    assert_eq!(e.reserve_why(10 * GB, at).0, 3 * GB + memory::MARGIN, "a request without a cap");
}

/// A run 6.5× slower than usual while little memory was free unloads the idle
/// models (not the running job's) and reports the spill until normal runs clear it.
#[test]
fn a_spill_unloads_idle_models_and_is_reported() {
    let (e, gpu) = gpu_engine(&["idle", "busy"]);
    drop(load(&e, &gpu, "idle", GB));
    begin_frame(&e);
    drop(load(&e, &gpu, "busy", GB));
    let total = 10 * GB;
    for _ in 0..3 {
        e.note_run("busy", memory::Bucket::P1080, 100, false, 5 * GB, total);
    }
    assert!(e.hello().spill.is_none());
    e.note_run("busy", memory::Bucket::P1080, 100, true, 0, total);
    assert!(e.hello().spill.is_none(), "a first run at a size isn't a spill");
    e.note_run("busy", memory::Bucket::P1080, 650, false, 100_000_000, total);
    let spill = e.hello().spill.expect("a spill");
    assert!(spill.contains("busy ran 6.5× slower"), "{spill}");
    assert_eq!(e.loaded(), ["busy"], "the idle model went, the running job's stayed");
    assert_eq!(e.memory().spill.as_deref(), Some(spill.as_str()));
    for _ in 0..10 {
        e.note_run("busy", memory::Bucket::P1080, 100, false, 5 * GB, total);
    }
    assert!(e.hello().spill.is_none());
}

// ---------------------------------------------------------------- pins, preload

fn ids(v: &[&str]) -> Vec<String> {
    v.iter().map(|s| s.to_string()).collect()
}

/// A pinned model is never unloaded to make room, not even by the clean-up after
/// an out-of-memory error; an idle unpinned one goes instead.
#[test]
fn a_pinned_model_is_never_unloaded_for_room() {
    let (e, gpu) = gpu_engine(&["a", "b", "c"]);
    drop(load(&e, &gpu, "a", 3 * GB));
    drop(load(&e, &gpu, "b", 3 * GB));
    assert_eq!(e.pin(&ids(&["a"]), "Speech Studio").pinned, ["a"]);
    // 4 GB free, c planned at ~4.5 GB + the reserve: a is the least recently used but pinned.
    drop(load(&e, &gpu, "c", 3 * GB));
    assert_eq!(e.loaded(), ["a", "c"]);
    assert_eq!(e.make_room(0, &[], true), ["c"], "after running out of memory: every idle model but the pinned one");
    assert_eq!(e.loaded(), ["a"]);
}

/// The idle unload leaves pinned models loaded (and stops once only they are
/// left); `hello` and `memory` list the pins with their reasons.
#[test]
fn idle_unload_keeps_pinned_models() {
    let (e, _) = engine(Config { idle_secs: 60, ..Config::default() }, vec![]);
    e.insert_model("a", Arc::new(()), 0);
    e.insert_model("b", Arc::new(()), 0);
    assert_eq!(e.pin(&ids(&["a", "later"]), "Speech Studio").pinned, ["a", "later"], "a pin may name a model not loaded yet");
    let later = Instant::now() + Duration::from_secs(61);
    assert_eq!(e.idle_tick(later), ["b"]);
    assert_eq!(e.loaded(), ["a"]);
    assert!(e.idle_tick(later + Duration::from_secs(61)).is_empty(), "only pinned models left");
    let entry = |m: &str| effectcraft_ml_protocol::PinEntry { model: m.into(), reasons: vec!["Speech Studio".into()] };
    assert_eq!(e.hello().pins, [entry("a"), entry("later")]);
    assert_eq!(e.memory().pins, [entry("a"), entry("later")]);
    // The model pinned before it loaded holds once loaded.
    e.insert_model("later", Arc::new(()), 0);
    assert!(e.idle_tick(later + Duration::from_secs(200)).is_empty());
    assert_eq!(e.loaded(), ["a", "later"]);
}

/// Pins whose costs would pass half the budget are refused: two estimated models
/// of ~4.5 GB on a 10 GB budget, or one whose measured peak alone takes it past.
#[test]
fn pins_past_half_the_budget_are_refused() {
    let (e, _) = gpu_engine(&["a", "b", "c"]);
    let r = e.pin(&ids(&["a", "b"]), "AI frames");
    assert_eq!(r.pinned, ["a"]);
    assert_eq!(r.refused.iter().map(|f| f.id.as_str()).collect::<Vec<_>>(), ["b"]);
    assert!(r.refused[0].error.contains("half the budget"), "{}", r.refused[0].error);
    // Pinned already by another reason: no more memory, accepted.
    assert_eq!(e.pin(&ids(&["a"]), "Speech Studio").pinned, ["a"]);
    e.unpin(None, None);
    // c's measured 1080p peak (2 GB) on top of its weights passes the cap alone.
    lock(&e.costs).note_peak("c", memory::Bucket::P1080, 2 * GB, 30, true, 0);
    let r = e.pin(&ids(&["c"]), "AI frames");
    assert!(r.pinned.is_empty() && r.refused.len() == 1, "{r:?}");
    assert!(e.pinned().is_empty());
    // Off the GPU there is no budget: nothing is refused.
    let (cpu, _) = engine(Config::default(), vec![]);
    assert_eq!(cpu.pin(&ids(&["x", "y"]), "AI frames").pinned, ["x", "y"]);
}

/// `unpin` with a reason releases only that reason's pins; a model stays pinned
/// while another reason holds it; without models every model, without a reason every reason.
#[test]
fn unpin_by_reason_releases_only_that_reason() {
    let (e, buf) = engine(Config::default(), vec![]);
    let pin = |id: u64, models: &[&str], reason: &str| {
        let j = e.register(id).unwrap();
        e.run(&j, Command::Pin(effectcraft_ml_protocol::PinParams { models: ids(models), reason: reason.into() }));
        let Event::Done(d) = last(&buf) else { panic!("{:?}", buf.events()) };
        d.decode::<effectcraft_ml_protocol::PinReply>().unwrap()
    };
    assert_eq!(pin(1, &["a", "b"], "Auto Captions").pinned, ["a", "b"]);
    assert_eq!(pin(2, &["a"], "Speech Studio").pinned, ["a"]);
    let j = e.register(3).unwrap();
    e.run(&j, Command::Unpin(effectcraft_ml_protocol::UnpinParams { models: Some(ids(&["a", "b"])), reason: Some("Auto Captions".into()) }));
    let Event::Done(d) = last(&buf) else { panic!() };
    assert_eq!(d.decode::<effectcraft_ml_protocol::UnpinReply>().unwrap().unpinned, ["b"]);
    assert_eq!(e.pin_entries(), [effectcraft_ml_protocol::PinEntry { model: "a".into(), reasons: vec!["Speech Studio".into()] }]);
    pin(4, &["c"], "Speech Studio");
    assert_eq!(e.unpin(None, Some("Speech Studio")).unpinned, ["a", "c"]);
    assert!(e.pinned().is_empty());
    pin(5, &["d"], "x");
    pin(6, &["d"], "y");
    assert_eq!(e.unpin(None, None).unpinned, ["d"]);
    assert!(e.unpin(None, Some("nobody")).unpinned.is_empty());
    // Pins answer at once (the reader thread), not in the model lane.
    assert_eq!(lane(&Command::Pin(Default::default())), Lane::Control);
    assert_eq!(lane(&Command::Unpin(Default::default())), Lane::Control);
    assert_eq!(lane(&Command::Preload(Default::default())), Lane::Gpu);
}

/// `unload` leaves a pinned model unless `force`; forced, it goes but its pin stays
/// and holds again once the model is loaded again.
#[test]
fn unload_keeps_pinned_models_unless_forced() {
    let (e, buf) = engine(Config::default(), vec![]);
    let unload = |id: u64, models: Option<&[&str]>, force: bool| {
        let j = e.register(id).unwrap();
        e.run(&j, Command::Unload(UnloadParams { models: models.map(ids), force }));
        let Event::Done(d) = last(&buf) else { panic!("{:?}", buf.events()) };
        d.decode::<UnloadReply>().unwrap().unloaded
    };
    e.insert_model("a", Arc::new(()), 0);
    e.insert_model("b", Arc::new(()), 0);
    e.pin(&ids(&["a"]), "Speech Studio");
    assert_eq!(unload(1, Some(&["a", "b"]), false), ["b"]);
    assert!(unload(2, None, false).is_empty());
    assert_eq!(e.loaded(), ["a"]);
    assert_eq!(unload(3, None, true), ["a"], "Free GPU Memory unloads everything");
    assert_eq!(e.pinned(), ["a"], "the pin stays");
    e.insert_model("a", Arc::new(()), 0);
    e.insert_model("x", Arc::new(()), 0);
    assert_eq!(unload(4, None, false), ["x"]);
    assert_eq!(e.loaded(), ["a"], "and holds again after the reload");
}

/// A preload makes room like a load but never unloads a model used in the last
/// minute or a pinned one: what doesn't fit then fails with "no room".
#[test]
fn preload_never_evicts_recent_models() {
    fn claim_any(engine: &Engine, _: &Job, id: &str) -> Option<Result<(), JobError>> {
        Some(engine.model(id, || Ok(((), 0))).map(|_| ()))
    }
    let (e, gpu) = gpu_engine(&["old", "recent", "new", "pinned", "big"]);
    drop(load(&e, &gpu, "old", 3 * GB));
    drop(load(&e, &gpu, "recent", 3 * GB));
    if let Some(m) = lock(&e.models).get_mut("old") {
        m.last_used = Instant::now().checked_sub(Duration::from_secs(120)).unwrap_or(m.last_used);
    }
    {
        let _p = e.prefetching();
        // 4 GB free; new needs ~4.5 GB + the reserve: the model unused for two minutes goes.
        assert_eq!(e.preload_room("new"), None);
        assert_eq!(e.loaded(), ["recent"]);
    }
    drop(load(&e, &gpu, "pinned", 3 * GB));
    e.pin(&ids(&["pinned"]), "Speech Studio");
    let prefetch = e.prefetching();
    // 4 GB free again, and only a recent and a pinned model to unload.
    let why = e.preload_room("big").expect("no room");
    assert!(why.starts_with("no room"), "{why}");
    let job = e.register(1).unwrap();
    let r = crate::preload::preload_with(&e, &job, &ids(&["big", "recent"]), &[claim_any]).unwrap();
    assert!(r.loaded.is_empty(), "{r:?}");
    assert_eq!(r.already, ["recent"]);
    assert_eq!(r.failed.iter().map(|f| f.id.as_str()).collect::<Vec<_>>(), ["big"]);
    assert!(r.failed[0].error.starts_with("no room"), "{:?}", r.failed);
    assert_eq!(e.loaded(), ["pinned", "recent"], "nothing was unloaded for it");
    drop(prefetch);
    // An ordinary load still makes room as before (the recent model goes).
    drop(load(&e, &gpu, "big", 3 * GB));
    assert_eq!(e.loaded(), ["big", "pinned"]);
}

/// A `preload` request through the engine: the real modules, one answer per
/// model, no peak recorded for it.
#[test]
fn a_preload_request_answers_per_model() {
    let (e, buf) = engine(Config::default(), vec![]);
    let j = e.register(1).unwrap();
    e.run(&j, Command::Preload(effectcraft_ml_protocol::PreloadParams { models: ids(&["not-a-model"]) }));
    let Event::Done(d) = last(&buf) else { panic!("{:?}", buf.events()) };
    let r: effectcraft_ml_protocol::PreloadReply = d.decode().unwrap();
    assert_eq!(r.failed.iter().map(|f| (f.id.as_str(), f.error.as_str())).collect::<Vec<_>>(), [("not-a-model", crate::preload::NOT_OURS)]);
    assert!(!e.preloading.load(Ordering::SeqCst), "the preload's room rule ends with it");
    assert!(lock(&e.costs).models.is_empty(), "no peak recorded for a preload");
}


/// The Whisper batch: 3 GB free (the reserve 0.5 GB) and a measured 1 GB peak at
/// batch 4 give 4; what the loaded model's arena already holds counts as free.
#[test]
fn batch_is_sized_from_the_cost_table() {
    let (e, gpu) = gpu_engine(&["whisper-x"]);
    gpu.store(7 * GB, Ordering::SeqCst);
    lock(&e.costs).note_peak("whisper-x", memory::Bucket::Batch(4), GB, 900, true, 1);
    assert_eq!(e.speech_batch("whisper-x", true), 4);
    // Measured at 8 too, but 8 needs 4 GB: still 4. Room for it: 8.
    lock(&e.costs).note_peak("whisper-x", memory::Bucket::Batch(8), 4 * GB, 1200, true, 1);
    assert_eq!(e.speech_batch("whisper-x", true), 4);
    gpu.store(5 * GB, Ordering::SeqCst);
    assert_eq!(e.speech_batch("whisper-x", true), 8);
}

/// Nothing measured: 8 on CUDA, 1 on the CPU.
#[test]
fn no_measurement_means_eight_on_cuda() {
    let (e, _) = gpu_engine(&[]);
    assert_eq!(e.speech_batch("whisper-x", true), 8);
    assert_eq!(e.speech_batch("whisper-x", false), 1);
    let (cpu, _) = engine(Config::default(), vec![]);
    assert_eq!(cpu.speech_batch("whisper-x", true), 8, "no probe, nothing measured");
}

/// `recognise` runs at the batch its level allows: an `oom` at 8 retries once at
/// 4 (level 1), which is recorded for the model, and the next job starts at 4.
#[test]
fn an_oom_at_batch_8_retries_at_4() {
    let (e, _) = gpu_engine(&[]);
    let cmd = command(r#"{"id":1,"cmd":"recognise","audio":"a.wav"}"#);
    let levels = e.levels_for(&cmd, None).expect("recognise has levels");
    assert_eq!((levels.cmd, levels.count, levels.key.as_str()), ("recognise", 3, "whisper-large-v3-turbo"));
    let job = e.register(1).unwrap();
    let mut seen = vec![];
    let r = e.run_levels(&job, &levels, &mut None, || {
        let batch = crate::speech::whisper::rounds::batch_at(8, job.level());
        seen.push(batch);
        if batch == 8 { Err(oom()) } else { Ok(batch) }
    });
    assert_eq!(r, Ok(4));
    assert_eq!(seen, [8, 4]);
    assert_eq!(job.level(), 1);
    assert_eq!(lock(&e.costs).level("whisper-large-v3-turbo", memory::Bucket::One), 1);
    let last = e.memory().last_oom_retry.expect("the retry");
    assert_eq!((last.cmd.as_str(), last.detail.as_str(), last.ok), ("recognise", "4 windows at a time", true));
    let job = e.register(2).unwrap();
    assert_eq!(e.run_levels(&job, &levels, &mut None, || Ok::<u8, JobError>(crate::speech::whisper::rounds::batch_at(8, job.level()))), Ok(4));
}

/// A job that decoded in batches keeps its peak under its batch size, not under
/// its command's bucket.
#[test]
fn a_batched_jobs_peak_goes_under_its_batch() {
    let (e, gpu, reads) = gpu_engine_counted(&["whisper-x"]);
    begin_frame(&e);
    lock(&e.job_loads).push(0);
    e.gpu_runs.fetch_add(1, Ordering::SeqCst);
    let mut w = e.admit(&command(r#"{"id":1,"cmd":"recognise","audio":"a.wav"}"#)).expect("a GPU: watched");
    drop(load(&e, &gpu, "whisper-x", 2 * GB));
    gpu.fetch_add(GB, Ordering::SeqCst);
    wait_for_samples(&reads);
    gpu.fetch_sub(GB, Ordering::SeqCst);
    let job = e.register(1).unwrap();
    job.set_batch(4);
    w.set_bucket(job.batch_bucket().expect("a batch bucket"));
    e.record(w, true);
    lock(&e.job_models).pop();
    lock(&e.job_loads).pop();
    assert_eq!(lock(&e.costs).peak("whisper-x", memory::Bucket::Batch(4)).map(|p| p.bytes), Some(GB));
    assert_eq!(lock(&e.costs).peak("whisper-x", memory::Bucket::One), None);
    job.set_batch(0);
    assert_eq!(job.batch_bucket(), None);
}


/// A model run that ends only when it is stopped (or after 10 s).
struct FakeRun(AtomicBool);

impl inflight::Stop for FakeRun {
    fn stop(&self) {
        self.0.store(true, Ordering::SeqCst);
    }
}

/// A runner whose job runs one [`FakeRun`] the way an ONNX run registers, and records whether it
/// was stopped.
fn stoppable_runner(e: &Engine, stopped: Arc<Mutex<Vec<bool>>>) {
    e.set_runner(Arc::new(move |_: &Engine, _: &Job, _: Command| {
        let run = Arc::new(FakeRun(AtomicBool::new(false)));
        let live = inflight::begin(run.clone());
        let t0 = Instant::now();
        while !run.0.load(Ordering::SeqCst) && t0.elapsed() < Duration::from_secs(10) {
            std::thread::sleep(Duration::from_millis(5));
        }
        let r: Result<(), JobError> = if live.stopped() { Err(JobError::internal("Exiting due to terminate flag being set to true.")) } else { Ok(()) };
        stopped.lock().unwrap().push(matches!(crate::vision::onnx::stopped_as_cancel(r, &live), Err(JobError::Cancelled)));
    }));
}

/// `cancel(id)` stops the job's model run in flight (not at its next checkpoint):
/// it returns within a second as a cancel, not a model error, and nothing stays registered.
#[test]
fn a_cancel_stops_the_running_model() {
    let (e, _) = engine(Config::default(), vec![]);
    let stopped: Arc<Mutex<Vec<bool>>> = Arc::default();
    stoppable_runner(&e, stopped.clone());
    let job = e.register(41).unwrap();
    let t = {
        let (e, job) = (e.clone(), job.clone());
        std::thread::spawn(move || e.run_job(&job, Command::Hello(HelloParams::default())))
    };
    std::thread::sleep(Duration::from_millis(200));
    let t0 = Instant::now();
    e.cancel(41);
    t.join().unwrap();
    assert!(t0.elapsed() < Duration::from_secs(1), "{:?}", t0.elapsed());
    assert_eq!(*stopped.lock().unwrap(), [true], "a terminated run is a cancel");
    assert_eq!(inflight::live_runs_of(&job.cancel), 0);
    // `cancel_all` (and so "input closed") stops a running model too.
    let job = e.register(42).unwrap();
    let t = {
        let (e, job) = (e.clone(), job.clone());
        std::thread::spawn(move || e.run_job(&job, Command::Hello(HelloParams::default())))
    };
    std::thread::sleep(Duration::from_millis(200));
    let t0 = Instant::now();
    e.cancel_all();
    t.join().unwrap();
    assert!(t0.elapsed() < Duration::from_secs(1), "{:?}", t0.elapsed());
    assert_eq!(*stopped.lock().unwrap(), [true, true]);
}

/// A run outside a cancelled job is never stopped, and the next request after a
/// cancel runs to its end (each run has options of its own).
#[test]
fn the_next_run_after_a_cancel_succeeds() {
    let (e, _) = engine(Config::default(), vec![]);
    let job = e.register(51).unwrap();
    e.cancel(51);
    // A run that starts for a job cancelled already stops at once.
    let first = inflight::scoped(&job.cancel, || inflight::begin(Arc::new(FakeRun(AtomicBool::new(false)))).stopped());
    assert!(first);
    // The next job's run is untouched, and so is a run outside any job.
    let next = e.register(52).unwrap();
    let run = Arc::new(FakeRun(AtomicBool::new(false)));
    let live = inflight::scoped(&next.cancel, || inflight::begin(run.clone()));
    e.cancel(51);
    assert!(!live.stopped() && !run.0.load(Ordering::SeqCst));
    assert!(matches!(crate::vision::onnx::stopped_as_cancel(Ok::<u8, JobError>(7), &live), Ok(7)));
    assert!(matches!(crate::vision::onnx::stopped_as_cancel(Err::<u8, _>(JobError::internal("bad graph")), &live), Err(JobError::Failed(..))));
    let outside = inflight::begin(Arc::new(FakeRun(AtomicBool::new(false))));
    e.cancel_all();
    assert!(!outside.stopped());
    assert!(live.stopped(), "cancel_all reaches the registered run");
}
