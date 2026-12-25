//! The memory profile on fake machines.

use std::sync::atomic::AtomicU64;

use super::*;
use crate::plan::Levels;
use crate::profile::{AiMemory, DeviceFacts, MemoryProfile};
use crate::testutil::spec;
use effectcraft_ml_protocol::{HelloParams, Vram};

const GIB: u64 = 1024 * 1024 * 1024;
/// An RTX 5060 Ti 16 GB's `cudaMemGetInfo` total.
const RTX_5060_TI: u64 = 17_094_475_776;

/// A model that holds `.0` bytes of the fake GPU `.1` until dropped.
struct Fake(u64, Arc<AtomicU64>);

impl Drop for Fake {
    fn drop(&mut self) {
        self.1.fetch_sub(self.0, Ordering::SeqCst);
    }
}

/// An engine on a fake GPU of `total` bytes sized as `facts`, with ONNX entries `ids` of 1 GiB
/// files (planned at 2.5 GiB each before they are measured).
fn machine(total: u64, facts: DeviceFacts, ids: &[&str]) -> (Arc<Engine>, Arc<AtomicU64>) {
    let sized: Vec<(&str, u64)> = ids.iter().map(|id| (*id, GIB)).collect();
    machine_sized(total, facts, &sized)
}

/// [`machine`] with ONNX entries of the given file sizes.
fn machine_sized(total: u64, facts: DeviceFacts, ids: &[(&str, u64)]) -> (Arc<Engine>, Arc<AtomicU64>) {
    let used = Arc::new(AtomicU64::new(0));
    let mut r = Registry::default();
    for (id, size) in ids {
        r.add(ModelSpec { size: *size, ..spec(id, b"") }).unwrap();
    }
    let u = used.clone();
    let e = Engine::new(Config::default(), Device::cpu(), r, Sink::new(Box::new(crate::testutil::Buf::default())))
        .with_vram_probe(Arc::new(move || Some(Vram { total, free: total.saturating_sub(u.load(Ordering::SeqCst)) })))
        .with_facts(facts);
    (Arc::new(e), used)
}

fn load(e: &Engine, gpu: &Arc<AtomicU64>, id: &str, bytes: u64, before: impl FnOnce()) -> Arc<Fake> {
    e.model(id, || {
        before();
        gpu.fetch_add(bytes, Ordering::SeqCst);
        Ok((Fake(bytes, gpu.clone()), bytes))
    })
    .unwrap()
}

/// The 16 GB invariant at the engine: the profile of the user's card is today's, field by field,
/// and so are the reserve, the budget and the sizes the engine reads from it.
#[test]
fn a_16_gb_card_runs_with_todays_values() {
    let (e, _) = machine(RTX_5060_TI, DeviceFacts::cuda(RTX_5060_TI), &[]);
    let p = e.profile();
    assert_eq!(p, MemoryProfile::default());
    assert_eq!(e.budget(), memory::DEFAULT_BUDGET);
    assert_eq!(e.margin(), memory::MARGIN);
    assert_eq!(e.reserve(RTX_5060_TI), memory::Budget::Permille(850).reserve(RTX_5060_TI));
    assert_eq!(e.speech_batch("whisper", true), memory::BATCHES[0]);
    let job = e.register(1).unwrap();
    let levels = Levels { cmd: "upscale", count: 3, key: "compact-fp16".into(), bucket: Bucket::P1080 };
    assert_eq!(e.run_levels(&job, &levels, &mut None, || Ok::<u8, JobError>(job.level())), Ok(0), "whole frames first");
    let h = e.hello();
    assert_eq!(h.vram_budget, Some(memory::DEFAULT_BUDGET.bytes(RTX_5060_TI)));
    let s = h.profile.unwrap();
    assert_eq!(s.label, "16 GB dedicated (CUDA)");
    assert_eq!((s.setting.as_str(), s.device.as_str(), s.upscale_start, s.whisper_batch, s.max_resident, s.preload), ("automatic", "cuda", 0, 8, None, true));
    assert!(!e.warn_if_over_budget("upscale", 10 * GIB), "no early warning at 16 GB");
}

/// A 4 GB card starts upscales at the smallest tile and Whisper at one window at a time; a level
/// the cost table recorded still wins.
#[test]
fn a_4_gb_card_starts_small() {
    let (e, _) = machine(4 * GIB, DeviceFacts::cuda(4 * GIB), &[]);
    let job = e.register(1).unwrap();
    let levels = Levels { cmd: "upscale", count: 3, key: "compact-fp16".into(), bucket: Bucket::P1080 };
    assert_eq!(e.run_levels(&job, &levels, &mut None, || Ok::<u8, JobError>(job.level())), Ok(3), "256 px tiles");
    assert_eq!(crate::plan::level_label("upscale", 3), "256 px tiles");
    e.note_level_for_tests("compact-fp16", Bucket::P1080, 1);
    assert_eq!(e.run_levels(&job, &levels, &mut None, || Ok::<u8, JobError>(job.level())), Ok(1), "the recorded level wins");
    assert_eq!(e.speech_batch("whisper", true), 1);
    assert_eq!(e.profile().align_batch, 1);
    assert!(e.warn_if_over_budget("upscale", 4 * GIB));
    assert!(!e.warn_if_over_budget("upscale", GIB));
}

/// regression: an 8-12 GB card (the 2080 Ti's 11 GB) starts upscales at
/// level 1 (1024 px tiles), which for 4xBHI (it starts in 1024 px tiles, its level 1 is 512 px)
/// started it one size smaller than every other upscaler and than in earlier versions (slower: 11.9 vs
/// 9.3 s a 1080p frame). It starts in its own 1024 px level now; the others and the 16 GB / 4 GB
/// starts are unchanged.
#[test]
fn a_capped_upscaler_starts_in_the_profiles_tile_size() {
    let start = |total: u64, key: &str| {
        let (e, _) = machine(total, DeviceFacts::cuda(total), &[]);
        let job = e.register(1).unwrap();
        let levels = Levels { cmd: "upscale", count: 3, key: key.into(), bucket: Bucket::P1080 };
        let level = e.run_levels(&job, &levels, &mut None, || Ok::<u8, JobError>(job.level())).unwrap();
        (level, crate::plan::job_level_label("upscale", key, level))
    };
    assert_eq!(start(11 * GIB, "compact-fp16"), (1, "1024 px tiles".to_string()));
    assert_eq!(start(11 * GIB, "bhi_realplksr-fp16"), (0, "1024 px tiles".to_string()));
    assert_eq!(start(RTX_5060_TI, "bhi_realplksr-fp16"), (0, "1024 px tiles".to_string()));
    assert_eq!(start(RTX_5060_TI, "compact-fp16"), (0, "whole frames".to_string()));
    assert_eq!(start(4 * GIB, "bhi_realplksr-fp16"), (3, "256 px tiles".to_string()), "no retry at the same size");
    assert_eq!(start(4 * GIB, "compact-fp16"), (3, "256 px tiles".to_string()));
    assert_eq!(crate::plan::job_start_level("upscale", "nope-fp16", 1), 1, "an unknown model: the profile's level");
    assert_eq!(crate::plan::job_start_level("restore", "scunet-fp32", 0), 0);
}

/// The early warning is logged once per command (a per-frame job would
/// write a line per frame), the last one is reported in `hello` / `memory`, and a changed AI
/// memory setting forgets it.
#[test]
fn the_early_warning_is_logged_once_per_command_and_reported() {
    let mut seen = super::machine::OverBudget::default();
    assert!(seen.note("upscale", 4 * GIB, "a"), "the first one is logged");
    assert!(!seen.note("upscale", 4 * GIB, "b"), "the same plan again is not");
    assert!(!seen.note("upscale", 3 * GIB, "c"));
    assert!(seen.note("upscale", 5 * GIB, "d"), "a bigger plan of it is");
    assert!(seen.note("depth", GIB, "e"), "another command is");

    let (e, _) = machine(4 * GIB, DeviceFacts::cuda(4 * GIB), &[]);
    assert_eq!((e.hello().over_budget, e.memory().over_budget), (None, None));
    for _ in 0..3 {
        assert!(e.warn_if_over_budget("upscale", 4 * GIB));
    }
    let line = e.memory().over_budget.expect("reported by memory");
    assert!(line.starts_with("upscale plans ") && line.contains("but this machine's AI budget is"), "{line}");
    assert_eq!(e.hello().over_budget.as_deref(), Some(line.as_str()));
    assert!(!e.warn_if_over_budget("upscale", GIB), "a job that fits isn't named");
    assert_eq!(e.memory().over_budget.as_deref(), Some(line.as_str()));
    e.set_ai_memory(AiMemory::Generous);
    assert_eq!(e.memory().over_budget, None, "the budget changed: the old line is forgotten");
}

/// A 4 GB card loads a second model only after unloading the first (before the load, not after
/// running out of memory); a model a job holds stays.
#[test]
fn a_4_gb_card_keeps_one_model() {
    let (e, gpu) = machine(4 * GIB, DeviceFacts::cuda(4 * GIB), &["a", "b"]);
    drop(load(&e, &gpu, "a", GIB / 2, || {}));
    let seen = Arc::new(Mutex::new(Vec::new()));
    let s = seen.clone();
    let e2 = e.clone();
    drop(load(&e, &gpu, "b", GIB / 2, move || *s.lock().unwrap() = e2.loaded()));
    assert_eq!(*seen.lock().unwrap(), Vec::<String>::new(), "a was gone before b loaded");
    assert_eq!(e.loaded(), ["b"]);
    assert!(e.hello().last_eviction.is_some_and(|l| l.contains("at most 1 model")));
    // b held by a job: loading a doesn't unload it (nothing else to unload: both stay).
    let held = load(&e, &gpu, "b", GIB / 2, || {});
    drop(load(&e, &gpu, "a", GIB / 2, || {}));
    assert_eq!(e.loaded(), ["a", "b"]);
    drop(held);
}

/// A 32 GB card keeps two models whose sum fits without unloading either.
#[test]
fn a_32_gb_card_keeps_two_models() {
    let (e, gpu) = machine(32 * GIB, DeviceFacts::cuda(32 * GIB), &["a", "b"]);
    assert_eq!(e.budget(), memory::Budget::Permille(900));
    assert_eq!(e.margin(), GIB);
    drop(load(&e, &gpu, "a", 8 * GIB, || {}));
    drop(load(&e, &gpu, "b", 8 * GIB, || {}));
    assert_eq!(e.loaded(), ["a", "b"]);
    assert_eq!(e.hello().evictions, 0);
    assert_eq!(e.speech_batch("whisper", true), 8);
}

/// Without CUDA the preemption guard reads RAM: available less the editor's share and the
/// margin; without a RAM probe there is still no guard.
#[test]
fn the_preemption_guard_works_without_cuda() {
    let (plain, _) = crate::testutil::engine(Config::default(), vec![]);
    assert_eq!(plain.room_for_nested(), None);
    let free = Arc::new(AtomicU64::new(10 * GIB));
    let f = free.clone();
    let probe: Probe = Arc::new(move || Some(Vram { total: 16 * GIB, free: f.load(Ordering::SeqCst) }));
    let e =
        Engine::new(Config { gpu_shared: true, ..Config::default() }, Device::cpu(), Registry::default(), Sink::new(Box::new(crate::testutil::Buf::default())))
            .with_ram_probe(probe);
    let p = e.profile();
    assert_eq!(p.label, "integrated graphics, AI on the CPU (16 GB RAM)");
    assert_eq!(p.editor_share, 3 * GIB);
    assert_eq!(e.room_for_nested(), Some(10 * GIB - 3 * GIB - memory::MARGIN));
    free.store(2 * GIB, Ordering::SeqCst);
    assert_eq!(e.room_for_nested(), Some(0), "less than the editor's share: no room");
    let s = e.profile_summary();
    assert_eq!((s.device.as_str(), s.budget), ("cpu", p.ram_budget.unwrap()));
}

/// `hello`'s `aiMemory` switches the profile (the label stays the machine's); an unknown value
/// changes nothing.
#[test]
fn hello_carries_the_ai_memory_setting() {
    let (e, _) = machine(16 * GIB, DeviceFacts::cuda(16 * GIB), &[]);
    let job = e.register(7).unwrap();
    e.run(&job, Command::Hello(HelloParams { ai_memory: Some("conservative".into()), ..HelloParams::default() }));
    let p = e.profile();
    assert_eq!(p.setting, AiMemory::Conservative);
    assert!(matches!(p.budget, memory::Budget::Bytes(_)));
    assert_eq!(e.hello().profile.unwrap().setting, "conservative");
    e.set_ai_memory_text("lots");
    assert_eq!(e.profile().setting, AiMemory::Conservative);
    e.set_ai_memory(AiMemory::Automatic);
    assert_eq!(e.profile(), MemoryProfile { label: "16 GB dedicated (CUDA)".into(), ..MemoryProfile::default() });
    // `runtime.json`'s budget wins over the profile's.
    let e = Engine::new(
        Config { vram_budget: Some(memory::Budget::Permille(700)), ..Config::default() },
        Device::cpu(),
        Registry::default(),
        Sink::new(Box::new(crate::testutil::Buf::default())),
    )
    .with_vram_probe(Arc::new(|| Some(Vram { total: 16 * GIB, free: 16 * GIB })))
    .with_facts(DeviceFacts::cuda(16 * GIB));
    assert_eq!(e.budget(), memory::Budget::Permille(700));
    assert_eq!(e.profile_summary().budget, memory::Budget::Permille(700).bytes(16 * GIB));
}

/// A small machine's profile turns `preload` off: each model answers why.
#[test]
fn a_small_machine_does_not_preload() {
    let (e, _) = machine(4 * GIB, DeviceFacts::cuda(4 * GIB), &["a"]);
    let job = e.register(1).unwrap();
    let r = crate::preload::preload_with(&e, &job, &["a".to_string()], &[]).unwrap();
    assert!(r.loaded.is_empty());
    assert!(r.failed[0].error.starts_with(crate::preload::NO_PRELOAD), "{:?}", r.failed);
    assert!(r.failed[0].error.contains("4 GB dedicated"));
}

/// A job that runs two models in turn (a restore chain, one request per
/// frame) keeps both on a one-model machine instead of reloading them every frame; another job's
/// load still unloads them first.
#[test]
fn a_small_machine_keeps_the_running_jobs_own_models() {
    let (e, gpu) = machine(4 * GIB, DeviceFacts::cuda(4 * GIB), &["a", "b", "c"]);
    for _ in 0..3 {
        lock(&e.job_models).push(Vec::new());
        drop(load(&e, &gpu, "a", GIB / 4, || {}));
        drop(load(&e, &gpu, "b", GIB / 4, || {}));
        lock(&e.job_models).pop();
    }
    assert_eq!(e.loaded(), ["a", "b"]);
    assert_eq!(e.hello().evictions, 0, "nothing reloaded frame after frame");
    lock(&e.job_models).push(Vec::new());
    drop(load(&e, &gpu, "c", GIB / 4, || {}));
    lock(&e.job_models).pop();
    assert_eq!(e.loaded(), ["c"], "the next job's model: one at a time again");
}

/// A VRAM allowance under the profile's budget shrinks the worker's budget (and so its reserve,
/// `hello`'s budget and the pins' cap, a share of it); `{}` gives today's values back. Within
/// `runtime.json`'s budget the smaller of the two wins.
#[test]
fn a_vram_allowance_below_the_profile_shrinks_the_budget() {
    use effectcraft_ml_protocol::Allowance;
    let (e, _) = machine(RTX_5060_TI, DeviceFacts::cuda(RTX_5060_TI), &[]);
    let medium = Allowance { vram: Some(12 * GIB), editor_vram: Some(3 * GIB), gpu_percent: Some(80), cpu_threads: Some(12), ..Allowance::default() };
    let job = e.register(1).unwrap();
    e.run(&job, Command::Hello(HelloParams { allowance: Some(medium), ..HelloParams::default() }));
    assert_eq!(e.allowance(), medium);
    assert_eq!(e.budget(), memory::Budget::Bytes(9 * GIB));
    assert!(e.reserve(RTX_5060_TI) >= RTX_5060_TI - 9 * GIB, "the reserve keeps the rest free");
    assert_eq!(e.hello().vram_budget, Some(9 * GIB));
    assert!(e.hello().profile.unwrap().label.contains("capped at 9.0 GB"));
    assert_eq!(e.cpu_threads(), Some(12));
    // Automatic again: today's values exactly.
    e.set_allowance(Allowance::default());
    assert_eq!(e.profile(), MemoryProfile::default());
    assert_eq!(e.budget(), memory::DEFAULT_BUDGET);
    assert_eq!(e.cpu_threads(), None);
    // A worker started with an allowance is sized within it from the start; `runtime.json`'s
    // larger budget doesn't lift the cap, a smaller one stays.
    let start = |vram_budget| {
        Engine::new(
            Config { vram_budget, allowance: medium, ..Config::default() },
            Device::cpu(),
            Registry::default(),
            Sink::new(Box::new(crate::testutil::Buf::default())),
        )
        .with_vram_probe(Arc::new(|| Some(Vram { total: 16 * GIB, free: 16 * GIB })))
        .with_facts(DeviceFacts::cuda(16 * GIB))
    };
    assert_eq!(start(None).budget(), memory::Budget::Bytes(9 * GIB));
    assert_eq!(start(Some(memory::Budget::Permille(900))).budget(), memory::Budget::Bytes(9 * GIB));
    // And `hello`'s budget says so (it said runtime.json's 14.4 GB).
    assert_eq!(start(Some(memory::Budget::Permille(900))).profile_summary().budget, 9 * GIB);
    assert_eq!(start(Some(memory::Budget::Bytes(4 * GIB))).budget(), memory::Budget::Bytes(4 * GIB));
}

/// The GPU % duty cycle on a fake clock: at 50 % ten back-to-back 100 ms requests take about
/// twice as long as the work; at 100 % nothing rests; a share raised during a rest ends it.
#[test]
fn the_gpu_share_paces_back_to_back_requests() {
    use effectcraft_ml_protocol::Allowance;
    use std::cell::Cell;
    use std::time::Duration;
    let (e, _) = machine(16 * GIB, DeviceFacts::cuda(16 * GIB), &[]);
    let clock = Cell::new(Duration::ZERO);
    let work = Duration::from_millis(100);
    let run = |e: &Engine| {
        let t0 = clock.get();
        for _ in 0..10 {
            clock.set(clock.get() + work);
            e.rest_after(work, &mut |d| clock.set(clock.get() + d));
        }
        clock.get() - t0
    };
    assert_eq!(run(&e), Duration::from_secs(1), "Automatic: no rest");
    e.set_allowance(Allowance { gpu_percent: Some(50), ..Allowance::default() });
    assert_eq!(run(&e), Duration::from_secs(2), "50 %: twice the wall time");
    e.set_allowance(Allowance { gpu_percent: Some(80), ..Allowance::default() });
    assert_eq!(run(&e), Duration::from_millis(1250));
    // A long rest is taken in steps: raising the share to 100 % mid-rest ends it.
    e.set_allowance(Allowance { gpu_percent: Some(10), ..Allowance::default() });
    let mut steps = 0;
    let rested = e.rest_after(Duration::from_secs(1), &mut |_| {
        steps += 1;
        if steps == 3 {
            e.set_allowance(Allowance::default());
        }
    });
    assert_eq!(rested, Duration::from_millis(300));
    // `quit` closes the queue: no rest holds the worker's exit (the host
    // kills it 2 s after `quit`, before it saved its costs).
    e.set_allowance(Allowance { gpu_percent: Some(10), ..Allowance::default() });
    assert_eq!(e.rest_after(Duration::from_secs(1), &mut |_| {}), Duration::from_secs(9));
    e.sched.close();
    assert_eq!(e.rest_after(Duration::from_secs(1), &mut |_| {}), Duration::ZERO);
}

/// CPU % sets the threads of new ONNX Runtime sessions; GMFSS's one thread stays.
#[test]
fn the_cpu_share_sets_the_session_threads() {
    use crate::vision::onnx::{FRAME_ARENA, Tuning, with_threads};
    let (e, _) = machine(16 * GIB, DeviceFacts::cuda(16 * GIB), &[]);
    assert_eq!(with_threads(FRAME_ARENA, e.cpu_threads()), FRAME_ARENA, "Automatic: ONNX Runtime's default");
    e.set_allowance(effectcraft_ml_protocol::Allowance { cpu_threads: Some(6), ..Default::default() });
    assert_eq!(with_threads(FRAME_ARENA, e.cpu_threads()).intra_threads, 6);
    let gmfss = Tuning { intra_threads: 1, ..Tuning::default() };
    assert_eq!(with_threads(gmfss, e.cpu_threads()).intra_threads, 1);
}

/// Sidon's two networks at their installed sizes (`models.rs`).
const SIDON: [(&str, u64); 2] = [(crate::audio::enhance::SIDON_FE, 795_637_047), (crate::audio::enhance::SIDON_DEC, 209_854_925)];

/// An `enhance` request (Sidon, the default engine).
fn sidon_cmd() -> Command {
    match effectcraft_ml_protocol::Message::parse(r#"{"id":1,"cmd":"enhance","input":"a.wav","output":"b.wav"}"#) {
        Ok(effectcraft_ml_protocol::Message::Request(r)) => r.command,
        other => panic!("{other:?}"),
    }
}

/// regression: on a 6 GB card the first Sidon job planned its 96 s chunk's 9.3 GB,
/// almost twice what the card's jobs may take, so it spilled for minutes. It now plans a chunk that
/// fits the room (48 s at 6 GB; a 4 GB card plans 48 s too, over its room: warned, it fails fast);
/// the 16 GB card keeps the 96 s plan.
#[test]
fn a_small_card_plans_sidon_within_its_room() {
    use crate::audio::enhance::{FIRST_NEED_SIDON, SIDON_NEED};
    let (e, _) = machine_sized(6 * GIB, DeviceFacts::cuda(6 * GIB), &SIDON);
    let room = e.job_vram().unwrap();
    let need = crate::plan::plan(&e, &sidon_cmd()).unwrap().need;
    assert!(need <= room, "6 GB: plans {need} in {room}");
    let (e, _) = machine_sized(4 * GIB, DeviceFacts::cuda(4 * GIB), &SIDON);
    assert_eq!(crate::plan::plan(&e, &sidon_cmd()).unwrap().need, SIDON_NEED[1]);
    let (e, _) = machine_sized(RTX_5060_TI, DeviceFacts::cuda(RTX_5060_TI), &SIDON);
    assert_eq!(crate::plan::plan(&e, &sidon_cmd()).unwrap().need, FIRST_NEED_SIDON);
}

/// regression: a one-model card unloaded a big model (Whisper, 1.6 GB) to load a
/// tiny one (ECAPA, 83 MB) and back, each reload from disk. Models under 256 MiB neither count
/// nor go; a second big one still replaces the first.
#[test]
fn a_tiny_model_stays_beside_a_big_one_on_a_small_card() {
    let (e, gpu) = machine_sized(6 * GIB, DeviceFacts::cuda(6 * GIB), &[("big", GIB), ("tiny", 83_000_000), ("other", GIB)]);
    drop(load(&e, &gpu, "big", 1_600_000_000, || {}));
    drop(load(&e, &gpu, "tiny", 83_000_000, || {}));
    assert_eq!(e.loaded(), ["big", "tiny"], "the tiny one didn't unload the big one");
    drop(load(&e, &gpu, "big", 1_600_000_000, || {}));
    assert_eq!(e.hello().evictions, 0);
    drop(load(&e, &gpu, "other", 1_600_000_000, || {}));
    assert_eq!(e.loaded(), ["other", "tiny"], "a big one still replaces the big one");
}

fn oom() -> JobError {
    JobError::Failed(effectcraft_ml_protocol::ErrorKind::Oom, "CUDA_ERROR_OUT_OF_MEMORY".into())
}

/// On the 16 GB card Sidon has no retry levels: an out-of-memory comes
/// back as it did, nothing is recorded, and the next job still runs 96 s chunks.
#[test]
fn a_16_gb_card_gives_sidon_no_levels() {
    use crate::audio::enhance::{SIDON_DEC, SIDON_FE};
    let (e, _) = machine_sized(RTX_5060_TI, DeviceFacts::cuda(RTX_5060_TI), &SIDON);
    let cmd = sidon_cmd();
    let levels = e.levels_for(&cmd, None);
    assert_eq!(levels, None);
    let job = e.register(1).unwrap();
    // What `Engine::run` does with no levels: the attempt alone.
    let r: Result<(), JobError> = match &levels {
        Some(l) => e.run_levels(&job, l, &mut None, || Err(oom())),
        None => Err(oom()),
    };
    assert_eq!(r, Err(oom()));
    let key = crate::costs::job_key(&[SIDON_FE.to_string(), SIDON_DEC.to_string()]);
    assert_eq!(lock(&e.costs).level(&key, Bucket::One), 0, "no level recorded");
    assert_eq!(e.start_level("enhance", &key, Bucket::One), 0);
    assert_eq!(job.level(), 0);
}

/// A 6 GB card starts Sidon at 48 s chunks (its room; an out-of-memory there has
/// no smaller level and fails as it did); an 11 GB card starts at 96 s, retries at 48 s after an
/// out-of-memory and starts there from then on; a recorded level smaller than the room's wins, a
/// larger one doesn't.
#[test]
fn a_small_card_starts_sidon_at_the_chunk_its_room_fits() {
    use crate::audio::enhance::SIDON_NEED;
    let (e, _) = machine_sized(6 * GIB, DeviceFacts::cuda(6 * GIB), &SIDON);
    let cmd = sidon_cmd();
    let levels = e.levels_for(&cmd, None).expect("Sidon has levels on a 6 GB card");
    assert_eq!((levels.cmd, levels.count, levels.bucket), ("enhance", 1, Bucket::One));
    assert_eq!(crate::plan::plan(&e, &cmd).unwrap().need, SIDON_NEED[1]);
    let job = e.register(1).unwrap();
    let mut seen = vec![];
    let r: Result<usize, JobError> = e.run_levels(&job, &levels, &mut None, || {
        seen.push(job.level());
        Err(oom())
    });
    assert_eq!((seen, r), (vec![1], Err(oom())), "48 s first; nothing smaller");
    // 11 GB: 96 s fits its room; an out-of-memory retries at 48 s and is recorded.
    let (e11, _) = machine_sized(11 * GIB, DeviceFacts::cuda(11 * GIB), &SIDON);
    let l11 = e11.levels_for(&cmd, None).unwrap();
    let job = e11.register(1).unwrap();
    let mut seen = vec![];
    let r = e11.run_levels(&job, &l11, &mut None, || {
        seen.push(job.level());
        if job.level() == 0 { Err(oom()) } else { Ok(crate::audio::sidon::chunk_at(job.level())) }
    });
    assert_eq!((seen, r), (vec![0, 1], Ok(crate::audio::sidon::CHUNK / 2)));
    assert_eq!(e11.start_level("enhance", &l11.key, Bucket::One), 1, "recorded: later jobs start at 48 s");
    let est = e11.expected_cost(SIDON[0].0) + e11.expected_cost(SIDON[1].0);
    // The recorded level starts a fresh peak row (`note_level`): the files' estimate until measured.
    assert_eq!(crate::plan::plan(&e11, &cmd).unwrap().need, est);
    // A level recorded below the room's doesn't lift it.
    e.note_level_for_tests(&levels.key, Bucket::One, 0);
    assert_eq!(e.start_level("enhance", &levels.key, Bucket::One), 1);
    // ClearVoice has none.
    let cv = match effectcraft_ml_protocol::Message::parse(r#"{"id":2,"cmd":"enhance","input":"a.wav","output":"b.wav","engine":"clearvoice"}"#) {
        Ok(effectcraft_ml_protocol::Message::Request(r)) => r.command,
        other => panic!("{other:?}"),
    };
    assert_eq!(e.levels_for(&cv, None), None);
}

/// A card under 8 GiB opens ONNX Runtime sessions with the heuristic search and an
/// arena limit (the job's room less the other loaded models, at most the card less the reserve);
/// 8 GB and 16 GB cards open them exactly as before.
#[test]
fn a_small_card_opens_sessions_that_fail_fast() {
    use crate::vision::onnx::{FRAME_ARENA, MIN_SESSION_LIMIT, Tuning, fail_fast, session_limit};
    // The pure rules.
    assert_eq!(fail_fast(FRAME_ARENA, false, Some(GIB)), FRAME_ARENA);
    let t = fail_fast(FRAME_ARENA, true, Some(4 * GIB));
    assert_eq!(t, Tuning { heuristic_search: true, memory_limit: Some(4 * GIB), ..FRAME_ARENA });
    assert_eq!(fail_fast(Tuning { memory_limit: Some(GIB), ..Tuning::default() }, true, Some(4 * GIB)).memory_limit, Some(GIB), "the smaller limit");
    assert_eq!(fail_fast(Tuning::default(), true, None), Tuning { heuristic_search: true, ..Tuning::default() });
    assert_eq!(session_limit(5 * GIB, GIB, 6 * GIB, GIB), 4 * GIB);
    assert_eq!(session_limit(5 * GIB, 0, 6 * GIB, 2 * GIB), 4 * GIB, "at most the card less the reserve");
    assert_eq!(session_limit(GIB, 2 * GIB, 6 * GIB, GIB), MIN_SESSION_LIMIT);
    // On the engine: 16 GB and 8 GB unchanged.
    for gib in [16, 8] {
        let (e, _) = machine(gib * GIB, DeviceFacts::cuda(gib * GIB), &[]);
        assert_eq!(e.session_tuning(FRAME_ARENA), FRAME_ARENA, "{gib} GB");
        assert_eq!(e.session_tuning(Tuning::default()), Tuning::default());
    }
    let (e, _) = machine(RTX_5060_TI, DeviceFacts::cuda(RTX_5060_TI), &[]);
    assert_eq!(e.session_tuning(FRAME_ARENA), FRAME_ARENA);
    // 6 GB: the room less what is loaded.
    let (e, gpu) = machine(6 * GIB, DeviceFacts::cuda(6 * GIB), &["a"]);
    let room = e.job_vram().unwrap();
    let cap = 6 * GIB - e.reserve(6 * GIB);
    let t = e.session_tuning(FRAME_ARENA);
    assert!(t.heuristic_search && t.shrink_arena);
    assert_eq!(t.memory_limit, Some(room.min(cap)));
    let held = load(&e, &gpu, "a", GIB, || {});
    assert_eq!(e.session_tuning(FRAME_ARENA).memory_limit, Some(room.saturating_sub(GIB).min(cap).max(MIN_SESSION_LIMIT)));
    drop(held);
}

/// The 16 GB card's `hello.profile` is byte for byte what it was: no new
/// field, the same sizes.
#[test]
fn a_16_gb_cards_hello_profile_json_is_unchanged() {
    let (e, _) = machine(RTX_5060_TI, DeviceFacts::cuda(RTX_5060_TI), &[]);
    let json = serde_json::to_string(&e.hello().profile).unwrap();
    let budget = memory::DEFAULT_BUDGET.bytes(RTX_5060_TI);
    assert_eq!(
        json,
        format!(
            r#"{{"label":"16 GB dedicated (CUDA)","setting":"automatic","device":"cuda","budget":{budget},"upscaleStart":0,"whisperBatch":8,"preload":true}}"#
        )
    );
}

/// Regression (2080 Ti as a 4 GB card): Sidon's decoder got a 0.98 GB
/// arena (the room less the encoder's *planned* 2.1 GB, while it held 0.8 GB) and its first
/// allocation failed; ONNX Runtime's arena message ("Available memory of … is smaller than
/// requested bytes of …") was `internal`, so no retry level ran. Now the other models count what
/// they hold (weights and grown arena) and the message is an out-of-memory.
#[test]
fn a_small_cards_second_session_gets_the_room_its_job_left_and_an_arena_refusal_is_oom() {
    use crate::vision::onnx::FRAME_ARENA;
    let m = "Non-zero status code returned while running Conv node. Name:'/Conv' Status Message: bfc_arena.cc:359 onnxruntime::BFCArena::AllocateRawInternal Available memory of 763635456 is smaller than requested bytes of 1628479488";
    assert_eq!(classify(m), effectcraft_ml_protocol::ErrorKind::Oom);
    let (e, gpu) = machine_sized(4 * GIB, DeviceFacts::cuda(4 * GIB), &SIDON);
    let room = e.job_vram().unwrap();
    let held = load(&e, &gpu, SIDON[0].0, SIDON[0].1, || {});
    assert!(lock(&e.models).get(SIDON[0].0).unwrap().cost > SIDON[0].1, "planned above its weights");
    let limit = e.session_tuning(FRAME_ARENA).memory_limit.unwrap();
    assert_eq!(limit, room - SIDON[0].1, "the room less what the encoder holds");
    drop(held);
}

/// regression: the 256 MiB floor applied wherever a resident limit is, so
/// the 16 GB card under a small Hardware Allowance and the CPU-only profile (whose RAM arenas
/// `grown` never measures) changed too. The floor is a small card's rule only: elsewhere the limit
/// counts models as before, and a tiny one still replaces the big one.
#[test]
fn the_resident_floor_is_only_a_small_cards() {
    use effectcraft_ml_protocol::Allowance;
    let ids = [("big", GIB), ("tiny", 83_000_000)];
    let (capped, gpu) = machine_sized(RTX_5060_TI, DeviceFacts::cuda(RTX_5060_TI), &ids);
    capped.set_allowance(Allowance { vram: Some(4 * GIB), ..Allowance::default() });
    assert_eq!(capped.profile().max_resident, Some(1));
    drop(load(&capped, &gpu, "big", 1_600_000_000, || {}));
    drop(load(&capped, &gpu, "tiny", 83_000_000, || {}));
    assert_eq!(capped.loaded(), ["tiny"], "16 GB under a 4 GB allowance: by count, as before");
    let (cpu, gpu) = machine_sized(RTX_5060_TI, DeviceFacts::cpu(Some(8 * GIB), Some(5 * GIB), false), &ids);
    assert_eq!(cpu.profile().max_resident, Some(1));
    drop(load(&cpu, &gpu, "big", 1_600_000_000, || {}));
    drop(load(&cpu, &gpu, "tiny", 83_000_000, || {}));
    assert_eq!(cpu.loaded(), ["tiny"], "the CPU profile: by count, as before");
}

/// regression: on a 6 GB card every chunk of a Voice Isolation Best (or Music) request
/// that runs Fast instead was admitted with Best's 6.4-7.1 GB plan, so admission unloaded the
/// DFN3 graphs the previous chunk had just loaded (and the chunk loaded them again). A request
/// that falls back now has no plan; a card with room keeps Best's.
#[test]
fn a_fallen_back_separation_keeps_the_fast_graphs_loaded() {
    use crate::audio::separate_best::falls_back;
    let parse = |line: &str| match effectcraft_ml_protocol::Message::parse(line) {
        Ok(effectcraft_ml_protocol::Message::Request(r)) => r.command,
        other => panic!("{other:?}"),
    };
    let best = parse(r#"{"id":1,"cmd":"separate","input":"a.wav","output":"v.wav","model":"htdemucs","mode":"best"}"#);
    let music = parse(r#"{"id":2,"cmd":"separate","input":"a.wav","output":"v.wav","model":"htdemucs","mode":"music"}"#);
    let ids = ["htdemucs-vocals", "clearvoice-se", "dfn3-enc"];
    let (e, gpu) = machine(6 * GIB, DeviceFacts::cuda(6 * GIB), &ids);
    assert!(falls_back(&e, true) && falls_back(&e, false));
    assert!(crate::plan::plan(&e, &best).is_none(), "Fast's footing: no plan");
    assert!(crate::plan::plan(&e, &music).is_none());
    drop(load(&e, &gpu, "dfn3-enc", 20_000_000, || {}));
    drop(e.admit(&best));
    assert_eq!(e.loaded(), ["dfn3-enc"], "the previous chunk's graphs stay loaded");
    let (big, _) = machine(22 * GIB, DeviceFacts::cuda(22 * GIB), &ids);
    assert!(!falls_back(&big, true));
    assert!(crate::plan::plan(&big, &best).is_some_and(|p| p.need > 0), "a card with room plans Best");
}
