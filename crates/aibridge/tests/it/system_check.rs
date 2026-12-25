//! The system check's rows and AI feature table, from fake facts: a main-PC card, a
//! Turing card on a 6 GB budget, a CPU-only worker, a fresh PC with no runtime and no worker.

use std::path::PathBuf;

use effectcraft_aibridge::runtime::{RuntimeReport, Source};
use effectcraft_aibridge::setup::system::{self, Card, DecodeRow, Engine, Facts, Hashes, Machine, Place, WindowsDecode};
use effectcraft_ml_protocol::kernels::{KernelProbe, ProbeKind};
use effectcraft_ml_protocol::{HelloReply, ModelKind, ModelStatus, OrtInfo, ProfileSummary};

const GB: u64 = 1 << 30;

fn model(id: &str, size: u64, present: bool, downloadable: bool) -> ModelStatus {
    ModelStatus {
        id: id.into(),
        file: format!("{id}.onnx"),
        kind: ModelKind::Onnx,
        licence: "MIT".into(),
        size,
        present,
        path: None,
        verified: None,
        downloadable,
        loaded: false,
        manual: !downloadable,
        sha256: String::new(),
        frame_weights: false,
    }
}

/// A worker that runs Candle and ONNX Runtime on `card` with `budget` bytes of AI budget.
fn gpu_hello(card: &str, cc: &str, arch: &str, bf16: bool, budget: u64) -> HelloReply {
    let mut h = HelloReply {
        protocol: 1,
        device: format!("cuda:{card}"),
        cuda_build: true,
        ort: OrtInfo { available: true, version: Some("1.28.0".into()), cuda: true, error: None },
        profile: Some(ProfileSummary { label: "dedicated".into(), setting: "automatic".into(), device: "cuda".into(), budget, ..Default::default() }),
        ..Default::default()
    };
    h.kernels.compute_cap = Some(cc.into());
    h.kernels.kernel_arch = Some(arch.into());
    h.kernels.bf16 = Some(bf16);
    h.kernels.kernel_probe = Some(KernelProbe { pass: true, kind: None, reason: None });
    h
}

fn cpu_hello() -> HelloReply {
    HelloReply {
        protocol: 1,
        device: "cpu".into(),
        cuda_build: false,
        ort: OrtInfo { available: true, version: Some("1.28.0".into()), cuda: false, error: Some("a CPU build".into()) },
        ..Default::default()
    }
}

fn runtime(root: Option<PathBuf>) -> RuntimeReport {
    RuntimeReport {
        source: root.clone().map_or(Source::None, Source::LocalAppData),
        root,
        worker: Ok(PathBuf::from(r"C:\Hollistic\effectcraft-ml-worker.exe")),
        missing_dlls: vec![],
        ort_missing: vec![],
        cpu_only: vec![],
        cuda_dlls: vec![],
        cuda_resolved: vec![],
        cuda_bin: None,
        ort: None,
        models_dir: None,
        frame_weights_dir: None,
        problems: vec![],
        device: None,
        versions: None,
    }
}

fn card(name: &str, cc: (u32, u32), vram: u64, cuda: u32) -> Card {
    Card { name: name.into(), pci_bus_id: "00000000:01:00.0".into(), compute: Some(cc), vram: Some(vram), vram_real: Some(vram), cuda_driver: Some(cuda) }
}

fn facts(card: Result<Card, String>, hello: Result<HelloReply, String>, models: Vec<ModelStatus>) -> Facts {
    let models = match &hello {
        Ok(_) => Ok(models),
        Err(e) => Err(e.clone()),
    };
    Facts {
        card,
        decode: Ok(vec![
            DecodeRow { codec: "H.264".into(), variant: "4:2:0 8-bit".into(), ok: true },
            DecodeRow { codec: "H.264".into(), variant: "4:2:0 10-bit".into(), ok: false },
            DecodeRow { codec: "AV1".into(), variant: "4:2:0 8-bit".into(), ok: false },
        ]),
        encode: Ok(vec!["h264".into(), "hevc".into()]),
        windows_decode: Ok(WindowsDecode {
            adapter: "Test GPU (AMD)".into(),
            rows: vec![
                (DecodeRow { codec: "H.264".into(), variant: "8-bit".into(), ok: true }, "Microsoft H264 Video Decoder MFT".into()),
                (DecodeRow { codec: "HEVC".into(), variant: "8-bit".into(), ok: false }, String::new()),
            ],
        }),
        machine: Machine {
            cpu: Some("Test CPU".into()),
            cores: 12,
            ram_total: Some(16 * GB),
            adapter: Some("Test GPU (Dx12, DiscreteGpu)".into()),
            emulation: None,
        },
        runtime: runtime(Some(PathBuf::from(r"C:\rt"))),
        hashes: Hashes::NoRecord,
        hello,
        models,
    }
}

fn status(r: &system::SystemReport, check: &str) -> String {
    r.row(check).map_or_else(|| format!("(no row {check})"), |r| format!("{} {}", r.status, r.detail))
}

#[test]
fn the_main_pc_card_picks_the_main_worker_and_turing_the_sm75_one() {
    let main = system::report(&facts(Ok(card("RTX 5060 Ti", (12, 0), 16 * GB, 13020)), Ok(gpu_hello("RTX 5060 Ti", "12.0", "sm_120a", true, 13 * GB)), vec![]));
    assert!(status(&main, "Compute capability").starts_with("PASS 12.0 (sm_120): the main ML worker"), "{}", status(&main, "Compute capability"));
    assert!(status(&main, "NVIDIA driver").starts_with("PASS supports CUDA 13.2"));
    assert!(status(&main, "Worker kernels").contains("computeCap 12.0, kernelArch sm_120a, bf16 true, kernelProbe: pass"));
    let turing = system::report(&facts(Ok(card("RTX 2080 Ti", (7, 5), 11 * GB, 13000)), Ok(gpu_hello("RTX 2080 Ti", "7.5", "sm_75", false, 9 * GB)), vec![]));
    assert!(status(&turing, "Compute capability").contains("the sm_75 ML worker"), "{}", status(&turing, "Compute capability"));
    assert!(status(&turing, "Worker kernels").contains("bf16 false"));
    let old = system::report(&facts(Ok(card("GTX 1080", (6, 1), 8 * GB, 12080)), Ok(cpu_hello()), vec![]));
    assert!(status(&old, "Compute capability").starts_with("WARN 6.1: older than Turing"));
    assert!(
        status(&old, "NVIDIA driver").starts_with("FAIL supports CUDA 12.8")
            && status(&old, "NVIDIA driver").contains("update the NVIDIA driver to version 580 or newer")
    );
    assert_eq!(old.fails(), 1, "{}", old.text());
}

#[test]
fn codecs_say_what_the_card_does_and_what_falls_back_to_software() {
    let r = system::report(&facts(Ok(card("GTX 1660", (7, 5), 6 * GB, 13000)), Ok(cpu_hello()), vec![]));
    assert_eq!(status(&r, "NVDEC H.264"), "PASS yes (4:2:0 8-bit); in software: 4:2:0 10-bit");
    assert_eq!(status(&r, "NVDEC AV1"), "INFO no: decoded in software");
    assert_eq!(status(&r, "NVDEC VP9"), "INFO no: decoded in software");
    assert_eq!(status(&r, "NVENC HEVC"), "PASS yes");
    assert!(status(&r, "NVENC AV1").starts_with("INFO no AV1 encoder on this card"));
    assert_eq!(status(&r, "CPU"), "INFO Test CPU, 12 threads");
    assert_eq!(status(&r, "RAM"), "INFO 16.0 GB");
}

/// Hollistic: Media Foundation's rows, and the decoder Automatic picks per codec: NVDEC where
/// it decodes, then Windows, then software. Without Media Foundation the row says why.
#[test]
fn windows_decode_rows_and_the_automatic_choice() {
    let mut f = facts(Ok(card("GTX 1660", (7, 5), 6 * GB, 13000)), Ok(cpu_hello()), vec![]);
    let r = system::report(&f);
    assert_eq!(status(&r, "Windows decode H.264"), "PASS yes (8-bit) on Test GPU (AMD), Microsoft H264 Video Decoder MFT");
    assert_eq!(status(&r, "Windows decode HEVC"), "INFO no hardware decoder on Test GPU (AMD)");
    assert_eq!(status(&r, "Hardware decoding (Automatic)"), "INFO H.264: NVIDIA NVDEC · HEVC: software · VP9: software · AV1: software");
    f.decode = Err("no NVIDIA card".into());
    let r = system::report(&f);
    assert_eq!(status(&r, "Hardware decoding (Automatic)"), "INFO H.264: Windows Media Foundation · HEVC: software · VP9: software · AV1: software");
    f.windows_decode = Err("Media Foundation decoding is only wired up on Windows".into());
    let r = system::report(&f);
    assert_eq!(status(&r, "Windows decode"), "INFO unavailable (Media Foundation decoding is only wired up on Windows)");
    assert_eq!(status(&r, "Hardware decoding (Automatic)"), "INFO H.264: software · HEVC: software · VP9: software · AV1: software");
}

/// An NVIDIA card is there but the AI helper runs on the CPU: the "ML worker" row
/// warns and says why the card isn't used (it read "PASS cpu" for a CPU-only helper).
#[test]
fn a_card_the_ai_does_not_use_is_a_warning_with_the_reason() {
    let gtx = || Ok(card("NVIDIA GeForce GTX 1660", (7, 5), 6 * GB, 13000));
    // A CPU-only helper build.
    let r = system::report(&facts(gtx(), Ok(cpu_hello()), vec![]));
    let row = status(&r, "ML worker");
    assert!(
        row.starts_with("WARN the AI runs on the CPU (slow), not on the NVIDIA GeForce GTX 1660: this AI helper was built without graphics card support"),
        "{row}"
    );
    assert_eq!(status(&r, "AI runtime"), "PASS AI runtime: ready (the worker starts with the first AI task)");
    // A CUDA helper started without its CUDA DLLs: the runtime row warns too.
    let why = effectcraft_ml_protocol::cuda_dlls_missing_reason(&["cublas64_13.dll".into()]);
    let mut h = gpu_hello("NVIDIA GeForce GTX 1660", "7.5", "sm_75", false, 5 * GB);
    h.device = "cpu".into();
    h.device_error = Some(why.clone());
    h.kernels.kernel_probe = Some(KernelProbe { pass: false, kind: Some(ProbeKind::Other), reason: Some(why.clone()) });
    let mut f = facts(gtx(), Ok(h.clone()), vec![]);
    f.runtime.cpu_only = vec!["cublas64_13.dll".into()];
    let r = system::report(&f);
    let row = status(&r, "ML worker");
    assert!(row.starts_with(&format!("WARN the AI runs on the CPU (slow), not on the NVIDIA GeForce GTX 1660: {why}")), "{row}");
    assert!(row.contains("Help ▸ AI Add-ons"), "{row}");
    assert!(
        status(&r, "AI runtime").starts_with("WARN AI runtime: the AI models run on the CPU (slow): the graphics card's AI files are missing"),
        "{}",
        status(&r, "AI runtime")
    );
    // The kernel self-test's reason when the worker gave none of its own.
    h.device_error = None;
    h.kernels.kernel_probe = Some(KernelProbe { pass: false, kind: Some(ProbeKind::Arch), reason: Some("kernels not built for this GPU".into()) });
    assert!(status(&system::report(&facts(gtx(), Ok(h), vec![])), "ML worker").contains("GTX 1660: kernels not built for this GPU"));
    // On the card, or no card at all: as before.
    let on = system::report(&facts(gtx(), Ok(gpu_hello("NVIDIA GeForce GTX 1660", "7.5", "sm_75", false, 5 * GB)), vec![]));
    assert!(status(&on, "ML worker").starts_with("PASS cuda:NVIDIA GeForce GTX 1660"), "{}", status(&on, "ML worker"));
    let none = system::report(&facts(Err("nvcuda.dll not found".into()), Ok(cpu_hello()), vec![]));
    assert!(status(&none, "ML worker").starts_with("PASS cpu;"), "{}", status(&none, "ML worker"));
}

#[test]
fn an_emulated_card_shows_both_sizes() {
    let mut c = card("RTX 5060 Ti", (12, 0), 6 * GB, 13020);
    c.vram_real = Some(16 * GB);
    let mut f = facts(Ok(c), Ok(cpu_hello()), vec![]);
    f.machine.emulation = Some("cores 12, RAM 8 GB, VRAM 6 GB".into());
    let r = system::report(&f);
    assert_eq!(status(&r, "Video memory"), "INFO 6.0 GB (emulated; the card has 16.0 GB)");
    assert_eq!(status(&r, "Emulation"), "INFO EFFECTCRAFT_EMULATE: cores 12, RAM 8 GB, VRAM 6 GB");
}

#[test]
fn a_fresh_pc_with_no_card_no_runtime_and_no_worker_reports_without_a_crash() {
    let mut f = facts(Err("nvcuda.dll not found".into()), Err("the ML worker exe was not found".into()), vec![]);
    f.decode = Err("no NVIDIA card".into());
    f.encode = Err("nvEncodeAPI64.dll not found".into());
    f.machine = Machine { cores: 8, ..Default::default() };
    f.runtime = runtime(None);
    f.runtime.worker = Err("the ML worker exe was not found".into());
    let r = system::report(&f);
    assert!(status(&r, effectcraft_aibridge::setup::system::VIDEO_CARD).starts_with("WARN no NVIDIA card"));
    assert!(status(&r, "AI runtime").starts_with("FAIL"));
    assert_eq!(status(&r, "Runtime folder"), "INFO not set up");
    assert!(status(&r, "ML worker").starts_with("FAIL did not answer"));
    assert!(status(&r, "Models folder").starts_with("WARN not set"));
    assert!(status(&r, "Frame weights folder").starts_with("WARN not set"), "no models folder either");
    // With a models folder, unset frame weights are its own (where RIFE is bundled): no warning.
    f.runtime.models_dir = Some((std::env::temp_dir(), true));
    assert!(status(&system::report(&f), "Frame weights folder").starts_with("PASS the models folder's frame-weights"));
    assert!(status(&r, "Direct3D 12 / Vulkan adapter").starts_with("WARN"));
    assert_eq!(r.features.len(), 7);
    assert!(r.features.iter().all(|f| f.place == Place::Unavailable && f.reason.contains("did not answer")), "{:?}", r.features);
    // Text and JSON render too.
    let text = r.text();
    assert!(text.contains("\nFeature         Runs        Why\n"), "{text}");
    assert!(text.contains("\nScene Cuts      unavailable the ML worker did not answer"), "{text}");
    assert_eq!(r.to_json()["features"].as_array().map(Vec::len), Some(7));
}

#[test]
fn features_follow_the_worker_device_and_onnx_runtime() {
    let sets = vec![vec!["m-fp16".to_string()]];
    let models = Ok(vec![model("m-fp16", GB, true, false)]);
    let gpu = Ok(gpu_hello("RTX 5060 Ti", "12.0", "sm_120a", true, 13 * GB));
    let r = system::feature_row("X", Engine::Candle, &sets, &gpu, &models);
    assert_eq!((r.place, r.fits), (Place::Gpu, Some(true)), "{r:?}");
    assert!(r.reason.starts_with("Candle on RTX 5060 Ti"), "{r:?}");
    // A CUDA build whose kernels failed on this card: Candle on the CPU, with the reason.
    let mut h = gpu_hello("GTX 1660", "7.5", "sm_120a", false, 5 * GB);
    h.device = "cpu".into();
    h.device_error = None;
    h.kernels.kernel_probe = Some(KernelProbe { pass: false, kind: Some(ProbeKind::Arch), reason: Some("kernels not built for this GPU".into()) });
    let r = system::feature_row("X", Engine::Candle, &sets, &Ok(h.clone()), &models);
    assert_eq!(r.place, Place::Cpu);
    assert!(r.reason.contains("kernels not built for this GPU"), "{r:?}");
    // ...while ONNX Runtime still runs on CUDA.
    assert_eq!(system::feature_row("X", Engine::Ort, &sets, &Ok(h.clone()), &models).place, Place::Gpu);
    h.ort.cuda = false;
    h.ort.error = Some("cudnn64_9.dll missing".into());
    let r = system::feature_row("X", Engine::Ort, &sets, &Ok(h.clone()), &models);
    assert_eq!(r.place, Place::Cpu);
    assert!(r.reason.contains("cudnn64_9.dll missing"));
    h.ort.available = false;
    assert_eq!(system::feature_row("X", Engine::Ort, &sets, &Ok(h), &models).place, Place::Unavailable);
    // A CPU-only worker build.
    let r = system::feature_row("X", Engine::Candle, &sets, &Ok(cpu_hello()), &models);
    assert_eq!((r.place, r.fits), (Place::Cpu, None));
    assert!(r.reason.contains("a CPU-only worker build"));
}

#[test]
fn features_say_which_model_is_missing_or_downloads() {
    let gpu = Ok(gpu_hello("RTX 5060 Ti", "12.0", "sm_120a", true, 13 * GB));
    let sets = vec![vec!["a-enc".to_string(), "a-dec".to_string()], vec!["b".to_string()]];
    let none = Ok(vec![model("a-enc", GB, true, false), model("b", GB, false, false)]);
    let r = system::feature_row("X", Engine::Ort, &sets, &gpu, &none);
    assert_eq!(r.place, Place::Unavailable);
    assert!(r.reason.contains("model not installed (a-dec)"), "the set missing the fewest files is named: {r:?}");
    let download = Ok(vec![model("b", GB, false, true)]);
    let r = system::feature_row("X", Engine::Ort, &sets, &gpu, &download);
    assert_eq!(r.place, Place::Gpu);
    assert!(r.reason.contains("downloads its model on first use"), "{r:?}");
    let installed = Ok(vec![model("a-enc", GB, true, false), model("a-dec", GB, true, false)]);
    assert!(!system::feature_row("X", Engine::Ort, &sets, &gpu, &installed).reason.contains("download"));
}

#[test]
fn a_6_gb_budget_flags_what_does_not_fit_and_16_gb_fits_it() {
    // A 2.7 GB model set (Generative Fill's size): ONNX Runtime estimates twice the file + 0.5 GB.
    let sets = vec![vec!["fill".to_string()]];
    let models = Ok(vec![model("fill", 2_700_000_000, true, false)]);
    let small = system::feature_row("Generative Fill", Engine::Ort, &sets, &Ok(gpu_hello("GTX 1660", "7.5", "sm_75", false, 5 * GB)), &models);
    assert_eq!((small.place, small.fits), (Place::Gpu, Some(false)), "{small:?}");
    assert!(small.reason.contains("may run out of video memory"), "{small:?}");
    let big = system::feature_row("Generative Fill", Engine::Ort, &sets, &Ok(gpu_hello("RTX 5060 Ti", "12.0", "sm_120a", true, 13 * GB)), &models);
    assert_eq!(big.fits, Some(true), "{big:?}");
    // runtime.json's vramBudget caps the profile's budget.
    let mut h = gpu_hello("RTX 5060 Ti", "12.0", "sm_120a", true, 13 * GB);
    h.vram_budget = Some(5 * GB);
    assert_eq!(system::vram_budget(&h), Some(5 * GB));
    assert_eq!(system::feature_row("Generative Fill", Engine::Ort, &sets, &Ok(h), &models).fits, Some(false));
}

#[test]
fn every_feature_of_the_plan_has_model_sets() {
    let names: Vec<&str> = system::feature_specs().iter().map(|(n, _, _)| *n).collect();
    assert_eq!(names, ["Auto Captions", "Voice Isolation", "Speech Enhance", "Interpolation", "Upscale", "Cutout", "Scene Cuts"]);
    for (n, _, sets) in system::feature_specs() {
        assert!(!sets.is_empty() && sets.iter().all(|s| !s.is_empty()), "{n}");
    }
}

/// The sets name the registry's ids (`ml/src/models.rs`): RIFE's exports
/// (GMFSS Fortuna is gone), Upscale's built-in export is `compact-fp16`.
#[test]
fn the_model_sets_are_the_worker_registry_ids() {
    let specs = system::feature_specs();
    let sets = |name: &str| specs.iter().find(|(n, _, _)| *n == name).map(|(_, _, s)| s.clone()).unwrap_or_default();
    let ids = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<String>>();
    let interp = sets("Interpolation");
    assert!(interp.iter().flatten().all(|id| !id.starts_with("gmfss")), "{interp:?}");
    assert!(interp.contains(&ids(&["rife4.25-fp16"])));
    assert!(sets("Upscale").contains(&ids(&["compact-fp16"])));
}

#[test]
fn the_dll_hashes_of_a_pack_are_compared_and_a_sync_record_is_only_reported() {
    let dir = std::env::temp_dir().join(format!("effectcraft-syscheck-hashes-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("ort")).unwrap();
    assert_eq!(system::dll_hashes(None), Hashes::NoRecord);
    assert_eq!(system::dll_hashes(Some(&dir)), Hashes::NoRecord);
    std::fs::write(dir.join("dlls.json"), r#"{"pins": "a==1", "adopted": false}"#).unwrap();
    assert_eq!(system::dll_hashes(Some(&dir)), Hashes::PinsOnly("a==1".into()));
    std::fs::write(dir.join("ort").join("a.dll"), b"abc").unwrap();
    std::fs::write(dir.join("ort").join("b.dll"), b"changed").unwrap();
    let abc = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
    let dlls = serde_json::json!({"pins": "a==1", "files": {"ort/a.dll": abc, "ort/b.dll": abc, "cuda/bin/c.dll": abc, "../outside.dll": abc}});
    std::fs::write(dir.join("dlls.json"), dlls.to_string()).unwrap();
    let Hashes::Files { matching, changed, missing } = system::dll_hashes(Some(&dir)) else { panic!("a pack's record") };
    assert_eq!(matching, 1);
    assert_eq!(missing, vec!["cuda/bin/c.dll".to_string()]);
    assert_eq!(changed, vec!["../outside.dll (not a path inside the folder)".to_string(), "ort/b.dll".to_string()]);
    let mut f = facts(Err("x".into()), Err("x".into()), vec![]);
    f.hashes = system::dll_hashes(Some(&dir));
    assert!(status(&system::report(&f), "Runtime DLL hashes").starts_with("FAIL 1 match; changed:"));
    let _ = std::fs::remove_dir_all(&dir);
}

/// A `dlls.json` entry that is no plain file (a folder, a device name such as
/// `NUL` or `CON`, which would block the check reading the console) is missing, never read.
#[test]
fn a_dll_record_naming_a_device_or_a_folder_is_missing_and_never_read() {
    let dir = std::env::temp_dir().join(format!("effectcraft-syscheck-devices-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("ort")).unwrap();
    // The SHA-256 of nothing: what reading the NUL device gives.
    let empty = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";
    let dlls = serde_json::json!({"files": {"ort/NUL": empty, "ort": empty}});
    std::fs::write(dir.join("dlls.json"), dlls.to_string()).unwrap();
    let Hashes::Files { matching, changed, missing } = system::dll_hashes(Some(&dir)) else { panic!("a pack's record") };
    assert_eq!((matching, changed), (0, Vec::<String>::new()));
    assert_eq!(missing, ["ort", "ort/NUL"]);
    let _ = std::fs::remove_dir_all(&dir);
}

/// A file whose size and time haven't changed is not hashed again (Check
/// runtime on a pack hashes gigabytes): the cached digest answers.
#[test]
fn an_unchanged_dll_is_hashed_once() {
    let dir = std::env::temp_dir().join(format!("effectcraft-syscheck-cache-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("ort")).unwrap();
    let p = dir.join("ort").join("a.dll");
    std::fs::write(&p, b"abc").unwrap();
    let abc = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
    std::fs::write(dir.join("dlls.json"), serde_json::json!({"files": {"ort/a.dll": abc}}).to_string()).unwrap();
    let matching = |d: &std::path::Path| if let Hashes::Files { matching, .. } = system::dll_hashes(Some(d)) { matching } else { 99 };
    assert_eq!(matching(&dir), 1);
    // The same size and modified time, other bytes: the cache answers (nothing was read again).
    let when = std::fs::metadata(&p).unwrap().modified().unwrap();
    std::fs::write(&p, b"xyz").unwrap();
    std::fs::File::options().write(true).open(&p).unwrap().set_modified(when).unwrap();
    assert_eq!(matching(&dir), 1, "cached");
    // A new time (or size): hashed again.
    std::fs::File::options().write(true).open(&p).unwrap().set_modified(when + std::time::Duration::from_secs(5)).unwrap();
    assert_eq!(matching(&dir), 0, "rehashed");
    let _ = std::fs::remove_dir_all(&dir);
}
