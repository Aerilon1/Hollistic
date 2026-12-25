//! The runtime tool's tests: temp folders and fixture wheels only; no network (a
//! fake [`Fetcher`]), no process list, no registry, never the real `runtime\` or `runtime.json`.

use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;

use super::*;
use crate::runtime_wheel::make_zip;
use sha2::{Digest, Sha256};

fn tmp(name: &str) -> crate::refs::Scratch {
    crate::refs::Scratch::new(&format!("runtime-{name}"))
}

fn hex(data: &[u8]) -> String {
    Sha256::digest(data).iter().map(|b| format!("{b:02x}")).collect()
}

/// A fake PyPI: metadata JSON per pin and wheel bytes per URL; counts the downloads.
struct Fake {
    meta: BTreeMap<String, String>,
    files: BTreeMap<String, Vec<u8>>,
    downloads: Cell<usize>,
    asked: RefCell<Vec<String>>,
}

impl Fetcher for Fake {
    fn text(&self, url: &str) -> Result<String, String> {
        self.asked.borrow_mut().push(url.to_string());
        self.meta.get(url).cloned().ok_or_else(|| format!("no fixture for {url}"))
    }
    fn file(&self, url: &str, dest: &Path) -> Result<(), String> {
        self.downloads.set(self.downloads.get() + 1);
        let bytes = self.files.get(url).ok_or_else(|| format!("no fixture for {url}"))?;
        std::fs::write(dest, bytes).map_err(|e| e.to_string())
    }
}

struct Fixture {
    cfg: Config,
    fake: Fake,
    // Removes the folder when the test ends.
    _dir: crate::refs::Scratch,
}

const CUDA_A: [&str; 3] = ["cublas64_13.dll", "cublasLt64_13.dll", "curand64_10.dll"];
const CUDA_B: [&str; 3] = ["cudart64_13.dll", "cudnn64_9.dll", "cufft64_12.dll"];

fn wheel_bytes(kind: Kind, names: &[&str], tag: &str) -> Vec<u8> {
    let entries: Vec<(String, Vec<u8>)> = names
        .iter()
        .map(|n| match kind {
            Kind::Cuda => (format!("nvidia/cu13/bin/{n}"), format!("{tag}:{n}").into_bytes()),
            Kind::Ort => (format!("onnxruntime/capi/{n}"), format!("{tag}:{n}").into_bytes()),
        })
        .chain([("pkg/lib/ignored.dll".to_string(), b"no".to_vec()), ("pkg/readme.txt".to_string(), b"x".to_vec())])
        .collect();
    let refs: Vec<(&str, &[u8], bool)> = entries.iter().map(|(n, d)| (n.as_str(), d.as_slice(), true)).collect();
    make_zip(&refs)
}

/// Three pins (two CUDA wheels, one ONNX Runtime wheel) whose hashes are those of the fixture wheels.
fn fixture(name: &str, tag: &str) -> Fixture {
    let dir = tmp(name);
    let specs: [(&'static str, Kind, Vec<&str>); 3] =
        [("nvidia-a", Kind::Cuda, CUDA_A.to_vec()), ("nvidia-b", Kind::Cuda, CUDA_B.to_vec()), ("onnxruntime-gpu", Kind::Ort, ORT_DLLS.to_vec())];
    let mut pins = Vec::new();
    let mut fake = Fake { meta: BTreeMap::new(), files: BTreeMap::new(), downloads: Cell::new(0), asked: RefCell::new(Vec::new()) };
    for (n, kind, names) in specs {
        let bytes = wheel_bytes(kind, &names, tag);
        let sha: &'static str = Box::leak(hex(&bytes).into_boxed_str());
        let hashes: &'static [&'static str] = Box::leak(vec![sha].into_boxed_slice());
        pins.push(Pin { name: n, version: "1.0", kind, hashes });
        let url = format!("https://files.pythonhosted.org/packages/{n}-1.0-cp311-none-win_amd64.whl");
        let meta = json!({"urls": [
            {"packagetype": "sdist", "filename": format!("{n}-1.0.tar.gz"), "url": "https://files.pythonhosted.org/x.tar.gz", "digests": {"sha256": sha}},
            {"packagetype": "bdist_wheel", "filename": format!("{n}-1.0-cp311-none-win_amd64.whl"), "url": url, "digests": {"sha256": sha}},
            {"packagetype": "bdist_wheel", "filename": format!("{n}-1.0-cp311-none-win_amd64.whl"), "url": "https://evil.example/w.whl", "digests": {"sha256": sha}},
        ]});
        fake.meta.insert(format!("https://pypi.org/pypi/{n}/1.0/json"), meta.to_string());
        fake.files.insert(url, bytes);
    }
    let cfg = Config {
        root: dir.join("runtime"),
        config_dir: dir.join("appdata").join("Hollistic"),
        repo: dir.join("effectcraft"),
        worker_exe: None,
        worker_env: None,
        models_dir: None,
        frame_weights_dir: None,
        weights_mirror: None,
        system_root: PathBuf::from(std::env::var_os("SystemRoot").unwrap_or_else(|| "C:\\Windows".into())),
        appdata: None,
        pins,
    };
    Fixture { cfg, fake, _dir: dir }
}

type Probe = dyn Fn(&Config, &[PathBuf], &[PathBuf]) -> Result<Vec<(String, String)>, String>;

fn with_deps<R>(fake: &dyn Fetcher, running: &dyn Fn() -> Result<Vec<String>, String>, f: impl FnOnce(&Deps) -> R) -> R {
    let probe: &Probe = &|_, _, _| Ok(Vec::new());
    f(&Deps { fetcher: fake, running, env_models_dir: &|| None, probe, hello: &|_, _, _| None })
}

fn no_process() -> Result<Vec<String>, String> {
    Ok(Vec::new())
}

/// A runtime folder as a finished sync leaves it, built by hand: a real PE (a copy of the test binary)
/// as the CUDA provider, so its imports resolve through the real system folder.
fn complete_runtime(cfg: &Config) {
    for d in [cfg.ort(), cfg.cuda_bin(), cfg.config_dir.clone(), cfg.logs()] {
        std::fs::create_dir_all(d).unwrap();
    }
    let exe = std::env::current_exe().unwrap();
    let prov = cfg.ort().join("onnxruntime_providers_cuda.dll");
    if std::fs::hard_link(&exe, &prov).is_err() {
        std::fs::copy(&exe, &prov).unwrap();
    }
    for n in ["onnxruntime.dll", "onnxruntime_providers_shared.dll"] {
        std::fs::write(cfg.ort().join(n), b"x").unwrap();
    }
    for n in CUDA_A.iter().chain(CUDA_B.iter()) {
        std::fs::write(cfg.cuda_bin().join(n), b"x").unwrap();
    }
    let rj = json!({"root": cfg.root.to_string_lossy(), "ortDir": "ort", "cudaBin": "cuda/bin"});
    std::fs::write(cfg.runtime_json(), rj.to_string()).unwrap();
}

fn status(rep: &Report, check: &str) -> String {
    rep.row(check).map_or("(no row)".to_string(), |r| r.status.clone())
}

fn fails(rep: &Report) -> Vec<String> {
    rep.rows.iter().filter(|r| r.status == "FAIL").map(|r| r.check.clone()).collect()
}

#[test]
fn a_complete_runtime_passes_every_row_but_the_machines_driver() {
    let fx = fixture("complete", "t");
    complete_runtime(&fx.cfg);
    let rep = with_deps(&fx.fake, &no_process, |d| check(&fx.cfg, d));
    // The driver row depends on the machine (nvcuda.dll); everything else must pass.
    let bad: Vec<String> = fails(&rep).into_iter().filter(|c| c != "NVIDIA driver (nvcuda.dll)").collect();
    assert!(bad.is_empty(), "{}", table(&rep.rows));
    assert_eq!(status(&rep, "runtime.json"), "PASS");
    assert_eq!(status(&rep, "ONNX Runtime DLLs"), "PASS");
    assert_eq!(status(&rep, "CUDA DLLs for the worker"), "PASS");
    assert_eq!(status(&rep, "ORT CUDA provider imports"), "PASS");
    assert_eq!(status(&rep, "LoadLibrary probe"), "PASS");
    assert_eq!(status(&rep, "runtime.json cudaBin"), "PASS");
    assert_eq!(status(&rep, "ML worker hello"), "INFO");
    assert!(rep.provider_imports.as_ref().is_some_and(|p| p.iter().any(|r| r.dll.eq_ignore_ascii_case("kernel32.dll") && r.place == "system")));
    // Read-only: no log file was made by a check alone, and nothing else appeared.
    assert!(!fx.cfg.logs().join("setup.log").exists());
}

#[test]
fn a_missing_dll_fails_its_row() {
    let fx = fixture("missing", "t");
    complete_runtime(&fx.cfg);
    std::fs::remove_file(fx.cfg.cuda_bin().join("cudart64_13.dll")).unwrap();
    std::fs::remove_file(fx.cfg.cuda_bin().join("cublas64_13.dll")).unwrap();
    std::fs::remove_file(fx.cfg.ort().join("onnxruntime.dll")).unwrap();
    let rep = with_deps(&fx.fake, &no_process, |d| check(&fx.cfg, d));
    for c in ["CUDA DLLs for ONNX Runtime", "CUDA DLLs for the worker", "ONNX Runtime DLLs", "runtime.json cudaBin", "runtime.json ortDir"] {
        assert_eq!(status(&rep, c), "FAIL", "{c}\n{}", table(&rep.rows));
    }
    assert!(rep.row("CUDA DLLs for ONNX Runtime").unwrap().detail.contains("cudart64_13.dll"));
    assert!(rep.fails() >= 5);
}

#[test]
fn runtime_json_missing_or_for_another_root_fails() {
    let fx = fixture("rjson", "t");
    complete_runtime(&fx.cfg);
    std::fs::write(fx.cfg.runtime_json(), json!({"root": fx.cfg.root.join("elsewhere").to_string_lossy()}).to_string()).unwrap();
    let rep = with_deps(&fx.fake, &no_process, |d| check(&fx.cfg, d));
    assert_eq!(status(&rep, "runtime.json"), "FAIL");
    assert!(rep.row("runtime.json").unwrap().detail.contains("expected"));
    std::fs::remove_file(fx.cfg.runtime_json()).unwrap();
    let rep = with_deps(&fx.fake, &no_process, |d| check(&fx.cfg, d));
    assert_eq!(status(&rep, "runtime.json"), "FAIL");
    assert!(rep.row("runtime.json").unwrap().detail.contains("run --sync"));
    assert!(rep.row("runtime.json ortDir").is_none());
}

#[test]
fn the_old_python_folders_are_reported_and_left_alone() {
    let fx = fixture("old", "t");
    complete_runtime(&fx.cfg);
    for d in ["python", "env", "tools"] {
        let p = fx.cfg.root.join(d);
        std::fs::create_dir_all(&p).unwrap();
        std::fs::write(p.join("keep.txt"), b"keep").unwrap();
    }
    let rep = with_deps(&fx.fake, &no_process, |d| check(&fx.cfg, d));
    let row = rep.row("Old Python folders").unwrap();
    assert!(row.status == "INFO" && row.detail.contains("python, env, tools"), "{row:?}");
    // A sync (adopting the complete folder) doesn't touch them either.
    with_deps(&fx.fake, &no_process, |d| sync(&fx.cfg, d)).unwrap();
    for d in ["python", "env", "tools"] {
        assert_eq!(std::fs::read(fx.cfg.root.join(d).join("keep.txt")).unwrap(), b"keep");
    }
}

#[test]
fn a_probe_failure_and_a_cpu_only_worker_are_reported() {
    let fx = fixture("probe", "t");
    complete_runtime(&fx.cfg);
    let probe: &Probe = &|_, _, _| Ok(vec![("cublas64_13.dll".to_string(), "error 126: The specified module could not be found".to_string())]);
    let deps = Deps { fetcher: &fx.fake, running: &no_process, env_models_dir: &|| None, probe, hello: &|_, _, _| None };
    let rep = check(&fx.cfg, &deps);
    assert_eq!(status(&rep, "LoadLibrary probe"), "FAIL");
    assert!(rep.row("LoadLibrary probe").unwrap().detail.contains("cublas64_13.dll: error 126"));
    // A worker that exists: a CPU-only build is INFO when found by itself, FAIL when it was asked for.
    let mut cfg = fx.cfg.clone();
    let exe = std::env::current_exe().unwrap();
    cfg.worker_env = Some(exe.clone());
    let cpu = Hello { cuda_build: false, device: "cpu".into(), ..Hello::default() };
    let c2 = cpu.clone();
    let hello = move |_: &Config, _: &Path, _: &[PathBuf]| Some((Some(c2.clone()), 0, String::new()));
    let deps = Deps { fetcher: &fx.fake, running: &no_process, env_models_dir: &|| None, probe: &|_, _, _| Ok(Vec::new()), hello: &hello };
    assert_eq!(status(&check(&cfg, &deps), "ML worker hello"), "INFO");
    cfg.worker_exe = Some(exe.clone());
    assert_eq!(status(&check(&cfg, &deps), "ML worker hello"), "FAIL");
    let good = Hello { cuda_build: true, device: "cuda:Test GPU".into(), ort_available: true, ort_cuda: true, ort_version: "1.28".into(), ..Hello::default() };
    let hello = move |_: &Config, _: &Path, _: &[PathBuf]| Some((Some(good.clone()), 0, String::new()));
    let deps = Deps { fetcher: &fx.fake, running: &no_process, env_models_dir: &|| None, probe: &|_, _, _| Ok(Vec::new()), hello: &hello };
    let rep = check(&cfg, &deps);
    assert_eq!(status(&rep, "ML worker hello"), "PASS");
    assert!(rep.row("ML worker hello").unwrap().detail.contains("ONNX Runtime 1.28 with CUDA"));
    cfg.worker_exe = Some(cfg.root.join("no-such-worker.exe"));
    assert_eq!(status(&check(&cfg, &deps), "ML worker hello"), "FAIL");
}

#[test]
fn the_worker_hello_is_read_from_its_done_event() {
    let out = "{\"event\":\"progress\"}\nnot json\n{\"id\":1,\"event\":\"done\",\"result\":{\"cudaBuild\":true,\"device\":\"cuda:X\",\"ort\":{\"available\":true,\"cuda\":true,\"version\":\"1.28\"}}}\n";
    let h = parse_hello(out).unwrap();
    assert!(h.cuda_build && h.ort_available && h.ort_cuda);
    assert_eq!((h.device.as_str(), h.ort_version.as_str()), ("cuda:X", "1.28"));
    assert!(parse_hello("nothing\n").is_none());
}

// ---- --sync ------------------------------------------------------------------------------------

#[test]
fn a_sync_downloads_extracts_records_and_writes_runtime_json() {
    let fx = fixture("sync", "t");
    let before = fx.cfg.cuda_bin();
    std::fs::create_dir_all(&before).unwrap();
    std::fs::write(before.join("stale_old.dll"), b"old").unwrap();
    with_deps(&fx.fake, &no_process, |d| sync(&fx.cfg, d)).unwrap();
    assert_eq!(fx.fake.downloads.get(), 3);
    for n in CUDA_A.iter().chain(CUDA_B.iter()) {
        assert_eq!(std::fs::read(fx.cfg.cuda_bin().join(n)).unwrap(), format!("t:{n}").into_bytes());
    }
    for n in ORT_DLLS {
        assert!(fx.cfg.ort().join(n).exists());
    }
    assert!(!fx.cfg.cuda_bin().join("stale_old.dll").exists(), "a DLL no wheel provides is removed");
    assert!(!fx.cfg.cuda_bin().join("ignored.dll").exists());
    assert!(!fx.cfg.root.join("downloads").exists(), "the wheels are deleted after extraction");
    let marker = read_marker(&fx.cfg).unwrap();
    assert_eq!(marker["pins"], pin_text(&fx.cfg.pins));
    assert_eq!(marker["adopted"], false);
    let rj: Value = serde_json::from_str(&std::fs::read_to_string(fx.cfg.runtime_json()).unwrap()).unwrap();
    assert_eq!((rj["ortDir"].as_str(), rj["cudaBin"].as_str()), (Some("ort"), Some("cuda/bin")));
    assert_eq!(rj["root"].as_str(), Some(fx.cfg.root.to_string_lossy().as_ref()));
    assert!(fx.cfg.logs().join("setup.log").is_file());
    // A second sync has nothing to do: no PyPI question, no download.
    let asked = fx.fake.asked.borrow().len();
    with_deps(&fx.fake, &no_process, |d| sync(&fx.cfg, d)).unwrap();
    assert_eq!((fx.fake.downloads.get(), fx.fake.asked.borrow().len()), (3, asked));
}

#[test]
fn a_sync_keeps_the_users_runtime_json_fields() {
    let fx = fixture("keep", "t");
    std::fs::create_dir_all(&fx.cfg.config_dir).unwrap();
    let mine = json!({"root": "C:\\somewhere\\else", "modelsDir": "D:\\my models", "frameWeightsDir": "E:\\weights", "weightsMirror": "https://mirror.example/", "futureKey": {"a": [1, 2]}});
    std::fs::write(fx.cfg.runtime_json(), mine.to_string()).unwrap();
    with_deps(&fx.fake, &no_process, |d| sync(&fx.cfg, d)).unwrap();
    let rj: Value = serde_json::from_str(&std::fs::read_to_string(fx.cfg.runtime_json()).unwrap()).unwrap();
    assert_eq!(rj["modelsDir"], "D:\\my models");
    assert_eq!(rj["frameWeightsDir"], "E:\\weights");
    assert_eq!(rj["weightsMirror"], "https://mirror.example/");
    assert_eq!(rj["futureKey"], json!({"a": [1, 2]}));
    assert_eq!(rj["root"].as_str(), Some(fx.cfg.root.to_string_lossy().as_ref()), "root follows the folder the sync ran for");
    // A value given on the command line replaces it; an empty one doesn't.
    let mut cfg = fx.cfg.clone();
    cfg.models_dir = Some("F:\\new models".into());
    cfg.frame_weights_dir = Some(String::new());
    with_deps(&fx.fake, &no_process, |d| sync(&cfg, d)).unwrap();
    let rj: Value = serde_json::from_str(&std::fs::read_to_string(cfg.runtime_json()).unwrap()).unwrap();
    assert_eq!((rj["modelsDir"].as_str(), rj["frameWeightsDir"].as_str()), (Some("F:\\new models"), Some("E:\\weights")));
}

#[test]
fn a_sync_refuses_while_effectcraft_runs_and_changes_nothing() {
    let fx = fixture("running", "t");
    let running = || Ok(vec!["effectcraft".to_string(), "effectcraft-ml-worker".to_string()]);
    let err = with_deps(&fx.fake, &running, |d| sync(&fx.cfg, d)).unwrap_err();
    assert!(err.contains("Hollistic is running (effectcraft, effectcraft-ml-worker)"), "{err}");
    assert!(!fx.cfg.root.exists() && !fx.cfg.config_dir.exists());
    assert_eq!(fx.fake.downloads.get(), 0);
    assert!(!with_deps(&fx.fake, &running, |d| run_sync(&fx.cfg, d)));
}

#[test]
fn a_sync_refuses_when_the_process_list_cannot_be_read_and_changes_nothing() {
    let fx = fixture("nolist", "t");
    let running = || Err("tasklist failed".to_string());
    let err = with_deps(&fx.fake, &running, |d| sync(&fx.cfg, d)).unwrap_err();
    assert!(err.contains("cannot tell whether Hollistic is running") && err.contains("tasklist failed"), "{err}");
    assert!(!fx.cfg.root.exists() && !fx.cfg.config_dir.exists());
    assert_eq!(fx.fake.downloads.get(), 0);
}

#[test]
fn the_process_list_is_read_by_image_name_and_an_empty_one_is_an_error() {
    let text = "\"System Idle Process\",\"0\",\"Services\",\"0\",\"8 K\"\r\n\"EffectCraft.exe\",\"7\",\"Console\",\"1\",\"1.000 K\"\r\n\"effectcraft-ml-worker.exe\",\"8\",\"Console\",\"1\",\"9 K\"\r\n\"effectcraft-ml-worker-sm75.exe\",\"10\",\"Console\",\"1\",\"9 K\"\r\n\"effectcraft-regress.exe\",\"9\",\"Console\",\"1\",\"9 K\"\r\n";
    assert_eq!(parse_tasklist(text, &APP_PROCESSES).unwrap(), ["effectcraft", "effectcraft-ml-worker", "effectcraft-ml-worker-sm75"]);
    assert!(parse_tasklist("\"other.exe\",\"1\"\r\n", &APP_PROCESSES).unwrap().is_empty());
    assert!(parse_tasklist("", &APP_PROCESSES).is_err());
    assert!(parse_tasklist("INFO: No tasks are running which match the specified criteria.\r\n", &APP_PROCESSES).is_err());
}

/// The real `tasklist`, with a real process whose name is longer than tasklist's table column (the
/// worker's is exactly as long): the name comes back whole. A made-up name, so that nothing else
/// on this machine takes it for Hollistic.
#[test]
fn the_real_process_list_finds_a_process_by_name() {
    let d = tmp("reallist");
    // The pid keeps another lane's run of this test (its child alive) out of "not started yet".
    let name = format!("ec-3097-a-rather-long-process-name-{}.exe", std::process::id());
    let name = name.as_str();
    let exe = d.join(name);
    std::fs::copy(PathBuf::from(std::env::var_os("SystemRoot").unwrap()).join("System32").join("ping.exe"), &exe).unwrap();
    assert!(running_named(&[name]).unwrap().is_empty(), "not started yet");
    let mut child = Command::new(&exe).args(["-n", "30", "127.0.0.1"]).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null()).spawn().unwrap();
    let seen = running_named(&[name]);
    let _ = child.kill();
    let _ = child.wait();
    assert_eq!(seen.unwrap(), [name.trim_end_matches(".exe")]);
}

#[test]
fn a_runtime_json_that_cannot_be_read_is_refused_and_kept() {
    let fx = fixture("badjson", "t");
    std::fs::create_dir_all(&fx.cfg.config_dir).unwrap();
    let cases: [&[u8]; 4] = [b"{\"modelsDir\": \"D:\\\\mine\", cut", b"[1, 2]", b"", b"{\"modelsDir\": \"D:\\\\caf\xE9\"}"];
    for bytes in cases {
        std::fs::write(fx.cfg.runtime_json(), bytes).unwrap();
        let err = with_deps(&fx.fake, &no_process, |d| sync(&fx.cfg, d)).unwrap_err();
        assert!(err.contains("cannot read") && err.contains("runtime.json"), "{err}");
        assert_eq!(std::fs::read(fx.cfg.runtime_json()).unwrap(), bytes, "left as it was");
        assert_eq!(fx.fake.downloads.get(), 0, "refused before any download");
        assert!(!fx.cfg.root.exists(), "refused before anything is made");
        let rep = with_deps(&fx.fake, &no_process, |d| check(&fx.cfg, d));
        assert_eq!(status(&rep, "runtime.json"), "FAIL");
        assert!(rep.row("runtime.json").unwrap().detail.contains("cannot read"));
        assert_eq!(std::fs::read(fx.cfg.runtime_json()).unwrap(), bytes, "a check doesn't touch it");
    }
    // A folder in its place can't be read either; a missing file is not an error.
    std::fs::remove_file(fx.cfg.runtime_json()).unwrap();
    std::fs::create_dir_all(fx.cfg.runtime_json()).unwrap();
    assert!(with_deps(&fx.fake, &no_process, |d| sync(&fx.cfg, d)).unwrap_err().contains("cannot read"));
    std::fs::remove_dir(fx.cfg.runtime_json()).unwrap();
    with_deps(&fx.fake, &no_process, |d| sync(&fx.cfg, d)).unwrap();
    assert!(!fx.cfg.config_dir.join("runtime.json.tmp").exists() && !fx.cfg.root.join("dlls.json.tmp").exists());
}

#[test]
fn a_sync_with_no_full_config_path_changes_nothing() {
    let mut fx = fixture("relcfg", "t");
    fx.cfg.config_dir = PathBuf::from("Hollistic-3097-test");
    let err = with_deps(&fx.fake, &no_process, |d| sync(&fx.cfg, d)).unwrap_err();
    assert!(err.contains("not a full path"), "{err}");
    assert!(!fx.cfg.root.exists() && !fx.cfg.config_dir.exists());
}

/// dlls.json from other pins over a complete folder; wheels that don't provide all the DLLs (a layout
/// change): the older copies must stay, and nothing may claim success.
#[test]
fn wheels_that_lack_a_dll_do_not_cost_the_older_copies() {
    let mut fx = fixture("lacking", "t");
    complete_runtime(&fx.cfg);
    std::fs::write(fx.cfg.cuda_bin().join("mine.dll"), b"extra").unwrap();
    std::fs::write(fx.cfg.marker(), json!({"pins": "other==1"}).to_string()).unwrap();
    let url = "https://files.pythonhosted.org/packages/nvidia-b-1.0-cp311-none-win_amd64.whl".to_string();
    let empty = make_zip(&[("pkg/lib/cudart64_13.dll", b"not below bin", true)]);
    let sha: &'static str = Box::leak(hex(&empty).into_boxed_str());
    fx.cfg.pins[1].hashes = Box::leak(vec![sha].into_boxed_slice());
    fx.fake.files.insert(url.clone(), empty);
    let meta = json!({"urls": [{"packagetype": "bdist_wheel", "filename": "nvidia-b-1.0-cp311-none-win_amd64.whl", "url": url, "digests": {"sha256": sha}}]});
    fx.fake.meta.insert("https://pypi.org/pypi/nvidia-b/1.0/json".to_string(), meta.to_string());
    let err = with_deps(&fx.fake, &no_process, |d| sync(&fx.cfg, d)).unwrap_err();
    assert!(err.contains("did not provide every DLL") && err.contains("cudart64_13.dll"), "{err}");
    for n in CUDA_B.iter().chain(["mine.dll"].iter()) {
        assert!(fx.cfg.cuda_bin().join(n).exists(), "{n}");
    }
    assert_eq!(read_marker(&fx.cfg).unwrap()["pins"], "other==1", "dlls.json still says what is true");
}

/// A sync that stops halfway (a failed download): the check says so, nothing outside the two DLL
/// folders moved, and the next sync finishes the work.
#[test]
fn a_sync_that_stops_halfway_is_reported_and_the_next_one_finishes() {
    let mut fx = fixture("halfway", "new");
    complete_runtime(&fx.cfg);
    std::fs::write(fx.cfg.marker(), json!({"pins": "other==1"}).to_string()).unwrap();
    for d in ["python", "env", "tools"] {
        let p = fx.cfg.root.join(d);
        std::fs::create_dir_all(&p).unwrap();
        std::fs::write(p.join("x.dll"), b"keep").unwrap();
    }
    let url = "https://files.pythonhosted.org/packages/onnxruntime-gpu-1.0-cp311-none-win_amd64.whl".to_string();
    let ort_wheel = fx.fake.files.remove(&url).unwrap();
    let keep = json!({"root": "x", "modelsDir": "D:\\mine"});
    std::fs::write(fx.cfg.runtime_json(), keep.to_string()).unwrap();
    assert!(with_deps(&fx.fake, &no_process, |d| sync(&fx.cfg, d)).is_err());
    assert_eq!(read_marker(&fx.cfg).unwrap()["pins"], "other==1", "dlls.json isn't touched by an unfinished sync");
    assert_eq!(serde_json::from_str::<Value>(&std::fs::read_to_string(fx.cfg.runtime_json()).unwrap()).unwrap(), keep);
    let rep = with_deps(&fx.fake, &no_process, |d| check(&fx.cfg, d));
    assert_eq!(status(&rep, "DLL wheels"), "FAIL");
    fx.fake.files.insert(url, ort_wheel);
    with_deps(&fx.fake, &no_process, |d| sync(&fx.cfg, d)).unwrap();
    assert_eq!(read_marker(&fx.cfg).unwrap()["pins"], pin_text(&fx.cfg.pins));
    assert_eq!(std::fs::read(fx.cfg.ort().join("onnxruntime.dll")).unwrap(), b"new:onnxruntime.dll");
    for d in ["python", "env", "tools"] {
        assert_eq!(std::fs::read(fx.cfg.root.join(d).join("x.dll")).unwrap(), b"keep");
    }
    assert!(!fx.cfg.root.join("downloads").exists());
}

#[test]
fn a_wheel_entry_or_a_pypi_file_name_cannot_write_outside_the_folders() {
    let fx = fixture("traverse", "t");
    for d in [fx.cfg.ort(), fx.cfg.cuda_bin()] {
        std::fs::create_dir_all(d).unwrap();
    }
    let outside = fx.cfg.root.join("outside");
    std::fs::create_dir_all(&outside).unwrap();
    let dotdot = "p/bin/..\\..\\..\\outside\\dots.dll";
    let abs = format!("p/bin/{}", outside.join("abs.dll").display());
    let zip = make_zip(&[(dotdot, b"d", true), (abs.as_str(), b"a", true), ("onnxruntime/capi/..\\..\\onnxruntime.dll", b"o", true)]);
    let wheel = fx.cfg.root.join("w.whl");
    std::fs::write(&wheel, zip).unwrap();
    let cuda = Pin { name: "n", version: "1", kind: Kind::Cuda, hashes: &[] };
    assert_eq!(expand_wheel(&fx.cfg, &cuda, &wheel).unwrap(), ["dots.dll", "abs.dll"]);
    assert_eq!(std::fs::read_dir(&outside).unwrap().count(), 0);
    assert!(fx.cfg.cuda_bin().join("dots.dll").is_file() && fx.cfg.cuda_bin().join("abs.dll").is_file());
    let ort = Pin { name: "n", version: "1", kind: Kind::Ort, hashes: &[] };
    assert_eq!(expand_wheel(&fx.cfg, &ort, &wheel).unwrap(), ["onnxruntime.dll"]);
    assert!(fx.cfg.ort().join("onnxruntime.dll").is_file());
    // A PyPI answer whose file name is a path isn't a wheel to download.
    let mut f2 = fixture("traverse2", "t");
    let sha = f2.cfg.pins[0].hashes[0];
    let meta = json!({"urls": [{"packagetype": "bdist_wheel", "filename": "..\\..\\x-win_amd64.whl", "url": "https://files.pythonhosted.org/x", "digests": {"sha256": sha}}]});
    f2.fake.meta.insert("https://pypi.org/pypi/nvidia-a/1.0/json".to_string(), meta.to_string());
    assert!(find_wheel(&f2.fake, &f2.cfg.pins[0]).unwrap_err().contains("no Windows x64 wheel"));
}

#[test]
fn a_complete_folder_without_dlls_json_is_adopted_without_a_download() {
    let fx = fixture("adopt", "t");
    complete_runtime(&fx.cfg);
    let kept = std::fs::read(fx.cfg.cuda_bin().join("cudnn64_9.dll")).unwrap();
    with_deps(&fx.fake, &no_process, |d| sync(&fx.cfg, d)).unwrap();
    assert_eq!((fx.fake.downloads.get(), fx.fake.asked.borrow().len()), (0, 0));
    assert_eq!(read_marker(&fx.cfg).unwrap()["adopted"], true);
    assert_eq!(std::fs::read(fx.cfg.cuda_bin().join("cudnn64_9.dll")).unwrap(), kept);
    let rep = with_deps(&fx.fake, &no_process, |d| check(&fx.cfg, d));
    assert!(rep.row("DLL wheels").unwrap().detail.contains("adopted"));
    // dlls.json made from other pins: the check says run --sync, and the sync downloads.
    let mut other = fx.cfg.clone();
    other.pins.truncate(2);
    assert_eq!(
        status(
            &check(
                &other,
                &Deps { fetcher: &fx.fake, running: &no_process, env_models_dir: &|| None, probe: &|_, _, _| Ok(Vec::new()), hello: &|_, _, _| None }
            ),
            "DLL wheels"
        ),
        "FAIL"
    );
}

#[test]
fn a_wheel_with_the_wrong_hash_is_refused_and_writes_no_dll() {
    let mut fx = fixture("hash", "t");
    let url = "https://files.pythonhosted.org/packages/nvidia-a-1.0-cp311-none-win_amd64.whl".to_string();
    fx.fake.files.insert(url, wheel_bytes(Kind::Cuda, &CUDA_A, "tampered"));
    let err = with_deps(&fx.fake, &no_process, |d| sync(&fx.cfg, d)).unwrap_err();
    assert!(err.contains("SHA-256") && err.contains("not the one this tool pins"), "{err}");
    assert!(dlls_in(&fx.cfg.cuda_bin()).is_empty() && read_marker(&fx.cfg).is_none());
    assert!(std::fs::read_dir(fx.cfg.root.join("downloads")).map(|d| d.count() == 0).unwrap_or(true), "the bad wheel is deleted");
}

#[test]
fn a_pin_with_no_matching_wheel_on_pypi_is_an_error() {
    let mut fx = fixture("nomatch", "t");
    fx.cfg.pins[0].hashes = &["0000000000000000000000000000000000000000000000000000000000000000"];
    let err = with_deps(&fx.fake, &no_process, |d| sync(&fx.cfg, d)).unwrap_err();
    assert!(err.contains("no Windows x64 wheel with a pinned SHA-256"), "{err}");
}

#[test]
fn the_pins_are_the_scripts_and_the_download_hosts_are_pypi_only() {
    assert_eq!(PINS.len(), 8);
    assert!(PINS.iter().all(|p| !p.hashes.is_empty() && p.hashes.iter().all(|h| h.len() == 64)));
    let text = pin_text(&PINS);
    assert!(text.starts_with("nvidia-cublas==13.4.0.1,") && text.ends_with("onnxruntime-gpu==1.28.0"), "{text}");
    assert!(CURL_ARGS.windows(2).any(|w| w == ["--proto", "=https"]));
}

// ---- small pieces ------------------------------------------------------------------------------

#[test]
fn paths_compare_the_way_the_script_did() {
    assert!(same_path(r"C:\A\runtime\", r"c:/a/./b/../runtime"));
    assert!(!same_path(r"C:\A", r"C:\B") && !same_path("", ""));
    assert_eq!(format_size(5 << 30), "5.00 GB");
    assert_eq!(format_size(7 << 20), "7 MB");
    assert_eq!(format_size(2048), "2 KB");
}

#[test]
fn arguments_parse_over_the_defaults() {
    let s = |v: &[&str]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>();
    let base = fixture("args", "t").cfg;
    let (m, c) = parse(&s(&[]), base.clone()).unwrap();
    assert_eq!((m, c.root.clone()), (Mode::Check, base.root.clone()));
    let (m, c) = parse(&s(&["--sync", "--root", r"C:\r", "--models-dir", "M", "--worker-exe", "w.exe"]), base.clone()).unwrap();
    assert_eq!((m, c.root, c.models_dir, c.worker_exe), (Mode::Sync, PathBuf::from(r"C:\r"), Some("M".to_string()), Some(PathBuf::from("w.exe"))));
    assert!(parse(&s(&["--root"]), base.clone()).is_err() && parse(&s(&["--nope"]), base.clone()).is_err());
    // A relative folder becomes a full path (`root` goes into runtime.json).
    let (_, c) = parse(&s(&["--root", "rel", "--config-dir", "cfg"]), base).unwrap();
    assert!(c.root.is_absolute() && c.config_dir.is_absolute(), "{c:?}");
}

#[test]
fn the_table_has_a_header_and_aligned_columns() {
    let t = table(&[
        Row { check: "A".into(), status: "PASS".into(), detail: "d1".into() },
        Row { check: "Long name".into(), status: "FAIL".into(), detail: "d2".into() },
    ]);
    let lines: Vec<&str> = t.lines().collect();
    assert_eq!(lines[0], "Check     Status Detail");
    assert_eq!(lines[2], "A         PASS   d1");
    assert_eq!(lines[3], "Long name FAIL   d2");
}

#[test]
fn the_real_probe_loads_each_dll_on_its_own_and_names_the_one_that_fails() {
    let fx = fixture("realprobe", "t");
    let d = tmp("realprobe-dlls");
    let junk = d.join("not_a_dll.dll");
    std::fs::write(&junk, b"this is text, not a library").unwrap();
    let good = fx.cfg.system_root.join("System32").join("version.dll");
    let failed =
        probe_loads(&fx.cfg, &[good, junk.clone(), fx.cfg.system_root.join("System32").join("winmm.dll")], std::slice::from_ref(&d.to_path_buf())).unwrap();
    assert_eq!(failed.len(), 1, "{failed:?}");
    assert_eq!(failed[0].0, "not_a_dll.dll");
    assert!(failed[0].1.starts_with("error "), "{failed:?}");
}

// ---- --pack -----------------------------------------------------------------------------

/// A fake Windows folder whose System32 holds the four VC++ DLLs (never the real System32).
fn fake_system_root(dir: &Path, with: &[&str]) -> PathBuf {
    let sys = dir.join("windows");
    std::fs::create_dir_all(sys.join("System32")).unwrap();
    for n in with {
        std::fs::write(sys.join("System32").join(n), format!("vc:{n}")).unwrap();
    }
    sys
}

#[test]
fn a_pack_copies_the_dlls_and_the_vcpp_runtime_with_relative_keys_and_hashes() {
    let fx = fixture("pack", "t");
    let mut cfg = fx.cfg.clone();
    complete_runtime(&cfg);
    // What must never be packed: the old Python folders, the logs, this PC's runtime.json and
    // whatever %APPDATA% holds (a frame engine install there is another program's).
    for d in ["python", "env", "tools"] {
        std::fs::create_dir_all(cfg.root.join(d)).unwrap();
        std::fs::write(cfg.root.join(d).join("keep.txt"), b"keep").unwrap();
    }
    std::fs::write(cfg.logs().join("setup.log"), b"log").unwrap();
    std::fs::write(cfg.ort().join("notes.txt"), b"not a dll").unwrap();
    let base = cfg.root.parent().unwrap().to_path_buf();
    let appdata = base.join("appdata");
    let frame = appdata.join("SomeEngine");
    for d in [frame.join("src").join("interpolate"), frame.join("weights")] {
        std::fs::create_dir_all(d).unwrap();
    }
    std::fs::write(frame.join("python.exe"), b"x").unwrap();
    cfg.appdata = Some(appdata);
    cfg.system_root = fake_system_root(&base, &VCPP_DLLS);
    let dest = base.join("pack");
    let p = pack(&cfg, &dest, Some("621.01")).unwrap();
    let ort_names = ["onnxruntime.dll", "onnxruntime_providers_cuda.dll", "onnxruntime_providers_shared.dll"];
    assert_eq!(p.files, ort_names.len() + CUDA_A.len() + CUDA_B.len() + VCPP_DLLS.len());
    for n in VCPP_DLLS {
        assert_eq!(std::fs::read(dest.join("ort").join(n)).unwrap(), format!("vc:{n}").into_bytes(), "{n} is an app-local copy in ort");
    }
    for n in CUDA_A.iter().chain(CUDA_B.iter()) {
        assert!(dest.join("cuda").join("bin").join(n).is_file(), "{n}");
    }
    let mut top: Vec<String> = std::fs::read_dir(&dest).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).collect();
    top.sort();
    assert_eq!(top, ["README.txt", "cuda", "dlls.json", "ort", "runtime.json"], "no python, env, tools, logs");
    assert!(!dest.join("ort").join("notes.txt").exists());
    let rj: Value = serde_json::from_str(&std::fs::read_to_string(dest.join("runtime.json")).unwrap()).unwrap();
    assert_eq!(rj, json!({"ortDir": "ort", "cudaBin": "cuda/bin"}), "relative keys only: no root, modelsDir or frameWeightsDir");
    let m: Value = serde_json::from_str(&std::fs::read_to_string(dest.join("dlls.json")).unwrap()).unwrap();
    assert_eq!(m["pins"], pin_text(&cfg.pins));
    assert_eq!(m["packed"], true);
    let files = m["files"].as_object().unwrap();
    assert_eq!(files.len(), p.files);
    assert_eq!(files["ort/msvcp140.dll"], hex(b"vc:msvcp140.dll"));
    assert_eq!(files["cuda/bin/cudnn64_9.dll"].as_str().unwrap(), file_sha256(&dest.join("cuda").join("bin").join("cudnn64_9.dll")).unwrap());
    let readme = std::fs::read_to_string(dest.join("README.txt")).unwrap();
    assert!(readme.contains(r"%LOCALAPPDATA%\Hollistic\runtime") && readme.contains("Choose runtime folder"), "{readme}");
    assert!(readme.contains("at least the packing PC's (621.01 on "), "{readme}");
    // The source is untouched.
    assert_eq!(std::fs::read(cfg.root.join("env").join("keep.txt")).unwrap(), b"keep");
    // A pack the app finds by its folder: a check of the pack as a runtime has its DLLs.
    let mut packed = cfg.clone();
    packed.root = dest.clone();
    assert!(dlls_present(&packed));
}

#[test]
fn a_pack_refuses_a_full_folder_an_incomplete_runtime_or_a_missing_vcpp_dll_and_writes_nothing() {
    let fx = fixture("packno", "t");
    let mut cfg = fx.cfg.clone();
    let base = cfg.root.parent().unwrap().to_path_buf();
    cfg.system_root = fake_system_root(&base, &VCPP_DLLS);
    let dest = base.join("pack");
    // No runtime yet.
    let e = pack(&cfg, &dest, None).unwrap_err();
    assert!(e.contains("run --sync first"), "{e}");
    assert!(!dest.exists());
    complete_runtime(&cfg);
    // A folder that holds something.
    std::fs::create_dir_all(&dest).unwrap();
    std::fs::write(dest.join("mine.txt"), b"mine").unwrap();
    let e = pack(&cfg, &dest, None).unwrap_err();
    assert!(e.contains("not empty"), "{e}");
    assert_eq!(std::fs::read_dir(&dest).unwrap().count(), 1);
    // A VC++ DLL missing from System32.
    let mut no_vc = cfg.clone();
    no_vc.system_root = fake_system_root(&base.join("other"), &VCPP_DLLS[..3]);
    let empty = base.join("pack2");
    let e = pack(&no_vc, &empty, None).unwrap_err();
    assert!(e.contains("Microsoft Visual C++ runtime (vcruntime140_1.dll)"), "{e}");
    assert!(!empty.exists());
    // An empty folder is fine, and the README without a driver still has the line.
    std::fs::create_dir_all(&empty).unwrap();
    pack(&cfg, &empty, None).unwrap();
    assert!(std::fs::read_to_string(empty.join("README.txt")).unwrap().contains("at least the packing PC's: an older driver"));
}

#[test]
fn pack_parses_to_a_full_path() {
    let s = |v: &[&str]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>();
    let base = fixture("packargs", "t").cfg;
    let (m, _) = parse(&s(&["--pack", "rel-pack"]), base.clone()).unwrap();
    assert!(matches!(&m, Mode::Pack(p) if p.is_absolute() && p.ends_with("rel-pack")), "{m:?}");
    assert!(parse(&s(&["--pack"]), base).is_err());
}

/// The pack never goes into the runtime folder it copies (`runtime\` is
/// only `--sync`'s), whatever the case of the path; nothing is written.
#[test]
fn a_pack_refuses_a_folder_inside_the_runtime_it_copies() {
    let fx = fixture("packin", "t");
    let mut cfg = fx.cfg.clone();
    let base = cfg.root.parent().unwrap().to_path_buf();
    cfg.system_root = fake_system_root(&base, &VCPP_DLLS);
    complete_runtime(&cfg);
    let upper = PathBuf::from(cfg.root.to_string_lossy().to_uppercase());
    for dest in [cfg.root.join("pack"), upper.join("pack2"), cfg.root.join("ort").join("x")] {
        let e = pack(&cfg, &dest, None).unwrap_err();
        assert!(e.contains("inside the runtime folder"), "{e}");
        assert!(!dest.exists(), "{}", dest.display());
    }
}
