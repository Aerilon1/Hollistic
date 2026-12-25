//! The engine's hardware readings with and without `EFFECTCRAFT_EMULATE`.

use effectcraft_engine::sysinfo::{SysMemory, cim_own_working_set, emulated_cim, emulated_memory};
use effectcraft_ml_protocol::emulate::Emulation;

const G: u64 = 1 << 30;

#[test]
fn memory_is_unchanged_when_nothing_is_emulated() {
    let m = SysMemory { total: 31 * G, available: 12 * G };
    assert_eq!(emulated_memory(m, &Emulation::default(), 0), m);
    assert_eq!(emulated_memory(m, &Emulation::default(), 3 * G), m);
    let cim = format!("{} {} {}", 31 * G / 1024, 12 * G / 1024, 40 * G / 1024);
    assert_eq!(emulated_cim(&cim, &Emulation::default()), cim);
}

#[test]
fn memory_and_commit_follow_the_emulated_ram() {
    let e = Emulation::parse("ram=16").expect("parses");
    let m = emulated_memory(SysMemory { total: 32 * G, available: 12 * G }, &e, 0);
    assert_eq!(m, SysMemory { total: 16 * G, available: 6 * G });
    let cim = format!("{} {} {}", 32 * G / 1024, 12 * G / 1024, 40 * G / 1024);
    assert_eq!(emulated_cim(&cim, &e), format!("{} {} {}", 16 * G / 1024, 6 * G / 1024, 20 * G / 1024));
    // Cores alone leave RAM and commit alone.
    let cores = Emulation::parse("cores=12").expect("parses");
    assert_eq!(emulated_memory(SysMemory { total: 32 * G, available: 12 * G }, &cores, 0).total, 32 * G);
    assert_eq!(emulated_cim("1 2 3", &cores), "1 2 3");
}

/// The editor's own memory lowers the emulated readings byte for byte (the
/// frame budget's feedback works as on the small machine): 4 GB of our own on 16 of 32 GB with
/// 12 GB available leave 4 GB available, and 6 GB private of 20 GB free commit leave 7 GB.
#[test]
fn the_editors_own_memory_counts_in_full() {
    let e = Emulation::parse("ram=16").expect("parses");
    let m = emulated_memory(SysMemory { total: 32 * G, available: 12 * G }, &e, 4 * G);
    assert_eq!(m, SysMemory { total: 16 * G, available: 4 * G });
    // The Windows query's output under RAM emulation: two lines, the own figures second.
    let cim = format!("{} {} {}\r\n {} {}\r\n", 32 * G / 1024, 12 * G / 1024, 20 * G / 1024, 4 * G / 1024, 6 * G / 1024);
    assert_eq!(emulated_cim(&cim, &e), format!("{} {} {}", 16 * G / 1024, 4 * G / 1024, 7 * G / 1024));
    assert_eq!(cim_own_working_set(&cim), 4 * G);
    assert_eq!(effectcraft_engine::hardware::parse_free_commit(&emulated_cim(&cim, &e)), Some(7 * G));
    assert_eq!(cim_own_working_set("1 2 3"), 0);
}

#[test]
fn cores_are_injected_and_unset_is_the_real_count() {
    let real = std::thread::available_parallelism().map_or(1, |n| n.get());
    assert_eq!(Emulation::parse("cores=12").expect("parses").cores(real), 12);
    assert_eq!(Emulation::default().cores(real), real);
}

/// The readers themselves (`sysinfo::cpu_cores`, `sysinfo::memory`) take
/// the variable, read once per process: a child of this test binary runs with it set.
#[test]
fn the_readers_take_the_variable() {
    let exe = std::env::current_exe().expect("the test binary");
    let out = std::process::Command::new(exe)
        .args(["--exact", "tests_emulate::child_reports_the_emulated_readings", "--ignored", "--test-threads=1"])
        .env("EFFECTCRAFT_EMULATE", "cores=3,ram=2")
        .output()
        .expect("the child runs");
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success() && text.contains("1 passed"), "{text}\n{}", String::from_utf8_lossy(&out.stderr));
}

#[test]
#[ignore = "run by the_readers_take_the_variable, with EFFECTCRAFT_EMULATE set"]
fn child_reports_the_emulated_readings() {
    if std::env::var_os("EFFECTCRAFT_EMULATE").is_none() {
        return;
    }
    assert_eq!(effectcraft_engine::sysinfo::cpu_cores(), 3);
    let m = effectcraft_engine::sysinfo::memory().expect("a memory reading");
    assert_eq!(m.total, 2 * G);
    assert!(m.available <= 2 * G);
}

/// Before the worker's first `hello` the editor's card comes from the cost
/// table: under `vram=6` it is the emulated 6 GB card, not the real one the table remembers.
#[test]
fn the_remembered_card_is_the_emulated_one() {
    use effectcraft_engine::hardware::parse_remembered_card;
    let text = format!(r#"{{"version":1,"key":{{"gpu":"cuda:NVIDIA GeForce RTX 5060 Ti","vramTotal":{}}},"models":{{}}}}"#, 17_094_475_776u64);
    let name = "cuda:NVIDIA GeForce RTX 5060 Ti".to_string();
    assert_eq!(parse_remembered_card(&text, &Emulation::default()), Some((name.clone(), 17_094_475_776)));
    assert_eq!(parse_remembered_card(&text, &Emulation::parse("vram=6").expect("parses")), Some((name, 6 * G)));
    assert_eq!(parse_remembered_card(&text, &Emulation::parse("cores=12").expect("parses")).map(|c| c.1), Some(17_094_475_776));
    assert_eq!(parse_remembered_card("{}", &Emulation::default()), None);
}
