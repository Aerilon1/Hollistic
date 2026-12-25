//! `effectcraft-regress perf --lowend 8|16`: the chosen workloads run as
//! a low-end one: injected readings (`EFFECTCRAFT_EMULATE=cores=12,ram=8|16,vram=6`, read by the
//! app code the harness runs) and, with `--gpu`, a VRAM ballast held by `effectcraft-ml-worker
//! --hold-vram` so the card has about 6 GB free. Injected readings, never real limits.
//!
//! The emulation is read once per process, so the run re-executes this exe with the variables set
//! ([`child_env`]); its history lines carry `"lowend": N` and their own tier (`perf-cpu-lowend16`),
//! so `--compare last` and the timing history never mix them with the normal runs.

use std::io::BufRead;
use std::process::{Child, Command, ExitCode, Stdio};

use super::Args;

/// The thread count a low-end run reports (6 cores / 12 threads).
pub const CORES: u32 = 12;
/// The card a low-end run behaves like, GB.
pub const VRAM_GB: u32 = 6;
/// Set in the re-executed child: the process that runs the workloads.
pub const CHILD_VAR: &str = "EFFECTCRAFT_PERF_LOWEND_CHILD";

/// `--lowend`'s accepted RAM sizes.
pub fn valid_ram(gb: u32) -> bool {
    matches!(gb, 8 | 16)
}

/// The `EFFECTCRAFT_EMULATE` value of a run with `ram_gb` of RAM.
pub fn emulate_value(ram_gb: u32) -> String {
    format!("cores={CORES},ram={ram_gb},vram={VRAM_GB}")
}

/// The environment of the child that runs the workloads.
pub fn child_env(ram_gb: u32) -> Vec<(&'static str, String)> {
    vec![(effectcraft_ml_protocol::emulate::VAR, emulate_value(ram_gb)), (CHILD_VAR, ram_gb.to_string())]
}

/// The history tier of a run: `perf-cpu` stays `perf-cpu`, a low-end one is `perf-cpu-lowend16`.
pub fn tier(base: &str, lowend: Option<u32>) -> String {
    match lowend {
        Some(n) => format!("{base}-lowend{n}"),
        None => base.to_string(),
    }
}

/// The tier of a run in this process: a `--lowend` run's ([`tier`]); any
/// other run under `EFFECTCRAFT_EMULATE` (set by hand, e.g. `cores=12` with `--ab`) is
/// `perf-cpu-emulated`, so it never mixes with the real machine's history either.
pub fn run_tier(base: &str, lowend: Option<u32>, e: &effectcraft_ml_protocol::emulate::Emulation) -> String {
    match lowend {
        None if !e.is_off() => format!("{base}-emulated"),
        _ => tier(base, lowend),
    }
}

/// The ballast (GB) that leaves [`VRAM_GB`] free on a card of `total_mib` (`None`: the card is no
/// bigger than that).
pub fn ballast_gb(total_mib: f64) -> Option<f64> {
    let gb = ((total_mib / 1024.0 - f64::from(VRAM_GB)) * 10.0).floor() / 10.0;
    (gb >= 0.5).then_some(gb)
}

/// The arguments of the child: ours without the program name (it parses `--lowend` itself).
pub fn child_args(args: &[String]) -> Vec<String> {
    let mut out = vec!["perf".to_string()];
    out.extend(args.iter().cloned());
    out
}

/// A running `effectcraft-ml-worker --hold-vram`: killed when dropped.
struct Ballast(Child);

impl Drop for Ballast {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn card_total_mib() -> Option<f64> {
    let out = Command::new("nvidia-smi").args(["--query-gpu=memory.total", "--format=csv,noheader,nounits"]).output().ok()?;
    String::from_utf8_lossy(&out.stdout).lines().next()?.trim().parse().ok()
}

/// Start the worker with the ballast and wait for its `ready` line (it holds the memory before it).
fn hold(worker: &std::path::Path, gb: f64) -> Result<Ballast, String> {
    let mut child = Command::new(worker)
        .args(["--hold-vram", &format!("{gb}"), "--log", "-"])
        .env("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
        .map_err(|e| format!("{}: {e}", worker.display()))?;
    let out = child.stdout.take().ok_or("the worker has no stdout")?;
    let ballast = Ballast(child);
    let mut line = String::new();
    std::io::BufReader::new(out).read_line(&mut line).map_err(|e| format!("the worker said nothing: {e}"))?;
    if line.contains("\"ready\"") { Ok(ballast) } else { Err(format!("the worker did not start with the ballast (said {:?})", line.trim())) }
}

/// The parent of a `--lowend` run: the ballast (with `--gpu`), then this exe again with the
/// emulation in its environment. Returns the child's exit code.
pub fn run_parent(a: &Args, ram_gb: u32, args: &[String]) -> Result<ExitCode, String> {
    println!("perf --lowend {ram_gb}: EFFECTCRAFT_EMULATE={} (injected readings, not limits)", emulate_value(ram_gb));
    let _ballast = if a.gpu {
        let worker = std::env::var_os("EFFECTCRAFT_ML_WORKER")
            .map(std::path::PathBuf::from)
            .ok_or("--lowend with --gpu: set EFFECTCRAFT_ML_WORKER to a CUDA build of effectcraft-ml-worker (the VRAM ballast)")?;
        let total = card_total_mib().ok_or("--lowend with --gpu: nvidia-smi doesn't report the card's memory")?;
        match ballast_gb(total) {
            Some(gb) => {
                let b = hold(&worker, gb)?;
                println!("  VRAM ballast: {gb} GB held by {} (CUDA device 0 by PCI order; pin it with CUDA_VISIBLE_DEVICES)", worker.display());
                Some(b)
            }
            None => {
                println!("  VRAM ballast: none (the card has {:.1} GB, not more than {VRAM_GB})", total / 1024.0);
                None
            }
        }
    } else {
        None
    };
    let exe = std::env::current_exe().map_err(|e| format!("current exe: {e}"))?;
    let mut cmd = Command::new(exe);
    cmd.args(child_args(args));
    for (k, v) in child_env(ram_gb) {
        cmd.env(k, v);
    }
    let status = cmd.status().map_err(|e| format!("starting the run: {e}"))?;
    Ok(if status.success() { ExitCode::SUCCESS } else { ExitCode::FAILURE })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_run_gets_the_emulation_and_its_own_tier() {
        assert_eq!(emulate_value(16), "cores=12,ram=16,vram=6");
        let env = child_env(8);
        assert!(env.contains(&("EFFECTCRAFT_EMULATE", "cores=12,ram=8,vram=6".to_string())));
        assert!(env.contains(&(CHILD_VAR, "8".to_string())));
        // The value is one the app's parser accepts.
        let e = effectcraft_ml_protocol::emulate::Emulation::parse(&emulate_value(8)).unwrap();
        assert_eq!((e.cores, e.ram, e.vram), (Some(12), Some(8 << 30), Some(6 << 30)));
        assert_eq!(tier("perf-cpu", None), "perf-cpu");
        assert_eq!(tier("perf-gpu", Some(16)), "perf-gpu-lowend16");
        assert!(valid_ram(8) && valid_ram(16) && !valid_ram(12));
    }

    /// A run under a hand-set `EFFECTCRAFT_EMULATE` has its own tier too.
    #[test]
    fn a_hand_set_emulation_has_its_own_tier() {
        use effectcraft_ml_protocol::emulate::Emulation;
        let off = Emulation::default();
        let e = Emulation::parse("cores=12").unwrap();
        assert_eq!(run_tier("perf-cpu", None, &off), "perf-cpu");
        assert_eq!(run_tier("perf-cpu", None, &e), "perf-cpu-emulated");
        assert_eq!(run_tier("perf-gpu", Some(8), &Emulation::parse(&emulate_value(8)).unwrap()), "perf-gpu-lowend8");
    }

    #[test]
    fn the_ballast_leaves_six_gb() {
        assert_eq!(ballast_gb(16311.0), Some(9.9)); // 5060 Ti: 15.9 GB
        assert_eq!(ballast_gb(11264.0), Some(5.0)); // 2080 Ti
        assert_eq!(ballast_gb(6144.0), None);
        assert_eq!(ballast_gb(0.0), None);
    }
}
