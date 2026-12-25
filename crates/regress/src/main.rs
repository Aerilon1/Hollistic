//! `effectcraft-regress gate | cpu | gpu | bless | smoke | log | bless-timing | diff | perf | prune-cache | size | record-units | prune-build | install | runtime | control | media`; the
//! work is in the library.
#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unimplemented, clippy::todo, clippy::unreachable)]

use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("gate") => effectcraft_regress::gate::run(&args[1..]),
        // One workflow at a time in this process (the AI slots are process-wide), so the
        // timings are clean.
        Some("cpu") => effectcraft_regress::report::cpu_cmd(&args[1..]),
        Some("bless") => effectcraft_regress::refs::bless_cmd(&args[1..]),
        // The GPU tier (each workflow in a child of this exe), and the smoke test.
        Some("gpu") => effectcraft_regress::gpu::gpu_cmd(&args[1..]),
        Some("__gpu-child") => effectcraft_regress::gpu_child::child_main(&args[1..]),
        Some("smoke") => effectcraft_regress::smoke::smoke_cmd(&args[1..]),
        // Timing history, timing bless and rebuilding a past run's triptychs.
        Some("log") => effectcraft_regress::timing::log_cmd(&args[1..]),
        Some("bless-timing") => effectcraft_regress::timing::bless_timing_cmd(&args[1..]),
        Some("diff") => effectcraft_regress::triptych::diff_cmd(&args[1..]),
        // The playback and export benchmark (not part of the gate).
        Some("perf") => effectcraft_regress::perf::perf_cmd(&args[1..]),
        // Hollistic: the peak memory of an export with the editor's caches full.
        Some("export-memory") => effectcraft_regress::perf::export_memory::export_memory_cmd(&args[1..]),
        // What each effect look costs per frame (not part of the gate).
        Some("fx-rank") => effectcraft_regress::perf::fx_rank::fx_rank_cmd(&args[1..]),
        // The gate cache's size controls.
        Some("prune-cache") => effectcraft_regress::prune::prune_cmd(&args[1..]),
        Some("size") => effectcraft_regress::prune::size_cmd(&args[1..]),
        Some("record-units") => effectcraft_regress::prune::record_cmd(&args[1..]),
        // The build cache prune.
        Some("prune-build") => effectcraft_regress::prune_build::prune_build_cmd(&args[1..]),
        // The AI runtime check / sync (the root setup-runtime.ps1 is a launcher for this).
        Some("runtime") => effectcraft_regress::runtime::runtime_cmd_main(&args[1..]),
        // The automation kit: the control-channel client and media on demand.
        Some("control") => effectcraft_regress::control::control_cmd(&args[1..]),
        Some("media") => effectcraft_regress::media_cmd::media_cmd(&args[1..]),
        // cargo's test runner in `gate --changed` (not for people).
        Some(effectcraft_regress::changed::RUNNER_ARG) => effectcraft_regress::changed::runner_main(&args[1..]),
        _ => {
            eprintln!("{}", effectcraft_regress::gate::usage());
            eprintln!("       effectcraft-regress cpu [WORKFLOW…]");
            eprintln!("       {}", effectcraft_regress::gpu::USAGE.trim_start_matches("usage: "));
            eprintln!("       {}", effectcraft_regress::smoke::USAGE.trim_start_matches("usage: "));
            eprintln!("       {}", effectcraft_regress::refs::BLESS_USAGE.trim_start_matches("usage: "));
            eprintln!("       {}", effectcraft_regress::timing::BLESS_TIMING_USAGE.trim_start_matches("usage: "));
            eprintln!("       {}", effectcraft_regress::timing::LOG_USAGE.trim_start_matches("usage: "));
            eprintln!("       {}", effectcraft_regress::triptych::DIFF_USAGE.trim_start_matches("usage: "));
            eprintln!("       {}", effectcraft_regress::perf::USAGE.trim_start_matches("usage: "));
            eprintln!("       {}", effectcraft_regress::perf::export_memory::USAGE.trim_start_matches("usage: ")); // Hollistic
            eprintln!("       {}", effectcraft_regress::perf::fx_rank::USAGE.trim_start_matches("usage: "));
            for u in [
                effectcraft_regress::prune::PRUNE_USAGE,
                effectcraft_regress::prune::SIZE_USAGE,
                effectcraft_regress::prune::RECORD_USAGE,
                effectcraft_regress::prune_build::USAGE,
                effectcraft_regress::runtime::USAGE,
                effectcraft_regress::control::USAGE,
                effectcraft_regress::media_cmd::USAGE,
            ] {
                eprintln!("       {}", u.trim_start_matches("usage: "));
            }
            ExitCode::from(2)
        }
    }
}
