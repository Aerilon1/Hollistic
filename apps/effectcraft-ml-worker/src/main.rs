//! `effectcraft-ml-worker`, Hollistic's ML worker process.
//!
//! Started by the editor (and the CLI) with piped stdin/stdout; speaks the JSON-lines protocol
//! in `docs/ml-protocol.md`. Order matters: arguments → log → devices (CUDA, ONNX Runtime: every
//! DLL is loaded on this thread before stdin is read) → the request loop. Exits with 0 when stdin
//! closes or on `quit`, 2 on bad arguments. Everything lives in `effectcraft-ml`.

#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unimplemented, clippy::todo, clippy::unreachable)]

use std::process::ExitCode;
use std::sync::Arc;

use effectcraft_ml::config::{Config, Parsed, USAGE};
use effectcraft_ml::engine::{Engine, Sink};
use effectcraft_ml::logging::{Logger, ROTATE_BYTES};
use effectcraft_ml::models::Registry;
use effectcraft_ml::{device, worker};

fn main() -> ExitCode {
    let config = match Config::from_process() {
        Ok(Parsed::Run(c)) => c,
        Ok(Parsed::Help) => {
            print!("{USAGE}");
            return ExitCode::SUCCESS;
        }
        Ok(Parsed::Version) => {
            println!("effectcraft-ml-worker {} (protocol {}, cuda: {})", env!("CARGO_PKG_VERSION"), effectcraft_ml::protocol::PROTOCOL, device::CUDA_BUILD);
            return ExitCode::SUCCESS;
        }
        Err(e) => {
            eprintln!("effectcraft-ml-worker: {e}");
            return ExitCode::from(2);
        }
    };
    let level = if config.verbose { log::LevelFilter::Debug } else { log::LevelFilter::Info };
    let logger = match config.log_path() {
        Some(path) => Logger::file(&path, ROTATE_BYTES, level).unwrap_or_else(|e| {
            eprintln!("effectcraft-ml-worker: cannot write the log {}: {e}; logging to stderr", path.display());
            Logger::stderr(level)
        }),
        None => Logger::stderr(level),
    };
    if let Err(e) = effectcraft_ml::logging::install(logger) {
        eprintln!("effectcraft-ml-worker: {e}");
    }
    log::info!("effectcraft-ml-worker {} starting (pid {}, cuda build: {})", env!("CARGO_PKG_VERSION"), std::process::id(), device::CUDA_BUILD);

    let registry = match Registry::load(config.registry.as_deref()) {
        Ok((r, warnings)) => {
            for w in warnings {
                log::warn!("model registry: {w}");
            }
            r
        }
        Err(e) => {
            // The built-in entries still work.
            log::error!("{e}");
            Registry::builtin()
        }
    };
    let device = device::init(&config);
    // Test / dev only: the emulation line, and the VRAM ballast held before the engine reads the card.
    if let Some(line) = effectcraft_ml::protocol::emulate::startup_line() {
        log::warn!("{line}");
    }
    let _ballast = match config.hold_vram.map(|want| device::hold_vram(&device, want)).transpose() {
        Ok(b) => {
            if let Some(b) = &b {
                log::warn!("--hold-vram: holding {:.1} GB of video memory (test only); {:?} free now", b.bytes() as f64 / (1u64 << 30) as f64, device.vram());
            }
            b
        }
        Err(e) => {
            log::error!("--hold-vram: {e}");
            eprintln!("effectcraft-ml-worker: --hold-vram: {e}");
            return ExitCode::from(2);
        }
    };
    // The measured cost table, kept across sessions.
    let costs = config.costs_path();
    let cuda = device.is_cuda();
    let engine = Engine::new(config, device, registry, Sink::new(Box::new(std::io::stdout())));
    // Without CUDA the models live in system RAM: it sizes the memory profile and
    // guards nested jobs (one reading now, then in the background).
    let engine = if cuda {
        log::info!("memory profile: {}", engine.profile().label);
        engine
    } else {
        engine.with_ram_probe(effectcraft_ml::ram::RamWatch::new(std::sync::Arc::new(effectcraft_ml::ram::read)).probe())
    };
    let engine = Arc::new(match costs {
        Some(path) => engine.with_costs_file(path),
        None => engine,
    });
    // The optimised ONNX copies (ClearVoice's) in the worker's cache folder.
    engine.set_onnx_cache(Some(effectcraft_ml::config::default_onnx_cache_dir(|k| std::env::var_os(k))));
    match worker::serve(engine, Box::new(std::io::BufReader::new(std::io::stdin()))) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            log::error!("{e}");
            ExitCode::FAILURE
        }
    }
}
