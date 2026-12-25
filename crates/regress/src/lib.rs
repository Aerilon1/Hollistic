//! The regression suite and the install checkpoint gate.
//!
//! `cargo run -p effectcraft-regress --profile gate -- gate` is the one command that says pass or fail
//! for an install checkpoint on this machine: the parts of
//! `cargo xtask ci` that can pass here, with this machine's known failures handled by a reviewed
//! list (`known-failures.json`) instead of by judgment.
//!
//! `cpu [WORKFLOW…]` runs the golden workflows (`workflows/*.json`) on the CPU tier against the
//! references in `..\regression\`; `bless …` makes a run the new reference (`refs`).
//! `gpu [WORKFLOW…]` runs them with the real CUDA worker and the GPU compositor (`gpu`),
//! `smoke --cli <exe>` checks an installed CLI's AI runtime (`smoke`).
//!
//! A lib plus a thin bin, so that the integration tests of later packages can import the modules.
//! Layer 6, beside `cli`: it must not depend on `effectcraft-cli` or `effectcraft`.
#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unimplemented, clippy::todo, clippy::unreachable)]

// `gate --changed <rev>`: changed files → crates → dependents, and the runner.
pub mod changed;
pub mod clippy;
pub mod gate;
pub mod known;
pub mod proc;
pub mod testrun;
// The workflow harness: media, stand-ins, the CPU session, the runner, metrics, the
// reference store and the report.
pub mod compare;
// The golden workflows' Rust checks and the runner every entry point uses;
// the dialogue and round-trip checks.
pub mod checks;
pub mod hooks;
pub mod media;
pub mod refs;
pub mod report;
pub mod session;
pub mod standins;
pub mod workflow;
// The GPU tier: the parent and its child process, GPU reference storage, the machine id
// and the post-install smoke test.
pub mod gpu;
pub mod gpu_child;
pub mod machine;
pub mod smoke;
pub mod stored;
// Timings, their history and "vs last 5", and failing frames as triptychs.
pub mod timing;
pub mod triptych;
// The playback and export benchmark (`perf`, not part of the gate).
pub mod perf;
// Hollistic: the signature looks as look objects (they left the app).
pub mod sig_looks;
// The gate cache's record, `prune-cache`, `size` and `record-units`.
pub mod prune;
// `prune-build` (the old prune-build-cache.ps1).
pub mod prune_build;
// `runtime` (the old setup-runtime.ps1): the AI runtime's DLLs, runtime.json and the check.
pub mod runtime;
pub mod runtime_wheel;
// `control` (the one-request control-channel client) and `media` (any generator's media on demand), for the usability walks.
pub mod control;
pub mod media_cmd;
