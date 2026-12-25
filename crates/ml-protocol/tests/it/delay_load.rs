//! The worker's build script delay-loads exactly the CUDA DLLs the exe imports.

use effectcraft_ml_protocol::{CUDA_DELAY_LOADED, CUDA_WORKER_IMPORTS, cuda_dlls_missing_reason};

const BUILD_RS: &str = include_str!("../../../../apps/effectcraft-ml-worker/build.rs");

/// The quoted `.dll` names on build.rs's `DELAY_LOADED` line.
fn build_rs_list() -> Vec<String> {
    let line = BUILD_RS.lines().find(|l| l.trim_start().starts_with("const DELAY_LOADED")).expect("build.rs has DELAY_LOADED");
    line.split('"').skip(1).step_by(2).map(str::to_string).collect()
}

#[test]
fn build_rs_delay_loads_the_exes_own_cuda_imports() {
    assert_eq!(build_rs_list(), CUDA_DELAY_LOADED, "apps/effectcraft-ml-worker/build.rs and CUDA_DELAY_LOADED differ");
    assert!(CUDA_DELAY_LOADED.iter().all(|d| CUDA_WORKER_IMPORTS.contains(d)));
    assert!(!CUDA_DELAY_LOADED.contains(&"cublasLt64_13.dll"), "cuBLAS imports it, not the exe (LNK4199)");
    assert!(BUILD_RS.contains("/DELAYLOAD:{dll}") && BUILD_RS.contains("delayimp.lib") && BUILD_RS.contains("CARGO_FEATURE_CUDA"));
}

#[test]
fn the_missing_reason_names_the_dlls_and_the_fix() {
    let r = cuda_dlls_missing_reason(&["cublasLt64_13.dll".into()]);
    assert_eq!(r, "the graphics card's AI files are missing (cublasLt64_13.dll): get the AI libraries again in Help ▸ AI Add-ons");
}
