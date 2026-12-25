//! A CUDA build of the worker delay-loads the CUDA DLLs it imports, so it starts
//! without them and runs the models on the CPU (`effectcraft_ml::device` checks for them before
//! Candle opens the GPU; the host starts it with `--cpu` when they're missing).
//!
//! The list is the exe's own imports (`effectcraft_ml_protocol::CUDA_DELAY_LOADED`, which a test
//! keeps equal to this one): `cublasLt64_13.dll` is imported by cuBLAS, not by the exe, and the
//! linker warns (LNK4199) about a delay-load of a DLL the exe doesn't import.

const DELAY_LOADED: [&str; 2] = ["cublas64_13.dll", "curand64_10.dll"];

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    let cuda = std::env::var_os("CARGO_FEATURE_CUDA").is_some();
    let msvc = std::env::var("CARGO_CFG_TARGET_ENV").is_ok_and(|e| e == "msvc");
    if cuda && msvc {
        for dll in DELAY_LOADED {
            println!("cargo:rustc-link-arg-bins=/DELAYLOAD:{dll}");
        }
        println!("cargo:rustc-link-arg-bins=delayimp.lib");
    }
}
