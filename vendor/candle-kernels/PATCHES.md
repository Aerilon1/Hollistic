# candle-kernels (vendored)

Candle's CUDA kernels, used through `[patch.crates-io]` in the workspace `Cargo.toml`
so the ML worker's sm_75 build compiles with CUDA 13.

- Upstream: crates.io `candle-kernels` 0.11.0 (https://github.com/huggingface/candle, commit
  `31f35b147389700ed2a178ee66a91c3cc25cc80d`, path `candle-kernels`). Licence: MIT OR
  Apache-2.0 (the package ships no licence file).
- Vendored: the registry package as cargo unpacked it (`src/`, `build.rs`, `Cargo.toml`,
  `Cargo.toml.orig`, `README.md`). The first commit adding this folder is the pristine copy;
  `git log -p -- vendor/candle-kernels` shows every change below.
- Drop this copy (and the patch line) when a candle-kernels release guards the two functions
  below by the CUDA version itself.

## Patches

1. **`src/compatibility.cuh`**: the `__hmax_nan` / `__hmin_nan` fallbacks are defined only for
   `__CUDA_ARCH__ < 800` **and** `__CUDACC_VER_MAJOR__ < 13`. CUDA 13's `cuda_fp16.hpp` defines
   both for every architecture, so with `CUDA_COMPUTE_CAP=75` nvcc stopped on the redefinition.
   For compute capability 8.0 and newer (the main worker's `sm_120a`) the block was already
   skipped: that build's PTX is unchanged (3422 compared all 11 files: 9 byte-identical;
   `indexing` and `quantized` differ only in the source path nvcc embeds, an assert's file name
   and the path-hashed `_INTERNAL_` prefix, so they match once those are normalized).
2. **`src/mmq_gguf/mmq_common.cuh`** (lite): `NO_DEVICE_CODE` passes the fixed name `"mmq_gguf"`
   instead of `__FILE__`. nvcc wrote the absolute path of the build PC's checkout into the
   worker's device code (the message of a fallback that never runs on a supported card), which
   `make-portable.ps1`'s check for the builder's folder names rightly refused.
3. **`build.rs`** (lite): `rerun-if-changed=src` and `.watch(["src"])` on the static kernels'
   builder, so a changed header (patch 2) rebuilds them: cudaforge's cache hashed only the `.cu`
   files and kept the old objects.
