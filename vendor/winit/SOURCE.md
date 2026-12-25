# winit, the Craft suite's fork (vendored)

The window library under eframe, used through the root `[patch.crates-io]` row, so a fresh build
needs no GitHub (lane L4).

- Upstream: https://github.com/storytold/winit at rev `a517b3846ee8457d84ee4975110bfda6797c44dc`
  (also in `REV`), a fork of https://github.com/rust-windowing/winit 0.30.13; the fork's own
  changes are in its `PATCHES.md`. Licence: Apache-2.0 (`LICENSE`).
- Copied from cargo's checkout of that rev (`%USERPROFILE%\.cargo\git\checkouts\winit-*\a517b38`),
  never downloaded. The commit that adds this folder is the copy. The crate is the repository
  root; `Cargo.toml` is unchanged. `dpi/` is its workspace member (the build uses dpi from
  crates.io, as before).
- Left out: `tests/`, `examples/` (the example images among them), `docs/` (images the API docs
  link to on GitHub) and upstream's CI files. Nothing inside the crate was changed.

## Updating

Copy the new rev the same way, write `REV`, and check that `Cargo.lock` lists the same packages.
