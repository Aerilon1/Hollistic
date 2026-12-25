# egui, the Craft suite's fork (vendored)

The egui family Hollistic's interface is built with, used through the root `[patch.crates-io]`
rows, so a fresh build needs no GitHub (lane L4).

- Upstream: https://github.com/storytold/egui at rev `6d518fc799681571963842f95b55a6b68431b15a`
  (also in `REV`), a fork of https://github.com/emilk/egui 0.37; the fork's own changes are in
  its `PATCHES.md`. Licence: MIT OR Apache-2.0 (`LICENSE-MIT`, `LICENSE-APACHE`). The fonts in
  `crates/epaint_default_fonts/fonts` carry their own licences (the `.txt` files beside them,
  `ATTRIBUTION.md` and `NOTICE` at the repository root, and a sidecar each).
- Copied from cargo's checkout of that rev (`%USERPROFILE%\.cargo\git\checkouts\egui-*\6d518fc`),
  never downloaded. The commit that adds this folder is the copy.
- Kept: the crates in Hollistic's `Cargo.lock`: `crates/ecolor`, `eframe`, `egui`, `egui-wgpu`,
  `egui-winit`, `egui_extras`, `egui_glow`, `egui_kittest`, `emath`, `epaint`,
  `epaint_default_fonts`. The root `Cargo.toml` is upstream's, unchanged (its other members and
  its winit `[patch]` row are not used: the root workspace patches winit to `vendor/winit`).
- Left out: the crates' `tests/`, `examples/` and `benches/` folders (snapshot images among
  them), `crates/egui/assets` (an image only a doc example uses), and upstream's other crates,
  examples, docs and web demo. Nothing inside a crate was changed.

## Updating

Copy the new rev's crates the same way, write `REV`, update the rev in `ATTRIBUTION.md`,
`NOTICE` and the font sidecars, and check that `Cargo.lock` lists the same packages.
