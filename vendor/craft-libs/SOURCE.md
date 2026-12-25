# craft-libs (vendored)

The Craft apps' shared libraries that Hollistic builds, so a fresh build needs no GitHub.

- Upstream: https://github.com/storytold/craft-libs at rev `e7c3dda7f3e339dd2c8d40fc4eb405472be1a1e4`
  (also in `REV`). Licence: MIT OR Apache-2.0 (`LICENSE-MIT`, `LICENSE-APACHE`; `NOTICE` and
  `ATTRIBUTION.md` are upstream's).
- Copied from cargo's own checkout of that rev (`%USERPROFILE%\.cargo\git\checkouts\craft-libs-*\e7c3dda`),
  never downloaded. The commit that adds this folder is the copy; `git log -p -- vendor/craft-libs`
  shows any change after it.
- Kept: the crates in Hollistic's `Cargo.lock` from this rev and nothing else: `crates/audio`,
  `docpath`, `ecproj-format`, `fonts-build`, `i18n`, `media`, `pdf`, `quit`, `video`, and
  `vendor/hayro-syntax`, `vendor/hayro-jbig2` (craft-libs' patched Hayro parser, used through the
  root `[patch.crates-io]`). craft-ui is `vendor/craft-ui` (a patched copy, its own `PATCHES.md`).
  The root `Cargo.toml` is upstream's, so the crates' `workspace = true` fields resolve unchanged
  (cargo reads the nearest workspace root above a path dependency); its other members, its
  `[patch]` rows and git rows are not used by Hollistic's build (only the root workspace's
  `[patch]` applies), and this folder is not meant to be built on its own.
- Left out: each crate's `tests/`, `examples/` and `benches/` folders (test fixtures and media,
  not needed to build), and upstream's other crates, docs and scripts. Nothing inside a crate
  was changed.

## Updating

Copy the new rev's crates the same way (one commit, the copy as taken), write `REV`, re-vendor
`vendor/craft-ui` at the same rev (its `PATCHES.md`), and check `Cargo.lock` with
`cargo xtask pdf-deps` and the `dock_tabs` REV test (`cargo test -p effectcraft-ui-egui --test
ui_custom -- the_vendored_craft_ui_is_at_the_pinned_rev`). FilmCraft pins an older craft-media of
its own: see `vendor/craft-libs-f0ad6c1/SOURCE.md`.
