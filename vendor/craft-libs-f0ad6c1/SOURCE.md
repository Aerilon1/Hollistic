# craft-libs at f0ad6c1: craft-media for FilmCraft (vendored)

FilmCraft's own workspace pins an older craft-media than Hollistic's, and its `filmcraft-bitstream`,
`filmcraft-isobmff` and `filmcraft-matroska` build against that one. Both stay in the build, as
they did when they came from git (lane L4).

- Upstream: https://github.com/storytold/craft-libs at rev `f0ad6c1e1d297908915f4be315b0fcfc9be7b5d4`
  (also in `REV`), path `crates/media`. Licence: MIT OR Apache-2.0 (`LICENSE-MIT`,
  `LICENSE-APACHE`).
- Copied from cargo's checkout of that rev, never downloaded; `tests/` left out. Nothing inside
  the crate was changed.
- **One change to the workspace root `Cargo.toml`:** `[workspace.package] version` is
  `0.1.0+f0ad6c1` instead of `0.1.0`. Cargo writes path packages to `Cargo.lock` without a
  source, so two path packages named craft-media 0.1.0 collide ("package collision in the
  lockfile"); build metadata tells them apart and is ignored by version requirements, so every
  `version = "0.1.0"` still matches. The crate's code and dependencies are unchanged.
- `vendor/filmcraft/Cargo.toml` points its `craft-media` workspace row here.

When FilmCraft moves to Hollistic's craft-libs rev, drop this folder and point that row at
`../craft-libs/crates/media`.
