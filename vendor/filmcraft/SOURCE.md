# FilmCraft (vendored)

FilmCraft's pure-Rust codec and container crates that Hollistic builds (footage decoding,
`crates/media` and `crates/export`; Kokoro voices, `crates/dub`), so a fresh build needs no
GitHub (lane L4).

- Upstream: https://github.com/storytold/filmcraft at rev `d5ead4ba1ee2f1cd13cb86a4239aee2730a3d9f5`
  (also in `REV`). Licence: MIT OR Apache-2.0 (`LICENSE-MIT`, `LICENSE-APACHE`; `NOTICE` and
  `ATTRIBUTION.md` are upstream's).
- Copied from cargo's checkout of that rev (`%USERPROFILE%\.cargo\git\checkouts\filmcraft-*\d5ead4b`),
  never downloaded. The commit that adds this folder is the copy.
- Kept: the 29 crates in Hollistic's `Cargo.lock` from this rev (`crates/aac`, `ac3`, `apv`,
  `audio-dsp`, `av1`, `avi`, `bitstream`, `codecs`, `color`, `dng`, `dnx`, `frame`, `h264`, `hevc`,
  `isobmff`, `matroska`, `media`, `mpa`, `mpeg2v`, `mpegts`, `mxf`, `ogg`, `opus`, `prores`,
  `time`, `tts`, `tts-text`, `vp8`, `vp9`). Left out: their `tests/`, `examples/` and `benches/`
  folders and upstream's other crates, apps and docs.
- **One change inside a crate:** `crates/tts/src/kokoro/layers.rs` computes its one-group
  convolutions as matrix products (`conv1d`, `conv_transpose1d`, marked `Hollistic:`, with a test
  against candle's own). Reading aloud on the processor is several times faster.
- **One change to the workspace root `Cargo.toml`** (upstream's, so the crates' `workspace = true`
  rows resolve unchanged): its `craft-media` row points at `../craft-libs-f0ad6c1/crates/media`
  instead of craft-libs on GitHub at f0ad6c1, the same code. Its other git rows are not used by
  any crate kept here.

## Updating

Copy the new rev's crates (those `Cargo.lock` lists from FilmCraft) the same way, write `REV`,
re-apply the `craft-media` row and the change in `crates/tts` (unless upstream has it), and check that `Cargo.lock` lists the same packages. To work
against a FilmCraft checkout instead, point the `filmcraft-*` rows of the root `Cargo.toml` (and
`crates/dub/Cargo.toml`) at it.
