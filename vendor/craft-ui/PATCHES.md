# craft-ui (vendored)

craft-libs' shared egui controls and docking surface, the workspace `craft-ui` dependency
(`path = "vendor/craft-ui"` in the root `Cargo.toml`) so dock tab strips can wrap
onto more rows.

- Upstream: https://github.com/storytold/craft-libs, path `crates/ui`, at the rev in `REV` (the
  rev of `vendor/craft-libs`, its `REV`). Licence: MIT OR Apache-2.0 (`LICENSE-MIT`,
  `LICENSE-APACHE`, copied from the craft-libs root with its `rustfmt.toml` and `clippy.toml`).
- Copied from cargo's own checkout of that rev (`%USERPROFILE%\.cargo\git\checkouts\craft-libs-*\<rev>`),
  never downloaded. The first commit adding this folder is the copy as taken; `git log -p --
  vendor/craft-ui` shows every change below.
- Left out: `tests/fonts`, `tests/snapshots` (font and image assets, which would need attribution
  sidecars) and `tests/web` (the browser font test's Python server). `own-tests.sh` takes the fonts
  from the checkout when it runs the tests.
- `Cargo.toml`: the `workspace = true` fields, lints and dependencies written out with craft-libs'
  root values (craft-fonts-build and craft-i18n as path dependencies on `vendor/craft-libs`, the
  same rev; git dependencies before lane L4), `publish = false`, and an empty `[workspace]` with
  craft-libs' egui / winit `[patch.crates-io]` rows, pointed at `vendor/egui` and `vendor/winit`.
- **Tests:** `bash vendor/craft-ui/own-tests.sh` (offline, a scratch copy with its own target dir;
  the script says why). On this machine at the pristine copy: lib 520 passed, 10 failed (the SVG
  loader tests, `icons::tests::egui_svg_loader_…` and the nine `panes::rail_tests::…`: the scratch
  copy has no `svg` feature, a machine reason), `docking_workflows` 1 passed.

## After an upstream bump of craft-libs (the `upstream` skill)

`crates/ui-egui/tests/ui_custom/dock_tabs.rs` `the_vendored_craft_ui_is_at_the_pinned_rev` fails
when `vendor/craft-libs/REV` differs from `REV`. Then re-vendor: copy the new rev's
`crates/ui` here as above (one commit, the copy as taken), write `REV`, re-apply each patch below
on top (another commit), and run `own-tests.sh` and the `dock_tabs` tests. If upstream has tab
wrapping of its own by then, drop this copy and point the root `craft-ui` row at
`vendor/craft-libs/crates/ui` (copied unchanged) instead.

Re-vendored at e7c3dda by queue package 9400 (the upstream sync): the copy as taken, then
these patches re-applied unchanged (`git apply -3`, clean).

## Patches

Every change is marked `custom (EffectCraft 2586)` in the source.

1. **`DockStyle::wrap_tabs`** (`src/docking/surface.rs`, a field and its `false` default): tab
   strips that wrap onto rows. Off, every strip is upstream's. EffectCraft's `dock_ui::dock_style`
   turns it on and sets `drag_bar_width` to 12 pt.
2. **The wrapped strip** (new `src/docking/render/group/wrap.rs`; `src/docking/render/group.rs`:
   `mod wrap;` and a three-line early branch in `Renderer::group`): `wrap()` lays the tabs out as a
   pure function of the strip's size (natural widths left to right, a tab that does not fit starts
   a row, every row but the last stretched to the row's end, the last keeping `drag_bar_width`
   for the drag bar, the first row ending at the host's header, the rows below it full width; a
   tab cut with "…" only when wider than a whole row; the host's extra tabs wrap after the panel
   tabs). The strip is rows × `tab_height` tall and the body starts below it. A group too short
   for its rows (it keeps `min_pane` for its body; a minimized one keeps its rect) falls back to
   upstream's shrink-then-overflow fit in the last row that fits. `Renderer::wrapped_group` draws
   what `group` draws, on those rows.
3. **Drops on wrapped rows** (`src/docking/targets.rs`): `resolve_drop_on` picks the tab a drop
   lands before by row, then by the tab's middle (`lands_before`), and `tab_insertion_marker`
   stands in that tab's row, or after the last visible tab (`wrapped_slot`). A strip of one row is
   unchanged (both reduce to upstream's test).
4. **Tests** (new `src/docking/render/group/wrap/tests.rs`, `src/docking/wrap_tests.rs`;
   `src/docking/mod.rs`: `mod wrap_tests;`): the layout swept across widths, the rows and body in
   a frame, drops on a lower row's tab and past the last tab, a tab dragged out of a lower row,
   the overflow fallback, the insertion mark. With the patches: lib 533 passed, the same 10
   machine-reason failures, `docking_workflows` 1 passed.
