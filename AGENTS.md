# Hollistic: start here (for AI agents and people)

Hollistic is a video editor for low-end Windows PCs (target: GTX 1660 6 GB, 16 GB RAM, 6 cores)
that should feel like CapCut or Filmora: one track timeline, an inspector, a large effects
library and local AI tools (captions, voice isolation, background removal, face blur, upscaling,
frame interpolation). It is Rust: egui for the interface, wgpu for the GPU, no web view. It is
derived from EffectCraft, so crates, binaries and ids keep `effectcraft` names; only text users
see says Hollistic. **Don't rename crates or ids.**

Read in this order, and stop when you know enough:

1. this file (rules and the work loop);
2. [docs/map.md](docs/map.md): every crate, the request flow, and "where is feature X";
3. [docs/recipes.md](docs/recipes.md): step-by-step recipes (add a command, menu item, effect,
   panel, dialog, preference, AI tool, project field, guide page; fix a crash; remove a feature;
   run and screenshot the app);
4. the `AGENTS.md` of the crate you edit: [engine](crates/engine/AGENTS.md),
   [ui-egui](crates/ui-egui/AGENTS.md), [effects](crates/effects/AGENTS.md);
5. the `//!` doc at the top of the file you edit (they are accurate).

## The work loop

```sh
# build and run (the `gate` profile: release speed, fast incremental rebuilds; .cargo/config.toml)
cargo build -p effectcraft --profile gate
cargo run -p effectcraft --profile gate -- --demo            # add --control 9877 to drive it

# test what you touched (filters are substrings of test paths)
cargo test -p <crate> --profile gate [filter]
cargo test -p effectcraft-engine --profile gate --test it tests_<area>    # engine integration tests
cargo test -p effectcraft-engine --profile gate --lib guide_               # after menu or docs/user edits

# before you finish
rustfmt --edition 2024 <the files you changed>                # not `cargo fmt --all`
cargo clippy --profile gate --workspace --all-targets -- -D warnings
cargo xtask docs                                              # the agent guides name only real files
cargo xtask ci --affected                                     # every gate, only for crates your change can affect
```

- There is no CI: the checks above are the gate, so run them before you call a change done.
- The toolchain is pinned (`rust-toolchain.toml`); rustup installs it on the first build. A cold
  build takes 10–15 minutes; run long commands in the background.
- Filter cargo output with `grep -E "^(error|warning)|-->|test result|FAILED|panicked"`.
- Confirm a UI change by looking at it: `cargo run -p effectcraft-ui-egui --profile gate --example snapshot -- --out ui.png`
  or `ui.screenshot` over the control channel ([recipes](docs/recipes.md#see-your-change-run-drive-screenshot)).
- Golden render tests (`--test it golden_`) must stay identical unless you mean to change the
  picture: `UPDATE_GOLDEN=1` rewrites them; look at the frames first.
- Don't run `packaging/windows/make-portable.ps1 -SkipBuild` after a plain `cargo build` or
  `cargo test` for a release: those replace the CUDA AI worker with a CPU-only one (the script
  refuses it). Let the script build.
- Report what you ran and what you could not run. A known flaky test is
  `export decode_notes::the_gpu_note_names_the_accelerator` under GPU load.

## How the program is built (five ideas)

1. **Everything is a command** (`crates/engine/src/cmd.rs`, one module per area in
   `crates/engine/src/cmd/`): id, label, params doc, enabled(), run(). Menus, shortcuts, panels,
   the CLI, the control channel and MCP all run commands by id. **A feature is a command first;
   the UI only calls it.** The `params` string is the agent-facing JSON Schema: keep it accurate.
2. **The UI never edits the document directly.** Panels call
   `crate::menus::invoke(app, ctx, id, json)`; drags pass a `merge` key so one drag is one undo step.
3. **Edits go through `Session::edit`**, which makes one undo step and leaves the document
   untouched on error.
4. **One timeline.** Every composition is a sequence on tracks; a clip is a layer with clip
   metadata. Everything animatable is a `Property` in the layer's property tree, addressed by
   paths (`transform/position`, `effects/#1/blurriness`, `@uid`). Time is `effectcraft_time::Tick`.
5. **Everything is agent-drivable.** Every interactive widget registers an automation id
   (`app.auto.add(id, rect, label)`), and every command is listed with its schema by
   `command.list` / MCP `list_commands`.

## Rules that must not be broken

### Never crash

People trust the editor with hours of work. A malformed project or media file, a bad parameter
from an agent, a corrupt settings file or a full disk must produce an error the user can act on,
never a crash and never lost work. This outranks feature work.

- Fail with `Result` and `?`, with an error that says what to do. **No `unwrap()`, `expect()`,
  `panic!`, `unreachable!`, `todo!` or `unimplemented!` in non-test code**; crate roots carry
  `#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unimplemented, clippy::todo, clippy::unreachable)]`
  and new crates copy it. The only exception is a provably infallible literal:
  `#[allow(clippy::expect_used)]` + `.expect("why this cannot fail")`.
- **No `unsafe`** (`unsafe_code = "forbid"`), except the NVIDIA bindings in `native/nvcodec`, the Windows capture bindings in `native/wincapture` and the Media Foundation decoder in `native/mfdecode`.
- Every number derived from input is hostile: `get()` instead of `[i]`, char-boundary string
  slicing, checked or saturating arithmetic, guard division by zero and NaN, cap allocations.
- Bound recursion (projects and nested comps can be cyclic). Handle lock poisoning.
- Every crash fix comes with a test that panicked before the fix.
- Tests, benches and `xtask` may `unwrap()`.
- The panic guard around commands (`crates/engine/src/system/guard.rs`) is a safety net, not a fix.

### Licences, assets and clean room

- Dependencies, models and assets use permissive licences only: `MIT`, `Apache-2.0`,
  `BSD-2-Clause`, `BSD-3-Clause`, `ISC`, `Zlib`, `Unicode-3.0`, `BSL-1.0`, `CC0-1.0`, `OFL-1.1`,
  `CC-BY-4.0`, `CC-BY-SA-4.0`, public domain, or `MPL-2.0` used unmodified. No GPL/LGPL/AGPL code,
  no non-commercial or no-derivatives assets. Check before adding a dependency.
- **No Adobe artwork in any form** (icons, cursors, fonts, LUTs, presets, screenshots, traced or
  "inspired-by" copies), and no other product's logos (Discord, GitHub…). Icons are drawn in code
  (`crates/ui-egui/src/icons.rs`).
- Every asset file `X` gets an `X.attribution` sidecar (asset, title, author, source, license,
  license-file, added, notes) and a line in `ATTRIBUTION.md`; `cargo xtask assets` checks it.
  When in doubt, leave it out and draw or generate it.
- Clean room: implement formats and codecs from public specifications and observed behaviour.
  Never read or copy another product's code, or a reference decoder's source while implementing a
  format. ffmpeg may be used only as an external test oracle, never linked or shipped.
- Never commit large binaries, model weights or test media; tests generate what they need.

### Engineering

- **Layering** (`cargo xtask layers`): a crate depends only on lower layers ([map](docs/map.md#crates)).
  Pure logic goes in a small crate below the engine when it can (the engine compiles slowly).
- **Dates and times** go through `chrono`; no hand-rolled calendar code.
- **No community links and no update checks.** Help opens the built-in guide (`docs/user`); no
  links to websites, chat servers or issue trackers anywhere in the program.
- **Interface text is English only**; plain words a first-time video editor understands; dialog
  labels end in ASCII `...`; shortcuts are written `Cmd` in code (Ctrl on Windows).
- **Keep the user guide true.** When you add, move, rename or remove a menu item, update
  `docs/user` in the same change ([docs/user/AGENTS.md](docs/user/AGENTS.md)); tests check every
  bold menu path.
- **Keep old projects opening.** New project fields are `#[serde(default)]`; removed effects go in
  `REMOVED` (`crates/effects/src/curation.rs`), not out of existence.
- New workspace crates include `[lints] workspace = true`, an entry in `LAYERS` (`xtask/src/main.rs`)
  and a line in the root `default-members`.
- Guards explain themselves: a check that looks removable says what it prevents. Read that before
  changing it.
- Contributor credits (About window) come from `contributors/people.toml` (people add only their
  own entry, and only after being asked) and the generated `contributors/contributors.json` (never
  hand-edit).
- `plan/` is an optional gitignored notebook. Don't ask for it, don't stop when it is absent, and
  never commit what it holds.

## Docs worth knowing

| Doc | What |
|---|---|
| [docs/map.md](docs/map.md) | crates, request flow, feature index |
| [docs/recipes.md](docs/recipes.md) | how to add or change things |
| [docs/README.md](docs/README.md) | every doc, current or historical |
| [docs/automation.md](docs/automation.md) | driving the program: MCP tools, CLI, repro scripts |
| [docs/control-protocol.md](docs/control-protocol.md) | the live app's control channel |
| [docs/testing.md](docs/testing.md) | test binaries, oracles, the UI harness |
| [docs/editing.md](docs/editing.md) | how the timeline behaves |
| [BUILDING.md](BUILDING.md) | build, package, the portable folder |
