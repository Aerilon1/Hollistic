# effectcraft-engine: guide

The session, undo history, every command, the menus, preferences, shortcuts, background jobs and
the built-in help. Every frontend (UI, CLI, control channel, MCP) goes through `Session::execute`.
Recipes: [docs/recipes.md](../../docs/recipes.md). Code map: [docs/map.md](../../docs/map.md).

## Layout

| Path | What |
|---|---|
| `src/cmd.rs` | `CommandSpec`, the `cmd!` / `query!` macros, `command_specs()` (one `v.extend(x::specs())` per module), `find(id)`. Re-exported as `crate::commands`. |
| `src/cmd/<area>.rs` | one module per area: `specs()` plus the run functions. `src/cmd/params.rs` has the param helpers, `src/cmd/enabled.rs` the enabled checks, `src/cmd/schema.rs` turns `params` docs into JSON Schema. |
| `src/cmd/frontend.rs` | UI-only commands (`fe!`): they push `Event::Frontend` for the UI to handle |
| `src/cmd/edit_tracks/` | the timeline's `clip.*`, `track.*`, `sequence.*` commands (logic in `crates/sequence-edit`) |
| `src/cmd/query.rs` | `command.list`, `command.describe`, `project.summary`, `comp.info`, `editor.state` |
| `src/session.rs`, `src/session/` | `Session`; `dispatch.rs` (execute: lookup, param check, enabled, guarded run, journal); `edit.rs` (`Session::edit`, undo/redo, project upgrades on open) |
| `src/history.rs`, `src/undo_group.rs` | the branching undo history; folding sub-commands into one step |
| `src/menus.rs` | the menu bar as an indented text `TREE` (`Label`, a pipe, `command.id {params}`, optionally a pipe and a shortcut) |
| `src/settings/prefs/` | preferences: `sections.rs` (fields), `dialog.rs` (Settings dialog rows), `document.rs` (migration) |
| `src/settings/shortcuts.rs`, `src/settings/shortcuts/help.rs` | key bindings and conflicts; one plain sentence per command (`DESCRIPTIONS`) |
| `src/background/jobs.rs` | background tasks (`s.spawn_task`), progress, toasts |
| `src/render_queue.rs` | export jobs |
| `src/home/` | start screen data, templates, Learn, and `guide.rs` (the F1 guide built from `docs/user/`) |
| `src/analysis/models.rs` | in-process models (face, roto) and their downloads |
| `src/fork_compat.rs` | what only Hollistic can read (every effect not in upstream needs a row) |
| `src/system/guard.rs` | the panic guard around commands and jobs |
| `src/error.rs` | `EngineError`, `Result` |

## Conventions

- `run(&mut Session, &Value) -> Result<Value>`; change the document only inside
  `s.edit(label, merge, |project, editor| …)`; return a small JSON result.
- Parse params with `str_p` / `f_p` / `b_p` / `comp_id` / `layers_p`; reject with
  `bad("my.cmd", "what is wrong, and the valid range")`.
- Keep the `params` doc string exact: agents get their JSON Schema from it, and unknown keys are refused.
- Heavy or reusable logic belongs in a crate below the engine (`crates/cuts`, `crates/audio`,
  `crates/sequence-edit`…): the engine is the slowest crate to compile.
- Module docs (`//!`) list the module's commands; update them with the code.

## Tests

- Unit tests: `src/tests/` (listed in `src/tests.rs`) and `mod tests` files beside the code:
  `cargo test -p effectcraft-engine --profile gate --lib <filter>`.
- Integration tests: `tests/it/` is one binary (modules listed in `tests/it/main.rs`, fixtures in
  `tests/data/`): `cargo test -p effectcraft-engine --profile gate --test it <filter>`.
- A session for a test: `Session::default()`, then `s.execute("comp.new", json!({…}))`. Tests that
  need footage copy the stub `session()` helper from `tests/it/tests_faceblur.rs`.
- After menu, shortcut or docs changes run `--lib menus::tests`, `--lib guide_` and `--lib shortcuts`;
  after render or project-loading changes, `--test it golden_`.
- `cargo test -p effectcraft-engine --profile gate --lib dump_specs -- --ignored --nocapture` prints every command.
