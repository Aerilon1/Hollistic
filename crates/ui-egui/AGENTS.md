# effectcraft-ui-egui: guide

The whole interface, in egui: the dock and panels, the viewer, the NLE timeline, the inspector,
dialogs, menus, and the control channel that lets agents drive and screenshot the live app.
Recipes: [panel](../../docs/recipes.md#add-a-panel),
[dialog](../../docs/recipes.md#add-a-dialog-or-other-ui-only-command),
[inspector section](../../docs/recipes.md#add-a-clip-inspector-section),
[timeline](../../docs/recipes.md#change-the-nle-timeline).

## Layout

| Path | What |
|---|---|
| `src/lib.rs` | `EffectcraftApp` (app state: `session`, `ui`, `dialog`, `dialog_state`, `auto`, `tokens`) and `enum Dialog` |
| `src/app/` | the frame loop (`frame.rs`), files, input, playback, window placement |
| `src/dock.rs` | `PanelKind` (variant names are saved-layout keys), `ALL`, titles, workspaces |
| `src/panels.rs` | `panels::show`: one arm per panel |
| `src/panels/pages.rs` | merged panels drawn as tabs (Media, Inspector, Effects…) |
| `src/panels/edit_timeline/` | the NLE timeline: `mod.rs` (drawing, gestures), `menus.rs` (clip context menus), `toolbar.rs`, `key_lane.rs`, `transitions.rs`, `drop.rs`, `export.rs` (the Export window) |
| `src/panels/timeline_core.rs` | time mapping, zoom and snapping shared by the timeline |
| `src/panels/effect_controls/` | the Inspector (`panel.rs` lays out its sections) |
| `src/panels/clip_inspector.rs`, `src/panels/clip_attrs.rs` | clip fields and the attributes strip |
| `src/panels/dialogs.rs` | `DialogState`, `dialogs::show`, the `modal*` helpers |
| `src/menus/` | `invoke.rs` (run a command from the UI), `frontend.rs` (handle UI-only commands), `commands.rs` (UI-only keys) |
| `src/control.rs`, `src/control/` | the JSON-lines control channel (`--control <port>`) |
| `src/automation.rs` | the automation id registry (`app.auto`) |
| `src/theme.rs`, `src/icons.rs`, `src/widgets.rs` | colour and size tokens, code-drawn icons, shared widgets |
| `examples/snapshot.rs` | headless screenshot of the UI |

## Conventions

- Change the document only by running commands: `crate::menus::invoke(app, ctx, id, json)` (or
  `panel_kit::exec`). Drags pass `"merge"` so that a drag is one undo step.
- Register every interactive widget: `app.auto.add("area.thing", rect, "Label")`, with the ids
  listed in the module's `//!` doc. Icon-only buttons need `.on_hover_text` (their accessible name).
- Colours and sizes come from `app.tokens`; icons from `src/icons.rs` (no image files).
- Strings are plain English literals; `i18n::tr` is a pass-through kept in older code.
- Long work runs as an engine background job, never on the UI thread.

## Tests

- `tests/it/` (one binary, `egui_kittest`): `cargo test -p effectcraft-ui-egui --profile gate --test it <filter>`.
  `tests/ui_custom/`: `--test ui_custom -- <module>::`.
- Audits that loop over every panel: `ui_accessibility`, `ui_accessibility_audit` (a ratchet
  baseline), and `every_panel_registers_automation_ids` (debug builds only, so run it without `--profile gate`).
- Look at the result: `cargo run -p effectcraft-ui-egui --profile gate --example snapshot -- --out ui.png [--step '<control json>']`.
