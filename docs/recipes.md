# Recipes: how to add or change things

Step-by-step, file-by-file. Each recipe ends with the tests that prove it. Paths are from the
repository root. Read [AGENTS.md](../AGENTS.md) first and [map.md](map.md) to find code.

Every command below uses the `gate` profile: `cargo test -p <crate> --profile gate [filter]`.

Contents: [command](#add-a-command) · [menu item](#add-a-menu-item) · [shortcut](#add-or-change-a-shortcut) ·
[dialog / UI-only command](#add-a-dialog-or-other-ui-only-command) · [effect](#add-an-effect) ·
[panel](#add-a-panel) · [inspector section](#add-a-clip-inspector-section) ·
[NLE timeline](#change-the-nle-timeline) · [preference](#add-a-preference) ·
[AI tool](#add-an-ai-tool) · [project field](#add-a-field-to-the-project-file) ·
[user guide page](#add-or-change-a-user-guide-page) · [fix a crash](#fix-a-crash) ·
[remove a feature](#remove-or-rename-a-feature) · [see your change](#see-your-change-run-drive-screenshot)

---

## Add a command

Everything the user can do is a command with a stable id. Menus, shortcuts, the UI, the CLI, the
control channel and MCP all run commands by id, so a new feature starts here.

1. **Pick a module** in `crates/engine/src/cmd/` (one file per area: `faceblur.rs`, `my_assets.rs`,
   `edit_clips.rs`…). For a new area, create `crates/engine/src/cmd/<area>.rs`, add `mod <area>;` to the
   module list at the top of `crates/engine/src/cmd.rs`, and add `v.extend(<area>::specs());` inside
   `command_specs()` in the same file.
2. **Declare the spec** in the module's `pub fn specs() -> Vec<CommandSpec>`:

   ```rust
   use super::{CommandSpec, always, b_p, bad, comp_id, f_p, has_comp, layers_p, str_p};
   use crate::{EngineError, Result, Session, cmd, query};

   pub fn specs() -> Vec<CommandSpec> {
       vec![
           //   id                   label         menu  shortcut  params doc (= the agent schema)        enabled   run
           cmd!("layer.autoFaceBlur", "Blur Faces", [], None, "{comp?, layers?, rate?: samples a second 1..30 (10)}", has_comp, auto_face_blur),
           query!("faceblur.info", "Face Blur Info", "{comp?, layer?, effect?}", info), // read-only, not journaled
       ]
   }
   ```

   - `params` is parsed into the command's JSON Schema (`crates/engine/src/cmd/schema.rs`) and
     unknown keys are rejected for agents. Keep it accurate: `key?` = optional, `a|b` = choices.
   - `menu` is usually `[]`; placement comes from the menu tree (next recipe). If you set it, it
     must match the tree.
   - Enabled functions live in `crates/engine/src/cmd/enabled.rs` (`always`, `has_comp`,
     `has_layers`, `has_keys`…). They return `Err("plain reason")` to grey the item out.
3. **Write the run function**: `fn foo(s: &mut Session, p: &Value) -> Result<Value>`.
   - Read params with the helpers in `crates/engine/src/cmd/params.rs`: `str_p`, `f_p`, `b_p`,
     `comp_id`, `layer_p`, `layers_p`, `time_p`; fail with `bad("my.cmd", "rate: 1 to 30")`.
   - **Change the document only inside `s.edit(label, merge, |project, editor| { … })`**
     (`crates/engine/src/session/edit.rs`). That is one undo step; an `Err` leaves the document
     untouched; no change = no step. To make several sub-commands one undo step, see
     `crates/engine/src/undo_group.rs` (`fold_undo`) or `cmd::app_more::grouped`.
   - Return a small `json!({...})` describing what changed (ids, counts); agents read it.
   - Errors: `crates/engine/src/error.rs` (`EngineError::BadParams`, `NoComp`, `Other("plain words")`).
     Never `unwrap`/`panic`.
4. **Explain it** for the keyboard-shortcut editor: add `("my.cmd", "One plain sentence.")` to
   `DESCRIPTIONS` in `crates/engine/src/settings/shortcuts/help.rs`.
5. **Test** in `crates/engine/tests/it/tests_<area>.rs` (add `mod tests_<area>;` to
   `crates/engine/tests/it/main.rs`). Pattern (from `tests_faceblur.rs`):

   ```rust
   let mut s = Session::default();
   s.execute("comp.new", json!({"width": 320, "height": 180})).unwrap();
   let r = s.execute("my.cmd", json!({"rate": 5})).unwrap();
   assert!(s.execute("my.cmd", json!({"rate": 0})).is_err());   // bad params refused
   s.execute("edit.undo", json!({})).unwrap();                   // and it undoes
   ```

   Tests that need footage set `Session { importer: Some(Arc::new(Stub)), footage: Arc::new(Stub), ..Default::default() }`
   with stub importers; copy the `session()` helper of a neighbouring test file.

Run: `cargo test -p effectcraft-engine --profile gate --test it tests_<area>` and
`cargo test -p effectcraft-engine --profile gate --lib plain_explanation`.

## Add a menu item

1. Add one line to the `TREE` text in `crates/engine/src/menus.rs`, two spaces per level:
   `  Blur Faces | layer.autoFaceBlur`. Bound params: `  Multiply | layer.setBlendMode {"mode":"Multiply"} | Shift+M`
   (an entry with params must state its own shortcut, if any). `---` is a separator; `...` (ASCII)
   ends labels that open a dialog. Top-level menus: File, Edit, Clip, Effects, AI, View, Window, Help.
2. If a user-guide page in `docs/user/` names the old path in bold, update it
   ([guide recipe](#add-or-change-a-user-guide-page)).
3. Some menu tests pin counts or explicit rows (`the_clip_and_ai_menus_hold_the_moved_rows`,
   `menus_cover_the_editors_structure`); edit their expected values if you move rows on purpose.

Run: `cargo test -p effectcraft-engine --profile gate --lib menus::tests` and `--lib guide_`;
`cargo test -p effectcraft-ui-egui --profile gate --lib menus::tests`.

## Add or change a shortcut

- An engine command's default key is the `shortcut` slot of its `cmd!` (or the TREE line).
- Keys that exist only in the UI (viewer zoom etc.): `UI_COMMANDS` in
  `crates/ui-egui/src/menus/commands.rs`. Keys scoped to the timeline or Footage panel:
  `ROWS` in `crates/engine/src/shortcuts_edit.rs`.
- Write `Cmd` for Ctrl (it maps per platform). If the key is listed in `docs/user/shortcuts.md`,
  update that row (written with `Ctrl`); a test compares them.

Run: `cargo test -p effectcraft-engine --profile gate shortcuts` (conflicts),
`--lib guide_shortcuts`, and `cargo test -p effectcraft-ui-egui --profile gate --lib menus::tests`.

## Add a dialog or other UI-only command

The engine cannot open windows, so a UI-only command is an engine command that emits an event the
UI handles. Agents and menus still see it by id.

1. Engine: in `crates/engine/src/cmd/frontend.rs` add
   `fe!("audio.myDialog", "My Dialog...", [], None, "{}", has_comp),` (or, in your own module,
   `cmd!(…, |s, p| super::frontend(s, "audio.myDialog", p))` after validating).
2. UI: add a match arm in `frontend()` in `crates/ui-egui/src/menus/frontend.rs`, e.g.
   `"audio.myDialog" => { app.dialog = Some(crate::Dialog::MyDialog); Value::Null }`, or call your
   panel module's `open(app, ctx)` like `audio.cleanUpVoiceDialog` does.
3. Draw the dialog. A modal: add a variant to `enum Dialog` in `crates/ui-egui/src/lib.rs`, its
   draft state to `DialogState` in `crates/ui-egui/src/panels/dialogs.rs`, and a match arm in
   `dialogs::show` that calls your `panels/<name>.rs::show(app, ctx, &t)`; draw it with
   `dialogs::modal(ctx, "Title", vec2(w, h), t, |ui| …)`. Template: `crates/ui-egui/src/panels/dub_ui.rs`
   (open → draft → show → Start runs `app.session.execute(CMD, params)`). A floating, non-modal
   window keeps its state in egui temp data instead: template `crates/ui-egui/src/panels/voice_cleanup.rs`,
   drawn each frame from `crates/ui-egui/src/app/frame.rs`.
4. The dialog applies its result by running an engine command, never by editing
   `app.session.project` directly. Register an automation id for each control (`app.auto.add`).
5. Menu line, description and tests as in the recipes above.

## Add an effect

Effects are data: a registered spec appears automatically in the Effects menu, the Effects
browser, search, the clip inspector's controls and the user guide's effect list. No UI, GPU or
translation change is needed.

1. Add the spec and the CPU render function to the family file of its category in
   `crates/effects/src/` (`color_fx.rs` = Color Correction, `distort*.rs`, `stylize2.rs`,
   `blur2.rs`, `audio_*.rs`…). `crates/effects/src/outline.rs` is the cleanest small template:

   ```rust
   pub const ID: &str = "ec.stylize.outline";
   pub fn specs() -> Vec<EffectSpec> {
       vec![EffectSpec { id: ID, name: "Outline", category: "Stylize", params: vec![
           p("color", "Color", col(1.0, 1.0, 1.0), ParamUi::Color),
           p("size", "Size", num(4.0), slider(0.0, MAX_SIZE, 0.0, 40.0, 1)),
       ], render: outline, gpu: false, float: true }]
   }
   fn outline(ctx: &EffectCtx, mut b: Buf) -> Buf { let size = ctx.params.f("size"); /* … */ b }
   ```

   - Id `ec.<category>.<name>`; category must be one of `CATEGORIES` in `crates/effects/src/lib.rs`;
     display name unique.
   - Param UI kinds: `ParamUi` in `crates/project/src/props.rs` (Slider, Angle, Point, Color,
     Checkbox, Popup, Layer, File…). Read values with `ctx.params.f/v2/color/b/e/s`.
   - A new file needs `pub mod x;` and `v.extend(x::specs());` in `registry()` in `crates/effects/src/lib.rs`.
2. **Required:** add a row for the id to `EFFECTS` in `crates/engine/src/fork_compat.rs` (the test
   `every_fork_effect_is_named_by_the_upstream_compat_note` fails otherwise).
3. If the output changes with time without keyframes (noise seeds, the clock), add the id to
   `TIME_DEPENDENT` in `crates/effects/src/lib.rs`. A `ParamUi::File` param needs a `FILE_PARAMS` entry.
4. Optional: add it to `ESSENTIALS` in `crates/effects/src/curation.rs` to show it on the Effects
   page's short list.
5. Regenerate the generated reference: `UPDATE_DOCS=1 cargo test -p effectcraft-effects --profile gate --lib effects_doc_is_current`
   (rewrites `docs/effects.md`).
6. Test with `run_fx(ID, &[("size", num(3.0))], img, 0.0, EffectEnv::default())` in an inline
   `#[cfg(test)] mod tests` (see the bottom of `outline.rs`).

GPU is optional: the renderer runs any effect without a kernel on the CPU. To add one, put the id
in `GPU_EFFECTS` (`crates/effects/src/lib.rs`), add a kernel arm in `crates/gpu/src/effects.rs`
(or a `crates/gpu/src/fx_*.rs` family with its WGSL in `crates/gpu/src/shaders/`), and a
GPU-vs-CPU parity case (`effect_case`) in `crates/gpu/src/tests.rs`.

To remove an effect from the program but keep old projects loading, add its id to `REMOVED` in
`crates/effects/src/curation.rs`.

Run: `cargo test -p effectcraft-effects --profile gate` (registry-wide checks: params well formed,
runs with defaults, time dependence declared) and
`cargo test -p effectcraft-engine --profile gate --test it every_fork_effect`.

## Add a panel

Most new UI should be a section, a dialog or a tab on an existing panel, not a new panel. Panels
are listed in `crates/ui-egui/src/dock.rs`; some are "pages" (tabs) of a merged panel in
`crates/ui-egui/src/panels/pages.rs` (Media, Inspector, Effects…).

**A new tab on a merged panel** (preferred): in `crates/ui-egui/src/panels/pages.rs` add a `Page`
variant, add it to `Page::ALL` (bump the length) and add arms to `host`, `of`, `label`, `id`,
`legacy_panel` and the `show` match that calls your `panels/<name>.rs` body function.

**A new dockable panel:**
1. `crates/ui-egui/src/dock.rs`: add a `PanelKind` variant (the variant name is the saved-layout
   key; never rename it), add it to `PanelKind::ALL` (bump the length), add a `title()` arm.
2. `crates/ui-egui/src/panels.rs`: `pub mod <name>;` and an arm in `show()` (the match is
   exhaustive, so the build tells you).
3. A Window-menu row in `crates/engine/src/menus.rs`: `  My Panel | window.panel {"panel":"myPanel"}`.
4. Optional: its default dock place in `raise_panel` (`crates/ui-egui/src/app/window.rs`) and a
   built-in workspace in `dock.rs` (`workspace_root`).
5. Bump `assert_eq!(PanelKind::ALL.len(), N)` in `crates/ui-egui/tests/ui_custom/curves.rs`.

**Rules for every panel body** (`fn show(app: &mut EffectcraftApp, ui: &mut egui::Ui, …)`):
- Change the document only through commands: `crate::menus::invoke(app, ctx, "clip.trim", json!({…}))`
  (or `panel_kit::exec`). Drags pass a `"merge"` key so one drag is one undo step.
- Register every interactive widget: `app.auto.add("myPanel.apply", resp.rect, "Apply")` (ids are
  dot-paths; list them in the module's `//!` doc). Icon-only buttons need `.on_hover_text`.
- Colours and sizes from `app.tokens` (`crates/ui-egui/src/theme.rs`); icons from
  `crates/ui-egui/src/icons.rs` (drawn in code; no image files). Strings are plain English
  literals (`i18n::tr` is a pass-through kept in older code).

Run: `cargo test -p effectcraft-ui-egui --profile gate --test it ui_panels`, `ui_accessibility`,
and (debug profile, it is skipped in release-like builds)
`cargo test -p effectcraft-ui-egui --test it every_panel_registers_automation_ids`.

## Add a clip inspector section

The inspector (the panel titled "Inspector", `PanelKind::EffectControls`) is drawn by
`crates/ui-egui/src/panels/effect_controls/panel.rs`, top to bottom: clip fields
(`crates/ui-egui/src/panels/clip_inspector.rs`: speed, volume, fades…), the attributes strip
(`crates/ui-egui/src/panels/clip_attrs.rs`: blend, 3D, motion blur, More ▸), property groups (masks,
text animators, shapes), then the effect stack.

1. Write the section in its own module, collecting `(command id, params)` pairs instead of
   mutating anything:
   `cmds.push(("clip.stretch".into(), json!({"layers": layers, "speed": v, "merge": "inspector.speed.7"})))`.
   Animatable values use `prop.set {layer, prop, value, merge}`.
2. Call it at the right place in `panel.rs`; the pairs are run with `crate::menus::invoke`.
3. Automation ids `clipInspector.<field>`.

## Change the NLE timeline

There is one timeline: the track-based Edit timeline. Every comp is a "sequence" (`Comp::edit`,
`crates/project/src/comp.rs`); clips are ordinary layers with `Layer::clip` metadata, so the renderer
only ever sees layers. Three levels, change the lowest one that fits:

| Level | Where | What lives there |
|---|---|---|
| Pure logic | `crates/sequence-edit/src/` | split, ripple, insert, lanes, link groups, locked-clip rules, Hold Last Frame. Works on `Project`/`Comp`; no session, no undo. Unit-test here. |
| Commands | `crates/engine/src/cmd/edit_tracks/` (`clips.rs` add/move/trim/split/fade/transition, `clip_shape.rs`, `clip_links.rs`, `tracks.rs`, `sequences.rs`), `crates/engine/src/cmd/edit_clips.rs`, `crates/engine/src/cmd/clip_actions.rs` (one-click clip menu actions) | ids `clip.*`, `track.*`, `sequence.*`; undo, params |
| UI | `crates/ui-egui/src/panels/edit_timeline/` (`mod.rs` drawing and gestures, `menus.rs` clip and empty-lane context menus, `toolbar.rs`, `key_lane.rs` keyframes under clips, `transitions.rs`, `drop.rs`) and `crates/ui-egui/src/panels/timeline_core.rs` (time mapping, zoom, snapping) | every gesture ends in one command |

How sequences map to layer order, fades and transitions: `crates/project/src/edit_sequence.rs`
(`normalise`, `sync_comp`) and `crates/project/src/edit_sequence/fx.rs`.

**Add a clip context-menu action:** a command in `crates/engine/src/cmd/clip_actions.rs`, then a row
in `clip_menu` or `clip_actions` in `crates/ui-egui/src/panels/edit_timeline/menus.rs`:
`item(ui, actions, "Split at Playhead", "clip.split", json!({"layers": sel}))`. If it also belongs in
the Clip menu, add the TREE line.

Run: `cargo test -p effectcraft-sequence-edit --profile gate`,
`cargo test -p effectcraft-engine --profile gate --test it tests_edit`, the golden renders if output
can change (`--test it golden_`), and `cargo test -p effectcraft-ui-egui --profile gate --lib edit_timeline`.

## Add a preference

1. Add a field with a default to the right section struct in
   `crates/engine/src/settings/prefs/sections.rs` (or a new section on `Prefs` in
   `crates/engine/src/settings/prefs.rs`). Structs are `#[serde(default, rename_all = "camelCase")]`,
   so old `prefs.json` files keep loading. Editing prefs: `crates/engine/src/prefs_editing.rs`.
2. Add a dialog row to `pages()` in `crates/engine/src/settings/prefs/dialog.rs`:
   `s("general.undoLevels", "Levels of Undo", Kind::Int(1, 99, ""), true)`. The Settings dialog
   (`crates/ui-egui/src/panels/settings.rs`) draws it automatically.
3. Read it as `s.prefs.<section>.<field>`. Agents set it with `prefs.set {key, value}`.
4. Renaming or moving a key: bump `PREFS_VERSION` in `prefs.rs` and add a step to `migrate` in
   `crates/engine/src/settings/prefs/document.rs`. Removing a row but keeping the setting: `RETIRED`
   in `dialog.rs`.
5. Document it in `docs/preferences.md` (and `docs/user/preferences.md` if users should know).

Run: `cargo test -p effectcraft-engine --profile gate --lib settings` (schema keys exist, retired
settings documented and still load).

## Add an AI tool

Two kinds exist. Pick the one that matches.

- **In-process** (small CPU models, analysis): runs in the editor as a background task, like Blur
  Faces: `crates/engine/src/cmd/faceblur.rs` starts `s.spawn_task("faceblur", …)` with the model
  from `crates/engine/src/analysis/models.rs`; pure analysis lives in a crate below the engine
  (`crates/cuts/`, `crates/segment/`). Follow [Add a command](#add-a-command).
- **ML worker** (neural models on the GPU: CUDA, ONNX Runtime, Candle): runs in the separate
  `effectcraft-ml-worker.exe`, so a crash or out-of-memory never takes the editor down. Voice
  Isolation is the template:

| Step | File | What to add |
|---|---|---|
| 1. Wire type | `crates/ml-protocol/src/lib.rs` | `XParams` / `XReply` (camelCase, `#[serde(default)]` on optional fields), a `Command::X` variant, its entry in `Command::NAMES`, `name()` and `family()` |
| 2. Worker | `crates/ml/src/audio/separate.rs` (template), an arm in `crates/ml/src/engine.rs`, a VRAM plan in `crates/ml/src/plan.rs` | the handler |
| 3. Model files | `BUILTIN` in `crates/ml/src/models.rs` | id, path, kind, licence, size, SHA-256 |
| 4. Host call | `crates/aibridge/src/separate.rs` (template) | `MlHost::x` calling `self.call_sched(&Command::X(..), …)`; install a provider in `install` in `crates/aibridge/src/lib.rs` if an effect uses it |
| 5. Command + menu | `crates/engine/src/cmd/…`, `crates/engine/src/menus.rs` (AI menu) | as in the command recipe; long work via `s.spawn_task` |
| 6. Download | `CATALOG` in `crates/components/src/catalog.rs` | a `Component` with the same file hashes; it then appears in AI Add-ons |
| 7. UI | `crates/ui-egui/src/panels/…`; map worker errors to the component in `component_for_message` (`crates/ui-egui/src/panels/addons.rs`) | the "get add-on" path |

Model licences must be in the allowlist in [AGENTS.md](../AGENTS.md). Never commit model files.

Run: `cargo test -p effectcraft-ml-protocol --profile gate`,
`cargo test -p effectcraft-ml --profile gate the_component_catalog_agrees_with_the_registry`, and the
engine tests of your command. Document the new command's fields in `docs/ml-protocol.md` (a test
checks the field names it lists in `crates/ml-protocol/tests/it/doc.rs`).

## Add a field to the project file

Projects are `.ecproj` JSON (the envelope comes from the `craft-ecproj-format` dependency). The
model is in `crates/project/src/`: `item.rs` (Project), `comp.rs` (Comp), `layer.rs` (Layer and
`ClipMeta`), `props.rs` (the property tree).

1. Add the field with a default, so old files open and unchanged files stay byte-identical:
   `#[serde(default, skip_serializing_if = "Option::is_none")] pub my_field: Option<f64>,`
   (`#[serde(default, skip_serializing_if = "std::ops::Not::not")]` for a `bool`). See `crates/project/src/layer.rs`.
2. Hostile values: clamp them in `crates/project/src/limits.rs` (`repair_item` runs on load).
3. A change in the meaning of existing data needs a conversion in `upgrade_effects`
   (`crates/engine/src/session/edit.rs`). New effect params get their defaults automatically
   (`crates/effects/src/migrate.rs`).
4. If EffectCraft cannot read the new value, add it to `crates/engine/src/fork_compat.rs`.
5. Anything animatable belongs in the layer's property tree (`Property`, addressed by paths like
   `transform/position`), not in a plain field.

Run: `cargo test -p effectcraft-project --profile gate` and `cargo test -p effectcraft-engine --profile gate --test it golden_`.

## Add or change a user-guide page

The in-app guide (F1) is compiled from `docs/user/*.md`. Its writing rules are in
[docs/user/AGENTS.md](user/AGENTS.md): plain words for first-time users, menu paths in bold exactly
as in `crates/engine/src/menus.rs` (`**AI ▸ Blur Faces**`), `Ctrl` not `Cmd`, no web links.

1. Write or edit the page in `docs/user/`.
2. For a new page, add `page!("slug", "Title")` to `PAGES` in `crates/engine/src/home/guide.rs` and
   link it from `docs/user/index.md`.

Run: `cargo test -p effectcraft-engine --profile gate --lib guide_` (pages listed, links work, bold
menu paths exist, shortcuts table matches the default keys).

## Fix a crash

1. Reproduce it with a test first: a command call with the hostile input
   (`s.execute("my.cmd", json!({…}))`), a malformed file, an empty comp. The test must panic before
   the fix. A crash repro the app wrote (`Repros/crash-*.jsonl`) can be dropped into `tests/repros/`.
2. Fix it where the bad value enters: `get()` instead of `[i]`, checked arithmetic, `?` with an
   error that says what to do. No `unwrap`, `expect` or `panic!` in non-test code.
3. Commands already run inside a panic guard (`crates/engine/src/system/guard.rs`, applied in
   `crates/engine/src/session/dispatch.rs`) that turns a panic into an error and keeps the
   project. It is a safety net, not the fix.

## Remove or rename a feature

Removals break things far away (tests, menus, docs, old projects). Before you start, search the
whole workspace for the id, including `tests/` folders and `docs/`:
`git grep -n -e "my.cmd" -e "ec.my.effect"`.

- Command: remove its spec, every TREE line, its `DESCRIPTIONS` row, its frontend arm and the
  `docs/user` mentions. Keep an alias in `crates/engine/src/cmd/edit_aliases.rs` if saved shortcuts
  or scripts may name it.
- Effect: add the id to `REMOVED` in `crates/effects/src/curation.rs` (old projects still load) and
  regenerate `docs/effects.md`.
- Panel: keep the `PanelKind` variant's saved name resolvable (old layouts).

Run the **full** test suites of every crate that mentions the id, not filtered runs.

## See your change: run, drive, screenshot

| Goal | Command |
|---|---|
| Run the app | `cargo run -p effectcraft --profile gate -- --demo` (or `--home`, or a file path) |
| Run the app so an agent can drive it | `cargo run -p effectcraft --profile gate -- --demo --control 9877`, then JSON lines on TCP 127.0.0.1:9877, e.g. `{"id":1,"method":"ui.screenshot","params":{"path":"ui.png"}}` ([control-protocol.md](control-protocol.md)) |
| Screenshot the UI without a window | `cargo run -p effectcraft-ui-egui --profile gate --example snapshot -- --out ui.png [--step '<control json>']` |
| List every command with its params | `cargo run -p effectcraft-cli --profile gate -- commands --json` (add `--filter clip`) |
| Run commands headless on a project | `cargo run -p effectcraft-cli --profile gate -- exec clip.split --params '{}' --project F.ecproj --save --json` |
| Render one frame to PNG | `cargo run -p effectcraft-cli --profile gate -- render-frame --project F.ecproj --time 1.5 --out frame.png` |
| MCP (Claude Code, Cursor…) | `.mcp.json` at the repo root: `hollistic` (headless, demo project) and `hollistic-app` (bridged to an app started with `--control 9877`). Tools: `list_commands`, `describe_command`, `execute_command`, `render_frame`, `screenshot`, `ui_click`… ([automation.md](automation.md)) |
