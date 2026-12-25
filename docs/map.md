# Code map

Where things are and how a click becomes pixels. Paths are from the repository root. Crate
folders are `crates/<name>` and packages are named `effectcraft-<name>` (the program was derived
from EffectCraft; only user-visible text says Hollistic). How to change things:
[recipes.md](recipes.md).

## How a request flows

```text
 menu / shortcut / button / drag          agent (MCP, CLI, control channel, script)
            │                                        │
            ▼                                        ▼
 crates/ui-egui  ── menus::invoke(id, json) ──►  Session::execute(id, json)      crates/engine/src/session/dispatch.rs
                                                    │  find spec (cmd.rs) → check params (cmd/schema.rs)
                                                    │  → enabled() → run() inside a panic guard
                                                    ▼
                                 cmd/<area>.rs  run(&mut Session, &Value) -> Result<Value>
                                                    │  s.edit(label, merge, |project, editor| …)  = one undo step
                                                    ▼
                                 crates/project   Project → Comp (a sequence) → Layer (a clip) → property tree
                                                    │
                    ┌───────────────────────────────┼───────────────────────────────┐
                    ▼                               ▼                               ▼
 crates/render (CPU reference)        crates/gpu (wgpu, same result)     crates/export (MP4/MOV/WebM/PNG…)
   + crates/effects (effect registry)   falls back to CPU per effect       crates/engine/src/render_queue.rs
```

- **Everything is a command** with a stable id (`clip.split`, `layer.autoFaceBlur`). The UI never
  edits the project directly; it runs commands, so agents can do anything a user can.
- **Undo** is a snapshot history (`crates/engine/src/history.rs`); `Session::edit`
  (`crates/engine/src/session/edit.rs`) records one step per edit.
- **One timeline**: every composition is a *sequence* edited on tracks (`Comp::edit`); a clip is a
  layer with `Layer::clip` metadata (`crates/project/src/edit_sequence.rs` keeps the two in step).
  The renderer only sees layers.
- **UI-only commands** (open a dialog, pick a file) are engine commands that push
  `Event::Frontend`; `crates/ui-egui/src/menus/frontend.rs` handles them.
- **AI models** run either in-process (small CPU models) or in the separate ML worker process
  (`apps/effectcraft-ml-worker`), reached through `crates/aibridge`.
- **Time** is exact: `effectcraft_time::Tick`, 254 016 000 000 per second (`crates/time`).

## Crates

Layer = dependency level, enforced by `cargo xtask layers` (`LAYERS` in `xtask/src/main.rs`): a
crate may depend only on lower layers (and a few listed same-layer edges). Nothing below L5 may use
egui, winit, rfd or cpal; L0–L4 build for wasm32. A new crate must be added to `LAYERS`
and to the root `default-members`.

| L | Crate | What it is | Start reading |
|---|---|---|---|
| 0 | `time` | exact media time (`Tick`), frame rates, timecode | `crates/time/src/lib.rs` |
| 0 | `geom` | vectors, matrices, rects, layer transform maths | `crates/geom/src/lib.rs` |
| 0 | `color` | RGBA, sRGB, HSL, the 38 blend modes | `crates/color/src/lib.rs` |
| 0 | `cachestore` | one disk budget for AI and audio caches | `crates/cachestore/src/lib.rs` |
| 0 | `resample` | audio resampler | `crates/resample/src/lib.rs` |
| 0 | `opusenc` | Opus encoder for WebM audio | `crates/opusenc/src/lib.rs` |
| 0 | `filmora` | reads Filmora `.wfp` projects into a neutral timeline | `crates/filmora/src/lib.rs` |
| 0 | `dub` | Dub to English: line fitting, voices, Kokoro TTS | `crates/dub/src/lib.rs` |
| 1 | `raster` | f32 premultiplied images, warps, blurs, compositing | `crates/raster/src/lib.rs` |
| 1 | `keyframe` | keyframes, easing, Bezier motion paths | `crates/keyframe/src/lib.rs` |
| 1 | `path` | Bezier shapes, masks, stroking, rasterising | `crates/path/src/lib.rs` |
| 1 | `psd` | Photoshop file reader | `crates/psd/src/lib.rs` |
| 1 | `segment` | in-process models: Roto/cutout masks, face landmarks | `crates/segment/src/lib.rs` |
| 1 | `ml-protocol` | the ML worker's JSON-lines wire types | `crates/ml-protocol/src/lib.rs` |
| 2 | `project` | **the document**: Project, Comp, Layer, properties, sequences | `crates/project/src/lib.rs` |
| 2 | `effects` | **the effect registry** and every effect's CPU code | `crates/effects/src/lib.rs` |
| 2 | `text` | fonts, shaping, layout, glyph outlines | `crates/text/src/lib.rs` |
| 2 | `track` | motion tracking, stabilising, camera solve | `crates/track/src/lib.rs` |
| 2 | `flow` | dense optical flow for retiming and cutout edges | `crates/flow/src/lib.rs` |
| 2 | `svg`, `pdf`, `model` | vector and 3D import | `crates/svg/src/lib.rs` |
| 2 | `components` | optional AI parts: catalog, downloads, disk checks | `crates/components/src/catalog.rs` |
| 2 | `library` | built-in sound effects and stickers (generated) | `crates/library/src/lib.rs` |
| 3 | `render` | **CPU compositor** (the reference): layers, masks, effects, blending | `crates/render/src/pipeline.rs` |
| 3 | `gpu` | **GPU compositor** on wgpu; GPU effect kernels (`fx_*.rs`, `shaders/`) | `crates/gpu/src/lib.rs` |
| 3 | `media` | footage decoding (pure Rust; NVDEC, then Media Foundation on any GPU), frame cache | `crates/media/src/lib.rs` |
| 3 | `export` | export formats and encoders | `crates/export/src/lib.rs` |
| 3 | `expr` | expressions (JavaScript on boa) | `crates/expr/src/lib.rs` |
| 3 | `sequence-edit` | **NLE clip logic**: split, ripple, lanes, links (no session) | `crates/sequence-edit/src/lib.rs` |
| 3 | `captions` | auto-captions, silence and filler analysis, SRT/VTT | `crates/captions/src/lib.rs` |
| 3 | `cuts`, `audio`, `retime`, `looks`, `comp-tools` | pure logic moved out of the engine (cuts, audio meters/normalize, time remap, looks, scaling) | each `src/lib.rs` |
| 3 | `sam2` | SAM 2 video object tracker | `crates/sam2/src/lib.rs` |
| 4 | `engine` | **session, undo, commands, menus, preferences, help** | [crates/engine/AGENTS.md](../crates/engine/AGENTS.md) |
| 4 | `host` | wires a full session: decoding, import, export, scripting, config folder | `crates/host/src/lib.rs` |
| 4 | `script` | JavaScript scripting over the commands | `crates/script/src/lib.rs` |
| 4 | `aibridge` | host side of AI: ML worker process, model bridges, runtime lookup | `crates/aibridge/src/lib.rs` |
| 5 | `ui-egui` | **the whole interface** (egui) | [crates/ui-egui/AGENTS.md](../crates/ui-egui/AGENTS.md) |
| 5 | `automation` | MCP server (JSON-RPC over stdio) | `crates/automation/src/tools.rs` |
| 5 | `ml` | ML worker library: devices, model registry, handlers | `crates/ml/src/engine.rs` |
| 6 | `apps/effectcraft` | the desktop program (`effectcraft.exe`) | `apps/effectcraft/src/main.rs` |
| 6 | `apps/effectcraft-cli` | headless CLI: run commands, render, MCP | `apps/effectcraft-cli/src/main.rs` |
| 6 | `apps/effectcraft-ml-worker` | the AI worker process | `apps/effectcraft-ml-worker/src/main.rs` |
| 6 | `apps/effectcraft-web` | browser build (wasm32; not shipped) | `apps/effectcraft-web/src/lib.rs` |
| 6 | `regress` | regression and install-check suite | `crates/regress/src/lib.rs` |
| – | `native/nvcodec` | NVENC/NVDEC bindings: its own workspace, the only `unsafe` code | `native/nvcodec/` |
| – | `native/wincapture` | Windows screen, window, webcam and system-sound capture for File ▸ Record: its own workspace, `unsafe` like nvcodec | `native/wincapture/` |
| – | `native/mfdecode` | Windows Media Foundation hardware decoding (DXVA / Direct3D 11, any GPU): its own workspace, `unsafe` like `nvcodec` | `native/mfdecode/` |
| – | `xtask` | `cargo xtask ci`, `layers`, `assets`, `docs` | `xtask/src/main.rs` |

`vendor/` holds copies of third-party crates: patched ones (`candle-kernels`, `craft-ui`, each with a
`PATCHES.md`) and the Craft libraries the build uses unchanged (`craft-libs`, `filmcraft`, the `egui`
and `winit` forks, each with a `SOURCE.md`), so the build needs no GitHub. The project file's own
format version is `effectcraft_project::hollistic_format`. `packaging/windows/make-portable.ps1` builds
the portable folder ([BUILDING.md](../BUILDING.md)).

## Where is feature X

Command ids are what the menu runs (`crates/engine/src/menus.rs`); `git grep -n '"<id>"'` finds
the rest. Commands live in `crates/engine/src/cmd/`, panels in `crates/ui-egui/src/panels/`.

| Feature (menu) | Command module | UI | Logic below the engine |
|---|---|---|---|
| Start screen, templates, Learn | `crates/engine/src/home/` | `crates/ui-egui/src/panels/home.rs` | |
| Import media, File menu | `crates/engine/src/cmd/file.rs`, `file_more.rs` | `crates/ui-egui/src/app/files.rs` | `crates/media` |
| Import Filmora project | `crates/engine/src/cmd/filmora.rs` | | `crates/filmora` |
| My Assets (starred media in every project) | `crates/engine/src/cmd/my_assets.rs` | `crates/ui-egui/src/panels/my_assets.rs` | |
| Timeline: add, trim, split, ripple, fades, transitions | `crates/engine/src/cmd/edit_tracks/`, `edit_clips.rs` | `crates/ui-egui/src/panels/edit_timeline/` | `crates/sequence-edit`, `crates/project/src/edit_sequence.rs` |
| Clip In / Out animations (Window ▸ Animations) | `crates/engine/src/cmd/edit_tracks/inout.rs` | `crates/ui-egui/src/panels/animations_panel.rs`, `clip_inspector.rs` | `crates/project/src/edit_sequence/anim.rs` |
| Clip right-click actions (Cut Out, Remove Object, Smooth Motion) | `crates/engine/src/cmd/clip_actions.rs` | `crates/ui-egui/src/panels/edit_timeline/menus.rs` | |
| Inspector (clip fields, blend, 3D, masks, effect controls) | `prop.*`, `layer.*`, `clip.*` commands | `crates/ui-egui/src/panels/effect_controls/panel.rs`, `crates/ui-egui/src/panels/clip_inspector.rs`, `clip_attrs.rs` | |
| Keyframes, easing, Curves | `crates/engine/src/cmd/anim.rs`, `curves.rs` | `crates/ui-egui/src/panels/edit_timeline/key_lane.rs`, `crates/ui-egui/src/panels/curve_editor.rs` | `crates/keyframe`, `crates/retime` |
| Effects (Effects menu, Effects page) | `crates/engine/src/cmd/effect.rs` | `crates/ui-egui/src/panels/effects_presets.rs` | `crates/effects`, [docs/effects.md](effects.md) |
| Text and titles, text animation | `crates/engine/src/cmd/text_edit.rs`, `text_anim.rs` | | `crates/text` |
| Masks, Shape/Pen tools | `crates/engine/src/cmd/mask.rs`, `shape_tool.rs` | | `crates/path` |
| Tracking, stabilising | `crates/engine/src/cmd/track.rs` | `crates/ui-egui/src/panels/camera_tracker_ui.rs` | `crates/track` |
| Clip ▸ Follow an Object (one-click tracking) | `crates/engine/src/cmd/track/follow.rs`, `crates/engine/src/analysis/track_follow.rs` | `crates/ui-egui/src/panels/follow_pick.rs` | `crates/track` |
| Volume points on the level line | `prop.addKey`, `keys.set`, `clip.gain` | `crates/ui-egui/src/panels/edit_timeline/level_keys.rs` | |
| Speed, freeze frame, time remap | `crates/engine/src/cmd/retime.rs`, `layer_time.rs` | | `crates/retime` |
| Audio: mixer, normalize, EQ, ducking | `crates/engine/src/cmd/audio.rs`, `audio_bus.rs` | `crates/ui-egui/src/panels/audio_mixer.rs`, `audio_*_ui.rs` | `crates/audio` |
| Beat detection | `crates/engine/src/cmd/beats.rs` | | |
| AI ▸ Auto Captions | `crates/engine/src/cmd/captions.rs` | `crates/ui-egui/src/panels/captions/`, `captions_panel.rs` | `crates/captions` |
| Window ▸ Transcript (cut the video by its words, no captions needed) | `crates/engine/src/cmd/transcript_cuts.rs` (`transcript.words`, `edit.cutWords`, `captions.findHighlights`) | `crates/ui-egui/src/panels/transcript_panel.rs` | `crates/cuts` (`transcript_view`, `text_cut`) |
| AI ▸ Dub to English | `crates/engine/src/cmd/captions/dub.rs` | `crates/ui-egui/src/panels/dub_ui.rs` | `crates/dub` |
| AI ▸ Isolate Voice | `crates/engine/src/audio_cache.rs` | `crates/ui-egui/src/panels/custom_fx_ui.rs` | `crates/effects/src/audio_voice.rs`, worker `crates/ml/src/audio/separate.rs` |
| AI ▸ Clean Up Voice | `crates/engine/src/cmd/voice_cleanup.rs` | `crates/ui-egui/src/panels/voice_cleanup.rs` | |
| AI ▸ Blur Faces | `crates/engine/src/cmd/faceblur.rs` | | `crates/cuts`, `crates/segment` |
| AI ▸ Cut Out (Remove Background, green screen); one list of rows, `CUT_OUT`, for every menu | `crates/engine/src/cmd/clip_actions.rs`, `cutout.rs` | `crates/ui-egui/src/panels/cutout_tool.rs` | `crates/effects/src/autocutout.rs` |
| AI ▸ Remove Object (Content-Aware Fill) | `crates/engine/src/cmd/content_fill.rs` | `crates/ui-egui/src/panels/content_fill_panel.rs` | |
| AI ▸ Split Scenes | `crates/engine/src/cmd/auto_clip.rs`, `scene_detect.rs` | `crates/ui-egui/src/panels/auto_clip.rs` | `crates/cuts` |
| AI ▸ Smooth Motion (frame blending, AI interpolation) | `crates/engine/src/cmd/layer_menu.rs` (`layer.frameBlending`) | | `crates/aibridge` |
| AI ▸ Upscale, Restore | `effect.apply` of `ec.ai.upscale` / `ec.ai.restore`; `crates/engine/src/cmd/comp_scale.rs` | `crates/ui-egui/src/panels/custom_fx_ui.rs` | `crates/effects/src/ai_upscale.rs` |
| AI ▸ Remove Silence, Remove Filler Words | `crates/engine/src/cmd/cuts.rs` | `crates/ui-egui/src/panels/cleanup.rs` | `crates/captions`, `crates/cuts` |
| AI ▸ Auto Reframe | `crates/engine/src/cmd/reframe.rs` | | `crates/effects/src/autoreframe.rs` |
| AI ▸ Detect Objects | `crates/engine/src/cmd/detect.rs` | | |
| Help ▸ AI Add-ons..., Help ▸ Set Up AI Features... (also in the AI menu) | `crates/engine/src/cmd/setup_components.rs` | `crates/ui-egui/src/panels/addons.rs` | `crates/components` |
| Export | `crates/engine/src/render_queue.rs`, `crates/engine/src/cmd/render_queue.rs` | `crates/ui-egui/src/panels/edit_timeline/export.rs` | `crates/export` |
| Settings (preferences) | `crates/engine/src/cmd/settings.rs` | `crates/ui-egui/src/panels/settings.rs` | `crates/engine/src/settings/prefs/` |
| Keyboard shortcuts, the Premiere Pro / Filmora layouts | `crates/engine/src/settings/shortcuts.rs`, `crates/engine/src/settings/shortcuts/layouts.rs` | `crates/ui-egui/src/panels/shortcut_editor.rs` | |
| Help (F1 user guide) | `crates/engine/src/cmd/help.rs` | | `crates/engine/src/home/guide.rs`, `docs/user/` |
| Panels and workspaces | `window.*` in `crates/engine/src/cmd/frontend.rs` | `crates/ui-egui/src/dock.rs`, `panels/pages.rs` | |
| Viewer (preview, playback) | `crates/engine/src/cmd/viewer_cmds.rs`, `view.rs` | `crates/ui-egui/src/panels/edit_viewer.rs`, `crates/ui-egui/src/player.rs` | `crates/engine/src/preview.rs` |
| Save, open, project format | `crates/engine/src/cmd/file.rs` | | `crates/project/src/item.rs` |
| Settings folder (portable `HollisticData`) | | | `crates/host/src/app_dirs.rs` |

## Other sources of truth

- The code's own `//!` module docs are accurate and usually list the module's commands and
  automation ids: read the top of a file before the rest.
- [docs/README.md](README.md) says which docs are current.
