# Developer docs: what is current

Start with [AGENTS.md](../AGENTS.md), [map.md](map.md) and [recipes.md](recipes.md). The user guide
built into the program is [user/](user/index.md) (rules: [user/AGENTS.md](user/AGENTS.md)).

Hollistic is derived from EffectCraft, an After Effects-style compositor. **When a doc and the code
disagree, the code wins**; the module docs (`//!`) at the top of each file are the most reliable text.

## The docs

| Doc | What |
|---|---|
| [map.md](map.md) | crates, request flow, where each feature lives |
| [recipes.md](recipes.md) | how to add or change things, step by step |
| [architecture.md](architecture.md) | layering, time, the document model and rendering |
| [automation.md](automation.md) | driving the program from agents: MCP tools, CLI, repro scripts, sequences |
| [control-protocol.md](control-protocol.md) | the live app's JSON-lines control channel |
| [mcp.md](mcp.md) | MCP server conventions, file-access roots |
| [editing.md](editing.md) | the timeline's behaviour |
| [footage.md](footage.md) | how footage is interpreted |
| [retime.md](retime.md) | speed, freeze frame, time remap |
| [audio-mixer.md](audio-mixer.md) | audio tracks and buses |
| [effects.md](effects.md) | the effect list, **generated** from the registry (`UPDATE_DOCS=1 cargo test -p effectcraft-effects --lib effects_doc_is_current`) |
| [preferences.md](preferences.md) | every setting; tests keep it in step |
| [plugins.md](plugins.md) | extension points |
| [testing.md](testing.md) | test binaries, golden renders, the UI harness, benchmarks |
| [filmora-old-format.md](filmora-old-format.md) | the Filmora `.wfp` formats Hollistic imports |
| [frame-engine.md](frame-engine.md) | the AI worker's vision side |
| [ai-runtime.md](ai-runtime.md) | the AI runtime folder, components, video-memory rules, logs and troubleshooting |
| [ml-protocol.md](ml-protocol.md) | the ML worker's wire format (`Command::NAMES` in `crates/ml-protocol/src/lib.rs` is the list in force) |
| [roto-brush-sam2.md](roto-brush-sam2.md) | SAM 2 tracking for the `roto.*` commands |
| [web.md](web.md) | the browser build (`apps/effectcraft-web`), which Hollistic does not ship |
| [contributors.md](contributors.md) | how the About window's credits are built |
| [cutout-bench.md](cutout-bench.md), [perf-harness.md](perf-harness.md), [retime-bench.md](retime-bench.md), [voice-isolation-eval.md](voice-isolation-eval.md) | benchmark and evaluation tools |

## Checks and releases

Hollistic has no CI: run the checks in [AGENTS.md](../AGENTS.md) locally. Releases are built with the
scripts in `packaging/windows` ([BUILDING.md](../BUILDING.md)).
