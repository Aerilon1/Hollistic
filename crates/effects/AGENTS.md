# effectcraft-effects: guide

The effect registry and every effect's CPU implementation. Effects are data: a registered spec
appears in the Effects menu, the Effects page, search, the inspector's controls and the guide's
effect list with no UI change. Recipe: [Add an effect](../../docs/recipes.md#add-an-effect).

## Layout

| Path | What |
|---|---|
| `src/lib.rs` | `EffectSpec`, `ParamSpec`, `Params` (typed getters `f`, `v2`, `color`, `b`, `e`, `s`), `CATEGORIES`, `registry()`, and the lists tests enforce: `GPU_EFFECTS`, `TIME_DEPENDENT`, `READS_COMP_SCENE`, `FILE_PARAMS`, `ALIASES` |
| `src/<family>.rs` | effects grouped by family, each with `specs()`: `color_fx.rs`, `color2.rs`, `blur2.rs`, `distort.rs`, `stylize2.rs`, `keying.rs`, `transition.rs`, `generate.rs`, `audio_fx.rs`, `ai_filters.rs`… |
| `src/outline.rs` | the cleanest small template: one effect, its params, its render function and tests |
| `src/curation.rs` | `REMOVED` (gone from the program; old projects still load), `HIDDEN`, `ESSENTIALS` (the Effects page's short list) |
| `src/catalog.rs` | generates `docs/effects.md`; per-setting GPU declines (`gpu_supported`) |
| `src/migrate.rs` | upgrades saved effect instances (renamed params, new defaults) |

## Conventions

- Id `ec.<category>.<name>`, a category from `CATEGORIES`, a unique plain display name.
- `RenderFn = fn(&EffectCtx, Buf) -> Buf`; images are f32 premultiplied RGBA (`crates/raster`).
- Point params are fractions of the layer size in the spec; the instance stores pixels.
- An effect whose output changes over time without keyframes goes in `TIME_DEPENDENT`.
- GPU is optional (`crates/gpu/src/effects.rs`): an effect without a kernel runs on the CPU.
- Every effect not in upstream EffectCraft needs a row in `crates/engine/src/fork_compat.rs`.

## Tests

- `cargo test -p effectcraft-effects --profile gate`: the registry-wide checks (unique ids, params
  well formed, every effect runs with defaults, time dependence declared) and the effect tests.
- Per effect: `run_fx(ID, &[("param", value)], image, time, EffectEnv::default())` in an inline
  `mod tests` (see `src/outline.rs`).
- After adding, removing or renaming an effect:
  `UPDATE_DOCS=1 cargo test -p effectcraft-effects --profile gate --lib effects_doc_is_current`.
