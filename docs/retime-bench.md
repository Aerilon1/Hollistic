# Retime bench

`effectcraft-cli retime-bench` measures frame-interpolation and optical-flow methods on animation
test material and writes a JSON report and a Markdown table. It is separate from `cargo xtask bench`
(`xtask/src/bench.rs`), which times whole-timeline renders; this one measures retiming quality on
frame triplets and flow pairs. It covers the flow library (`crates/flow`,
`crates/effects/src/flow_*.rs`) and the interpolation models.

## Running it

```
effectcraft-cli retime-bench run --set synthetic --split test
effectcraft-cli retime-bench run --set synthetic --method blend,pixel-motion,block --size 1080,2160 --out results
effectcraft-cli retime-bench run --set atd12k --split test --max 200 --compare results\old.json
effectcraft-cli retime-bench datasets
effectcraft-cli retime-bench events
effectcraft-cli retime-bench regions
effectcraft-cli retime-bench prepare-clip renders\shot010 --name shot010 --drop 1
effectcraft-cli retime-bench blur
effectcraft-cli retime-bench sweep --grid GRID.json --set synthetic --split train
```

- `--set`: `synthetic` (built in, nothing to download), a folder, or a folder name under the data
  folder.
- `--data DIR`: the data folder. Without it the bench uses `<modelsDir>\bench\retime\` from
  `runtime.json`; with neither, on-disk sets fail with a message naming both. Bench data never goes
  in the repository.
- `--method m1,m2,…`: rows to run (default: all). `--split train|test|all` (default all), `--max N`.
- `--size 1080[,2160]`: the timing pass (default 1080; `none` skips it). The first item is resampled
  to 16:9 at that height and each method runs three times (median).
- `--out DIR` (default: the working folder): writes `retime-bench-<set>-<date>.json` and `.md`.
- `--compare OLD.json`: prints the change of every mean per method, and whether the two reports
  are identical apart from timings, date and machine.
- `--reference DIR`: the `reference` row reads `<DIR>\<item>.png`: renders of the same items made
  by another retimer, to compare against it.

### Sets

| Set | Layout | Ground truth |
|---|---|---|
| `synthetic` | built in (`synth.rs`), 40 scenes at 960×540 and 1920×1080 | middle frame, forward and backward flow, occlusion masks, all analytic |
| `jumps` | built in (`synth.rs`), 12 large-jump scenes (`jump-000` … `jump-011`) | as `synthetic` |
| `warps` | built in (`synth.rs`), 8 hard-warp scenes (`warp-000` … `warp-007`) | as `synthetic` |
| manifest | `bench.json` (below) | whatever the manifest lists |
| ATD-12K | one folder per triplet: `frame1`, `frame2` (ground truth), `frame3` (`.png` / `.jpg`), optionally under `train_*` / `test_*` | middle frame |
| AnimeRun | `[train\|test]\Frame_Anime\<scene>\original\*.png` and `[train\|test]\Flow\<scene>\forward\*.flo` | forward flow |

The ATD-12K and AnimeRun loaders are written from the published layouts and are unverified until
they run on the real data; each fails with a message naming what it expected. `retime-bench
datasets` lists the public sets with their source, size and licence note, all "(unverified
here)". The bench never downloads anything.

The synthetic set: flat-colour shapes (circles, boxes, rounded boxes) with 2-3 px dark outlines
over a panning gradient or a flat background, drawn with 3×3 supersampling. Scenes cycle through
sub-pixel translation, rotation, scaling, large jumps (40-120 px) and occluding crossings. Splits
come from a stable hash of the item name (about 80 / 20; the test split is `cel-006, 010, 015,
021, 024, 033, 038`). `synthVersion` in the report changes whenever a scene changes.

The `jumps` set: 5-7 small cels (half extents 14-40 px at 960 × 540, a quarter of the
scenes at 1920 × 1080 with everything scaled) in three colours, so every cel has same-coloured
decoys; 2-3 of them jump 60-120 px, the rest move ≤ 3 px; every third scene puts a still cel of
the first jumper's colour half way along its path. Flat and gradient backgrounds alternate, no
pan.

The `warps` set: a still fixture and one cel moving close by, at 960 × 540, where a smooth
flow bends the fixture with the cel and tears the cel at it. Even scenes: a lamp post (a tall box
12-20 px wide) with the cel (a circle or rounded box, half extent 50-80 px) sliding 30-60 px along
it 4-10 px away, over a gradient that pans ≤ 2 px; odd scenes: a building (a box 90-140 px wide)
with the cel jumping 60-100 px from beside it across its front, over a flat background.

Manifest (`bench.json`, paths relative to its folder or absolute):

```json
{"version": 1, "name": "shot010",
 "triplets": [{"name": "shot010-00000-1", "a": "f000.png", "gt": "f001.png", "b": "f002.png", "t": 0.5, "split": "test"}],
 "flowPairs": [{"name": "p0", "a": "a.png", "b": "b.png", "flo": "ab.flo"}],
 "clips": [{"name": "shot010", "frames": ["f000.png", "f001.png"], "drawnOn": 1}]}
```

`prepare-clip` turns a shot drawn on 1's (export it with `effectcraft-cli render --format png`)
into triplets by dropping `--drop` frames between kept ones and writes `<data>\<name>\bench.json`.
Timing clips (`clips`, shots on 2's / 3's) are read from the manifest; no metric uses them.

## Metrics

Every metric has a version string in the report (`metricVersions`); a change of definition gets a
new version.

| Metric | Version | Definition |
|---|---|---|
| PSNR | `psnr-v1` | BT.709 luma of straight colour, peak 1; identical frames report the 100 dB cap |
| SSIM | `ssim-v1` | luma, Gaussian 11×11 window, σ 1.5, C1 = 0.01², C2 = 0.03², valid window |
| EPE | `epe-v1` | mean end-point error and the share of pixels above 3 px, outside the ground-truth occlusions |
| flicker | `flicker-v1` | mean absolute luma warp error (8-bit levels) between consecutive frames of `[A, output, B]`, each warped with the frozen `block_flow(8, 4)`; identical frames count 0 |
| palette | `palette-v1` | share of flat pixels (ground truth 3×3 luma variance below 1e-4) farther than ΔE76 6 from every colour of the 16×16 tile's palette in A and B (5 bits per channel) |
| lines | `lines-v1` | a frozen XDoG line extractor (σ 0.8, k 1.6, τ 0.98, φ 100, ε 0, E below 0.5) on output and ground truth: symmetric Chamfer distance (px, capped at 32) and ghost pixels (output line pixels with no ground-truth line within 2 px) |
| occlusion | `occ-v1` | F1 of a flow method's forward occlusion mask against the ground truth (flow rows that have one); its precision (`occP`, 1 when nothing is predicted) and recall (`occR`, 1 when the ground truth has none) from the same counts, per item |
| warp | `warp-v1` | rows that synthesise on a field they measure: the warp detector's pair score (`flow::warp_detect`, default `WarpOpts`, 0..1) of that field |
| segment matches | `match-v1` | rows with segment matching: an A segment's ground-truth partner is the B segment where most (> 50 %) of its unoccluded pixels land under the ground-truth flow (segments with ≥ 64 such pixels); **match %** = pairs naming the partner / pairs, **match recall %** = partnered segments matched to their partner |
| time | — | ms per item (median), and ms per output frame / flow pair at 1080p and 2160p (median of 3) |

The metric's line extractor and flow are frozen and separate from anything the algorithms use, so
tuning an algorithm can never move the metric. There is no LPIPS metric.

## Methods

`apps/effectcraft-cli/src/retime_bench/methods.rs` holds `METHODS`: a name and a function that
returns the in-between frame (interp rows) or the A → B flow (flow rows). To add one, append a
row; a method that can't run here returns `Err(reason)` and shows as SKIP.

| Row | Kind | What |
|---|---|---|
| `hold` | interp | the nearer source frame |
| `blend` | interp | Frame Mix (`raster::flow::mix`) |
| `pixel-motion` | interp | Pixel Motion (`raster::flow::interpolate`, block flow 8 / 4) |
| `timewarp` | interp | Timewarp's Pixel Motion with the effect's defaults |
| `rife4.25` | interp | the AI interpolator through the ML worker; SKIP `model missing: <id>` when the model isn't installed |
| `reference` | interp | your reference renders (`--reference DIR`) |
| `zero` | flow | no motion |
| `block` | flow | `raster::flow::block_flow(8, 4)` sampled at every pixel |
| `timewarp-flow` | flow | Timewarp's smoothed block flow |
| `dis` | flow | `crates/flow` DIS: structure image, pyramid, global-motion seed, both directions (the forward one is scored) |
| `dis-warp` | interp | DIS both ways, A warped by `t·bw` and B by `(1 − t)·fw`, cross-faded: a plain synthesis that gives DIS a PSNR |
| `dis-refined` | flow | `crates/flow` `estimate` with `FlowOpts::good()`: DIS + variational refinement per level + consistency; also scores its forward occlusion mask (occ F1) |
| `dis-refined-warp` | interp | the same field through the plain synthesis |
| `motion-weighted` | interp | Motion Weighted: the Good field at the working size, scaled to the frames; both frames gathered along `fw` and blended by time and confidence; the fail-safe hold at 0.35 |
| `cel-synth` | interp | Cel Synth (CPU): the same field; bidirectional softmax splat, pull-push holes, the fail-safe hold at 0.35 (the effect's default) |
| `cel-synth-no-hold` | interp | Cel Synth with Hold Below Confidence 0 (what the fail-safe costs against the ground truth) |
| `gpu` | flow | `effectcraft_gpu::flow::estimate`: the Good field on the GPU (SKIP without an adapter, or when it fell back to the CPU); also scores its occlusion mask |
| `motion-weighted-gpu`, `cel-synth-gpu` | interp | the Motion Weighted and Cel Synth syntheses on the GPU: the GPU Good field at the working size (packed as the flow cache keeps it), then the GPU synthesis at the frames' size, Hold Below Confidence 0.35 (SKIP without an adapter or on a fallback); the timing pass is a frame of a new pair |
| `homography` | flow | the camera's global motion alone (`flow::global_motion`, the DIS seed, as a field) |
| `fused` | flow | Quality ▸ Best's field on the CPU (`flow::fuse` of `dis-refined`, `gmflow` and `homography`, `FuseOpts::best`); SKIP without the GMFSS exports |
| `fused-classic` | flow | the same fusion without the neural candidate (what Best would be without GMFlow; not a tier) |
| `fused-gpu` | flow | the fusion as the app runs it: the app's estimator for Good, GMFlow, the seed's homography, `gpu::flow::fuse` on the device (SKIP without an adapter, the model, or on a fallback) |
| `cel-synth-best` | interp | Cel Synth at Quality ▸ Best as the app makes a new pair's in-between: `fused-gpu` at the working size, packed, the GPU synthesis, Hold Below Confidence 0.35 |
| `dis-refined-lines` | flow | `dis-refined` with Tracking Prep ▸ Lines (the structure image's line-map channel); its profiled run records a `lines` stage (line map + palette + segments of one frame, `flow::cel`) |
| `gpu-lines` | flow | `dis-refined-lines` on the GPU through the app's estimator (the kernels sum the structure channels; a new pair; SKIP without an adapter or on a fallback); its profiled run records the estimate's stages |
| `dis-anchored` | flow | `dis-refined` with segment matching on (`FlowOpts::anchored()`: the segment anchors seed DIS); its profiled run records a `matching` stage (both frames' segments, the matching, the anchor field) |
| `gpu-anchored` | flow | `dis-anchored` on the GPU through the app's estimator (the anchors made on the CPU, then the hinted DIS — the coarsest level's start, a third start per patch, the textureless patches' answer — on the GPU; a new pair; SKIP without an adapter or on a fallback) |
| `fused-anchored` | flow | `fused` with the anchored Good field as the DIS candidate and the anchor field as the `Anchored` candidate (SKIP without the model) |
| `fused-classic-anchored` | flow | the same without the neural candidate |
| `cel-synth-anchored` | interp | `cel-synth` (Hold Below Confidence 0.35) on the anchored Good field |
| `cel-synth-anchored-no-hold` | interp | the same with Hold Below Confidence 0 |
| `dis-anchored-lines` | flow | `dis-anchored` with Tracking Prep ▸ Lines (the line channel and the edge-aware smoothness, `flow::smooth`; the strict round-trip occlusion term, `flow::OccOpts::on`) |
| `cel-synth-look` | interp | Cel Synth with Line Layer on and Palette Snap 6 on the GPU Good field, synthesised on the GPU |
| `cel-synth-lines` | interp | the same on the Good field with Tracking Prep ▸ Lines (computed on the CPU; the app computes it on the GPU, within the GPU flow's tolerance), Hold Below Confidence 0.35 |
| `cel-synth-lines-no-hold` | interp | the same with Hold Below Confidence 0 |
| `cel-synth-best-lines` | interp | Quality ▸ Best with Tracking Prep ▸ Lines: the Lines Good field, GMFlow and the homography fused on the GPU with the line term (`FuseOpts::lines`), then `cel-synth-look`'s synthesis (SKIP without the model) |
| `cel-synth-rigid-0` | interp | Cel Synth at Good with the app's look (Line Layer, Palette Snap 6, Hold Below Confidence 0.35) on the CPU Good field (packed), through `flow_warp::analyse` with Auto Rigidity 0; reports the field's `warp` |
| `cel-synth-rigid` | interp | the same with Auto Rigidity 50 (the default): the synthesis runs on Auto Rigidity's field, `warp` is that field's score |
| `cel-synth-default` | interp | Good with the Animation Default look, as the app makes a new pair: Tracking Prep ▸ Lines and Segment Anchors on the GPU estimator, packed, Cel Synth with the tuned look on the GPU, Hold Below Confidence 0.35 (the `cel-synth-lines` row still makes its flow on the CPU) |
| `cel-synth-best-anchored` | interp | Quality ▸ Best with Segment Anchors and Tracking Prep ▸ None: `fused-anchored`'s field (CPU fusion, `FuseOpts::best`), packed, Cel Synth with the tuned look on the GPU (SKIP without the model) |
| `cel-synth-best-default` | interp | Best with the animation looks, as the app makes it: the Lines + anchors Good field on the GPU, GMFlow, the homography and the anchor field fused on the GPU with the line term (`FuseOpts::for_prep`), packed, Cel Synth with the tuned look on the GPU (SKIP without the model) |

`gmflow`'s flow graph is not available, so the rows that fuse it (`fused`, `fused-gpu`,
`fused-anchored`, `cel-synth-best`, `cel-synth-best-lines`, `cel-synth-best-anchored`,
`cel-synth-best-default`) report SKIP. `METHODS` in `methods.rs` also has tuning rows (`*-tuned`),
Draft, Contrast, Motion Sensitivity and Hold Below Confidence variants, and `motion-weighted-live`.

## Other measurements

* `retime-bench events` builds synthetic clips with a cut, a dissolve, a flash, a smear and a
  subtitle over a pan, and compares detection with their exact ranges and `event-flicker` (the
  luma variation inside an event beyond the net change) with the events' handling off and on.
* `retime-bench regions` builds clips that mix timings (a pan on 1's under a character on 2's or
  an effect on 3's) and measures `stutter` and `flicker` with one drawing list against one per
  region, the analysis time, and `drawn-cadence` with the drawn timing kept and the camera
  smoothed.
* `retime-bench blur` compares vector motion blur (`vblur`, `vblur-exact`) with Pixel Motion Blur
  (`pmb-ai-8`, `pmb`) against a ground truth of 256 sub-frames: PSNR and time.
* `retime-bench datasets` lists the public sets.

## Flow tuning

`retime-bench sweep --grid GRID.json --set synthetic --split train --objective OBJ` runs every
trial of a grid (`{"methods": [...], "params": {"holdBelow": [0, 0.1], ...}}`, the cartesian
product; `"random": {"n": N, "seed": S}` draws N of them with a fixed SplitMix64 seed) over
`flow::Tuning` (`crates/flow/src/tuning.rs`: the hold's rule, threshold and dilation, Line Layer,
Palette Snap, the strict occlusion round trip and its scale, Tracking Prep). The defaults are
trial 0; each metric is scored as `weight × (mean − defaults) / (max − min over the trials)` and
summed (default objective `psnr=1,lineGhosts=-1,palette=-1`; `occF1Pooled=1`, `epe=-1` for flow
rows). It writes `retime-bench-sweep-<set>-<date>.json` / `.md` (every trial and the best).
