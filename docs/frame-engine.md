# Frame engine feature map

What Hollistic's frame engine (the ML worker's vision side plus the editor features on top of
it, see [architecture.md](architecture.md#the-frame-engine-the-workers-vision-side)) offers. The
models run in the ML worker through ONNX Runtime (CUDA, CPU fallback) or Candle.

## Feature table

| Feature | Where | Command / effect |
|---|---|---|
| Upscaling (2× / 4×) | AI ▸ Upscale (Keep size or Expand); Render Settings ▸ AI Upscale of the finished frame | `effect.apply` `ec.ai.upscale`, `renderQueue.setRenderSettings` `aiUpscale`, CLI `render --ai-upscale auto\|MODEL[:2\|4]\|off` |
| Frame interpolation (RIFE) | AI ▸ Smooth Motion ▸ AI (settings in AI ▸ AI Add-ons... ▸ Details for experts ▸ Defaults) | `layer.frameBlending {"mode":"ai"}`, worker `interp` |
| Duplicate-frame removal (SSIM, MSE, VMAF-lite, FlowNetS, cadence) | File ▸ Clip Properties ▸ Remove Dead Frames... (the default is VMAF-lite at sensitivity 2) | `footage.removeDeadFrames` |
| Restoration models, sharpening and line filters | File ▸ Clip Properties ▸ AI Processing...; AI ▸ Restore / Enhance Quality; effects AI Restore and CAS Sharpen (Line Darken and Line Thin are applied by id) | `ec.ai.restore`, `ec.ai.sharpen`, `ec.ai.linedarken`, `ec.ai.linethin`, `footage.setAiProcessing` |
| Motion blur from AI in-betweens (weighting, linear light) | the Pixel Motion Blur effect's AI Frames Weights and AI Frames Linear Light, on a layer with AI Smooth Motion | `ec.time.pixelmotionblur` |
| Protected regions (a mask keeps HUD or hard subtitles still) | AI ▸ Smooth Motion ▸ AI Protected Regions... | `layer.aiProtect` |
| Scene splitting (fast detector or classifier) | AI ▸ Split Scenes... | `edit.autoClip`, worker `cuts` |
| Animation mattes (ISNet) | AI ▸ Cut Out; the AI Matte effect (applied by id) | `clip.removeBackground`, `ec.ai.matte`, worker `segment` |
| Object detection (YOLOv9 S, boxes with labels) | AI ▸ Detect Objects..., AI ▸ Add Markers per Detected Class, Auto Reframe's Detected Object subject | `detect.run`, `detect.addMarkers`, `ec.ai.detect`, worker `detect` |
| Stabilization | Clip ▸ Track & Stabilize ▸ Warp Stabilizer and Stabilize Motion | `track.warpStabilizer`, `ec.distort.warpstabilizer` |
| Keyframe easing graph | Window ▸ Curves | `curves.*` |
| In / out points, resize, output scale, encoders, presets | the work area, timeline and Output Module settings, Render Queue templates | `render --start/--end`, output modules |

Model weights keep their own licences (shown per file in AI ▸ AI Add-ons... ▸ Details for experts
▸ Models): for example, the YOLOv9 weights are GPL-3.0 (personal use).

## In-between frames

AI ▸ Smooth Motion is how in-betweens are made: **Blend** mixes the neighbouring frames,
**Optical Flow** is Pixel Motion and **AI** asks the interpolation model. AI ▸ Smooth Motion ▸
Fill Gaps Between Drawings (`layer.fillGaps`) sets the selected layers to Optical Flow.

The crate also holds the flow library modules (`crates/effects/src/flow_*.rs`, documented by
their `//!` headers, with `crates/flow`). The Flow Retime effect they belong to is not offered and
cannot be applied, but the renderer still renders an instance saved in a project, and uses the same
code for the Good and Best Fill frames options below. `effectcraft-cli retime-bench` measures it
([retime-bench.md](retime-bench.md)).

## Upscaling

Two controls upscale a picture.

- **AI ▸ Upscale** (`ec.ai.upscale`, `effect.apply`) runs on one layer. **Model** is Auto, an
  installed upscaler, or **Classic** (no AI). **Scale** is Auto, 2×, or 4×. **Show** is Result or
  Compare. Classic also has Sharpness and Anti-ring. **Placement** defaults to **Keep size**: the
  buffer gets the extra pixels and the layer stays the size it has on the timeline. **Expand**
  draws the layer larger about its anchor by the factor that was applied, so a 1080p layer at 2×
  fills a 4K frame. Scale **Auto** leaves the layer alone when the measured need is 1× or less. An
  adjustment layer, an empty buffer, a draft while "AI while scrubbing" is off, and a result that
  would pass 16384 pixels on a side are left as they are. Classic, and Auto when it means Classic,
  runs on the GPU. A model, and Show ▸ Compare, stay on the CPU and do not join a GPU effect run.
- A leading AI Upscale (consecutive AI Upscale effects at the top of the enabled video stack;
  disabled effects and audio effects are skipped) sees the layer with its mask still off. The mask
  is drawn on that sharper buffer, before any effect underneath. An effect placed above the upscale
  is part of what the mask already cut. Track mattes stay in frame space, after the layer is
  placed, so they follow Expand.
- **Render Settings ▸ AI Upscale** (`renderQueue.setRenderSettings` field `aiUpscale`, CLI
  `render --ai-upscale auto|MODEL[:2|4]|off`) upscales the finished frame: Off, Auto 2×, Auto 4×,
  or a model, including Classic, at 2× or 4×. The viewer stays at the timeline's size. `auto`
  picks the default upscaler when the frame is rendered. The export upscales that frame after it is
  rendered and before Crop and Resize. The effect and the export can both be on.

File ▸ Clip Properties ▸ AI Processing... holds a footage item's restoration chain.

## Composition AI options

A timeline's AI options have no dialog tab: set them with `comp.aiOptions {comp?, fill?,
fillQuality?}`, or with the same fields as the `ai` object of `comp.new` / `comp.settings`. They
are stored on the timeline as `ai` (left out of the file while unset; EffectCraft opens the project
without it, and the save note says so).

**Fill frames: Auto** gives every slowed or lower-rate footage or precomp layer in-betweens with no
effect: its source rate below the timeline's, stretched past 100 %, or Time Remap on. It needs the
timeline's Frame Blending switch on. A layer's own Frame Blending mode wins. Interpolation runs
before the layer's effects.

| `fillQuality` | In-betweens |
|---|---|
| `neural` | as AI ▸ Smooth Motion ▸ AI: the same frames, caches, prefetch and export wait |
| `good` | Cel Synth on an optical flow, applied before the layer's own effects |
| `best` | the same at its Best quality |
