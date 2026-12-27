# Attribution

Every non-code asset in EffectCraft, with its author, source and licence. Each repository file listed here also has
a `<file>.attribution` sidecar with full details. The rules are in [AGENTS.md](AGENTS.md) §1: no Adobe
iconography, images or other Adobe assets; open licences only; every asset attributed.
`cargo xtask assets` checks that this index and the sidecars cover every asset in the repository.
The complete licence texts and copyright notices for the bundled fonts, including the fonts embedded
by the pinned egui dependency, are reproduced in [`NOTICE`](NOTICE), which every package ships; the
`assets/fonts/OFL-*.txt` files are the upstream copies kept beside the fonts.

## Bundled dependency fonts

These fonts are embedded by the pinned egui dependency (epaint_default_fonts 0.37 at
`6d518fc799681571963842f95b55a6b68431b15a`), vendored unmodified in `vendor/egui`
(`vendor/egui/SOURCE.md`) with sidecars.
egui-icons is always embedded, `default_fonts` adds Ubuntu Light and Hack, and
`monochrome_emoji_fonts` adds Noto Emoji and emoji-icon-font. The complete copyright notices
and licence texts are in [`NOTICE`](NOTICE).

| Asset | Author | Source | Licence |
|---|---|---|---|
| `vendor/egui/crates/epaint_default_fonts/fonts/egui-icons.ttf` | John Slegers (emoji-icon-font) | https://github.com/storytold/egui/blob/6d518fc799681571963842f95b55a6b68431b15a/crates/epaint_default_fonts/fonts/egui-icons.txt; original https://github.com/jslegers/emoji-icon-font | MIT (complete copyright and permission text in `NOTICE`) |
| `vendor/egui/crates/epaint_default_fonts/fonts/emoji-icon-font.ttf` | John Slegers | https://github.com/storytold/egui/blob/6d518fc799681571963842f95b55a6b68431b15a/crates/epaint_default_fonts/fonts/emoji-icon-font-mit-license.txt; original https://github.com/jslegers/emoji-icon-font | MIT (complete copyright and permission text in `NOTICE`) |
| `vendor/egui/crates/epaint_default_fonts/fonts/NotoEmoji-Regular.ttf` | Google Inc. (The Noto Project Authors) | https://github.com/storytold/egui/blob/6d518fc799681571963842f95b55a6b68431b15a/crates/epaint_default_fonts/fonts/OFL.txt | OFL-1.1 (complete text in `NOTICE`) |
| `vendor/egui/crates/epaint_default_fonts/fonts/Ubuntu-Light.ttf` | Canonical Ltd. and Dalton Maag | https://github.com/storytold/egui/blob/6d518fc799681571963842f95b55a6b68431b15a/crates/epaint_default_fonts/fonts/UFL.txt | Ubuntu Font Licence 1.0 (complete text in `NOTICE`) |
| `vendor/egui/crates/epaint_default_fonts/fonts/Hack-Regular.ttf` | Source Foundry Authors; Bitstream Inc. | https://github.com/storytold/egui/blob/6d518fc799681571963842f95b55a6b68431b15a/crates/epaint_default_fonts/fonts/Hack-Regular.txt; original https://github.com/source-foundry/Hack | MIT AND Bitstream-Vera (complete texts in `NOTICE`) |
| `vendor/egui/crates/eframe/data/icon.png` | Emil Ernerfeldt and the egui contributors | https://github.com/storytold/egui/blob/6d518fc799681571963842f95b55a6b68431b15a/crates/eframe/data/icon.png (eframe's default window icon) | MIT OR Apache-2.0 (`vendor/egui/LICENSE-MIT`, `vendor/egui/LICENSE-APACHE`) |

## Asset files

| Asset | Author | Source | Licence |
|---|---|---|---|
| `assets/fonts/Inter-Regular.ttf` | The Inter Project Authors | https://github.com/rsms/inter | OFL-1.1 (`assets/fonts/OFL-Inter.txt`) |
| `assets/fonts/Inter-Medium.ttf` | The Inter Project Authors | https://github.com/rsms/inter | OFL-1.1 (`assets/fonts/OFL-Inter.txt`) |
| `assets/fonts/Inter-SemiBold.ttf` | The Inter Project Authors | https://github.com/rsms/inter | OFL-1.1 (`assets/fonts/OFL-Inter.txt`) |
| `assets/fonts/Inter-Bold.ttf` | The Inter Project Authors | https://github.com/rsms/inter | OFL-1.1 (`assets/fonts/OFL-Inter.txt`) |
| `assets/fonts/Inter-Italic.ttf` | The Inter Project Authors | https://github.com/rsms/inter | OFL-1.1 (`assets/fonts/OFL-Inter.txt`) |
| `assets/fonts/NotoSerif-Regular.ttf` | The Noto Project Authors | https://github.com/notofonts/latin-greek-cyrillic | OFL-1.1 (`assets/fonts/OFL-NotoSerif.txt`) |
| `assets/fonts/NotoSansSymbols2-Regular.ttf` | The Noto Project Authors | https://github.com/notofonts/symbols | OFL-1.1 (`assets/fonts/OFL-NotoSansSymbols2.txt`) |
| `assets/fonts/JetBrainsMono-Regular.ttf` | The JetBrains Mono Project Authors | https://github.com/JetBrains/JetBrainsMono | OFL-1.1 (`assets/fonts/OFL-JetBrainsMono.txt`) |
| `apps/effectcraft-web/web/favicon.svg` | EffectCraft contributors | Original work: web app icon, a copy of `assets/app-icon/effectcraft-small.svg` (the unicorn app icon) | MIT OR Apache-2.0 (`assets/app-icon/LICENSE.txt`) |
| `packaging/macos/dmg/background.svg` | @XusBadia | Original work: macOS DMG Finder window background, derived from the EffectCraft app icon (`assets/app-icon/effectcraft.svg`); rendered to a TIFF by `packaging/macos/package.sh` at package time | MIT OR Apache-2.0 (`LICENSE-MIT`, `LICENSE-APACHE`) |
| `assets/app-icon/effectcraft-1024.png` | Hollistic contributors | Original work: Hollistic app icon (gradient rounded square, white H with a play triangle) | MIT OR Apache-2.0 (`assets/app-icon/LICENSE.txt`) |
| `assets/app-icon/effectcraft-macos-512.png` | Hollistic contributors | Original work: Hollistic app icon (gradient rounded square, white H with a play triangle) | MIT OR Apache-2.0 (`assets/app-icon/LICENSE.txt`) |
| `assets/app-icon/effectcraft-small.svg` | Hollistic contributors | Original work: Hollistic app icon (gradient rounded square, white H with a play triangle) | MIT OR Apache-2.0 (`assets/app-icon/LICENSE.txt`) |
| `assets/app-icon/effectcraft.icns` | Hollistic contributors | Original work: Hollistic app icon (gradient rounded square, white H with a play triangle) | MIT OR Apache-2.0 (`assets/app-icon/LICENSE.txt`) |
| `assets/app-icon/effectcraft.ico` | Hollistic contributors | Original work: Hollistic app icon (gradient rounded square, white H with a play triangle) | MIT OR Apache-2.0 (`assets/app-icon/LICENSE.txt`) |
| `assets/app-icon/effectcraft.svg` | Hollistic contributors | Original work: Hollistic app icon (gradient rounded square, white H with a play triangle) | MIT OR Apache-2.0 (`assets/app-icon/LICENSE.txt`) |
| `assets/app-icon/hicolor/128x128/apps/ai.storyteller.effectcraft.png` | Hollistic contributors | Original work: Hollistic app icon (gradient rounded square, white H with a play triangle) | MIT OR Apache-2.0 (`assets/app-icon/LICENSE.txt`) |
| `assets/app-icon/hicolor/16x16/apps/ai.storyteller.effectcraft.png` | Hollistic contributors | Original work: Hollistic app icon (gradient rounded square, white H with a play triangle) | MIT OR Apache-2.0 (`assets/app-icon/LICENSE.txt`) |
| `assets/app-icon/hicolor/24x24/apps/ai.storyteller.effectcraft.png` | Hollistic contributors | Original work: Hollistic app icon (gradient rounded square, white H with a play triangle) | MIT OR Apache-2.0 (`assets/app-icon/LICENSE.txt`) |
| `assets/app-icon/hicolor/256x256/apps/ai.storyteller.effectcraft.png` | Hollistic contributors | Original work: Hollistic app icon (gradient rounded square, white H with a play triangle) | MIT OR Apache-2.0 (`assets/app-icon/LICENSE.txt`) |
| `assets/app-icon/hicolor/32x32/apps/ai.storyteller.effectcraft.png` | Hollistic contributors | Original work: Hollistic app icon (gradient rounded square, white H with a play triangle) | MIT OR Apache-2.0 (`assets/app-icon/LICENSE.txt`) |
| `assets/app-icon/hicolor/48x48/apps/ai.storyteller.effectcraft.png` | Hollistic contributors | Original work: Hollistic app icon (gradient rounded square, white H with a play triangle) | MIT OR Apache-2.0 (`assets/app-icon/LICENSE.txt`) |
| `assets/app-icon/hicolor/512x512/apps/ai.storyteller.effectcraft.png` | Hollistic contributors | Original work: Hollistic app icon (gradient rounded square, white H with a play triangle) | MIT OR Apache-2.0 (`assets/app-icon/LICENSE.txt`) |
| `assets/app-icon/hicolor/64x64/apps/ai.storyteller.effectcraft.png` | Hollistic contributors | Original work: Hollistic app icon (gradient rounded square, white H with a play triangle) | MIT OR Apache-2.0 (`assets/app-icon/LICENSE.txt`) |
| `assets/app-icon/hicolor/scalable/apps/ai.storyteller.effectcraft.svg` | Hollistic contributors | Original work: Hollistic app icon (gradient rounded square, white H with a play triangle) | MIT OR Apache-2.0 (`assets/app-icon/LICENSE.txt`) |
| `crates/svg/tests/fixtures/basic-shapes.svg` | EffectCraft contributors | Original work: hand-written SVG test fixture (basic shapes, groups, transforms) | MIT OR Apache-2.0 |
| `crates/svg/tests/fixtures/paths-gradients.svg` | EffectCraft contributors | Original work: hand-written SVG test fixture (path data, gradients, CSS, use) | MIT OR Apache-2.0 |
| `crates/model/tests/fixtures/quad.gltf` | EffectCraft contributors | Original work: glTF 2.0 test fixture (textured quad, node hierarchy, translation animation; data URIs) | MIT OR Apache-2.0 |
| `crates/model/tests/fixtures/quad.glb` | EffectCraft contributors | Original work: binary glTF test fixture (the same quad with its texture in the BIN chunk) | MIT OR Apache-2.0 |
| `crates/model/tests/fixtures/cube.obj` | EffectCraft contributors | Original work: Wavefront OBJ test fixture (unit cube, two materials) | MIT OR Apache-2.0 |
| `crates/model/tests/fixtures/cube.mtl` | EffectCraft contributors | Original work: MTL test fixture (materials of cube.obj) | MIT OR Apache-2.0 |
| `crates/ml/testdata/speech_a.wav` | LibriVox reader (LibriSpeech speaker 1272); corpus by V. Panayotov et al. | speech parity fixture, LibriSpeech dev-clean 1272-128104-0000…0003 (https://www.openslr.org/12) | CC-BY-4.0 |
| `crates/ml/testdata/speech_b.wav` | Annie Coleman (LibriVox) | speech parity fixture, "Heat" (H. Doolittle), https://archive.org/details/short_poetry_001_librivox | Public domain |
| `crates/ml/testdata/interp/alpha_a.png` | EffectCraft contributors | Frame engine parity fixture: interpolation input frame alpha_a.png (see `crates/ml/testdata/README.md`) | MIT OR Apache-2.0 |
| `crates/ml/testdata/interp/alpha_b.png` | EffectCraft contributors | Frame engine parity fixture: interpolation input frame alpha_b.png (see `crates/ml/testdata/README.md`) | MIT OR Apache-2.0 |
| `crates/ml/testdata/interp/alpha_t0500.png` | EffectCraft contributors | Frame engine parity fixture: interpolation reference output alpha_t0500.png (see `crates/ml/testdata/README.md`) | MIT OR Apache-2.0 |
| `crates/ml/testdata/interp/pan_a.png` | EffectCraft contributors | Frame engine parity fixture: interpolation input frame pan_a.png (see `crates/ml/testdata/README.md`) | MIT OR Apache-2.0 |
| `crates/ml/testdata/interp/pan_b.png` | EffectCraft contributors | Frame engine parity fixture: interpolation input frame pan_b.png (see `crates/ml/testdata/README.md`) | MIT OR Apache-2.0 |
| `crates/ml/testdata/interp/pan_t0250.png` | EffectCraft contributors | Frame engine parity fixture: interpolation reference output pan_t0250.png (see `crates/ml/testdata/README.md`) | MIT OR Apache-2.0 |
| `crates/ml/testdata/interp/pan_t0500.png` | EffectCraft contributors | Frame engine parity fixture: interpolation reference output pan_t0500.png (see `crates/ml/testdata/README.md`) | MIT OR Apache-2.0 |
| `crates/ml/testdata/interp/pan_t0750.png` | EffectCraft contributors | Frame engine parity fixture: interpolation reference output pan_t0750.png (see `crates/ml/testdata/README.md`) | MIT OR Apache-2.0 |
| `crates/ml/testdata/interp/rotate_a.png` | EffectCraft contributors | Frame engine parity fixture: interpolation input frame rotate_a.png (see `crates/ml/testdata/README.md`) | MIT OR Apache-2.0 |
| `crates/ml/testdata/interp/rotate_b.png` | EffectCraft contributors | Frame engine parity fixture: interpolation input frame rotate_b.png (see `crates/ml/testdata/README.md`) | MIT OR Apache-2.0 |
| `crates/ml/testdata/interp/rotate_t0333.png` | EffectCraft contributors | Frame engine parity fixture: interpolation reference output rotate_t0333.png (see `crates/ml/testdata/README.md`) | MIT OR Apache-2.0 |
| `crates/ml/testdata/interp/rotate_t0500.png` | EffectCraft contributors | Frame engine parity fixture: interpolation reference output rotate_t0500.png (see `crates/ml/testdata/README.md`) | MIT OR Apache-2.0 |
| `crates/ml/testdata/upscale/in_odd.png` | EffectCraft contributors | Frame engine parity fixture: upscaling input frame in_odd.png (see `crates/ml/testdata/README.md`) | MIT OR Apache-2.0 |
| `crates/ml/testdata/upscale/in_scene.png` | EffectCraft contributors | Frame engine parity fixture: upscaling input frame in_scene.png (see `crates/ml/testdata/README.md`) | MIT OR Apache-2.0 |
| `crates/ml/testdata/upscale/ref2_odd.png` | EffectCraft contributors | Frame engine parity fixture: upscaling reference output ref2_odd.png (see `crates/ml/testdata/README.md`) | MIT OR Apache-2.0 |
| `crates/ml/testdata/upscale/ref2_scene.png` | EffectCraft contributors | Frame engine parity fixture: upscaling reference output ref2_scene.png (see `crates/ml/testdata/README.md`) | MIT OR Apache-2.0 |
| `crates/ml/testdata/upscale/ref4_odd.png` | EffectCraft contributors | Frame engine parity fixture: upscaling reference output ref4_odd.png (see `crates/ml/testdata/README.md`) | MIT OR Apache-2.0 |
| `crates/ml/testdata/segment/animation.png` | GDJ (Openclipart; the character) and EffectCraft contributors (the background) | Matte parity frame, the character from https://commons.wikimedia.org/wiki/File:Anime_girl_in_orange_shirt.svg (see `crates/ml/testdata/README.md`) | CC0-1.0 (character), MIT OR Apache-2.0 (background) |
| `crates/ml/testdata/segment/animation_mask.png` | GDJ (Openclipart) | Matte parity mask, the character's alpha (see `crates/ml/testdata/README.md`) | CC0-1.0 |
| `crates/ml/testdata/detect/street.png` | Retired electrician (Wikimedia Commons) | Object detection fixture, https://commons.wikimedia.org/wiki/File:Moscow_bicycle_parade_2025-05-17_(285).jpg scaled to 480 × 320 | CC0-1.0 |
| `crates/ml/testdata/restore/dehalo-fp16.onnx` | EffectCraft contributors | Frame engine parity fixture: synthetic restoration model dehalo-fp16.onnx (see `crates/ml/testdata/README.md`) | MIT OR Apache-2.0 |
| `crates/ml/testdata/restore/dpir-fp32.onnx` | EffectCraft contributors | Frame engine parity fixture: synthetic restoration model dpir-fp32.onnx (see `crates/ml/testdata/README.md`) | MIT OR Apache-2.0 |
| `crates/ml/testdata/restore/ref_dehalo_dpir_odd.png` | EffectCraft contributors | Frame engine parity fixture: restoration reference output ref_dehalo_dpir_odd.png (see `crates/ml/testdata/README.md`) | MIT OR Apache-2.0 |
| `crates/ml/testdata/restore/ref_dehalo_dpir_scene.png` | EffectCraft contributors | Frame engine parity fixture: restoration reference output ref_dehalo_dpir_scene.png (see `crates/ml/testdata/README.md`) | MIT OR Apache-2.0 |
| `crates/ml/testdata/restore/ref_dehalo_odd.png` | EffectCraft contributors | Frame engine parity fixture: restoration reference output ref_dehalo_odd.png (see `crates/ml/testdata/README.md`) | MIT OR Apache-2.0 |
| `crates/ml/testdata/restore/ref_dehalo_scene.png` | EffectCraft contributors | Frame engine parity fixture: restoration reference output ref_dehalo_scene.png (see `crates/ml/testdata/README.md`) | MIT OR Apache-2.0 |
| `crates/ml/testdata/restore/ref_dpir_odd.png` | EffectCraft contributors | Frame engine parity fixture: restoration reference output ref_dpir_odd.png (see `crates/ml/testdata/README.md`) | MIT OR Apache-2.0 |
| `crates/ml/testdata/restore/ref_dpir_scene.png` | EffectCraft contributors | Frame engine parity fixture: restoration reference output ref_dpir_scene.png (see `crates/ml/testdata/README.md`) | MIT OR Apache-2.0 |

## Screenshots

Screenshots of EffectCraft itself, rendered headlessly, showing only procedurally generated demo content.

| Asset | Author | Source | Licence |
|---|---|---|---|

## Code-drawn assets (original work, MIT OR Apache-2.0)

- UI icons drawn in code: `crates/ui-egui/src/icons.rs`, including the original filled favorite star (2026-10-11, EffectCraft contributors).
- Procedural demo content (solids, shapes, gradients, text animations): `crates/engine/src/demo.rs`.
- Built-in project templates (Lower Third, Title Card, Logo Reveal, Kinetic Type, Social Square, Vertical Story,
  Slideshow, 3D Text Orbit) built from engine commands, and their thumbnails rendered by our own renderer:
  `crates/engine/src/templates.rs`.
- Text animator presets (Typewriter, Fade Up Characters, Bounce In Words, Tracking In, Scramble, Blur In, Jitter,
  Drop In Lines): `crates/engine/presets/text_animators.json` (sidecar `.attribution`).
- Transition animation presets (23: wipes, clock and fan reveals, blinds, dissolves, card flips, CC wipes, fades):
  `crates/engine/presets/transitions.json` (sidecar `.attribution`).
- Backgrounds animation presets (23: drifting gradients, fog, cloud and smoke, plasma and magma, cells and crystals, scrolling grids
  and checks, pulse rings, bokeh, light sweep): `crates/engine/presets/backgrounds.json` (sidecar `.attribution`).
- Behaviors animation presets (Shake; Hollistic dropped the other 21):
  `crates/engine/presets/behaviors.json` (sidecar `.attribution`).
- Library sound effects and stickers (whoosh, swoosh, pop, ding, riser, record scratch, click, boom, rain, wind, room, street, synthesised in code; arrow,
  circle, star burst, speech bubble and underline drawn as vector data): `crates/library/src/{sfx,stickers}.rs` (2026-11-10).
- Sample scripts (`file.runScript`) and ScriptUI panel: `crates/engine/scripts/Rename Layers.jsx`,
  `crates/engine/scripts/Sort Layers by In Point.jsx`, `crates/engine/scripts/Create Null at Selected Layers.jsx`,
  `crates/engine/scripts/Render Queue Batch.jsx`, `crates/engine/scripts/ScriptUI Panels/Layer Tools.jsx`
  (sidecars `.attribution`).
- Bundled extension (ScriptUI panel) with its twelve built-in ease presets:
  `extensions/scriptui-panels/Ease Presets.jsx` (sidecar `.attribution`).

## Trained models

The repository contains no trained model weights. The installer and the portable package bundle
the ones the default tools need (Voice Isolation, Smooth Motion, faces, the Dub voices and Remove
Background); their licence texts are in the `licenses` folder and their sources in `MODELS.txt`,
both installed next to the program. The others are downloaded only when a user asks (Help ▸ AI
Add-ons..., or the `roto.model.*` / `face.model.*` commands), unmodified from their authors'
official location, checked against a pinned SHA-256 and stored in the user's `models` folder with
a `<file>.NOTICE.txt` naming their authors, licence and source. Hollistic runs them with its own
Rust implementation or ONNX Runtime and is not affiliated with or endorsed by their authors.

| Model | Authors | Source | Licence |
|---|---|---|---|
| SAM 2.1 Tiny (`sam2/tiny-*.onnx`: image encoder, decoder, memory encoder and memory attention, exported to ONNX; Remove Background, bundled in the portable package) | Meta Platforms, Inc. and affiliates (N. Ravi et al., "SAM 2: Segment Anything in Images and Videos") | https://github.com/facebookresearch/sam2 | Apache-2.0 |
| RIFE 4.25 (`rife4.25-fp16.onnx`; Smooth Motion ▸ AI, bundled) | hzwer (Practical-RIFE) | https://github.com/hzwer/Practical-RIFE | MIT |
| DeepFilterNet3 (`dfn3/*.onnx`; Voice Isolation, bundled) | Hendrik Schröter | https://github.com/Rikorose/DeepFilterNet | MIT OR Apache-2.0 |
| Kokoro-82M and its English voices (`kokoro-82m`; Dub and Read Aloud, bundled) | hexgrad | https://huggingface.co/hexgrad/Kokoro-82M | Apache-2.0 |
| CMU Pronouncing Dictionary (`cmudict.dict`; Kokoro's pronunciations, bundled) | Carnegie Mellon University | https://github.com/cmusphinx/cmudict | BSD-style |
| YuNet (`face_detection_yunet_2023mar.onnx`; face finding, bundled) | Shiqi Yu | https://github.com/opencv/opencv_zoo | MIT |
| MobileSAM (`mobile_sam.pt`) | Chaoning Zhang et al., building on Meta AI's Segment Anything and Microsoft's TinyViT | https://github.com/ChaoningZhang/MobileSAM | Apache-2.0 |
| Silero VAD v5 (`silero_vad.onnx`; the ML worker's voice detector for `recognise`; v5.1.2, size and SHA-256 pinned in the models registry) | Silero Team | https://github.com/snakers4/silero-vad | MIT |
| ECAPA-TDNN speaker embedding (`spkrec-ecapa-voxceleb` `embedding_model.ckpt`; the ML worker's `similarity`) | SpeechBrain (M. Ravanelli et al.), model by B. Desplanques et al. | https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb | Apache-2.0 |
| MediaPipe Face Landmarker (`face_landmarker.task`: BlazeFace short-range detector, Face Mesh V2, blendshapes) | Google LLC | https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker (model cards: https://storage.googleapis.com/mediapipe-assets/MediaPipe%20BlazeFace%20Model%20Card%20(Short%20Range).pdf, https://storage.googleapis.com/mediapipe-assets/Model%20Card%20MediaPipe%20Face%20Mesh%20V2.pdf) | Apache-2.0 |

## Formats and parameters from other open-source projects

Written in Rust for EffectCraft; no code is copied. They follow published specifications and
configuration from these Apache-2.0 projects:

- `crates/segment/src/tflite.rs` reads TensorFlow Lite files using the field layout of TensorFlow
  Lite's `schema.fbs` (The TensorFlow Authors, https://github.com/tensorflow/tensorflow,
  Apache-2.0).
- `crates/segment/src/mediapipe.rs` follows MediaPipe's published face landmarker graph: the SSD
  anchor layout, detection decoding, crop sizes and the face-mesh point indices it uses (Google
  LLC, https://github.com/google-ai-edge/mediapipe, Apache-2.0).
- `crates/segment/src/mobilesam.rs` follows the MobileSAM, TinyViT and Segment Anything
  architectures and their Apache-2.0 reference code.

## Test images
## Frozen matte regression fixture

| Asset | Author | Source | Licence |
|---|---|---|---|
| `crates/engine/src/tests/fixtures/analysed-0.24.ecproj` | arnav-hiwarkar | Original work, synthetic project keyed by EffectCraft 0.24.1 | MIT OR Apache-2.0 |
| `crates/engine/src/tests/fixtures/object-matte-0.22.ecproj` | lisn0 | Original work, synthetic project saved by EffectCraft 0.22.0 | MIT OR Apache-2.0 |
| `crates/engine/src/tests/fixtures/tracked-0.22.ecproj` | arnav-hiwarkar | Original work, synthetic project saved by EffectCraft 0.22.0 | MIT OR Apache-2.0 |

## First-party brand marks

The ArtCraft name, wordmark and logos are trademarks of the ArtCraft Team. They are not open source and are not
covered by the project licence; upstream's brand licence lets only unmodified EffectCraft use them and requires
forks and modified versions to remove them. Hollistic is such a fork: it ships none of them (upstream's `docs/brand/`
folder is removed, and the app icon is Hollistic's own, listed above). The rows below are not brand marks: they are
golden images of built-in looks that upstream filed under this heading; they are original work under the project
licence.

| File | Author | Source | Licence |
|---|---|---|---|
| `crates/gpu/tests/golden/sig/ec_blur_bokeh-anamorphic-oval.png` | EffectCraft contributors | Original work: golden image of a built-in signature look, rendered by EffectCraft on its own procedural test plate | MIT OR Apache-2.0 |
| `crates/gpu/tests/golden/sig/ec_blur_bokeh-bubble-rims.png` | EffectCraft contributors | Original work: golden image of a built-in signature look, rendered by EffectCraft on its own procedural test plate | MIT OR Apache-2.0 |
| `crates/gpu/tests/golden/sig/ec_blur_bokeh-defocus-pull.png` | EffectCraft contributors | Original work: golden image of a built-in signature look, rendered by EffectCraft on its own procedural test plate | MIT OR Apache-2.0 |
| `crates/gpu/tests/golden/sig/ec_blur_bokeh-hex-bokeh-city.png` | EffectCraft contributors | Original work: golden image of a built-in signature look, rendered by EffectCraft on its own procedural test plate | MIT OR Apache-2.0 |
| `crates/gpu/tests/golden/sig/ec_blur_bokeh-soft-dream.png` | EffectCraft contributors | Original work: golden image of a built-in signature look, rendered by EffectCraft on its own procedural test plate | MIT OR Apache-2.0 |
| `crates/gpu/tests/golden/sig/ec_generate_pinfield-audio-lines.png` | EffectCraft contributors | Original work: golden image of a built-in signature look, rendered by EffectCraft on its own procedural test plate | MIT OR Apache-2.0 |
| `crates/gpu/tests/golden/sig/ec_generate_pinfield-luma-terrain.png` | EffectCraft contributors | Original work: golden image of a built-in signature look, rendered by EffectCraft on its own procedural test plate | MIT OR Apache-2.0 |
| `crates/gpu/tests/golden/sig/ec_generate_pinfield-point-cloud.png` | EffectCraft contributors | Original work: golden image of a built-in signature look, rendered by EffectCraft on its own procedural test plate | MIT OR Apache-2.0 |
| `crates/gpu/tests/golden/sig/ec_generate_pinfield-pin-screen.png` | EffectCraft contributors | Original work: golden image of a built-in signature look, rendered by EffectCraft on its own procedural test plate | MIT OR Apache-2.0 |
| `crates/gpu/tests/golden/sig/ec_generate_pinfield-spectrum-wall.png` | EffectCraft contributors | Original work: golden image of a built-in signature look, rendered by EffectCraft on its own procedural test plate | MIT OR Apache-2.0 |
| `crates/gpu/tests/golden/sig/ec_generate_pinfield-wire-mesh.png` | EffectCraft contributors | Original work: golden image of a built-in signature look, rendered by EffectCraft on its own procedural test plate | MIT OR Apache-2.0 |
| `crates/gpu/tests/golden/sig/ec_stylize_facettrace-build-on.png` | EffectCraft contributors | Original work: golden image of a built-in signature look, rendered by EffectCraft on its own procedural test plate | MIT OR Apache-2.0 |
| `crates/gpu/tests/golden/sig/ec_stylize_facettrace-crystal.png` | EffectCraft contributors | Original work: golden image of a built-in signature look, rendered by EffectCraft on its own procedural test plate | MIT OR Apache-2.0 |
| `crates/gpu/tests/golden/sig/ec_stylize_facettrace-low-poly.png` | EffectCraft contributors | Original work: golden image of a built-in signature look, rendered by EffectCraft on its own procedural test plate | MIT OR Apache-2.0 |
| `crates/gpu/tests/golden/sig/ec_stylize_facettrace-shatter.png` | EffectCraft contributors | Original work: golden image of a built-in signature look, rendered by EffectCraft on its own procedural test plate | MIT OR Apache-2.0 |
| `crates/gpu/tests/golden/sig/ec_stylize_facettrace-stained-glass.png` | EffectCraft contributors | Original work: golden image of a built-in signature look, rendered by EffectCraft on its own procedural test plate | MIT OR Apache-2.0 |
| `crates/gpu/tests/golden/sig/ec_stylize_facettrace-vector-poster.png` | EffectCraft contributors | Original work: golden image of a built-in signature look, rendered by EffectCraft on its own procedural test plate | MIT OR Apache-2.0 |
| `crates/gpu/tests/golden/sig/ec_stylize_facettrace-wireframe.png` | EffectCraft contributors | Original work: golden image of a built-in signature look, rendered by EffectCraft on its own procedural test plate | MIT OR Apache-2.0 |
| `crates/gpu/tests/golden/sig/ec_stylize_flicker-candle.png` | EffectCraft contributors | Original work: golden image of a built-in signature look, rendered by EffectCraft on its own procedural test plate | MIT OR Apache-2.0 |
| `crates/gpu/tests/golden/sig/ec_stylize_flicker-fluorescent.png` | EffectCraft contributors | Original work: golden image of a built-in signature look, rendered by EffectCraft on its own procedural test plate | MIT OR Apache-2.0 |
| `crates/gpu/tests/golden/sig/ec_stylize_flicker-hologram.png` | EffectCraft contributors | Original work: golden image of a built-in signature look, rendered by EffectCraft on its own procedural test plate | MIT OR Apache-2.0 |
| `crates/gpu/tests/golden/sig/ec_stylize_flicker-old-film.png` | EffectCraft contributors | Original work: golden image of a built-in signature look, rendered by EffectCraft on its own procedural test plate | MIT OR Apache-2.0 |
| `crates/gpu/tests/golden/sig/ec_stylize_flicker-power-surge.png` | EffectCraft contributors | Original work: golden image of a built-in signature look, rendered by EffectCraft on its own procedural test plate | MIT OR Apache-2.0 |
| `crates/gpu/tests/golden/sig/ec_stylize_flicker-strobe-hit.png` | EffectCraft contributors | Original work: golden image of a built-in signature look, rendered by EffectCraft on its own procedural test plate | MIT OR Apache-2.0 |
| `crates/gpu/tests/golden/sig/ec_stylize_flicker-subtle-life.png` | EffectCraft contributors | Original work: golden image of a built-in signature look, rendered by EffectCraft on its own procedural test plate | MIT OR Apache-2.0 |
| `crates/gpu/tests/golden/sig/ec_stylize_radiantglow-anamorphic-streak.png` | EffectCraft contributors | Original work: golden image of a built-in signature look, rendered by EffectCraft on its own procedural test plate | MIT OR Apache-2.0 |
| `crates/gpu/tests/golden/sig/ec_stylize_radiantglow-atmospheric.png` | EffectCraft contributors | Original work: golden image of a built-in signature look, rendered by EffectCraft on its own procedural test plate | MIT OR Apache-2.0 |
| `crates/gpu/tests/golden/sig/ec_stylize_radiantglow-dreamy.png` | EffectCraft contributors | Original work: golden image of a built-in signature look, rendered by EffectCraft on its own procedural test plate | MIT OR Apache-2.0 |
| `crates/gpu/tests/golden/sig/ec_stylize_radiantglow-hype.png` | EffectCraft contributors | Original work: golden image of a built-in signature look, rendered by EffectCraft on its own procedural test plate | MIT OR Apache-2.0 |
| `crates/gpu/tests/golden/sig/ec_stylize_radiantglow-neon.png` | EffectCraft contributors | Original work: golden image of a built-in signature look, rendered by EffectCraft on its own procedural test plate | MIT OR Apache-2.0 |
| `crates/gpu/tests/golden/sig/ec_stylize_radiantglow-soft-halo.png` | EffectCraft contributors | Original work: golden image of a built-in signature look, rendered by EffectCraft on its own procedural test plate | MIT OR Apache-2.0 |
| `crates/gpu/tests/golden/sig/ec_stylize_radiantglow-sun-wrap.png` | EffectCraft contributors | Original work: golden image of a built-in signature look, rendered by EffectCraft on its own procedural test plate | MIT OR Apache-2.0 |
