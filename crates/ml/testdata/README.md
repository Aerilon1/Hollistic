# ML worker parity fixtures

Reference data for the speech models of `effectcraft-ml` (ECAPA speaker embedding now;
the Whisper recogniser and the MMS forced aligner use the same file). Generated **once** by
`make_parity.py` in a throwaway virtual environment (CPU torch 2.8.0, torchaudio 2.8.0,
speechbrain 1.1.1, faster-whisper 1.2.1; only pip packages are imported) and committed; the
tests never run Python.

| File | What | Source | Licence |
|---|---|---|---|
| `speech_a.wav` | 33.06 s, 16 kHz mono PCM16: LibriSpeech dev-clean utterances 1272-128104-0000 … 0003 (one male reader) back to back. | LibriSpeech ASR corpus (Panayotov, Chen, Povey, Khudanpur, 2015, https://www.openslr.org/12), via the Hugging Face test copy `hf-internal-testing/librispeech_asr_dummy` (`clean/validation-00000-of-00001.parquet`, SHA-256 `4e69a06f…27c603`). The recordings come from LibriVox (public domain). | CC BY 4.0 |
| `speech_b.wav` | 10.8 s, 16 kHz mono PCM16: seconds 10.6–21.4 of "Heat" (H. Doolittle) read by Annie Coleman (a female reader), decoded and resampled to 16 kHz with FFmpeg (PyAV). | LibriVox Short Poetry Collection 001, https://archive.org/download/short_poetry_001_librivox/heat_doolittle_ac_64kb.mp3 (SHA-256 `00963db8…d9eb90`). | Public domain |
| `parity.json` | Reference outputs computed from the two WAV files as committed (see below). | `make_parity.py` | MIT OR Apache-2.0 |
| `make_parity.py` | The generator. | Original work | MIT OR Apache-2.0 |

## `parity.json`

Big arrays are subsampled (`{step, index, rows}`: every `step`-th frame, `index` = the frame
numbers) and summarised (`stats`: `count, mean, std, min, max` over the whole array). Floats have
6–9 significant digits.

- `fixtures`: sample counts, SHA-256 of the WAV files, the utterances and their lengths, the
  LibriSpeech transcript of `speech_a` (upper case, no punctuation), `sampleSums` (a decode check).
- `ecapa`: speechbrain ECAPA-TDNN (`spkrec-ecapa-voxceleb`, `embedding_model.ckpt` SHA-256 in
  `model`), run as `EncoderClassifier.encode_batch` does: `Fbank(n_mels=80)` → sentence mean
  normalisation → `ECAPA_TDNN`. `config` lists the front-end parameters and the sample `spans` of
  `a_first` / `a_second` (the two halves of `speech_a`). `clips.{a,a_first,a_second,b}`: frame count,
  the 192-d `embedding` and its `norm`; for `a` and `b` also `fbank` (log-mel frames before
  normalisation: stats, the per-bin mean, subsampled frames) and `normed` (after); for `b`, `layers`
  (shape, stats and the first 8 channels at frame 0 of every block's output, for debugging a port).
  `cosine`: every pair (`"a|b"`, …).
- `whisper`: faster-whisper `large-v3-turbo` (CTranslate2, float32 on the CPU).
  `mel.window0`: the 128-bin log-mel of the first 30 s window (samples `[0, 480000)` zero-padded,
  max over the window; 3000 frames); `mel.fullClip`: faster-whisper's own features of the whole clip
  (+160 zero samples, max over the clip). `language`: detection result. `options`: the transcribe
  options (greedy, temperature 0, no previous-text conditioning, word timestamps, no VAD).
  `tokens`: special token ids, the start-of-transcript sequence and `textIds` (the final text
  encoded with a leading space). `alignmentHeads`, `suppressTokens`, `suppressBegin`: from the
  model's `config.json`. `text`, and `segments` with their token ids, statistics and `words`
  (`start`, `end`, probability `p`).
- `mms`: torchaudio `MMS_FA` (`model.pt` SHA-256 and URL in `model`) without the star token:
  `params` (the wav2vec2 configuration), `removeAuxAxis` (output rows dropped from the checkpoint's
  `aux` layer), `normalizeWaveform`, `labels` (the 28-symbol dictionary, index = emission column),
  `frames`, `secondsPerFrame`; `emission` (log-softmax: stats, subsampled rows and the per-frame
  `argmax` as one label character per frame); `alignment` (torchaudio `forced_align` of the
  normalised LibriSpeech words over the whole clip: the frame `path` and per word its `tokens`, token
  `spans` `[start, end, mean probability]`, `start`/`end` seconds and `conf`).

To regenerate, follow the instructions at the top of `make_parity.py`; the WAV files are rebuilt
from the sources (checked by SHA-256), so the Rust tests' expectations change only with the
libraries' versions.

## `interp/` (frame interpolation parity)

Synthetic frame pairs and what EffectCraft's earlier frames bridge (the external frame engine's
PyTorch RIFE 4.22, float16, scale 1, no ensemble, on an RTX 5060 Ti; torch 2.14.0+cu132) made of
them, captured once before that bridge was removed (2026-10-11). `vision::tests::
interp_matches_the_old_bridge` runs `interp` on the same pairs and requires more than 45 dB PSNR
against these outputs.

| File | What | Licence |
|---|---|---|
| `<pair>_a.png`, `<pair>_b.png` | The two frames, 8-bit (exact in float16). `pan` (320×180: a sine texture panned by (6, 2) px with a striped disc moving (14, −4) px), `rotate` (288×160: a checker pattern turned 0.05 rad and zoomed 3 % with a bar moving 12 px), `alpha` (256×144 RGBA: a soft translucent blob moving (16, −4) px over transparency). Generated with numpy, no external images. | MIT OR Apache-2.0 (original work) |
| `<pair>_t<t·1000>.png` | The bridge's output at timestep `t`, 16-bit (straight colour; RGBA for `alpha`). `pan`: 0.25, 0.5, 0.75; `rotate`: ⅓, 0.5; `alpha`: 0.5. | MIT OR Apache-2.0 (derived from the frames above) |
| `manifest.json` | Model, precision, scale, versions, the pairs, their timesteps and files, the bridge's per-request milliseconds, and its 1080p timings (`timing1080p`: warm about 37.5 ms per request inside the bridge, reading and writing its frame files included). | MIT OR Apache-2.0 |

The generator spoke the bridge's JSON-lines protocol directly (float16 frame files as the app
wrote them); it isn't kept because the bridge is gone.

## `upscale/` (upscaling parity)

Synthetic frames and what onnxruntime-python 1.28 (CUDA execution provider, float16) makes of
them with the Compact upscaler `compact-fp16` (the registry's
`2x_AnimeJaNai_HD_V3_Sharp1_Compact_430k_clamp_fp16_op18_onnxslim.onnx`), the same ONNX file
`upscale` runs (2026-10-11). `vision::tests::upscale_matches_onnxruntime_python` runs `upscale`
on the same inputs and requires more than 45 dB PSNR against these outputs.

| File | What | Licence |
|---|---|---|
| `in_<name>.png` | The input, 8-bit RGB (exact in float16): `scene` (192×108) and `odd` (77×45, an odd size): sine gradients with flat discs, dark outlines and lines like line art. Generated with numpy, no external images. | MIT OR Apache-2.0 (original work) |
| `ref2_<name>.png`, `ref4_odd.png` | The model's output, 16-bit RGB: one pass (2×) and, for `odd`, two passes (4×: the 2× output fed back as float16). Numeric references computed from the synthetic inputs (the weights, CC BY-NC-SA 4.0, are not included). | MIT OR Apache-2.0 |
| `manifest.json` | The model file, provider, ONNX Runtime version and the cases. | MIT OR Apache-2.0 |

The generator (numpy + onnxruntime only: input NCHW float16 `x / 255`, output clamped to 0..1)
is kept outside the repository with the other one-off fixture scripts.

## `restore/` (restoration parity)

No restoration export of the frame engine's methods is installed on the machine these fixtures
were made on, so `restore` is checked with two **synthetic** models standing in for them under
their registry ids (2026-10-11): `dpir-fp32.onnx` (NCHW float32, input `1×4×H×W` = colour + a
strength plane, a 2× average pool and nearest upsampling inside, so heights and widths must be
even; the method pads to 8) and `dehalo-fp16.onnx` (NCHW float16, `1×3×H×W`, output clamped to
0..1). Both are two- or three-layer convolution nets with seeded random weights, built with torch
and exported to ONNX (opset 17, dynamic height and width). `vision::tests::
restore_matches_onnxruntime_python` registers them, runs `restore` on the upscale fixtures'
inputs and requires more than 45 dB PSNR against onnxruntime-python 1.28 (CUDA).

| File | What | Licence |
|---|---|---|
| `dpir-fp32.onnx`, `dehalo-fp16.onnx` | The synthetic models. | MIT OR Apache-2.0 (original work) |
| `ref_<chain>_<name>.png` | onnxruntime-python's output, 16-bit RGB, for `dpir` (strength 0.3), `dehalo`, and the chain `dehalo` → `dpir` (strengths 0, 0.1) on `upscale/in_<name>.png`: input float16 `x / 255`, each model's input padded at the right and bottom by reflection to its multiple, its output cropped and clamped at 0, float16 between models, the last clamped to 0..1. | MIT OR Apache-2.0 |
| `manifest.json` | ONNX Runtime version, provider, the cases. | MIT OR Apache-2.0 |

The generator (torch + onnx for the export; numpy + onnxruntime for the references) is kept
outside the repository with the other one-off fixture scripts.

## `flownets/` (FlowNetS parity and the legacy checkpoint reader)

| File | What | Licence |
|---|---|---|
| `a.rgb`, `b.rgb` | Two 160×96 8-bit RGB frames (raw, row-major): sine gradients and a checker, `b` = `a` moved 3 pixels left. Generated with numpy. | MIT OR Apache-2.0 (original work) |
| `flow2.f32` | FlowNetS's output for (`a`, `b`): `2 × 24 × 40` float32, little-endian. The frames as `x / 255 − [0.411, 0.432, 0.45]`, stacked (6 channels), run by PyTorch 2.8 (CPU) with Clément Pinard's FlowNetPytorch model code and its `flownets_EPE1.951.pth` (MIT; not included: it is the registry's `flownets` download). | MIT |
| `meta.json` | Sizes, the mean, and the mean absolute flow of (`a`, `b`) and of (`a`, `a`). | MIT OR Apache-2.0 |
| `tiny_legacy.pth` | A 941-byte checkpoint written by `torch.save(…, _use_new_zipfile_serialization=False)` (the legacy format of the FlowNetS weights) with four small tensors, one a slice of a larger storage. | MIT OR Apache-2.0 (original work) |

`vision::flownets::tests` read `tiny_legacy.pth` always; the parity and `dedup` tests
(`#[ignore]`) need the downloaded weights in the frame weights folder. The generator (numpy +
torch + the FlowNetPytorch model files) is kept outside the repository with the other one-off
fixture scripts.

## `segment/` and `detect/` (matte and object detection parity)

| File | What | Licence |
|---|---|---|
| `segment/animation.png` | 480 × 360 RGB: "Anime girl in orange shirt" by GDJ (Openclipart, via Wikimedia Commons `File:Anime_girl_in_orange_shirt.svg`, rendered at 500 px wide, scaled to 330 px high with Lanczos) over a drawn background (sky gradient, flat outlined buildings, a tree, a sun, grass; PIL). | CC0 1.0 (the character), MIT OR Apache-2.0 (the background) |
| `segment/animation_mask.png` | The character's alpha at its place in `animation.png` (8-bit grey): the known mask. | CC0 1.0 |
| `segment/isnet-anime.f32` | ONNX Runtime 1.28's Python run (CPU) of `isnet-anime-fp32` (SkyTNT's `isnetis.onnx`, Apache-2.0; not included) on `animation.png`: the matte at the frame's size, float32, every 3rd row and column. | MIT OR Apache-2.0 |
| `segment/meta.json` | Sizes, the model's SHA-256 and the reference's IoU against the mask (0.988). | MIT OR Apache-2.0 |
| `detect/street.png` | 480 × 320 RGB: "Moscow bicycle parade 2025-05-17 (285)" by Retired electrician (Wikimedia Commons, 3840 × 2560 original, SHA-1 `52c1b68a…3462932`) scaled with Lanczos: two vans, a red van, a moped rider, people. | CC0 1.0 |
| `detect/reference.json` | Per YOLOv9 export (`yolov9-s`, `-m`, `-c`; GPL-3.0 weights, not included) the boxes ONNX Runtime 1.28's Python run (CPU) gives after per-class non-maximum suppression (confidence 0.25, IoU 0.45, at most 100), in frame pixels. | MIT OR Apache-2.0 |

Both frames are letterboxed as the worker does (PyTorch 2.14's bilinear resize, `align_corners =
False`; border 0 for the matte, 114/255 for YOLO), from the 8-bit pixels rounded to float16.
`make_vision_parity.py` (original work, MIT OR Apache-2.0; numpy, torch and onnxruntime only, with
its own PNG reader) regenerates the references with the AI runtime's Python;
`vision::tests_segment` requires more than 45 dB PSNR for the matte, an IoU of at least 0.95
against the mask, and the same boxes (IoU ≥ 0.99, scores within 0.01) for every detector.

## `clearvoice/` (ClearVoice front-end parity)

| File | What | Source | Licence |
|---|---|---|---|
| `clearvoice/fe{0,1,2}.i16` | 0.6 s at 48 kHz (16-bit, little-endian, no header) of three clips built from `speech_a.wav` / `speech_b.wav`: speech at 5 dB SNR over seeded white noise and a 120 Hz hum, speech through 8 kHz, clean speech. | `make_fixtures.py` | CC BY 4.0 (`speech_a`) / public domain (`speech_b`) |
| `clearvoice/fe<i>_fbank.f32` | The denoise front end (`[71, 180]`: 60 Kaldi log banks, deltas, deltas' deltas, no dither) as the bridge's `_se_window` computes it. | `make_fixtures.py` | MIT OR Apache-2.0 |
| `clearvoice/fe<i>_mel.f32`, `fe<i>_mel64.f32` | The restore front end (`[80, 112]` log Slaney mel) as the bridge's `_sr_window` computes it (float32 torch), and the same lines in float64. | `make_fixtures.py` | MIT OR Apache-2.0 |

The generator is `..\model-export\clearvoice\make_fixtures.py` (outside git, like GMFSS's): it imports
`python/bridges/enhance.py` read-only (since removed; `git show 53c55271:python/bridges/enhance.py` gives it back) and runs its functions on the CPU; it also writes the
`--ignored` chain fixtures there (`fixtures\`). `audio::clearvoice::tests::front_ends_match_the_bridge`
holds the Rust port to 1e-4 max abs (the float32 mel to 1e-3: torch's own float32 error near the
log's 1e-5 clamp, ~100 dB down, is ~3e-4).

## `sidon/` (Sidon front-end parity)

| File | What | Source | Licence |
|---|---|---|---|
| `sidon/fe{0,1,2}.i16`, `fe<i>.rate` | 0.6 s (16-bit, little-endian, no header) of the Sidon fixtures' noisy, band-limited and clean clips at 0.6 × level, at 48 kHz, 44.1 kHz and 16 kHz (the rate in `fe<i>.rate`). | `make_fixtures.py` | CC BY 4.0 (`speech_a`) / public domain (`speech_b`) |
| `sidon/fe<i>_x16.f32` | The bridge's 16 kHz input to Sidon (peak to 0.95, 50 Hz high-pass, `resample_poly`), float32. | `make_fixtures.py` | MIT OR Apache-2.0 |
| `sidon/fe<i>_feats.f32` | Its w2v-BERT 2.0 features (`[30, 160]`), the samples padded by 160 zeros each side, as `run_sidon` feeds the encoder. | `make_fixtures.py` | MIT OR Apache-2.0 |

The generator is `..\model-export\sidon\make_fixtures.py` (outside git): it imports
`python/bridges/enhance.py` read-only (since removed, see above) and records what `run_sidon` computes (stand-in networks for
these files; the real ones on CUDA for the `--ignored` chain fixtures it also writes there,
`fixtures\`). `audio::sidon::tests::front_end_matches_the_bridge` holds the Rust port to 1e-4 max abs.
