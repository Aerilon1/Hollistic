# AI runtime: setup, tested versions, troubleshooting

The GPU side of Hollistic's AI features (speech recognition and synthesis, AI frame
interpolation, upscaling, restoration, depth, mattes, object detection). How the pieces fit together:
[architecture.md](architecture.md#the-ai-runtime); the worker's wire protocol:
[ml-protocol.md](ml-protocol.md).

## Tested combination

Everything below runs together (Windows 11):

| Part | Version |
|---|---|
| GPU | NVIDIA GeForce RTX 5060 Ti 16 GB (Blackwell, compute capability 12.0 / `sm_120`) |
| Driver | 616.56 (WDDM) |
| CUDA runtime libraries | 13.2 (`nvidia-cuda-runtime` 13.2.86, `nvidia-cublas` 13.4.0.1, `nvidia-cuda-nvrtc` 13.2.86, `nvidia-cufft` 12.2.0.57, `nvidia-curand` 10.4.2.66, `nvidia-nvjitlink` 13.2.86 wheels) |
| cuDNN | 9.24 (`nvidia-cudnn-cu13` 9.24.0.43) |
| ONNX Runtime | 1.28 (`onnxruntime-gpu` 1.28.0, CUDA 13 build; loaded at run time by the worker) |
| PyTorch / Python | none: speech enhancement runs in the worker |
| Build | CUDA toolkit 13.0 (`nvcc`, only to build the worker's Candle kernels), `CUDA_COMPUTE_CAP=120`, Candle 0.11, `ort` 2.0.0-rc.13 |

Rust crates are pinned by the workspace `Cargo.lock`. The CUDA libraries come from NVIDIA's
redistributable wheels, so the toolkit is needed only to build, not to run.

A driver older than what CUDA 13.2 needs makes the worker report `device: "cpu"` with the reason
(`ai-check` fails); another GPU generation needs its own `CUDA_COMPUTE_CAP` when building.

## Setting up

1. Install the NVIDIA driver (580 or newer, the CUDA 13 minimum; tested with 616.56). Without it, or
   without the CUDA DLLs, the worker still starts and runs the AI models on the CPU, slowly, and says why.
2. To build: the CUDA toolkit 13.x (`nvcc` on `PATH`). `packaging/windows/make-portable.ps1` builds
   the editor, the CLI and the AI workers (`--features effectcraft-ml-worker/cuda` for CUDA; the
   first build compiles Candle's kernels, 10–15 min). See [BUILDING.md](../BUILDING.md). There are
   three workers: `effectcraft-ml-worker.exe` for the newest NVIDIA cards,
   `effectcraft-ml-worker-sm75.exe` (added by `-Sm75`) for GTX 16 and RTX 20 cards and later cards
   the first one does not fit, and `effectcraft-ml-worker-cpu.exe` for PCs without NVIDIA's driver.
   The app picks one at start (`crates/aibridge/src/worker_pick.rs`).
3. The runtime folder (`runtime\ort`, `runtime\cudain`) sits beside `effectcraft.exe` in the
   portable folder. Get it in the program (**Help ▸ AI Add-ons...**), headless with
   `effectcraft-cli setup download runtime` (files checked against the catalog in
   `crates/components/src/catalog.rs`), or copy an existing one with
   `effectcraft-cli setup import runtime --from <folder>` (`make-portable.ps1 -RuntimeFrom <folder>`
   does that). An optional `runtime.json` in the settings folder overrides the paths (see below).
4. Check from Hollistic: Help ▸ AI Add-ons... ▸ Details for experts ▸ Check runtime, or headless:

   ```
   effectcraft-cli ai-check          # human-readable; exit code 1 on a failure
   effectcraft-cli ai-check --json   # {ok, problem, summary, report: [lines], hello: {device, vram, ort, …}}
   ```

   `ai-check` starts the worker, asks its `hello`, and fails when the worker can't start or answer, or
   when a CUDA build runs on the CPU or without ONNX Runtime's CUDA provider. The report says where each
   CUDA DLL really loads from when that isn't the runtime's own folder (an older copy next to the exe or
   in a system folder wins over it).

   `effectcraft-cli system-check [--json]` (and the same rows under Check runtime) is
   the whole picture for a fresh or low-end PC: the NVIDIA card (compute capability and which worker
   build runs on it, video memory, whether the driver supports CUDA 13), NVDEC / NVENC per codec, the
   Direct3D 12 / Vulkan adapter, CPU and RAM, the runtime (its source, a pack's DLL hashes against
   `dlls.json`, the VC++ runtime), the worker's `hello` (`computeCap`, `kernelArch`, `bf16`,
   `kernelProbe`), the model folders, then one row per AI feature: GPU, CPU or unavailable, and why
   (a missing model, ONNX Runtime without CUDA, more than the worker's video-memory budget).
5. Models: Help ▸ AI Add-ons... downloads the add-ons (the models most features need); its folded
   **Details for experts** section lists every model file with its state, size and a Download button
   where the registry has a source.

The **Details for experts** section at the end of Help ▸ AI Add-ons... holds: the AI helper (whether
it uses the graphics card or the CPU, and why; the frame engine's state with Restart and Open Log;
Check runtime, the logs and the folders), Memory (the meter, the memory plan, Free GPU Memory, the
job queue), Models, Defaults (the default upscaler and the frame interpolation settings, saved as
`ai.json`) and Disk caches. Upscaling is AI ▸ Upscale, restoration AI ▸ Restore / Enhance Quality,
and background removal AI ▸ Cut Out.

### `runtime.json`

```json
{"root": "C:/…/runtime", "modelsDir": "D:/models", "frameWeightsDir": "D:/frame-weights",
 "weightsMirror": "https://…/", "ortDir": "ort", "cudaBin": "cuda/bin", "idleSecs": 300,
 "registry": "models.json", "vramBudget": 0.85}
```

Relative paths resolve against `root`. `idleSecs`: models are unloaded after that many seconds without
work (0 = never). `registry`: extra model entries (locally exported ONNX files); an entry this version
can't read is skipped with a warning in the worker's log, the rest load. `vramBudget`: the video memory
(used by every program on the GPU) the worker keeps use under by unloading idle models — a fraction of
the GPU's memory (`0.85`, the default) or gigabytes (`12`).

## Video memory

On Windows a CUDA allocation that doesn't fit doesn't fail: the driver moves memory to system RAM and
every model runs 50–100× slower (measured with interpolation, upscaling, depth, matte and detection
models all loaded in one worker: depth 3.4 s per 1080p frame instead of 37 ms, the animation matte 8 s
instead of 93 ms). So the worker keeps free memory itself: before a model loads it unloads the least
recently used models that no running job holds until the model's expected cost plus a reserve (what
`vramBudget` leaves, at least 512 MiB) is free, and after each model job it restores the reserve
(models used in the last 5 s go only when the next load wouldn't fit at all: a render alternating
between interpolation and upscaling keeps both). The cost is estimated from the model's files at
first, then measured from what a load takes and an unload gives back. The
memory meter in Help ▸ AI Add-ons... ▸ Details for experts ▸ Memory says how many models were unloaded this way (hover: the last one);
the worker's log has a line for each. Free GPU Memory unloads everything at once.

When memory runs out anyway (another program took it), the request fails with an `oom` error whose
message says what to do for that feature — Pixel
Motion for those frames plus a lighter interpolation model, a lighter upscaler or the 2× factor for
upscaling — and the worker unloads every idle model so the next request starts clean.

A frame request that arrives while a long job runs (a caption pass, an upscale, Split Scenes)
runs at the long job's next checkpoint only if its model fits beside the long job's without
unloading them; otherwise it waits for the long job's end.

**Measured costs.** The worker measures what each model takes on this machine: what
a load takes and how long, and for every model request the deepest dip of free memory while it ran
(sampled every 10 ms, less the weights it loaded): its activation peak at that frame size (buckets
720p, 1080p, 1440p, 4K and larger). Before each frame request it makes room for the request's whole
need (weights not loaded yet plus that peak); when it must unload, it picks the idle model whose
memory alone is enough and that reloads fastest. The numbers are kept in
`%LOCALAPPDATA%\Hollistic\ml-costs.json` (a portable copy: `HollisticData\ml-costs.json` beside its
settings; the worker's `--costs` / `EFFECTCRAFT_ML_COSTS`; `-` keeps them for the session only),
so a new session plans with them from its first frame. The file belongs to one GPU, build and model registry (another one starts fresh), entries older than 30 days are
dropped, and deleting it only means the worker measures again. The `ai.memory` query (control
channel, agents) shows the plan, what each loaded model holds and the whole table.

**Memory pools.** ONNX Runtime keeps the memory a model's largest frame needed (RIFE 4.25 at 1080p
held about 15.8 GB after its first run, so AI frames and a depth or matte model couldn't stay loaded
together). RIFE sessions now give that memory back after each run (ONNX Runtime's arena
shrinkage), keeping only their weights between frames. The live test
`vision::tests_memory::arena_options_for_rife_at_1080p` compares this with a smaller cuDNN
workspace and a memory limit (≤ 4 GB between runs, frames at most 10 % slower). Its measurement
(under CPU load, see below) confirms the memory (172 MB between frames, against
10 GB) but not the speed: shrinkage took 160 ms a frame against 88 ms for the default.

**When memory runs out anyway.** An AI upscale that runs out of video memory (4K → 8K
on a busy card) runs once more in tiles of 1024 px (then 512, 256 if it must), with 32 px of overlap
so the seams don't show, and the size that worked is remembered for that frame size: the next frames
start tiled and no retry is needed. Other AI steps can't work in pieces yet and fail as before with
their advice. When the GPU is overcommitted anyway (a model suddenly runs five or more times slower
than usual while little memory is free: Windows is moving memory to system RAM), the worker unloads
its idle models and Help ▸ AI Add-ons... ▸ Details for experts ▸ Memory shows a warning until things run normally again.

**The editor's share.** The editor's own compositor needs video memory too (up to about 2.3 GB of
texture caches, plus viewer frames and working textures for big comps). Between AI jobs the worker
measures what everything else on the GPU uses and keeps free whatever the editor used in the last 10
minutes on top of what it uses now (plus 512 MiB, at most half the card), when that is more than the
budget's reserve: the editor finds its memory when it plays that 4K comp again.

**The editor yields to AI jobs on a small card.** On a card under 12 GB that the editor
shares with the AI worker (or under a preset's VRAM limit), an AI job that starts makes the editor
shrink its layer upload cache and texture pool to a quarter of what the allowance gives them
(`effectcraft_render::ai::AI_YIELD_PERMILLE`), evicting the least recently used uploads at once. The
request carries what the editor still keeps (`sched.editorCap`: the yielded caches plus the viewer's
GPU frames), and while it holds (the job, and 10 s after its request) the worker plans the editor's
share with that cap instead of the editor's peak of the last 10 minutes: one budget for both. The
editor takes its memory back 5 s after the last AI job ends (AI frames during playback keep it small
rather than emptying the caches every frame). A 16 GB card, the editor on another card, the second
card's worker and a CPU worker never yield. The editor knows the card's size from the first frame
(the NVIDIA driver's device list, no CUDA context; the registry for other cards), before the worker
reports it.

**Memory** (Help ▸ AI Add-ons... ▸ Details for experts) shows, under the meter: the reserve and why ("Reserve:
3.4 GB (editor peak 3.1 GB)" or "(budget 85 %)"), the last retry ("Last retry: upscale at 512 px
tiles (2 min ago)"), the overcommit warning while there is one, and the measured costs (collapsed:
one row per model and frame size with its weights, peak, run time and retry level).

**What stays loaded, and why.** A feature in use pins the models it keeps using,
so another AI job's memory never unloads them and they don't reload (and re-tune) between uses:

| Pinned by | Models | While |
|---|---|---|
| Auto Captions | Whisper and the MMS aligner | from recognition to the end of alignment |
| AI frames | the interpolation model | frames are being made; released at the frame engine's idle unload |

A pinned model also survives the worker's idle unload. Pins are capped: the worker refuses a pin
that would take the pinned models past half of `vramBudget` (weights plus the largest measured peak,
so RIFE before its arena fix stays unpinned), and the model is then an ordinary one. **Free GPU
Memory still unloads everything**, pinned models included; they stay pinned and hold again once
loaded. A pin doesn't keep the worker running: when it idles out, its memory goes, and the next
worker gets the pins again. Everything else is kept warm by recent use only (the 5 s rule above).
Models can also be **preloaded** at the lowest priority (Auto Captions' pre-warm): a preload never
unloads a model used in the last minute or a pinned one; it fails with "no room" instead.
Memory lists the pins under the reserve ("Pinned: whisper-large-v3-turbo (Auto Captions)" or
"Nothing pinned"); `ai.memory` has them as `pins`.

**Measured** (`vision::tests_memory::measure_residency`; RTX 5060 Ti, 16 GB: 17074 MB
total, 15.8 GB free at idle; Hollistic closed, the GPU otherwise idle; ONNX Runtime 1.28, CUDA).
Frame models were fed noise frames, five runs each from a clean load. Sizes in MB. *Weights*: what the
load took. *Peak*: the deepest dip of free memory during a frame, less the weights (the activation
peak, sampled every 5 ms). *Kept*: weights plus whatever the model still holds after the frame
(video memory before the load less after the run). *Warm*: the fifth frame, in ms. Columns are
720p / 1080p / 1440p / 4K.

| Model | Weights | Peak | Kept | Warm ms |
|---|---|---|---|---|
| RIFE 4.22 | 86-122 | 413 / 780 / 2653 / 2460 | 166 / 180 / 281 / 390 | 34 / 70 / 182 / 310 |
| RIFE 4.25 | 80-92 | 2615 / 5446 / 2382 / 3219 | 159 / 172 / 256 / 361 | 73 / 156 / 155 / 303 |
| Compact upscale 2x | 67 | 367 / 726 / 1237 / 2693 | 721 / 1437 / 2447 / 5333 | 62 / 134 / 237 / 560 |
| Depth V2 Small | 126 | 914 at every size | 1671 | 44 / 39 / 46 / 74 |
| Depth V2 Large (plain graph) | 755 | 877 at every size | 2158 | 132 / 137 / 144 / 172 |
| Depth V3 Mono Large | 1437 | 411 at every size | 2020 | 79 / 83 / 90 / 116 |
| ISNet animation matte | 287 | 2087 at every size | 2374 | 92 / 95 / 98 / 119 |
| YOLOv9 s / m / c | 94 / 151 / 201 | 478 / 887 / 707 at every size | 573 / 1038 / 908 | 26 / 42 / 36 (1080p) |
| Whisper large-v3-turbo (20 s clip) | 2114 | 195 | 2309 | 297 |
| MMS aligner (20 s, loaded after Whisper) | not isolated | 369 | 369 | 127 |

What the numbers say:

- RIFE's arena shrinkage works: both RIFE models keep 160-390 MB between frames, where ONNX Runtime's
  default arena kept 10.0 GB after RIFE 4.25 at 1080p (the `arena_options_for_rife_at_1080p` run,
  below). The other models keep their arena (the *Kept* column).
- RIFE 4.25's peak is not monotonic in the frame size (5.4 GB at 1080p, 2.4 GB at 1440p): it is the
  cuDNN workspace the algorithm search picks, not the activations. Plan for the largest value.
- Depth, matte and detection models run at a fixed network size, so their cost doesn't change with
  the frame size. Depth V2 Large was measured with the plain-attention graph (valid up to 994 px);
  the fused-attention exports weren't tested.
- Upscaling (Compact) peaks at about 0.33 GB per megapixel of the whole frame (2.7 GB at 4K), but
  its arena keeps about twice that by the fifth frame (5.3 GB at 4K, the *Kept* column).
- Not measured: the models that weren't installed for the measurement (RIFE variants other than 4.22 /
  4.25, SPAN, CUGAN, RTMoSR, AnimeSR, every restoration model, Depth V2 Base, V3 Small / Base / Large)
  and the 32-frame video depth windows.
- A 6 GB memory limit (the third arena option) fails RIFE 4.25 at 1080p: one convolution asks
  for a single 4.5 GB workspace while 614 MB are available under the limit. A limit turns the slow
  spill into a failed run, which is why `FRAME_ARENA.memory_limit` stays `None`.

**RIFE 4.25 on Turing with a 6 GB card emulated** (the release Turing worker
`effectcraft-ml-worker-sm75.exe` on the RTX 2080 Ti with `EFFECTCRAFT_EMULATE=vram=6` and a
`--hold-vram` ballast, so the worker plans and runs as on a 6 GB card, its under-8 GiB tuning
included; noise frames, five runs, the worker's recorded peak and `nvidia-smi` every 20 ms). Free is
what the 6 GB card had left at the deepest point.

| Setup | Size | Variant run | Peak (worker) | Free at the peak | Warm s |
|---|---|---|---|---|---|
| 6 GB, worker alone (5.1 GB free) | 720p | 4.25 fp16, scale 1 | 398 MB | 5.4 GB | 0.09 |
| 6 GB, worker alone | 1080p | 4.25 fp16, scale 1 | 1174 MB | 4.7 GB | 0.14 |
| 6 GB, editor at its full 6 GB budgets (3.9 GB free) | 1080p | 4.25 fp16, scale 1 | 1174 MB | 3.6 GB | 0.14 |
| 6 GB, only 0.85 GB free | 1080p | 4.25 fp16, scale 1 | 828 MB | 0.7 GB | 0.14 |
| 6 GB, worker alone | 1440p | 4.25 fp16, scale 1 | 1453 MB | 4.5 GB | 0.21 |
| 6 GB, worker alone | 4K | 4.25 fp16, scale 1 | 3177 MB | 2.9 GB | 0.55 |
| 22 GB, nothing emulated (exhaustive cuDNN search) | 1080p | 4.25 fp16, scale 1 | 1162 MB | 20.7 GB | 0.14 |

- The 5.4 GB peak at 1080p above is the RTX 5060 Ti's (Blackwell): cuDNN's search picked a
  big-workspace algorithm there. On Turing the same model and size peak at 1.2 GB, with the exhaustive
  search on the whole 22 GB card as with the heuristic one on 6 GB; a run with only 0.85 GB free still
  finished (828 MB, the same speed). RIFE 4.25 fits beside the editor on a 6 GB Turing card at every
  size up to 4K.
- So the default for cards under 8 GB stays RIFE 4.25 at its bundled variant (`rife4.25-fp16`,
  scale 1): no smaller scale, no RIFE 4.22 and no tiling is needed for memory.
- Not measured: the scale 0.5 variants (`rife4.25-s0.5-*`) and RIFE 4.22, whose weights aren't on this
  machine (the package bundles `rife4.25-fp16` only; nothing was downloaded). A request for scale 0.5,
  and any frame above 1080p (which asks for `s0.5-fp32`), ran `rife4.25-fp16` at scale 1 instead,
  which is what the 1440p and 4K rows are.

**Timings were taken under CPU load**, so the *Warm* column and
every comparison of speeds (arena options: default 88.0 ms a frame, shrinkage 159.7 ms,
shrinkage plus a small cuDNN workspace 158.3 ms at 1080p; RIFE 4.25 alone 181.6 ms and beside Depth
V2 Small 213.4 ms) are upper bounds. The memory numbers don't depend on load. The editor's own share while it plays a
4K comp was not measured.

## Disk caches

Every cache that can be rebuilt shares one budget: Settings ▸ Disk ▸ Maximum Disk Cache Size
(`disk.diskCacheMaxGb`). It covers the render disk cache (frames, layer buffers and the Roto Brush /
Object Matte mattes), the conformed audio, the waveform peaks, the caption transcripts and the AI
caches (`<Disk Cache>\ai\<kind>\`: depth, upscale, flow, drawings, thumbs, processedAudio,
cutoutMasks, cutoutEmbeddings) plus the scratch folders of running jobs. A background thread keeps the
total under the limit by deleting the oldest entries first, and keeps free space on each volume above
max(10 GB, 5 %): below that it evicts, and if that is not enough the AI and audio caches stop writing
(one toast) until there is room again.

Each kind keeps a **floor**, bytes it keeps even when the cache is full (the open project's conformed
audio and peaks are never evicted either). The defaults are in the Storage tab; `cache.json` in the
settings folder overrides them (`{"floorsGb": {"depth": 3.5}}`; "GB" is 1024³ bytes; a missing or damaged
file means the defaults and a note under Disk caches; keys this build does not know are kept).

**Help ▸ AI Add-ons... ▸ Details for experts ▸ Disk caches** shows what each kind holds (size, entries, floor, when the oldest entry was
last used), and has Purge and Open Folder per kind, Purge All, the Limit field (the same setting as
above) and a field for each floor. The commands behind it, for agents and scripts:

| Command | What |
|---|---|
| `cache.status` | the sizes, limit, floors and free space as the cache thread last saw them (`{available: false}` when the disk caches are off) |
| `cache.purge {kind?: all\|<kind id>}` | delete one kind's files, or every kind including the render cache; Edit ▸ Purge ▸ AI Caches... is `kind: all` |
| `cache.setLimits {totalGb?, floors?: {kind: gb}}` | the limit and the floors (`null` puts a floor back to its default) |
| `cache.openFolder {kind}` | open a kind's folder in the file manager |

Edit ▸ Purge ▸ All Cache..., All Memory & Disk Cache... and All Disk Cache... also empty the AI and audio
caches (never All Memory or Image Cache Memory).

**Never purged:** the files of a project. Depth bakes (`Depth\…`, `effectcraft-depth\…`) and Content-Aware Fill output (`effectcraft-fill\…`) are not caches, so no budget or purge
touches them, and neither does anything in a project's own folder. A purge deletes only files in each
cache's own folder, skips the open project's pinned audio and peaks, and leaves the scratch of a job that is
still running.

## Logs and troubleshooting

| File | What |
|---|---|
| `HollisticData\Logs\ml-worker.log` (portable; else `%LOCALAPPDATA%\Hollistic\logs`) | the worker's own log (devices, loads, unloads, failures); rotated at 5 MB to `.1` |
| `HollisticData\Logs\ml-worker.stderr.log` | what native libraries (CUDA, ONNX Runtime) printed |

- **"AI runtime: CUDA DLLs missing (…)"**: the worker would not start without them (Windows would
  show an error box instead); get the AI libraries again (**Help ▸ AI Add-ons...**). The AI features fall back (Pixel Motion,
  no captions); nothing crashes.
- **"the AI models run on the CPU (slow): the graphics card's AI files are missing
  (…)"**: the CUDA worker delay-loads cuBLAS and cuRAND, so without `runtime\cuda\bin` it still
  starts and runs everything on the CPU (much slower: ClearVoice can take several times the clip's
  length). **"an AI file for the graphics card in …
  won't load"**: one is there but damaged or the wrong version; the worker died loading it once and
  runs on the CPU from then on. Get the AI libraries again (**Help ▸ AI Add-ons...**, or
  `effectcraft-cli setup download runtime`) to fix either. The system check's "ML worker" row then warns and says
  why the NVIDIA card isn't used.
- **"the ML worker has no ONNX Runtime"**: `runtime\ort\onnxruntime.dll` is missing or failed to load.
- **"… is not downloaded (…)"**: the model's weights aren't installed; Help ▸ AI Add-ons... (and its
  Details for experts ▸ Models) shows what is missing and offers Download when a source is known.
- **Everything AI is suddenly slow**: video memory is full (another program, or a lower `vramBudget`
  is needed); Help ▸ AI Add-ons... ▸ Details for experts ▸ Free GPU Memory, or close the other program.
- A killed worker takes its downloads with it (the host kills its whole process tree); a download that
  stalls below 1 KB/s for a minute ends with an error.

## AI components

`effectcraft-components` lists what can be downloaded as plain-English *components* (`setup.components`;
`effectcraft-cli setup list`): the AI libraries (`runtime`), Auto captions, Voice isolation, and so on, each
with its files, tier (required for AI / recommended / later), licence note and state. Downloads run in the
app (system curl, size and SHA-256 checked, one at a time, no AI worker needed) after a free-space check
(remaining bytes + unpacking room + 1 % of the drive, 0.5 to 2 GB); `setup.remove` frees the space again.

Default folders when nothing is configured (`runtime.json`'s `modelsDir` still wins; `AI_MODELS_DIR` too in an installed copy, while a portable copy ignores it and keeps its models in its own folder; it also ignores PyTorch's hub cache, and its worker's `TORCH_HOME` is `<models>\torch`):

- models: portable `<exe dir>\models` (the package's own folder: what ships there is installed);
  installed `<config>\models`. Roto Brush / face models in `roto\`, frame weights in `frame-weights\`,
  the English voice in `kokoro-82m\`.
- AI libraries: portable `<exe dir>\runtime`, installed `%LOCALAPPDATA%\Hollistic\runtime` (`ort\`, `cuda\bin\`).
- An installed (non-portable) copy treats `<exe dir>\models` as a read-only bundle and copies its files
  into the models folder at start-up.
