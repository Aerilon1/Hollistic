# ML worker protocol

Hollistic runs its neural models (speech recognition and synthesis, frame interpolation,
upscaling and analysis) in a separate process, `effectcraft-ml-worker`, so a GPU fault or an
out-of-memory can't take the editor down and exiting gives the video memory back. The editor and
the CLI start one worker per instance and talk to it over its stdin/stdout. The wire types live in
`crates/ml-protocol` (`effectcraft-ml-protocol`, serde only); the worker is `crates/ml` +
`apps/effectcraft-ml-worker`.

## Transport

- **JSON lines** in both directions: one JSON object per line, UTF-8, `\n`-terminated. Blank lines
  are skipped.
- **stdin** carries requests from the host; **stdout** carries events from the worker and nothing
  else (the worker logs to a file, see [Logging](#logging)). Hosts treat a stdout line that isn't an
  event as a `log` event. Native libraries in the worker (CUDA, ONNX Runtime) can
  still print to the same stdout: the worker writes each event line in one write, and the host
  (`aibridge::proc`) reads an event that such output ran into on the same line (`text{"event": …}`)
  and logs the text in front of it.
- Requests are answered **asynchronously**: several may be in flight, and events for different
  requests interleave. Every event about a request carries its `id`.
- Every request ends with **exactly one** final event: `done`, `error` or `cancelled`. Before it, a
  long request sends any number of `progress` events.
- The host chooses the ids (any unsigned 64-bit integer, unique among the requests still running;
  an id may be reused once its final event has arrived). A request that reuses a
  running id, or a malformed line carrying one, gets an `error` **without** `id` (its message starts
  `request <id>:`), so the running request still ends with its own single final event.
- Unknown fields are ignored on both sides, so adding an optional field never breaks an older peer.
  `PROTOCOL` changes only when a field changes meaning or disappears.
- Files (audio, frames) are passed by path, never inline.

## Lifecycle

1. The host spawns the worker (no console window) with its [arguments](#arguments-and-environment).
2. The worker sets up its devices (CUDA, ONNX Runtime) **before reading stdin**, then sends `ready`.
3. The host sends `hello` and refuses a worker whose `protocol` differs from its own `PROTOCOL`.
4. Requests, progress, results.
5. The worker exits with status 0 when stdin closes (the host exited or dropped it) or on `quit`:
   it cancels running and queued jobs (queued ones get `cancelled`), waits up to 10 s for transfers
   to stop, and frees its models.

A CUDA build of the worker imports the CUDA DLLs, so Windows refuses to start it when one is missing
(the host probes them first and reports which). Its CPU build (no `cuda` feature) runs anywhere and
is what the tests use.

## Envelope

### Requests (host → worker)

```json
{"id": 7, "cmd": "download", "model": "whisper-large-v3-turbo"}
```

`id` (number) and `cmd` (string) plus the command's parameters at the same level. A model-lane request may also carry `sched`, its place in the worker's order (see **Priority
classes** below):

```json
{"id": 8, "cmd": "upscale", "sched": {"class": "viewer", "rank": 0}, "input": "f.bin", "width": 960, "height": 540, "out": "o.bin"}
```

Two control messages carry no `id` and get no reply:

```json
{"cmd": "cancel", "job": 7}
{"cmd": "quit"}
```

- `cancel` asks job `job` to stop at its next checkpoint. It then ends with `cancelled` (or with its
  result, if it finished first). Unknown or finished jobs are ignored. A job cancelled while still
  queued ends with `cancelled` without running. A queued model-lane job gets its
  `cancelled` at once, not when its turn comes.
- `quit` behaves like closing stdin.

### Events (worker → host)

| `event` | Fields | When |
|---|---|---|
| `ready` | `pid`, `protocol`, the kernel facts (`computeCap`, `kernelArch`, `bf16`, `kernelProbe`, `gpuUuid`, `pciBusId`, `gpuName`; the `hello` table below) | Once, after device set-up, before the first request is read. |
| `progress` | `id`, `fraction` (0..1; negative = unknown), `message`, optional `bytes`, `total`, optional `queued` | During a long request; at most about ten per second per job; also every 5 s for a model-lane request still queued (a heartbeat, see below) and for one paused at a checkpoint (**Preemption**). |
| `done` | `id`, `result` (the command's reply object) | Final: success. |
| `error` | `id` (absent when the line had none), `error` (message), `kind` | Final: failure. |
| `cancelled` | `id` | Final: stopped by `cancel` (or by `quit` / end of input). |
| `log` | `text` | Free text. The worker itself doesn't send it; hosts create it for non-JSON lines. |

```json
{"event": "ready", "pid": 4242, "protocol": 1}
{"event": "progress", "id": 7, "fraction": 0.42, "message": "Downloading whisper-large-v3-turbo", "bytes": 680000000, "total": 1620000000}
{"event": "done", "id": 7, "result": {"model": "whisper-large-v3-turbo", "path": "D:\\models\\whisper\\model.safetensors", "bytes": 1620000000, "sha256": "…", "already": false}}
{"event": "error", "id": 8, "error": "CUDA_ERROR_OUT_OF_MEMORY: out of memory", "kind": "oom"}
{"event": "cancelled", "id": 9}
```

**Queued heartbeats.** Model-lane requests run one at a time, so a request can wait
minutes behind a long one (Auto Captions, Generate Takes). While it waits, the worker sends it a
`progress` event every 5 s with `fraction` −1, a `message` naming what runs (`"Waiting for speech
recognition"`) and `queued`: `{"position": 1, "ahead": 1}` (`position` 1 is the next to run; `ahead`
counts the jobs that run before it, the running one included). A host's timeout for a request is
the longest silence about it, so a queued request never times out while the worker is alive.
Heartbeats stop when the request starts. `queued` is optional and absent on every other `progress`
event; adding it didn't change `PROTOCOL`.

```json
{"event": "progress", "id": 12, "fraction": -1.0, "message": "Waiting for speech recognition", "queued": {"position": 1, "ahead": 1}}
```

**Priority classes.** The model lane is not first come, first served: the worker
runs the queued request with the lowest (class, rank, arrival). `sched` is `{"class": …, "rank": n}`:

| `class` | Who sends it |
|---|---|
| `viewer` | The frame on screen (rank 0). |
| `export` | A render without a frame job: exports, the CLI, effects run outside a frame job (depth bakes, Detect Objects). Rank 1. |
| `user` | Work the user started and waits for: Auto Captions, Auto Clip, Remove Dead Frames. Rank 0. |
| `prefetch` | Look-ahead: frames ahead of the playhead (rank = distance + 2), warming a voice (the largest rank). |

- A request without `sched` is `user` with rank 0, so such requests keep their arrival order (an
  older host gets the old behaviour). An unknown `class` (a newer host) is `user`; a malformed
  `sched` is ignored (the request still runs). Named envelope fields never reach the command.
- The rank is the host's snapshot when it sent the request; a frame that moves nearer the playhead
  later keeps the rank it was sent with.
- **Aging:** a `user` or `prefetch` request that has waited 60 s moves up one class (`user` to
  `export`, `prefetch` to `user`) and counts as rank 0 there: an aged `user` request goes before
  every export (rank 1), an aged `prefetch` before the `user` requests that came after it. One
  step only: look-ahead work never passes an export or the frame on screen, and a user job
  behind a steady stream of exports starts within a minute plus one job.
- A running request is never interrupted: it finishes before the next one starts, except that a
  long request pauses at its checkpoints for higher-class work (**Preemption** below).
- Heartbeat `queued.position`s follow this order. Control and transfer commands (`hello`, `keep`, `queue`, `memory`,
  `pin`, `unpin`, `unload`, `check`, `download`) don't queue in the model lane and ignore `sched`.
- Adding `sched` didn't change `PROTOCOL`; `hello`'s `scheduler` (true) says the worker orders by it.

**Preemption.** A long request stops at safe points between its steps
(checkpoints) and lets queued work of a higher class run first, then carries on:

- **Who runs:** a queued request whose class **as sent** is strictly higher than the paused
  request's (aging only orders the line, so an aged `user` request never runs inside a `user`
  request), and only the frame commands `interp`, `upscale`, `restore`, `segment` and
  `detect` (the `viewer` and `export` work). It runs nested inside the paused request: one level
  only (a nested request's own checkpoints only check cancel).
- **Fair share:** one checkpoint starts no new nested request once 1.5 s of nested work ran; the
  long request then takes at least one more step.
- **Memory guard:** a candidate runs nested only if the models it would load and that aren't
  loaded fit in the free video memory plus what idle models give back, less the reserve, without
  unloading any model the paused request uses. Otherwise it waits for the next checkpoint or the
  paused request's end. The paused request's models are never unloaded for a nested one, also
  after a nested out-of-memory error.
- **Heartbeat:** while paused, the long request gets a `progress` event every 5 s with `fraction`
  −1 and the message `"Paused for a higher-priority job"` (no `queued`), so the host's silence
  timeouts don't fire while a nested request loads its model. Its other progress resumes after.
- **Cancel:** a paused request that is cancelled starts no further nested request and ends
  `cancelled` as soon as the nested one ended. Each request still gets exactly one final event.
- **Where requests pause:** `cuts` and `dedup` between frame pairs. `recognise` and `transcribe` before every batch of their batched rounds (a batch takes about a
  second on the GPU; the window loop doesn't pause). `align` doesn't pause yet.
- `queue` names the paused request as `outer` (below). Nothing else on the wire changed:
  `PROTOCOL` stays 1, and an older host just sees its viewer requests answered sooner.

**Admission and the cost table.** Before a frame request (`interp`, `upscale`,
`restore`, `segment`, `detect`) runs, the worker makes room for its whole need: the
weights of its models not loaded yet plus its measured activation peak at its frame size (less
what its loaded models' arenas already hold), unloading idle models (the one whose cost alone
covers what is missing and that reloads fastest, else the least recently used). If memory is still
short the request runs anyway and the log says "GPU memory is short". While each model request
runs on the GPU the worker samples the free memory every 10 ms; the deepest dip, less the weights
the request loaded, is its peak for its models and size bucket (`720p` ≤ 1280×720, `1080p` ≤
1920×1088, `1440p` ≤ 2560×1440, `2160p` ≤ 3840×2160, `larger`, and `one` for requests without a
frame size; the long and short sides count, so a portrait frame falls where its landscape twin does).
The measured numbers (per model: what a load took and how long; per model or multi-model job and
bucket: the peak, run time and runs) are kept in a cost table, `--costs` (below), keyed by the GPU,
its total memory, the build (worker version, CUDA build, ONNX Runtime version) and a hash of the
registry (FNV-1a 64 over every entry's id, SHA-256 and size). A table for another key is ignored
and replaced on the next write; entries older than 30 days are dropped when it is read (the driver
version can't be part of the key); a damaged file reads as empty with one warning in the log. The
worker writes it at most every 30 s after a change and when it exits: under a lock file, merged with
what the file holds (per model and bucket the newer entry wins), through `ml-costs.json.tmp-<pid>`
renamed over it, so two workers never tear it or lose each other's entries. `memory` (below) shows it.

**Running out of memory anyway.**
- **Retry levels.** A command that can work in smaller pieces has retry levels: `upscale` 1, 2, 3
  = input tiles of at most 1024, 512, 256 px, each with 32 px of context on its inner edges, run one
  by one and cropped to their cores (both passes of 4×; the reply's `tiles` counts them).
  `recognise` and `transcribe`: 1 and 2 halve Whisper's batch (8 → 4 → 2 windows at
  a time), 3 decodes one window at a time (kept per Whisper model). Every other command has none
  for now. A request starts at the
  level the cost table recorded for its models and size bucket (`level` in the table, 0 when
  absent). When it answers `oom` with a smaller level left, the worker unloads every idle model
  (never a paused request's, **Preemption**), logs `out of video memory: retrying <cmd> at level
  <n>` and runs it **once** more one level smaller; when that works, the level is recorded, so the
  next request of that size starts there and needs no retry. A second `oom`, or a command without
  levels, ends with the `oom` error and its advice as before. The level is not on the wire.
- **Spills.** On Windows an overcommitted GPU doesn't fail: the driver moves memory to system RAM.
  The worker keeps a moving average of each request's run time per models and size bucket (from the
  third run on; the first run at a size, and any run in which an ONNX model met a new input size,
  pick their algorithms and don't count). A run at least 5× that average while the free memory fell
  under the reserve is a spill: the worker unloads every idle model outside the running requests,
  logs `GPU memory is overcommitted: <model> ran 7.2× slower` and reports that line as `hello.spill`
  and `memory.spill` until 10 normal runs clear it.
- **The editor's share.** The worker sees only the GPU's free memory. Between requests (after each
  model request and every second while idle) it notes what other programs use: total − free − what
  its loaded models are taken to hold. It keeps their peak over the last 10 minutes, and the
  reserve it keeps free becomes the larger of the budget's reserve and that peak less their use now
  plus 512 MiB (at most half the card), so the editor's compositor finds the memory it used a
  minute ago when it plays that comp again. `hello.reserve` / `reserveWhy` say what it is and why.

### Error kinds

| `kind` | Meaning | What the host does |
|---|---|---|
| `oom` | The GPU (or the host) ran out of memory. | Falls back: a smaller model, fewer takes, Pixel Motion, a lower upscale. |
| `missing_model` | A model's weights aren't in its folder. | Offers the download (`download`). |
| `bad_request` | Unknown command, missing or invalid parameters, duplicate running id, a command this worker version doesn't implement, a line that isn't JSON. | A bug in the caller: log it. |
| `internal` | Anything else: I/O, a failed download or checksum, a model error, a caught panic. | Shows the message and the log. |

A missing `kind` reads as `internal`, and so does a kind the host doesn't know.

The worker classifies errors from CUDA, cuBLAS, cuDNN, Candle and ONNX Runtime as `oom` when their
message says so (`out of memory`, `CUDA_ERROR_OUT_OF_MEMORY`, `Failed to allocate memory…`,
`CUBLAS_STATUS_ALLOC_FAILED`, …). A panic inside a command becomes an `internal` error and the worker
keeps serving.

## Commands (protocol 1)

Quick commands (`hello`, `keep`, `unload`, `queue`, `memory`, `pin`, `unpin`, `check` without `verify`) are answered at once, even
while a long job runs. Transfers and hashing (`download`, `check` with `verify`) run on their own
threads. Model work (the later commands) runs one job at a time (in priority
order, see **Priority classes**).

### `hello`

The worker's identity, device and versions. No parameters, except `aiMemory`
(optional: `"automatic"`, `"conservative"` or `"generous"`), the AI memory setting the worker's
memory profile follows from then on (the host sends it with every `hello`; it comes from
Settings ▸ Memory & CPU ▸ Hardware Allowance). An older worker ignores it.

And `allowance` (optional object, every field optional): the hardware allowance
(Settings ▸ Memory & CPU ▸ Hardware Allowance). `vram` (bytes Hollistic as a whole may use on the
card, the editor's share included) or `vramPermille` (the same as a share of the card when the host
doesn't know its size), `editorVram` (the editor's GPU budgets, taken off it), `ram` (the RAM a
worker without CUDA may plan with), `gpuPercent` (10-100: the model lane rests `t × (100 − p) / p`
after a request that took `t`, at most 60 s, ended by `quit`) and `cpuThreads` (of the logical
cores; new ONNX Runtime sessions get the same share of the physical cores, ORT's own default).
The allowance only ever lowers the memory profile: its budget becomes `vram − editorVram` (or `ram`)
when that is smaller, and the tiers follow (`hello.profile.label` then says
`…, AI budget capped at 8.9 GB by the hardware allowance`). `{}` is Automatic: nothing limited. A
worker the host starts gets the same object as `EFFECTCRAFT_ALLOWANCE` (JSON) and its CPU threads as
`RAYON_NUM_THREADS` (Candle's pools). `PROTOCOL` stays 1.

```json
{"id": 1, "cmd": "hello"}
```

```json
{"event": "done", "id": 1, "result": {
  "protocol": 1,
  "pid": 4242,
  "device": "cuda:NVIDIA GeForce RTX 5060 Ti",
  "cudaBuild": true,
  "vram": {"total": 17094475776, "free": 15532638208},
  "ort": {"available": true, "version": "1.28", "cuda": true},
  "versions": {"worker": "0.7.0", "candle": "0.11", "ort": "2.0.0-rc.13", "onnxruntime": "1.28"},
  "modelsDir": "D:\\models",
  "frameWeightsDir": "D:\\frame-weights",
  "idleSecs": 300,
  "keep": false,
  "loaded": [],
  "vramBudget": 14530304409,
  "evictions": 1,
  "lastEviction": "unloaded compact-fp16 for video memory (1800 MB free, 4600 MB wanted + 2564 MB reserve; it gave back 5200 MB, planned 1112 MB)"
}}
```

| Field | Meaning |
|---|---|
| `device` | `"cuda:<GPU name>"` or `"cpu"`: where Candle (speech) models run. |
| `deviceError` | Present when a CUDA build runs on the CPU: why (no driver, the test matmul failed, `--cpu`; "CUDA DLLs missing (…)", or the host's `--cpu-reason`). |
| `cudaBuild` | Built with the `cuda` feature. |
| `vram` | Free and total video memory in bytes now (CUDA only). |
| `ort` | ONNX Runtime (vision models): `available` (`onnxruntime.dll` loaded), `version` (major.minor), `cuda` (the CUDA execution provider and its DLLs load; otherwise ONNX models run on the CPU provider), `error` (why unavailable, or why not CUDA; starts with "ort unavailable" when ONNX Runtime isn't loaded). |
| `versions` | Worker, Candle, the `ort` crate and the loaded ONNX Runtime. |
| `modelsDir`, `frameWeightsDir` | The folders in use (absent when not set). |
| `idleSecs`, `keep`, `loaded` | Idle-unload time (0 = never), the `keep` flag, ids of the models in memory. |
| `computeCap`, `kernelArch`, `bf16`, `kernelProbe`, `gpuUuid`, `pciBusId`, `gpuName` | the kernel facts against device 0, also in `ready` (all absent from an older worker; the host picks the worker exe from them). `computeCap`: its compute capability (`"7.5"`). `kernelArch`: the PTX target the kernels were built for (`"sm_120a"`, `"sm_75"`; absent in a CPU build). `bf16`: bf16 kernels load and compute (absent: not probed). `kernelProbe`: the start-up self-test, `{pass, kind ("arch" / "driver" / other), reason}` (`kind` and `reason` only on a failure). `gpuUuid`: `"GPU-1a2b3c4d-…"` (what `CUDA_VISIBLE_DEVICES` takes). `pciBusId`: its PCI address (`"0000:01:00"`). `gpuName`: its name (also when the kernels failed and Candle runs on the CPU). |
| `scheduler` | true: the model lane runs by `sched` (priority classes). Absent (an older worker): first come, first served. |
| `vramBudget`, `evictions`, `lastEviction` | video-memory pressure (GPU only): the video memory in use (every program) the worker plans to stay under, how many models it has unloaded so far to stay under it, and the last such unload. |
| `reserve`, `reserveWhy` | the free memory the worker keeps now (bytes, GPU only) and why: `"budget 85 %"` (what `vramBudget` leaves, at least 512 MiB) or `"editor peak 3.1 GB"` (other programs used that much in the last 10 minutes; **Running out of memory anyway**). Absent from older workers. |
| `spill` | present while the GPU looks overcommitted: the warning line (`GPU memory is overcommitted: <model> ran 7.2× slower`). |
| `pins` | the pinned models and who pins them: `[{"model": "<id>", "reasons": ["Auto Captions"]}]` (see `pin`). Absent when nothing is pinned (and from older workers). |
| `profile` | the memory profile the worker sized itself by: `{label ("16 GB dedicated (CUDA)", "integrated graphics, AI on the CPU (16 GB RAM)"), setting ("automatic" / "conservative" / "generous"), device ("cuda" / "cpu"), budget (bytes: video memory on CUDA, RAM on the CPU), upscaleStart (the retry level an unmeasured upscale starts at), whisperBatch (the most windows at a time), maxResident (absent: no limit), preload}`. On a 12-20 GB card every size is what the worker always used; smaller cards start smaller and keep fewer models, larger ones plan with more of the card; without CUDA the budget is system RAM less the editor's share. Absent from older workers. |
| `overBudget` | the last job that planned more than the whole AI budget (`"upscale plans 5.2 GB but this machine's AI budget is 3.2 GB (4 GB dedicated (CUDA))"`); only small machines warn early. Logged once per command, not per request; forgotten when the AI memory setting changes. Absent: none was. |

**Video-memory pressure**. On Windows a CUDA allocation that doesn't fit doesn't
fail: the driver moves memory to system RAM and every model runs 50–100× slower. So before a model
loads, the worker unloads the least recently used models that no running job holds until the free
video memory covers the model's expected cost plus a reserve (what `vramBudget` leaves of the total,
at least 512 MiB), and after every model job it restores the reserve the same way (the models that
job used stay). A model used in the last 5 s is unloaded only when the next load wouldn't fit at all
(its cost plus 512 MiB), never for the rest of the reserve, so a render alternating between two
models doesn't load both again every frame when other programs leave less than the reserve free.
A model's expected cost starts as an estimate from its files (ONNX: twice the file plus 512 MiB of
activations; Candle: the weights plus a quarter), is raised to what its first load took, and
becomes what its last such unload gave back (ONNX Runtime's arena included). An out-of-memory error unloads every model no job
holds before the `oom` reply. The budget comes from `runtime.json` `vramBudget` (the worker's
`--vram-budget` / `EFFECTCRAFT_VRAM_BUDGET`): a fraction of the total (`0.85`, the default) or
gigabytes (`12`). Unloads are logged (`unloaded … for video memory`).

`hello` is also the host's status query: while Help ▸ AI Add-ons... ▸ Details for experts is open the app asks again every
few seconds (`vram`, `loaded`) for its memory meter. Status queries are not model work: they don't
reset the worker's idle-unload clock, and the app doesn't count them as activity for stopping an
idle worker (`aibridge::MlHost::vitals`).

### `unload`

Drop loaded models and give their memory back (a model a running job still holds is freed when the
job ends). Unloading any ONNX frame model also drops the frames `interp` keeps by key. **Free GPU
Memory** (Help ▸ AI Add-ons... ▸ Details for experts, `ai.freeGpuMemory`) sends it without `models`
(and with `force`).

```json
{"id": 2, "cmd": "unload"}
{"id": 3, "cmd": "unload", "models": ["whisper-large-v3-turbo"]}
{"id": 4, "cmd": "unload", "force": true}
```

| Param | Meaning |
|---|---|
| `models` | Ids to unload; absent: all. |
| `force` | unload pinned models too (see `pin`; their pins stay and hold again once they load). Without it a pinned model stays loaded and isn't in `unloaded`. Left out when false; an older worker ignores it. |

```json
{"event": "done", "id": 2, "result": {"unloaded": ["mms-fa", "whisper-large-v3-turbo"]}}
```

### `keep`

While `keep` is true, models are never unloaded for being idle. Loaded
models are otherwise dropped after `--idle-secs` (default 300) without work. The
host counts who keeps the worker (`KeepGuard`s) and sends
`keep: true` when the first holder takes it and `keep: false` when the last lets go.

```json
{"id": 4, "cmd": "keep", "keep": true}
```

```json
{"event": "done", "id": 4, "result": {"keep": true}}
```

### `queue`

The model lane's line: what runs now and what waits, the next to run first. No
parameters; answered at once, even while a long job runs, and (like `hello`) not counted as
activity: asking never starts a worker, keeps one from idling out or reloads a model.

```json
{"id": 5, "cmd": "queue"}
```

```json
{"event": "done", "id": 5, "result": {
  "running": {"id": 3, "cmd": "recognise", "class": "user", "rank": 0, "waitedMs": 0, "elapsedMs": 41200, "fraction": 0.62, "message": "Transcribing"},
  "waiting": [
    {"id": 9, "cmd": "interp", "class": "viewer", "rank": 0, "waitedMs": 310},
    {"id": 7, "cmd": "recognise", "class": "user", "rank": 0, "waitedMs": 8800}
  ]}}
```

| Field | Meaning |
|---|---|
| `running` | The model job running now (absent when none). `elapsedMs`: how long it has run. `fraction` (0..1) and `message`: its last `progress` event (absent before the first, or when that had no fraction). |
| `waiting` | The queued model jobs in the order they would run now (aging included), the next first. `class` and `rank` are what the request was sent with (none or an unknown class: `user`, rank 0); `waitedMs`: how long it has waited. |
| `outer` | The long job paused at a checkpoint while `running` (a job of a higher class) runs inside it (see **Preemption**); its fields as for `running`. Absent when nothing is paused (and from older workers). |

Optional additions only: `PROTOCOL` stays 1. A worker from before this command answers `queue` with
`bad_request` ("unknown command"); the host reads that as "not available in this worker version".
Transfers (`download`, `check` with `verify`) run on their own threads and are not in the list.

### `memory`

The worker's video-memory plan and its measured cost table (see **Admission and the
cost table**). No parameters; answered at once, even while a long job runs, and not counted as
activity (asking never starts a worker or keeps one from idling out).

```json
{"id": 6, "cmd": "memory"}
```

```json
{"event": "done", "id": 6, "result": {
  "budget": 13600000000, "reserve": 2400000000, "free": 9000000000, "total": 16000000000,
  "loaded": [{"id": "rife4.25-fp16", "cost": 2100000000}],
  "costs": [{"id": "rife4.25-fp16", "weights": 40000000, "loadMs": 700, "resident": 0,
             "peaks": [{"bucket": "1080p", "bytes": 2000000000, "runMs": 31, "runs": 120}]}],
  "costsFile": "C:\\Users\\me\\AppData\\Local\\Hollistic\\ml-costs.json"}}
```

| Field | Meaning |
|---|---|
| `budget`, `reserve`, `free`, `total` | Bytes: what the worker keeps use under (`vramBudget`), the free memory it keeps, and the GPU's free and total memory now. Absent off the GPU. |
| `loaded` | The models in memory and what each is taken to hold (`cost`). |
| `costs` | The cost table, by id: `weights` (what its last load took), `loadMs`, `resident` (what its last unload for room gave back in this process, 0 if none) and `peaks` per bucket (`bytes`, a moving average `runMs`, `runs`). A job that runs several models keeps its peaks under their ids joined by `+`. |
| `costsFile` | The table's file; absent when it is kept for this process only (`--costs -`). |
| `reserveWhy`, `spill` | as in `hello`. `reserve` is the reserve kept now (the editor's share included). |
| `othersPeak` | the most other programs (the editor among them) used in the last 10 minutes, measured between requests (bytes). |
| `oomRetries`, `lastOomRetry` | requests retried smaller after running out of memory so far, and the last: `{cmd, level, detail ("512 px tiles"), ok (the retry finished), agoSecs}`. A peak's `level` (left out at 0) is the retry level requests of that size start at. |

Optional fields only: `PROTOCOL` stays 1. A worker from before this command answers `memory` with
`bad_request` ("unknown command"); the host reads that as "not available in this worker version".

`Pins`: as in `hello`. `profile`: as in `hello`. `overBudget`: as in `hello`, live.

### `pin` / `unpin`

Keep models loaded for a feature in use. Answered at once (the control lane, no
`sched`), and not counted as activity. A pinned model is never unloaded to make room for another
request (nor by the clean-up after an `oom`, a retry level or a spill), never by the idle unload, and
never by an `unload` without `force`. A pin may name a model that isn't loaded yet: it holds once
the model loads. A pin doesn't keep the worker process running (the host's idle stop still ends it:
that is `keep`'s job), and the host sends the live pins to every worker it starts.

```json
{"id": 7, "cmd": "pin", "models": ["whisper-large-v3-turbo", "mms-fa"], "reason": "Auto Captions"}
{"id": 8, "cmd": "unpin", "models": ["whisper-large-v3-turbo", "mms-fa"], "reason": "Auto Captions"}
{"id": 9, "cmd": "unpin"}
```

| Param | Meaning |
|---|---|
| `models` | Load ids, as `hello.loaded` names them (registry ids for frame models, `whisper-<name>`, `mms-fa`). `unpin` without them: every model. |
| `reason` | Who pins them (`"Auto Captions"`, `"AI frames"`). One pin per model and reason: a model stays pinned while any reason holds it. `unpin` without one: every reason. |

```json
{"event": "done", "id": 7, "result": {"pinned": ["whisper-large-v3-turbo", "mms-fa"], "refused": []}}
{"event": "done", "id": 8, "result": {"unpinned": ["whisper-large-v3-turbo", "mms-fa"]}}
```

**The 50 % cap.** Pins can't starve every other request: a model whose pin would take the pinned
models' costs past half of `vramBudget` is refused (`refused: [{"id", "error"}]`, logged) and stays
an ordinary, evictable model. A model's cost here is its weights (as loaded, else as planned: the
cost table's `weights`, else the estimate) plus the largest activation peak measured for it alone
(or what its runs left allocated). A model pinned already by another reason costs nothing more. Off
the GPU there is no budget and nothing is refused. `unpin` answers the models no reason pins any
more (`unpinned`).

Optional additions only: `PROTOCOL` stays 1. A worker from before these commands answers them with
`bad_request`; the host sends them without waiting for the answer, so with such a worker nothing is
pinned and every model stays evictable as before.

### `preload`

Load models ahead of time (Auto Captions' pre-warm, an AI effect just applied). A
model-lane request: the host sends it at the `prefetch` class, so the viewer, exports and the user's
work queued after it still run first.

```json
{"id": 10, "cmd": "preload", "models": ["whisper-large-v3-turbo", "mms-fa"], "sched": {"class": "prefetch", "rank": 18446744073709551615}}
```

```json
{"event": "done", "id": 10, "result": {"loaded": ["whisper-large-v3-turbo"], "already": ["mms-fa"], "failed": []}}
```

| Field | Meaning |
|---|---|
| `models` (param) | Load ids, as for `pin`. |
| `loaded` | Loaded now. |
| `already` | In memory before. |
| `failed` | `[{"id", "error"}]`: `"not a model this worker loads"` (no module claims the id: a tokenizer, a config file, an unknown name), a missing file (the `missing_model` text), `"no room: …"`, or `"not loaded ahead of time on this machine (<profile label>)"` (a small card or little RAM: its `profile.preload` is false). One failure doesn't stop the rest. |

Each id is loaded by the module whose command loads it, **with that command's session options**
(`upscale`'s tuned NHWC session, `interp`'s shrinking arena): the next command reuses the session as
it is. Room is made as for a load, except that **nothing used in the last 60 s and nothing pinned is
unloaded for it**: prefetch work must never cost the viewer a reload. A model that doesn't fit then
fails with `"no room: …"`. No activation peak is recorded for a `preload` (it runs nothing). A worker from before this command answers `bad_request`.

### `check`

Which registry models are present.

```json
{"id": 5, "cmd": "check"}
{"id": 6, "cmd": "check", "models": ["whisper-large-v3-turbo"], "verify": true}
```

| Param | Meaning |
|---|---|
| `models` | Ids to report; absent: the whole registry. An unknown id is a `bad_request`. |
| `verify` | Also hash present files against the registry's SHA-256 (slow for big weights: reports `progress` with `bytes`/`total`, can be cancelled). |

```json
{"event": "done", "id": 6, "result": {
  "device": "cuda:NVIDIA GeForce RTX 5060 Ti",
  "ort": {"available": true, "version": "1.28", "cuda": true},
  "modelsDir": "D:\\models",
  "mirror": true,
  "models": [{
    "id": "whisper-large-v3-turbo",
    "file": "whisper/large-v3-turbo/model.safetensors",
    "kind": "safetensors",
    "licence": "MIT",
    "size": 1617824864,
    "present": true,
    "path": "D:\\models\\whisper\\large-v3-turbo\\model.safetensors",
    "verified": true,
    "downloadable": true,
    "loaded": false
  }]
}}
```

| Field | Meaning |
|---|---|
| `present` | A file of the registry's size is at `path`. |
| `verified` | With `verify`: whether that file's SHA-256 matches. |
| `downloadable` | `download` can fetch it: it has a source (and a mirror when the source is relative) and its folder is set. |
| `manual` | the entry has no download source at all (an export made by hand): it is installed by putting its file at `file` in its folder. Optional: an older worker leaves it out (read as `false`); the protocol version stays 1. |
| `kind` | `safetensors`, `onnx`, `torch_pickle`, `tokenizer` (a `tokenizer.json` that goes with a model) or `config` (a model's `config.json`). |
| `mirror` | A weights mirror is configured. |

### `download`

Fetch a registry model into its folder. The worker uses the system's `curl` (Windows 10+, macOS,
most Linux; no networking code in Hollistic) to write `<file>.part`, checks its size and SHA-256,
then renames it into place. A failed, wrong or cancelled download leaves nothing behind. A file
already at the destination is never replaced: if it is the registry's file the reply says
`already: true`; if not, the request fails and the user moves it away.

```json
{"id": 7, "cmd": "download", "model": "whisper-large-v3-turbo"}
{"id": 8, "cmd": "download", "model": "rife4.22-fp16", "mirror": "https://example.org/weights/"}
```

| Param | Meaning |
|---|---|
| `model` | The registry id. |
| `mirror` | URL prefix for entries whose source is a relative path; absent: `--weights-mirror`. |

Progress: `{"event": "progress", "id": 7, "fraction": …, "message": "Downloading <id>" | "Verifying <id>", "bytes": …, "total": …}`.

```json
{"event": "done", "id": 7, "result": {"model": "whisper-large-v3-turbo", "path": "D:\\models\\whisper\\large-v3-turbo\\model.safetensors", "bytes": 1617824864, "sha256": "…", "already": false}}
{"event": "error", "id": 7, "error": "checksum mismatch: SHA-256 …, expected …", "kind": "internal"}
{"event": "error", "id": 7, "error": "download failed (curl exit 22): curl: (22) The requested URL returned error: 404", "kind": "internal"}
{"event": "error", "id": 7, "error": "rife4.22-fp16 needs a weights mirror (--weights-mirror)", "kind": "bad_request"}
```

Only one download per model runs at a time (a second is a `bad_request`).

### `similarity`

Speaker similarity: the cosine between the speaker embedding of each input and that of a
reference voice (ECAPA-TDNN, registry id `ecapa-voxceleb`, a port of speechbrain's
`spkrec-ecapa-voxceleb` with the same front end; its embeddings match speechbrain's to a cosine
above 0.9999). Runs on the model lane, reports `progress`,
accepts `cancel` between inputs.

```json
{"id": 9, "cmd": "similarity", "reference": "C:\\voices\\ana.wav", "inputs": "C:\\takes\\take-1.wav"}
{"id": 10, "cmd": "similarity", "reference": {"path": "C:\\voices\\ana.wav", "start": 2.0, "end": 14.5},
 "inputs": ["C:\\takes\\take-1.wav", "C:\\takes\\take-2.wav", {"path": "C:\\long.wav", "start": 60, "end": 75}]}
```

| Param | Meaning |
|---|---|
| `reference` | The reference voice: an [audio reference](#audio-references). Its embedding is cached while the model is loaded, by path, size, modification time and span (re-recording the file invalidates it). |
| `inputs` | One audio reference or a list; the scores come back in the same order. |

```json
{"event": "done", "id": 10, "result": {"scores": [0.71, 0.64, 0.05], "model": "ecapa-voxceleb", "cached": true}}
```

| Field | Meaning |
|---|---|
| `scores` | Cosine similarity in -1..1 per input. The same speaker typically scores 0.6–1, different speakers -0.1–0.4 (on the parity fixtures: two halves of one reader 0.92, two different readers 0.04). |
| `model` | The embedding model's registry id. |
| `cached` | The reference embedding came from the cache. |

Errors: `missing_model` when `quality_gate/ecapa/embedding_model.ckpt` isn't in the models folder
(`download` fetches it from Hugging Face); `bad_request` for no inputs, an unreadable or non-WAV file,
an inverted span, or a clip shorter than 0.1 s (the message names the file).

### `speakerEmbed`

The speaker embeddings of spans of one file, for Find Speakers (Auto Captions
clusters them into speakers). The same model and front end as [`similarity`](#similarity), so a
span's embedding equals the one `similarity` computes for that audio (cosine above 0.999). The file
is read once; the spans are embedded in batches of 8 with a checkpoint between batches (a viewer or
export waiting on the model lane runs in between). Runs on the model lane, reports `progress`
(`"Loading the voice model"` with fraction −1, then `"Telling voices apart"`) and accepts `cancel`
between batches. Protocol 1 is unchanged: an older worker answers `bad_request` ("unknown command").

```json
{"id": 11, "cmd": "speakerEmbed", "audio": "C:\\interview.wav", "spans": [[0.0, 4.2], [4.5, 9.0], [61.0, 72.5]]}
```

| Param | Meaning |
|---|---|
| `audio` | The file: an [audio reference](#audio-references); spans count from the start of its span. |
| `spans` | `[start, end]` seconds, any order, may overlap. Cut on the 16 kHz grid like a `similarity` span. A span under 0.1 s is widened around its middle (a lone short word). |

```json
{"event": "done", "id": 11, "result": {"embeddings": [[0.04, -0.11, "…192 numbers"], []]}}
```

| Field | Meaning |
|---|---|
| `embeddings` | One 192-number, L2-normalised vector per span, in the order of `spans`: cosine similarity is their dot product. |

Errors: `missing_model` when the ECAPA checkpoint isn't in the models folder (nothing is downloaded
by this command); `bad_request` for no spans, a backwards or non-finite span, an unreadable or
non-WAV file, or a file shorter than 0.1 s.

### `separate`

The voice of an audio file, apart from the noise, music and room behind it (Voice
Isolation's Fast mode, AI > Isolate Voice).
`dfn3` is DeepFilterNet3 speech enhancement: each channel is resampled to 48 kHz, enhanced in one
pass over the whole file (the network's recurrent state carries across it), and resampled back, so
the output has the input's rate, channel count and length. Channels with the same samples run once.
Runs on the model lane, reports `progress` (`"Isolating voice"`) and accepts `cancel` between its
stages. Protocol 1 is unchanged (an added command; `mode` and `attenLimitDb` are optional, so an
older host's request works); an older worker answers `bad_request`.

```json
{"id": 12, "cmd": "separate", "input": "C:\\scratch\\in.wav", "output": "C:\\scratch\\voice.wav", "model": "dfn3"}
```

| Param | Meaning |
|---|---|
| `input` | A WAV file (any rate and channel count; hosts write float32 at their mix rate). |
| `output` | Where the voice goes: float32 WAV, the input's rate, channels and length. |
| `model` | `dfn3`; `htdemucs` (Best: the separation network's vocals stem, see below). |
| `mode` | Optional: `fast` for `dfn3`; `best` for `htdemucs` (its voice then goes through ClearVoice's denoiser; `dfn3` before); `music` or absent: the stem alone. `attenLimitDb` applies to `dfn3` only. |
| `attenLimitDb` | Optional: keep the background at most this many dB down (absent or 0: no limit). |

```json
{"event": "done", "id": 12, "result": {"output": "C:\\scratch\\voice.wav", "seconds": 32.0, "rate": 48000, "model": "dfn3"}}
```

Errors: `missing_model` when the three graphs (`dfn3-enc`, `dfn3-erb-dec`, `dfn3-df-dec`) aren't in
the models folder (nothing is downloaded by this command); `bad_request` for another model or
mode, or an unreadable or non-WAV input.

`Htdemucs` (Voice Isolation Best) pulls the voice out of music and effects too:
each channel is resampled to 44.1 kHz and the channels go through the separation network in
pairs (a mono input as both channels of one), in 7.8 s segments with 25 % overlap, overlap-added
with the model's triangular weights. The network is the ONNX export `htdemucs-vocals`
(`audio/htdemucs/htdemucs_vocals.onnx` under the models folder; inputs `mix` `[1, 2, L]` and
`z` `[1, 4, 2048, T]`, its complex spectrogram; outputs `time` `[1, S, 2, L]` and `spec`
`[1, S, 4, 2048, T]`): the STFT, the inverse STFT and the branch sum run in the worker. `best`
then runs ClearVoice's MossFormer2 SE 48K denoiser (`clearvoice-se`, `enhance`'s, denoise only)
on the voice (`dfn3` before): at 48 kHz, once per distinct input channel
(channels with the same samples share one pass), its dither seeded with a fixed seed so a request
renders the same voice every time. Its export is checked before the network runs and loaded only
after the network is released. `progress` comes per segment and per ClearVoice window, and a
`cancel` stops within one; the network is unloaded after its pass unless pinned. Neither export
has a download source: a missing one answers `missing_model` with "install the model file at
<path>" ("Voice Isolation Best needs ClearVoice's denoise model: …" for ClearVoice's).

Both are built-in registry rows installed by hand (no download source, `check`
reports them `manual`): `dfn3-enc`, `dfn3-erb-dec`, `dfn3-df-dec` and `dfn3-config` are
`audio/dfn3/{enc,erb_dec,df_dec}.onnx` and `config.ini` from the official DeepFilterNet3 ONNX
pack; `htdemucs-vocals` is our vocals-only export (`S = 1`). Help ▸ AI Add-ons... ▸ Details for experts ▸ Models lists them under
Audio.

### `synthesise`

English speech from Kokoro-82M on the worker's device (Dub to English on the graphics
card; the CPU in a build without CUDA). The host turns the text into Kokoro phonemes (it has the
pronunciation dictionary) and sends many lines per request; the worker loads the model once
(`kokoro-82m` in its model table, so memory planning and unloading treat it like any other model)
and keeps it for the next request. The checkpoint is read only when its size and SHA-256 are the
official release's. A line with a `room` is measured from the cheap duration part of the pass first
and, when longer than its room, spoken once at the faster pace that fits (up to `speed ·
maxSpeedup`, at most 2). Runs on the model lane, reports `progress` (`"Speaking the English
lines"`) per line and accepts `cancel` between lines. An older worker answers `bad_request`; the
host then speaks on its own CPU voice.

```json
{"id": 14, "cmd": "synthesise", "dir": "D:\\models\\kokoro-82m", "voice": "C:\\scratch\\voice-0.f32", "output": "C:\\scratch\\lines-0.f32",
 "lines": [{"parts": [{"phonemes": "həlˈO."}, {"pause": {"millis": 300}}], "speed": 1.0, "room": 2.4, "maxSpeedup": 1.35}]}
```

| Param | Meaning |
|---|---|
| `dir` | The Kokoro package folder (`config.json`, `kokoro-v1_0.pth`). |
| `voice` | The voice's styles: raw little-endian float32 `[510, 256]` (the host reads the voice pack). |
| `lines` | `parts` (`phonemes` strings and `pause` millis), `speed` (0.5–2), optional `room` (seconds), `maxSpeedup`. |
| `output` | Where the samples go: float32 little-endian, mono, 24 kHz, the lines one after another. |

```json
{"event": "done", "id": 14, "result": {"output": "C:\\scratch\\lines-0.f32", "samples": [52800], "speeds": [1.0], "device": "cuda"}}
```

Errors: `missing_model` when `dir` doesn't hold the model; `bad_request` for an unreadable voice
file; `internal` when the checkpoint isn't the official one.

### `recognise`

Speech recognition with Whisper: words with times and confidence, segments and the
language (Auto Captions, Remove Filler Words). Runs on the model lane, reports `progress`
(`"Loading the speech model"` with fraction −1, then `"Recognising"` with the share of the speech
done) and stops at the next token after `cancel`.

The recipe is faster-whisper's `transcribe` with `vad_filter`, `word_timestamps` and
`condition_on_previous_text=False`, decoded greedily (on the parity fixture the text is identical to
faster-whisper large-v3-turbo's and the word times agree to 20 ms) or with beam search
(`quality`):

1. the neural VAD (`vadModel`, default `neural`): the Silero VAD v5 (registry id
   `silero-vad`, MIT, ONNX on the CPU) gives a speech probability per 32 ms window, its recurrent
   state carried; speech starts at 0.5 and ends below 0.35, then the same 300 ms minimum silence
   and 200 ms padding as below make the regions, so music and noise aren't speech. When the model
   isn't downloaded (or ONNX Runtime is missing, or a run fails) the worker logs why and uses the
   energy VAD. Energy VAD: a 10 ms RMS envelope smoothed over 50 ms, its threshold adapted to the clip (10 dB
   over its noise floor, 30–45 dB under its loud parts, at least −75 dBFS); quiet stretches of
   300 ms or more are cut, speech regions padded by 200 ms and joined into one stream; every time is
   mapped back to the audio.
2. The 128-bin (80 for the v1/v2 models) log-mel of the stream, cut into 30 s windows.
3. Language detection on the first window (when `language` is absent).
4. Each window's prompt: `<|startofprev|>` + the hotwords + a style hint, then
   `<|startoftranscript|><|lang|><|transcribe|>`. The hint (unless `hint` replaces it) is
   *"Hello, and welcome. I think so, yes."* for English and *"Umm, let me think like, hmm... Okay,
   here's what I'm, like, thinking."* in verbatim mode: without one, turbo drops punctuation and
   capitals after the first window. Non-speech tokens (`♪`, brackets, speaker tags) are suppressed
   unless `verbatim`.
5. Greedy decoding (Accurate: beam search, beam 5, patience 1: each window keeps its
   five likeliest hypotheses, every hypothesis offers its six best next tokens under the same rules,
   a window ends once five hypotheses have ended, and the best per token wins; the beams of a batch's
   pieces are rows of its batched decoder sharing their piece's cross-attention) with the
   reference's timestamp rules. A window whose average log-probability is
   below −1 or whose text compresses by more than 2.4 (a repetition loop) is decoded again at
   temperature 0.2, 0.4 … 1.0 (`fallback`); a window that is probably silence (no-speech
   probability above 0.6 and low confidence) is skipped.
6. Word times: the text runs through the decoder once more, and dynamic time warping over the
   cross-attention of the model's alignment heads places each token; punctuation joins its word.
7. Skipped speech: after the VAD the stream is speech, so a stretch of more than 2 s without words
   before a segment (Whisper sometimes writes the next sentence over speech it didn't transcribe,
   typically when a new voice starts) is decoded again on its own, and a window that stopped more
   than 1 s before its end goes on after its last word. What such a re-decode finds is kept only
   when it looks like speech (faster-whisper's segment anomaly check, and a mean word probability of
   at least 0.6): the energy VAD keeps steady noise, over which Whisper writes "Thank you.".

**Batched rounds.** On a GPU, speech longer than one window is decoded several
windows at a time instead of one after another: the speech regions are joined into pieces of at
most 30 s (a region that would pass 30 s starts a new piece; a single longer region is cut at its
quietest 200 ms in the 10 s before the limit), and the pieces are encoded and greedily decoded `N`
at a time (`N` = 8, 4, 2 or 1: the largest whose measured peak, cost-table bucket `batch<N>`, fits
the free memory less the reserve; 8 before anything is measured). Each piece is then handled as a
window is in steps 5–7 (a piece that fails the quality checks is decoded again alone with the
temperature fallback), and what it left out (a skipped stretch, an early stop, an unfinished last
segment) becomes a piece of the next round, decoded in batches again; at most three rounds. The
segments of every round are merged in time order. The CPU, speech of one window or less, and retry
level 3 use the window loop above. Between batches a long request is a preemption checkpoint
(**Preemption**).

```json
{"id": 11, "cmd": "recognise", "audio": "C:\\Temp\\piece-3-0.wav"}
{"id": 12, "cmd": "recognise", "audio": {"path": "C:\\Temp\\talk.wav", "start": 60, "end": 120},
 "model": "large-v3-turbo", "language": "en", "hotwords": ["Quilter", "Ithaca"], "verbatim": false}
```

| Param | Meaning |
|---|---|
| `audio` | The clip: an [audio reference](#audio-references). Required. |
| `model` | `large-v3-turbo` (default), `large-v3`, `medium`, `small`, `base`, `tiny`, or the registry id (`whisper-small`). |
| `language` | ISO 639-1 code (`en`, `de`, …); absent, `""` or `"auto"`: detected. A code the model doesn't know is a `bad_request`. |
| `hotwords` | Names and terms to prefer (the composition's vocabulary), sent with every window. |
| `verbatim` | Keep fillers ("um", "uh") and repetitions: the filler hint, no suppressed non-speech tokens. |
| `hint` | Replaces the style hint; `""`: none. |
| `vad` | `false`: recognise the whole clip, silences included (default `true`). |
| `fallback` | `false`: never retry at higher temperatures (default `true`). |
| `languageOnly` | `true`: only detect the language from the first 30 s of speech (step 3) and stop: the reply has `language` and `languageProbability`, no words or segments. Auto Captions detects once per job from up to three windows of the first piece (majority vote) and passes the result to every piece, so a long file gets one language. |
| `timings` | `true`: the reply has a `timings` object (below). Default `false`. |
| `quality` | `"fast"`: greedy decoding; `"accurate"`: beam search (step 5). Absent: accurate on a CUDA worker, fast on the CPU (where the beam takes several times as long). Temperature fallbacks sample as before. Optional: `PROTOCOL` is unchanged. |
| `vadModel` | `"neural"` (default): the Silero VAD, falling back to the energy VAD when it can't run; `"energy"`: the energy VAD. Only with `vad`. |
| `wordTimes` | `"dtw"` (default): word times from step 6. `"segment"`: the batched rounds skip step 6, and each segment's words share its span by their length in characters (a word's `conf` is then its tokens' mean probability in the decode); for a host that aligns the words afterwards anyway (Auto Captions asks for it when it aligns, and asks again with `"dtw"` if the whole alignment fails). Skipped-speech checks then compare segment times with the speech. The window loop always uses `"dtw"`. Optional: `PROTOCOL` is unchanged. |
| `split` | part of a recognition split across two cards (the host's `aibridge::split`): `{plan, regions, share, precision}`. `plan: true` answers the plan only (the voice detection, the cut into pieces and the language; nothing decoded: the reply's `pieces` and `regions`, no words). `regions`: the neural voice detector's speech regions (`[from, to]` samples of the 16 kHz audio) the plan answered, which a share uses instead of detecting again (empty: the request's own detection). `share`: `[from, to)`, the pieces of the cut this request decodes (absent: all). `precision`: Whisper's precision for every request of the split (`"f16"`), whatever the card's own. A share's segments and words are its pieces' only. Optional: `PROTOCOL` is unchanged. |
| `task` | `"transcribe"` (default) or `"translate"`: English words of speech in any language (step 4's prompt ends `<|translate|>` instead of `<|transcribe|>`; the suppress list is unchanged). Only `large-v3` and `medium` (`large-v3-turbo` wasn't trained for translation): another model is a `bad_request` ("translation needs Whisper large-v3"). Word times are always `"dtw"` (an aligner can't align a translation). `language` is still the language **spoken** (absent: detected). Optional: `PROTOCOL` is unchanged. |

```json
{"event": "done", "id": 12, "result": {
  "language": "en", "languageProbability": 1.0,
  "engine": "whisper large-v3-turbo", "model": "whisper-large-v3-turbo",
  "words": [{"text": "Mr.", "start": 60.0, "end": 60.42, "conf": 0.93, "seg": 0}, …],
  "segments": [{"start": 60.0, "end": 64.92, "text": "Mr. Quilter is the apostle of the middle classes, and we are glad to welcome his gospel.",
                "noSpeech": 0.0, "avgLogprob": -0.15, "compression": 1.56, "temperature": 0.0}, …],
  "duration": 60.0, "speech": 57.1
}}
```

| Field | Meaning |
|---|---|
| `language`, `languageProbability` | The language used; the detection's probability (1 when given). |
| `engine`, `model` | Display name; the model's registry id. |
| `words` | In time order: `text` (with its punctuation, trimmed), `start`/`end` (seconds from the start of the **file**: a span's words are offset by its `start`), `conf` (mean token probability 0..1), `seg` (index into `segments`). |
| `segments` | `start`, `end`, `text`, and the statistics of the window that produced it: `noSpeech` (probability of no speech), `avgLogprob`, `compression` (above 2.4: a loop), `temperature`. The names match `effectcraft_captions::speech::RWord` / `RSegment`, so the reply deserialises into `Recognised` (`aligned` and `note` default). |
| `duration`, `speech` | Seconds of audio read, and how much of it the VAD kept. |
| `timings` | Only when the request set `timings`: seconds spent per worker stage, summed over the clip's windows (`vad`, `mel`, `encoder`, `decode`, `dtw`; a stage that never ran is absent). The key is absent otherwise, and an optional field leaves `PROTOCOL` unchanged. The GPU is synchronised at the end of the `mel` and `encoder` stages so queued work is not charged to the next one. |
| `pieces`, `regions` | only in a split's plan (`split.plan`): the cut's pieces (pairs of mel frames of the speech stream) and the neural voice detector's speech regions (pairs of samples of the 16 kHz audio; empty: the energy detector's). |

Errors: `missing_model` when `whisper/<name>/model.safetensors` or its `tokenizer.json` is not in
the models folder (two registry entries per model: `whisper-<name>` and `whisper-<name>-tokenizer`;
`download` fetches both from Hugging Face); `bad_request` for an unknown model or language, or an
unreadable or non-WAV file; `oom` when the GPU runs out of memory. Less than 0.1 s of speech gives no
words. Memory: large-v3-turbo holds about 2.3 GB of video memory in bf16 (CUDA); on the CPU it runs
in f32 (about real time on the fixture).

### `transcribe`

The plain text of a clip. The same
parameters and pipeline as [`recognise`](#recognise), without the word-timing pass.

```json
{"id": 13, "cmd": "transcribe", "audio": "C:\\takes\\take-2.wav", "language": "en"}
```

```json
{"event": "done", "id": 13, "result": {"text": "Mr. Quilter is the apostle of the middle classes…", "language": "en",
  "languageProbability": 1.0, "model": "whisper-large-v3-turbo", "segments": [{"start": 0.0, "end": 5.28, "text": "…", …}], "duration": 6.1}}
```

| Field | Meaning |
|---|---|
| `text` | The segments' text joined, trimmed. |
| `segments` | As in `recognise` (no words). |

### `align`

Forced alignment: where each word of a known transcript starts and ends (Auto Captions
refines Whisper's word times with it, one segment at a time; Retime places edited text). The MMS
aligner (registry id `mms-fa`: torchaudio's `MMS_FA` checkpoint, a multilingual wav2vec2-large CTC
model over 28 romanised letters) ported to Candle, with torchaudio's Viterbi `forced_align` and
`merge_tokens`; on the parity fixture its emission and alignment equal torchaudio's (every frame's
best label, every word's bounds). Runs on the model lane, reports `progress` (`"Loading the
aligner"`, then `"Aligning"` with the share of segments done) and stops between segments (and
between the windows of a long one) after `cancel`.

Per segment: its samples normalised to zero mean and unit variance → the network (one frame per
20 ms; stretches over 45 s run in 30 s windows that see 5 s either side, on the same frame grid) →
each word lower-cased, accents removed (NFD), other scripts romanised with AnyAscii (less precise
than a per-language romaniser for some scripts, e.g. Chinese and Japanese kanji), everything but
`a`–`z` and `'` dropped → the Viterbi path of the letters (CTC blanks between them) → per word the
first letter's start, the last letter's end and the mean letter probability. Frame `f` is at
`f × samples ÷ frames ÷ 16000` s into the segment.

Segments less than 1 s apart (overlapping included) are merged into **regions**:
the normalisation and the network run once per region (its windows as above), and each segment's
letters are placed on its own frames of the region's emission (frame `f` at
`f × region samples ÷ frames ÷ 16000` s into the region). On CUDA up to eight windows (within an
attention budget of four full windows) go through the network in one pass, shorter ones padded and
masked. `progress` then counts network passes, and a long request is a preemption checkpoint before
every pass. The worker keeps the last file it decoded at 16 kHz for two minutes, so
`align` after `recognise` of the same piece doesn't read it again (dropped for another file, a
changed file, or `unload` with `force`).

```json
{"id": 14, "cmd": "align", "audio": "C:\\Temp\\piece-3-0.wav", "language": "en",
 "segments": [{"start": 0.31, "end": 5.17, "words": ["Mr.", "Quilter", "is", "the", "apostle"]},
              {"start": 5.9, "end": 9.4, "words": ["of", "the", "middle", "classes,", "1990"]}]}
```

| Param | Meaning |
|---|---|
| `audio` | The clip: an [audio reference](#audio-references). A span limits what is read; segment times are still seconds from the start of the file. |
| `language` | ISO code of the transcript (informational: every script is romanised the same way). |
| `segments` | Required. Each: `start`, `end` (seconds from the start of the file; absent: the bounds of the audio read) and `words` (as written, in order). Auto Captions sends each Whisper segment ±0.25 s. |
| `timings` | `true`: the reply has a `timings` object (below). Default `false`. |

```json
{"event": "done", "id": 14, "result": {"model": "mms-fa", "words": [
  {"start": 0.56, "end": 0.80, "conf": 0.12}, {"start": 0.84, "end": 1.20, "conf": 0.96}, …, null]}}
```

| Field | Meaning |
|---|---|
| `words` | One entry per input word (the segments' words in order): `start`/`end` in seconds from the start of the file, `conf` (mean letter probability 0..1); `null` for a word with no letters the aligner knows (numbers, symbols), and for every word of a segment that can't be aligned (shorter than 0.1 s, more letters than frames, or a trellis of frames × (2 × letters + 1) over 400 M cells: about ten minutes of talk in one segment, so send long transcripts as segments). |
| `model` | The aligner's registry id. |
| `timings` | Only when the request set `timings`: seconds per worker stage, summed over the segments (`emission` = the network, `viterbi` = the letter and word placement; a stage that never ran is absent). The key is absent otherwise. |

Errors: `missing_model` when `mms/model.pt` is neither in the models folder nor in PyTorch's hub
cache (`$TORCH_HOME/hub/checkpoints/model.pt`, by default `~/.cache/torch/hub/checkpoints`, where
torchaudio downloads it; used in place, read-only); `download` fetches it (1.26 GB, from the URL
torchaudio uses); `bad_request` for an unreadable or non-WAV file. Memory: 1.26 GB of weights in
f32; about 2 GB of video memory with the working buffers of a 33 s segment.

### `interp`

Frame interpolation (AI ▸ Smooth Motion ▸ AI, and Pixel Motion Blur over it): the in-between frames
of a pair of frames with RIFE, run by ONNX Runtime (CUDA execution provider, CPU fallback).
Runs on the model lane; with several timesteps it reports `progress` and stops between them
after `cancel`.

Frames travel as files in the folder the app and the worker share
(`%TEMP%\effectcraft-frames-<app pid>`): float16 little-endian, row-major
`height × width × channels`, straight (not premultiplied) colour, channel 4 = alpha (opaque
frames travel as 3 channels). Outputs are written in the same format and channel count.

```json
{"id": 20, "cmd": "interp", "model": "rife4.22", "width": 1920, "height": 1080,
 "a": "C:\\Temp\\effectcraft-frames-4242\\ai-a.bin", "b": "C:\\Temp\\effectcraft-frames-4242\\ai-b.bin",
 "aKey": 1001, "bKey": 1002, "t": 0.5, "out": "C:\\Temp\\effectcraft-frames-4242\\ai-out.bin"}
{"id": 21, "cmd": "interp", "width": 1920, "height": 1080, "aKey": 1002, "bKey": 1003,
 "b": "C:\\Temp\\effectcraft-frames-4242\\ai-b.bin", "t": [0.25, 0.5, 0.75], "out": ["o1.bin", "o2.bin", "o3.bin"]}
```

| Param | Meaning |
|---|---|
| `model` | `rife4.25` (default; `rife4.22` when no 4.25 export is installed and a 4.22 one is), `rife4.22` (`INTERP_MODELS`). Only models with an installed export run (see below). |
| `width`, `height` | The frames' size (1–16384). |
| `channels` | 3 (default) or 4 (the alpha plane is interpolated by a second pass, fed as grey; the mean of its three output channels, clamped to 0..1). |
| `a`, `b` | The two frames' files. A frame without a file is taken from the frames the worker keeps, by its key. |
| `aKey`, `bKey` | The host's ids for the frames. The worker keeps the last 8 frames it was sent by key, so consecutive pairs of a sequence (which share a frame) send one file and further timesteps of one pair none. A frame with neither a file nor a kept key: the reply says `miss` and the host sends both files. |
| `t` | Timestep(s), 0..1 of the way from `a` to `b`: a number or a list. |
| `out` | Output file(s), one per timestep (replaced). |
| `half` | float16 network (default `true`). |
| `ensemble` | Both directions averaged, when the model has an ensemble export (else it runs without; the reply says). |
| `scale` | Flow pyramid scale 0.5, 1 or 2 (snapped). Absent: 1 (or the dynamic pick). |
| `dynamicScale` | Pick the scale per pair: SSIM of the pair's luma at ≤ 256 px → `0.5 + 1.5 · ssim²`, snapped in octaves (a pair that changed a lot gets 0.5, a near-duplicate 2). |
| `flowFile` | A flow file for a model that synthesises from a separate flow graph. No RIFE model does, so it is ignored (`flowUsed: false`). |
| `flowFormat`, `flowReplace` | How `flowFile` is read (`f32` or `i16`; `all` or `flowOnly`). |

Frames larger than 1920×1080 (in both directions) always run at scale 0.5 in float32 (RIFE in
float16 breaks down there). When the requested export isn't installed the closest one is used:
without ensemble, then the other precision, then scale 1. Frames are zero-padded at the right and
bottom to the model's multiple (64; 128 for the 4.25 family at scale 0.5 and for 4.25-lite) and
cropped back; colour is clamped at 0. Every request is independent (no features carried from one
pair to the next), so a scene cut needs no reset; the host holds the nearest frame across cuts.

```json
{"event": "done", "id": 20, "result": {"outputs": ["C:\\Temp\\effectcraft-frames-4242\\ai-out.bin"],
  "model": "rife4.22-fp16", "scale": 1.0, "half": true, "ensemble": false, "provider": "cuda", "ms": 52.4, "reused": 0}}
{"event": "done", "id": 22, "result": {"outputs": [], "miss": true, "model": "rife4.22", "scale": 0.0, "half": false, "ensemble": false, "provider": "", "ms": 0.0, "reused": 0}}
```

| Field | Meaning |
|---|---|
| `outputs` | The files written, in the order of `t` (empty with `miss`). |
| `miss` | A frame came without a file and the worker no longer holds its key: send both files. |
| `model` | Registry id of the export that ran (`rife4.22-s0.5-fp32`, …). |
| `scale`, `half`, `ensemble` | What ran. |
| `provider` | `cuda` or `cpu`. |
| `ms` | The worker's time (reading, the network, writing). |
| `reused` | How many of the two frames came from the worker's memory. |
| `flowUsed` | The request's `flowFile` was used (absent: false). |

**Exports.** Each RIFE version is an ONNX export per pyramid scale and precision, registry id
`<model>[-ens][-s0.5|-s2]-fp16|fp32` at `<model>/<id>.onnx` under the frame weights folder
(`rife4.22-fp16`, `rife4.22-fp32`, `rife4.22-s0.5-fp16`, `rife4.22-s0.5-fp32`, `rife4.22-s2-fp16` and
the same five for `rife4.25` are built in). The exports take `img0`, `img1` as `1×H×W×3` (NHWC) and `timestep` as
`1×1×1×1` and return `output` `1×H×W×3`, with dynamic height and width; their warps run in
float32 (ONNX Runtime's CUDA `GridSample` is float32 only). The usual NCHW form (`1×3×H×W`
frames, a `1×1×H×W` timestep map) runs too: the worker reads the layout and the timestep form from
the model's input shapes.

Errors: `missing_model` naming the export (`rife4.25-fp16 is not downloaded (…)`) or saying the
model has no export at all; `bad_request` for an unknown model, a size or channel count out of
range, timesteps and outputs that don't pair up, a timestep outside 0..1, a frame file of the
wrong size; `oom` when the GPU runs out of memory (the model is unloaded; the host falls back to
Pixel Motion for that frame); `internal` when ONNX Runtime isn't loaded.

Speed (RTX 5060 Ti, RIFE 4.22 float16, 1080p, warm, release build): about 39 ms of GPU work and
52–56 ms per request in the worker (reading the frames, the network, writing the result); a
renderer's frame costs about 77 ms for a new pair, 70 ms in a sequence (one new frame per pair)
and 59 ms for another fraction of the same pair, including the app's side of the transport. The
first frame at a new size picks the cuDNN convolution algorithms (about half a second).

### `flow`

Optical flow of a pair of frames from a model's flow graph. No model of this worker has one, so the
worker answers `bad_request` ("this AI helper has no optical flow model"). The parameters and the
flow file layout are defined in `effectcraft-ml-protocol` (`FlowParams`, `flow`).

### `cutoutEmbed` / `cutoutDecode`

Remove Background's SAM 2.1 (`effectcraft_ml_protocol::cutout`, worker
`vision::cutout`): `cutoutEmbed` runs the image encoder on one frame, `cutoutDecode` the prompt
encoder and mask decoder on an embedding. The models are `sam2.1-base-plus` (the default, Quality
▸ Best) and `sam2.1-tiny` (Fast); their graphs are the registry's `<model>-encoder` (float16) and
`<model>-decoder` (float32), our own exports (`source: null`: install the files under the frame
weights folder's `sam2/`). Both run on the model lane (vision family); every field may be left
out, and a missing file name is `bad_request`.

```json
{"id": 40, "cmd": "cutoutEmbed", "model": "sam2.1-base-plus", "width": 1920, "height": 1080, "key": 77,
 "frame": "C:\\Temp\\effectcraft-frames-4242\\cut-in.bin", "embedding": "…\\cut-emb.bin", "highRes": "…\\cut-high.bin"}
{"event": "done", "id": 40, "result": {"embedding": "…\\cut-emb.bin", "highRes": "…\\cut-high.bin", "width": 1920, "height": 1080,
  "model": "sam2.1-base-plus-encoder", "provider": "cuda", "ms": 180.0}}
{"id": 41, "cmd": "cutoutDecode", "model": "sam2.1-base-plus", "width": 1920, "height": 1080, "key": 77,
 "points": [{"x": 960, "y": 400, "positive": true}], "mask": "…\\cut-mask.bin", "logits": "…\\cut-logits.bin"}
{"event": "done", "id": 41, "result": {"mask": "…\\cut-mask.bin", "maskWidth": 1024, "maskHeight": 576, "logits": "…\\cut-logits.bin",
  "iou": 0.97, "objectScore": 9.1, "model": "sam2.1-base-plus-decoder", "provider": "cuda", "ms": 8.0}}
```

`cutoutEmbed`:

| Field | Meaning |
|---|---|
| `frame` | The frame file (`height × width × 3` float16 RGB, straight colour, as the host writes frame files). It is stretched to 1024² (SAM 2's predictor does the same). |
| `embedding` | The file to write the top-level features to (float32 little-endian, `256 × 64 × 64`). |
| `highRes` | The file to write the two high-resolution maps to (float32, `32 × 256 × 256` then `64 × 128 × 128`). |
| `key` | The host's key for the embedding: the worker keeps the last four by key and model, for decodes by key. |
| `size` | The encoder's input side; only 1024 (absent: 1024). |

`cutoutDecode`:

| Field | Meaning |
|---|---|
| `width`, `height` | The frame's size: the prompts' coordinate space, and the mask's aspect. |
| `key` | The embedding kept by `cutoutEmbed`. |
| `embedding`, `highRes` | The embedding files, read when the key isn't kept (then kept under `key`). |
| `points` | `{x, y, positive}` in frame pixels. |
| `boxes` | `[x0, y0, x1, y1]` in frame pixels; the first is the decoder's box prompt (its corners, labels 2 and 3). |
| `maskInput` | The previous decode's low-resolution logits (float32 `256 × 256`): the mask prompt of a correction. |
| `multimask` | Pick the best of the three multimask tokens (absent: SAM 2's rule: one prompt point or none; a box counts as two, its corners). |
| `mask` | The mask file to write: u8, 0-255 = the object's probability, at the frame's aspect with a 1024 long side (`maskWidth × maskHeight`). |
| `logits` | The low-resolution logits file to write (float32 `256 × 256`, the chosen token's). |

The reply has `iou` (the chosen token's predicted IoU), `objectScore` (> 0: the object appears),
`model` / `provider` / `ms`, and `miss: true` (no mask written) when the key isn't kept and no
files came: the host then sends the embedding files (`effectcraft_aibridge::cutout`). Errors:
`bad_request` for an unknown model, a size out of range, no prompt, a file of the wrong size;
`missing_model` naming the export; `oom`; `internal` when ONNX Runtime isn't loaded.

### `cutoutPropagate`

Remove Background's propagation (worker `vision::cutout_prop`): one object carried from an
anchor frame through later (`forward`) or earlier (`backward`) source frames with SAM 2.1's
memory (the conditioning anchor plus the last six frames, up to 16 object pointers). Besides the
`cutoutDecode` graphs it needs the registry's `<model>-memory-encoder` (float32) and
`<model>-memory-attention` (float16), installed beside them in `sam2/`; without them the reply is
`missing_model` and the host falls back to carrying the prompts (Roto Brush's chain). Runs on the
model lane with job checkpoints between frames, so a viewer's `cutoutDecode` nests mid-pass.

```json
{"id": 50, "cmd": "cutoutPropagate", "model": "sam2.1-base-plus", "width": 1920, "height": 1080, "pass": 9001,
 "direction": "forward", "numFrames": 48,
 "seed": {"frame": {"index": 10, "key": 77}, "points": [{"x": 960, "y": 400, "positive": true}]},
 "frames": [{"index": 11, "frame": "…\prop-in-1.bin", "embedding": "…\prop-emb-1.bin", "highRes": "…\prop-high-1.bin", "mask": "…\prop-mask-1.bin"}]}
{"event": "progress", "id": 50, "fraction": 1.0, "message": "Propagating",
 "cutout": {"index": 11, "mask": "…\prop-mask-1.bin", "maskWidth": 1024, "maskHeight": 576, "iou": 0.95, "embedded": true}}
{"event": "done", "id": 50, "result": {"frames": [{"index": 11, "…": "…"}], "model": "sam2.1-base-plus-memory-attention", "provider": "cuda", "ms": 64.0}}
```

| Field | Meaning |
|---|---|
| `pass` | The host's key of the pass: the worker keeps its memory bank (the last four passes), so a long pass goes in chunks (the host sends 8 frames a request). |
| `direction` | `forward` (default) or `backward`; a continuation in the other direction is a `miss`. |
| `numFrames` | The clip's length (the object pointers' positions are normalised by `min(n, 16) − 1`); absent: 16. |
| `seed` | The anchor (a new pass): `frame` (as below), `points`, `boxes` and `maskInput` as in `cutoutDecode`. Absent: continue the pass kept under `pass`. |
| `frames` | The frames to track, in order, each one step further from the seed. Each has `index`, and its embedding by `key` (kept by `cutoutEmbed`), else read from `embedding` / `highRes`, else computed from `frame` (then written to `embedding` / `highRes` when named); `mask` is the file to write (as `cutoutDecode`'s). |

Each frame's result streams as a `progress` event with a `cutout` field as soon as it is made
(never rate-limited) and is listed again in the reply: `index`, `mask`, `maskWidth` /
`maskHeight`, `iou`, `occluded` (the object score ≤ 0) and `embedded` (its embedding was
computed). `cancel` stops the pass after the current frame; the frames already streamed stay.
`miss: true` (nothing ran) answers a continuation whose pass isn't kept (a worker restart): the
host starts the pass again from the seed. Errors: as `cutoutDecode`'s, plus `bad_request` for a
new pass without a prompt.

### `matteRefine`

Remove Background's soft edges (worker `vision::matting`): a trimap-based matting network
(ViTMatte small, MIT) on one frame. The host sends the layer's source frame at full resolution
(`frame`: `width × height × 3` float16 straight RGB, as `cutoutEmbed`) and a trimap of the same
size (`trimap`: u8, 0 background, 128 unknown, 255 foreground); the worker writes `alpha` (u8,
0-255, the same size; known pixels keep the trimap's value). Above 1080p the network runs on
1024 px tiles overlapping by 64 px, blended linearly across each overlap (no seams); tiles without
an unknown pixel don't run, and a trimap without one answers at once (`tiles: 0`, no model). The
network has no public download: it is exported by `model-export\vitmatte` (one input `[1, 4, H, W]`:
RGB as `(x − 0.5) / 0.5`, then trimap / 255, sides padded to 32; one output `[1, 1, H, W]`) and
registered under `vitmatte-small` (file `matting/vitmatte-small.onnx` in the frame weights folder)
through `runtime.json`'s `registry` (`{"id": "vitmatte-small", "file": "matting/vitmatte-small.onnx", "base": "frameWeights", "kind": "onnx"}`); without it the reply is `missing_model` naming the file and that entry.
The session stays loaded for the pass's next frames; the host sends `unload` (pins kept) when a
refine pass ends.

```json
{"id": 51, "cmd": "matteRefine", "model": "vitmatte-small", "width": 1920, "height": 1080,
 "frame": "…\matte-in-1.bin", "trimap": "…\matte-tri-1.bin", "alpha": "…\matte-out-1.bin"}
{"event": "done", "id": 51, "result": {"alpha": "…\matte-out-1.bin", "width": 1920, "height": 1080, "tiles": 1, "model": "vitmatte-small", "provider": "cuda", "ms": 85.0}}
```

| Field | Meaning |
|---|---|
| `tile` | The tile side (absent: 1024 above 1080p, untiled below; 0: never tile). |

### `upscale`

Upscaling (AI ▸ Upscale, and Render Settings ▸ AI Upscale): one frame 2× or 4× larger with a
super-resolution network, run by ONNX Runtime (CUDA execution provider, CPU fallback). Runs on
the model lane; with 4× it reports `progress` and stops between the passes after `cancel`.

The input travels like `interp`'s frames (float16, `height × width × channels`, straight
colour, 3 or 4 channels, in the shared folder). The output is `factor ×` the size with the same
channel count, unsigned 16-bit by default (`format`).

```json
{"id": 30, "cmd": "upscale", "model": "compact", "width": 1920, "height": 1080,
 "input": "C:\\Temp\\effectcraft-frames-4242\\up-in.bin", "out": "C:\\Temp\\effectcraft-frames-4242\\up-out.bin"}
```

| Param | Meaning |
|---|---|
| `model` | `compact` (default), `span`, `cugan`, `rtmosr`, `animesr`, `public_realplksr`, `bhi_realplksr` (native 4×: a 2× request is its result halved), `animesharp4`, `anisd_realplksr`, `vhs2hd`, `liveaction_span`, `anisd_span` (`UPSCALE_MODELS`; the app's menus hide `RETIRED_UPSCALE_MODELS`). Only models with an installed export run. |
| `factor` | 2 (default) or 4 (a 2× model runs twice). The output is at most 16384 a side. |
| `width`, `height`, `channels` | The input's size and channel count (3 default, or 4). |
| `input`, `out` | The input file and the output file (replaced). |
| `format` | `u16` (default: unsigned 16-bit little-endian, 0..1 as 0..65535) or `f16` (float16 like `interp`). |
| `half` | float16 network when installed (default `true`), else the float32 one. |
| `sequence` | a temporal upscaler's place in a sequence (RealViformer; other models ignore it): `{key, after, tag, history}`. `key` names the sequence (the worker keeps one carried state, the previous frame and the recurrent features, per key). `tag` is the tag of the frames through this one (the kept state's new tag) and `after` the tag of the frames before it (0: this frame starts the sequence, the first-frame step); the client picks the tags (the frames' contents, hashed in order) and where a sequence restarts (a chunk boundary, a scene cut). The frame steps on from the kept state when its tag is `after`; otherwise the worker first replays `history` (the input files of the frames from the sequence's start up to the previous one, oldest first, the same size and channels as `input`: after a seek, another sequence running meanwhile or a new worker). No history: `bad_request`, the client resends with it. Absent: the frame alone. |

Colour runs through the network, padded at the right and bottom to the model's multiple by
reflection (4 for `cugan`; the others take any size) and cropped back, clamped to 0..1. Alpha is
not: it is resized bilinearly. `animesr` is temporal (it needs the neighbouring frames and a
recurrent state): it is listed, but this worker refuses it (`bad_request`) even when an export is
registered.

**Exports.** Registry id `<model>-fp16` / `<model>-fp32` under the frame weights folder. Built
in: `compact-fp16` (`compact-onnx/2x_AnimeJaNai_HD_V3_Sharp1_Compact_430k_clamp_fp16_op18_onnxslim.onnx`:
NCHW input `1×3×H×W`, output `1×3×2H×2W`). The others are added with `--registry` once
exported: one image input (NCHW, or NHWC by its shape) and one output 2× the size, dynamic
height and width. Sessions use cuDNN's NHWC convolutions (30 % faster on these models; a model
whose run fails that way is loaded again without).

```json
{"event": "done", "id": 30, "result": {"output": "C:\\Temp\\effectcraft-frames-4242\\up-out.bin",
  "width": 3840, "height": 2160, "channels": 3, "format": "u16", "model": "compact-fp16", "passes": 1, "tiles": 1,
  "provider": "cuda", "ms": 138.4, "readMs": 3.0, "runMs": 125.4, "writeMs": 9.8}}
```

| Field | Meaning |
|---|---|
| `output`, `width`, `height`, `channels`, `format` | The file written and its form. |
| `model` | Registry id of the export that ran. |
| `passes`, `tiles` | Network passes (2 for 4×) and tiles: 1 for whole frames; at a retry level (**Running out of memory anyway**), the most tiles a pass ran in. |
| `provider` | `cuda` or `cpu`. |
| `ms`, `readMs`, `runMs`, `writeMs` | The worker's time: in total, reading the input, the network with its tensor conversions, converting and writing the output. |
| `replayed` | frames of `sequence.history` replayed before this one (0: it stepped on from the kept state, or started the sequence; absent when 0). |

Errors: `missing_model` naming the export or saying the model has no export; `bad_request` for
an unknown model, a factor other than 2 or 4, a size or channel count out of range, a missing
file name, an input of the wrong size, a temporal model; `oom` (the model is unloaded; the host
uses the frame as it is; only after the worker's tiled retry ran out of memory too); `internal` when ONNX Runtime isn't loaded.

Speed (RTX 5060 Ti, Compact float16, warm, release build): 1080p → 4K 138 ms in the worker
(reading 3, the network 125, writing 10); 4× 1080p → 8K 757 ms; 4K → 8K 564 ms. Large frame
files are written and read in parallel parts (`effectcraft_ml_protocol::exchange`).

### `restore`

Restoration (File ▸ Clip Properties ▸ AI Processing...'s restoration steps, the AI Restore
effect): one frame through one or more same-size clean-up networks in order, run by ONNX Runtime
(CUDA execution provider, CPU fallback). Runs on the model lane; with several models it reports
`progress` and stops between them after `cancel`.

Frames travel like `upscale`'s: the input as float16 (straight colour, 3 or 4 channels), the
output at the same size and channel count, unsigned 16-bit by default (`format`).

```json
{"id": 31, "cmd": "restore", "model": ["deh264_span", "dehalo"], "width": 1920, "height": 1080,
 "input": "C:\\Temp\\effectcraft-frames-4242\\rs-in.bin", "out": "C:\\Temp\\effectcraft-frames-4242\\rs-out.bin"}
```

| Param | Meaning |
|---|---|
| `model` | One name or a list, run in order (`RESTORE_MODELS`): `scunet` (denoise), `dpir` (deblock, DRUNet), `nafnet` (deblur), `real-plksr` (JPEG), `anime1080fixer`, `gater3` (animation clean-up), `deepdeband` (deband), `deh264_real`, `deh264_span` (H.264 artefacts), `hurrdeblur` (deblur), `dehalo`, `restormer_defocus` (defocus deblur; the app's menus hide `RETIRED_RESTORE_MODELS`). An out-of-memory run is retried in 1024 / 512 / 256 px tiles, as `upscale`'s. |
| `width`, `height`, `channels` | The input's size (at most 16384 a side) and channel count (3 default, or 4). |
| `input`, `out` | The input file and the output file (replaced). |
| `format` | `u16` (default) or `f16`. |
| `half` | float16 networks when installed (default `true`), else float32 (`scunet` and `deepdeband` are float32 only). |
| `strength` | Optional list, one value (0..1) per model in order, for exports whose input has a fourth channel (a strength map: DRUNet's noise level; default 15/255; a negative value or none: the default). Others ignore it. |

Colour runs through each network padded at the right and bottom to the model's multiple by
reflection (`scunet` 64, `dpir` 8, `nafnet` 16, `gater3` 16, `deepdeband` 256; the others take
any size) and cropped back; between models the frame stays in the worker as float16 (clamped at
0); the last output is clamped to 0..1. Alpha is not run through the networks: it is copied.
Every model is looked up before any runs.

**Exports.** Registry id `<model>-fp16` / `<model>-fp32` under the frame weights folder, added
with `--registry`: one image input (`1×3×H×W`, or `1×4×H×W` with a strength map; NCHW, or NHWC
by its shape) and one output of the same size, dynamic height and width. None is built in (no
export is installed here and no weights mirror is set): a model without one answers
`missing_model` with a message that starts with the model's name and names the weights the frame
engine publishes for it. The weight-free restoration filters (CAS sharpening, line darkening and
thinning) are not worker commands: the app runs them itself.

```json
{"event": "done", "id": 31, "result": {"output": "C:\\Temp\\effectcraft-frames-4242\\rs-out.bin",
  "width": 1920, "height": 1080, "channels": 3, "format": "u16", "models": ["deh264_span-fp16", "dehalo-fp16"],
  "provider": "cuda", "ms": 61.0, "readMs": 2.0, "runMs": 54.2, "writeMs": 4.8}}
```

Errors: `missing_model` (see above); `bad_request` for no model, an unknown model, a size or
channel count out of range, a missing file name, an input of the wrong size; `oom` (the model is
unloaded; the host uses the frame as it is); `internal` when ONNX Runtime isn't loaded.

### `cuts`

Scene cuts (AI ▸ Split Scenes...'s "accurate" method): the probability that
each frame of a run starts a new shot, from a scene-change classifier run by ONNX Runtime (CUDA
execution provider, CPU fallback). Runs on the model lane, reports `progress` per pair and stops
after `cancel`.

The frames travel in **one packed file**: `count` frames back to back, each `width × height × 3`
float16 (straight RGB 0..1, row-major, little-endian). The worker resizes each to the model's
input (bilinear, pixel centres aligned) and runs one pair at a time.

```json
{"id": 40, "cmd": "cuts", "input": "C:\\Temp\\effectcraft-frames-4242\\cuts-1.bin", "width": 224, "height": 224, "count": 65}
```

| Param | Meaning |
|---|---|
| `model` | `maxxvit` (default; `CUT_MODELS`). |
| `input`, `width`, `height`, `count` | The packed frames (at least 2). |
| `half` | The float16 export when installed (default `true`), else float32. |

```json
{"event": "done", "id": 40, "result": {"scores": [0.0001, 0.9985, 0.0002], "model": "maxxvit-fp16", "provider": "cuda", "ms": 412.0}}
```

`scores[i]` (0..1) belongs to frame `i + 1` (against frame `i`); the host thresholds them
(`threshold = 1 − sensitivity/100`) and keeps peaks at least two frames apart. **Model**:
`maxxvit-fp16` = styler00dollar's MaxxViT-v2 (rmlp base, 224 px) scene-change classifier, input
`input` `6×224×224` (the two frames stacked), output `1×2` softmax (first value: a cut), downloaded
from its authors' release
(`https://github.com/styler00dollar/VSGAN-tensorrt-docker/releases/download/models/…`,
BSD-3-Clause, 231 766 133 bytes). Errors: `missing_model` (not downloaded), `bad_request` (an
unknown model, fewer than 2 frames, a file of the wrong size), `internal` without ONNX Runtime.

### `dedup`

Duplicate frames by optical flow (Remove Dead Frames ▸ FlowNetS). Frame 0 of the
packed file (as for `cuts`) is the reference: the last frame kept so far. Each later frame is run
through FlowNetS against the current reference; when the mean absolute flow (over both channels
of the network's quarter-size output, in its units: pixels ÷ 20 at the sent size) is at least
`threshold`, the frame is kept and becomes the reference. Sides are padded to a multiple of 64 by
repeating edges. Runs on the model lane, in Candle (CUDA when the worker is a CUDA build).

```json
{"id": 41, "cmd": "dedup", "input": "C:\\Temp\\effectcraft-frames-4242\\dd-1.bin", "width": 512, "height": 288, "count": 17, "threshold": 0.12}
```

```json
{"event": "done", "id": 41, "result": {"kept": [2, 4, 7], "scores": [0.01, 0.31, 0.02, 0.4], "model": "flownets", "provider": "cuda", "ms": 210.0}}
```

| Param | Meaning |
|---|---|
| `model` | `flownets` (default; `DEDUP_MODELS`). |
| `input`, `width`, `height`, `count` | The packed frames (8…4096 a side, at least 2 frames). |
| `threshold` | Mean absolute flow a frame needs to be kept (≥ 0). The app maps Remove Dead Frames' sensitivity `s` to `s/100` at the file's resolution, scaled by the sent size. |

**Model**: `flownets` = Clément Pinard's pretrained FlowNetS (`flownets_EPE1.951.pth`, MIT,
154 706 509 bytes, a legacy-format PyTorch checkpoint read with Candle), downloaded from the Git
LFS store of `ClementPinard/FlowNetPytorch`. Errors: `missing_model`, `bad_request` (an unknown
model, a size out of range, fewer than 2 frames, a bad threshold, a file of the wrong size).

### `segment`

A foreground matte of each frame with a matte model run by ONNX Runtime: the AI
Matte effect and Roto Brush's "Animation matte" model. Runs on the model lane, reports `progress` for
multi-frame requests and stops after `cancel`.

The frames travel packed as for `cuts`. The answer is `count` planes of `width × height` single
values (`u16` default, or `f16`): the foreground probability 0..1.

```json
{"id": 43, "cmd": "segment", "input": "C:\\Temp\\effectcraft-frames-4242\\sg-in-1.bin", "width": 1920, "height": 1080, "out": "C:\\Temp\\effectcraft-frames-4242\\sg-out-1.bin"}
```

| Param | Meaning |
|---|---|
| `model` | `isnet-anime` (default; `SEGMENT_MODELS`). |
| `input`, `width`, `height`, `count` | The packed frames (1…64; default 1). |
| `out`, `format` | The output file and its samples (`u16` default, `f16`). |
| `half` | The float16 export when installed (default `true`), else float32 (only float32 is registered). |

```json
{"event": "done", "id": 43, "result": {"output": "…sg-out-1.bin", "width": 1920, "height": 1080, "count": 1, "format": "u16", "model": "isnet-anime-fp32", "inputSize": 1024, "provider": "cuda", "ms": 60.0, "runMs": 52.0}}
```

Processing: each frame is letterboxed into the model's 1024 × 1024 input (scaled by
`min(1024 / w, 1024 / h)` with a bilinear filter, pixel centres aligned and edges clamped —
OpenCV's `INTER_LINEAR` — centred, the border zero; RGB 0..1, no normalisation); the mask's
letterboxed part is cropped, resized back bilinearly and clamped to 0..1.

**Model**: `isnet-anime-fp32` = `segment/isnetis.onnx` (176 MB), ISNet trained for animation
characters by SkyTNT's anime-segmentation, from `https://huggingface.co/skytnt/anime-seg`
(`isnetis.onnx`), Apache-2.0.

### `detect`

Object boxes in each frame with a COCO-trained detector run by ONNX Runtime: AI ▸
Detect Objects... (the AI Object Detection effect), Auto Reframe's detected-object subject, markers per
class. Runs on the model lane, reports `progress` and stops after `cancel`.

```json
{"id": 44, "cmd": "detect", "model": "yolov9-s", "input": "…dt-in-1.bin", "width": 1920, "height": 1080, "count": 8}
```

| Param | Meaning |
|---|---|
| `model` | `yolov9-s` (default), `yolov9-m`, `yolov9-c` (`DETECT_MODELS`). |
| `input`, `width`, `height`, `count` | The packed frames (1…256; default 1). |
| `confidence` | The lowest class score kept (0..1, default 0.25). |
| `iou` | Non-maximum suppression threshold (0..1, default 0.45). |
| `maxDetections` | Most boxes per frame, best first (default 100, at most 300). |
| `classes` | Only these COCO class indices (0 = person … 79); absent: all. |
| `half` | As for `segment` (only float32 is registered). |

```json
{"event": "done", "id": 44, "result": {"frames": [[{"class": 0, "score": 0.87, "bbox": [612.0, 230.5, 702.3, 590.0]}]], "model": "yolov9-s-fp32", "inputSize": 640, "provider": "cuda", "ms": 31.0, "runMs": 24.0}}
```

Processing: each frame is letterboxed into the 640 × 640 input as for `segment`, the border grey
(114/255, as YOLO was trained). The output (`1 × 84 × 8400`: per anchor the box centre, width and
height in input pixels, then 80 sigmoid class scores; no suppression inside the graph) is decoded
here: per anchor the best allowed class, scores under `confidence` dropped, boxes mapped back to
frame pixels and clamped; then greedy per-class non-maximum suppression (best first; a box
overlapping a kept box of its class by more than `iou` is dropped), at most `maxDetections`.

**Models** (files under `<frame weights>/detect/`): YOLOv9 S / M / C (COCO; the C model is the
large one), the authors' converted weights exported to ONNX by Mobilint:
`https://huggingface.co/mobilint/YOLOv9s` (`yolov9s.onnx`, 28.6 MB), `mobilint/YOLOv9m`
(`yolov9m.onnx`, 80.1 MB), `mobilint/YOLOv9c` (`yolov9c.onnx`, 101 MB). **GPL-3.0 weights**:
fine for personal use; not for redistribution with a closed product.

Errors (both): `missing_model`, `bad_request` (an unknown model, a size, count, confidence or class
out of range, a missing file name, a file of the wrong size), `oom`, `internal` without ONNX
Runtime.

### Audio references

Speech commands take audio by path: either a string, or an object
`{"path": …, "start": seconds, "end": seconds}` (either bound may be left out) for a part of the file.
The worker reads **WAV** (RIFF: PCM 8/16/24/32-bit, IEEE float 32/64, plain or
`WAVE_FORMAT_EXTENSIBLE`, any rate and channel count); other containers are refused with a
`bad_request` saying to convert first (the editor writes WAV for captions, takes and voice
references). Channels are averaged and the signal resampled to 16 kHz with a Kaiser-windowed sinc
(about 85 dB stop band, exact rational phase); a span is cut on the 16 kHz grid
(`round(t · 16000)`), identical to resampling the whole file and cutting afterwards. Integer PCM maps
to `sample / 2^(bits-1)`, as soundfile and torchaudio read it.

## Reserved commands

These names are part of protocol 1 so hosts and workers agree on them (`similarity`, `speakerEmbed`, `recognise`,
`transcribe`, `align`, `interp`, `upscale`, `restore`, `cuts`, `dedup`, `segment` and `detect`, `flow`, `separate` and `enhance`, documented above, are known to the worker); a worker that doesn't implement one yet answers `bad_request` ("… is not available in this worker version"). Their
parameters and replies are defined when they are implemented (until then
`effectcraft-ml-protocol` carries them as an untyped JSON object, `Params`). They run on the model
lane (one at a time), report `progress` and accept `cancel`.

| Command | Plan | Purpose |
|---|---|---|
| `moblur` | frame engine | Weighted sub-frame motion blur. Not needed so far: Pixel Motion Blur over AI frames asks `interp` for all of a pair's sub-frames in one request and weights them in the app. |

## The model registry

Every model the worker can run has an entry: `id`, `file` (relative to its folder, `/`-separated;
never absolute or with `..`), `sha256`, `size`, `licence`, `kind` (`safetensors` / `onnx` /
`torch_pickle` / `tokenizer` / `config`), optional `source` (a full `https://` URL, or a path relative to the weights mirror)
and `base` (`models` or `frameWeights`: which folder). Weights are never bundled or moved; a model is
present when a file of the registry's size is at its path. `frameWeights` entries are
looked up in `--frame-weights-dir` first, then in `<models dir>/frame-weights` (Hollistic's own
folder), and `download` writes them to the latter when the models folder is set: the frame weights
folder may belong to another program and is only read. An entry may also name its
file in PyTorch's hub cache (`torchHub`, e.g. `"model.pt"`): when the models folder doesn't have it,
a file of the registry's size at `$TORCH_HOME/hub/checkpoints/<torchHub>` (by default
`~/.cache/torch/hub/checkpoints`) is used in place, read-only, and `download` answers
`already: true` with that path once its SHA-256 matches. Built-in entries are compiled into the
worker; `--registry <file.json>` adds or replaces entries with a JSON array of the same objects:

```json
[{"id": "my-upscaler", "file": "upscale/my.onnx", "sha256": "…64 hex…", "size": 4824012, "licence": "CC-BY-4.0", "kind": "onnx", "base": "frameWeights"}]
```

## Arguments and environment

Each argument falls back to its variable (the host sets them from `runtime.json`); an argument wins.

| Argument | Variable | Meaning |
|---|---|---|
| `--models-dir <dir>` | `EFFECTCRAFT_MODELS_DIR` | Model weights (speech, and the default base). |
| `--frame-weights-dir <dir>` | `EFFECTCRAFT_FRAME_WEIGHTS_DIR` | Frame-engine ONNX weights. |
| `--ort-dir <dir>` | `EFFECTCRAFT_ORT_DIR` | The folder with `onnxruntime.dll` and its provider DLLs. Without it the worker runs and reports "ort unavailable". |
| `--weights-mirror <url>` | `EFFECTCRAFT_WEIGHTS_MIRROR` | URL prefix for relative download sources. |
| `--idle-secs <n>` | `EFFECTCRAFT_ML_IDLE_SECS` | Unload models after `n` idle seconds (0 = never; default 300). |
| `--registry <file>` | `EFFECTCRAFT_ML_REGISTRY` | Extra registry entries. |
| `--log <file>` / `--log -` | `EFFECTCRAFT_ML_LOG` | The log file, or stderr. |
| `--cpu` | `EFFECTCRAFT_ML_CPU=1` | Never use CUDA. A CUDA build delay-loads its CUDA DLLs (`cublas64_13.dll`, `curand64_10.dll`), so it starts without them. |
| `--cpu-reason <text>` | `EFFECTCRAFT_ML_CPU_REASON` | `--cpu`, and why: the host's reason (the CUDA DLLs are missing, or one didn't load), reported as `deviceError` and a failed kernel probe, so the status warns. Without it a CUDA build still checks its CUDA DLLs are on the loader's path before it opens the GPU. |
| `--vram-budget <x>` | `EFFECTCRAFT_VRAM_BUDGET` | The video memory the worker plans with: a fraction of the total (`0.85`, the default) or gigabytes (`12`). |
| `--costs <file>` / `--costs -` | `EFFECTCRAFT_ML_COSTS` | The measured cost table (**Admission and the cost table**); default `%LOCALAPPDATA%\Hollistic\ml-costs.json`; `-` keeps it for the process only. |
| `--verbose` | | Debug-level log. |
| `--help`, `--version` | | Print and exit 0. Bad arguments: a message on stderr, exit 2. |

The CUDA DLLs and ONNX Runtime's are found through `PATH` (the host prepends the runtime's CUDA
`bin` and ONNX Runtime folders for the worker only).

## Logging

`%LOCALAPPDATA%\Hollistic\logs\ml-worker.log`, one line per record
(`2026-10-10T12:34:56.789Z INFO  effectcraft_ml::device: Candle on cuda:…`), rotated at 5 MB to
`ml-worker.log.1`. Panics are logged. The worker's stderr carries only what native libraries print;
hosts should send it to a separate file (not `ml-worker.log`, which the worker writes itself).

## Example session

```text
→ (spawn) effectcraft-ml-worker --models-dir D:\models --ort-dir C:\…\runtime\ort
← {"event":"ready","pid":4242,"protocol":1}
→ {"id":1,"cmd":"hello"}
← {"event":"done","id":1,"result":{"protocol":1,"device":"cuda:NVIDIA GeForce RTX 5060 Ti",…}}
→ {"id":2,"cmd":"download","model":"whisper-large-v3-turbo"}
← {"event":"progress","id":2,"fraction":0.01,"message":"Downloading whisper-large-v3-turbo","bytes":16000000,"total":1617824864}
→ {"id":3,"cmd":"check"}
← {"event":"done","id":3,"result":{…}}
→ {"cmd":"cancel","job":2}
← {"event":"cancelled","id":2}
→ (stdin closes)
  (the worker exits with 0)
```

## `enhance` (speech enhancement)

Voice Isolation's Restore: Sidon (`sidon`, default) and
ClearVoice (`clearvoice`: MossFormer2_SE_48K denoiser and MossFormer2_SR_48K restorer), run by the
worker on ONNX Runtime. The networks are exports of the originals (`clearvoice-se`, `clearvoice-sr`, `sidon-fe`,
`sidon-dec` in the registry: installed by hand under `<models>\audio\clearvoice` and
`<models>\audio\sidon`, never downloaded; `check` lists them). The signal processing around them
(48 kHz resampling, the 50 Hz high-pass, filter banks, windowing, band substitution, the w2v-BERT
front end of Sidon) is Rust. Protocol 1 is unchanged (an added command; an older worker answers
`bad_request`).

```json
{"id": 4, "cmd": "enhance", "input": "C:\\Temp\\to-enhance.wav", "output": "C:\\Temp\\enhanced.wav", "engine": "clearvoice", "denoise": true, "restore": true}
{"event": "progress", "id": 4, "fraction": 0.25, "message": "Enhancing"}
{"event": "done", "id": 4, "result": {"output": "C:\\Temp\\enhanced.wav", "seconds": 12.0, "rate": 48000, "engine": "clearvoice", "stages": ["denoise", "restore"], "device": "cuda"}}
```

| Param | Meaning |
|---|---|
| `input` | A WAV file (any rate and channel count; the channels are averaged to mono). Under 0.25 s is a `bad_request`. |
| `output` | Where the result goes: float32 WAV, 48 kHz, mono. |
| `engine` | `sidon` (default) or `clearvoice`. |
| `denoise`, `restore` | ClearVoice stages (default true each; both off: the input comes back unchanged, at 48 kHz). Sidon ignores them. |
| `chunks` | Sidon only: `[from, to)`, chunks of the whole input's grid (`to` past the last chunk: to the end), one card's share of a run split across two; the output holds those chunks' samples as the whole run has them before its length is fixed (the reply's `nOut`). Absent: the whole input. |
| `chunk` | Sidon only: the grid's chunk length (samples at 16 kHz) that every share of a split uses; absent: the retry level's. |

A share's reply also carries `nOut` (the whole run's length in samples that the joined shares are cut or padded to) and `chunkCount` (its chunk count); both absent for a whole run.

Runs on the model lane, reports `progress` per 96 s Sidon chunk / per 4 s ClearVoice window and
accepts `cancel` (the running network call ends within about 2 s). Sidon's output is time-aligned with the
input (the network's decoder delay is removed) and exactly as long. Restore (ClearVoice's SR network) runs
with TF32 on the GPU, like the bridge's torch did; Sidon runs in full precision. `missing_model` names
the file to install. The first job's video-memory floor is about 2.1 GB (ClearVoice) or 9.3 GB (Sidon at
a 96 s chunk); the plan then uses the dip the first job measured. `preload` accepts `clearvoice-se` /
`clearvoice-sr` / `sidon-fe` / `sidon-dec` so the session is built before the job (ClearVoice's takes
12-14 s). Lost with the bridge: its `convert` command (the fallback decoder for CAF, W64, AU and other
formats libsndfile read).
