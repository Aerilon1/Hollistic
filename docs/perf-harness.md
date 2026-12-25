# The perf harness: what it sees and what it doesn't

`effectcraft-regress perf` (`crates/regress/src/perf.rs`) plays the real app headless
in an egui_kittest harness at a fake vsync, with a fake audio device. Its numbers compare runs
with each other (no millisecond targets). What it models, and the biases that stay:

- **The same in every run (comparisons hold, absolute UI times are off):**
  - The CPU path (`perf` without `--gpu`) drops texture uploads: the app uploads the viewer's
    texture on the UI thread, the harness doesn't, so its UI times leave that out.
  - kittest runs AccessKit every frame; the desktop app only with a screen reader on. The
    harness's UI times include it.
- **Modelled** (history lines carry `harness.version: 2`; `--compare` notes a change):
  - `--gpu` does eframe's per-frame `write_buffer` + `submit` after each step (`ui_submit_*`), so a
    UI-thread queue stall shows; `--no-submit` (or `EFFECTCRAFT_PERF_SUBMIT=0`) turns that
    off.
  - A silent preview's own wall clock counts its dropped frames and holds, as the audio clock does
    (`playback_stats::preview_clock`, shared with View ▸ Show Playback Stats).
  - A looping preview is counted per pass (`loop_passes`; the `loop-fx` workload).
  - The fake display's rate is `--display-hz` (60 by default); a UI hitch is a frame longer than
    its interval. The app measures its own display's interval from its frame pacing.
  - Paused events after each playback (`paused_*`: Resolution Full, Zoom In), `seq-4k`'s trim
    after the cache filled (`kept_after_edit_pct`), Adaptive's settle time (`adaptive_settle_ms`)
    and `seq-4k-full` (Adaptive on 4K).
- **Not modelled:** the fake device thread runs at normal priority (the app's cpal thread asks
  for TIME_CRITICAL, but cpal 0.16 passes it a thread ID for a handle, so it likely stays normal too);
  `device_missed_periods` and `device_late_max_ms` say when that made the harness's own silence.
- **One process runs the workloads in turn:** what one leaves running loads the next (audio-dyn
  after seq-4k). An A/B whose later workload moves: re-run that one alone with `--only`.
- **Reading `--compare`:** a side with one repetition has no spread, so its deltas are marked
  `~1 run` and never flagged: use `--runs 3` or more on both. Before / after a perf change, use
  `perf --ab OLD.exe NEW.exe --pairs 5` (old and new alternately; busy pairs left out).

## Export memory (`effectcraft-regress export-memory`)

The process's peak memory while the app exports with the editor's caches full.
The same headless app plays the perf harness's generated 1080p take (`--res 1440`: 2560 × 1440) in
an Edit-view sequence (`--fx`: under `fx-1080`'s looks; `--warp`: stabilized first by the clip
menu's one-click Stabilize, `track.warpStabilizer {"wait": true}`), leaves Cache Frames When Idle on at Full for `--idle` seconds
(default 30), then exports through the Render Queue in the background while the UI keeps stepping;
the memory-pressure watcher runs with the desktop host's reader. A sampler thread reads the working
set and private bytes every 25 ms; the report gives each phase's peak and the cache and frame
budgets before, during and after the export. `--lowend 16` runs it as the 6-core / 16 GB PC
(injected readings, as `perf --lowend`); `--gpu` uses the GPU compositor and also samples its device
memory (wgpu's allocator) and the part holding uploaded layer textures (CPU-rendered layers): close
Hollistic first, it shares the GPU. Media and scratch files go
under `--dir` (default: the temp folder), never into the regression store.

```sh
cargo run -p effectcraft-regress --profile gate -- export-memory --lowend 16 [--gpu] [--fx --export-seconds 6]
cargo run -p effectcraft-regress --profile gate -- export-memory --gpu --res 1440 [--warp]
```

With `--gpu` the report also gives the compositor's uploads and readbacks in each phase and the
export's notes (which compositor rendered it). Two things to know when reading them: Cache Frames
When Idle stays on during the export, so the viewer's idle caching adds its own uploads and
readbacks to the export phase (`--idle 0` leaves it off), and the export picks the GPU or the CPU
by timing its first frames (`EFFECTCRAFT_RQ_RENDERER=gpu` or `cpu` fixes it for a comparison).

The idle fill varies from run to run (and the pressure level with the machine's load: it is in the
report), so compare runs made back to back, old and new build alternately.
