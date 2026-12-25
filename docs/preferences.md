# Settings, keyboard shortcuts, auto-save and crash recovery

## Settings (Preferences)

Hollistic ▸ Settings (macOS) or Edit ▸ Preferences (Windows/Linux), one row per page (`Cmd+Alt+;` opens General). The dialog has
these pages: General, Startup & Repair, Project, Editing, Previews, Appearance, Grids & Guides,
Type, Import, Export, Audio, Disk, Memory & CPU, 3D and Expressions, with OK, Cancel, Previous and
Next. Some settings have no row on the dialog (see
[Settings taken off the dialog](#settings-taken-off-the-dialog)). Older page names still open the right page
(`prefs.open {"page": "Auto-Save"}` opens Project, `Media & Disk Cache` opens Disk, `Memory &
Performance` opens Memory & CPU).

The model is `effectcraft_engine::prefs::Prefs`: serde, versioned (`version`), addressed by dotted
keys (`general.undoLevels`, `autoSave.intervalMinutes`, `labels.3.name`). It is stored as
`prefs.json` through the session's `ConfigStore` (the desktop app uses the platform config
directory: `~/Library/Application Support/Hollistic` on macOS, `%APPDATA%\Hollistic` on
Windows, `$XDG_CONFIG_HOME/Hollistic` on Linux (an `effectcraft` folder is used when it exists
and that one doesn't), or `HollisticData` beside the executable when a
`portable.txt` sits there, as in the Windows portable zip; the web app keeps it in browser storage: the
Origin Private File System, or IndexedDB where OPFS can't write, see [web.md](web.md)). Loading migrates older layouts, keeps unknown keys (from newer versions) and
falls back to defaults for values that don't parse.

Commands (CLI, MCP, control channel):

| Command | Parameters |
|---|---|
| `prefs.get` | `{key?}` (omit for everything) |
| `prefs.set` | `{key, value}` or `{values: {key: value}}` |
| `prefs.reset` | `{page?}` (omit for everything) |
| `prefs.open` | `{page?}` opens the Settings dialog |
| `prefs.pages` | the page schema: every row, its key, type, range and whether it is wired |

### Settings that change behaviour

- `general.undoLevels`: Levels of Undo
- `general.recentItems`: Recent Projects Shown
- `general.showToolTips`: Show Tool Tips
- `general.viewerWheelScrubbing`: Scrub Composition Frames with Mouse Wheel (off by default). On: an unmodified mouse wheel over the Composition viewer steps frames, and the smoothed tail of that notch does not zoom or pan. Ctrl/Cmd+wheel and a trackpad still zoom and pan.
- `general.createLayersAtCompStart`: Create Layers at Composition Start Time
- `general.fitNewLayersToWorkArea`: Fit New Layers to Work Area (off by default). On: new text, solid, shape, null and adjustment layers start at the work area start and end at its end, ahead of Create Layers at Composition Start Time. Footage and compositions keep their own length.
- `startup.showHomeOnLaunch`: Show Home Screen When Launching
- `startup.offerCrashRecovery`: Offer to Open the Latest Auto-Save After a Crash
- `startup.windowGraphics`: Window Graphics (`auto` / `gl`), what the desktop window draws with from the next launch. `auto` lets the platform pick (DirectX 12, Vulkan or Metal); `gl` uses OpenGL, with CPU compositing, for graphics drivers that crash with the others. A launch leaves a `launch-pending` marker in the settings folder until its window has been drawing for a few seconds (or the app quits normally before that); a launch that stops earlier (a graphics driver crashing as the window opens or as its surface is re-created) leaves the marker behind, and the next launch switches to `gl` and says so (not on macOS, which has no OpenGL backend). `WGPU_BACKEND` overrides both.
- `project.useTemplate`: New Project Loads Template
- `project.templatePath`: Template Project
- `project.compactProjectFiles`: Save Compact Project Files (default off). Off: File ▸ Save writes `.ecproj` files as indented JSON, one value per line, easy to read and diff in version control. On: compact JSON on one line, smaller and faster to save and open. Either opens the same; auto-saves, XML copies and template packages are not affected.
- `autoSave.enabled`: Automatically Save Projects
- `autoSave.intervalMinutes`: Save Every
- `autoSave.maxVersions`: Maximum Project Versions
- `autoSave.location`: Auto-Save Location
- `autoSave.folder`: Custom Location
- `autoSave.saveOnRenderStart`: Save When Starting Render Queue
- `previews.adaptiveResolutionLimit`: Adaptive Resolution Limit (the lowest resolution Fast Previews ▸
  Adaptive Resolution drops to while you drag, and the lowest a playing preview steps down to)
- `previews.adaptivePlayback`: Lower Resolution When Playback Can't Keep Up. Off by default (without it a first play renders
  at the viewer's resolution at the rate frames arrive, and a looping preview plays its later loops
  from the cache in real time, as in After Effects; with it the play stays lowered). A
  preview at Resolution Auto that plays under 80 % of its frame rate (frames render slower than
  that, so it plays them at the rate they arrive rather than freezing between them) steps
  down a resolution (half the scale after two seconds, a quarter two seconds later if still slow,
  no lower than the Adaptive Resolution Limit) for the rest of that play; stopping goes back to the viewer's resolution, and Cache
  Frames When Idle fills it in. An explicit Resolution (the comp's or the Preview panel's) is
  kept as set
- `previews.cacheFramesWhenIdle`: Cache Frames When Idle (View ▸ Preview ▸ Cache Frames When Idle): after a second
  without input or edits, the viewer renders the range into the RAM preview in the
  background, from the current time on, until it is cached or the budget is full. On by default,
  as in After Effects, so the first playback of a comp left alone for a second is already cached.
  Hollistic keeps it light on small PCs: the 3 seconds after the current time (what a Play starts
  with) cache at full pace; after them, on 12 threads or fewer it renders one frame at a time
  and keeps the CPU busy at most 25 % of the time (60 % up to 16 threads); it waits while an
  export runs, while the PC is on battery and while memory is low ("Low memory: preview caching
  paused"); and on 16 GB of RAM or less it skips the Full-resolution pre-render for export
  (`previews.prerenderFullForExport`)
- `previews.proxyPrerenderResolution`: Proxy Pre-render Resolution
- `previews.fastPreviews`: Fast Previews (Draft 3D, Faster Effects)
- `appearance.appearanceMode`: Appearance Mode (`auto` / `dark` / `light`). `auto` (Sync with System) follows the operating system's light or dark appearance while the app runs: on Linux the desktop app reads the XDG desktop portal (`org.freedesktop.appearance` `color-scheme`) once and then listens for its `SettingChanged` signal on a worker thread, repainting only when the value changes (nothing polls); `gsettings` runs at most once at start-up, by absolute path, when the portal gives no answer. Elsewhere it uses what the window system reports. With no answer it shows the dark theme. New installs stay `dark`; Sync with System is opt-in. The Tools bar's appearance button (a monitor, sun or moon) cycles Sync with System, Light and Dark (`view.theme.toggle`, Next Appearance Mode).
- `appearance.darkTheme`: Dark Theme (`dark` / `darker`), shown in dark appearance
- `appearance.lightTheme`: Light Theme (`light`), shown in light appearance. Settings ▸ Appearance shows the mode above a light and a dark theme card, each with a preview of the Hollistic window in that theme.
- `appearance.favoriteThemes`: a list of unique theme ids (`dark`, `darker`, `light`), empty by default. Hover a theme row to star it; saved favorites keep an accent-colored star. Right-click the appearance button for Appearance Settings and favorites grouped light first, then dark. Selecting a favorite fixes its appearance family and preserves the opposite family choice; left-click still cycles modes. Settings OK saves favorites and Cancel restores them. Unknown or duplicate ids are rejected by `prefs.set` and removed when loading old settings.
- `appearance.theme`: a single theme, read from settings files and set by automation. A saved file with only `theme` loads as a fixed Dark or Light mode showing it; setting it (`prefs.set`, `ui.set {"theme": …}`, `view.theme.dark|darker|light`) selects that theme and fixes the mode to its family. While the mode is Dark or Light it mirrors the theme in use.
- `appearance.brightness`: Brightness
- `appearance.uiScale`: UI Scale, the size of the whole interface (any whole percentage from
  75 to 200, on top of the display's own scaling), dragged or typed; it applies as soon as it is
  dragged or entered
- `grids.actionSafe`: Action-safe
- `grids.titleSafe`: Title-safe
- `import.stillFootage`: Still Footage
- `import.stillSeconds`: Still Duration
- `audio.outputDevice`: Default Output (device list from the desktop host)
- `audio.outputLeft`: Left (Audio Output Mapping)
- `audio.outputRight`: Right (Audio Output Mapping)
- `memory.layerCacheMb`: Layer Cache (in the browser at most 512 MB, see [web.md](web.md))
- `memory.mediaCacheMb`: Footage Frame Cache (in the browser at most 256 MB)
- `memory.previewCacheMb`: Preview (RAM) Cache. Left at their defaults (1024, 1024 and 3072
  MB), the three cache sizes follow the PC, the RAM preview least (on 16 GB: preview 2.5 GB,
  layer and footage 0.57 GB each; the full sizes from 28 GB up); a size you set is kept. Under Automatic the
  frames rendering at once get what is left of 30 % of the RAM, so caches and frames together stay
  near 5 GB on a 16 GB PC. The memory-pressure watcher (desktop, once a second) holds new frames
  and idle caching back while memory is low (what is cached stays, so a playing preview keeps its
  frames), lowers the caches to a quarter when it is critical (least recently used first, never
  the frames a playing preview shows next) and then auto-saves unsaved work at once; a project that is closed or replaced lets go of its decoded media, RAM preview and GPU caches.
  When Hollistic's own memory passes its allowance (30 % of the RAM plus 1 GB) the caches are
  trimmed quietly for at least 30 s, and a shortage it caused itself shows no notice and forces
  no auto-save. The decoders' own frame caches count against the footage cache, and below 28 GB
  of RAM the GPU's uploaded footage and viewer frames are capped at 1/32 of the RAM each.
  `ui.inspect`'s `memory` reports what each cache holds
- `memory.gpuFramesInFlight`: GPU Frames Rendered at Once (`auto`, `1`, `2`, `3`): how many
  frames the Render Queue renders on the GPU at once. Auto measures the GPU memory after the
  job's first GPU frame and fits up to 3 frames into the GPU memory cap (by default a
  conservative 3 GiB on a discrete card, less when its memory is known, 2 GiB on an integrated
  one; `EFFECTCRAFT_GPU_MEMCAP_MB` sets it), keeping room for the upload cache to fill. It
  renders one frame at a time where the memory can't be measured (Metal, WebGPU, GL, or the
  cap turned off) and once frames have had to wait for memory. The render log names the count.
  `EFFECTCRAFT_GPU_INFLIGHT` overrides it. CPU renders have no such setting. A job on GPU
  Acceleration that renders on the CPU (it measured the CPU faster, or the GPU stopped) fits
  its CPU frames in flight into half the memory the system has free, at the size a GPU frame
  measured, from 1 to one per thread; the app log names the count. Other CPU renders (Software
  Rendering projects) keep one frame per thread in flight, so their memory grows with the core
  count. Set `EFFECTCRAFT_CPU_INFLIGHT` to a whole number of frames (at least 1) to cap the
  frames in flight of every Render Queue render and export, `effectcraft-cli render` included; previews don't read it. One
  exception: while a job on GPU Acceleration times both compositors on its first frames, it
  renders them under the cap but keeps them all (up to 12) until it has chosen. That timing
  picks the compositor that a job of 12 frames or more renders every frame on (the render log
  names it and why). `EFFECTCRAFT_RQ_RENDERER` set to `gpu` or `cpu` skips it and renders on
  that compositor; `auto` (the default) measures. A queue item's later output modules reuse its
  first one's choice, and Software Rendering projects always render on the CPU.
- `startup.showHomeOnOpenProject`: the Home screen comes up after File ▸ Open Project... / Open Recent
- `previews.zoomQuality`: Faster = nearest-neighbour viewer scaling, More Accurate = averaged
  (bilinear, mipmapped) when the frame is shown below 100 %; magnified frames show their pixels as
  blocks in both modes, and the frame sits on the physical pixel grid, so 100 % is exact
- `previews.displayProfile`: the monitor's colour space for Use Display Color Management (`view.displayColorManagement`, not in the menus)
- `appearance.useGradients`: soft gradient on panel tab strips
- `type.textEngine`: South Asian and Middle Eastern shows the paragraph direction and the
  World-Ready composers in the Paragraph panel
- `type.fontPreview`: a "Sample" preview in each font of the Character panel's font menu
- `type.recentFonts`: how many recently used fonts head the font menu
- `type.fontNamesInEnglish`: off, fonts with a native-language family name show it
- `import.reportMissingFrames`: gaps in an image sequence's numbering are reported on import
  (the sequence holds the previous frame there; see [footage.md](footage.md))
- `import.autoReloadFootage`: Automatically Reload Footage, `off`, `nonSequence` (the default, as
  in After Effects) or `all` (image sequences too). Every two seconds while its window is in
  front (every ten seconds while another app has the front), and as soon as the window comes back
  to the front, the desktop app compares each footage file's size and modification time with what
  they were, on a worker thread that only wakes the interface when something changed, and reloads
  what another app saved: a
  Photoshop file edited in another program shows its new pixels without File ▸ Reload
  Media. It is not an undo step and doesn't modify the project; a layer item stays on its layer
  (found again by name), and a file that can't be read yet (still being written) is tried again once it changes again.
  `footage.reloadChanged` runs the same check once (CLI, agents)
- `import.hardwareDecoder` (Import ▸ Hardware Decoding): `auto` (the default:
  NVIDIA NVDEC when it takes the stream, then Windows Media Foundation on any GPU, then the
  built-in software decoders), `nvidia`, `windows` or `off`, for footage opened from then on. The older
  `import.hardwareDecode` switch follows it (false exactly when it is `off`); setting the switch
  alone still works (off: `off`, on: `auto`), and a settings file that holds only the switch
  is read the same way
- `import.unlabeledAlpha`: alpha of TGA / TIFF / movie footage (Ask opens File ▸ Clip Properties ▸ Edit Clip Properties...;
  Guess takes premultiplied for movies, straight for stills)
- `import.dragImportAs`: layered files dropped on the window import as footage or a comp
- `import.openTrimWindow` (`off` / `longer` / `always`) and `import.trimLongerThan` (seconds): open
  the trim window after importing video
- `import.proxiesOnImport`, `import.proxySize` (`auto` / `half` / `quarter`): make proxies for heavy
  clips on import (4K, 10-bit HEVC, variable frame rate)
- `export.defaultOutputFolder`: where relative Render Queue outputs go
- `export.appendBitsToName`: `Comp 1.png` → `Comp 1_16bpc.png`
- `audio.previewSampleRate`: the rate previews are mixed at (and the device is opened at, when
  it supports it)
- `disk.diskCacheEnabled`, `disk.diskCacheMaxGb`, `disk.diskCacheFolder`: the persistent disk
  cache of processed layers and frames (in the browser: frames in the Origin Private File System,
  at most half the origin's quota; the folder setting does not apply there). On the desktop the
  cache never fills its disk: it leaves 5% of the disk free, at least 2 GB and at most 10 GB, and
  is smaller than `disk.diskCacheMaxGb` when free space requires it. Left at its 30 GB default,
  the size is a tenth of the space the cache could use (free space plus its own files), at least
  1 GB. A portable copy keeps its caches in `HollisticData/Cache` beside the program, so two
  copies never share or purge each other's caches. The Disk page shows the limit
  in effect in MB under Maximum Disk Cache Size, with a note naming the space kept free when free
  disk space lowers it (with less than 64 MB of room nothing is written, and frames and layers
  are not compressed for it). The Disk page also
  shows **Browser Storage** in the web app: usage and quota, persistent storage, Clear buttons
  (`storage.info` / `storage.persist` / `storage.clear`, see [web.md](web.md))
- `disk.mediaCacheFolder`: audio waveform summaries kept between sessions (`Peaks/`)
- `disk.conformedMediaFolder`: decoded (conformed) footage audio, written once per file and
  sample rate and read back instead of decoding again
- `memory.ramReservedGb`: the cache budgets together leave this much physical memory free
- `memory.reduceCacheWhenLow`: cache budgets halve while the system is low on memory (checked
  every 30 s by the desktop app, on a background thread)
- `hardware.preset` (Memory & CPU ▸ Hardware Allowance): `automatic` (default),
  `small`, `medium`, `large` or `custom`: how much of this machine Hollistic and its AI models may
  use. Automatic is the normal sizing (the ML worker sizes itself from the CUDA card or
  system RAM, using its memory profile; nothing is capped or paced). Small / Medium / Large take
  40 / 60 / 80 % of the RAM (the OS always keeps 4 GB), 50 / 75 % of the card's memory (Large: no
  VRAM limit, the AI models and the editor size themselves as under Automatic, so Large never gives
  the AI less), GPU 50 / 80 / 100 % and CPU 50 / 75 / 100 % (100 %: no limit, the thread counts
  stay Automatic's). `hardware.ramGb`, `hardware.vramGb`,
  `hardware.gpuPercent`, `hardware.cpuPercent` are Custom's values (clamped to the machine: RAM ≤
  total − 2 GB, VRAM ≤ the card, 10-100 %; a VRAM of 0 or the whole card is no VRAM limit);
  choosing Custom starts from the previous preset's (values set in the same `prefs.set` stay).
  What each limit does: the three RAM caches together take at most 60 % of the RAM (their
  configured budgets are never rewritten) and a worker without CUDA plans with what the caches and
  the app leave; the editor's GPU budgets fit a quarter of the VRAM and the AI models get the rest
  (only ever less than they would take); GPU % is a duty cycle (the ML worker and the editor's
  background work, Cache Frames When Idle, rest between steps so their
  busy share stays near it); CPU % sizes the preview render threads (live) and the ML worker's CPU
  threads (new model sessions at once, its thread pools from its next start). `hardware.info`
  reports the detected hardware and the resolved values; Help ▸ AI Add-ons... ▸ Details for experts ▸ Memory names the
  allowance. The retired `memory.aiMemory` is read once: Conservative / Generous become
  Custom once the card's size is known, with a VRAM allowance that leaves the AI models 75 % /
  125 % of Automatic's AI budget besides the editor's share (Generous reaches the card: no limit,
  since the allowance only ever lowers the AI's budget)
- `threeD.showReferenceAxes`: world X/Y/Z axes in the viewer corner of comps with 3D layers
- `threeD.extendedViewer`: 3D layers reaching beyond the comp frame are outlined on the
  pasteboard
- `threeD.realtimeShadows`: draft (Fast Previews) renders keep 3D shadows
- `scripting.editorFontSize`, `scripting.syntaxHighlighting`, `scripting.lineNumbers`,
  `scripting.autoComplete` (Tab accepts), `scripting.bracketMatching`, `scripting.wordWrap`
  (Settings ▸ Expressions): the expression editor
- `scripting.errorBanner`: a banner along the bottom of the viewer names the first
  failing expression (click: reveal it)
- `editing.*` (Settings ▸ Editing): the tracks, ripple mode, auto-crossfade and transition length and
  curve a new sequence starts with (`sequence.new`, `project.setup`, `sequence.fromFootage`,
  `sequence.convert`), the length of a still, solid or title clip (`editing.stillS`; 0 follows
  `import.stillSeconds`), whether New Project opens Project Setup, and Frame Mix for a clip of
  another frame rate

### Settings taken off the dialog

These settings have no row on the Settings dialog, which also has no Composition, Labels, Video,
Roto Brush or Face Tracking page (`RETIRED` in `crates/engine/src/settings/prefs/dialog.rs`). They are
still settings: a settings file that holds one loads it, `prefs.get`, `prefs.set` (with the range
the dialog gave it) and `prefs.reset` still reach it, and where the engine reads one it uses the
stored value, or the default.

- `general.pathPointSize`: Path Point and Handle Size
- `general.switchesAffectNestedComps`: a precomp layer's Quality (Draft / Wireframe) and Motion
  Blur switches limit the layers of the nested comp (viewer, Render Queue, `render`)
- `general.defaultSpatialLinear`: Default Spatial Interpolation to Linear
- `general.preserveConstantVertexCount`: adding or deleting mask / shape path vertices at one
  keyframe does the same on every other keyframe (added vertices split the matching segment)
- `general.syncTimeRelatedItems`: moving the current time moves it in the comps nested in this
  one and in the comps that nest it (through the precomp layers' timing)
- `general.expressionPickWhipCompact`: off, the pick whip writes match names
  (`thisComp.layer("A")("transform")("opacity")`)
- `general.createSplitLayersAbove`: where Split Layer (`edit.splitLayer`) puts the new layer (on by default,
  as in After Effects)
- `composition.motionPath`, `composition.motionPathSeconds`, `composition.motionPathKeyframes`:
  how much of a position motion path the viewer draws (all, none, N seconds or N keyframes
  around the current time)
- `composition.showRenderingProgress`: Show Rendering Progress in Info Panel
- `previews.showInternalWireframes`: outlines of the layers inside a selected collapsed precomp
- `appearance.useLabelColorForHandles`: Use Label Color for Layer Handles and Paths
- `appearance.useLabelColorForTabs`: Composition / Timeline tabs show the comp's label colour,
  Effect Controls / Properties the layer's
- `appearance.cycleMaskColors`: new masks cycle through the mask colours (off: all the first)
- `appearance.inWindowMenuBarMac`: on macOS, draw the menu bar inside the window instead of the
  native menu bar
- `grids.gridColor`, `grids.gridSpacing`, `grids.gridSubdivisions`, `grids.guideColor`: the
  grid's and guides' colour, spacing and subdivisions; `grids.gridStyle`, `grids.guideStyle`:
  lines, dashed lines or dots (grid, proportional grid, guides); `grids.proportionalHorizontal` /
  `grids.proportionalVertical`: the proportional grid's divisions
- `import.sequenceFps`: the frame rate an imported image sequence gets
- `export.segmentSequences`, `export.segmentSequenceFiles`: sequences split into numbered
  folders of N files; `export.segmentMovies`, `export.segmentMovieMb`: movies split into
  numbered files of about N MB (cut at the frame count the output's data rate gives)
- `video.enableOutput`, `video.device`, `video.outputDuringPlayback`, `video.mirrorOnMonitor`,
  `video.disableWhenBackground`: Video Preview, a second window (or full screen on the display
  it is on) showing the composition frame
- `threeD.defaultRenderer`: the 3D renderer of a new composition (`classic`, the default, or
  `advanced`)
- `scripting.allowScriptsWriteFiles`: the scripting file / network gate (and `File.execute()`)
- `scripting.warnExecutingFiles`: `File.execute()` asks before opening a file
- `labels.N.name` / `labels.N.color`: the 16 label names and colours, used by the Label menu,
  the project panel, render queue and viewer handles
- `roto.model`: the segmentation model Roto Brush 2.0 / 3.0 use, `classical` (built in) or an
  installed model (`roto.models` / `roto.model.*`); weights live in the `models` folder next to
  the settings, each with a `.NOTICE.txt` naming its authors and licence
- `face.model`: the model face tracking uses, `auto` (the default: the installed face finder,
  else the classic one), `classical` or an installed model (`face.models` / `face.model.*`)

Three of them never changed anything: `general.useSystemColorPicker` (Hollistic has one colour
picker on every platform), `composition.hardwareAcceleratePanels` (the panels are always drawn by
the GPU) and `scripting.enableJsDebugger` (the JavaScript engine has no step debugger; script
errors report their file and line). `prefs.pages` lists no `"live": false` row.

Effect Controls uses compact, fixed 20 pt parameter rows, as After Effects does: each group level is indented beneath its effect, sibling names and values align, and a gap separates effects. The Edit timeline's keyframe lane uses fixed 18 pt rows. Both follow the whole-interface UI Scale.

## Keyboard shortcuts

Edit ▸ Keyboard Shortcuts (`Cmd+Alt+'`) opens the shortcut editor: an on-screen keyboard showing
which keys are assigned for the held modifiers (purple: application-wide, green: panel-specific,
both: split), modifier toggles, a searchable list of every command (all engine commands, menu
entries with bound parameters, the installed scripts and the frontend's tool / panel
commands), and a preset menu.

- **Presets.** "Hollistic Default" is After Effects' default layout. "Premiere Pro style" and
  "Filmora style" are built-in layouts that differ from it in the keys those programs' users expect.
  The built-in layouts are read-only; editing one creates a "Custom" copy. Custom presets store
  only their differences and can be duplicated, renamed, deleted, exported and imported (JSON). The
  active preset is what the menus show and what the shortcut dispatcher runs.
- **Assigning.** Select a command, then press keys in the shortcut field (or type them), or
  click a key on the keyboard with the modifiers toggled. Conflicts with other commands in an
  overlapping scope are listed before you assign.
- **Scope.** A shortcut belongs to the application, to a panel (Project, Timeline, Composition,
  Render Queue…) or to a context (editing text, a paint tool or a camera tool active, a mask
  selected). One chord can be bound once per scope, and the narrowest active scope runs it: an
  active context, then the panel with the keyboard, then the application. The Timeline and the
  viewer share their shortcuts. The Edit timeline's own keys are the Edit Timeline
  scope (`crates/engine/src/shortcuts_edit.rs`): they apply while the Timeline or a viewer has the
  keyboard in a sequence. A context's shortcuts work only while it is active;
  a panel's shortcut that nothing nearer claims still works from the other panels.
- **Conflicts.** Two commands of one scope on one chord are a conflict (`shortcuts.conflicts`
  lists them; the default preset has none). The same chord in two scopes is an override: both
  keep working, and `shortcuts.set` reports it with `overrides: true`.

Commands: `shortcuts.list {query?, keys?, assigned?}`, `shortcuts.set {command, params?, keys}`,
`shortcuts.reset {command?}`, `shortcuts.preset {op: select|new|duplicate|delete|rename, name?,
from?, newName?}`, `shortcuts.export {preset?, path?}`, `shortcuts.import {path? | preset?}`,
`shortcuts.conflicts`.

## Auto-save and crash recovery

- Every *n* minutes (Settings ▸ Project ▸ Auto-Save) a project with unsaved changes is written
  to an `Hollistic Auto-Save` folder next to it (or the custom folder) as
  `<name> auto-save N.ecproj`. Slots rotate through 1…maximum versions, overwriting the oldest.
  Untitled projects go to the custom folder, or to `Hollistic Auto-Save` in the config directory.
- Every project and auto-save write is atomic: a temporary file is written and flushed, then
  renamed over the target, so a crash mid-write leaves the previous file intact.
- While the app runs, `session.lock` in the config directory records the open project and its
  latest auto-save. A clean quit removes it. If it is still there at the next launch, the app
  offers to open the latest auto-save (Settings ▸ Startup & Repair can turn this off).
- File ▸ Open Recent lists recent projects (stored in the settings), File ▸ Revert reloads the
  saved project, File ▸ Increment and Save saves `Intro.ecproj` as `Intro 2.ecproj`.

Headless MCP clients can opt in with `effectcraft-cli mcp --autosave`. Unlike the desktop's
interval, this writes changed dirty projects before sending each tool reply, with separate
version slots per server under `Hollistic Auto-Save/MCP/` (or the custom folder's `MCP/`).
It reads settings without sharing the desktop's writable settings store or `session.lock`.
See [headless recovery](automation.md#keeping-headless-work-across-restarts) for how to reopen a
checkpoint after a client restart.

Commands: `file.autoSave` (now), `file.recoveryInfo`, `file.openRecent {index? | path?}`,
`file.clearRecent`, `file.revert`, `file.incrementAndSave`.

## Logs

The desktop app writes its log records to standard error and to `Logs/effectcraft.log` in the
config directory. Each launch moves the previous log to `effectcraft.1.log` (and that one to
`effectcraft.2.log`), so the log of a run that crashed survives the next start; a log stops
growing at 16 MiB. A launch from the Dock, the Start menu or a launcher has no terminal, so
attach these files to a bug report. Help ▸ Reveal Logging File shows this run's log (or Help ▸
Enable Logging's `Hollistic Log.txt` while that is on, which keeps every Hollistic record
across launches).

By default the log has `info` records from Hollistic and warnings and errors from everything
else. `RUST_LOG` replaces that with env_logger-style directives: `debug`,
`warn,effectcraft_render=trace`, `wgpu_core=info`. The control-channel token is never logged.
