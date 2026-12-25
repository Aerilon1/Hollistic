# Control protocol

The desktop app exposes a control channel for agents, tests and the MCP bridge:

```sh
effectcraft --control 9877        # or EFFECTCRAFT_CONTROL_PORT=9877
```

The port must be a number from 1 to 65535, and `--control` overrides the variable. A bad port or an
unknown option prints an error and the app exits with status 1 before it opens a window.

An app started with a control port is meant to be driven by an agent, so a normal launch does not
wait for a person: the window opens without taking keyboard focus, and the app skips crash recovery
and the Home screen (unless `--home` is given). One exception: when the window cannot start at
all, the app writes the error to standard error and the session log and then shows it in a message
box, and it exits only after someone closes that box.

- **Transport:** TCP on `127.0.0.1` only, one JSON object per line in each direction. Connections are
  persistent; requests on one connection are answered in order.
- **Request:** `{"id": 1, "method": "engine.execute", "params": {...}}` (`id` is echoed back, `params`
  defaults to `{}`).
- **Reply:** `{"id": 1, "ok": true, "result": ...}` or `{"id": 1, "ok": false, "error": "message"}`.
- Requests run on the UI thread between frames. Input methods (`ui.click`, `ui.key` and similar)
  reply after the synthetic input has been processed. Methods that need an element that isn't drawn
  yet are retried for a few frames. A request times out after 60 s, except an `engine.execute` that
  waits for a job (`wait: true`, or `renderQueue.render`, which waits by default): it replies when
  the job ends. A job that runs in the background (captions, a render, a Warp Stabilizer analysis…) doesn't hold
  up the UI or other requests meanwhile; `jobs.cancel` (from another connection) or the Progress
  panel stops it, and the waiting request then answers as the stopped job ends (a task's error
  `cancelled`, a render's items marked stopped).
- **Only requests are read:** every line must be a JSON object with a string `method` (blank lines are
  skipped). Anything else (text that isn't JSON, a JSON array or number, an object without `method`,
  invalid UTF-8, a line longer than 4 MiB) gets one error reply ending in "closing the connection", and
  the server closes the connection, so nothing sent after it runs. An HTTP request (for example a web
  page's cross-origin `fetch` to `127.0.0.1:<port>`) therefore can't smuggle a command in its body: its
  request line is rejected first. At most 16 connections are served at once; further ones get an error
  line and are closed. The port has no authentication, so only enable it while you use it.

Quick test:

```sh
printf '{"id":1,"method":"engine.execute","params":{"command":"comp.new","params":{"name":"A"}}}\n' | nc 127.0.0.1 9877
```

## Engine

| Method | Params | Result |
|---|---|---|
| `engine.execute` | `{command, params?}` | The command's result. Every engine command (`effectcraft-cli commands`) runs exactly as it does headless, so it never opens a dialog: `comp.new {}` creates a default comp. UI-only ids (`tool.*`, `view.*`, `window.*`, `playback.*`, `timeline.*`, `app.*`) fall through to the menu dispatcher. Unknown top-level params are rejected, and the error lists the accepted keys. |
| `ui.menu.invoke` | `{id, params?}` | Like a menu click: commands with empty params may open their dialog (New Timeline, Clip Settings, file pickers). |
| Copy a Media Browser source path | `ui.menu.invoke {id: "mediaBrowser.copySourcePath", params: {path}}` | Copies the exact non-empty path string to the clipboard and returns `{path}`. Supports file/folder paths and virtual source identifiers. Missing, empty or non-string paths return an error. |
| UI commands (via either) | | `timeline.reveal.<kind>` / `timeline.revealAdd.<kind>` (open the selected clips' keyframe lanes at those settings: the property shortcuts and Shift+shortcut: position, scale, rotation, opacity, anchor, effects, masks, feather, levels, animated, and the double-press sets maskPath, maskOpacity, timeRemap, expressions, material, paint, selected, missingEffects, waveform), `timeline.keyAt.<anchor\|position\|scale\|rotation\|opacity>` (Alt+Shift+A/P/S/R/T: key the clip and open its lane), `timeline.graphEditor` (Shift+F3: Curves), `window.workspace {name}` (Editing, Effects, Text, Color, Minimal, or a saved workspace; a name this version no longer has opens Editing's layout). |
| `engine.commands` | `{filter?, enabledOnly?}` | `[{id, label, menu, shortcut, params, enabled, why}]` |
| `ui.menu.list` | `{}` | The menu tree with enablement. |
| `render.frame` | `{comp?, time?, max_side?, path?, base64?, write?}` | Renders a comp frame through the session, independent of the viewer zoom or resolution. `comp` is an id or name (default: the active comp), `time` is in comp seconds (default: the CTI), `max_side` caps the longest side (0 = full size; a fraction is rounded; a negative, non-numeric or non-finite `max_side` or `time` is an error). A frame too big for the machine's memory (more than about a quarter of its RAM while rendering, such as a 30000 × 30000 comp at full size) is an error naming its size; ask for a smaller `max_side`. Writes a PNG to `path` (default: a temp file) and returns `{comp, time, width, height, path}`. With `base64: true` it returns `{…, png: "<base64>"}` and writes no file unless `write: true` also requests a guarded write in the same app operation. |

Useful query commands for `engine.execute` (they aren't journaled or undoable): `project.summary`,
`comp.info {comp?}`, `layer.tree {layer, comp?, depth?, time?}` (every node has a `path`),
`prop.get {layer, path, comp?, time?}` (a popup (enum) property also lists its `options`, `[{value, label}]`, as `layer.tree` does), `editor.state`, `command.list {filter?, enabledOnly?, schemas?}`,
`command.describe {command}` (params doc and JSON Schema), `app.capabilities` (version, counts,
export formats, parity summary), `jobs.list` (Progress panel jobs, e.g. the background
`footage.check` after File ▸ Open Project...).

Every engine command is reachable through `engine.execute`, and every interactive widget of every
panel registers an element id; both are enforced by `crates/ui-egui/tests/it/ui_agent_audit.rs`.

### Waiting for a render

On native desktop builds, `engine.execute` with `renderQueue.render` and `wait: true`
(the default) keeps the window responsive while its reply waits for the render worker.
`script.run` invoked through the control channel also yields the window while
`app.project.renderQueue.render()` waits. JavaScript resumes after completion or cancellation;
the original request receives its result and accumulated output only after the continuation
finishes or shows a modal dialog. Several renders in one script keep the same request pending.
Headless scripts retain their synchronous behavior.

While a script waits for rendering, the window shows progress and a **Stop Render** button
(`scriptRender.stop`). Other editing and script callbacks pause so they cannot enter the
suspended script's undo group. `ui.inspect`, `ui.elements`, command/menu listings, resize,
focus, and the engine commands `renderQueue.list`, `renderQueue.stop`, `editor.state`,
`app.capabilities`, `command.list`, `scriptui.list` and `scriptui.get` remain available.
Other control requests return an error. Use another connection for inspection or Stop,
since requests on one connection are answered in order. A window-close request is canceled
during this wait; stop the render and then close normally to use the unsaved-changes prompt.
The control transport's 60-second request timeout still applies to long renders.

### Clip In / Out animations

CapCut-style In and Out animations for any clip with a picture (video, photo, title, cut-out,
adjustment clip): `engine.execute` with

| Command | Params | Result |
|---|---|---|
| `anim.inOutPresets` | `{edge?: in\|out}` | One entry per preset and edge: `{id, edge, name, label, arrow, side, description, defaultDuration, moves, effect}`. `moves` names what it animates (`position`, `scale`, `rotation`, `opacity`, `blur`, `wipe`); `side` is the frame edge a directed preset comes from (In) or goes to (Out). |
| `anim.applyInOut` | `{layers?, preset, edge: in\|out, duration?, feather?, unlinked?, merge?}` | `{edge, preset, name, clips: [{layer, duration}]}` with the length each clip got. |

The preset ids: `none` (removes the edge's animation), `fade`, `slideFade.left|right|top|bottom`
(a short slide, 6 % of the frame, with a fade), `slide.left|right|top|bottom` (from beyond the
frame edge, no fade), `zoomIn`, `zoomOut`, `pop` (overshoots), `rise`, `drop`, `spin`, `blur`
(Gaussian Blur and a fade) and `wipe.left|right|top|bottom` (a clean linear reveal across the
clip's own picture; any length, 2-4 s draws a chart line or grows bars on a transparent PNG;
`feather` is its soft edge in the clip's pixels).

- Keys go at the clip's own **in point** (In) or **out point** (Out), never at the playhead, and
  `duration` (default the preset's, about 0.6 s) is clamped to the clip and to what the other
  edge's animation leaves, so In and Out never overlap.
- They are **relative to the clip's look**: the clip arrives at (or leaves from) its own position,
  scale, rotation and opacity at the end of the animation, keyframes included. A slow push-in keyed
  on Scale across the clip keeps playing unchanged after an In animation and up to an Out one.
- Applying again replaces that edge's animation; `none` removes it with everything it added (keys
  and the Blur / Linear Wipe effect). Each call is one undo step. A clip's animations follow trims
  and splits; `sequence.info` reports them as `animIn` / `animOut`.
- `layers` defaults to the selection; linked parts (a title's text and box) animate together
  unless `unlinked: true`.

```json
{"id": 7, "method": "engine.execute", "params": {"command": "anim.applyInOut",
  "params": {"layers": [42], "preset": "slideFade.left", "edge": "in", "duration": 0.7}}}
{"id": 8, "method": "engine.execute", "params": {"command": "anim.applyInOut",
  "params": {"layers": [42], "preset": "fade", "edge": "out"}}}
{"id": 9, "method": "engine.execute", "params": {"command": "anim.applyInOut",
  "params": {"layers": [57], "preset": "wipe.left", "edge": "in", "duration": 3, "feather": 12}}}
```

In the app: **Window ▸ Animations** (tiles `animations.tile.<id>` under the tabs
`animations.edge.in` / `animations.edge.out`), the Transitions page's **Animations** button, and
the Inspector's **In Animation** / **Out Animation** rows (`clipInspector.animIn`, `animOut`).

### Detaching sound, links and deleting

| Command | Params | Result |
|---|---|---|
| `clip.detachAudio` | `{layers?, keepLink?}` | `{video: [ids], audio: [ids], pairs: [{video, audio, link}]}`: the picture keeps the clip's id, the sound is a new clip named "`<clip>` (audio)" on the clip's audio track. |
| `clip.toggleLink` | `{layers?}` | On joined clips: as `clip.detachAudio`, and a grouped clip leaves its group. On a picture-only clip and its sound (same source and timing): joins them back, `{layers: [ids]}`. |
| `clip.delete` | `{layers?, ripple?, unlinked?}` | `{deleted, layers: [ids], linked: [ids]}`: every clip deleted, and the ones of them that went only because they are linked to (or grouped with) a clip in `layers`. |

- After `clip.detachAudio` the picture and the sound are **independent** clips (`link: null` in
  `pairs` and `sequence.info`): moving, trimming or deleting one leaves the other. A clip that
  is in a group keeps both parts in that group (`link` is the group's id), and so do the clips
  `keepLink: true` detaches (linked to each other, the older behaviour).
- `clip.delete`, `clip.move` and `clip.trim` act on the named clips **and every clip linked to
  them** unless `unlinked: true`. Check `linked` in the delete's result: a non-empty list means
  more went than you named (Undo brings it back).
- Undo of a detach brings back the one joined clip, with its original id.

```text
{"id": 10, "method": "engine.execute", "params": {"command": "clip.detachAudio", "params": {"layers": [28]}}}
  -> {"video": [28], "audio": [61], "pairs": [{"video": 28, "audio": 61, "link": null}]}
{"id": 11, "method": "engine.execute", "params": {"command": "clip.delete", "params": {"layers": [61], "ripple": false}}}
  -> {"deleted": 1, "layers": [61], "linked": []}
```

## UI state

| Method | Params | Result |
|---|---|---|
| `ui.inspect` | `{}` | Window size, pixels per point, fps, serialized `UiState`, playback, time, active comp, selection, open dialog, last render ms, `keyboardFocus`, `windowFocused`, `workspaceStorageError`. |
| `ui.elements` | `{prefix?}` | `[{id, label, rect: [x, y, w, h]}]`: the widgets drawn in the last frame, in points. |
| `ui.set` | `{tool?, workspace?, theme?, focused?, viewer?, timeline?, menuBar?, home?}` | `viewer: {zoom (null = fit), res: Full\|Half\|Third\|Quarter\|Auto, pan: [x,y], grid, rulers, safeMargins, transparencyGrid}`; `timeline: {pps (null = fit), start, keyLanes: [clip ids whose keyframe lanes are open] (`openLayers` is read as it), graphEditor (true opens Curves)}`; `showModes` and `openGroups` are ignored. |
| `ui.panel.show` / `ui.panel.close` | `{panel}` | Panels: `Project` (Media), `Composition`, `Timeline`, `EffectControls` (Inspector), `EffectsPresets` (Effects), `Character` (Text), `Audio`, `Paint`, `Info`, `Preview` and others. The merged panels' pages answer to their old names: `Transitions`, `Titles`, `Library`, `MyAssets`, `Properties`, `MediaBrowser`, `Metadata`, `AudioMixer`, `Paragraph`, `Align` and `Brushes` show the panel they are in on that page (its tab is `page.<id>`, e.g. `page.transitions`); `ui.panel.close` closes that panel. |
| `ui.playback` | `{action: play\|stop\|toggle\|status}` | `{playing, time, audio, levelsDb, peaksDb}` (audio: an audio preview is running; L/R meter levels and held peaks in dBFS) |
| `ui.resize` | `{width, height}` | Resizes the window (points). |
| `ui.focus` | `{}` | Activates the window and takes keyboard focus. Agents normally avoid this, because the app is started without stealing focus. |
| `app.quit` | `{force?}` | Closes the app. A modified project shows the Save / Don't Save / Cancel prompt first (automation ids `dialog.unsaved.save`, `dialog.unsaved.dontSave`, `dialog.unsaved.cancel`) unless `force: true`. |

`keyboardFocus` is `null` when no egui widget has keyboard focus. Otherwise it contains the
actual widget `id` (hexadecimal), its `rect: [x, y, w, h]` when available, an `automationId`
when the widget registered its response identity, and `registryCandidates` containing exact
rectangle matches. Candidates alone do not establish widget identity. Header, toolbar and
dock-tab controls register their response identity. `ui.focused` continues to identify the
focused panel; it is separate from keyboard widget focus. `windowFocused` reports the native
window focus received by egui, which can differ from the retained widget focus.

When a configuration store is available, current dock and floating geometry, focused and
maximized panels, and named workspace snapshots persist in `workspaces.json`. The current
layout and named snapshots are independent: changing a divider does not overwrite the named
snapshot until `window.saveWorkspace` runs. Changes save after pointer release, at most once
per second, with a final save on normal exit. Version 1 files are limited to 1 MiB and bounded
workspace trees; extra viewer IDs must be between 1 and 65,535. Native reads enforce the size
limit while reading and report I/O and UTF-8
errors. Unreadable, invalid or newer files leave the default workspace available and are
preserved for the entire session, including after later layout changes. Load and save errors
appear in the status message and the nullable
`workspaceStorageError` field; a failed write remains eligible for retry.
`window.saveWorkspace`, `window.saveWorkspaceAs` and `window.editWorkspaces` (rename, delete)
write the file immediately. Through `ui.menu.invoke` they return an error when it isn't written
(a failed write, a file preserved after a failed load, or no configuration store);
`engine.execute` hands them to the UI and returns `{frontend}` first, so check
`workspaceStorageError` there. The changed workspaces still apply for the session, and a later
save retries them.

## Input

Points are logical window coordinates. A target is `{id}` (the element's centre; add `fx`/`fy` between
0 and 1 to pick a spot inside it) or `{x, y}`. `modifiers` is `{shift, alt, command, ctrl}`, where
`command` is ⌘ on macOS and Ctrl elsewhere.

| Method | Params |
|---|---|
| `ui.click` | `{id \| x,y, button?: left\|right\|middle, count?, modifiers?}` |
| `ui.move` | `{id \| x,y}` |
| `ui.drag` | `{from: target, to: target, steps? (12), modifiers?}`: press, move, release |
| `ui.scroll` | `{id \| x,y, dx?, dy?, unit?: point\|line, source?: wheel\|trackpad, pinch?, modifiers?}`: `line` is a mouse wheel (zooms the viewers); `point` (default) is a pixel-precise scroll; `source: trackpad` pans the viewers (as on macOS); with no `source` the viewers take a scroll in points as a wheel until one moves on both axes (a trackpad: from then on it pans); `pinch` is a trackpad pinch's zoom factor |
| `ui.key` | `{key}`, for example `Space`, `F9`, `Cmd+Z`, `Cmd+Shift+Z`, `PageDown`, `Escape` |
| `ui.type` | `{text}`: text input into the focused field |

Shortcut presets also accept `Physical+<shortcut>` for a keyboard position, using egui's
US-position names (for example `Physical+6` and `Physical+Minus` distinguish AZERTY's
`-` and `)` keys). Physical bindings take precedence over logical bindings for that key
press. `ui.key` accepts the same notation to test them. Ordinary shortcuts remain layout-aware.
`time.workAreaStart` and `time.workAreaEnd` navigate to the first and last included work-area
frames and can be assigned through `shortcuts.set`.

## Locating things

| Method | Params | Result |
|---|---|---|
| `ui.viewer.locate` | `{x, y}` (comp pixels) | `{x, y}` window point |
| `ui.viewer.hit` | `{id \| x,y}` (window point) | `{x, y}` comp pixel |
| `ui.edit.locate` | `{clip, time?}` | `{x, y, id}`: the window point on the clip's bar in the Edit timeline (its picture, else sound, else FX-lane bar), at `time` on the ruler or its centre, and the bar's id (`edit.clip.<id>.video`) |
| `ui.keys.reveal` | `{clip, prop? \| path?, time?}` | Selects the clip (unless its lane already shows), opens its keyframe lane and scrolls to it. `{x, y, id, uid, toggle, props, keys}`: the point on the lane's strip (`edit.keys.<id>.strip`), or with a property on its row (`edit.keys.<id>.prop.<uid>`), at `time` or the row's centre; the lane's twirl; its rows `[{id, label, x, y}]`; the keys drawn on the row (`edit.keys.<id>.key.<uid>.<frame>`), or the strip's merged keys (`edit.keys.<id>.summary.<frame>`). A clip or property without keyframes is an error (the lane shows animated settings only). |
| `ui.inspector.reveal` | `{clip, prop \| path}` | Selects the clip and shows the Inspector page that draws the property (Effect Controls for effects, masks, shapes, text options and animators and camera options; Properties for the rest), with the groups around it open and its row scrolled into view. `{x, y, id, page, uid, stopwatch, addKey, value}`: the row (`effectControls.row.<uid>` or `properties.prop.<uid>.label`), the page (`effectControls` or `properties`), the id of its stopwatch (a setting without keys) or of its ◆ that adds or removes a key at the playhead (`addKey`, an animated setting), and its value. |
| `ui.curves.show` | `{tab?: graph\|ease, clip?, prop? \| path?}` | Shows Curves on its tab (Graph by default). With a clip it is selected first; with a property, that property alone, so the graph shows only its curves. `{tab, graph, keys}`: the graph's drawn keys `[{id, label, x, y}]` (`curves.graph.key.<uid>.<dim>.<i>`). |

`clip` is a layer id, `"#n"` (the nth from the top) or a name, in the active composition. `prop`
is a uid (from `get_layer` / `layer.tree`) and `path` a property path (`transform/position`,
`effects/#1/blurriness`, `@uid`), resolved as `prop.get` does. The four methods retry for up to
three seconds while what they reply with is not drawn yet. Other Edit timeline commands that
agents use with them: `layer.select {layers}`, `timeline.scrollToLayer` (the selected clip into
view), `timeline.scrollToTime`, `timeline.zoomIn` / `zoomOut` / `zoomFit`, `timeline.graphEditor`
(opens Curves), `ui.set {timeline: {keyLanes: [ids]}}` (which clips' lanes are open).

### Removed element ids

Every composition shows on tracks in the Edit timeline. The element ids of a layer-style timeline
(`timeline.…`), and `ui.timeline.locate`, answer with an error that names the replacement, rather
than waiting for an element that is never drawn. A `ui.elements` prefix of those families is an
error the same way.

| Old | New |
|---|---|
| `ui.timeline.locate {layer, time?}` | `ui.edit.locate {clip, time?}` |
| `timeline.layer.<id>.bar` (`.row`, `.name`, `.nameEdit`) | `edit.clip.<id>.video` / `.audio` / `.fx` (the clip's bars; their edges trim), `edit.clip.<id>.name`, `edit.clip.<id>.nameEdit` (the rename field) |
| `timeline.layer.<id>.twirl` | `edit.keys.<id>.toggle` (the clip's keyframe lane; `ui.keys.reveal` opens it) |
| `timeline.key.<uid>.<frame>`, `timeline.keyAt.<uid>.<ticks>` | `edit.keys.<id>.key.<uid>.<frame>`, `edit.keys.<id>.summary.<frame>` (the strip's merged keys), `edit.keys.<id>.prop.<uid>` (a property's row; `.toggleKey` adds or removes a key at the playhead) |
| `timeline.layer.<id>.switch.<name>`, `.mode`, `.preserveTransparency` | `clipInspector.switch.<threeD, motionBlur, collapse, adjustment, fx, preserveTransparency>`, `clipInspector.blend`; Solo, Lock and Guide are in the Clip menu (Clip ▸ Solo / Lock / Guide Clip) |
| `timeline.layer.<id>.parent`, `.pickWhip`, `.trackMatte`, `.trackMattePickWhip`, `.label` | `clipInspector.parent`, `clipInspector.parent.pickWhip`, `clipInspector.matte`, `clipInspector.matte.above`, `clipInspector.label` |
| `timeline.layer.<id>.waveform` | the clip's sound bar, `edit.clip.<id>.audio` |
| `timeline.layer.<id>.comment`, `.in`, `.out`, `.duration`, `.stretch`, `.guide`, `.source…` | none (a missing file is the clip's warning badge, `edit.clip.<id>.video.warning`) |
| `timeline.prop.<uid>.value[.<d>]`, `.stopwatch`, `.name`, `.addKey`, `.revolutions`, `.eyedropper` | `effectControls.prop.<uid>.…` or `properties.prop.<uid>.…`; rows `effectControls.row.<uid>` and `properties.prop.<uid>.label` (`ui.inspector.reveal` finds them) |
| `timeline.prop.<uid>.menu.<item>`, `.expression`, `.exprEnable`, `.pickWhip`, `.exprLanguage` | the same names under `effectControls.prop.<uid>.` or `properties.prop.<uid>.` (also `exprError`) |
| `timeline.group.<uid>.…` | `effectControls.group.<uid>.…`; an effect's `effectControls.effect.<uid>.…` |
| `timeline.graph.…` | `curves.graph.…` (`ui.curves.show`) |
| `timeline.ruler`, `timeline.cti`, `timeline.timecode` | `edit.ruler`, `edit.timecode` |
| `timeline.zoomSlider`, `.zoomInButton`, `.zoomOutButton`, `timeline.navigator` | the Edit toolbar's Fit (`edit.toolbar.fit`) and the = / - keys |
| `timeline.header.…`, `timeline.column`, `timeline.search`, `timeline.sourceName`, `timeline.toggleSwitchesModes`, `timeline.layerMarquee`, `timeline.workArea.…`, `timeline.outlineScroll`, `timeline.scroll`, `timeline.hand`, `timeline.dropTarget`, `timeline.replaceSourceTarget`, `timeline.context.…`, `timeline.layerMenu`, `timeline.marker.…` | the Edit timeline's own: `edit.timeline.area`, `edit.timeline.vscroll`, `edit.track.…`, `edit.toolbar.…`, a clip's right-click menu; Find a setting is `effectControls.filter` |
| `edit.toolbar.view.edit`, `edit.toolbar.view.layer` | none: every composition shows on tracks |
| `ui.set {timeline: {openLayers, graphEditor, showModes, openGroups}}` | `{timeline: {keyLanes, graphEditor}}` (`openLayers` is still read as `keyLanes`; `graphEditor: true` opens Curves; `showModes` and `openGroups` are ignored) |

The table is `control::REMOVED_IDS` in `crates/ui-egui/src/control/nle.rs`.

## Screenshots

| Method | Params | Result |
|---|---|---|
| `ui.screenshot` | `{path?, panel?, id?}` | `{path, width, height}`: a PNG of the window, or cropped to one panel or element. The panel or element rectangle is resolved when the capture is issued (after the UI settles), so it follows a panel that moved; a panel or id that is not on screen is retried and then reported, never replaced by a whole-window shot. |

Element ids are stable, for example `tools.Selection`, `panel.Timeline`, `panel.tab.EffectControls`,
`panel.tab.Timeline.<comp>` (one Timeline tab per open comp; `panel.tab.Timeline` is the shown
one), `panel.tab.Viewer(<n>)` and `viewers.<n>` (View ▸ New Viewer's other Composition viewers;
`viewers.0` is the Composition panel while another viewer is active), `header.workspace.Color`, `project.item.<id>` (a double-click opens the item, Enter
renames it), `viewer.comp`, `viewer.handle.<layer>.<i>`,
`edit.clip.<id>.video` (a clip's picture bar: a click selects, a drag moves, its edges trim;
`.audio` and `.fx` are its sound and FX-lane bars, `.name` its label, where a double-click
renames), `edit.ruler` (the playhead), `edit.keys.<id>.toggle`, `edit.keys.<id>.prop.<uid>` and
`edit.keys.<id>.key.<uid>.<frame>` (the selected clip's keyframe lane), `effectControls.row.<uid>`,
`effectControls.prop.<uid>.value` and `.stopwatch`, `properties.prop.<uid>.stopwatch` (an angle's
revolutions are `effectControls.prop.<uid>.revolutions` and `properties.prop.<uid>.revolutions`)
and `effects.item.<name>`. The Composition viewer adds `viewer.magnification`, `viewer.resolution`,
`viewer.transparency`, `viewer.masks`, `viewer.grid` and `viewer.more` (the "…" menu: region of
interest, channels, Take / Show Snapshot, render time; their popup entries are
`viewer.<menu>Item.<n>`, for example `viewer.resolutionItem.5` "Faster while dragging"),
`viewer.ruler.top|left|origin`, `viewer.mask.<uid>.vertex.<i>`, `viewer.shapePath.<uid>.vertex.<i>`,
`viewer.motionPath.<layer>.<key>[.in|.out]`,
`viewer.freeTransform.handle.<i>` and
`viewer.regionOfInterest`. The Curves panel (Window ▸ Curves) has `curves.tab.graph`,
`curves.tab.ease` and `curves.ruler` (the playhead); its Graph tab has
`curves.graph.key.<uid>.<dim>.<i>`, `curves.graph.handle.<uid>.<dim>.<i>.in|out`,
`curves.graph.transformBox[.<i>]`, `curves.graph.snap`, `curves.graph.reference`,
`curves.graph.speedGraph` and the rest of its button bar, and its Ease tab the `curveEditor.*` ids. Use `ui.elements` to see what is on screen.

Viewer state that agents drive headless too: `view.snapping`, `view.snappingOptions
{edgesExtended?, collapsedFeatures?, toggle?}` (Snap Edges Extended and Snap to Features in
Collapsed Compositions and Text Layers), `view.channel {channel, colorized?}`,
`view.exposure {stops | delta}`, `view.resetExposure`, `view.takeSnapshot`, `view.showSnapshot`,
`view.fastPreviewMode {mode}` (one mode each, for shortcuts:
`view.fastPreviews.off|adaptive|draft|fastDraft|wireframe`, and for the channels
`view.channel.red|green|blue|alpha|redColorized|greenColorized|blueColorized|rgbStraight`), `view.res.full|half|third|quarter|auto {comp?}` and
`view.res.custom {factor, comp?}` (the comp's Resolution, saved with the project but no undo
step; `ui.set {viewer: {res}}` sets the active comp's, and `ui.inspect` reports it as
`ui.viewer.res`), `view.setRegionOfInterest {rect}`, `view.addGuide {percent?}`,
`view.addPercentGuide`, `view.convertGuides {to: percent|pixels, index?}`,
`view.moveGuide` (comp pixels, whatever the guide's unit), `view.removeGuide`, `effect.setLabel {layer?, effect, label}`; editing: `shape.newPath` (Pen on shape layers),
`shape.newShape` (the shape tools: a new group in the selected shape layer, else a new shape layer),
`shape.toolOptions` (the Tools bar's Tool Creates Shape / Mask and Fill and Stroke Options),
`mask.insertVertex`, `mask.convertVertex`, `mask.deleteVertices`, `path.freeTransform` (masks and
shape paths by uid), `keys.setSpatialTangents` (motion-path handles) and `keys.transform` (Graph
Editor transform box, timeline Alt-drag scaling).

The MCP server's bridge mode (`effectcraft-cli mcp --bridge 9877`) is a thin client of this protocol;
see [automation.md](automation.md).

Keyframe command times (`prop.set`, `prop.addKey`, `keys.set`, `keys.select`) default to layer
seconds. Set `timeBase: "comp"` for comp seconds; `keys.set.newTime` and every
`keys.select.keys[].time` use the same input base. Omitted `prop.set` or `prop.addKey` times use
the target comp's CTI. Supplied write times snap to its nearest comp frame before conversion
to stored layer time, including on stretched or reversed layers. Existing `keys.set` neighbor
constraints and roving adjustment can change the final stored time.

Explicit bases add `layerTime` and `compTime` to unsplit `prop.set` and `prop.addKey` replies,
alongside `value` or `count`. Separated Position `prop.set` keeps an array of per-axis replies.
Explicit `keys.select` replies contain `count` and `keys[]`, with timing on each key in the
resulting selection. Key metadata's `time` remains layer seconds regardless of the input base.
Without `timeBase`, these three commands retain their existing JSON value/count replies,
including outside the layer's `[in, out)` range. Timing metadata carries outside-range warnings;
`keys.set` and `prop.get.keys[]` report both bases and warnings without an explicit base too.
`prop.get.time` is comp seconds. For these commands, `path` or `prop` identifies a property, not a group.
Set a layer's offset with `layer.timing {layer, start}` (comp seconds).

Panels dock in craft-ui's shared docking (`craft_ui::docking`): split frames, tab groups,
stacked panels and floating windows. Every change, by pointer, menu or command, is one
transaction that checks the whole result; an invalid one returns an error and leaves the layout
unchanged. No move or float may leave the docked area empty; closing its last panel is allowed.
Panels name themselves by id (`"EffectControls"`), by title (`"Effect Controls"`) where a command
takes a name, or as `{"Viewer":42}` and `{"ScriptPanel":77}` for viewers and ScriptUI panels.

- `window.dockAction {action}` applies one craft-ui `Action` in its JSON form. For example,
  `{"action":{"ResizeSplit":{"path":[],"size":{"FixedFirst":360}}}}` resizes the root split
  (path entries are `false` for the first child and `true` for the second), and
  `{"action":{"MoveFloating":{"panel":"Info","rect":[45,65,420,320]}}}` moves and resizes the
  floating window holding Info. `Open` and `OpenAt` are refused: panels open through the panel
  commands (`window.panel`, `ui.panel.show`), which run the viewer and ScriptUI lifecycles.
  Closing runs them too. Pointer gestures dispatch through this command.
- craft-ui's commands: `window.panel.move`, `.float`, `.dock`, `.activate`, `.close`,
  `.closeGroup`, `.closeOthers`, `.minimize`, `.iconic`, `.window` and `.layout`, with the params
  of craft-ui's `DockCommand` (`docs/ui-docking.md` in craft-libs). `window.panel.<Panel>`
  (`window.panel.Align`) opens and shows that panel. `window.panel.activate` on a closed panel
  reopens it where it was.
- `ui.dock {operation, panel, …}` or `ui.dock {action}`: craft-ui's `ui.dock` operations
  (`open`, `close`, `activate`, `float {rect}`, `moveFloating {rect}`,
  `move {target, zone?, before?}`, `setStackOpen {open}`, `resizeStack {height}`,
  `resizeSplit {path, size}`; `rect` is `[x, y, width, height]`). It returns
  `{"docking": workspace}`. `ui.dock.reset` returns the current workspace to its saved or
  built-in layout and returns the same. Raw `Open` and `OpenAt` actions are refused in both
  `ui.dock {action}` and `window.panel.layout {action}`, as in `window.dockAction`; use the
  panel open commands instead.
- `window.dockPanel {panel, anchor?, zone?, before?}` docks as `window.panel.dock`: `zone` is
  `center`, `tab`, `left`, `right`, `top`, `bottom`, `above` or `below`; without an anchor a
  side zone docks along that edge of the whole workspace. `window.floatPanel {panel, rect?}`
  requires exactly four finite numbers when `rect` is given and otherwise floats a 420x320
  window in the middle of the app window. `window.closePanel {panel}` closes it.
- `window.panelWindow {panel, window?}` puts a panel in a floating window of its own with a
  desktop place over the panel's place in the main window, and returns `{"window": bool}`. A
  docked panel floats first. `window` false docks it again, as a tab of the first docked group;
  without `window` it toggles.

On desktop every floating window is an OS window of its own (craft-ui's `native-windows`), which
can go on another monitor; on Wayland, on the web and where egui embeds viewports, floating
windows stay in the main window. Keys pressed in a floating window that none of its widgets uses
run the main window's shortcuts, and files dropped on one import as on the main window. While a
modal dialog is open, floating windows take no input.

The automation ids of the docking chrome are `panel.tab.<Panel>`, `panel.drag.<Panel>` (a
group's drag bar), `panel.tabs.more.<Panel>`, `panel.menu.<Panel>` (≡), `panel.header.<Panel>`
(a stacked panel's open and close button), `panel.tab.<Panel>.lock` (viewer lock),
`panel.tab.Timeline.<comp>` and `panel.tab.Timeline.close` (the Timeline's comp tabs),
`panel.float.<n>.move`, `.close`, `.resize` and `.resize.<Edge>` for floating window `n`,
`dock.gutter.<path>` for dividers (`a`/`b` per split level; a stack's gap below entry `i` adds
`s<i>`) and `dock.corner.<outer>.<inner>` where two dividers meet.

Saved workspaces (`workspaces.json`, version 2) hold craft-ui `Workspace`s: the layout, the
closed panels with where each goes back, the lock, and each floating window's desktop place. A
version 1 file and an unversioned record of named workspaces load with every panel in place: the current layout, the named workspaces,
floating windows and their native window places. A column of stacked frames becomes tab groups
split top to bottom: each open frame keeps all its tabs and its height (as a fixed size), and a
closed frame's tabs join the open frame above it. A native window's place moves from the OS
window's outer position to its content's, by the main window's title bar, before the first save.
Panels that were closed stay closed and reopen at their default place. The first save writes version 2 and keeps
the earlier file as `workspaces.old.json`. A damaged, unknown or newer file loads as the default
layout and is left unchanged.
