# Plug-ins and extensions

Hollistic loads no third-party effect plug-ins. What it offers for extending and automating it is
its scripting engine: JavaScript with After Effects' scripting object model. The app has no Scripts
menu, no Script Console and no ScriptUI panels; scripts run from `effectcraft-cli script`, the
control channel's and MCP's `script.run`, the `file.*Script*` commands and the Startup and
Shutdown folders.

The settings folder is `~/Library/Application Support/Hollistic` on macOS, `%APPDATA%\Hollistic`
on Windows and `$XDG_CONFIG_HOME/Hollistic` (or `~/.config/Hollistic`) on Linux
([preferences.md](preferences.md)); the web app keeps it in browser storage.

## Scripts

Scripts use `app`, `app.project`, `CompItem`, layers, `Property` with keyframes and eases,
`app.beginUndoGroup` and so on. Every edit a script makes is an engine command: undoable, journaled
and the same as the UI's action. The `effectcraft-script` crate's docs (`crates/script/src/lib.rs`)
list the object model.

* Run one: `effectcraft-cli script file.jsx`, `file.runScript {path | name}`, or
  `script.run {code, name}` over the control channel and MCP. `file.runScript` takes `.jsx` and
  `.js` (`.jsxbin` is not supported).
* Run a recent one again: the settings keep the 10 scripts run last;
  `file.runScript {"recent": 0}` runs the most recent.
* Install one: `file.installScript {path}` (or copy it into `Scripts/` in the settings folder).
  `file.scripts.list` lists installed and bundled scripts and panels, and
  `file.uninstallScript {name}` removes an installed one.
* A subfolder of `Scripts/` names its scripts `Folder/File.jsx` in `file.scripts.list` and
  `file.runScript`. One level of folders is listed. `file.uninstallScript` removes only scripts at
  the top of the Scripts folders: delete a script in a subfolder yourself. A subfolder may be a
  link to another folder, and uninstall never deletes a file through it.
* Run one at every launch or quit: copy it into `Scripts/Startup/` or `Scripts/Shutdown/` in the
  settings folder. They run in alphabetical order (case ignored): Startup scripts at launch before
  a project opens, Shutdown scripts as the desktop app quits, after the project is closed.
  `file.runStartupScripts` and `file.runShutdownScripts` run them and return
  `{ran, waiting, failed}`; the desktop app calls them at launch and quit, and the web app calls
  `file.runStartupScripts` at launch. A script that fails is logged and the next one still runs.
  Each script runs in its own global scope, so what a Startup script defines is not available to
  later scripts. The modal dialogs of a Shutdown script close as if cancelled.

`#include`, `//@include` and `#includepath` inline files relative to the script (each once, with a
depth limit, under the file gate); `#target`, `#targetengine` and `#strict` are ignored.

`app.settings` is kept in `script_settings.json` in the settings folder (`script.settings.get` /
`script.settings.save`).

Scripts write files, use the network and execute files only while the setting
`scripting.allowScriptsWriteFiles` is on (`prefs.set`; it has no row in the Settings dialog).

## ScriptUI

The app shows no script windows or panels. The engine still runs a ScriptUI script headlessly, for
automation: `window.scriptPanel {name}` runs a script from `Scripts/ScriptUI Panels/` (install one
with `file.installScriptUIPanel`) with the panel as `this`, and agents drive it with
`scriptui.list`, `scriptui.get` (its controls), `scriptui.click`, `scriptui.set`, `scriptui.mouse`
and `scriptui.close`. Every control has the id `scriptui.<window>.<control id or name>`.

A minimal panel:

```js
// Nudge.jsx: moves the selected layers 10 px right, as a dockable panel.
(function (thisObj) {
  var ui = thisObj instanceof Panel ? thisObj : new Window("palette", "Nudge", undefined, { resizeable: true });
  ui.orientation = "column";
  ui.alignChildren = ["fill", "top"];
  var go = ui.add("button", undefined, "Nudge Right", { name: "nudge" });
  var status = ui.add("statictext", undefined, "Select layers, then click.");
  go.onClick = function () {
    var comp = app.project.activeItem;
    if (!(comp instanceof CompItem)) return;
    var layers = comp.selectedLayers;
    app.beginUndoGroup("Nudge Right");
    for (var i = 0; i < layers.length; i++) {
      var p = layers[i].transform.position;
      var v = p.value;
      if (p.numKeys === 0) p.setValue([v[0] + 10, v[1]]);
    }
    app.endUndoGroup();
    status.text = "Moved " + layers.length + " layer(s).";
  };
  if (ui instanceof Window) ui.show(); else ui.layout.layout(true);
})(this);
```

Supported controls: `panel`, `group`, `button`, `iconbutton`, `statictext`, `edittext`,
`checkbox`, `radiobutton`, `slider`, `scrollbar`, `progressbar`, `dropdownlist`, `listbox`,
`tabbedpanel` / `tab` and `image`, with ScriptUI's automatic layout (`orientation`,
`alignChildren`, `alignment`, `margins`, `spacing`, `preferredSize`), resource strings, event
handlers (`onClick`, `onChange`, `onChanging`, `onClose`, `addEventListener`) and `onDraw` with
ScriptUIGraphics. Mouse events (`addEventListener("mousedown" | "mouseup" | "mousemove" |
"mouseover" | "mouseout" | "click", handler, capture?)`) reach the control under the pointer and
its containers (capture, target, bubble; `stopPropagation()`), with a MouseEvent carrying
`clientX`/`clientY` relative to the target, `button`, `detail` (click count) and the modifier
keys.

The bundled samples `Layer Tools.jsx` (`crates/engine/scripts/ScriptUI Panels/`) and
`Ease Presets.jsx` are longer examples.

## Bundled extensions

`file.scripts.list` reports these as `extension`. They are scripts on the public scripting API,
and a script of the same name in your Scripts folders takes their place.

**Ease Presets** (`extensions/scriptui-panels/Ease Presets.jsx`): easing curves kept by name and
applied to the sides (In, Out or both) of selected keyframes, in one undo step. User presets are
kept with `app.settings` (section `Ease Presets`, key `userPresets`). The editor's own curves are
in Window ▸ Curves.
