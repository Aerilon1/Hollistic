# Built-in looks

A **look** is a named setting of one effect (later also a caption theme). The looks library
(`crates/engine/src/looks.rs`) compiles every file of this folder that is listed in
`looks::BUILTIN_FILES` into the app (`include_str!`); user looks live in the settings store as
`looks.json`, and single-effect `.ecpreset` files in the presets folder are listed as read-only
looks. The commands are `effect.applyLook`, `effect.saveLook`, `effect.applyWithLook` and
`looks.list / delete / favourite / rename / import / export`.

## File format

A file holds `{"looks": [ … ]}`; each look is:

```json
{
  "id": "ec.blur.gaussian/soft-focus",
  "kind": "effectLook",
  "name": "Soft Focus",
  "effect": "ec.blur.gaussian",
  "version": 1,
  "tags": ["blur"],
  "keep": [],
  "params": [
    {"path": "blurriness", "value": {"t": "Scalar", "v": 12.0}},
    {"path": "dimensions", "value": {"t": "Enum", "v": 0},
     "keys": [], "expression": null}
  ]
}
```

- `id` is the look's stable id, never its display name: `<effect id>/<slug>` for built-ins
  (`ec.audio.eq/voice-low-rolloff`). Never change an id once it shipped (favourites and recent
  lists keep it).
- `kind`: `effectLook` (the default) or `captionTheme`.
- `effect`: the effect's match id. `version`: the effect's look version (1 for every effect but Flow Retime, the depth effects, AI Restore and AI Upscale, 2 since the Neural Model list, the depth Model list and the AI Restore / AI Upscale Model lists shrank; `effect_version`; left out: the current one).
- `params`: the parameters the look sets, by their id inside the effect (`group/param` for
  parameters in twirl-down groups). `value` is the property value in the project's own JSON form
  (`{"t": kind, "v": value}`); `keys` (key times relative to the look's start, which lands at the
  current time) and `expression` are optional.
- **Points** (`Point`, `Point3`'s x and y) are fractions of the layer size (0.5, 0.5 = the
  layer's centre), so a look moves between layers and projects of any size. A look made from an
  `.ecpreset` effect group has `"absolutePoints": true` instead (its pixels are used as they are).
- **Pixel-sized values**: a param that is a size in layer pixels (Radiant Glow
  Radius, Bokeh Blur Radius, Jolt Slide, Flicker Blur / Jitter / Region Scale, Facet Trace's
  strokes) carries `"unit": "px"`, and the look carries `"referenceHeight": 1080`, the layer height
  those pixels are for. Applying the look to a layer of height H multiplies the value, its keys and
  its key ease speeds by H / referenceHeight (Radius 120 is 240 on a 2160-high layer). A look
  without `referenceHeight`, or a param without `unit`, is applied as written. `effect.saveLook`
  writes both (the height of the layer it was made on) for the effect's pixel params
  (`looks::PIXEL_PARAMS`, and any `ParamUi::Pixels` param). Expressions are not scaled.
- `keep`: parameter ids the look leaves alone, besides the context parameters (layer, mask, path
  and hidden parameters) that a look never touches.

Applying a look first resets every other parameter of the effect to its default (keys and
expressions removed), then sets the look's values, so the result never depends on what was set
before.

## Popups are append-only

Popup values are stored as option **indices**. Once a look ships, an effect's popup options may
only be appended to: inserting, removing or reordering options changes what every saved look
means. An index past the option list is skipped when the look is applied (the command's reply
lists it under `skipped`).
