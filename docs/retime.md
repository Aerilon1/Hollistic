# Retime a clip

The Clip ▸ Speed commands for retiming a clip with the playhead and then shaping
its speed in Curves. They work through **Time Remap**: the clip keeps its stretch and
its Time Remap curve says which source time shows when, so the curve can be eased afterwards.
Stretch Layer In / Out Point to Current Time (`layer.stretchInToTime`, `Cmd+Shift+,`;
`layer.stretchOutToTime`, `Cmd+Alt+,`) are the plain Time Stretch versions: they change the
layer's stretch percentage and leave Time Remap alone.

## The playhead workflow

1. Put the playhead where the clip should end.
2. Clip ▸ Speed ▸ **Stretch to Playhead** (the clip menu's **Stretch Clip to Playhead**,
   `clip.retimeToTime`). The clip now
   ends at the playhead and plays its whole range in that time (slower, or faster when the
   playhead is before its end). Time Remap is turned on when it was off.
3. Move the playhead to where the speed should change and choose **Add Speed Point**: a Time
   Remap key that shows what was already showing there, so nothing moves yet.
4. The clip menu's **Edit Speed Curve** (`timeline.editSpeedCurve`) opens Curves on the clip's
   speed curve; drag the point or ease its handles there.
5. **Reset Time** puts the clip back to normal speed: 100 % from its in point, showing the source
   range it showed, Time Remap and Frame Blending off.

In a sequence the clip's detached sound and grouped clips are retimed with it, and the
clip stops at the next clip (ripple off) or pushes the later clips (ripple on), like Speed /
Duration. The sound follows the Time Remap curve.

## Commands

| Command | Parameters |
|---|---|
| `layer.retimeToTime` (Stretch to Playhead) | `layers?`, `edge?: end \| start` (the out or in point moves to `time`; the other stays), `time?` (s, default the current time), `curve?: keep \| linear` (`keep`: every key, also those outside the layer, is rescaled about the edge that stays and its ease speeds with it, so a shaped curve keeps its shape; `linear`: two linear keys), `merge?` (a merge key: several calls are one undo step) |
| `layer.addSpeedPoint` | `layers?`, `time?` (s, default the current time). Inside a Bezier segment the key splits the curve exactly; elsewhere it is linear (or a hold inside a hold). |
| `layer.resetTime` | `layers?`, `range?: shown \| full` (`shown`, the default: the lowest to the highest source time the layer showed over its in..out, plus a frame; `full`: the whole source). A Freeze Frame layer gets back the span it had before the freeze. |
