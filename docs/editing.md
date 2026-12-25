# Edit view

You edit your video on the **timeline**: video and audio tracks with clips on them, as in
CapCut or Filmora. A new project starts with one timeline (File ▸ New ▸ Project Setup...).
Help ▸ Edit View Help shows this page in the app. A clip's keyframes, masks and other settings
are in the Inspector, the clip's keyframe rows and Curves. Every change below is one undo step,
so Ctrl+Z takes it back.

A project without tracks opens on the timeline too: its clips land on tracks in the order they are
stacked, and nothing is moved. A timeline that still has no tracks says "This timeline has no
tracks yet." with a **Show it on tracks** button.

## Tracks and clips

- Video tracks stack upward from V1 (a higher track is in front), audio tracks go downward from
  A1. A strip above the tracks holds cameras, lights and helpers (and the adjustment layers not on a track).
- An **adjustment layer** is a clip on a video track (Clip ▸ Add Adjustment Layer, the toolbar's
  adjustment button, right-click ▸ New ▸ Adjustment Layer, or drop an effect on empty track
  space). Effects you put on it change every video track below it, for as long as it lasts, and
  nothing above it. It moves, trims, splits, copies and fades (a fade fades its effects in or
  out) like any clip. Things that need a picture or sound of their own (Freeze Frame, Reverse,
  Replace, Detach Audio, transitions, face blur, reframe…) say why they can't work on it. A new
  one starts at the playhead (or over the selected clips, or over the marked range), lasts 5
  seconds and goes on the first free track above the clips there; nothing is moved or cut.
- A video with sound is one clip with a picture bar and a sound bar. **Detach Audio** makes the
  sound its own clip, independent of the picture: moving, trimming or deleting one leaves the
  other (a clip in a group keeps both parts in the group). **Re-link Audio** and **Link Clips**
  link clips so they move, trim, split and delete together; **Unlink Clips** undoes it. Linked
  clips can be on different tracks. Deleting one linked clip deletes the clips linked to it.
  (Hold Last Frame and Cut to Active Speaker detach a sound linked to its picture, to keep the
  two in sync: `clip.detachAudio {keepLink: true}`.)
- Drop media, grouped clips or titles from the Media panel or from your desktop onto a track.
  With ripple on, a drop inserts; with ripple off, it overwrites (hold Alt to switch). A clip
  whose picture is another size than the timeline's is scaled to fit (Settings ▸ Editing ▸ Scale
  Clips to Sequence: Fit, Fill or None).
- Track headers: show / hide (eye), mute (speaker), solo, lock, rename (double-click), height
  (drag the bottom edge), add and delete. A **locked** track or clip can't be changed, and no
  other clip runs onto it.

## Keys and gestures

The keys are listed under Edit Timeline in Edit ▸ Keyboard Shortcuts. They work while the
timeline or a viewer has the focus, and changing one there doesn't change the same key anywhere
else. The defaults:

- **S** splits at the playhead; **Delete** deletes the selected clips with their linked parts;
  **Shift+Delete** deletes them and closes the gap.
- **J / K / L** play backward, stop, play forward (L again: faster); hold K with J or L to step a
  frame.
- **[** and **]** trim the start or end of the selected clips to the playhead (with Shift: and
  close the gap).
- **Up / Down** jump to the previous or next cut or clip edge (not a marker);
  **Alt+Left / Right** nudge the selected clips a frame (with Shift: ten frames).
- **M** adds a marker at the playhead; **Alt+K / Alt+J** jump to the next / previous marker.
  **C** picks the Razor tool, **V** the Selection tool; the Rolling Edit tool is on the toolbar.
  **U** separates a clip's picture and sound so they move on their own, or joins them again.
- **Ctrl+C / X / V / D** copy, cut, paste at the playhead and duplicate clips.
- Drag a clip to move it (it snaps to clip edges, the playhead and markers; hold Shift to stop
  snapping). Drag an edge to trim that side; the Rolling Edit tool moves the cut between two
  touching clips instead. **Ctrl+drag** an edge to change the clip's speed, **Alt+drag** to slide
  what it shows inside it, **Ctrl+Alt+drag** to slide the clip between its neighbours.

## Cutting to music

Put the music on an audio track, play it and tap **M** on each beat (or add markers on the
ruler); the markers show where to cut. Step to a marker with **Alt+K / Alt+J**, press **S** to
split the clip there, and with snapping on, drag clip edges and transitions onto the markers.
Short shots are just clips trimmed one marker apart; **Ripple** closes the gaps the trims leave.

## Ripple

The toolbar's ripple modes decide what happens after an edit: **Off** leaves gaps, **Track**
closes up the later clips on the tracks you edited, **All** moves the later clips on every track
and the markers too. Alt+L toggles ripple between Track and Off. An insert (a drop with ripple on,
Paste Insert, or the Media Viewer's Ripple Insert Edit) splits the clips it crosses and pushes the
rest along. Clips linked to it on other tracks are split too, so everything stays in step. An
insert or ripple that would run into a locked clip, or leave a locked part of a linked group
behind, isn't made.

## Fades, transitions and speed

- Drag the corner triangles on a clip to fade it (hold Ctrl to fade only the picture);
  right-click ▸ Fade In / Fade Out picks the curve.
- Drop a clip a little over its neighbour's edge to make a **transition** over the overlap
  (Cross Dissolve, Dip to Colour, Wipe, Push; set its length and curve with right-click ▸
  Transition). Drop it further over and it overwrites. Transition ▸ More and the
  Transitions page add Zoom In / Out, Cross Zoom, Spin, Slide, Whip Pan, Cube, Blur Dissolve,
  Glitch, Light Flash, Circle Open / Close, Split Sideways / Up-Down and Ripple. All bake
  Transform keys and GPU-backed effects on the two clips (`project/src/edit_sequence/fx.rs`);
  `gpu/src/tests/edit_transitions.rs` checks that the GPU renders every kind as the CPU does.
- With ripple off, right-click ▸ Transition at In / Out Point makes the overlap from the frames
  past each clip's trim, centred on the cut, so no clip moves and each cut stays on its marker.
  If a clip has too few spare frames, it says so. Changing the length or Remove Transition keeps
  that cut. With ripple on, the incoming clip and the clips after it move left by the overlap
  instead.
- Speed / Duration, Freeze Frame, Reverse Clip and the Clip ▸ Speed submenu (Hold Last Frame,
  Stretch to Playhead, Add Speed Point, Edit Speed Curve, Enable Time Remapping, Reset Time) are
  in the Clip menu and the clip's right-click menu.

## Keyframes, Curves and the Inspector

- **Keyframe rows:** under the track of each selected clip that has keyframes, a "Keyframes"
  strip shows a diamond wherever one of its settings has a key. Its arrow opens one row per
  animated setting ("Group · Setting"). Click a key to select it (Shift or Ctrl adds more), drag
  it to move the selected keys by whole frames (they snap to the playhead, clip edges, markers and
  other keys), drag on empty space to select with a box, right-click for the key menu (Easy Ease,
  interpolation, speed, hold, copy, paste, reverse, delete), and double-click to type a value. A
  click on a setting's name selects its keys; its ◆ adds or removes a key at the playhead.
- **Jump to a setting:** the property keys (P, S, R, T, A, U, E, F, M…; Alt+Shift+P and the like
  add a key first), a double-click on a setting's name in the Inspector, and a mask's reveal open
  the selected clip's keyframe rows at that setting.
- **Curves** (Window ▸ Curves, Shift+F3) has two tabs. **Graph** shows how the selected settings
  change over time (or every animated setting of the selected clips), with handles to shape the
  curve, the key menu and a box to move and scale keys. Edit Speed Curve opens it on a clip's
  speed curve. **Ease** shapes how a key eases in and out, with presets.
- **The Inspector** has an Effect Controls page (effects, masks, text animations, shapes and
  camera options; "Find a setting" filters it) and a Properties page (position, scale, rotation,
  text and audio). Each setting has a stopwatch to animate it, value fields and a right-click menu
  (Reset, Edit Value, Separate Dimensions, expressions); a setting with an expression shows it
  underneath with a pick whip. The clip strip at the top holds the switches (3D, motion blur,
  collapse, adjustment, effects on / off, preserve transparency), blend mode, parent and mask
  (Use Clip Above as Mask).
- **Parenting:** while a clip with a parent is selected or under the pointer, a thin line joins
  it to its parent. Right-click empty track space ▸ New ▸ Helper, Camera or Light adds one on the
  strip above the tracks.
- **Open in Clip Viewer** (in the clip menu) shows the clip on its own for painting; with a paint tool picked, a double-click on a clip does the same.

## Captions

Auto Captions writes caption clips on their own caption track above the video tracks. It follows
the speech of the selected clips (or the whole timeline). Caption clips stay on their track.

## Expressions and track order

Each clip has a place in the stacking order, and the tracks decide it. An expression that points
at a clip by its **number** (`thisComp.layer(index + 1)`) follows that order, so moving a clip
to another track or reordering tracks changes which clip it finds. Point at clips by name
instead.
