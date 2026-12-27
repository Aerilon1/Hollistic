# Editing on the timeline

The timeline at the bottom of the window is where you build your video. Time runs from left to
right. Each clip is a colored bar on a **track**: video tracks are stacked above (a higher track
shows in front), sound tracks below. The vertical line is the **playhead**: the viewer shows the
frame under it.

Everything you do here can be undone with **Edit ▸ Undo** (Ctrl+Z) and redone with
**Edit ▸ Redo** (Ctrl+Shift+Z).

**Window ▸ History** lists every step you made. Click a step to go back (or forward) to it. If you
undo some steps and then make a new change, the undone steps are not lost: they stay in the list as
a branch, a little indented, and you can still click them.

> Animation, masks and the other detailed settings of a clip are in the **Inspector** and in the
> clip's **Keyframes** lane on the timeline (see [Layers and effects](layers-and-effects.md)).

## Playing and moving around

- Press the **Spacebar**, or click **Play** under the viewer, to play and stop.
- Click in the time ruler above the tracks to move the playhead there.
- **J**, **K** and **L** play backwards, stop and play forwards (press L again to go faster).
- The **Up** and **Down** arrow keys jump to the previous or next cut.
- **Fit** on the toolbar shows the whole video. Hold **Ctrl** and turn the mouse wheel to zoom in
  and out.

## Selecting and moving clips

- Click a clip to select it. Drag a box around several clips to select them all.
- Drag a clip to move it, onto another time or another track. It snaps to the edges of other
  clips, the playhead and markers (hold **Shift** while dragging to turn snapping off, or use the
  **Snap** button).
- **Alt+Left** and **Alt+Right** nudge the selected clips one frame (add **Shift** for ten).

## Cutting and trimming

- **Split** a clip in two at the playhead: press **S**, or click **Split** on the toolbar. If no
  clip is selected, every clip under the playhead is split.
- The **Razor** tool (press **C**) splits a clip where you click it. Press **V** to go back to the
  **Select** tool.
- **Trim** a clip: drag its left or right edge. Or put the playhead where the clip should start
  and press **[**, or where it should end and press **]**.
- **Delete** a clip: select it and press **Delete**. This leaves a gap. **Shift+Delete**
  (*Ripple Delete*) removes the clip and closes the gap.

### Gaps and ripple

The **Ripple** button on the toolbar decides what happens to the clips after an edit:

- **Off**: other clips stay where they are; deleting or trimming leaves a gap.
- **On**: the later clips on the same tracks move up to close the gap.

To move the later clips on every track (and the markers) too, open the **…** menu at the end of
the toolbar and pick **Ripple: All tracks**. **Alt+L** switches ripple on and off. To close every gap at once, choose
**Clip ▸ Close All Gaps**.

## Right-click menu

Right-click a clip to see what you can do with it: **Split at Playhead**, **Delete**,
**Ripple Delete**, **Duplicate**, **Rename**, **Detach Audio**, **Mute Audio**, **Fade In**,
**Fade Out**, **Add transition**, **Track motion**, **Stabilize**, **Follow an Object...**,
**Speed / Duration...**,
**Freeze Frame**, **Reverse**, **Auto Captions…** and more. Sound tools such as
**Normalize Audio…** and **Detect Beats** are in its **Audio** submenu.

**Detach Audio** puts a video's sound on a clip of its own on the audio track. After that the
picture and the sound are separate clips: you can move, trim or delete one and the other stays.
To keep them together again, select both and choose **Clip ▸ Link Clips** (or press **Ctrl+Z** right
after detaching).

Near the top of the menu are one-click fixes for the clip:

- **Split Scenes** cuts the clip wherever the scene changes. A note says how many cuts it made;
  click the note (or press Ctrl+Z) to undo them all. The **Split Scenes** button on the timeline's
  toolbar does the same for the selected clips, or every clip. **AI ▸ Split Scenes...** opens the
  **Auto Clip** window instead, where you set the **Sensitivity** (higher finds more cuts), pick
  the **Method** (**Fast** or **Accurate**, which uses AI) and choose whether to split the clips or
  only add markers.
- **Cut Out** keeps the subject and takes away what is around it. Pick the row that matches your
  video:
  - For filmed video, **Real Life: Remove Background** keeps the main person, and **Real Life:
    Isolate Each Person** selects everyone, each as a separate cutout.
  - For cartoons and drawn video, **Animation: Remove Background** keeps the main character, and
    **Animation: Isolate Each Character** selects every character, each as a separate cutout.
  - **Green Screen** and **Blue Screen** key out a coloured screen; **Pick Screen Colour** keys out
    the colour around the clip's edges at the playhead. Fine-tune the result in **Effect Controls**.
  - **Black Background** and **White Background** show a clip shot on black (sparks, smoke, light
    leaks) or on white over the clips below it. **Remove Black** makes black see-through.
  - **Click or Paint It Yourself** opens the **Remove Background** tool, for anything else: an
    animal, a car, or one person out of many.

  The Real Life and Animation choices use AI and follow the subject through the whole clip (see
  [AI add-ons and downloads](ai-add-ons.md)). With more than one cutout, **Effect
  Controls** lists them under **Remove Background**: click a name to show or hide that one.
- **Smooth Motion** fills in frames so slow motion plays smoothly (see *Speed* below).
- **Upscale** makes the picture sharper, and **Restore / Enhance Quality** cleans up noise, blur and
  compression. Both use AI; their settings open in **Effect Controls** (see
  [Sharper and smoother video](upscaling.md)).
- **Remove Object…** fills in an object you want gone. Draw a mask around it first with the Shape
  or Pen tool on the toolbar (or **Add mask** in the clip panel, see *Masks* below); the
  Content-Aware Fill panel then opens to make the fill.
- **Blur Faces**, and for clips with sound **Clean Up Voice…** and **Dub to English…**.
- **Open in Clip Viewer** shows the clip on its own in the **Clip Viewer**. Paint, clone, the Roto
  Brush and masks for **Remove Object…** work on the clip's own picture there. While a paint
  brush or the Roto Brush is chosen, double-clicking a clip does the same.

## Stabilizing a shaky clip

Right-click a shaky clip and choose **Stabilize**. Hollistic looks through the whole clip in the
background (the viewer shows how far it has got), then smooths out the shake. It moves, turns and
zooms the picture a little on every frame, but never bends it, and it doesn't zoom in and out
when the camera moves towards what you film (a camera on your chest while you breathe or ride a
bike).

To change the result, select the clip and open **Effect Controls**. The **Warp Stabilizer** shows
only the settings your choices use:

- **Smoothness**: higher keeps less of the camera's own movement.
- **Result**: **Smooth Motion** keeps the camera's move and takes away the shake; **No Motion**
  holds the camera still.
- **Method**: **Position** only moves the picture; **Position, Scale, Rotation** also turns and
  zooms it; **Perspective** and **Subspace Warp** also bend it, which can fix more shake but can
  look wobbly.
- **Preserve Scale**: on (the one-click default) keeps the zoom steady; turn it off to also take
  out zoom shake.
- **Framing**: how the moving edges of the picture are hidden. The default zooms in just enough;
  the status under **Analyze** says how much.

Changing **Method** or **Preserve Scale** doesn't look through the clip again. It works out the
new result from what was found, which takes a few seconds on a long clip; the status says
"Stabilizing with the new settings..." until it is done. Adding **Warp Stabilizer** from the
**Effects** panel instead of **Stabilize** starts with **Subspace Warp**.

## Fixing a removed background

After a Real Life or Animation choice in **Cut Out**, the **Remove Background** tool opens on the
clip. The same **Cut Out** menu is in the tool's options along the top of the window.
The cut-out person or object has a coloured outline in the viewer, and the tool's options run
along the top of the window.

1. Play the clip and stop on a frame where the cutout is wrong.
2. Paint over a missing part with **+ Brush**, or over something that shouldn't be there with
   **− Brush**. Press `[` and `]` to make the brush smaller or bigger.
3. Click **Fix Frame**. The frame you fixed becomes a guide and the cutout is tracked again from
   it. The small arrow next to **Fix Frame** picks the way: forward (the default), backward or
   both ways. The rest of the clip catches up after that.

**Click** picks a subject with a click or a box instead of a brush. **Force In** and
**Force Out** paint parts that must always or never be in the cutout, and **Refine Edge** paints
soft detail such as hair.

**Edge** changes the outline of the whole cutout: **Smooth** rounds off a jagged or flickering
outline, **Feather** softens it, **Shift** moves it out or in, **Choke** shrinks it, and
**Refine hair** gives soft, detailed edges all round (slower).

Once the whole clip is done, Hollistic keeps the finished cutout, so the clip plays back at full
speed. Painting a new fix brings the live cutout back until it is tracked again.

On graphics cards with 6 GB of memory or less, Remove Background uses its fast model. The same
choices are in **AI ▸ Cut Out**, with **Fix This Frame and Re-track** and the
**Freeze** that keeps the finished cutout.

## Speed

Right-click a clip and choose **Speed / Duration...**. In the **Clip Speed** window, type a new
**Speed** (in percent: 200 is twice as fast, 50 is half speed) or a new **Duration**. Leave
**Preserve audio pitch** on so voices don't sound high or low.

**Smooth Motion** fills in frames when a clip plays slower than it was filmed. It stays as it is
until you pick something: **Blend** mixes the frames next to each other, **Optical Flow** follows
the motion and looks smoother, and **AI** invents new frames and looks best but is slow. The clip panel above
**Effect Controls** has the same choice next to **Speed**.

You can also hold **Ctrl** and drag a clip's edge to speed it up or slow it down until it fits.

For smooth slow motion, see [Sharper and smoother video](upscaling.md).

## Masks

A mask shows only part of a clip. Select the clip, then click **Add mask** in the clip panel above
**Effect Controls** and pick a shape: **Rectangle**, **Rounded**, **Ellipse**, **Polygon** or
**Star**. The mask appears in the middle of the clip; drag its points in the viewer to fit it.
**Remove** takes the last mask off again. For your own shape, draw on the clip in the viewer with
the Shape or Pen tool. Feather, opacity and invert are in **Effect Controls**.

## Volume

- Select a clip: the clip panel above **Effect Controls** has a **Volume** setting in decibels
  (dB). 0 dB is the original level; -6 dB is about half as loud.
- Or drag the thin level line on the clip's sound bar up or down.
- To change the volume during a clip, click the level line to add a volume point, then drag the
  point up (louder) or down (quieter), or sideways to move it earlier or later. Add a few points
  to shape the volume, for example to lower music under a voice. Hover a point to see its level
  in dB. To remove a point, double-click it, or click it and press **Delete**. Dragging the line
  between the points moves all of them up or down together.
- To silence a clip, right-click it and choose **Mute Audio**.
- Each audio track also has its own volume in the track header on the left.

For music that should get quieter whenever someone speaks, choose
**Clip ▸ Timeline ▸ Duck Music Under Dialogue...**.

## Fades

Drag the small triangle in the top corner of a clip inward to fade it in (at the start) or out
(at the end). Picture and sound fade together; hold **Ctrl** to fade only the picture.

Or right-click the clip and choose **Fade In** or **Fade Out**.

## Transitions

A transition blends one clip into the next.

1. Open the **Effects** panel (**Window ▸ Effects**) and click its **Transitions** tab. Each tile
   shows its transition half way through.
2. Drag a transition onto the cut between two clips (or select the later clip and double-click
   the tile).

The tiles: **Cross Dissolve**, **Fade In** and **Fade Out**, **Dip**, **Dip to Black** and **Dip
to White**, then **Wipe**, **Push**, **Slide**, **Whip Pan** and **Cube** (each in four
directions), **Zoom In**, **Zoom Out**, **Cross Zoom**, **Spin**, **Blur Dissolve**, **Glitch**,
**Light Flash**, **Circle Open**, **Circle Close**, **Split Sideways**, **Split Up-Down** and
**Ripple**. The sound crossfades with every one of them. **Blur Dissolve** is a lens going out of
focus and back: bright points open into round discs, and the pictures change while both are
blurred.

A transition is made of ordinary keyframes and effects on the two clips (a zoom keys their
**Scale**, a blur adds **Bokeh Blur**, a glitch **Wave Warp** and **3D Glasses**). Change one of those effects yourself
and it is yours: the transition leaves it as you set it. If a clip already has keyframes of its
own on what a transition moves, the transition leaves that clip alone and shows a ⚠ by its name
on the timeline.

Or right-click a clip and choose **Add transition**: a dissolve goes on the cut after it (or before
it, for the last clip on a track). To change a transition's kind, length or curve, right-click
the transition itself on the timeline and use its **Transition** menu; **Remove Transition** is
in the clip's right-click menu. The length new transitions get is **Default Transition Length**
in the preferences (**Edit ▸ Preferences ▸ General...**, the **Editing** page).

Turn on **Auto Crossfade** on the **Sequence** tab of **Sequence Settings** (the gear on the
timeline's toolbar) to make a crossfade whenever you drop a clip a little over the end of the
clip before it.

## In and Out animations

Make a photo, title, chart or any clip come in and go out with movement, as in CapCut:

1. Select the clip on the timeline.
2. Choose **Window ▸ Animations** (or the **Animations** button on the Effects panel's
   **Transitions** tab). Pick the **In** or **Out** tab.
3. Click a tile. Each tile shows its animation; point at it to watch it play.

The animations: **Fade**, **Slide + Fade** (a short slide from or to any side), **Slide** (from or
to beyond the edge of the frame), **Zoom In**, **Zoom Out**, **Pop**, **Rise**, **Drop**, **Spin**,
**Blur** and **Wipe** (a clean reveal from any side; give it a few seconds to draw a chart line or
grow bars). **Auto length** uses each animation's own length; untick it to set your own.

An In animation starts at the clip's first frame and an Out animation ends at its last, wherever
the playhead is. They start from (or end on) the clip as you placed it, so a slow zoom you keyed
across the clip keeps playing. Click another tile to replace one, or **None** to remove it. The
clip's In and Out animations are also in the **Inspector**, at the end of the **Fade In** and
**Fade Out** rows: click one to change it or its length.

## Titles

1. Move the playhead to where the title should appear.
2. Click **Title** on the toolbar and pick **Title**, **Lower Third** or rolling **Credits**.
3. Type your words: a new title is ready to type in. Press **Escape** when you're done. To change
   the words later, double-click the title in the viewer.

A title is a clip like any other: move it, trim it, fade it. Change its font, size and color in
the **Text** panel (**Window ▸ Text**).

For a ready-made look, open the **Effects** panel (**Window ▸ Effects**), click its **Titles**
tab and click a style: titles such as **Boxed**, **Cinematic**, **Neon** or **Headline Bar**, and
lower thirds such as **Accent Bar**, **Two Tone** or **News Strip**. It lands at the playhead.
A style is a few text and shape clips on tracks above each other, linked so they move together,
each with a short entrance and a fade at the end. The words are ready to type over, and
double-clicking them in the viewer changes them later.

## Stickers and sound effects

Hollistic comes with its own stickers and sound effects. Open the **Effects** panel
(**Window ▸ Effects**) and click its **Sounds & Stickers** tab.

- **Sounds**: click the play button to hear one. Double-click it to add it at the playhead, or
  drag it onto the timeline. **Rain**, **Wind**, **Room** and **Street** are background sounds:
  put copies end to end and they run on without a gap.
- **Stickers**: double-click one to add it at the playhead.

Each one is an ordinary clip that you can move, trim and delete.

## Make a title follow something

A title, sticker, image or shape can follow something that moves in the video, such as a face, a
ball or a car.

1. Put the title on a track above the video. Move the playhead to where the object is easy to
   see, and place the title where it should be at that moment.
2. Select the title and choose **Clip ▸ Follow an Object...** (or right-click it and choose
   **Follow an Object...**).
3. If there are several clips under the title, click the one the object is in, at the top of the
   viewer.
4. In the viewer, drag a box around the object (or just click it).

Hollistic follows the object from the playhead to the end of the clips. It works in the
background: the viewer shows how far it got, with a **Stop** button. When it is done, the title
moves with the object, keeping its place next to it. It is one step to undo, and **Stop** changes
nothing. To fine-tune the result, open the tracker it used on the clip under the title in
**Window ▸ Tracker**.

## Adjustment layers

An adjustment layer changes everything below it. Click the adjustment button in the timeline
toolbar (or **Title ▸ Adjustment Layer**). It appears at the playhead on a free track above your
clips, as a purple striped clip. Drop an effect onto it, and every track under it changes for as
long as the clip lasts; clips on higher tracks stay as they are. Drag its ends to change how long
it lasts, and use **Fade In** / **Fade Out** to ease the effect in and out.

## Helpers, cameras and lights

Right-click an empty part of a track and choose **New**, then:

- **Helper**: an invisible clip. Parent other clips to it, and they move, turn and grow with it.
- **Camera**: a camera that looks at your 3D clips. Animate it to fly around them.
- **Light**: a light that shines on your 3D clips.

They go on the effects row at the top of the timeline, from the pointer's time. When a clip is
parented to another, a thin line links the two while you select the clip or point at it.

## Markers

Press **M** to put a marker at the playhead (or click **Marker** on the toolbar). Markers are handy
for cutting to music: play the song, tap **M** on the beat, then split your clips on the markers.

Hollistic can also find the beat for you. Right-click the music clip, choose **Audio**, then
**Detect Beats**, then **Beats and Downbeats**, **Every 2 Beats** or **Downbeats Only**. Markers
appear on the beats it finds.

## More tracks

**+ Video** and **+ Audio** in the toolbar's **…** menu add a track. In the track header on the left you can
hide a track (eye), mute it (speaker), lock it so it can't be changed, and rename it by
double-clicking its name.

More detail, for when you are comfortable: **Help ▸ Edit View Help...**.
