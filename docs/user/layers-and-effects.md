# Layers and effects

You can make most videos with the simple clip timeline alone. When you want more control (an
animated title, a color fix, a blurred background), Hollistic also has effects, keyframes and the
Inspector's detailed settings.

## Adding an effect to a clip

1. Open the **Effects** panel (**Window ▸ Effects**, Ctrl+5). It opens on **Essentials**, a short
   list of the most useful effects in groups (Color, Blur & Sharpen, Keying, Stylize and so on).
   Click **All effects** to see every effect by category.
2. Or type in its search box, for example *blur*, *brightness* or *glow*. The search always looks
   through every effect, whichever list is showing.
3. Drag the effect onto a clip on the timeline (or onto the picture in the viewer). Double-clicking
   an effect adds it to the selected clips.

Most creative effects start with a visible look, so you can see what they do; correction tools such
as **Levels** and **Curves** change nothing until you move a setting.

The effect's settings appear in the **Inspector** (**Window ▸ Inspector**, F3), which scrolls to
the effect you just added. Change a
number by dragging it left or right, or click it and type. To turn an effect off for a moment,
click the **fx** switch next to its name; to remove it, right-click its name and choose **Remove**.

For a shadow or an outline around a clip, a title or a sticker, add **Drop Shadow** or **Outline**
(both under Stylize in Essentials). A project made in an older version may have *layer styles*
(shadows, glows or strokes added another way) that the Inspector doesn't list: select the clip
and choose **Effects ▸ Remove Layer Styles** to take them off.

## Filters

The Effects panel's **Filters** tab shows colour filters (Warm, Cool, Vivid, Fade, Film, Vintage,
Black & White and more) as small pictures. Select one or more clips and click a filter to add it.
The filter shows in the **Inspector** under its own name: turn it off with its **fx** switch, or
right-click its name and choose **Remove**.

The [effect list](effects.md) names every effect, by category.

## The Inspector

Select a clip and the **Inspector**'s **Effect Controls** tab shows, from the top:

- the clip's In, Out, Duration, Speed, fades, track and masks;
- **Blend** (how the clip mixes with the clips under it), **3D** and **Motion blur**. Click
  **More** for **Parent** (the clip then follows another clip's moves), **Mask with** and **Use
  clip above as mask** (the clip shows only where another clip is, or where it is bright),
  **Keep sharp when scaled**, **Adjustment layer**, **Effects on** and the **Label** colour.
  To pick a parent, you can also drag the spiral next to **Parent** onto a clip on the timeline;
- the clip's own groups, each closed until you click its arrow: **Masks** (click the mask count
  next to **Add mask** to open them), **Text Animators** on a title, **Shapes** on a shape clip
  and **Camera Options** on a camera. Each mask has its mode, an **Invert** box, a lock, an eye to
  hide it and an **x** to delete it; right-click its name to rename, duplicate or move it.
  **Add ▸** adds an animator, a selector or a shape;
- the effects.

To find a setting, type part of its name in the **Find a setting** box at the top of **Effect
Controls**: only the matching settings stay, with the groups around them opened.

The **Properties** tab has the clip's position, scale, rotation and opacity, and a title's text.

Right-click the name of a setting for **Reset**, **Edit Value…** (numbers), **Separate
Dimensions** (Position), **Add Expression** and, once the setting has keyframes, the
**Keyframes** submenu (**Linear**, **Smooth**, **Hold**, **Easy Ease**) for all of them. An *expression* is a small formula that sets the value, for example
`time * 90` turns a clip a quarter turn every second. It appears in a box under the setting:
type it, then press Ctrl+Enter or click elsewhere. The **=** button turns it off and on, and
**Remove Expression** in the same menu takes it away.

## Keyframes on the timeline

A *keyframe* stores a setting's value at one moment; Hollistic moves smoothly from one keyframe to
the next. Click the stopwatch next to a setting in the **Inspector** to start animating it: the
first keyframe appears, and the clip's keyframe rows open on the timeline at that setting.

When you select a clip that has keyframes, a **Keyframes** strip appears under its track, with a
diamond wherever one of its settings changes. Click the arrow at its left to show one row per
animated setting (for example *Transform · Opacity* or *Gaussian Blur · Blurriness*).

- Click a diamond to select it. Shift-click or Ctrl-click adds more diamonds, or takes one out.
- Drag across empty space in the rows to select every diamond inside the box.
- Click a setting's name to select all of its keyframes. The small diamond next to the name adds
  a keyframe at the playhead, or removes the one that is there.
- Drag a diamond to move the selected keyframes. They move in whole frames and snap to the
  playhead, clip edges, markers and other keyframes while **Snap** is on; hold Shift to move them
  freely.
- Alt+Left and Alt+Right move the selected keyframes one frame earlier or later.
- Right-click a diamond for **Easy Ease**, **Easy Ease In**, **Easy Ease Out**, **Linear**,
  **Bezier**, **Toggle Hold Keyframe**, **Keyframe Velocity…**, **Time-Reverse Keyframes**,
  **Copy**, **Paste** and **Delete**. Double-click a diamond to type its value.
- The shape of a diamond shows how it moves: a diamond is a straight change, an hourglass eases
  in or out, and a square holds the value until the next keyframe.
- A thin line in each row shows how the setting's value rises and falls between its keyframes,
  low at the bottom of the row and high at the top. A setting with several numbers, such as
  Position or Scale, draws one faint line for each number that changes (red for the first, green
  for the second, blue for the third).

Double-click a setting's name in **Effect Controls** to open the clip's keyframe rows at that
setting. With a clip selected, P (position), R (rotation), T (opacity), A (anchor point), E
(effects), F (mask feather) and U (every animated setting) do the same; click the error strip under
the viewer to go to an expression that has a problem.

Ctrl+C, Ctrl+V, Delete and Alt+Left / Alt+Right act on the selected keyframes after you clicked in
the keyframe rows, even if clips are selected too. Click a clip to work with clips again. To copy
keyframes to another clip: select them, press Ctrl+C, click the other clip, move the playhead to
where they should start and press Ctrl+V.

### Choosing how a keyframe changes

Right-click a diamond and choose **Curve After Keyframe** (the change from this keyframe to the
next one), **Curve Before Keyframe** (the change from the previous keyframe to this one) or
**Curve on Both Sides**, then a curve:

- **Linear**: a steady change.
- **Smooth**: starts or stops gently (the same as **Easy Ease**).
- **Slow** and **Very Slow**: a longer, softer start or stop.
- **Fast** and **Very Fast**: moves quickly next to the keyframe and more slowly further away
  from it.
- **Overshoot**: before a keyframe, goes past its value and settles back; after a keyframe, pulls
  back a little before it moves. A clip's Position moves along a path it can't leave, so there it
  waits at the keyframe for a moment instead.
- **Hold**: after a keyframe, keeps its value until the next keyframe; before a keyframe, keeps the
  previous value until this one, then jumps.

The curves fit any setting and any distance between keyframes, because Hollistic works them out
from the keyframes next to the one you chose. They act on every selected keyframe, and one
**Undo** takes them back. The same choices are in **Clip ▸ Keyframes ▸ Curve After Keyframe**,
**Clip ▸ Keyframes ▸ Curve Before Keyframe** and **Clip ▸ Keyframes ▸ Curve on Both Sides**.

## Shaping an animation with Curves

Keyframes move a setting from one value to another. The **Curves** panel shows how that change
happens over time, and lets you make it start or stop gently.

1. Select a clip that has keyframes on the timeline.
2. Choose **Window ▸ Curves**, or press Shift+F3 on the timeline.
3. The **Graph** tab draws each animated setting as a line, with a small square for each
   keyframe. Click a keyframe to select it, then drag one of its yellow handles: a longer handle
   makes the change start or end more slowly.
4. Click **Speed** to see how fast the setting changes, and **Value** to see its value again.
   Right-click a keyframe for more choices, such as **Easy Ease** or **Linear**.
5. The **Ease** tab has ready-made eases. Select two keyframes, then click a preset.

In the **Inspector**, the small curve next to an animated setting opens Curves on its **Ease**
tab, for the two keyframes around the playhead.

To speed a clip up or slow it down smoothly, right-click it on the timeline and choose
**Edit Speed Curve**. Curves shows the clip's speed as a line, where 100 % is normal speed.
Select a keyframe and drag its handles up to play faster or down to play slower.
