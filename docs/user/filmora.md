# Opening Filmora projects

If you started a video in Filmora, Hollistic can bring the timeline over so you can keep working.

## How to open one

Any of these works:

- On the Home screen, click **Open a Filmora project**.
- Choose **File ▸ Import Filmora Project...**.
- Open or drop the Filmora project file (it ends in `.wfp`) like any other file.

Hollistic makes a **new, untitled project** from it. Your Filmora file is never changed: when you
save, Hollistic asks for a new name and saves a Hollistic project (`.ecproj`).

## Which Filmora versions

Projects saved by **Filmora 9 or newer** open.

A project from **Filmora 9 or 10** brings over less than one from Filmora 13 or newer. What
carries over: the clips with their
trims, speed and reversed clips, opacity, position, size, rotation and crop, volume and fades,
dissolves, and titles. What doesn't, and is listed in the **Filmora Project** window: pan and
zoom, chroma key, the color panel's settings, audio effects, the effects of effect clips and
title animations.

## What carries over

- your tracks and clips, in the same places, with their trims
- clip speed (a speed ramp plays at its average speed) and reversed clips
- position, size, rotation, flips, crop and opacity
- clip volume, mute and fades
- transitions (most become a cross dissolve; a dip to black stays one, as does a **Fade**
  transition from Filmora 9 or 10)
- titles, with their words, font, size, colors and outline (their position may be slightly off)
- compound clips, as nested sequences in a *Nested Sequences* folder
- adjustment layers and effect clips, as adjustment layers on the same track and at the same
  times (see *Adjustment layers* in [Editing on the timeline](editing-basics.md)). Their Filmora
  effects don't come with them: put Hollistic effects on them instead.

## What doesn't carry over

- Filmora effects, filters, masks and color adjustments
- animation: keyframes keep only one value, pan and zoom doesn't move (at most its first framing
  is kept), and clip animations other than fades are dropped
- subtitle clips
- sound settings beyond volume: balance, ducking, pitch, equalizer, noise reduction, audio effects
- title shadows, glows, backgrounds, gradients, curved text, templates and title animations
- Filmora's own stock media (music, stickers and clips that came with Filmora)

When something was left out, a **Filmora Project** window lists what and how often, so you know
what to redo. You can rebuild most of it with Hollistic's own tools: effects (see
[Layers and effects](layers-and-effects.md)), transitions and titles (see
[Editing on the timeline](editing-basics.md)), and captions (see
[Captions, translation and dubbing](captions.md)).

## Missing media

If a video or sound file the project uses isn't on this computer (or has moved), Hollistic still
makes the clip, in the right place and length, but marks it *offline*. The **Filmora Project**
window lists these files. To connect them again, see *Missing media* in
[When something goes wrong](troubleshooting.md).
