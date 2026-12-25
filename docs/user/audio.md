# Cleaner sound

Good sound matters as much as a good picture. These tools help with voices recorded in noisy
places, long pauses and "um"s.

## Record and clean up a voice-over

- **Record** on the timeline's toolbar records your voice from a microphone onto the timeline
  at the playhead.
- **Clean Up Voice** on the toolbar (or right-click a clip) makes a voice recording as loud as
  YouTube videos, turns down background noise, shortens long pauses and adds bass and treble, in one
  step.

See [Recording and cleaning up a voice-over](voice-over.md) for both.

## Isolate a voice

**Isolate Voice** keeps the speech and takes away background noise, music and room echo.

1. Select the clip on the timeline.
2. Choose **AI ▸ Isolate Voice**.

Hollistic adds a **Voice Isolation** effect to the clip and processes the sound in the background;
until it is done, the clip plays its original sound. In **Effect Controls** you can change:

- **Mode**: **Fast** (the default), **Best** (slower, cleaner) or **Music** (separates a voice
  from music).
- **Isolation Amount**: lower it to keep a little of the background so the voice sounds natural.
- **Output**: **Voice**, **Background** (everything except the voice) or **Both**.

Voice isolation uses AI models (see [AI add-ons and downloads](ai-add-ons.md)).

## Remove silence

1. Select the clips (or none, for every clip with sound).
2. Click **Remove Silence** on the timeline's toolbar, or choose
   **AI ▸ Remove Silence...**.
3. The parts that will be cut are shown in red on the timeline. Move the **Threshold** and
   **Minimum silence** sliders until only the pauses you want gone are red.
4. Click **Apply**. It is one step to undo.

This doesn't need any AI download.

## Remove filler words

**AI ▸ Remove Filler Words...** finds words like "um" and "uh" and cuts them out. It
needs to know what was said, so a clip without captions gets a **Transcribe** button first. Tick
the words to remove and apply.

## Even volume

- **Clip ▸ Audio ▸ Normalize Audio...** (or right-click a clip, then **Audio**, then **Normalize Audio…**) makes a
  clip's loudness match a target level. In its window, choose **Loudness (LUFS)** (how loud it
  sounds) or **Peak** (the loudest moment), and set the **Target**.
- **Clip ▸ Timeline ▸ Duck Music Under Dialogue...** lowers the music whenever someone
  speaks.
- When you export, the **Loudness** choice under **Advanced** in the **Export** window can set
  the whole video to a standard level (see [Exporting your video](exporting.md)).

## The audio mixer

Choose **Window ▸ Audio** and click the **Mixer** tab. It has a strip for each audio track and a
**Master** strip for the whole video.

- Drag a strip's slider up or down to make it louder or quieter. Double-click it to go back to
  0 dB.
- On a track's strip, drag the pan control to move the sound left or right, and use **Mute** or
  **Solo** to silence a track or to hear it alone.
- Click **+** on a strip to add an audio effect to everything on it.

## Change the volume during a clip

The thin blue line on a clip's sound bar is its volume. To make one part louder or quieter (for
example, music that dips while someone talks):

1. Click the line where the change should start: a volume point appears. Click again where it
   should end, and once more at each place the volume should change.
2. Drag a point down to make the sound quieter there, or up to make it louder. Drag it sideways
   to move it earlier or later. Hover a point to see its level in dB.
3. To remove a point, double-click it, or click it and press **Delete**.

Each new point and each drag is one step to undo. Dragging the line between the points moves the
whole line, points and all. See also [Editing on the timeline](editing-basics.md).
