# Recording your screen or webcam

Record your whole screen, one window or your webcam, with your microphone, and the recording lands
on the timeline at the playhead, ready to edit. Screen recording works on Windows 10 (version 1903
or later) and Windows 11.

## Record the screen or a window

1. Put the playhead where the recording should start.
2. Choose **File ▸ Record ▸ Screen...**. You can also click **Rec Screen** on the timeline's
   toolbar (when the window is narrow it is in the menu behind the **...** button at the toolbar's
   end), or right-click an empty part of the timeline and choose **New ▸ Screen Recording…**.
3. Choose what to record at the top: **Whole screen** or **One window** (**Webcam** is described
   below). Pick the screen or the window in the list. If you just opened the app you want to record, click **Refresh**.
4. Tick **Microphone** to record your voice, and pick the microphone. Tick **Record the
   computer's sound** to record what your speakers play too (the sound of a video or a game).
5. Choose the options below.
6. Click **Record** (or press Enter). With **Count down 3-2-1 before recording** ticked you get three
   seconds to get ready.
7. Do what you want to record. A small **Hollistic is recording** window with the time and a
   **Stop** button stays on top of your other apps.
8. Click **Stop** in that small window or in the recorder (or press Enter or Esc in the recorder).
   **Discard** throws the recording away.

The options:

- **Show the mouse pointer**: the pointer is in the recording.
- **Leave Hollistic out of the recording** (whole screen only): Hollistic's own windows, the
  recorder and the small Stop window don't appear in the recording, so you see them but your
  viewers don't. Untick it to record Hollistic itself.
- **Size**: the largest picture. A bigger screen is made smaller, keeping its shape.
  **1080p (Full HD)** suits most videos; **720p** makes smaller files and is lighter for the
  computer; **The source's own size** keeps every pixel.
- **Frame rate**: **30 fps** for most recordings, **60 fps** for fast games.

When you record one window, only that window is recorded, even when other windows cover it. A
minimized window sends no picture: restore it first. If the window is closed while you record, the
recording stops and everything up to that moment is kept.

## Record your webcam

1. Put the playhead where the recording should start.
2. Choose **File ▸ Record ▸ Webcam...** (or right-click an empty part of the timeline and choose
   **New ▸ Webcam Recording…**).
3. Pick the camera under **Camera** and the microphone under **Microphone**. If you just plugged
   the camera in, click **Refresh**.
4. Click **Record**. A small picture of what the camera sees shows while it records.
5. Click **Stop**.

The camera records at its best size no larger than the **Size** you choose.

## Where the recording goes

The recording goes on the timeline where you started, on the first video and sound tracks that are
empty at that spot, so it never covers or moves your other clips. It is selected, ready for the
next step. **Edit ▸ Undo** (Ctrl+Z) takes it off the timeline again.

Each recording is an MP4 file named `Screen recording 1.mp4` (or `Webcam recording 1.mp4`) and so
on, in a `Recordings` folder next to your saved project. If the project isn't saved yet, the
recorder says which folder it uses instead (Hollistic's own data folder).

Hollistic writes the file while it records, so long recordings don't fill your computer's memory.
It uses the NVIDIA video encoder when your graphics card has one, which keeps the computer free for
what you are recording. If the computer can't keep up, some frames are skipped and the recorder
says how many; choose a smaller **Size** or **30 fps** to avoid it.

## If something goes wrong

- **No camera found**: plug one in or switch it on, then click **Refresh**.
- **Windows is blocking the camera**: open the Windows Settings app, go to Privacy & security >
  Camera, turn on "Camera access" and "Let desktop apps access your camera", then try again.
- **Couldn't open the camera**: close other apps that use the camera (a call), then try again.
- For microphone problems, see [Recording and cleaning up a voice-over](voice-over.md).
- If the disk fills up while you record, the recording stops and everything up to that moment is
  kept and put on the timeline.
- If you close Hollistic while you record, the recording is finished and kept in the `Recordings`
  folder; bring it in with **File ▸ Import Media...**. If Hollistic or the computer crashes while
  you record, that recording's file can't be played.
