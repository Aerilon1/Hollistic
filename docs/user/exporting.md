# Exporting your video

*Exporting* turns your project into a video file you can watch, upload or send.

## The quick way

1. Click **Export** at the right end of the timeline's toolbar, or choose **File ▸ Export...**
   (Ctrl+M).
2. The **Export** window shows what you will get, for example
   *1920x1080, 30 fps … H.264 + AAC*, and about how big the file will be.
3. Type a **Name** for the file and choose where to save it next to **Save to** (**Browse…** to
   pick a folder and name).
4. Click **Export**.

The window shows a progress bar while it works. Click **Hide** to keep editing: the timeline's
**Export** button then reads *Exporting 42 %*; click it to see the progress again.
**Cancel export** stops it. When it is done, the window says **Done**, or **Done with warnings**
and what went wrong (for example footage that is missing).

## Choices in the Export window

- **Preset**: one click for a common place to upload. **YouTube 1080p**,
  **Shorts / TikTok / Reels (9:16)** and **Instagram** set the format, size, frame rate and
  loudness together. Change any of them afterwards if you like.
- **Format**: the kind of file. **MP4 (H.264)** plays everywhere and is right for almost
  everything. **MP4 (HEVC)** makes smaller files at the same quality, **WebM** suits websites,
  **Animated GIF** makes a short silent loop, **Audio only (WAV)** saves just the sound, and
  **ProRes** is for editing the video further in another program.
- **Resolution**: **Original** keeps your timeline's size; **4K**, **1080p**, **720p** and **480p**
  make the video that size (a vertical video keeps its shape).
- **Frame rate**: **Original**, or **24**, **30** or **60** frames per second.
- **Quality**: **Recommended** is the best choice for most videos. **Low** makes a smaller file,
  **High** a larger, sharper one.
- **Range**: the **Whole video**, or only the **Marked range** (the part marked on the ruler).
- **Use GPU encoder**: with an NVIDIA graphics card, the card's video encoder makes MP4 files much
  faster. Turn it off only if an export looks wrong. Without an NVIDIA card it stays off.

If you made a vertical version (see [Vertical and square videos](vertical-video.md)), open that
timeline and export it the same way.

## Advanced choices

Click **Advanced** to see more:

- **Bitrate**: tick **Set by hand** to choose the exact bitrate in Mbps instead of the Quality.
- **Key frames**: how often the file has a full picture. **Automatic** suits almost everything.
- **Sample rate** and **Channels** (stereo or mono) for the sound.
- **Loudness**: makes the whole video a standard loudness. **−14 LUFS (streaming)** suits YouTube,
  TikTok and other video sites; **−16 LUFS (podcast)** is a little quieter. **Off** leaves the
  sound as it is.
- **AI upscale**: makes every frame sharper and 2 or 4 times larger. It needs the Upscale add-on
  (see [Upscaling](upscaling.md)) and makes the export much slower.
- **Chapters**: turns your markers into chapters in MP4 and ProRes files.

## Where the file goes

Unless you pick a folder, the video is saved next to your project file. You can set a fixed
folder in the preferences: **Edit ▸ Preferences ▸ Export...**, **Default Output Folder**.

When the export is done, **Open video** plays the file and **Open folder** shows where it is.

Several exports wait in a list and run one after another. **Open queue** in the Export window
shows that list.

## Faster exports

- With an NVIDIA graphics card, keep **Use GPU encoder** on: it is much faster.
- When **Cache Frames When Idle** has already drawn your video in the background, the export uses
  those frames instead of drawing them again.
- Effects, upscaling and frame interpolation take time to draw: an export with many of them is
  slower than playback suggests.
- The first export of a project with heavy effects can sit near the start for a little while:
  Hollistic tries its first frames on the graphics card and on the processor, and uses the faster.
- Keep the PC plugged in and avoid running other heavy programs while exporting.

## Just a still picture

To save the frame at the playhead as a picture, choose **File ▸ Save Frame As...**.
