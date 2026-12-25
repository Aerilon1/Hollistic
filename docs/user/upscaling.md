# Sharper and smoother video

Hollistic can use AI to make small or old videos sharper (*upscaling*) and to invent the frames
in between for smooth slow motion (*frame interpolation*). Both are slow on an ordinary PC and
work much faster with an NVIDIA graphics card. They use AI models: see
[AI add-ons and downloads](ai-add-ons.md).

## Make one clip sharper

1. Right-click the clip on the timeline and choose **Upscale** (or choose **AI ▸ Upscale**). If the
   clip is noisy, blurry or blocky, apply **Restore / Enhance Quality** first so noise is cleaned
   before upscaling.
2. Adjust the settings in **Effect Controls**:
   - **Model**: pick **Auto**, a *Live action* model for camera footage, an *Animation* model for
     cartoons (*Fast* models are quicker, *Best* models look better), or **Classic (no AI)** (which
     runs quickly with no download).
   - **Scale**: **Auto** (matches how much larger the clip is drawn), **2×**, or **4×**.
   - **Placement**: **Keep size** sharpens the clip at its current timeline size; **Expand** enlarges
     the clip on screen by the upscale factor (for example, 1080p × 2 fills a 4K timeline).

To clean up source footage before effects run, select it in the **Media** panel and choose
**File ▸ Clip Properties ▸ AI Processing...** to add restoration steps (**Denoise**, **Sharpen**,
**Deblur** and more).

Models that aren't on your computer can be downloaded from **Help ▸ AI Add-ons...** (or via the
Download button when prompted). **Classic (no AI)** works without any download.

## Make the whole video bigger on export

To leave previews fast at your timeline's size and upscale the finished frame when you export, open
the **Export** window, expand **Advanced**, and pick an **AI upscale** option (**Auto**, a specific
model, or **Classic (no AI)** at **2×** or **4×**). See [Exporting your video](exporting.md).

## Smooth slow motion

When you slow a clip down (see *Speed* in [Editing on the timeline](editing-basics.md)), each frame
is shown several times and the motion can look jerky. Slowing a clip down doesn't turn on
**Smooth Motion** by itself. For smoother motion:

1. Right-click the slowed-down clip.
2. Choose **Smooth Motion** and then **AI**.

Hollistic now invents the in-between frames. **Blend** and **Optical Flow** are quicker, non-AI
ways to smooth motion; **Off** turns it off again. The same choices are in **AI ▸ Smooth Motion**.

A clip whose frame rate differs from the timeline's starts with **Blend** on. To change that, turn
off **Smooth Motion for Mismatched Clips** on the **Editing** page of the preferences.

Upscaling and interpolation make playback slower. Turn them on near the end of your edit, or
lower the preview resolution while you work (see [When something goes wrong](troubleshooting.md)).
