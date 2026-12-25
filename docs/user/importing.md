# Bringing in your media

Before you can edit a clip, Hollistic needs to know about it. This is called *importing*. Importing
doesn't copy or change your files: Hollistic remembers where they are.

## Ways to import

- **Drag and drop**: drag files from a folder on your computer onto the timeline or the
  **Media** panel.
- **The menu**: choose **File ▸ Import Media...** (Ctrl+I) and pick one or more files.
- **An empty timeline** shows *Drag media here, or* with an **Import...** button.
- **The Media Browser** tab of the **Media** panel (**Window ▸ Media**) lets you look through your folders inside
  Hollistic. Double-click a file to import it, or drag it onto the timeline.
- **File ▸ Import Recent Media** lists files you imported before.

When you drop a clip on the timeline, it goes where you drop it. If the clip has sound, its
picture and its sound arrive together as one clip.

## What Hollistic can open

- **Video**: MP4, M4V, MOV, MKV, WebM, AVI and MXF
- **Sound and music**: WAV, MP3, M4A, AAC, FLAC, OGG, Opus and AIFF
- **Pictures**: PNG, JPEG, GIF, WebP, TIFF, BMP and Photoshop (PSD) files, plus SVG and PDF

## Clips of a different size

If a clip's picture is not the same shape or size as your project (a phone video in a widescreen
project, say), Hollistic scales it to fit inside the frame. You can change this in the
preferences (**Edit ▸ Preferences ▸ General...**), on the **Editing** page, under
**Scale Clips to Sequence**: **Fit** shows the whole picture
(with bars at the sides if needed), **Fill** fills the frame and crops the edges, **None** keeps
the clip at its own size.

## Phone videos and slow PCs

Large or very high-resolution videos (4K from a phone, for example) can make playback stutter on
an ordinary PC. A *proxy* helps: a smaller copy of the clip that Hollistic plays while you edit.
Your export always uses the original file, at full quality.

1. In the **Media** panel, select one or more clips (hold Ctrl to pick several).
2. Right-click one of them and choose **Proxies**, then **Make Proxy (Half Size)**. Or use
   **File ▸ Proxies ▸ Make Proxy (Half Size)**. **Make Proxy (Quarter Size)** makes an even
   smaller copy, for very slow PCs.
3. Hollistic makes the proxy in the background. **Window ▸ Progress** shows how far it is, and
   you can cancel it there. You can keep editing meanwhile.

When a clip has a proxy, a small square shows next to its name in the **Media** panel: filled
when the proxy is used, empty when it is not. Click the square to switch it for that clip.
**File ▸ Proxies ▸ Use Proxies** switches every proxy on or off at once, and
**File ▸ Proxies ▸ Remove Proxy** removes the selected clips' proxies.

Proxies are kept with your other cache files (the **Disk Cache Folder** on the **Disk** page of
the preferences) and are remembered when you save the project. If a proxy file is deleted (when
you clear the cache, for example), Hollistic simply plays the original again; make the proxy
again if you need it.

To have Hollistic make proxies by itself, turn on **Make proxies for heavy clips on import** on
the **Import** page of the preferences. It then makes one for every clip you import that is 4K or
larger, 10-bit HEVC (common on newer phones) or variable frame rate. **Proxy Size** on the same
page sets the size it uses.

See also *Playback is slow or stutters* in [When something goes wrong](troubleshooting.md).

## Variable frame rate videos

Phones and screen recorders often save *variable frame rate* videos: the number of pictures per
second changes while recording. Hollistic notices this when you import such a video (the Media
panel shows its frame rate as *variable*) and shows each picture at the moment it was recorded,
so the picture stays in step with the sound, while you edit and in your export.
