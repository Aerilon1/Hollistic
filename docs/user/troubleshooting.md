# When something goes wrong

## Playback is slow or stutters

Video editing is hard work for a PC. Try these, from the quickest:

1. **Lower the preview quality.** Pick **Half** or **Quarter** in the viewer's preview quality
   menu (under the picture), or choose **View ▸ Resolution ▸ Half** (Ctrl+Shift+J) or
   **Quarter** (Ctrl+Alt+Shift+J). Only the preview changes; your export stays sharp.
2. **Let it prepare.** Play the part once, or wait a moment: Hollistic prepares frames when you
   are idle (**View ▸ Preview ▸ Cache Frames When Idle**), and the second time plays
   smoothly.
3. **Turn on Lower Resolution When Playback Can't Keep Up** in the preferences
   (**Edit ▸ Preferences ▸ Previews...**).
4. **Save heavy effects for last.** Upscaling, frame interpolation, voice isolation and many
   effects slow playback down. Add them near the end.
5. **Close other programs**, especially browsers with many tabs and games.
6. **Make proxies of large clips.** Select 4K or phone clips in the **Media** panel and choose
   **File ▸ Proxies ▸ Make Proxy (Half Size)**. Hollistic then plays a smaller copy while you edit;
   your export still uses the originals. See *Phone videos and slow PCs* in
   [Bringing in your media](importing.md).
7. **Let the graphics card decode video.** In **Edit ▸ Preferences ▸ Import...**, keep
   **Hardware Decoding** on **Automatic**: H.264 and HEVC clips are then decoded by the graphics
   card (an NVIDIA card first, any other card through Windows) instead of the processor. If a clip
   shows wrong colours or garbled frames, try **NVIDIA only**, **Windows (Media Foundation)** or
   **Off**; the choice applies to clips Hollistic opens after the change. HEVC on a
   non-NVIDIA card needs Microsoft's *HEVC Video Extensions*.

**View ▸ Show Playback Stats** shows how fast frames are being drawn.

## Hollistic says memory is low, or the PC slows down

- Save your work, then choose **Edit ▸ Purge ▸ All Memory** to free the memory Hollistic keeps
  for previews.
- In the preferences, page **Memory & CPU**, raise **RAM Reserved for Other Applications**, or
  set **Load Preset** to **Small**.
- Close projects and programs you aren't using, and restart Hollistic after very long sessions.

Hollistic also watches the PC's memory by itself:

- **Low memory: preview caching paused** means the PC is running short. Hollistic keeps fewer
  finished frames in memory and stops preparing frames in the background until there is room
  again. Playback may be less smooth; nothing is lost.
- **Very low memory: caches were reduced** means it got worse. Hollistic frees what it can and,
  when there are unsaved changes, saves a spare copy of your project (the message then ends with
  **your work was auto-saved**; see auto-save in [Settings worth knowing](preferences.md)). While
  memory stays this low, new changes are saved again within about ten seconds. Save your work
  and close other programs.
- **Memory is back to normal: preview caching resumed** means all is well again.

How much memory Hollistic keeps for previews already follows how much RAM the PC has, so a PC
with 8 GB is not filled up.

A frame too big for this PC's memory (a composition many thousands of pixels wide) is not
drawn at full size: the message says how big it is. Lower the preview or export resolution.

## Missing media (offline clips)

A project remembers where each video, sound and picture is. If you move, rename or delete those
files, or open the project on another PC, Hollistic can't find them. When you open the project,
a message says how many items are missing.

1. Choose **File ▸ Relink Missing Media...**.
2. Pick the folder where the files are now. Hollistic searches it and the folders inside it, and
   connects every file it recognizes.
3. For a file it didn't find, select it in the **Media** panel and choose
   **File ▸ Replace Media ▸ File...**, then pick the file yourself. Other missing files that
   moved together are found at the same time.

**File ▸ Find Missing ▸ Media** selects the missing items in the **Media** panel.

Tip: keep a project and its media in one folder. If you move that whole folder, Hollistic finds
the files in their new place by itself.

## Hollistic closed unexpectedly

Start it again. If there is a recent auto-save, the **Recover Project** window offers
**Open Auto-Save**, **Open Last Saved Project** or **Don't Recover**. See auto-save in
[Settings worth knowing](preferences.md).

If a single action fails, Hollistic usually shows an error and keeps your project open: save it
under a new name right away.

## Logs and crash reports

If you ask someone for help, these files help them see what happened:

- **The log**: Hollistic writes a new log file every time it starts, and keeps the logs of the two
  runs before (so the log of a run that crashed is still there). **Help ▸ Reveal Logging File**
  opens the folder.
- **Help ▸ Enable Logging** keeps a longer log across many starts, for a problem that comes and
  goes.
- **Crash reports**: when an action crashes, Hollistic saves a small report of the steps that led
  to it in the *Repros* folder inside the settings folder (see below). If Hollistic itself closes
  unexpectedly, a report is saved in *Logs\Crash Reports* there.
- **Help ▸ System Compatibility Report...** lists your Windows version, processor, memory and
  graphics card, and any problems Hollistic sees with them.

## Where Hollistic keeps its files

You can paste a folder name like *%APPDATA%\Hollistic* into the address bar of a folder window to
open it.

- **Settings, keyboard shortcuts, recent projects, My Assets, logs and crash reports**: in
  *%APPDATA%\Hollistic*. This is the settings folder.
- **The caches** (finished preview frames, audio waveforms, converted audio): in
  *%LOCALAPPDATA%\Hollistic*, unless you chose another folder in the preferences (page **Disk**). The folder can grow up to the disk cache
  limit: a tenth of the free space on its drive, at most 30 GB (**Maximum Disk Cache Size** on that
  page). Empty it with **Edit ▸ Purge ▸ All Disk Cache...** or **Empty Disk Cache** on the **Disk**
  page. It is always safe: the files are made again when needed.
- **Logs**: in the *Logs* folder of the settings folder. The AI tools' own log is in
  *%LOCALAPPDATA%\Hollistic\logs*.
- **Voice-overs** recorded before the project is saved: in *Voice-overs* in the settings folder. Once the
  project is saved, new ones go to a *Voice-overs* folder next to it.
- **The help pages**: written to a *Hollistic Help* folder in Windows' temporary files each time
  you open them.
- **AI add-ons** you downloaded: in the *models* folder of the settings folder, unless you chose
  another folder with **Change folder...** in **Help ▸ AI Add-ons...**, which shows the folder in
  use. Remove add-ons there, not by deleting files by hand.
- **Your projects and media**: wherever you saved them. Hollistic doesn't move or copy them.

**The portable version** (a Hollistic folder you run without installing; it has a file named
*portable.txt* next to the program) keeps everything in its own folder instead: settings, logs and
voice-overs in *HollisticData* next to the program, the caches in *HollisticData\Cache*, and the AI
add-ons in *models*.

## An AI add-on won't download

- **The Download button is off and says there isn't enough space**: the drive needs room for the
  files plus some to spare. Free up space, or click **Change folder...** in **Help ▸ AI Add-ons...**
  and choose a drive with more room.
- **It says *Failed* with a reason**: check the internet connection and click **Retry**. A download
  that was cut off or arrived damaged is thrown away and starts again.
- **It says *Not available***: that part can't be used on this PC (most AI add-ons need an NVIDIA
  graphics card) or can't be downloaded. Editing, effects and export are not affected.

## Moving or backing up Hollistic

- **To back up your settings**, close Hollistic and copy the settings folder (*%APPDATA%\Hollistic*;
  in the portable version *HollisticData*).
- **To move Hollistic to another PC**, install it there, then copy your settings folder into the same
  place. The portable version doesn't need installing: close it and copy the whole folder. To make
  that copy smaller, empty the caches first (**Edit ▸ Purge ▸ All Disk Cache...**).
- **To update Hollistic**, run the newer installer. Your settings and projects are kept.
- **To back up a project**, copy the project file *and* the media it uses. Keeping each project
  in its own folder with its media makes this easy. **File ▸ Collect Files...** does it for you:
  choose a new folder name, and Hollistic copies the project and every media file it uses into it
  (the media go in a *(Footage)* folder inside). Open the copied project from that folder.
- **To remove Hollistic**, use *Settings > Apps* in Windows. Your settings, downloaded add-ons and
  caches stay in the two folders named above, so a later install finds them again; delete those
  folders to remove everything. To remove the portable version, delete its folder.

## The help pages don't open

Help ▸ Hollistic Help writes this guide into a *Hollistic Help* folder in Windows' temporary files
and opens it in your web browser. If nothing opens, check that a web browser is installed and set
as the default app for web pages.
