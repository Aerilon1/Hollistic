# Settings worth knowing

Hollistic has many settings, but you only need a few. Open them with
**Edit ▸ Preferences ▸ General...** (Ctrl+Alt+;) and pick a page on the left. Click **OK** to keep
your changes or **Cancel** to forget them.

## Auto-save (page: Project)

Hollistic saves a spare copy of your project while you work, so a crash or power cut costs you at
most a few minutes.

- **Automatically Save Projects** is on, with **Save Every** 5 minutes. Raise it if saving
  interrupts you on a very large project.
- **Maximum Project Versions** (5) is how many older copies are kept.
- The copies go in a folder named *Hollistic Auto-Save* next to your project, as
  *Name auto-save 1.ecproj* and so on. Open one with **File ▸ Open Project...** if you need it.

If Hollistic didn't close properly last time, it offers the latest auto-save the next time it
starts (the **Recover Project** window). This is set on the **Startup & Repair** page.

## Disk cache (page: Disk)

To play smoothly, Hollistic keeps finished frames on the disk.

- **Maximum Disk Cache Size** is 30 GB, but while you leave it there the cache uses at most a
  tenth of the free space on its drive. On a small or nearly full disk, lower it.
- **Disk Cache Folder** is where they go: in *%LOCALAPPDATA%\Hollistic* unless you choose another
  folder (in the portable version, *HollisticData\Cache*). If you have a second, faster or larger drive, choose a folder there.
- **Empty Disk Cache** frees the space now. It is always safe: the frames are made again when
  needed.

**Edit ▸ Purge** has more ways to free memory and disk space, including **AI Caches...** for the
results of AI tools.

## Memory (page: Memory & CPU)

**Load Preset** decides how much of your PC Hollistic may use. **Automatic** is right for most
PCs. **RAM Reserved for Other Applications** (6 GB) keeps memory free for your other programs;
if you run a browser or a game at the same time, raise it.

The memory Hollistic keeps for previews follows your PC: with less RAM it keeps less, so a PC
with 8 GB isn't filled up. A size you set yourself on this page is kept as you set it. When the
PC runs low on memory, Hollistic uses less on its own for as long as it lasts (see
[When something goes wrong](troubleshooting.md)).

## Preview speed (page: Previews)

- **Cache Frames When Idle** (on) prepares frames while you aren't doing anything, so playback is
  smoother afterwards.
- **Lower Resolution When Playback Can't Keep Up** (off): turn it on if playback stutters.
- **Fast Previews (Draft 3D, Faster Effects)** (off): makes previews of heavy effects faster but rougher.

## Starting up (page: Startup & Repair)

- **Show Home Screen When Launching** decides whether the Home screen opens first.
- **Reset Settings**, **Reset Keyboard Shortcuts** and **Empty Disk Cache** put things back if
  something is set wrong.

## Look (page: Appearance)

Choose a light or dark **Appearance Mode**, the **Brightness**, and **UI Scale**: raise it if the
text is too small on your screen.

## AI add-ons

The AI add-ons have no page here. **Help ▸ AI Add-ons...** lists them: download or remove one
there, and choose the folder they go in with **Change folder...**. Nothing is downloaded until
you click a **Download** button.
