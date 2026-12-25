# AI add-ons and downloads

Some of Hollistic's tools use AI models: auto captions, translation, Dub to English, voice
isolation, removing backgrounds, auto reframe, face blur, upscaling and smooth slow motion. The models run on your own
computer; your videos are never uploaded.

The parts of Hollistic that don't use AI (the timeline, effects, titles, export) need no download.
Some AI parts come with Hollistic; the large ones are **AI add-ons** you download when you want
them. Nothing downloads by itself: a tool that needs an add-on shows a **Download** button with its
size right where you use the tool.

## What you need

- **An NVIDIA graphics card** (GTX 16-series or newer). Most AI add-ons run on it. On a PC without
  one, those add-ons show *Not available*; the face finder, Remove background, Voice isolation,
  the AI matte, the Roto Brush model and the English voice still work, only slower.
- **Disk space** for the add-ons you choose (see the sizes below).
- **An internet connection** only while an add-on downloads. After that, everything works offline.

## What comes with Hollistic

The Hollistic installer already has the **AI libraries** (the files every AI tool runs on),
**Smooth slow motion**, **Voice isolation**, **Remove background**, the **Face finder** and the
**English voice**. They show as *Included* in the setup guide and in AI Add-ons; add-ons you
downloaded show as *Installed*.

A smaller copy of Hollistic without them works too: then the **AI libraries** (1.9 GB) are the
first thing to download. Any add-on that needs them offers them with it and says so.

## The add-ons you can download

| Add-on | What it is for | Download |
| --- | --- | --- |
| Auto captions | Turns speech into captions, and finds words to cut | 1.6 GB |
| Auto captions (small) | A smaller, less accurate captions model | 1.0 GB |
| Exact word timing | Lines each caption word up with the speech exactly | 1.3 GB |
| Translate to English | Turns speech in other languages into English captions | 3.1 GB |
| Speaker finder | Tells different speakers apart in captions | 83 MB |
| Roto Brush model | Makes Roto Brush selections cleaner and steadier | 41 MB |
| Upscaling | Doubles the size of small or low-resolution video | 1 MB |
| Scene cut finder | Finds the cuts between shots (Split Scenes, Accurate) | 232 MB |
| AI matte | Cuts drawn and animated characters out of the background | 176 MB |
| Object finder | Finds people, cars, animals and other objects | 29 MB |

## Getting add-ons

There are three ways, and they all do the same thing:

1. **Where you use a tool**: the Auto Captions window, Dub to English, Translate to English, the
   face blur and auto reframe effects, Voice Isolation, upscaling and Split Scenes show a
   **Download** button when their add-on is missing. When it is done, the tool works at once; you
   don't need to restart or reopen anything.
2. **The setup guide** (**Help ▸ Set Up AI Features...**, also on the Home screen): it lists what
   AI features need, what is recommended and what you can add later. **Download recommended**
   first shows the total size and whether it fits, then downloads them one after another.
   **Skip for now** closes it; you can edit straight away.
3. **AI Add-ons** (**Help ▸ AI Add-ons...**): every add-on with its state, **Download** and
   **Remove**.

Downloads keep going when you close the window. A small bar in the bottom right corner shows the
progress; click it to open AI Add-ons. **Cancel** stops a download and leaves nothing behind. If a
download fails (for example the connection dropped, or the file didn't arrive complete), the add-on
says why and offers **Retry**.

When a tool stops because an add-on is missing, its message gets a **Get** button too.

## Checking for space

Before anything downloads, Hollistic checks the drive it goes to. It needs room for the files plus
some to spare, so Windows keeps working (2 % of the drive stays free: at least 500 MB, at most
2 GB). If there isn't enough, the
**Download** button is off and says how much is needed and how much the drive has. Free up space,
or choose another folder (below).

## Where add-ons are kept

The top of **AI Add-ons** shows the folder (*Saved in ...*) and the free space on its drive. When you
installed Hollistic with its installer, that is the *models* folder in *%APPDATA%\Hollistic*. In the
portable Hollistic folder, the add-ons go in the *models* folder next to the program.

To keep them somewhere else, for example on a bigger drive, click **Change folder...** in AI
Add-ons and choose a folder.

## Removing add-ons

In **AI Add-ons**, click **Remove** next to an installed add-on to delete its files and free the
space. Files another installed add-on still uses are kept. You can download it again any time.
Add-ons that came with Hollistic show *Included* and have no **Remove**.

## Licenses

- **Exact word timing** and **Upscaling** are free for personal, non-commercial use only.
- The **Object finder** model is GPL-3.0: free to use; sharing it brings the GPL's terms.

## For experts

At the end of **AI Add-ons** (**Help ▸ AI Add-ons...**), click **Details for experts** to unfold
it. It shows:

- **AI helper**: whether the AI tools run on the graphics card or on the processor (slow), and why.
  **Check runtime** tests the AI setup on this PC, and the log buttons open what went wrong.
- **Memory**: the video memory in use and the AI jobs waiting. **Free GPU Memory** unloads the AI
  models when another program needs the graphics card.
- **Models**: every model file, with its size and whether it is on your computer.
- **Defaults**: what *Auto* means in **AI Upscale**, and the settings of the AI in **Smooth Motion**
  (which model, faster half precision, and how long it stays loaded). Click **Apply** to keep them.
- **Disk caches**: how much room the AI and audio caches take, with **Purge** to empty them.
