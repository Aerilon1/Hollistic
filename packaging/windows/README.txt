Hollistic
=========

A video editor for everyday PCs: a simple timeline for cutting, trimming, transitions and
audio; a full effects panel with keyframes, masks, text and tracking for the detailed work; and
AI tools (captions, voice isolation, background removal, face blur and more) that run on this
computer, so nothing is uploaded. It can also open Wondershare Filmora projects (.wfp).


What you need
-------------

  - Windows 10 or 11, 64-bit, 16 GB of memory and a six-core processor.
  - An NVIDIA graphics card with 6 GB (GTX 1660 or newer) is what Hollistic is aimed at: it
    decodes and encodes video on the card and runs the AI tools. With an AMD or Intel card,
    editing and exporting still work, more slowly, and most AI add-ons are not available.
  - About 3 GB for this folder, plus room for the preview cache (see below) and any AI models
    you download later.


What is in this folder and what downloads later
-----------------------------------------------

The editor, the AI libraries and some AI models are included and work without the internet.
The bigger AI models are left out to keep the download small; Hollistic offers to download one
the first time you use a tool that needs it, shows its size and asks first.

MODELS.txt in this folder lists exactly which AI parts are included, which download later (with
their sizes) and the few that are free for personal, non-commercial use only.


Starting
--------

Double-click effectcraft.exe. There is nothing to install: the program runs from this folder.
(The program file keeps the name "effectcraft" because Hollistic is based on EffectCraft.)

The first screen lets you start a project from your videos, pick a shape (widescreen,
vertical, square ...) or open a recent project.


Help
----

Press F1 in Hollistic (Help > Hollistic Help) for the user guide. It opens in your web browser
and works without the internet.


Where your settings are
-----------------------

Settings, keyboard shortcuts, recent projects, logs and crash-recovery files are kept in the
HollisticData folder inside this folder (because of the file portable.txt next to the program).
To back them up, close Hollistic and copy HollisticData.

Your projects and videos stay wherever you saved them; Hollistic never moves them.

The preview cache (frames prepared for smooth playback, audio waveforms and converted audio)
goes to HollisticData\Cache, unless you choose another folder in Edit > Preferences > Disk. It
can grow up to the disk cache limit: a tenth of the free space on this drive, at most 30 GB
(Maximum Disk Cache Size on that page). To empty it, use Edit > Purge > All Disk Cache... or
Empty Disk Cache on that page. It is always safe to empty or delete: the files are made again
when needed.

Voice-overs recorded before a project is saved go to HollisticData\Voice-overs (after saving,
to a Voice-overs folder next to the project). The help pages are written to a "Hollistic Help"
folder in Windows' temporary files each time you open them.


AI tools
--------

Auto captions, translation, Dub to English, voice isolation, background removal, auto reframe,
face blur, upscaling and smooth slow motion run on this computer; nothing is uploaded. Those whose models
are not in this folder download them the first time you use them (from about 1 MB to 3 GB
each); the tool tells you the size before it downloads. You can also download one ahead of
time: open a command prompt in this folder and run
  effectcraft-cli setup download <name>
with a name from MODELS.txt (for example captions). Most AI tools need an NVIDIA graphics card
(GTX 16-series or newer); MODELS.txt says which also work without one. Everything else works
without any download.


Moving or removing Hollistic
----------------------------

To move Hollistic, close it and move or copy this whole folder. To make the copy smaller, empty
the preview cache first (Edit > Purge > All Disk Cache...) or leave out HollisticData\Cache;
a copy with a full or old Cache folder still works, and what doesn't match is rebuilt.

To remove Hollistic, delete this folder: settings, logs and caches are all inside it.


Licence
-------

Hollistic is free software under the MIT or Apache-2.0 licence (LICENSE-MIT, LICENSE-APACHE).
It is based on EffectCraft by the ArtCraft team and the EffectCraft contributors; see NOTICE.
Bundled fonts and other material are listed in ATTRIBUTION.md.
