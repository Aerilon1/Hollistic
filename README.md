<p align="center">
  <img src="assets/app-icon/hicolor/256x256/apps/ai.storyteller.effectcraft.png" width="128" height="128" alt="Hollistic icon: a white H with a play triangle on a blue-to-purple square">
</p>

<h1 align="center">Hollistic</h1>

<p align="center">
  <b>A lightweight video editor for everyday PCs: a simple timeline for cutting, a full effects
  panel and keyframes for the detailed work, and AI tools that run on your own graphics card.</b>
</p>

Hollistic is a custom, simplified build of [EffectCraft](#licence-and-origin) with AI features
added: the After Effects-style layer timeline and the heavy or niche tools are removed, and
local AI tools, a start screen and Filmora project import are added.

It is aimed at a PC with a 6 GB graphics card (GTX 1660 class), 16 GB of memory and a
six-core processor. Nothing is sent to a server: captions, voice isolation, reframing, upscaling,
frame interpolation and face blurring all run locally.

## What it does

- **Start screen:** make a project from your footage, pick a shape (16:9, 9:16, 1:1, 4:3, 4:5,
  21:9), a size (720p to 4K) and a frame rate (24 to 60), or start from a template. The Learn tab
  has short tutorials.
- **One simple timeline:** tracks for cutting, trimming, transitions, titles and audio, with ripple
  editing, speed changes, freeze frames and clip In / Out animations. The Inspector holds the
  keyframes, masks, text animation and other detailed controls of the selected clip.
- **Recording:** the screen, one window or a webcam, with your microphone, straight onto the
  timeline; voice-overs too.
- **Effects:** nearly 300 of them (blur, colour, distort, keying, generators, audio), each with
  keyframable controls, plus layer styles, masks, blending modes, text and shapes.
- **Tracking:** stabilise shaky clips, make a title or picture follow an object, track the camera.
- **AI tools, on your own PC:** auto captions (with translation to English), Dub to English, reading
  text aloud, voice isolation and voice clean-up, removing silences and filler words, editing by
  the transcript, auto reframe, face blur, object removal, scene splitting, upscaling, picture
  restoration and smooth slow motion.
- **One Cut Out menu:** remove the background, or cut out each person or drawn character on its own;
  green screen, a picked colour and black or white backgrounds are in the same menu.
- **My Assets:** star an intro, logo or music bed once and use it in every project.
- **Filmora projects:** open a Wondershare Filmora `.wfp` project (Filmora 9 and later; the most
  carries over from 13 and later). The clips and cuts on the timeline come across; Filmora's
  transitions become cross dissolves and its preset effects are left out, and the import lists what
  did not come over.
- **Export:** MP4 (H.264 or HEVC), WebM, ProRes, animated GIF and WAV, with presets for YouTube,
  Shorts / TikTok / Reels and Instagram.
- **Keyboard shortcuts:** Edit > Keyboard Shortcuts lists every command with a short explanation
  when you hover, lets you bind any of them, and has Premiere Pro and Filmora layouts.
- **Fast on modest hardware:** previews and effects drawn by the graphics card, video decoded by it
  (NVIDIA cards directly, other cards through Windows), exports encoded by NVIDIA cards (NVENC), a
  disk cache for previews, proxies for heavy clips, and AI models that fit in 6 GB of graphics
  memory.

## What you need

- **Windows 10 or 11**, 64-bit.
- **16 GB of memory.**
- **A six-core processor** or better.
- **A graphics card.** An NVIDIA card with 6 GB (GTX 1660 class or newer) is what Hollistic is
  aimed at: it decodes and encodes video and runs the AI tools. With an AMD or Intel card,
  integrated graphics included, the editor works, effects are still drawn by the graphics card and
  H.264 and HEVC video is decoded by it through Windows (HEVC needs Microsoft's *HEVC Video
  Extensions*); exports are encoded by the processor. Remove Background, the AI matte, face
  finding, voice isolation and the English voice then run on the processor, slowly; captions,
  upscaling and the other AI add-ons need an NVIDIA card.
- **Disk space:** about 3 GB for the program with its AI libraries; each AI model you add 1 MB to
  3 GB; the preview cache up to 30 GB (adjustable).

## Installing it

Download `Hollistic-<version>-Setup.exe` from this repository's Releases page, run it, and open
Hollistic from the Start menu. It installs for your account only unless you choose otherwise.
The installer isn't code-signed, so Windows may show "Windows protected your PC": check that the
file came from this repository, then choose **More info > Run anyway**. Settings and logs are kept
in `%APPDATA%\Hollistic`, with the AI models you download, and the preview cache and the AI tools'
log in `%LOCALAPPDATA%\Hollistic`; uninstalling leaves both.

The AI libraries and the smaller AI models are included. The bigger models (captions, for example)
download when you first use a tool that needs them; Hollistic shows the size and asks first. Without them the editor still
works and each AI tool says what it is missing. The program files keep the name `effectcraft`
because Hollistic is derived from EffectCraft.

You can also build a portable folder that needs no installing and keeps its settings beside the
program ([BUILDING.md](BUILDING.md)).

## The user guide

Press **F1** (Help > Hollistic Help) in the program: a guide for first-time users opens in your web
browser, offline. Its pages are the Markdown files in [docs/user](docs/user) (start at
[index.md](docs/user/index.md)), built into the program. The other files in `docs/` are for
developers.

## Building from source

The repository pins its Rust version in `rust-toolchain.toml` (rustup installs it on the first
build). With Rust and the Visual Studio Build Tools installed:

```
cargo build -p effectcraft --profile gate
target\gate\effectcraft.exe
```

`gate` is a quick-to-build profile defined in `.cargo/config.toml`; use `--release` for the copy
you hand out, and `packaging/windows/make-portable.ps1` to make the portable folder and
`packaging/windows/build-installer.ps1` to make the installer from it.
[BUILDING.md](BUILDING.md) explains the details, where each part lives, and how to drop a rebuilt
program into your portable folder.

**Changing the program (by hand or with an AI coding agent such as Claude Code or Cursor):** start
at [AGENTS.md](AGENTS.md). It points to the code map ([docs/map.md](docs/map.md)) and step-by-step
recipes for adding features ([docs/recipes.md](docs/recipes.md)).

## Licence and origin

Hollistic is a modified version of EffectCraft by the ArtCraft Team and the EffectCraft
contributors, used under its MIT OR Apache-2.0 licence ([LICENSE-MIT](LICENSE-MIT),
[LICENSE-APACHE](LICENSE-APACHE), [NOTICE](NOTICE)); Hollistic's own changes are under the same
licence. The About window lists every contributor. Hollistic is not affiliated with or endorsed by
EffectCraft, ArtCraft or Wondershare, and the ArtCraft and EffectCraft names and logos are not
used as its brand. Every bundled asset is listed in [ATTRIBUTION.md](ATTRIBUTION.md). AI model
files are not part of this repository and carry their own licences.
