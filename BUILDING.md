# Building and changing Hollistic

Hollistic is one Rust workspace. You change the source, build, and run the new `effectcraft.exe`.
In a portable folder, settings live beside the program, so a rebuilt program keeps your shortcuts
and preferences.

The program and crate names still say `effectcraft` (Hollistic is derived from EffectCraft); only
the text people see says Hollistic.

## What you need (Windows)

- **Rust** via [rustup](https://rustup.rs). The repository pins the version in
  `rust-toolchain.toml`; rustup installs it on the first build.
- **Visual Studio Build Tools** with "Desktop development with C++" (the MSVC linker and the
  Windows SDK).
- Only for building the AI worker yourself: the **NVIDIA CUDA toolkit 13.x** (`nvcc` on `PATH`).
  You can skip this and keep the worker programs from a prebuilt folder.

## Build and run

Quick build for trying a change (a few minutes after the first one):

```
cargo build -p effectcraft --profile gate
target\gate\effectcraft.exe
```

Full-speed build for everyday use and for handing out:

```
cargo build -p effectcraft --release
```

To keep the PC usable while it builds, add `-j 4` (four compile jobs at a time).

The build needs no GitHub: the libraries Hollistic shares with the other Craft apps (craft-libs,
FilmCraft's codecs, the egui and winit forks) are copies in `vendor/`, at the revisions named in
each folder's `SOURCE.md`. Every other dependency comes from crates.io; once cargo has downloaded
them, `cargo build --offline` works.

### Updating a portable folder with your change

Copy the new `effectcraft.exe` over the one in the portable folder, or let the script do the
whole folder:

```
powershell -ExecutionPolicy Bypass -File packaging/windows/make-portable.ps1 -SkipBuild -Profile gate -NoWorker -NoPathCheck -Out <your portable folder>
```

`make-portable.ps1` only replaces the program's own files. The settings folder (`HollisticData`)
and the AI libraries (`runtime\`) in the target folder are left alone (unless you bundle, below).
Run `Get-Help packaging/windows/make-portable.ps1 -Full` for all options.

The `gate` profile is defined in the repository's `.cargo/config.toml`, so it works in any checkout.

### Handing a folder to other people

Let the script build it (no `-SkipBuild`): its builds replace the folder names of your PC that
rustc writes into the programs (your user folder, the checkout, the cargo and rustup folders) with
neutral names, and it then checks every `.exe` for them and stops if one is left. `-NoPathCheck`
(used above for your own folder) skips that check. Never hand out `HollisticData`: it holds your
settings, recent projects and logs. `-Zip` leaves it out, `-Clean` deletes it from the folder, and
the script warns while it is there.

### Making the release package

The release is an installer made from a finished portable folder: the program, the AI libraries and
every AI model that is small enough and whose licence allows shipping it, so those features work
straight away. Everything else downloads inside Hollistic when someone first needs it. This command
makes the folder, and a zip of it for people who want the portable copy (leave out `-Zip` if you
don't need one):

```
powershell -ExecutionPolicy Bypass -File packaging/windows/make-portable.ps1 -Sm75 -Bundle -WeightsFrom <folder with the RIFE and SAM 2 files> -Clean -Zip
```

What happens:

1. It builds the editor, the command-line tool and the three AI workers: one for new cards, the
   `sm75` one that GTX 16-series and RTX 20-series cards use, and the `cpu` one for PCs without an
   NVIDIA card. You need the CUDA toolkit for the first two; `-NoWorker -CpuWorker` builds only the
   third and leaves the other two in the folder as they are.
2. **Bundling** (`-Bundle`) fills `runtime\` and `models\` in the folder. The new
   `effectcraft-cli.exe` downloads each part itself (`setup download`), from the pinned public
   source, checking every file's size and SHA-256, the same way people's copies do. It runs with
   your PC's own AI folders hidden, so nothing comes from your setup by accident. The default set:
   - `runtime`: the AI libraries (ONNX Runtime and NVIDIA CUDA/cuDNN, about 1.9 GB unpacked)
   - `voice-isolation`: DeepFilterNet3 (9 MB)
   - `interpolation`: RIFE 4.25 (12 MB) for smooth slow motion
   - `faces`: the MediaPipe face finder (4 MB)
   - `dub-voice`: the Kokoro English voice (336 MB)
   - `cutout`: SAM 2.1 Tiny for Remove Background (97 MB)

   `-BundleIds runtime,voice-isolation,faces` picks your own set (ids as
   `effectcraft-cli setup list` shows them).
3. **`-WeightsFrom <folder>`**: the files of `interpolation` and `cutout` have no public download, so
   you give a folder that has `rife4.25\rife4.25-fp16.onnx` and the `sam2\` files (a frame-weights
   folder). They are copied only if their size and SHA-256 match. Without them, leave the two parts
   out with `-BundleIds`.
4. **Download cache**: the first run downloads about 1.8 GB. Every verified download is kept in
   `-BundleCache <folder>` (default `target\bundle-cache`), so later runs download nothing; a
   cached file is used only after its SHA-256 is checked again. `-RuntimeFrom <folder>` takes the
   AI libraries from a folder with `ort\` and `cuda\bin\` instead (every DLL must have the
   catalog's exact size).
5. It writes `licenses\` (the licence texts of everything included, from
   `packaging\windows\licenses`) and `MODELS.txt` (what is included, what downloads later and its
   size, and which downloads are for personal, non-commercial use only).
6. It checks every program and text file for your PC's folder and user names, then zips the folder
   (7-Zip if installed, else .NET; a plain zip that Windows can open) into `Hollistic.zip` with one
   top folder, `Hollistic\`. `HollisticData`, logs, half-finished downloads and the cache never go
   in. Beside the zip: `Hollistic.zip.sha256` and `Hollistic.package-manifest.json` (version,
   commit, and the size and SHA-256 of every file; the same file is inside the folder).

**The 2 GiB limit.** GitHub release files must be under 2 GiB. The scripts stop if the zip or the
installer is not; the zip script then prints a table of what each part costs. Leave out `dub-voice`
(the English voice) first, for example
`-BundleIds runtime,voice-isolation,interpolation,faces,cutout`. The full default set fits: the
installer is about 1.6 GiB, most of it the NVIDIA libraries.

Never bundled, always downloaded when needed: Auto captions and Translate (Whisper, too big),
Exact word timing and Upscaling (non-commercial licences), the Object finder (GPL-3.0 weights),
the Speaker finder, the Scene cut finder, the AI matte and the Roto Brush model.

### The installer

`packaging/windows/build-installer.ps1` turns a finished portable folder into
`Hollistic-<version>-Setup.exe`, with [Inno Setup 6](https://jrsoftware.org/isinfo.php):

```
powershell -File packaging/windows/build-installer.ps1 -Stage dist\Hollistic -Out dist
```

The installed copy is the same folder without `portable.txt`, so its settings and downloaded models go
to `%APPDATA%\Hollistic` and its caches to `%LOCALAPPDATA%\Hollistic`; its `README.txt` is
`packaging/windows/README-installed.txt`. The script stops if a part is missing or the installer is
over 2 GiB, and writes a `.sha256` file beside it.

**Publishing it on GitHub by hand:**

1. Run both commands above on a clean checkout of the commit you release, with `-Profile release`
   (the default).
2. Run the installer and start Hollistic from the Start menu to check it.
3. On GitHub, open your repository, then **Releases**, then **Draft a new release**.
4. Choose or create a tag (for example `v<version>`), give the release a title and a short note.
5. Drag `Hollistic-<version>-Setup.exe` and its `.sha256` file into the "Attach binaries" box and
   wait until both uploads finish. To offer the portable copy too, add `Hollistic.zip`,
   `Hollistic.zip.sha256` and `Hollistic.package-manifest.json`.
6. Click **Publish release**.

## The portable folder

| File or folder | What it is |
| --- | --- |
| `effectcraft.exe` | The editor. |
| `effectcraft-cli.exe` | Command line: render a project, `ai-check` to test the AI setup. |
| `effectcraft-ml-worker.exe`, `effectcraft-ml-worker-sm75.exe`, `effectcraft-ml-worker-cpu.exe` | Run the AI models in a separate process. The `sm75` one serves GTX 16-series and RTX 20-series cards, the `cpu` one PCs without an NVIDIA card; the editor picks. |
| `portable.txt` | While present, settings go to `HollisticData` beside the program. |
| `runtime\ort`, `runtime\cuda\bin` | ONNX Runtime and NVIDIA CUDA libraries the AI worker loads. |
| `models\` | The AI models: the bundled ones, and later downloads land here too. |
| `HollisticData\runtime.json` | Where the AI models are (`modelsDir`). Set it with **Change folder...** in Help > AI Add-ons. |
| `README.txt` | What Hollistic is and needs, what is included and what downloads later (pointing to `MODELS.txt`), how to start, where settings live, how to remove Hollistic. The user guide is built into the program (Help > Hollistic Help, F1). |
| `licenses\`, `MODELS.txt` | Licence texts of the bundled AI parts; the list of AI parts and their sizes. |
| `package-manifest.json` | Size and SHA-256 of every file, to check a copy. |

Without `runtime\` or without models the editor still runs; each AI feature says what is missing.

## Where things are

| You want to change | Look in |
| --- | --- |
| A menu or its order | `crates/engine/src/menus.rs` (one indented text table) |
| What a command does, or add one | `crates/engine/src/cmd.rs` and `crates/engine/src/cmd/` |
| Default keyboard shortcuts and their hover explanations | `crates/engine/src/settings/shortcuts/` |
| The start screen | `crates/ui-egui/src/panels/home.rs` |
| Panels and the default layout | `crates/ui-egui/src/dock.rs`, `crates/ui-egui/src/panels/` |
| An effect, or add one | `crates/effects/src/` (registered in `lib.rs`) |
| Face blur | `crates/track/src/faceblur.rs`, `crates/effects/src/faceblur.rs` |
| Filmora project import | `crates/filmora/` |
| AI model choice per graphics card | `crates/aibridge/src/defaults.rs` |
| Product name | `crates/engine/src/home/links.rs` |
| A vendored library (egui, winit, craft-libs, FilmCraft) | `vendor/<name>/` (`SOURCE.md` says where it came from and how to update it) |
| The user guide (Help > Hollistic Help) | `docs/user/` (pages; rules in `docs/user/AGENTS.md`), listed in `crates/engine/src/home/guide.rs` |

Everything the interface does is a command with an id (`file.import`, `layer.autoFaceBlur`): menus,
shortcuts and the start screen all run commands by id, so adding a command makes it bindable in
Edit > Keyboard Shortcuts without further work. Give it an explanation in
`crates/engine/src/settings/shortcuts/help.rs`.

## Checking a change

```
cargo test -p effectcraft-engine --profile gate
cargo test -p effectcraft-ui-egui --profile gate
```

A picture of the interface without opening a window:

```
cargo run -p effectcraft-ui-egui --profile gate --example snapshot -- --out shot.png --size 1680x1020 --scale 1 --empty
```

Rules the code follows (see `AGENTS.md`): no `unwrap()` / `panic!` outside tests (return an error
the user can read), no `unsafe`, and every bundled image or sound is original or openly licensed
and listed in `ATTRIBUTION.md`.
