//! Hollistic headless CLI: one-shot agent commands, frame rendering and the MCP server.
//!
//! ```text
//! effectcraft-cli info                                        project + engine summary
//! effectcraft-cli commands [--filter TEXT] [--enabled]        list engine commands
//! effectcraft-cli exec <command-id> [--params JSON]           run one command
//! effectcraft-cli exec --list [--filter TEXT] [--schemas]     list engine commands (as `commands`)
//! effectcraft-cli run <id> <json> [<id> <json> …]             run several commands in order
//! effectcraft-cli run --args-file F                           the same, one argument per line of F
//! effectcraft-cli run --commands FILE|-                         steps {"command", "params"} from FILE or stdin
//! effectcraft-cli props <comp> <layer> [--flat] [--time S]    a layer's property tree (with paths)
//! effectcraft-cli get <comp> <layer> <path> [--time S]        read a property
//! effectcraft-cli set <comp> <layer> <path> <value> [--time S] [--expression E]
//! effectcraft-cli render-frame [--comp C] [--time S|--frame N] [--max-side PX|--scale K] [--out F.png] [--transparent]
//! effectcraft-cli render [--comp C] --out FILE [--format h264|hevc|av1|prores|webm|png|jpeg|tiff|exr|tga|gif|wav|aiff] [--start S] [--end S]
//!     [--work-area] [--fps N] [--resolution full|half|third|quarter|K] [--quality best|draft] [--channels rgb|rgba]
//!     [--jpeg-quality N] [--bitrate KBPS] [--prores proxy|lt|standard|hq|4444|4444xq] [--audio auto|on|off]
//!     [--profile main|main10] [--level auto|4.1] [--rate-control bitrate|quality] [--video-quality 1-100]
//!     [--keyint FRAMES] [--webm-codec vp9|av1] [--encoder auto|software|nvenc] [--audio-bitrate KBPS] [--opus-app audio|voice]
//!     [--ai-upscale auto|MODEL[:2|4]|off] (AI upscale output: every frame through the upscaling model, e.g. compact:2)
//!     [--exr-compression none|rle|zips|zip|piz|pxr24|b44|b44a|dwaa|dwab] [--exr-depth half|float]
//!     (a relative --out is relative to the working directory; --queue outputs follow the project's own settings)
//!     [--progress]  report progress on stderr when it is not a terminal, up to four lines a second:
//!     `progress <frames done> <frames total> <seconds elapsed> <seconds left, or - when unknown>`
//! effectcraft-cli render --template T.ectemplate [--values V.json] --out FILE
//! effectcraft-cli render-frame --template T.ectemplate [--values V.json] [--time S] [--out F.png]
//! effectcraft-cli render F.ecproj --queue                    render the project's Render Queue
//! effectcraft-cli bench [--comp C] [--time S] [--scale K] [--n N] [--play N] [--gpu [--adv3d]] [--no-cull] [--no-plain-footage]   render timings
//!     (--gpu: CPU vs GPU ms/frame for every comp at Full and Half)
//! effectcraft-cli bench --ops [--small] [--layers N] [--comps N] [--footage N]   everyday-operation timings
//!     on a large generated project (open, save, auto-save, undo/redo, timeline, Project panel)
//! effectcraft-cli bench --roto [--frames N] [--sam2 model.safetensors] [--mobilesam mobile_sam.pt] [--fixes] [--clip FRAMES --truth MASKS] [--json]   Roto Brush trackers on synthetic clips with known mattes
//!     (classical engine, MobileSAM and SAM 2.1 (any installed size) when installed; IoU, flicker, re-appearance, seconds per frame)
//! effectcraft-cli script FILE.jsx [F.ecproj] | --eval CODE [--strict]   run an After Effects-style script
//! effectcraft-cli render-frames [--comp C] --times a,b|--frames n,m|--every S (--out-dir DIR | --out sheet.png [--grid N] [--label])
//! effectcraft-cli inspect-layout [--comp C|--all-comps] --time S|--times a,b|--every S [--margin PX] [--off-canvas text|all|none] [--overlap text|all|none]
//! effectcraft-cli validate [--bounds] [--margin PX] [--off-canvas text|all|none]   exit 0 clean, 3 warnings, 4 errors
//! effectcraft-cli replay SCRIPT.jsonl [--keep-going]        replay a repro script (docs/automation.md)
//! effectcraft-cli mcp [--autosave | --bridge PORT]            MCP server on stdio
//! effectcraft-cli ai-check                                    AI runtime report + the ML worker's hello (exit 1 on failure)
//! effectcraft-cli system-check                                the card, codecs, runtime, worker and AI feature table
//! effectcraft-cli models manifest|copy [--to DIR] [--vram GB] [--features a,b]   the AI files for a card, or a copy of them
//! effectcraft-cli setup list|download <id>...|remove <id>   the AI components: list, download (checked), remove
//! effectcraft-cli retime-bench run|datasets|prepare-clip …   retime / optical-flow methods measured
//! effectcraft-cli audio-isolate <in.wav> <out.wav> … | eval … | bench …   Voice Isolation headless, its evaluation
//! effectcraft-cli cutout-bench run …                          Remove Background against Roto Brush and Object Matte
//! effectcraft-cli upscale-bench run --out DIR …               the classic upscalers side by side
//! (the fork's subcommands above; `--help` lists their options)
//!
//! Project:  --project F.ecproj (or a positional *.ecproj) | --demo | --empty   (default: demo; mcp: empty)
//! Saving:   --save (back to --project) | --save-as F.ecproj
//! GPU:      --gpu renders on the GPU compositor (GPU Acceleration) when an adapter exists;
//!           the default is the CPU (Software Rendering)
//! Bridge:   --bridge PORT drives a running `effectcraft --control PORT` instead of a headless session
//! Output:   --json for one compact JSON document on stdout (errors: {"error": …}, exit 1)
//! ```
//!
//! `<comp>` is a comp id or name (`-` = the active comp); `<layer>` an id, `#n` or name; `<value>`
//! is JSON (`50`, `[960,540]`, `"#ff0000"`) or a bare string. See `docs/automation.md`.

#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unimplemented, clippy::todo, clippy::unreachable)]

use std::io::Write;

mod project_lock;
mod template;

use effectcraft_automation::tools::{self, Reply};
use effectcraft_automation::{Backend, McpServer};
use serde_json::{Value, json};

/// `println!` that never panics: see [`write_line`].
macro_rules! say {
    ($($t:tt)*) => {
        write_line(format_args!($($t)*))
    };
}

/// `eprintln!` that never panics: a diagnostic that can't be written is dropped.
macro_rules! note {
    ($($t:tt)*) => {{
        let _ = writeln!(std::io::stderr(), $($t)*);
    }};
}

// The retime bench (after the output macros it uses).
mod retime_bench;
// `bench --gpu --play N`.
mod bench;
// `audio-isolate` (Voice Isolation headless, and its evaluation).
mod audio_isolate;
// `audio-isolate bench` (the voice separators side by side).
mod audio_isolate_bench;
// `cutout-bench` (Remove Background against Roto Brush and Object Matte).
mod cutout_bench;
// `upscale-bench` (the classic upscalers side by side).
mod upscale_bench;
// Agent checking commands: `render-frames`, `inspect-layout`, `validate`.
mod frames;
mod layout;
mod validate;

/// Why stdout stopped taking output, once it has.
static STDOUT_FAILED: std::sync::OnceLock<std::io::ErrorKind> = std::sync::OnceLock::new();

/// Write a line to stdout. Once that fails, later output is dropped but the command still
/// finishes its work (a `run … --save` sequence isn't cut short). A reader that closes stdout
/// early (`info --json | head`) has read what it wanted; any other failure is reported and makes
/// the exit status 1 ([`stdout_broken`]).
fn write_line(text: std::fmt::Arguments) {
    if STDOUT_FAILED.get().is_some() {
        return;
    }
    let r = {
        let mut out = std::io::stdout().lock();
        out.write_fmt(text).and_then(|()| out.write_all(b"\n"))
    };
    if let Err(e) = r {
        let _ = STDOUT_FAILED.set(e.kind());
        if e.kind() != std::io::ErrorKind::BrokenPipe {
            note!("effectcraft-cli: cannot write to stdout: {e}");
        }
    }
}

/// Whether stdout failed for a reason other than its reader closing it early.
fn stdout_broken() -> bool {
    STDOUT_FAILED.get().is_some_and(|k| *k != std::io::ErrorKind::BrokenPipe)
}

const USAGE: &str = "usage: effectcraft-cli <info|commands|exec|run|props|get|set|render-frame|render|bench|script|render-frames|inspect-layout|validate|replay|mcp|ai-check|system-check|models|setup|retime-bench|audio-isolate|cutout-bench|upscale-bench> [args] [--json]
  info                                     project + engine summary
  commands [--filter TEXT] [--enabled]     list engine commands
  exec <command-id> [--params JSON]        run one engine command (exec --list: list them, as `commands`)
  run <id> <json> [<id> <json> ...]        run several commands in order
  run --args-file F                        the same, one argument per line of F (no command-line length limit)
  run --commands FILE|-                    steps from FILE, or standard input for -: a JSON array of
                                           {\"command\": ID, \"params\": {...}} (or \"id\" for \"command\"), or one
                                           such object per line (JSON Lines); at most 64 MiB and 100000 steps.
                                           Repeatable; run after the <id> <json> pairs and --args-file
  props <comp> <layer> [--flat] [--time S] a layer's property tree with paths
  get <comp> <layer> <path> [--time S]     read a property
  set <comp> <layer> <path> <value> [--time S] [--expression E]
  render-frame [--comp C] [--time S | --frame N] [--max-side PX | --scale K] [--out F.png] [--transparent]
  render [--comp C] --out FILE [--format F] [--start S] [--end S] [--work-area] [--fps N]
         [--resolution full|half|third|quarter|K] [--quality best|draft] [--channels rgb|rgba]
         [--jpeg-quality N] [--bitrate KBPS] [--prores PROFILE] [--audio auto|on|off]
         [--profile main|main10] [--level auto|4.1] [--rate-control bitrate|quality] [--video-quality N]
         [--keyint FRAMES] [--webm-codec vp9|av1] [--encoder auto|software|nvenc] [--audio-bitrate KBPS] [--opus-app audio|voice]
         [--ai-upscale auto|MODEL[:2|4]|off] [--exr-compression C] [--exr-depth half|float] [--timings] | --queue
                                           (formats h264|hevc|av1|prores|webm|png|jpeg|tiff|exr|tga|gif|wav|aiff;
                                           --profile..--keyint: HEVC / AV1, --audio-bitrate/--opus-app: WebM Opus;
                                           --ai-upscale: AI upscale output, e.g. compact:2 → twice the size;
                                           --exr-compression none|rle|zips|zip|piz|pxr24|b44|b44a|dwaa|dwab
                                           (default zip; pxr24 on float, b44/b44a on half and dwaa/dwab are lossy),
                                           --exr-depth (default float): OpenEXR;
                                           --timings: where each export's time went, with the bottleneck)
                                           a relative --out is relative to the working directory
                                           --progress: progress lines on stderr when it is not a terminal
                                           (progress <frames done> <total> <seconds elapsed> <seconds left|->)
  render/render-frame --template T.ectemplate [--values V.json]   render one template instance
  bench [--comp C] [--time S] [--scale K] [--n N] [--play N] [--gpu [--adv3d]] [--no-cull] [--no-plain-footage]
                                           per-layer/effect render timings;
                                           --play N renders N consecutive frames with/without the layer cache;
                                           --gpu compares CPU and GPU ms/frame for every comp at Full and Half;
                                           --no-cull draws layers hidden under an opaque full-frame layer too;
                                           --no-plain-footage copies plain footage frames as earlier versions did;
                                           --gpu --play N: N consecutive frames on the GPU, each new (upload cost)
  bench --ops [--small] [--layers N] [--comps N] [--footage N]
                                           everyday operations on a large generated project: startup, open,
                                           save, auto-save, edits + undo/redo, timeline, Project panel
  bench --roto [--frames N] [--sam2 FILE] [--mobilesam FILE] [--fixes] [--clip FRAMES_DIR --truth MASKS_DIR] [--json]
                                           Roto Brush trackers on synthetic clips with known mattes: movement,
                                           lighting change, occlusion, leaving and re-entering the frame
  script FILE.jsx [F.ecproj] | --eval CODE run JavaScript with the After Effects-style object model
                                           (app.project, comps, layers, properties…); prints writeLn
                                           output and the result; errors exit 1 with file:line:col
           [--strict]                      exit 4 and save nothing when the script threw or wrote a line
                                           starting with ERR / ERROR (`$.error(msg)` writes one)
  render-frames [--comp C] --times a,b,c | --frames 10,20 | --every S   [--max-side PX | --scale K]
           (--out-dir DIR | --out sheet.png [--grid COLS] [--label])
                                           many frames from one project load; a contact sheet with --out
  inspect-layout [--comp C | --all-comps] (--time S | --times a,b | --every S) [--margin PX] [--off-canvas text|all|none] [--overlap text|all|none]
                                           comp-space layer boxes; warns off-canvas (text layers; --off-canvas all
                                           for images and shapes too) / overlapping text; a warning that holds over
                                           consecutive times is reported once with its time range:
                                           exit 0 clean, 3 warnings, 1 error
  validate [--bounds] [--margin PX] [--off-canvas text|all|none]        missing footage, broken precomps, failing expressions
                                           (--bounds: off-canvas check too); exit 0 clean, 3 warnings, 4 errors
  replay SCRIPT.jsonl [--keep-going]       replay a repro script headless (journal.export, crash repros):
                                           per-step ok/error and the first failure; exits 1 when a step
                                           fails, an expectation is not met or a command panics
  mcp [--autosave | --bridge PORT]         MCP server (JSON-RPC over stdio); --autosave preserves unsaved headless work
      [--automation-read-root DIR] [--automation-write-root DIR]
                                           confine the agent's file access: reads under a read or write root,
                                           writes under a write root (each repeatable); scripts are refused
  retime-bench run --set S [--method M,..] [--split train|test|all] [--out DIR] | datasets | prepare-clip DIR --name N
                                           measure retime / optical-flow methods (docs/retime-bench.md)
  audio-isolate <in.wav> <out.wav> [--mode fast|best|music] [--amount 0-100] [--output voice|background|both] [--dereverb 0-100] [--restore]
              | eval --clean DIR [--noise DIR] [--music DIR] --out DIR [--restore]
              | bench --clean DIR --out DIR [--music DIR] [--seconds S] [--clip FILE] [--clip-start S] [--clip-seconds S] [--only PATHS]
                                           Voice Isolation on a WAV file, or its evaluation (docs/voice-isolation-eval.md)
  cutout-bench run [--data DIR] [--methods roto2,roto3,roto4,objectmatte,autocutout] [--out DIR]
                                           Remove Background against Roto Brush and Object Matte (docs/cutout-bench.md)
  upscale-bench run --out DIR [--data DIR] [--clip FILE [--frames N] [--clip-start S]] [--methods v1,v2] [--ai m1,m2] [--n RUNS] [--max-side N]
                                           the classic (no-AI) upscalers side by side
  ai-check                                 the AI runtime (runtime.json, worker, CUDA / ONNX Runtime DLLs, models
                                           folders) and the ML worker's hello (device, video memory); exit 1 when
                                           the worker can't start or a CUDA build runs without the GPU
  system-check                             the GPU (compute capability, video memory, driver), NVDEC /
                                           NVENC per codec, the adapter, CPU and RAM, the AI runtime, the worker's
                                           hello and what each AI feature runs on (GPU / CPU / unavailable, and why)
  models manifest [--vram GB] [--features a,b]
                                           the registry files each AI feature needs on a card with GB of
                                           video memory (default variants), here or missing, with sizes and SHA-256
  models copy --to DIR [--vram GB] [--features a,b]
                                           copy just those files into DIR, laid out as a models folder
                                           for another PC (frame weights under frame-weights), checking SHA-256
  setup list | download <id>... | remove <id>
                                           lite — the AI components (AI libraries, captions, ...): what each is for,
                                           its size and state; download checks the free space and every file's
                                           SHA-256 (what a component needs comes too); remove frees the space
  setup download --no-needs --cache DIR <id>... | setup import <id> --from DIR
                                           lite — packaging: download just these, reusing checked downloads kept in
                                           DIR; import copies a part's files from DIR, checking sizes and SHA-256
options: --project F.ecproj | --demo | --empty   --save | --save-as F   --bridge PORT   --json   --gpu
<comp>: id or name, '-' = active comp; <layer>: id, '#n' or name; <value>: JSON or bare string";

/// Options that take a value.
const VALUED: &[&str] = &[
    "--n",
    "--clip",
    "--truth",
    "--frames",
    "--sam2",
    "--mobilesam",
    "--play",
    "--layers",
    "--comps",
    "--footage",
    "--params",
    "--project",
    "--bridge",
    "--save-as",
    "--filter",
    "--time",
    "--frame",
    "--comp",
    "--max-side",
    "--scale",
    "--out",
    "--expression",
    "--depth",
    "--eval",
    "--args-file",
    "--commands",
    // render
    "--template",
    "--values",
    "--format",
    "--start",
    "--end",
    "--fps",
    "--resolution",
    "--quality",
    "--channels",
    "--jpeg-quality",
    "--bitrate",
    "--prores",
    "--audio",
    "--profile",
    "--level",
    "--rate-control",
    "--video-quality",
    "--keyint",
    "--webm-codec",
    "--encoder",
    "--audio-bitrate",
    "--opus-app",
    "--ai-upscale",
    "--exr-compression",
    "--exr-depth",
    // mcp
    "--automation-read-root",
    "--automation-write-root",
    // retime-bench
    "--set",
    "--data",
    "--method",
    "--split",
    "--max",
    "--size",
    "--compare",
    "--reference",
    "--name",
    "--drop",
    // retime-bench sweep.
    "--grid",
    "--objective",
    "--look",
    // audio-isolate
    "--mode",
    "--amount",
    "--output",
    "--dereverb",
    "--clean",
    "--noise",
    "--music",
    // audio-isolate bench (`--clip` / `--out` above)
    "--seconds",
    "--only",
    "--clip-start",
    "--clip-seconds",
    // cutout-bench (`--data` / `--out` above)
    "--methods",
    "--frames",
    // Models manifest / copy
    "--to",
    "--vram",
    "--features",
    // Setup download --cache / setup import --from
    "--cache",
    "--from",
    // upscale-bench (`--out`, `--data`, `--clip`, `--frames`, `--clip-start`, `--methods`, `--n`, `--max-side` above)
    "--ai",
    // render-frames / inspect-layout / validate (`--time`, `--frames`, `--grid`, `--out` above)
    "--times",
    "--every",
    "--out-dir",
    "--margin",
    "--overlap",
    "--off-canvas",
];

/// Options without a value. Any other `--option` is a usage error.
const FLAGS: &[&str] = &[
    "--json",
    "--fixes",
    "--save",
    "--demo",
    "--empty",
    "--gpu",
    "--list",
    "--schemas",
    "--enabled",
    "--flat",
    "--transparent",
    "--work-area",
    "--queue",
    "--ops",
    "--roto",
    "--small",
    "--adv3d",
    "--autosave",
    // `render --timings`.
    "--timings",
    // `bench --no-cull`.
    "--no-cull",
    // `bench --no-plain-footage`.
    "--no-plain-footage",
    "--keep-going",
    "--progress",
    // `audio-isolate --restore`.
    "--restore",
    // `setup download --no-needs`.
    "--no-needs",
    // `render-frames --label`, `inspect-layout --all-comps`, `validate --bounds`, `script --strict`.
    "--label",
    "--all-comps",
    "--bounds",
    "--strict",
];

// The fork's options (in VALUED / FLAGS above), each with the
// subcommands that read it: anywhere else it is an unknown option, as before the fork, so
// `render-frame --output x.png` can't run with defaults. Upstream's options stay global.
const FORK_OPTIONS: &[(&str, &[&str])] = &[
    ("--timings", &["render"]),
    ("--ai-upscale", &["render"]),
    ("--encoder", &["render"]),
    ("--no-cull", &["bench"]),
    ("--no-plain-footage", &["bench"]),
    ("--set", &["retime-bench"]),
    ("--data", &["retime-bench", "cutout-bench", "upscale-bench"]),
    ("--name", &["retime-bench"]),
    ("--method", &["retime-bench"]),
    ("--split", &["retime-bench"]),
    ("--max", &["retime-bench"]),
    ("--size", &["retime-bench"]),
    ("--compare", &["retime-bench"]),
    ("--reference", &["retime-bench"]),
    ("--drop", &["retime-bench"]),
    ("--grid", &["retime-bench", "render-frames"]),
    ("--objective", &["retime-bench"]),
    ("--look", &["retime-bench"]),
    ("--mode", &["audio-isolate"]),
    ("--amount", &["audio-isolate"]),
    ("--output", &["audio-isolate"]),
    ("--dereverb", &["audio-isolate"]),
    ("--restore", &["audio-isolate"]),
    ("--noise", &["audio-isolate"]),
    ("--clean", &["audio-isolate"]),
    ("--music", &["audio-isolate"]),
    ("--seconds", &["audio-isolate"]),
    ("--only", &["audio-isolate"]),
    ("--clip-seconds", &["audio-isolate"]),
    ("--clip-start", &["audio-isolate", "upscale-bench"]),
    ("--methods", &["cutout-bench", "upscale-bench"]),
    ("--to", &["models"]),
    ("--vram", &["models"]),
    ("--features", &["models"]),
    ("--ai", &["upscale-bench"]),
    ("--cache", &["setup"]),
    ("--from", &["setup"]),
    ("--no-needs", &["setup"]),
    ("--times", &["render-frames", "inspect-layout"]),
    ("--every", &["render-frames", "inspect-layout"]),
    ("--out-dir", &["render-frames"]),
    ("--label", &["render-frames"]),
    ("--margin", &["inspect-layout", "validate"]),
    ("--overlap", &["inspect-layout"]),
    ("--off-canvas", &["inspect-layout", "validate"]),
    ("--all-comps", &["inspect-layout"]),
    ("--bounds", &["validate"]),
    ("--strict", &["script"]),
];

/// The fork's options given outside the subcommands that read them ([`FORK_OPTIONS`]).
fn misplaced_fork_options(sub: &str, opts: &[(String, Option<String>)]) -> Vec<String> {
    let mut out: Vec<&str> = vec![];
    for (k, _) in opts {
        if FORK_OPTIONS.iter().any(|(o, subs)| o == k && !subs.contains(&sub)) && !out.contains(&k.as_str()) {
            out.push(k);
        }
    }
    out.iter().map(|k| format!("`{k}`")).collect()
}

struct Args {
    pos: Vec<String>,
    opts: Vec<(String, Option<String>)>,
    /// `--project F` or a positional `*.ecproj`.
    project: Option<String>,
}

impl Args {
    fn parse(raw: Vec<String>) -> Result<Args, String> {
        let (mut pos, mut opts, mut unknown) = (vec![], vec![], vec![]);
        let mut it = raw.into_iter();
        while let Some(a) = it.next() {
            if a.starts_with("--") && a.len() > 2 {
                let (k, inline) = match a.split_once('=') {
                    Some((k, v)) => (k.to_string(), Some(v.to_string())),
                    None => (a, None),
                };
                if VALUED.contains(&k.as_str()) {
                    let v = inline.or_else(|| it.next()).ok_or_else(|| format!("{k} needs a value"))?;
                    opts.push((k, Some(v)));
                } else if !FLAGS.contains(&k.as_str()) {
                    unknown.push(format!("`{k}`"));
                } else if inline.is_some() {
                    return Err(format!("{k} takes no value"));
                } else {
                    opts.push((k, None));
                }
            } else {
                pos.push(a);
            }
        }
        // Before anything runs: a misspelt option must not run the command with defaults, or
        // leave its value behind as a positional (`--saveas x.ecproj` opening x.ecproj).
        if !unknown.is_empty() {
            let s = if unknown.len() == 1 { "" } else { "s" };
            return Err(format!("unknown option{s} {}", unknown.join(", ")));
        }
        let mut a = Args { pos, opts, project: None };
        a.project = match a.opt("--project") {
            Some(p) => Some(p.to_string()),
            None => a.pos.iter().position(|x| x.ends_with(".ecproj")).map(|i| a.pos.remove(i)),
        };
        // A bench's option on another subcommand is unknown there.
        if let Some(sub) = a.pos.first() {
            let misplaced = misplaced_fork_options(sub, &a.opts);
            if !misplaced.is_empty() {
                let s = if misplaced.len() == 1 { "" } else { "s" };
                return Err(format!("unknown option{s} {} for `{sub}`", misplaced.join(", ")));
            }
        }
        Ok(a)
    }
    fn flag(&self, k: &str) -> bool {
        self.opts.iter().any(|(o, _)| o == k)
    }
    /// Every value of a repeatable option, in order.
    fn opts(&self, k: &str) -> Vec<&str> {
        self.opts.iter().filter(|(o, _)| o == k).filter_map(|(_, v)| v.as_deref()).collect()
    }
    fn opt(&self, k: &str) -> Option<&str> {
        self.opts.iter().rev().find(|(o, _)| o == k).and_then(|(_, v)| v.as_deref())
    }
    fn num(&self, k: &str) -> Result<Option<f64>, String> {
        self.opt(k).map(|v| v.parse::<f64>().map_err(|_| format!("{k}: not a number: {v}"))).transpose()
    }
}

/// A comp/layer reference: number → id, `-` → none (active), else a name / `#n`.
fn reference(s: &str) -> Option<Value> {
    match s {
        "-" | "" => None,
        _ => Some(s.parse::<u64>().map(Value::from).unwrap_or_else(|_| json!(s))),
    }
}

/// JSON if it parses, else the bare string.
fn value_arg(s: &str) -> Value {
    serde_json::from_str(s).unwrap_or_else(|_| json!(s))
}

/// The command line as text. `std::env::args` panics on an argument that is not Unicode (a
/// Latin-1 file name on Linux). Every argument is used as a string, and a lossy copy would read or
/// write another file than the one named, so such an argument is a usage error naming it.
fn utf8_args(raw: impl IntoIterator<Item = std::ffi::OsString>) -> Result<Vec<String>, String> {
    raw.into_iter().map(|a| a.into_string().map_err(|a| format!("argument `{}` is not valid Unicode", a.to_string_lossy()))).collect()
}

fn main() {
    // Warnings and errors to standard error (`RUST_LOG` overrides), so a GPU that declines
    // frames or runs out of memory says so instead of silently rendering on the CPU.
    effectcraft_engine::logging::install_with("warn");
    let raw = match utf8_args(std::env::args_os().skip(1)) {
        Ok(raw) => raw,
        Err(e) => fail_usage(&e),
    };
    if matches!(raw.first().map(String::as_str), Some("--version" | "-V" | "version")) {
        say!("effectcraft-cli {}", env!("CARGO_PKG_VERSION"));
        return;
    }
    if raw.is_empty() || raw.iter().any(|a| a == "-h" || a == "--help") {
        say!("{USAGE}");
        std::process::exit(if raw.is_empty() { 2 } else { 0 });
    }
    let mut args = match Args::parse(raw) {
        Ok(a) => a,
        Err(e) => fail_usage(&e),
    };
    let json_out = args.flag("--json");
    if args.pos.is_empty() {
        fail_usage("missing subcommand");
    }
    let cmd = args.pos.remove(0);
    match run(&cmd, &args, json_out) {
        Ok(()) if stdout_broken() => std::process::exit(1),
        Ok(()) => {}
        Err(Failure::Usage(e)) => fail_usage(&e),
        Err(Failure::Exit(code, e)) => {
            if json_out {
                say!("{}", json!({"error": e}));
            }
            note!("effectcraft-cli {cmd}: {e}");
            std::process::exit(code);
        }
        Err(Failure::Error(e)) => {
            if json_out {
                say!("{}", json!({"error": e}));
            }
            let detail = e.strip_prefix(&format!("{cmd}: ")).unwrap_or(&e);
            note!("effectcraft-cli {cmd}: {detail}");
            std::process::exit(1);
        }
    }
}

fn fail_usage(e: &str) -> ! {
    note!("effectcraft-cli: {e}\n{USAGE}");
    std::process::exit(2)
}

enum Failure {
    Usage(String),
    Error(String),
    /// An error with its own exit status (`validate`, `script --strict`: 4).
    Exit(i32, String),
}
impl From<effectcraft_automation::Error> for Failure {
    fn from(e: effectcraft_automation::Error) -> Self {
        Failure::Error(e.to_string())
    }
}
impl From<String> for Failure {
    fn from(e: String) -> Self {
        Failure::Error(e)
    }
}

/// Most bytes `run --commands` reads from a file or standard input: the steps are untrusted input.
const MAX_COMMANDS_BYTES: u64 = 64 * 1024 * 1024;
/// Most steps one `run --commands` takes.
const MAX_COMMANDS_STEPS: usize = 100_000;

/// The text of `--commands source`: the file `source`, or standard input for `-`, refused past
/// [`MAX_COMMANDS_BYTES`]. This reader, [`parse_commands`] and [`command_step`] are ported from
/// vectorcraft-cli's (storytold/vectorcraft#3630), with a tuple in place of its `Step` enum.
fn read_commands(source: &str) -> Result<String, String> {
    use std::io::Read;
    let mut bytes = vec![];
    let read = if source == "-" {
        std::io::stdin().lock().take(MAX_COMMANDS_BYTES + 1).read_to_end(&mut bytes)
    } else {
        std::fs::File::open(source).and_then(|f| f.take(MAX_COMMANDS_BYTES + 1).read_to_end(&mut bytes))
    };
    read.map_err(|e| format!("--commands {source}: {e}"))?;
    if bytes.len() as u64 > MAX_COMMANDS_BYTES {
        return Err(format!("--commands {source}: more than {} MiB of steps", MAX_COMMANDS_BYTES / (1024 * 1024)));
    }
    String::from_utf8(bytes).map_err(|_| format!("--commands {source}: not UTF-8 text"))
}

/// The steps of `--commands source` from its `text`: a JSON array of `{"command": ID, "params":
/// {…}}` objects (`"id"` may stand for `"command"`), or one such object per line (JSON Lines, blank
/// lines skipped). `first` is the run's index of the first of them, which an error names with the
/// entry's place in the text.
fn parse_commands(source: &str, text: &str, first: usize) -> Result<Vec<(String, Value)>, String> {
    // Notepad on Windows starts UTF-8 files with a byte order mark.
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    let too_many = || format!("--commands {source}: more than {MAX_COMMANDS_STEPS} steps");
    // Each entry with where it is in the text: its line for JSON Lines.
    let mut entries: Vec<(Option<usize>, Value)> = vec![];
    if text.trim_start().starts_with('[') {
        let v: Value = serde_json::from_str(text).map_err(|e| format!("--commands {source}: {e}"))?;
        let Value::Array(items) = v else { return Err(format!("--commands {source}: not a JSON array")) };
        if items.len() > MAX_COMMANDS_STEPS {
            return Err(too_many());
        }
        entries.extend(items.into_iter().map(|v| (None, v)));
    } else {
        for (n, line) in text.lines().enumerate().filter(|(_, l)| !l.trim().is_empty()) {
            if entries.len() == MAX_COMMANDS_STEPS {
                return Err(too_many());
            }
            let v = serde_json::from_str(line).map_err(|e| format!("--commands {source}: step {} (line {}): {e}", first + entries.len(), n + 1))?;
            entries.push((Some(n + 1), v));
        }
    }
    entries
        .into_iter()
        .enumerate()
        .map(|(k, (line, v))| {
            command_step(v).map_err(|e| {
                let place = line.map_or_else(|| format!("entry {}", k + 1), |l| format!("line {l}"));
                format!("--commands {source}: step {} ({place}): {e}", first + k)
            })
        })
        .collect()
}

/// The command id and params of one `--commands` entry, `{"command": ID, "params": {…}}`.
fn command_step(v: Value) -> Result<(String, Value), String> {
    let Value::Object(mut o) = v else { return Err("a step must be an object such as {\"command\": \"comp.new\", \"params\": {}}".into()) };
    let id = match (o.remove("command"), o.remove("id")) {
        (Some(Value::String(id)), None) | (None, Some(Value::String(id))) => id,
        (Some(_), Some(_)) => return Err("give `command` or `id`, not both".into()),
        (None, None) => return Err("no `command`".into()),
        _ => return Err("`command` must be a string, a command id".into()),
    };
    let params = match o.remove("params") {
        None | Some(Value::Null) => json!({}),
        Some(p @ Value::Object(_)) => p,
        Some(_) => return Err(format!("`params` of {id} must be a JSON object")),
    };
    if let Some(key) = o.keys().next() {
        return Err(format!("unknown key `{key}`: a step has `command` (or `id`) and `params`"));
    }
    Ok((id, params))
}

fn usage_err<T>(m: &str) -> Result<T, Failure> {
    Err(Failure::Usage(m.to_string()))
}

/// Build the backend: a bridge to the app, or a headless session with the requested project.
fn backend(args: &Args, default_demo: bool) -> Result<Backend, Failure> {
    if let Some(addr) = args.opt("--bridge") {
        if args.project.is_some() || args.flag("--demo") {
            return usage_err("--bridge drives the running app's project; use `exec file.open` to open another");
        }
        return Ok(Backend::bridge(addr)?);
    }
    let mut b = Backend::headless(session(args)?);
    if let Some(p) = &args.project {
        b.exec("file.open", json!({"path": p}))?;
    } else if args.flag("--demo") || (default_demo && !args.flag("--empty")) {
        b.exec("file.openDemoProject", json!({}))?;
    }
    Ok(b)
}

/// A wired session; `--gpu` attaches the GPU compositor (renders then follow the project's
/// renderer setting, GPU Acceleration by default).
fn session(args: &Args) -> Result<effectcraft_engine::Session, Failure> {
    let mut s = effectcraft_host::session();
    // Frame Blending ▸ AI renders with the desktop app's AI settings (ai.json).
    let ai = effectcraft_host::config_dir().and_then(|d| std::fs::read_to_string(d.join("ai.json")).ok());
    effectcraft_aibridge::install(effectcraft_aibridge::parse_settings(ai.as_deref()));
    // The shared ML worker host (started lazily by the first AI request).
    // It also installs the speech recogniser, so `captions.generate` runs headless.
    effectcraft_aibridge::worker::MlHost::ensure_installed(effectcraft_host::config_dir().as_deref());
    // setup.* (AI component downloads) for exec / run / mcp.
    effectcraft_engine::commands::setup_components::install(Some(effectcraft_aibridge::setup::components::manager(effectcraft_host::config_dir().as_deref())));
    if args.flag("--autosave") {
        let dir = effectcraft_host::config_dir().ok_or_else(|| Failure::Error("--autosave: no config directory; set EFFECTCRAFT_CONFIG_DIR".into()))?;
        // Read only auto-save settings. Opting in must not change headless rendering or load
        // the desktop's models, shortcuts, disk cache or recovery sentinel.
        use effectcraft_engine::config::ConfigStore;
        let config = effectcraft_engine::config::DirConfig::new(dir);
        if let Some(text) = config.read(effectcraft_engine::prefs::PREFS_FILE) {
            s.prefs.auto_save = effectcraft_engine::prefs::Prefs::from_json(&text).auto_save;
        }
        s.prefs.normalize();
    }
    if args.flag("--gpu") {
        let g = effectcraft_gpu::Gpu::try_headless().map_err(|e| Failure::Error(format!("--gpu: no usable GPU adapter ({e})")))?;
        s.accel = Some(std::sync::Arc::new(g));
    } else {
        s.accel_note = Some("headless: renders on the CPU unless started with --gpu".into());
    }
    Ok(s)
}

/// `--save` / `--save-as` after a mutating command.
fn maybe_save(b: &mut Backend, args: &Args) -> Result<Option<String>, Failure> {
    settle(b);
    let r = if let Some(p) = args.opt("--save-as") {
        b.exec("file.saveAs", json!({"path": p}))?
    } else if args.flag("--save") {
        b.exec("file.save", json!({})).map_err(|e| Failure::Error(format!("{e} (use --project F to save in place, or --save-as F)")))?
    } else {
        return Ok(None);
    };
    Ok(r.get("path").and_then(Value::as_str).map(str::to_string).or_else(|| args.opt("--save-as").map(str::to_string)))
}

/// Finish the background jobs a headless session started (`{"job":
/// "task:…"}` replies: Remove Silence measuring unmeasured audio, Scene Edit Detection, …): no
/// frame loop applies them in a one-shot process, so they'd be lost at exit or missing from the
/// saved project.
fn settle(b: &mut Backend) {
    if let Some(s) = b.session()
        && !s.tasks.is_empty()
    {
        s.wait_jobs();
        s.drain_events();
    }
}

fn tool(b: &mut Backend, name: &str, a: Value) -> Result<Value, Failure> {
    match tools::run(b, name, &a)? {
        Reply::Json(v) => Ok(v),
        Reply::Image { info, .. } => Ok(info),
    }
}

/// `script FILE.jsx [project]` / `script --eval CODE`: run JavaScript against a headless session
/// (an empty project unless one is given, or `--demo`) or the running app (`--bridge`).
fn script_cmd(args: &Args, json_out: bool) -> Result<(), Failure> {
    let (code, name) = match (args.opt("--eval"), args.pos.first()) {
        (Some(c), _) => (c.to_string(), "eval".to_string()),
        (None, Some(f)) => (std::fs::read_to_string(f).map_err(|e| Failure::Error(format!("cannot read {f}: {e}")))?, f.clone()),
        (None, None) => return usage_err("script needs a .jsx/.js file or --eval CODE"),
    };
    let _lock = project_lock::for_save(args)?;
    let mut b = backend(args, false)?;
    let r = b.exec("script.run", json!({"code": code, "name": name}))?;
    // `--strict` — a script that threw, or wrote an `ERR…` / `ERROR…` line (`$.error`
    // writes one), fails with exit 4 and saves nothing.
    let strict_lines = if args.flag("--strict") { strict_failures(&r) } else { vec![] };
    let strict_failed = args.flag("--strict") && (!strict_lines.is_empty() || r.get("error").is_some_and(|e| !e.is_null()));
    let saved = if strict_failed { None } else { maybe_save(&mut b, args)? };
    if json_out {
        let mut o = r.clone();
        if let Some(p) = &saved {
            o["saved"] = json!(p);
        }
        if strict_failed {
            o["strict"] = json!({"failed": true, "errors": strict_lines});
        }
        emit(&o, true);
    } else {
        if let Some(out) = r["output"].as_str().filter(|o| !o.is_empty()) {
            say!("{out}");
        }
        if !r["result"].is_null() && r["error"].is_null() {
            say!("{}", r["result"]);
        }
        if let Some(p) = saved {
            note!("saved {p}");
        }
    }
    if let Some(e) = r.get("error").filter(|e| !e.is_null()) {
        let pos = match (e["line"].as_u64(), e["column"].as_u64()) {
            (Some(l), Some(c)) => format!(":{l}:{c}"),
            (Some(l), None) => format!(":{l}"),
            _ => String::new(),
        };
        let msg = format!("{}{pos}: {}", e["file"].as_str().unwrap_or(&name), e["message"].as_str().unwrap_or("script error"));
        if strict_failed {
            return Err(Failure::Exit(4, format!("--strict: the script failed, nothing saved: {msg}")));
        }
        if json_out {
            std::process::exit(1);
        }
        return Err(Failure::Error(msg));
    }
    if strict_failed {
        let n = strict_lines.len();
        return Err(Failure::Exit(
            4,
            format!("--strict: the script reported {n} error line{}, nothing saved: {}", if n == 1 { "" } else { "s" }, strict_lines.join(" | ")),
        ));
    }
    Ok(())
}

/// The output lines of a script run that start with `ERR` (so `ERROR` too).
fn strict_failures(r: &Value) -> Vec<String> {
    r["output"].as_str().unwrap_or("").lines().map(str::trim_start).filter(|l| l.starts_with("ERR")).map(str::to_string).collect()
}

/// `ai-check`: [`effectcraft_aibridge::runtime::Runtime::check`]'s report and the
/// ML worker's `hello` (the worker is started for it, then stopped). Fails (exit 1) when the
/// worker can't start or answer, or when a CUDA build answers without the GPU or without ONNX
/// Runtime's CUDA provider.
fn ai_check(json_out: bool) -> Result<(), Failure> {
    use effectcraft_aibridge::worker::MlHost;
    let host = MlHost::ensure_installed(effectcraft_host::config_dir().as_deref());
    let hello = host.hello(std::time::Duration::from_secs(120));
    let report = host.report();
    host.stop();
    // A missing VC++ runtime is named, not ONNX Runtime's anonymous load failure.
    let vcpp = report.vcpp_line();
    let problem = match &hello {
        Err(e) => Some(format!("the ML worker did not answer: {e}")),
        Ok(_) if report.ok() && vcpp.is_some() => vcpp,
        Ok(h) if h.cuda_build && !h.device.starts_with("cuda:") => {
            Some(format!("the CUDA worker runs on the CPU: {}", h.device_error.as_deref().unwrap_or("no reason given")))
        }
        Ok(h) if h.cuda_build && !h.ort.cuda => Some(format!("ONNX Runtime has no CUDA: {}", h.ort.error.as_deref().unwrap_or("ONNX Runtime isn't loaded"))),
        Ok(_) if !report.ok() => Some(report.summary()),
        Ok(_) => None,
    };
    if json_out {
        let hello_v = match &hello {
            Ok(h) => serde_json::to_value(h).unwrap_or(Value::Null),
            Err(e) => json!({"error": e.to_string()}),
        };
        emit(&json!({"ok": problem.is_none(), "problem": problem, "summary": report.summary(), "report": report.lines(), "hello": hello_v}), true);
        if problem.is_some() {
            std::process::exit(1);
        }
        return Ok(());
    }
    for l in report.lines() {
        say!("{l}");
    }
    match &hello {
        Ok(h) => {
            say!("Worker hello: pid {}, protocol {}, device {}", h.pid, h.protocol, h.device);
            if let Some(v) = h.vram {
                say!("Video memory: {:.1} of {:.1} GB free", v.free as f64 / 1e9, v.total as f64 / 1e9);
            }
            say!(
                "ONNX Runtime: {} (CUDA: {}){}",
                h.ort.version.as_deref().unwrap_or("not loaded"),
                h.ort.cuda,
                h.ort.error.as_deref().map(|e| format!(" — {e}")).unwrap_or_default()
            );
        }
        Err(e) => say!("Worker hello: failed: {e}"),
    }
    match problem {
        Some(p) => Err(Failure::Error(p)),
        None => {
            say!("AI check passed");
            Ok(())
        }
    }
}

/// `system-check [--json]`: [`effectcraft_aibridge::setup::system`]'s rows (the card,
/// NVDEC / NVENC, the adapter, CPU and RAM, the runtime, the worker's hello, the models folder) and
/// the AI feature table. The worker is started for it, then stopped. Exit 1 when a row FAILs.
fn system_check(json_out: bool) -> Result<(), Failure> {
    use effectcraft_aibridge::setup::system;
    use effectcraft_aibridge::worker::MlHost;
    let adapter = {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let infos: Vec<wgpu::AdapterInfo> =
            pollster::block_on(instance.enumerate_adapters(wgpu::Backends::DX12 | wgpu::Backends::VULKAN)).iter().map(wgpu::Adapter::get_info).collect();
        let pick = infos.iter().find(|i| i.device_type == wgpu::DeviceType::DiscreteGpu).or_else(|| infos.first());
        pick.map(|i| system::adapter_line(&i.name, &format!("{:?}", i.backend), &format!("{:?}", i.device_type)))
    };
    let machine = system::Machine {
        cpu: effectcraft_engine::sysinfo::cpu_name(),
        cores: effectcraft_engine::sysinfo::cpu_cores(),
        ram_total: effectcraft_engine::sysinfo::memory().map(|m| m.total),
        adapter,
        emulation: system::emulation_line(),
    };
    let host = MlHost::ensure_installed(effectcraft_host::config_dir().as_deref());
    let facts = system::gather(&host, machine, std::time::Duration::from_secs(120));
    host.stop();
    let rep = system::report(&facts);
    if json_out {
        emit(&rep.to_json(), true);
    } else {
        say!("{}", rep.text());
    }
    match rep.fails() {
        0 => Ok(()),
        _ if json_out => std::process::exit(1),
        n => Err(Failure::Error(format!("system check: {n} problem{}", if n == 1 { "" } else { "s" }))),
    }
}

/// `models manifest|copy`: [`effectcraft_aibridge::setup::models`] over the worker's `check`
/// (the worker is started for it, then stopped). `--vram` defaults to the worker's card.
/// `setup list | download <id>... | remove <id>`: the AI components, with the app's own
/// catalog, folders, free-space check and download manager (`setup.*` in the app).
fn setup_cmd(args: &Args, json_out: bool) -> Result<(), Failure> {
    use effectcraft_components::{State, size_text};
    let sub = args.pos.first().map(String::as_str).unwrap_or("");
    let ids: Vec<&str> = args.pos.iter().skip(1).map(String::as_str).collect();
    let cfg = effectcraft_host::config_dir();
    let m = effectcraft_aibridge::setup::components::manager(cfg.as_deref());
    let line = |v: &effectcraft_components::View| {
        let state = match &v.state {
            State::Installed => "installed".to_string(),
            State::NotInstalled => format!("not installed, {} to download", size_text(v.remaining_bytes)),
            State::Queued => "queued".into(),
            State::Downloading { done, total, file } => format!("downloading {file} ({} of {})", size_text(*done), size_text(*total)),
            State::Verifying { file, .. } => format!("checking {file}"),
            State::Extracting { file } => format!("unpacking {file}"),
            State::Failed { message } => format!("failed: {message}"),
            State::Unavailable { reason } => format!("unavailable: {reason}"),
        };
        let room = match (v.fits, v.free_bytes, &v.drive) {
            (false, Some(free), Some(d)) => format!(" [needs {}, {d} has {} free]", size_text(v.needed_bytes), size_text(free)),
            _ => String::new(),
        };
        format!("{:<22} {:<24} {:>8}  {:?}  {state}{room}", v.id, v.name, size_text(v.installed_bytes), v.tier)
    };
    match sub {
        "list" => {
            if !m.install_bundled().is_empty() {
                m.wait_idle(std::time::Duration::from_secs(600));
            }
            let all = m.list();
            if json_out {
                emit(&json!(all), true);
            } else {
                let f = m.folders();
                say!("Models folder: {}", f.models.as_ref().map_or_else(|| "(none)".into(), |p| p.display().to_string()));
                say!("AI libraries:  {}", f.ort.as_ref().and_then(|p| p.parent()).map_or_else(|| "(none)".into(), |p| p.display().to_string()));
                for v in &all {
                    say!("{}", line(v));
                }
            }
            Ok(())
        }
        "download" => {
            if ids.is_empty() {
                return usage_err("setup download: name the components (see `setup list`)");
            }
            // Packaging reuses checked downloads (`--cache`) and gets only what it names.
            m.set_cache(args.opt("--cache").map(std::path::PathBuf::from));
            let queued = m.download(&ids, !args.flag("--no-needs")).map_err(Failure::Error)?;
            if queued.is_empty() {
                say!("Nothing to download: already installed.");
                return Ok(());
            }
            say!("Queued: {}", queued.join(", "));
            let mut last = String::new();
            while !m.wait_idle(std::time::Duration::from_millis(1000)) {
                if let Some(v) = m.status().active.and_then(|id| m.view(&id)) {
                    let l = line(&v);
                    if l != last {
                        say!("{l}");
                        last = l;
                    }
                }
            }
            let mut failed = vec![];
            for id in &queued {
                if let Some(v) = m.view(id) {
                    say!("{}", line(&v));
                    if let State::Failed { message } = v.state {
                        failed.push(format!("{id}: {message}"));
                    }
                }
            }
            if failed.is_empty() { Ok(()) } else { Err(Failure::Error(failed.join("; "))) }
        }
        "remove" => {
            let [id] = ids.as_slice() else { return usage_err("setup remove: name one component") };
            let r = m.remove(id).map_err(Failure::Error)?;
            if json_out {
                emit(&json!(r), true);
            } else {
                say!("Removed {} files, {} freed", r.files, size_text(r.freed_bytes));
                for k in &r.kept {
                    say!("Kept (another component uses it): {k}");
                }
                for p in &r.problems {
                    say!("Problem: {p}");
                }
            }
            Ok(())
        }
        "import" => {
            let [id] = ids.as_slice() else { return usage_err("setup import: name one component") };
            let Some(from) = args.opt("--from") else { return usage_err("setup import: --from DIR is required") };
            let r = m.import(id, std::path::Path::new(from)).map_err(Failure::Error)?;
            if json_out {
                emit(&json!(r), true);
            } else {
                say!("Imported {id}: {} files, {} (checked against the catalog)", r.copied, size_text(r.bytes));
            }
            Ok(())
        }
        _ => usage_err("setup: use `setup list`, `setup download <id>...`, `setup import <id> --from DIR` or `setup remove <id>`"),
    }
}

fn models_cmd(args: &Args, json_out: bool) -> Result<(), Failure> {
    use effectcraft_aibridge::setup::models;
    use effectcraft_aibridge::worker::MlHost;
    use effectcraft_ml_protocol::{CheckParams, CheckReply, Command};
    let sub = args.pos.first().map(String::as_str).unwrap_or("");
    if !matches!(sub, "manifest" | "copy") {
        return usage_err("models: use `models manifest` or `models copy --to DIR`");
    }
    if sub == "manifest" && args.opt("--to").is_some() {
        return usage_err("models manifest: --to belongs to `models copy`");
    }
    let to = match (sub, args.opt("--to")) {
        ("copy", None) => return usage_err("models copy: --to DIR is required"),
        (_, to) => to.map(std::path::PathBuf::from),
    };
    let only: Vec<String> =
        args.opt("--features").map(|f| f.split(',').map(|s| s.trim().to_lowercase()).filter(|s| !s.is_empty()).collect()).unwrap_or_default();
    let vram_arg = match args.num("--vram").map_err(Failure::Usage)? {
        Some(gb) => Some(models::vram_bytes(gb).ok_or_else(|| Failure::Usage("--vram: give the card's video memory in GB (for example 6)".into()))?),
        None => None,
    };
    let timeout = std::time::Duration::from_secs(120);
    let host = MlHost::ensure_installed(effectcraft_host::config_dir().as_deref());
    let got = host.hello(timeout).map_err(|e| e.to_string()).and_then(|h| {
        let r = host.call_as::<CheckReply>(&Command::Check(CheckParams { models: None, verify: false }), timeout).map_err(|e| e.to_string())?;
        Ok((h, r))
    });
    host.stop();
    let (hello, reply) = got.map_err(|e| Failure::Error(format!("the ML worker did not answer: {e}")))?;
    let vram = vram_arg.or(hello.vram.map(|v| v.total));
    let m = models::manifest(&reply, vram, &only).map_err(Failure::Error)?;
    if sub == "manifest" {
        if json_out {
            emit(&m.to_json(), true);
        } else {
            say!("{}", m.text());
        }
        return Ok(());
    }
    let Some(to) = to else { return usage_err("models copy: --to DIR is required") };
    say!("Copying {} in {} files to {}", effectcraft_aibridge::setup::format_size(m.bytes_present()), m.files().len(), to.display());
    let rep = models::copy(&m, &to, &mut |l| say!("{l}")).map_err(Failure::Error)?;
    say!("Copied {} files ({}), {} already there; sizes and SHA-256 checked", rep.copied, effectcraft_aibridge::setup::format_size(rep.bytes), rep.skipped);
    Ok(())
}

/// `replay SCRIPT.jsonl`: run a repro script against a headless session (its start line picks
/// the project) and report every step. Exits 1 when the replay fails.
fn replay_cmd(args: &Args, json_out: bool) -> Result<(), Failure> {
    use effectcraft_engine::replay;
    let Some(file) = args.pos.first() else { return usage_err("replay needs a .jsonl script") };
    if args.opt("--bridge").is_some() || args.project.is_some() || args.flag("--demo") || args.flag("--empty") {
        return usage_err("replay runs headless from the script's start line ({\"start\": \"new\" | \"demo\" | {\"project\": path}})");
    }
    use std::io::Read;
    let path = std::path::Path::new(file);
    let input = std::fs::File::open(path).map_err(|e| Failure::Error(format!("cannot read {file}: {e}")))?;
    // Bound the read itself: metadata can be stale or describe a pipe rather than its contents.
    let mut script = String::new();
    input.take(replay::MAX_SCRIPT_BYTES as u64 + 1).read_to_string(&mut script).map_err(|e| Failure::Error(format!("cannot read {file}: {e}")))?;
    if script.len() > replay::MAX_SCRIPT_BYTES {
        return Err(Failure::Error(format!("{file} is larger than {} MB", replay::MAX_SCRIPT_BYTES >> 20)));
    }
    let mut s = session(args)?;
    let opts = replay::Options { keep_going: args.flag("--keep-going"), base_dir: path.parent().map(std::path::Path::to_path_buf) };
    let report = replay::run(&mut s, &script, &opts);
    if json_out {
        emit(&serde_json::to_value(&report).unwrap_or_else(|e| json!({"error": e.to_string()})), true);
    } else {
        for st in &report.steps {
            let what = st.command.as_deref().unwrap_or(st.kind);
            match (&st.error, st.ok) {
                (None, _) => say!("line {:>4}  ok    {what}", st.line),
                (Some(e), true) => say!("line {:>4}  ok    {what} (tolerated error: {e})", st.line),
                (Some(e), false) => say!("line {:>4}  FAIL  {what}: {e}", st.line),
            }
        }
    }
    let Some(first) = &report.first_failure else {
        if !json_out {
            say!("replay ok: {} steps", report.steps.len());
        }
        return Ok(());
    };
    let msg = format!(
        "failed at line {} ({}){}: {}{}",
        first.line,
        first.command.as_deref().unwrap_or(first.kind),
        if report.panicked { ", a command panicked" } else { "" },
        first.error.as_deref().unwrap_or(""),
        if report.skipped > 0 { format!(" ({} later steps not run)", report.skipped) } else { String::new() }
    );
    if json_out {
        note!("effectcraft-cli replay: {msg}");
        std::process::exit(1);
    }
    Err(Failure::Error(msg))
}

/// Print a result: compact JSON with `--json`, else pretty JSON.
fn emit(v: &Value, json_out: bool) {
    if json_out {
        say!("{v}");
    } else {
        say!("{}", serde_json::to_string_pretty(v).unwrap_or_default());
    }
}

fn run(cmd: &str, args: &Args, json_out: bool) -> Result<(), Failure> {
    if args.flag("--autosave") && cmd != "mcp" {
        return usage_err("--autosave is only supported by mcp");
    }
    template::validate(cmd, args)?;
    match cmd {
        // P8b
        "ai-check" => ai_check(json_out)?,
        "system-check" => system_check(json_out)?,
        "models" => models_cmd(args, json_out)?,
        "setup" => setup_cmd(args, json_out)?,
        "render" => render(args, json_out)?,
        "bench" => bench_cmd(args)?,
        "retime-bench" => retime_bench::run(args, json_out)?,
        "audio-isolate" => audio_isolate::run(args, json_out)?,
        "cutout-bench" => cutout_bench::run(args, json_out)?,
        "upscale-bench" => upscale_bench::run(args, json_out)?,
        "info" => {
            let mut b = backend(args, true)?;
            let p = tool(&mut b, "get_project", json!({}))?;
            let comp = tool(&mut b, "get_comp", json!({})).ok();
            let info = json!({
                "version": env!("CARGO_PKG_VERSION"),
                "mode": if b.is_bridge() { "bridge" } else { "headless" },
                "commands": effectcraft_engine::command_specs().len(),
                "effects": effectcraft_engine::effects::registry().len(),
                "project": p,
                "activeComp": comp,
            });
            if json_out {
                emit(&info, true);
            } else {
                say!(
                    "Hollistic {} ({}), {} commands, {} effects",
                    info["version"].as_str().unwrap_or(""),
                    info["mode"].as_str().unwrap_or(""),
                    info["commands"],
                    info["effects"]
                );
                say!("project: {}", p["path"].as_str().unwrap_or("(unsaved)"));
                for i in p["items"].as_array().into_iter().flatten() {
                    say!("  item {:>3}  {:<12} {}", i["id"], i["type"].as_str().unwrap_or(""), i["name"].as_str().unwrap_or(""));
                }
                if let Some(c) = comp {
                    say!(
                        "active comp {} \"{}\" {}x{} @ {} fps, {} s",
                        c["id"],
                        c["name"].as_str().unwrap_or(""),
                        c["width"],
                        c["height"],
                        c["frameRate"],
                        c["duration"]
                    );
                    for l in c["layers"].as_array().into_iter().flatten() {
                        say!("  #{:<3} id {:<4} {:<10} {}", l["index"], l["id"], l["type"].as_str().unwrap_or(""), l["name"].as_str().unwrap_or(""));
                    }
                }
            }
        }
        "commands" => list_commands_cmd(args, json_out)?,
        "exec" if args.flag("--list") => list_commands_cmd(args, json_out)?,
        "script" => script_cmd(args, json_out)?,
        // Agent checking commands.
        "render-frames" => frames::run(args, json_out)?,
        "inspect-layout" => layout::run(args, json_out)?,
        "validate" => validate::run(args, json_out)?,
        "replay" => replay_cmd(args, json_out)?,
        "exec" => {
            let Some(id) = args.pos.first().cloned() else { return usage_err("exec needs a command id") };
            let params = match (args.opt("--params"), args.pos.get(1).map(String::as_str)) {
                (Some(p), _) | (None, Some(p)) => serde_json::from_str(p).map_err(|e| Failure::Usage(format!("params are not valid JSON: {e}")))?,
                (None, None) => json!({}),
            };
            let _lock = project_lock::for_save(args)?;
            let mut b = backend(args, true)?;
            let r = b.exec(&id, params)?;
            if let Some(e) = failed_render(&id, &r) {
                return Err(Failure::Error(e));
            }
            let saved = maybe_save(&mut b, args)?;
            emit(&with_saved(r, saved), json_out);
        }
        "run" => {
            let mut pairs = args.pos.clone();
            // Windows caps a command line at 32 767 characters: long batches come from a file.
            if let Some(f) = args.opt("--args-file") {
                let text = std::fs::read_to_string(f).map_err(|e| Failure::Usage(format!("--args-file {f}: {e}")))?;
                pairs.extend(text.lines().map(str::trim).filter(|l| !l.is_empty()).map(String::from));
            }
            let sources = args.opts("--commands");
            if pairs.is_empty() && sources.is_empty() {
                return usage_err("run needs <command-id> [<json>] pairs or --commands FILE|-");
            }
            let mut steps = vec![];
            let mut i = 0;
            while i < pairs.len() {
                let id = pairs[i].clone();
                let params = match pairs.get(i + 1).filter(|p| p.trim_start().starts_with('{')) {
                    Some(p) => {
                        i += 1;
                        serde_json::from_str(p).map_err(|e| Failure::Usage(format!("{id}: params are not valid JSON: {e}")))?
                    }
                    None => json!({}),
                };
                i += 1;
                steps.push((id, params));
            }
            if sources.iter().filter(|s| **s == "-").count() > 1 {
                return usage_err("--commands - is given twice: standard input is read once");
            }
            for &source in &sources {
                let text = read_commands(source).map_err(Failure::Usage)?;
                steps.extend(parse_commands(source, &text, steps.len()).map_err(Failure::Usage)?);
            }
            if steps.is_empty() {
                return Err(Failure::Usage(format!("--commands {}: no commands", sources.join(", "))));
            }
            let _lock = project_lock::for_save(args)?;
            let mut b = backend(args, true)?;
            let mut results = vec![];
            // The step's index closes the message: a generated list repeats ids, and callers match
            // the leading `<id>: `.
            for (n, (id, params)) in steps.into_iter().enumerate() {
                let r = b.exec(&id, params).map_err(|e| Failure::Error(format!("{id}: {e} (step {n})")))?;
                // The next command sees what this one started.
                settle(&mut b);
                if let Some(e) = failed_render(&id, &r) {
                    return Err(Failure::Error(format!("{id}: {e} (step {n})")));
                }
                if !json_out {
                    emit(&r, false);
                }
                results.push(json!({"command": id, "result": r}));
            }
            let saved = maybe_save(&mut b, args)?;
            if json_out {
                emit(&with_saved(json!(results), saved), true);
            }
        }
        "props" => {
            let [comp, layer] = positional::<2>(args, "props <comp> <layer>")?;
            let mut b = backend(args, true)?;
            let a = json!({"comp": reference(&comp), "layer": reference(&layer), "flat": args.flag("--flat") || !json_out, "time": args.num("--time")?, "depth": args.num("--depth")?});
            let v = tool(&mut b, "get_layer", a)?;
            if json_out {
                emit(&v, true);
            } else {
                say!("layer {} \"{}\" ({}) at {} s", v["id"], v["name"].as_str().unwrap_or(""), v["type"].as_str().unwrap_or(""), v["time"]);
                for p in v["properties"].as_array().into_iter().flatten() {
                    let mut extra = String::new();
                    if let Some(k) = p.get("keys") {
                        extra += &format!("  [{k} keys]");
                    }
                    if let Some(e) = p.get("expression").and_then(Value::as_str) {
                        extra += &format!("  expr: {e}");
                    }
                    say!("  {:<44} {:<8} {}{extra}", p["path"].as_str().unwrap_or(""), p["type"].as_str().unwrap_or(""), value_text(p));
                }
            }
        }
        "get" => {
            let [comp, layer, path] = positional::<3>(args, "get <comp> <layer> <path>")?;
            let mut b = backend(args, true)?;
            let v = tool(&mut b, "get_property", json!({"comp": reference(&comp), "layer": reference(&layer), "path": path, "time": args.num("--time")?}))?;
            emit(&v, json_out);
        }
        "set" => {
            let expr = args.opt("--expression").map(str::to_string);
            let need = if expr.is_some() { 3 } else { 4 };
            if args.pos.len() < need {
                return usage_err("set <comp> <layer> <path> <value> [--time S] [--expression E]");
            }
            let (comp, layer, path) = (args.pos[0].clone(), args.pos[1].clone(), args.pos[2].clone());
            let value = args.pos.get(3).map(|v| value_arg(v));
            let _lock = project_lock::for_save(args)?;
            let mut b = backend(args, true)?;
            let a =
                json!({"comp": reference(&comp), "layer": reference(&layer), "path": path, "value": value, "time": args.num("--time")?, "expression": expr});
            let v = tool(&mut b, "set_property", a)?;
            let saved = maybe_save(&mut b, args)?;
            emit(&with_saved(v, saved), json_out);
        }
        "render-frame" | "frame" => {
            let mut b = if args.opt("--template").is_some() {
                let mut s = session(args)?;
                template::prepare(&mut s, args)?;
                Backend::headless(s)
            } else {
                backend(args, true)?
            };
            let comp = args.opt("--comp").and_then(reference);
            let mut time = args.num("--time")?;
            let mut max_side = args.num("--max-side")?.map(|m| m as u32).unwrap_or(0);
            let needs_info = args.opt("--frame").is_some() || args.opt("--scale").is_some();
            if needs_info {
                let c = tool(&mut b, "get_comp", json!({"comp": comp}))?;
                if let Some(f) = args.num("--frame")? {
                    time = Some(f / c["frameRate"].as_f64().unwrap_or(30.0));
                }
                if let Some(k) = args.num("--scale")? {
                    let long = c["width"].as_f64().unwrap_or(0.0).max(c["height"].as_f64().unwrap_or(0.0));
                    max_side = (long * k).round().max(1.0) as u32;
                }
            }
            let out = args.opt("--out").unwrap_or("frame.png").to_string();
            let t0 = std::time::Instant::now();
            let f = b.render_to_file(comp.as_ref(), time, max_side, args.flag("--transparent"), &out)?;
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            let mut info = json!({"path": out, "comp": f.comp, "time": f.time, "width": f.width, "height": f.height, "ms": (ms * 10.0).round() / 10.0});
            if let Some(w) = &f.warning {
                info["warning"] = json!(w);
            }
            if json_out {
                emit(&info, true);
            } else {
                note!("rendered {}x{} at {:.3}s in {ms:.1} ms -> {out}", f.width, f.height, f.time);
                if let Some(w) = &f.warning {
                    note!("warning: {w}");
                }
            }
        }
        "mcp" => {
            if args.flag("--autosave") && args.opt("--bridge").is_some() {
                return usage_err("--autosave is for headless MCP; the bridged app owns its auto-saves");
            }
            let mut b = backend(args, false)?;
            let (read, write) = (args.opts("--automation-read-root"), args.opts("--automation-write-root"));
            if !read.is_empty() || !write.is_empty() {
                let roots = |r: Vec<&str>| r.into_iter().map(std::path::PathBuf::from).collect::<Vec<_>>();
                b.confine(effectcraft_automation::confine::Confinement::new(&roots(read), &roots(write))?);
            }
            let server = McpServer::new(b);
            let mut server = if args.flag("--autosave") {
                let root =
                    effectcraft_host::config_dir().ok_or_else(|| Failure::Error("--autosave: no config directory; set EFFECTCRAFT_CONFIG_DIR".into()))?;
                server.with_autosave(&root)?
            } else {
                server
            };
            // A client that closes its end of stdout has ended the session.
            match server.serve_stdio() {
                Err(e) if e.kind() != std::io::ErrorKind::BrokenPipe => return Err(e.to_string().into()),
                _ => {}
            }
        }
        other => return usage_err(&format!("unknown subcommand `{other}`")),
    }
    Ok(())
}

fn positional<const N: usize>(args: &Args, usage: &str) -> Result<[String; N], Failure> {
    if args.pos.len() < N {
        return usage_err(usage);
    }
    Ok(std::array::from_fn(|i| args.pos[i].clone()))
}

/// `renderQueue.render` reports a failed item in its result, not as an error. Under `run`/`exec`
/// that item fails the command, as it fails `render --queue`.
fn failed_render(id: &str, r: &Value) -> Option<String> {
    if id != "renderQueue.render" {
        return None;
    }
    let failed: Vec<String> = r["items"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|i| Some(format!("{}: {}", i["compName"].as_str().unwrap_or("?"), i["status"].get("Failed")?.as_str().unwrap_or("failed"))))
        .collect();
    (!failed.is_empty()).then(|| failed.join("; "))
}

fn with_saved(v: Value, saved: Option<String>) -> Value {
    match saved {
        None => v,
        Some(p) => json!({"result": v, "saved": p}),
    }
}

/// A relative `--out` is relative to the working directory, like `--project` and every other CLI
/// path. The Render Queue alone would resolve it against the project's folder.
fn from_cwd(path: &str) -> Result<String, Failure> {
    std::path::absolute(path).map(|p| p.to_string_lossy().into_owned()).map_err(|e| Failure::Error(format!("render: cannot resolve --out {path}: {e}")))
}

/// `render`: queue `--comp` (or the active comp) with the given settings unless `--queue`, then
/// render the queue with a progress line on stderr. Fails if any item fails.
fn render(args: &Args, json_out: bool) -> Result<(), Failure> {
    use effectcraft_engine::project::render_queue::{OutputFormat, RenderStatus};
    if args.opt("--bridge").is_some() {
        return usage_err("render runs headless; use `exec renderQueue.add` / `renderQueue.render` with --bridge");
    }
    let mut s = session(args)?;
    if args.opt("--template").is_some() {
        template::prepare(&mut s, args)?;
    } else if let Some(p) = &args.project {
        s.execute("file.open", json!({"path": p})).map_err(|e| Failure::Error(e.to_string()))?;
    } else if args.flag("--demo") || !args.flag("--empty") {
        s.execute("file.openDemoProject", json!({})).map_err(|e| Failure::Error(e.to_string()))?;
    }
    let err = |e: effectcraft_engine::EngineError| match e {
        effectcraft_engine::EngineError::BadParams { cmd, msg } if cmd == "renderQueue.add" && msg.starts_with("format: ") => {
            Failure::Error(format!("render: invalid parameters: {msg}"))
        }
        other => Failure::Error(other.to_string()),
    };
    if !args.flag("--queue") {
        let Some(out) = args.opt("--out") else { return usage_err("render: --out FILE is required (or --queue)") };
        let out = &from_cwd(out)?;
        let mut p = json!({"output": out});
        if let Some(c) = args.opt("--comp") {
            p["comp"] = json!(c);
        }
        let ext = std::path::Path::new(out).extension().map(|e| e.to_string_lossy().to_string());
        if let Some(f) = args.opt("--format").map(str::to_string).or(ext) {
            p["format"] = json!(f);
        }
        match (args.num("--start")?, args.num("--end")?) {
            (None, None) => p["timeSpan"] = json!(if args.flag("--work-area") { "workArea" } else { "comp" }),
            (a, b) => {
                p["start"] = json!(a.unwrap_or(0.0));
                if let Some(b) = b {
                    p["end"] = json!(b);
                }
            }
        }
        if let Some(v) = args.num("--fps")? {
            p["frameRate"] = json!(v);
        }
        if let Some(r) = args.opt("--resolution").or(args.opt("--scale")) {
            p["resolution"] = r.parse::<f64>().map(|v| json!(v)).unwrap_or(json!(r));
        }
        for (flag, key) in [("--quality", "quality"), ("--channels", "channels"), ("--prores", "proresProfile"), ("--audio", "audio")] {
            if let Some(v) = args.opt(flag) {
                p[key] = json!(v);
            }
        }
        if let Some(v) = args.num("--jpeg-quality")? {
            p["quality"] = json!(v);
        }
        if let Some(v) = args.num("--bitrate")? {
            p["bitrate"] = json!(v);
            // VP9 WebM encodes by quality unless told to target the bitrate.
            // The format parser decides what is WebM, so its aliases (`vp9`, `webmvp9opus`) count.
            if p["format"].as_str().and_then(OutputFormat::from_name) == Some(OutputFormat::WebM) {
                p["webmBitrate"] = json!(true);
            }
        }
        for (flag, key) in [
            ("--profile", "profile"),
            ("--level", "level"),
            ("--rate-control", "rateControl"),
            ("--webm-codec", "webmCodec"),
            ("--encoder", "encoder"),
            ("--opus-app", "opusApplication"),
            ("--exr-compression", "exrCompression"),
            ("--exr-depth", "exrBitDepth"),
        ] {
            if let Some(v) = args.opt(flag) {
                p[key] = json!(v);
            }
        }
        for (flag, key) in [("--video-quality", "quality"), ("--keyint", "keyframeInterval"), ("--audio-bitrate", "audioBitrate")] {
            if let Some(v) = args.num(flag)? {
                p[key] = json!(v);
            }
        }
        // AI upscale output: `MODEL[:FACTOR]` or `off`.
        if let Some(v) = args.opt("--ai-upscale") {
            let (m, f) = v.split_once(':').map_or((v, None), |(m, f)| (m, Some(f)));
            p["aiUpscale"] = json!(m);
            if let Some(f) = f {
                let Ok(f) = f.parse::<u64>() else { return usage_err("render: --ai-upscale auto|MODEL[:2|4]") };
                p["aiUpscaleFactor"] = json!(f);
            }
        }
        // Render exactly this item: unqueue whatever the project's queue already holds.
        for k in 0..s.project.render_queue.len() {
            let _ = s.execute("renderQueue.setRender", json!({"index": k + 1, "render": false}));
        }
        let r = s.execute("renderQueue.add", p).map_err(err)?;
        note!(
            "{} → {} ({}×{}, {} frames, {})",
            r["compName"].as_str().unwrap_or("?"),
            r["outputPath"].as_str().unwrap_or("?"),
            r["width"],
            r["height"],
            r["frames"],
            r["outputModuleSummary"].as_str().unwrap_or("")
        );
    }
    let attempted: std::collections::HashSet<u64> = s.project.render_queue.iter().filter(|i| i.is_queued()).map(|i| i.id).collect();
    s.execute("renderQueue.render", json!({"wait": false})).map_err(err)?;
    let tty = std::io::IsTerminal::is_terminal(&std::io::stderr());
    // `--progress`: one line per update for a program reading stderr (a terminal gets the live line).
    let lines = args.flag("--progress") && !tty;
    let (mut last_line, mut last_done) = (std::time::Instant::now(), u64::MAX);
    let mut last_stage: Option<String> = None;
    while s.is_rendering() {
        std::thread::sleep(std::time::Duration::from_millis(100));
        // What an item does before its first frame (Remove Background's masks, a
        // Warp Stabilizer analysis, …), once per step: it can take minutes.
        if let Some(p) = s.render_progress()
            && p.done == 0
            && p.stage.is_some()
            && p.stage != last_stage
        {
            last_stage = p.stage.clone();
            if tty {
                note!();
            }
            note!("{}…", p.stage.as_deref().unwrap_or_default());
        }
        if lines
            && last_line.elapsed() >= std::time::Duration::from_millis(250)
            && let Some(p) = s.render_progress()
            && p.done != last_done
        {
            last_line = std::time::Instant::now();
            last_done = p.done;
            let left = p.remaining.map_or_else(|| "-".to_string(), |r| format!("{r:.1}"));
            note!("progress {} {} {:.1} {left}", p.done, p.total, p.item_elapsed);
        }
        if tty && let Some(p) = s.render_progress() {
            let left = p.remaining.map(|r| format!(", ~{r:.1}s left")).unwrap_or_default();
            let _ = write!(
                std::io::stderr(),
                "
  [{}/{}] frame {}/{}  {:.1}s{left}\x1b[K",
                (p.items_done + 1).min(p.items_total),
                p.items_total,
                p.done,
                p.total,
                p.item_elapsed
            );
        }
        s.poll_render();
    }
    s.poll_render();
    if tty {
        note!();
    }
    let mut results = vec![];
    let mut failed = vec![];
    for it in s.project.render_queue.iter().filter(|i| attempted.contains(&i.id)) {
        let name = s.project.item(it.comp).map(|i| i.name.clone()).unwrap_or_else(|| "?".into());
        match &it.status {
            RenderStatus::Done => {
                // An item done with warnings (a frozen Remove Background cut
                // again, footage that failed to decode) says so, with its notes naming them.
                let notes = s.render_notes.get(&it.id).cloned().unwrap_or_default();
                let done = if notes.warning { "done with warnings" } else { "done" };
                note!("{done}: {name} → {} in {:.2}s", it.last_output.as_deref().unwrap_or("?"), it.render_time.unwrap_or(0.0));
                if notes.warning {
                    for n in &notes.notes {
                        note!("  {n}");
                    }
                }
                let mut r = json!({"comp": name, "output": it.last_output, "seconds": it.render_time});
                if notes.warning {
                    r["warning"] = json!(true);
                    r["notes"] = json!(notes.notes);
                }
                results.push(r);
            }
            RenderStatus::Failed(e) => failed.push(format!("{name}: {e}")),
            other => failed.push(format!("{name}: {}", other.label())),
        }
    }
    if !failed.is_empty() {
        return Err(Failure::Error(failed.join("; ")));
    }
    // `--timings`: where each export's time went (the finished render's state).
    let timings: Vec<Value> = if args.flag("--timings") { s.last_render.as_ref().map(|r| r.timings.clone()).unwrap_or_default() } else { vec![] };
    if json_out {
        let mut out = json!({"rendered": results});
        if args.flag("--timings") {
            out["timings"] = json!(timings);
        }
        emit(&out, true);
    } else {
        for t in &timings {
            for line in timings_table(t) {
                say!("{line}");
            }
        }
    }
    Ok(())
}

/// One export's timings (`ExportResult::timings`) as text lines.
fn timings_table(t: &Value) -> Vec<String> {
    let num = |k: &str| t[k].as_f64().unwrap_or(0.0);
    let mut out = vec![format!(
        "timings: item {} (output module {}): {}, wall {:.2} s, {} thread(s)",
        t["item"],
        t["outputModule"],
        t["bottleneck"].as_str().unwrap_or("?"),
        num("wall"),
        t["threads"]
    )];
    for (k, label) in [
        ("render", "render (summed)"),
        ("renderIdle", "render idle (summed)"),
        ("pixels", "pixels (summed)"),
        ("encode", "encode"),
        ("encoderIdle", "encoder idle"),
        ("audioMix", "audio mix"),
        ("audioEncode", "audio encode"),
        ("mux", "mux"),
    ] {
        out.push(format!("  {label:<22} {:>9.3} s", num(k)));
    }
    if let Some(d) = t.get("decode").filter(|d| d.is_object()) {
        out.push(format!(
            "  {:<22} {:>9.3} s ({} frame(s), {} file(s) opened, {} hardware-decoded)",
            "decode (summed)",
            d["seconds"].as_f64().unwrap_or(0.0),
            d["frames"],
            d["opened"],
            d["hardware"]
        ));
    }
    // Frames decoded ahead, and what the renders waited for frames (cache hits
    // and read-aheads included).
    if let Some(d) = t.get("decode").filter(|d| d["ahead"].as_u64().is_some_and(|n| n > 0)) {
        out.push(format!("  {:<22} {:>9} frame(s), {} read(s) found one", "decode-ahead", d["ahead"], d["aheadHits"]));
    }
    if let Some(w) = t.get("decodeWait").and_then(Value::as_f64) {
        out.push(format!("  {:<22} {w:>9.3} s", "decode wait (summed)"));
    }
    out
}

/// `commands` / `exec --list`: every engine command (id, label, shortcut, params doc; with
/// `--schemas` also each command's params JSON Schema).
fn list_commands_cmd(args: &Args, json_out: bool) -> Result<(), Failure> {
    let mut b = backend(args, false)?;
    let v = tool(&mut b, "list_commands", json!({"filter": args.opt("--filter"), "enabled_only": args.flag("--enabled"), "schemas": args.flag("--schemas")}))?;
    if json_out {
        emit(&v, true);
    } else {
        for c in v.as_array().into_iter().flatten() {
            say!(
                "{:<36} {:<36} {:<16} {}",
                c["id"].as_str().unwrap_or(""),
                c["label"].as_str().unwrap_or(""),
                c["shortcut"].as_str().unwrap_or(""),
                c["params"].as_str().unwrap_or("")
            );
        }
    }
    Ok(())
}

/// `bench`: time one frame N times without the layer cache (per-layer and per-effect breakdown),
/// and optionally `--play N` consecutive frames with and without the cache.
fn bench_cmd(args: &Args) -> Result<(), Failure> {
    if args.flag("--ops") {
        return bench_ops(args);
    }
    // Measure without occlusion culling.
    if args.flag("--no-cull") {
        effectcraft_render::occlusion::set_enabled(false);
    }
    // Measure with plain footage copied, quantised and uploaded every frame.
    if args.flag("--no-plain-footage") {
        effectcraft_render::plain_footage::set_enabled(false);
    }
    if args.flag("--roto") {
        return bench_roto(args);
    }
    // A nonsense `--play` is refused before the project opens.
    let play = bench::play_frames(args)?;
    let mut s = effectcraft_host::session();
    match &args.project {
        Some(p) => s.execute("file.open", json!({"path": p})),
        None => s.execute("file.openDemoProject", json!({})),
    }
    .map_err(|e| Failure::Error(e.to_string()))?;
    if let Some(c) = args.opt("--comp") {
        s.execute("comp.open", json!({"comp": c})).map_err(|e| Failure::Error(e.to_string()))?;
    }
    if args.flag("--gpu") {
        // `--play N`: consecutive frames, each a new decoded frame (one upload each).
        if let Some(n) = play {
            return bench::gpu_play(&s, args, n);
        }
        return bench_gpu(&s, args);
    }
    let cid = s.active_comp_id().ok_or_else(|| Failure::Error("no composition".into()))?;
    let t = Tick::from_seconds_f64(args.num("--time")?.unwrap_or(3.0));
    let opts = RenderOpts { scale: args.num("--scale")?.unwrap_or(1.0), ..Default::default() };
    bench(&s, cid, t, opts, args.num("--n")?.unwrap_or(10.0).max(1.0) as usize);
    if let Some(n) = args.num("--play")? {
        bench_play(&s, cid, t, opts, n.max(1.0) as usize);
    }
    Ok(())
}

/// The model a bench option asks for: the file named on the command line, where failing to read or
/// build it is an error saying why (not "not installed"); else the installed file, where a file that
/// cannot be used just leaves the model out.
fn bench_weights<T>(
    flag: &str,
    named: Option<&str>,
    installed: Option<std::path::PathBuf>,
    build: impl Fn(&[u8]) -> Result<T, String>,
) -> Result<Option<T>, Failure> {
    match named {
        Some(path) => {
            let bytes = std::fs::read(path).map_err(|e| Failure::Error(format!("{flag} {path}: {e}")))?;
            build(&bytes).map(Some).map_err(|e| Failure::Error(format!("{flag} {path}: {e}")))
        }
        None => Ok(installed.and_then(|p| std::fs::read(p).ok()).and_then(|bytes| build(&bytes).ok())),
    }
}

/// `bench --roto`: the Roto Brush's trackers on synthetic clips whose true mattes are known.
fn bench_roto(args: &Args) -> Result<(), Failure> {
    use effectcraft_segment::{Loaded, MOBILE_SAM, MaskModel};
    use effectcraft_track::roto::bench;
    let frames = args.num("--frames")?.unwrap_or(24.0).clamp(1.0, 240.0) as usize;
    let session = effectcraft_host::session();
    // `--mobilesam FILE` uses the weights at FILE (a file that cannot be used is an error);
    // otherwise the installed ones.
    let mobilesam: Option<std::sync::Arc<dyn MaskModel>> = bench_weights("--mobilesam", args.opt("--mobilesam"), session.model_path(&MOBILE_SAM), |bytes| {
        match effectcraft_segment::load(MOBILE_SAM.id, bytes)? {
            Loaded::Mask(m) => Ok(m),
            _ => Err("not a mask model".to_string()),
        }
    })?;
    if mobilesam.is_none() {
        note!("bench --roto: MobileSAM is not installed; comparing the classical engine only");
    }
    // `--sam2 FILE` uses the weights at FILE (a file that cannot be used is an error); otherwise
    // the installed ones.
    let installed_sam2 = effectcraft_sam2::mask::SIZES.iter().find_map(|m| session.model_path(m));
    let sam2: Option<std::sync::Arc<dyn MaskModel>> =
        bench_weights("--sam2", args.opt("--sam2"), installed_sam2, |bytes| effectcraft_sam2::mask::load(bytes).map(|m| m as std::sync::Arc<dyn MaskModel>))?;
    if sam2.is_none() {
        note!("bench --roto: no SAM 2.1 size is installed; no SAM 2 column");
    }
    // `--fixes`: count correction rounds before every frame reaches IoU 0.9 (up to 6 rounds, each up to two strokes).
    let fixes = args.flag("--fixes");
    let measure = |sc: &bench::Scenario, run: &dyn Fn(&bench::Scenario) -> Option<bench::Run>| if fixes { bench::with_fixes(sc, 0.9, 6, run) } else { run(sc) };
    let mut runs = vec![];
    // User clips pair unique filename stems, allowing JPEG frames with PNG truth masks.
    let scenarios = if let Some(dir) = args.opt("--clip") {
        let truth = args.opt("--truth").ok_or_else(|| Failure::Error("--clip needs --truth MASKS_DIR".into()))?;
        let name = std::path::Path::new(dir).file_name().map_or_else(|| "clip".to_string(), |n| n.to_string_lossy().chars().take(10).collect());
        vec![load_bench_clip(&name, dir, truth, frames).map_err(Failure::Error)?]
    } else {
        bench::scenarios(frames)
    };
    for sc in scenarios {
        runs.extend(measure(&sc, &|s| Some(bench::run_flow(s, "classical", None))));
        if let Some(m) = &mobilesam {
            runs.extend(measure(&sc, &|s| Some(bench::run_flow(s, "mobilesam", Some(m.as_ref())))));
        }
        if let Some(m) = &sam2 {
            let label = m.info().id.replacen("sam2.1-hiera-", "sam2-", 1);
            runs.extend(measure(&sc, &|s| bench::run_tracker(s, &label, m.as_ref())));
        }
    }
    if args.flag("--json") {
        say!("{}", serde_json::to_string_pretty(&runs).map_err(|e| Failure::Error(e.to_string()))?);
    } else {
        say!("{}", bench::table(&runs));
    }
    Ok(())
}

/// The image files of `dir` (png, jpg, jpeg), ordered by stem then full file name.
fn image_files(dir: &str) -> Result<Vec<std::path::PathBuf>, String> {
    let mut files: Vec<std::path::PathBuf> = std::fs::read_dir(dir)
        .map_err(|e| format!("cannot read {dir}: {e}"))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().and_then(|e| e.to_str()).is_some_and(|e| ["png", "jpg", "jpeg"].contains(&e.to_ascii_lowercase().as_str())))
        .collect();
    files.sort_by(|a, b| a.file_stem().cmp(&b.file_stem()).then_with(|| a.file_name().cmp(&b.file_name())));
    Ok(files)
}

/// A benchmark scenario from the user's frames and truth masks (at most `limit` frames, frames at most 480 px
/// wide; a mask pixel above 127 is the object). Nothing is copied or kept.
fn load_bench_clip(name: &str, frames_dir: &str, truth_dir: &str, limit: usize) -> Result<effectcraft_track::roto::bench::Scenario, String> {
    let (frames, masks) = (image_files(frames_dir)?, image_files(truth_dir)?);
    if frames.is_empty() || frames.len() != masks.len() {
        return Err(format!("{} frames in {frames_dir} but {} masks in {truth_dir}: they must match one to one", frames.len(), masks.len()));
    }
    if frames.iter().map(|p| p.file_stem()).ne(masks.iter().map(|p| p.file_stem()))
        || frames.windows(2).chain(masks.windows(2)).any(|pair| pair.first().and_then(|p| p.file_stem()) == pair.get(1).and_then(|p| p.file_stem()))
    {
        return Err("frame and truth file names must match one to one, with unique stems (extensions may differ)".into());
    }
    let n = frames.len().min(limit.clamp(1, 240));
    let (mut imgs, mut truth) = (vec![], vec![]);
    for (f, m) in frames.iter().zip(&masks).take(n) {
        let rgba = image::open(f).map_err(|e| format!("{}: {e}", f.display()))?.to_rgba8();
        let scale = (480.0 / f64::from(rgba.width().max(1))).min(1.0);
        let (w, h) = (((f64::from(rgba.width()) * scale).round() as u32).max(1), ((f64::from(rgba.height()) * scale).round() as u32).max(1));
        let rgba = if (w, h) == rgba.dimensions() { rgba } else { image::imageops::resize(&rgba, w, h, image::imageops::FilterType::Triangle) };
        let mask = image::open(m).map_err(|e| format!("{}: {e}", m.display()))?.to_luma8();
        let mask = image::imageops::resize(&mask, w, h, image::imageops::FilterType::Nearest);
        imgs.push(effectcraft_render::Image::from_rgba8(w, h, rgba.as_raw()));
        truth.push(mask.as_raw().iter().map(|v| u8::from(*v > 127)).collect());
    }
    effectcraft_track::roto::bench::scenario_from(name, imgs, truth)
}

/// `bench --ops`: everyday operations on a large generated project (200 comps, 5,000 layers in
/// the main comp, 300 footage items, 20-deep precomp nesting, expressions): startup to first
/// frame, open, save, auto-save, small and large edits with undo/redo, first frame, timeline
/// scrolling and the Project panel. `--small` for a quick run; `--layers N`, `--comps N`,
/// `--footage N` resize it. See docs/architecture.md ▸ Performance.
fn bench_ops(args: &Args) -> Result<(), Failure> {
    use effectcraft_engine::perf::{self, LargeSpec};
    let mut spec = if args.flag("--small") { LargeSpec::small() } else { LargeSpec::default() };
    if let Some(n) = args.num("--layers")? {
        spec.main_layers = n.max(1.0) as usize;
    }
    if let Some(n) = args.num("--comps")? {
        spec.comps = n.max(1.0) as usize;
    }
    if let Some(n) = args.num("--footage")? {
        spec.footage = n.max(0.0) as usize;
    }
    let dir = std::env::temp_dir().join(format!("effectcraft-bench-ops-{}", std::process::id()));
    std::fs::create_dir_all(&dir).map_err(|e| Failure::Error(format!("{}: {e}", dir.display())))?;
    let t0 = std::time::Instant::now();
    drop(effectcraft_host::session());
    let host_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let (mut m, _) = perf::ops_bench(&spec, &dir, &effectcraft_host::session);
    m.insert(0, perf::Measure { name: "hostSession", ms: host_ms, note: "a fully wired session (media, expressions, scripting, export)".into() });
    let path = dir.join("bench-large.ecproj").to_string_lossy().to_string();
    m.extend(effectcraft_ui_egui::bench::ui_ops(|| {
        let mut s = effectcraft_host::session();
        if let Err(e) = s.execute("file.open", json!({"path": path})) {
            note!("bench --ops: {e}");
        }
        s
    }));
    let _ = std::fs::remove_dir_all(&dir);
    if args.flag("--json") {
        emit(&json!({"spec": format!("{spec:?}"), "measures": m.iter().map(perf::Measure::json).collect::<Vec<_>>()}), true);
    } else {
        say!("bench --ops: {} comps, {} layers in Main, {} footage items", spec.comps, spec.main_layers, spec.footage);
        for x in &m {
            say!("  {:<22} {:>10.2} ms  {}", x.name, x.ms, x.note);
        }
    }
    Ok(())
}

// ---------------------------------------------------------------- benchmark helpers

use effectcraft_engine::Session;
use effectcraft_engine::project::ItemId;
use effectcraft_render::{LayerCache, LayerTiming, RenderOpts, Renderer};
use effectcraft_time::Tick;

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    if v.is_empty() { 0.0 } else { v[v.len() / 2] }
}

fn min(v: &[f64]) -> f64 {
    v.iter().copied().fold(f64::INFINITY, f64::min)
}

/// CPU time of the whole process (all threads) in ms: a load-independent measure of work.
fn cpu_ms() -> f64 {
    cpu_time::ProcessTime::try_now().map(|t| t.as_duration().as_secs_f64() * 1e3).unwrap_or(0.0)
}

/// One frame: (wall ms, CPU ms, per-layer timings).
fn render_timed(s: &Session, cid: ItemId, t: Tick, opts: RenderOpts, cache: Option<&LayerCache>) -> (f64, f64, Vec<LayerTiming>) {
    let prof = std::sync::Mutex::new(Vec::<LayerTiming>::new());
    let mut r = Renderer::new(&s.project, s.footage.as_ref(), opts);
    r.expr = s.expr.as_deref();
    r.cache = cache;
    r.profile = Some(&prof);
    let c0 = cpu_ms();
    let t0 = std::time::Instant::now();
    let img = r.comp_frame(cid, t);
    let ms = t0.elapsed().as_secs_f64() * 1e3;
    let cpu = cpu_ms() - c0;
    std::hint::black_box(&img);
    (ms, cpu, prof.into_inner().unwrap_or_default())
}

type LayerRow = (usize, String, Vec<f64>, Vec<f64>, Vec<(String, Vec<f64>)>);

/// `frame --bench N`: render the same frame N times without the layer cache (the full cost of a
/// frame) and print min/median frame time plus min per-layer and per-effect times.
fn bench(s: &Session, cid: ItemId, t: Tick, opts: RenderOpts, n: usize) {
    let mut totals = Vec::with_capacity(n);
    let mut cpus = Vec::with_capacity(n);
    let mut per_layer: Vec<LayerRow> = Vec::new();
    for _ in 0..n {
        let (ms, cpu, prof) = render_timed(s, cid, t, opts, None);
        totals.push(ms);
        cpus.push(cpu);
        for (i, lt) in prof.into_iter().enumerate() {
            if per_layer.len() <= i {
                per_layer.push((lt.depth, lt.layer.clone(), vec![], vec![], vec![]));
            }
            let e = &mut per_layer[i];
            e.2.push(lt.process_ms);
            e.3.push(lt.composite_ms);
            for (j, (id, ms)) in lt.effects.into_iter().enumerate() {
                if e.4.len() <= j {
                    e.4.push((id, vec![]));
                }
                e.4[j].1.push(ms);
            }
        }
    }
    note!(
        "bench (no cache): {n} runs at scale {}: wall min {:.2} ms, median {:.2} ms; CPU (all threads) min {:.2} ms",
        opts.scale,
        min(&totals),
        median(&mut totals),
        min(&cpus)
    );
    for (d, name, p, c, fx) in per_layer {
        note!("  {:indent$}{name:<28} process {:8.2} ms  composite {:8.2} ms  (min)", "", min(&p), min(&c), indent = d * 2);
        for (id, v) in fx {
            note!("  {:indent$}  fx {id:<30} {:8.2} ms", "", min(&v), indent = d * 2);
        }
    }
}

/// `frame --bench-play N`: render N consecutive frames from `t` as playback does, without and
/// with the layer cache, and print per-frame times.
fn bench_play(s: &Session, cid: ItemId, t: Tick, opts: RenderOpts, n: usize) {
    let Some(comp) = s.project.comp(cid) else { return };
    let f0 = comp.frame_rate.frame_at(t);
    let cache = LayerCache::default();
    for (label, c) in [("no cache", None), ("layer cache", Some(&cache))] {
        let runs: Vec<(f64, f64)> = (0..n as i64)
            .map(|i| {
                let (ms, cpu, _) = render_timed(s, cid, comp.frame_rate.tick_of(f0 + i), opts, c);
                (ms, cpu)
            })
            .collect();
        let mut v: Vec<f64> = runs.iter().map(|r| r.0).collect();
        let mean = v.iter().sum::<f64>() / n as f64;
        let cpu = runs.iter().map(|r| r.1).sum::<f64>() / n as f64;
        note!(
            "bench-play ({label}): {n} frames at scale {}: wall mean {mean:.2} ms, median {:.2} ms, min {:.2} ms; CPU mean {cpu:.2} ms",
            opts.scale,
            median(&mut v),
            min(&v)
        );
    }
    let st = cache.stats();
    note!("  layer cache: {} hits, {} misses, {} entries, {:.1} MB", st.hits, st.misses, st.entries, st.bytes as f64 / 1e6);
}

/// Median wall time (ms) of `n` runs of `f` after one warm-up run.
fn time_ms(n: usize, mut f: impl FnMut()) -> f64 {
    f();
    let mut v: Vec<f64> = (0..n)
        .map(|_| {
            let t0 = std::time::Instant::now();
            f();
            t0.elapsed().as_secs_f64() * 1e3
        })
        .collect();
    median(&mut v)
}

/// `bench --gpu`'s adjustment-layer comp: a copy of the first comp with a full-frame adjustment
/// layer on top running Gaussian Blur, Levels, Vibrance and Glow (all GPU effects).
fn adjustment_bench_comp(p: &mut effectcraft_engine::project::Project) -> Option<ItemId> {
    use effectcraft_engine::effects;
    use effectcraft_engine::keyframe::Value;
    use effectcraft_engine::project::build::{self, Ids};
    use effectcraft_engine::project::{ItemKind, LayerSource, Solid};
    let (_, base) = p.comps().next().map(|(id, c)| (*id, c.clone()))?;
    let mut comp = base.clone();
    let (w, h) = (comp.width, comp.height);
    let sid = p.add_item(
        "Adjustment (bench)",
        effectcraft_engine::color::Label::None,
        None,
        ItemKind::Solid(Solid { color: [1.0; 3], width: w, height: h, pixel_aspect: 1.0 }),
    );
    let mut l = build::layer(p, &comp, "Adjustment (bench)", LayerSource::Solid { item: sid }, (w, h), None);
    l.switches.adjustment = true;
    for (id, vals) in [
        ("ec.blur.gaussian", vec![("blurriness", Value::Scalar(12.0))]),
        ("ec.color.levels", vec![("gamma", Value::Scalar(1.3))]),
        ("ec.color.vibrance", vec![("vibrance", Value::Scalar(40.0))]),
        ("ec.stylize.glow", vec![("threshold", Value::Scalar(55.0))]),
    ] {
        let spec = effects::find(id)?;
        let mut next = p.next_id;
        let mut g = effects::instantiate(spec, &mut Ids(&mut next), spec.name, [w as f64, h as f64]);
        p.next_id = next;
        for (k, v) in vals {
            g.prop_mut(k)?.value = v;
        }
        l.props.sub_mut("effects")?.children.push(g.into());
    }
    comp.layers.insert(0, l);
    Some(p.add_item("Adjustment Layers (bench)", effectcraft_engine::color::Label::None, None, ItemKind::Comp(comp.into())))
}

/// `bench --gpu`'s Advanced 3D comp (1920×1080): a ground plane, PBR primitives, extruded
/// bevelled text, a shadow-casting spot light, a point light and an environment light, seen
/// through a depth-of-field camera (hexagonal iris, highlights) with a motion-blurred sphere.
fn adv3d_bench_comp(p: &mut effectcraft_engine::project::Project) -> Option<ItemId> {
    use effectcraft_engine::keyframe::{Keyframe, TextDoc, Value};
    use effectcraft_engine::project::build::{self, Ids};
    use effectcraft_engine::project::{Comp, ItemKind, Layer, LayerSource, LightKind, PrimitiveKind, Renderer as R3, Solid};
    let (w, h) = (1920u32, 1080u32);
    let mut comp = Comp::new(w, h, effectcraft_time::FrameRate::FPS_30, Tick::from_seconds_f64(10.0));
    comp.renderer = R3::Advanced3D;
    comp.enable_motion_blur = true;
    comp.motion_blur_samples = 8;
    let mut layers: Vec<Layer> = vec![];
    let mut add = |p: &mut effectcraft_engine::project::Project, comp: &Comp, src: LayerSource, edit: &dyn Fn(&mut Layer)| {
        let mut l = build::layer(p, comp, "L", src, (w, h), None);
        edit(&mut l);
        layers.insert(0, l);
    };
    fn set(l: &mut Layer, path: &str, v: Value) {
        if let Some(pr) = l.props.prop_mut(path) {
            pr.value = v;
        }
    }
    add(p, &comp, LayerSource::Primitive { kind: PrimitiveKind::Plane }, &|l| {
        set(l, "geometryOptions/width", Value::Scalar(6000.0));
        set(l, "geometryOptions/height", Value::Scalar(6000.0));
        set(l, "transform/position", Value::Vec3([960.0, 800.0, 0.0]));
        set(l, "transform/rotationX", Value::Scalar(90.0));
    });
    for (i, kind) in [PrimitiveKind::Sphere, PrimitiveKind::Torus, PrimitiveKind::Cube, PrimitiveKind::Sphere].into_iter().enumerate() {
        add(p, &comp, LayerSource::Primitive { kind }, &|l| {
            let x = 400.0 + 380.0 * i as f64;
            set(l, "geometryOptions/radius", Value::Scalar(140.0));
            set(l, "geometryOptions/tubeRadius", Value::Scalar(45.0));
            for k in ["width", "height", "depth"] {
                set(l, &format!("geometryOptions/{k}"), Value::Scalar(220.0));
            }
            set(l, "transform/position", Value::Vec3([x, 640.0, 300.0 * i as f64 - 300.0]));
            set(l, "transform/rotationX", Value::Scalar(35.0));
            set(l, "transform/rotationY", Value::Scalar(25.0));
            set(l, "materialOptions/metallic", Value::Scalar(if i % 2 == 1 { 100.0 } else { 0.0 }));
            set(l, "materialOptions/roughness", Value::Scalar(30.0));
            set(l, "materialOptions/castsShadows", Value::Enum(1));
            if i == 0 {
                l.switches.motion_blur = true;
                if let Some(pr) = l.props.prop_mut("transform/position") {
                    pr.keys = vec![
                        Keyframe::new(Tick::ZERO, Value::Vec3([x, 640.0, -300.0])),
                        Keyframe::new(Tick::from_seconds_f64(10.0), Value::Vec3([x + 300.0 * 60.0, 640.0, -300.0])),
                    ];
                }
            }
        });
    }
    add(p, &comp, LayerSource::Text, &|l| {
        l.switches.three_d = true;
        let doc = TextDoc { text: "Hollistic".into(), size: 180.0, fill: [0.95, 0.75, 0.2, 1.0], apply_fill: true, ..Default::default() };
        set(l, "text/sourceText", Value::Text(Box::new(doc)));
        let mut next = 900_000u64;
        l.props.children.push(build::extrusion_geometry_options(&mut Ids(&mut next)).into());
        set(l, "geometryOptions/extrusionDepth", Value::Scalar(40.0));
        set(l, "geometryOptions/bevelStyle", Value::Enum(1));
        set(l, "transform/position", Value::Vec3([960.0, 260.0, 200.0]));
        set(l, "transform/rotationY", Value::Scalar(-15.0));
    });
    let env = p.add_item(
        "Environment (bench)",
        effectcraft_engine::color::Label::None,
        None,
        ItemKind::Solid(Solid { color: [0.55, 0.65, 0.9], width: 64, height: 32, pixel_aspect: 1.0 }),
    );
    add(p, &comp, LayerSource::Solid { item: env }, &|l| {
        l.environment = true;
        l.switches.three_d = true;
    });
    add(p, &comp, LayerSource::Light { kind: LightKind::Environment }, &|l| set(l, "lightOptions/intensity", Value::Scalar(40.0)));
    add(p, &comp, LayerSource::Light { kind: LightKind::Spot }, &|l| {
        set(l, "transform/position", Value::Vec3([500.0, -600.0, -900.0]));
        set(l, "transform/poi", Value::Vec3([960.0, 640.0, 0.0]));
        set(l, "lightOptions/castsShadows", Value::Bool(true));
        set(l, "lightOptions/coneAngle", Value::Scalar(100.0));
        set(l, "lightOptions/shadowDiffusion", Value::Scalar(8.0));
    });
    add(p, &comp, LayerSource::Light { kind: LightKind::Point }, &|l| {
        set(l, "transform/position", Value::Vec3([1500.0, 200.0, -500.0]));
        set(l, "lightOptions/intensity", Value::Scalar(50.0));
    });
    add(p, &comp, LayerSource::Camera, &|l| {
        let zoom = match l.props.prop_mut("cameraOptions/zoom").map(|pr| pr.value.clone()) {
            Some(Value::Scalar(z)) => z,
            _ => 2666.7,
        };
        set(l, "cameraOptions/dof", Value::Bool(true));
        set(l, "cameraOptions/focusDistance", Value::Scalar(zoom));
        set(l, "cameraOptions/aperture", Value::Scalar(120.0));
        set(l, "cameraOptions/irisShape", Value::Enum(4));
        set(l, "cameraOptions/highlightGain", Value::Scalar(20.0));
        set(l, "cameraOptions/highlightThreshold", Value::Scalar(200.0));
    });
    comp.layers = layers.into();
    Some(p.add_item("Advanced 3D (bench)", effectcraft_engine::color::Label::None, None, ItemKind::Comp(comp.into())))
}

/// `bench --gpu`: CPU vs GPU ms/frame for every comp (or `--comp`) at Full and Half. "cold"
/// renders everything (no layer cache); "warm" reuses the layer cache (playback / scrubbing of
/// unchanged layers: compositing cost); "viewer" is the GPU display path without readback;
/// "auto" is Backend::Auto (GPU Acceleration) choosing per comp from measured times,
/// warm; "up/dn MB" are the GPU's uploads / readbacks per warm GPU frame.
fn bench_gpu(s: &Session, args: &Args) -> Result<(), Failure> {
    use effectcraft_render::Backend;
    let gpu = effectcraft_gpu::Gpu::try_headless().map_err(|e| Failure::Error(format!("--gpu: no usable GPU adapter ({e})")))?;
    let n = args.num("--n")?.unwrap_or(10.0).max(1.0) as usize;
    // Every comp, plus an adjustment-layer comp built for the benchmark (the main comp under a
    // full-frame adjustment layer with a GPU effect stack) and an Advanced 3D comp (`--adv3d`:
    // that one only).
    let mut project = (*s.project).clone();
    project.settings.gpu_acceleration = true;
    let comps: Vec<ItemId> = match args.opt("--comp") {
        _ if args.flag("--adv3d") => adv3d_bench_comp(&mut project).into_iter().collect(),
        Some(_) => s.active_comp_id().into_iter().collect(),
        None => {
            let mut v: Vec<ItemId> = s.project.comps().map(|(id, _)| *id).collect();
            v.extend(adjustment_bench_comp(&mut project));
            v.extend(adv3d_bench_comp(&mut project));
            v
        }
    };
    let project = &project;
    note!("GPU: {} — median of {n} runs (ms/frame)", effectcraft_render::Accelerator::name(&gpu));
    note!(
        "{:<28} {:>5} {:>10} {:>9} {:>9} {:>9} {:>9} {:>9} {:>8} {:>9} {:>9} {:>11}",
        "comp",
        "res",
        "size",
        "cpu cold",
        "gpu cold",
        "cpu warm",
        "gpu warm",
        "gpu view",
        "speedup",
        "auto",
        "gpu≠cpu",
        "up/dn MB"
    );
    for cid in comps {
        let Some(comp) = project.comp(cid) else { continue };
        let name = project.item(cid).map(|i| i.name.clone()).unwrap_or_default();
        let t = Tick::from_seconds_f64(args.num("--time")?.unwrap_or(3.0).min(comp.duration.seconds() * 0.5));
        for (label, scale) in [("Full", 1.0), ("Half", 0.5)] {
            let mk = |backend: Backend, cache: Option<&LayerCache>| {
                let mut r = Renderer::new(project, s.footage.as_ref(), RenderOpts { scale, backend, ..Default::default() });
                r.expr = s.expr.as_deref();
                r.cache = cache;
                r.accel = Some(&gpu);
                r.comp_frame(cid, t)
            };
            let cpu_cold = time_ms(n, || {
                std::hint::black_box(mk(Backend::Cpu, None));
            });
            let gpu_cold = time_ms(n, || {
                std::hint::black_box(mk(Backend::Gpu, None));
            });
            let cache = LayerCache::default();
            let cpu_warm = time_ms(n, || {
                std::hint::black_box(mk(Backend::Cpu, Some(&cache)));
            });
            let gcache = LayerCache::default();
            // Traffic in steady state: after the frame that fills the layer cache.
            std::hint::black_box(mk(Backend::Gpu, Some(&gcache)));
            let t0 = gpu.context().transfer_stats();
            let gpu_warm = time_ms(n, || {
                std::hint::black_box(mk(Backend::Gpu, Some(&gcache)));
            });
            let t1 = gpu.context().transfer_stats();
            let per = |b: u64| b as f64 / (n + 1) as f64 / (1u64 << 20) as f64;
            let traffic = format!("{:.1}/{:.1}", per(t1.upload_bytes - t0.upload_bytes), per(t1.readback_bytes - t0.readback_bytes));
            // Auto: warm-up frames on both sides, then the measured choice.
            for _ in 0..2 * effectcraft_render::AutoPick::WARMUP {
                std::hint::black_box(mk(Backend::Auto, Some(&gcache)));
            }
            let auto = time_ms(n, || {
                std::hint::black_box(mk(Backend::Auto, Some(&gcache)));
            });
            let view = time_ms(n, || {
                let mut r = Renderer::new(project, s.footage.as_ref(), RenderOpts { scale, backend: Backend::Gpu, ..Default::default() });
                r.expr = s.expr.as_deref();
                r.cache = Some(&gcache);
                r.accel = Some(&gpu);
                std::hint::black_box(gpu.render_display(&r, cid, t));
                gpu.wait();
            });
            let size = format!("{}x{}", (comp.width as f64 * scale).round(), (comp.height as f64 * scale).round());
            // Agreement: share of pixels where the GPU frame differs from the CPU reference by
            // more than 1/255 on any channel.
            let (a, b) = (mk(Backend::Cpu, Some(&cache)), mk(Backend::Gpu, Some(&gcache)));
            let off = a
                .data
                .iter()
                .zip(&b.data)
                .filter(|(p, q)| {
                    (0..4).any(|c| {
                        let d = (p[c] - q[c]).abs();
                        d.is_nan() || d > 1.0 / 255.0 + 1e-6
                    })
                })
                .count();
            let pct = 100.0 * off as f64 / a.data.len().max(1) as f64;
            let speedup = cpu_warm / gpu_warm.max(1e-9);
            note!(
                "{name:<28} {label:>5} {size:>10} {cpu_cold:>9.2} {gpu_cold:>9.2} {cpu_warm:>9.2} {gpu_warm:>9.2} {view:>9.2} {speedup:>7.2}x {auto:>9.2} {pct:>8.3}% {traffic:>11}"
            );
        }
    }
    Ok(())
}

/// A flat property's value for the text listing: an enum's number with the label `options` gives it,
/// Since the numbers are 0-based where After Effects scripting counts from 1.
fn value_text(p: &Value) -> String {
    let label = p["options"].as_array().and_then(|o| o.iter().find(|o| o["value"] == p["value"])).and_then(|o| o["label"].as_str());
    match label {
        Some(l) => format!("{} ({l})", p["value"]),
        None => p["value"].to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(args: &[&str]) -> Result<Args, String> {
        Args::parse(args.iter().map(|a| a.to_string()).collect())
    }

    /// Unknown options are usage errors naming them, not ignored.
    #[test]
    fn unknown_options_are_refused() {
        let err = |args: &[&str]| parse(args).err().unwrap();
        assert_eq!(err(&["exec", "comp.new", "--bogus", "--empty", "--saveas", "z.ecproj"]), "unknown options `--bogus`, `--saveas`");
        assert_eq!(err(&["render", "--bogus=1"]), "unknown option `--bogus`");
        assert_eq!(err(&["info", "--json=yes"]), "--json takes no value");
        let a = parse(&["render", "t.ecproj", "--comp=Main", "--work-area", "--out", "x.mp4", "--json"]).unwrap();
        assert_eq!((a.project.as_deref(), a.opt("--comp"), a.opt("--out")), (Some("t.ecproj"), Some("Main"), Some("x.mp4")));
        assert!(a.flag("--work-area") && a.flag("--json"));
        // `render --timings` is a flag; `--bogus` is still refused beside it.
        let a = parse(&["render", "t.ecproj", "--out", "x.mp4", "--timings", "--json"]).unwrap();
        assert!(a.flag("--timings") && a.flag("--json"));
        assert_eq!(err(&["render", "--timings", "--bogus"]), "unknown option `--bogus`");
        assert_eq!(err(&["render", "--timings=yes"]), "--timings takes no value");
    }

    /// A bench's option on another subcommand is an unknown option (it
    /// ran with defaults: `render-frame --output x.png` wrote frame.png); each bench takes its own.
    #[test]
    fn fork_options_belong_to_their_subcommands() {
        let err = |args: &[&str]| parse(args).err().unwrap();
        assert_eq!(err(&["render-frame", "--output", "x.png"]), "unknown option `--output` for `render-frame`");
        assert_eq!(err(&["render", "--set", "a", "--data", "b", "--set", "c"]), "unknown options `--set`, `--data` for `render`");
        assert_eq!(err(&["t.ecproj", "info", "--name=x"]), "unknown option `--name` for `info`");
        assert_eq!(err(&["bench", "--timings"]), "unknown option `--timings` for `bench`");
        assert_eq!(err(&["render", "--bogus", "--output", "x"]), "unknown option `--bogus`", "unknown options first");
        for (opt, subs) in FORK_OPTIONS {
            assert!(VALUED.contains(opt) || FLAGS.contains(opt), "{opt} is not declared");
            for sub in *subs {
                let line: Vec<&str> = if VALUED.contains(opt) { vec![sub, opt, "1"] } else { vec![sub, opt] };
                assert!(parse(&line).is_ok(), "{line:?} must parse");
            }
        }
        // Upstream's options stay global; no subcommand at all is main's own error.
        assert!(parse(&["info", "--out", "x.png", "--frames", "3"]).is_ok());
        assert!(parse(&["--output", "x"]).is_ok());
    }

    /// The usage line names every subcommand `run` dispatches.
    #[test]
    fn usage_names_every_subcommand() {
        let first = USAGE.lines().next().unwrap();
        let list = first.split(['<', '>']).nth(1).unwrap();
        let named: Vec<&str> = list.split('|').collect();
        for sub in [
            "info",
            "commands",
            "exec",
            "run",
            "props",
            "get",
            "set",
            "render-frame",
            "render",
            "bench",
            "script",
            "mcp",
            "ai-check",
            "system-check",
            "models",
            "setup",
            "retime-bench",
            "audio-isolate",
            "cutout-bench",
            "upscale-bench",
        ] {
            assert!(named.contains(&sub), "the usage line lacks `{sub}`: {first}");
            let header = include_str!("main.rs").split("//! ```").nth(1).unwrap();
            assert!(header.contains(&format!("//! effectcraft-cli {sub} ")), "the `//!` header lacks `{sub}`");
        }
    }

    /// packaging's `setup download --no-needs --cache DIR` and `setup import --from DIR`
    /// belong to `setup` only.
    #[test]
    fn setup_takes_the_packaging_options() {
        let a = parse(&["setup", "download", "--no-needs", "--cache", "c d", "runtime", "faces"]).unwrap();
        assert!(a.flag("--no-needs") && a.opt("--cache") == Some("c d"));
        assert_eq!(a.pos, ["setup", "download", "runtime", "faces"]);
        assert_eq!(parse(&["setup", "import", "interpolation", "--from", "w"]).unwrap().opt("--from"), Some("w"));
        assert_eq!(parse(&["render", "--cache", "x"]).err().unwrap(), "unknown option `--cache` for `render`");
    }

    /// `bench --no-plain-footage` is a flag (the plain footage fast path off).
    #[test]
    fn bench_accepts_no_plain_footage() {
        let a = parse(&["bench", "t.ecproj", "--no-plain-footage", "--gpu"]).unwrap();
        assert!(a.flag("--no-plain-footage") && a.flag("--gpu"));
        assert_eq!(parse(&["bench", "--no-plain-footage=1"]).err().unwrap(), "--no-plain-footage takes no value");
    }

    /// `bench --no-cull` is a flag (occlusion culling off for the measurement).
    #[test]
    fn bench_accepts_no_cull() {
        let a = parse(&["bench", "t.ecproj", "--no-cull", "--n", "3"]).unwrap();
        assert!(a.flag("--no-cull") && a.opt("--n") == Some("3"));
        assert_eq!(parse(&["bench", "--no-cull=yes"]).err().unwrap(), "--no-cull takes no value");
    }

    /// The `--timings` table: every stage, the decode counters, the bottleneck.
    #[test]
    fn timings_table_lists_every_stage() {
        let t = json!({"item": 3, "outputModule": 1, "render": 4.0, "renderIdle": 0.5, "pixels": 0.25, "encode": 1.0, "encoderIdle": 2.0, "audioMix": 0.1, "audioEncode": 0.05, "mux": 0.01, "wall": 3.5, "threads": 8, "decode": {"seconds": 1.5, "frames": 90, "opened": 2, "hardware": 0}, "bottleneck": "render-bound"});
        let lines = timings_table(&t);
        assert_eq!(lines[0], "timings: item 3 (output module 1): render-bound, wall 3.50 s, 8 thread(s)");
        assert_eq!(lines.len(), 10, "{lines:#?}");
        assert!(lines.iter().any(|l| l.contains("encoder idle") && l.contains("2.000 s")), "{lines:#?}");
        assert!(lines[9].contains("90 frame(s)"), "{lines:#?}");
        assert_eq!(timings_table(&json!({})).len(), 9, "no decode counters, no decode row");
    }

    /// `std::env::args` panicked on an argument that is not Unicode; it is a usage error naming
    /// it, and Unicode arguments pass through unchanged.
    #[cfg(unix)]
    #[test]
    fn non_unicode_arguments_are_refused() {
        use std::ffi::OsString;
        use std::os::unix::ffi::OsStringExt;
        let args = [OsString::from("render-frame"), OsString::from("--out"), OsString::from_vec(b"caf\xe9.png".to_vec())];
        assert_eq!(utf8_args(args).unwrap_err(), "argument `caf\u{fffd}.png` is not valid Unicode");
        assert_eq!(utf8_args([OsString::from("info"), OsString::from("caf\u{e9}.png")]).unwrap(), ["info", "caf\u{e9}.png"]);
    }

    /// Every `--option` the CLI reads is declared in VALUED or FLAGS, so none is refused.
    #[test]
    fn every_option_read_is_declared() {
        let code = include_str!("main.rs").split("#[cfg(test)]").next().unwrap();
        for rest in code.split("\"--").skip(1) {
            let name: String = rest.chars().take_while(|c| c.is_ascii_alphanumeric() || *c == '-').collect();
            let opt = format!("--{name}");
            // `--help` and `--version` are handled before parsing.
            if name.is_empty() || !rest[name.len()..].starts_with('"') || ["--help", "--version"].contains(&opt.as_str()) {
                continue;
            }
            assert!(VALUED.contains(&opt.as_str()) || FLAGS.contains(&opt.as_str()), "{opt} is read but not declared");
        }
    }
}
