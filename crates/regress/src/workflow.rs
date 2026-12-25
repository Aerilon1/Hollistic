//! Golden workflows: JSON scripts of engine commands and MCP tools, run on the
//! real command path through `effectcraft_automation::Backend::headless`, with checkpoints that
//! render the comp and check it against references.
//!
//! A workflow file (`crates/regress/workflows/<name>.json`):
//!
//! ```json
//! {
//!   "tiers": ["cpu"],
//!   "media": [{"as": "animation", "generator": "animation_twos", "params": {"seconds": 2}}],
//!   "standins": {"words": [{"text": "hello", "start": 0.2, "end": 0.6}]},
//!   "steps": [
//!     {"cmd": "file.import", "params": {"paths": ["$animation.first"], "frameRate": 24}, "as": "imp"},
//!     {"cmd": "comp.new", "params": {"width": 320, "height": 180, "frameRate": 60, "duration": 2}, "as": "comp"},
//!     {"cmd": "layer.addItem", "params": {"item": "$imp.items.0"}, "as": "layer"},
//!     {"tool": "get_comp", "params": {}, "as": "info"},
//!     {"cmd": "clip.split", "params": {}, "expect_error": "no clip"},
//!     {"checkpoint": "start", "render": {"comp": "$comp.comp", "frames": [0, 12], "every": 1},
//!      "thresholds": {"psnr": 40}, "checks": [{"size": [320, 180]}, {"eq": ["$info.layers.len", 1]}]}
//!   ]
//! }
//! ```
//!
//! - **Substitution.** A string that is exactly `"$name.path"` becomes the JSON value at `path`
//!   (dot-separated keys, array indices, `len` for a length) of the result of the step `as: name`,
//!   of the media `as: name` (its `media.json`: `dir`, `first`, `frames`, `fps`, …), of `run`
//!   (`dir`, `work` (a scratch folder for outputs), `models`, `source` (the workspace root, for
//!   checked-in fixtures)) or of `standins` (what the stand-ins
//!   recorded, [`crate::standins::Recording`]). Inside a longer string, `${name.path}` is replaced
//!   by its text. A string that starts with `$$` is a literal that starts with one `$` (`"$$5"` is
//!   `"$5"`; nothing in it is substituted).
//! - **Output folders.** A command that takes `outputDir` (depth maps, Content-Aware Fill) and a
//!   step that leaves it out gets `<run>\work\step-<n>`, so a run writes nothing to `%TEMP%`.
//!   Not covered: Auto Captions (`captions.generate`) writes its short-lived 16 kHz WAV
//!   pieces to `std::env::temp_dir()` inside this process (`%TEMP%\effectcraft-speech`, each file
//!   removed after recognition), and the process environment can't be changed without `set_var`
//!   (forbidden here). The runner starts no child processes, so there is no `TMP` / `TEMP` for it
//!   to set.
//! - **Steps** are engine commands (`cmd`) or MCP tools (`tool`). Between steps, background jobs
//!   settle as in the CLI. A command error fails the step (and the workflow stops), unless the
//!   step has `expect_error` (`true`, or a substring the error must contain): then its result is
//!   `{"error": message}`; a step with `expect_error` that succeeds fails.
//! - **Checkpoints** are entries of `steps` (`{"checkpoint": name, …}`), so each one's position in
//!   the script is explicit. `render`: `comp` (default the active one), `frames` (sampled frames
//!   saved in full, default `[0]`), `every` (signatures of every Nth frame, default 1), `range`
//!   (`[start, end)` comp frames, default the whole comp), `format` (`png8`, `png16`, `f32`),
//!   `audio` (`true` or `{rate, tones: [Hz…]}`). `thresholds` override decision R2's CPU values (`maxDiff`, off by default,
//!   is the largest channel difference in the format's own units: 8-bit for `png8`, 16-bit for
//!   `png16`, whose frames compare per channel at 16 bits with alpha).
//!   `checks` are structure checks ([`Check::structure`]): `size`, `frameCount`, `eq`, `barcode`,
//!   `tones`, `maxStep` and `hook` (Rust checks registered by name, [`Runner::register`]).
//!   Pixels, signatures and audio are compared with the reference automatically.
//! - **STALE**: each checkpoint's hash covers the media, the stand-in script, [`GEN_VERSION`],
//!   the drawing library's version (when it isn't the blessed one, [`crate::media::DRAWING_LIB_BASELINE`]),
//!   the action steps before it and its own spec ([`checkpoint_hashes`]), so appending a step
//!   leaves earlier checkpoints valid and editing one marks only the checkpoints after it STALE.
//! - **Tiers**. `tiers` (default `["cpu"]`; `cpu` and `gpu`) says where the
//!   workflow runs. A step or checkpoint with its own `tiers` runs only in those; `gpu: {…}` on an
//!   action step is merged over its `params` in the GPU tier, on a checkpoint over the checkpoint
//!   (`render`, `checks`, `thresholds`), on a media entry over its `params`. Workflow-level fields
//!   of the GPU tier: `requires: {"gpu": [registry ids]}` (a missing model skips the workflow),
//!   `gpu: {"ai": {…} (written into the scratch `ai.json`), "references": "cpu" (compare with the
//!   CPU tier's references at the GPU thresholds instead of keeping GPU references)}` and
//!   `dx12: true` (a second Direct3D 12 run is compared with the Vulkan one).
//!   `requires.nvenc: true` (the workflow is SKIPped when NVENC is unavailable, never FAILed) and
//!   `gpu.nvdec: true` (movies decode on NVDEC: hardware decode stays on in the GPU session). The workflow is
//!   resolved for a tier ([`resolve_for_tier`]) before anything runs or hashes, so GPU-only fields
//!   never mark a CPU checkpoint STALE. The GPU tier's default thresholds are R2's GPU values
//!   ([`Thresholds::gpu`]).
//! - **Include**. A step `{"include": "<workflow>", "until"?: "<checkpoint>"}` runs
//!   that workflow's action steps up to (not including) the named checkpoint (all of them without
//!   `until`), in the same session and with the same `$name` bindings. It is expanded when the
//!   workflow loads ([`expand_includes`]), so the included steps count in the STALE hashes (an
//!   edit to the included workflow marks the includer STALE). Its media are added to the
//!   includer's, and its stand-ins (when the includer has none). The included workflow's
//!   checkpoints don't run; their `render` specs are listed as `$included` (`[{checkpoint:
//!   "<workflow>/<name>", render}]`) for checks that re-render them (`roundtrip`).
//! - **Hook steps**. A step `{"hook": name, "args": …}` runs a Rust step registered
//!   by name ([`Runner::register_step`]) for what no command reaches (a session field), and its
//!   result is bound with `as` like a command's.
//! - **Voices**. `standins: {"voices": [media…]}` names `synth_voice` media: the
//!   recogniser stand-in then hears each piece's voiced runs and names them after those takes'
//!   scripts ([`crate::standins::ScriptedRecognizer`]).

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::time::Instant;

use effectcraft_automation::Backend;
use effectcraft_automation::tools::{self, Reply};
use effectcraft_raster::Image;
use image::RgbaImage;
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

use crate::compare::{self, FrameMetrics, Signature, Thresholds};
use crate::media::{self, FrameId, GEN_VERSION};
use crate::refs::Dirs;
use crate::standins::{self, Recording};

// ---------------------------------------------------------------- the format

/// An engine command or an MCP tool (or a registered Rust step).
#[derive(Clone, Debug, PartialEq)]
pub enum Action {
    Cmd(String),
    Tool(String),
    Hook(String),
}

#[derive(Clone, Debug, PartialEq)]
pub struct ActionStep {
    pub action: Action,
    pub params: Value,
    pub as_name: Option<String>,
    /// `Some("")`: any error is expected; `Some(s)`: an error containing `s`.
    pub expect_error: Option<String>,
}

/// What a checkpoint stores per sampled frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    /// 8-bit PNG.
    Png8,
    /// 16-bit PNG (straight alpha).
    Png16,
    /// Raw little-endian f32 RGBA (premultiplied) with a JSON header, plus an 8-bit PNG.
    F32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct AudioSpec {
    pub rate: u32,
    pub tones: Vec<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct RenderSpec {
    pub comp: Value,
    pub frames: Vec<i64>,
    pub every: i64,
    pub range: Option<(i64, i64)>,
    pub format: Format,
    pub audio: Option<AudioSpec>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Checkpoint {
    pub name: String,
    pub render: RenderSpec,
    pub thresholds: Thresholds,
    pub checks: Vec<Value>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Step {
    Action(ActionStep),
    Checkpoint(Checkpoint),
}

#[derive(Clone, Debug, PartialEq)]
pub struct MediaSpec {
    pub as_name: String,
    pub generator: String,
    pub params: Value,
}

/// A parsed workflow.
#[derive(Clone, Debug)]
pub struct Workflow {
    pub name: String,
    pub path: Option<PathBuf>,
    /// SHA-256 of the file as written (the manifest's "workflow file hash").
    pub file_hash: String,
    pub tiers: Vec<String>,
    pub media: Vec<MediaSpec>,
    pub standins: standins::Config,
    pub steps: Vec<Step>,
    /// The workflow as resolved for [`Workflow::tier`] (what the STALE hashes read).
    pub raw: Value,
    /// The tier `media`, `steps` and `raw` are resolved for (`cpu` unless the
    /// workflow has no CPU tier); [`Workflow::for_tier`] resolves another.
    pub tier: String,
    /// The file as written (every tier's fields).
    pub source: Value,
    /// `requires.gpu`: the registry ids the GPU tier needs.
    pub requires: Vec<String>,
    /// `gpu.ai`: fields over the default `ai.json` of the GPU tier (an object, or null).
    pub gpu_ai: Value,
    /// `gpu.references`: `"gpu"` (its own, the default) or `"cpu"` (the CPU tier's).
    pub gpu_refs: String,
    /// A Direct3D 12 parity run follows the GPU tier's Vulkan run.
    pub dx12: bool,
    /// `requires.nvenc`: the GPU tier skips the workflow when NVENC is unavailable.
    pub nvenc: bool,
    /// `gpu.nvdec`: the GPU tier decodes movies on NVDEC (hardware decode on).
    pub gpu_nvdec: bool,
    /// `requires.voices`: the voices the GPU tier needs in the run's voice library
    /// (0: none; fewer there skips the workflow, [`crate::gpu_dialogue`]).
    pub voices: usize,
    /// The included workflows' checkpoints (`$included`; module docs), resolved
    /// for [`Workflow::tier`]: `[{checkpoint: "<workflow>/<name>", render}]`.
    pub included: Value,
}

/// The tiers that exist.
pub const TIERS: &[&str] = &["cpu", "gpu"];

fn tier_list(v: &Value, at: &str) -> Result<Vec<String>, String> {
    let a = v.as_array().ok_or_else(|| format!("{at}: tiers: a list such as [\"cpu\"]"))?;
    a.iter()
        .map(|t| match t.as_str() {
            Some(s) if TIERS.contains(&s) => Ok(s.to_string()),
            _ => Err(format!("{at}: tiers are {}, not {t}", TIERS.join(" and "))),
        })
        .collect()
}

/// `params` (an object, or absent) with the keys of `over` replaced (a `null` sets null: the
/// depth map's `size: null` means "the model's own").
fn merge_params(params: Option<Value>, over: &Map<String, Value>, at: &str) -> Result<Value, String> {
    let mut p = match params {
        None | Some(Value::Null) => Map::new(),
        Some(Value::Object(m)) => m,
        Some(other) => return Err(format!("{at}: params must be an object to take `gpu` fields, not {other}")),
    };
    for (k, v) in over {
        p.insert(k.clone(), v.clone());
    }
    Ok(Value::Object(p))
}

/// `source` (a workflow file) as it runs in `tier`: steps and checkpoints whose
/// `tiers` leave `tier` out are dropped, `gpu` fields are merged in the GPU tier, and every
/// step's `tiers` and `gpu` keys are removed (so a CPU step hashes as it did before the GPU tier
/// existed).
pub fn resolve_for_tier(source: &Value, tier: &str) -> Result<Value, String> {
    let mut out = source.clone();
    let Some(o) = out.as_object_mut() else { return Err("a JSON object".into()) };
    if let Some(Value::Array(media)) = o.get_mut("media") {
        for (i, m) in media.iter_mut().enumerate() {
            let Some(mo) = m.as_object_mut() else { continue };
            let Some(g) = mo.remove("gpu") else { continue };
            let at = format!("media {}", i + 1);
            let g = g.as_object().cloned().ok_or_else(|| format!("{at}: gpu: an object of generator params"))?;
            if tier == "gpu" {
                let merged = merge_params(mo.remove("params"), &g, &at)?;
                mo.insert("params".into(), merged);
            }
        }
    }
    // The included checkpoints' render specs resolve like checkpoints.
    for (key, what) in [("steps", "step"), ("included", "included checkpoint")] {
        if let Some(Value::Array(steps)) = o.get_mut(key) {
            resolve_list(steps, tier, what)?;
        }
    }
    Ok(out)
}

/// The steps (or checkpoints) of `list` as they run in `tier` ([`resolve_for_tier`]).
fn resolve_list(steps: &mut Vec<Value>, tier: &str, what: &str) -> Result<(), String> {
    let mut kept = Vec::with_capacity(steps.len());
    for (i, s) in std::mem::take(steps).into_iter().enumerate() {
        let at = format!("{what} {}", i + 1);
        let Value::Object(mut so) = s else {
            kept.push(s);
            continue;
        };
        let tiers = so.remove("tiers");
        let gpu = so.remove("gpu");
        if let Some(t) = &tiers
            && !tier_list(t, &at)?.iter().any(|x| x == tier)
        {
            continue;
        }
        if let Some(g) = gpu {
            let g = g.as_object().cloned().ok_or_else(|| format!("{at}: gpu: an object"))?;
            if tier == "gpu" {
                if so.contains_key("checkpoint") {
                    if g.contains_key("checkpoint") {
                        return Err(format!("{at}: gpu can't rename a checkpoint"));
                    }
                    so.extend(g);
                } else {
                    let merged = merge_params(so.remove("params"), &g, &at)?;
                    so.insert("params".into(), merged);
                }
            }
        }
        kept.push(Value::Object(so));
    }
    *steps = kept;
    Ok(())
}

/// Finds a workflow file's text by name, for `include` (tests pass fixtures).
pub type Resolver<'a> = &'a dyn Fn(&str) -> Option<String>;

/// The text of `<workflows_dir>\<name>.json`.
pub fn workflow_file(name: &str) -> Option<String> {
    if !valid_name(name) {
        return None;
    }
    std::fs::read_to_string(workflows_dir().join(format!("{name}.json"))).ok()
}

/// How deep `include`s may nest.
const MAX_INCLUDE_DEPTH: usize = 4;

/// `source` with every `{"include": w, "until"?: checkpoint}` step replaced by
/// workflow `w`'s action steps before that checkpoint (module docs). `w`'s media join `source`'s
/// (the same name must mean the same media), its stand-ins too when `source` has none (two
/// different sets are an error), and its checkpoints before `until` are listed in `included`.
/// `stack` holds the workflows being expanded (an include cycle is an error).
pub fn expand_includes(name: &str, mut source: Value, resolver: Resolver<'_>, stack: &mut Vec<String>) -> Result<Value, String> {
    let Some(o) = source.as_object_mut() else { return Ok(source) };
    if stack.len() == 1 && o.contains_key("included") {
        return Err(format!("{name}: `included` is filled in from `include` steps, not written"));
    }
    let steps = match o.get("steps") {
        Some(Value::Array(a)) if a.iter().any(|s| s.get("include").is_some()) => a.clone(),
        _ => return Ok(source),
    };
    let mut media: Vec<Value> = o.get("media").and_then(Value::as_array).cloned().unwrap_or_default();
    let mut standins: Option<Value> = o.get("standins").filter(|v| !v.is_null()).cloned();
    let mut included: Vec<Value> = o.get("included").and_then(Value::as_array).cloned().unwrap_or_default();
    let mut out = Vec::with_capacity(steps.len());
    for (i, s) in steps.into_iter().enumerate() {
        let Some(inc) = s.get("include") else {
            out.push(s);
            continue;
        };
        let at = format!("{name} step {}", i + 1);
        let other = inc.as_str().filter(|n| valid_name(n)).ok_or_else(|| format!("{at}: include: a workflow name"))?;
        if let Some(k) = s.as_object().and_then(|m| m.keys().find(|k| !matches!(k.as_str(), "include" | "until" | "why"))) {
            return Err(format!("{at}: an include step has `include`, `until` and `why`, not `{k}`"));
        }
        if stack.iter().any(|x| x == other) {
            return Err(format!("{at}: include `{other}` makes a cycle ({} → {other})", stack.join(" → ")));
        }
        if stack.len() > MAX_INCLUDE_DEPTH {
            return Err(format!("{at}: includes nest deeper than {MAX_INCLUDE_DEPTH}"));
        }
        let until = match s.get("until") {
            None | Some(Value::Null) => None,
            Some(Value::String(u)) => Some(u.clone()),
            Some(_) => return Err(format!("{at}: until: a checkpoint name")),
        };
        let text = resolver(other).ok_or_else(|| format!("{at}: no workflow `{other}` to include"))?;
        let theirs: Value = serde_json::from_str(&text).map_err(|e| format!("{at}: {other}: {e}"))?;
        stack.push(other.to_string());
        let theirs = expand_includes(other, theirs, resolver, stack);
        stack.pop();
        let theirs = theirs?;
        included.extend(theirs.get("included").and_then(Value::as_array).cloned().unwrap_or_default());
        let mut reached = until.is_none();
        for t in theirs.get("steps").and_then(Value::as_array).into_iter().flatten() {
            match t.get("checkpoint").and_then(Value::as_str) {
                Some(cp) if until.as_deref() == Some(cp) => {
                    reached = true;
                    break;
                }
                Some(cp) => {
                    let mut entry = Map::new();
                    entry.insert("checkpoint".into(), json!(format!("{other}/{cp}")));
                    for k in ["render", "tiers", "gpu"] {
                        if let Some(v) = t.get(k) {
                            entry.insert(k.into(), v.clone());
                        }
                    }
                    included.push(Value::Object(entry));
                }
                None => out.push(t.clone()),
            }
        }
        if !reached {
            return Err(format!("{at}: `{other}` has no checkpoint `{}`", until.unwrap_or_default()));
        }
        for m in theirs.get("media").and_then(Value::as_array).into_iter().flatten() {
            let as_name = m.get("as");
            match media.iter().find(|x| x.get("as") == as_name) {
                Some(x) if x == m => {}
                Some(_) => return Err(format!("{at}: media `{}` of `{other}` differs from the one of that name here", as_name.unwrap_or(&Value::Null))),
                None => media.push(m.clone()),
            }
        }
        match (theirs.get("standins").filter(|v| !v.is_null()), &standins) {
            (None, _) => {}
            (Some(t), None) => standins = Some(t.clone()),
            (Some(t), Some(mine)) if t == mine => {}
            (Some(_), Some(_)) => return Err(format!("{at}: `{other}` has other stand-ins than this workflow")),
        }
    }
    o.insert("steps".into(), Value::Array(out));
    if !media.is_empty() {
        o.insert("media".into(), Value::Array(media));
    }
    if let Some(st) = standins {
        o.insert("standins".into(), st);
    }
    o.insert("included".into(), Value::Array(included));
    Ok(source)
}

/// The workflow-level GPU fields (`requires`, `gpu`, `dx12`).
struct GpuFields {
    requires: Vec<String>,
    ai: Value,
    refs: String,
    dx12: bool,
    nvenc: bool,
    nvdec: bool,
    voices: usize,
}

impl GpuFields {
    fn parse(name: &str, o: &Map<String, Value>) -> Result<GpuFields, String> {
        let (mut nvenc, mut voices) = (false, 0);
        let requires = match o.get("requires") {
            None | Some(Value::Null) => vec![],
            Some(Value::Object(r)) => {
                if let Some(k) = r.keys().find(|k| !matches!(k.as_str(), "gpu" | "nvenc" | "voices")) {
                    return Err(format!("{name}: requires: only `gpu` (registry ids), `nvenc` and `voices`, not `{k}`"));
                }
                // `voices: n`: SKIP the GPU tier without n voices in the library.
                match r.get("voices") {
                    None | Some(Value::Null) => {}
                    Some(v) => voices = v.as_u64().filter(|n| *n <= 16).ok_or_else(|| format!("{name}: requires.voices: how many voices (0-16)"))? as usize,
                }
                // `nvenc: true`: SKIP the workflow on a machine without NVENC.
                match r.get("nvenc") {
                    None | Some(Value::Null) => {}
                    Some(Value::Bool(b)) => nvenc = *b,
                    Some(_) => return Err(format!("{name}: requires.nvenc: true or false")),
                }
                r.get("gpu")
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                    .map(|id| id.as_str().filter(|s| !s.is_empty()).map(str::to_string).ok_or_else(|| format!("{name}: requires.gpu: registry ids")))
                    .collect::<Result<_, _>>()?
            }
            Some(_) => return Err(format!("{name}: requires: {{\"gpu\": [registry ids], \"nvenc\": bool}}")),
        };
        let (mut ai, mut refs, mut nvdec) = (Value::Null, "gpu".to_string(), false);
        match o.get("gpu") {
            None | Some(Value::Null) => {}
            Some(Value::Object(g)) => {
                for (k, v) in g {
                    match (k.as_str(), v) {
                        ("ai", Value::Object(_)) => ai = v.clone(),
                        ("references", Value::String(s)) if TIERS.contains(&s.as_str()) => refs = s.clone(),
                        // Decode movies on NVDEC in the GPU tier (the export matrix's decode-back).
                        ("nvdec", Value::Bool(b)) => nvdec = *b,
                        _ => {
                            return Err(format!(
                                "{name}: gpu.{k}: `ai` is an object of ai.json fields, `references` is \"gpu\" or \"cpu\", `nvdec` is true or false"
                            ));
                        }
                    }
                }
            }
            Some(_) => return Err(format!("{name}: gpu: an object ({{\"ai\": …, \"references\": …}})")),
        }
        let dx12 = match o.get("dx12") {
            None | Some(Value::Null) => false,
            Some(Value::Bool(b)) => *b,
            Some(_) => return Err(format!("{name}: dx12: true or false")),
        };
        Ok(GpuFields { requires, ai, refs, dx12, nvenc, nvdec, voices })
    }
}

fn valid_name(s: &str) -> bool {
    !s.is_empty() && s.len() <= 64 && s.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
}

fn sha_hex(text: &str) -> String {
    let d = Sha256::digest(text.as_bytes());
    d.iter().map(|b| format!("{b:02x}")).collect()
}

/// `v` as compact JSON with object keys sorted (the hashes must not depend on key order).
pub fn canonical(v: &Value) -> String {
    match v {
        Value::Object(m) => {
            let mut keys: Vec<&String> = m.keys().collect();
            keys.sort();
            let parts: Vec<String> = keys.iter().map(|k| format!("{}:{}", Value::String((*k).clone()), m.get(*k).map(canonical).unwrap_or_default())).collect();
            format!("{{{}}}", parts.join(","))
        }
        Value::Array(a) => format!("[{}]", a.iter().map(canonical).collect::<Vec<_>>().join(",")),
        other => other.to_string(),
    }
}

fn int_list(v: Option<&Value>, what: &str) -> Result<Option<Vec<i64>>, String> {
    match v {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Array(a)) => a.iter().map(|x| x.as_i64().ok_or_else(|| format!("{what}: whole numbers"))).collect::<Result<Vec<_>, _>>().map(Some),
        Some(other) => Err(format!("{what}: a list of frame numbers, not {other}")),
    }
}

impl RenderSpec {
    pub(crate) fn parse(v: Option<&Value>) -> Result<RenderSpec, String> {
        let empty = Map::new();
        let o = match v {
            None | Some(Value::Null) => &empty,
            Some(Value::Object(o)) => o,
            Some(other) => return Err(format!("render: an object, not {other}")),
        };
        let frames = int_list(o.get("frames"), "render.frames")?.unwrap_or_else(|| vec![0]);
        let every = o.get("every").map_or(Some(1), Value::as_i64).filter(|n| *n >= 1).ok_or("render.every: a whole number from 1")?;
        let range = match int_list(o.get("range"), "render.range")? {
            None => None,
            Some(r) if r.len() == 2 && r[0] < r[1] => Some((r[0], r[1])),
            Some(_) => return Err("render.range: [start, end) with start < end".into()),
        };
        let format = match o.get("format").and_then(Value::as_str).unwrap_or("png8") {
            "png8" => Format::Png8,
            "png16" => Format::Png16,
            "f32" => Format::F32,
            other => return Err(format!("render.format: png8, png16 or f32, not `{other}`")),
        };
        let audio = match o.get("audio") {
            None | Some(Value::Null) | Some(Value::Bool(false)) => None,
            Some(Value::Bool(true)) => Some(AudioSpec { rate: 48_000, tones: vec![] }),
            Some(Value::Object(a)) => Some(AudioSpec {
                rate: a.get("rate").map_or(Some(48_000), Value::as_u64).filter(|r| (8_000..=192_000).contains(r)).ok_or("render.audio.rate: 8000–192000")?
                    as u32,
                tones: a
                    .get("tones")
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                    .map(|t| t.as_f64().ok_or("render.audio.tones: Hz"))
                    .collect::<Result<_, _>>()?,
            }),
            Some(other) => return Err(format!("render.audio: true or {{rate, tones}}, not {other}")),
        };
        Ok(RenderSpec { comp: o.get("comp").cloned().unwrap_or(Value::Null), frames, every, range, format, audio })
    }
}

impl Workflow {
    /// Parse a workflow named `name` (the file stem); `include`s read the workflows folder.
    pub fn parse(name: &str, text: &str) -> Result<Workflow, String> {
        Workflow::parse_with(name, text, &workflow_file)
    }

    /// [`Workflow::parse`] with `include`s found by `resolver`.
    pub fn parse_with(name: &str, text: &str, resolver: Resolver<'_>) -> Result<Workflow, String> {
        let source: Value = serde_json::from_str(text).map_err(|e| format!("{name}: {e}"))?;
        if !valid_name(name) {
            return Err(format!("{name}: workflow names are letters, digits, `-` and `_`"));
        }
        // What runs and hashes is the workflow with its includes expanded.
        let source = expand_includes(name, source, resolver, &mut vec![name.to_string()])?;
        let o = source.as_object().ok_or_else(|| format!("{name}: a JSON object"))?;
        if let Some(n) = o.get("name").and_then(Value::as_str)
            && n != name
        {
            return Err(format!("{name}: its `name` says `{n}`"));
        }
        let tiers = match o.get("tiers") {
            None => vec!["cpu".to_string()],
            Some(t) => tier_list(t, name)?,
        };
        let gpu = GpuFields::parse(name, o)?;
        // Every tier must parse, so a mistake in a GPU-only field fails at load.
        let default = if tiers.iter().any(|t| t == "cpu") { "cpu".to_string() } else { tiers.first().cloned().unwrap_or_else(|| "cpu".into()) };
        for t in tiers.iter().filter(|t| **t != default) {
            Workflow::build(name, sha_hex(text), &source, t, tiers.clone(), &gpu)?;
        }
        Workflow::build(name, sha_hex(text), &source, &default, tiers.clone(), &gpu)
    }

    /// This workflow resolved for `tier` ([`resolve_for_tier`]).
    pub fn for_tier(&self, tier: &str) -> Result<Workflow, String> {
        if tier == self.tier {
            return Ok(self.clone());
        }
        let gpu = GpuFields {
            requires: self.requires.clone(),
            ai: self.gpu_ai.clone(),
            refs: self.gpu_refs.clone(),
            dx12: self.dx12,
            nvenc: self.nvenc,
            nvdec: self.gpu_nvdec,
            voices: self.voices,
        };
        let mut w = Workflow::build(&self.name, self.file_hash.clone(), &self.source, tier, self.tiers.clone(), &gpu)?;
        w.path = self.path.clone();
        Ok(w)
    }

    fn build(name: &str, file_hash: String, source: &Value, tier: &str, tiers: Vec<String>, gpu: &GpuFields) -> Result<Workflow, String> {
        let raw = resolve_for_tier(source, tier).map_err(|e| format!("{name} ({tier} tier): {e}"))?;
        let o = raw.as_object().ok_or_else(|| format!("{name}: a JSON object"))?;
        let mut media = vec![];
        for m in o.get("media").and_then(Value::as_array).into_iter().flatten() {
            let as_name =
                m.get("as").and_then(Value::as_str).filter(|s| valid_name(s)).ok_or_else(|| format!("{name}: each media entry needs `as` (a name)"))?;
            let generator = m.get("generator").and_then(Value::as_str).ok_or_else(|| format!("{name}: media `{as_name}` needs `generator`"))?;
            let params = media::params_or_empty(m.get("params"));
            media::normalise(generator, &params).map_err(|e| format!("{name}: media `{as_name}`: {e}"))?;
            media.push(MediaSpec { as_name: as_name.into(), generator: generator.into(), params });
        }
        let mut standins = standins::Config::from_json(o.get("standins")).map_err(|e| format!("{name}: {e}"))?;
        // The recogniser's scripts, from the `synth_voice` media it is told to hear.
        for v in standins.voices.clone() {
            let m = media
                .iter()
                .find(|m| m.as_name == v && m.generator == "synth_voice")
                .ok_or_else(|| format!("{name}: standins.voices: no `synth_voice` media `{v}`"))?;
            let script = media::synth_voice_script(&m.params).map_err(|e| format!("{name}: media `{v}`: {e}"))?;
            standins.scripts.push(standins::script_words(&script));
        }
        let mut steps = vec![];
        let mut seen = BTreeSet::new();
        for (i, s) in o.get("steps").and_then(Value::as_array).ok_or_else(|| format!("{name}: `steps` is missing"))?.iter().enumerate() {
            let at = format!("{name} step {}", i + 1);
            if let Some(cp) = s.get("checkpoint") {
                let cp_name = cp.as_str().filter(|n| valid_name(n)).ok_or_else(|| format!("{at}: checkpoint names are letters, digits, `-` and `_`"))?;
                if !seen.insert(cp_name.to_string()) {
                    return Err(format!("{at}: checkpoint `{cp_name}` twice"));
                }
                let checks = match s.get("checks") {
                    None | Some(Value::Null) => vec![],
                    Some(Value::Array(a)) => a.clone(),
                    Some(_) => return Err(format!("{at}: checks: a list")),
                };
                steps.push(Step::Checkpoint(Checkpoint {
                    name: cp_name.into(),
                    render: RenderSpec::parse(s.get("render")).map_err(|e| format!("{at}: {e}"))?,
                    thresholds: Thresholds::for_tier(tier).with(s.get("thresholds")).map_err(|e| format!("{at}: {e}"))?,
                    checks,
                }));
                continue;
            }
            let action = match (s.get("cmd").and_then(Value::as_str), s.get("tool").and_then(Value::as_str), s.get("hook").and_then(Value::as_str)) {
                (Some(c), None, None) => Action::Cmd(c.into()),
                (None, Some(t), None) => Action::Tool(t.into()),
                // A registered Rust step.
                (None, None, Some(h)) => Action::Hook(h.into()),
                _ => return Err(format!("{at}: a step has `cmd` or `tool` (or `hook`, or is a `checkpoint`)")),
            };
            let as_name = match s.get("as") {
                None | Some(Value::Null) => None,
                Some(v) => Some(
                    v.as_str()
                        .filter(|n| valid_name(n) && !["run", "standins", "included"].contains(n))
                        .ok_or_else(|| format!("{at}: `as` is a name (not run / standins / included)"))?
                        .to_string(),
                ),
            };
            let expect_error = match s.get("expect_error") {
                None | Some(Value::Null) | Some(Value::Bool(false)) => None,
                Some(Value::Bool(true)) => Some(String::new()),
                Some(Value::String(x)) => Some(x.clone()),
                Some(_) => return Err(format!("{at}: expect_error: true or a substring")),
            };
            // A hook step's `args` are its params.
            let params = match &action {
                Action::Hook(_) => s.get("args").or_else(|| s.get("params")).cloned().unwrap_or(Value::Null),
                _ => s.get("params").cloned().unwrap_or_else(|| json!({})),
            };
            steps.push(Step::Action(ActionStep { action, params, as_name, expect_error }));
        }
        // Review — a workflow without a checkpoint checks nothing, and would report PASS.
        if seen.is_empty() {
            return Err(format!("{name}: no checkpoint (a workflow needs at least one to check anything)"));
        }
        let included = raw.get("included").cloned().unwrap_or_else(|| json!([]));
        Ok(Workflow {
            name: name.into(),
            path: None,
            file_hash,
            tiers,
            media,
            standins,
            steps,
            raw,
            tier: tier.into(),
            source: source.clone(),
            requires: gpu.requires.clone(),
            gpu_ai: gpu.ai.clone(),
            gpu_refs: gpu.refs.clone(),
            dx12: gpu.dx12,
            nvenc: gpu.nvenc,
            gpu_nvdec: gpu.nvdec,
            voices: gpu.voices,
            included,
        })
    }

    pub fn checkpoint_names(&self) -> Vec<&str> {
        self.steps
            .iter()
            .filter_map(|s| match s {
                Step::Checkpoint(c) => Some(c.name.as_str()),
                Step::Action(_) => None,
            })
            .collect()
    }
}

/// The workflow files in `dir` (`*.json`, by name). A missing folder has none.
pub fn load_dir(dir: &Path) -> Result<Vec<Workflow>, String> {
    let Ok(rd) = std::fs::read_dir(dir) else { return Ok(vec![]) };
    let mut paths: Vec<PathBuf> = rd.flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "json")).collect();
    paths.sort();
    let mut out = vec![];
    for p in paths {
        let name = p.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
        let text = std::fs::read_to_string(&p).map_err(|e| format!("{}: {e}", p.display()))?;
        let mut wf = Workflow::parse(&name, &text)?;
        wf.path = Some(p);
        out.push(wf);
    }
    Ok(out)
}

/// The workflows folder of this crate.
pub fn workflows_dir() -> PathBuf {
    crate::proc::root().join("crates").join("regress").join("workflows")
}

/// The STALE hash of each checkpoint, in order: media, stand-ins and [`GEN_VERSION`], the
/// action steps before it (as resolved for the workflow's tier) and its own spec. Earlier
/// checkpoints don't count: they only render.
pub fn checkpoint_hashes(wf: &Workflow) -> Vec<(String, String)> {
    checkpoint_hashes_for(wf, crate::media::DRAWING_LIB_VERSION)
}

/// [`checkpoint_hashes`] for a given drawing-library version (a version other than
/// the blessed one changes every hash, so the references show STALE).
pub fn checkpoint_hashes_for(wf: &Workflow, lib_version: &str) -> Vec<(String, String)> {
    let mut base = json!({"genVersion": GEN_VERSION, "media": wf.raw.get("media"), "standins": wf.raw.get("standins")});
    if let Some(v) = crate::media::drawing_lib_stamp(lib_version) {
        base["drawingLib"] = json!(v);
    }
    // The GPU tier's `ai.json` fields change what it renders (never in the CPU's).
    if wf.tier == "gpu" && !wf.gpu_ai.is_null() {
        base["ai"] = wf.gpu_ai.clone();
    }
    // The included checkpoints a check re-renders (only workflows that include).
    if let Some(inc) = wf.raw.get("included") {
        base["included"] = inc.clone();
    }
    let base = canonical(&base);
    let mut actions: Vec<String> = vec![];
    let mut out = vec![];
    for s in wf.raw.get("steps").and_then(Value::as_array).into_iter().flatten() {
        if let Some(name) = s.get("checkpoint").and_then(Value::as_str) {
            out.push((name.to_string(), sha_hex(&format!("{base}\n{}\n#{}", actions.join("\n"), canonical(s)))));
        } else {
            actions.push(canonical(s));
        }
    }
    out
}

// ---------------------------------------------------------------- run output folders

/// `params` with `outputDir` set to `dir` (a folder of the run's `work` folder)
/// when the command takes an `outputDir` and the step doesn't give one, so a workflow run leaves
/// no depth maps or fills in `%TEMP%` (the commands' default folder).
pub fn with_run_output_dir(id: &str, params: Value, dir: &Path) -> Value {
    let takes_it = effectcraft_engine::commands::find(id).is_some_and(|spec| spec.params.contains("outputDir"));
    match params {
        Value::Object(mut m) if takes_it && !m.contains_key("outputDir") => {
            m.insert("outputDir".into(), json!(dir.to_string_lossy()));
            Value::Object(m)
        }
        other => other,
    }
}

// ---------------------------------------------------------------- substitution

fn lookup(vars: &Map<String, Value>, path: &str) -> Result<Value, String> {
    let mut parts = path.split('.');
    let head = parts.next().unwrap_or_default();
    let mut cur = vars.get(head).cloned().ok_or_else(|| format!("`${path}`: nothing is named `{head}`"))?;
    for p in parts {
        cur = match cur {
            Value::Object(mut m) => match m.remove(p) {
                Some(v) => v,
                None if p == "len" => json!(m.len()),
                None => return Err(format!("`${path}`: no `{p}`")),
            },
            Value::Array(mut a) => match p.parse::<usize>() {
                Ok(i) if i < a.len() => a.swap_remove(i),
                Ok(i) => return Err(format!("`${path}`: index {i} of {}", a.len())),
                Err(_) if p == "len" => json!(a.len()),
                Err(_) => return Err(format!("`${path}`: `{p}` of a list")),
            },
            Value::String(s) if p == "len" => json!(s.chars().count()),
            other => return Err(format!("`${path}`: `{p}` of {other}")),
        };
    }
    Ok(cur)
}

fn interpolate(s: &str, vars: &Map<String, Value>) -> Result<String, String> {
    let mut out = String::new();
    let mut rest = s;
    while let Some(i) = rest.find("${") {
        out.push_str(&rest[..i]);
        let tail = &rest[i + 2..];
        let end = tail.find('}').ok_or_else(|| format!("`{s}`: an unclosed `${{`"))?;
        match lookup(vars, &tail[..end])? {
            Value::String(x) => out.push_str(&x),
            other => out.push_str(&other.to_string()),
        }
        rest = &tail[end + 1..];
    }
    out.push_str(rest);
    Ok(out)
}

/// `v` with every `"$name.path"` and `${name.path}` replaced (module docs).
pub fn subst(v: &Value, vars: &Map<String, Value>) -> Result<Value, String> {
    Ok(match v {
        // `$$` escapes a dollar: the string is the literal without its first `$`.
        Value::String(s) if s.starts_with("$$") => Value::String(s[1..].to_string()),
        Value::String(s) if s.starts_with('$') && !s.starts_with("${") && s.len() > 1 => lookup(vars, &s[1..])?,
        Value::String(s) if s.contains("${") => Value::String(interpolate(s, vars)?),
        Value::Array(a) => Value::Array(a.iter().map(|x| subst(x, vars)).collect::<Result<_, _>>()?),
        Value::Object(m) => Value::Object(m.iter().map(|(k, x)| Ok((k.clone(), subst(x, vars)?))).collect::<Result<_, String>>()?),
        other => other.clone(),
    })
}

// ---------------------------------------------------------------- results

/// How a checkpoint (or a workflow) came out.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Outcome {
    Pass,
    /// Not run here (not in this tier), or no reference inside `cargo test`.
    Skip,
    /// No reference yet: a failure in bin runs.
    Unblessed,
    /// The reference was made from different steps or media: a failure until re-blessed.
    Stale,
    /// Pixel checks failed on a machine whose GPU or driver differs from the
    /// bless's (GPU tier): look at the frames, then re-bless deliberately. Still a failure.
    Drift,
    Fail,
}

impl Outcome {
    pub fn label(self) -> &'static str {
        match self {
            Outcome::Pass => "PASS",
            Outcome::Skip => "SKIP",
            Outcome::Unblessed => "UNBLESSED",
            Outcome::Stale => "STALE",
            Outcome::Drift => "DRIFT",
            Outcome::Fail => "FAIL",
        }
    }
}

/// One check's result.
#[derive(Clone, Debug, PartialEq)]
pub struct Check {
    pub name: String,
    /// A structure check (fixed in code, never blessed: `bless` refuses a run where one failed)
    /// rather than a comparison with the reference.
    pub structure: bool,
    pub pass: bool,
    pub detail: String,
    /// A failing structure check listed in `known-failures.json` (its reason):
    /// reported, but it fails neither the run nor a bless.
    pub known: Option<String>,
}

impl Check {
    pub fn structure(name: impl Into<String>, pass: bool, detail: impl Into<String>) -> Check {
        Check { name: name.into(), structure: true, pass, detail: detail.into(), known: None }
    }
    pub fn pixels(name: impl Into<String>, pass: bool, detail: impl Into<String>) -> Check {
        Check { name: name.into(), structure: false, pass, detail: detail.into(), known: None }
    }
    /// It fails its checkpoint: it failed, and isn't a known failure.
    pub fn fails(&self) -> bool {
        !self.pass && self.known.is_none()
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct CheckpointResult {
    pub name: String,
    pub hash: String,
    pub outcome: Outcome,
    pub checks: Vec<Check>,
    /// Every sampled frame equals its reference.
    pub exact: bool,
    /// The lowest PSNR among sampled frames (when any differed) and where.
    pub worst: Option<(f64, String)>,
    pub frames: usize,
    pub ms: f64,
    /// This checkpoint's `known-failures.json` rows whose check passed (remove
    /// them from the list).
    pub now_passing: Vec<String>,
    /// How the render's time split into the first frame and the rest (`None`:
    /// not rendered here, or the result came from a stored run).
    pub render_time: Option<RenderTime>,
}

impl CheckpointResult {
    pub fn structure_ok(&self) -> bool {
        self.checks.iter().all(|c| !c.structure || !c.fails())
    }
    fn not_reached(name: &str, hash: &str, why: &str) -> CheckpointResult {
        CheckpointResult {
            name: name.into(),
            hash: hash.into(),
            outcome: Outcome::Fail,
            checks: vec![Check::structure("reached", false, format!("not reached: {why}"))],
            exact: false,
            worst: None,
            frames: 0,
            ms: 0.0,
            now_passing: vec![],
            render_time: None,
        }
    }
}

/// One timed stage (a step or a checkpoint render).
#[derive(Clone, Debug, PartialEq)]
pub struct Timing {
    pub stage: String,
    pub ms: f64,
    pub frames: usize,
    /// A checkpoint render: wall time to its first frame (`load`, which includes
    /// a model's cold start) and ms per frame over the rest (`steady`; `None` for one frame).
    /// Both `None` for a step.
    pub load_ms: Option<f64>,
    pub steady_ms: Option<f64>,
}

impl Timing {
    /// A stage that is timed as a whole (a step, media generation).
    pub fn whole(stage: impl Into<String>, ms: f64, frames: usize) -> Timing {
        Timing { stage: stage.into(), ms, frames, load_ms: None, steady_ms: None }
    }

    /// A checkpoint render: `ms` for `frames` frames, split by `time`.
    pub fn render(stage: impl Into<String>, ms: f64, frames: usize, time: Option<RenderTime>) -> Timing {
        Timing { stage: stage.into(), ms, frames, load_ms: time.map(|t| t.load_ms()), steady_ms: time.and_then(|t| t.steady_ms()) }
    }
}

/// The time split of a checkpoint's frame loop.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RenderTime {
    /// From the start of the render to the end of the first frame, in ms.
    pub first_ms: f64,
    /// The whole frame loop (first frame included), in ms.
    pub loop_ms: f64,
    /// Frames rendered (the walked and the sampled ones).
    pub rendered: usize,
}

impl RenderTime {
    pub fn load_ms(&self) -> f64 {
        self.first_ms
    }

    /// Ms per frame over the frames after the first; `None` with fewer than two frames.
    pub fn steady_ms(&self) -> Option<f64> {
        (self.rendered > 1).then(|| (self.loop_ms - self.first_ms).max(0.0) / (self.rendered - 1) as f64)
    }
}

#[derive(Clone, Debug)]
pub struct WorkflowResult {
    pub name: String,
    pub tier: String,
    pub dir: PathBuf,
    /// Why the workflow stopped (setup, or a step that failed).
    pub error: Option<String>,
    /// Why it didn't run here.
    pub skipped: Option<String>,
    pub checkpoints: Vec<CheckpointResult>,
    pub secs: f64,
    pub timings: Vec<Timing>,
    /// What the stand-ins recorded.
    pub record: Value,
    /// A missing reference skips (inside `cargo test`) instead of failing.
    pub missing_is_skip: bool,
    /// Notices that fail nothing: a known failure whose detail differs from the
    /// bless manifest's (`known failure changed: <old> → <new>`).
    pub notices: Vec<String>,
    /// The machine of a GPU-tier run ([`crate::machine::Machine::to_json`]):
    /// written into its bless manifest.
    pub machine: Option<Value>,
}

impl WorkflowResult {
    pub fn outcome(&self) -> Outcome {
        if self.skipped.is_some() {
            return Outcome::Skip;
        }
        if self.error.is_some() {
            return Outcome::Fail;
        }
        let worst = self.checkpoints.iter().map(|c| c.outcome).max().unwrap_or(Outcome::Pass);
        if worst == Outcome::Unblessed && self.missing_is_skip { Outcome::Skip } else { worst }
    }

    /// Structure failures (a step error included): what `bless` refuses.
    pub fn structure_failures(&self) -> Vec<String> {
        let mut out: Vec<String> = self.error.iter().cloned().collect();
        for c in &self.checkpoints {
            for k in c.checks.iter().filter(|k| k.structure && k.fails()) {
                out.push(format!("{} {}: {}", c.name, k.name, k.detail));
            }
        }
        out
    }

    /// Failed checks as lines (`checkpoint check: detail`).
    pub fn failures(&self) -> Vec<String> {
        let mut out: Vec<String> = self.error.iter().cloned().collect();
        for c in &self.checkpoints {
            for k in c.checks.iter().filter(|k| k.fails()) {
                out.push(format!("{} {}: {}", c.name, k.name, k.detail));
            }
        }
        out
    }

    /// The known failures that failed as listed (`checkpoint check: detail`).
    pub fn known_failures(&self) -> Vec<String> {
        let mut out = vec![];
        for c in &self.checkpoints {
            for k in c.checks.iter().filter(|k| !k.pass && k.known.is_some()) {
                out.push(format!("{} {}: {}", c.name, k.name, k.detail));
            }
        }
        out
    }

    /// The notices for known failures whose detail differs from `blessed`, the
    /// manifest's `knownFailures` (`checkpoint check: detail` lines). A known failure that isn't
    /// in the manifest at all gives none (it is new since the bless, not changed).
    pub fn known_changes(&self, blessed: &[String]) -> Vec<String> {
        let mut out = vec![];
        for c in &self.checkpoints {
            for k in c.checks.iter().filter(|k| !k.pass && k.known.is_some()) {
                let prefix = format!("{} {}: ", c.name, k.name);
                if let Some(old) = blessed.iter().find_map(|b| b.strip_prefix(&prefix)).filter(|old| *old != k.detail) {
                    out.push(format!("known failure changed: {}{old} → {}", prefix, k.detail));
                }
            }
        }
        out
    }

    /// The known failures that passed this time (`checkpoint check`).
    pub fn now_passing(&self) -> Vec<String> {
        self.checkpoints.iter().flat_map(|c| c.now_passing.iter().cloned()).collect()
    }
}

// ---------------------------------------------------------------- rendering

/// What a checkpoint rendered.
pub struct RenderOut {
    /// Comp frames with signatures, in order.
    pub frames: Vec<i64>,
    pub signatures: Vec<Signature>,
    pub barcodes: Vec<Option<FrameId>>,
    /// Sampled frames, 8-bit.
    pub sampled: BTreeMap<i64, RgbaImage>,
    /// Sampled frames as rendered (f32 premultiplied), for `png16` / `f32`.
    pub hdr: BTreeMap<i64, Image>,
    pub size: (u32, u32),
    pub audio: Option<AudioOut>,
    /// Where the frame loop's time went.
    pub time: RenderTime,
}

pub struct AudioOut {
    pub rate: u32,
    pub mono: Vec<f32>,
    pub rms_db: Vec<f64>,
    pub freqs: Vec<f64>,
    pub tones: Vec<Option<usize>>,
    pub max_step: f32,
}

/// What a hook sees.
pub struct HookCtx<'a> {
    pub backend: &'a mut Backend,
    pub render: &'a RenderOut,
    pub args: &'a Value,
    pub vars: &'a Map<String, Value>,
    pub record: &'a Recording,
    /// The checkpoint's output folder.
    pub dir: &'a Path,
}

/// A Rust check JSON can't express, registered by name ([`Runner::register`]).
pub type Hook = fn(&mut HookCtx<'_>) -> Vec<Check>;

/// What a hook step sees: the session, its `args` (substituted) and the run folder.
pub struct StepCtx<'a> {
    pub backend: &'a mut Backend,
    pub args: &'a Value,
    pub dir: &'a Path,
}

/// A Rust step (`{"hook": name, "args": …}` in `steps`), registered by name
/// ([`Runner::register_step`]): an error fails the step like a command's.
pub type StepHook = fn(&mut StepCtx<'_>) -> Result<Value, String>;

pub(crate) fn render_checkpoint(b: &mut Backend, spec: &RenderSpec, vars: &Map<String, Value>) -> Result<RenderOut, String> {
    let s = b.session().ok_or("not a headless session")?;
    let comp = subst(&spec.comp, vars)?;
    let cid = s.resolve_comp(Some(&comp)).map_err(|e| format!("render: {e}"))?;
    let c = s.project.comp(cid).ok_or("render: no such comp")?;
    let fps = c.frame_rate;
    let total = fps.frame_at(c.duration).max(1);
    let (start, end) = spec.range.unwrap_or((0, total));
    let walk: Vec<i64> = (start..end).step_by(spec.every as usize).collect();
    let mut todo: BTreeSet<i64> = walk.iter().copied().collect();
    todo.extend(spec.frames.iter().copied());
    let sampled_set: BTreeSet<i64> = spec.frames.iter().copied().collect();
    let walk_set: BTreeSet<i64> = walk.iter().copied().collect();
    let mut out = RenderOut {
        frames: vec![],
        signatures: vec![],
        barcodes: vec![],
        sampled: BTreeMap::new(),
        hdr: BTreeMap::new(),
        size: (0, 0),
        audio: None,
        time: RenderTime::default(),
    };
    // `load` runs from here: a cold model start is part of the first frame.
    let started = Instant::now();
    for f in todo {
        let t = fps.tick_of(f);
        let (w, h, px) = s.render_rgba8(cid, t, 0).map_err(|e| format!("render frame {f}: {e}"))?;
        let img = RgbaImage::from_raw(w, h, px).ok_or_else(|| format!("render frame {f}: bad buffer"))?;
        out.size = (w, h);
        if walk_set.contains(&f) {
            out.frames.push(f);
            out.signatures.push(compare::signature(&img));
            out.barcodes.push(media::decode_barcode(&img));
        }
        if sampled_set.contains(&f) {
            if spec.format != Format::Png8 {
                let opts = effectcraft_render::RenderOpts { scale: 1.0, backend: effectcraft_render::Backend::Auto, ..Default::default() };
                out.hdr.insert(f, s.render(cid, t, opts));
            }
            out.sampled.insert(f, img);
        }
        out.time.rendered += 1;
        if out.time.rendered == 1 {
            out.time.first_ms = started.elapsed().as_secs_f64() * 1000.0;
        }
    }
    out.time.loop_ms = started.elapsed().as_secs_f64() * 1000.0;
    if let Some(a) = &spec.audio {
        let n = ((end - start) as f64 / fps.as_f64() * a.rate as f64).round().max(0.0) as usize;
        let stereo = effectcraft_render::audio::mix_comp(&s.project, s.footage.as_ref(), s.expr.as_deref(), cid, fps.tick_of(start), n, a.rate);
        let mono: Vec<f32> = stereo.chunks(2).map(|p| p.iter().sum::<f32>() / 2.0).collect();
        out.audio = Some(AudioOut {
            rate: a.rate,
            rms_db: compare::rms_db_windows(&mono, a.rate, 0.05),
            tones: if a.tones.is_empty() { vec![] } else { compare::tone_ids(&mono, a.rate, &a.tones, 0.01) },
            freqs: a.tones.clone(),
            max_step: compare::max_step(&mono, 0, mono.len()),
            mono,
        });
    }
    Ok(out)
}

pub(crate) fn frame_file(f: i64) -> String {
    format!("f{f:04}")
}

pub(crate) fn png16(img: &Image) -> image::ImageBuffer<image::Rgba<u16>, Vec<u16>> {
    let mut out = image::ImageBuffer::new(img.width, img.height);
    for (o, p) in out.pixels_mut().zip(&img.data) {
        let a = p[3].clamp(0.0, 1.0);
        let un = |v: f32| if a > 0.0 { (v / a).clamp(0.0, 1.0) } else { 0.0 };
        *o = image::Rgba([un(p[0]), un(p[1]), un(p[2]), a].map(|v| (v * 65535.0).round() as u16));
    }
    out
}

pub(crate) fn write_json(path: &Path, v: &Value) -> Result<(), String> {
    let text = serde_json::to_string_pretty(v).map_err(|e| e.to_string())?;
    std::fs::write(path, text).map_err(|e| format!("{}: {e}", path.display()))
}

pub(crate) fn read_json(path: &Path) -> Option<Value> {
    serde_json::from_str(&std::fs::read_to_string(path).ok()?).ok()
}

fn sig_json(sigs: &[Signature]) -> Value {
    Value::Array(sigs.iter().map(|s| Value::Array(s.iter().flat_map(|c| c.iter().map(|v| json!(((*v as f64) * 100.0).round() / 100.0))).collect())).collect())
}

pub(crate) fn sig_from_json(v: &Value) -> Option<Vec<Signature>> {
    v.as_array()?
        .iter()
        .map(|s| {
            let a = s.as_array()?;
            Some(a.chunks(3).map(|c| [0, 1, 2].map(|k| c.get(k).and_then(Value::as_f64).unwrap_or(0.0) as f32)).collect())
        })
        .collect()
}

/// The project saved at checkpoint `cp` (`<dir>\<checkpoint>.ecproj`) with its
/// render spec, the comp resolved (`<dir>\<checkpoint>.render.json`), for the dx12 parity run.
fn save_checkpoint_project(b: &mut Backend, cp: &Checkpoint, vars: &Map<String, Value>, dir: &Path) -> Result<(), String> {
    let comp = subst(&cp.render.comp, vars)?;
    let mut spec = json!({"comp": comp, "frames": cp.render.frames, "every": cp.render.every, "format": match cp.render.format {
        Format::Png8 => "png8",
        Format::Png16 => "png16",
        Format::F32 => "f32",
    }});
    if let Some((a, z)) = cp.render.range {
        spec["range"] = json!([a, z]);
    }
    if let Some(a) = &cp.render.audio {
        spec["audio"] = json!({"rate": a.rate, "tones": a.tones});
    }
    write_json(&dir.join(format!("{}.render.json", cp.name)), &spec)?;
    let path = dir.join(format!("{}.ecproj", cp.name));
    b.exec("file.saveAs", json!({"path": path.to_string_lossy()})).map_err(|e| format!("file.saveAs {}: {e}", path.display()))?;
    Ok(())
}

/// Write a checkpoint's outputs (the layout of `refs\<tier>\<workflow>\<checkpoint>\`).
/// `split` (the GPU tier): an 8-bit frame larger than 960×540 is stored as
/// [`crate::stored::frame_parts`] (a downscale and four crops) instead of whole.
pub(crate) fn write_outputs(dir: &Path, cp: &Checkpoint, hash: &str, r: &RenderOut, checks: &[Check], split: bool) -> Result<(), String> {
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    for (f, img) in &r.sampled {
        let base = dir.join(frame_file(*f));
        if split && cp.render.format == Format::Png8 && crate::stored::is_large(img) {
            crate::stored::save_parts(dir, &frame_file(*f), img)?;
            // And whole, outside the checkpoint folder, for later checkpoints' hooks.
            if let Some(full) = crate::stored::full_dir(dir) {
                std::fs::create_dir_all(&full).map_err(|e| format!("{}: {e}", full.display()))?;
                let p = full.join(format!("{}.png", frame_file(*f)));
                img.save_with_format(&p, image::ImageFormat::Png).map_err(|e| format!("{}: {e}", p.display()))?;
            }
            continue;
        }
        match (cp.render.format, r.hdr.get(f)) {
            (Format::Png16, Some(h)) => png16(h).save_with_format(base.with_extension("png"), image::ImageFormat::Png).map_err(|e| e.to_string())?,
            (Format::F32, Some(h)) => {
                img.save_with_format(base.with_extension("png"), image::ImageFormat::Png).map_err(|e| e.to_string())?;
                let bytes: Vec<u8> = h.data.iter().flat_map(|p| p.iter().flat_map(|v| v.to_le_bytes())).collect();
                std::fs::write(base.with_extension("f32"), bytes).map_err(|e| e.to_string())?;
                write_json(
                    &base.with_extension("f32.json"),
                    &json!({"width": h.width, "height": h.height, "channels": 4, "layout": "rgba f32 little-endian, premultiplied"}),
                )?;
            }
            _ => img.save_with_format(base.with_extension("png"), image::ImageFormat::Png).map_err(|e| e.to_string())?,
        }
    }
    write_json(&dir.join("signatures.json"), &json!({"frames": r.frames, "signatures": sig_json(&r.signatures)}))?;
    if let Some(a) = &r.audio {
        write_json(
            &dir.join("audio.json"),
            &json!({"rate": a.rate, "rmsDb": a.rms_db.iter().map(|v| (v * 100.0).round() / 100.0).collect::<Vec<_>>(), "freqs": a.freqs, "tones": a.tones, "maxStep": a.max_step}),
        )?;
        compare::write_wav(&dir.join("audio.wav"), &compare::Audio { rate: a.rate, channels: 1, samples: a.mono.clone() })?;
    }
    let checks: Vec<Value> =
        checks.iter().map(|c| json!({"name": c.name, "structure": c.structure, "pass": c.pass, "detail": c.detail, "known": c.known})).collect();
    write_json(
        &dir.join("structure.json"),
        &json!({"size": [r.size.0, r.size.1], "barcodes": r.barcodes.iter().map(|b| b.map(FrameId::to_json)).collect::<Vec<_>>(), "checks": checks}),
    )?;
    write_json(&dir.join("checkpoint.json"), &json!({"name": cp.name, "hash": hash, "frames": cp.render.frames}))
}

/// Read a sampled reference frame as 8-bit (and its f32 data, if stored).
fn read_ref_frame(dir: &Path, f: i64) -> Option<(RgbaImage, Option<Vec<f32>>)> {
    let base = dir.join(frame_file(f));
    let img = image::open(base.with_extension("png")).ok()?.to_rgba8();
    let raw = std::fs::read(base.with_extension("f32")).ok().map(|b| b.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect());
    Some((img, raw))
}

/// A `png16` reference frame at its full 16 bits.
fn read_ref_frame16(dir: &Path, f: i64) -> Option<compare::Image16> {
    Some(image::open(dir.join(frame_file(f)).with_extension("png")).ok()?.to_rgba16())
}

// ---------------------------------------------------------------- checks

fn structure_checks(
    checks: &[Value],
    r: &RenderOut,
    vars: &Map<String, Value>,
    hooks: &BTreeMap<String, Hook>,
    b: &mut Backend,
    record: &Recording,
    dir: &Path,
) -> Vec<Check> {
    let mut out = vec![];
    for raw in checks {
        let c = match subst(raw, vars) {
            Ok(c) => c,
            Err(e) => {
                out.push(Check::structure("check", false, e));
                continue;
            }
        };
        let Some(o) = c.as_object() else {
            out.push(Check::structure("check", false, format!("a check is an object, not {c}")));
            continue;
        };
        if let Some(sz) = o.get("size") {
            let want = (sz.get(0).and_then(Value::as_u64), sz.get(1).and_then(Value::as_u64));
            let got = (u64::from(r.size.0), u64::from(r.size.1));
            out.push(Check::structure("size", want == (Some(got.0), Some(got.1)), format!("{}×{} (expected {sz})", got.0, got.1)));
        } else if let Some(n) = o.get("frameCount") {
            out.push(Check::structure("frameCount", n.as_u64() == Some(r.frames.len() as u64), format!("{} frames (expected {n})", r.frames.len())));
        } else if let Some(Value::Array(pair)) = o.get("eq") {
            let name = o.get("name").and_then(Value::as_str).unwrap_or("eq");
            let ok = pair.len() == 2 && pair.first() == pair.get(1);
            out.push(Check::structure(name, ok, format!("{} vs {}", pair.first().unwrap_or(&Value::Null), pair.get(1).unwrap_or(&Value::Null))));
        } else if let Some(bc) = o.get("barcode") {
            let expect: Vec<Option<FrameId>> = bc.get("expect").and_then(Value::as_array).into_iter().flatten().map(FrameId::from_json).collect();
            match compare::barcode_mismatch(&r.barcodes, &expect) {
                None => out.push(Check::structure("barcode", true, format!("{} frames as expected", expect.len()))),
                Some(m) => out.push(Check::structure("barcode", false, m)),
            }
        } else if let Some(t) = o.get("tones") {
            out.push(tones_check(t, r));
        } else if let Some(m) = o.get("maxStep") {
            out.push(max_step_check(m, r));
        } else if let Some(name) = o.get("hook").and_then(Value::as_str) {
            match hooks.get(name) {
                Some(h) => {
                    let args = o.get("args").cloned().unwrap_or(Value::Null);
                    let mut ctx = HookCtx { backend: b, render: r, args: &args, vars, record, dir };
                    out.extend(h(&mut ctx));
                }
                None => out.push(Check::structure(format!("hook {name}"), false, "no hook of that name is registered")),
            }
        } else {
            out.push(Check::structure("check", false, format!("unknown check {c} (size, frameCount, eq, barcode, tones, maxStep, hook)")));
        }
    }
    out
}

/// `{"tones": {"expect": [[start s, end s, tone index | null], …]}}`: every 10 ms window wholly
/// inside a span carries that tone. a span that runs past the rendered audio (by
/// more than one window) fails instead of being cut short.
fn tones_check(t: &Value, r: &RenderOut) -> Check {
    let Some(a) = &r.audio else { return Check::structure("tones", false, "the checkpoint renders no audio (render.audio)") };
    if a.freqs.is_empty() {
        return Check::structure("tones", false, "render.audio has no tones");
    }
    for span in t.get("expect").and_then(Value::as_array).into_iter().flatten() {
        let (Some(s), Some(e)) = (span.get(0).and_then(Value::as_f64), span.get(1).and_then(Value::as_f64)) else {
            return Check::structure("tones", false, format!("bad span {span}"));
        };
        let audio_end = a.mono.len() as f64 / f64::from(a.rate.max(1));
        if e > audio_end + 0.01 {
            return Check::structure("tones", false, format!("span ends at {e:.1} s, audio ends at {audio_end:.1} s"));
        }
        let want = span.get(2).and_then(Value::as_u64).map(|v| v as usize);
        let (i0, i1) = ((s / 0.01).ceil() as usize, (e / 0.01).floor() as usize);
        for i in i0..i1.min(a.tones.len()) {
            let got = a.tones.get(i).copied().flatten();
            if got != want {
                let show = |v: Option<usize>| v.and_then(|k| a.freqs.get(k)).map_or("none".to_string(), |f| format!("{f} Hz"));
                return Check::structure("tones", false, format!("{:.2} s: {} (expected {})", i as f64 * 0.01, show(got), show(want)));
            }
        }
    }
    Check::structure("tones", true, "every window has its clip's tone")
}

/// `{"maxStep": {"limit": x, "at"?: [s…], "window"?: s}}`: no sample step above `limit` (around
/// each `at` time ± `window`, default 5 ms; the whole render without `at`).
fn max_step_check(m: &Value, r: &RenderOut) -> Check {
    let Some(a) = &r.audio else { return Check::structure("maxStep", false, "the checkpoint renders no audio (render.audio)") };
    let limit = m.get("limit").and_then(Value::as_f64).unwrap_or(0.1) as f32;
    let win = (m.get("window").and_then(Value::as_f64).unwrap_or(0.005) * a.rate as f64) as usize;
    let spans: Vec<(usize, usize)> = match m.get("at").and_then(Value::as_array) {
        Some(at) => at.iter().filter_map(Value::as_f64).map(|t| ((t * a.rate as f64) as usize).saturating_sub(win)).map(|s| (s, s + 2 * win)).collect(),
        None => vec![(0, a.mono.len())],
    };
    for (s, e) in spans {
        let v = compare::max_step(&a.mono, s, e);
        if v > limit {
            return Check::structure(
                "maxStep",
                false,
                format!("a step of {v:.3} at {:.3}–{:.3} s (<= {limit})", s as f64 / a.rate as f64, e as f64 / a.rate as f64),
            );
        }
    }
    Check::structure("maxStep", true, format!("no step above {limit}"))
}

struct Compared {
    checks: Vec<Check>,
    exact: bool,
    worst: Option<(f64, String)>,
}

/// Compare a checkpoint's render with its reference folder.
fn compare_with_ref(cp: &Checkpoint, r: &RenderOut, ref_dir: &Path, out_dir: &Path) -> Compared {
    let th = cp.thresholds;
    let mut checks = vec![];
    let (mut exact, mut worst): (bool, Option<(f64, String)>) = (true, None);
    for (f, img) in &r.sampled {
        let name = frame_file(*f);
        let Some((reference, ref_raw)) = read_ref_frame(ref_dir, *f) else {
            exact = false;
            checks.push(Check::pixels(name, false, "no reference frame"));
            continue;
        };
        // `png16` frames compare per channel at 16 bits, alpha included.
        let new16 = match (cp.render.format, r.hdr.get(f)) {
            (Format::Png16, Some(h)) => Some(png16(h)),
            _ => None,
        };
        let new8 = new16.as_ref().map_or_else(|| img.clone(), compare::to_rgba8);
        let m: Result<FrameMetrics, String> = match &new16 {
            Some(n16) => match read_ref_frame16(ref_dir, *f) {
                Some(r16) => compare::frame_metrics16(&r16, n16),
                None => Err("the reference is not a readable 16-bit PNG".to_string()),
            },
            None => compare::frame_metrics(&reference, &new8),
        };
        let m: FrameMetrics = match m {
            Ok(m) => m,
            Err(e) => {
                exact = false;
                checks.push(Check::pixels(name, false, e));
                continue;
            }
        };
        exact &= m.exact;
        if !m.exact && worst.as_ref().is_none_or(|(p, _)| m.psnr < *p) {
            worst = Some((m.psnr, format!("{} {name} PSNR {:.1} (>= {})", cp.name, m.psnr, th.psnr)));
        }
        let mut misses = th.misses(&m);
        if let (Format::F32, Some(h), Some(raw)) = (cp.render.format, r.hdr.get(f), ref_raw) {
            let d = h.data.iter().flatten().zip(&raw).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            if raw.len() != h.data.len() * 4 || d > 1.0 / 255.0 {
                misses.push(format!("f32 max diff {d:.5} (<= {:.5})", 1.0 / 255.0));
            }
        }
        if misses.is_empty() {
            checks.push(Check::pixels(name, true, if m.exact { "exact".to_string() } else { format!("PSNR {:.1}, SSIM {:.4}", m.psnr, m.ssim) }));
        } else {
            let pair = out_dir.join(format!("fail-{}.png", frame_file(*f)));
            // Reference | new | heat map.
            let _ = crate::triptych::write(&pair, &reference, &new8);
            checks.push(Check::pixels(name, false, format!("{} (reference | new | heat map: {})", misses.join(", "), pair.display())));
        }
    }
    match read_json(&ref_dir.join("signatures.json")) {
        Some(v) => {
            let ref_frames: Vec<i64> = v.get("frames").and_then(Value::as_array).into_iter().flatten().filter_map(Value::as_i64).collect();
            let sigs = v.get("signatures").and_then(sig_from_json).unwrap_or_default();
            let rep = compare::compare_signatures(&sigs, &r.signatures, th.signature);
            let ok = rep.problem.is_none() && ref_frames == r.frames;
            let detail = rep.problem.unwrap_or_else(|| format!("{} frames, worst cell diff {:.2}", r.frames.len(), rep.worst.map_or(0.0, |w| w.1)));
            checks.push(Check::pixels("signatures", ok, detail));
        }
        None => checks.push(Check::pixels("signatures", false, "no reference signatures")),
    }
    if let Some(a) = &r.audio {
        match read_json(&ref_dir.join("audio.json")) {
            Some(v) => {
                let rms: Vec<f64> = v.get("rmsDb").and_then(Value::as_array).into_iter().flatten().filter_map(Value::as_f64).collect();
                match compare::rms_mismatch(&rms, &a.rms_db, th.rms_db) {
                    None => checks.push(Check::pixels("audio rms", true, format!("{} windows within ±{} dB", rms.len(), th.rms_db))),
                    Some(m) => checks.push(Check::pixels("audio rms", false, m)),
                }
                if !a.freqs.is_empty() {
                    let tones: Vec<Option<usize>> =
                        v.get("tones").and_then(Value::as_array).into_iter().flatten().map(|t| t.as_u64().map(|x| x as usize)).collect();
                    let bad = tones.iter().zip(&a.tones).position(|(x, y)| x != y);
                    let ok = bad.is_none() && tones.len() == a.tones.len();
                    checks.push(Check::pixels(
                        "audio tones",
                        ok,
                        bad.map_or_else(|| format!("{} windows", tones.len()), |i| format!("window {i} ({:.2} s) differs", i as f64 * 0.01)),
                    ));
                }
            }
            None => checks.push(Check::pixels("audio", false, "no reference audio")),
        }
    }
    Compared { checks, exact, worst }
}

// ---------------------------------------------------------------- the runner

/// Finish the background jobs a headless session started (the CLI's `settle`): no frame loop
/// applies them between commands.
pub fn settle(b: &mut Backend) {
    if let Some(s) = b.session()
        && !s.tasks.is_empty()
    {
        s.wait_jobs();
        s.drain_events();
    }
}

/// Runs workflows; holds the registered hooks.
#[derive(Default)]
pub struct Runner {
    hooks: BTreeMap<String, Hook>,
    /// The `known-failures.json` rows of workflows.
    known: Vec<crate::known::Entry>,
    /// The session a run starts from (default [`crate::session::cpu_session`]).
    session: Option<SessionFn>,
    /// The AI slots hold the real models (the GPU tier's child): no stand-ins.
    real_ai: bool,
    /// Save the project at every checkpoint (`<checkpoint>.ecproj` and the resolved
    /// render spec `<checkpoint>.render.json` beside the checkpoint folders), for the dx12 run.
    save_projects: bool,
    /// The hook steps.
    step_hooks: BTreeMap<String, StepHook>,
}

/// Makes a run's session (its files under the given run folder).
pub type SessionFn = fn(&Path) -> Result<effectcraft_engine::Session, String>;

/// The `known-failures.json` row of workflow check `check` of `checkpoint`:
/// `{"package": "regress", "target": "workflow:<workflow>", "test": "<checkpoint> <check>",
/// "kind": "fails", …}`. Only `fails` rows apply (workflows are deterministic: nothing to rerun).
pub fn known_row<'a>(known: &'a [crate::known::Entry], workflow: &str, checkpoint: &str, check: &str) -> Option<&'a crate::known::Entry> {
    let target = format!("workflow:{workflow}");
    let test = format!("{checkpoint} {check}");
    known.iter().find(|e| e.kind == crate::known::Kind::Fails && e.package == "regress" && e.target == target && e.test == test)
}

/// The `fails` rows for workflow checks that matched nothing in this run, one
/// notice each (`unused row (remove or fix): …`). `all` is every workflow, `results` the ones that
/// ran. A row is unused when its workflow ran to the end and no check of that checkpoint has that
/// name, or when no such workflow exists; a workflow that wasn't run (another tier, or not chosen)
/// or stopped on an error says nothing about its rows.
pub fn unused_workflow_rows(known: &[crate::known::Entry], all: &[Workflow], results: &[WorkflowResult]) -> Vec<String> {
    let mut out = vec![];
    for e in known.iter().filter(|e| e.kind == crate::known::Kind::Fails && e.package == "regress") {
        let Some(name) = e.target.strip_prefix("workflow:") else { continue };
        let notice = || format!("unused row (remove or fix): regress {} {}", e.target, e.test);
        if !all.iter().any(|w| w.name == name) {
            out.push(notice());
            continue;
        }
        let Some(r) = results.iter().find(|r| r.name == name) else { continue };
        if r.skipped.is_some() || r.error.is_some() {
            continue;
        }
        let seen = r.checkpoints.iter().any(|c| c.checks.iter().any(|k| k.structure && format!("{} {}", c.name, k.name) == e.test));
        if !seen {
            out.push(notice());
        }
    }
    out
}

impl Runner {
    pub fn new() -> Runner {
        Runner::default()
    }

    /// The known failures (`known-failures.json`; only the workflow rows apply).
    pub fn set_known(&mut self, known: Vec<crate::known::Entry>) -> &mut Runner {
        self.known = known;
        self
    }

    /// [`unused_workflow_rows`] for this runner's rows.
    pub fn unused_rows(&self, all: &[Workflow], results: &[WorkflowResult]) -> Vec<String> {
        unused_workflow_rows(&self.known, all, results)
    }

    /// Start runs from `f` instead of the CPU tier's session.
    pub fn with_session(&mut self, f: SessionFn) -> &mut Runner {
        self.session = Some(f);
        self
    }

    /// Leave the AI slots as they are (the real models) instead of installing the
    /// stand-ins.
    pub fn real_ai(&mut self, on: bool) -> &mut Runner {
        self.real_ai = on;
        self
    }

    /// Save the project at every checkpoint (for the dx12 parity run).
    pub fn save_projects(&mut self, on: bool) -> &mut Runner {
        self.save_projects = on;
        self
    }

    /// Register a Rust check (`{"hook": name, "args": …}` in a checkpoint's `checks`).
    pub fn register(&mut self, name: &str, hook: Hook) -> &mut Runner {
        self.hooks.insert(name.into(), hook);
        self
    }

    /// Register a Rust step (`{"hook": name, "args": …}` in `steps`).
    pub fn register_step(&mut self, name: &str, hook: StepHook) -> &mut Runner {
        self.step_hooks.insert(name.into(), hook);
        self
    }

    /// Run `wf` in `dirs.tier` with its outputs in `dirs.out\<workflow>\`.
    pub fn run(&self, wf: &Workflow, dirs: &Dirs) -> WorkflowResult {
        let started = Instant::now();
        // `<out>\<workflow>\<sub>` for the GPU tier's runs.
        let dir = match &dirs.sub {
            Some(sub) => dirs.out.join(&wf.name).join(sub),
            None => dirs.out.join(&wf.name),
        };
        let mut res = WorkflowResult {
            name: wf.name.clone(),
            tier: dirs.tier.clone(),
            dir: dir.clone(),
            error: None,
            skipped: None,
            checkpoints: vec![],
            secs: 0.0,
            timings: vec![],
            record: Value::Null,
            missing_is_skip: dirs.missing_is_skip,
            notices: vec![],
            machine: None,
        };
        if !wf.tiers.contains(&dirs.tier) {
            res.skipped = Some(format!("not a {} workflow", dirs.tier));
            return res;
        }
        // What runs (and hashes) is the workflow as resolved for this tier.
        let resolved;
        let wf = if wf.tier == dirs.tier {
            wf
        } else {
            match wf.for_tier(&dirs.tier) {
                Ok(w) => {
                    resolved = w;
                    &resolved
                }
                Err(e) => {
                    res.error = Some(e);
                    return res;
                }
            }
        };
        if self.real_ai {
            let record = Recording::default();
            self.run_installed(wf, dirs, &dir, &record, &mut res);
            res.record = record.to_json();
        } else {
            let installed = standins::install(&wf.standins);
            self.run_installed(wf, dirs, &dir, &installed.record, &mut res);
            res.record = installed.record.to_json();
            drop(installed);
        }
        // Known failures are compared with what the bless recorded.
        if let Some(root) = &dirs.refs {
            let blessed: Vec<String> = read_json(&root.join(&wf.name).join("manifest.json"))
                .and_then(|m| m.get("knownFailures").and_then(Value::as_array).map(|a| a.iter().filter_map(|x| x.as_str().map(str::to_string)).collect()))
                .unwrap_or_default();
            res.notices = res.known_changes(&blessed);
        }
        res.secs = started.elapsed().as_secs_f64();
        res
    }

    fn run_installed(&self, wf: &Workflow, dirs: &Dirs, dir: &Path, record: &Recording, res: &mut WorkflowResult) {
        let _ = std::fs::remove_dir_all(dir);
        let work = dir.join("work");
        if let Err(e) = std::fs::create_dir_all(&work) {
            res.error = Some(format!("{}: {e}", work.display()));
            return;
        }
        let mut vars = Map::new();
        // `source`: the workspace root, for checked-in fixtures (`${run.source}/crates/…`).
        let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("..");
        vars.insert("run".into(), json!({"dir": dir.to_string_lossy(), "work": work.to_string_lossy(), "models": dir.join("models").to_string_lossy(), "source": source.to_string_lossy()}));
        // The included workflows' checkpoints (`$included`).
        vars.insert("included".into(), wf.included.clone());
        for m in &wf.media {
            let t = Instant::now();
            match media::generate(&m.generator, &m.params, &dirs.media) {
                Ok(md) => {
                    vars.insert(m.as_name.clone(), md.info);
                }
                Err(e) => {
                    res.error = Some(format!("media `{}`: {e}", m.as_name));
                    return;
                }
            }
            res.timings.push(Timing::whole(format!("media {}", m.as_name), t.elapsed().as_secs_f64() * 1000.0, 0));
        }
        let session = match self.session.unwrap_or(crate::session::cpu_session)(dir) {
            Ok(s) => s,
            Err(e) => {
                res.error = Some(e);
                return;
            }
        };
        let mut b = Backend::headless(session);
        let hashes: BTreeMap<String, String> = checkpoint_hashes(wf).into_iter().collect();
        for (i, step) in wf.steps.iter().enumerate() {
            let n = i + 1;
            vars.insert("standins".into(), record.to_json());
            match step {
                Step::Action(a) => {
                    if res.error.is_some() {
                        continue;
                    }
                    let t = Instant::now();
                    let label = match &a.action {
                        Action::Cmd(c) => c.clone(),
                        Action::Tool(t) => format!("tool {t}"),
                        Action::Hook(h) => format!("hook {h}"),
                    };
                    let r = subst(&a.params, &vars).and_then(|p| match &a.action {
                        Action::Cmd(id) => b.exec(id, with_run_output_dir(id, p, &work.join(format!("step-{n}")))).map_err(|e| e.to_string()),
                        Action::Tool(name) => tools::run(&mut b, name, &p)
                            .map(|r| match r {
                                Reply::Json(v) => v,
                                Reply::Image { info, .. } => info,
                            })
                            .map_err(|e| e.to_string()),
                        // A registered Rust step.
                        Action::Hook(name) => match self.step_hooks.get(name) {
                            Some(h) => h(&mut StepCtx { backend: &mut b, args: &p, dir }),
                            None => Err(format!("no hook step `{name}` is registered")),
                        },
                    });
                    settle(&mut b);
                    res.timings.push(Timing::whole(format!("step {n} {label}"), t.elapsed().as_secs_f64() * 1000.0, 0));
                    let value = match (r, &a.expect_error) {
                        (Ok(v), None) => v,
                        (Ok(_), Some(_)) => {
                            res.error = Some(format!("step {n} ({label}): expected an error, it succeeded"));
                            continue;
                        }
                        (Err(e), Some(sub)) if e.contains(sub.as_str()) => json!({"error": e}),
                        (Err(e), _) => {
                            res.error = Some(format!("step {n} ({label}): {e}"));
                            continue;
                        }
                    };
                    if let Some(name) = &a.as_name {
                        vars.insert(name.clone(), value);
                    }
                }
                Step::Checkpoint(cp) => {
                    let hash = hashes.get(&cp.name).cloned().unwrap_or_default();
                    if let Some(why) = &res.error {
                        res.checkpoints.push(CheckpointResult::not_reached(&cp.name, &hash, why));
                        continue;
                    }
                    let r = self.checkpoint(wf, cp, &hash, &mut b, &vars, dir, dirs, record);
                    // A checkpoint's frames are the ones it rendered, split into
                    // load and steady.
                    let rendered = r.render_time.map_or(r.frames, |t| t.rendered);
                    res.timings.push(Timing::render(cp.name.clone(), r.ms, rendered, r.render_time));
                    res.checkpoints.push(r);
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn checkpoint(
        &self,
        wf: &Workflow,
        cp: &Checkpoint,
        hash: &str,
        b: &mut Backend,
        vars: &Map<String, Value>,
        dir: &Path,
        dirs: &Dirs,
        record: &Recording,
    ) -> CheckpointResult {
        let t = Instant::now();
        let out_dir = dir.join(&cp.name);
        let mut res = CheckpointResult {
            name: cp.name.clone(),
            hash: hash.into(),
            outcome: Outcome::Pass,
            checks: vec![],
            exact: false,
            worst: None,
            frames: 0,
            ms: 0.0,
            now_passing: vec![],
            render_time: None,
        };
        let r = match render_checkpoint(b, &cp.render, vars) {
            Ok(r) => r,
            Err(e) => {
                res.checks.push(Check::structure("render", false, e));
                res.outcome = Outcome::Fail;
                return res;
            }
        };
        res.ms = t.elapsed().as_secs_f64() * 1000.0;
        res.frames = r.frames.len();
        res.render_time = Some(r.time);
        // Checks see what the stand-ins recorded during this render too (the
        // upscale stand-in runs while the checkpoint renders).
        let mut vars = vars.clone();
        vars.insert("standins".into(), record.to_json());
        let vars = &vars;
        if let Err(e) = std::fs::create_dir_all(&out_dir) {
            res.checks.push(Check::structure("outputs", false, e.to_string()));
        }
        res.checks.extend(structure_checks(&cp.checks, &r, vars, &self.hooks, b, record, &out_dir));
        // Structure checks listed as known failures.
        for c in res.checks.iter_mut().filter(|c| c.structure) {
            if let Some(e) = known_row(&self.known, &wf.name, &cp.name, &c.name) {
                if c.pass {
                    res.now_passing.push(format!("{} {}", cp.name, c.name));
                } else {
                    c.known = Some(e.reason.clone());
                }
            }
        }
        let (mut stale, mut unblessed) = (false, false);
        match &dirs.refs {
            None => {}
            Some(root) => {
                let ref_dir = root.join(&wf.name).join(&cp.name);
                match read_json(&ref_dir.join("checkpoint.json")) {
                    None => unblessed = true,
                    Some(v) => {
                        stale = v.get("hash").and_then(Value::as_str) != Some(hash);
                        let c = compare_with_ref(cp, &r, &ref_dir, &out_dir);
                        res.checks.extend(c.checks);
                        res.exact = c.exact;
                        res.worst = c.worst;
                    }
                }
            }
        }
        // GPU frames above 960×540 are stored as a downscale and four crops.
        if let Err(e) = write_outputs(&out_dir, cp, hash, &r, &res.checks, dirs.tier == "gpu") {
            res.checks.push(Check::structure("outputs", false, e));
        }
        if self.save_projects
            && let Err(e) = save_checkpoint_project(b, cp, vars, dir)
        {
            res.checks.push(Check::structure("saved project", false, e));
        }
        res.outcome = if !res.structure_ok() {
            Outcome::Fail
        } else if stale {
            Outcome::Stale
        } else if unblessed {
            Outcome::Unblessed
        } else if res.checks.iter().any(Check::fails) {
            Outcome::Fail
        } else {
            Outcome::Pass
        };
        res
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vars() -> Map<String, Value> {
        let mut m = Map::new();
        m.insert("imp".into(), json!({"items": [7, 8], "name": "abc"}));
        m.insert("run".into(), json!({"work": "C:/x"}));
        m
    }

    #[test]
    fn substitution_keeps_types_and_interpolates() {
        let v = subst(
            &json!({"item": "$imp.items.1", "n": "$imp.items.len", "path": "${run.work}/depth", "k": ["$imp.name.len"], "plain": "$", "lit": 3}),
            &vars(),
        )
        .unwrap();
        assert_eq!(v, json!({"item": 8, "n": 2, "path": "C:/x/depth", "k": [3], "plain": "$", "lit": 3}));
        // `$$` escapes a dollar: the rest is literal, so it reaches the command as `$…`.
        let v = subst(&json!({"price": "$$5", "name": "$$imp.name", "braces": "$${imp.name}", "list": ["$$"], "mixed": "a $$5"}), &vars()).unwrap();
        assert_eq!(v, json!({"price": "$5", "name": "$imp.name", "braces": "${imp.name}", "list": ["$"], "mixed": "a $$5"}));
        assert!(subst(&json!("$nope.x"), &vars()).unwrap_err().contains("nothing is named `nope`"));
        assert!(subst(&json!("$imp.items.5"), &vars()).is_err());
        assert!(subst(&json!("${run.work"), &vars()).is_err());
    }

    #[test]
    fn commands_that_take_an_output_dir_get_the_runs_folder() {
        let dir = Path::new("C:/run/work/step-3");
        let given = with_run_output_dir("contentFill.generate", json!({"layer": 1}), dir);
        assert_eq!(given["outputDir"], json!(dir.to_string_lossy()), "{given}");
        assert_eq!(given["layer"], json!(1));
        // The step's own folder wins; a command without the parameter is left alone.
        let own = with_run_output_dir("contentFill.generate", json!({"outputDir": "D:/mine"}), dir);
        assert_eq!(own["outputDir"], json!("D:/mine"));
        assert_eq!(with_run_output_dir("comp.new", json!({"name": "C"}), dir), json!({"name": "C"}));
        assert_eq!(with_run_output_dir("no.such.command", json!({}), dir), json!({}));
        assert_eq!(with_run_output_dir("contentFill.generate", Value::Null, dir), Value::Null);
    }

    #[test]
    fn canonical_json_sorts_keys() {
        let a: Value = serde_json::from_str(r##"{"b": 1, "a": {"y": [1, {"d": 2, "c": 3}], "x": null}}"##).unwrap();
        assert_eq!(canonical(&a), r##"{"a":{"x":null,"y":[1,{"c":3,"d":2}]},"b":1}"##);
    }

    const FIVE: &str = r##"{
      "steps": [
        {"cmd": "comp.new", "params": {"name": "C", "width": 64, "height": 36, "frameRate": 30, "duration": 0.2}, "as": "comp"},
        {"cmd": "layer.newSolid", "params": {"name": "Red", "color": "#ff0000"}, "as": "red"},
        {"checkpoint": "red", "render": {"frames": [0, 3]}, "checks": [{"size": [64, 36]}, {"frameCount": 6}]},
        {"cmd": "layer.newSolid", "params": {"name": "Blue", "color": "#0000ff", "width": 32, "height": 18}, "as": "blue"},
        {"cmd": "prop.set", "params": {"layer": "$blue.layer", "path": "transform/opacity", "value": 50}},
        {"tool": "get_comp", "params": {}, "as": "info"},
        {"checkpoint": "both", "render": {"frames": [2]}, "checks": [{"eq": ["$info.layers.len", 2], "name": "layers"}]}
      ]
    }"##;

    #[test]
    fn parse_rejects_bad_workflows() {
        assert!(Workflow::parse("ok", FIVE).is_ok());
        assert!(Workflow::parse("bad name", FIVE).is_err());
        assert!(Workflow::parse("x", r##"{"steps": [{"params": {}}]}"##).unwrap_err().contains("`cmd` or `tool`"));
        assert!(Workflow::parse("x", r##"{"steps": [{"checkpoint": "a"}, {"checkpoint": "a"}]}"##).unwrap_err().contains("twice"));
        assert!(Workflow::parse("x", r##"{"media": [{"as": "m", "generator": "nope"}], "steps": []}"##).unwrap_err().contains("unknown generator"));
        assert!(Workflow::parse("x", r##"{"steps": [{"checkpoint": "a", "thresholds": {"psrn": 1}}]}"##).is_err());
        // Review: a workflow without a checkpoint would check nothing and report PASS.
        assert!(Workflow::parse("x", r##"{"steps": [{"cmd": "comp.new", "params": {}}]}"##).unwrap_err().contains("no checkpoint"));
        let wf = Workflow::parse("ok", FIVE).unwrap();
        assert_eq!(wf.checkpoint_names(), ["red", "both"]);
    }

    #[test]
    fn editing_step_3_of_5_marks_only_later_checkpoints_stale() {
        let wf = Workflow::parse("five", FIVE).unwrap();
        let h0 = checkpoint_hashes(&wf);
        // The third action step (the blue solid, after the first checkpoint) changes colour.
        let edited = FIVE.replace("#0000ff", "#00ff00");
        let h1 = checkpoint_hashes(&Workflow::parse("five", &edited).unwrap());
        assert_eq!(h0[0], h1[0], "the checkpoint before the edit stays valid");
        assert_ne!(h0[1], h1[1], "the checkpoint after it is STALE");
        // Appending a step leaves both valid; key order and whitespace don't matter.
        let appended = FIVE.replace("\n      ]\n", ",\n        {\"cmd\": \"edit.undo\"}\n      ]\n");
        let h2 = checkpoint_hashes(&Workflow::parse("five", &appended).unwrap());
        assert_eq!(h0, h2);
        let reordered = FIVE.replace(r##"{"name": "Red", "color": "#ff0000"}"##, r##"{"color":"#ff0000","name":"Red"}"##);
        assert_eq!(checkpoint_hashes(&Workflow::parse("five", &reordered).unwrap()), h0);
        // A media change marks every checkpoint STALE.
        let media = FIVE.replacen("{\n", "{\"media\": [{\"as\": \"m\", \"generator\": \"bars_clip\"}],\n", 1);
        let h3 = checkpoint_hashes(&Workflow::parse("five", &media).unwrap());
        assert!(h3.iter().zip(&h0).all(|(a, b)| a.1 != b.1));
    }

    /// FIVE with GPU fields everywhere: workflow-level `tiers`, `requires`, `gpu`
    /// and `dx12`, a media override, a step override, a GPU-only step and a checkpoint override.
    fn five_with_gpu_fields() -> String {
        FIVE.replacen(
            "{\n",
            "{\"tiers\": [\"cpu\", \"gpu\"], \"requires\": {\"gpu\": [\"compact-fp16\"]}, \"gpu\": {\"ai\": {\"model\": \"rife4.25\"}}, \"dx12\": true,\n\"media\": [{\"as\": \"m\", \"generator\": \"bars_clip\", \"gpu\": {\"seconds\": 1}}],\n",
            1,
        )
        .replace(r##""color": "#0000ff", "width": 32, "height": 18}, "as": "blue"}"##, r##""color": "#0000ff", "width": 32, "height": 18}, "as": "blue", "gpu": {"color": "#00ff00"}}"##)
        .replace(
            r##"{"tool": "get_comp", "params": {}, "as": "info"},"##,
            r##"{"cmd": "layer.newSolid", "params": {"name": "GPU only", "color": "#ffffff"}, "tiers": ["gpu"]},
        {"tool": "get_comp", "params": {}, "as": "info"},"##,
        )
        .replace(r##"{"checkpoint": "red", "render": {"frames": [0, 3]},"##, r##"{"checkpoint": "red", "gpu": {"render": {"frames": [0]}}, "render": {"frames": [0, 3]},"##)
    }

    /// Adding a `gpu` override and a GPU-only step (and every other GPU field) to
    /// a blessed CPU workflow leaves every CPU checkpoint valid; the GPU tier resolves them in.
    #[test]
    fn gpu_fields_leave_cpu_checkpoints_valid() {
        let with_media = FIVE.replacen("{\n", "{\"media\": [{\"as\": \"m\", \"generator\": \"bars_clip\"}],\n", 1);
        let blessed = checkpoint_hashes(&Workflow::parse("five", &with_media).unwrap());
        let text = five_with_gpu_fields();
        let wf = Workflow::parse("five", &text).unwrap();
        assert_eq!(wf.tier, "cpu");
        assert_eq!(checkpoint_hashes(&wf), blessed, "a GPU-only field moved a CPU checkpoint");
        assert_eq!((wf.requires.clone(), wf.dx12, wf.gpu_refs.as_str()), (vec!["compact-fp16".to_string()], true, "gpu"));
        // The CPU tier runs the steps as written: no GPU-only step, the blue solid stays blue.
        let cpu_steps: Vec<&Value> = wf.raw["steps"].as_array().unwrap().iter().collect();
        assert_eq!(cpu_steps.len(), 7);
        assert!(cpu_steps.iter().all(|s| s.get("gpu").is_none() && s.get("tiers").is_none()));
        // The GPU tier: its own media, colour, step, frames and thresholds; every hash moves.
        let gpu = wf.for_tier("gpu").unwrap();
        assert_eq!(gpu.media[0].params["seconds"], 1);
        assert_eq!(wf.media[0].params.get("seconds"), None);
        let steps = gpu.raw["steps"].as_array().unwrap();
        assert_eq!(steps.len(), 8);
        assert_eq!(steps[3]["params"]["color"], "#00ff00");
        assert_eq!(steps[3]["params"]["width"], 32, "the override merges over the params");
        let Step::Checkpoint(red) = &gpu.steps[2] else { panic!("{:?}", gpu.steps[2]) };
        assert_eq!((red.render.frames.clone(), red.thresholds), (vec![0], compare::Thresholds::gpu()));
        let gh = checkpoint_hashes(&gpu);
        assert!(gh.iter().zip(&blessed).all(|(a, b)| a.0 == b.0 && a.1 != b.1), "{gh:?}");
        // A GPU-only checkpoint, a bad tier name and a bad override fail at load.
        assert!(Workflow::parse("x", &text.replace("[\"cpu\", \"gpu\"]", "[\"cpu\", \"gpus\"]")).unwrap_err().contains("tiers are cpu and gpu"));
        assert!(Workflow::parse("x", &text.replace(r##""gpu": {"color": "#00ff00"}"##, r##""gpu": 3"##)).unwrap_err().contains("gpu: an object"));
        assert!(Workflow::parse("x", &text.replace("\"dx12\": true", "\"dx12\": 1")).unwrap_err().contains("dx12"));
    }

    #[test]
    fn a_drawing_library_upgrade_marks_every_checkpoint_stale() {
        let wf = Workflow::parse("five", FIVE).unwrap();
        // The blessed version leaves today's hashes alone (nothing re-blesses); another one moves all.
        assert_eq!(checkpoint_hashes_for(&wf, media::DRAWING_LIB_BASELINE), checkpoint_hashes(&wf));
        let upgraded = checkpoint_hashes_for(&wf, "99.0.0");
        assert!(upgraded.iter().zip(checkpoint_hashes(&wf)).all(|(a, b)| a.1 != b.1));
    }

    #[test]
    fn a_tones_span_past_the_rendered_audio_fails() {
        // 3.2 s of audio at 1 kHz, all tone 0.
        let audio = AudioOut { rate: 1000, mono: vec![0.0; 3200], rms_db: vec![], freqs: vec![440.0], tones: vec![Some(0); 320], max_step: 0.0 };
        let r = RenderOut {
            frames: vec![],
            signatures: vec![],
            barcodes: vec![],
            sampled: BTreeMap::new(),
            hdr: BTreeMap::new(),
            size: (0, 0),
            audio: Some(audio),
            time: RenderTime::default(),
        };
        let c = tones_check(&json!({"expect": [[0.0, 3.2, 0]]}), &r);
        assert!(c.pass, "{}", c.detail);
        let c = tones_check(&json!({"expect": [[0.0, 4.0, 0]]}), &r);
        assert!(!c.pass);
        assert_eq!(c.detail, "span ends at 4.0 s, audio ends at 3.2 s");
    }

    #[test]
    fn a_failing_step_stops_the_workflow_unless_the_error_is_expected() {
        let text = r##"{"steps": [
          {"cmd": "comp.new", "params": {"name": "C", "width": 32, "height": 18, "frameRate": 30, "duration": 0.1}},
          {"cmd": "no.such.command", "params": {}, "expect_error": true, "as": "e"},
          {"checkpoint": "a", "render": {"frames": [0]}, "checks": [{"eq": [{"x": 1}, {"x": 1}]}]},
          {"cmd": "no.such.command", "params": {}},
          {"checkpoint": "b"}
        ]}"##;
        let wf = Workflow::parse("errs", text).unwrap();
        let r = Runner::new().run(&wf, &Dirs::scratch("errs"));
        assert_eq!(r.checkpoints[0].outcome, Outcome::Pass, "{:?}", r.checkpoints[0]);
        assert!(r.error.as_deref().is_some_and(|e| e.starts_with("step 4 (no.such.command)")), "{:?}", r.error);
        assert_eq!(r.checkpoints[1].outcome, Outcome::Fail);
        assert_eq!(r.outcome(), Outcome::Fail);
        assert!(!r.structure_failures().is_empty());
        // An expected error that doesn't come fails the step.
        let text = r##"{"steps": [{"cmd": "comp.new", "params": {}, "expect_error": true}, {"checkpoint": "a"}]}"##;
        let r = Runner::new().run(&Workflow::parse("noerr", text).unwrap(), &Dirs::scratch("noerr"));
        assert!(r.error.as_deref().is_some_and(|e| e.contains("expected an error")));
    }

    /// The lossy `export` checkpoint of `animation-pipeline` forgives an encoder change (a PSNR
    /// floor of 38 like its `movie` check, a proportionate changed-pixel fraction) but not a real
    /// adjacent-frame duplicate (review: signature 4, not 6).
    #[test]
    fn the_lossy_export_checkpoint_forgives_the_encoder_but_not_a_duplicated_frame() {
        let all = load_dir(&workflows_dir()).unwrap();
        let wf = all.iter().find(|w| w.name == "animation-pipeline").unwrap();
        let th = |name: &str| wf.steps.iter().find_map(|s| if let Step::Checkpoint(c) = s { (c.name == name).then_some(c.thresholds) } else { None }).unwrap();
        let export = th("export");
        assert_eq!(export.psnr, 38.0, "the semantic `movie` check's floor");
        assert_eq!(th("retime"), Thresholds::cpu(), "only the lossy checkpoint is loosened");
        let m = |psnr, ssim, changed, quarter| FrameMetrics { exact: false, psnr, ssim, changed, quarter, max_diff: 0.0 };
        // What the encoder gives today (measured against the comp), and a plausible other encoder.
        for (psnr, ssim, changed, quarter) in [(43.2, 0.9966, 0.016, 0.87), (39.5, 0.985, 0.04, 1.6)] {
            assert!(export.misses(&m(psnr, ssim, changed, quarter)).is_empty(), "{psnr} dB");
        }
        assert!(!Thresholds::cpu().misses(&m(39.5, 0.985, 0.04, 1.6)).is_empty(), "the default thresholds would fail an encoder bump");
        // A real adjacent-frame duplicate, from the blessed signatures: the in-betweens of the
        // 24 -> 60 fps retime are near-duplicates, so the pixel checks can't see it.
        let path = crate::refs::Store::locate().map(|s| s.refs("cpu").join("animation-pipeline").join("export").join("signatures.json"));
        let Some(v) = path.as_ref().ok().and_then(|p| read_json(p)) else {
            eprintln!("SKIP the duplicate half: no blessed animation-pipeline export signatures ({path:?})");
            return;
        };
        let reference = v.get("signatures").and_then(sig_from_json).unwrap();
        assert_eq!(reference.len(), 120);
        let duplicate = |i: usize| {
            let mut new = reference.clone();
            new[i + 1] = reference[i].clone();
            new
        };
        // Frame 63 repeating frame 62: cells up to 5.8 levels apart, caught by 4 but not by 6.
        let rep = compare::compare_signatures(&reference, &duplicate(62), export.signature);
        assert_eq!(rep.problem.as_deref(), Some("frame 63 repeats frame 62 (a duplicated frame)"));
        assert!(compare::compare_signatures(&reference, &duplicate(62), 6.0).problem.is_none(), "the old threshold let it through");
        // Only a duplicate that changes the picture can be seen: where the next frame is
        // already within the threshold of this one (a held drawing), duplicating it is a no-op.
        let visible: Vec<usize> = (0..reference.len() - 1).filter(|&i| compare::signature_diff(&reference[i], &reference[i + 1]) > export.signature).collect();
        assert!(visible.len() >= 60, "the blessed export changes between only {} of 119 frame pairs", visible.len());
        let missed: Vec<usize> =
            visible.iter().copied().filter(|&i| compare::compare_signatures(&reference, &duplicate(i), export.signature).problem.is_none()).collect();
        assert!(missed.is_empty(), "a visible one-frame duplicate is missed at positions {missed:?} of {}", visible.len());
        assert!(compare::compare_signatures(&reference, &reference, export.signature).problem.is_none());
    }

    /// The fixture an includer includes: two action steps before `solid`, one
    /// more before `after`.
    const INCLUDED: &str = r##"{
      "media": [{"as": "bars", "generator": "bars_clip", "params": {"seconds": 0.5}}],
      "standins": {"words": [{"text": "hi", "start": 0.1, "end": 0.3}]},
      "steps": [
        {"cmd": "comp.new", "params": {"name": "Inc", "width": 32, "height": 18, "frameRate": 30, "duration": 0.2}, "as": "comp"},
        {"cmd": "layer.newSolid", "params": {"name": "Red", "color": "#ff0000"}, "as": "red"},
        {"checkpoint": "solid", "render": {"comp": "$comp.comp", "frames": [1]}},
        {"cmd": "layer.newSolid", "params": {"name": "Blue", "color": "#0000ff"}, "as": "blue"},
        {"checkpoint": "after", "render": {"comp": "$comp.comp", "frames": [0]}}
      ]
    }"##;

    const INCLUDER: &str = r##"{
      "steps": [
        {"include": "inc-base", "until": "after"},
        {"tool": "get_comp", "params": {"comp": "$comp.comp"}, "as": "info"},
        {"tool": "get_layer", "params": {"comp": "$comp.comp", "layer": "$red.layer", "depth": 0}, "as": "redLayer"},
        {"checkpoint": "both", "render": {"comp": "$comp.comp", "frames": [0]}, "checks": [
          {"eq": ["$info.layers.len", 2], "name": "both included solids"},
          {"eq": ["$redLayer.name", "Red"], "name": "the included step's binding"},
          {"eq": ["$included.0.checkpoint", "inc-base/solid"], "name": "the included checkpoint's render"},
          {"eq": ["$included.len", 1], "name": "nothing from `after` on"}
        ]}
      ]
    }"##;

    fn fixtures(base: String) -> impl Fn(&str) -> Option<String> {
        move |n: &str| match n {
            "inc-base" => Some(base.clone()),
            "inc-loop" => Some(r##"{"steps": [{"include": "inc-loop"}, {"checkpoint": "x"}]}"##.to_string()),
            _ => None,
        }
    }

    /// `include` runs the other workflow's steps up to `until` in the same session
    /// with the same bindings, brings its media and stand-ins, and hashes them: editing the
    /// included workflow's first step marks the includer STALE.
    #[test]
    fn include_runs_the_steps_and_hashes_them() {
        let wf = Workflow::parse_with("includer", INCLUDER, &fixtures(INCLUDED.to_string())).unwrap();
        // Expanded: the two steps before `solid`, the one before `after`, then the includer's own
        // three.
        let steps = wf.raw["steps"].as_array().unwrap();
        assert_eq!(steps.len(), 6, "{steps:?}");
        assert_eq!(steps[0]["cmd"], "comp.new");
        assert_eq!(wf.media.len(), 1, "the included media");
        assert_eq!(wf.standins.words.len(), 1, "the included stand-ins");
        assert_eq!(wf.included.as_array().map(Vec::len), Some(1));
        let r = Runner::new().run(&wf, &Dirs::scratch("include"));
        assert!(r.error.is_none(), "{:?}", r.error);
        assert_eq!(r.checkpoints.len(), 1, "only the includer's checkpoints run");
        assert!(r.checkpoints[0].structure_ok(), "{:?}", r.checkpoints[0].checks);
        // An edit to the included workflow moves the includer's hash; one after `until` doesn't.
        let h0 = checkpoint_hashes(&wf);
        let edited = INCLUDED.replace("\"Inc\"", "\"Inc2\"");
        let h1 = checkpoint_hashes(&Workflow::parse_with("includer", INCLUDER, &fixtures(edited)).unwrap());
        assert_ne!(h0, h1, "an edit to the included workflow marks the includer STALE");
        let later = INCLUDED.replace(r##""frames": [0]}}"##, r##""frames": [0, 1]}}"##);
        let h2 = checkpoint_hashes(&Workflow::parse_with("includer", INCLUDER, &fixtures(later)).unwrap());
        assert_eq!(h0, h2, "the `until` checkpoint itself isn't part of the includer");
        // Errors: unknown workflow, unknown checkpoint, a cycle, stray keys, other stand-ins.
        let bad = |text: &str| Workflow::parse_with("includer", text, &fixtures(INCLUDED.to_string())).unwrap_err();
        assert!(bad(&INCLUDER.replace("inc-base", "nope")).contains("no workflow `nope`"));
        assert!(bad(&INCLUDER.replace("\"until\": \"after\"", "\"until\": \"later\"")).contains("no checkpoint `later`"));
        assert!(bad(r##"{"steps": [{"include": "inc-loop"}, {"checkpoint": "y"}]}"##).contains("cycle"));
        assert!(bad(&INCLUDER.replace("\"until\": \"after\"", "\"until\": \"after\", \"as\": \"x\"")).contains("not `as`"));
        assert!(bad(&INCLUDER.replacen("{\n", "{\"standins\": {\"words\": []},\n", 1)).contains("other stand-ins"));
        assert!(bad(&INCLUDER.replacen("{\n", "{\"included\": [],\n", 1)).contains("filled in"));
    }

    fn set_marker(cx: &mut StepCtx<'_>) -> Result<Value, String> {
        let n = cx.args.get("n").and_then(Value::as_i64).ok_or("args.n")?;
        Ok(json!({"twice": n * 2, "dir": cx.dir.is_dir()}))
    }

    /// A hook step runs the registered Rust step with its substituted `args` and
    /// binds its result; an unregistered one fails the step.
    #[test]
    fn hook_steps_run_registered_rust_steps() {
        let text = r##"{"steps": [
          {"cmd": "comp.new", "params": {"name": "H", "width": 32, "height": 18, "frameRate": 30, "duration": 0.1}, "as": "comp"},
          {"hook": "set_marker", "args": {"n": "$comp.comp"}, "as": "m"},
          {"checkpoint": "a", "checks": [{"eq": ["$m.dir", true], "name": "the run folder"}]}
        ]}"##;
        let wf = Workflow::parse("hooks", text).unwrap();
        let Step::Action(a) = &wf.steps[1] else { panic!("{:?}", wf.steps[1]) };
        assert_eq!(a.action, Action::Hook("set_marker".into()));
        let mut runner = Runner::new();
        runner.register_step("set_marker", set_marker);
        let r = runner.run(&wf, &Dirs::scratch("hooks"));
        assert!(r.error.is_none() && r.checkpoints[0].structure_ok(), "{r:?}");
        let r = Runner::new().run(&wf, &Dirs::scratch("hooks-missing"));
        assert!(r.error.as_deref().is_some_and(|e| e.contains("no hook step `set_marker`")), "{:?}", r.error);
        assert!(Workflow::parse("x", r##"{"steps": [{"hook": "h", "cmd": "comp.new"}, {"checkpoint": "a"}]}"##).is_err());
    }

    /// W6's GPU tier prompts with a box around the whole character (a click on the
    /// shirt makes SAM 2.1 cut the torso only); the CPU tier's steps carry no box.
    #[test]
    fn w6_gpu_pick_box_covers_the_whole_character_and_the_cpu_tier_has_none() {
        let all = load_dir(&workflows_dir()).unwrap();
        let wf = all.iter().find(|w| w.name == "cutout-and-fill").unwrap();
        let pick = |w: &Workflow| {
            w.steps
                .iter()
                .find_map(|s| match s {
                    Step::Action(a) if a.action == Action::Cmd("cutout.pick".into()) => Some(a.params.clone()),
                    _ => None,
                })
                .unwrap()
        };
        assert!(pick(&wf.for_tier("cpu").unwrap()).get("box").is_none(), "the CPU tier's pick stays a single click");
        let gpu = wf.for_tier("gpu").unwrap();
        let p = pick(&gpu);
        let b: Vec<f64> = p["box"].as_array().expect("a box on the GPU tier's pick").iter().map(|v| v.as_f64().unwrap()).collect();
        assert_eq!(b.len(), 4, "{p}");
        let m = gpu.media.iter().find(|m| m.as_name == "animation").unwrap();
        let animation = media::AnimationTwos::from_params(&m.params).unwrap();
        assert_eq!((animation.width, animation.height), (960, 540));
        let pm = animation.draw(0).unwrap();
        let (mut lo, mut hi) = ([u32::MAX; 2], [0u32; 2]);
        for (i, px) in pm.pixels().iter().enumerate() {
            let c = [f32::from(px.red()) / 255.0, f32::from(px.green()) / 255.0, f32::from(px.blue()) / 255.0, f32::from(px.alpha()) / 255.0];
            if standins::palette_plane(&c) == Some(true) {
                let (x, y) = (i as u32 % pm.width(), i as u32 / pm.width());
                lo = [lo[0].min(x), lo[1].min(y)];
                hi = [hi[0].max(x), hi[1].max(y)];
            }
        }
        eprintln!("character on frame 0: {lo:?}..{hi:?}");
        assert!(lo[0] < hi[0] && lo[1] < hi[1], "the character was found on frame 0");
        assert!(
            b[0] <= f64::from(lo[0]) && b[1] <= f64::from(lo[1]) && b[2] >= f64::from(hi[0]) + 1.0 && b[3] >= f64::from(hi[1]) + 1.0,
            "box {b:?} must contain the character {lo:?}..{hi:?}"
        );
        // A prompt, not the whole frame; the point stays, inside the box.
        assert!((b[2] - b[0]) * (b[3] - b[1]) < 0.25 * 960.0 * 540.0, "{b:?}");
        let pt = p["point"].as_array().unwrap();
        assert!(pt[0].as_f64().unwrap() >= b[0] && pt[0].as_f64().unwrap() <= b[2]);
    }
}
