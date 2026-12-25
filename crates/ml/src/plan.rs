//! What a request will load, for admission: a job runs nested inside a paused long
//! job ([`crate::engine::Job::checkpoint`]) only when it has a [`Plan`] and the plan's `need` fits
//! beside the paused job's models.
//!
//! Plans exist for the frame commands that run as `viewer` or `export` work: `interp`, `upscale`,
//! `restore`, `depth`, `segment`, `detect`. and `flow`, the cutout commands
//! (`cutoutEmbed`, `cutoutDecode`, `cutoutPropagate`), `matteRefine`, `separate` (Best's `htdemucs` only), `enhance` and
//! `inpaint` (the nesting of those is intended: `aibridge/src/cutout.rs`; the exact set is pinned
//! by `exactly_these_commands_have_a_plan`). Everything else has none and never nests. The models
//! are picked by the modules' own `choose` helpers (the export installed in the precision asked
//! for, else the other). A request those helpers refuse (an unknown model, a missing file) plans
//! nothing to load: it fails at once without loading anything.
//!
//! Approximations: `interp` with a dynamic scale plans its scale-1 variant (the scale depends on
//! the frames, which aren't read here).
//!
//! A plan carries the request's size [`Bucket`], and its `need` counts the job's
//! measured activation peak ([`Engine::planned_need`]); the engine makes room for it before every
//! planned job, not only nested ones (`engine::residency`).

use effectcraft_ml_protocol::{Command, DEFAULT_DETECT_MODEL, DEFAULT_INTERP_MODEL, DEFAULT_SEGMENT_MODEL, DEFAULT_UPSCALE_MODEL, INTERP_MODELS};

use crate::engine::{Engine, JobError};
use crate::memory::{self, Bucket};
use crate::vision::{detect, interp, restore, segment, upscale};

/// The registry ids a request will load and the video memory those not loaded yet are expected
/// to take ([`Engine::expected_cost`]). plus the job's measured peak at its
/// `bucket` ([`Engine::planned_need`]).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Plan {
    pub models: Vec<String>,
    pub need: u64,
    /// The request's frame-size bucket.
    pub bucket: Bucket,
}

/// The frame-size bucket of `cmd` (`One` for commands without a frame size).
pub fn bucket(cmd: &Command) -> Bucket {
    let size = match cmd {
        Command::Interp(p) => Some((p.width, p.height)),
        Command::Upscale(p) => Some((p.width, p.height)),
        Command::Restore(p) => Some((p.width, p.height)),
        Command::Segment(p) => Some((p.width, p.height)),
        Command::Detect(p) => Some((p.width, p.height)),
        Command::Cuts(p) => Some((p.width, p.height)),
        Command::Dedup(p) => Some((p.width, p.height)),
        Command::Flow(p) => Some((p.width, p.height)),
        // SAM 2.1 always runs at 1024².
        Command::CutoutEmbed(_) | Command::CutoutDecode(_) => Some((1024, 1024)),
        Command::CutoutPropagate(_) => Some((1024, 1024)),
        // The matting network at the frame's size (a tile above 1080p).
        Command::MatteRefine(p) => Some(crate::vision::matting::run_size(p.width, p.height)),
        _ => None,
    };
    size.map_or(Bucket::One, |(w, h)| Bucket::of(w, h))
}

/// How many smaller retry levels `cmd` has after running out of video memory
/// (`upscale`, and `restore`: 1024, 512 and 256 px tiles; everything else none, so it fails with the advice as
/// before). The engine runs a command at the level its cost table recorded and, on `oom`, once
/// more one level smaller ([`Engine::run_levels`]).
///
/// `recognise` and `transcribe`: Whisper's batch halves per level (8 → 4 → 2), level
/// 3 is the sequential window loop ([`crate::speech::whisper::rounds::batch_at`]).
pub fn levels(cmd: &Command) -> u8 {
    match cmd {
        Command::Upscale(_) => upscale::LEVELS,
        // `restore` takes `upscale`'s tiles (Restormer at 1080p).
        Command::Restore(_) => upscale::LEVELS,
        Command::Recognise(_) | Command::Transcribe(_) => crate::speech::whisper::rounds::LEVELS,
        _ => 0,
    }
}

/// The retry levels `cmd` has on a card under 12 GiB only
/// ([`crate::profile::MemoryProfile::low_end_levels`]; the engine asks only there):
/// - `enhance` with Sidon: 1 (96 → 48 s chunks, [`crate::audio::sidon::chunk_at`]);
/// - everything else 0. No `interp` level: on the 2080 Ti GPU turn RIFE needed about 1 GB at 1080p
///   and 3.6 GB at 4K (already at scale 0.5), and GMFSS ran out in its synthesis graph (5 GB
///   tensors at 1080p), which a flow at scale 0.5 doesn't shrink.
pub fn low_end_levels(cmd: &Command) -> u8 {
    match cmd {
        Command::Enhance(p) if crate::audio::enhance::engine_of(p).is_ok_and(|e| e == "sidon") => crate::audio::sidon::LEVELS,
        _ => 0,
    }
}

/// The retry levels of a speech command, which has no [`Plan`] (it never nests):
/// kept under its Whisper model's id and bucket `One` (the batch peaks have buckets of their own).
pub fn speech_levels(cmd: &Command) -> Option<Levels> {
    let (Command::Recognise(p) | Command::Transcribe(p)) = cmd else { return None };
    let v = crate::speech::whisper::variant(p.model.as_deref()).ok()?;
    Some(Levels { cmd: cmd.name(), count: levels(cmd), key: v.model_id.to_string(), bucket: Bucket::One })
}

/// What retry `level` of command `name` means, for the log and the Memory section
/// (`"512 px tiles"`).
pub fn level_label(name: &str, level: u8) -> String {
    match (name, upscale::tile_for(level)) {
        ("upscale" | "restore", Some(tile)) => format!("{tile} px tiles"), // And `restore`
        ("upscale" | "restore", None) => "whole frames".to_string(),
        ("enhance", _) => format!("{} s chunks", crate::audio::sidon::chunk_at(level) / crate::audio::sidon::IN_RATE as usize),
        ("recognise" | "transcribe", _) => match crate::speech::whisper::rounds::batch_at(memory::BATCHES[0], level) {
            1 => "one window at a time".to_string(),
            n => format!("{n} windows at a time"),
        },
        _ => format!("level {level}"),
    }
}

/// [`level_label`] for the job whose models' [`crate::costs::job_key`] is `key`:
/// `upscale` and `restore` name the tiles each of its models really runs in at `level`
/// ([`upscale::tile_of`], [`restore::tile_of`]: SCUNet's level 1 is 256 px tiles, not 1024);
/// models whose tiles differ are each named (`"1024 px tiles (dehalo-fp16), 256 px tiles
/// (scunet-fp32)"`). Other commands, and a key naming no known method, keep [`level_label`].
pub fn job_level_label(name: &str, key: &str, level: u8) -> String {
    let tiles = job_tiles(name, key, level);
    let text = |t: Option<usize>| t.map_or_else(|| "whole frames".to_string(), |t| format!("{t} px tiles"));
    match tiles.as_slice() {
        [] => level_label(name, level),
        [(_, t), rest @ ..] if rest.iter().all(|(_, r)| r == t) => text(*t),
        _ => tiles.iter().map(|(id, t)| format!("{} ({id})", text(*t))).collect::<Vec<_>>().join(", "),
    }
}

/// The tiles (none: whole frames) each known model of `upscale` / `restore` job
/// `key` runs in at `level` (empty: another command, or no known method).
fn job_tiles<'a>(name: &str, key: &'a str, level: u8) -> Vec<(&'a str, Option<usize>)> {
    let tile_of = |id: &str| -> Option<Option<usize>> {
        let method = id.strip_suffix("-fp16").or_else(|| id.strip_suffix("-fp32")).unwrap_or(id);
        match name {
            "upscale" => upscale::method(method).map(|m| upscale::tile_of(level, m)),
            "restore" => restore::method(method).map(|m| restore::tile_of(level, m)),
            _ => None,
        }
    };
    key.split('+').filter_map(|id| tile_of(id).map(|t| (id, t))).collect()
}

/// The level job `key` of `name` starts at when the memory profile starts
/// its command at `profile` (a level of the plain [`upscale::tile_for`]: 1 = 1024 px tiles on an
/// 8-12 GB card such as the 2080 Ti). A method that starts in tiles counts its levels from its own
/// cap (4xBHI's level 0 is 1024 px, its level 1 512 px), so the profile's level would start it
/// one size smaller than the card needs: the job's first level whose tiles are all no larger than
/// the profile's, and the last level with those same tiles (a small card's 256 px start keeps no
/// retry at the same size). `profile` itself for whole frames, other commands and unknown models.
pub fn job_start_level(name: &str, key: &str, profile: u8) -> u8 {
    let Some(limit) = upscale::tile_for(profile) else { return profile };
    let tiles = |level: u8| -> Vec<Option<usize>> { job_tiles(name, key, level).into_iter().map(|(_, t)| t).collect() };
    let fits = |level: u8| {
        let t = tiles(level);
        !t.is_empty() && t.iter().all(|t| t.is_some_and(|t| t <= limit))
    };
    let Some(first) = (0..=upscale::LEVELS).find(|l| fits(*l)) else { return profile };
    let same = tiles(first);
    (first..=upscale::LEVELS).take_while(|l| tiles(*l) == same).last().unwrap_or(first)
}

/// What a job's retry level is kept under: its command, how many levels it has,
/// its models' [`crate::costs::job_key`] and its size bucket.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Levels {
    pub cmd: &'static str,
    pub count: u8,
    pub key: String,
    pub bucket: Bucket,
}

impl Levels {
    /// The levels of `cmd` as planned by `plan` (`None`: it has none, or loads no model).
    pub fn of(cmd: &Command, plan: &Plan) -> Option<Levels> {
        Levels::with_count(cmd, plan, levels(cmd))
    }

    /// [`Levels::of`] with `count` levels (the low-end ones included).
    pub fn with_count(cmd: &Command, plan: &Plan, count: u8) -> Option<Levels> {
        if count == 0 || plan.models.is_empty() {
            return None;
        }
        Some(Levels { cmd: cmd.name(), count, key: crate::costs::job_key(&plan.models), bucket: plan.bucket })
    }
}

/// `name`, or `default` when absent or blank.
fn named<'a>(name: Option<&'a str>, default: &'a str) -> &'a str {
    name.map(str::trim).filter(|m| !m.is_empty()).unwrap_or(default)
}

/// The models `cmd` will load (see the module docs); `None` for commands that never nest.
pub fn plan(engine: &Engine, cmd: &Command) -> Option<Plan> {
    let ids: Result<Vec<String>, JobError> = match cmd {
        Command::Interp(p) => {
            let method = named(p.model.as_deref(), DEFAULT_INTERP_MODEL);
            if !INTERP_MODELS.contains(&method) {
                Ok(vec![])
            } else {
                let method = interp::available_method(engine, method);
                let (scale, half) = interp::requested(p, || 1.0);
                interp::choose(engine, method, scale, half, p.ensemble).map(|c| vec![c.id])
            }
        }
        Command::Upscale(p) => match upscale::method(named(p.model.as_deref(), DEFAULT_UPSCALE_MODEL)) {
            Some(m) => upscale::choose(engine, m.name, p.half).map(|id| vec![id]),
            None => Ok(vec![]),
        },
        Command::Restore(p) => {
            let methods: Option<Vec<&restore::Method>> = p.models.iter().map(|n| restore::method(n.trim())).collect();
            match methods {
                Some(ms) => ms.into_iter().map(|m| restore::choose(engine, m, p.half)).collect(),
                None => Ok(vec![]),
            }
        }
        Command::Segment(p) => match segment::family(named(p.model.as_deref(), DEFAULT_SEGMENT_MODEL)) {
            Some(f) => segment::choose(engine, f.name, p.half, "matte model").map(|id| vec![id]),
            None => Ok(vec![]),
        },
        // `flow` has no model any more (GMFSS union's flow graph is gone).
        Command::Flow(_) => Ok(vec![]),
        Command::Detect(p) => {
            let name = named(p.model.as_deref(), DEFAULT_DETECT_MODEL);
            if detect::known(name) { segment::choose(engine, name, p.half, "detection model").map(|id| vec![id]) } else { Ok(vec![]) }
        }
        // Remove Background: the encoder, or the decoder.
        Command::CutoutEmbed(p) => {
            Ok(crate::vision::cutout::known(p.model.as_deref()).map(|m| vec![crate::vision::cutout::graph_ids(m).0]).unwrap_or_default())
        }
        Command::CutoutDecode(p) => {
            Ok(crate::vision::cutout::known(p.model.as_deref()).map(|m| vec![crate::vision::cutout::graph_ids(m).1]).unwrap_or_default())
        }
        // propagation: the decoder and the memory graphs (the encoder only for
        // frames without an embedding; a pass nests like the other commands with a plan).
        Command::CutoutPropagate(p) => Ok(crate::vision::cutout::known(p.model.as_deref())
            .map(|m| {
                let (menc, matt) = crate::vision::cutout_prop::memory_ids(m);
                vec![crate::vision::cutout::graph_ids(m).1, menc, matt]
            })
            .unwrap_or_default()),
        // The matting network (its cost rows).
        Command::MatteRefine(p) => Ok(crate::vision::matting::known(p.model.as_deref()).map(|m| vec![m.to_string()]).unwrap_or_default()),
        // Voice Isolation Best: the separation network (and,
        // ClearVoice's denoiser for `best`; DFN3's graphs before) get room and a cost-table peak; Fast (`dfn3`) stays unplanned as before.
        // A request that will run Fast instead (no room for the network) gets Fast's
        // footing: no plan, so admission doesn't unload the DFN3 graphs each chunk reloads.
        Command::Separate(p) if p.model == "htdemucs" && crate::audio::separate_best::falls_back(engine, p.mode.as_deref() == Some("best")) => {
            return None;
        }
        Command::Separate(p) if p.model == "htdemucs" => Ok(crate::audio::separate_best::planned(&engine.registry, p.mode.as_deref() == Some("best"))),
        // Speech enhancement: the networks of its engine (first job: its measured dip).
        Command::Enhance(p) => Ok(crate::audio::enhance::planned(&engine.registry, p)),
        // Kokoro's English voice (Dub to English): its weights and a line's activations.
        Command::Synthesise(_) => Ok(vec![crate::tts::kokoro::MODEL_ID.to_string()]),
        _ => return None,
    };
    let mut models = ids.unwrap_or_default();
    models.dedup();
    // The measured peak at the request's size counts too.
    let bucket = bucket(cmd);
    let need = engine.planned_need(&models, bucket);
    // The separation network's first job: its measured dip, not its file's estimate.
    let need = match cmd {
        Command::Separate(p) if p.model == "htdemucs" => {
            crate::audio::separate_best::first_need(engine, &models, bucket, p.mode.as_deref() == Some("best"), need)
        }
        Command::Enhance(_) => crate::audio::enhance::first_need(engine, &models, bucket, need),
        // Until a measured peak: the first guess, unless the voice is loaded already.
        Command::Synthesise(_) if !engine.peak_measured(&models, bucket) && !engine.loaded().iter().any(|m| models.contains(m)) => {
            need.max(crate::tts::kokoro::FIRST_NEED)
        }
        _ => need,
    };
    Some(Plan { models, need, bucket })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;
    use crate::models::ModelSpec;
    use crate::testutil::{engine, spec, temp};
    use effectcraft_ml_protocol::Message;
    use std::sync::Arc;

    fn cmd(line: &str) -> Command {
        match Message::parse(line) {
            Ok(Message::Request(r)) => r.command,
            other => panic!("{other:?}"),
        }
    }

    /// The exact set of commands with a plan (the docs of this module and of
    /// `engine/preempt.rs` list them; a new one must be added here and there).
    #[test]
    fn exactly_these_commands_have_a_plan() {
        const PLANNED: &[&str] = &[
            "interp",
            "upscale",
            "restore",
            "depth",
            "segment",
            "detect",
            "flow",
            "separate",
            "enhance",
            "inpaint",
            "cutoutEmbed",
            "cutoutDecode",
            "cutoutPropagate",
            "matteRefine",
            "synthesise",
        ];
        let (e, _) = engine(Config::default(), vec![]);
        for name in Command::NAMES {
            let model = if *name == "separate" { "htdemucs" } else { "m" };
            let line = serde_json::json!({"id": 3, "cmd": name, "model": model, "frames": [], "masks": [], "keep": false, "reference": "r.wav", "inputs": "a.wav", "audio": "a.wav", "segments": [], "spans": [], "text": "t", "output": "o.wav", "width": 1, "height": 1, "t": 0.5, "out": "o.bin", "input": "i.bin", "count": 1}).to_string();
            assert_eq!(plan(&e, &cmd(&line)).is_some(), PLANNED.contains(name), "{name}");
        }
        // Voice Isolation Fast (`dfn3`) stays unplanned: only Best nests.
        let fast = serde_json::json!({"id": 3, "cmd": "separate", "model": "dfn3", "input": "a.wav", "output": "o.wav"}).to_string();
        assert!(plan(&e, &cmd(&fast)).is_none());
    }

    /// An `upscale` request plans the export it would load (the installed precision); a loaded
    /// model adds no `need`; commands that never nest have no plan.
    #[test]
    fn plans_name_the_models_a_command_loads() {
        let dir = temp("plan");
        let content = b"compact export";
        let installed = spec("compact-fp32", content);
        std::fs::create_dir_all(dir.join("t")).unwrap();
        std::fs::write(dir.join(&installed.file), content).unwrap();
        let big = ModelSpec { size: 2_000_000_000, ..spec("compact-fp16", b"") };
        let (e, _) = engine(Config { models_dir: Some(dir.clone()), ..Config::default() }, vec![installed, big]);
        // fp16 asked for, only fp32 installed: the fp32 export.
        let up = cmd(r#"{"id":1,"cmd":"upscale","input":"f.bin","width":4,"height":4,"out":"o.bin","half":true}"#);
        let p = plan(&e, &up).expect("upscale has a plan");
        assert_eq!(p.models, ["compact-fp32"]);
        assert!(p.need > 0, "{p:?}");
        assert_eq!(p.need, e.expected_cost("compact-fp32"));
        e.insert_model("compact-fp32", Arc::new(()), 1);
        assert_eq!(plan(&e, &up), Some(Plan { models: vec!["compact-fp32".into()], need: 0, bucket: Bucket::P720 }));
        // Unknown model: nothing to load (it fails at once).
        assert_eq!(
            plan(&e, &cmd(r#"{"id":2,"cmd":"upscale","input":"f.bin","width":4,"height":4,"out":"o.bin","model":"nope"}"#)),
            Some(Plan { bucket: Bucket::P720, ..Plan::default() })
        );
        assert_eq!(plan(&e, &cmd(r#"{"id":3,"cmd":"recognise","audio":"a.wav"}"#)), None);
        assert_eq!(plan(&e, &cmd(r#"{"id":4,"cmd":"transcribe","audio":"a.wav"}"#)), None);
        assert_eq!(plan(&e, &cmd(r#"{"id":5,"cmd":"cuts","input":"f.bin","width":4,"height":4,"count":2}"#)), None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Only `upscale` has retry levels (three tile sizes; and
    /// `restore`); its levels are kept under its export and size bucket; a plan without models has
    /// none.
    #[test]
    fn upscale_has_three_retry_levels_and_others_none() {
        let up = cmd(r#"{"id":1,"cmd":"upscale","input":"f.bin","width":3840,"height":2160,"out":"o.bin"}"#);
        assert_eq!(levels(&up), 3);
        let cuts = r#"{"id":4,"cmd":"cuts","input":"f.bin","width":4,"height":4,"count":1}"#;
        assert_eq!(levels(&cmd(cuts)), 0, "{cuts}");
        let p = Plan { models: vec!["compact-fp16".into()], need: 0, bucket: Bucket::P2160 };
        assert_eq!(Levels::of(&up, &p), Some(Levels { cmd: "upscale", count: 3, key: "compact-fp16".into(), bucket: Bucket::P2160 }));
        assert_eq!(Levels::of(&up, &Plan::default()), None);
        assert_eq!(level_label("upscale", 0), "whole frames");
        assert_eq!(level_label("upscale", 1), "1024 px tiles");
        assert_eq!(level_label("upscale", 2), "512 px tiles");
        assert_eq!(level_label("upscale", 3), "256 px tiles");
        // `restore` has `upscale`'s tiles too.
        let re = cmd(r#"{"id":5,"cmd":"restore","model":"restormer_defocus","input":"f.bin","width":1920,"height":1080,"out":"o.bin"}"#);
        assert_eq!(levels(&re), 3);
        assert_eq!(level_label("restore", 1), "1024 px tiles");
        assert_eq!(level_label("restore", 0), "whole frames");
    }

    /// regression: SCUNet / Restormer start in 512 px tiles and retry in 256 px
    /// ones, but the retry's log line and the Memory report said "1024 px tiles" (the label was
    /// per command, not per model). The job's label names its models' real tiles; uncapped models
    /// keep today's text; a chain whose tiles differ names each.
    #[test]
    fn a_capped_methods_retry_names_its_real_tiles() {
        assert_eq!(job_level_label("restore", "scunet-fp32", 1), "256 px tiles");
        assert_eq!(job_level_label("restore", "restormer_defocus-fp16", 1), "256 px tiles");
        assert_eq!(job_level_label("restore", "scunet-fp32", 0), "512 px tiles");
        assert_eq!(job_level_label("restore", "scunet-fp32", 3), "256 px tiles");
        for level in 0..=3 {
            assert_eq!(job_level_label("restore", "dehalo-fp16", level), level_label("restore", level), "level {level}");
            assert_eq!(job_level_label("upscale", "compact-fp16", level), level_label("upscale", level), "level {level}");
        }
        assert_eq!(
            job_level_label("restore", &crate::costs::job_key(&["scunet-fp32".into(), "dehalo-fp16".into()]), 1),
            "1024 px tiles (dehalo-fp16), 256 px tiles (scunet-fp32)"
        );
        // 4xBHI starts in 1024 px tiles (its whole 1080p frame fills the card).
        assert_eq!(job_level_label("upscale", "bhi_realplksr-fp16", 0), "1024 px tiles");
        assert_eq!(job_level_label("upscale", "bhi_realplksr-fp16", 1), "512 px tiles");
        assert_eq!(job_level_label("upscale", "bhi_realplksr-fp16", 3), "256 px tiles");
        assert_eq!(job_level_label("restore", "nope-fp16", 1), "1024 px tiles", "an unknown model: the command's label");
        assert_eq!(job_level_label("recognise", "whisper-small", 1), level_label("recognise", 1));
    }

    /// Speech has three levels (the batch halves, then one window at a time), kept
    /// under its Whisper model; other commands have no speech levels.
    #[test]
    fn speech_has_three_batch_levels() {
        let rec = cmd(r#"{"id":1,"cmd":"recognise","audio":"a.wav","model":"small"}"#);
        assert_eq!(levels(&rec), 3);
        assert_eq!(levels(&cmd(r#"{"id":2,"cmd":"transcribe","audio":"a.wav"}"#)), 3);
        assert_eq!(speech_levels(&rec), Some(Levels { cmd: "recognise", count: 3, key: "whisper-small".into(), bucket: Bucket::One }));
        assert_eq!(speech_levels(&cmd(r#"{"id":3,"cmd":"recognise","audio":"a.wav","model":"nope"}"#)), None);
        assert_eq!(speech_levels(&cmd(r#"{"id":4,"cmd":"cuts","input":"f.bin","width":4,"height":4,"count":2}"#)), None);
        assert_eq!(level_label("recognise", 0), "8 windows at a time");
        assert_eq!(level_label("recognise", 1), "4 windows at a time");
        assert_eq!(level_label("transcribe", 2), "2 windows at a time");
        assert_eq!(level_label("recognise", 3), "one window at a time");
    }

    /// Voice Isolation Best plans the separation network the registry has (2326,
    /// ClearVoice's denoiser too for `best`; DFN3's graphs before) under bucket `One`; Fast (`dfn3`) keeps no plan.
    #[test]
    fn best_separation_plans_its_network() {
        let (e, _) = engine(Config::default(), vec![spec("htdemucs-vocals", b"net"), spec("clearvoice-se", b"se")]);
        let best = cmd(r#"{"id":1,"cmd":"separate","input":"a.wav","output":"v.wav","model":"htdemucs","mode":"best"}"#);
        let p = plan(&e, &best).expect("a plan");
        assert_eq!((p.models.as_slice(), p.bucket), (["htdemucs-vocals".to_string(), "clearvoice-se".to_string()].as_slice(), Bucket::One));
        // The first job's guess (the file's estimate is far below it).
        assert!(e.expected_cost("htdemucs-vocals") + e.expected_cost("clearvoice-se") < crate::audio::separate_best::FIRST_NEED_BEST);
        assert_eq!(p.need, crate::audio::separate_best::FIRST_NEED_BEST);
        let stem = cmd(r#"{"id":2,"cmd":"separate","input":"a.wav","output":"v.wav","model":"htdemucs"}"#);
        assert_eq!(plan(&e, &stem).map(|p| p.models), Some(vec!["htdemucs-vocals".to_string()]));
        // Voice Isolation Music: the network alone, no DFN3 graph.
        let music = cmd(r#"{"id":4,"cmd":"separate","input":"a.wav","output":"v.wav","model":"htdemucs","mode":"music"}"#);
        assert_eq!(plan(&e, &music).map(|p| p.models), Some(vec!["htdemucs-vocals".to_string()]));
        assert_eq!(plan(&e, &cmd(r#"{"id":3,"cmd":"separate","input":"a.wav","output":"v.wav","model":"dfn3"}"#)), None);
    }

    /// regression: the first Voice Isolation Best job was planned from the
    /// export's file (~0.9 GB, ~2.5 GB with DFN3) while it dips the free video memory by 6-7 GB,
    /// so it was admitted beside idle models it didn't fit next to. Until the cost table has a
    /// peak it plans the measured first guess; once it has one, the measurement decides.
    #[test]
    fn the_first_separation_job_plans_its_measured_dip_not_its_file() {
        use crate::audio::separate_best::{FIRST_NEED, FIRST_NEED_BEST};
        let (e, _) = engine(Config::default(), vec![spec("htdemucs-vocals", b"net"), spec("clearvoice-se", b"se")]);
        let stem = cmd(r#"{"id":1,"cmd":"separate","input":"a.wav","output":"v.wav","model":"htdemucs"}"#);
        let best = cmd(r#"{"id":2,"cmd":"separate","input":"a.wav","output":"v.wav","model":"htdemucs","mode":"best"}"#);
        assert_eq!(plan(&e, &stem).map(|p| p.need), Some(FIRST_NEED));
        assert_eq!(plan(&e, &best).map(|p| p.need), Some(FIRST_NEED_BEST));
        // A measured peak replaces the guess (smaller or larger).
        let models = vec!["htdemucs-vocals".to_string()];
        e.note_peak_for_tests(&models, Bucket::One, 2 * 1_000_000_000);
        assert_eq!(plan(&e, &stem).map(|p| p.need), Some(e.expected_cost("htdemucs-vocals") + 2_000_000_000));
        assert_eq!(plan(&e, &best).map(|p| p.need), Some(FIRST_NEED_BEST), "Best's own key is still unmeasured");
        e.note_peak_for_tests(&["htdemucs-vocals".to_string(), "clearvoice-se".to_string()], Bucket::One, 9 * 1_000_000_000);
        assert!(plan(&e, &best).is_some_and(|p| p.need > 9_000_000_000));
        // Without the export's row nothing is guessed (the job fails at once with its hint).
        let (e, _) = engine(Config::default(), vec![spec("dfn3-enc", b"enc")]);
        assert_eq!(plan(&e, &stem).map(|p| p.need), Some(0));
    }
}
