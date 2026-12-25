//! `audio.detectBeats` (Layer ▸ Audio ▸ Detect Beats and the Edit timeline's clip
//! menu): the tempo of the selected clips' own sound, and comp
//! / sequence markers on its beats and downbeats, in one undo step. The analysis is
//! `effectcraft_effects::beat_grid` over the audio feature cache (keyed by the file, as Jolt and
//! React to read it), the markers `effectcraft_cuts::beats`; this file holds the spec, the
//! parsing, the background job and the edit.

use effectcraft_cuts::beats::{self, Every, Kind};
use effectcraft_cuts::cuts::{Source, sources};
use effectcraft_effects::audio_feat::{self, FeatKey, Layout};
use effectcraft_effects::beat_grid::{self, Grid, Opts};
use effectcraft_project::{ItemId, LayerId};
use effectcraft_render::FootageSource;
use effectcraft_time::Tick;
use serde_json::{Value, json};

use super::{CommandSpec, b_p, bad, f_p, has_layers, layers_p, str_p};
use crate::jobs::Apply;
use crate::{EngineError, Result, Session, cmd};

pub const DETECT_BEATS: &str = "audio.detectBeats";

fn every_p(p: &Value) -> Result<Every> {
    Ok(match p.get("every") {
        None | Some(Value::Null) => Every::Beats(1),
        Some(Value::String(s)) if s == "bar" => Every::Bar,
        Some(v) => match v.as_u64().or_else(|| v.as_str().and_then(|s| s.parse().ok())) {
            Some(n @ (1 | 2 | 4)) => Every::Beats(n as u32),
            _ => return Err(bad(DETECT_BEATS, format!("every: 1, 2, 4 or \"bar\", not {v}"))),
        },
    })
}

fn kind_p(p: &Value) -> Result<Kind> {
    Ok(match str_p(p, "kind").unwrap_or("both") {
        "beats" => Kind::Beats,
        "downbeats" => Kind::Downbeats,
        "both" => Kind::Both,
        x => return Err(bad(DETECT_BEATS, format!("kind: beats|downbeats|both, not `{x}`"))),
    })
}

fn opts_p(p: &Value) -> Result<Opts> {
    let d = Opts::default();
    let bpm = |k: &str, def: f64| match f_p(p, k) {
        None => Ok(def),
        Some(v) if (20.0..=400.0).contains(&v) => Ok(v),
        Some(v) => Err(bad(DETECT_BEATS, format!("{k}: 20 to 400 bpm, not {v}"))),
    };
    let (min_bpm, max_bpm) = (bpm("minBpm", d.min_bpm)?, bpm("maxBpm", d.max_bpm)?);
    if min_bpm * 1.5 > max_bpm {
        return Err(bad(DETECT_BEATS, format!("maxBpm ({max_bpm}) must be at least 1.5 × minBpm ({min_bpm})")));
    }
    let beats_per_bar = match p.get("beatsPerBar") {
        None | Some(Value::Null) => d.beats_per_bar,
        Some(v) => v.as_u64().filter(|n| (1..=16).contains(n)).ok_or_else(|| bad(DETECT_BEATS, format!("beatsPerBar: 1 to 16, not {v}")))? as u32,
    };
    Ok(Opts { min_bpm, max_bpm, beats_per_bar })
}

/// The clips of the selection (or `layer` / `clip` / `layers`) whose own sound is analysed:
/// unlocked footage clips with sound, playing forwards, without Time Remap.
fn targets(s: &Session, p: &Value) -> Result<(ItemId, Vec<Source>)> {
    let mut p = p.clone();
    if let (Some(c), None) = (p.get("clip").cloned(), p.get("layer")) {
        p["layer"] = c;
    }
    let (cid, ids) = layers_p(s, &p)?;
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    if ids.is_empty() {
        return Err(bad(DETECT_BEATS, "select a clip with sound"));
    }
    let srcs: Vec<Source> =
        sources(&s.project, comp, &ids).into_iter().filter(|x| comp.layer(x.layer).is_some_and(|l| l.props.get("timeRemap").is_none())).collect();
    if srcs.is_empty() {
        return Err(bad(DETECT_BEATS, "select a clip with sound (footage, unlocked, without Time Remap)"));
    }
    Ok((cid, srcs))
}

/// The beat grid of `src`'s sound over the media seconds it plays (`Some(None)`: no beat found).
/// `progress(fraction)` returns false to stop; `None`: stopped, or the sound couldn't be read.
fn analyse(footage: &dyn FootageSource, src: &Source, o: &Opts, progress: &dyn Fn(f64) -> bool) -> Option<Option<Grid>> {
    let key = FeatKey { file: effectcraft_render::audio_feat_host::file_key(&src.footage.path), track: src.track, layout: Layout::default() };
    let fetch = |first: i64, frames: usize| {
        // The middle of the first sample, so the source's floor lands on it (as the effect host's fetch).
        let t = Tick::from_seconds_f64((first as f64 + 0.5) / f64::from(audio_feat::RATE));
        footage.audio_track(src.item, &src.footage, src.track, t, frames, audio_feat::RATE)
    };
    let env = beat_grid::envelope(audio_feat::cache(), &key, [src.span.0, src.span.1], &fetch, progress)?;
    Some(beat_grid::detect(&env, o))
}

/// `audio.detectBeats`: analyse in the background, then write the markers in one undo step.
fn detect_beats(s: &mut Session, p: &Value) -> Result<Value> {
    let (cid, srcs) = targets(s, p)?;
    let (every, kind, o) = (every_p(p)?, kind_p(p)?, opts_p(p)?);
    let replace = b_p(p, "replace").unwrap_or(true);
    let wait = b_p(p, "wait").unwrap_or(false);
    let footage = s.footage.clone();
    let label = match srcs.as_slice() {
        [one] => format!("Detect Beats: {}", s.project.comp(cid).and_then(|c| c.layer(one.layer)).map_or("clip", |l| l.name.as_str())),
        _ => format!("Detect Beats: {} clips", srcs.len()),
    };
    s.spawn_task("beats", label, wait, move |ctl| {
        let total = srcs.len() as u64 * 1000;
        let mut grids: Vec<(LayerId, Grid)> = vec![];
        for (i, src) in srcs.iter().enumerate() {
            let done = i as u64 * 1000;
            match analyse(footage.as_ref(), src, &o, &|f| ctl.progress(done + (f.clamp(0.0, 1.0) * 1000.0) as u64, total)) {
                Some(Some(g)) => grids.push((src.layer, g)),
                Some(None) => {}
                None if ctl.cancelled() => return Err(crate::render_queue::CANCELLED.to_string()),
                None => return Err(format!("couldn't read the sound of {}", src.footage.path)),
            }
        }
        if grids.is_empty() {
            return Err("found no steady beat in the clip's sound".to_string());
        }
        let apply: Apply = Box::new(move |s: &mut Session| apply(s, cid, &grids, every, kind, replace));
        Ok(apply)
    })
}

fn apply(s: &mut Session, cid: ItemId, grids: &[(LayerId, Grid)], every: Every, kind: Kind, replace: bool) -> Result<Value> {
    let (added, removed) = s.edit("Detect Beats", None, |proj, _| {
        let comp = proj.comp_mut(cid).ok_or(EngineError::NoComp)?;
        // All the clips' spans cleared first, then all their markers put.
        let clips: Vec<_> =
            grids.iter().filter_map(|(lid, g)| comp.layer(*lid).map(|l| ((l.in_point, l.out_point), beats::markers(g, comp, l, every, kind)))).collect();
        Ok(beats::put_all(&mut comp.markers, clips, replace))
    })?;
    let clips: Vec<Value> = grids
        .iter()
        .map(|(lid, g)| {
            let downbeats = (0..g.beats.len()).filter(|i| g.is_downbeat(*i)).count();
            json!({"layer": lid.0, "bpm": g.bpm, "beats": g.beats.len(), "downbeats": downbeats, "steady": g.steady})
        })
        .collect();
    let bpm = grids.first().map_or(0.0, |(_, g)| g.bpm);
    Ok(json!({
        "bpm": bpm,
        "clips": clips,
        "added": added,
        "removed": removed,
        "toast": format!("{:.1} bpm: {added} beat marker{}", bpm, if added == 1 { "" } else { "s" }),
    }))
}

/// A clip with sound is selected (the greyed row says why not).
fn has_sound_clip(s: &Session) -> std::result::Result<(), String> {
    has_layers(s)?;
    let comp = s.active_comp().ok_or("no composition")?;
    if sources(&s.project, comp, &s.state.selected_layers).is_empty() { Err("select a clip with sound".into()) } else { Ok(()) }
}

pub fn specs() -> Vec<CommandSpec> {
    vec![cmd!(
        "audio.detectBeats",
        "Detect Beats",
        [],
        None,
        "{layer? | clip? | layers? (default: the selection), every?: 1|2|4|\"bar\" (1), kind?: beats|downbeats|both (both), replace?: bool (true: a re-run replaces its own markers in the clips), beatsPerBar? (4), minBpm? (60), maxBpm? (200), wait?: bool} — finds the tempo of the clips' own sound and puts comp / sequence markers on the beats (\"Beat 3.2\") and downbeats (\"Bar 3\", another colour), in one undo step; the reply carries the bpm",
        has_sound_clip,
        detect_beats
    )]
}
