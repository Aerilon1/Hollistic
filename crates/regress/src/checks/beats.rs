//! `{"hook": "beat_markers", "args": {result: "$x" (an `audio.detectBeats`
//! reply), markers: "$y" (a `markers.list` result), truth: "$bed.truth" (a `beat_bed`'s beats and
//! downbeats, source seconds), bpm: "$bed.bpm", offset?: 0 (the comp time the clip starts), fps,
//! name?}}`: Detect Beats on a `beat_bed` (W-beats, `beat-markers.json`): the reply's bpm within
//! 0.5 %, one marker within a frame of every truth beat and none elsewhere, and at least 90 % of
//! the truth's downbeats marked as downbeats (`Bar <n>`). No pixels.

use serde_json::Value;

use super::fail;
use crate::workflow::{Check, HookCtx};

fn nums(v: Option<&Value>) -> Vec<f64> {
    v.and_then(Value::as_array).into_iter().flatten().filter_map(Value::as_f64).collect()
}

/// `(comp time, comment)` of every marker of a `markers.list` result.
fn marks(v: &Value) -> Vec<(f64, String)> {
    v.as_array()
        .into_iter()
        .flatten()
        .filter_map(|m| Some((m.get("time")?.as_f64()?, m.get("comment").and_then(Value::as_str).unwrap_or_default().to_string())))
        .collect()
}

pub fn beat_markers(cx: &mut HookCtx<'_>) -> Vec<Check> {
    const NAME: &str = "beat_markers";
    let name = cx.args.get("name").and_then(Value::as_str).unwrap_or(NAME).to_string();
    let (Some(result), Some(markers), Some(truth)) = (cx.args.get("result"), cx.args.get("markers"), cx.args.get("truth")) else {
        return fail(&name, "args.result (an audio.detectBeats reply), args.markers (a markers.list result) and args.truth");
    };
    let (Some(want_bpm), Some(fps)) = (cx.args.get("bpm").and_then(Value::as_f64), cx.args.get("fps").and_then(Value::as_f64).filter(|f| *f > 0.0)) else {
        return fail(&name, "args.bpm and args.fps");
    };
    let offset = cx.args.get("offset").and_then(Value::as_f64).unwrap_or(0.0);
    let frame = 1.0 / fps;
    let mut out = vec![];
    let got_bpm = result.get("bpm").and_then(Value::as_f64).unwrap_or(f64::NAN);
    let err = (got_bpm - want_bpm).abs() / want_bpm;
    out.push(Check::structure(format!("{name}: bpm"), err < 0.005, format!("{got_bpm:.3} bpm for {want_bpm} ({:.3} %, ≤ 0.5 %)", err * 100.0)));
    let ms = marks(markers);
    let beats: Vec<f64> = nums(truth.get("beats")).into_iter().map(|t| t + offset).collect();
    let near = |t: f64, m: &(f64, String)| (m.0 - t).abs() <= frame + 1e-6;
    let worst = beats.iter().map(|t| ms.iter().map(|m| (m.0 - t).abs()).fold(f64::INFINITY, f64::min)).fold(0.0f64, f64::max);
    let extra = ms.iter().filter(|m| !beats.iter().any(|t| near(*t, m))).count();
    out.push(Check::structure(
        format!("{name}: beats"),
        worst <= frame + 1e-6 && extra == 0 && ms.len() == beats.len(),
        format!(
            "{} markers for {} beats, the farthest {:.1} ms from its beat (≤ one frame, {:.1} ms), {extra} on no beat",
            ms.len(),
            beats.len(),
            worst * 1000.0,
            frame * 1000.0
        ),
    ));
    let downs: Vec<f64> = nums(truth.get("downbeats")).into_iter().map(|t| t + offset).collect();
    let right = downs.iter().filter(|t| ms.iter().any(|m| near(**t, m) && m.1.starts_with("Bar "))).count();
    let share = right as f64 / downs.len().max(1) as f64;
    out.push(Check::structure(
        format!("{name}: downbeats"),
        !downs.is_empty() && share >= 0.9,
        format!("{right} of {} downbeats marked as downbeats (≥ 90 %)", downs.len()),
    ));
    out
}
