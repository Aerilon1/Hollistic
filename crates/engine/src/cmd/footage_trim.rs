//! The Footage panel as a trim window. Frame-accurate navigation (`footage.step`,
//! `footage.go`), `footage.close`, and File ▸ Import ▸ Import and Trim... (`file.importAndTrim`),
//! which imports and then asks the frontend to open the imported video in the Footage panel, one
//! clip after another. Settings ▸ Import ▸ Open the trim window after importing video makes every
//! `file.import` ask the same ([`import_then_trim`]).
//!
//! The marks themselves are `footage.setIn` / `setOut` / `clearInOut` (`footage_marks.rs`).

use effectcraft_project::ItemId;
use effectcraft_time::FrameRate;
use serde_json::{Value, json};

use super::{CommandSpec, always, b_p, bad, str_p};
use crate::{Event, Result, Session, cmd};

fn has_panel(s: &Session) -> std::result::Result<(), String> {
    if s.state.footage_panel.is_some() { Ok(()) } else { Err("open footage in the Footage panel first".into()) }
}

/// What the panel's footage is timed by: (frame rate, its last frame (`None` for stills, solids),
/// Start Timecode in frames).
fn timing(s: &Session, item: ItemId) -> (FrameRate, Option<i64>, i64) {
    effectcraft_sequence_edit::footage_marks::footage_timing(&s.project, item)
        .unwrap_or_else(|| (s.active_comp().map(|c| c.frame_rate).unwrap_or(FrameRate::FPS_30), None, 0))
}

/// Move the panel to source frame `frame` (clamped to the footage), answering `{frame, time}`.
fn goto(s: &mut Session, frame: i64) -> Result<Value> {
    s.execute("footage.setTime", json!({"frame": frame}))?;
    let v = s.state.footage_panel.clone().ok_or_else(|| bad("footage.setTime", "the Footage panel shows no footage"))?;
    let (fr, ..) = timing(s, v.item);
    Ok(json!({"frame": fr.frame_at(v.time), "time": v.time.seconds()}))
}

/// `footage.step {frames}`: the panel's time `frames` frames later (earlier when negative).
fn step(s: &mut Session, p: &Value) -> Result<Value> {
    const C: &str = "footage.step";
    let frames = p.get("frames").and_then(Value::as_i64).ok_or_else(|| bad(C, "missing `frames`"))?;
    let v = s.state.footage_panel.clone().ok_or_else(|| bad(C, "the Footage panel shows no footage"))?;
    let (fr, ..) = timing(s, v.item);
    goto(s, fr.frame_at(v.time).saturating_add(frames))
}

/// `footage.go {to | timecode}`: `start`, `end`, `in` (the In mark's frame) or `out` (the Out mark's
/// last frame), or a timecode at the footage's rate (Start Timecode applies; `+12` / `-12` move
/// relative to the current frame).
fn go(s: &mut Session, p: &Value) -> Result<Value> {
    const C: &str = "footage.go";
    let v = s.state.footage_panel.clone().ok_or_else(|| bad(C, "the Footage panel shows no footage"))?;
    let (fr, last, start) = timing(s, v.item);
    let now = fr.frame_at(v.time);
    let frame = match (str_p(p, "timecode"), str_p(p, "to")) {
        (Some(tc), _) => effectcraft_time::parse_timecode(tc, fr, false, now.saturating_add(start)).map_err(|e| bad(C, e.to_string()))?.saturating_sub(start),
        (None, Some("start")) => 0,
        (None, Some("end")) => last.unwrap_or(0),
        (None, Some("in")) => v.in_point.map_or(0, |t| fr.frame_at(t)),
        // The Out point is where the range ends: its last frame is the one before.
        (None, Some("out")) => v.out_point.map_or(last.unwrap_or(0), |t| (fr.frame_at(t) - 1).max(v.in_point.map_or(0, |i| fr.frame_at(i)))),
        _ => return Err(bad(C, "to: start|end|in|out, or a timecode")),
    };
    goto(s, frame)
}

/// `footage.close`: the Footage panel shows no footage (its marks stay with the item).
fn close(s: &mut Session, _: &Value) -> Result<Value> {
    s.state.footage_panel = None;
    Ok(Value::Null)
}

/// Ask the frontend to open the footage of an import result (`{job}` of a background import, else
/// `{items}`) in the Footage panel, one after another; `always` ignores the Settings threshold.
fn offer(s: &mut Session, r: &Value, always: bool) {
    s.events.push(Event::Frontend { command: "file.importAndTrim".into(), params: json!({"job": r.get("job"), "items": r.get("items"), "always": always}) });
}

/// `file.import`, then (Settings ▸ Import ▸ Open the trim window after importing video) the offer
/// to trim what arrived. Files that are also added to a comp (`addToComp`, `newComp`, `newSequence`) aren't offered.
pub(super) fn import_then_trim(s: &mut Session, p: &Value) -> Result<Value> {
    let r = super::file::import_cmd(s, p)?;
    if s.prefs.import.open_trim_window != "off"
        && !b_p(p, "addToComp").unwrap_or(false)
        && !b_p(p, "newComp").unwrap_or(false)
        && !b_p(p, "newSequence").unwrap_or(false)
    {
        offer(s, &r, false);
    }
    Ok(r)
}

/// `file.importAndTrim`: File ▸ Import ▸ Import and Trim... — `file.import`, whatever Settings say,
/// then the trim window for each video or image sequence that arrived.
fn import_and_trim(s: &mut Session, p: &Value) -> Result<Value> {
    let r = super::file::import_cmd(s, p)?;
    offer(s, &r, true);
    Ok(r)
}

pub fn specs() -> Vec<CommandSpec> {
    vec![
        cmd!("footage.step", "Step Footage Panel Frames", [], None, "{frames}", has_panel, step),
        cmd!("footage.go", "Go to Footage Panel Frame", [], None, "{to?: start|end|in|out, timecode?}", has_panel, go),
        cmd!("footage.close", "Close Footage Panel Footage", [], None, "{}", always, close),
        cmd!(
            "file.importAndTrim",
            "Import and Trim...",
            ["File", "Import"],
            None,
            "{paths: [string] (files or folders, as file.import), background?: bool, sequence?: bool, alphabetical?: bool, frameRate?: fps, importAs?, layer?, page?, drag?}",
            always,
            import_and_trim
        ),
    ]
}
