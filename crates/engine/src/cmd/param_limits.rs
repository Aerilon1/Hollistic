//! Hollistic: one check of the times, lengths, frame counts, track moves and references the
//! editing commands read, run before the command (`Session::execute`).
//!
//! Each command parses its own parameters, and many did it leniently: a time of 1e18 s made a
//! sequence 105 days long, a nudge of 2^62 frames saturated the clock, a marker went to 1e300 s or
//! quietly to 0 for -50 s, a fade of -5 s became no fade, `layers: "x"` acted on the selection and
//! `item: null` used the Project panel's selection. Here every such value is refused with a plain
//! error, so a command never builds an absurd document from one:
//!
//! - a point in time (`time`, `at`): from 0 to [`MAX_DURATION_SECS`];
//! - an offset (`delta`, `in`, `out`, `seconds`, `start`, `end`): at most [`MAX_DURATION_SECS`]
//!   either way;
//! - a length (`duration`, `length`, `defaultTransition`): from 0 to [`MAX_DURATION_SECS`];
//! - a frame count (`frames`, `frame`): a whole number within [`MAX_DURATION_SECS`] at 1000 fps;
//! - a track move (`lanes`, `audioLanes`) or a track (`lane`, `audioLane`): a whole number within
//!   the most tracks a sequence has ([`MAX_LANES`]);
//! - `layers`: a list, one id / `#n` / name, or nothing (anything else is not "the selection");
//! - `item`: an id or a name (`null` is not "the Project panel's selection").
//!
//! A time given as a string must be seconds (`"12.5"`) or a timecode (`"00:00:12:15"`, at the
//! open sequence's frame rate): it is passed on as seconds. The words commands take (`length:
//! "2 beats"`, `at: "end"` / `"playhead"`) are left to the command; anything else (`"abc"`,
//! `"NaN"`) is refused (it was ignored, so the clip went to the playhead and replaced what was
//! there). The command's own range checks still apply after this one.

use effectcraft_project::limits::{MAX_DURATION_SECS, MAX_FPS};
use effectcraft_time::FrameRate;
use serde_json::Value;

use super::bad;
use crate::Result;

/// The most tracks a sequence can have (lanes 0 to 64), so the largest track move.
pub const MAX_LANES: i64 = 64;

/// Whether `id` is one of the commands this check covers: the clip, sequence, track, marker and
/// render-queue commands, and the time / marker commands they sit beside.
fn covered(id: &str) -> bool {
    ["clip.", "sequence.", "tracks.", "markers.", "renderQueue."].iter().any(|p| id.starts_with(p))
        || matches!(id, "project.setup" | "comp.addMarker" | "layer.addMarker" | "time.set" | "footage.addMarker" | "footage.setMarker" | "clip.speedDuration")
}

#[derive(Clone, Copy)]
enum Kind {
    /// A point in time, seconds from 0.
    Point,
    /// An offset in seconds, either way.
    Offset,
    /// A length in seconds, 0 or more.
    Length,
    /// A whole number of frames, either way.
    Frames,
    /// A whole number of tracks, either way.
    Lanes,
}

const KEYS: &[(&str, Kind)] = &[
    ("time", Kind::Point),
    ("at", Kind::Point),
    ("delta", Kind::Offset),
    ("in", Kind::Offset),
    ("out", Kind::Offset),
    ("seconds", Kind::Offset),
    ("start", Kind::Offset),
    ("end", Kind::Offset),
    ("duration", Kind::Length),
    ("length", Kind::Length),
    ("defaultTransition", Kind::Length),
    ("frames", Kind::Frames),
    ("frame", Kind::Frames),
    ("lanes", Kind::Lanes),
    ("audioLanes", Kind::Lanes),
    ("lane", Kind::Lanes),
    ("audioLane", Kind::Lanes),
];

/// `None` when `v` is right for `kind`, else what it must be.
fn wrong(kind: Kind, v: f64) -> Option<String> {
    let max = MAX_DURATION_SECS;
    let max_frames = max * MAX_FPS;
    let whole = v.fract() == 0.0;
    match kind {
        Kind::Point if !(0.0..=max).contains(&v) => Some(format!("a time from 0 to {max} seconds (24 hours)")),
        Kind::Offset if v.abs() > max => Some(format!("at most {max} seconds (24 hours) either way")),
        Kind::Length if !(0.0..=max).contains(&v) => Some(format!("a length from 0 to {max} seconds (24 hours)")),
        Kind::Frames if !whole || v.abs() > max_frames => Some(format!("a whole number of frames, at most {max_frames} either way")),
        Kind::Lanes if !whole || v.abs() > MAX_LANES as f64 => Some(format!("a whole number of tracks, at most {MAX_LANES}")),
        _ => None,
    }
}

/// A number as an error message shows it: plain while it is readable, else in powers of ten
/// (1e300, not three hundred digits).
fn shown(v: f64) -> String {
    if v.is_finite() && (v == 0.0 || (1e-4..1e9).contains(&v.abs())) { format!("{v}") } else { format!("{v:e}") }
}

/// The words a command takes in place of a time (left to the command).
fn time_word(key: &str, text: &str) -> bool {
    let t = text.trim();
    (key == "at" && matches!(t, "end" | "playhead")) || (key == "length" && effectcraft_sequence_edit::string_out::parse_beats(t).is_some())
}

/// Seconds from a time typed as text: a number of seconds, or a timecode at `rate` (`None`:
/// neither).
fn text_seconds(text: &str, rate: FrameRate) -> Option<f64> {
    let t = text.trim();
    if let Ok(v) = t.parse::<f64>() {
        return v.is_finite().then_some(v);
    }
    if !t.contains([':', ';']) {
        return None;
    }
    let negative = t.starts_with('-');
    let body = t.trim_start_matches(['-', '+']);
    let frames = effectcraft_time::parse_timecode(body, rate, false, 0).ok()?;
    let secs = rate.tick_of(frames).seconds();
    Some(if negative { -secs } else { secs })
}

/// Refuse a parameter of command `id` that is out of range or of the wrong type (see the module).
/// Times given as text come back as numbers (`Some`: the parameters to run with); `rate` is the
/// open sequence's frame rate, for timecodes.
pub(crate) fn check(id: &str, p: &Value, rate: Option<FrameRate>) -> Result<Option<Value>> {
    if !covered(id) {
        return Ok(None);
    }
    let Some(map) = p.as_object() else { return Ok(None) };
    let mut fixed: Option<serde_json::Map<String, Value>> = None;
    for (key, kind) in KEYS {
        // `clip.gain {delta}` is decibels (the command clamps it to its own range).
        if *key == "delta" && id == "clip.gain" {
            continue;
        }
        let v = match map.get(*key) {
            None | Some(Value::Null) => continue,
            Some(Value::String(text)) if matches!(kind, Kind::Point | Kind::Offset | Kind::Length) => {
                if time_word(key, text) {
                    continue;
                }
                let Some(v) = text_seconds(text, rate.unwrap_or(FrameRate::FPS_30)) else {
                    return Err(bad(id, format!("{key} \"{text}\" is not a time: give seconds (12.5) or a timecode (00:00:12:15)")));
                };
                fixed.get_or_insert_with(|| map.clone()).insert(key.to_string(), serde_json::json!(v));
                v
            }
            Some(Value::String(_)) => continue,
            Some(Value::Number(n)) => n.as_f64().unwrap_or(f64::INFINITY),
            Some(other) => return Err(bad(id, format!("{key} must be a number, not {other}"))),
        };
        if let Some(must) = wrong(*kind, v) {
            return Err(bad(id, format!("{key} {} is out of range: {must}", shown(v))));
        }
    }
    match map.get("layers") {
        None | Some(Value::Null | Value::Array(_) | Value::Number(_) | Value::String(_)) => {}
        Some(other) => return Err(bad(id, format!("layers must be a list of clip ids, not {other}"))),
    }
    match map.get("item") {
        None | Some(Value::Number(_) | Value::String(_)) => {}
        Some(other) => return Err(bad(id, format!("item must be a Project item's id or name, not {other}"))),
    }
    Ok(fixed.map(Value::Object))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn absurd_values_are_refused_and_ordinary_ones_pass() {
        for (id, p) in [
            ("clip.add", json!({"time": 1e18})),
            ("clip.move", json!({"delta": 1e15})),
            ("clip.nudge", json!({"frames": 4_611_686_018_427_387_904_i64})),
            ("clip.move", json!({"lanes": 100_000})),
            ("clip.split", json!({"layers": {"a": 1}})),
            ("clip.add", json!({"item": null})),
            ("markers.set", json!({"new": true, "time": 1e300})),
            ("markers.set", json!({"new": true, "time": -50})),
            ("clip.fade", json!({"edge": "in", "length": -5})),
            ("clip.move", json!({"delta": true})),
            ("time.set", json!({"time": 1e300})),
            // Hollistic: adjustment clips get the same checks as other clips.
            ("clip.addAdjustment", json!({"time": 1e18})),
            ("clip.addAdjustment", json!({"time": -1})),
            ("clip.addAdjustment", json!({"duration": 1e9})),
            ("clip.addAdjustment", json!({"layers": {"a": 1}})),
        ] {
            assert!(check(id, &p, None).is_err(), "{id} {p}");
        }
        for (id, p) in [
            ("clip.add", json!({"item": 3, "time": 12.5, "lane": 2})),
            ("clip.move", json!({"delta": -3.0, "lanes": -1})),
            ("clip.nudge", json!({"frames": -10})),
            ("clip.transition", json!({"length": "2 beats"})),
            ("clip.gain", json!({"delta": -6.0})),
            ("clip.split", json!({"layers": [1, 2]})),
            ("layer.opacity", json!({"time": -5})),
            ("clip.addAdjustment", json!({"time": 2.0, "duration": 3.0, "track": "V2"})),
        ] {
            assert!(check(id, &p, None).is_ok(), "{id} {p}");
        }
    }

    /// Hollistic: a time given as text is a number or a timecode, passed on as seconds;
    /// anything else is refused (it was ignored, and the clip landed on the playhead). Huge
    /// numbers are shown in powers of ten.
    #[test]
    fn times_as_text_must_be_times() {
        for bad_text in ["abc", "NaN", "inf", "", "12 s", "1e400"] {
            let e = check("clip.add", &json!({"item": 1, "time": bad_text}), None).unwrap_err().to_string();
            assert!(e.contains("is not a time") || e.contains("out of range"), "{bad_text}: {e}");
        }
        let fixed = check("clip.add", &json!({"item": 1, "time": " 12.5 "}), None).unwrap().unwrap();
        assert_eq!(fixed["time"], json!(12.5));
        let tc = check("clip.add", &json!({"item": 1, "time": "00:00:02:12"}), Some(FrameRate::new(24, 1))).unwrap().unwrap();
        assert_eq!(tc["time"], json!(2.5));
        assert_eq!(check("clip.move", &json!({"delta": "-00:00:01:00"}), None).unwrap().unwrap()["delta"], json!(-1.0));
        // Words the commands take, and numbers, are passed on unchanged.
        assert_eq!(check("clip.transition", &json!({"length": "2 beats"}), None).unwrap(), None);
        assert_eq!(check("clip.addMany", &json!({"at": "end"}), None).unwrap(), None);
        assert_eq!(check("clip.add", &json!({"time": 3}), None).unwrap(), None);
        // Text out of range is refused like a number.
        assert!(check("clip.add", &json!({"time": "-5"}), None).is_err());
        let e = check("time.set", &json!({"time": 1e300}), None).unwrap_err().to_string();
        assert!(e.contains("1e300") && e.len() < 200, "{e}");
        assert_eq!(shown(12.5), "12.5");
        assert_eq!(shown(-86_401.0), "-86401");
    }
}
