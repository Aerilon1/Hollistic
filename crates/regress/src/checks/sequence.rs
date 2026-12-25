//! `{"hook": "sequence_match", "args": {a: "$x", b: "$y" (two
//! `sequence.info` results), fps: [n, d], tolerance?: 1 (frames), kinds?: ["video", "audio"],
//! tracks?: true, name?}}`: the two sequences have the same bars (kind, lane, in and out within
//! `tolerance` frames, and the clip's transition), and with `tracks` the same number of video and
//! audio tracks. Bars, not clips, are compared, so a clip whose picture and sound are two linked
//! layers in one and one layer in the other matches (a timeline document has no layers). Instead
//! of `b`, `bars: [[kind, lane, in frame, out frame, transition | null]…]` with `videoTracks` /
//! `audioTracks` (counts) give the expected sequence literally.

use serde_json::Value;

use super::fail;
use crate::workflow::{Check, HookCtx};

/// (kind, lane, in frame, out frame, transition) of every bar, in order.
type Bar = (String, u64, i64, i64, Option<String>);

fn bars(info: &Value, kinds: &[String], fps: f64) -> Vec<Bar> {
    let frame = |v: Option<&Value>| (v.and_then(Value::as_f64).unwrap_or(0.0) * fps).round() as i64;
    let mut out: Vec<Bar> = info
        .get("clips")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .flat_map(|c| {
            kinds.iter().filter_map(move |k| {
                let lane = c.get(k.as_str())?.get("lane")?.as_u64()?;
                let tr = c.get("transition").and_then(Value::as_str).map(str::to_string);
                Some((k.clone(), lane, frame(c.get("in")), frame(c.get("out")), tr))
            })
        })
        .collect();
    out.sort();
    out
}

fn literal(v: &Value) -> Option<Bar> {
    let v = v.as_array()?;
    let tr = v.get(4).and_then(Value::as_str).map(str::to_string);
    Some((v.first()?.as_str()?.to_string(), v.get(1)?.as_u64()?, v.get(2)?.as_i64()?, v.get(3)?.as_i64()?, tr))
}

fn tracks(info: &Value, key: &str) -> usize {
    info.get(key).and_then(Value::as_array).map_or(0, Vec::len)
}

pub fn sequence_match(cx: &mut HookCtx<'_>) -> Vec<Check> {
    const NAME: &str = "sequence_match";
    let name = cx.args.get("name").and_then(Value::as_str).unwrap_or(NAME).to_string();
    let Some(a) = cx.args.get("a") else { return fail(&name, "args.a: a sequence.info result") };
    let fps = match cx.args.get("fps").and_then(Value::as_array).map(|v| v.iter().filter_map(Value::as_f64).collect::<Vec<_>>()).as_deref() {
        Some([n, d]) if *d > 0.0 => n / d,
        _ => return fail(&name, "args.fps: [n, d]"),
    };
    let tol = cx.args.get("tolerance").and_then(Value::as_i64).unwrap_or(1);
    let kinds: Vec<String> = match cx.args.get("kinds").and_then(Value::as_array) {
        Some(v) => v.iter().filter_map(Value::as_str).map(str::to_string).collect(),
        None => vec!["video".into(), "audio".into()],
    };
    let (want_tracks, bb) = match (cx.args.get("b"), cx.args.get("bars").and_then(Value::as_array)) {
        (Some(b), _) => ([tracks(b, "videoTracks"), tracks(b, "audioTracks")], bars(b, &kinds, fps)),
        (None, Some(list)) => {
            let count = |k: &str| cx.args.get(k).and_then(Value::as_u64).map_or(0, |n| n as usize);
            let Some(mut v) = list.iter().map(literal).collect::<Option<Vec<Bar>>>() else {
                return fail(&name, "args.bars: [[kind, lane, in, out, transition]…]");
            };
            v.retain(|x| kinds.contains(&x.0));
            v.sort();
            ([count("videoTracks"), count("audioTracks")], v)
        }
        (None, None) => return fail(&name, "args.b (a sequence.info result) or args.bars"),
    };
    if cx.args.get("tracks").and_then(Value::as_bool).unwrap_or(true) {
        for (key, want) in ["videoTracks", "audioTracks"].into_iter().zip(want_tracks) {
            if tracks(a, key) != want {
                return fail(&name, format!("{key}: {} vs {want}", tracks(a, key)));
            }
        }
    }
    let ba = bars(a, &kinds, fps);
    if ba.len() != bb.len() {
        return fail(&name, format!("{} bars vs {}: {ba:?} / {bb:?}", ba.len(), bb.len()));
    }
    for (x, y) in ba.iter().zip(&bb) {
        if x.0 != y.0 || x.1 != y.1 || (x.2 - y.2).abs() > tol || (x.3 - y.3).abs() > tol || x.4 != y.4 {
            return fail(&name, format!("bar {x:?} vs {y:?} (all: {ba:?} / {bb:?})"));
        }
    }
    let transitions = ba.iter().filter(|x| x.4.is_some()).count();
    vec![Check::structure(&name, true, format!("{} bars ({}), {transitions} with a transition, within {tol} frame(s)", ba.len(), kinds.join(" + ")))]
}
