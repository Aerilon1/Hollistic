//! Hollistic (In / Out animations): CapCut-style In and Out animation presets on clips.
//!
//! - `anim.inOutPresets {edge?}` lists the presets (id, names, what they do, default length,
//!   the properties they move), enough for an agent to choose without the UI.
//! - `anim.applyInOut {layers?, preset, edge: in|out, duration?, feather?, unlinked?, merge?}` puts a preset
//!   on the In or Out edge of the clips (linked parts too, so a title's text and box move
//!   together), replacing the edge's previous one; `preset: "none"` removes it. One undo step.
//!
//! The animation is stored on the clip ([`edit_sequence::ClipMeta::anim_in`] / `anim_out`) and
//! baked into keys and effects by the sequence sync ([`edit_sequence::anim`]): anchored to the
//! clip's own in / out point whatever the playhead, relative to the clip's own look, following
//! trims and splits.

use super::*;
use edit_sequence::anim::{self, Edge, EdgeAnim, MAX_FEATHER, MAX_LEN_S, NONE, PRESETS};

/// The command ids.
pub const APPLY: &str = "anim.applyInOut";
pub const LIST: &str = "anim.inOutPresets";

pub fn specs() -> Vec<CommandSpec> {
    vec![
        cmd!(
            "anim.applyInOut",
            "Apply In / Out Animation",
            [],
            None,
            "{comp?, layers?, preset: an id from anim.inOutPresets (\"none\" removes), edge: in|out, duration? (s; default the preset's, about 0.6; clamped to the clip and to what its other edge's animation leaves), feather? (wipes: soft edge in the clip's pixels; default 2 % of the frame's short side), unlinked? (true: only the given clips, not their linked parts), merge? (a drag's key: its steps are one undo step)} - an In animation at the clips' in points or an Out animation at their out points, whatever the playhead; relative to each clip's own position, scale, rotation and opacity (its own keyframes keep playing); replaces the edge's previous one; on a styled title (clip.addTitle {style}) it replaces the style's own entrance or exit on every part, and None afterwards leaves that edge still; one undo step",
            has_sequence,
            apply
        ),
        query!("anim.inOutPresets", "In / Out Animation Presets", "{edge?: in|out}", list),
    ]
}

/// `anim.inOutPresets`.
fn list(_: &mut Session, p: &Value) -> Result<Value> {
    let edge = match str_p(p, "edge") {
        None => None,
        Some(e) => Some(Edge::from_id(e).ok_or_else(|| bad(LIST, "edge: in | out"))?),
    };
    let edges: Vec<Edge> = edge.map_or(Edge::ALL.to_vec(), |e| vec![e]);
    let mut out = vec![];
    for e in edges {
        for pr in PRESETS {
            out.push(json!({
                "id": pr.id,
                "edge": e.id(),
                "name": pr.name(e),
                "label": pr.label,
                "arrow": pr.arrow(e),
                "side": pr.side.map(|d| match d {
                    edit_sequence::Direction::Up => "top",
                    edit_sequence::Direction::Down => "bottom",
                    d => d.id(),
                }),
                "description": if e == Edge::Out && pr.id != NONE { format!("{} Out: the mirror, ending at the clip's out point.", pr.about) } else { pr.about.to_string() },
                "defaultDuration": pr.default_s,
                "moves": pr.moves,
                "effect": pr.effect,
            }));
        }
    }
    Ok(Value::Array(out))
}

/// `anim.applyInOut`.
fn apply(s: &mut Session, p: &Value) -> Result<Value> {
    let cid = seq_id(s, p, APPLY)?;
    let edge = str_p(p, "edge").and_then(Edge::from_id).ok_or_else(|| bad(APPLY, "edge: in | out"))?;
    let want = str_p(p, "preset").ok_or_else(|| bad(APPLY, "`preset` required: an id from anim.inOutPresets, or \"none\""))?;
    let preset = anim::preset(want).ok_or_else(|| {
        let ids: Vec<&str> = PRESETS.iter().map(|p| p.id).collect();
        bad(APPLY, format!("no In / Out preset `{want}`; one of {}", ids.join(", ")))
    })?;
    let duration = match f_p(p, "duration") {
        None => preset.default_s,
        Some(d) if d.is_finite() && d > 0.0 => d.min(MAX_LEN_S),
        Some(_) => return Err(bad(APPLY, "duration: seconds above 0")),
    };
    let feather = match f_p(p, "feather") {
        None => None,
        Some(f) if f.is_finite() && f >= 0.0 => Some(f.min(MAX_FEATHER)),
        Some(_) => return Err(bad(APPLY, format!("feather: 0 to {MAX_FEATHER} pixels"))),
    };
    let ids = targets(s, p, cid, APPLY)?;
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let fr = comp.frame_rate;
    // Only clips with a picture: a linked sound part is left alone.
    let ids: Vec<LayerId> = ids.into_iter().filter(|id| comp.layer(*id).and_then(|l| l.clip.as_ref()).is_some_and(|c| c.video.is_some())).collect();
    if ids.is_empty() {
        return Err(bad(APPLY, "select a clip with a picture (a video, photo, title or adjustment clip)"));
    }
    let remove = preset.id == NONE;
    let name = preset.name(edge);
    let label = if remove { format!("Remove {} Animation", if edge == Edge::In { "In" } else { "Out" }) } else { format!("{name} Animation") };
    let applied = s.edit(&label, merge_p(p), |proj, _| {
        let c = proj.comp_mut(cid).ok_or(EngineError::NoComp)?;
        let mut applied = vec![];
        for l in c.layers.iter_mut().filter(|l| ids.contains(&l.id)) {
            let dur = l.out_point - l.in_point;
            // On a styled title's part the preset replaces the style's own entrance
            // or exit (text and box then move as one); Undo brings it back.
            if !remove {
                anim::drop_style_edge(l, edge);
            }
            let Some(m) = l.clip.as_mut() else { continue };
            let (slot, other) = match edge {
                Edge::In => (&mut m.anim_in, &m.anim_out),
                Edge::Out => (&mut m.anim_out, &m.anim_in),
            };
            if remove {
                *slot = None;
                applied.push(json!({"layer": l.id.0, "duration": 0.0}));
                continue;
            }
            // In and Out never overlap: this edge gets what the other one leaves (all of a clip
            // too short for both is shared in proportion when baked).
            let room = dur - other.as_ref().map_or(Tick::ZERO, |o| o.len.max(Tick::ZERO));
            let mut len = fr.snap_nearest(Tick::from_seconds_f64(duration)).max(fr.frame_duration());
            if room >= fr.frame_duration() {
                len = len.min(room);
            }
            len = len.min(dur);
            *slot = Some(EdgeAnim { preset: preset.id.to_string(), len, feather });
            applied.push(json!({"layer": l.id.0, "duration": secs(len)}));
        }
        Ok(applied)
    })?;
    Ok(json!({"edge": edge.id(), "preset": preset.id, "name": if remove { "None" } else { name }, "clips": applied}))
}

/// The In / Out animation on `edge` of clip `l`, for the inspector and `sequence.info`:
/// `{preset, name, duration}`, or null.
pub fn describe(l: &Layer, edge: Edge) -> Value {
    let a = l.clip.as_ref().and_then(|c| if edge == Edge::In { c.anim_in.as_ref() } else { c.anim_out.as_ref() });
    match a {
        Some(a) => json!({
            "preset": a.preset,
            "name": anim::preset(&a.preset).map(|p| p.name(edge)),
            "duration": secs(a.len),
            "feather": a.feather,
        }),
        None => Value::Null,
    }
}
