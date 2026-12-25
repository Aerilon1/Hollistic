//! Adjustment clips — an adjustment layer as a clip on a video track of the Edit view
//! (CapCut / Filmora / Premiere style): its effects change every video track below it, for its
//! length only, and nothing above it (the layer stack follows the tracks: a higher track is above).
//!
//! It is an ordinary adjustment layer (a comp-sized solid with the adjustment switch) with clip
//! metadata on a video lane ([`edit_sequence::is_adjustment_clip`]), so the Layer view shows the same
//! layer with its switch, and a new adjustment layer made there becomes such a clip
//! (`edit_sequence::sync`). Moving, trimming (any length: there is no footage to run out of),
//! splitting, copying, fades (the effects' strength ramps with its opacity) and deleting are the
//! ordinary clip commands. What needs footage or sound is refused for it with a short reason
//! ([`guard`], [`refusal`]).
//!
//! `clip.addAdjustment {comp?, time?, duration?, track?, name?}` adds one (see [`add`]).

use super::*;

/// The command id.
pub const ADD: &str = "clip.addAdjustment";

/// The name a new adjustment clip gets.
pub const DEFAULT_NAME: &str = "Adjustment layer";

pub fn specs() -> Vec<CommandSpec> {
    vec![cmd!(
        "clip.addAdjustment",
        "Add Adjustment Layer",
        [],
        None,
        "{comp?, time? (s; default the playhead, or the selected clips' start, or the work area's), duration? (s; default 5, or the selected clips' span, or the work area's), track? (1 = V1, or \"V2\"; default the first free track above the clips there), name?, effect? (an effect to put on it, as effect.apply takes), starter? (as effect.apply)} - an adjustment layer clip: effects put on it change every video track below it for its length; nothing is moved or cut; one undo step",
        has_sequence,
        add_cmd
    )]
}

/// Where [`add`] puts the clip.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Placement {
    /// Start (comp time); `None`: the playhead, or the selection's / work area's start.
    pub time: Option<Tick>,
    /// Length; `None`: the selection's or work area's span, else the still length (5 s).
    pub duration: Option<Tick>,
    /// The video lane (0 = V1) it must go on; `None`: the first free one above the clips there.
    pub lane: Option<u16>,
    /// `lane` is only a wish: when that track is busy there, pick as with `None`.
    pub lane_is_hint: bool,
}

fn add_cmd(s: &mut Session, p: &Value) -> Result<Value> {
    let cid = seq_id(s, p, ADD)?;
    let secs_p = |k: &str, positive: bool| -> Result<Option<Tick>> {
        match p.get(k) {
            None | Some(Value::Null) => Ok(None),
            Some(v) => {
                let x = v.as_f64().filter(|x| x.is_finite() && if positive { *x > 0.0 } else { *x >= 0.0 });
                let x = x.ok_or_else(|| bad(ADD, format!("`{k}` must be a number of seconds{}", if positive { " above 0" } else { " (0 or more)" })))?;
                Ok(Some(Tick::from_seconds_f64(x.min(86_400.0 * 7.0))))
            }
        }
    };
    let time = secs_p("time", false)?;
    let duration = secs_p("duration", true)?;
    let lane = match p.get("track") {
        None | Some(Value::Null) => None,
        Some(v) => Some(track_p(v).ok_or_else(|| bad(ADD, "`track` is a video track: 1 for V1, 2 for V2 … (or \"V2\"), up to 65"))?),
    };
    let name = str_p(p, "name").map(str::trim).filter(|n| !n.is_empty()).unwrap_or(DEFAULT_NAME).to_string();
    let effect = str_p(p, "effect").map(str::trim).filter(|e| !e.is_empty());
    let starter = p.get("starter").and_then(Value::as_bool).unwrap_or(false);
    add(s, cid, Placement { time, duration, lane, lane_is_hint: false }, &name, effect.map(|e| (e, starter)))
}

/// `track`: 1-based number or "V<n>", as a 0-based lane (tracks 1 to 65).
fn track_p(v: &Value) -> Option<u16> {
    let n = match v {
        Value::Number(n) => n.as_u64()?,
        Value::String(s) => {
            let t = s.trim();
            let t = t.strip_prefix(['V', 'v']).unwrap_or(t);
            t.parse::<u64>().ok()?
        }
        _ => return None,
    };
    (1..=65).contains(&n).then(|| (n - 1) as u16)
}

/// Add an adjustment clip to sequence `cid` (one undo step, selected afterwards); nothing else
/// moves or is cut. Returns `{layer, track, lane, time, duration}`.
pub(crate) fn add(s: &mut Session, cid: ItemId, at: Placement, name: &str, effect: Option<(&str, bool)>) -> Result<Value> {
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let fr = comp.frame_rate;
    let one = fr.frame_duration();
    let still = Tick::from_seconds_f64(s.prefs.editing.still_seconds(s.prefs.import.still_seconds));
    // The span: given, else the selected clips', else a work area narrower than the sequence, else
    // the playhead and the still length.
    let range = if at.time.is_none() && at.duration.is_none() { selection_span(s, comp).or_else(|| work_area_span(comp)) } else { None };
    let (t, dur) = match range {
        Some((a, b)) => (a, b - a),
        None => (at.time.unwrap_or_else(|| s.time_of(cid)), at.duration.unwrap_or(still)),
    };
    let t = fr.snap_nearest(t).max(Tick::ZERO);
    let dur = fr.snap_nearest(dur).max(one);
    let end = t + dur;
    // Refusals before the layer is made (made first, it would stay behind in its own undo step).
    if let Some(lane) = at.lane.filter(|_| !at.lane_is_hint) {
        lane_problem(comp, lane, t, end, None).map_or(Ok(()), |why| Err(bad(ADD, why)))?;
    }
    let tracks0 = comp.edit.as_ref().map_or((0, 0), |e| (e.video_tracks.len(), e.audio_tracks.len()));
    // One undo step for the layer, its place and its effect; on an error nothing is left behind.
    let (snap, history) = (s.project.clone(), s.history.clone());
    let r = place(s, cid, at, (t, end), tracks0, name, effect);
    let (id, lane) = match r {
        Ok(v) => {
            s.fold_undo(LABEL, &snap, history);
            v
        }
        Err(e) => {
            s.rollback_undo(LABEL, &snap, history);
            return Err(e);
        }
    };
    Ok(json!({"layer": id.0, "track": u32::from(lane) + 1, "lane": lane, "time": secs(t), "duration": secs(dur)}))
}

const LABEL: &str = "Add Adjustment Layer";

/// [`add`]'s steps: the layer, its place (selected), the effect.
fn place(
    s: &mut Session,
    cid: ItemId,
    at: Placement,
    (t, end): (Tick, Tick),
    tracks0: (usize, usize),
    name: &str,
    effect: Option<(&str, bool)>,
) -> Result<(LayerId, u16)> {
    let r = s.execute("layer.newAdjustment", json!({"comp": cid.0, "name": name}))?;
    let id = r["layer"].as_u64().map(LayerId).ok_or_else(|| bad(ADD, "no layer made"))?;
    let r = s.edit(LABEL, None, |proj, st| {
        with_seq_keep_length(proj, cid, true, |_, c, _| {
            // Off the track the Layer-view rule gave it (maybe a new one on top), so the choice
            // below sees the tracks as they were.
            if let Some(l) = c.layer_mut(id) {
                l.clip = None;
            }
            edit_sequence::drop_new_empty_tracks(c, tracks0.0, tracks0.1);
            let lane = match at.lane {
                Some(v) if !at.lane_is_hint || lane_problem(c, v, t, end, Some(id)).is_none() => {
                    if let Some(why) = lane_problem(c, v, t, end, Some(id)) {
                        return Err(bad(ADD, why));
                    }
                    v
                }
                _ => match pick_lane(c, t, end, id) {
                    Pick::Free(v) => v,
                    Pick::Insert(v) => {
                        edit_sequence::insert_track(c, false, v);
                        v
                    }
                    Pick::Full => return Err(bad(ADD, "there is no room for another video track (65 at most)")),
                },
            };
            let i = c.layers.iter().position(|l| l.id == id).ok_or_else(|| bad(ADD, "no such layer"))?;
            let mut l = c.layers.remove(i);
            (l.start_time, l.in_point, l.out_point) = (t, t, end);
            l.clip = Some(ClipMeta { video: Some(lane), ..ClipMeta::default() });
            if c.duration < end {
                if c.work_area.1 >= c.duration {
                    c.work_area.1 = end;
                }
                c.duration = end;
            }
            // Into the stack just above the first clip on a lower track (normalise sorts the rest),
            // so it lands in the right run between FX-lane layers.
            let below = c.layers.iter().position(|o| o.clip.as_ref().is_some_and(|m| m.video.is_none_or(|v| v < lane)) && !edit_sequence::is_bus(o));
            c.layers.insert(below.unwrap_or(c.layers.len()), l);
            if let Some(e) = c.edit.as_mut() {
                e.ensure(false, lane);
            }
            edit_sequence::drop_new_empty_tracks(c, tracks0.0, tracks0.1);
            st.selected_layers = vec![id];
            st.selected_props.clear();
            st.selected_keys.clear();
            Ok(lane)
        })
    });
    let lane = r?;
    if let Some((fx, starter)) = effect {
        s.execute("effect.apply", json!({"comp": cid.0, "layers": [id.0], "effect": fx, "starter": starter}))?;
    }
    // The track may have moved down when an empty one under it was dropped.
    let lane = s.project.comp(cid).and_then(|c| c.layer(id)).and_then(|l| l.clip.as_ref()?.video).unwrap_or(lane);
    Ok((id, lane))
}

/// The span of the selected clips of `comp` (captions and sound-only clips left out).
fn selection_span(s: &Session, comp: &Comp) -> Option<(Tick, Tick)> {
    let ls =
        s.state.selected_layers.iter().filter_map(|id| comp.layer(*id)).filter(|l| l.caption.is_none() && l.clip.as_ref().is_some_and(|c| c.video.is_some()));
    let (a, b) = ls.fold((None::<Tick>, None::<Tick>), |(a, b), l| {
        (Some(a.map_or(l.in_point, |a| a.min(l.in_point))), Some(b.map_or(l.out_point, |b| b.max(l.out_point))))
    });
    Some((a?, b?)).filter(|(a, b)| b > a)
}

/// The work area when it was set narrower than the sequence (Mark Clip, the ruler's bar).
fn work_area_span(comp: &Comp) -> Option<(Tick, Tick)> {
    let (a, b) = comp.work_area;
    (b > a && (a > Tick::ZERO || b < comp.duration)).then_some((a, b))
}

fn caption_track(c: &Comp, lane: u16) -> bool {
    c.edit.as_ref().and_then(|e| e.video_tracks.get(lane as usize)).is_some_and(|t| t.captions.is_some())
}

/// Why video lane `lane` can't take the clip over `[a, b)`; `skip`: the new clip itself.
fn lane_problem(c: &Comp, lane: u16, a: Tick, b: Tick, skip: Option<LayerId>) -> Option<String> {
    let edit = c.edit.clone().unwrap_or_default();
    let name = format!("V{}", u32::from(lane) + 1);
    if let Some(n) = locked_track(&edit, false, Some(lane)) {
        return Some(format!("the track {n} is locked"));
    }
    if caption_track(c, lane) {
        return Some(format!("{name} holds captions: pick another track"));
    }
    let busy = c.layers.iter().find(|o| Some(o.id) != skip && o.clip.as_ref().and_then(|m| m.video) == Some(lane) && o.in_point < b && a < o.out_point);
    busy.map(|o| format!("{name} already has a clip there (`{}`): pick another track or time", o.name))
}

enum Pick {
    Free(u16),
    Insert(u16),
    Full,
}

/// The first free, unlocked video track above every clip over `[a, b)` (captions left out: the
/// adjustment goes under caption tracks, so it never changes the captions); a new track there
/// when none is free (under the caption tracks, else on top).
fn pick_lane(c: &Comp, a: Tick, b: Tick, skip: LayerId) -> Pick {
    let over = |o: &Layer| o.id != skip && o.caption.is_none() && !edit_sequence::is_bus(o) && o.in_point < b && a < o.out_point;
    let top = c.layers.iter().filter(|o| over(o)).filter_map(|o| o.clip.as_ref()?.video).filter(|v| !caption_track(c, *v)).max();
    let from = top.map_or(0, |v| v.saturating_add(1));
    let stored = c.layers.iter().filter_map(|l| l.clip.as_ref()?.video).map(|v| v.saturating_add(1)).max().unwrap_or(0);
    let n = c.edit.as_ref().map_or(0, |e| e.video_tracks.len()).min(u16::MAX as usize) as u16;
    let n = n.max(stored);
    if let Some(v) = (from..n).find(|v| lane_problem(c, *v, a, b, Some(skip)).is_none()) {
        return Pick::Free(v);
    }
    let at = (from..n).find(|v| caption_track(c, *v)).unwrap_or(n.max(from));
    if at > 64 || n > 64 { Pick::Full } else { Pick::Insert(at) }
}

/// After sequence `cid` changed shape (Make Version: 16:9 to 9:16), every adjustment clip whose
/// solid no longer covers the frame is scaled about the frame's centre until it does, so its
/// effects still reach the whole picture. Clips with keyed or expression-driven Scale or Position
/// are left as they are.
pub(crate) fn cover_frame(s: &mut Session, cid: ItemId) -> Result<()> {
    let Some(c) = s.project.comp(cid) else { return Ok(()) };
    let (cw, ch) = (f64::from(c.width.max(1)), f64::from(c.height.max(1)));
    let grow: Vec<(LayerId, f64)> = c
        .layers
        .iter()
        .filter(|l| edit_sequence::is_adjustment_clip(l))
        .filter_map(|l| {
            let LayerSource::Solid { item } = l.source else { return None };
            let ItemKind::Solid(sol) = &s.project.item(item)?.kind else { return None };
            let k = (cw / f64::from(sol.width.max(1))).max(ch / f64::from(sol.height.max(1))) * 100.0;
            (k > 100.0 + 1e-6 && k.is_finite()).then_some((l.id, k))
        })
        .collect();
    if grow.is_empty() {
        return Ok(());
    }
    s.edit("Fit Adjustment Layers", None, |proj, _| {
        let comp = proj.comp_mut(cid).ok_or(EngineError::NoComp)?;
        for (id, k) in &grow {
            let Some(l) = comp.layer_mut(*id) else { continue };
            let fixed = |path: &str| l.props.prop(path).is_some_and(|p| p.keys.is_empty() && p.expr.is_none());
            if !fixed("transform/scale") || !fixed("transform/position") {
                continue;
            }
            if let Some(p) = l.props.prop_mut("transform/scale") {
                p.value = match &p.value {
                    KV::Vec3(v) => KV::Vec3([*k, *k, v[2]]),
                    KV::Vec2(_) => KV::Vec2([*k, *k]),
                    o => o.clone(),
                };
            }
            if let Some(p) = l.props.prop_mut("transform/position") {
                p.value = match &p.value {
                    KV::Vec3(v) => KV::Vec3([cw / 2.0, ch / 2.0, v[2]]),
                    KV::Vec2(_) => KV::Vec2([cw / 2.0, ch / 2.0]),
                    o => o.clone(),
                };
            }
        }
        Ok(())
    })
}

// ---------------------------------------------------------------- what an adjustment clip refuses

/// Commands that need the clip's own picture or footage: refused when any target is an adjustment clip.
const PICTURE: &[(&str, &str)] = &[
    ("clip.replace", "An adjustment layer has no footage to replace."),
    ("layer.replaceSource", "An adjustment layer has no footage to replace."),
    ("clip.slip", "An adjustment layer has no footage to slip."),
    ("clip.freezeFrame", "An adjustment layer has no picture to freeze."),
    ("layer.freezeFrame", "An adjustment layer has no picture to freeze."),
    ("layer.freezeOnLastFrame", "An adjustment layer has no picture to freeze."),
    ("clip.holdLastFrame", "An adjustment layer has no picture to hold: make it longer instead."),
    ("clip.reverse", "An adjustment layer has no footage to play backwards."),
    ("layer.timeReverse", "An adjustment layer has no footage to play backwards."),
    ("clip.enableTimeRemap", "An adjustment layer has no footage to retime: change its length instead."),
    ("layer.enableTimeRemap", "An adjustment layer has no footage to retime: change its length instead."),
    ("clip.retimeToTime", "An adjustment layer has no footage to retime: trim it to the playhead instead."),
    ("layer.retimeToTime", "An adjustment layer has no footage to retime: trim it to the playhead instead."),
    ("clip.addSpeedPoint", "An adjustment layer has no footage to retime."),
    ("layer.addSpeedPoint", "An adjustment layer has no footage to retime."),
    ("layer.autoFaceBlur", "An adjustment layer has no faces of its own: blur the faces on the clip under it."),
    ("faceblur.analyze", "An adjustment layer has no faces of its own: blur the faces on the clip under it."),
    ("layer.autoReframe", "An adjustment layer has no picture to reframe: reframe the clips under it."),
    ("reframe.analyze", "An adjustment layer has no picture to reframe: reframe the clips under it."),
    ("color.match", "An adjustment layer has no colors of its own to match: match the clip under it."),
    // Hollistic: the clip menu's one-click actions.
    ("clip.removeBackground", "An adjustment layer has no background of its own: remove the background of the clip under it."),
    ("clip.removeObject", "An adjustment layer has no picture of its own: remove the object from the clip under it."),
];

/// Commands about the clip's sound: refused when every target is an adjustment clip.
const SOUND: &[&str] = &[
    "clip.detachAudio",
    "clip.gain",
    "clip.toggleLink",
    "audio.isolateVoice",
    "audio.normalize",
    "audio.detectBeats",
    "captions.generate",
    "captions.dubToEnglish",
];

const NO_SOUND: &str = "An adjustment layer has no sound.";
const NO_TRANSITION: &str = "Adjustment layers take no transitions: use Fade In / Fade Out on them instead.";
const ALONE: &str = "An adjustment layer on its own would change nothing inside a precomp: precompose it with the clips under it.";

/// Why command `cmd` is refused for the layers `ids` of sequence `comp` (`None`: it may run).
/// The Edit timeline's menus use it to disable a row and say why.
pub fn refusal(comp: &Comp, cmd: &str, ids: &[LayerId]) -> Option<&'static str> {
    comp.edit.as_ref()?;
    let adj = |id: &LayerId| comp.layer(*id).is_some_and(edit_sequence::is_adjustment_clip);
    if let Some((_, why)) = PICTURE.iter().find(|(c, _)| *c == cmd) {
        return ids.iter().any(adj).then_some(*why);
    }
    if SOUND.contains(&cmd) || cmd == "clip.precompose" {
        let all = !ids.is_empty() && ids.iter().all(adj);
        return all.then_some(if cmd == "clip.precompose" { ALONE } else { NO_SOUND });
    }
    None
}

/// Whether a transition at `edge` ("in" or "out") of clip `id` would join an adjustment clip.
pub fn transition_refused(comp: &Comp, id: LayerId, out: bool) -> Option<&'static str> {
    let l = comp.layer(id)?;
    comp.edit.as_ref()?;
    if edit_sequence::is_adjustment_clip(l) {
        return Some(NO_TRANSITION);
    }
    let lane = l.clip.as_ref()?.video?;
    let on_lane = |o: &&Layer| o.id != id && o.clip.as_ref().and_then(|m| m.video) == Some(lane);
    let partner = if out {
        comp.layers.iter().filter(on_lane).filter(|o| o.in_point > l.in_point && o.in_point <= l.out_point).min_by_key(|o| o.in_point)
    } else {
        comp.layers.iter().filter(on_lane).filter(|o| o.in_point < l.in_point && o.out_point >= l.in_point).max_by_key(|o| o.out_point)
    };
    partner.filter(|o| edit_sequence::is_adjustment_clip(o)).map(|_| NO_TRANSITION)
}

/// The commands [`guard`] looks at, so every other command skips it at once.
fn watched(cmd: &str) -> bool {
    cmd == "clip.transition" || cmd == "clip.precompose" || SOUND.contains(&cmd) || PICTURE.iter().any(|(c, _)| *c == cmd)
}

/// Run before every command (`Session::execute`): refuse what an adjustment clip can't do, with
/// the reason, before anything changes.
pub(crate) fn guard(s: &Session, cmd: &str, p: &Value) -> Result<()> {
    if !watched(cmd) {
        return Ok(());
    }
    let Ok(cid) = comp_id(s, p) else { return Ok(()) };
    let Some(comp) = s.project.comp(cid).filter(|c| c.edit.is_some()) else { return Ok(()) };
    // Sequence-wide runs (Make Version's reframe of every clip) leave adjustment clips out themselves.
    if cmd == "layer.autoReframe" && (p.get("makeSequence").is_some() || str_p(p, "scope") == Some("all")) {
        return Ok(());
    }
    if cmd == "clip.transition" {
        if b_p(p, "remove").unwrap_or(false) {
            return Ok(());
        }
        let id = match p.get("layer").filter(|v| !v.is_null()) {
            Some(v) => super::super::params::resolve_layer(comp, v),
            None => s.state.selected_layers.first().copied(),
        };
        let out = str_p(p, "edge") == Some("out");
        return match id.and_then(|id| transition_refused(comp, id, out)) {
            Some(why) => Err(bad(cmd, why)),
            None => Ok(()),
        };
    }
    // Hollistic: `color.match` names its clips in `targets` (the menu sends only those it can
    // grade); without this the selection, adjustment clip included, was checked instead.
    let targets = (cmd == "color.match").then(|| p.get("targets").filter(|t| !t.is_null())).flatten().map(|t| {
        let mut q = p.clone();
        q["layers"] = t.clone();
        q
    });
    let Ok((_, ids)) = layers_p(s, targets.as_ref().unwrap_or(p)) else { return Ok(()) };
    match refusal(comp, cmd, &ids) {
        Some(why) => Err(bad(cmd, why)),
        None => Ok(()),
    }
}
