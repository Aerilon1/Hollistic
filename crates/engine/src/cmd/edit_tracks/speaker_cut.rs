//! Cut to Active Speaker (`edit.cutToSpeaker`): one picture per speaker, each
//! paired with a voice (an audio track, clips with sound, or a Find Speakers speaker), and the
//! picture track is cut at each speech turn into ordinary clips, one undo step.
//!
//! The picture track (`lane`, default the first picture clip's) is split at every planned cut
//! (with its linked parts, each piece its own link group, like Remove Silence's cuts); a piece
//! whose shot is another picture clip becomes a copy of that clip (its source, sync offset,
//! transform and effects), picture only (`effectcraft_sequence_edit::speaker_cut`), and a
//! picture given as a Project item goes through `clip.replace`. The picture clips on other tracks are hidden (their sound plays on). A joined
//! clip on the picture track has its sound detached first, so the sound stays whole. Voices
//! measured by level use the silence envelope (`edit.analyzeSilence`); clips not measured yet are
//! measured in the background first. The plan is `effectcraft_cuts::speaker_cut`.

use std::collections::HashSet;

use effectcraft_cuts::cuts::{Source, heard_sources, missing_seconds};
use effectcraft_cuts::speaker_cut::{self as sc, Pick, ShotOpts};
use effectcraft_project::captions::CaptionTrack;
use effectcraft_project::edit_sequence;
use effectcraft_project::{Comp, ItemId, Layer, LayerId};
use effectcraft_sequence_edit::speaker_cut::{Assign, Pic, assignments, cut_pieces, lane_clips};
use effectcraft_time::Tick;
use serde_json::{Value, json};

use super::{b_p, bad, expand_links, f_p, layers_p, seq_id, with_seq};
use crate::jobs::Apply;
use crate::{EngineError, Result, Session};

const CMD: &str = "edit.cutToSpeaker";

/// Where a picture's voice is heard.
#[derive(Clone, Debug)]
enum Voice {
    /// The clips with sound on audio lane `n` (0 = A1).
    Lane(u16),
    /// These clips' own sound.
    Clips(Vec<LayerId>),
    /// A speaker of the caption track (Find Speakers).
    Speaker(u32),
}

fn pic_p(s: &Session, v: &Value, what: &str) -> Result<Pic> {
    if let Some(id) = v.get("clip").and_then(Value::as_u64) {
        return Ok(Pic::Clip(LayerId(id)));
    }
    // A camera's whole track.
    if let Some(n) = v.get("pictureLane").and_then(Value::as_u64) {
        return u16::try_from(n).map(Pic::Lane).map_err(|_| bad(CMD, format!("{what}: pictureLane: a video track (0 = V1)")));
    }
    match v.get("item") {
        Some(Value::Number(n)) => n.as_u64().map(|i| Pic::Item(ItemId(i))).ok_or_else(|| bad(CMD, format!("{what}: item: an item id"))),
        Some(Value::String(name)) => s.project.find_by_name(name).map(|i| Pic::Item(i.id)).ok_or_else(|| bad(CMD, format!("{what}: no item `{name}`"))),
        _ => Err(bad(CMD, format!("{what}: give `clip` (a clip in the sequence), `pictureLane` (a video track) or `item` (a Project item)"))),
    }
}

/// The caption track whose speakers `speaker` names: `captionTrack`, else the first with speakers.
fn caption_track<'a>(comp: &'a Comp, p: &Value) -> Option<&'a CaptionTrack> {
    let caps = comp.captions.as_ref()?;
    match p.get("captionTrack").and_then(Value::as_u64) {
        Some(id) => caps.track(id),
        None => caps.tracks.iter().find(|t| !t.speaker_ids.is_empty()),
    }
}

fn voice_p(comp: &Comp, p: &Value, v: &Value, pic: Pic, what: &str) -> Result<Voice> {
    if let Some(n) = v.get("voiceLane").and_then(Value::as_u64) {
        return Ok(Voice::Lane(u16::try_from(n).map_err(|_| bad(CMD, format!("{what}: voiceLane: an audio track (0 = A1)")))?));
    }
    match v.get("voice") {
        Some(Value::Number(n)) => return n.as_u64().map(|id| Voice::Clips(vec![LayerId(id)])).ok_or_else(|| bad(CMD, format!("{what}: voice: clip ids"))),
        Some(Value::Array(a)) => return Ok(Voice::Clips(a.iter().filter_map(Value::as_u64).map(LayerId).collect())),
        _ => {}
    }
    if let Some(sp) = v.get("speaker").filter(|x| !x.is_null()) {
        let track = caption_track(comp, p).ok_or_else(|| bad(CMD, "no caption track with speakers (Captions ▸ Find Speakers first)"))?;
        let id = match sp {
            Value::Number(n) => n.as_u64().and_then(|n| u32::try_from(n).ok()),
            Value::String(name) => track
                .speakers
                .iter()
                .find(|x| x.name.eq_ignore_ascii_case(name))
                .map(|x| x.id)
                .or_else(|| name.strip_prefix("Speaker ").and_then(|n| n.trim().parse().ok())),
            _ => None,
        };
        return id.map(Voice::Speaker).ok_or_else(|| bad(CMD, format!("{what}: no speaker `{sp}` on the caption track")));
    }
    // A clip with no voice given: its own sound (joined, or its linked sound clips).
    match pic {
        Pic::Clip(id) => Ok(Voice::Clips(expand_links(comp, &[id]))),
        Pic::Lane(n) => Ok(Voice::Clips(expand_links(comp, &lane_clips(comp, n).iter().map(|l| l.id).collect::<Vec<_>>()))),
        Pic::Item(_) => Err(bad(CMD, format!("{what}: give its voice: `voiceLane`, `voice` (clips) or `speaker`"))),
    }
}

fn video_lane(l: &Layer) -> Option<u16> {
    l.clip.as_ref().and_then(|m| m.video)
}

/// The planner's lengths from the params.
fn opts_p(p: &Value, wide: bool) -> ShotOpts {
    let d = ShotOpts::default();
    let num = |k: &str, lo: f64, hi: f64, def: f64| f_p(p, k).filter(|v| v.is_finite()).map(|v| v.clamp(lo, hi)).unwrap_or(def);
    ShotOpts {
        min_shot: num("minShot", 0.0, 60.0, d.min_shot),
        hold_short: num("holdShort", 0.0, 30.0, d.hold_short),
        wide,
        wide_silence: num("wideSilence", 0.2, 600.0, d.wide_silence),
    }
}

/// Everything the command works out before it edits.
struct Setup {
    cid: ItemId,
    lane: u16,
    /// The clips of the picture track, by in point.
    base: Vec<LayerId>,
    span: (Tick, Tick),
    pics: Vec<Pic>,
    /// The wide picture (planner index `Pick::Wide`).
    wide: Option<Pic>,
    voices: Vec<Voice>,
    /// Each level voice's clips with sound (`None`: a speaker voice).
    srcs: Vec<Option<Vec<Source>>>,
}

fn setup(s: &Session, p: &Value) -> Result<Setup> {
    let cid = seq_id(s, p, CMD)?;
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let list = p
        .get("pictures")
        .and_then(Value::as_array)
        .ok_or_else(|| bad(CMD, "missing `pictures`: [{clip | pictureLane | item, voiceLane | voice | speaker}, …]"))?;
    if list.len() < 2 {
        return Err(bad(CMD, "give at least two pictures (one per speaker)"));
    }
    if list.len() > 32 {
        return Err(bad(CMD, "at most 32 pictures"));
    }
    let mut pics = vec![];
    let mut voices = vec![];
    for (k, v) in list.iter().enumerate() {
        let what = format!("picture {}", k + 1);
        let pic = pic_p(s, v, &what)?;
        if let Pic::Clip(id) = pic
            && comp.layer(id).and_then(video_lane).is_none()
        {
            return Err(bad(CMD, format!("{what}: clip {} is not a clip with a picture in this sequence", id.0)));
        }
        if let Pic::Lane(n) = pic
            && lane_clips(comp, n).is_empty()
        {
            return Err(bad(CMD, format!("{what}: no clip with a picture on V{}", u32::from(n) + 1)));
        }
        voices.push(voice_p(comp, p, v, pic, &what)?);
        pics.push(pic);
    }
    let wide = match p.get("wide").filter(|w| !w.is_null()) {
        Some(w) => Some(pic_p(s, w, "wide")?),
        None => None,
    };
    let first_clip = pics.iter().find_map(|x| match x {
        Pic::Clip(id) => comp.layer(*id).and_then(video_lane),
        Pic::Lane(n) => Some(*n),
        Pic::Item(_) => None,
    });
    let sel_lane = || {
        let (_, sel) = layers_p(s, p).ok()?;
        sel.iter().filter_map(|id| comp.layer(*id)).find_map(video_lane)
    };
    let lane = match p.get("lane").and_then(Value::as_u64) {
        Some(n) => u16::try_from(n).map_err(|_| bad(CMD, "lane: a video track (0 = V1)"))?,
        None => first_clip.or_else(sel_lane).ok_or_else(|| bad(CMD, "give `lane` (the picture track, 0 = V1) or a picture `clip`"))?,
    };
    let mut base: Vec<&Layer> =
        comp.layers.iter().filter(|l| video_lane(l) == Some(lane) && !l.switches.locked && !edit_sequence::is_bus(l) && l.out_point > l.in_point).collect();
    base.sort_by_key(|l| l.in_point);
    let (Some(a), Some(b)) = (base.iter().map(|l| l.in_point).min(), base.iter().map(|l| l.out_point).max()) else {
        return Err(bad(CMD, format!("no unlocked clip on V{} to cut", u32::from(lane) + 1)));
    };
    let mut srcs = vec![];
    for (k, v) in voices.iter().enumerate() {
        let ids: Vec<LayerId> = match v {
            Voice::Speaker(_) => {
                srcs.push(None);
                continue;
            }
            Voice::Lane(n) => comp.layers.iter().filter(|l| l.clip.as_ref().and_then(|m| m.audio) == Some(*n)).map(|l| l.id).collect(),
            Voice::Clips(ids) => ids.clone(),
        };
        // Only listened to: locked clips count (`heard_sources`).
        let found = if ids.is_empty() { vec![] } else { heard_sources(&s.project, comp, &ids) };
        if found.is_empty() {
            let at = match v {
                Voice::Lane(n) => format!("on A{}", u32::from(*n) + 1),
                _ => "among its voice clips".into(),
            };
            return Err(bad(CMD, format!("picture {}: no clip with sound {at}", k + 1)));
        }
        srcs.push(Some(found));
    }
    Ok(Setup { cid, lane, base: base.iter().map(|l| l.id).collect(), span: (a, b), pics, wide, voices, srcs })
}

fn all_sources(st: &Setup) -> Vec<Source> {
    st.srcs.iter().flatten().flatten().cloned().collect()
}

/// The last preview's speech activity, by what it depends on (the project
/// revision, the sequence, the voices, the level settings, the span): the dialog previews on every
/// setting change, and measuring a long sequence's levels took 30-40 ms an hour of sound each
/// time (a slider drag hitched). Apply always measures afresh.
static LAST_ACTIVITY: std::sync::Mutex<Option<(String, Activity)>> = std::sync::Mutex::new(None);

type Activity = Vec<Vec<(f64, f64)>>;

/// The shots, frame-snapped: (start, end, the picture's index or `None` for the wide one).
/// `cached`: reuse the last preview's activity when nothing it depends on changed.
fn shots(s: &Session, st: &Setup, p: &Value, cached: bool) -> Result<Vec<(Tick, Tick, Option<usize>)>> {
    let comp = s.project.comp(st.cid).ok_or(EngineError::NoComp)?;
    let (a, b) = (st.span.0.seconds(), st.span.1.seconds());
    // The voices' files and clips too: the store of measured levels is per file.
    let files = {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        for x in st.srcs.iter().flatten().flatten() {
            (&x.footage.path, x.track, x.layer.0, x.span.0.to_bits(), x.span.1.to_bits()).hash(&mut h);
        }
        h.finish()
    };
    let key = format!(
        "{}|{:p}|{files:x}|{}|{}|{}|{}|{}|{a}|{b}",
        s.revision,
        std::sync::Arc::as_ptr(&s.project),
        st.cid.0,
        json!([p.get("pictures"), p.get("captionTrack")]),
        p.get("threshold").unwrap_or(&Value::Null),
        p.get("margin").unwrap_or(&Value::Null),
        st.voices.len()
    );
    let hit = cached
        .then(|| LAST_ACTIVITY.lock().unwrap_or_else(std::sync::PoisonError::into_inner).as_ref().filter(|(k, _)| *k == key).map(|(_, v)| v.clone()))
        .flatten();
    let activity = match hit {
        Some(v) => v,
        None => {
            let v = activity(comp, st, p, a, b);
            *LAST_ACTIVITY.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some((key, v.clone()));
            v
        }
    };
    let plan = sc::plan(&activity, a, b, &opts_p(p, st.wide.is_some()));
    let fr = comp.frame_rate;
    shots_from(plan, st, fr)
}

/// Each voice's speech over `[a, b)` comp seconds.
fn activity(comp: &Comp, st: &Setup, p: &Value, a: f64, b: f64) -> Activity {
    let threshold = f_p(p, "threshold").filter(|v| v.is_finite()).map_or(-40.0, |v| v.clamp(-80.0, 0.0)) as f32;
    let margin = f_p(p, "margin").filter(|v| v.is_finite()).map_or(6.0, |v| v.clamp(0.0, 40.0)) as f32;
    let level_idx: Vec<usize> = (0..st.voices.len()).filter(|k| st.srcs.get(*k).is_some_and(Option::is_some)).collect();
    let levels: Vec<Vec<f32>> = level_idx.iter().filter_map(|k| st.srcs.get(*k)?.as_ref()).map(|x| sc::voice_levels(comp, x, a, b)).collect();
    let mut by_level = sc::dominant(&levels, a, threshold, margin).into_iter();
    let mut activity: Vec<Vec<(f64, f64)>> = vec![];
    for (k, v) in st.voices.iter().enumerate() {
        activity.push(match v {
            Voice::Speaker(id) => caption_track(comp, p).map(|t| sc::speaker_activity(comp, t, *id)).unwrap_or_default(),
            _ if level_idx.contains(&k) => by_level.next().unwrap_or_default(),
            _ => vec![],
        });
    }
    activity
}

fn shots_from(plan: Vec<sc::Shot>, st: &Setup, fr: effectcraft_time::FrameRate) -> Result<Vec<(Tick, Tick, Option<usize>)>> {
    let mut out: Vec<(Tick, Tick, Option<usize>)> = vec![];
    for sh in plan {
        let pick = match sh.pick {
            Pick::Speaker(i) => Some(i),
            Pick::Wide => None,
        };
        // Shots stay back to back: each starts where the last one ended, its end on a frame.
        let s0 = out.last().map_or(st.span.0, |l| l.1);
        let s1 = fr.snap_nearest(Tick::from_seconds_f64(sh.end)).clamp(s0, st.span.1);
        match out.last_mut() {
            _ if s1 <= s0 => {}
            Some(l) if l.2 == pick => l.1 = s1,
            _ => out.push((s0, s1, pick)),
        }
    }
    if let Some(l) = out.last_mut() {
        l.1 = st.span.1;
    }
    Ok(out)
}

fn shots_json(v: &[(Tick, Tick, Option<usize>)]) -> Value {
    json!(v.iter().map(|(a, b, k)| json!([a.seconds(), b.seconds(), k.map_or(json!("wide"), |k| json!(k))])).collect::<Vec<_>>())
}

/// `edit.cutToSpeaker`.
pub(super) fn cut_to_speaker(s: &mut Session, p: &Value) -> Result<Value> {
    let st = setup(s, p)?;
    let srcs = all_sources(&st);
    let preview = b_p(p, "preview").unwrap_or(false);
    if missing_seconds(&srcs) > 0.0 {
        if preview {
            return Ok(json!({"analysed": false, "missing": missing_seconds(&srcs)}));
        }
        let footage = s.footage.clone();
        let rate = s.project.settings.audio_sample_rate.clamp(8_000, 192_000);
        let wait = b_p(p, "wait").unwrap_or(false);
        let p = p.clone();
        return s.spawn_task("silence", "Cut to Active Speaker", wait, move |ctl| {
            super::super::cuts::analyse(footage.as_ref(), &srcs, rate, &|d, t| ctl.progress(d, t))?;
            let apply: Apply = Box::new(move |s: &mut Session| {
                let st = setup(s, &p)?;
                if missing_seconds(&all_sources(&st)) > 0.0 {
                    return Err(bad(CMD, "the voices' audio isn't measured (run edit.analyzeSilence on them first)"));
                }
                let mut r = apply(s, &st, &p)?;
                r["toast"] = json!(format!("Cut to the active speaker: {} cut(s)", r["cuts"].as_u64().unwrap_or(0)));
                Ok(r)
            });
            Ok(apply)
        });
    }
    if preview {
        let sh = shots(s, &st, p, true)?;
        return Ok(json!({"analysed": true, "cuts": sh.len().saturating_sub(1), "shots": shots_json(&sh)}));
    }
    apply(s, &st, p)
}

fn apply(s: &mut Session, st: &Setup, p: &Value) -> Result<Value> {
    let sh = shots(s, st, p, false)?;
    let comp = s.project.comp(st.cid).ok_or(EngineError::NoComp)?.clone();
    let with_pics: Vec<(Tick, Tick, Option<Pic>)> = sh
        .iter()
        .map(|(a, b, k)| {
            let pic = match k {
                Some(i) => st.pics.get(*i).copied(),
                None => st.wide,
            };
            (*a, *b, pic)
        })
        .collect();
    let plan = assignments(&comp, &st.base, &with_pics);
    let cuts: usize = plan.iter().map(|(_, v)| v.len().saturating_sub(1)).sum();
    // The picture clips on other tracks are hidden once their pictures are on this one.
    let shown: Vec<LayerId> = st
        .pics
        .iter()
        .chain(st.wide.iter())
        .flat_map(|x| match x {
            Pic::Clip(id) => vec![*id],
            Pic::Lane(n) => lane_clips(&comp, *n).iter().map(|l| l.id).collect(), // All of a camera's clips
            Pic::Item(_) => vec![],
        })
        .filter(|id| comp.layer(*id).and_then(video_lane).is_some_and(|l| l != st.lane))
        .collect();
    let changes = plan.iter().any(|(_, v)| v.iter().any(|x| x.2 != Assign::Keep));
    if !changes {
        return Ok(json!({"cuts": 0, "shots": shots_json(&sh), "pieces": [], "hidden": []}));
    }
    let cid = st.cid;
    let lane = st.lane;
    let r = super::super::app_more::grouped(s, "Cut to Active Speaker", |s| {
        // A joined clip that changes picture keeps its sound whole on its own track.
        let joined: Vec<u64> = plan
            .iter()
            .filter(|(id, v)| {
                v.iter().any(|x| x.2 != Assign::Keep) && comp.layer(*id).and_then(|l| l.clip.as_ref()).is_some_and(|m| m.video.is_some() && m.audio.is_some())
            })
            .map(|(id, _)| id.0)
            .collect();
        if !joined.is_empty() {
            // Hollistic (Detach Audio makes independent clips): linked, as before.
            s.execute("clip.detachAudio", json!({"comp": cid.0, "layers": joined, "keepLink": true}))?;
        }
        let hide: HashSet<LayerId> = shown.iter().copied().collect();
        let made = s.edit("Cut to Active Speaker", None, |proj, ui| {
            with_seq(proj, cid, true, |_, c, next| {
                let made = cut_pieces(c, &comp, &plan, &hide, next);
                ui.selected_layers = made.pieces.clone();
                Ok(made)
            })
        })?;
        for (item, layers) in &made.items {
            let layers: Vec<u64> = layers.iter().map(|l| l.0).collect();
            s.execute("clip.replace", json!({"comp": cid.0, "layers": layers, "item": item.0, "unlinked": true}))?;
        }
        Ok(made.pieces)
    })?;
    Ok(json!({
        "cuts": cuts,
        "lane": lane,
        "shots": shots_json(&sh),
        "pieces": r.iter().map(|l| l.0).collect::<Vec<_>>(),
        "hidden": shown.iter().map(|l| l.0).collect::<Vec<_>>(),
    }))
}
