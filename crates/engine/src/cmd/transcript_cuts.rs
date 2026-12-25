//! text-based editing from the Transcript panel and Find highlights.
//!
//! Hollistic: editing by the words needs no captions. Without `track` these commands read the
//! clips' own transcripts (`effectcraft_captions::stream::clip_streams`), the words the Transcript
//! panel (Window ▸ Transcript) shows; with `track`, a caption track's words.
//!
//! - `transcript.words`: the words of every clip in paragraphs, and the clips with sound that have
//!   no transcript yet (`effectcraft_cuts::transcript_view`; [`doc`] is the same for the panel).
//! - `edit.cutWords`: cut the selected words out of the video (Cut from video) or keep only them
//!   (Keep only this). The words → clips and ranges are `effectcraft_cuts::text_cut`; the cut is
//!   `edit.applyCuts`' engine (ripple All, one-frame audio fades or the chosen join), one undo step;
//!   captions follow their words.
//! - `captions.findHighlights`: the strongest 15-60 s stretches of the words
//!   (`effectcraft_captions::highlights`), ranked.
//! - `edit.rangeToSequence`: a copy of the comp cut to one range (a highlight's "Send to new
//!   sequence"), opened; one undo step, nothing left behind on an error.

use std::collections::HashSet;
use std::sync::Arc;

use effectcraft_captions::highlights::{self, HWord, Opts};
use effectcraft_captions::stream::{clip_transcript, clips_track, streams};
use effectcraft_cuts::text_cut::word_cut;
pub use effectcraft_cuts::transcript_view::{Doc, Para, Word};
use effectcraft_project::captions::{CaptionTrack, SourceKey};
use effectcraft_project::{Comp, ItemId, LayerId, Project};
use effectcraft_time::Tick;
use serde_json::{Value, json};

use super::captions::{track_id, word_spans};
use super::cuts::{CutOpts, apply_cuts, apply_cuts_traced, apply_p, join_p};
use super::{CommandSpec, b_p, bad, comp_id, f_p, has_comp, str_p};
use crate::{EngineError, Result, Session, cmd};

/// Hollistic: the Transcript panel's words of comp `cid` (None: not a composition).
pub fn doc(p: &Project, cid: ItemId) -> Option<Doc> {
    Some(effectcraft_cuts::transcript_view::doc(p, p.comp(cid)?))
}

/// Hollistic: the words a command reads: caption track `track` when the params name one (it must
/// exist), else the clips' own transcripts ([`clips_track`]).
fn words_track(s: &Session, p: &Value, cid: ItemId, comp: &Comp, cmd: &str) -> Result<(Option<u64>, CaptionTrack)> {
    match p.get("track") {
        // the speakers (Find Speakers) live on the caption track: take them
        // from the first track that has any, so sentences break at a change of speaker.
        // Follow-up review: the first whose speakers are on a clip the sequence plays (a track keeps
        // the ids of clips since removed), else the first with any.
        None | Some(Value::Null) => {
            let mut t = clips_track(comp);
            let played: Vec<SourceKey> = comp.layers.iter().filter_map(|l| clip_transcript(&s.project, l).map(|x| x.0)).collect();
            let tracks = comp.captions.as_ref().map(|c| c.tracks.as_slice()).unwrap_or_default();
            let src =
                tracks.iter().find(|t| t.speaker_ids.iter().any(|x| played.contains(&x.source))).or_else(|| tracks.iter().find(|t| !t.speaker_ids.is_empty()));
            if let Some(src) = src {
                t.speaker_ids = src.speaker_ids.clone();
                t.speakers = src.speakers.clone();
            }
            Ok((None, t))
        }
        Some(_) => {
            let tid = track_id(s, p, cid, cmd)?;
            let t = comp.captions.as_ref().and_then(|c| c.track(tid)).ok_or_else(|| bad(cmd, format!("no caption track {tid}")))?;
            Ok((Some(tid), t.clone()))
        }
    }
}

/// `transcript.words {comp?, text?}`.
fn words(s: &mut Session, p: &Value) -> Result<Value> {
    let cid = comp_id(s, p)?;
    let d = doc(&s.project, cid).ok_or(EngineError::NoComp)?;
    let text_only = b_p(p, "text").unwrap_or(false);
    let paras: Vec<Value> = d
        .paras
        .iter()
        .map(|para| {
            let mut v = json!({"source": para.source, "clip": para.clip.0, "start": para.start(), "end": para.end()});
            if text_only {
                v["text"] = json!(para.words.iter().map(|w| w.text.as_str()).collect::<Vec<_>>().join(" "));
            } else {
                v["words"] = para
                    .words
                    .iter()
                    .map(|w| json!({"text": w.text, "start": w.start, "end": w.end, "media": w.media, "conf": w.conf, "filler": w.filler}))
                    .collect();
            }
            v
        })
        .collect();
    Ok(json!({
        "comp": cid.0,
        "clips": d.clips,
        "words": d.words(),
        "untranscribed": d.untranscribed.iter().map(|l| l.0).collect::<Vec<_>>(),
        "paragraphs": paras,
    }))
}

/// `edit.cutWords {comp?, track?, words, at?, keep?, apply?, join?}`.
fn cut_words(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "edit.cutWords";
    let cid = comp_id(s, p)?;
    let w = p.get("words").ok_or_else(|| bad(CMD, "missing `words`: {source, from, to} or a list of them (media seconds, as captions.applyTheme takes)"))?;
    let mut spans = vec![];
    match w.as_array() {
        Some(list) if list.is_empty() => return Err(bad(CMD, "words: an empty list")),
        Some(list) => {
            for x in list {
                spans.extend(word_spans(CMD, x)?);
            }
        }
        None => spans = word_spans(CMD, w)?,
    }
    let at = match p.get("at") {
        None | Some(Value::Null) => None,
        Some(v) => {
            let n = |i: usize| v.get(i).and_then(Value::as_f64).filter(|x| x.is_finite());
            match (n(0), n(1)) {
                (Some(a), Some(b)) if a <= b => Some((Tick::from_seconds_f64(a), Tick::from_seconds_f64(b))),
                _ => return Err(bad(CMD, "at: [start, end] in comp seconds")),
            }
        }
    };
    let keep = b_p(p, "keep").unwrap_or(false);
    let opts = CutOpts { apply: apply_p(CMD, p)?, join: join_p(CMD, p)?, marker: if keep { "keep".into() } else { "cut".into() } };
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let (_, track) = words_track(s, p, cid, comp, CMD)?;
    let wc = word_cut(&s.project, comp, &track, &spans, at, keep);
    if wc.words == 0 || wc.targets.is_empty() {
        return Err(bad(CMD, "no clip plays these words (they were cut already, or the clip is muted or gone)"));
    }
    // A clip linked to a locked one (the picture of the words on a locked track) would
    // be cut alone and slide out of sync with it: refused (a locked clip on its own, a music bed
    // under the mix's words, is only left alone, as the cut engine does).
    if comp.edit.is_some()
        && wc.targets.iter().any(|t| {
            let group = effectcraft_sequence_edit::expand_links(comp, &[*t]);
            let locked = |l: &&effectcraft_project::Layer| l.switches.locked;
            let ls: Vec<_> = group.iter().filter_map(|id| comp.layer(*id)).collect();
            ls.iter().any(locked) && !ls.iter().all(locked)
        })
    {
        return Err(bad(CMD, "the clip playing these words is linked to a clip on a locked track: unlock it first (cutting one would slide them out of sync)"));
    }
    if wc.ranges.is_empty() {
        return Ok(json!({"cuts": 0, "removed": 0.0, "words": wc.words, "toast": "Nothing to cut: the words fill their clip"}));
    }
    let r = apply_cuts(s, cid, &wc.targets, &wc.ranges, &opts, if keep { "Keep Only Words" } else { "Cut Words" })?;
    if r.cuts == 0 {
        return Err(bad(CMD, "nothing was cut (the clips playing these words are locked)"));
    }
    Ok(json!({
        "cuts": r.cuts,
        "removed": r.removed.seconds(),
        "words": wc.words,
        "layers": wc.targets.iter().map(|l| l.0).collect::<Vec<_>>(),
        "ranges": wc.ranges.iter().map(|(a, b)| [a.seconds(), b.seconds()]).collect::<Vec<_>>(),
    }))
}

/// Most characters of a highlight's text in the answer.
const TEXT_CHARS: usize = 400;

/// `captions.findHighlights {comp?, track?, min?, max?, count?}`.
fn find_highlights(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "captions.findHighlights";
    let cid = comp_id(s, p)?;
    let d = Opts::default();
    let num = |k: &str, lo: f64, hi: f64, def: f64| f_p(p, k).filter(|v| v.is_finite()).map(|v| v.clamp(lo, hi)).unwrap_or(def);
    let min = num("min", 1.0, 600.0, d.min);
    let o = Opts { min, max: num("max", min, 1200.0, d.max.max(min)), count: num("count", 1.0, 50.0, d.count as f64) as usize };
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let (tid, track) = words_track(s, p, cid, comp, CMD)?;
    let mut words: Vec<_> = streams(&s.project, comp, &track).into_iter().flat_map(|st| st.words).collect();
    words.sort_by_key(|w| (w.start, w.end));
    let hw: Vec<HWord> =
        words.iter().map(|w| HWord { text: &w.text, start: w.start.seconds(), end: w.end.seconds(), speaker: w.speaker, level: w.level }).collect();
    let found = highlights::find(&hw, &o);
    let list: Vec<Value> = found
        .iter()
        .map(|h| {
            let mut text = words.get(h.first..=h.last).unwrap_or_default().iter().map(|w| w.text.as_str()).collect::<Vec<_>>().join(" ");
            if text.chars().count() > TEXT_CHARS {
                text = text.chars().take(TEXT_CHARS).collect::<String>() + "…";
            }
            json!({"start": h.start, "end": h.end, "seconds": h.end - h.start, "score": (h.score * 1000.0).round() / 1000.0, "words": h.last + 1 - h.first, "text": text})
        })
        .collect();
    let mut out = json!({"comp": cid.0, "track": tid, "min": o.min, "max": o.max, "highlights": list});
    if found.is_empty() {
        out["toast"] = json!(if words.is_empty() {
            "No highlights: there are no transcribed words".to_string()
        } else {
            format!("No highlights: no run of whole sentences lasts {:.0}-{:.0} s", o.min, o.max)
        });
    }
    Ok(out)
}

/// `edit.rangeToSequence {comp?, start, end, name?}`.
fn range_to_sequence(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "edit.rangeToSequence";
    let cid = comp_id(s, p)?;
    let secs = |k: &str| f_p(p, k).filter(|v| v.is_finite()).ok_or_else(|| bad(CMD, format!("missing `{k}` (comp seconds)")));
    let (a, b) = (secs("start")?.max(0.0), secs("end")?);
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let fr = comp.frame_rate;
    let (a, b) = (fr.snap(Tick::from_seconds_f64(a)), fr.snap(Tick::from_seconds_f64(b)).min(comp.duration));
    if b <= a {
        return Err(bad(CMD, "the range is empty (or starts after the composition's end)"));
    }
    let base = s.project.item(cid).map(|i| i.name.clone()).unwrap_or_default();
    let name = match str_p(p, "name").map(str::trim).filter(|n| !n.is_empty()) {
        Some(n) => n.to_string(),
        None => s.project.unique_item_name(&format!("{base} {}", stamp(a.seconds())), |_| false),
    };
    // As `sequence.makeVersion`: a failure puts the project, history and state back.
    let (snap, history, state) = (s.project.clone(), s.history.clone(), s.state.clone());
    let event_mark = s.events.len();
    let copy = match build_range(s, cid, (a, b), &name) {
        Ok(copy) => copy,
        Err(e) => {
            if !Arc::ptr_eq(&s.project, &snap) {
                let edited = crate::commands::text_edit::active_editor_snapshot(s);
                s.project = snap.clone();
                s.history = history;
                s.state = state;
                s.events.truncate(event_mark);
                s.sanitize_after_replacement(edited.as_ref());
                s.bump();
            }
            return Err(e);
        }
    };
    // One step back to `snap` on the user's own history (`fold_undo`;
    // `collapse_undo` can't once the undo-levels limit has trimmed `snap`'s step).
    s.fold_undo("New Sequence from Range", &snap, history);
    s.open_comp(copy);
    Ok(json!({"sequence": copy.0, "name": name, "start": a.seconds(), "end": b.seconds(), "seconds": (b - a).seconds()}))
}

/// `m:ss` of `secs`.
fn stamp(secs: f64) -> String {
    let t = secs.max(0.0).round() as u64;
    format!("{}m{:02}s", t / 60, t % 60)
}

fn build_range(s: &mut Session, cid: ItemId, (a, b): (Tick, Tick), name: &str) -> Result<ItemId> {
    let r = s.execute("project.duplicate", json!({"items": [cid.0]}))?;
    let copy = r["items"].get(0).and_then(Value::as_u64).map(ItemId).ok_or_else(|| EngineError::Other("the composition could not be copied".into()))?;
    // Everything outside the range goes, locked tracks and clips too (the copy is only that range):
    // unlocked for the cut, locked again after it.
    let mut locked_tracks: Vec<(bool, usize)> = vec![];
    // The clips with their own lock; after the cut each piece is traced back to its clip
    // (`apply_cuts_traced`), so a lookalike (the same take, the same name) stays unlocked.
    let mut own_locked: HashSet<LayerId> = HashSet::new();
    s.edit("Rename", None, |proj, _| {
        proj.item_mut(copy).ok_or(EngineError::NoComp)?.name = name.to_string();
        let c = proj.comp_mut(copy).ok_or(EngineError::NoComp)?;
        if let Some(e) = c.edit.as_mut() {
            for (audio, tracks) in [(false, &mut e.video_tracks), (true, &mut e.audio_tracks)] {
                for (i, t) in tracks.iter_mut().enumerate().filter(|(_, t)| t.locked) {
                    t.locked = false;
                    locked_tracks.push((audio, i));
                }
            }
        }
        for l in c.layers.iter_mut() {
            // A clip's own lock (a locked track's override keeps the clip's own value aside).
            let own = l.clip.as_mut().and_then(|m| m.own_locked.take()).unwrap_or(l.switches.locked);
            if own {
                own_locked.insert(l.id);
            }
            l.switches.locked = false;
        }
        Ok(())
    })?;
    let comp = s.project.comp(copy).ok_or(EngineError::NoComp)?;
    let targets: Vec<LayerId> = comp.layers.iter().filter(|l| l.caption.is_none()).map(|l| l.id).collect();
    let begin = comp.layers.iter().map(|l| l.in_point).min().unwrap_or(Tick::ZERO).min(Tick::ZERO);
    let end = comp.layers.iter().map(|l| l.out_point).max().unwrap_or(comp.duration).max(comp.duration);
    let ranges: Vec<(Tick, Tick)> = [(begin, a), (b, end)].into_iter().filter(|(x, y)| y > x).collect();
    let (_, origin) = apply_cuts_traced(s, copy, &targets, &ranges, &CutOpts::default(), "Cut to Range")?;
    let len = b - a;
    s.edit("Lock", None, |proj, _| {
        let c = proj.comp_mut(copy).ok_or(EngineError::NoComp)?;
        c.duration = len;
        c.work_area = (Tick::ZERO, len);
        for l in c.layers.iter_mut().filter(|l| own_locked.contains(origin.get(&l.id).unwrap_or(&l.id))) {
            l.switches.locked = true;
        }
        if let Some(e) = c.edit.as_mut() {
            for &(audio, i) in &locked_tracks {
                if let Some(t) = if audio { e.audio_tracks.get_mut(i) } else { e.video_tracks.get_mut(i) } {
                    t.locked = true;
                }
            }
        }
        Ok(())
    })?;
    Ok(copy)
}

pub fn specs() -> Vec<CommandSpec> {
    vec![
        // Hollistic: the Transcript panel's words, for agents.
        crate::query!(
            "transcript.words",
            "Transcript Words",
            "{comp?, text? (true: each paragraph's text instead of its words)} → {clips, words, untranscribed: [layer ids with sound and no transcript], paragraphs: [{source, clip, start, end, words: [{text, start, end (comp s), media (media s, what edit.cutWords' words name), conf, filler}]}]} (every clip's own transcript; transcribe with captions.generate {caption: false})",
            words
        ),
        cmd!(
            "edit.cutWords",
            "Cut Words",
            [],
            None,
            "{comp?, track? (a caption track's words; default: the clips' own transcripts, as transcript.words lists them), words: {source, from, to} | [..] (media seconds, the first and last word's start, as transcript.words' `media` and captions.applyTheme's target.words), at?: [start, end] (comp seconds: which use of the take), keep? (false: cut the words; true: keep only them, cutting the rest of their clips), apply?: delete|disable|markers, join?: jump|punchIn|dissolve}",
            has_comp,
            cut_words
        ),
        crate::query!(
            "captions.findHighlights",
            "Find Highlights",
            "{comp?, track? (a caption track's words; default: the clips' own transcripts), min? (s, 15), max? (s, 60), count? (5)} → {highlights: [{start, end, seconds, score, words, text}]} (best first, whole sentences)",
            find_highlights
        ),
        cmd!(
            "edit.rangeToSequence",
            "New Sequence from Range",
            [],
            None,
            "{comp?, start, end (comp seconds), name?} → {sequence, name}: a copy of the composition cut to the range, opened",
            has_comp,
            range_to_sequence
        ),
    ]
}
