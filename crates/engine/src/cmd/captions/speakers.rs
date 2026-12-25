//! Who is talking: `captions.{findSpeakers, renameSpeaker, setSpeaker,
//! setSpeakerOptions}`.
//!
//! Find Speakers cuts the track's transcribed words into speech turns
//! (`effectcraft_captions::speakers::turns`), has the speech recogniser seam embed each turn's
//! audio (the ML worker's `speakerEmbed`), clusters the embeddings of **all** the track's sources
//! together (so a speaker keeps one id across clips) and writes the ids and the names into the
//! track (`CaptionTrack::speaker_ids`; `CaptionTrack::speakers`), as one undo
//! step: another comp or track over the same clips keeps its own. The
//! captions follow through the sync (page breaks at a change, name prefixes, dashes, the speaker
//! rule). Overlapping speech goes to the dominant turn: there is no overlap detection.

use std::sync::Arc;

use effectcraft_captions::clean;
use effectcraft_captions::speakers::{self, MAX_SPEAKERS, Voice};
use effectcraft_captions::speech;
use effectcraft_project::captions::{CaptionTrack, SourceKey, Speaker, SpeakerLabel, Task};
use effectcraft_project::{ItemId, ItemKind, Project};
use effectcraft_time::Tick;
use serde_json::{Value, json};

use super::{Need, caps, has_captions, quiet, read_span, track_id, track_mut, word_spans};
use crate::commands::{CommandSpec, b_p, bad, comp_id, layers_p, str_p};
use crate::{EngineError, Result, Session, cmd};
use effectcraft_captions::speaker_sources::{Src, plan_sources, transcript_of};

/// Seconds of audio read and embedded at a time: a long interview is done in windows of this
/// length, so the audio held in memory stays small.
const WINDOW: f64 = 1800.0;

/// A translating track's words are the translation's (Whisper-attention starts),
/// not the footage transcript's, so the speakers stay with its source track
/// (`translate::translation_track` clears them): Find Speakers and Set Speaker refuse it.
fn refuse_translation(s: &Session, cid: ItemId, tid: u64, cmd: &str, what: &str) -> Result<()> {
    let translating = caps(&s.project, cid).and_then(|c| c.track(tid)).is_some_and(|t| t.task == Task::Translate);
    if translating { Err(bad(cmd, format!("this track is a translation: {what} on its source track"))) } else { Ok(()) }
}

/// `captions.findSpeakers`.
fn find_speakers(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "captions.findSpeakers";
    let cid = comp_id(s, p)?;
    let tid = track_id(s, p, cid, CMD)?;
    refuse_translation(s, cid, tid, CMD, "run Find Speakers")?;
    let max = p.get("max").and_then(Value::as_u64).map_or(MAX_SPEAKERS, |m| (m as usize).clamp(1, MAX_SPEAKERS));
    let (srcs, skipped) = plan_sources(&s.project, cid, tid).ok_or(EngineError::NoComp)?;
    let total: usize = srcs.iter().map(|x| x.turns.len()).sum();
    if total == 0 {
        let why = if skipped > 0 {
            "the track's words come from a mix transcript (no audio file to listen to)"
        } else {
            "the track has no transcribed speech yet (Auto Captions first)"
        };
        return Err(bad(CMD, why));
    }
    let rec = speech::recognizer().ok_or_else(|| {
        bad(CMD, "telling speakers apart isn't available here (it runs in Hollistic's AI helper, which only the Hollistic app and its command-line tool start)")
    })?;
    rec.check().map_err(|e| bad(CMD, e))?;
    let footage = s.footage.clone();
    let rate = s.project.settings.audio_sample_rate.clamp(8_000, 192_000);
    let wait = b_p(p, "wait").unwrap_or(false);
    let files: Vec<(ItemId, String)> = srcs.iter().map(|x| (x.item, x.footage.path.clone())).collect();
    let srcs = Arc::new(srcs);
    let work = srcs.clone();
    s.spawn_task("captions", "Find Speakers", wait, move |ctl| {
        let dir = std::env::temp_dir().join("effectcraft-speech");
        std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        let mut embeddings: Vec<Vec<Vec<f32>>> = vec![];
        let mut done = 0usize;
        for src in work.iter() {
            let need = Need { item: src.item, footage: src.footage.clone(), track: src.audio_track, spans: vec![] };
            let mut got: Vec<Vec<f32>> = Vec::with_capacity(src.turns.len());
            let mut at = 0;
            while at < src.turns.len() {
                // The next window of turns: their embedding spans within WINDOW seconds.
                let from = src.turns.get(at).map_or(0.0, |t| t.embed.0);
                let mut end = at;
                while src.turns.get(end).is_some_and(|t| end == at || t.embed.1 - from <= WINDOW) {
                    end += 1;
                }
                let chunk = src.turns.get(at..end).unwrap_or_default();
                let a = chunk.iter().map(|t| t.embed.0).fold(f64::INFINITY, f64::min).max(0.0);
                let b = chunk.iter().map(|t| t.embed.1).fold(0.0, f64::max).max(a + 0.1);
                let pcm = read_span(footage.as_ref(), &need, Tick::from_seconds_f64(a), Tick::from_seconds_f64(b), rate, &|_| !ctl.cancelled())
                    .ok_or_else(|| crate::render_queue::CANCELLED.to_string())?;
                let wav = dir.join(format!("speakers-{}-{}-{}.wav", src.item.0, a as u64, std::process::id()));
                let file = super::TempWav(wav);
                std::fs::write(&file.0, crate::commands::captions::wav_bytes(&pcm, clean::RATE)).map_err(|e| format!("{}: {e}", file.0.display()))?;
                drop(pcm);
                let spans: Vec<[f64; 2]> = chunk.iter().map(|t| [t.embed.0 - a, t.embed.1 - a]).collect();
                let base = done + got.len();
                let part = rec.speaker_embed(&file.0, &spans, &|f, m| {
                    if !m.is_empty() {
                        ctl.message(m.to_string());
                    }
                    ctl.progress((((base as f64 + f.clamp(0.0, 1.0) * spans.len() as f64) / total as f64) * 1000.0) as u64, 1000)
                })?;
                if ctl.cancelled() {
                    return Err(crate::render_queue::CANCELLED.to_string());
                }
                got.extend(part);
                at = end;
            }
            done += got.len();
            embeddings.push(got);
        }
        // All the turns, in the order they play in the comp: the speakers come out numbered by
        // first appearance there.
        let mut order: Vec<(Tick, usize, usize)> = vec![];
        for (si, src) in work.iter().enumerate() {
            order.extend(src.played.iter().enumerate().map(|(ti, at)| (*at, si, ti)));
        }
        order.sort();
        let voices: Vec<Voice> = order
            .iter()
            .filter_map(|&(_, si, ti)| Some(Voice { embedding: embeddings.get(si)?.get(ti)?, seconds: work.get(si)?.turns.get(ti)?.seconds() }))
            .collect();
        let labels = speakers::cluster(&voices, max);
        // (source, turn) → speaker id (1 and up).
        let mut ids: Vec<Vec<u32>> = work.iter().map(|x| vec![0; x.turns.len()]).collect();
        for (&(_, si, ti), l) in order.iter().zip(&labels) {
            if let Some(slot) = ids.get_mut(si).and_then(|v| v.get_mut(ti)) {
                *slot = *l as u32 + 1;
            }
        }
        let count = labels.iter().max().map_or(0, |m| m + 1);
        let apply: crate::jobs::Apply = Box::new(move |s: &mut Session| apply_speakers(s, cid, tid, &work, &ids, count, &files));
        Ok(apply)
    })
}

/// The edit Find Speakers ends with (one undo step): the ids and the speakers into the track
/// (the transcripts' words aren't touched).
fn apply_speakers(s: &mut Session, cid: ItemId, tid: u64, srcs: &[Src], ids: &[Vec<u32>], count: usize, files: &[(ItemId, String)]) -> Result<Value> {
    if caps(&s.project, cid).and_then(|c| c.track(tid)).is_none() {
        return Ok(json!({"toast": "Find Speakers stopped: the caption track was removed"}));
    }
    // Footage replaced meanwhile isn't labelled with the old file's speakers.
    let same_file = |p: &Project, item: ItemId| match p.item(item).map(|i| &i.kind) {
        Some(ItemKind::Footage(f)) => files.iter().find(|x| x.0 == item).is_none_or(|x| x.1 == f.path),
        _ => false,
    };
    quiet(s, "Find Speakers", |proj, _| {
        for (src, turn_ids) in srcs.iter().zip(ids) {
            if !same_file(proj, src.item) {
                continue;
            }
            let Some(words) = transcript_of(proj, cid, src.key) else { continue };
            let mut got: Vec<(Tick, Tick, u32)> = vec![];
            for (turn, id) in src.turns.iter().zip(turn_ids) {
                for start in src.starts.get(turn.words.clone()).unwrap_or_default() {
                    if let Some(w) = words.find(*start).and_then(|i| words.words.get(i)) {
                        got.push((w.start, w.end, *id));
                    }
                }
            }
            // The ids are per run: words from an earlier one (also outside the track's clips) go.
            track_mut(proj, cid, tid)?.edit_speaker_ids(src.key, |m| {
                m.clear();
                m.extend(got.into_iter().map(|(s, e, id)| (s, (e, id))));
            });
        }
        let t = track_mut(proj, cid, tid)?;
        t.speakers = (1..=count as u32).map(|id| Speaker { id, name: Speaker::default_name(id) }).collect();
        Ok(())
    })?;
    let turns: usize = srcs.iter().map(|x| x.turns.len()).sum();
    Ok(json!({"track": tid, "speakers": count, "turns": turns, "toast": format!("{count} {} found", if count == 1 { "speaker" } else { "speakers" })}))
}

/// The speaker id a command names: a number, or `"new"` (one past the track's highest), or null.
fn speaker_p(cmd: &str, p: &Value, t: &CaptionTrack) -> Result<Option<u32>> {
    match p.get("speaker") {
        None => Err(bad(cmd, "missing `speaker` (an id, \"new\", or null for none)")),
        Some(Value::Null) => Ok(None),
        Some(Value::String(x)) if x == "new" => Ok(Some(t.speakers.iter().map(|s| s.id).max().unwrap_or(0) + 1)),
        Some(v) => {
            v.as_u64().and_then(|x| u32::try_from(x).ok()).filter(|x| *x > 0).map(Some).ok_or_else(|| bad(cmd, "speaker: an id (1 and up), \"new\", or null"))
        }
    }
}

/// `captions.renameSpeaker`.
fn rename_speaker(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "captions.renameSpeaker";
    let cid = comp_id(s, p)?;
    let tid = track_id(s, p, cid, CMD)?;
    let t = caps(&s.project, cid).and_then(|c| c.track(tid)).ok_or_else(|| bad(CMD, format!("no caption track {tid}")))?;
    let id = speaker_p(CMD, p, t)?.ok_or_else(|| bad(CMD, "speaker: an id"))?;
    if !t.speakers.iter().any(|x| x.id == id) {
        return Err(bad(CMD, format!("the track has no speaker {id} (captions.info lists its speakers)")));
    }
    let name = str_p(p, "name").ok_or_else(|| bad(CMD, "missing `name`"))?;
    // One line, no longer than a caption would take: and an empty name is the default again.
    let name: String = name.split_whitespace().collect::<Vec<_>>().join(" ").chars().take(60).collect();
    let name = if name.is_empty() { Speaker::default_name(id) } else { name };
    quiet(s, "Rename Speaker", |proj, _| {
        if let Some(x) = track_mut(proj, cid, tid)?.speakers.iter_mut().find(|x| x.id == id) {
            x.name = name.clone();
        }
        Ok(())
    })?;
    Ok(json!({"track": tid, "speaker": id, "name": name}))
}

/// `captions.setSpeaker`.
fn set_speaker(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "captions.setSpeaker";
    let cid = comp_id(s, p)?;
    let tid = track_id(s, p, cid, CMD)?;
    refuse_translation(s, cid, tid, CMD, "set speakers")?;
    let t = caps(&s.project, cid).and_then(|c| c.track(tid)).ok_or_else(|| bad(CMD, format!("no caption track {tid}")))?;
    let speaker = speaker_p(CMD, p, t)?;
    let mut spans: Vec<(SourceKey, Tick, Tick)> = vec![];
    match p.get("words") {
        None | Some(Value::Null) => {}
        Some(Value::Array(list)) => {
            for w in list {
                spans.extend(word_spans(CMD, w)?);
            }
        }
        Some(w) => spans.extend(word_spans(CMD, w)?),
    }
    if p.get("layers").is_some() {
        let (_, layers) = layers_p(s, p)?;
        let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
        // The track planned once (not once per caption), and a caption runs
        // to its last token's last word (`media_last`: "five dollars." shown as "$5." is two).
        let specs = effectcraft_captions::sync::plan(&s.project, comp, t);
        for l in layers {
            let Some(m) = comp.layer(l).and_then(|x| x.caption.as_ref()).filter(|m| m.track == tid) else { continue };
            if let Some(spec) = specs.iter().find(|x| x.key == m.key)
                && let (Some(a), Some(b)) = (spec.tokens.first(), spec.tokens.last())
            {
                spans.push((spec.source, a.media, b.media_last));
            }
        }
    }
    if spans.is_empty() {
        return Err(bad(CMD, "give `words` ({source | item, from, to} in media seconds, or a list) or `layers` (captions: all their words)"));
    }
    let in_span = |source: SourceKey, start: Tick| spans.iter().any(|&(x, a, b)| x == source && start >= a && start <= b);
    let count_in = |p: &Project, source: SourceKey| -> usize {
        let t = match source {
            SourceKey::Footage { item, track } => match p.item(item).map(|i| &i.kind) {
                Some(ItemKind::Footage(f)) => f.transcripts.get(&track).map(Arc::as_ref),
                _ => None,
            },
            SourceKey::Mix => p.comp(cid).and_then(|c| c.captions.as_ref()).and_then(|c| c.mix.as_deref()),
        };
        t.map_or(0, |t| t.words.iter().filter(|w| in_span(source, w.start)).count())
    };
    let mut sources: Vec<SourceKey> = spans.iter().map(|x| x.0).collect();
    sources.sort();
    sources.dedup();
    let n: usize = sources.iter().map(|k| count_in(&s.project, *k)).sum();
    if n == 0 {
        return Err(bad(CMD, "no words of the transcript start in the given spans"));
    }
    quiet(s, "Set Speaker", |proj, _| {
        // On the track (the transcripts' words aren't touched).
        for source in &sources {
            let Some(words) = transcript_of(proj, cid, *source) else { continue };
            let words: Vec<(Tick, Tick)> = words.words.iter().filter(|w| in_span(*source, w.start)).map(|w| (w.start, w.end)).collect();
            track_mut(proj, cid, tid)?.edit_speaker_ids(*source, |m| {
                for &(a, b) in &words {
                    // Ids an earlier word left under this one go with it.
                    m.retain(|s, (e, _)| *s == a || !(*s < b && *e > a));
                    match speaker {
                        Some(id) => m.insert(a, (b, id)),
                        None => m.remove(&a),
                    };
                }
            });
        }
        // A speaker the track didn't list yet is added (in id order), named "Speaker N".
        if let Some(id) = speaker {
            let t = track_mut(proj, cid, tid)?;
            if !t.speakers.iter().any(|x| x.id == id) {
                t.speakers.push(Speaker { id, name: Speaker::default_name(id) });
                t.speakers.sort_by_key(|x| x.id);
            }
        }
        Ok(())
    })?;
    Ok(json!({"track": tid, "speaker": speaker, "words": n}))
}

/// `captions.setSpeakerOptions`.
fn set_speaker_options(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "captions.setSpeakerOptions";
    let cid = comp_id(s, p)?;
    let tid = track_id(s, p, cid, CMD)?;
    let label = match str_p(p, "label") {
        None => None,
        Some("off") => Some(SpeakerLabel::Off),
        Some("prefix") => Some(SpeakerLabel::Prefix),
        Some(other) => return Err(bad(CMD, format!("label: off | prefix, not `{other}`"))),
    };
    let (break_on_change, dashes) = (b_p(p, "breakOnChange"), b_p(p, "dashes"));
    if label.is_none() && break_on_change.is_none() && dashes.is_none() {
        return Err(bad(CMD, "give `label`, `breakOnChange` or `dashes`"));
    }
    let now = quiet(s, "Speaker Options", |proj, _| {
        let t = track_mut(proj, cid, tid)?;
        if let Some(l) = label {
            t.speaker_opts.label = l;
        }
        if let Some(b) = break_on_change {
            t.speaker_opts.break_on_change = b;
        }
        if let Some(d) = dashes {
            t.speaker_opts.dashes = d;
        }
        Ok(t.speaker_opts)
    })?;
    Ok(json!({"track": tid, "speakerOpts": serde_json::to_value(now).unwrap_or_default()}))
}

pub(super) fn specs() -> Vec<CommandSpec> {
    vec![
        cmd!(
            "captions.findSpeakers",
            "Find Speakers",
            [],
            None,
            "{comp?, track?, max? (the most speakers, 1–8; default 8), wait?} → {track, speakers, turns}. Tells the track's voices apart (a background job, with progress; Cancel changes nothing): the transcribed words are cut into speech turns, the ML worker's voice model embeds each turn, and the turns of all the track's clips are clustered together, so a speaker keeps one id across clips. Writes each word's speaker and \"Speaker N\" names into the track (the transcripts aren't touched; the track's earlier ids for those sources go), as one undo step. Needs the ecapa-voxceleb model (the Speaker finder add-on, Help ▸ AI Add-ons); renamed speakers are named again",
            has_captions,
            find_speakers
        ),
        cmd!(
            "captions.renameSpeaker",
            "Rename Speaker",
            [],
            None,
            "{comp?, track?, speaker (id), name} → {track, speaker, name}. An empty name is \"Speaker N\" again; the name shows in the Transcript tab and in the captions' name prefix; one undo step",
            has_captions,
            rename_speaker
        ),
        cmd!(
            "captions.setSpeaker",
            "Set Speaker",
            [],
            None,
            "{comp?, track?, speaker (id | \"new\" | null: none), words?: {source | item, from, to} (media seconds) | [..], layers? (all the words of these captions)} → {track, speaker, words}. Gives those transcript words that speaker (a new id is added to the track as \"Speaker N\"); one undo step",
            has_captions,
            set_speaker
        ),
        cmd!(
            "captions.setSpeakerOptions",
            "Speaker Options",
            [],
            None,
            "{comp?, track?, label? (off | prefix: \"Name: \" before each speaker's first caption of a turn), breakOnChange? (default true: a caption never spans a speaker change), dashes? (\"- \" before each speaker's line when two share a Long caption; needs breakOnChange off)} → {track, speakerOpts}",
            has_captions,
            set_speaker_options
        ),
    ]
}
