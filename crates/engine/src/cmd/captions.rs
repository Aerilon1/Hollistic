//! Auto Captions — transcripts, caption tracks, editing and caption files.
//!
//! Captions are ordinary text layers that `effectcraft_captions::sync` keeps consistent after
//! every edit (`Session::edit` runs it). These commands change what it works from: transcripts on
//! footage items (`captions.generate` recognises speech in the background; `setTranscript` for
//! agents), the comp's caption tracks (mode, style, placement, animation), splits and merges,
//! tombstones, and the per-caption overrides. Commands that only change caption data mark their
//! edit `quiet`, so the sync doesn't take the layers it rewrites for the user's edits.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use effectcraft_captions::clean;
use effectcraft_captions::silence::Envelope;
use effectcraft_captions::speech::{self, Request};
use effectcraft_captions::sync as csync;
use effectcraft_project::caption_theme::{Ease, Idle, IdleKind, PageAnim, PageKind, PastKind, PastWords, QUOTE_GRADIENT, RuleKind, Scope, ThemeMark, ThemeRef};
use effectcraft_project::caption_theme::{Transition, TransitionKind};
// Word, character and active-word animation.
use effectcraft_project::caption_theme::{ActiveKind, ActiveWord, CharAnim, CharKind, FutureWords, Motion, ThemeAnimation, WordKind};
use effectcraft_project::captions::HAnchor;
use effectcraft_project::captions::{
    Anchor, AnimPreset, BlockKey, Break, CaptionTrack, Captions, Field, Highlight, Mode, SafeZone, SourceKey, Transcript, Word,
};
use effectcraft_project::{Comp, Footage, ItemId, ItemKind, Layer, LayerId, LayerSource, Project};
use effectcraft_render::FootageSource;
// One resampler per span.
use effectcraft_resample::Resampler;
use effectcraft_time::Tick;
use serde_json::{Value, json};

use super::{CommandSpec, b_p, bad, comp_id, f_p, has_comp, layers_p, str_p};
use crate::jobs::{Apply, TaskStop};
use crate::{EditorState, EngineError, Result, Session, cmd, query};

// The caption theme library commands (a child module: it shares this file's helpers).
pub(crate) mod clear_titles;
mod library;
// Find Speakers, speaker names and reassigning words.
mod speakers;
// Dub to English.
pub mod dub;
pub mod read_aloud;
// Translate to English.
pub mod translate;

// Thin commands — the logic that needs no `Session` lives in `effectcraft_captions`
// (plan, cache, edit_keep, blocks); the names callers use stay reachable from here.
use effectcraft_captions::blocks::{block_info, block_sig, format_json, links_of, old_blocks};
use effectcraft_captions::cache::write_cache;
pub use effectcraft_captions::cache::{cache_name, piece_path, prune_cache};
use effectcraft_captions::edit_keep::{Lost, keep_hand_edits, own_edit_layers, put_mark, set_mode, word_starts};
use effectcraft_captions::plan::{Again, needs, vocab_hash};
pub use effectcraft_captions::plan::{Need, PRECOMP_SOUND, clock, job_fraction, precomp_has_sound};

// ---------------------------------------------------------------- helpers

/// A captions edit: the caption layers it changes aren't the user's edits.
fn quiet<T>(s: &mut Session, label: &str, f: impl FnOnce(&mut Project, &mut EditorState) -> Result<T>) -> Result<T> {
    quiet_merge(s, label, None, f)
}

/// [`quiet`] folding into the previous step with the same `merge` key (a slider drag).
fn quiet_merge<T>(s: &mut Session, label: &str, merge: Option<&str>, f: impl FnOnce(&mut Project, &mut EditorState) -> Result<T>) -> Result<T> {
    s.edit(label, merge, |p, st| {
        st.captions_quiet = true;
        f(p, st)
    })
}

fn caps(p: &Project, cid: ItemId) -> Option<&Captions> {
    p.comp(cid).and_then(|c| c.captions.as_ref())
}

/// The caption track a command works on: `track` (id), else the only / first one.
// pub(super): `edit.cutWords` and `captions.findHighlights`.
pub(super) fn track_id(s: &Session, p: &Value, cid: ItemId, cmd: &str) -> Result<u64> {
    let c = caps(&s.project, cid).ok_or_else(|| bad(cmd, "the composition has no captions (Edit ▸ Captions ▸ Auto Captions…)"))?;
    if let Some(id) = p.get("track").and_then(Value::as_u64) {
        return c.track(id).map(|t| t.id).ok_or_else(|| bad(cmd, format!("no caption track {id}")));
    }
    c.tracks.first().map(|t| t.id).ok_or_else(|| bad(cmd, "the composition has no caption track"))
}

fn track_mut(p: &mut Project, cid: ItemId, id: u64) -> Result<&mut CaptionTrack> {
    p.comp_mut(cid).and_then(|c| c.captions.as_mut()).and_then(|c| c.track_mut(id)).ok_or(EngineError::NoComp)
}

fn mode_p(cmd: &str, p: &Value) -> Result<Option<Mode>> {
    match str_p(p, "mode") {
        None => Ok(None),
        Some(m) => Mode::from_id(m).map(Some).ok_or_else(|| bad(cmd, format!("mode: long|short|single, not `{m}`"))),
    }
}

fn color_p(v: &Value) -> Option<[f32; 4]> {
    if let Some(a) = v.as_array() {
        let c = |i: usize, d: f64| a.get(i).and_then(Value::as_f64).unwrap_or(d) as f32;
        return Some([c(0, 1.0), c(1, 1.0), c(2, 1.0), c(3, 1.0)]);
    }
    let h = v.as_str()?.trim_start_matches('#');
    let n = u32::from_str_radix(h, 16).ok()?;
    let (r, g, b, a) = match h.len() {
        6 => (n >> 16, (n >> 8) & 255, n & 255, 255),
        8 => (n >> 24, (n >> 16) & 255, (n >> 8) & 255, n & 255),
        _ => return None,
    };
    Some([r as f32 / 255.0, g as f32 / 255.0, b as f32 / 255.0, a as f32 / 255.0])
}

fn secs(t: Tick) -> f64 {
    t.seconds()
}

/// A new caption track on `cid` (sequences get their caption lane from the sync).
fn add_track(p: &mut Project, cid: ItemId, mode: Mode, sources: Vec<SourceKey>) -> Result<u64> {
    let id = p.alloc();
    let comp = p.comp_mut(cid).ok_or(EngineError::NoComp)?;
    let mut t = CaptionTrack::new(id, mode, comp.width, comp.height);
    t.sources = sources;
    let n = comp.captions.as_ref().map(|c| c.tracks.len()).unwrap_or(0);
    if n > 0 {
        t.name = format!("Captions {}", n + 1);
    }
    comp.captions.get_or_insert_with(Captions::default).tracks.push(t);
    Ok(id)
}

// ---------------------------------------------------------------- transcripts

/// `captions.setTranscript`: set (or merge) a footage item's transcript (media seconds).
fn set_transcript(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "captions.setTranscript";
    let item = ItemId(p.get("item").and_then(Value::as_u64).ok_or_else(|| bad(CMD, "missing `item` (a footage item id)"))?);
    let track = p.get("track").and_then(Value::as_u64).unwrap_or(0) as u32;
    let Some(ItemKind::Footage(_)) = s.project.item(item).map(|i| &i.kind) else { return Err(bad(CMD, format!("item {} is not footage", item.0))) };
    let words: Vec<Word> = p
        .get("words")
        .and_then(Value::as_array)
        .ok_or_else(|| bad(CMD, "missing `words`: [{text, start, end, conf?}] (media seconds)"))?
        .iter()
        .filter_map(|w| {
            let text = w.get("text")?.as_str()?.trim();
            let (a, b) = (w.get("start")?.as_f64()?, w.get("end")?.as_f64()?);
            if text.is_empty() || !a.is_finite() || !b.is_finite() || b < a {
                return None;
            }
            let mut x = Word::new(text, Tick::from_seconds_f64(a), Tick::from_seconds_f64(b));
            x.conf = w.get("conf").and_then(Value::as_f64).unwrap_or(1.0).clamp(0.0, 1.0) as f32;
            x.filler = clean::is_filler(text);
            // Who says it (a speaker id, 1 and up). it moves onto
            // the caption tracks that play the item.
            x.speaker = w.get("speaker").and_then(Value::as_u64).and_then(|s| u32::try_from(s).ok()).filter(|s| *s > 0);
            Some(x)
        })
        .collect();
    let mut words = words;
    words.sort_by_key(|w| w.start);
    let covered: Vec<(Tick, Tick)> = match p.get("covered").and_then(Value::as_array) {
        Some(a) => a
            .iter()
            .filter_map(|r| Some((Tick::from_seconds_f64(r.get(0)?.as_f64()?), Tick::from_seconds_f64(r.get(1)?.as_f64()?))))
            .filter(|(a, b)| b > a)
            .collect(),
        None => {
            let end = words.last().map(|w| w.end).unwrap_or(Tick::ZERO);
            vec![(Tick::ZERO, end.max(Tick(1)))]
        }
    };
    let t = Transcript {
        language: str_p(p, "language").unwrap_or("").to_string(),
        engine: str_p(p, "engine").unwrap_or("manual").to_string(),
        words,
        covered,
        residual: vec![],
        vocabulary_hash: None,
        recipes: vec![],
    };
    let merge = b_p(p, "merge").unwrap_or(false);
    let n = t.words.len();
    quiet(s, "Set Transcript", |proj, _| {
        if let Some(ItemKind::Footage(f)) = proj.item_mut(item).map(|i| &mut i.kind) {
            match f.transcripts.get_mut(&track) {
                Some(old) if merge => Arc::make_mut(old).merge(&t),
                _ => {
                    f.transcripts.insert(track, Arc::new(t));
                }
            }
        }
        effectcraft_project::captions::move_word_speakers(proj, false);
        Ok(())
    })?;
    Ok(json!({"item": item.0, "track": track, "words": n}))
}

/// `captions.transcript`: a footage item's words (query).
fn get_transcript(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "captions.transcript";
    let item = ItemId(p.get("item").and_then(Value::as_u64).ok_or_else(|| bad(CMD, "missing `item`"))?);
    let track = p.get("track").and_then(Value::as_u64).unwrap_or(0) as u32;
    let Some(ItemKind::Footage(f)) = s.project.item(item).map(|i| &i.kind) else { return Err(bad(CMD, "not footage")) };
    let Some(t) = f.transcripts.get(&track) else { return Ok(json!({"words": []})) };
    // The speakers are a caption track's: `captionTrack` (in `comp`, else the
    // active comp) names it; without one, none.
    let cap = match p.get("captionTrack").and_then(Value::as_u64) {
        Some(tid) => {
            let cid = comp_id(s, p)?;
            Some(caps(&s.project, cid).and_then(|c| c.track(tid)).ok_or_else(|| bad(CMD, format!("no caption track {tid}")))?)
        }
        None => None,
    };
    let key = SourceKey::Footage { item, track };
    let speaker = |w: &Word| cap.and_then(|c| c.speaker_at(key, w.start, w.end));
    Ok(json!({
        "language": t.language,
        "engine": t.engine,
        "covered": t.covered.iter().map(|(a, b)| [secs(*a), secs(*b)]).collect::<Vec<_>>(),
        "words": t.words.iter().map(|w| json!({"text": w.text, "start": secs(w.start), "end": secs(w.end), "conf": w.conf, "filler": w.filler, "speaker": speaker(w)})).collect::<Vec<_>>(),
    }))
}

/// The clips `captions.generate` works on: the selection's clips with sound, else every one.
fn speech_clips(s: &Session, p: &Value, cid: ItemId) -> Result<Vec<LayerId>> {
    let (_, ids) = layers_p(s, p)?;
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let all = str_p(p, "scope").is_some_and(|x| x == "all") || ids.is_empty();
    Ok(comp
        .layers
        .iter()
        .filter(|l| all || ids.contains(&l.id))
        .filter(|l| l.switches.audio && l.caption.is_none() && l.stretch > 0.0 && l.out_point > l.in_point)
        .filter(|l| matches!(&l.source, LayerSource::Footage { item } if matches!(s.project.item(*item).map(|i| &i.kind), Some(ItemKind::Footage(f)) if f.has_audio && !f.missing)))
        .map(|l| l.id)
        .collect())
}

/// `captions.generate` looks at every clip of the comp (`scope: all`,
/// or no layers given and none selected), as [`speech_clips`] decides.
fn whole_comp(s: &Session, p: &Value) -> bool {
    str_p(p, "scope").is_some_and(|x| x == "all") || layers_p(s, p).is_ok_and(|(_, ids)| ids.is_empty())
}

/// `captions.generate` found no clip to caption: with a precomp with sound
/// among the clips it looked at, that is the reason.
fn no_speech_reason(s: &Session, p: &Value, cid: ItemId) -> &'static str {
    let ids = layers_p(s, p).map(|(_, ids)| ids).unwrap_or_default();
    let all = str_p(p, "scope").is_some_and(|x| x == "all") || ids.is_empty();
    let precomp = s.project.comp(cid).is_some_and(|c| c.layers.iter().filter(|l| all || ids.contains(&l.id)).any(|l| precomp_has_sound(&s.project, l)));
    if precomp { PRECOMP_SOUND } else { "no clip with sound to caption (footage with audio, not muted)" }
}

fn again_p(cmd: &str, p: &Value) -> Result<Again> {
    match p.get("again") {
        None | Some(Value::Null) => Ok(Again::Auto),
        Some(Value::Bool(true)) => Ok(Again::Yes),
        Some(Value::Bool(false)) => Ok(Again::No),
        Some(v) => match v.as_str() {
            Some("auto") => Ok(Again::Auto),
            Some("true") => Ok(Again::Yes),
            Some("false") => Ok(Again::No),
            _ => Err(bad(cmd, format!("again: auto|true|false, not `{v}`"))),
        },
    }
}

/// The transcript cache read's precision guess: the running worker's (`f16` on a
/// card without bf16; `""` for bf16, the CPU, or none running). Writes take the recognition's own.
fn whisper_precision() -> String {
    effectcraft_render::ai::worker_info().map(|w| w.whisper_precision()).unwrap_or_default()
}

/// `quality`: `fast` | `accurate` (absent, empty or `auto`: the recogniser's
/// default, accurate on the GPU and fast on the CPU).
fn quality_p(cmd: &str, p: &Value) -> Result<String> {
    match p.get("quality") {
        None | Some(Value::Null) => Ok(String::new()),
        Some(v) => match v.as_str().map(|q| q.trim().to_ascii_lowercase()) {
            Some(q) if q.is_empty() || q == "auto" => Ok(String::new()),
            Some(q) if speech::QUALITIES.contains(&q.as_str()) => Ok(q),
            _ => Err(bad(cmd, format!("quality: auto|fast|accurate, not `{v}`"))),
        },
    }
}

/// Where transcripts are cached between sessions (`<config>/transcripts`; a later step budgets it).
pub(crate) fn cache_dir(s: &Session) -> Option<std::path::PathBuf> {
    s.config.as_ref().and_then(|c| c.dir()).map(|d| d.join("transcripts"))
}

/// Seconds of audio the host decodes at a time.
const BLOCK_SECONDS: f64 = 30.0;

/// `[a, b)` of `need`'s audio track as 16 kHz mono: decoded in
/// [`BLOCK_SECONDS`] blocks, the channels averaged, all through **one** resampler, so the result
/// is the one-shot resample of the whole span (it used to be resampled a second at a time with
/// zeros past each second's edges: a click every second). at the file's own rate
/// when the source can read it so ([`FootageSource::audio_native`]): the only resample is then
/// the file's rate → 16 kHz (the project-rate read had the footage pool's linear step before
/// it); else at the project `rate`. `read(seconds read so far)` returning false stops it
/// (`None`).
pub fn read_span(footage: &dyn FootageSource, need: &Need, a: Tick, b: Tick, rate: u32, read: &dyn Fn(f64) -> bool) -> Option<Vec<f32>> {
    // A zero-length read tells the file's own rate.
    let native = footage.audio_native(need.item, &need.footage, need.track, a, 0.0).map(|(r, _)| r).filter(|r| *r > 0);
    let at = native.unwrap_or(rate);
    let mut rs = Resampler::new(at, clean::RATE);
    let mut pcm: Vec<f32> = Vec::with_capacity(((b - a).seconds().max(0.0) * clean::RATE as f64) as usize + 1);
    let mut t = a.seconds();
    while t < b.seconds() {
        let sec = (b.seconds() - t).min(BLOCK_SECONDS);
        let frames = (sec * at as f64).round() as usize;
        let from = Tick::from_seconds_f64(t);
        let buf = match native {
            Some(r) => footage.audio_native(need.item, &need.footage, need.track, from, sec).filter(|(got, _)| *got == r).map(|(_, v)| v),
            None => footage.audio_track(need.item, &need.footage, need.track, from, frames, rate),
        };
        let mut buf = buf.unwrap_or_else(|| vec![0.0; frames * 2]);
        buf.resize(frames * 2, 0.0);
        pcm.extend(rs.push(&clean::downmix(&buf)));
        t += sec;
        if !read(t - a.seconds()) {
            return None;
        }
    }
    pcm.extend(rs.finish());
    Some(pcm)
}

/// A piece's WAV in the speech temp folder, removed when dropped (also when
/// a cancelled job drops pieces prepared ahead), unless `EFFECTCRAFT_KEEP_SPEECH_WAV` keeps what
/// the recogniser heard (diagnosing bad results).
struct TempWav(std::path::PathBuf);

impl Drop for TempWav {
    fn drop(&mut self) {
        if std::env::var_os("EFFECTCRAFT_KEEP_SPEECH_WAV").is_none() {
            let _ = std::fs::remove_file(&self.0);
        }
    }
}

/// One piece ready for the recogniser.
struct Prepared {
    /// Media seconds where it starts, and its length.
    start: f64,
    secs: f64,
    /// Its 16 kHz samples, for language detection (only when the language is to be detected).
    pcm: Option<Vec<f32>>,
    wav: TempWav,
    /// The span's envelope in media time (the silence check).
    env: Arc<Envelope>,
    /// The media time it answers for: from its cut to the next (the span's
    /// own ends for its first and last piece).
    covers: (Tick, Tick),
}

/// What the producer hands over, in order.
enum Prep {
    Piece(usize, Prepared),
    /// Need `k` has no more pieces.
    Done(usize),
    Failed(String),
}

/// The producer: every need's spans read ([`read_span`]), normalised, cut
/// into pieces of ≤ 10 min at quiet points and written as WAVs, one piece ahead of the
/// recogniser (the channel holds one). Stops when `stop` is set or the receiver is gone;
/// `read` says how far it has read (need, seconds of that need's spans).
fn prepare(
    footage: &dyn FootageSource,
    todo: &[Need],
    rate: u32,
    dir: &std::path::Path,
    keep_pcm: bool,
    tx: std::sync::mpsc::SyncSender<Prep>,
    stop: &std::sync::atomic::AtomicBool,
    read: &std::sync::Mutex<(usize, f64)>,
) {
    use std::sync::atomic::Ordering;
    let stopped = || stop.load(Ordering::SeqCst);
    for (k, need) in todo.iter().enumerate() {
        let mut before = 0.0;
        for &(a, b) in &need.spans {
            let Some(mut pcm) = read_span(footage, need, a, b, rate, &|s| {
                *read.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = (k, before + s);
                !stopped()
            }) else {
                return;
            };
            before += (b - a).seconds();
            let mut env = Envelope::default();
            env.fill(0.0, &pcm, clean::RATE);
            clean::normalise(&mut pcm);
            let len = pcm.len() as f64 / clean::RATE as f64;
            let cuts = clean::pieces(&env, len, 600.0);
            // The envelope in media time, for the silence check.
            let mut menv = Envelope::default();
            menv.fill(a.seconds(), &pcm, clean::RATE);
            let menv = Arc::new(menv);
            let last = cuts.len().saturating_sub(2);
            for (i, w) in cuts.windows(2).enumerate() {
                let (p0, p1) = (w[0], w[1]);
                let from = if i == 0 { a } else { Tick::from_seconds_f64(a.seconds() + p0) };
                let to = if i == last { b } else { Tick::from_seconds_f64(a.seconds() + p1).min(b) };
                let (i0, i1) = ((p0 * clean::RATE as f64) as usize, ((p1 * clean::RATE as f64) as usize).min(pcm.len()));
                let Some(slice) = pcm.get(i0..i1) else { continue };
                if slice.len() < clean::RATE as usize / 4 {
                    continue;
                }
                let wav = TempWav(piece_path(dir, need.item.0, (a.seconds() + p0) as u64));
                if let Err(e) = std::fs::write(&wav.0, wav_bytes(slice, clean::RATE)) {
                    let _ = tx.send(Prep::Failed(format!("{}: {e}", wav.0.display())));
                    return;
                }
                let piece =
                    Prepared { start: a.seconds() + p0, secs: p1 - p0, pcm: keep_pcm.then(|| slice.to_vec()), wav, env: menv.clone(), covers: (from, to) };
                // A cancelled job: the piece (and its file) goes with the failed send.
                if stopped() || tx.send(Prep::Piece(k, piece)).is_err() {
                    return;
                }
            }
        }
        if tx.send(Prep::Done(k)).is_err() {
            return;
        }
    }
}

/// Recognise the footage tracks of `todo`: decode, 16 kHz, pieces of ≤ 10 min at quiet points,
/// recognise, clean. Media time. `each(k, transcript, skipped)` gets need `k`'s words, in order;
/// `skipped` says why alignment was skipped, when it was asked for and the
/// recogniser kept its own word times. With Detect (`req.language` none)
/// each need's language is detected once, from its first piece with speech, and used for every
/// piece after. A producer thread ([`prepare`]) reads and writes the next
/// piece while the recogniser works on this one; `progress(k, fraction of need k, message)`
/// returning false cancels (the producer stops and the pieces it prepared are removed), and a
/// producer error ends it with that error. The piece WAVs go in `dir`.
// The job uses [`recognise_pieces`]; tests and benches use this.
pub fn recognise_needs(
    footage: &dyn FootageSource,
    todo: &[Need],
    rate: u32,
    req: &Request,
    dir: &std::path::Path,
    rec: &dyn speech::Recognizer,
    progress: &dyn Fn(usize, f64, &str) -> bool,
    each: &mut dyn FnMut(usize, Transcript, Option<String>),
) -> std::result::Result<(), String> {
    recognise_pieces(footage, todo, rate, req, dir, rec, progress, &mut |k, got| {
        if let Got::Need(t, skipped) = got {
            each(k, t, skipped);
        }
    })
}

/// What [`recognise_pieces`] hands over for need `k`.
pub(crate) enum Got {
    /// One piece's words; `covered` is the media time the piece answers for. `skipped` as below.
    Piece(Transcript, Option<String>),
    /// The need's whole transcript (every piece, `covered` = its spans), after its pieces;
    /// `skipped` says why alignment was skipped.
    Need(Transcript, Option<String>),
}

/// [`recognise_needs`] that also hands over each piece as soon as it is
/// recognised (progressive captions).
pub(crate) fn recognise_pieces(
    footage: &dyn FootageSource,
    todo: &[Need],
    rate: u32,
    req: &Request,
    dir: &std::path::Path,
    rec: &dyn speech::Recognizer,
    progress: &dyn Fn(usize, f64, &str) -> bool,
    each: &mut dyn FnMut(usize, Got),
) -> std::result::Result<(), String> {
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let (tx, rx) = std::sync::mpsc::sync_channel::<Prep>(1);
    let stop = std::sync::atomic::AtomicBool::new(false);
    let read = std::sync::Mutex::new((0usize, 0.0f64));
    let keep_pcm = req.language.is_none();
    std::thread::scope(|sc| {
        let (stop_r, read_r) = (&stop, &read);
        let producer = std::thread::Builder::new()
            .name("captions-audio".into())
            .spawn_scoped(sc, move || prepare(footage, todo, rate, dir, keep_pcm, tx, stop_r, read_r))
            .map_err(|e| format!("couldn't start reading the audio: {e}"))?;
        let r = consume(rx, todo, req, dir, rec, progress, &read, each);
        stop.store(true, std::sync::atomic::Ordering::SeqCst);
        // `consume` dropped the receiver: a producer waiting to hand over a piece gives up.
        if producer.join().is_err() && r.is_ok() {
            return Err("reading the audio failed".to_string());
        }
        r
    })
}

/// The recogniser's side of [`recognise_needs`].
fn consume(
    rx: std::sync::mpsc::Receiver<Prep>,
    todo: &[Need],
    req: &Request,
    dir: &std::path::Path,
    rec: &dyn speech::Recognizer,
    progress: &dyn Fn(usize, f64, &str) -> bool,
    read: &std::sync::Mutex<(usize, f64)>,
    each: &mut dyn FnMut(usize, Got),
) -> std::result::Result<(), String> {
    use std::sync::mpsc::RecvTimeoutError;
    for (k, need) in todo.iter().enumerate() {
        let total: f64 = need.spans.iter().map(|(a, b)| (*b - *a).seconds()).sum::<f64>().max(0.001);
        let mut done = 0.0;
        let mut shown = 0.0f64;
        let mut out = Transcript { covered: need.spans.clone(), ..Default::default() };
        let mut skipped: Option<String> = None;
        // Detect: one language per file (footage track), found once;
        // another clip in the comp may speak another language.
        let mut req = req.clone();
        let mut detect = true;
        loop {
            let piece = match rx.recv_timeout(std::time::Duration::from_millis(100)) {
                Ok(Prep::Piece(j, p)) if j == k => p,
                Ok(Prep::Done(j)) if j == k => break,
                Ok(Prep::Failed(e)) => return Err(e),
                Ok(Prep::Piece(..) | Prep::Done(_)) => return Err("the audio reader lost its place".to_string()),
                // Waiting for the audio: the reading takes the first tenth of each span.
                Err(RecvTimeoutError::Timeout) => {
                    let (at, secs) = *read.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                    let secs = if at == k { secs } else { 0.0 };
                    shown = shown.max((done + 0.1 * (secs - done).max(0.0)) / total);
                    if !progress(k, shown, "Reading the audio") {
                        return Err(crate::render_queue::CANCELLED.to_string());
                    }
                    continue;
                }
                Err(RecvTimeoutError::Disconnected) => return Err("reading the audio stopped".to_string()),
            };
            if detect
                && req.language.is_none()
                && let Some(pcm) = &piece.pcm
            {
                let at = done / total;
                let found = detect_language(pcm, dir, need.item.0, &req, rec, &|m| progress(k, at, m))?;
                detect = found.is_none();
                req.language = found;
            }
            let base = done;
            let span = piece.secs;
            let r = rec.recognise(&Request { wav: piece.wav.0.clone(), ..req.clone() }, &|f, m| {
                let f = if f < 0.0 { 0.0 } else { f };
                progress(k, (base + 0.1 * span + 0.9 * span * f) / total, m)
            })?;
            let piece_skipped = (req.align && !r.aligned && !r.note.is_empty()).then(|| r.note.clone());
            if skipped.is_none() {
                skipped = piece_skipped.clone();
            }
            if out.language.is_empty() {
                out.language = r.language.clone();
            }
            out.engine = r.engine.clone();
            out.vocabulary_hash = Some(vocab_hash(&req.hotwords));
            // Words lying in near silence (below −50 dBFS after normalising) are dropped.
            let mut words = clean::clean(&r, piece.start, Some(&piece.env), -55.0);
            words.sort_by_key(|w| w.start);
            // Whisper's own word times (no aligner) start in the pause before the speech.
            if !r.aligned {
                effectcraft_captions::snap::snap_words(&mut words, &piece.env, &effectcraft_captions::snap::SnapOpts::default());
            }
            out.words.extend(words.iter().cloned());
            done += span;
            shown = shown.max(done / total);
            // This piece's words, for progressive captions.
            let this = Transcript {
                words,
                covered: vec![piece.covers],
                language: out.language.clone(),
                engine: out.engine.clone(),
                vocabulary_hash: out.vocabulary_hash,
                ..Default::default()
            };
            each(k, Got::Piece(this, piece_skipped));
        }
        // The pieces' edge words don't overlap.
        clean::join_pieces(&mut out.words);
        each(k, Got::Need(out, skipped));
    }
    Ok(())
}

/// The language of a piece (16 kHz, normalised): up to three 30 s windows of
/// its speech, each detected on its own, the majority wins. `None` when the piece has no speech
/// or no window gave an answer (the recogniser then detects per piece, as before). Only a
/// cancel is an error.
fn detect_language(
    piece: &[f32],
    dir: &std::path::Path,
    item: u64,
    req: &Request,
    rec: &dyn speech::Recognizer,
    progress: &dyn Fn(&str) -> bool,
) -> std::result::Result<Option<String>, String> {
    let mut env = Envelope::default();
    env.fill(0.0, piece, clean::RATE);
    let secs = piece.len() as f64 / clean::RATE as f64;
    let mut answers = vec![];
    for (a, b) in clean::speech_windows(&env, secs, 3, 30.0) {
        let at = |t: f64| ((t * clean::RATE as f64) as usize).min(piece.len());
        let Some(window) = piece.get(at(a)..at(b)) else { continue };
        let wav = piece_path(dir, item, a as u64);
        std::fs::write(&wav, wav_bytes(window, clean::RATE)).map_err(|e| format!("{}: {e}", wav.display()))?;
        let r =
            rec.detect(&Request { wav: wav.clone(), language: None, ..req.clone() }, &|_, m| progress(if m.is_empty() { "Detecting the language" } else { m }));
        if std::env::var_os("EFFECTCRAFT_KEEP_SPEECH_WAV").is_none() {
            let _ = std::fs::remove_file(&wav);
        }
        match r {
            Ok(l) => answers.push(l),
            // A failed detection leaves it to the recogniser; a cancel stops.
            Err(e) if !progress("") => return Err(e),
            Err(_) => {}
        }
    }
    Ok(speech::vote(&answers))
}

/// An Auto Captions run's state, shared by its applies.
#[derive(Default)]
struct Run {
    /// The caption track the run's first apply found or made.
    track: std::sync::Mutex<Option<u64>>,
    /// The track was removed during the run, which stopped.
    gone: std::sync::atomic::AtomicBool,
    /// Hand edits the run's applies couldn't keep, so far.
    lost: std::sync::Mutex<Lost>,
}

impl Run {
    fn track(&self) -> Option<u64> {
        *crate::tracking::lock(&self.track)
    }

    /// The run recorded a track that `p` no longer has (undone or deleted).
    fn track_gone(&self, p: &Project, cid: ItemId) -> bool {
        self.track().is_some_and(|id| caps(p, cid).and_then(|c| c.track(id)).is_none())
    }

    fn is_gone(&self) -> bool {
        self.gone.load(std::sync::atomic::Ordering::SeqCst)
    }
}

/// Which apply of a run this is, its merge key (the run's undo step) and
/// the handle that stops the run's task.
struct Part {
    kind: PartKind,
    key: Option<String>,
    stop: Option<TaskStop>,
}

enum PartKind {
    /// Words of a piece (or the cached transcripts) while the run goes on: no message.
    Piece,
    /// The run finished: the result and the message say what was made.
    Final,
    /// The run was cancelled: what was done stays, the message says how much.
    Cancelled(String),
}

/// `captions.generate`: recognise speech in the clips (in the background) and caption them.
fn generate(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "captions.generate";
    let cid = comp_id(s, p)?;
    // A translating track shows Whisper's English words: recognising for it
    // (Recognise again, Transcribe N s more) would transcribe the speech and add sources to it.
    if let Some(tid) = p.get("track").and_then(Value::as_u64).filter(|_| !b_p(p, "newTrack").unwrap_or(false))
        && caps(&s.project, cid).and_then(|c| c.track(tid)).is_some_and(|t| t.task == effectcraft_project::captions::Task::Translate)
    {
        return Err(bad(CMD, "this track shows an English translation: run Translate to English on its source track again"));
    }
    let mut clips = speech_clips(s, p, cid)?;
    if clips.is_empty() {
        return Err(bad(CMD, no_speech_reason(s, p, cid)));
    }
    // A track filled from the whole comp takes only the clips it
    // reads or no other caption track reads (`plan::track_clips`).
    if let Some(track) = p.get("track").and_then(Value::as_u64).filter(|_| !b_p(p, "newTrack").unwrap_or(false) && whole_comp(s, p)) {
        if let Some(comp) = s.project.comp(cid) {
            effectcraft_captions::plan::track_clips(comp, track, &mut clips);
        }
        if clips.is_empty() {
            return Err(bad(CMD, "every clip with sound is captioned on another caption track"));
        }
    }
    let given = mode_p(CMD, p)?;
    let mode = given.unwrap_or_else(|| {
        let c = s.project.comp(cid);
        // Vertical comps default to short captions.
        if c.is_some_and(|c| c.height > c.width) { Mode::Short } else { Mode::Long }
    });
    let again = again_p(CMD, p)?;
    // The highlight the captioned track gets (absent: it keeps its own).
    let highlight = highlight_p(CMD, p)?;
    // The theme the captioned track gets: the library's copy, looked up now.
    let theme: Option<(String, Option<effectcraft_project::caption_theme::CaptionTheme>)> = match str_p(p, "theme") {
        None => None,
        Some(id) => {
            let copy = library::library_copy(s, id, CMD)?;
            let known = copy.is_some() || caps(&s.project, cid).is_some_and(|c| c.tracks.iter().any(|t| t.themes.contains_key(id)));
            if !known {
                return Err(bad(CMD, format!("theme: no library theme or track theme `{id}` (captions.themes lists them)")));
            }
            Some((id.to_string(), copy))
        }
    };
    // The track the captions go on: `track`, else the comp's caption track
    // (one of this length, else the first; not an imported one), resegmented to the new length;
    // `newTrack` makes another.
    let new_track = b_p(p, "newTrack").unwrap_or(false);
    let want_track = p.get("track").and_then(Value::as_u64);
    let keep_style = b_p(p, "keepStyle").unwrap_or(false);
    let (cw, ch) = s.project.comp(cid).map(|c| (c.width, c.height)).unwrap_or((1920, 1080));
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let sources: Vec<SourceKey> = {
        let mut v: Vec<SourceKey> = comp
            .layers
            .iter()
            .filter(|l| clips.contains(&l.id))
            .filter_map(|l| match &l.source {
                LayerSource::Footage { item } => Some(SourceKey::Footage { item: *item, track: effectcraft_project::audio_tracks::layer_track(l) }),
                _ => None,
            })
            .collect();
        v.sort();
        v.dedup();
        v
    };
    let model = str_p(p, "model").unwrap_or(speech::DEFAULT_MODEL).to_string();
    let language = str_p(p, "language").filter(|l| !l.is_empty() && *l != "auto").map(str::to_string);
    let req = Request {
        wav: Default::default(),
        model: model.clone(),
        language: language.clone(),
        hotwords: caps(&s.project, cid).map(|c| c.vocabulary.clone()).unwrap_or_default(),
        verbatim: b_p(p, "verbatim").unwrap_or(false),
        align: b_p(p, "align").unwrap_or(true),
        quality: quality_p(CMD, p)?,
        translate: false, // `captions.translate` translates
        // The read's precision guess.
        precision: whisper_precision(),
    };
    // A request that names no model takes the words of any.
    let wanted = Request { model: if str_p(p, "model").is_some() { model.clone() } else { String::new() }, ..req.clone() };
    let mut todo = needs(&s.project, comp, &clips, again, &wanted);
    let vocab = vocab_hash(&req.hotwords);
    // The files recognised, so words never land on footage replaced meanwhile.
    let files: BTreeMap<ItemId, String> = todo.iter().map(|n| (n.item, n.footage.path.clone())).collect();
    // Transcripts cached from earlier sessions.
    let cache = cache_dir(s);
    let mut cached: Vec<(ItemId, u32, Transcript)> = vec![];
    // `again` recognises afresh (the cache is rewritten with the result).
    if let Some(dir) = cache.as_ref().filter(|_| again != Again::Yes) {
        todo.retain(|n| {
            let path = dir.join(cache_name(&n.footage, n.track, &req));
            let Some(mut t) = std::fs::read_to_string(&path).ok().and_then(|x| serde_json::from_str::<Transcript>(&x).ok()) else { return true };
            if n.spans.iter().all(|(a, b)| t.covers(*a, *b)) {
                // Its name holds the vocabulary it was recognised with.
                t.vocabulary_hash = Some(vocab);
                cached.push((n.item, n.track, t));
                false
            } else {
                true
            }
        });
    }
    // `caption: false` only transcribes (Remove Filler Words needs the words, not captions).
    let make = b_p(p, "caption").unwrap_or(true);
    // Quote captions — whether a new track finds quotes (on by default).
    let quotes = b_p(p, "quotes");
    // `skipped`: why alignment didn't run (told in the task's toast).
    // Every apply of a run calls it: one per piece while it runs, the final
    // one, or the one a cancel posts; they fold into one undo step (the run's merge key).
    let run = Arc::new(Run::default());
    let job_run = run.clone();
    let finish = Arc::new(move |s: &mut Session, results: Vec<(ItemId, u32, Transcript)>, skipped: Option<String>, part: &Part| -> Result<Value> {
        // The run's caption track was undone or deleted meanwhile: the run
        // stops instead of bringing it back.
        if make && run.track_gone(&s.project, cid) {
            if run.gone.swap(true, std::sync::atomic::Ordering::SeqCst) {
                return Ok(Value::Null);
            }
            if let Some(stop) = &part.stop {
                stop.stop();
            }
            return Ok(json!({"toast": "Auto Captions stopped: the caption track was removed"}));
        }
        // The track an earlier apply of the run found or made.
        let recorded = run.track();
        let n_words: usize = results.iter().map(|r| r.2.words.len()).sum();
        // The captions with their own edits before the edit (and its sync).
        let had = own_edit_layers(&s.project);
        let (id, mut lost, moded) = quiet_merge(s, if make { "Auto Captions" } else { "Transcribe" }, part.key.as_deref(), |proj, _| {
            // The project as it is when recognition finishes (in the background):
            // the track looked up now, words only for the files that were recognised.
            let existing = if recorded.is_some() {
                recorded
            } else if new_track {
                None
            } else {
                caps(proj, cid).and_then(|c| {
                    // Nor a translating track (it shows other words).
                    let auto = || c.tracks.iter().filter(|t| t.sources != [SourceKey::Mix] && t.task == effectcraft_project::captions::Task::Transcribe);
                    want_track.and_then(|id| c.track(id)).or_else(|| auto().find(|t| t.mode == mode)).or_else(|| auto().next()).map(|t| t.id)
                })
            };
            let mut lost = Lost::default();
            let mut moded = false;
            // A new track over clips that already have words keeps its words itself
            // (`CaptionTrack::own`): the footage's words, which the other tracks show, stay.
            let mut own_results: Vec<(SourceKey, &Transcript)> = vec![];
            for (item, track, t) in &results {
                let same_file = |proj: &Project| match proj.item(*item).map(|i| &i.kind) {
                    Some(ItemKind::Footage(f)) => files.get(item).is_none_or(|p| *p == f.path),
                    _ => false,
                };
                if !same_file(proj) {
                    continue;
                }
                let key = SourceKey::Footage { item: *item, track: *track };
                let has_words = matches!(proj.item(*item).map(|i| &i.kind), Some(ItemKind::Footage(f)) if f.transcripts.contains_key(track));
                let to_own = make
                    && match recorded {
                        Some(rid) => caps(proj, cid).and_then(|c| c.track(rid)).is_some_and(|x| x.own_words(key).is_some()),
                        None => new_track && has_words,
                    };
                if to_own {
                    own_results.push((key, t));
                    continue;
                }
                // Hand edits on the words replaced follow the new words.
                let starts: Vec<Tick> = t.words.iter().map(|w| w.start).collect();
                lost.add(keep_hand_edits(proj, SourceKey::Footage { item: *item, track: *track }, &t.covered, &starts));
                if let Some(ItemKind::Footage(f)) = proj.item_mut(*item).map(|i| &mut i.kind) {
                    match f.transcripts.get_mut(track) {
                        Some(old) => Arc::make_mut(old).merge(t),
                        None => {
                            f.transcripts.insert(*track, Arc::new(t.clone()));
                        }
                    }
                }
            }
            let id: u64 = match existing {
                _ if !make || proj.comp(cid).is_none() => Result::Ok(0),
                // Later applies of a run leave the track's settings alone (the
                // user may change them while it runs).
                Some(id) if recorded.is_some() => Ok(id),
                Some(id) => {
                    if let Ok(t) = track_mut(proj, cid, id) {
                        for src in &sources {
                            if !t.sources.is_empty() && !t.sources.contains(src) {
                                t.sources.push(*src);
                            }
                        }
                        // Another length resegments it (as the Captions
                        // panel's Length buttons do).
                        if let Some(m) = given.filter(|m| *m != t.mode) {
                            // The splits it clears are counted.
                            lost.length += set_mode(t, m, keep_style, cw, ch);
                            moded = true;
                        }
                    }
                    Ok(id)
                }
                None => {
                    let id = add_track(proj, cid, mode, sources.clone())?;
                    // A new track's quote setting (an existing track keeps the one it has: the
                    // Quotes box doesn't undo a "Quotes off" made in the Captions panel).
                    if let Some(q) = quotes
                        && let Ok(t) = track_mut(proj, cid, id)
                    {
                        t.set_quotes_auto(q);
                    }
                    Ok(id)
                }
            }?;
            if id != 0
                && !own_results.is_empty()
                && let Ok(t) = track_mut(proj, cid, id)
            {
                for (key, words) in own_results {
                    t.put_own_words(key, words);
                }
            }
            // The chosen theme first (the highlight then edits it).
            if let Some((tid, copy)) = &theme
                && make
                && recorded.is_none()
                && let Ok(t) = track_mut(proj, cid, id)
            {
                library::put_track_theme(t, tid, copy.as_ref());
            }
            // In the same edit, as `captions.setStyle {highlight}` does.
            if let Some(h) = highlight
                && make
                && recorded.is_none()
                && let Ok(t) = track_mut(proj, cid, id)
            {
                t.edit_style(|s| s.highlight = h);
            }
            Ok((id, lost, moded))
        })?;
        // The ones the sync replaced, followed or not (those whose word
        // couldn't follow are among them).
        // Said under "(another length)" when this apply changed it.
        let now = own_edit_layers(&s.project);
        let replaced = had.iter().filter(|k| !now.contains(k)).count();
        (lost.layers, lost.length_layers) = if moded { (0, replaced) } else { (replaced, 0) };
        // The run's track, and the hand edits its applies couldn't keep so far.
        if make && id != 0 {
            *crate::tracking::lock(&run.track) = Some(id);
        }
        let lost = {
            let mut all = crate::tracking::lock(&run.lost);
            all.add(lost);
            *all
        };
        match &part.kind {
            PartKind::Piece => return Ok(json!({"track": id})),
            PartKind::Cancelled(m) => return Ok(json!({"track": id, "toast": m})),
            PartKind::Final => {}
        }
        let mut out = if make {
            let blocks = s.project.comp(cid).map(|c| c.layers.iter().filter(|l| l.caption.as_ref().is_some_and(|m| m.track == id)).count()).unwrap_or(0);
            json!({"track": id, "words": n_words, "captions": blocks})
        } else {
            json!({"words": n_words})
        };
        let what = if make { "Auto Captions" } else { "Transcribe" };
        let mut toast = vec![];
        // The finished message says what was made: "142 captions on “Captions 1”".
        if make {
            let name = caps(&s.project, cid).and_then(|c| c.track(id)).map(|t| t.name.clone()).unwrap_or_default();
            let blocks = out["captions"].as_u64().unwrap_or(0);
            toast.push(format!("{blocks} {} on “{name}”", if blocks == 1 { "caption" } else { "captions" }));
        }
        if let Some(note) = skipped {
            toast.push(format!("{what} finished without exact word timing ({note})"));
            out["note"] = json!(note);
        }
        // Hand edits whose words moved too far to follow.
        if let Some(m) = lost.message() {
            if toast.is_empty() {
                toast.push(format!("{what} finished"));
            }
            toast.push(m);
            out["lost"] = json!(lost.total());
        }
        if !toast.is_empty() {
            out["toast"] = json!(toast.join(". "));
        }
        Ok(out)
    });
    if todo.is_empty() {
        return finish(s, cached, None, &Part { kind: PartKind::Final, key: None, stop: None });
    }
    let rec = speech::recognizer().ok_or_else(|| {
        bad(CMD, "speech recognition isn't available here (it runs in Hollistic's AI helper, which only the Hollistic app and its command-line tool start)")
    })?;
    rec.check().map_err(|e| bad(CMD, e))?;
    let footage = s.footage.clone();
    let rate = s.project.settings.audio_sample_rate.clamp(8_000, 192_000);
    let wait = b_p(p, "wait").unwrap_or(false);
    // A transcription only (Remove Filler Words) is not an Auto Captions job: the
    // Captions panel comes up for the latter.
    let label = format!("{} ({model})", if make { "Auto Captions" } else { "Transcribe" });
    // Captions appear piece by piece while the job runs; not when the caller
    // waits (the CLI and the regression suite get one apply, as before) or only transcribes.
    let progressive = make && !wait;
    s.spawn_task("captions", label, wait, move |ctl| {
        let (key, stop) = (Some(format!("captions.job.{}", ctl.id())), Some(ctl.stopper()));
        let part = |kind: PartKind| Part { kind, key: key.clone(), stop: stop.clone() };
        let post = |results: Vec<(ItemId, u32, Transcript)>, skipped: Option<String>, part: Part| {
            let f = finish.clone();
            ctl.post(Box::new(move |s: &mut Session| f(s, results, skipped, &part)));
        };
        // Progress by seconds of audio across the clips' footage.
        let secs: Vec<f64> = todo.iter().map(|n| n.spans.iter().map(|(a, b)| (*b - *a).seconds()).sum()).collect();
        let mut results = cached;
        let mut skipped: Option<String> = None;
        // Cached transcripts show at once; the pieces of each need not finished
        // yet, and the seconds of audio captioned so far (a cancel keeps them and says so).
        if progressive && !results.is_empty() {
            post(results.clone(), None, part(PartKind::Piece));
        }
        let mut partial: Vec<Option<Transcript>> = vec![None; todo.len()];
        let mut captioned = 0.0f64;
        // The next piece is read and written while this one is recognised.
        let dir = std::env::temp_dir().join("effectcraft-speech");
        let progress = |k: usize, f: f64, m: &str| {
            if !m.is_empty() {
                ctl.message(m.to_string());
            }
            ctl.progress((job_fraction(&secs, k, f) * 1000.0) as u64, 1000)
        };
        let r = recognise_pieces(footage.as_ref(), &todo, rate, &req, &dir, rec.as_ref(), &progress, &mut |k, got| {
            let Some(need) = todo.get(k) else { return };
            match got {
                // A piece: cached (a cancel keeps it), shown at once.
                Got::Piece(t, note) => {
                    captioned += t.covered.iter().map(|(a, b)| (*b - *a).seconds()).sum::<f64>();
                    if note.is_none() {
                        write_cache(cache.as_deref(), need, &req, &t);
                    }
                    if progressive && !job_run.is_gone() {
                        post(vec![(need.item, need.track, t.clone())], None, part(PartKind::Piece));
                    }
                    if let Some(p) = partial.get_mut(k) {
                        p.get_or_insert_with(Transcript::default).merge(&t);
                    }
                }
                Got::Need(t, note) => {
                    // A transcript whose alignment was skipped (the aligner
                    // couldn't be fetched or failed) isn't cached under the aligned settings: it
                    // would be reused forever instead of aligning once the aligner works.
                    if note.is_none() {
                        write_cache(cache.as_deref(), need, &req, &t);
                    }
                    if let Some(p) = partial.get_mut(k) {
                        *p = None;
                    }
                    results.push((need.item, need.track, t));
                    skipped = skipped.take().or(note);
                }
            }
        });
        if let Err(e) = r {
            // cancelled: what was recognised stays (the pieces were applied as
            // they came; this apply makes sure of it) and the toast says how much.
            if progressive && ctl.cancelled() && !job_run.is_gone() {
                let mut kept = results;
                kept.extend(todo.iter().zip(partial).filter_map(|(n, t)| Some((n.item, n.track, t?))));
                if !kept.is_empty() {
                    let total: f64 = secs.iter().sum();
                    let m = format!("Auto Captions cancelled: captioned {} of {}", clock(captioned), clock(total));
                    post(kept, skipped, part(PartKind::Cancelled(m)));
                }
            }
            return Err(e);
        }
        let (f, p) = (finish.clone(), part(PartKind::Final));
        let apply: Apply = Box::new(move |s: &mut Session| f(s, results, skipped, &p));
        Ok(apply)
    })
}

// ---------------------------------------------------------------- tracks

fn add_track_cmd(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "captions.addTrack";
    let cid = comp_id(s, p)?;
    let mode = mode_p(CMD, p)?.unwrap_or(Mode::Long);
    let id = quiet(s, "Add Caption Track", |proj, _| add_track(proj, cid, mode, vec![]))?;
    Ok(json!({"track": id}))
}

/// `captions.resegment`: switch a track's mode (recognition isn't run again).
fn resegment(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "captions.resegment";
    let cid = comp_id(s, p)?;
    let id = track_id(s, p, cid, CMD)?;
    let mode = mode_p(CMD, p)?.ok_or_else(|| bad(CMD, "missing `mode`: long|short|single"))?;
    let keep_style = b_p(p, "keepStyle").unwrap_or(false);
    let (w, h) = s.project.comp(cid).map(|c| (c.width, c.height)).unwrap_or((1920, 1080));
    let cleared = quiet(s, "Caption Mode", |proj, _| {
        let t = track_mut(proj, cid, id)?;
        Ok(set_mode(t, mode, keep_style, w, h))
    })?;
    let mut out = json!({"track": id, "mode": mode.id()});
    // The manual splits and merges the new length cleared are told.
    if let Some(m) = (Lost { length: cleared, ..Lost::default() }).message() {
        out["lost"] = json!(cleared);
        out["toast"] = json!(m);
        s.toast(m);
    }
    Ok(out)
}

/// The `highlight` parameter (`captions.setStyle`, `captions.generate`).
/// Every active-word kind ([`ActiveKind::from_id`]).
fn highlight_p(cmd: &str, p: &Value) -> Result<Option<Highlight>> {
    Ok(match str_p(p, "highlight") {
        None => None,
        Some(x) => Some(ActiveKind::from_id(x).map(ActiveKind::highlight).ok_or_else(|| bad(cmd, format!("highlight: {}, not `{x}`", active_kinds())))?),
    })
}

/// Every active-word kind's name, for the help and errors.
fn active_kinds() -> String {
    ActiveKind::ALL.iter().map(|k| k.id()).collect::<Vec<_>>().join("|")
}

/// `captions.setStyle`: the track's look, or (with `layers`) only those captions (scope This).
fn set_style(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "captions.setStyle";
    let cid = comp_id(s, p)?;
    let id = track_id(s, p, cid, CMD)?;
    let this: Vec<LayerId> = if p.get("layers").is_some() { layers_p(s, p)?.1 } else { vec![] };
    let h = s.project.comp(cid).map(|c| c.height).unwrap_or(1080).max(1) as f64;
    let font = str_p(p, "font").map(str::to_string);
    let font_style = str_p(p, "fontStyle").map(str::to_string);
    let size = f_p(p, "size").filter(|v| v.is_finite() && *v > 0.0);
    let size_px = f_p(p, "sizePx").filter(|v| v.is_finite() && *v > 0.0);
    let fill = p.get("fill").and_then(color_p);
    let stroke = p.get("stroke").and_then(color_p);
    let stroke_width = f_p(p, "strokeWidth").filter(|v| v.is_finite() && *v >= 0.0);
    let uppercase = b_p(p, "uppercase");
    let shadow = b_p(p, "shadow");
    let highlight = highlight_p(CMD, p)?;
    let active = p.get("active").and_then(color_p);
    let future_alpha = f_p(p, "futureAlpha").map(|v| v.clamp(0.0, 1.0) as f32);
    // Hollistic: letter and line spacing (the Captions panel's Tracking and Leading); a thick
    // outline drawn outside the letters needs more tracking so the fills don't touch.
    let tracking = f_p(p, "tracking").filter(|v| v.is_finite()).map(|v| v.clamp(-200.0, 1000.0));
    let leading = f_p(p, "leading").filter(|v| v.is_finite()).map(|v| v.clamp(0.5, 3.0));
    if !this.is_empty() && (tracking.is_some() || leading.is_some()) {
        return Err(bad(CMD, "tracking and leading apply to the whole track: leave out `layers`"));
    }
    let size_frac = size.map(|v| if v > 1.0 { v / h } else { v }).or(size_px.map(|v| v / h)).map(|v| v.clamp(0.002, 1.0));
    quiet_merge(s, "Caption Style", super::merge_p(p), |proj, _| {
        if this.is_empty() {
            // Into the track's theme (marked modified when it is a library theme).
            let t = track_mut(proj, cid, id)?;
            t.edit_style(|st| {
                if let Some(f) = &font {
                    st.font = f.clone();
                }
                if let Some(f) = &font_style {
                    st.font_style = f.clone();
                }
                if let Some(v) = size_frac {
                    st.size = v;
                }
                if let Some(v) = fill {
                    st.fill = v;
                }
                if let Some(v) = stroke {
                    st.stroke = v;
                }
                if let Some(v) = stroke_width {
                    st.stroke_width = if v > 0.5 { v / h } else { v };
                }
                if let Some(v) = uppercase {
                    st.uppercase = v;
                }
                if let Some(v) = shadow {
                    st.shadow = v;
                }
                if let Some(v) = highlight {
                    st.highlight = v;
                }
                if let Some(v) = active {
                    st.active = v;
                }
                if let Some(v) = future_alpha {
                    st.future_alpha = v;
                }
                if let Some(v) = tracking {
                    st.tracking = v;
                }
                if let Some(v) = leading {
                    st.leading = v;
                }
            });
            return Ok(());
        }
        // This caption: its own text style, marked as overridden.
        let comp = proj.comp_mut(cid).ok_or(EngineError::NoComp)?;
        for l in comp.layers.iter_mut().filter(|l| this.contains(&l.id) && l.caption.is_some()) {
            let mut fields = vec![];
            if let Some(pr) = l.props.prop_mut("text/sourceText") {
                let edit = |d: &mut effectcraft_keyframe::TextDoc, fields: &mut Vec<Field>| {
                    if let Some(f) = &font {
                        d.font = f.clone();
                        fields.push(Field::Font);
                    }
                    if let Some(f) = &font_style {
                        d.style = f.clone();
                        fields.push(Field::Font);
                    }
                    if let Some(v) = size_frac {
                        d.size = v * h;
                        fields.push(Field::Size);
                    }
                    if let Some(v) = fill {
                        d.fill = v;
                        fields.push(Field::Fill);
                    }
                    if let Some(v) = stroke {
                        d.stroke = v;
                        d.apply_stroke = true;
                        fields.push(Field::Stroke);
                    }
                };
                if let effectcraft_keyframe::Value::Text(d) = &mut pr.value {
                    edit(d, &mut fields);
                }
                for k in pr.keys.iter_mut() {
                    if let effectcraft_keyframe::Value::Text(d) = &mut k.value {
                        edit(d, &mut vec![]);
                    }
                }
            }
            if let Some(m) = l.caption.as_mut() {
                m.overrides.extend(fields);
            }
        }
        Ok(())
    })?;
    Ok(json!({"track": id}))
}

/// `captions.setPlacement`.
fn set_placement(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "captions.setPlacement";
    let cid = comp_id(s, p)?;
    let id = track_id(s, p, cid, CMD)?;
    let anchor = match p.get("anchor") {
        None => None,
        Some(Value::Number(n)) => n.as_f64().map(|v| Anchor::Custom(v.clamp(0.0, 1.0))),
        Some(v) => match v.as_str().unwrap_or("") {
            "bottom" => Some(Anchor::Bottom),
            "top" => Some(Anchor::Top),
            "centre" | "center" | "middle" => Some(Anchor::Centre),
            x => return Err(bad(CMD, format!("anchor: bottom|top|centre|<0–1>, not `{x}`"))),
        },
    };
    let zone = match str_p(p, "safeZone") {
        None => None,
        Some(z) => Some(SafeZone::from_id(z).ok_or_else(|| bad(CMD, format!("safeZone: none|tiktok|reels|shorts, not `{z}`")))?),
    };
    let h_anchor = match str_p(p, "hAnchor") {
        None => None,
        Some(x) => Some(HAnchor::from_id(x).ok_or_else(|| bad(CMD, format!("hAnchor: left|centre|right, not `{x}`")))?),
    };
    // Hollistic: the margins and width are fractions of the frame. A value above 1 is pixels
    // given by mistake: it was clamped to 0.45 without a word, which put the captions near the
    // middle of the frame; now it is refused with the fraction it meant.
    for (k, side) in [("marginX", "width"), ("marginY", "height"), ("maxWidth", "width")] {
        if let Some(v) = f_p(p, k).filter(|v| v.is_finite() && *v > 1.0) {
            return Err(bad(CMD, format!("{k} is a fraction of the frame's {side} (0–1), not pixels: {v} px on a 1080-pixel frame is {:.3}", v / 1080.0)));
        }
    }
    let frac = |k: &str| f_p(p, k).filter(|v| v.is_finite()).map(|v| v.clamp(0.0, 0.45));
    let (mx, my) = (frac("marginX"), frac("marginY"));
    let mw = f_p(p, "maxWidth").filter(|v| v.is_finite()).map(|v| v.clamp(0.1, 1.0));
    quiet_merge(s, "Caption Placement", super::merge_p(p), |proj, _| {
        let t = track_mut(proj, cid, id)?;
        let set = |pl: &mut effectcraft_project::captions::Placement| {
            if let Some(a) = anchor {
                pl.anchor = a;
            }
            if let Some(z) = zone {
                pl.safe_zone = z;
            }
            if let Some(v) = mx {
                pl.margin_x = v;
            }
            if let Some(v) = my {
                pl.margin_y = v;
            }
            if let Some(v) = mw {
                pl.max_width = v;
            }
            if let Some(h) = h_anchor {
                pl.h_anchor = h;
            }
        };
        set(&mut t.placement);
        // A track theme that places its words itself follows too.
        let th = t.track_theme_mut();
        let before = th.clone();
        if let Some(pl) = th.layout.placement.as_mut() {
            set(pl);
        }
        th.touched(&before);
        Ok(())
    })?;
    Ok(json!({"track": id}))
}

/// `captions.setAnimation`.
fn set_animation(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "captions.setAnimation";
    let cid = comp_id(s, p)?;
    let id = track_id(s, p, cid, CMD)?;
    let preset = match str_p(p, "preset") {
        None => None,
        Some(x) => Some(AnimPreset::from_id(x).ok_or_else(|| bad(CMD, format!("preset: cut|fade|pop|slideUp, not `{x}`")))?),
    };
    let frames = |k: &str| p.get(k).and_then(Value::as_u64).map(|v| v.min(60) as u8);
    let (fi, fo) = (frames("inFrames"), frames("outFrames"));
    let pop = b_p(p, "wordPop");
    // Pop's and the word pop's overshoot (percent over 100, 0-30).
    let amount = |k: &str| -> Result<Option<u8>> {
        match p.get(k) {
            None => Ok(None),
            Some(v) => {
                v.as_f64().filter(|x| (0.0..=30.0).contains(x)).map(|x| Some(x.round() as u8)).ok_or_else(|| bad(CMD, format!("{k}: 0-30 (percent over 100)")))
            }
        }
    };
    let (pop_amount, word_pop_amount) = (amount("popAmount")?, amount("wordPopAmount")?);
    // In / Out of their own, past words, the idle loop.
    let page_in = page_anim_p(p, "pageIn", true)?;
    let page_out = page_anim_p(p, "pageOut", false)?;
    let past = past_p(p)?;
    let idle = idle_p(p)?;
    // The page-to-page transition.
    let transition = transition_p(p)?;
    // The track theme's own Word In, character animation and active word.
    let word_in = word_in_p(p)?;
    let character = character_p(p)?;
    let active = active_p(p)?;
    quiet_merge(s, "Caption Animation", super::merge_p(p), |proj, _| {
        // The track's theme's page animation (and the themes sharing it).
        let t = track_mut(proj, cid, id)?;
        t.edit_theme_animation(|ta| {
            let mut a = ta.page;
            if let Some(v) = preset {
                a.preset = v;
            }
            if let Some(v) = fi {
                a.in_frames = v;
            }
            if let Some(v) = fo {
                a.out_frames = v;
            }
            if let Some(v) = pop {
                a.word_pop = v;
            }
            if let Some(v) = pop_amount {
                a.pop_amount = v;
            }
            if let Some(v) = word_pop_amount {
                a.word_pop_amount = v;
            }
            ta.apply_legacy(a);
            let (i, o) = (page_in.map(|f| f(ta.page_in)), page_out.map(|f| f(ta.page_out)));
            if i.is_some() || o.is_some() {
                ta.set_in_out(i, o);
            }
            if let Some(f) = &past {
                ta.past = f(ta.past);
            }
            if let Some(f) = &idle {
                ta.idle = f(ta.idle);
            }
            if let Some(f) = &transition {
                ta.transition = f(ta.transition);
            }
        });
        if word_in.is_some() || character.is_some() || active.is_some() {
            t.edit_track_theme(|th| {
                if let Some(f) = &word_in {
                    f(&mut th.animation);
                }
                if let Some(f) = &character {
                    th.animation.character = f(th.animation.character);
                }
                if let Some(f) = &active {
                    th.active = f(th.active.clone());
                }
            });
        }
        Ok(())
    })?;
    Ok(json!({"track": id}))
}

type Patch<T> = Box<dyn Fn(T) -> T>;

/// `pageIn` / `pageOut` of `captions.setAnimation`: `{kind?, frames?, ease?}`,
/// what it leaves out stays.
fn page_anim_p(p: &Value, key: &str, is_in: bool) -> Result<Option<Patch<PageAnim>>> {
    const CMD: &str = "captions.setAnimation";
    let Some(v) = p.get(key) else { return Ok(None) };
    if !v.is_object() {
        return Err(bad(CMD, format!("{key}: {{kind?, frames?, ease?}}")));
    }
    let kind = match v.get("kind").and_then(Value::as_str) {
        None => None,
        Some(x) => {
            let names: Vec<&str> = PageKind::ALL.iter().map(|k| k.id()).collect();
            let k = PageKind::from_id(x).ok_or_else(|| bad(CMD, format!("{key}.kind: {}, not `{x}`", names.join("|"))))?;
            if is_in && k == PageKind::WordsOut {
                return Err(bad(CMD, format!("{key}.kind: wordsOut is for pageOut only")));
            }
            Some(k)
        }
    };
    let frames = match v.get("frames") {
        None => None,
        Some(f) => Some(f.as_f64().filter(|x| (0.0..=60.0).contains(x)).ok_or_else(|| bad(CMD, format!("{key}.frames: 0-60")))?.round() as u8),
    };
    let ease = match v.get("ease").and_then(Value::as_str) {
        None => None,
        Some(x) => Some(Ease::from_id(x).ok_or_else(|| bad(CMD, format!("{key}.ease: linear|out|inOut|back|in, not `{x}`")))?),
    };
    Ok(Some(Box::new(move |mut a: PageAnim| {
        if let Some(k) = kind {
            a.kind = k;
        }
        if let Some(f) = frames {
            a.frames = f;
        }
        if let Some(e) = ease {
            a.ease = e;
        }
        a
    })))
}

/// `past` of `captions.setAnimation`: `{kind?, amount?, colour?, frames?}`.
fn past_p(p: &Value) -> Result<Option<Patch<PastWords>>> {
    const CMD: &str = "captions.setAnimation";
    let Some(v) = p.get("past") else { return Ok(None) };
    if !v.is_object() {
        return Err(bad(CMD, "past: {kind?, amount?, colour?, frames?}"));
    }
    let kind = match v.get("kind").and_then(Value::as_str) {
        None => None,
        Some(x) => Some(PastKind::from_id(x).ok_or_else(|| bad(CMD, format!("past.kind: keep|dim|shrink|fade|colour, not `{x}`")))?),
    };
    let amount = match v.get("amount") {
        None => None,
        Some(a) => Some(a.as_f64().filter(|x| (0.0..=400.0).contains(x)).ok_or_else(|| bad(CMD, "past.amount: 0-400 (percent)"))?),
    };
    let colour = match v.get("colour").or_else(|| v.get("color")) {
        None => None,
        Some(Value::Null) => Some(None),
        Some(c) => Some(Some(color_p(c).ok_or_else(|| bad(CMD, "past.colour: [r, g, b, a?] (0-1) or #rrggbb"))?)),
    };
    let frames = match v.get("frames") {
        None => None,
        Some(f) => Some(f.as_f64().filter(|x| (0.0..=60.0).contains(x)).ok_or_else(|| bad(CMD, "past.frames: 0-60"))?.round() as u8),
    };
    Ok(Some(Box::new(move |mut w: PastWords| {
        if let Some(k) = kind {
            w.kind = k;
        }
        if let Some(a) = amount {
            w.amount = a;
        }
        if let Some(c) = colour {
            w.colour = c;
        }
        if let Some(f) = frames {
            w.frames = f;
        }
        w
    })))
}

/// `transition` of `captions.setAnimation`: `{kind?, frames?, ease?}`.
fn transition_p(p: &Value) -> Result<Option<Patch<Transition>>> {
    const CMD: &str = "captions.setAnimation";
    let Some(v) = p.get("transition") else { return Ok(None) };
    if !v.is_object() {
        return Err(bad(CMD, "transition: {kind?, frames?, ease?}"));
    }
    let kind = match v.get("kind").and_then(Value::as_str) {
        None => None,
        Some(x) => {
            let names: Vec<&str> = TransitionKind::ALL.iter().map(|k| k.id()).collect();
            Some(TransitionKind::from_id(x).ok_or_else(|| bad(CMD, format!("transition.kind: {}, not `{x}`", names.join("|"))))?)
        }
    };
    let frames = match v.get("frames") {
        None => None,
        Some(f) => Some(f.as_f64().filter(|x| (0.0..=60.0).contains(x)).ok_or_else(|| bad(CMD, "transition.frames: 0-60"))?.round() as u8),
    };
    let ease = match v.get("ease").and_then(Value::as_str) {
        None => None,
        Some(x) => Some(Ease::from_id(x).ok_or_else(|| bad(CMD, format!("transition.ease: linear|out|inOut|back|in, not `{x}`")))?),
    };
    Ok(Some(Box::new(move |mut t: Transition| {
        if let Some(k) = kind {
            t.kind = k;
        }
        if let Some(f) = frames {
            t.frames = f;
        }
        if let Some(e) = ease {
            t.ease = e;
        }
        t
    })))
}

/// `idle` of `captions.setAnimation`: `{kind?, amount?, speed?}`.
fn idle_p(p: &Value) -> Result<Option<Patch<Idle>>> {
    const CMD: &str = "captions.setAnimation";
    let Some(v) = p.get("idle") else { return Ok(None) };
    if !v.is_object() {
        return Err(bad(CMD, "idle: {kind?, amount?, speed?}"));
    }
    let kind = match v.get("kind").and_then(Value::as_str) {
        None => None,
        Some(x) => Some(IdleKind::from_id(x).ok_or_else(|| bad(CMD, format!("idle.kind: off|float|wiggle|pulse, not `{x}`")))?),
    };
    let num = |k: &str, max: f64| -> Result<Option<f64>> {
        match v.get(k) {
            None => Ok(None),
            Some(a) => a.as_f64().filter(|x| (0.0..=max).contains(x)).map(Some).ok_or_else(|| bad(CMD, format!("idle.{k}: 0-{max}"))),
        }
    };
    let (amount, speed) = (num("amount", 100.0)?, num("speed", 10.0)?);
    Ok(Some(Box::new(move |mut i: Idle| {
        if let Some(k) = kind {
            i.kind = k;
        }
        if let Some(a) = amount {
            i.amount = a;
        }
        if let Some(sp) = speed {
            i.speed = sp;
        }
        i
    })))
}

/// `wordIn` of `captions.setAnimation`: `{kind?, frames?, ease?, amount?,
/// future?}` patching the Word In that renders (a quote theme's: its reveal), a new kind without
/// an amount taking the kind's own; `null` goes back to the reveal / the old word pop.
fn word_in_p(p: &Value) -> Result<Option<Box<dyn Fn(&mut ThemeAnimation)>>> {
    const CMD: &str = "captions.setAnimation";
    let Some(v) = p.get("wordIn") else { return Ok(None) };
    if v.is_null() {
        return Ok(Some(Box::new(|a: &mut ThemeAnimation| a.word_in = None)));
    }
    if !v.is_object() {
        return Err(bad(CMD, "wordIn: {kind?, frames?, ease?, amount?, future?} or null"));
    }
    let kind = match v.get("kind").and_then(Value::as_str) {
        None => None,
        Some(x) => {
            let names: Vec<&str> = WordKind::ALL.iter().map(|k| k.id()).collect();
            Some(WordKind::from_id(x).ok_or_else(|| bad(CMD, format!("wordIn.kind: {}, not `{x}`", names.join("|"))))?)
        }
    };
    let frames = match v.get("frames") {
        None => None,
        Some(f) => Some(f.as_f64().filter(|x| (0.0..=60.0).contains(x)).ok_or_else(|| bad(CMD, "wordIn.frames: 0-60"))?.round() as u8),
    };
    let ease = match v.get("ease").and_then(Value::as_str) {
        None => None,
        Some(x) => Some(Ease::from_id(x).ok_or_else(|| bad(CMD, format!("wordIn.ease: linear|out|inOut|back|in, not `{x}`")))?),
    };
    let amount = match v.get("amount") {
        None => None,
        Some(a) => Some(a.as_f64().filter(|x| (0.0..=100.0).contains(x)).ok_or_else(|| bad(CMD, "wordIn.amount: 0-100 (the kind's unit)"))?),
    };
    let future = match v.get("future").and_then(Value::as_str) {
        None => None,
        Some(x) => Some(FutureWords::from_id(x).ok_or_else(|| bad(CMD, format!("wordIn.future: hidden|dimmed, not `{x}`")))?),
    };
    Ok(Some(Box::new(move |a: &mut ThemeAnimation| {
        let mut w = a.effective_word_in();
        if let Some(k) = kind {
            if k != w.kind && amount.is_none() {
                w.amount = k.default_amount();
            }
            w.kind = k;
        }
        if let Some(f) = frames {
            w.frames = f;
        }
        if let Some(e) = ease {
            w.ease = e;
        }
        if let Some(x) = amount {
            w.amount = x;
        }
        if let Some(f) = future {
            w.future = f;
        }
        a.word_in = Some(w);
    })))
}

/// `character` of `captions.setAnimation`: `{kind?, frames?}`.
fn character_p(p: &Value) -> Result<Option<Patch<CharAnim>>> {
    const CMD: &str = "captions.setAnimation";
    let Some(v) = p.get("character") else { return Ok(None) };
    if !v.is_object() {
        return Err(bad(CMD, "character: {kind?, frames?}"));
    }
    let kind = match v.get("kind").and_then(Value::as_str) {
        None => None,
        Some(x) => Some(CharKind::from_id(x).ok_or_else(|| bad(CMD, format!("character.kind: none|typewriter|scrambleIn|drop, not `{x}`")))?),
    };
    let frames = match v.get("frames") {
        None => None,
        Some(f) => Some(f.as_f64().filter(|x| (1.0..=30.0).contains(x)).ok_or_else(|| bad(CMD, "character.frames: 1-30 (a character)"))?.round() as u8),
    };
    Ok(Some(Box::new(move |mut c: CharAnim| {
        if let Some(k) = kind {
            c.kind = k;
        }
        if let Some(f) = frames {
            c.frames = f;
        }
        c
    })))
}

/// `active` of `captions.setAnimation`: `{kind?, motion?}` (the spoken word's look
/// and its motion; `motion: "none"` or null takes it off).
fn active_p(p: &Value) -> Result<Option<Patch<ActiveWord>>> {
    const CMD: &str = "captions.setAnimation";
    let Some(v) = p.get("active") else { return Ok(None) };
    if !v.is_object() {
        return Err(bad(CMD, "active: {kind?, motion?}"));
    }
    let kind = match v.get("kind").and_then(Value::as_str) {
        None => None,
        Some(x) => {
            let names: Vec<&str> = ActiveKind::ALL.iter().map(|k| k.id()).collect();
            Some(ActiveKind::from_id(x).ok_or_else(|| bad(CMD, format!("active.kind: {}, not `{x}`", names.join("|"))))?)
        }
    };
    let motion = match v.get("motion") {
        None => None,
        Some(Value::Null) => Some(None),
        Some(m) => match m.as_str() {
            Some("none") => Some(None),
            Some(x) if Motion::from_id(x).is_some() => Some(Motion::from_id(x)),
            _ => return Err(bad(CMD, format!("active.motion: none|bounce|shake, not `{m}`"))),
        },
    };
    Ok(Some(Box::new(move |mut a: ActiveWord| {
        if let Some(k) = kind {
            a.kind = k;
        }
        if let Some(m) = motion {
            a.motion = m;
        }
        a
    })))
}

/// Quote captions — `captions.setQuote`: whether quotes are found and their look.
fn set_quote(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "captions.setQuote";
    let cid = comp_id(s, p)?;
    let id = track_id(s, p, cid, CMD)?;
    let h = s.project.comp(cid).map(|c| c.height).unwrap_or(1080).max(1) as f64;
    let auto = b_p(p, "auto");
    let font = str_p(p, "font").map(str::to_string);
    let font_style = str_p(p, "fontStyle").map(str::to_string);
    let variations: Option<Vec<(String, f32)>> = match p.get("variations") {
        None => None,
        Some(Value::Object(m)) => Some(m.iter().filter_map(|(k, v)| v.as_f64().filter(|x| x.is_finite()).map(|x| (k.clone(), x as f32))).collect()),
        Some(_) => return Err(bad(CMD, "variations: {axis: value} (e.g. {\"wght\": 300, \"wdth\": 75})")),
    };
    let size = f_p(p, "size").filter(|v| v.is_finite() && *v > 0.0).map(|v| if v > 1.0 { v / h } else { v });
    let size = size.or(f_p(p, "sizePx").filter(|v| v.is_finite() && *v > 0.0).map(|v| v / h)).map(|v| v.clamp(0.002, 1.0));
    let gradient: Option<[[f32; 4]; 2]> = match p.get("gradient") {
        None => None,
        Some(Value::Array(a)) if a.len() == 2 => match (a.first().and_then(color_p), a.get(1).and_then(color_p)) {
            (Some(x), Some(y)) => Some([x, y]),
            _ => return Err(bad(CMD, "gradient: [start colour, end colour]")),
        },
        Some(_) => return Err(bad(CMD, "gradient: [start colour, end colour]")),
    };
    let angle = f_p(p, "angle").filter(|v| v.is_finite()).map(|v| v.rem_euclid(360.0));
    let uppercase = b_p(p, "uppercase");
    let shadow = b_p(p, "shadow");
    let tracking = f_p(p, "tracking").filter(|v| v.is_finite()).map(|v| v.clamp(-500.0, 2000.0));
    let lines = p.get("lines").and_then(Value::as_u64).map(|v| v.clamp(1, 6) as u8);
    let rise = f_p(p, "rise").filter(|v| v.is_finite()).map(|v| v.clamp(0.0, 3.0));
    let reveal = p.get("revealFrames").and_then(Value::as_u64).map(|v| v.clamp(1, 60) as u8);
    quiet_merge(s, "Quote Captions", super::merge_p(p), |proj, _| {
        // The quote theme (`quote-gradient`) and the quoted-speech rule.
        let t = track_mut(proj, cid, id)?;
        t.edit_quote(|q| {
            if let Some(v) = auto {
                q.auto = v;
            }
            if let Some(v) = &font {
                q.font = v.clone();
                // Another font's axes don't carry over unless given.
                if variations.is_none() {
                    q.variations.clear();
                }
            }
            if let Some(v) = &font_style {
                q.font_style = v.clone();
            }
            if let Some(v) = &variations {
                q.variations = v.clone();
            }
            if let Some(v) = size {
                q.size = v;
            }
            if let Some(v) = gradient {
                q.gradient = v;
            }
            if let Some(v) = angle {
                q.angle = v;
            }
            if let Some(v) = uppercase {
                q.uppercase = v;
            }
            if let Some(v) = shadow {
                q.shadow = v;
            }
            if let Some(v) = tracking {
                q.tracking = v;
            }
            if let Some(v) = lines {
                q.lines = v;
            }
            if let Some(v) = rise {
                q.rise = v;
            }
            if let Some(v) = reveal {
                q.reveal_frames = v;
            }
        });
        Ok(())
    })?;
    Ok(json!({"track": id}))
}

/// Quote captions — `captions.markQuote`: show these captions' words as a quote (`on`,
/// the default), or not (`on: false` unmarks the whole quote each one is part of).
fn mark_quote(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "captions.markQuote";
    let cid = comp_id(s, p)?;
    let (_, ids) = layers_p(s, p)?;
    let on = b_p(p, "on").unwrap_or(true);
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let metas: Vec<(u64, BlockKey)> = ids.iter().filter_map(|id| comp.layer(*id).and_then(|l| l.caption.as_ref().map(|m| (m.track, m.key)))).collect();
    let Some(&(track, _)) = metas.first() else { return Err(bad(CMD, "select a caption (or pass `layers`)")) };
    let t = comp.captions.as_ref().and_then(|c| c.track(track)).ok_or_else(|| bad(CMD, format!("no caption track {track}")))?;
    let plan = csync::plan(&s.project, comp, t);
    let mut ranges: Vec<(SourceKey, Tick, Tick)> = vec![];
    for (_, key) in metas.iter().filter(|(t, _)| *t == track) {
        let Some(sp) = plan.iter().find(|x| x.key == *key) else { continue };
        // The captions of its speech in order; a quote spread over pages is unmarked whole.
        let same: Vec<&csync::Spec> = plan.iter().filter(|x| x.source == sp.source).collect();
        let Some(i) = same.iter().position(|x| x.key == sp.key) else { continue };
        let (mut a, mut b) = (i, i);
        if !on && sp.quote {
            while a > 0 && same.get(a - 1).is_some_and(|x| x.quote) {
                a -= 1;
            }
            while same.get(b + 1).is_some_and(|x| x.quote) {
                b += 1;
            }
        }
        // To the last display item's last word (a joined number is several).
        let first = same.get(a).and_then(|x| x.media_span()).map(|w| w.0);
        let last = same.get(b).and_then(|x| x.media_span()).map(|w| w.1);
        if let (Some(x), Some(y)) = (first, last) {
            ranges.push((sp.source, x, y));
        }
    }
    if ranges.is_empty() {
        return Err(bad(CMD, "the caption has no words"));
    }
    let n = ranges.len();
    quiet(s, if on { "Show as Quote" } else { "Not a Quote" }, |proj, _| {
        let t = track_mut(proj, cid, track)?;
        // A theme mark: the quote theme, or the track's own ("not a quote").
        let theme = if on { ThemeRef::Id(t.ensure_quote_theme()) } else { ThemeRef::Track };
        for (source, from, to) in &ranges {
            // A mark this one covers is replaced by it.
            t.marks.retain(|m| !(m.source == *source && m.from >= *from && m.to <= *to));
            t.marks.push(ThemeMark { source: *source, from: *from, to: *to, theme: theme.clone(), scope: Scope::Words });
        }
        Ok(())
    })?;
    Ok(json!({"captions": n, "quote": on}))
}

/// `captions.setScope`: where a style or position change made on one caption goes.
fn set_scope(s: &mut Session, p: &Value) -> Result<Value> {
    let this = match str_p(p, "scope").unwrap_or("toggle") {
        "this" => true,
        "all" => false,
        _ => !s.state.captions_this,
    };
    s.state.captions_this = this;
    Ok(json!({"scope": if this { "this" } else { "all" }}))
}

fn set_vocabulary(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "captions.vocabulary";
    let cid = comp_id(s, p)?;
    let words: Vec<String> = p
        .get("words")
        .and_then(Value::as_array)
        .ok_or_else(|| bad(CMD, "missing `words`"))?
        .iter()
        .filter_map(|w| w.as_str().map(|x| x.trim().to_string()))
        .filter(|w| !w.is_empty())
        .collect();
    let n = words.len();
    quiet(s, "Caption Vocabulary", |proj, _| {
        let c = proj.comp_mut(cid).ok_or(EngineError::NoComp)?;
        c.captions.get_or_insert_with(Captions::default).vocabulary = words;
        Ok(())
    })?;
    Ok(json!({"words": n}))
}

// ---------------------------------------------------------------- blocks

/// The caption layer `layer` (param or the first selected).
fn caption_layer(s: &Session, p: &Value, cid: ItemId, cmd: &str) -> Result<(LayerId, u64, BlockKey)> {
    let (_, ids) = layers_p(s, p)?;
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    ids.iter()
        .find_map(|id| comp.layer(*id).and_then(|l| l.caption.as_ref().map(|m| (l.id, m.track, m.key))))
        .ok_or_else(|| bad(cmd, "select a caption (or pass `layer`)"))
}

fn spec_of(s: &Session, cid: ItemId, track: u64, key: BlockKey) -> Option<csync::Spec> {
    let comp = s.project.comp(cid)?;
    let t = comp.captions.as_ref()?.track(track)?;
    csync::plan(&s.project, comp, t).into_iter().find(|x| x.key == key)
}

/// `captions.editText`.
fn edit_text(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "captions.editText";
    let cid = comp_id(s, p)?;
    let (lid, _, _) = caption_layer(s, p, cid, CMD)?;
    let text = str_p(p, "text").ok_or_else(|| bad(CMD, "missing `text`"))?.to_string();
    let ok = quiet(s, "Edit Caption", |proj, _| Ok(csync::edit_text(proj, cid, lid, &text)))?;
    if !ok {
        return Err(bad(CMD, "not a caption"));
    }
    let detached = s.project.comp(cid).and_then(|c| c.layer(lid)).and_then(|l| l.caption.as_ref()).is_some_and(|m| m.overrides.contains(&Field::Text));
    Ok(json!({"layer": lid.0, "detached": detached}))
}

/// `captions.replace {comp?, track?, find, replace?, matchCase?, wholeWord?, all?, layer?}`:
/// the text of the track's captions with `find` replaced (all matches of every caption, or with
/// `layer` those of that caption; `all: false`: only the first match of the first caption with
/// one). One undo step; each caption takes the same text path as `captions.editText`, so the
/// words keep following the transcript (a replacement of another word count keeps the caption's
/// timing, as an edit does).
fn replace(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "captions.replace";
    let cid = comp_id(s, p)?;
    let track = track_id(s, p, cid, CMD)?;
    let find = str_p(p, "find").filter(|f| !f.is_empty()).ok_or_else(|| bad(CMD, "missing `find`"))?.to_string();
    let with = str_p(p, "replace").unwrap_or("").to_string();
    let (case, whole, all) = (b_p(p, "matchCase").unwrap_or(false), b_p(p, "wholeWord").unwrap_or(false), b_p(p, "all").unwrap_or(true));
    let only = p.get("layer").and_then(Value::as_u64).map(LayerId);
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let t = comp.captions.as_ref().and_then(|c| c.track(track)).ok_or_else(|| bad(CMD, format!("no caption track {track}")))?;
    if let Some(l) = only
        && !comp.layer(l).and_then(|x| x.caption.as_ref()).is_some_and(|m| m.track == track)
    {
        return Err(bad(CMD, "`layer` is not a caption of the track"));
    }
    // (layer, new text) of every caption that changes, in time order.
    let mut layers: Vec<&effectcraft_project::Layer> = comp.layers.iter().filter(|l| l.caption.as_ref().is_some_and(|m| m.track == track)).collect();
    layers.sort_by_key(|l| (l.in_point, l.id));
    let mut edits: Vec<(LayerId, String)> = vec![];
    let mut matches = 0usize;
    for l in layers {
        if (only.is_some() && only != Some(l.id)) || t.hidden.iter().any(|k| l.caption.as_ref().is_some_and(|m| m.key == *k)) {
            continue;
        }
        if !all && matches > 0 {
            break;
        }
        let text = csync::layer_text(l).split_whitespace().collect::<Vec<_>>().join(" ");
        let (new, n) = effectcraft_captions::find::replace(&text, &find, &with, case, whole, all);
        if n > 0 {
            let new = new.split_whitespace().collect::<Vec<_>>().join(" ");
            matches += n;
            if new != text {
                edits.push((l.id, new));
            }
        }
    }
    if matches == 0 {
        return Ok(json!({"replaced": 0, "captions": 0, "layers": []}));
    }
    let changed: Vec<u64> = edits.iter().map(|(l, _)| l.0).collect();
    if !edits.is_empty() {
        quiet(s, "Replace in Captions", |proj, _| {
            for (lid, text) in &edits {
                csync::edit_text(proj, cid, *lid, text);
            }
            Ok(())
        })?;
    }
    Ok(json!({"replaced": matches, "captions": changed.len(), "layers": changed}))
}

/// `captions.split`: a page starts at word `at` (0-based in the caption).
fn split(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "captions.split";
    let cid = comp_id(s, p)?;
    let (lid, track, key) = caption_layer(s, p, cid, CMD)?;
    let at = p.get("at").and_then(Value::as_u64).ok_or_else(|| bad(CMD, "missing `at` (word index)"))? as usize;
    let spec = spec_of(s, cid, track, key).ok_or_else(|| bad(CMD, "the caption has no words"))?;
    // A caption with a text of its own splits that text.
    if let Some(l) = s.project.comp(cid).and_then(|c| c.layer(lid)).filter(|l| csync::is_detached(l)) {
        let (before, a, b) = csync::split_own(&spec, l, at)
            .ok_or_else(|| bad(CMD, "this caption's own text can't be split there (it needs two words of its own, over two spoken words)"))?;
        quiet(s, "Split Caption", |proj, _| {
            let t = track_mut(proj, cid, track)?;
            t.breaks.retain(|b| !(b.source == spec.source && b.before == before));
            t.breaks.push(Break { source: spec.source, before, split: true });
            csync::place_own_texts(proj, cid, &[(lid, a)], Some((track, spec.source, before, b)));
            Ok(())
        })?;
        return Ok(json!({"split": at}));
    }
    // An edit just spread the caption's words over the captions after it (they no
    // longer fit one page): `at` counts on into them.
    let tokens: Vec<csync::Token> = if at >= spec.tokens.len() {
        s.project.comp(cid).and_then(|c| Some(csync::tokens_on(&csync::plan(&s.project, c, c.captions.as_ref()?.track(track)?), &spec))).unwrap_or_default()
    } else {
        spec.tokens.clone()
    };
    if at == 0 || at >= tokens.len() {
        return Err(bad(CMD, format!("`at` must be 1–{}", spec.tokens.len().saturating_sub(1))));
    }
    let before = tokens[at].media;
    quiet(s, "Split Caption", |proj, _| {
        let t = track_mut(proj, cid, track)?;
        t.breaks.retain(|b| !(b.source == spec.source && b.before == before));
        t.breaks.push(Break { source: spec.source, before, split: true });
        Ok(())
    })?;
    Ok(json!({"split": at}))
}

/// `captions.merge`: two or more captions become one (every break inside them is forbidden).
fn merge(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "captions.merge";
    let cid = comp_id(s, p)?;
    let (_, ids) = layers_p(s, p)?;
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let metas: Vec<(u64, BlockKey)> = ids.iter().filter_map(|id| comp.layer(*id).and_then(|l| l.caption.as_ref().map(|m| (m.track, m.key)))).collect();
    let Some(&(track, _)) = metas.first() else { return Err(bad(CMD, "select two captions to merge")) };
    let mut specs: Vec<csync::Spec> = metas.iter().filter(|(t, _)| *t == track).filter_map(|(_, k)| spec_of(s, cid, track, *k)).collect();
    specs.sort_by_key(|x| x.start);
    if specs.len() < 2 || specs.iter().any(|x| x.source != specs[0].source) {
        return Err(bad(CMD, "select two or more captions of the same speech"));
    }
    let source = specs[0].source;
    let words: Vec<Tick> = specs.iter().flat_map(|x| x.tokens.iter().map(|t| t.media)).skip(1).collect();
    // Across a change of theme the earlier caption's theme goes over
    // the merged words (a word mark, in the same undo step), so the edge no longer splits them.
    let own = caps(&s.project, cid).and_then(|c| c.track(track)).map(|t| t.theme.clone()).unwrap_or_default();
    let extend: Option<ThemeMark> = specs.iter().any(|x| x.theme != specs[0].theme).then(|| {
        let from = specs.first().and_then(|x| x.media_span()).map(|w| w.0).unwrap_or_default();
        // To the last item's last word.
        let to = specs.last().and_then(|x| x.media_span()).map(|w| w.1).unwrap_or(from);
        let theme = if specs[0].theme == own { ThemeRef::Track } else { ThemeRef::Id(specs[0].theme.clone()) };
        ThemeMark { source, from, to, theme, scope: Scope::Words }
    });
    let apply = |t: &mut CaptionTrack| {
        t.breaks.retain(|b| !(b.source == source && words.contains(&b.before)));
        t.breaks.extend(words.iter().map(|w| Break { source, before: *w, split: false }));
        if let Some(m) = &extend {
            put_mark(t, m.clone());
        }
    };
    // A merge the captions can't hold (the joined words are too wide for the
    // caption's lines) isn't recorded: the other hand splits and merges stay as they are.
    let first = specs.first().and_then(|x| x.tokens.first()).map(|t| t.media);
    let held = s.project.comp(cid).and_then(|c| Some((c, c.captions.as_ref()?.track(track)?.clone()))).is_some_and(|(c, mut t)| {
        apply(&mut t);
        csync::plan(&s.project, c, &t).iter().any(|x| {
            x.source == source && first.is_some_and(|f| x.tokens.iter().any(|t| t.media == f)) && words.iter().all(|w| x.tokens.iter().any(|t| t.media == *w))
        })
    });
    if !held {
        s.toast("Merge Captions: the merged words don't fit on one caption (too wide for its lines)");
        return Ok(json!({"merged": 0, "held": false}));
    }
    // With a caption of its own text among them, the merged caption keeps both
    // texts: joined, its own.
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let layer_of = |k: BlockKey| comp.layers.iter().find(|l| l.caption.as_ref().is_some_and(|m| m.track == track && m.key == k));
    let mut own_texts: Option<(LayerId, String)> = None;
    if specs.iter().any(|x| layer_of(x.key).is_some_and(csync::is_detached))
        && let Some(l) = layer_of(specs[0].key)
    {
        let text = specs.iter().filter_map(|x| layer_of(x.key).map(|l| csync::own_text(l, x))).collect::<Vec<_>>().join(" ");
        own_texts = Some((l.id, text));
    }
    quiet(s, "Merge Captions", |proj, _| {
        apply(track_mut(proj, cid, track)?);
        if let Some(o) = own_texts {
            csync::place_own_texts(proj, cid, &[o], None);
        }
        Ok(())
    })?;
    Ok(json!({"merged": specs.len(), "held": true}))
}

// ---------------------------------------------------------------- themes

/// What `captions.applyTheme` themes.
enum ThemeTarget {
    Track,
    Layers(Vec<LayerId>),
    /// One span of words or several (a selection over several sources).
    Words(Vec<(SourceKey, Tick, Tick)>),
}

fn theme_target(cmd: &str, p: &Value) -> Result<ThemeTarget> {
    const HELP: &str = "target: \"track\" | {layers: [..]} | {words: {source | item, from, to} | [{source | item, from, to}, ..]}";
    let t = p.get("target").ok_or_else(|| bad(cmd, format!("missing `target` ({HELP})")))?;
    if t.as_str() == Some("track") {
        return Ok(ThemeTarget::Track);
    }
    if let Some(ls) = t.get("layers").and_then(Value::as_array) {
        return Ok(ThemeTarget::Layers(ls.iter().filter_map(Value::as_u64).map(LayerId).collect()));
    }
    let Some(w) = t.get("words") else { return Err(bad(cmd, HELP)) };
    // A list of spans.
    if let Some(list) = w.as_array() {
        if list.is_empty() {
            return Err(bad(cmd, "words: an empty list"));
        }
        let mut spans = vec![];
        for x in list {
            spans.extend(word_spans(cmd, x)?);
        }
        return Ok(ThemeTarget::Words(spans));
    }
    word_spans(cmd, w).map(ThemeTarget::Words)
}

/// One `target.words` span: its source and its first and last word's media times.
/// pub(super): `edit.cutWords` takes the same words.
pub(super) fn word_spans(cmd: &str, w: &Value) -> Result<Vec<(SourceKey, Tick, Tick)>> {
    let source = match w.get("source") {
        Some(v) => serde_json::from_value::<SourceKey>(v.clone()).map_err(|_| bad(cmd, "words.source: \"mix\" or {footage: {item, track}}"))?,
        None => {
            let item = w.get("item").and_then(Value::as_u64).ok_or_else(|| bad(cmd, "words: give `source` or `item`"))?;
            let track = w.get("audioTrack").and_then(Value::as_u64).unwrap_or(0).min(u32::MAX as u64) as u32;
            SourceKey::Footage { item: ItemId(item), track }
        }
    };
    let secs = |k: &str| w.get(k).and_then(Value::as_f64).filter(|v| v.is_finite()).ok_or_else(|| bad(cmd, format!("words.{k}: media seconds")));
    let (from, to) = (secs("from")?, secs("to")?);
    if from > to {
        return Err(bad(cmd, "words: `from` is after `to`"));
    }
    Ok(vec![(source, Tick::from_seconds_f64(from), Tick::from_seconds_f64(to))])
}

/// `captions.applyTheme`: a theme for the whole track, chosen captions (caption marks) or a span
/// of words (a word mark). One undo step.
fn apply_theme(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "captions.applyTheme";
    let cid = comp_id(s, p)?;
    let target = theme_target(CMD, p)?;
    let name = str_p(p, "theme").ok_or_else(|| bad(CMD, "missing `theme` (a key of the track's themes, or \"track\")"))?.to_string();
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    // The track: the captions' (layers), else `track` / the first.
    let track = match &target {
        ThemeTarget::Layers(ids) => match ids.iter().find_map(|id| comp.layer(*id).and_then(|l| l.caption.as_ref()).map(|m| m.track)) {
            Some(t) => t,
            None => return Err(bad(CMD, "target.layers: no caption among them")),
        },
        _ => track_id(s, p, cid, CMD)?,
    };
    let t = comp.captions.as_ref().and_then(|c| c.track(track)).ok_or_else(|| bad(CMD, format!("no caption track {track}")))?;
    // A name that isn't a key of the track's themes is a library theme, copied
    // into the track by value in the same undo step as the assignment (C-28). A key that holds
    // another library theme (a built-in's copy saved as a user theme keeps its key) is read as
    // the library id: the library theme gets a suffixed key. "track" stays the mark target it was.
    let known = t.themes.get(&name).is_some_and(|x| x.library_id.as_deref().is_none_or(|l| l == name));
    let (name, copy) = if known || (name == "track" && !matches!(target, ThemeTarget::Track)) {
        (name, None)
    } else {
        match library::resolve(s, t, &name, CMD) {
            Ok(r) => r,
            Err(_) if t.themes.contains_key(&name) => (name, None),
            Err(e) => return Err(e),
        }
    };
    let known = copy.is_some() || t.themes.contains_key(&name);
    let theme = match &target {
        ThemeTarget::Track if known => ThemeRef::Id(name.clone()),
        ThemeTarget::Track => return Err(bad(CMD, format!("the track has no theme `{name}`"))),
        _ if name == "track" => ThemeRef::Track,
        _ if known => ThemeRef::Id(name.clone()),
        _ => return Err(bad(CMD, format!("the track has no theme `{name}`"))),
    };
    let marks: Vec<ThemeMark> = match &target {
        ThemeTarget::Track => vec![],
        ThemeTarget::Layers(ids) => {
            let plan = csync::plan(&s.project, comp, t);
            let keys: Vec<BlockKey> =
                ids.iter().filter_map(|id| comp.layer(*id).and_then(|l| l.caption.as_ref()).filter(|m| m.track == track).map(|m| m.key)).collect();
            let marks: Vec<ThemeMark> = plan
                .iter()
                .filter(|x| keys.contains(&x.key))
                .filter_map(|x| {
                    let (a, b) = x.media_span()?; // To the last item's last word
                    Some(ThemeMark { source: x.source, from: a, to: b, theme: theme.clone(), scope: Scope::Caption })
                })
                .collect();
            if marks.is_empty() {
                return Err(bad(CMD, "the captions have no words"));
            }
            marks
        }
        ThemeTarget::Words(spans) => {
            let mut marks = vec![];
            for (source, from, to) in spans {
                // Snapped to the words' own starts (a millisecond either way: times given in seconds).
                let ms = Tick::from_seconds_f64(0.001);
                let inside: Vec<Tick> = word_starts(&s.project, cid, *source, t.task).into_iter().filter(|w| *w >= *from - ms && *w <= *to + ms).collect();
                let (Some(&a), Some(&b)) = (inside.iter().min(), inside.iter().max()) else {
                    return Err(bad(CMD, "words: no words of that source start between `from` and `to`"));
                };
                marks.push(ThemeMark { source: *source, from: a, to: b, theme: theme.clone(), scope: Scope::Words });
            }
            marks
        }
    };
    let n = marks.len();
    let copied = copy.is_some();
    // A library theme goes first in the recent list (the gallery's "most used").
    let from_library: Option<String> = copy.as_ref().and_then(|c| c.library_id.clone()).or_else(|| t.themes.get(&name).and_then(|x| x.library_id.clone()));
    quiet(s, "Apply Caption Theme", |proj, _| {
        let t = track_mut(proj, cid, track)?;
        if let Some(c) = copy {
            t.themes.insert(name.clone(), c);
        }
        match (&target, &theme) {
            (ThemeTarget::Track, ThemeRef::Id(id)) => t.theme = id.clone(),
            _ => marks.into_iter().for_each(|m| put_mark(t, m)),
        }
        Ok(())
    })?;
    if let Some(id) = from_library {
        super::looks::touch_recent(s, &id);
    }
    Ok(json!({"track": track, "theme": name, "marks": n, "copied": copied}))
}

/// `captions.setRule`: words a rule finds (quoted speech) get a theme, or the rule goes (`theme:
/// null`). One undo step. `captions.setQuote {auto}` is the same for the quote theme.
fn set_rule(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "captions.setRule";
    let cid = comp_id(s, p)?;
    let id = track_id(s, p, cid, CMD)?;
    let kind = match str_p(p, "kind") {
        Some("quotedSpeech") => RuleKind::QuotedSpeech,
        // One speaker's words (`speaker`: an id of the track's speakers).
        Some("speaker") => {
            let known = caps(&s.project, cid).and_then(|c| c.track(id)).map(|t| t.speakers.clone()).unwrap_or_default();
            let sp = p
                .get("speaker")
                .and_then(Value::as_u64)
                .and_then(|x| u32::try_from(x).ok())
                .ok_or_else(|| bad(CMD, "kind speaker: give `speaker` (an id from captions.info's speakers)"))?;
            if !known.iter().any(|k| k.id == sp) {
                return Err(bad(CMD, format!("the track has no speaker {sp} (Find Speakers first; captions.info lists its speakers)")));
            }
            RuleKind::Speaker(sp)
        }
        other => return Err(bad(CMD, format!("kind: quotedSpeech | speaker, not `{}`", other.unwrap_or("")))),
    };
    let theme: Option<String> = match p.get("theme") {
        None => return Err(bad(CMD, "missing `theme` (a key of the track's themes, or null: off)")),
        Some(Value::Null) => None,
        Some(Value::String(x)) => Some(x.clone()),
        Some(_) => return Err(bad(CMD, "theme: a key of the track's themes, or null")),
    };
    let t = caps(&s.project, cid).and_then(|c| c.track(id)).ok_or_else(|| bad(CMD, format!("no caption track {id}")))?;
    // The quote look is made when the track has lost it (a file a script wrote).
    // Another name is a library theme, copied into the track as
    // `captions.applyTheme` copies it (same undo step).
    let (theme, copy) = match theme {
        Some(x) if !t.themes.contains_key(&x) && x != QUOTE_GRADIENT => {
            let (key, copy) = library::resolve(s, t, &x, CMD)?;
            (Some(key), copy)
        }
        other => (other, None),
    };
    quiet(s, "Caption Rule", |proj, _| {
        let t = track_mut(proj, cid, id)?;
        if let (Some(key), Some(c)) = (&theme, copy) {
            t.themes.insert(key.clone(), c);
        }
        if theme.as_deref() == Some(QUOTE_GRADIENT) && !t.themes.contains_key(QUOTE_GRADIENT) {
            let mut q =
                effectcraft_project::caption_theme::CaptionTheme::from_quote(&effectcraft_project::captions::QuoteStyle::default(), &t.style(), t.animation());
            // The track's In / Out, past words and idle too.
            q.animation.take_motion(&t.track_theme().animation);
            t.themes.insert(QUOTE_GRADIENT.into(), q);
        }
        t.set_rule(kind, theme.clone());
        Ok(())
    })?;
    let (kind_name, speaker) = match kind {
        RuleKind::Speaker(sp) => ("speaker", Some(sp)),
        RuleKind::Emphasis => ("emphasis", None),
        RuleKind::QuotedSpeech => ("quotedSpeech", None),
    };
    Ok(json!({"track": id, "kind": kind_name, "speaker": speaker, "theme": theme}))
}

/// `captions.emphasis {comp?, track?, auto?, words?, layers?, on?}`: emphasis for the
/// track's words. `auto` turns the automatic picks (one word in six at most: numbers, proper nouns,
/// long words, words said louder or slower) on or off; `words` ({source | item, from, to} media
/// seconds, or a list of those) or `layers` (captions: all their words) are emphasised (`on`, the
/// default) or not by hand, which beats the automatic picks and follows the words through cuts and
/// re-segmenting. One undo step.
fn emphasis(s: &mut Session, p: &Value) -> Result<Value> {
    use effectcraft_project::captions::EmphasisMark;
    const CMD: &str = "captions.emphasis";
    let cid = comp_id(s, p)?;
    let id = track_id(s, p, cid, CMD)?;
    let auto = match p.get("auto") {
        None | Some(Value::Null) => None,
        Some(Value::Bool(b)) => Some(*b),
        Some(_) => return Err(bad(CMD, "auto: true | false")),
    };
    let on = b_p(p, "on").unwrap_or(true);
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
        let (_, ids) = layers_p(s, p)?;
        let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
        // The track planned once, not once per selected caption.
        let plan = comp.captions.as_ref().and_then(|c| c.track(id)).map(|t| csync::plan(&s.project, comp, t)).unwrap_or_default();
        for l in ids {
            let Some(m) = comp.layer(l).and_then(|x| x.caption.as_ref()).filter(|m| m.track == id) else { continue };
            if let Some(spec) = plan.iter().find(|x| x.key == m.key)
                && let Some((a, b)) = spec.media_span()
            {
                // To the last item's last word.
                spans.push((spec.source, a, b));
            }
        }
    }
    if auto.is_none() && spans.is_empty() {
        return Err(bad(CMD, "give `auto`, `words` or `layers`"));
    }
    let marks = quiet(s, "Caption Emphasis", |proj, _| {
        let t = track_mut(proj, cid, id)?;
        if let Some(a) = auto {
            let theme = a.then(|| t.theme.clone());
            t.set_rule(RuleKind::Emphasis, theme);
        }
        for (source, from, to) in spans {
            t.emphasis.retain(|m| !(m.source == source && m.from >= from && m.to <= to));
            t.emphasis.push(EmphasisMark { source, from, to, on });
        }
        Ok(t.emphasis.len())
    })?;
    let now = caps(&s.project, cid).and_then(|c| c.track(id)).map(|t| t.rule(RuleKind::Emphasis).is_some()).unwrap_or(false);
    Ok(json!({"track": id, "auto": now, "marks": marks}))
}

/// What `captions.setRules` takes: (parameter, lowest, highest). The ranges hold
/// every value `Rules::for_mode` gives a Length, with room either side.
const RULE_RANGES: [(&str, f64, f64); 8] = [
    ("lines", 1.0, 4.0),
    ("maxChars", 8.0, 80.0),
    ("wordsMax", 1.0, 40.0),
    ("pageMin", 0.1, 10.0),
    ("pageMax", 0.5, 20.0),
    ("linger", 0.0, 3.0),
    ("joinGap", 0.0, 10.0),
    ("cpsWarn", 0.0, 60.0),
];

/// `captions.setRules {comp?, track?, lines?, maxChars?, wordsMax?, pageMin?, pageMax?,
/// linger?, cpsWarn?, merge?}`: the track's segmentation numbers (the Captions panel's Settings
/// sliders), clamped to [`RULE_RANGES`]; the captions re-segment. One undo step (`merge` folds a
/// drag's steps). A Length change (`captions.resegment`) resets them to its table.
fn set_rules(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "captions.setRules";
    let cid = comp_id(s, p)?;
    let id = track_id(s, p, cid, CMD)?;
    let mut given: Vec<(&str, f64)> = vec![];
    for (k, lo, hi) in RULE_RANGES {
        match p.get(k) {
            None | Some(Value::Null) => {}
            Some(v) => {
                let x = v.as_f64().filter(|x| x.is_finite()).ok_or_else(|| bad(CMD, format!("{k}: a number ({lo}–{hi})")))?;
                given.push((k, x.clamp(lo, hi)));
            }
        }
    }
    if given.is_empty() {
        return Err(bad(CMD, format!("give at least one of: {}", RULE_RANGES.iter().map(|r| r.0).collect::<Vec<_>>().join(", "))));
    }
    let rules = quiet_merge(s, "Caption Rules", super::merge_p(p), |proj, _| {
        let r = &mut track_mut(proj, cid, id)?.rules;
        let whole = |x: f64| x.round();
        for (k, x) in &given {
            match *k {
                "lines" => r.lines = whole(*x) as u8,
                "maxChars" => r.max_chars = whole(*x) as u16,
                "wordsMax" => r.words_max = whole(*x) as u8,
                "pageMin" => r.page_min = *x,
                "pageMax" => r.page_max = *x,
                "linger" => r.linger = *x,
                "joinGap" => r.join_gap = *x,
                "cpsWarn" => r.cps_warn = *x,
                _ => {}
            }
        }
        // The numbers stay in order: the one given moves the other.
        r.words_min = r.words_min.min(r.words_max);
        r.words_target = r.words_target.min(r.words_max).max(r.words_min);
        if r.page_min > r.page_max {
            if given.iter().any(|(k, _)| *k == "pageMin") {
                r.page_max = r.page_min;
            } else {
                r.page_min = r.page_max;
            }
        }
        Ok(r.clone())
    })?;
    Ok(json!({"track": id, "rules": serde_json::to_value(rules).unwrap_or_default()}))
}

/// `captions.restoreHidden`.
fn restore_hidden(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "captions.restoreHidden";
    let cid = comp_id(s, p)?;
    let id = track_id(s, p, cid, CMD)?;
    let n = quiet(s, "Restore Hidden Captions", |proj, _| {
        let t = track_mut(proj, cid, id)?;
        let n = t.hidden.len();
        t.hidden.clear();
        Ok(n)
    })?;
    Ok(json!({"restored": n}))
}

/// `captions.setVisible {comp?, track?, visible}`: the Show captions eye.
/// The track remembers it (`video_off`), so captions the sync makes later (a resegment, new words,
/// more clips) are hidden too; its caption layers' Video switches follow in a classic composition,
/// its caption lane (`off`) in a sequence. One undo step.
fn set_visible(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "captions.setVisible";
    let cid = comp_id(s, p)?;
    let id = track_id(s, p, cid, CMD)?;
    let visible = b_p(p, "visible").ok_or_else(|| bad(CMD, "missing `visible` (true | false)"))?;
    let label = if visible { "Show Captions" } else { "Hide Captions" };
    quiet(s, label, |proj, _| {
        track_mut(proj, cid, id)?.video_off = !visible;
        let comp = proj.comp_mut(cid).ok_or(EngineError::NoComp)?;
        match comp.edit.as_mut() {
            Some(e) => e.video_tracks.iter_mut().filter(|t| t.captions == Some(id)).for_each(|t| t.off = !visible),
            None => comp.layers.iter_mut().filter(|l| l.caption.as_ref().is_some_and(|m| m.track == id)).for_each(|l| l.switches.video = visible),
        }
        Ok(())
    })?;
    Ok(json!({"track": id, "visible": visible}))
}

/// `captions.setFormat {comp?, track?, numbers?: asSpoken|digits, profanity?: show|mask|bleep,
/// punctuation?: on|off|endOfSentence}`: how the track shows its words. Display only: the stored
/// words never change, so switching back restores them. One undo step.
fn set_format(s: &mut Session, p: &Value) -> Result<Value> {
    use effectcraft_project::captions::{Numbers, Profanity, PunctuationMode};
    const CMD: &str = "captions.setFormat";
    let cid = comp_id(s, p)?;
    let id = track_id(s, p, cid, CMD)?;
    let pick = |k: &str| -> Result<Option<String>> {
        match p.get(k) {
            None | Some(Value::Null) => Ok(None),
            Some(v) => v.as_str().map(|x| Some(x.to_string())).ok_or_else(|| bad(CMD, format!("`{k}` is a string"))),
        }
    };
    let numbers = match pick("numbers")?.as_deref() {
        None => None,
        Some("asSpoken") => Some(Numbers::AsSpoken),
        Some("digits") => Some(Numbers::Digits),
        Some(o) => return Err(bad(CMD, format!("numbers: asSpoken | digits, not `{o}`"))),
    };
    let profanity = match pick("profanity")?.as_deref() {
        None => None,
        Some("show") => Some(Profanity::Show),
        Some("mask") => Some(Profanity::Mask),
        Some("bleep") => Some(Profanity::Bleep),
        Some(o) => return Err(bad(CMD, format!("profanity: show | mask | bleep, not `{o}`"))),
    };
    let punctuation = match pick("punctuation")?.as_deref() {
        None => None,
        Some("on") => Some(PunctuationMode::On),
        Some("off") => Some(PunctuationMode::Off),
        Some("endOfSentence") => Some(PunctuationMode::EndOfSentence),
        Some(o) => return Err(bad(CMD, format!("punctuation: on | off | endOfSentence, not `{o}`"))),
    };
    if numbers.is_none() && profanity.is_none() && punctuation.is_none() {
        return Err(bad(CMD, "give at least one of: numbers, profanity, punctuation"));
    }
    let now = quiet(s, "Caption Format", |proj, _| {
        let t = track_mut(proj, cid, id)?;
        if let Some(n) = numbers {
            t.format.numbers = n;
        }
        if let Some(x) = profanity {
            t.format.profanity = x;
        }
        if let Some(x) = punctuation {
            t.format.punctuation = x;
            // "On" shows punctuation whatever the mode (Single word hides it unless asked).
            if x == PunctuationMode::On {
                t.rules.punctuation = true;
            }
        }
        Ok(format_json(t))
    })?;
    Ok(json!({"track": id, "format": now}))
}

/// Clear overrides on the selected captions (or every caption of the track).
fn clear_overrides(s: &mut Session, p: &Value, cmd: &str, label: &str, fields: &[Field]) -> Result<Value> {
    let cid = comp_id(s, p)?;
    let (_, ids) = layers_p(s, p)?;
    let fields = fields.to_vec();
    let n = quiet(s, label, |proj, _| {
        let comp = proj.comp_mut(cid).ok_or(EngineError::NoComp)?;
        let mut n = 0;
        for l in comp.layers.iter_mut().filter(|l| ids.is_empty() || ids.contains(&l.id)) {
            if let Some(m) = l.caption.as_mut() {
                let before = m.overrides.len();
                m.overrides.retain(|f| !fields.contains(f));
                if fields.contains(&Field::Timing) {
                    m.offset = Tick::ZERO;
                    m.end_offset = Tick::ZERO;
                }
                n += usize::from(m.overrides.len() != before);
            }
        }
        Ok(n)
    })?;
    let _ = cmd;
    Ok(json!({"captions": n}))
}

/// `captions.clear`: remove a caption track and its captions.
fn clear(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "captions.clear";
    let cid = comp_id(s, p)?;
    let id = track_id(s, p, cid, CMD)?;
    quiet(s, "Clear Captions", |proj, st| {
        let comp = proj.comp_mut(cid).ok_or(EngineError::NoComp)?;
        comp.layers.retain(|l| l.caption.as_ref().is_none_or(|m| m.track != id));
        if let Some(c) = comp.captions.as_mut() {
            c.tracks.retain(|t| t.id != id);
        }
        if comp.captions.as_ref().is_some_and(|c| c.tracks.is_empty() && c.vocabulary.is_empty() && c.mix.is_none()) {
            comp.captions = None;
        }
        // The caption lane stays (with its other clips, if any) but no longer belongs to the track.
        if let Some(e) = comp.edit.as_mut() {
            for t in e.video_tracks.iter_mut().filter(|t| t.captions == Some(id)) {
                t.captions = None;
            }
        }
        let alive: Vec<LayerId> = comp.layers.iter().map(|l| l.id).collect();
        st.selected_layers.retain(|l| alive.contains(l));
        Ok(())
    })?;
    Ok(json!({"cleared": id}))
}

// ---------------------------------------------------------------- files and queries

/// `captions.export`: SRT, WebVTT (word times optional) or text.
fn export(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "captions.export";
    let cid = comp_id(s, p)?;
    let id = track_id(s, p, cid, CMD)?;
    let path = str_p(p, "path").ok_or_else(|| bad(CMD, "missing `path`"))?.to_string();
    let format = str_p(p, "format").map(str::to_string).unwrap_or_else(|| {
        let ext = std::path::Path::new(&path).extension().and_then(|e| e.to_str()).unwrap_or("srt").to_ascii_lowercase();
        if ext == "vtt" || ext == "txt" || ext == "ass" { ext } else { "srt".into() }
    });
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let mut t = comp.captions.as_ref().and_then(|c| c.track(id)).cloned().ok_or(EngineError::NoComp)?;
    // Files read best as full subtitles unless asked for what the track shows.
    // Tombstones name blocks of the track's own segmentation: they only apply unconverted.
    // An ASS file carries the track's look, so it is written as the track shows (`mode: long` converts).
    let converted = str_p(p, "mode").unwrap_or(if format == "ass" { "track" } else { "long" }) == "long" && t.mode != Mode::Long;
    if converted {
        t.mode = Mode::Long;
        t.rules = effectcraft_project::captions::Rules::for_mode(Mode::Long);
        t.set_style(&effectcraft_project::captions::Style::for_comp(Mode::Long, comp.width, comp.height));
        t.placement = effectcraft_project::captions::Placement::for_comp(comp.width, comp.height);
        t.breaks.clear();
    }
    let mut blocks: Vec<csync::Spec> = csync::plan(&s.project, comp, &t).into_iter().filter(|b| converted || !t.hidden.contains(&b.key)).collect();
    blocks.sort_by_key(|b| b.start);
    // Pages in a transition overlap on screen, not in the files.
    effectcraft_captions::export::trim_transitions(&mut blocks);
    let text = match format.as_str() {
        "vtt" => effectcraft_captions::export::vtt(&blocks, b_p(p, "wordTimes").unwrap_or(false)),
        "txt" => effectcraft_captions::export::txt(&blocks),
        "ass" => effectcraft_captions::export::ass(&blocks, &t, (comp.width, comp.height)),
        _ => effectcraft_captions::export::srt(&blocks),
    };
    if let Some(dir) = std::path::Path::new(&path).parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir).map_err(|e| bad(CMD, format!("{}: {e}", dir.display())))?;
    }
    std::fs::write(&path, text).map_err(|e| bad(CMD, format!("{path}: {e}")))?;
    Ok(json!({"path": path, "format": format, "captions": blocks.len()}))
}

/// Where an imported cue's words go.
enum Placed {
    /// On the comp's mix, spread over the cue (the way it always was).
    Mix,
    /// In a footage item's transcript (media time), aligned to the audio under the cue.
    Footage { key: SourceKey, words: Vec<Word>, span: (Tick, Tick), language: String },
}

/// The footage clip whose audio alone covers the cue (`None`: no clip, or several).
fn covering_clip<'a>(s: &'a Session, comp: &'a Comp, c: &effectcraft_captions::export::Cue) -> Option<(&'a Layer, ItemId, &'a Footage)> {
    let mut found = comp.layers.iter().filter_map(|l| {
        let LayerSource::Footage { item } = &l.source else { return None };
        let Some(ItemKind::Footage(f)) = s.project.item(*item).map(|i| &i.kind) else { return None };
        let plays = l.caption.is_none()
            && l.stretch > 0.0
            && l.out_point > l.in_point
            && f.has_audio
            && !f.missing
            && effectcraft_project::edit_sequence::audio_on(comp, l)
            && l.in_point <= c.start
            && l.out_point >= c.end;
        plays.then_some((l, *item, f))
    });
    let one = found.next()?;
    found.next().is_none().then_some(one)
}

/// What aligning one cue needs, gathered on the calling thread so the
/// alignment itself can run in the background: the footage audio under the cue (media time).
struct CueAudio {
    need: Need,
    span: (Tick, Tick),
    language: String,
}

/// The audio under the cue: `None` when no single clip covers it (it goes on
/// the mix), an error when the clip can't give it.
fn cue_audio(s: &Session, comp: &Comp, c: &effectcraft_captions::export::Cue) -> std::result::Result<Option<CueAudio>, String> {
    let Some((l, item, f)) = covering_clip(s, comp, c) else { return Ok(None) };
    let track = effectcraft_project::audio_tracks::layer_track(l);
    let (a, b) = (l.layer_time(c.start), l.layer_time(c.end));
    if b <= a {
        return Err("the clip plays backwards here".into());
    }
    let language = f.transcripts.get(&track).map(|t| t.language.clone()).unwrap_or_default();
    Ok(Some(CueAudio { need: Need { item, footage: f.clone(), track, spans: vec![] }, span: (a, b), language }))
}

/// force-align the cue's text against the audio under it (`Placed::Footage`), or say
/// why it can't (the caller then spreads the words evenly). runs in the
/// import's background task (no `Session`).
fn align_cue(
    footage: &dyn FootageSource,
    rate: u32,
    rec: &dyn speech::Recognizer,
    au: &CueAudio,
    text: &str,
    dir: &std::path::Path,
) -> std::result::Result<Placed, String> {
    let (need, (a, b)) = (&au.need, au.span);
    let (item, track) = (need.item, need.track);
    let pcm = read_span(footage, need, a, b, rate, &|_| true).ok_or("the audio can't be read")?;
    let secs = pcm.len() as f64 / f64::from(clean::RATE);
    if secs < 0.1 {
        return Err("no audio under the cue".into());
    }
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    // Not `piece_path`: an Auto Captions run in the background writes those names too.
    let wav = TempWav(dir.join(format!("align-{}-{}-{}.wav", std::process::id(), item.0, a.0)));
    std::fs::write(&wav.0, wav_bytes(&pcm, clean::RATE)).map_err(|e| format!("{}: {e}", wav.0.display()))?;
    let toks: Vec<String> = text.split_whitespace().map(str::to_string).collect();
    let language = au.language.clone();
    let got = rec.align(&wav.0, &toks, &language)?;
    if got.len() != toks.len() || got.iter().all(Option::is_none) {
        return Err("the aligner placed none of the words".into());
    }
    // Words it couldn't place are spread between their neighbours; times stay inside the cue and
    // in order.
    let n = toks.len();
    let mut spans: Vec<(f64, f64, f32)> = vec![(0.0, 0.0, 0.5); n];
    let mut known: Vec<Option<(f64, f64, f32)>> = got.into_iter().map(|g| g.filter(|(x, y, _)| x.is_finite() && y.is_finite() && y >= x)).collect();
    if known.iter().all(Option::is_none) {
        return Err("the aligner placed none of the words".into());
    }
    let mut i = 0;
    while i < n {
        if known[i].is_some() {
            i += 1;
            continue;
        }
        let j = (i..n).find(|k| known[*k].is_some()).unwrap_or(n);
        let from = if i == 0 { 0.0 } else { known[i - 1].map_or(0.0, |k| k.1) };
        let to = if j == n { secs } else { known[j].map_or(secs, |k| k.0) }.max(from);
        for k in i..j {
            let (x, y) = (from + (to - from) * (k - i) as f64 / (j - i) as f64, from + (to - from) * (k - i + 1) as f64 / (j - i) as f64);
            known[k] = Some((x, y, 0.5));
        }
        i = j;
    }
    let mut last = 0.0f64;
    for (slot, k) in spans.iter_mut().zip(&known) {
        let (x, y, conf) = k.unwrap_or((last, last, 0.5));
        let x = x.clamp(last, secs);
        *slot = (x, y.clamp(x, secs), conf);
        last = x;
    }
    let words = toks
        .iter()
        .zip(&spans)
        .map(|(t, (x, y, conf))| {
            let start = a + Tick::from_seconds_f64(*x);
            let mut w = Word::new(t, start, (a + Tick::from_seconds_f64(*y)).max(start + Tick(1)));
            w.conf = conf.clamp(0.0, 1.0);
            w
        })
        .collect();
    Ok(Placed::Footage { key: SourceKey::Footage { item, track }, words, span: (a, b), language })
}

/// `captions.import {comp?, path, align?}`: an SRT / VTT file as a caption track (each cue starts a
/// caption). The cue's words are spread evenly over it on the comp's mix transcript (a WebVTT
/// cue's inline word times are used when it has them). with `align`, each cue's
/// text is force-aligned against the audio under it; when one footage clip's audio covers the cue,
/// its words go into that footage's transcript (so they follow later cuts like recognised words,
/// and replace what was recognised there), else on the mix. A cue that fails to align keeps the
/// even spread on the mix, and the reply lists it (`failed`). aligning runs
/// as a background task (`wait` runs it here): the reply is the job, its apply the import.
fn import(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "captions.import";
    let cid = comp_id(s, p)?;
    let path = str_p(p, "path").ok_or_else(|| bad(CMD, "missing `path`"))?.to_string();
    // A `.txt` file is a script: one caption per line, timed to the speech.
    if std::path::Path::new(&path).extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("txt")) {
        return script(s, p);
    }
    let text = std::fs::read_to_string(&path).map_err(|e| bad(CMD, format!("{path}: {e}")))?;
    let cues = effectcraft_captions::export::parse(&text);
    if cues.is_empty() {
        return Err(bad(CMD, "no cues found (SRT or WebVTT)"));
    }
    // Where each cue goes; a cue that can't be aligned is listed.
    if !b_p(p, "align").unwrap_or(false) {
        let placed = cues.iter().map(|_| Placed::Mix).collect();
        return import_apply(s, cid, &path, &cues, placed, vec![], false);
    }
    let rec = speech::recognizer().ok_or_else(|| {
        bad(CMD, "aligning needs the speech models, which run in Hollistic's AI helper (only the Hollistic app and its command-line tool start it)")
    })?;
    rec.check().map_err(|e| bad(CMD, e))?;
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    // The audio each cue needs is found here; reading it and aligning (the
    // ML worker, seconds per cue) runs in the background, so the window doesn't freeze.
    let todo: Vec<std::result::Result<Option<CueAudio>, String>> = cues.iter().map(|c| cue_audio(s, comp, c)).collect();
    let footage = s.footage.clone();
    let rate = s.project.settings.audio_sample_rate.clamp(8_000, 192_000);
    let wait = b_p(p, "wait").unwrap_or(false);
    s.spawn_task("captions", "Import and Align Captions", wait, move |ctl| {
        let dir = std::env::temp_dir().join("effectcraft-speech");
        let n = todo.len() as u64;
        let mut failed: Vec<Value> = vec![];
        let mut placed: Vec<Placed> = vec![];
        for (k, (c, job)) in cues.iter().zip(&todo).enumerate() {
            if !ctl.progress(k as u64, n) {
                return Err("cancelled".into());
            }
            let got = match job {
                Ok(None) => Ok(Placed::Mix),
                Ok(Some(au)) => align_cue(footage.as_ref(), rate, rec.as_ref(), au, &c.text, &dir),
                Err(e) => Err(e.clone()),
            };
            placed.push(got.unwrap_or_else(|e| {
                failed.push(json!({"cue": k + 1, "start": c.start.seconds(), "error": e}));
                Placed::Mix
            }));
        }
        ctl.progress(n, n);
        let apply: Apply = Box::new(move |s: &mut Session| import_apply(s, cid, &path, &cues, placed, failed, true));
        Ok(apply)
    })
}

/// The import's edit (one undo step): `placed[k]` is where cue `k`'s words go.
fn import_apply(
    s: &mut Session,
    cid: ItemId,
    path: &str,
    cues: &[effectcraft_captions::export::Cue],
    placed: Vec<Placed>,
    failed: Vec<Value>,
    align: bool,
) -> Result<Value> {
    let mut words = vec![];
    let mut breaks = vec![];
    let mut footage: BTreeMap<SourceKey, (Vec<Word>, Vec<(Tick, Tick)>, String)> = BTreeMap::new();
    for (c, place) in cues.iter().zip(placed) {
        if let Placed::Footage { key, words: w, span, language } = place {
            if let Some(first) = w.first() {
                breaks.push(Break { source: key, before: first.start, split: true });
            }
            let e = footage.entry(key).or_default();
            e.0.extend(w);
            e.1.push(span);
            e.2 = language;
            continue;
        }
        let toks: Vec<&str> = c.text.split_whitespace().collect();
        let total: usize = toks.iter().map(|t| t.chars().count().max(1)).sum::<usize>().max(1);
        let span = (c.end - c.start).0;
        let mut acc = 0usize;
        // A WebVTT cue's inline timestamps are the words' starts (each word ends
        // where the next starts, the last at the cue's end); without them the even spread.
        let timed = c.times.len() == toks.len();
        for (i, t) in toks.iter().enumerate() {
            let (a, b) = if timed {
                (c.times[i], c.times.get(i + 1).copied().unwrap_or(c.end))
            } else {
                let a = c.start + Tick(span * acc as i64 / total as i64);
                acc += t.chars().count().max(1);
                (a, c.start + Tick(span * acc as i64 / total as i64))
            };
            if i == 0 {
                breaks.push(Break { source: SourceKey::Mix, before: a, split: true });
            }
            words.push(Word::new(t, a, b.max(a + Tick(1))));
        }
    }
    let end = cues.iter().map(|c| c.end).max().unwrap_or(Tick::ZERO);
    let n = cues.len();
    let aligned = footage.values().map(|f| f.1.len()).sum::<usize>();
    // The track reads the footage it aligned to and, when some cue stayed on the mix, the mix.
    let mut sources: Vec<SourceKey> = footage.keys().copied().collect();
    if !words.is_empty() || sources.is_empty() {
        sources.push(SourceKey::Mix);
    }
    let id = quiet(s, "Import Captions", |proj, _| {
        // The comp has one imported-words source: a new file replaces the previous import
        // (two tracks reading one mix would show each other's words).
        // A track Add Caption Here gave the mix too is still that track (else a
        // second track would show the same footage words).
        let same = |t: &effectcraft_project::captions::CaptionTrack| {
            t.sources == sources || (!sources.contains(&SourceKey::Mix) && t.sources.iter().filter(|k| **k != SourceKey::Mix).eq(sources.iter()))
        };
        let existing = caps(proj, cid).and_then(|c| c.tracks.iter().find(|t| same(t)).map(|t| t.id));
        let id = match existing {
            Some(id) => id,
            None => add_track(proj, cid, Mode::Long, sources.clone())?,
        };
        // Aligned words join their footage's transcript, replacing what it had under the cues.
        for (key, (mut w, mut covered, language)) in footage {
            let SourceKey::Footage { item, track } = key else { continue };
            w.sort_by_key(|x| x.start);
            covered.sort();
            // The spans as one set (a script's lines all name the whole span aligned).
            covered.dedup_by(|b, a| {
                let joins = b.0 <= a.1;
                if joins {
                    a.1 = a.1.max(b.1);
                }
                joins
            });
            let t = Transcript { language, engine: format!("imported {path}"), words: w, covered, residual: vec![], vocabulary_hash: None, recipes: vec![] };
            if let Some(ItemKind::Footage(f)) = proj.item_mut(item).map(|i| &mut i.kind) {
                match f.transcripts.get_mut(&track) {
                    Some(old) => Arc::make_mut(old).merge(&t),
                    None => {
                        f.transcripts.insert(track, Arc::new(t));
                    }
                }
            }
        }
        let comp = proj.comp_mut(cid).ok_or(EngineError::NoComp)?;
        let c = comp.captions.get_or_insert_with(Captions::default);
        // The mix words typed by hand (Add Caption Here) past the new file's span
        // stay (all of them when the file writes nothing on the mix); the old import's words go.
        let writes_mix = !words.is_empty() || !align;
        let from = if writes_mix { end } else { Tick::ZERO };
        let (kept_words, kept_spans) = effectcraft_captions::script::kept_typed(c.mix.as_deref().map_or(&[], |m| m.words.as_slice()), &c.added, from);
        if writes_mix {
            let mut all = words.clone();
            all.extend(kept_words.iter().cloned());
            all.sort_by_key(|w| (w.start, w.end));
            let mut covered = vec![(Tick::ZERO, end)];
            covered.extend(kept_spans.iter().copied());
            c.mix = Some(Arc::new(Transcript {
                language: String::new(),
                engine: format!("imported {path}"),
                words: all,
                covered,
                residual: vec![],
                vocabulary_hash: None,
                recipes: vec![],
            }));
            c.added = kept_spans.clone();
        } else if c.mix.as_ref().is_some_and(|m| m.engine.starts_with("imported")) {
            c.mix = (!kept_words.is_empty()).then(|| {
                Arc::new(Transcript {
                    language: String::new(),
                    engine: "added".into(),
                    words: kept_words.clone(),
                    covered: kept_spans.clone(),
                    residual: vec![],
                    vocabulary_hash: None,
                    recipes: vec![],
                })
            });
            c.added = kept_spans.clone();
        }
        if let Some(t) = c.track_mut(id) {
            t.hidden.clear();
            // The breaks of sources the import doesn't write (a caption added by hand) stay.
            // And the mix breaks of the typed captions it keeps.
            let typed = |b: &Break| b.source == SourceKey::Mix && kept_spans.iter().any(|&(a, e)| b.before >= a && b.before <= e);
            t.breaks.retain(|b| !sources.contains(&b.source) || typed(b));
            t.breaks.extend(breaks.iter().cloned());
            // Imported cues keep their own lengths: no hard pause splits, long pages allowed.
            t.rules.page_max = 30.0;
            // And end where the cue ends (no linger after the last word).
            t.rules.linger = 0.0;
            t.rules.words_max = 60;
        }
        Ok(id)
    })?;
    let mut out = json!({"track": id, "cues": n, "aligned": aligned, "failed": failed});
    // The background import says what it did when it lands.
    if align {
        out["toast"] = json!(format!("Imported {n} captions: {aligned} aligned to the audio, {} kept their cue times", failed.len()));
    }
    Ok(out)
}

// ---------------------------------------------------------------- a known script

/// The footage clip whose speech a script is timed to: `clip` (a layer id), else the
/// one selected clip with sound, else the composition's only clip with sound. `None`: no clip has
/// sound. Several (none picked) is an error that says to pick one.
fn script_clip<'a>(s: &'a Session, p: &Value, comp: &'a Comp, cmd: &str) -> Result<Option<(&'a Layer, ItemId, &'a Footage)>> {
    let speaks = |l: &'a Layer| -> Option<(&'a Layer, ItemId, &'a Footage)> {
        let LayerSource::Footage { item } = &l.source else { return None };
        let Some(ItemKind::Footage(f)) = s.project.item(*item).map(|i| &i.kind) else { return None };
        let ok = l.caption.is_none()
            && l.stretch > 0.0
            && l.out_point > l.in_point
            && f.has_audio
            && !f.missing
            && effectcraft_project::edit_sequence::audio_on(comp, l);
        ok.then_some((l, *item, f))
    };
    if let Some(id) = p.get("clip").and_then(Value::as_u64) {
        let l = comp.layer(LayerId(id)).ok_or_else(|| bad(cmd, format!("no clip {id} in the composition")))?;
        return speaks(l).map(Some).ok_or_else(|| bad(cmd, format!("clip {id} has no sound to time the script to")));
    }
    let mut picked: Vec<(&Layer, ItemId, &Footage)> = s.state.selected_layers.iter().filter_map(|id| comp.layer(*id)).filter_map(speaks).collect();
    if picked.is_empty() {
        picked = comp.layers.iter().filter_map(speaks).collect();
    }
    // One span of one footage's sound is one speech (a sequence clip and a detached copy of it).
    let key = |l: &Layer, item: ItemId| (l.in_point, l.out_point, item.0, effectcraft_project::audio_tracks::layer_track(l));
    picked.sort_by_key(|(l, item, _)| key(l, *item));
    picked.dedup_by_key(|(l, item, _)| key(l, *item));
    match picked.len() {
        0 => Ok(None),
        1 => Ok(picked.pop()),
        _ => Err(bad(cmd, "several clips have sound: select the one whose speech the script is (or pass `clip`)")),
    }
}

/// `captions.script {comp?, text | path, clip?, from?, to?, align?, isolate?, language?,
/// wait?}`: a known script as a caption track, one caption per line. With `align` (the default when
/// a clip with sound is found, [`script_clip`]) every line is force-aligned in one request against
/// the clip's speech from `from` to `to` (comp seconds, default the clip's span): the words go into
/// the clip's transcript (they follow later cuts) and a line the aligner can't find stays in order
/// between its neighbours, marked uncertain and listed in `unplaced`. `isolate` (default off) first
/// pulls the voice out of a music bed (Voice Isolation Best's separation). Without `align` the lines
/// are spread evenly over the span on the comp mix. Aligning is a background job (`wait` runs it here).
fn script(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "captions.script";
    let cid = comp_id(s, p)?;
    let (text, name) = match (str_p(p, "text"), str_p(p, "path")) {
        (Some(t), _) => (t.to_string(), "script".to_string()),
        (None, Some(path)) => (std::fs::read_to_string(path).map_err(|e| bad(CMD, format!("{path}: {e}")))?, path.to_string()),
        (None, None) => return Err(bad(CMD, "missing `text` (one caption per line) or `path` (a .txt file)")),
    };
    let lines = effectcraft_captions::script::lines(&text);
    if lines.is_empty() {
        return Err(bad(CMD, "the script has no lines with words"));
    }
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let clip = script_clip(s, p, comp, CMD)?;
    let secs_p = |k: &str| f_p(p, k).filter(|x| x.is_finite()).map(Tick::from_seconds_f64);
    let (from, to) = match clip {
        Some((l, _, _)) => (secs_p("from").unwrap_or(l.in_point).max(l.in_point), secs_p("to").unwrap_or(l.out_point).min(l.out_point)),
        None => (secs_p("from").unwrap_or(Tick::ZERO).max(Tick::ZERO), secs_p("to").unwrap_or(comp.duration)),
    };
    if to <= from {
        return Err(bad(CMD, "`to` must come after `from` (inside the clip)"));
    }
    let align = b_p(p, "align").unwrap_or(clip.is_some());
    if !align {
        let cues = effectcraft_captions::script::spread(&lines, from, to);
        let placed = cues.iter().map(|_| Placed::Mix).collect();
        let mut out = import_apply(s, cid, &name, &cues, placed, vec![], false)?;
        out["lines"] = json!(cues.len());
        return Ok(out);
    }
    let Some((l, item, f)) = clip else { return Err(bad(CMD, "no clip with sound to time the script to (pass `align: false` to spread it evenly)")) };
    let rec = speech::recognizer().ok_or_else(|| {
        bad(CMD, "timing needs the speech aligner, which runs in Hollistic's AI helper (only the Hollistic app and its command-line tool start it)")
    })?;
    rec.check().map_err(|e| bad(CMD, e))?;
    let separator = if b_p(p, "isolate").unwrap_or(false) {
        Some(effectcraft_effects::audio_rack::cached::separator().ok_or_else(|| bad(CMD, "Isolate the voice needs Hollistic's AI helper (Voice Isolation)"))?)
    } else {
        None
    };
    let track = effectcraft_project::audio_tracks::layer_track(l);
    let (a, b) = (l.layer_time(from), l.layer_time(to));
    if b <= a {
        return Err(bad(CMD, "the clip plays backwards here"));
    }
    // The script's words replace the clip's transcript under the span (every
    // caption track reading it shows them): never silently, the caller confirms with `replace`.
    let replaced = f.transcripts.get(&track).map_or(0, |t| t.words.iter().filter(|w| w.start >= a && w.start < b).count());
    if replaced > 0 && !b_p(p, "replace").unwrap_or(false) {
        return Err(bad(
            CMD,
            format!(
                "{} ({replaced} words there; every caption track reading it changes too, Undo brings it back): pass `replace: true` (Auto Captions ▸ I have the script asks first)",
                effectcraft_captions::script::REPLACES
            ),
        ));
    }
    let language = str_p(p, "language").map(str::to_string).or_else(|| f.transcripts.get(&track).map(|t| t.language.clone())).unwrap_or_default();
    let need = Need { item, footage: f.clone(), track, spans: vec![] };
    let layer = l.clone();
    let footage = s.footage.clone();
    let rate = s.project.settings.audio_sample_rate.clamp(8_000, 192_000);
    let wait = b_p(p, "wait").unwrap_or(false);
    s.spawn_task("captions", "Time the Script to the Speech", wait, move |ctl| {
        ctl.message("Reading the audio");
        let total = (b - a).seconds().max(1e-3);
        let mut pcm = read_span(footage.as_ref(), &need, a, b, rate, &|t| ctl.progress((t / total * 300.0) as u64, 1000))
            .ok_or_else(|| if ctl.cancelled() { "cancelled".to_string() } else { "the clip's audio can't be read".to_string() })?;
        if let Some(sep) = &separator {
            ctl.message("Isolating the voice");
            let stereo: Vec<f32> = pcm.iter().flat_map(|x| [*x, *x]).collect();
            let req = effectcraft_effects::audio_rack::cached::SeparateReq { audio: &stereo, rate: clean::RATE, model: "htdemucs", mode: "best" };
            pcm = clean::downmix(&sep.separate(&req, &|| ctl.cancelled())?);
        }
        if !ctl.progress(600, 1000) {
            return Err("cancelled".into());
        }
        let secs = pcm.len() as f64 / f64::from(clean::RATE);
        if secs < 0.1 {
            return Err("no audio under the script's span".into());
        }
        let dir = std::env::temp_dir().join("effectcraft-speech");
        std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        ctl.message("Aligning the script");
        // A long span with a long script goes in windows (one aligner pass
        // has a size cap); a short one is one request over the whole span.
        let rate = f64::from(clean::RATE);
        let mut pass = 0u32;
        let got = effectcraft_captions::script::align_windowed(&lines, secs, &mut |from, to, words| {
            if !ctl.progress(600 + (from / secs * 390.0) as u64, 1000) {
                return Err("cancelled".into());
            }
            let (i0, i1) = (((from * rate) as usize).min(pcm.len()), ((to * rate).ceil() as usize).min(pcm.len()));
            let wav = TempWav(dir.join(format!("script-{}-{}-{}-{pass}.wav", std::process::id(), item.0, a.0)));
            pass += 1;
            std::fs::write(&wav.0, wav_bytes(pcm.get(i0..i1).unwrap_or_default(), clean::RATE)).map_err(|e| format!("{}: {e}", wav.0.display()))?;
            rec.align(&wav.0, words, &language)
        })?;
        let placed_lines =
            effectcraft_captions::script::place(&lines, &got, secs).ok_or("the aligner placed none of the words (is this the clip's speech?)")?;
        ctl.progress(1000, 1000);
        let key = SourceKey::Footage { item, track };
        let media = |x: f64| a + Tick::from_seconds_f64(x);
        let mut cues = vec![];
        let mut placed = vec![];
        let mut unplaced: Vec<Value> = vec![];
        for (k, (text, line)) in lines.iter().zip(&placed_lines).enumerate() {
            let words: Vec<Word> = text
                .split_whitespace()
                .zip(&line.words)
                .map(|(t, (x, y, conf))| {
                    let start = media(*x);
                    let mut w = Word::new(t, start, media(*y).max(start + Tick(1)));
                    w.conf = *conf;
                    w
                })
                .collect();
            let (Some(first), Some(last)) = (words.first(), words.last()) else { continue };
            let (start, end) = (layer.comp_time(first.start), layer.comp_time(last.end));
            cues.push(effectcraft_captions::export::Cue { start, end, text: text.clone(), times: vec![] });
            if !line.placed {
                unplaced.push(json!({"line": k + 1, "text": text, "start": start.seconds()}));
            }
            placed.push(Placed::Footage { key, words, span: (a, b), language: language.clone() });
        }
        let apply: Apply = Box::new(move |s: &mut Session| {
            let n = cues.len();
            let mut out = import_apply(s, cid, &name, &cues, placed, vec![], true)?;
            out["lines"] = json!(n);
            out["placed"] = json!(n.saturating_sub(unplaced.len()));
            out["toast"] = json!(if unplaced.is_empty() {
                format!("Timed {n} captions to the speech")
            } else {
                format!("Timed {n} captions to the speech: {} not found, kept in order and marked uncertain", unplaced.len())
            });
            out["unplaced"] = json!(unplaced);
            out["replaced"] = json!(replaced); // The clip's transcript words it replaced
            Ok(out)
        });
        Ok(apply)
    })
}

/// `captions.add {comp?, track?, time, text, duration?}`: one caption by hand at
/// `time` (comp seconds) on the track (the first by default), in the track's style. Its words go on
/// the comp's mix transcript, spread over `duration` (default 0.4 s a word, 1-5 s, ending where
/// the next caption of the track starts at the latest), and the track reads the mix from then on.
/// Refused inside a caption of the track.
fn add_caption(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "captions.add";
    let cid = comp_id(s, p)?;
    let id = track_id(s, p, cid, CMD)?;
    let at = f_p(p, "time").filter(|t| t.is_finite() && *t >= 0.0).ok_or_else(|| bad(CMD, "missing `time` (comp seconds, at least 0)"))?;
    let text =
        str_p(p, "text").map(|t| t.split_whitespace().collect::<Vec<_>>().join(" ")).filter(|t| !t.is_empty()).ok_or_else(|| bad(CMD, "missing `text`"))?;
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let start = Tick::from_seconds_f64(at);
    let toks: Vec<&str> = text.split_whitespace().collect();
    // The track's captions: one already at `time` refuses (adding over it cut
    // its words out of the mix, or laid a second caption over a clip's); the next one is where
    // this one ends at the latest.
    // One typed by hand ends where it was asked to: it stays on a moment longer on screen, and
    // that made the next line of a back-to-back script refused.
    let added = comp.captions.as_ref().map(|c| c.added.as_slice()).unwrap_or_default();
    let half = Tick::from_seconds_f64(0.5 / comp.frame_rate.as_f64().max(1.0));
    let asked = |a: Tick, b: Tick| {
        // (A long line is several captions: the last one is the line's end.)
        added.iter().find(|(s, e)| *s <= a + half && a < *e).map_or(b, |(_, e)| b.min(*e))
    };
    let shown: Vec<(Tick, Tick)> =
        comp.layers.iter().filter(|l| l.caption.as_ref().is_some_and(|m| m.track == id)).map(|l| (l.in_point, asked(l.in_point, l.out_point))).collect();
    if let Some((a, b)) = shown.iter().find(|(a, b)| *a <= start && start + Tick::from_seconds_f64(0.001) < *b) {
        return Err(bad(
            CMD,
            format!("there is already a caption at {at:.2} s ({:.2}-{:.2} s): add it in an empty place, or edit that one", a.seconds(), b.seconds()),
        ));
    }
    let next = shown.iter().map(|s| s.0).filter(|a| *a > start).min().map(|a| (a - start).seconds());
    let dur = match f_p(p, "duration").filter(|d| d.is_finite()) {
        Some(d) if d > 0.0 => d.min(600.0),
        Some(_) => return Err(bad(CMD, "`duration` must be more than 0")),
        None => (0.4 * toks.len() as f64).clamp(1.0, 5.0),
    };
    let dur = next.map_or(dur, |n| dur.min(n));
    if dur < 0.2 {
        return Err(bad(CMD, format!("no room at {at:.2} s: the next caption starts {:.2} s later", next.unwrap_or(0.0))));
    }
    let end = start + Tick::from_seconds_f64(dur);
    let total: i64 = toks.iter().map(|t| t.chars().count().max(1) as i64).sum::<i64>().max(1);
    let span = (end - start).0;
    let mut acc = 0i64;
    let words: Vec<Word> = toks
        .iter()
        .map(|t| {
            let a = start + Tick((i128::from(span) * i128::from(acc) / i128::from(total)) as i64);
            acc += t.chars().count().max(1) as i64;
            let b = start + Tick((i128::from(span) * i128::from(acc) / i128::from(total)) as i64);
            Word::new(t, a, b.max(a + Tick(1)))
        })
        .collect();
    quiet(s, "Add Caption", |proj, _| {
        let comp = proj.comp_mut(cid).ok_or(EngineError::NoComp)?;
        let c = comp.captions.get_or_insert_with(Captions::default);
        let mix = c.mix.get_or_insert_with(|| {
            Arc::new(Transcript {
                language: String::new(),
                engine: "added".into(),
                words: vec![],
                covered: vec![],
                residual: vec![],
                vocabulary_hash: None,
                recipes: vec![],
            })
        });
        let m = Arc::make_mut(mix);
        // Mix words already in its place make way (a caption added over another replaces it there).
        m.words.retain(|w| w.end <= start || w.start >= end);
        m.words.extend(words.iter().cloned());
        m.words.sort_by_key(|w| (w.start, w.end));
        m.covered.push((start, end));
        m.covered.sort();
        let next = m.words.iter().find(|w| w.start >= end).map(|w| w.start);
        // Typed by hand: a later caption import keeps it (past the file's span).
        c.added.push((start, end));
        c.added.sort();
        let t = c.track_mut(id).ok_or(EngineError::NoComp)?;
        if !t.sources.is_empty() && !t.sources.contains(&SourceKey::Mix) {
            t.sources.push(SourceKey::Mix);
        }
        // A caption of its own: a page starts at it and at the mix word after it.
        for before in std::iter::once(start).chain(next) {
            t.breaks.retain(|b| !(b.source == SourceKey::Mix && b.before == before));
            t.breaks.push(Break { source: SourceKey::Mix, before, split: true });
        }
        Ok(())
    })?;
    let layer = s
        .project
        .comp(cid)
        .and_then(|c| {
            c.layers.iter().filter(|l| l.caption.as_ref().is_some_and(|m| m.track == id) && l.in_point >= start && l.in_point < end).min_by_key(|l| l.in_point)
        })
        .map(|l| l.id.0);
    let mut out = json!({"track": id, "layer": layer, "start": at, "end": end.seconds()});
    if let Some(l) = layer {
        clear_titles::warn_clashes(s, cid, Some(LayerId(l)), &mut out);
    }
    Ok(out)
}

/// `captions.info`: tracks and their captions (the Captions panel reads this).
fn info(s: &mut Session, p: &Value) -> Result<Value> {
    let cid = comp_id(s, p)?;
    // Built through the session's cache (agents get their own copy).
    let v = info_shared(s, cid)?;
    Ok(Value::clone(&v))
}

/// `captions.info` as last built for each comp: the value, what it was
/// built at (the revision, the project and the edit scope) and each block's input signature and
/// place, so a later call reuses the blocks whose inputs didn't change (an edit of one caption
/// builds one block again) and a call at the same revision reuses the whole value.
#[derive(Default)]
pub struct InfoCache {
    comps: std::collections::HashMap<ItemId, InfoEntry>,
    /// The blocks the last build made afresh (the rest were reused).
    pub built: usize,
}

struct InfoEntry {
    at: (u64, usize, bool),
    value: Arc<Value>,
    sigs: InfoSigs,
}

/// (track, block) → (signature, track index, block index) in a `captions.info` value.
type InfoSigs = std::collections::HashMap<(u64, BlockKey), (u64, usize, usize)>;

/// `captions.info` of comp `cid`, shared: the Captions panel holds it
/// without copying. A rebuild moves the unchanged blocks out of the last value when nothing else
/// holds it (drop yours before asking), else copies them.
pub fn info_shared(s: &mut Session, cid: ItemId) -> Result<Arc<Value>> {
    let at = (s.revision, Arc::as_ptr(&s.project) as usize, s.state.captions_this);
    if let Some(e) = s.captions_info.comps.get(&cid).filter(|e| e.at == at) {
        let v = e.value.clone();
        s.captions_info.built = 0;
        return Ok(v);
    }
    let (sigs, mut reuse) = match s.captions_info.comps.remove(&cid) {
        Some(e) => (e.sigs, old_blocks(Arc::try_unwrap(e.value).unwrap_or_else(|a| Value::clone(&a)))),
        None => (InfoSigs::default(), vec![]),
    };
    // Under the last-resort guard: the Captions panel calls this
    // directly, not through `Session::execute`, so a panic in the build becomes an error.
    let (value, sigs, built) = crate::guard::guarded("captions.info", || build_info(s, cid, &sigs, &mut reuse))?;
    let value = Arc::new(value);
    s.captions_info.built = built;
    s.captions_info.comps.insert(cid, InfoEntry { at, value: value.clone(), sigs });
    Ok(value)
}

thread_local! {
    /// A test asked for the next [`build_info`] on this thread to fail.
    static FAIL_NEXT_INFO: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// fix-flaky 19 — every [`build_info`] on this thread fails while this is set.
    static FAIL_ALL_INFO: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Test hook: the next `captions.info` build on this thread panics, as a
/// bug in it would (the guard's tests and the Captions panel's error line).
#[doc(hidden)]
pub fn fail_next_info_build() {
    FAIL_NEXT_INFO.with(|f| f.set(true));
}

/// fix-flaky 19 — test hook: every `captions.info` build on this thread panics while `on`
/// (until `fail_info_builds(false)`). Unlike [`fail_next_info_build`] it doesn't matter which
/// reader asks first, or how often a new revision makes them ask again.
#[doc(hidden)]
pub fn fail_info_builds(on: bool) {
    FAIL_ALL_INFO.with(|f| f.set(on));
}

/// `captions.info`'s value, taking the blocks of `reuse` (an earlier value's, placed by `sigs`)
/// whose inputs are the same; with the new signatures and how many blocks were built.
fn build_info(s: &Session, cid: ItemId, sigs: &InfoSigs, reuse: &mut [Vec<Value>]) -> Result<(Value, InfoSigs, usize)> {
    // Only when a test armed [`fail_next_info_build`] (never otherwise).
    #[allow(clippy::panic)]
    if FAIL_NEXT_INFO.with(|f| f.replace(false)) || FAIL_ALL_INFO.with(std::cell::Cell::get) {
        panic!("captions.info test hook: an injected failure");
    }
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let mut new_sigs = InfoSigs::default();
    let mut built = 0;
    let Some(c) = comp.captions.as_ref() else { return Ok((json!({"tracks": []}), new_sigs, built)) };
    let mut tracks = vec![];
    for (ti, t) in c.tracks.iter().enumerate() {
        let mut specs = csync::plan(&s.project, comp, t);
        let layers: BTreeMap<BlockKey, &effectcraft_project::Layer> =
            comp.layers.iter().filter_map(|l| l.caption.as_ref().filter(|m| m.track == t.id).map(|m| (m.key, l))).collect();
        let mut blocks: Vec<Value> = Vec::with_capacity(specs.len());
        // The blocks by key, for the transitions' other block.
        let index: HashMap<BlockKey, usize> = specs.iter().enumerate().map(|(i, b)| (b.key, i)).collect();
        let one = comp.frame_rate.frame_duration();
        // The transitions as the sync renders them (a trimmed side).
        csync::retime_links(&mut specs, comp, t.id, one);
        for (bi, b) in specs.iter().enumerate() {
            let l = layers.get(&b.key).copied();
            let links = links_of(b, &index, one);
            let sig = block_sig(b, l, t.hidden.contains(&b.key), t.rules.cps_warn, &links);
            let old = sigs
                .get(&(t.id, b.key))
                .filter(|o| o.0 == sig)
                .and_then(|o| reuse.get_mut(o.1).and_then(|v| v.get_mut(o.2)))
                .map(std::mem::take)
                .filter(|v| !v.is_null());
            new_sigs.insert((t.id, b.key), (sig, ti, bi));
            blocks.push(old.unwrap_or_else(|| {
                built += 1;
                block_info(t, b, l, &links)
            }));
        }
        // Clips reaching past what was transcribed.
        let partial: f64 = comp
            .layers
            .iter()
            .filter_map(|l| {
                // A translating track reads the translations.
                let (key, tr) = effectcraft_captions::stream::track_transcript(&s.project, comp, t, l)?;
                if !effectcraft_captions::stream::feeds(t, l, key) {
                    return None;
                }
                let (a, b) = effectcraft_captions::stream::media_span(l)?;
                Some(tr.missing(a, b).iter().map(|(x, y)| (*y - *x).seconds()).sum::<f64>())
            })
            .sum();
        // (`blocks` goes in as it is: `json!` would serialise a copy of every block.)
        let mut track = json!({
            "id": t.id,
            "name": t.name,
            "mode": t.mode.id(),
            // Derived from the themes (`style`, `animation`: the track's theme;
            // `quote`, `quoteMarks`: the quote theme and its marks), then the themes themselves.
            "style": serde_json::to_value(t.style()).unwrap_or_default(),
            "placement": serde_json::to_value(t.placement).unwrap_or_default(),
            // The segmentation numbers (the Settings tab's sliders).
            "rules": serde_json::to_value(&t.rules).unwrap_or_default(),
            "animation": serde_json::to_value(t.animation()).unwrap_or_default(),
            "quote": serde_json::to_value(t.quote_style()).unwrap_or_default(),
            "quoteMarks": t.quote_marks().len(),
            "themes": serde_json::to_value(&t.themes).unwrap_or_default(),
            "theme": t.theme,
            "marks": serde_json::to_value(&t.marks).unwrap_or_default(),
            "autoRules": serde_json::to_value(&t.auto_rules).unwrap_or_default(),
            "hidden": t.hidden.len(),
            // The automatic picks are on, and the hand marks.
            "emphasisAuto": t.rule(RuleKind::Emphasis).is_some(),
            "emphasisMarks": serde_json::to_value(&t.emphasis).unwrap_or_default(),
            "format": format_json(t),
            // Who speaks, and how the captions show them.
            "speakers": serde_json::to_value(&t.speakers).unwrap_or_default(),
            "speakerOpts": serde_json::to_value(t.speaker_opts).unwrap_or_default(),
            "untranscribed": (partial * 10.0).round() / 10.0,
            // What it shows (`transcribe` | `translate`), the language of its words,
            // and why Translate to English can't run on it (absent: it can).
            "task": if t.task == effectcraft_project::captions::Task::Translate { "translate" } else { "transcribe" },
            "language": effectcraft_captions::translate::track_language(&s.project, comp, t),
            "translateBlocked": effectcraft_captions::translate::cannot_translate(&s.project, comp, t),
        });
        track["blocks"] = Value::Array(blocks);
        tracks.push(track);
    }
    let mut v = json!({"scope": if s.state.captions_this { "this" } else { "all" }, "vocabulary": c.vocabulary});
    v["tracks"] = Value::Array(tracks);
    Ok((v, new_sigs, built))
}

/// `captions.models`: the recogniser's models and whether they are downloaded.
fn models(_: &mut Session, _: &Value) -> Result<Value> {
    let Some(rec) = speech::recognizer() else { return Ok(json!({"available": false, "models": []})) };
    let problem = rec.check().err();
    let models: Vec<Value> =
        if problem.is_none() { rec.models().into_iter().map(|(m, have, mb)| json!({"name": m, "downloaded": have, "mb": mb})).collect() } else { vec![] };
    Ok(json!({"available": problem.is_none(), "problem": problem, "default": speech::DEFAULT_MODEL, "models": models}))
}

/// `captions.prewarm {model?}`: load the speech models in the background (the
/// Auto Captions popover asks when it opens), so Generate starts recognising at once. Returns at
/// once; `{"prewarm": false}` when no recogniser can run here.
fn prewarm(_: &mut Session, p: &Value) -> Result<Value> {
    let Some(rec) = speech::recognizer().filter(|r| r.check().is_ok()) else { return Ok(json!({"prewarm": false})) };
    let model = str_p(p, "model").filter(|m| !m.is_empty()).unwrap_or(speech::DEFAULT_MODEL);
    rec.prewarm(model);
    Ok(json!({"prewarm": true, "model": model}))
}

fn has_captions(s: &Session) -> std::result::Result<(), String> {
    has_comp(s)?;
    if s.active_comp().is_some_and(|c| c.captions.as_ref().is_some_and(|x| !x.tracks.is_empty())) {
        Ok(())
    } else {
        Err("the composition has no captions".into())
    }
}

pub fn specs() -> Vec<CommandSpec> {
    let mut v = base_specs();
    v.extend(library::specs());
    v.extend(clear_titles::specs());
    v.extend(speakers::specs());
    v.extend(translate::specs());
    v.extend(dub::specs()); // Dub to English
    v.extend(read_aloud::specs());
    v
}

fn base_specs() -> Vec<CommandSpec> {
    vec![
        cmd!(
            "captions.generate",
            "Auto Captions",
            [],
            Some("Alt+C"), // Alt+Shift+C is upstream's layer.castsShadows
            "{comp?, layers?, scope?: selected|all, mode?: long|short|single, language? (ISO code | auto), model?, align? (default true), verbatim?, quality?: auto|fast|accurate (greedy or beam-search decoding; auto, the default: accurate on the GPU, fast on the CPU), again?: auto|true|false (auto, the default: also what was recognised with another model, language or vocabulary), caption? (false: only transcribe), quotes? (true: a new track finds quoted speech and shows it in the quote look; default false), track? (the caption track to fill; default: the comp's, resegmented to `mode`), newTrack? (another track), keepStyle? (another mode keeps the whole style; default: font and colour), highlight? (none|colour|karaoke|supersize|glow|bounce|shake|box|underline: the active word's look on the captioned track; default: the track's), theme? (a library theme id or a key of the track's themes: the captioned track's theme, before `highlight`), wait? (answer when done; without it captions appear piece by piece while the job runs: the run is one undo step, so Undo removes captions added since your last edit, and Cancel keeps what's done)}",
            has_comp,
            generate
        ),
        // The Auto Captions popover (Edit toolbar, clip and track menus, Layer view, Home).
        cmd!(
            "captions.openPopover",
            "Auto Captions Popover",
            [],
            None,
            "{comp?, layers? (the clips to caption), scope?: selected|all, of?: clip|selection|track (how the popover names the layers)}",
            has_comp,
            |s, p| super::frontend(s, "captions.openPopover", p)
        ),
        // `track`: the caption lane's own track.
        cmd!("captions.exportDialog", "Export Captions...", [], None, "{track?}", has_captions, |s, p| super::frontend(s, "captions.exportDialog", p)),
        cmd!("captions.importDialog", "Import Captions...", [], None, "{}", has_comp, |s, p| super::frontend(s, "captions.importDialog", p)),
        cmd!(
            "captions.setTranscript",
            "Set Transcript",
            [],
            None,
            "{item, track? (audio track, 0), words: [{text, start, end, conf?, speaker? (1 and up)}] (media s), covered?: [[a, b]], language?, engine?, merge?}",
            super::always,
            set_transcript
        ),
        query!("captions.transcript", "Transcript", "{item, track?, captionTrack?, comp?}", get_transcript),
        cmd!("captions.addTrack", "Add Caption Track", [], None, "{comp?, mode?: long|short|single}", has_comp, add_track_cmd),
        cmd!("captions.resegment", "Caption Mode", [], None, "{comp?, track?, mode: long|short|single, keepStyle?}", has_captions, resegment),
        // The Settings tab's sliders.
        cmd!(
            "captions.setRules",
            "Caption Rules",
            [],
            None,
            "{comp?, track?, lines? (1–4), maxChars? (8–80), wordsMax? (words per caption, 1–40), pageMin? / pageMax? (seconds), linger? (seconds after the last word, 0–3), joinGap? (0–10: over a pause shorter than this many seconds a caption stays until the next one), cpsWarn? (reading speed warning, characters per second; 0 off), merge?} → {track, rules}. Values are clamped; the captions re-segment; a Length change resets them",
            has_captions,
            set_rules
        ),
        cmd!(
            "captions.setStyle",
            "Caption Style",
            [],
            None,
            "{comp?, track?, layers? (only these captions), font?, fontStyle?, size? (fraction of height | px), sizePx?, fill?, stroke?, strokeWidth?, uppercase?, shadow?, tracking? (letter spacing, 1/1000 em, -200..1000; the whole track), leading? (line spacing, a multiple of the size, 0.5..3; the whole track), highlight?: none|colour|karaoke|supersize|glow|bounce|shake|box|underline, active?, futureAlpha?, merge?}",
            has_captions,
            set_style
        ),
        // Emphasised words.
        cmd!(
            "captions.emphasis",
            "Caption Emphasis",
            [],
            None,
            "{comp?, track?, auto? (true | false: the automatic picks, about one word in six at most), words?: {source | item, from, to} (media seconds) | [..], layers? (all the words of these captions), on? (default true: emphasise; false: not)} → {track, auto, marks}. Marks beat the automatic picks and follow their words through cuts; the theme's Emphasis look (colour, scale, box) draws them; one undo step",
            has_captions,
            emphasis
        ),
        // Numbers, swearing and punctuation as the track shows them.
        cmd!(
            "captions.setFormat",
            "Caption Format",
            [],
            None,
            "{comp?, track?, numbers?: asSpoken|digits (spoken numbers as digits from 10 up and with percent, money or time), profanity?: show|mask|bleep (mask: f***; bleep: also a \"bleep\" layer marker at the word), punctuation?: on|off|endOfSentence} → {track, format}. Display only: the stored words never change, so switching back restores them; one undo step",
            has_captions,
            set_format
        ),
        cmd!(
            "captions.setPlacement",
            "Caption Placement",
            [],
            None,
            "{comp?, track?, anchor?: bottom|top|centre|<0–1>, hAnchor?: left|centre|right, marginX? (fraction of the frame's width, 0–0.45), marginY? (fraction of its height, 0–0.45), maxWidth? (fraction of the width, 0.1–1), safeZone?: none|tiktok|reels|shorts, merge?}",
            has_captions,
            set_placement
        ),
        cmd!(
            "captions.setAnimation",
            "Caption Animation",
            [],
            None,
            "{comp?, track?, preset?: cut|fade|pop|slideUp, inFrames?, outFrames?, wordPop?, popAmount?: 0-30 (percent over 100, default 3), wordPopAmount?: 0-30, pageIn?: {kind?: cut|fade|pop|scaleIn|slideUp|slideDown|slideLeft|slideRight|blurIn|dropIn|bounce|wipe|trackingIn|typewriter|build, frames?: 0-60, ease?: linear|out|inOut|back|in}, pageOut?: {the same, kind also wordsOut}, past?: {kind?: keep|dim|shrink|fade|colour, amount?: percent, colour?, frames?}, idle?: {kind?: off|float|wiggle|pulse, amount?, speed?: wiggles/s}, transition?: {kind?: cut|crossfade|pushUp|slide|scaleThrough|blurThrough|flow, frames?: 0-60 (how long the pages overlap), ease?}, wordIn?: {kind?: none|fade|pop|rise|drop|slide|blur|scaleBounce|colourFlip|typewriter, frames?: 0-60, ease?, amount?: 0-100 (pop: overshoot %, rise/drop/slide/blur: font sizes, scaleBounce: %), future?: hidden|dimmed} or null, character?: {kind?: none|typewriter|scrambleIn|drop, frames?: 1-30 a character}, active?: {kind?: none|colour|karaoke|supersize|glow|bounce|shake|box|underline, motion?: none|bounce|shake}, merge?}",
            has_captions,
            set_animation
        ),
        cmd!(
            "captions.setQuote",
            "Quote Captions",
            [],
            None,
            "{comp?, track?, auto?, font?, fontStyle?, variations?: {axis: value}, size? (fraction of height | px), sizePx?, gradient?: [start, end], angle?, uppercase?, shadow?, tracking?, lines?, rise? (fraction of the size), revealFrames?, merge?}",
            has_captions,
            set_quote
        ),
        cmd!("captions.markQuote", "Show Caption as Quote", [], None, "{comp?, layers?, on?: true|false}", has_captions, mark_quote),
        // Themes for the track, captions or words, and rules.
        cmd!(
            "captions.applyTheme",
            "Apply Caption Theme",
            [],
            None,
            "{comp?, track?, theme (a key of the track's themes; for captions or words also \"track\": the track's own), target: \"track\" | {layers: [..]} (caption marks) | {words: {source (\"mix\" | {footage: {item, track}}) | item + audioTrack?, from, to (media s of the first and last word)}} (a word mark) | {words: [span, ..]} (a mark per span, e.g. a selection over two speakers)}",
            has_captions,
            apply_theme
        ),
        cmd!(
            "captions.setRule",
            "Caption Rule",
            [],
            None,
            "{comp?, track?, kind: quotedSpeech, theme: a key of the track's themes | a library theme id (copied into the track) | null (off)}",
            has_captions,
            set_rule
        ),
        cmd!("captions.setScope", "Caption Edit Scope", [], None, "{scope?: all|this|toggle}", super::always, set_scope),
        cmd!("captions.vocabulary", "Caption Vocabulary", [], None, "{comp?, words: [..]}", has_comp, set_vocabulary),
        cmd!(
            "captions.replace",
            "Replace in Captions",
            [],
            None,
            "{comp?, track?, find, replace? (\"\": delete it), matchCase? (false), wholeWord? (false), all? (true: every match; false: the first), layer? (only that caption)}",
            has_captions,
            replace
        ),
        cmd!("captions.editText", "Edit Caption Text", [], None, "{comp?, layer?, text}", has_captions, edit_text),
        cmd!("captions.split", "Split Caption", [], None, "{comp?, layer?, at (word index)}", has_captions, split),
        cmd!("captions.merge", "Merge Captions", [], None, "{comp?, layers?}", has_captions, merge),
        cmd!("captions.restoreHidden", "Restore Hidden Captions", [], None, "{comp?, track?}", has_captions, restore_hidden),
        cmd!(
            "captions.setVisible",
            "Show Captions",
            [],
            None,
            "{comp?, track?, visible} — the track's captions shown or hidden, also the ones made later (resegments, new clips)",
            has_captions,
            set_visible
        ),
        cmd!("captions.resetStyle", "Reset Caption Style", [], None, "{comp?, layers?}", has_captions, |s, p| clear_overrides(
            s,
            p,
            "captions.resetStyle",
            "Reset Caption Style",
            &[Field::Font, Field::Size, Field::Fill, Field::Stroke, Field::Position, Field::Scale]
        )),
        cmd!("captions.resyncTiming", "Resync Caption Timing", [], None, "{comp?, layers?}", has_captions, |s, p| clear_overrides(
            s,
            p,
            "captions.resyncTiming",
            "Resync Caption Timing",
            &[Field::Timing]
        )),
        cmd!("captions.reattach", "Reattach Caption Text", [], None, "{comp?, layers?}", has_captions, |s, p| clear_overrides(
            s,
            p,
            "captions.reattach",
            "Reattach Caption Text",
            &[Field::Text]
        )),
        cmd!("captions.clear", "Clear Captions", [], None, "{comp?, track?}", has_captions, clear),
        cmd!(
            "captions.export",
            "Export Captions",
            [],
            None,
            "{comp?, track?, path, format?: srt|vtt|txt|ass (styled: font, colours, position and karaoke tags from the track's look; by the extension too), wordTimes?, mode?: long|track (ass: track)}",
            has_captions,
            export
        ),
        cmd!(
            "captions.import",
            "Import Captions",
            [],
            None,
            "{comp?, path, align?, wait?} → {track, cues, aligned, failed} (align: a background job, `wait` runs it here). SRT or WebVTT (inline word times used); a .txt file is a script (`captions.script {path}`). align: force-align each cue to the audio under it (footage clips; needs the speech models); cues one clip covers go into its transcript, the rest on the comp mix; cues that fail are listed in `failed` and keep the even spread",
            has_comp,
            import
        ),
        // A known script timed to the speech, and one caption by hand.
        cmd!(
            "captions.script",
            "Time a Script to the Speech",
            [],
            None,
            "{comp?, text | path (.txt), clip? (layer id; default the selected clip with sound, else the only one), from?, to? (comp seconds inside the clip), align? (default true with a clip), isolate? (default false: pull the voice out of music first), replace? (required when the clip already has transcript words under the span: they are replaced), language?, wait?} → {track, lines, placed, unplaced: [{line, text, start}], replaced} (align: a background job). One caption per line; aligned lines go into the clip's transcript, a line not found stays in order between its neighbours, marked uncertain; without align the lines spread evenly over the span",
            has_comp,
            script
        ),
        cmd!(
            "captions.add",
            "Add Caption Here",
            [],
            None,
            "{comp?, track?, time (comp seconds), text, duration? (seconds; default 0.4 s a word, 1-5 s; it ends where the next caption starts at the latest)} → {track, layer, start, end, titleClashes?, warning? (a title covers it)}: one caption by hand, in the track's style; refused inside another caption",
            has_captions,
            add_caption
        ),
        // A block in a page transition has transIn / transOut.
        query!(
            "captions.info",
            "Captions Info",
            "{comp?} → {scope, vocabulary, tracks: [{id, name, mode, style, placement, themes, …, blocks: [{layer, text, start, end, …, transIn?, transOut?: {kind, overlap (frames), block (index)}}]}]}",
            info
        ),
        query!("captions.models", "Caption Models", "{}", models),
        // No menu row.
        cmd!(
            "captions.prewarm",
            "Prepare Speech Models",
            [],
            None,
            "{model? (Whisper model name; default the default model)} — load the speech models in the background",
            super::always,
            prewarm
        ),
    ]
}

/// Mono 16-bit PCM WAV bytes (the clips handed to the speech recogniser).
pub fn wav_bytes(samples: &[f32], rate: u32) -> Vec<u8> {
    let data = (samples.len() * 2) as u32;
    let mut b = Vec::with_capacity(44 + samples.len() * 2);
    b.extend_from_slice(b"RIFF");
    b.extend_from_slice(&(36 + data).to_le_bytes());
    b.extend_from_slice(b"WAVEfmt ");
    b.extend_from_slice(&16u32.to_le_bytes());
    b.extend_from_slice(&1u16.to_le_bytes());
    b.extend_from_slice(&1u16.to_le_bytes());
    b.extend_from_slice(&rate.to_le_bytes());
    b.extend_from_slice(&(rate * 2).to_le_bytes());
    b.extend_from_slice(&2u16.to_le_bytes());
    b.extend_from_slice(&16u16.to_le_bytes());
    b.extend_from_slice(b"data");
    b.extend_from_slice(&data.to_le_bytes());
    for s in samples {
        let v = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        b.extend_from_slice(&v.to_le_bytes());
    }
    b
}
