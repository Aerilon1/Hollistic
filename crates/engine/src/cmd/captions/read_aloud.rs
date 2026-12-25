//! Read Text Aloud (`captions.readAloud`): the captions of a track, or the chosen text clips,
//! spoken by a preset Kokoro voice, each line at its own time, on an audio track named
//! "Voice-over". It needs no recording, no speech recognition and no graphics card: type the
//! words, and the program says them. One undo step; reading the same text again replaces its
//! earlier voice-over. The voice, the timing and the WAV are Dub to English's ([`super::dub`]).

use effectcraft_captions::translate as tr;
use effectcraft_dub::{self as dub, Line};
use effectcraft_project::{Comp, ItemId, ItemKind, Layer, LayerId, LayerSource, Project};
use effectcraft_time::Tick;
use serde_json::{Value, json};

use super::dub as shared;
use crate::commands::{CommandSpec, b_p, bad, comp_id, f_p, str_p};
use crate::jobs::Apply;
use crate::{EngineError, Result, Session, cmd};

const CMD: &str = "captions.readAloud";
const LABEL: &str = "Read Text Aloud";
/// The voice-over's track, clip and file name.
pub const TRACK_NAME: &str = "Voice-over";
/// The start of the voice-over layer's comment; the rest is what it reads (JSON).
pub const TAG: &str = "Read Text Aloud: ";

/// What is read: a caption track, or text clips.
#[derive(Clone, Debug, PartialEq)]
enum What {
    Captions(u64),
    Clips(Vec<LayerId>),
}

impl What {
    fn record(&self) -> Value {
        match self {
            What::Captions(t) => json!({"captions": t}),
            What::Clips(l) => json!({"clips": l.iter().map(|l| l.0).collect::<Vec<_>>()}),
        }
    }
}

/// The text a title or text clip shows.
fn text_of(l: &Layer) -> Option<String> {
    if !matches!(l.source, LayerSource::Text) || l.caption.is_some() || l.out_point <= l.in_point {
        return None;
    }
    let t = l.props.prop("text/sourceText")?.value.as_text()?.text.trim().to_string();
    (!t.is_empty()).then_some(t)
}

/// The text clips among `ids`, in time order.
fn text_clips(comp: &Comp, ids: &[LayerId]) -> Vec<LayerId> {
    let mut v: Vec<&Layer> = comp.layers.iter().filter(|l| ids.contains(&l.id) && text_of(l).is_some()).collect();
    v.sort_by_key(|l| (l.in_point, l.id.0));
    v.into_iter().map(|l| l.id).collect()
}

/// The caption track read when none is named: the English translation's, else the first one.
fn default_track(comp: &Comp) -> Option<u64> {
    let t = &comp.captions.as_ref()?.tracks;
    t.iter().find(|t| t.task == effectcraft_project::captions::Task::Translate).or_else(|| t.first()).map(|t| t.id)
}

fn lines(p: &Project, comp: &Comp, what: &What) -> Vec<Line> {
    match what {
        What::Captions(id) => {
            let Some(t) = comp.captions.as_ref().and_then(|c| c.track(*id)) else { return vec![] };
            shared::speakable(shared::lines_of(p, comp, t, None, (Tick::ZERO, comp.duration)))
        }
        // Each clip is one line (never joined with the next clip's).
        What::Clips(ids) => dub::plan::clean(
            ids.iter().filter_map(|id| comp.layer(*id)).filter_map(|l| Some(Line::new(l.in_point.seconds(), l.out_point.seconds(), text_of(l)?))).collect(),
        ),
    }
}

/// Comp `comp`'s earlier voice-overs of `what`.
fn earlier(comp: &Comp, what: &What) -> Vec<LayerId> {
    let rec = what.record();
    comp.layers
        .iter()
        .filter(|l| l.comment.strip_prefix(TAG).and_then(|r| serde_json::from_str::<Value>(r).ok()).is_some_and(|r| r["reads"] == rec))
        .map(|l| l.id)
        .collect()
}

/// What the finished job hands the UI thread.
struct Made {
    path: std::path::PathBuf,
    /// Where sample 0 goes (seconds, on a frame).
    start: f64,
    seconds: f64,
    /// Every line spoken: where, for how long, its text.
    spoken: Vec<Value>,
    faster: usize,
    /// Where the voice spoke, when it says.
    on: Option<String>,
}

fn place(s: &mut Session, cid: ItemId, what: &What, settings: &Value, made: &Made) -> Result<Value> {
    let old = s.project.comp(cid).map(|c| earlier(c, what)).unwrap_or_default();
    if !old.is_empty() {
        s.execute("edit.clear", json!({"comp": cid.0, "layers": old.iter().map(|l| l.0).collect::<Vec<_>>()}))?;
    }
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let fd = comp.frame_rate.frame_duration();
    let (a, b) = (Tick::from_seconds_f64(made.start), Tick::from_seconds_f64(made.start + made.seconds) + fd + fd);
    let (lane, new_track) = shared::dub_lane(&s.project, comp, (TRACK_NAME, TAG), a, b).ok_or_else(|| bad(CMD, "too many audio tracks"))?;
    let path = made.path.to_string_lossy().to_string();
    let r = s.execute("file.import", json!({"paths": [path]}))?;
    let err = r.get("errors").and_then(|e| e.get(0)).and_then(Value::as_str).unwrap_or("the voice-over's audio didn't import").to_string();
    let item = r.get("items").and_then(|a| a.get(0)).and_then(Value::as_u64).ok_or_else(|| bad(CMD, err))?;
    let r = s.execute("clip.add", json!({"comp": cid.0, "item": item, "time": made.start, "mode": "overwrite", "lane": lane, "audioLane": lane}))?;
    let layer = r.get("layer").and_then(Value::as_u64).map(LayerId).ok_or_else(|| bad(CMD, "the voice-over clip could not be added"))?;
    let mut rec = settings.clone();
    rec["reads"] = what.record();
    s.edit(LABEL, None, |proj, _| {
        if let Some(i) = proj.item_mut(ItemId(item)).filter(|i| matches!(i.kind, ItemKind::Footage(_))) {
            i.name = format!("{TRACK_NAME}.wav");
        }
        let comp = proj.comp_mut(cid).ok_or(EngineError::NoComp)?;
        if let Some(e) = comp.edit.as_mut() {
            e.ensure(true, lane);
            if let (Some(t), Some(name)) = (e.audio_tracks.get_mut(usize::from(lane)), &new_track) {
                t.name = name.clone();
            }
        }
        let l = comp.layer_mut(layer).ok_or(EngineError::NoComp)?;
        l.name = TRACK_NAME.into();
        l.comment = format!("{TAG}{rec}");
        Ok(())
    })?;
    let on = made.on.as_deref().map(|on| format!(", spoken {on}")).unwrap_or_default();
    let n = made.spoken.len();
    Ok(json!({
        "layer": layer.0, "item": item, "lane": lane, "path": path, "start": made.start, "seconds": made.seconds,
        "lines": n, "spedUp": made.faster, "spoken": made.spoken, "replaced": old.len(),
        "toast": format!("Voice-over added: {n} {}, {:.0} s{on}", if n == 1 { "line" } else { "lines" }, made.seconds),
    }))
}

/// How to say names the voice gets wrong: one `Name = how it sounds` per line (`Cai Lun = Tsai
/// Loon`). The words on screen stay as they are.
fn say_pairs(text: &str) -> std::result::Result<Vec<(String, String)>, String> {
    text.lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .map(|l| {
            let (a, b) = l.split_once('=').ok_or_else(|| format!("write `Name = how it sounds`, not `{l}`"))?;
            let (a, b) = (a.trim(), b.trim());
            if a.is_empty() || b.is_empty() { Err(format!("write `Name = how it sounds`, not `{l}`")) } else { Ok((a.to_string(), b.to_string())) }
        })
        .collect()
}

/// `text` with each name of `pairs` spelled as it sounds: whole words, in any case, the longest
/// name first where two start at the same place.
fn as_said(text: &str, pairs: &[(String, String)]) -> String {
    let word = |c: Option<char>| c.is_some_and(char::is_alphanumeric);
    let same = |a: char, b: char| a == b || a.to_lowercase().eq(b.to_lowercase());
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < chars.len() {
        let starts = i == 0 || !word(chars.get(i - 1).copied());
        let hit = pairs
            .iter()
            .filter(|_| starts)
            .filter_map(|(name, said)| {
                let n = name.chars().count();
                let there = chars.get(i..i + n).is_some_and(|c| c.iter().zip(name.chars()).all(|(a, b)| same(*a, b)));
                (there && !word(chars.get(i + n).copied())).then_some((n, said))
            })
            .max_by_key(|(n, _)| *n);
        match hit {
            Some((n, said)) => {
                out.push_str(said);
                i += n;
            }
            None => {
                out.push(chars[i]);
                i += 1;
            }
        }
    }
    out
}

/// `captions.readAloud`.
fn read_aloud(s: &mut Session, p: &Value) -> Result<Value> {
    let cid = comp_id(s, p)?;
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    if comp.edit.is_none() {
        return Err(bad(CMD, "Read Text Aloud works in a sequence (the Edit view)"));
    }
    let voice = dub::voice(str_p(p, "voice").unwrap_or(dub::DEFAULT_VOICE))
        .ok_or_else(|| bad(CMD, format!("voice: {}", dub::VOICES.iter().map(|v| v.id).collect::<Vec<_>>().join(" | "))))?;
    let speed = match f_p(p, "speed") {
        None => 1.0,
        Some(x) if x.is_finite() && (dub::MIN_SPEED..=dub::MAX_SPEED).contains(&x) => x,
        Some(_) => return Err(bad(CMD, format!("speed: {} to {}", dub::MIN_SPEED, dub::MAX_SPEED))),
    };
    let say = str_p(p, "say").unwrap_or("").trim();
    let pairs = say_pairs(say).map_err(|e| bad(CMD, format!("say: {e}")))?;
    if s.jobs().iter().any(|j| j.kind == shared::JOB_KIND && j.running) {
        return Err(bad(CMD, "a voice is already being made: wait for it to finish"));
    }
    // What to read: `layers`, else `track`, else the selected text clips, else the captions.
    let named: Option<Vec<LayerId>> = p.get("layers").and_then(Value::as_array).map(|a| a.iter().filter_map(Value::as_u64).map(LayerId).collect());
    let track = p.get("track").and_then(Value::as_u64);
    let what = match (named, track) {
        (Some(l), _) => {
            let l = text_clips(comp, &l);
            if l.is_empty() {
                return Err(bad(CMD, "select a title or text clip with words in it first"));
            }
            What::Clips(l)
        }
        (None, Some(t)) => {
            What::Captions(comp.captions.as_ref().and_then(|c| c.track(t)).map(|t| t.id).ok_or_else(|| bad(CMD, format!("no caption track {t}")))?)
        }
        (None, None) => {
            let sel = text_clips(comp, &s.state.selected_layers);
            match default_track(comp) {
                _ if !sel.is_empty() => What::Clips(sel),
                Some(t) => What::Captions(t),
                None => return Err(bad(CMD, "there is nothing to read: add captions, or select a title or text clip")),
            }
        }
    };
    if let (What::Captions(id), Some(t)) = (&what, comp.captions.as_ref()) {
        // The voice speaks English only.
        let lang = t.track(*id).map(|t| tr::track_language(&s.project, comp, t));
        if let Some(l) = lang.filter(|l| !l.is_empty() && !l.starts_with("en")) {
            return Err(bad(
                CMD,
                format!("the voice speaks English only, and these captions are in another language (`{l}`): translate them to English first"),
            ));
        }
    }
    let lines = lines(&s.project, comp, &what);
    if lines.is_empty() {
        return Err(bad(CMD, "there are no words to read"));
    }
    if earlier(comp, &what).iter().filter_map(|l| comp.layer(*l)).any(|l| l.switches.locked) {
        return Err(bad(CMD, format!("unlock the earlier {TRACK_NAME} clip first")));
    }
    let synth = shared::synth_for(s, voice).map_err(|e| bad(CMD, e))?;
    let fps = comp.frame_rate.as_f64().max(1.0);
    let dir = shared::dub_dir(s);
    let mut settings = json!({"voice": voice.id, "speed": speed});
    if !say.is_empty() {
        settings["say"] = json!(say);
    }
    let said: Vec<Line> = lines.iter().map(|l| Line { text: as_said(&l.text, &pairs), ..l.clone() }).collect();
    s.spawn_task(shared::JOB_KIND, format!("{LABEL} ({})", voice.name), b_p(p, "wait").unwrap_or(false), move |ctl| {
        ctl.message("Reading the text aloud".to_string());
        let r = dub::render(&said, voice, speed, synth.as_ref(), &mut |i, n| {
            if let Some(on) = synth.spoken_on() {
                ctl.message(format!("Reading the text aloud {on}"));
            }
            ctl.progress((i as f64 / n.max(1) as f64 * 1000.0) as u64, 1000)
        });
        #[cfg(not(target_arch = "wasm32"))]
        dub::kokoro::unload();
        let r = r.map_err(|e| if e == dub::render::CANCELLED { crate::render_queue::CANCELLED.to_string() } else { e })?;
        // The clip starts on a frame: the audio starts that much earlier, with silence.
        let start = (r.start * fps).floor() / fps;
        let pad = ((r.start - start).max(0.0) * f64::from(dub::RATE)).round() as usize;
        let spoken =
            r.placed.iter().map(|p| json!({"at": p.at, "seconds": p.seconds, "speed": p.speed, "text": lines.get(p.line).map(|l| l.text.as_str())})).collect();
        let faster = r.placed.iter().filter(|p| p.speed > speed + 1e-6).count();
        let path = shared::write_wav(&dir, TRACK_NAME, pad, &r.samples)?;
        let made = Made { path, start, seconds: r.seconds(), spoken, faster, on: synth.spoken_on() };
        let apply: Apply = Box::new(move |s: &mut Session| {
            let snap = s.project.clone();
            let r = place(s, cid, &what, &settings, &made);
            shared::fold(s, LABEL, &snap, r)
        });
        Ok(apply)
    })
}

pub fn specs() -> Vec<CommandSpec> {
    vec![cmd!(
        "captions.readAloud",
        "Read Text Aloud...",
        [],
        None,
        "{comp?, layers? (title or text clips), track? (a caption track; default: the selected text clips, else the English or first caption track), voice?: heart|bella|nicole|michael|fenrir|puck (heart), speed?: 0.8..1.25 (1), say? (names the voice gets wrong, one `Name = how it sounds` per line: `Cai Lun = Tsai Loon`; the words on screen stay), wait?} → {layer, item, lane, path, start, seconds, lines, spedUp, spoken: [{at, seconds, speed, text}], replaced}. Speaks typed captions or titles (English) with a Kokoro voice on an audio track named Voice-over, each line at its own time (a line too long for its room is sped up to 1.35x, then starts the next one a little late). Runs on the processor or the graphics card. In the background (Cancel changes nothing); one undo step; reading the same text again replaces its voice-over. Needs the Kokoro-82M voice model (captions.dubVoice.download)",
        shared::has_sequence,
        read_aloud
    )]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_name_is_said_as_it_sounds() {
        let p = say_pairs("Cai Lun = Tsai Loon\n\n Lun=Loon \nsio-kim = show kim").unwrap();
        assert_eq!(p.len(), 3);
        assert_eq!(as_said("Cai Lun, the man; lun, Lunar.", &p), "Tsai Loon, the man; Loon, Lunar.");
        assert_eq!(as_said("It's called Sio-Kim.", &p), "It's called show kim.");
        assert_eq!(as_said("Ein Mal, café.", &p), "Ein Mal, café.");
        assert_eq!(as_said("", &p), "");
        assert!(say_pairs("Cai Lun").unwrap_err().contains("how it sounds"));
        assert!(say_pairs("Cai Lun =").is_err());
    }
}
