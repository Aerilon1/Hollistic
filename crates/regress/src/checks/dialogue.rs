//! The checks of W3 `dialogue-scene`. Every check reads
//! the takes' truth from their `synth_voice` scripts (`$take.script`) and the times the workflow
//! placed them at, never from the engine.
//!
//! The takes argument, shared by the checks: `takes: [{speaker, script: "$take.script", time}]`
//! (`time`: the comp time the take was placed at; the script's times are take times).

use serde_json::{Value, json};

use super::fail;
use crate::compare;
use crate::media::Script;
use crate::workflow::{Check, HookCtx, StepCtx};

/// One placed take.
#[derive(Clone, Debug, PartialEq)]
pub struct Take {
    pub speaker: String,
    pub time: f64,
    pub script: Script,
}

impl Take {
    /// Its words in comp time: (text, start, end).
    pub fn words(&self) -> Vec<(String, f64, f64)> {
        self.script.words.iter().map(|w| (w.text.clone(), self.time + w.start, self.time + w.end)).collect()
    }

    /// Its scripted pauses in comp time.
    pub fn pauses(&self) -> Vec<(f64, f64)> {
        self.script.pauses.iter().map(|(a, b)| (self.time + a, self.time + b)).collect()
    }

    /// From its first word's start to its last word's end, in comp time.
    pub fn line(&self) -> Option<(f64, f64)> {
        Some((self.time + self.script.words.first()?.start, self.time + self.script.words.last()?.end))
    }
}

/// `args.takes`.
pub fn takes(args: &Value) -> Result<Vec<Take>, String> {
    let list = args.get("takes").and_then(Value::as_array).filter(|a| !a.is_empty()).ok_or("args.takes: [{speaker, script, time}…]")?;
    list.iter()
        .enumerate()
        .map(|(i, t)| {
            let speaker = t.get("speaker").and_then(Value::as_str).ok_or_else(|| format!("args.takes.{i}.speaker"))?.to_string();
            let time = t.get("time").and_then(Value::as_f64).ok_or_else(|| format!("args.takes.{i}.time (s)"))?;
            let script = Script::from_json(t.get("script").unwrap_or(&Value::Null)).map_err(|e| format!("args.takes.{i}: {e}"))?;
            Ok(Take { speaker, time, script })
        })
        .collect()
}

/// Spans closer than `gap` merged (sorted).
pub fn merge_spans(mut v: Vec<(f64, f64)>, gap: f64) -> Vec<(f64, f64)> {
    v.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut out: Vec<(f64, f64)> = vec![];
    for (a, b) in v {
        match out.last_mut() {
            Some(last) if a - last.1 < gap => last.1 = last.1.max(b),
            _ => out.push((a, b)),
        }
    }
    out
}

// ---------------------------------------------------------------- mouths

/// What [`mouth_problem`] judges: one mouth's open frames.
pub struct MouthTrack<'a> {
    pub name: &'a str,
    pub speaker: &'a str,
    /// Open (mouth frame > 0) at each comp frame from 0.
    pub open: &'a [bool],
}

/// Why a mouth's track is wrong, if it is: open outside its speaker's words (merged across gaps
/// under `merge` s, widened by `slack` frames), or closed through one of its words.
pub fn mouth_problem(m: &MouthTrack<'_>, takes: &[Take], fps: f64, slack: f64, merge: f64) -> Option<String> {
    mouth_problem_each(m, takes, fps, slack, merge, false)
}

/// [`mouth_problem`]; `per_take`: the mouth must open somewhere in each of its
/// takes rather than in each word (a real take's quiet voiced runs, a breath, an onset, sit under
/// the rig's auto-tuned Closed Below, so only "open only on its own voice" holds run by run).
pub fn mouth_problem_each(m: &MouthTrack<'_>, takes: &[Take], fps: f64, slack: f64, merge: f64, per_take: bool) -> Option<String> {
    let own: Vec<(String, f64, f64)> = takes.iter().filter(|t| t.speaker == m.speaker).flat_map(Take::words).collect();
    if own.is_empty() {
        return Some(format!("mouth `{}`: no take of speaker {}", m.name, m.speaker));
    }
    let spans = merge_spans(own.iter().map(|w| (w.1, w.2)).collect(), merge);
    let pad = slack / fps;
    for (f, open) in m.open.iter().enumerate() {
        let t = f as f64 / fps;
        if *open && !spans.iter().any(|(a, b)| t >= a - pad && t <= b + pad) {
            let whose = takes.iter().filter(|x| x.speaker != m.speaker).find(|x| x.line().is_some_and(|(a, b)| t >= a && t <= b));
            let during = whose.map_or_else(|| "while nobody speaks".to_string(), |x| format!("during {}'s line", x.speaker));
            return Some(format!("mouth `{}` ({}) is open at {t:.3} s (frame {f}) {during}", m.name, m.speaker));
        }
    }
    let closed = |a: f64, b: f64| {
        let (f0, f1) = ((a * fps).floor() as usize, (b * fps).ceil() as usize);
        !m.open.get(f0..f1.min(m.open.len())).is_some_and(|w| w.iter().any(|o| *o))
    };
    if per_take {
        for t in takes.iter().filter(|t| t.speaker == m.speaker) {
            if let Some((a, b)) = t.line().filter(|(a, b)| closed(*a, *b)) {
                return Some(format!("mouth `{}` ({}) stays closed through the take at {:.3} s ({a:.3}–{b:.3} s)", m.name, m.speaker, t.time));
            }
        }
        return None;
    }
    for (text, a, b) in &own {
        if closed(*a, *b) {
            return Some(format!("mouth `{}` ({}) stays closed through `{text}` ({a:.3}–{b:.3} s)", m.name, m.speaker));
        }
    }
    None
}

/// `{"hook": "dialogue_captions", "args": {info: "$x" (a `captions.info` result), takes,
/// tolerance?: 0.08 (s)}}`: the caption words of every track and block, in order, are the takes'
/// scripted words (the same text, up to the caption style's capitals), each starting within
/// `tolerance` of the script (comp time).
pub fn captions(cx: &mut HookCtx<'_>) -> Vec<Check> {
    const NAME: &str = "dialogue captions";
    let takes = match takes(cx.args) {
        Ok(t) => t,
        Err(e) => return fail(NAME, e),
    };
    let tol = cx.args.get("tolerance").and_then(Value::as_f64).unwrap_or(0.08);
    let mut want: Vec<(String, f64, f64)> = takes.iter().flat_map(Take::words).collect();
    want.sort_by(|a, b| a.1.total_cmp(&b.1));
    let got: Vec<(String, f64)> = cx
        .args
        .get("info")
        .and_then(|i| i.get("tracks"))
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .flat_map(|t| t.get("blocks").and_then(Value::as_array).into_iter().flatten())
        .flat_map(|b| b.get("words").and_then(Value::as_array).into_iter().flatten())
        .filter_map(|w| Some((w.get("text")?.as_str()?.to_string(), w.get("start")?.as_f64()?)))
        .collect();
    if got.len() != want.len() {
        return fail(NAME, format!("{} caption words {:?}, the scripts have {}", got.len(), got.iter().map(|w| w.0.as_str()).collect::<Vec<_>>(), want.len()));
    }
    let mut worst = 0.0f64;
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        if g.0.to_uppercase() != w.0.to_uppercase() {
            return fail(NAME, format!("word {i}: `{}`, the script says `{}`", g.0, w.0));
        }
        let d = (g.1 - w.1).abs();
        if d > tol {
            return fail(NAME, format!("word {i} `{}` starts at {:.3} s, the script at {:.3} s (± {tol})", g.0, g.1, w.1));
        }
        worst = worst.max(d);
    }
    vec![Check::structure(NAME, true, format!("{} words as scripted, starts within {:.0} ms (± {:.0})", got.len(), worst * 1000.0, tol * 1000.0))]
}

// ---------------------------------------------------------------- speakers ()

/// `{"hook": "dialogue_speakers", "args": {info: "$x" (a `captions.info` result after Find
/// Speakers), takes, prefix?: false, tolerance?: 0.1 (s)}}`: the track lists one speaker per voice
/// of the takes (named "Speaker N" in order of first appearance), every caption word is its take's
/// speaker, no caption holds two speakers, and, with `prefix`, exactly the first caption of each
/// change of voice starts with its name.
pub fn speakers(cx: &mut HookCtx<'_>) -> Vec<Check> {
    const NAME: &str = "dialogue speakers";
    let takes = match takes(cx.args) {
        Ok(t) => t,
        Err(e) => return fail(NAME, e),
    };
    let tol = cx.args.get("tolerance").and_then(Value::as_f64).unwrap_or(0.1);
    let prefix = cx.args.get("prefix").and_then(Value::as_bool).unwrap_or(false);
    let Some(track) = cx.args.get("info").and_then(|i| i.get("tracks")).and_then(Value::as_array).and_then(|t| t.first()) else {
        return fail(NAME, "args.info: a captions.info result with a track");
    };
    // The voices in the order they first speak: speaker 1, 2, ...
    let mut by_time: Vec<&Take> = takes.iter().collect();
    by_time.sort_by(|a, b| a.time.total_cmp(&b.time));
    let mut voices: Vec<&str> = vec![];
    for t in &by_time {
        if !voices.contains(&t.speaker.as_str()) {
            voices.push(&t.speaker);
        }
    }
    let listed: Vec<(u64, String)> = track
        .get("speakers")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|s| Some((s.get("id")?.as_u64()?, s.get("name")?.as_str()?.to_string())))
        .collect();
    let want: Vec<(u64, String)> = (1..=voices.len() as u64).map(|i| (i, format!("Speaker {i}"))).collect();
    if listed != want {
        return fail(NAME, format!("the track lists {listed:?}, the takes have {} voices: {want:?}", voices.len()));
    }
    let blocks = track.get("blocks").and_then(Value::as_array).map_or(&[][..], Vec::as_slice);
    let mut firsts = 0;
    for (i, b) in blocks.iter().enumerate() {
        let words = b.get("words").and_then(Value::as_array).map_or(&[][..], Vec::as_slice);
        let Some(start) = words.first().and_then(|w| w.get("start")).and_then(Value::as_f64) else { continue };
        let Some(take) = by_time.iter().find(|t| t.line().is_some_and(|(a, z)| start >= a - tol && start <= z + tol)) else {
            return fail(NAME, format!("caption {i} starts at {start:.3} s, in no take"));
        };
        let id = voices.iter().position(|v| *v == take.speaker).map_or(0, |p| p as u64 + 1);
        let got: Vec<Option<u64>> = words.iter().map(|w| w.get("speaker").and_then(Value::as_u64)).collect();
        if got.iter().any(|g| *g != Some(id)) {
            return fail(NAME, format!("caption {i} ({start:.3} s, {}'s take) has speakers {got:?}, speaker {id} says it", take.speaker));
        }
        if prefix {
            let first_of_take = take.line().is_some_and(|(a, _)| (start - a).abs() <= tol);
            let text = b.get("text").and_then(Value::as_str).unwrap_or("").to_uppercase();
            let has = text.starts_with(&format!("SPEAKER {id}: "));
            if has != first_of_take {
                return fail(
                    NAME,
                    format!(
                        "caption {i} (`{text}`): the name {} at the start of {}'s take",
                        if first_of_take { "is missing" } else { "is there, though it isn't" },
                        take.speaker
                    ),
                );
            }
            firsts += usize::from(has);
        }
    }
    let said = if prefix { format!(", a name on each of the {firsts} changes of voice") } else { String::new() };
    vec![Check::structure(NAME, true, format!("{} speakers, {} captions each one voice{said}", voices.len(), blocks.len()))]
}

// ---------------------------------------------------------------- music ()

/// The caption words of `info` (`captions.info`): (text, start, end), comp seconds.
pub fn caption_words(info: &Value) -> Vec<(String, f64, f64)> {
    info.get("tracks")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .flat_map(|t| t.get("blocks").and_then(Value::as_array).into_iter().flatten())
        .flat_map(|b| b.get("words").and_then(Value::as_array).into_iter().flatten())
        .filter_map(|w| {
            let start = w.get("start")?.as_f64()?;
            Some((w.get("text")?.as_str()?.to_string(), start, w.get("end").and_then(Value::as_f64).unwrap_or(start)))
        })
        .collect()
}

/// The words that overlap the music bed `[from, to]` by more than `slack` seconds.
pub fn words_over(words: &[(String, f64, f64)], (from, to): (f64, f64), slack: f64) -> Vec<(String, f64, f64)> {
    words.iter().filter(|(_, a, b)| b.min(to) - a.max(from) > slack).cloned().collect()
}

/// `no_words_over_music`: `args.info` (`captions.info`), `args.bed`
/// (`[start, end]`, comp seconds), `args.slack` (s, default 0.05), `args.minWords` (the words
/// the lines around it must still have, default 1): no caption word sits on the music bed.
pub fn no_words_over_music(cx: &mut HookCtx<'_>) -> Vec<Check> {
    const NAME: &str = "no words over music";
    let bed = cx.args.get("bed").and_then(Value::as_array).and_then(|a| Some((a.first()?.as_f64()?, a.get(1)?.as_f64()?)));
    let Some(bed) = bed.filter(|(a, b)| b > a) else { return fail(NAME, "args.bed: [start, end] (s)") };
    let slack = cx.args.get("slack").and_then(Value::as_f64).unwrap_or(0.05);
    let min = cx.args.get("minWords").and_then(Value::as_u64).unwrap_or(1) as usize;
    let words = caption_words(cx.args.get("info").unwrap_or(&Value::Null));
    let over = words_over(&words, bed, slack);
    if !over.is_empty() {
        return fail(NAME, format!("{} caption words over the music bed {:.2}-{:.2} s: {over:?}", over.len(), bed.0, bed.1));
    }
    if words.len() < min {
        return fail(NAME, format!("{} caption words, the lines around the bed need at least {min}", words.len()));
    }
    vec![Check::structure(NAME, true, format!("{} words, none over the bed {:.2}-{:.2} s", words.len(), bed.0, bed.1))]
}

// ---------------------------------------------------------------- cut

/// Why the Remove Silence `ranges` (comp seconds, before the cut) are wrong, if they are: a range
/// outside every scripted pause (± `tol`), or one that overlaps a word by more than `tol`.
pub fn cut_problem(ranges: &[(f64, f64)], takes: &[Take], tol: f64) -> Option<String> {
    let pauses: Vec<(f64, f64)> = takes.iter().flat_map(Take::pauses).collect();
    let words: Vec<(String, f64, f64)> = takes.iter().flat_map(Take::words).collect();
    for (a, b) in ranges {
        if !pauses.iter().any(|(pa, pb)| *a >= pa - tol && *b <= pb + tol) {
            return Some(format!("the cut {a:.3}–{b:.3} s lies in no scripted pause (± {tol} s)"));
        }
        if let Some((text, wa, wb)) = words.iter().find(|(_, wa, wb)| a.max(*wa) < b.min(*wb) - tol) {
            return Some(format!("the cut {a:.3}–{b:.3} s shortens `{text}` ({wa:.3}–{wb:.3} s)"));
        }
    }
    None
}

/// `{"hook": "dialogue_cut", "args": {cut: "$x" (the `edit.removeSilence` reply), takes, tolerance?:
/// 0.05 (s), minCuts?: 1}}`: every cut range (comp seconds, before the cut) lies inside a scripted
/// pause and no scripted word is shortened, and there are at least `minCuts` cuts.
pub fn cut(cx: &mut HookCtx<'_>) -> Vec<Check> {
    const NAME: &str = "dialogue cut";
    let takes = match takes(cx.args) {
        Ok(t) => t,
        Err(e) => return fail(NAME, e),
    };
    let tol = cx.args.get("tolerance").and_then(Value::as_f64).unwrap_or(0.05);
    let min = cx.args.get("minCuts").and_then(Value::as_u64).unwrap_or(1) as usize;
    let Some(list) = cx.args.get("cut").and_then(|c| c.get("ranges")).and_then(Value::as_array) else {
        return fail(NAME, "args.cut: the edit.removeSilence reply (its `ranges`)");
    };
    let ranges: Vec<(f64, f64)> = list.iter().filter_map(|r| Some((r.get(0)?.as_f64()?, r.get(1)?.as_f64()?))).collect();
    if ranges.len() < min {
        return fail(NAME, format!("{} cuts (at least {min})", ranges.len()));
    }
    match cut_problem(&ranges, &takes, tol) {
        None => vec![Check::structure(NAME, true, format!("{} cuts, each inside a scripted pause, no word shortened", ranges.len()))],
        Some(p) => fail(NAME, p),
    }
}

// ---------------------------------------------------------------- mix

/// `{"hook": "dialogue_mix", "args": {before: checkpoint (rendered with audio), freq?: 50 (Hz),
/// minDb?: 20}}`: the Goertzel power at `freq` of this checkpoint's mix is at least `minDb` below
/// that of the earlier checkpoint `before` (the hum the EQ preset must take down).
pub fn mix(cx: &mut HookCtx<'_>) -> Vec<Check> {
    const NAME: &str = "dialogue mix";
    let a = cx.args;
    let Some(before) = a.get("before").and_then(Value::as_str) else { return fail(NAME, "args.before: an earlier checkpoint with audio") };
    let freq = a.get("freq").and_then(Value::as_f64).unwrap_or(crate::media::HUM_HZ);
    let min = a.get("minDb").and_then(Value::as_f64).unwrap_or(20.0);
    let Some(mine) = &cx.render.audio else { return fail(NAME, "the checkpoint renders no audio (render.audio)") };
    let Some(path) = cx.dir.parent().map(|p| p.join(before).join("audio.wav")) else { return fail(NAME, "no run folder") };
    let theirs = match compare::read_wav(&path) {
        Ok(w) => compare::mono(&w),
        Err(e) => return fail(NAME, format!("{e} (is `{before}` an earlier checkpoint with render.audio?)")),
    };
    let db = |p: f64| if p <= 1e-20 { -200.0 } else { 10.0 * p.log10() };
    let (was, now) = (db(compare::goertzel(&theirs, mine.rate, freq)), db(compare::goertzel(&mine.mono, mine.rate, freq)));
    if was < -90.0 {
        return fail(NAME, format!("no {freq} Hz in `{before}` ({was:.1} dB): nothing to take down"));
    }
    let drop = was - now;
    vec![Check::structure(NAME, drop >= min, format!("{freq} Hz: {was:.1} dB in `{before}`, {now:.1} dB now: down {drop:.1} dB (>= {min})"))]
}

// ---------------------------------------------------------------- export

/// `{"hook": "dialogue_export", "args": {notes: "$x.items.0.notes" (the normalised item's render
/// notes), plate: the exported comp, movie: the comp showing the un-normalised movie's import,
/// frames: "$x.items.1.frames", maxSpectralDb?: 12}}`:
/// - **export note**: a note of the normalised item starts with `Loudness:`;
/// - **export frames**: the movie item rendered the plate's duration × its frame rate;
/// - **export audio**: the movie's mix (48 kHz stereo) against the plate's, each channel within
///   `maxSpectralDb` STFT spectral distance ([`compare::spectral_distance`]): the movie is not
///   normalised, so its sound is the mix's within the codec's tolerance.
pub fn export(cx: &mut HookCtx<'_>) -> Vec<Check> {
    const RATE: u32 = 48_000;
    let a = cx.args;
    let mut out = vec![];
    let notes: Vec<String> = match a.get("notes") {
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(v)) => v.iter().filter_map(|x| x.as_str().map(str::to_string)).collect(),
        _ => vec![],
    };
    out.push(match notes.iter().find(|n| n.contains("Loudness:")) {
        Some(n) => Check::structure("dialogue export note", true, n.clone()),
        None => Check::structure("dialogue export note", false, format!("no `Loudness:` note in {notes:?}")),
    });
    let Some(s) = cx.backend.session() else { return fail("dialogue export", "not a headless session") };
    let (Ok(plate), Ok(movie)) = (s.resolve_comp(a.get("plate")), s.resolve_comp(a.get("movie"))) else {
        out.push(Check::structure("dialogue export", false, "args.plate / args.movie: the exported comp and the comp showing the movie"));
        return out;
    };
    let Some(pc) = s.project.comp(plate) else { return fail("dialogue export", "no such comp") };
    let want = pc.frame_rate.frame_at(pc.duration);
    let got = a.get("frames").and_then(Value::as_i64);
    out.push(Check::structure(
        "dialogue export frames",
        got == Some(want),
        format!(
            "{} frames (expected {want}: {:.3} s × {} fps)",
            got.map_or("no".to_string(), |g| g.to_string()),
            pc.duration.seconds(),
            pc.frame_rate.as_f64()
        ),
    ));
    let max = a.get("maxSpectralDb").and_then(Value::as_f64).unwrap_or(12.0);
    let n = (pc.duration.seconds() * f64::from(RATE)).round().max(0.0) as usize;
    let mix = |c| effectcraft_render::audio::mix_comp(&s.project, s.footage.as_ref(), s.expr.as_deref(), c, effectcraft_time::Tick(0), n, RATE);
    let (want, got) = (mix(plate), mix(movie));
    let channel = |x: &[f32], c: usize| -> Vec<f32> { x.iter().skip(c).step_by(2).copied().collect() };
    let mut worst = 0.0f64;
    for c in 0..2 {
        match compare::spectral_distance(&channel(&want, c), &channel(&got, c), RATE) {
            Ok(d) => worst = worst.max(d),
            Err(e) => {
                out.push(Check::structure("dialogue export audio", false, e));
                return out;
            }
        }
    }
    out.push(Check::structure("dialogue export audio", worst <= max, format!("spectral distance {worst:.2} dB from the mix (<= {max})")));
    out
}

// ---------------------------------------------------------------- GPU tier ()

/// The words of `text` as the round trip compares them: lower case, punctuation dropped (an
/// apostrophe inside a word kept, a hyphen splits), and whole numbers under 100 spelled out the
/// way a script spells them (`11` → `eleven`).
pub fn norm_words(text: &str) -> Vec<String> {
    const ONES: &str = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen";
    const TENS: &str = "- - twenty thirty forty fifty sixty seventy eighty ninety";
    let word = |list: &str, i: usize| list.split(' ').nth(i).unwrap_or_default().to_string();
    let mut out = vec![];
    for raw in text.split(|c: char| c.is_whitespace() || c == '-' || c == '/') {
        // Whisper may write a typographic apostrophe (`don’t`, which the
        // captions crate allows): it is the script's `'`, not a character to drop.
        let w: String = raw
            .chars()
            .map(|c| if matches!(c, '\u{2019}' | '\u{2018}') { '\'' } else { c })
            .filter(|c| c.is_alphanumeric() || *c == '\'')
            .collect::<String>()
            .trim_matches('\'')
            .to_lowercase();
        if w.is_empty() {
            continue;
        }
        match w.parse::<usize>() {
            Ok(n) if n < 20 => out.push(word(ONES, n)),
            Ok(n) if n < 100 => {
                out.push(word(TENS, n / 10));
                if n % 10 != 0 {
                    out.push(word(ONES, n % 10));
                }
            }
            _ => out.push(w),
        }
    }
    out
}

/// The word edits (substitutions, insertions, deletions) that turn `hyp` into `reference`.
pub fn word_edits(reference: &[String], hyp: &[String]) -> usize {
    let mut prev: Vec<usize> = (0..=hyp.len()).collect();
    for (i, r) in reference.iter().enumerate() {
        let mut cur = vec![i + 1; hyp.len() + 1];
        for (j, h) in hyp.iter().enumerate() {
            let sub = prev[j] + usize::from(r != h);
            cur[j + 1] = sub.min(prev[j + 1] + 1).min(cur[j] + 1);
        }
        prev = cur;
    }
    prev[hyp.len()]
}

/// One line of the round trip: its name, the script's words and the caption words heard in it.
#[derive(Clone, Debug, PartialEq)]
pub struct HeardLine {
    pub name: String,
    pub script: Vec<String>,
    pub heard: Vec<String>,
}

/// Why the caption words are not the script's, if they aren't: the word error rate over all
/// `lines` (and `stray` caption words outside every take, counted as insertions) above
/// `max_total`, or one line's above `max_line`. `Ok`: the summary.
pub fn roundtrip_problem(lines: &[HeardLine], stray: &[String], max_total: f64, max_line: f64) -> Result<String, String> {
    let (mut edits, mut words, mut worst) = (stray.len(), 0usize, (0.0f64, String::new()));
    for l in lines {
        let e = word_edits(&l.script, &l.heard);
        let wer = e as f64 / l.script.len().max(1) as f64;
        if wer > max_line {
            return Err(format!("{}: WER {wer:.2} (> {max_line}): heard `{}`, the script says `{}`", l.name, l.heard.join(" "), l.script.join(" ")));
        }
        if wer >= worst.0 {
            worst = (wer, l.name.clone());
        }
        edits += e;
        words += l.script.len();
    }
    let total = edits as f64 / words.max(1) as f64;
    if total > max_total {
        return Err(format!("WER {total:.3} over {words} script words (> {max_total}; {} words outside every take: {stray:?})", stray.len()));
    }
    Ok(format!("WER {total:.3} over {} lines and {words} words (<= {max_total}); worst line {} {:.2} (<= {max_line})", lines.len(), worst.1, worst.0))
}

/// Why the takes' voices are not told apart, if they aren't: `scores[i]` holds take `i`'s speaker
/// and its similarity to each voice's reference (`(voice, score)`); every take must score at least
/// `margin` higher against its own voice than against any other. `Ok`: the smallest margin.
pub fn voices_problem(scores: &[(String, Vec<(String, f64)>)], margin: f64) -> Result<f64, String> {
    let mut least = f64::INFINITY;
    for (i, (own, s)) in scores.iter().enumerate() {
        let Some(mine) = s.iter().find(|(v, _)| v == own).map(|x| x.1) else { return Err(format!("take {i} ({own}): no score against its own voice")) };
        let Some((other, theirs)) = s.iter().filter(|(v, _)| v != own).max_by(|a, b| a.1.total_cmp(&b.1)) else {
            return Err(format!("take {i} ({own}): no other voice to tell it from"));
        };
        if mine - theirs < margin {
            return Err(format!("take {i} ({own}) scores {mine:.3} against its own voice and {theirs:.3} against {other}'s: less than {margin} apart"));
        }
        least = least.min(mine - theirs);
    }
    if scores.is_empty() {
        return Err("no takes".into());
    }
    Ok(least)
}

/// `{"hook": "audio_layers", "args": {comp}}` (a hook step): `{layers: [id…]}`, the comp's layers
/// that play footage with sound, in stacking order. Remove Silence splits the takes it cuts into
/// new layers, so the steps after it can't name them from earlier results.
pub fn audio_layers(cx: &mut StepCtx<'_>) -> Result<Value, String> {
    let s = cx.backend.session().ok_or("not a headless session")?;
    let cid = s.resolve_comp(cx.args.get("comp")).map_err(|e| format!("args.comp: {e}"))?;
    let c = s.project.comp(cid).ok_or("no such comp")?;
    let layers: Vec<u64> = c
        .layers
        .iter()
        .filter(|l| match l.source {
            effectcraft_project::LayerSource::Footage { item } => {
                matches!(s.project.item(item).map(|i| &i.kind), Some(effectcraft_project::ItemKind::Footage(f)) if f.has_audio)
            }
            _ => false,
        })
        .map(|l| l.id.0)
        .collect();
    if layers.is_empty() {
        return Err("the comp has no layer with sound".into());
    }
    Ok(json!({"layers": layers}))
}

/// `{"hook": "music_bed", "args": {path, seconds?, seed?}}` (a hook step): writes
/// a [`crate::media::MusicBed`] WAV to `path` (in the run's `work` folder) and gives `{wav,
/// seconds}`.
pub fn music_bed(cx: &mut StepCtx<'_>) -> Result<Value, String> {
    let path = cx.args.get("path").and_then(Value::as_str).ok_or("args.path: where the WAV goes")?;
    let bed = crate::media::MusicBed::from_params(cx.args)?;
    let audio = compare::Audio { rate: crate::media::VOICE_RATE, channels: 1, samples: bed.samples() };
    compare::write_wav(std::path::Path::new(path), &audio)?;
    Ok(json!({"wav": path, "seconds": bed.seconds}))
}

/// `{"hook": "mix_wavs", "args": {a, b, at?: 0 (s), out}}` (a hook step): WAV `a`
/// with WAV `b` added from `at` seconds on, both at 0 dB (mono, the same rate), written to `out`
/// as long as the longer of them; gives `{wav, seconds}`. `b` at another rate is
/// resampled to `a`'s (a GPU tier take over the 48 kHz bed), [`mix_audio`].
pub fn mix_wavs(cx: &mut StepCtx<'_>) -> Result<Value, String> {
    let get = |k: &str| cx.args.get(k).and_then(Value::as_str).ok_or(format!("args.{k}: a WAV path"));
    let (a, b, out) = (compare::read_wav(std::path::Path::new(&get("a")?))?, compare::read_wav(std::path::Path::new(&get("b")?))?, get("out")?);
    let x = mix_audio(&a, &b, cx.args.get("at").and_then(Value::as_f64).unwrap_or(0.0));
    let seconds = x.samples.len() as f64 / f64::from(x.rate.max(1));
    compare::write_wav(std::path::Path::new(&out), &x)?;
    Ok(json!({"wav": out, "seconds": seconds}))
}

/// [`mix_wavs`]' mix: `a` (mono) with `b` (mono, resampled to `a`'s rate when it
/// has another) added from `at` seconds on.
pub fn mix_audio(a: &compare::Audio, b: &compare::Audio, at: f64) -> compare::Audio {
    let rate = a.rate;
    let b = if b.rate == rate || b.rate == 0 || rate == 0 { compare::mono(b) } else { effectcraft_captions::clean::resample(&compare::mono(b), b.rate, rate) };
    let at = (at.max(0.0) * f64::from(rate)).round() as usize;
    let mut x = compare::mono(a);
    x.resize(x.len().max(at + b.len()), 0.0);
    for (i, v) in b.iter().enumerate() {
        if let Some(o) = x.get_mut(at + i) {
            *o += v;
        }
    }
    compare::Audio { rate, channels: 1, samples: x }
}

/// `{"hook": "voice_isolation", "args": {comp, highPass?: 80 (Hz)}}`: the comp's
/// mix at the preview rate (Voice Isolation's chunks built, Output Voice at 100 %) is exactly the
/// stand-in separator's voice of its dry mix ([`crate::standins::HALF_VOICE`] × the mix with the
/// effect off, then the effect's high-pass): the processed-audio cache, the Source-mode fetch and
/// the live mix carry the separator's output through unchanged.
pub fn voice_isolation(cx: &mut HookCtx<'_>) -> Vec<Check> {
    const NAME: &str = "voice isolation";
    use effectcraft_effects::audio_voice;
    let Some(s) = cx.backend.session() else { return fail(NAME, "not a headless session") };
    let Ok(cid) = s.resolve_comp(cx.args.get("comp")) else { return fail(NAME, "args.comp: the comp with Voice Isolation") };
    let Some(comp) = s.project.comp(cid) else { return fail(NAME, "no such comp") };
    let rate = s.prefs.audio.preview_sample_rate.max(8_000);
    let n = (comp.duration.seconds() * f64::from(rate)).round().max(0.0) as usize;
    let mix = |p: &effectcraft_project::Project| {
        effectcraft_render::audio::mix_comp(p, s.footage.as_ref(), s.expr.as_deref(), cid, effectcraft_time::Tick(0), n, rate)
    };
    let wet = mix(&s.project);
    let (off, found) = isolation_off(&s.project, cid);
    if found == 0 {
        return fail(NAME, "the comp has no Voice Isolation");
    }
    let mut want: Vec<f32> = mix(&off).iter().map(|v| v * crate::standins::HALF_VOICE).collect();
    let hp = cx.args.get("highPass").and_then(Value::as_f64).unwrap_or(audio_voice::HIGH_PASS_HZ);
    audio_voice::post(&mut want, 2, rate, &audio_voice::VoicePost { high_pass_hz: hp, deess: false });
    // The high-pass rings on past the layer's Out point, where the layer is silent.
    let end = comp.layers.iter().map(|l| l.out_point.to_units_floor(i64::from(rate))).max().unwrap_or(0);
    for (i, v) in want.iter_mut().enumerate() {
        if (i / 2) as i64 >= end {
            *v = 0.0;
        }
    }
    let (at, err) = wet.iter().zip(&want).enumerate().map(|(i, (a, b))| (i / 2, (a - b).abs())).fold((0, 0f32), |m, x| if x.1 > m.1 { x } else { m });
    let peak = want.iter().fold(0f32, |m, v| m.max(v.abs()));
    vec![Check::structure(
        NAME,
        wet.len() == want.len() && peak > 1e-3 && err <= 1e-5,
        format!("{found} effect(s), {n} frames at {rate} Hz: the mix is the separator's voice within {err:.2e} (worst at frame {at}; peak {peak:.3})"),
    )]
}

/// `project` with every Voice Isolation of comp `cid` turned off, and how many.
fn isolation_off(project: &effectcraft_project::Project, cid: effectcraft_project::ItemId) -> (effectcraft_project::Project, usize) {
    let mut off = project.clone();
    let mut found = 0;
    if let Some(c) = off.comp_mut(cid) {
        for l in &mut c.layers {
            if let Some(fx) = l.props.sub_mut("effects") {
                for ch in &mut fx.children {
                    if let Some(g) = ch.as_group_mut().filter(|g| g.match_id == effectcraft_effects::audio_voice::ID) {
                        g.enabled = false;
                        found += 1;
                    }
                }
            }
        }
    }
    (off, found)
}

/// The scale-invariant signal-to-distortion ratio of `est` against `reference`
/// (dB; the shorter one padded with silence): `10 log10(|a r|² / |a r − est|²)`, `a` the
/// projection of `est` on `reference`. A silent reference or estimate gives −120.
pub fn si_sdr(est: &[f32], reference: &[f32]) -> f64 {
    let n = est.len().max(reference.len());
    let at = |x: &[f32], i: usize| f64::from(x.get(i).copied().unwrap_or(0.0));
    let (mut er, mut rr) = (0.0f64, 0.0f64);
    for i in 0..n {
        er += at(est, i) * at(reference, i);
        rr += at(reference, i).powi(2);
    }
    if rr <= 1e-20 {
        return -120.0;
    }
    let a = er / rr;
    let (mut target, mut noise) = (0.0f64, 0.0f64);
    for i in 0..n {
        let t = a * at(reference, i);
        target += t * t;
        noise += (t - at(est, i)).powi(2);
    }
    if target <= 1e-20 {
        return -120.0;
    }
    (10.0 * (target / noise.max(1e-20)).log10()).clamp(-120.0, 120.0)
}

/// The GPU isolation verdict on SI-SDR: the isolated voice's against the clean take
/// at least `min_gain` dB over the mix's. `Ok`: the summary.
pub fn sdr_problem(mix_db: f64, voice_db: f64, min_gain: f64) -> Result<String, String> {
    let gain = voice_db - mix_db;
    let s = format!("SI-SDR against the clean take {voice_db:.1} dB, the mix {mix_db:.1} dB ({gain:+.1} dB, needs {min_gain:+.1})");
    if gain.is_finite() && gain >= min_gain { Ok(s) } else { Err(s) }
}

/// [`voice_isolation_real`]'s two SI-SDRs against the clean take, `(the
/// isolated voice's, the mix's)`: `dry` (the mix) and `reference` (the clean take, mono, all three
/// at `rate`) go through `hp` first, in place, as the isolated voice `wet` did in the effect (once
/// more on `wet` would shift its phase away from the reference's: a 4th-order filter's phase
/// reaches well above its corner).
pub fn isolation_sdrs(wet: &[f32], dry: &mut [f32], reference: &mut [f32], rate: u32, hp: &effectcraft_effects::audio_voice::VoicePost) -> (f64, f64) {
    effectcraft_effects::audio_voice::post(dry, 1, rate, hp);
    effectcraft_effects::audio_voice::post(reference, 1, rate, hp);
    (si_sdr(wet, reference), si_sdr(dry, reference))
}

/// The GPU isolation verdict on the speaker: the isolated voice's similarity to the
/// clean take at least the mix's. `Ok`: the summary.
pub fn speaker_problem(mix: f64, voice: f64) -> Result<String, String> {
    let s = format!("speaker similarity to the clean take {voice:.3}, the mix {mix:.3}");
    if voice.is_finite() && voice >= mix { Ok(s) } else { Err(format!("{s}: the isolated voice is less like the speaker")) }
}

/// `{"hook": "voice_isolation_real",
/// "args": {comp, clean (WAV), minGain?: 6 (dB), highPass?: 80 (Hz)}}`: the comp's mix at the
/// preview rate with its Voice Isolation (the real separator, its chunks built) and without,
/// downmixed and resampled to the clean take's rate; the mix and the clean take go through the
/// effect's Voice High-Pass, as the isolated voice did (so the gain is the separation's, and the
/// hum of speaker A's takes doesn't count against it). The isolated voice's SI-SDR against the clean take is at least
/// `minGain` dB over the mix's, and its ECAPA `similarity` to the clean take (the ML worker, as
/// [`voices`]) at least the mix's ([`sdr_problem`], [`speaker_problem`]). Writes `isolation-mix.wav` and
/// `isolation-voice.wav` to the checkpoint's folder (not reference files).
pub fn voice_isolation_real(cx: &mut HookCtx<'_>) -> Vec<Check> {
    use effectcraft_effects::audio_voice;
    use effectcraft_ml_protocol::{AudioRef, Command, SimilarityParams, SimilarityReply};
    const NAME: &str = "voice isolation (real)";
    let Some(clean_path) = cx.args.get("clean").and_then(Value::as_str) else { return fail(NAME, "args.clean: the clean take's WAV") };
    let clean = match compare::read_wav(std::path::Path::new(clean_path)) {
        Ok(a) => a,
        Err(e) => return fail(NAME, format!("args.clean: {e}")),
    };
    let min_gain = cx.args.get("minGain").and_then(Value::as_f64).unwrap_or(6.0);
    let hp = audio_voice::VoicePost { high_pass_hz: cx.args.get("highPass").and_then(Value::as_f64).unwrap_or(audio_voice::HIGH_PASS_HZ), deess: false };
    let (wet, dry) = {
        let Some(s) = cx.backend.session() else { return fail(NAME, "not a headless session") };
        let Ok(cid) = s.resolve_comp(cx.args.get("comp")) else { return fail(NAME, "args.comp: the comp with Voice Isolation") };
        let Some(comp) = s.project.comp(cid) else { return fail(NAME, "no such comp") };
        let rate = s.prefs.audio.preview_sample_rate.max(8_000);
        let n = (comp.duration.seconds() * f64::from(rate)).round().max(0.0) as usize;
        let mix = |p: &effectcraft_project::Project| {
            let st = effectcraft_render::audio::mix_comp(p, s.footage.as_ref(), s.expr.as_deref(), cid, effectcraft_time::Tick(0), n, rate);
            let mono = compare::mono(&compare::Audio { rate, channels: 2, samples: st });
            effectcraft_captions::clean::resample(&mono, rate, clean.rate)
        };
        let (off, found) = isolation_off(&s.project, cid);
        if found == 0 {
            return fail(NAME, "the comp has no Voice Isolation");
        }
        (mix(&s.project), mix(&off))
    };
    let (mut dry, mut reference) = (dry, compare::mono(&clean));
    let (voice_db, mix_db) = isolation_sdrs(&wet, &mut dry, &mut reference, clean.rate, &hp);
    let mut checks = vec![];
    let sdr = sdr_problem(mix_db, voice_db, min_gain);
    checks.push(Check::structure(format!("{NAME}: SI-SDR"), sdr.is_ok(), sdr.unwrap_or_else(|e| e)));
    let (mix_wav, voice_wav) = (cx.dir.join("isolation-mix.wav"), cx.dir.join("isolation-voice.wav"));
    for (path, x) in [(&mix_wav, &dry), (&voice_wav, &wet)] {
        if let Err(e) = compare::write_wav(path, &compare::Audio { rate: clean.rate, channels: 1, samples: x.iter().map(|v| v.clamp(-1.0, 1.0)).collect() }) {
            checks.extend(fail(&format!("{NAME}: speaker"), format!("{}: {e}", path.display())));
            return checks;
        }
    }
    let host = effectcraft_aibridge::worker::MlHost::ensure_installed(effectcraft_host::config_dir().as_deref());
    let path_of = |p: &std::path::Path| AudioRef::Path(p.to_string_lossy().into());
    let cmd = Command::Similarity(SimilarityParams { reference: AudioRef::Path(clean_path.to_string()), inputs: vec![path_of(&mix_wav), path_of(&voice_wav)] });
    let speaker = match host.call_as::<SimilarityReply>(&cmd, std::time::Duration::from_secs(300)) {
        Ok(r) => match r.scores.as_slice() {
            [m, v] => speaker_problem(f64::from(*m), f64::from(*v)),
            s => Err(format!("similarity gave {} scores for 2 inputs", s.len())),
        },
        Err(e) => Err(format!("similarity against the clean take: {e}")),
    };
    checks.push(Check::structure(format!("{NAME}: speaker"), speaker.is_ok(), speaker.unwrap_or_else(|e| e)));
    checks
}

/// `{"hook": "reader_takes", "args": {dir, words?: 6, gap?: 0.4}}` (a hook step): the
/// two real readers of the ML worker's test data (`speech_a.wav`, `speech_b.wav`) copied into `dir`
/// as `reader-a.wav` and `reader-b.wav`, with a scripted transcript for each: turns of `words`
/// words, 0.52 s apiece, `gap` seconds apart, as many as the take holds (the words are not what the
/// readers say: the voices are real, the text is only a clock). Gives `{a, b, scriptA, scriptB}`
/// (scripts as `$take.script`).
pub fn reader_takes(cx: &mut StepCtx<'_>) -> Result<Value, String> {
    use crate::media::{Script, ScriptWord};
    let dir = cx.args.get("dir").and_then(Value::as_str).ok_or("args.dir: where the copies go")?;
    let n = cx.args.get("words").and_then(Value::as_u64).unwrap_or(6).clamp(2, 40) as usize;
    let gap = cx.args.get("gap").and_then(Value::as_f64).unwrap_or(0.4);
    let src = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("ml").join("testdata");
    let mut out = serde_json::Map::new();
    for (key, script_key, file) in [("a", "scriptA", "speech_a.wav"), ("b", "scriptB", "speech_b.wav")] {
        let from = src.join(file);
        let to = std::path::Path::new(dir).join(format!("reader-{key}.wav"));
        std::fs::create_dir_all(dir).map_err(|e| format!("{dir}: {e}"))?;
        std::fs::copy(&from, &to).map_err(|e| format!("{}: {e}", from.display()))?;
        let audio = compare::read_wav(&to)?;
        let seconds = audio.samples.len() as f64 / f64::from(audio.rate.max(1)) / f64::from(audio.channels.max(1));
        let (len, mut words, mut pauses) = (n as f64 * 0.52, vec![], vec![]);
        let mut at = 0.0;
        while at + len <= seconds {
            for i in 0..n {
                let text = if i + 1 == n { "words." } else { "words" };
                words.push(ScriptWord { text: text.into(), start: at + i as f64 * 0.52, end: at + (i + 1) as f64 * 0.52 - 0.04 });
            }
            pauses.push((at + len, at + len + gap));
            at += len + gap;
        }
        if words.is_empty() {
            return Err(format!("{file} is {seconds:.1} s: shorter than one turn"));
        }
        out.insert(key.into(), json!(to.display().to_string().replace(std::path::MAIN_SEPARATOR, "/")));
        out.insert(script_key.into(), Script { words, pauses, seconds }.to_json());
    }
    Ok(Value::Object(out))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::media::SynthVoice;

    fn take(speaker: &str, text: &str, time: f64) -> Take {
        Take { speaker: speaker.into(), time, script: SynthVoice::from_params(&json!({"speaker": speaker, "text": text, "pauses": [0.8]})).unwrap().script() }
    }

    fn scene() -> Vec<Take> {
        vec![take("A", "hello there / how are you", 0.5), take("B", "fine thanks / and you", 4.0)]
    }

    /// The open frames a perfect mouth of `speaker` shows: open inside its words.
    fn perfect(takes: &[Take], speaker: &str, fps: f64, n: usize) -> Vec<bool> {
        let words: Vec<(String, f64, f64)> = takes.iter().filter(|t| t.speaker == speaker).flat_map(Take::words).collect();
        (0..n).map(|f| words.iter().any(|(_, a, b)| (f as f64 / fps) >= *a && (f as f64 / fps) < *b)).collect()
    }

    #[test]
    fn a_mouth_that_opens_for_the_other_speaker_fails_naming_it_and_the_time() {
        let takes = scene();
        let (fps, n) = (30.0, 240);
        let a = perfect(&takes, "A", fps, n);
        assert_eq!(mouth_problem(&MouthTrack { name: "Mouth A", speaker: "A", open: &a }, &takes, fps, 2.0, 0.25), None);
        // Swapped speakers (the plan's "break it on purpose"): A's mouth follows B's words.
        let b = perfect(&takes, "B", fps, n);
        let p = mouth_problem(&MouthTrack { name: "Mouth A", speaker: "A", open: &b }, &takes, fps, 2.0, 0.25).unwrap();
        assert!(p.contains("Mouth A") && p.contains("during B's line") && p.contains(" s (frame "), "{p}");
        // A mouth that never opens fails on its first word.
        let closed = vec![false; n];
        let p = mouth_problem(&MouthTrack { name: "Mouth A", speaker: "A", open: &closed }, &takes, fps, 2.0, 0.25).unwrap();
        assert!(p.contains("stays closed through `hello`"), "{p}");
        // Two frames of lag are forgiven, three are not.
        let late = |k: usize| -> Vec<bool> { (0..n).map(|f| f >= k && a[f - k]).collect() };
        assert_eq!(mouth_problem(&MouthTrack { name: "M", speaker: "A", open: &late(2) }, &takes, fps, 2.0, 0.25), None);
        assert!(mouth_problem(&MouthTrack { name: "M", speaker: "A", open: &late(3) }, &takes, fps, 2.0, 0.25).is_some());
        // Per take: a mouth that skips one word of a take passes, one that stays
        // shut through a whole take fails naming it, and opening for the other voice still fails.
        let words = takes[0].words();
        let skip_first: Vec<bool> = (0..n).map(|f| a[f] && (f as f64 / fps) > words[0].2).collect();
        let m = MouthTrack { name: "M", speaker: "A", open: &skip_first };
        assert!(mouth_problem(&m, &takes, fps, 2.0, 0.25).is_some());
        assert_eq!(mouth_problem_each(&m, &takes, fps, 2.0, 0.25, true), None);
        let p = mouth_problem_each(&MouthTrack { name: "M", speaker: "A", open: &closed }, &takes, fps, 2.0, 0.25, true).unwrap();
        assert!(p.contains("stays closed through the take at 0.500 s"), "{p}");
        assert!(mouth_problem_each(&MouthTrack { name: "M", speaker: "A", open: &b }, &takes, fps, 2.0, 0.25, true).unwrap().contains("during B's line"));
    }

    #[test]
    fn cuts_must_sit_in_pauses_and_spare_the_words() {
        let takes = scene();
        let pause = takes[1].pauses()[0];
        let inside = (pause.0 + 0.15, pause.1 - 0.1);
        assert_eq!(cut_problem(&[inside], &takes, 0.05), None);
        // Into the next word: shortened.
        let p = cut_problem(&[(inside.0, pause.1 + 0.2)], &takes, 0.05).unwrap();
        assert!(p.contains("no scripted pause"), "{p}");
        let word = takes[0].words()[1].clone();
        let p = cut_problem(&[(word.1 + 0.02, word.2 - 0.02)], &takes, 0.05).unwrap();
        assert!(p.contains("no scripted pause"), "{p}");
        // A pause edge within the tolerance is fine.
        assert_eq!(cut_problem(&[(pause.0 - 0.04, pause.1 + 0.04)], &takes, 0.05), None);
    }

    #[test]
    fn takes_parse_and_merge() {
        let t = take("A", "a b / c", 1.0);
        let parsed = takes(&json!({"takes": [{"speaker": "A", "time": 1.0, "script": t.script.to_json()}]})).unwrap();
        assert_eq!(parsed, vec![t.clone()]);
        assert!(takes(&json!({"takes": []})).is_err());
        assert!(takes(&json!({"takes": [{"speaker": "A", "script": t.script.to_json()}]})).is_err());
        assert_eq!(merge_spans(vec![(2.0, 3.0), (0.0, 1.0), (1.1, 1.5)], 0.25), vec![(0.0, 1.5), (2.0, 3.0)]);
        let line = t.line().unwrap();
        assert!(line.0 > 1.0 && line.1 < 1.0 + t.script.seconds);
    }
    /// The round trip passes the script read back (case, punctuation and numbers
    /// aside) and fails a dropped word or a word heard in the wrong line, naming the line.
    #[test]
    fn the_roundtrip_fails_a_dropped_word_and_names_the_line() {
        assert_eq!(norm_words("It was 11 dollars, 42 cents."), ["it", "was", "eleven", "dollars", "forty", "two", "cents"]);
        assert_eq!(norm_words("Don't - stop / 'now'"), ["don't", "stop", "now"]);
        // A typographic apostrophe is the script's one.
        assert_eq!(norm_words("Don\u{2019}t stop, \u{2018}now\u{2019}"), ["don't", "stop", "now"]);
        assert_eq!(word_edits(&norm_words("I don't know"), &norm_words("I don\u{2019}t know.")), 0);
        let w = |s: &str| norm_words(s);
        assert_eq!(word_edits(&w("a b c d"), &w("a x c")), 2);
        let line = |name: &str, script: &str, heard: &str| HeardLine { name: name.into(), script: w(script), heard: w(heard) };
        let good =
            [line("A's line", "hello there how are you", "Hello there. How are you?"), line("B's line", "fine thanks and you", "Fine, thanks. And you?")];
        assert!(roundtrip_problem(&good, &[], 0.10, 0.25).unwrap().starts_with("WER 0.000"));
        // A dropped word: one line at 0.2 passes the line limit, the whole fails 0.10 at 9 words.
        let dropped = [line("A's line", "hello there how are you", "hello there how you"), line("B's line", "fine thanks and you", "fine thanks and you")];
        let e = roundtrip_problem(&dropped, &[], 0.10, 0.25).unwrap_err();
        assert!(e.starts_with("WER 0.111 over 9"), "{e}");
        // Two dropped words in one line: that line is named.
        let two = [line("A's line", "hello there how are you", "hello there you"), good[1].clone()];
        let e = roundtrip_problem(&two, &[], 0.5, 0.25).unwrap_err();
        assert!(e.starts_with("A's line: WER 0.40"), "{e}");
        // Words outside every take count against the whole.
        assert!(roundtrip_problem(&good, &["music".into(), "la".into()], 0.10, 0.25).is_err());
    }

    /// The voices check passes two distinct voices and fails a swapped speaker
    /// (take 2 is B's voice filed as A), naming the take and the scores.
    #[test]
    fn the_voices_check_fails_a_swapped_speaker() {
        let row = |own: &str, a: f64, b: f64| (own.to_string(), vec![("A".to_string(), a), ("B".to_string(), b)]);
        let good = [row("A", 1.0, 0.2), row("B", 0.25, 1.0), row("A", 0.8, 0.3), row("B", 0.2, 0.75)];
        let least = voices_problem(&good, 0.10).unwrap();
        assert!((least - 0.5).abs() < 1e-9, "{least}");
        let swapped = [row("A", 1.0, 0.2), row("B", 0.25, 1.0), row("A", 0.3, 0.8), row("B", 0.2, 0.75)];
        let e = voices_problem(&swapped, 0.10).unwrap_err();
        assert!(e.starts_with("take 2 (A) scores 0.300 against its own voice and 0.800 against B's"), "{e}");
        assert!(voices_problem(&[row("A", 0.9, 0.85)], 0.10).is_err(), "too close");
        assert!(voices_problem(&[], 0.10).is_err());
        assert!(voices_problem(&[("A".to_string(), vec![("A".to_string(), 1.0)])], 0.10).unwrap_err().contains("no other voice"));
    }

    /// The GPU isolation hook's numbers on fixtures: a voice, the same voice under
    /// noise, the noise alone. SI-SDR orders them, ignores the level, and the +6 dB rule passes a
    /// real cleanup and fails the stand-in's "half of the mix" (no gain); the speaker rule passes a
    /// tie and fails a drop.
    #[test]
    fn the_isolation_numbers_order_voice_mix_and_noise() {
        let voice = SynthVoice::from_params(&json!({"speaker": "A", "text": "hello there / how are you", "pauses": [0.6]})).unwrap().samples();
        let mut seed = 0x2320u32;
        let noise: Vec<f32> = (0..voice.len())
            .map(|_| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (f64::from(seed >> 8) / f64::from(1u32 << 24) - 0.5) as f32 * 0.4
            })
            .collect();
        let mix: Vec<f32> = voice.iter().zip(&noise).map(|(v, n)| v + n).collect();
        let cleaned: Vec<f32> = voice.iter().zip(&noise).map(|(v, n)| v + 0.1 * n).collect();
        let (clean_db, mix_db, cleaned_db, noise_db) = (si_sdr(&voice, &voice), si_sdr(&mix, &voice), si_sdr(&cleaned, &voice), si_sdr(&noise, &voice));
        assert!(clean_db > 100.0, "{clean_db}");
        assert!(cleaned_db > mix_db + 15.0 && mix_db > noise_db + 10.0 && noise_db < -10.0, "{cleaned_db} {mix_db} {noise_db}");
        let half: Vec<f32> = mix.iter().map(|v| v * 0.5).collect();
        assert!((si_sdr(&half, &voice) - mix_db).abs() < 1e-6, "level-invariant");
        // The shorter one is padded with silence: a tail of noise past the take counts.
        let mut long = cleaned.clone();
        long.extend(noise.iter().take(voice.len() / 2));
        assert!(si_sdr(&long, &voice) < cleaned_db);
        assert_eq!(si_sdr(&voice, &[]), -120.0);
        assert!(sdr_problem(mix_db, cleaned_db, 6.0).unwrap().contains("needs +6.0"));
        let e = sdr_problem(mix_db, si_sdr(&half, &voice), 6.0).unwrap_err();
        assert!(e.contains("(+0.0 dB, needs +6.0)"), "{e}");
        assert!(sdr_problem(mix_db, mix_db + 5.9, 6.0).is_err() && sdr_problem(mix_db, f64::NAN, 6.0).is_err());
        assert!(speaker_problem(0.61, 0.61).is_ok() && speaker_problem(0.4, 0.7).is_ok());
        assert!(speaker_problem(0.7, 0.4).unwrap_err().contains("less like the speaker"));
        assert!(speaker_problem(0.4, f64::NAN).is_err());
    }

    /// The hook's SI-SDR pair on a hummed voice under noise
    /// ([`isolation_sdrs`]): a separation that passes the mix through (with or without the effect's
    /// high-pass) or gives silence fails the +6 dB rule; one that removes the noise passes, and the
    /// hum the high-pass took off the isolated voice doesn't count against it.
    #[test]
    fn a_pass_through_isolation_fails_the_sdr_rule() {
        let rate = 48_000;
        let take = SynthVoice::from_params(&json!({"speaker": "A", "text": "hello there / how are you", "pauses": [0.6], "hum": true})).unwrap().samples();
        let mut seed = 0x2321u32;
        let noise: Vec<f32> = (0..take.len())
            .map(|_| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (f64::from(seed >> 8) / f64::from(1u32 << 24) - 0.5) as f32 * 0.4
            })
            .collect();
        let mix: Vec<f32> = take.iter().zip(&noise).map(|(v, n)| v + n).collect();
        let hp = effectcraft_effects::audio_voice::VoicePost { high_pass_hz: effectcraft_effects::audio_voice::HIGH_PASS_HZ, deess: false };
        let filtered = |x: &[f32]| {
            let mut x = x.to_vec();
            effectcraft_effects::audio_voice::post(&mut x, 1, rate, &hp);
            x
        };
        let sdrs = |wet: &[f32]| isolation_sdrs(wet, &mut mix.clone(), &mut take.clone(), rate, &hp);
        for (what, wet) in [("the mix through the high-pass", filtered(&mix)), ("the mix untouched", mix.clone()), ("silence", vec![0.0; mix.len()])] {
            let (voice, m) = sdrs(&wet);
            assert!(sdr_problem(m, voice, 6.0).is_err(), "{what}: {voice:.1} vs {m:.1}");
        }
        let (voice, m) = sdrs(&filtered(&take));
        assert!(voice > 60.0, "the hum the high-pass took off doesn't count: {voice:.1}");
        assert!(sdr_problem(m, voice, 6.0).is_ok(), "{voice:.1} vs {m:.1}");
        let cleaned: Vec<f32> = take.iter().zip(&noise).map(|(v, n)| v + 0.1 * n).collect();
        let (voice, m) = sdrs(&filtered(&cleaned));
        assert!(sdr_problem(m, voice, 6.0).is_ok(), "a 20 dB cleanup: {voice:.1} vs {m:.1}");
    }

    /// `mix_wavs` takes a bed at another rate: resampled to the take's, placed at
    /// `at`, its level kept.
    #[test]
    fn the_mix_resamples_the_bed_to_the_takes_rate() {
        let tone = |rate: u32, secs: f64, hz: f64| -> Vec<f32> {
            (0..(secs * f64::from(rate)) as usize).map(|i| (0.5 * (std::f64::consts::TAU * hz * i as f64 / f64::from(rate)).sin()) as f32).collect()
        };
        let a = compare::Audio { rate: 24_000, channels: 1, samples: vec![0.0; 24_000] };
        let b = compare::Audio { rate: 48_000, channels: 2, samples: tone(48_000, 0.5, 440.0).iter().flat_map(|v| [*v, *v]).collect() };
        let m = mix_audio(&a, &b, 0.75);
        assert_eq!((m.rate, m.channels), (24_000, 1));
        assert_eq!(m.samples.len(), 18_000 + 12_000, "the bed's 0.5 s at 24 kHz from 0.75 s");
        assert!(m.samples[..18_000].iter().all(|v| *v == 0.0));
        let want = tone(24_000, 0.5, 440.0);
        let mid = &m.samples[18_000 + 1_000..18_000 + 11_000];
        assert!(si_sdr(mid, &want[1_000..11_000]) > 40.0, "the tone survives the resampling");
        // The same rate: added sample for sample.
        let same = mix_audio(
            &compare::Audio { rate: 48_000, channels: 1, samples: vec![0.25; 4] },
            &compare::Audio { rate: 48_000, channels: 1, samples: vec![0.5; 2] },
            0.0,
        );
        assert_eq!(same.samples, vec![0.75, 0.75, 0.25, 0.25]);
    }

    /// A word on the bed is found (more than the slack inside it), words that only
    /// touch its edges aren't; the caption info's words are read with their ends.
    #[test]
    fn words_over_the_music_bed() {
        let info = json!({"tracks": [{"blocks": [
            {"words": [{"text": "hello", "start": 1.0, "end": 1.4}, {"text": "there", "start": 3.98, "end": 4.03}]},
            {"words": [{"text": "la", "start": 6.0, "end": 6.3}]},
            {"words": [{"text": "fine", "start": 9.97, "end": 10.4}]}
        ]}]});
        let words = caption_words(&info);
        assert_eq!(words.len(), 4);
        let over = words_over(&words, (4.0, 10.0), 0.05);
        assert_eq!(over, vec![("la".to_string(), 6.0, 6.3)]);
        assert!(words_over(&words, (4.5, 5.5), 0.05).is_empty());
        // A music bed with the bed's audio generated: chords and noise, no silence.
        let bed = crate::media::MusicBed::from_params(&json!({"seconds": 2})).unwrap();
        let x = bed.samples();
        assert_eq!(x.len(), 2 * crate::media::VOICE_RATE as usize);
        let rms = |a: &[f32]| (a.iter().map(|v| v * v).sum::<f32>() / a.len().max(1) as f32).sqrt();
        assert!(x.chunks(4800).all(|c| rms(c) > 0.02), "the bed never goes quiet");
        assert!(x.iter().all(|v| v.abs() <= 1.0));
        assert!(crate::media::MusicBed::from_params(&json!({"seconds": 100})).is_err());
    }
}
