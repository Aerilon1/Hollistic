//! A known script as captions (`captions.script`, a `.txt` `captions.import`):
//! its lines ([`lines`], one caption each), spread evenly over a span when nothing times them
//! ([`spread`]), or placed by the forced aligner's word times over the whole span at once
//! ([`place`]): a line the aligner couldn't find keeps its place in the order, between its
//! neighbours, and is marked.

use effectcraft_time::Tick;

use crate::export::Cue;

/// The captions of a pasted or `.txt` script: one per line, trimmed, inner whitespace collapsed;
/// blank lines and lines without a letter or digit (`---`, `...`) are dropped.
pub fn lines(text: &str) -> Vec<String> {
    text.trim_start_matches('\u{feff}')
        .lines()
        .map(|l| l.split_whitespace().collect::<Vec<_>>().join(" "))
        .filter(|l| l.chars().any(char::is_alphanumeric))
        .collect()
}

/// The words of `lines`, in order (what the aligner is asked to place).
pub fn words(lines: &[String]) -> Vec<String> {
    lines.iter().flat_map(|l| l.split_whitespace().map(str::to_string)).collect()
}

/// `lines` spread over `start..end` one after the other, each as long as its share of the
/// characters (a span too short for them gets a second per line).
pub fn spread(lines: &[String], start: Tick, end: Tick) -> Vec<Cue> {
    let weight = |l: &String| l.chars().count().max(1) as i64;
    let total: i64 = lines.iter().map(weight).sum::<i64>().max(1);
    let end = end.max(start + Tick::from_seconds_f64(lines.len() as f64));
    let span = (end - start).0;
    let mut acc = 0i64;
    lines
        .iter()
        .map(|l| {
            let a = start + Tick((i128::from(span) * i128::from(acc) / i128::from(total)) as i64);
            acc += weight(l);
            let b = start + Tick((i128::from(span) * i128::from(acc) / i128::from(total)) as i64);
            Cue { start: a, end: b.max(a + Tick(1)), text: l.clone(), times: vec![] }
        })
        .collect()
}

/// One line as the aligner placed it: (start, end, confidence) of each word, in seconds from the
/// start of the audio aligned.
#[derive(Clone, Debug, PartialEq)]
pub struct Line {
    pub words: Vec<(f64, f64, f32)>,
    /// The aligner found at least one of its words. A line it didn't is spread between its
    /// neighbours with confidence 0 (the Transcript marks it uncertain).
    pub placed: bool,
}

/// The confidence of a word the aligner left out of a line it placed (spread between its
/// neighbours, as a single cue's alignment does).
pub const GUESSED: f32 = 0.5;

/// `lines` placed by the aligner's answer `got` (one entry per word of [`words`], `None` where it
/// couldn't place one) over `secs` seconds of audio. Words it left out share the stretch between
/// their placed neighbours evenly; times only go forward and stay inside the audio. `None` when
/// the answer doesn't fit the words or places none of them.
pub fn place(lines: &[String], got: &[Option<(f64, f64, f32)>], secs: f64) -> Option<Vec<Line>> {
    let counts: Vec<usize> = lines.iter().map(|l| l.split_whitespace().count()).collect();
    let n: usize = counts.iter().sum();
    if got.len() != n || n == 0 {
        return None;
    }
    let found: Vec<Option<(f64, f64, f32)>> = got.iter().map(|g| g.filter(|(x, y, c)| x.is_finite() && y.is_finite() && y >= x && c.is_finite())).collect();
    if found.iter().all(Option::is_none) {
        return None;
    }
    let mut known = found.clone();
    let mut i = 0;
    while i < n {
        if known[i].is_some() {
            i += 1;
            continue;
        }
        let j = (i..n).find(|k| known[*k].is_some()).unwrap_or(n);
        let from = if i == 0 { 0.0 } else { known[i - 1].map_or(0.0, |k| k.1) };
        let to = if j == n { secs } else { known[j].map_or(secs, |k| k.0) }.max(from);
        for (k, slot) in known.iter_mut().enumerate().take(j).skip(i) {
            let at = |m: usize| from + (to - from) * m as f64 / (j - i) as f64;
            *slot = Some((at(k - i), at(k - i + 1), GUESSED));
        }
        i = j;
    }
    let mut last = 0.0f64;
    let mut times = Vec::with_capacity(n);
    for (x, y, c) in known.into_iter().flatten() {
        let x = x.clamp(last, secs.max(last));
        times.push((x, y.clamp(x, secs.max(x)), c.clamp(0.0, 1.0)));
        last = x;
    }
    let mut out = Vec::with_capacity(lines.len());
    let mut at = 0;
    for c in counts {
        let placed = found[at..at + c].iter().any(Option::is_some);
        let words = times[at..at + c].iter().map(|&(x, y, conf)| (x, y, if placed { conf } else { 0.0 })).collect();
        out.push(Line { words, placed });
        at += c;
    }
    Some(out)
}

/// The trellis one aligner request may need (frames × states), well under
/// the worker's cap (`effectcraft-ml` `ctc::MAX_CELLS`, 400 M), with room for numbers spelled out.
pub const PASS_CELLS: f64 = 1.5e8;
/// The aligner's frames per second of audio (one every 20 ms).
pub const FRAMES_PER_SECOND: f64 = 50.0;
/// The letters a windowed request takes at most (about a minute of speech; one line always fits).
pub const CHUNK_LETTERS: usize = 1_000;
/// How far before the last placed word the next window starts (seconds).
const OVERLAP: f64 = 0.25;

/// The letters and digits of `text` (what the aligner places, about).
pub fn letters(text: &str) -> usize {
    text.chars().filter(|c| c.is_alphanumeric()).count()
}

/// The trellis an aligner request over `secs` seconds and `letters` letters needs, about
/// (half again for numbers spelled out).
pub fn cells(secs: f64, letters: usize) -> f64 {
    secs * FRAMES_PER_SECOND * (3.0 * letters as f64 + 1.0)
}

/// The aligner's answer for every word of `lines` over `secs` seconds of
/// audio, in seconds from its start. `align(from, to, words)` aligns `words` against the audio
/// from `from` to `to` and answers in seconds from `from`. A script that fits one request
/// ([`PASS_CELLS`]) is one request over the whole audio; a longer one (an interview, a long talk)
/// goes in windows: [`CHUNK_LETTERS`] of lines against their share of the audio still to place,
/// with room either way. A window's last line is aligned again at the start of the next (the
/// aligner squeezes what runs past its window's speech), which starts just before the last
/// word it kept. Errors are `align`'s; an answer that doesn't fit its words is one too.
pub fn align_windowed(
    lines: &[String],
    secs: f64,
    align: &mut dyn FnMut(f64, f64, &[String]) -> Result<Vec<Option<(f64, f64, f32)>>, String>,
) -> Result<Vec<Option<(f64, f64, f32)>>, String> {
    let all = words(lines);
    let size: Vec<usize> = lines.iter().map(|l| letters(l).max(1)).collect();
    let total: usize = size.iter().sum();
    if cells(secs, total) <= PASS_CELLS {
        return align(0.0, secs, &all);
    }
    // Where each line's words start in `all`.
    let mut first = Vec::with_capacity(lines.len() + 1);
    first.push(0usize);
    for l in lines {
        first.push(first.last().copied().unwrap_or(0) + l.split_whitespace().count());
    }
    let mut out: Vec<Option<(f64, f64, f32)>> = vec![None; all.len()];
    let (mut line, mut t0) = (0usize, 0.0f64);
    while line < lines.len() && t0 < secs {
        let rest: usize = size[line..].iter().sum();
        let mut end = line;
        let mut chunk = 0;
        while end < lines.len() && (end == line || chunk + size[end] <= CHUNK_LETTERS) {
            chunk += size[end];
            end += 1;
        }
        let last = end == lines.len();
        let left = secs - t0;
        let share = left * chunk as f64 / rest.max(1) as f64;
        let room = PASS_CELLS / (FRAMES_PER_SECOND * (3.0 * chunk as f64 + 1.0));
        let want = if last { left } else { 2.0 * share + 30.0 };
        let t1 = (t0 + want.min(room)).min(secs);
        let (w0, w1) = (first[line], first[end]);
        let got = align(t0, t1, &all[w0..w1])?;
        if got.len() != w1 - w0 {
            return Err(format!("the aligner answered {} words for {}", got.len(), w1 - w0));
        }
        // A window's last line is aligned again with the next window (unless it is the only one).
        let keep = if last || end - line == 1 { end } else { end - 1 };
        let mut reached = None;
        for (k, g) in got.iter().take(first[keep] - w0).enumerate() {
            let g = g.filter(|(x, y, c)| x.is_finite() && y.is_finite() && c.is_finite()).map(|(x, y, c)| (t0 + x, t0 + y, c));
            if let Some((_, y, _)) = g {
                reached = Some(reached.map_or(y, |r: f64| r.max(y)));
            }
            out[w0 + k] = g;
        }
        let kept: usize = size[line..keep].iter().sum();
        t0 = match reached {
            Some(y) => (y - OVERLAP).max(t0 + 1e-3),
            None => t0 + share * kept as f64 / chunk.max(1) as f64,
        };
        line = keep;
    }
    Ok(out)
}

/// How `captions.script` starts its refusal to replace a clip's transcript
/// without `replace: true` (the Auto Captions popover asks the user and sends it again).
pub const REPLACES: &str = "the script's words replace the clip's transcript under it";

/// The mix words typed by hand (inside one of `added`, the spans Add Caption Here
/// typed) that start at or after `from`, with the spans that still hold one (each starting at
/// `from` at the earliest): what a caption import whose own words reach `from` keeps of the mix.
pub fn kept_typed(
    mix: &[effectcraft_project::captions::Word],
    added: &[(Tick, Tick)],
    from: Tick,
) -> (Vec<effectcraft_project::captions::Word>, Vec<(Tick, Tick)>) {
    let inside = |w: &effectcraft_project::captions::Word, (a, b): (Tick, Tick)| w.start >= a && w.end <= b;
    let words: Vec<_> = mix.iter().filter(|w| w.start >= from && added.iter().any(|s| inside(w, *s))).cloned().collect();
    let mut spans: Vec<(Tick, Tick)> = added.iter().filter(|s| words.iter().any(|w| inside(w, **s))).map(|&(a, b)| (a.max(from), b)).collect();
    spans.sort();
    spans.dedup();
    (words, spans)
}
