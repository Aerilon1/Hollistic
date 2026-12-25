//! Cut / Keep only from the Transcript: the selected words of a caption track →
//! the clips that play them and the comp ranges `edit.applyCuts`' engine cuts.
//!
//! The words are named as the Transcript tab names them for `captions.applyTheme`: spans of
//! (source, first word's media start, last word's media start). They are looked up in the track's
//! comp-time word streams ([`effectcraft_captions::stream::streams`]), which say which clip plays
//! each word and when, so a split clip, a trimmed one or a clip moved on the timeline needs no
//! bookkeeping. **Cut** is the words' comp time, from the first word's start to the last word's
//! end, per clip playing them, reaching into the pauses either side up to their middle ([`PAD`]
//! at most); **Keep only** is the rest of those clips' spans.

use std::collections::HashMap;

use effectcraft_captions::stream::{nested_clips, streams};
use effectcraft_project::captions::{CaptionTrack, SourceKey};
use effectcraft_project::{Comp, LayerId, Project};
use effectcraft_time::Tick;

/// What a text cut cuts: the clips (comp layers) and the comp ranges, by start, merged.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct WordCut {
    pub targets: Vec<LayerId>,
    pub ranges: Vec<(Tick, Tick)>,
    /// The words found.
    pub words: usize,
}

/// Media times are matched this closely (a seconds value read back through JSON).
const SLACK: Tick = Tick(254_016_000); // 1 ms
/// How far a cut reaches into the pause before and after the words at most.
pub const PAD: Tick = Tick(63_504_000_000); // 0.25 s

/// A picked word's comp span, reaching into the pauses around it.
struct Padded {
    start: Tick,
    end: Tick,
    clip: LayerId,
    /// The word's own comp span.
    word: (Tick, Tick),
}

/// A cut word's span to whole frames. The cut engine shrinks a range to whole frames
/// (never cutting into what is kept); when the pause beside a word is under a frame (words that
/// touch, as fast speech is often transcribed), that kept a sliver of the cut word, and the
/// cut-word rule kept such a word on the captions. Then that edge goes out to the frame instead,
/// into the neighbour's edge by under a frame (never its middle).
fn cut_frames(comp: &Comp, w: &mut Padded) {
    let fr = comp.frame_rate;
    let up = |t: Tick| {
        let s = fr.snap(t);
        if s == t { s } else { fr.tick_of(fr.frame_at(t).saturating_add(1)) }
    };
    let (a, b) = (up(w.start), fr.snap(w.end));
    w.start = if a <= w.word.0 { a } else { fr.snap(w.start) };
    w.end = if b >= w.word.1 { b } else { up(w.end) };
}

fn merge(mut v: Vec<(Tick, Tick)>) -> Vec<(Tick, Tick)> {
    v.retain(|(a, b)| b > a);
    v.sort();
    let mut out: Vec<(Tick, Tick)> = vec![];
    for (a, b) in v {
        match out.last_mut() {
            Some(l) if a <= l.1 => l.1 = l.1.max(b),
            _ => out.push((a, b)),
        }
    }
    out
}

/// `span` without the (merged, sorted) `holes`.
fn subtract(span: (Tick, Tick), holes: &[(Tick, Tick)]) -> Vec<(Tick, Tick)> {
    let mut out = vec![];
    let mut at = span.0;
    for &(a, b) in holes {
        if b <= at || a >= span.1 {
            continue;
        }
        if a > at {
            out.push((at, a));
        }
        at = at.max(b);
    }
    if at < span.1 {
        out.push((at, span.1));
    }
    out
}

/// The cut for words `spans` ((source, first media start, last media start)) of caption track
/// `track`. `at`: the words' comp time as the Transcript shows them, which picks the clip when the
/// same take plays twice (`None`: every clip playing them). `keep`: cut the rest of their clips.
pub fn word_cut(p: &Project, comp: &Comp, track: &CaptionTrack, spans: &[(SourceKey, Tick, Tick)], at: Option<(Tick, Tick)>, keep: bool) -> WordCut {
    let all = streams(p, comp, track);
    // A word of a clip inside a precomp layer is cut on that precomp layer.
    let parents: HashMap<LayerId, LayerId> = nested_clips(p, comp).into_iter().map(|(parent, l)| (l.id, parent)).collect();
    let near = |a: Tick, b: Tick| at.is_none_or(|(x, y)| a < y + SLACK && b > x - SLACK);
    // Per clip: the comp ranges of its words.
    let mut by_clip: Vec<(LayerId, Vec<(Tick, Tick)>)> = vec![];
    let mut push = |id: LayerId, r: (Tick, Tick)| match by_clip.iter_mut().find(|c| c.0 == id) {
        Some(c) => c.1.push(r),
        None => by_clip.push((id, vec![r])),
    };
    let mut words = 0;
    for &(source, from, to) in spans {
        let Some(stream) = all.iter().find(|s| s.source == source) else { continue };
        let picked = stream.words.iter().enumerate().filter(|(_, w)| w.media >= from - SLACK && w.media <= to + SLACK && near(w.start, w.end));
        for (i, w) in picked {
            words += 1;
            // Into the pauses either side, up to the middle of each (and [`PAD`]): a cut that
            // whole frames shrink still takes all of the word, a kept word keeps its breath.
            let before = i.checked_sub(1).and_then(|j| stream.words.get(j)).map_or(w.start - PAD, |q| Tick(q.end.min(w.start).0 / 2 + w.start.0 / 2));
            let after = stream.words.get(i + 1).map_or(w.end + PAD, |q| Tick(w.end.0 / 2 + q.start.max(w.end).0 / 2));
            let mut w = Padded { start: before.max(w.start - PAD), end: after.min(w.end + PAD), clip: w.clip, word: (w.start, w.end) };
            if !keep {
                cut_frames(comp, &mut w);
            }
            if source == SourceKey::Mix {
                // The mix: every clip with sound under the word.
                for l in crate::cuts::sources(p, comp, &[]).iter().filter_map(|s| comp.layer(s.layer)) {
                    if l.in_point < w.end && l.out_point > w.start {
                        push(l.id, (w.start.max(l.in_point), w.end.min(l.out_point)));
                    }
                }
                continue;
            }
            let id = parents.get(&w.clip).copied().unwrap_or(w.clip);
            if comp.layer(id).is_some() {
                push(id, (w.start, w.end));
            }
        }
    }
    let mut ranges = vec![];
    let mut targets = vec![];
    for (id, rs) in by_clip {
        let Some(l) = comp.layer(id) else { continue };
        // One stretch per clip, first word to last (the pauses between the words go too).
        let (a, b) = rs.iter().fold((Tick(i64::MAX), Tick(i64::MIN)), |acc, r| (acc.0.min(r.0), acc.1.max(r.1)));
        let words_span = (a.max(l.in_point), b.min(l.out_point));
        if words_span.1 <= words_span.0 {
            continue;
        }
        targets.push(id);
        if keep {
            ranges.extend(subtract((l.in_point, l.out_point), &[words_span]));
        } else {
            ranges.push(words_span);
        }
    }
    WordCut { targets, ranges: merge(ranges), words }
}
