//! Hollistic — what the Transcript panel shows: the words every clip of a sequence plays, from the
//! clips' own transcripts (no caption track needed), in comp time and in paragraphs, and the clips
//! with sound that have no transcript yet.
//!
//! The words are the comp-time word streams of [`effectcraft_captions::stream::clip_streams`]
//! (the same words Auto Captions, Remove Filler Words and `edit.cutWords` read), so a transcript
//! made by any of them shows here, and one made here serves them all. A paragraph is one clip's
//! words; a new one starts at a pause of [`GAP`] or more, at a sentence end once a paragraph holds
//! [`SOFT`] words, and at [`HARD`] words in any case.

use effectcraft_captions::stream::clip_streams;
use effectcraft_project::captions::SourceKey;
use effectcraft_project::{Comp, LayerId, Project};
use effectcraft_time::Tick;

/// A pause at least this long (seconds) starts a paragraph.
pub const GAP: f64 = 1.0;
/// From this many words, a sentence end starts a paragraph.
pub const SOFT: usize = 40;
/// A paragraph holds at most this many words.
pub const HARD: usize = 120;
/// A clip whose transcript misses more than this (seconds) of what it plays counts as not
/// transcribed (as Remove Filler Words counts it).
const MISSING: f64 = 0.25;

/// One word, in comp seconds.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Word {
    pub text: String,
    pub start: f64,
    pub end: f64,
    /// Its media start (seconds): the word's identity in its transcript, as `edit.cutWords` names it.
    pub media: f64,
    pub conf: f32,
    /// The transcript marked it a filler ("um").
    pub filler: bool,
}

/// One paragraph: words of one clip.
#[derive(Clone, Debug, PartialEq)]
pub struct Para {
    pub source: SourceKey,
    /// The clip playing it (`LayerId(0)` for the comp's mix transcript).
    pub clip: LayerId,
    pub words: Vec<Word>,
}

impl Para {
    pub fn start(&self) -> f64 {
        self.words.first().map_or(0.0, |w| w.start)
    }

    pub fn end(&self) -> f64 {
        self.words.last().map_or(0.0, |w| w.end)
    }
}

/// The panel's whole view of a sequence.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Doc {
    pub paras: Vec<Para>,
    /// Clips with sound whose transcript is missing (or misses part of what they play).
    pub untranscribed: Vec<LayerId>,
    /// Clips with sound.
    pub clips: usize,
}

impl Doc {
    pub fn words(&self) -> usize {
        self.paras.iter().map(|p| p.words.len()).sum()
    }
}

/// Whether `text` ends a sentence (closing quotes and brackets after the mark count).
pub fn ends_sentence(text: &str) -> bool {
    text.trim_end_matches(|c: char| c.is_whitespace() || matches!(c, '"' | '\'' | ')' | ']' | '”' | '’' | '»'))
        .ends_with(['.', '?', '!', '…', '。', '？', '！'])
}

/// The paragraph starts of words `(start, end, text, group)` in reading order: index 0, and every
/// word that starts a new paragraph (another group, a pause of [`GAP`], a sentence end after
/// [`SOFT`] words, or [`HARD`] words).
pub fn breaks<G: PartialEq>(words: &[(f64, f64, &str, G)]) -> Vec<usize> {
    let mut out = vec![];
    let mut len = 0usize;
    for (i, w) in words.iter().enumerate() {
        let new = match i.checked_sub(1).and_then(|j| words.get(j)) {
            None => true,
            Some(prev) => prev.3 != w.3 || w.0 - prev.1 >= GAP || len >= HARD || (len >= SOFT && ends_sentence(prev.2)),
        };
        if new {
            out.push(i);
            len = 0;
        }
        len += 1;
    }
    out
}

/// The words `comp` plays, in paragraphs, and its clips without a transcript.
pub fn doc(p: &Project, comp: &Comp) -> Doc {
    let mut words: Vec<(SourceKey, LayerId, Word)> = clip_streams(p, comp)
        .into_iter()
        .flat_map(|s| {
            let source = s.source;
            s.words.into_iter().map(move |w| {
                (
                    source,
                    w.clip,
                    Word { text: w.text, start: w.start.seconds(), end: w.end.seconds(), media: w.media.seconds(), conf: w.conf, filler: w.filler },
                )
            })
        })
        .collect();
    words.sort_by(|a, b| a.2.start.total_cmp(&b.2.start).then(a.2.media.total_cmp(&b.2.media)));
    let keyed: Vec<(f64, f64, &str, (SourceKey, LayerId))> = words.iter().map(|(s, c, w)| (w.start, w.end, w.text.as_str(), (*s, *c))).collect();
    let starts = breaks(&keyed);
    drop(keyed);
    let mut paras: Vec<Para> = Vec::with_capacity(starts.len());
    for (i, (source, clip, w)) in words.into_iter().enumerate() {
        if starts.binary_search(&i).is_ok() || paras.is_empty() {
            paras.push(Para { source, clip, words: vec![] });
        }
        if let Some(last) = paras.last_mut() {
            last.words.push(w);
        }
    }
    let srcs = crate::cuts::heard_sources(p, comp, &[]);
    let untranscribed = srcs
        .iter()
        .filter(|s| {
            let (a, b) = (Tick::from_seconds_f64(s.span.0), Tick::from_seconds_f64(s.span.1));
            s.footage.transcripts.get(&s.track).is_none_or(|t| t.missing(a, b).iter().any(|(x, y)| (*y - *x).seconds() > MISSING))
        })
        .map(|s| s.layer)
        .collect();
    Doc { paras, untranscribed, clips: srcs.len() }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_sentence_ends_at_its_mark_even_inside_quotes() {
        for t in ["done.", "really?", "wow!", "so…", "\"done.\"", "(done.)", "终。"] {
            assert!(ends_sentence(t), "{t}");
        }
        for t in ["and", "well,", "Mr", "3.5x", ""] {
            assert!(!ends_sentence(t), "{t}");
        }
    }

    #[test]
    fn paragraphs_break_at_pauses_clips_sentences_and_length() {
        let w = |a: f64, t: &'static str, g: u8| (a, a + 0.3, t, g);
        // A pause of a second, another clip.
        let words = [w(0.0, "a", 1), w(0.4, "b.", 1), w(1.8, "c", 1), w(2.2, "d", 2), w(2.6, "e", 2)];
        assert_eq!(breaks(&words), [0, 2, 3]);
        // A sentence end breaks only once the paragraph is long.
        let short: Vec<_> = (0..10).map(|i| w(f64::from(i) * 0.4, "x.", 1)).collect();
        assert_eq!(breaks(&short), [0], "ten words: one paragraph");
        let long: Vec<_> = (0..(SOFT + 5)).map(|i| w(i as f64 * 0.4, if i == SOFT + 1 { "end." } else { "x" }, 1)).collect();
        assert_eq!(breaks(&long), [0, SOFT + 2], "after the first sentence end past {SOFT} words");
        // No sentence end at all: [`HARD`] words a paragraph.
        let run: Vec<_> = (0..(HARD * 2 + 1)).map(|i| w(i as f64 * 0.4, "x", 1)).collect();
        assert_eq!(breaks(&run), [0, HARD, HARD * 2]);
        assert!(breaks::<u8>(&[]).is_empty());
    }
}
