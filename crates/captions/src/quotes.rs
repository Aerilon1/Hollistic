//! Quote captions — which words of a stream are someone being quoted.
//!
//! Three signs, from the transcript's own text (Whisper keeps punctuation and capitals):
//! - **Quotation marks**: `"…"`, `“…”`, `„…“`, `«…»` (an unclosed quote runs to its sentence end).
//! - **Spoken marks**: `quote, … unquote` / `… end quote` (the marker words stay ordinary text).
//! - **A reporting cue** ending in a comma or colon (`he said,` `she told me:` `I was like,`
//!   `they asked,`) followed by a capitalised word: the quote runs to the end of that sentence.
//!   Recognisers capitalise a quote's first word but not a clause's (`as he said, the …`).
//!
//! A quote has at least [`MIN_WORDS`] words, so scare quotes (`"experts"`) stay plain.

use effectcraft_project::caption_theme::{Scope, ThemeMark, ThemeRef};
use effectcraft_project::captions::{QuoteMark, SourceKey};
use effectcraft_time::Tick;

use crate::segment::sentence_end;
use crate::sync::ThemeFrom;

/// The fewest words a quote has.
pub const MIN_WORDS: usize = 2;
/// The most words a quote runs over without a closing mark.
const MAX_WORDS: usize = 60;

const OPEN: &[char] = &['"', '“', '„', '«'];
const CLOSE: &[char] = &['"', '”', '“', '»'];
/// Every quotation mark a quote's display text drops.
pub const MARKS: &[char] = &['"', '“', '”', '„', '«', '»'];

const VERBS: &[&str] = &[
    "said",
    "says",
    "asked",
    "asks",
    "goes",
    "went",
    "replied",
    "replies",
    "answered",
    "yelled",
    "shouted",
    "screamed",
    "whispered",
    "wrote",
    "writes",
    "tweeted",
    "posted",
    "texted",
    "added",
    "explained",
    "insisted",
    "declared",
    "announced",
    "responded",
    "thought",
    "told",
    "tells",
    "warned",
];
const TELL: &[&str] = &["told", "tell", "tells", "asked", "asks", "texted", "wrote", "messaged", "emailed", "warned"];
const OBJECTS: &[&str] = &["me", "him", "her", "us", "them", "you", "everyone", "everybody"];
const BE: &[&str] = &["was", "is", "were", "am", "i'm", "he's", "she's", "they're", "we're", "you're", "it's", "im"];

fn bare(w: &str) -> String {
    w.trim_matches(|c: char| !c.is_alphanumeric() && c != '\'' && c != '’').replace('’', "'").to_lowercase()
}

/// The word without leading brackets and dashes.
fn lead(w: &str) -> &str {
    w.trim_start_matches(['(', '[', '—', '–', '-'])
}

/// The word without trailing punctuation that may follow a closing mark (`"done."` and `done."`).
fn tail(w: &str) -> &str {
    w.trim_end_matches(['.', ',', '!', '?', ';', ':', '…', ')', ']'])
}

fn opens(w: &str) -> bool {
    lead(w).starts_with(OPEN)
}

fn closes(w: &str) -> bool {
    let t = tail(w);
    // A lone mark (`"`) is an opening one.
    (t.chars().count() > 1 && t.ends_with(CLOSE)) || (w.ends_with(CLOSE) && w.chars().count() > 1)
}

fn capitalised(w: &str) -> bool {
    lead(w).trim_start_matches(OPEN).chars().find(|c| c.is_alphanumeric()).is_some_and(|c| c.is_uppercase())
}

fn ends_cue(w: &str) -> bool {
    let t = w.trim_end_matches(['"', '”']);
    t.ends_with(',') || t.ends_with(':')
}

/// Whether word `i` is a reporting cue (`said,` `told me,` `was like,`).
fn cue(words: &[&str], i: usize) -> bool {
    let Some(w) = words.get(i) else { return false };
    if !ends_cue(w) {
        return false;
    }
    let b = bare(w);
    let before = i.checked_sub(1).and_then(|k| words.get(k)).copied().unwrap_or("");
    let prev = bare(before);
    // "was like," but not "was, like," (a filler).
    ((VERBS.contains(&b.as_str()) || (OBJECTS.contains(&b.as_str()) && TELL.contains(&prev.as_str()))) && !aside(words, i))
        || (b == "like" && BE.contains(&prev.as_str()) && !ends_cue(before))
}

/// Quote captions review — whether the cue at `i` is an aside (`like I said,` `as he
/// told me,`): what follows is the speaker's own sentence, often starting with a capital `I`.
fn aside(words: &[&str], i: usize) -> bool {
    for d in 1..=4 {
        let Some(w) = i.checked_sub(d).and_then(|k| words.get(k)) else { return false };
        // The clause starts after a comma or a sentence end.
        if ends_cue(w) || sentence_end(w) {
            return false;
        }
        if matches!(bare(w).as_str(), "as" | "like") {
            return true;
        }
    }
    false
}

/// Quote captions review — words before a noun (`the quote,` `a great quote,`).
const DETERMINERS: &[&str] = &["a", "an", "the", "this", "that", "his", "her", "my", "your", "our", "their", "its", "one"];

/// Whether word `i` is the spoken `quote,` that opens a quote.
fn spoken_open(words: &[&str], i: usize) -> bool {
    let Some(w) = words.get(i) else { return false };
    if bare(w) != "quote" {
        return false;
    }
    let prev = |d: usize| i.checked_sub(d).and_then(|k| words.get(k)).copied();
    if prev(1).is_some_and(ends_cue) {
        return true;
    }
    // Quote captions review — "the quote, I think, …" is the noun, not the marker.
    let noun = w.trim_end_matches(['"', '”']).ends_with(',')
        && (1..=2).map_while(prev).take_while(|p| !ends_cue(p) && !sentence_end(p)).any(|p| DETERMINERS.contains(&bare(p).as_str()));
    ends_cue(w) && !noun
}

/// Where a quote opened at `start` with no closing mark ends: its sentence's last word.
fn to_sentence_end(words: &[&str], start: usize) -> usize {
    let last = words.len().saturating_sub(1);
    (start..words.len()).take(MAX_WORDS).find(|&k| words.get(k).is_some_and(|w| sentence_end(w))).unwrap_or(last.min(start + MAX_WORDS - 1))
}

/// Which words (the transcript's text, punctuation kept) are a quote.
pub fn detect(words: &[&str]) -> Vec<bool> {
    let n = words.len();
    let mut out = vec![false; n];
    let mark = |a: usize, b: usize, out: &mut Vec<bool>| {
        if b >= a && b - a + 1 >= MIN_WORDS {
            for x in out.iter_mut().take(b + 1).skip(a) {
                *x = true;
            }
        }
    };
    let mut i = 0;
    while i < n {
        let w = words.get(i).copied().unwrap_or("");
        // Quotation marks.
        if opens(w) {
            let close = (i..n).take(MAX_WORDS).find(|&k| words.get(k).is_some_and(|x| closes(x) && (k > i || tail(x).chars().count() > 1)));
            let end = close.unwrap_or_else(|| to_sentence_end(words, i));
            mark(i, end, &mut out);
            i = end + 1;
            continue;
        }
        // quote, … unquote / end quote.
        if spoken_open(words, i) && i + 1 < n {
            let mut end = None;
            for k in i + 1..n.min(i + 1 + MAX_WORDS) {
                let b = bare(words.get(k).copied().unwrap_or(""));
                if b == "unquote" || b == "endquote" {
                    end = Some((k - 1, k + 1));
                    break;
                }
                if (b == "end" || b == "close") && words.get(k + 1).is_some_and(|x| bare(x) == "quote") {
                    end = Some((k - 1, k + 2));
                    break;
                }
            }
            let (last, next) = end.unwrap_or_else(|| {
                let e = to_sentence_end(words, i + 1);
                (e, e + 1)
            });
            mark(i + 1, last, &mut out);
            i = next.max(i + 1);
            continue;
        }
        // said, Capitalised … sentence end.
        // (A quotation mark after the cue is the quote's own start.)
        if cue(words, i) && !sentence_end(w) && words.get(i + 1).is_some_and(|x| capitalised(x) && !opens(x)) {
            let end = to_sentence_end(words, i + 1);
            mark(i + 1, end, &mut out);
            i = end + 1;
            continue;
        }
        i += 1;
    }
    out
}

/// Apply the quotes marked by hand (later marks win) to `quote`, for words of `source` starting
/// at `media`.
pub fn apply_marks(quote: &mut [bool], media: &[Tick], source: SourceKey, marks: &[QuoteMark]) {
    for m in marks.iter().filter(|m| m.source == source) {
        for (q, t) in quote.iter_mut().zip(media) {
            if *t >= m.from && *t <= m.to {
                *q = m.on;
            }
        }
    }
}

/// Apply theme marks (later marks win): each word of `source` starting at `media`
/// inside a mark gets the look `look` finds for the mark's theme. caption marks
/// first, then word marks (the more specific win); `from` gets the level each word's theme came
/// from.
pub fn apply_theme_marks(
    theme: &mut [usize],
    from: &mut [ThemeFrom],
    media: &[Tick],
    source: SourceKey,
    marks: &[ThemeMark],
    look: impl Fn(&ThemeRef) -> usize,
) {
    for (scope, level) in [(Scope::Caption, ThemeFrom::Caption), (Scope::Words, ThemeFrom::Words)] {
        for m in marks.iter().filter(|m| m.source == source && m.scope == scope) {
            let k = look(&m.theme);
            for ((q, f), t) in theme.iter_mut().zip(from.iter_mut()).zip(media) {
                if *t >= m.from && *t <= m.to {
                    *q = k;
                    *f = level;
                }
            }
        }
    }
}

/// A quote word's display text: without its quotation marks.
pub fn strip_marks(text: &str) -> String {
    let lead: String = text.chars().take_while(|c| !c.is_alphanumeric()).filter(|c| !MARKS.contains(c)).collect();
    let rest: String = text.chars().skip_while(|c| !c.is_alphanumeric()).collect();
    let n = rest.trim_end_matches(|c: char| !c.is_alphanumeric()).len();
    let (body, end) = rest.split_at(n.min(rest.len()));
    let end: String = end.chars().filter(|c| !MARKS.contains(c)).collect();
    format!("{lead}{body}{end}")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn quoted(text: &str) -> String {
        let words: Vec<&str> = text.split_whitespace().collect();
        let q = detect(&words);
        words.iter().zip(q).filter(|(_, q)| *q).map(|(w, _)| *w).collect::<Vec<_>>().join(" ")
    }

    #[test]
    fn quotation_marks() {
        assert_eq!(quoted(r#"And he said, "We will never give up." Then he left."#), r#""We will never give up.""#);
        assert_eq!(quoted("She wrote “the best is yet to come” on the wall."), "“the best is yet to come”");
        assert_eq!(quoted(r#"He goes "Get out!" and slams the door."#), r#""Get out!""#);
        // Unclosed: to the end of the sentence.
        assert_eq!(quoted(r#"He said "this is it. And then nothing."#), r#""this is it."#);
        // Scare quotes stay plain.
        assert_eq!(quoted(r#"The so-called "experts" were wrong."#), "");
        // A quote over two sentences.
        assert_eq!(quoted(r#"He said, "I'm done. I'm leaving." Okay."#), r#""I'm done. I'm leaving.""#);
    }

    #[test]
    fn spoken_quote_unquote() {
        assert_eq!(quoted("He called it, quote, the worst deal ever, unquote, on live TV."), "the worst deal ever,");
        assert_eq!(quoted("The memo said quote: we are pivoting to video, end quote."), "we are pivoting to video,");
        // "a famous quote" isn't a marker.
        assert_eq!(quoted("That's a famous quote from him."), "");
        // Quote captions review — nor is "the quote," in passing.
        assert_eq!(quoted("That's a great quote, I think. Anyway."), "");
        assert_eq!(quoted("The quote, by the way, was fake."), "");
        assert_eq!(quoted("Here's the quote: we are never going back."), "we are never going back.");
        // No closing marker: to the sentence end.
        assert_eq!(quoted("He said, quote, I am not a crook. People laughed."), "I am not a crook.");
    }

    #[test]
    fn reporting_cues() {
        assert_eq!(quoted("My dad told me, Never trust a man with two phones. So I don't."), "Never trust a man with two phones.");
        assert_eq!(quoted("And I was like, What are you doing here? She laughed."), "What are you doing here?");
        assert_eq!(quoted("Then she asked: Are you coming tonight?"), "Are you coming tonight?");
        assert_eq!(quoted("He said, I don't care. Fine."), "I don't care.");
        // A clause, not a quote: lower case after the comma.
        assert_eq!(quoted("As he said, the economy is strong."), "");
        // "like," as a filler.
        assert_eq!(quoted("It was, like, Huge news."), "");
        // A one-word reply isn't a quote.
        assert_eq!(quoted("He said, No. Then left."), "");
        // Quote captions review — an aside, then the speaker's own sentence.
        assert_eq!(quoted("Like I said, I think we should go."), "");
        assert_eq!(quoted("And as he told me, Paris is lovely in May."), "");
        assert_eq!(quoted("So, like, he said, Stop right there."), "Stop right there.");
    }

    #[test]
    fn marks_override_detection() {
        let src = SourceKey::Footage { item: effectcraft_project::ItemId(3), track: 0 };
        let other = SourceKey::Mix;
        let t = |s: i64| Tick(s * 1000);
        let media = [t(0), t(1), t(2), t(3)];
        let mut q = vec![false, true, true, false];
        let marks = [
            QuoteMark { source: src, from: t(2), to: t(3), on: true },
            QuoteMark { source: src, from: t(1), to: t(1), on: false },
            QuoteMark { source: other, from: t(0), to: t(3), on: true },
        ];
        apply_marks(&mut q, &media, src, &marks);
        assert_eq!(q, [false, false, true, true]);
    }

    /// Word marks beat caption marks whatever their order; within a scope the
    /// later mark wins.
    #[test]
    fn word_marks_beat_caption_marks() {
        let src = SourceKey::Mix;
        let t = |s: i64| Tick(s * 1000);
        let media = [t(0), t(1), t(2), t(3)];
        let mut k = vec![0usize; 4];
        let mut from = vec![ThemeFrom::Track, ThemeFrom::Rule, ThemeFrom::Track, ThemeFrom::Track];
        let id = |s: &str| ThemeRef::Id(s.into());
        let marks = [
            ThemeMark { source: src, from: t(1), to: t(1), theme: id("w"), scope: Scope::Words },
            ThemeMark { source: src, from: t(0), to: t(3), theme: id("c"), scope: Scope::Caption },
            ThemeMark { source: src, from: t(3), to: t(3), theme: ThemeRef::Track, scope: Scope::Words },
        ];
        apply_theme_marks(&mut k, &mut from, &media, src, &marks, |r| match r {
            ThemeRef::Track => 0,
            ThemeRef::Id(x) if x == "c" => 1,
            ThemeRef::Id(_) => 2,
        });
        assert_eq!(k, [1, 2, 1, 0]);
        assert_eq!(from, [ThemeFrom::Caption, ThemeFrom::Words, ThemeFrom::Caption, ThemeFrom::Words]);
    }

    #[test]
    fn display_drops_the_marks() {
        assert_eq!(strip_marks(r#""We"#), "We");
        assert_eq!(strip_marks(r#"up.""#), "up.");
        assert_eq!(strip_marks("“best"), "best");
        assert_eq!(strip_marks("come”,"), "come,");
        assert_eq!(strip_marks("(“Hi!”)"), "(Hi!)");
        assert_eq!(strip_marks("don't"), "don't");
        assert_eq!(strip_marks(r#"""#), "");
    }
}
