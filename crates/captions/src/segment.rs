//! The caption segmenter: a word stream → pages (what is on screen at once) and their lines.
//!
//! One dynamic program over page breaks per mode. A page is accepted only if each of its lines
//! fits (`fit`, which measures with the track's real font); the character limits are caps, not
//! the constraint. Break costs follow the subtitle standards (Netflix / BBC): break at sentence
//! ends, then clause punctuation, then pauses, then before conjunctions and prepositions; never
//! after an article, preposition or conjunction, never between a first and last name; bottom-
//! heavy two-line pages. Pages never cross a hard pause, so the stream is cut there into runs
//! that are segmented (and cached) independently.

use effectcraft_project::captions::{Mode, Rules};

/// One word of a stream (comp seconds). `text` is the display text (case and punctuation
/// already applied).
#[derive(Clone, Debug, PartialEq)]
pub struct SegWord {
    pub text: String,
    pub start: f64,
    pub end: f64,
    /// The original token (with punctuation), for break decisions.
    pub raw: String,
    /// A break forced before this word (`Some(true)`), or forbidden (`Some(false)`).
    pub force: Option<bool>,
}

/// A page: words `first..=last`, broken into `lines` (each a word range, inclusive ends).
#[derive(Clone, Debug, PartialEq)]
pub struct Page {
    pub first: usize,
    pub last: usize,
    pub lines: Vec<(usize, usize)>,
    pub start: f64,
    pub end: f64,
}

const FUNCTION_WORDS: &[&str] = &[
    "a", "an", "the", "this", "that", "these", "those", "my", "your", "his", "her", "its", "our", "their", "of", "to", "in", "on", "at", "by", "for", "with",
    "from", "into", "onto", "about", "over", "under", "and", "or", "but", "nor", "so", "yet", "if", "than", "as", "is", "are", "was", "were", "be", "been",
    "will", "would", "can", "could", "should", "must", "do", "does", "did", "not", "very", "some", "any", "no", "every", "each", "le", "la", "les", "un",
    "une", "des", "du", "de", "et", "el", "los", "las", "y", "der", "die", "das", "und", "ein", "eine",
];
const CONJUNCTIONS: &[&str] =
    &["and", "or", "but", "so", "because", "which", "who", "that", "when", "while", "if", "although", "though", "then", "where", "until", "unless", "since"];
const PREPOSITIONS: &[&str] = &["of", "to", "in", "on", "at", "by", "for", "with", "from", "into", "about", "over", "under", "after", "before", "through"];

fn bare(w: &str) -> String {
    w.trim_matches(|c: char| !c.is_alphanumeric() && c != '\'').to_lowercase()
}

/// The token ends a sentence.
pub fn sentence_end(raw: &str) -> bool {
    let t = raw.trim_end_matches(['"', '\'', '”', '’', ')', ']', '」', '』', '）']);
    t.ends_with(['.', '!', '?', '…', '。', '！', '？'])
}

fn clause_end(raw: &str) -> bool {
    let t = raw.trim_end_matches(['"', '\'', '”', '’', ')', ']', '」', '』', '）']);
    t.ends_with([',', ';', ':', '—', '–', '、', '，', '；', '：'])
}

fn is_function(raw: &str) -> bool {
    FUNCTION_WORDS.contains(&bare(raw).as_str())
}

fn capitalised(raw: &str) -> bool {
    raw.chars().find(|c| c.is_alphabetic()).is_some_and(|c| c.is_uppercase())
}

/// A character of a script written without spaces between words: Han, kana, CJK
/// punctuation and full-width forms, Thai, Lao, Myanmar and Khmer. Hangul is written with spaces.
pub fn spaceless(c: char) -> bool {
    let u = c as u32;
    let hangul = matches!(u, 0x1100..=0x11FF | 0x3130..=0x318F | 0xA960..=0xA97F | 0xAC00..=0xD7FF);
    (effectcraft_text::is_cjk(c) && !hangul) || matches!(u, 0x0E00..=0x0EFF | 0x1000..=0x109F | 0x1780..=0x17FF)
}

/// `b` goes on in the same character as `a` ends (a combining mark, a vowel sign): never a
/// space or a break between them.
fn same_cluster(a: &str, b: &str) -> bool {
    if a.is_empty() || b.is_empty() {
        return false;
    }
    let s = format!("{a}{b}");
    unicode_segmentation::GraphemeCursor::new(a.len(), s.len(), true).is_boundary(&s, 0) == Ok(false)
}

/// Two display tokens are written together (no space): both sides of the join are of a
/// script without spaces (or a number next to one: "38分"), or `b` goes on in `a`'s character.
fn written_together(a: &str, b: &str) -> bool {
    let (Some(x), Some(y)) = (a.chars().last(), b.chars().next()) else { return false };
    (spaceless(x) && (spaceless(y) || y.is_ascii_digit())) || (spaceless(y) && x.is_ascii_digit()) || same_cluster(a, b)
}

/// Tokens `i - 1` and `i` are pieces of one number in text without spaces (Whisper gives
/// Chinese "195家" as "19" "5" "家"): digits on both sides, and a character of a script without
/// spaces right before or after the number.
fn split_number(words: &[SegWord], i: usize) -> bool {
    let (Some(a), Some(b)) = (i.checked_sub(1).and_then(|k| words.get(k)), words.get(i)) else { return false };
    let digits = a.text.chars().last().is_some_and(|c| c.is_ascii_digit()) && b.text.chars().next().is_some_and(|c| c.is_ascii_digit());
    let before = i.checked_sub(2).and_then(|k| words.get(k)).and_then(|w| w.text.chars().last()).is_some_and(spaceless);
    let after = words.get(i + 1).and_then(|w| w.text.chars().next()).is_some_and(spaceless);
    digits && (before || after)
}

/// Join display tokens with spaces, except where they are written together ([`written_together`]: Chinese,
/// Japanese, Thai … tokens and the parts of one character).
pub fn join(words: &[SegWord]) -> String {
    let mut out = String::new();
    for (i, w) in words.iter().enumerate() {
        if i > 0 && !written_together(&words[i - 1].text, &w.text) && !split_number(words, i) {
            out.push(' ');
        }
        out.push_str(&w.text);
    }
    out
}

/// The characters as a reader counts them (grapheme clusters: a Thai or Devanagari letter
/// with its marks is one).
fn chars(words: &[SegWord]) -> usize {
    use unicode_segmentation::UnicodeSegmentation;
    join(words).graphemes(true).count()
}

/// Closing punctuation, small kana and the long-vowel mark: a line never starts with them.
fn no_line_start(c: char) -> bool {
    "、。，．・：；？！）」』】〕〉》”’ぁぃぅぇぉっゃゅょゎァィゥェォッャュョヮヵヶー々…,.!?:;)".contains(c)
}

/// A numeral: the counter or unit after it belongs with it ("四架", "38分").
fn numeral(c: char) -> bool {
    c.is_ascii_digit() || "〇一二三四五六七八九十百千万萬億亿两兩幾几第".contains(c)
}

/// Particles a Chinese or Japanese line may well end after.
fn particle(c: char) -> bool {
    "的了到着著过過吗嗎呢吧啊們们地得はがをにでとものへやかね".contains(c)
}

/// Conjunctions and prepositions a Chinese line may well start with.
fn opener(c: char) -> bool {
    "和与與但而或及在從从向對对把被就也都並并因所如".contains(c)
}

/// The extra cost of a break between two tokens of a script without spaces (none between
/// other tokens); `None`: never there (inside a character).
fn spaceless_break(cur: &str, next: &str) -> Option<f64> {
    if same_cluster(cur, next) {
        return None;
    }
    let (Some(x), Some(y)) = (cur.chars().last(), next.chars().next()) else { return Some(0.0) };
    // A number's pieces (joined in text without spaces): never apart.
    if x.is_ascii_digit() && y.is_ascii_digit() {
        return Some(8.0);
    }
    if !written_together(cur, next) {
        return Some(0.0);
    }
    Some(if no_line_start(y) {
        20.0
    } else if numeral(x) || (x.is_ascii_digit() && y.is_ascii_digit()) {
        8.0
    } else if particle(x) || opener(y) {
        -3.0
    } else {
        0.0
    })
}

/// The most characters a line takes in a script (the subtitle standards: 16 Chinese or
/// Korean, 13 Japanese), `None` for scripts with words set apart by spaces (Latin …), whose
/// limit is the track's.
fn script_line_cap(text: &str) -> Option<(u16, bool)> {
    let (mut all, mut tight, mut kana, mut hangul) = (0usize, 0usize, 0usize, 0usize);
    for c in text.chars().filter(|c| !c.is_whitespace()) {
        all += 1;
        let u = c as u32;
        if spaceless(c) {
            tight += 1;
        }
        if (0x3040..=0x30FF).contains(&u) {
            kana += 1;
        }
        if matches!(u, 0x1100..=0x11FF | 0x3130..=0x318F | 0xA960..=0xA97F | 0xAC00..=0xD7FF) {
            hangul += 1;
        }
    }
    if all == 0 {
        return None;
    }
    if tight * 2 >= all {
        let thai = text.chars().any(|c| (0x0E00..=0x0EFF).contains(&(c as u32)));
        return Some((
            if thai {
                35
            } else if kana > 0 {
                13
            } else {
                16
            },
            true,
        ));
    }
    (hangul * 2 >= all).then_some((16, false))
}

/// The rules for a run of words in a script that needs its own: lines capped at the script's
/// standard length, and, without spaces, a token is a character or two, so the page's word limits
/// count characters (a Short page of "three words" is about six characters).
fn script_rules(w: &[SegWord], rules: &Rules, mode: Mode) -> Rules {
    let Some((cap, tight)) = script_line_cap(&join(w)) else { return rules.clone() };
    let mut r = rules.clone();
    let short = mode != Mode::Long;
    let cap = if short && tight { (cap * 5 / 8).max(6) } else { cap };
    r.max_chars = r.max_chars.min(cap).max(1);
    if tight {
        let per_page = (u16::from(r.lines.max(1)) * r.max_chars).min(255) as u8;
        if short {
            r.words_min = r.words_min.max(3);
            r.words_target = r.words_target.max(6).min(per_page);
            r.words_max = r.words_max.max(per_page);
        } else {
            r.words_max = r.words_max.max(per_page);
        }
    }
    r
}

/// The cost of ending a page (or a line, scaled by `k`) after word `j`.
fn break_cost(w: &[SegWord], j: usize, rules: &Rules, mode: Mode) -> f64 {
    let Some(cur) = w.get(j) else { return 0.0 };
    let Some(next) = w.get(j + 1) else { return 0.0 };
    let gap = next.start - cur.end;
    let mut c: f64 = if sentence_end(&cur.raw) {
        0.0
    } else if clause_end(&cur.raw) {
        1.0
    } else if gap >= rules.break_pause {
        1.5
    } else if CONJUNCTIONS.contains(&bare(&next.raw).as_str()) || PREPOSITIONS.contains(&bare(&next.raw).as_str()) {
        3.0
    } else {
        6.0
    };
    if gap >= rules.break_pause && c > 0.0 {
        c = c.min(1.5) - (gap - rules.break_pause).min(1.0);
    }
    // In a script without spaces: never inside a character, nor before closing
    // punctuation; not after a numeral; better after a particle.
    match spaceless_break(&cur.text, &next.text) {
        None => return 1000.0,
        Some(x) if x != 0.0 && c > 0.0 => c = (c + x).max(0.5),
        _ => {}
    }
    // Never strand an article / preposition / conjunction at the end, nor split a name. One that
    // ends its sentence or clause isn't stranded ("Who is the money for? | How did it start?").
    if is_function(&cur.raw) && !sentence_end(&cur.raw) && !clause_end(&cur.raw) {
        c += if mode == Mode::Long { 8.0 } else { 20.0 };
    }
    if capitalised(&cur.raw) && capitalised(&next.raw) && !sentence_end(&cur.raw) && j > 0 && !sentence_end(&w[j - 1].raw) {
        c += 6.0;
    }
    c.max(0.0)
}

/// Lines of the page `i..=j` for `rules.lines` lines (None when it can't fit), and their cost.
fn break_lines(w: &[SegWord], i: usize, j: usize, rules: &Rules, mode: Mode, fit: &mut dyn FnMut(&str) -> bool) -> Option<(Vec<(usize, usize)>, f64)> {
    let max = rules.max_chars.max(1) as usize;
    let one = &w[i..=j];
    if chars(one) <= max && fit(&join(one)) {
        // One line when it fits, unless a two-line page reads better (it's long and a sentence
        // ends inside); short pages always stay on one line.
        return Some((vec![(i, j)], 0.0));
    }
    if rules.lines < 2 || i == j {
        return None;
    }
    let mut best: Option<(Vec<(usize, usize)>, f64)> = None;
    for k in i..j {
        let (a, b) = (&w[i..=k], &w[k + 1..=j]);
        let (ca, cb) = (chars(a), chars(b));
        if ca > max || cb > max {
            continue;
        }
        // Cheap pruning before measuring: a bottom-heavy shape is preferred, but anything that
        // fits is allowed.
        let shape = if ca > cb { (ca - cb) as f64 / max as f64 * 4.0 } else { (cb - ca) as f64 / max as f64 };
        let stranded = if a.len() <= 2 && w[i..=j].len() > 4 { 3.0 } else { 0.0 };
        let cost = break_cost(w, k, rules, mode) * 0.6 + shape + stranded;
        if best.as_ref().is_some_and(|(_, c)| *c <= cost) {
            continue;
        }
        if rules.lines >= 3 {
            // Three-line presets (CJK, RTL): the bottom part may wrap once more.
            if fit(&join(a)) && (fit(&join(b)) || break_lines(w, k + 1, j, &Rules { lines: rules.lines - 1, ..rules.clone() }, mode, fit).is_some()) {
                let mut lines = vec![(i, k)];
                match break_lines(w, k + 1, j, &Rules { lines: rules.lines - 1, ..rules.clone() }, mode, fit) {
                    Some((rest, _)) => lines.extend(rest),
                    None => lines.push((k + 1, j)),
                }
                best = Some((lines, cost));
            }
            continue;
        }
        if fit(&join(a)) && fit(&join(b)) {
            best = Some((vec![(i, k), (k + 1, j)], cost));
        }
    }
    best
}

/// The cost of the page `i..=j` (None when not allowed).
fn page_cost(w: &[SegWord], i: usize, j: usize, rules: &Rules, mode: Mode, fit: &mut dyn FnMut(&str) -> bool) -> Option<(Vec<(usize, usize)>, f64)> {
    let n = j - i + 1;
    // Splits made by hand start a page; merges forbid a break.
    if w.get(i + 1..=j).is_some_and(|ws| ws.iter().any(|x| x.force == Some(true))) || w.get(j + 1).is_some_and(|x| x.force == Some(false)) {
        return None;
    }
    let dur = w[j].end - w[i].start;
    let forced = n == 1;
    // Words all joined by hand merges are the user's explicit choice: the page may
    // exceed the mode's word count and duration, as long as its lines fit.
    let glued = n > 1 && w.get(i + 1..=j).is_some_and(|ws| ws.iter().all(|x| x.force == Some(false)));
    if !forced && !glued && dur > rules.page_max + 1e-9 {
        return None;
    }
    if !forced && !glued && mode != Mode::Long && n > rules.words_max as usize {
        return None;
    }
    if !forced && !glued && mode == Mode::Long && n > rules.words_max as usize {
        return None;
    }
    let (lines, line_cost) = match break_lines(w, i, j, rules, mode, fit) {
        Some(x) => x,
        // A single word that doesn't fit still gets its own page (auto-fit shrinks it later).
        None if forced => (vec![(i, j)], 20.0),
        None => return None,
    };
    let c = chars(&w[i..=j]) as f64;
    let mut cost = 1.0 + line_cost + break_cost(w, j, rules, mode);
    // Pauses and sentence ends inside a page: better to break there.
    for k in i..j {
        if sentence_end(&w[k].raw) {
            cost += if mode == Mode::Long { 2.5 } else { 14.0 };
            // A sentence's first words dangling at the end of a page ("…to do. Once"), or its
            // last ones opening it ("in it. But…"): much worse.
            if mode == Mode::Long && (j - k <= 2 || k - i <= 1) {
                cost += 6.0;
            }
        }
        // In a script without spaces, a clause that ends inside a line (the line broken
        // elsewhere) reads badly: better to break there.
        if clause_end(&w[k].raw) && written_together(&w[k].text, &w[k + 1].text) && !lines.iter().any(|(_, b)| *b == k) {
            cost += 4.0;
        }
        let gap = w[k + 1].start - w[k].end;
        if gap >= rules.break_pause {
            cost += if mode == Mode::Long { 1.5 } else { 4.0 } * (gap / rules.break_pause).min(3.0);
        }
    }
    match mode {
        Mode::Long => {
            // Fuller pages read better, up to the standard's reading speed.
            let capacity = (rules.lines.max(1) as f64) * rules.max_chars.max(1) as f64;
            cost += ((capacity - c).max(0.0) / capacity).powi(2) * 2.0;
            // Read over as long as the page stays up: until the next word (lingering a little).
            let shown = (w[j].end + rules.linger).min(w.get(j + 1).map_or(f64::INFINITY, |x| x.start)) - w[i].start;
            let cps = c / shown.max(dur).max(0.3);
            if rules.cps_warn > 0.0 && cps > rules.cps_warn {
                cost += (cps - rules.cps_warn) * 0.4;
            }
        }
        Mode::Short | Mode::SingleWord => {
            let target = rules.words_target.max(1) as f64;
            cost += (n as f64 - target).abs() * 1.5;
            if n < rules.words_min as usize {
                cost += 3.0;
            }
        }
    }
    Some((lines, cost))
}

/// The lines of a text of its own (a detached caption's `words`, display text):
/// broken as a page's lines are, on up to `rules.lines`; a text too long for them wraps at
/// `rules.max_chars` (or where a line stops fitting) onto as many lines as it needs.
pub fn wrap(words: &[String], rules: &Rules, mode: Mode, fit: &mut dyn FnMut(&str) -> bool) -> Vec<String> {
    let w: Vec<SegWord> = words.iter().map(|t| SegWord { text: t.clone(), raw: t.clone(), start: 0.0, end: 0.0, force: None }).collect();
    let Some(last) = w.len().checked_sub(1) else { return vec![] };
    if let Some((lines, _)) = break_lines(&w, 0, last, rules, mode, fit) {
        return lines.iter().filter_map(|&(a, b)| w.get(a..=b).map(join)).collect();
    }
    let max = rules.max_chars.max(1) as usize;
    let mut out: Vec<String> = vec![];
    let mut from = 0;
    for k in 1..=w.len() {
        let next = w.get(from..=k).map(join);
        let full = next.as_ref().is_none_or(|s| s.chars().count() > max || !fit(s));
        if full {
            out.extend(w.get(from..k).map(join));
            from = k;
        }
    }
    out
}

/// Segment one run (no hard pause inside) into pages.
fn segment_run(w: &[SegWord], rules: &Rules, mode: Mode, fit: &mut dyn FnMut(&str) -> bool) -> Vec<(usize, usize, Vec<(usize, usize)>)> {
    let n = w.len();
    if n == 0 {
        return vec![];
    }
    // A merged block longer than the word limit is still one page.
    let window = (rules.words_max.max(1) as usize).max(merged_blocks(w).iter().map(|(a, b)| b - a + 1).max().unwrap_or(1));
    let mut best = vec![f64::INFINITY; n + 1];
    let mut from: Vec<Option<(usize, Vec<(usize, usize)>)>> = vec![None; n + 1];
    best[0] = 0.0;
    for j in 0..n {
        let lo = j.saturating_sub(window - 1);
        for i in (lo..=j).rev() {
            if !best[i].is_finite() {
                continue;
            }
            // A page that is too wide, too long or has too many words stays so when it starts
            // earlier: stop there.
            let Some((lines, c)) = page_cost(w, i, j, rules, mode, fit) else { break };
            let total = best[i] + c;
            if total < best[j + 1] {
                best[j + 1] = total;
                from[j + 1] = Some((i, lines));
            }
        }
    }
    if !best[n].is_finite() {
        // A merge that can't hold (its block doesn't fit on a page) is dropped,
        // keeping the run's other hand splits and merges.
        let mut free = w.to_vec();
        let mut dropped = false;
        for (a, b) in merged_blocks(w) {
            if page_cost(w, a, b, rules, mode, fit).is_none() {
                for x in free.get_mut(a + 1..=b).into_iter().flatten() {
                    x.force = None;
                }
                dropped = true;
            }
        }
        if dropped {
            return segment_run(&free, rules, mode, fit);
        }
        // Hand splits and merges that can't all hold (a merged block too wide for a line): drop
        // them rather than drop the words; failing that, a page per word.
        if w.iter().any(|x| x.force.is_some()) {
            let free: Vec<SegWord> = w.iter().map(|x| SegWord { force: None, ..x.clone() }).collect();
            return segment_run(&free, rules, mode, fit);
        }
        return (0..n).map(|i| (i, i, vec![(i, i)])).collect();
    }
    let mut out = vec![];
    let mut j = n;
    while j > 0 {
        let Some((i, lines)) = from[j].clone() else { break };
        out.push((i, j - 1, lines));
        j = i;
    }
    out.reverse();
    out
}

/// The blocks of words joined by hand merges (first, last; inclusive), two words
/// or more.
pub fn merged_blocks(w: &[SegWord]) -> Vec<(usize, usize)> {
    let mut out = vec![];
    let mut k = 0;
    while k < w.len() {
        let mut e = k;
        while w.get(e + 1).is_some_and(|x| x.force == Some(false)) {
            e += 1;
        }
        if e > k {
            out.push((k, e));
        }
        k = e + 1;
    }
    out
}

/// Segment a word stream into pages with times (comp seconds). `fit` says whether a line fits
/// the placement's width; `fps` sets the minimum gap between pages.
pub fn segment(w: &[SegWord], mode: Mode, rules: &Rules, fps: f64, fit: &mut dyn FnMut(&str) -> bool) -> Vec<Page> {
    segment_overlap(w, mode, rules, fps, 0.0, fit)
}

/// [`segment`] with page transitions: a page that runs on to the next (the gap
/// is under `rules.join_gap`) ends `overlap` seconds after the next one starts ([`time_pages_overlap`]).
pub fn segment_overlap(w: &[SegWord], mode: Mode, rules: &Rules, fps: f64, overlap: f64, fit: &mut dyn FnMut(&str) -> bool) -> Vec<Page> {
    let mut pages: Vec<Page> = vec![];
    let mut run_start = 0;
    for k in 0..=w.len() {
        let cut = k == w.len() || (k > run_start && w[k].force != Some(false) && w[k].start - w[k - 1].end >= rules.hard_pause);
        if !cut {
            continue;
        }
        if k > run_start {
            // The run's script may set its own line length and count characters.
            let run_rules = script_rules(&w[run_start..k], rules, mode);
            for (i, j, lines) in segment_run(&w[run_start..k], &run_rules, mode, fit) {
                let lines = lines.into_iter().map(|(a, b)| (a + run_start, b + run_start)).collect();
                pages.push(Page { first: i + run_start, last: j + run_start, lines, start: 0.0, end: 0.0 });
            }
        }
        run_start = k;
    }
    time_pages_overlap(w, &mut pages, rules, fps, overlap);
    join_short_pages(w, &mut pages, rules, mode, fps, overlap, fit);
    pages
}

/// A page shown for fewer than `rules.min_frames` frames (its floor gave way to
/// the next page's start) joins the neighbour it is closer to in time when the joined page's
/// lines fit; never across a hand split or a hard pause. Pages that can't join keep what
/// [`time_pages`] gave them (they already run on into the gap after them, up to the next page).
fn join_short_pages(w: &[SegWord], pages: &mut Vec<Page>, rules: &Rules, mode: Mode, fps: f64, overlap: f64, fit: &mut dyn FnMut(&str) -> bool) {
    if rules.min_frames == 0 || pages.len() < 2 {
        return;
    }
    let min = rules.min_frames as f64 / fps.max(1.0) - 1e-6;
    // Passes repeat while one joins pages (a join changes a tried page's
    // neighbour), bounded by the page count squared.
    let limit = pages.len().saturating_mul(pages.len());
    let mut steps = 0usize;
    loop {
        let joined = join_pass(w, pages, rules, mode, fps, overlap, min, limit, &mut steps, fit);
        if !joined || steps >= limit {
            break;
        }
    }
}

/// One pass of [`join_short_pages`]: each short page tries its neighbours once
/// (a joined page again); whether any joined. `steps` counts the tries against `limit`.
#[allow(clippy::too_many_arguments)]
fn join_pass(
    w: &[SegWord],
    pages: &mut Vec<Page>,
    rules: &Rules,
    mode: Mode,
    fps: f64,
    overlap: f64,
    min: f64,
    limit: usize,
    steps: &mut usize,
    fit: &mut dyn FnMut(&str) -> bool,
) -> bool {
    let mut joined = false;
    let mut tried = vec![false; pages.len()];
    while *steps < limit {
        *steps += 1;
        let Some(k) = (0..pages.len()).find(|&k| !tried.get(k).copied().unwrap_or(true) && pages.get(k).is_some_and(|p| p.end - p.start < min)) else { break };
        if let Some(t) = tried.get_mut(k) {
            *t = true;
        }
        // (first page, second page, the gap between them) for the page before and after.
        let mut options: Vec<(usize, f64)> = vec![];
        for (a, b) in [(k.wrapping_sub(1), k), (k, k + 1)] {
            let (Some(pa), Some(pb)) = (pages.get(a), pages.get(b)) else { continue };
            let (Some(last), Some(next)) = (w.get(pa.last), w.get(pb.first)) else { continue };
            let gap = next.start - last.end;
            if next.force == Some(true) || gap >= rules.hard_pause {
                continue;
            }
            options.push((a, gap));
        }
        options.sort_by(|x, y| x.1.total_cmp(&y.1));
        for (a, _) in options {
            let (Some(first), Some(last)) = (pages.get(a).map(|p| p.first), pages.get(a + 1).map(|p| p.last)) else { continue };
            let Some((lines, _)) = break_lines(w, first, last, rules, mode, fit) else { continue };
            pages.splice(a..=a + 1, [Page { first, last, lines, start: 0.0, end: 0.0 }]);
            tried.splice(a..=a + 1, [false]);
            time_pages_overlap(w, pages, rules, fps, overlap);
            joined = true;
            break;
        }
    }
    joined
}

/// Page times from their words and the rules: start at the first word, linger after the last,
/// run on to the next page when the gap is short, respect the minimum gap, duration floors and
/// the maximum.
pub fn time_pages(w: &[SegWord], pages: &mut [Page], rules: &Rules, fps: f64) {
    time_pages_overlap(w, pages, rules, fps, 0.0);
}

/// [`time_pages`] with a transition: a page that runs on to the next one (the gap
/// is under `join_gap`) ends `overlap` seconds **after** the next page starts, so the two are
/// on screen together for that long. The overlap is capped at a third of either page's duration
/// (as the page animations are); `0.0` is exactly [`time_pages`].
pub fn time_pages_overlap(w: &[SegWord], pages: &mut [Page], rules: &Rules, fps: f64, overlap: f64) {
    let gap = rules.min_gap_frames as f64 / fps.max(1.0);
    let starts: Vec<f64> = pages.iter().map(|p| w.get(p.first).map(|x| x.start).unwrap_or(0.0)).collect();
    for (k, p) in pages.iter_mut().enumerate() {
        let (Some(a), Some(b)) = (w.get(p.first), w.get(p.last)) else { continue };
        let next = starts.get(k + 1).copied();
        let limit = next.map(|s| s - gap).unwrap_or(f64::INFINITY);
        p.start = a.start;
        let mut end = b.end + rules.linger;
        if let Some(s) = next
            && s - b.end < rules.join_gap
        {
            end = s - gap;
        }
        let chars = join(&w[p.first..=p.last]).chars().count() as f64;
        let floor = rules.page_min.max(chars * rules.per_char);
        if end - p.start < floor {
            end = p.start + floor;
        }
        end = end.min(limit).min(p.start + rules.page_max.max(b.end - p.start));
        p.end = end.max(b.end.min(limit)).max(p.start + 1.0 / fps.max(1.0));
    }
    if overlap > 0.0 && overlap.is_finite() {
        // Durations before any overlap, so a page's third doesn't depend on its neighbour's turn.
        let durs: Vec<f64> = pages.iter().map(|p| p.end - p.start).collect();
        for k in 0..pages.len().saturating_sub(1) {
            let (Some(b), Some(&s)) = (pages.get(k).and_then(|p| w.get(p.last)), starts.get(k + 1)) else { continue };
            if s - b.end >= rules.join_gap {
                continue;
            }
            let third = |i: usize| durs.get(i).copied().unwrap_or(0.0) / 3.0;
            let ov = overlap.min(third(k)).min(third(k + 1));
            if ov > 0.0
                && let Some(p) = pages.get_mut(k)
            {
                p.end = s + ov;
            }
        }
    }
}

/// Single word mode: the word keys of a page as (first word, last word, start) — a word shorter
/// than the floor shares its key with the next word (or the previous, at the end).
pub fn word_keys(w: &[SegWord], p: &Page, rules: &Rules) -> Vec<(usize, usize, f64)> {
    let mut keys: Vec<(usize, usize, f64)> = vec![];
    let mut k = p.first;
    while k <= p.last {
        let Some(x) = w.get(k) else { break };
        let shown_until = w.get(k + 1).filter(|_| k < p.last).map(|n| n.start).unwrap_or(p.end);
        if shown_until - x.start < rules.word_floor && k < p.last {
            keys.push((k, k + 1, x.start));
            k += 2;
            continue;
        }
        keys.push((k, k, x.start));
        k += 1;
    }
    // A short last word joins the previous key.
    if keys.len() >= 2
        && let Some(&(a, b, s)) = keys.last()
        && a == b
        && p.end - s < rules.word_floor
    {
        keys.pop();
        if let Some(prev) = keys.last_mut() {
            prev.1 = b;
        }
    }
    keys
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_sentence_after_a_pause_starts_its_own_page() {
        // Turbo + aligner timings from a narrated clip.
        let raw = [
            ("and", 5.08, 5.2),
            ("of", 5.22, 5.3),
            ("having", 5.34, 5.58),
            ("nothing", 5.62, 5.92),
            ("to", 5.96, 6.04),
            ("do.", 6.12, 6.2),
            ("Once", 6.94, 7.12),
            ("or", 7.16, 7.22),
            ("twice", 7.26, 7.64),
            ("she", 7.68, 7.78),
            ("had", 7.84, 7.96),
            ("peeped", 8.04, 8.35),
            ("into", 8.41, 8.59),
            ("the", 8.63, 8.73),
            ("book", 8.77, 8.97),
            ("her", 9.07, 9.17),
            ("sister", 9.23, 9.57),
            ("was", 9.61, 9.73),
            ("reading,", 9.79, 10.17),
        ];
        let w: Vec<SegWord> = raw.iter().map(|(t, a, b)| SegWord { text: t.to_string(), raw: t.to_string(), start: *a, end: *b, force: None }).collect();
        let rules = Rules::for_mode(Mode::Long);
        let pages = segment(&w, Mode::Long, &rules, 30.0, &mut |s: &str| s.chars().count() <= 42);
        let text: Vec<String> = pages.iter().map(|p| w[p.first..=p.last].iter().map(|x| x.text.as_str()).collect::<Vec<_>>().join(" ")).collect();
        assert_eq!(text, vec!["and of having nothing to do.", "Once or twice she had peeped into the book her sister was reading,"]);
    }

    fn words(text: &str, wps: f64) -> Vec<SegWord> {
        text.split_whitespace()
            .enumerate()
            .map(|(i, t)| {
                let s = i as f64 / wps;
                SegWord { text: t.into(), raw: t.into(), start: s, end: s + 0.8 / wps, force: None }
            })
            .collect()
    }

    /// Fits when the line is at most `n` characters (a stand-in for measuring).
    fn by_chars(n: usize) -> impl FnMut(&str) -> bool {
        move |s: &str| s.chars().count() <= n
    }

    fn page_texts(w: &[SegWord], pages: &[Page]) -> Vec<String> {
        pages.iter().map(|p| p.lines.iter().map(|(a, b)| join(&w[*a..=*b])).collect::<Vec<_>>().join(" / ")).collect()
    }

    #[test]
    fn long_pages_follow_the_netflix_rules() {
        let w = words(
            "Today we are going to look at how the river carves the valley. It takes millions of years, and the result is breathtaking. Let me show you the first example from the north side of the canyon.",
            2.5,
        );
        let rules = Rules::for_mode(Mode::Long);
        let pages = segment(&w, Mode::Long, &rules, 30.0, &mut by_chars(42));
        let texts = page_texts(&w, &pages);
        for (p, t) in pages.iter().zip(&texts) {
            assert!(p.lines.len() <= 2, "{t}");
            for (a, b) in &p.lines {
                assert!(join(&w[*a..=*b]).chars().count() <= 42, "{t}");
            }
            assert!(p.end - p.start <= 7.0 + 1e-9, "{t}");
            // Never end a page on a function word.
            assert!(!is_function(&w[p.last].raw) || p.last == w.len() - 1, "{t}");
        }
        // Sentence ends are page ends.
        assert!(texts.iter().any(|t| t.ends_with("valley.")), "{texts:?}");
        // Pages tile the words in order.
        for k in 1..pages.len() {
            assert_eq!(pages[k].first, pages[k - 1].last + 1);
            assert!(pages[k].start >= pages[k - 1].end - 1e-9);
        }
    }

    #[test]
    fn a_line_ends_with_its_sentence_also_after_a_small_word() {
        let rules = Rules { page_max: 20.0, ..Rules::for_mode(Mode::Long) };
        for (text, first) in [
            ("So who is the money for? How did this start?", "So who is the money for?"),
            ("So what do you burn it in? At home, or outside a shop,", "So what do you burn it in?"),
            ("Then the paper took over. A Tang dynasty writer,", "Then the paper took over."),
        ] {
            let w = words(text, 3.0);
            let (lines, _) = break_lines(&w, 0, w.len() - 1, &rules, Mode::Long, &mut by_chars(42)).expect("two lines");
            assert_eq!(join(&w[lines[0].0..=lines[0].1]), first);
        }
    }

    #[test]
    fn two_line_pages_are_bottom_heavy() {
        let w = words("I never thought that I would see the day when the whole town came together for this", 3.0);
        let rules = Rules { page_max: 20.0, ..Rules::for_mode(Mode::Long) };
        let pages = segment(&w, Mode::Long, &rules, 30.0, &mut by_chars(42));
        for p in pages.iter().filter(|p| p.lines.len() == 2) {
            let a = join(&w[p.lines[0].0..=p.lines[0].1]).chars().count();
            let b = join(&w[p.lines[1].0..=p.lines[1].1]).chars().count();
            assert!(a <= b + 6, "{a} {b}");
        }
    }

    #[test]
    fn short_pages_have_two_to_four_words_and_respect_the_measured_width() {
        let w = words("so here is the thing about making videos that people actually want to watch every single day", 3.0);
        let rules = Rules::for_mode(Mode::Short);
        let pages = segment(&w, Mode::Short, &rules, 30.0, &mut by_chars(18));
        let texts = page_texts(&w, &pages);
        for (p, t) in pages.iter().zip(&texts) {
            let n = p.last - p.first + 1;
            assert!((1..=4).contains(&n), "{t}");
            assert!(t.chars().count() <= 18, "{t}");
            assert!(!is_function(&w[p.last].raw) || p.last == w.len() - 1, "{texts:?}");
        }
        // A narrower (wider-font) width gives more, shorter pages.
        let narrow = segment(&w, Mode::Short, &rules, 30.0, &mut by_chars(11));
        assert!(narrow.len() > pages.len());
    }

    #[test]
    fn pauses_break_pages_and_hard_pauses_always_do() {
        let mut w = words("one two three four five six", 3.0);
        for x in w.iter_mut().skip(3) {
            x.start += 3.0;
            x.end += 3.0;
        }
        let rules = Rules::for_mode(Mode::Long);
        let pages = segment(&w, Mode::Long, &rules, 30.0, &mut by_chars(42));
        assert_eq!(pages.len(), 2);
        assert_eq!((pages[0].first, pages[0].last), (0, 2));
        // The first page lingers half a second, not into the pause.
        assert!((pages[0].end - (w[2].end + 0.5)).abs() < 1e-9);
    }

    #[test]
    fn page_times_join_short_gaps_and_keep_the_minimum_gap() {
        let w = words("alpha beta. gamma delta.", 2.0);
        let rules = Rules { words_max: 2, ..Rules::for_mode(Mode::Long) };
        let pages = segment(&w, Mode::Long, &rules, 30.0, &mut by_chars(42));
        assert_eq!(pages.len(), 2);
        let gap = 2.0 / 30.0;
        assert!((pages[0].end - (pages[1].start - gap)).abs() < 1e-9, "{pages:?}");
    }

    /// A short page that couldn't join on its first try is tried again after a
    /// later join changed its neighbour. (The width test here only lets the first page's words
    /// fit once the last page's have been measured: a stand-in for a page that fits only next
    /// to the joined one.)
    #[test]
    fn a_short_page_is_tried_again_after_a_later_join() {
        let raw = [("alpha", 0.0, 0.1), ("beta", 0.15, 1.0), ("gamma", 1.05, 3.4), ("zeta", 3.45, 3.6)];
        let w: Vec<SegWord> = raw.iter().map(|(t, a, b)| SegWord { text: t.to_string(), raw: t.to_string(), start: *a, end: *b, force: None }).collect();
        let rules = Rules { min_frames: 90, ..Rules::for_mode(Mode::Long) };
        let mut pages = vec![
            Page { first: 0, last: 0, lines: vec![(0, 0)], start: 0.0, end: 0.0 },
            Page { first: 1, last: 2, lines: vec![(1, 2)], start: 0.0, end: 0.0 },
            Page { first: 3, last: 3, lines: vec![(3, 3)], start: 0.0, end: 0.0 },
        ];
        time_pages(&w, &mut pages, &rules, 30.0);
        let short = |p: &Page| p.end - p.start < 3.0;
        assert!(short(&pages[0]) && !short(&pages[1]) && short(&pages[2]), "{pages:?}");
        let mut zeta = false;
        let mut fit = |s: &str| {
            zeta |= s.contains("zeta");
            !s.contains("alpha") || zeta
        };
        join_short_pages(&w, &mut pages, &rules, Mode::Long, 30.0, 0.0, &mut fit);
        assert_eq!(pages.len(), 1, "the first page joined on the second pass: {pages:?}");
        assert_eq!((pages[0].first, pages[0].last), (0, 3));
    }

    #[test]
    fn short_floor_scales_with_characters() {
        let w = vec![SegWord { text: "INCREDIBLE THINGS".into(), raw: "incredible things".into(), start: 0.0, end: 0.3, force: None }];
        let rules = Rules::for_mode(Mode::Short);
        let mut pages = vec![Page { first: 0, last: 0, lines: vec![(0, 0)], start: 0.0, end: 0.0 }];
        time_pages(&w, &mut pages, &rules, 30.0);
        assert!((pages[0].end - 17.0 / 30.0).abs() < 1e-9, "{:?}", pages[0]);
    }

    #[test]
    fn single_word_keys_merge_words_under_the_floor() {
        let w = vec![
            SegWord { text: "A".into(), raw: "a".into(), start: 0.0, end: 0.08, force: None },
            SegWord { text: "DOG".into(), raw: "dog".into(), start: 0.1, end: 0.5, force: None },
            SegWord { text: "RAN".into(), raw: "ran".into(), start: 0.6, end: 0.9, force: None },
        ];
        let rules = Rules::for_mode(Mode::SingleWord);
        let p = Page { first: 0, last: 2, lines: vec![(0, 2)], start: 0.0, end: 1.0 };
        assert_eq!(word_keys(&w, &p, &rules), vec![(0, 1, 0.0), (2, 2, 0.6)]);
    }

    #[test]
    fn cjk_tokens_join_without_spaces() {
        let w = vec![
            SegWord { text: "今日".into(), raw: "今日".into(), start: 0.0, end: 0.3, force: None },
            SegWord { text: "は".into(), raw: "は".into(), start: 0.3, end: 0.4, force: None },
            SegWord { text: "OK".into(), raw: "OK".into(), start: 0.4, end: 0.6, force: None },
        ];
        assert_eq!(join(&w), "今日は OK");
    }

    /// Per-character tokens, as Whisper gives Chinese and Japanese (0.2 s each).
    fn per_char(text: &str) -> Vec<SegWord> {
        text.chars()
            .enumerate()
            .map(|(i, c)| SegWord { text: c.to_string(), raw: c.to_string(), start: i as f64 * 0.2, end: i as f64 * 0.2 + 0.18, force: None })
            .collect()
    }

    /// Chinese captions break at punctuation first, keep lines to the 16 characters a
    /// line the subtitle standards give Chinese, never start a line with closing punctuation and
    /// never part a numeral from its counter ("四架", "38分").
    #[test]
    fn chinese_breaks_at_punctuation_and_keeps_numbers_whole() {
        let text = "今天上午十點我們看到總統專機抵達新加坡，現場有四架戰機護航，他在十點三十八分走下飛機向大家揮手致意。";
        let w = per_char(text);
        let rules = Rules::for_mode(Mode::Long);
        let pages = segment(&w, Mode::Long, &rules, 30.0, &mut by_chars(42));
        let mut ends: Vec<usize> = vec![];
        for p in &pages {
            for (a, b) in &p.lines {
                let line = join(&w[*a..=*b]);
                assert!(line.chars().count() <= 16, "{line}");
                assert!(!line.starts_with(['，', '。']), "{line}");
                assert!(!line.contains(' '), "{line}");
                ends.push(*b);
            }
        }
        let after = |i: usize| text.chars().nth(i).unwrap_or(' ');
        for e in &ends {
            assert!(!numeral(after(*e)) || after(*e + 1) == '，', "a break after the numeral {} ({:?})", after(*e), page_texts(&w, &pages));
        }
        // Both commas end a line or a page.
        for (i, c) in text.chars().enumerate() {
            if c == '，' {
                assert!(ends.contains(&i), "{:?}", page_texts(&w, &pages));
            }
        }
        // A number Whisper gave in pieces is one number again ("19" "5" "家" → "195家"); English
        // numbers keep their spaces.
        let mut pieces = per_char("總計");
        pieces.extend(["19", "5", "家", "媒", "體"].iter().map(|t| SegWord { text: t.to_string(), raw: t.to_string(), start: 0.0, end: 0.1, force: None }));
        assert_eq!(join(&pieces), "總計195家媒體");
        assert_eq!(join(&words("we counted 19 5 times", 2.0)), "we counted 19 5 times");
        // Short captions of Chinese show a few characters, not three.
        let short = segment(&w, Mode::Short, &Rules::for_mode(Mode::Short), 30.0, &mut by_chars(42));
        assert!(short.iter().map(|p| p.last - p.first + 1).sum::<usize>() / short.len() >= 4, "{:?}", page_texts(&w, &short));
    }

    /// Korean keeps its spaces; Thai joins without them and never breaks inside a letter
    /// (a vowel sign that came as a token of its own); Arabic and Devanagari words don't panic.
    #[test]
    fn other_scripts_join_and_break_as_they_are_written() {
        let ko: Vec<SegWord> = ["안녕하세요", "여러분", "반갑습니다"]
            .iter()
            .enumerate()
            .map(|(i, t)| SegWord { text: t.to_string(), raw: t.to_string(), start: i as f64, end: i as f64 + 0.8, force: None })
            .collect();
        assert_eq!(join(&ko), "안녕하세요 여러분 반갑습니다");
        // "สวัสดี" as Whisper may split it: a base letter, then its vowel sign alone.
        let th: Vec<SegWord> = ["ส", "ว", "\u{0E31}", "ส", "ด", "\u{0E35}", "ครับ"]
            .iter()
            .enumerate()
            .map(|(i, t)| SegWord { text: t.to_string(), raw: t.to_string(), start: i as f64 * 0.2, end: i as f64 * 0.2 + 0.15, force: None })
            .collect();
        assert_eq!(join(&th), "สวัสดีครับ");
        assert!(same_cluster("ก", "\u{0E31}"));
        // One character a line: every break falls between whole letters.
        let pages = segment(&th, Mode::Long, &Rules::for_mode(Mode::Long), 30.0, &mut by_chars(2));
        for p in &pages {
            for (a, _) in &p.lines {
                assert!(*a == 0 || !same_cluster(&th[a - 1].text, &th[*a].text), "{:?}", page_texts(&th, &pages));
            }
        }
        for text in ["مرحبا بكم في الأخبار", "नमस्ते आप कैसे हैं"] {
            let w = words(text, 2.0);
            let pages = segment(&w, Mode::Short, &Rules::for_mode(Mode::Short), 30.0, &mut by_chars(10));
            assert_eq!(pages.last().map(|p| p.last), Some(w.len() - 1));
        }
    }

    #[test]
    fn a_word_too_wide_still_gets_a_page() {
        let w = words("supercalifragilisticexpialidocious", 1.0);
        let pages = segment(&w, Mode::Short, &Rules::for_mode(Mode::Short), 30.0, &mut by_chars(10));
        assert_eq!(pages.len(), 1);
    }

    #[test]
    fn hand_splits_and_merges_are_kept() {
        let mut w = words("one two three four five six seven eight", 3.0);
        let rules = Rules::for_mode(Mode::Long);
        assert_eq!(segment(&w, Mode::Long, &rules, 30.0, &mut by_chars(42)).len(), 1);
        w[3].force = Some(true);
        let pages = segment(&w, Mode::Long, &rules, 30.0, &mut by_chars(42));
        assert_eq!(pages.iter().map(|p| (p.first, p.last)).collect::<Vec<_>>(), vec![(0, 2), (3, 7)]);
        // A merge forbids every break inside the merged words.
        let mut w = words("one. two. three.", 3.0);
        let short = Rules::for_mode(Mode::Short);
        assert_eq!(segment(&w, Mode::Short, &short, 30.0, &mut by_chars(40)).len(), 3);
        for x in w.iter_mut().skip(1) {
            x.force = Some(false);
        }
        assert_eq!(segment(&w, Mode::Short, &short, 30.0, &mut by_chars(40)).len(), 1);
        // A merge that can't fit a line is dropped, the words stay.
        let mut w = words("a merged block much wider than one short line", 3.0);
        for x in w.iter_mut().skip(1) {
            x.force = Some(false);
        }
        let pages = segment(&w, Mode::Short, &short, 30.0, &mut by_chars(20));
        assert!(pages.len() > 1);
        assert_eq!(pages.last().map(|p| p.last), Some(w.len() - 1));
    }

    /// A merge is the user's choice: the merged words share a page past
    /// Short's word limit when the line fits; a merge that can't fit is dropped alone and the
    /// run's other hand splits hold.
    #[test]
    fn merges_hold_past_the_word_limit_and_only_impossible_ones_drop() {
        let rules = Rules::for_mode(Mode::Short);
        let mut w = words("we do it and protecting. then more words come here", 3.0);
        for x in &mut w[1..=4] {
            x.force = Some(false);
        }
        assert!(5 > rules.words_max as usize);
        let pages = segment(&w, Mode::Short, &rules, 30.0, &mut by_chars(24));
        assert_eq!(page_texts(&w, &pages)[0], "we do it and protecting.", "{:?}", page_texts(&w, &pages));
        // Too wide for a line: the merge goes, a hand split elsewhere in the run stays.
        let plain = segment(&words("we do it and protecting. then more words come here", 3.0), Mode::Short, &rules, 30.0, &mut by_chars(18));
        assert!(!plain.iter().any(|p| p.first == 9), "{:?}", plain);
        w[9].force = Some(true);
        let pages = segment(&w, Mode::Short, &rules, 30.0, &mut by_chars(18));
        assert!(pages.iter().any(|p| p.first == 9), "the split holds: {:?}", page_texts(&w, &pages));
        assert!(!pages.iter().any(|p| p.first == 0 && p.last == 4));
        assert_eq!(merged_blocks(&w), vec![(0, 4)]);
    }

    /// A 2-frame page joins its neighbour under Short's minimum caption
    /// length; without a minimum (old tracks) the pages are unchanged; a hand split holds.
    #[test]
    fn a_page_under_the_minimum_length_joins_its_neighbour() {
        let raw = [("Yes.", 0.0, 0.05), ("we", 0.07, 0.2), ("did", 0.22, 0.4), ("it", 0.42, 0.6), ("again", 0.62, 0.9), ("today.", 0.92, 1.3)];
        let mut w: Vec<SegWord> = raw.iter().map(|(t, a, b)| SegWord { text: t.to_string(), raw: t.to_string(), start: *a, end: *b, force: None }).collect();
        let old = Rules { min_frames: 0, ..Rules::for_mode(Mode::Short) };
        let pages = segment(&w, Mode::Short, &old, 30.0, &mut by_chars(24));
        assert_eq!(page_texts(&w, &pages)[0], "Yes.", "{:?}", page_texts(&w, &pages));
        assert!((pages[0].end - pages[0].start) * 30.0 < 3.0, "a 2-frame page: {:?}", pages[0]);
        let rules = Rules::for_mode(Mode::Short);
        assert_eq!(rules.min_frames, 8);
        let pages = segment(&w, Mode::Short, &rules, 30.0, &mut by_chars(24));
        assert!(page_texts(&w, &pages)[0].starts_with("Yes. we"), "{:?}", page_texts(&w, &pages));
        assert!(pages.iter().all(|p| (p.end - p.start) * 30.0 >= 8.0 - 1e-6 || p.last == w.len() - 1), "{pages:?}");
        // A hand split before "we" is kept.
        w[1].force = Some(true);
        let pages = segment(&w, Mode::Short, &rules, 30.0, &mut by_chars(24));
        assert_eq!(page_texts(&w, &pages)[0], "Yes.");
    }

    /// Continuous speech cut into pages of 2 words (a pause of 0.1 s between them,
    /// well under the join gap).
    fn talk() -> (Vec<SegWord>, Rules) {
        let w = words("one two three four five six seven eight nine ten eleven twelve", 2.5);
        (w, Rules { words_max: 4, words_target: 4, page_max: 20.0, ..Rules::for_mode(Mode::Short) })
    }

    /// `cut_keeps_todays_times`: no overlap is `segment`, to the second.
    #[test]
    fn cut_keeps_todays_times() {
        let (w, rules) = talk();
        let plain = segment(&w, Mode::Short, &rules, 30.0, &mut by_chars(24));
        assert!(plain.len() >= 3, "{plain:?}");
        let same = segment_overlap(&w, Mode::Short, &rules, 30.0, 0.0, &mut by_chars(24));
        assert_eq!(same, plain);
        for k in 1..plain.len() {
            assert!(plain[k].start >= plain[k - 1].end, "pages never overlap without a transition: {plain:?}");
        }
        // `time_pages` and `time_pages_overlap(.., 0.0)` are one function.
        let mut a = plain.clone();
        let mut b = plain.clone();
        time_pages(&w, &mut a, &rules, 30.0);
        time_pages_overlap(&w, &mut b, &rules, 30.0, 0.0);
        assert_eq!(a, b);
    }

    /// `pages_overlap_by_the_transition`: every page that runs on to the next ends
    /// `overlap` after the next starts, capped at a third of either page; the last page and the
    /// ones before a long pause end as before.
    #[test]
    fn pages_overlap_by_the_transition() {
        let (w, rules) = talk();
        let plain = segment(&w, Mode::Short, &rules, 30.0, &mut by_chars(24));
        let ov = 0.2;
        let over = segment_overlap(&w, Mode::Short, &rules, 30.0, ov, &mut by_chars(24));
        assert_eq!(over.len(), plain.len());
        for k in 0..over.len() {
            assert_eq!((over[k].first, over[k].last, over[k].start), (plain[k].first, plain[k].last, plain[k].start), "the pages are the same");
        }
        for k in 0..over.len() - 1 {
            let third = ((plain[k].end - plain[k].start).min(plain[k + 1].end - plain[k + 1].start)) / 3.0;
            let want = ov.min(third);
            assert!((over[k].end - (over[k + 1].start + want)).abs() < 1e-9, "page {k} ends {want} after the next starts: {over:?}");
            assert!(over[k].end > over[k + 1].start, "overlapping");
        }
        // The last page has no successor: unchanged.
        assert_eq!(over.last().map(|p| p.end), plain.last().map(|p| p.end));
        // A huge overlap is capped at a third of the shorter page.
        let big = segment_overlap(&w, Mode::Short, &rules, 30.0, 100.0, &mut by_chars(24));
        for k in 0..big.len() - 1 {
            let third = ((plain[k].end - plain[k].start).min(plain[k + 1].end - plain[k + 1].start)) / 3.0;
            assert!((big[k].end - big[k + 1].start - third).abs() < 1e-9);
        }
        // A pause longer than the join gap: no overlap across it.
        let mut gapped = w.clone();
        for x in gapped.iter_mut().skip(6) {
            x.start += 5.0;
            x.end += 5.0;
        }
        let pages = segment_overlap(&gapped, Mode::Short, &rules, 30.0, ov, &mut by_chars(24));
        for k in 0..pages.len() - 1 {
            let joined = gapped[pages[k + 1].first].start - gapped[pages[k].last].end < rules.join_gap;
            assert_eq!(pages[k].end > pages[k + 1].start, joined, "page {k}: {pages:?}");
        }
    }
}
