//! How a track's words are shown: numbers as digits, masked swearing and the
//! punctuation kept. Display only: the stored words never change, so switching an option back
//! restores them (everything here works on the text of the words as the sync reads them).
//!
//! English first: other languages' number words and swear lists are later options.

use effectcraft_project::captions::{CaptionTrack, Numbers, Profanity, PunctuationMode, TextFormat};

/// Which punctuation the shown words keep (the track's rule and its format together).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Punct {
    Full,
    Off,
    /// Only the marks that end a sentence.
    EndOfSentence,
}

/// The punctuation `track` shows: `format.punctuation` On follows the track's rule
/// (`Rules::punctuation`, off in Single word mode), the other choices override it.
pub fn punct_of(track: &CaptionTrack) -> Punct {
    match track.format.punctuation {
        PunctuationMode::On if track.rules.punctuation => Punct::Full,
        PunctuationMode::On | PunctuationMode::Off => Punct::Off,
        PunctuationMode::EndOfSentence => Punct::EndOfSentence,
    }
}

/// One shown item: words `first..=last` of the stream written as `text` (their punctuation kept
/// on it; the display step removes it where the track hides it).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Item {
    pub first: usize,
    pub last: usize,
    pub text: String,
    /// A swear word was masked (Bleep adds a marker at it).
    pub masked: bool,
}

/// Whether `raw` ends a sentence: its trailing punctuation holds a full stop, `?` or `!`.
pub fn ends_sentence(raw: &str) -> bool {
    raw.trim_end_matches(|c: char| c.is_alphanumeric() || c.is_whitespace()).chars().any(|c| matches!(c, '.' | '?' | '!' | '…' | '。' | '？' | '！'))
        && !raw.chars().all(|c| !c.is_alphanumeric() && c != '.' && c != '?' && c != '!' && c != '…' && c != '。' && c != '？' && c != '！') // a lone "-" or quote isn't a sentence
}

/// The shown items of a stream's words `raw` under `f`. `group[i]` is word `i`'s look: words of
/// different looks are never joined into one item. With the default format every word is its own
/// item and its text is unchanged.
pub fn plan(raw: &[&str], group: &[usize], f: &TextFormat) -> Vec<Item> {
    let mut items: Vec<Item> = vec![];
    let mut i = 0;
    while i < raw.len() {
        if f.numbers == Numbers::Digits
            && let Some((last, text)) = number_at(raw, group, i)
        {
            // An item is one word of the caption's text: the active word,
            // emphasis and box selectors count whitespace-separated words, one per item. "3:30 PM",
            // "5 PM" and "5 o'clock" are two items: the number, and the last word ("pm", "o'clock").
            if last > i
                && let Some((num, tail)) = text.rsplit_once(' ')
            {
                items.push(Item { first: i, last: last - 1, text: num.to_string(), masked: false });
                items.push(Item { first: last, last, text: tail.to_string(), masked: false });
                i = last + 1;
                continue;
            }
            items.push(Item { first: i, last, text, masked: false });
            i = last + 1;
            continue;
        }
        items.push(Item { first: i, last: i, text: raw.get(i).copied().unwrap_or("").to_string(), masked: false });
        i += 1;
    }
    if f.profanity != Profanity::Show {
        for it in items.iter_mut().filter(|it| it.first == it.last) {
            if let Some(masked) = mask(&it.text) {
                it.text = masked;
                it.masked = true;
            }
        }
    }
    items
}

// ---------------------------------------------------------------- profanity

/// The small built-in list (lower case; no list beyond it is shipped).
const SWEARS: &[&str] = &[
    "fuck",
    "fucks",
    "fucked",
    "fucker",
    "fuckers",
    "fucking",
    "fuckin",
    "motherfucker",
    "motherfuckers",
    "motherfucking",
    "shit",
    "shits",
    "shitty",
    "shitting",
    "bullshit",
    "bitch",
    "bitches",
    "bitching",
    "asshole",
    "assholes",
    "bastard",
    "bastards",
    "cunt",
    "cunts",
    "dickhead",
    "dickheads",
    "pussy",
    "whore",
    "slut",
    "wanker",
    "twat",
    "goddamn",
    "goddamned",
];

/// `text` as `f***` if its word is on the list (punctuation round it stays); else `None`.
fn mask(text: &str) -> Option<String> {
    let (lead, core, trail) = split(text);
    let key = core.to_lowercase().replace('’', "'");
    if !SWEARS.contains(&key.as_str()) {
        return None;
    }
    let mut chars = core.chars();
    let first = chars.next()?;
    Some(format!("{lead}{first}{}{trail}", "*".repeat(chars.count())))
}

// ---------------------------------------------------------------- numbers

/// `text` as (leading punctuation, the word, trailing punctuation).
fn split(text: &str) -> (&str, &str, &str) {
    let a = text.find(|c: char| c.is_alphanumeric()).unwrap_or(text.len());
    let b = text.rfind(|c: char| c.is_alphanumeric()).map_or(a, |i| i + text[i..].chars().next().map_or(1, char::len_utf8)).max(a);
    (text.get(..a).unwrap_or(""), text.get(a..b).unwrap_or(""), text.get(b..).unwrap_or(""))
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    Unit,
    Teen,
    Tens,
    Hundred,
    Scale,
}

/// A number word: (its value, its kind).
fn atom(w: &str) -> Option<(u64, Kind)> {
    const UNITS: [&str; 20] = [
        "zero",
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
        "ten",
        "eleven",
        "twelve",
        "thirteen",
        "fourteen",
        "fifteen",
        "sixteen",
        "seventeen",
        "eighteen",
        "nineteen",
    ];
    const TENS: [&str; 8] = ["twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"];
    if let Some(n) = UNITS.iter().position(|u| *u == w) {
        return Some((n as u64, if n < 10 { Kind::Unit } else { Kind::Teen }));
    }
    if let Some(n) = TENS.iter().position(|u| *u == w) {
        return Some((n as u64 * 10 + 20, Kind::Tens));
    }
    match w {
        "hundred" => Some((100, Kind::Hundred)),
        "thousand" => Some((1_000, Kind::Scale)),
        "million" => Some((1_000_000, Kind::Scale)),
        "billion" => Some((1_000_000_000, Kind::Scale)),
        _ => None,
    }
}

/// The lower-case words of a token's core: `twenty-five` is two.
fn atoms(core: &str) -> Vec<String> {
    core.to_lowercase().replace('’', "'").split('-').map(str::to_string).collect()
}

/// The state of a number being read.
#[derive(Default)]
struct Reading {
    total: u64,
    cur: u64,
    last: Option<Kind>,
    /// Number words taken so far.
    n: usize,
}

impl Reading {
    /// Take `a` if it continues the number.
    fn feed(&mut self, a: (u64, Kind)) -> bool {
        let (v, k) = a;
        let ok = match k {
            Kind::Unit => v > 0 && matches!(self.last, None | Some(Kind::Tens | Kind::Hundred | Kind::Scale)) || (v == 0 && self.last.is_none()),
            Kind::Teen | Kind::Tens => matches!(self.last, None | Some(Kind::Hundred | Kind::Scale)),
            Kind::Hundred => matches!(self.last, Some(Kind::Unit | Kind::Teen)) && self.cur > 0 && self.cur < 100,
            Kind::Scale => self.cur > 0 && self.cur < 1000 && matches!(self.last, Some(Kind::Unit | Kind::Teen | Kind::Tens | Kind::Hundred)),
        };
        if !ok || (self.last == Some(Kind::Tens) && k == Kind::Unit && !self.cur.is_multiple_of(10)) {
            return false;
        }
        match k {
            Kind::Unit | Kind::Teen | Kind::Tens => self.cur += v,
            Kind::Hundred => self.cur *= 100,
            Kind::Scale => {
                self.total += self.cur * v;
                self.cur = 0;
            }
        }
        self.last = Some(k);
        self.n += 1;
        true
    }

    fn value(&self) -> u64 {
        self.total + self.cur
    }
}

/// A number starting at token `i`: (index of its last token, value, whether it was spelt in
/// words).
struct Num {
    last: usize,
    value: u64,
    /// Decimal digits after a "point" (or in a digit token), without the dot.
    frac: Option<String>,
    words: bool,
    /// A lone word of Unit / Teen / Tens kind (a year may start with it).
    single: bool,
}

/// Whether a word (without punctuation) is a number: digits, or a number word
/// (`seven`, `twenty-five`, `hundred`, `percent`).
pub fn is_number(core: &str) -> bool {
    if digit_token(core).is_some() {
        return true;
    }
    let lower = core.to_lowercase();
    lower == "percent" || (!lower.is_empty() && atoms(&lower).iter().all(|a| atom(a).is_some()))
}

fn digit_token(core: &str) -> Option<(u64, Option<String>)> {
    let (int, frac) = match core.split_once('.') {
        Some((a, b)) => (a, Some(b)),
        None => (core, None),
    };
    let clean: String = int.chars().filter(|c| *c != ',').collect();
    if clean.is_empty() || !clean.chars().all(|c| c.is_ascii_digit()) || clean.len() > 15 {
        return None;
    }
    if let Some(f) = frac
        && (f.is_empty() || !f.chars().all(|c| c.is_ascii_digit()))
    {
        return None;
    }
    Some((clean.parse().ok()?, frac.map(str::to_string)))
}

fn core_of<'a>(raw: &[&'a str], k: usize) -> &'a str {
    raw.get(k).map_or("", |t| split(t).1)
}

/// Read a number at `i`; tokens of other groups end it.
fn read_number(raw: &[&str], group: &[usize], i: usize) -> Option<Num> {
    let same = |k: usize| group.get(k).is_some_and(|g| group.get(i) == Some(g));
    let core = core_of(raw, i);
    if let Some((value, frac)) = digit_token(core) {
        // A digit token ends the number at its punctuation ("5," ends it).
        return Some(Num { last: i, value, frac, words: false, single: false });
    }
    let mut r = Reading::default();
    let mut last = None;
    let mut k = i;
    while k < raw.len() && same(k) {
        if k > i && ends_phrase(raw.get(k - 1).copied().unwrap_or("")) {
            break;
        }
        let parts = atoms(core_of(raw, k));
        // "and" between a hundred / thousand and what follows belongs to the number.
        if parts == ["and"] && matches!(r.last, Some(Kind::Hundred | Kind::Scale)) && same(k + 1) {
            let next = atoms(core_of(raw, k + 1));
            if next.first().and_then(|a| atom(a)).is_some_and(|(_, kind)| matches!(kind, Kind::Unit | Kind::Teen | Kind::Tens)) {
                k += 1;
                continue;
            }
            break;
        }
        let mut snap = Reading { total: r.total, cur: r.cur, last: r.last, n: r.n };
        let ok = !parts.is_empty() && parts.iter().all(|p| atom(p).is_some_and(|a| snap.feed(a)));
        if !ok {
            break;
        }
        r = snap;
        last = Some(k);
        k += 1;
    }
    let last = last?;
    let single = r.n == 1 && matches!(r.last, Some(Kind::Unit | Kind::Teen | Kind::Tens));
    // "point" and digits after: three point five.
    let mut frac = None;
    let mut end = last;
    if !ends_phrase(raw.get(last).copied().unwrap_or("")) && same(last + 1) && core_of(raw, last + 1).eq_ignore_ascii_case("point") {
        let mut digits = String::new();
        let mut j = last + 2;
        while same(j) && !ends_phrase(raw.get(j.wrapping_sub(1)).copied().unwrap_or("")) {
            match atom(&core_of(raw, j).to_lowercase()) {
                Some((v, Kind::Unit)) => digits.push_str(&v.to_string()),
                _ => break,
            }
            j += 1;
        }
        if !digits.is_empty() {
            frac = Some(digits);
            end = j - 1;
        }
    }
    Some(Num { last: end, value: r.value(), frac, words: true, single: single && end == last })
}

/// Whether a token's trailing punctuation ends the phrase (a comma or full stop between two
/// number words: "five, six" is two numbers).
fn ends_phrase(tok: &str) -> bool {
    !split(tok).2.is_empty()
}

fn with_commas(v: u64) -> String {
    let s = v.to_string();
    if v < 1000 {
        return s;
    }
    let mut out = String::new();
    for (k, c) in s.chars().enumerate() {
        if k > 0 && (s.len() - k).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}

fn digits(n: &Num) -> String {
    let mut s = with_commas(n.value);
    if let Some(f) = &n.frac {
        s.push('.');
        s.push_str(f);
    }
    s
}

fn period(core: &str) -> Option<&'static str> {
    match core.to_lowercase().as_str() {
        "am" | "a.m" => Some("AM"),
        "pm" | "p.m" => Some("PM"),
        _ => None,
    }
}

/// `h:mm` with an hour of 1-12 and minutes 00-59.
fn is_clock(core: &str) -> bool {
    let Some((h, m)) = core.split_once(':') else { return false };
    let digits = |s: &str| !s.is_empty() && s.chars().all(|c| c.is_ascii_digit());
    digits(h) && h.len() <= 2 && m.len() == 2 && digits(m) && h.parse::<u32>().is_ok_and(|v| (1..=12).contains(&v)) && m.parse::<u32>().is_ok_and(|v| v < 60)
}

/// `tokens[from..=to]` written as `body`, with the first token's leading punctuation and the
/// last one's trailing punctuation.
fn wrap(raw: &[&str], from: usize, to: usize, body: &str) -> String {
    let lead = raw.get(from).map_or("", |t| split(t).0);
    let trail = raw.get(to).map_or("", |t| split(t).2);
    format!("{lead}{body}{trail}")
}

/// The digits the words starting at `i` are written as: (last token, text).
fn number_at(raw: &[&str], group: &[usize], i: usize) -> Option<(usize, String)> {
    let same = |k: usize| group.get(k).is_some_and(|g| group.get(i) == Some(g));
    // A time in digits ("4:30", as editing a shown "3:30 PM" stores it)
    // before am / pm: its period is written like a spoken time's.
    let core = core_of(raw, i);
    if is_clock(core)
        && !ends_phrase(raw.get(i).copied().unwrap_or(""))
        && same(i + 1)
        && let Some(p) = period(core_of(raw, i + 1))
    {
        return Some((i + 1, wrap(raw, i, i + 1, &format!("{core} {p}"))));
    }
    // "oh five" in a year or a time.
    let n = read_number(raw, group, i)?;
    let after = n.last + 1;
    let open = !ends_phrase(raw.get(n.last).copied().unwrap_or(""));
    let next = if open && same(after) { core_of(raw, after).to_lowercase() } else { String::new() };
    // Percent and money: always digits.
    {
        match next.as_str() {
            "percent" => return Some((after, wrap(raw, i, after, &format!("{}%", digits(&n))))),
            "dollars" | "dollar" => return Some((after, wrap(raw, i, after, &format!("${}", digits(&n))))),
            "pounds" | "pound" if n.words => return Some((after, wrap(raw, i, after, &format!("£{}", digits(&n))))),
            "euros" | "euro" => return Some((after, wrap(raw, i, after, &format!("€{}", digits(&n))))),
            "cents" | "cent" => return Some((after, wrap(raw, i, after, &format!("{}¢", digits(&n))))),
            "o'clock" if n.frac.is_none() && (1..=12).contains(&n.value) => return Some((after, wrap(raw, i, after, &format!("{} o'clock", n.value)))),
            _ => {}
        }
    }
    if n.frac.is_none() && (1..=12).contains(&n.value) {
        // A time: "<hour> <minutes> am|pm" or "<hour> am|pm".
        if let Some(p) = period(&next) {
            return Some((after, wrap(raw, i, after, &format!("{} {p}", n.value))));
        }
        if open
            && same(after)
            && let Some((mins, last)) = minutes(raw, group, after)
        {
            let tail = last + 1;
            if !ends_phrase(raw.get(last).copied().unwrap_or(""))
                && same(tail)
                && let Some(p) = period(core_of(raw, tail))
            {
                return Some((tail, wrap(raw, i, tail, &format!("{}:{mins:02} {p}", n.value))));
            }
        }
    }
    // A year: "nineteen eighty four", "twenty twenty four", "nineteen oh five".
    if n.words
        && n.single
        && n.frac.is_none()
        && (13..=20).contains(&n.value)
        && open
        && same(after)
        && let Some((tail, low)) = year_tail(raw, group, after)
    {
        return Some((tail, wrap(raw, i, tail, &(n.value * 100 + low).to_string())));
    }
    // Everything else: from ten up as digits, one to nine stay words.
    if n.words && (n.value >= 10 || n.frac.is_some()) {
        return Some((n.last, wrap(raw, i, n.last, &digits(&n))));
    }
    None
}

/// Minutes after an hour: a number of 10-59 (one or two tokens) or "oh" and a digit word.
fn minutes(raw: &[&str], group: &[usize], at: usize) -> Option<(u64, usize)> {
    if core_of(raw, at).eq_ignore_ascii_case("oh")
        && group.get(at + 1) == group.get(at)
        && let Some((v, Kind::Unit)) = atom(&core_of(raw, at + 1).to_lowercase())
        && v > 0
    {
        return Some((v, at + 1));
    }
    let n = read_number(raw, group, at)?;
    ((10..=59).contains(&n.value) && n.words && n.frac.is_none()).then_some((n.value, n.last))
}

/// The last two digits of a year after its first two: (last token, value).
fn year_tail(raw: &[&str], group: &[usize], at: usize) -> Option<(usize, u64)> {
    if core_of(raw, at).eq_ignore_ascii_case("oh")
        && group.get(at + 1) == group.get(at)
        && let Some((v, Kind::Unit)) = atom(&core_of(raw, at + 1).to_lowercase())
        && v > 0
    {
        return Some((at + 1, v));
    }
    let n = read_number(raw, group, at)?;
    ((10..=99).contains(&n.value) && n.words && n.frac.is_none()).then_some((n.last, n.value))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shown(text: &str, numbers: Numbers, profanity: Profanity) -> Vec<String> {
        let raw: Vec<&str> = text.split_whitespace().collect();
        let group = vec![0; raw.len()];
        plan(&raw, &group, &TextFormat { numbers, profanity, punctuation: PunctuationMode::On }).into_iter().map(|i| i.text).collect()
    }

    fn digits_of(text: &str) -> String {
        shown(text, Numbers::Digits, Profanity::Show).join(" ")
    }

    #[test]
    fn the_default_format_changes_nothing() {
        let text = "twenty five percent of fucking people, 5 o'clock.";
        let raw: Vec<&str> = text.split_whitespace().collect();
        let items = plan(&raw, &vec![0; raw.len()], &TextFormat::default());
        assert_eq!(items.len(), raw.len());
        assert!(items.iter().enumerate().all(|(k, i)| (i.first, i.last, i.text.as_str(), i.masked) == (k, k, raw[k], false)));
    }

    #[test]
    fn spoken_numbers_become_digits() {
        assert_eq!(digits_of("twenty five percent"), "25%");
        assert_eq!(digits_of("Twenty-five percent."), "25%.");
        assert_eq!(digits_of("it costs five dollars"), "it costs $5");
        assert_eq!(digits_of("about three point five percent"), "about 3.5%");
        assert_eq!(digits_of("one hundred and five people"), "105 people");
        assert_eq!(digits_of("two thousand twenty four"), "2,024");
        assert_eq!(digits_of("a million"), "a million", "no number before the scale word: left alone");
        assert_eq!(digits_of("three million two hundred thousand"), "3,200,000");
        assert_eq!(digits_of("fifty cents"), "50¢");
        assert_eq!(digits_of("25 percent"), "25%");
    }

    #[test]
    fn one_to_nine_stay_spelt_out_and_ten_up_is_digits() {
        assert_eq!(digits_of("I have five apples and twelve pears"), "I have five apples and 12 pears");
        assert_eq!(digits_of("one of them"), "one of them");
        assert_eq!(digits_of("ten, five, six"), "10, five, six", "a comma ends a number");
    }

    #[test]
    fn times_and_years() {
        assert_eq!(digits_of("at three thirty pm sharp"), "at 3:30 PM sharp");
        assert_eq!(digits_of("at five pm."), "at 5 PM.");
        assert_eq!(digits_of("at five oh five a.m."), "at 5:05 AM.");
        assert_eq!(digits_of("at ten o'clock"), "at 10 o'clock");
        assert_eq!(digits_of("at five o'clock"), "at 5 o'clock");
        assert_eq!(digits_of("in nineteen eighty four"), "in 1984");
        assert_eq!(digits_of("in twenty twenty four."), "in 2024.");
        assert_eq!(digits_of("in nineteen oh five"), "in 1905");
        // A time an edit stored in digits keeps its period in capitals.
        assert_eq!(digits_of("at 4:30 pm."), "at 4:30 PM.");
        assert_eq!(digits_of("at 14:30 pm"), "at 14:30 pm");
    }

    /// No item's text holds a space: the caption's word selectors count one
    /// word per item ("sharp" after "3:30 PM" was the active / emphasised word one too early).
    #[test]
    fn a_time_is_two_items_so_each_item_is_one_word() {
        let raw: Vec<&str> = "at three thirty pm sharp, five o'clock and 5 pm.".split_whitespace().collect();
        let items = plan(&raw, &vec![0; raw.len()], &TextFormat { numbers: Numbers::Digits, ..Default::default() });
        assert!(items.iter().all(|i| !i.text.contains(char::is_whitespace)), "{items:?}");
        let got: Vec<(usize, usize, &str)> = items.iter().map(|i| (i.first, i.last, i.text.as_str())).collect();
        assert_eq!(
            got,
            [(0, 0, "at"), (1, 2, "3:30"), (3, 3, "PM"), (4, 4, "sharp,"), (5, 5, "5"), (6, 6, "o'clock"), (7, 7, "and"), (8, 8, "5"), (9, 9, "PM.")]
        );
    }

    #[test]
    fn words_of_different_looks_are_not_joined() {
        let raw = ["twenty", "five", "percent"];
        let items = plan(&raw, &[0, 1, 1], &TextFormat { numbers: Numbers::Digits, ..Default::default() });
        assert_eq!(items.iter().map(|i| (i.first, i.last, i.text.as_str())).collect::<Vec<_>>(), [(0, 0, "20"), (1, 2, "5%")]);
    }

    #[test]
    fn swearing_is_masked_and_marked() {
        let raw = ["What", "the", "Fuck,", "this", "is", "bullshit."];
        let f = |p| plan(&raw, &[0; 6], &TextFormat { profanity: p, ..Default::default() });
        assert_eq!(f(Profanity::Show).iter().map(|i| i.text.as_str()).collect::<Vec<_>>(), raw);
        let masked = f(Profanity::Mask);
        assert_eq!(masked.iter().map(|i| i.text.as_str()).collect::<Vec<_>>(), ["What", "the", "F***,", "this", "is", "b*******."]);
        assert_eq!(masked.iter().filter(|i| i.masked).count(), 2);
        assert_eq!(shown("fuck", Numbers::AsSpoken, Profanity::Mask), ["f***"]);
    }

    #[test]
    fn sentence_ends() {
        assert!(ends_sentence("done."));
        assert!(ends_sentence("really?!"));
        assert!(ends_sentence("done.\""));
        assert!(!ends_sentence("done,"));
        assert!(!ends_sentence("done"));
        assert!(!ends_sentence("-"));
    }
}
