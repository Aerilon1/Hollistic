//! Numbers spelled out for the aligner only (English): the aligner's alphabet has
//! no digits, so "1900s." would otherwise be aligned by its one letter ("s") and squeeze the
//! words after it. A token such as "$5", "20%", "3rd", "1999", "1900s", "7:30" or "3.5" is read
//! as it is usually spoken ("five dollars", "twenty percent", "third", "nineteen ninety nine",
//! "nineteen hundreds", "seven thirty", "three point five"); the aligned span still belongs to
//! the displayed token (its stored text never changes). A token the table doesn't know gives
//! `None`, and the caller keeps the transcriber's own time for it.

const ONES: [&str; 20] = [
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
const TENS: [&str; 10] = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"];
const SCALES: [(u64, &str); 4] = [(1_000_000_000_000, "trillion"), (1_000_000_000, "billion"), (1_000_000, "million"), (1_000, "thousand")];

fn one(n: u64) -> &'static str {
    usize::try_from(n).ok().and_then(|i| ONES.get(i)).copied().unwrap_or("")
}

fn ten(n: u64) -> &'static str {
    usize::try_from(n).ok().and_then(|i| TENS.get(i)).copied().unwrap_or("")
}

/// Whether numbers in `language` (a Whisper code or name; `None` = unknown) are spelled out.
pub fn supported(language: Option<&str>) -> bool {
    match language {
        None => true,
        Some(l) => {
            let l = l.trim().to_ascii_lowercase();
            l.is_empty() || l == "en" || l.starts_with("en-") || l.starts_with("en_") || l == "english"
        }
    }
}

/// Characters whose loss makes a token's leftover letters meaningless to the aligner.
pub fn is_spoken_symbol(c: char) -> bool {
    c.is_ascii_digit() || "$€£¥%&@+#=°".contains(c)
}

/// The spoken form of `token` (lower case, words separated by spaces) when it holds a number or
/// a spoken symbol the table knows; `None` otherwise.
pub fn verbalise(token: &str) -> Option<String> {
    let t = token.trim_start_matches(|c: char| "\"“”‘([{¿¡".contains(c)).trim_end_matches(|c: char| ".,;:!?\"“”’)]}…".contains(c));
    if t.is_empty() || !t.chars().any(is_spoken_symbol) {
        return None;
    }
    if let Some(s) = whole(t) {
        return Some(s);
    }
    // Parts joined by hyphens or slashes ("COVID-19", "24/7", "R&D"): each part on its own.
    if t.contains(['-', '/', '&', '+', '@']) {
        let mut out: Vec<String> = vec![];
        let mut part = String::new();
        let flush = |part: &mut String, out: &mut Vec<String>| -> Option<()> {
            if !part.is_empty() {
                out.push(if part.chars().any(is_spoken_symbol) { whole(part)? } else { part.to_lowercase() });
                part.clear();
            }
            Some(())
        };
        for c in t.chars() {
            match c {
                '-' | '/' => flush(&mut part, &mut out)?,
                '&' | '+' | '@' => {
                    flush(&mut part, &mut out)?;
                    out.push(
                        match c {
                            '&' => "and",
                            '+' => "plus",
                            _ => "at",
                        }
                        .to_string(),
                    );
                }
                c => part.push(c),
            }
        }
        flush(&mut part, &mut out)?;
        return (!out.is_empty()).then(|| out.join(" "));
    }
    None
}

/// One token without its separators.
fn whole(t: &str) -> Option<String> {
    if let Some(rest) = t.strip_prefix('-').filter(|r| r.starts_with(|c: char| c.is_ascii_digit())) {
        return Some(format!("minus {}", whole(rest)?));
    }
    // Currency before the amount.
    for (sym, one, many) in [('$', "dollar", "dollars"), ('€', "euro", "euros"), ('£', "pound", "pounds"), ('¥', "yen", "yen")] {
        if let Some(amount) = t.strip_prefix(sym) {
            return money(amount, one, many);
        }
    }
    if let Some(n) = t.strip_suffix('%') {
        return Some(format!("{} percent", plain(n)?));
    }
    if let Some(s) = time(t) {
        return Some(s);
    }
    if let Some(s) = decade(t) {
        return Some(s);
    }
    if let Some(s) = ordinal(t) {
        return Some(s);
    }
    // A four-digit year (no thousands separator).
    if t.len() == 4 && t.bytes().all(|b| b.is_ascii_digit()) {
        let n: u64 = t.parse().ok()?;
        if let Some(y) = year(n) {
            return Some(y);
        }
    }
    plain(t)
}

/// An integer (with optional thousands commas) or a decimal.
fn plain(t: &str) -> Option<String> {
    let (int, frac) = match t.split_once('.') {
        Some((a, b)) => (a, Some(b)),
        None => (t, None),
    };
    let n = integer(int)?;
    let mut s = cardinal(n);
    if let Some(f) = frac {
        if f.is_empty() || !f.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        s.push_str(" point");
        for d in f.bytes() {
            s.push(' ');
            s.push_str(one(u64::from(d.saturating_sub(b'0'))));
        }
    }
    Some(s)
}

/// Digits with optional thousands commas ("1,000"), at most 15 digits.
fn integer(t: &str) -> Option<u64> {
    if t.is_empty() || !t.starts_with(|c: char| c.is_ascii_digit()) {
        return None;
    }
    if t.contains(',') {
        let mut groups = t.split(',');
        let first = groups.next()?;
        if first.is_empty() || first.len() > 3 || groups.clone().any(|g| g.len() != 3) {
            return None;
        }
    }
    let digits: String = t.chars().filter(|c| *c != ',').collect();
    if digits.is_empty() || digits.len() > 15 || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    digits.parse().ok()
}

/// `n` in words ("one hundred twenty three").
pub fn cardinal(n: u64) -> String {
    if n < 20 {
        return one(n).to_string();
    }
    if n < 100 {
        let (t, o) = (n / 10, n % 10);
        return if o == 0 { ten(t).to_string() } else { format!("{} {}", ten(t), one(o)) };
    }
    if n < 1000 {
        let rest = n % 100;
        let h = format!("{} hundred", one(n / 100));
        return if rest == 0 { h } else { format!("{h} {}", cardinal(rest)) };
    }
    for (scale, name) in SCALES {
        if n >= scale {
            let rest = n % scale;
            let head = format!("{} {name}", cardinal(n / scale));
            return if rest == 0 { head } else { format!("{head} {}", cardinal(rest)) };
        }
    }
    String::new()
}

/// A year as it is read: 1999 "nineteen ninety nine", 1905 "nineteen oh five", 1900 "nineteen
/// hundred", 2005 "two thousand five", 2024 "twenty twenty four". `None` outside 1100–2099.
fn year(n: u64) -> Option<String> {
    if !(1100..=2099).contains(&n) {
        return None;
    }
    if (2000..2010).contains(&n) {
        return Some(cardinal(n));
    }
    let (hi, lo) = (n / 100, n % 100);
    Some(match lo {
        0 => format!("{} hundred", cardinal(hi)),
        1..=9 => format!("{} oh {}", cardinal(hi), one(lo)),
        _ => format!("{} {}", cardinal(hi), cardinal(lo)),
    })
}

/// The plural of a number's last word ("twenty" → "twenties", "hundred" → "hundreds").
fn plural(words: &str) -> String {
    match words.strip_suffix('y') {
        Some(stem) => format!("{stem}ies"),
        None if words.ends_with('x') => format!("{words}es"),
        None => format!("{words}s"),
    }
}

/// Decades: "1900s" "nineteen hundreds", "1990s" "nineteen nineties", "2000s" "two thousands",
/// "80s" / "'80s" "eighties".
fn decade(t: &str) -> Option<String> {
    let t = t.trim_start_matches(['\'', '’']);
    let d = t.strip_suffix("'s").or_else(|| t.strip_suffix("’s")).or_else(|| t.strip_suffix('s'))?;
    if !d.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let n: u64 = d.parse().ok()?;
    match d.len() {
        2 if n.is_multiple_of(10) && n >= 10 => Some(plural(&cardinal(n))),
        4 if n.is_multiple_of(10) => Some(plural(&year(n).unwrap_or_else(|| cardinal(n)))),
        _ => None,
    }
}

/// Ordinals: "1st" "first", "22nd" "twenty second", "3rd" "third", "100th" "one hundredth".
fn ordinal(t: &str) -> Option<String> {
    let lower = t.to_ascii_lowercase();
    let digits = ["st", "nd", "rd", "th"].iter().find_map(|s| lower.strip_suffix(s))?;
    let n = integer(digits)?;
    let words = cardinal(n);
    let (head, last) = match words.rsplit_once(' ') {
        Some((h, l)) => (format!("{h} "), l.to_string()),
        None => (String::new(), words.clone()),
    };
    let last = match last.as_str() {
        "one" => "first".to_string(),
        "two" => "second".to_string(),
        "three" => "third".to_string(),
        "five" => "fifth".to_string(),
        "eight" => "eighth".to_string(),
        "nine" => "ninth".to_string(),
        "twelve" => "twelfth".to_string(),
        l => match l.strip_suffix('y') {
            Some(stem) => format!("{stem}ieth"),
            None => format!("{l}th"),
        },
    };
    Some(format!("{head}{last}"))
}

/// Clock times: "7:30" "seven thirty", "7:05" "seven oh five", "7:00" "seven o'clock",
/// with an optional "am" / "pm" ("7:30pm" "seven thirty p m").
fn time(t: &str) -> Option<String> {
    let lower = t.to_ascii_lowercase();
    let (clock, suffix) = match lower.strip_suffix("am").or_else(|| lower.strip_suffix("a.m")) {
        Some(c) => (c, " a m"),
        None => match lower.strip_suffix("pm").or_else(|| lower.strip_suffix("p.m")) {
            Some(c) => (c, " p m"),
            None => (lower.as_str(), ""),
        },
    };
    let (h, m) = clock.split_once(':')?;
    if h.is_empty() || h.len() > 2 || m.len() != 2 || !h.bytes().chain(m.bytes()).all(|b| b.is_ascii_digit()) {
        return None;
    }
    let (h, m): (u64, u64) = (h.parse().ok()?, m.parse().ok()?);
    if h > 24 || m > 59 {
        return None;
    }
    let mins = match m {
        0 => " o'clock".to_string(),
        1..=9 => format!(" oh {}", one(m)),
        _ => format!(" {}", cardinal(m)),
    };
    Some(format!("{}{mins}{suffix}", cardinal(h)))
}

/// Amounts of money: "$5" "five dollars", "$1" "one dollar", "$5.50" "five dollars fifty",
/// "$1,200" "one thousand two hundred dollars".
fn money(amount: &str, one: &str, many: &str) -> Option<String> {
    let (int, cents) = match amount.split_once('.') {
        Some((a, c)) if c.len() == 2 && c.bytes().all(|b| b.is_ascii_digit()) => (a, c.parse::<u64>().ok()),
        Some(_) => return None,
        None => (amount, None),
    };
    let n = integer(int)?;
    let unit = if n == 1 { one } else { many };
    let mut s = format!("{} {unit}", cardinal(n));
    if let Some(c) = cents.filter(|c| *c > 0) {
        s.push(' ');
        s.push_str(&cardinal(c));
    }
    Some(s)
}
