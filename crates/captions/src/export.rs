//! Caption files: SRT, WebVTT (with optional word-time tags), ASS, plain text, and SRT/VTT import.

use effectcraft_time::Tick;

use crate::sync::Spec;

fn stamp(t: Tick, sep: char) -> String {
    let ms = (t.seconds().max(0.0) * 1000.0).round() as u64;
    format!("{:02}:{:02}:{:02}{sep}{:03}", ms / 3_600_000, ms / 60_000 % 60, ms / 1000 % 60, ms % 1000)
}

/// A caption file has no overlapping cues: a page that overlaps the next one in a
/// page transition ends where that one starts.
pub fn trim_transitions(blocks: &mut [Spec]) {
    for k in 0..blocks.len() {
        let Some(link) = blocks.get(k).and_then(|b| b.trans_out) else { continue };
        let Some(next) = blocks.iter().find(|n| n.key == link.other).map(|n| n.start) else { continue };
        if let Some(b) = blocks.get_mut(k)
            && b.end > next
        {
            b.end = next.max(b.start);
        }
    }
}

/// SubRip.
pub fn srt(blocks: &[Spec]) -> String {
    let mut out = String::new();
    for (i, b) in blocks.iter().enumerate() {
        out.push_str(&format!("{}\n{} --> {}\n{}\n\n", i + 1, stamp(b.start, ','), stamp(b.end, ','), b.lines.join("\n")));
    }
    out
}

/// The range of `b.tokens` each line of the block shows (a token may be several
/// words: "3:30 PM"); `None` when the tokens don't make up the lines' words.
fn line_tokens(b: &Spec) -> Option<Vec<std::ops::Range<usize>>> {
    let mut at = 0usize;
    let mut out = vec![];
    for line in &b.lines {
        let want = line.split_whitespace().count();
        let from = at;
        let mut have = 0usize;
        while have < want {
            have += b.tokens.get(at)?.text.split_whitespace().count().max(1);
            at += 1;
        }
        if have != want {
            return None;
        }
        out.push(from..at);
    }
    (at == b.tokens.len()).then_some(out)
}

/// WebVTT; `word_times` adds a `<hh:mm:ss.mmm>` tag before each word after the first.
pub fn vtt(blocks: &[Spec], word_times: bool) -> String {
    let mut out = String::from("WEBVTT\n\n");
    for b in blocks {
        out.push_str(&format!("{} --> {}\n", stamp(b.start, '.'), stamp(b.end, '.')));
        // One tag per token (a token shown as "3:30 PM" is one timed word).
        match line_tokens(b).filter(|_| word_times && !b.tokens.is_empty()) {
            Some(per_line) => {
                let lines: Vec<String> = per_line
                    .iter()
                    .map(|r| {
                        r.clone()
                            .filter_map(|k| {
                                let t = b.tokens.get(k)?;
                                let tag = if k > 0 { format!("<{}>", stamp(t.start, '.')) } else { String::new() };
                                Some(format!("{tag}{}", vtt_escape(&t.text)))
                            })
                            .collect::<Vec<_>>()
                            .join(" ")
                    })
                    .collect();
                out.push_str(&lines.join("\n"));
            }
            None => out.push_str(&b.lines.iter().map(|l| vtt_escape(l)).collect::<Vec<_>>().join("\n")),
        }
        out.push_str("\n\n");
    }
    out
}

/// WebVTT cue text as players read it: `&`, `<` and `>` as character references
/// (a raw `<` starts a tag, which players and our importer drop up to the next `>`).
fn vtt_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            c => out.push(c),
        }
    }
    out
}

/// The WebVTT character references a cue's text may hold, decoded; anything else
/// after a `&` (a bare "R&D") stays as written.
fn decode_refs(s: &str) -> String {
    const REFS: [(&str, char); 6] = [("&amp;", '&'), ("&lt;", '<'), ("&gt;", '>'), ("&nbsp;", '\u{a0}'), ("&lrm;", '\u{200e}'), ("&rlm;", '\u{200f}')];
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(at) = rest.find('&') {
        out.push_str(rest.get(..at).unwrap_or(""));
        let tail = rest.get(at..).unwrap_or("");
        match REFS.iter().find(|(r, _)| tail.starts_with(r)) {
            Some((r, c)) => {
                out.push(*c);
                rest = tail.get(r.len()..).unwrap_or("");
            }
            None => match numeric_ref(tail) {
                Some((c, len)) => {
                    out.push(c);
                    rest = tail.get(len..).unwrap_or("");
                }
                None => {
                    out.push('&');
                    rest = tail.get(1..).unwrap_or("");
                }
            },
        }
    }
    out.push_str(rest);
    out
}

/// A numeric character reference at the start of `s` (`&#39;`, `&#x27;`,
/// which other tools write for an apostrophe) and its length in bytes.
fn numeric_ref(s: &str) -> Option<(char, usize)> {
    let body = s.strip_prefix("&#")?;
    let end = body.find(';').filter(|e| (1..=8).contains(e))?;
    let num = body.get(..end)?;
    let v = match num.strip_prefix(['x', 'X']) {
        Some(h) if !h.is_empty() && h.chars().all(|c| c.is_ascii_hexdigit()) => u32::from_str_radix(h, 16).ok()?,
        Some(_) => return None,
        None if num.chars().all(|c| c.is_ascii_digit()) => num.parse().ok()?,
        None => return None,
    };
    let c = char::from_u32(v).filter(|c| *c != '\0')?;
    Some((c, 2 + end + 1))
}

/// The words as running text, one block per line.
pub fn txt(blocks: &[Spec]) -> String {
    blocks.iter().map(|b| b.lines.join(" ")).collect::<Vec<_>>().join("\n") + "\n"
}

// ---------------------------------------------------------------- ASS

/// `t` as ASS time, `h:mm:ss.cc`, and its centiseconds.
fn ass_cs(t: Tick) -> i64 {
    (t.seconds().max(0.0) * 100.0).round() as i64
}

fn ass_time(cs: i64) -> String {
    format!("{}:{:02}:{:02}.{:02}", cs / 360_000, cs / 6000 % 60, cs / 100 % 60, cs % 100)
}

/// An ASS colour, `&HAABBGGRR` (the alpha is inverted: 00 is opaque).
fn ass_colour(c: [f32; 4], opacity: f32) -> String {
    let byte = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
    format!("&H{:02X}{:02X}{:02X}{:02X}", 255 - byte(c[3] * opacity), byte(c[2]), byte(c[1]), byte(c[0]))
}

/// A style name: the theme's id without characters ASS reads as separators.
fn ass_name(id: &str) -> String {
    let s: String = id.chars().map(|c| if c.is_alphanumeric() || c == '-' || c == '_' { c } else { '_' }).collect();
    if s.is_empty() { "Default".into() } else { s }
}

/// ASS keeps `{` and `}` for its own tags and a line break is `\N`.
fn ass_text(s: &str) -> String {
    s.replace('{', "(").replace('}', ")").replace('\\', "/")
}

/// Advanced SubStation Alpha with the track's look: `[Script Info]` with the comp's size, a style
/// for each theme the blocks use (font, size, colours, outline, shadow, alignment and margins from
/// the placement) and a Dialogue line per caption. A theme whose active word is Colour or Karaoke
/// gets `\k` (`\kf` for the sweep) tags from the word times: the durations add up to the line's.
pub fn ass(blocks: &[Spec], track: &effectcraft_project::captions::CaptionTrack, size: (u32, u32)) -> String {
    use crate::place;
    use effectcraft_project::caption_theme::{ActiveKind, Align};
    use effectcraft_project::captions::{Anchor, HAnchor};
    let (w, h) = (size.0.max(1), size.1.max(1));
    let mut out = format!(
        "[Script Info]\nTitle: {}\nScriptType: v4.00+\nPlayResX: {w}\nPlayResY: {h}\nWrapStyle: 0\nScaledBorderAndShadow: yes\n\n",
        ass_text(&track.name)
    );
    out.push_str("[V4+ Styles]\nFormat: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n");
    let mut ids: Vec<&str> = vec![];
    for b in blocks {
        if !ids.contains(&b.theme.as_str()) {
            ids.push(&b.theme);
        }
    }
    if ids.is_empty() {
        ids.push(&track.theme);
    }
    let karaoke = |id: &str| matches!(track.theme_of(id).active.kind, ActiveKind::Colour | ActiveKind::Karaoke);
    for id in &ids {
        let t = track.theme_of(id);
        let pl = t.layout.placement.as_ref().unwrap_or(&track.placement);
        let [left, top, right, bottom] = place::usable(pl, w, h);
        let row = match pl.anchor {
            Anchor::Bottom => 0,
            Anchor::Top => 2,
            Anchor::Centre => 1,
            Anchor::Custom(f) if f < 0.34 => 2,
            Anchor::Custom(f) if f > 0.66 => 0,
            Anchor::Custom(_) => 1,
        };
        let col = match (pl.h_anchor, t.text.align) {
            (HAnchor::Left, _) => 0,
            (HAnchor::Right, _) => 2,
            (HAnchor::Centre, Align::Left) => 0,
            (HAnchor::Centre, Align::Right) => 2,
            (HAnchor::Centre, Align::Centre) => 1,
        };
        // Numpad layout: 1 2 3 bottom, 4 5 6 middle, 7 8 9 top.
        let alignment = [1, 4, 7].get(row).copied().unwrap_or(1) + col;
        let margin_v = match row {
            2 => top,
            0 => h as f64 - bottom,
            _ => 0.0,
        };
        let size_px = place::theme_size_px(t, h);
        let fill = place::theme_doc(t, h, "").fill;
        let active = t.active.colour;
        // `\k` shows a word in the secondary colour until it is sung, then the primary one.
        let (primary, secondary) = if karaoke(id) { (active, fill) } else { (fill, fill) };
        let stroke = place::theme_stroke_px(t, h);
        let (shadow_px, shadow_c) = if t.shadow.on {
            ((size_px * t.shadow.distance).max(1.0), ass_colour(t.shadow.colour, t.shadow.opacity as f32 / 100.0))
        } else {
            (0.0, ass_colour([0.0; 4], 0.0))
        };
        let style = &t.text.font_style;
        let bold = style.contains("Bold") || style.contains("Black") || style.contains("Heavy");
        out.push_str(&format!(
            "Style: {},{},{:.0},{},{},{},{},{},{},0,0,100,100,{:.1},0,1,{:.1},{:.1},{alignment},{:.0},{:.0},{:.0},1\n",
            ass_name(id),
            ass_text(&t.text.font),
            size_px,
            ass_colour(primary, 1.0),
            ass_colour(secondary, 1.0),
            ass_colour(t.stroke.colour, 1.0),
            shadow_c,
            if bold { -1 } else { 0 },
            if style.contains("Italic") { -1 } else { 0 },
            t.text.tracking / 1000.0 * size_px,
            stroke,
            shadow_px,
            left,
            w as f64 - right,
            margin_v,
        ));
    }
    out.push_str("\n[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n");
    for b in blocks {
        let (a, z) = (ass_cs(b.start), ass_cs(b.end).max(ass_cs(b.start)));
        let sweep = track.theme_of(&b.theme).active.kind == ActiveKind::Karaoke;
        let timed = karaoke(&b.theme) && !b.quote;
        let body = match line_tokens(b).filter(|_| timed && !b.tokens.is_empty()) {
            Some(per_line) => {
                // Each token lasts until the next one starts (the first from the caption's start,
                // the last to its end), so the durations add up to the line's length.
                let edge = |k: usize| -> i64 {
                    match b.tokens.get(k) {
                        Some(_) if k == 0 => 0,
                        Some(t) => (ass_cs(t.start) - a).clamp(0, z - a),
                        None => z - a,
                    }
                };
                per_line
                    .iter()
                    .map(|r| {
                        r.clone()
                            .filter_map(|k| {
                                let text = ass_text(&b.tokens.get(k)?.text);
                                let len = (edge(k + 1) - edge(k)).max(0);
                                Some(format!("{{\\{}{len}}}{text}", if sweep { "kf" } else { "k" }))
                            })
                            .collect::<Vec<_>>()
                            .join(" ")
                    })
                    .collect::<Vec<_>>()
                    .join("\\N")
            }
            None => b.lines.iter().map(|l| ass_text(l)).collect::<Vec<_>>().join("\\N"),
        };
        out.push_str(&format!("Dialogue: 0,{},{},{},,0,0,0,,{body}\n", ass_time(a), ass_time(z), ass_name(&b.theme)));
    }
    out
}

// ---------------------------------------------------------------- import

/// One cue of an imported file.
#[derive(Clone, Debug, PartialEq)]
pub struct Cue {
    pub start: Tick,
    pub end: Tick,
    pub text: String,
    /// When each word of `text` (split on whitespace) starts, from the inline
    /// timestamps of a WebVTT cue (`<00:00:01.000>`); empty when the cue has none (the words are
    /// then spread evenly by the caller).
    pub times: Vec<Tick>,
}

fn parse_stamp(s: &str) -> Option<Tick> {
    let s = s.trim().replace(',', ".");
    let mut parts: Vec<&str> = s.split(':').collect();
    let secs: f64 = parts.pop()?.parse().ok()?;
    let mins: f64 = parts.pop().map(|m| m.parse().ok()).unwrap_or(Some(0.0))?;
    let hours: f64 = parts.pop().map(|h| h.parse().ok()).unwrap_or(Some(0.0))?;
    let t = hours * 3600.0 + mins * 60.0 + secs;
    t.is_finite().then(|| Tick::from_seconds_f64(t))
}

/// A cue body line: its text without tags, and the text after each inline timestamp (`None`: the
/// text before the first one).
fn strip_tags(l: &str) -> Vec<(Option<Tick>, String)> {
    let mut parts: Vec<(Option<Tick>, String)> = vec![(None, String::new())];
    let mut tag: Option<String> = None;
    for c in l.chars() {
        match (c, tag.as_mut()) {
            ('<', None) => tag = Some(String::new()),
            ('>', Some(t)) => {
                // An inline timestamp has digits, colons and a point only.
                let t = std::mem::take(t);
                tag = None;
                if t.contains(':')
                    && t.chars().all(|c| c.is_ascii_digit() || c == ':' || c == '.')
                    && let Some(at) = parse_stamp(&t)
                {
                    parts.push((Some(at), String::new()));
                } else if !t.starts_with(|c: char| c.is_alphabetic() || c == '/')
                    && let Some(last) = parts.last_mut()
                {
                    // No tag name follows the `<` ("a < b > c"): text.
                    last.1.push('<');
                    last.1.push_str(&t);
                    last.1.push('>');
                }
            }
            (_, Some(t)) => t.push(c),
            (_, None) => {
                if let Some(last) = parts.last_mut() {
                    last.1.push(c);
                }
            }
        }
    }
    // A `<` that no `>` closes is text (an SRT holds "<3" or "a < b" raw;
    // it dropped the rest of the line).
    if let (Some(t), Some(last)) = (tag, parts.last_mut()) {
        last.1.push('<');
        last.1.push_str(&t);
    }
    // Character references are text, decoded once the tags are split off (a
    // `&lt;` is a `<` to show, not a tag).
    for p in &mut parts {
        if p.1.contains('&') {
            p.1 = decode_refs(&p.1);
        }
    }
    parts
}

/// When each word of a cue starts: a word after an inline timestamp starts there, the others
/// (the first words, or several after one timestamp) share the stretch to the next timestamp
/// evenly. Empty when the cue has no timestamp.
fn word_times(lines: &[Vec<(Option<Tick>, String)>], start: Tick, end: Tick) -> Vec<Tick> {
    if !lines.iter().flatten().any(|(t, _)| t.is_some()) {
        return vec![];
    }
    // (anchor, word) in order.
    let mut words: Vec<Option<Tick>> = vec![];
    for line in lines {
        for (t, s) in line {
            for (i, _) in s.split_whitespace().enumerate() {
                words.push(if i == 0 { *t } else { None });
            }
        }
    }
    if words.is_empty() {
        return vec![];
    }
    if let Some(first) = words.first_mut() {
        first.get_or_insert(start);
    }
    // Words without an anchor spread over the stretch from the anchor before them to the next one.
    let mut out = vec![Tick::ZERO; words.len()];
    let mut i = 0;
    while i < words.len() {
        let Some(a) = words[i] else {
            i += 1;
            continue;
        };
        let mut j = i + 1;
        while j < words.len() && words[j].is_none() {
            j += 1;
        }
        let b = words.get(j).copied().flatten().unwrap_or(end).max(a);
        let n = (j - i) as i64;
        for (k, slot) in out.iter_mut().enumerate().take(j).skip(i) {
            *slot = a + Tick((b - a).0 * (k - i) as i64 / n);
        }
        i = j;
    }
    // Starts only go forward.
    for k in 1..out.len() {
        out[k] = out[k].max(out[k - 1]);
    }
    out
}

/// SRT or VTT cues (styling tags removed; inline timestamps of a WebVTT cue become word times).
pub fn parse(text: &str) -> Vec<Cue> {
    let mut cues = vec![];
    let norm = text.replace("\r\n", "\n");
    for block in norm.split("\n\n") {
        let lines: Vec<&str> = block.lines().filter(|l| !l.trim().is_empty()).collect();
        let Some(ti) = lines.iter().position(|l| l.contains("-->")) else { continue };
        let Some((a, b)) = lines[ti].split_once("-->") else { continue };
        let b = b.split_whitespace().next().unwrap_or("");
        let (Some(start), Some(end)) = (parse_stamp(a), parse_stamp(b)) else { continue };
        let parsed: Vec<Vec<(Option<Tick>, String)>> = lines[ti + 1..].iter().map(|l| strip_tags(l)).collect();
        let body: Vec<String> =
            parsed.iter().map(|p| p.iter().map(|(_, s)| s.as_str()).collect::<String>().trim().to_string()).filter(|l| !l.is_empty()).collect();
        if end > start && !body.is_empty() {
            let times = word_times(&parsed, start, end);
            // The timestamps only count when they name every word of the text.
            let words = body.iter().map(|l| l.split_whitespace().count()).sum::<usize>();
            let times = if times.len() == words { times } else { vec![] };
            cues.push(Cue { start, end, text: body.join("\n"), times });
        }
    }
    cues
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sync::Token;
    use effectcraft_project::ItemId;
    use effectcraft_project::captions::{BlockKey, SourceKey};

    fn t(s: f64) -> Tick {
        Tick::from_seconds_f64(s)
    }

    fn block(a: f64, b: f64, lines: &[&str]) -> Spec {
        let words: Vec<&str> = lines.iter().flat_map(|l| l.split_whitespace()).collect();
        let n = words.len().max(1) as f64;
        let tokens = words
            .iter()
            .enumerate()
            .map(|(i, w)| Token {
                text: w.to_string(),
                raw: w.to_string(),
                start: t(a + (b - a) * i as f64 / n),
                end: t(a + (b - a) * (i + 1) as f64 / n),
                media: t(a),
                media_last: t(a),
                conf: 1.0,
                emphasis: false,
                speaker: None,
            })
            .collect();
        let source = SourceKey::Footage { item: ItemId(1), track: 0 };
        Spec {
            track: 1,
            source,
            key: BlockKey { source, first: t(a), nth: 0 },
            start: t(a),
            end: t(b),
            lines: lines.iter().map(|s| s.to_string()).collect(),
            tokens,
            keys: vec![],
            row: 0,
            quote: false,
            theme: effectcraft_project::caption_theme::TRACK.into(),
            theme_from: Default::default(),
            trans_in: None,
            trans_out: None,
            bleeps: vec![],
        }
    }

    /// A page in a transition ends where the next one starts in the files.
    #[test]
    fn transition_overlaps_are_trimmed_for_files() {
        use crate::sync::Link;
        use effectcraft_project::caption_theme::{Ease, TransitionKind};
        let mut b = vec![block(0.0, 2.2, &["One"]), block(2.0, 4.0, &["Two"]), block(6.0, 7.0, &["Three"])];
        let (k0, k1) = (b[0].key, b[1].key);
        b[0].trans_out = Some(Link { kind: TransitionKind::Crossfade, ease: Ease::Out, overlap: t(0.2), other: k1 });
        b[1].trans_in = Some(Link { kind: TransitionKind::Crossfade, ease: Ease::Out, overlap: t(0.2), other: k0 });
        trim_transitions(&mut b);
        assert_eq!((b[0].end, b[1].start, b[1].end), (t(2.0), t(2.0), t(4.0)));
        let file = srt(&b);
        assert!(file.contains("00:00:00,000 --> 00:00:02,000\nOne"), "{file}");
        assert_eq!(b[2].end, t(7.0));
    }

    #[test]
    fn srt_and_vtt_round_trip() {
        let b = vec![block(1.2, 3.4, &["Hello there,", "general Kenobi."]), block(3661.0, 3662.5, &["Later."])];
        let s = srt(&b);
        assert!(s.starts_with("1\n00:00:01,200 --> 00:00:03,400\nHello there,\ngeneral Kenobi.\n\n2\n01:01:01,000"), "{s}");
        let cues = parse(&s);
        assert_eq!(cues.len(), 2);
        assert_eq!(cues[0].text, "Hello there,\ngeneral Kenobi.");
        assert_eq!(cues[1].start, t(3661.0));
        let v = vtt(&b, true);
        assert!(v.starts_with("WEBVTT\n\n00:00:01.200 --> 00:00:03.400\nHello <00:00:01.750>there,\n<00:00:02.300>general"), "{v}");
        let cues = parse(&v);
        assert_eq!(cues[0].text, "Hello there,\ngeneral Kenobi.");
        assert_eq!(txt(&b), "Hello there, general Kenobi.\nLater.\n");
    }

    /// `&`, `<` and `>` in cue text are written as references (players read a raw
    /// `<` as a tag and drop the text up to the next `>`), with word times on and off, and read back
    /// as the same text; an imported `&amp;` is a `&`, a bare `&` stays.
    #[test]
    fn vtt_escapes_and_imports_character_references() {
        let b = vec![block(1.0, 2.0, &["R&D <3"]), block(3.0, 4.0, &["a < b", "c > d"])];
        for word_times in [false, true] {
            let v = vtt(&b, word_times);
            assert!(!v.contains("R&D") && !v.contains(" < ") && !v.contains("<3") && !v.contains(" > "), "{v}");
            assert!(v.contains("R&amp;D") && v.contains("&lt;3") && v.contains("&gt;"), "{v}");
            let cues = parse(&v);
            assert_eq!(cues.iter().map(|c| c.text.as_str()).collect::<Vec<_>>(), ["R&D <3", "a < b\nc > d"], "{v}");
            // With word times, every word keeps its time.
            assert_eq!(cues.iter().map(|c| c.times.len()).collect::<Vec<_>>(), if word_times { [2, 6] } else { [0, 0] }, "{v}");
        }
        let cues = parse("WEBVTT\n\n00:00:01.000 --> 00:00:02.000\nTom &amp; Jerry &lt;b&gt; R&D &amp\n\n");
        assert_eq!(cues[0].text, "Tom & Jerry <b> R&D &amp");
    }

    /// SRT has no references, so our SRT holds "<3" and "a < b" raw: a `<`
    /// that no `>` closes, or that no tag name follows, is text on import (it dropped the rest of
    /// the line); real tags still go; numeric references decode, broken ones stay.
    #[test]
    fn srt_round_trips_a_raw_angle_bracket_and_numeric_references_decode() {
        let b = vec![block(1.0, 2.0, &["R&D <3"]), block(3.0, 4.0, &["a < b > c", "x <i>y</i>"])];
        let cues = parse(&srt(&b));
        assert_eq!(cues.iter().map(|c| c.text.as_str()).collect::<Vec<_>>(), ["R&D <3", "a < b > c\nx y"]);
        let cues = parse("1\n00:00:01,000 --> 00:00:02,000\nit&#39;s &#x27;ok&#X27; &#; &#x; &#0; &#12345678901; &#65\n\n");
        assert_eq!(cues[0].text, "it's 'ok' &#; &#x; &#0; &#12345678901; &#65");
        // A word-timed VTT cue with a raw `<` (another tool's) keeps its words and times.
        let cues = parse("WEBVTT\n\n00:00:01.000 --> 00:00:03.000\nI <00:00:02.000>love <3\n\n");
        assert_eq!((cues[0].text.as_str(), cues[0].times.len()), ("I love <3", 3));
    }
}
