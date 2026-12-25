//! Thin commands — the pieces of `captions.info` that read only the project and the
//! sync's plan: a block's JSON ([`block_info`]), the signature that tells whether a block's inputs
//! changed ([`block_sig`]), and a track's `format` object. Moved from the engine's
//! `commands/captions.rs`; the engine keeps the cache that reuses blocks and the `Session` glue.

use std::collections::HashMap;

use effectcraft_project::captions::{BlockKey, CaptionTrack};
use effectcraft_time::Tick;
use serde_json::{Value, json};

use crate::sync as csync;

fn secs(t: Tick) -> f64 {
    t.seconds()
}

/// The punctuation a track shows, by name (`format.punctuation` is `On` when the track's
/// rule shows it; Single word hides it by default).
pub fn format_json(t: &CaptionTrack) -> Value {
    use crate::format::{Punct, punct_of};
    let punctuation = match punct_of(t) {
        Punct::Full => "on",
        Punct::Off => "off",
        Punct::EndOfSentence => "endOfSentence",
    };
    json!({
        "numbers": serde_json::to_value(t.format.numbers).unwrap_or_default(),
        "profanity": serde_json::to_value(t.format.profanity).unwrap_or_default(),
        "punctuation": punctuation,
    })
}

/// The blocks of each track of an earlier `captions.info` value, by track and block index.
pub fn old_blocks(v: Value) -> Vec<Vec<Value>> {
    let Value::Object(mut m) = v else { return vec![] };
    let Some(Value::Array(tracks)) = m.remove("tracks") else { return vec![] };
    tracks
        .into_iter()
        .map(|t| match t {
            Value::Object(mut t) => match t.remove("blocks") {
                Some(Value::Array(b)) => b,
                _ => vec![],
            },
            _ => vec![],
        })
        .collect()
}

/// A quick hasher for [`block_sig`] (a multiply-rotate mix, as rustc's
/// own hash maps use): it tells a block's inputs from their earlier version, it guards nothing.
#[derive(Default)]
pub struct SigHasher(u64);

impl std::hash::Hasher for SigHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        let (chunks, rest) = bytes.as_chunks::<8>();
        for c in chunks {
            self.write_u64(u64::from_le_bytes(*c));
        }
        for &b in rest {
            self.write_u64(u64::from(b) | 0x100);
        }
    }
    fn write_u64(&mut self, v: u64) {
        self.0 = (self.0.rotate_left(5) ^ v).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
    }
}

/// A signature of everything [`block_info`] reads (keep the two together).
pub fn block_sig(b: &csync::Spec, l: Option<&effectcraft_project::Layer>, hidden: bool, cps_warn: f64, links: &Links) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = SigHasher::default();
    (b.start, b.end, &b.lines, b.quote, &b.theme, b.theme_from, b.source, hidden, cps_warn.to_bits(), links).hash(&mut h);
    for w in &b.tokens {
        (&w.text, w.start, w.end, w.media, w.conf.to_bits(), w.emphasis, w.speaker).hash(&mut h);
        w.media_last.hash(&mut h); // `mediaLast`
    }
    if let Some(l) = l {
        (l.id, l.in_point, l.out_point).hash(&mut h);
        // The text it shows (`layer_text`, without building it).
        if let Some(p) = l.props.prop("text/sourceText") {
            p.keys.len().hash(&mut h);
            for v in std::iter::once(&p.value).chain(p.keys.iter().map(|k| &k.value)) {
                if let effectcraft_keyframe::Value::Text(d) = v {
                    d.text.hash(&mut h);
                }
            }
        }
        if let Some(m) = &l.caption {
            m.overrides.hash(&mut h);
        }
    }
    h.finish()
}

/// A block's transitions as `captions.info` reports them: (kind, overlap
/// in frames, the other block's index) into it and out of it.
pub type Links = [Option<(&'static str, i64, usize)>; 2];

/// [`Links`] of `b`: `index` finds the other block by its key.
pub fn links_of(b: &csync::Spec, index: &HashMap<BlockKey, usize>, one: Tick) -> Links {
    let link = |l: Option<csync::Link>| l.and_then(|l| Some((l.kind.id(), l.overlap.0 / one.0.max(1), *index.get(&l.other)?)));
    [link(b.trans_in), link(b.trans_out)]
}

/// One block of `captions.info` (moved here from `info`, unchanged).
/// With its transitions (`transIn` / `transOut`).
pub fn block_info(t: &CaptionTrack, b: &csync::Spec, l: Option<&effectcraft_project::Layer>, links: &Links) -> Value {
    let link = |x: &Option<(&str, i64, usize)>| x.map(|(kind, frames, block)| json!({"kind": kind, "overlap": frames, "block": block}));
    let text = l.map(csync::layer_text).unwrap_or_else(|| b.text());
    let (start, end) = l.map(|l| (l.in_point, l.out_point)).unwrap_or((b.start, b.end));
    // A caption with its own text: the characters it shows.
    let chars = match l.filter(|l| csync::is_detached(l)) {
        Some(_) => text.lines().map(|x| x.chars().count()).sum::<usize>() as f64,
        None => b.lines.iter().map(|x| x.chars().count()).sum::<usize>() as f64,
    };
    let cps = chars / (end - start).seconds().max(0.05);
    let mut v = json!({
        "layer": l.map(|l| l.id.0),
        "hidden": t.hidden.contains(&b.key),
        "text": text,
        "start": secs(start),
        "end": secs(end),
        "cps": (cps * 10.0).round() / 10.0,
        "fast": !b.quote && t.rules.cps_warn > 0.0 && cps > t.rules.cps_warn,
        "quote": b.quote,
        // `captions.split` can split it.
        "canSplit": csync::can_split(b, l),
        // Where "Split in the middle" splits it (`at`), or null.
        "splitAt": csync::split_middle(b, l),
        // The theme its words have and the level it came from.
        "theme": b.theme,
        "themeFrom": b.theme_from.id(),
        "lowConfidence": b.tokens.iter().enumerate().filter(|(_, w)| w.conf < 0.5).map(|(i, _)| i).collect::<Vec<_>>(),
        // The words' source (as `captions.applyTheme`'s `words.source` reads it) and
        // each word's span in its media (seconds): the Transcript tab builds `{words: {source, from, to}}`.
        "source": serde_json::to_value(b.source).unwrap_or_default(),
        "words": b
            .tokens
            .iter()
            .map(|w| {
                json!({"text": w.text, "start": secs(w.start), "end": secs(w.end), "conf": w.conf, "emphasis": w.emphasis, "speaker": w.speaker, "media": [secs(w.media), secs(w.media + (w.end - w.start))], "mediaLast": secs(w.media_last)})
            })
            .collect::<Vec<_>>(),
        "overrides": l.and_then(|l| l.caption.as_ref()).map(|m| m.overrides.iter().map(|f| format!("{f:?}")).collect::<Vec<_>>()).unwrap_or_default(),
    });
    // (only on a block in a transition)
    for (key, x) in [("transIn", &links[0]), ("transOut", &links[1])] {
        if let Some(x) = link(x) {
            v[key] = x;
        }
    }
    v
}
