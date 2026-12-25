//! Thin commands — a caption track's hand edits (splits and merges, deleted captions,
//! quote and theme marks, caption layers with their own edits) kept through a new recognition or a
//! length change, and the small track edits that go with them. Moved from the engine's
//! `commands/captions.rs`.

use effectcraft_project::caption_theme::ThemeMark;
use effectcraft_project::captions::{BlockKey, Break, CaptionTrack, Highlight, Mode, SourceKey, Transcript};
use effectcraft_project::{Comp, ItemId, ItemKind, Layer, LayerId, Project};
use effectcraft_time::Tick;

/// How far a hand edit may be from a new word start and still follow it.
pub const KEEP_EDITS_WITHIN: f64 = 0.150;

/// Hand edits a new recognition couldn't keep: splits and merges, deleted
/// captions, quote marks.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Lost {
    pub breaks: usize,
    pub hidden: usize,
    pub quotes: usize,
    /// Caption layers with their own edits (style, timing, position, effects)
    /// whose first word moved too far to follow.
    pub layers: usize,
    /// Manual splits and merges another length cleared ([`set_mode`]).
    pub length: usize,
    /// Caption layers with their own edits replaced in an apply that
    /// changed the length (their pages changed because of it, not because the words moved).
    pub length_layers: usize,
}

impl Lost {
    pub fn add(&mut self, o: Lost) {
        self.breaks += o.breaks;
        self.hidden += o.hidden;
        self.quotes += o.quotes;
        self.layers += o.layers;
        self.length += o.length;
        self.length_layers += o.length_layers;
    }

    pub fn total(&self) -> usize {
        self.breaks + self.hidden + self.quotes + self.layers + self.length + self.length_layers
    }

    /// "3 manual splits or merges and 1 deleted caption couldn't be kept".
    pub fn message(&self) -> Option<String> {
        let part = |n: usize, one: &str, many: &str| (n > 0).then(|| format!("{n} {}", if n == 1 { one } else { many }));
        let list = |parts: Vec<String>| -> Option<String> {
            let (last, rest) = parts.split_last()?;
            Some(if rest.is_empty() { last.clone() } else { format!("{} and {last}", rest.join(", ")) })
        };
        let moved: Vec<String> = [
            part(self.breaks, "manual split or merge", "manual splits or merges"),
            part(self.hidden, "deleted caption", "deleted captions"),
            part(self.quotes, "quote mark", "quote marks"),
            part(self.layers, "caption with its own edits", "captions with their own edits"),
        ]
        .into_iter()
        .flatten()
        .collect();
        // The splits another length cleared, said apart (the words didn't move).
        // And the captions with their own edits it replaced.
        let length: Vec<String> = [
            part(self.length, "manual split or merge", "manual splits or merges"),
            part(self.length_layers, "caption with its own edits", "captions with their own edits"),
        ]
        .into_iter()
        .flatten()
        .collect();
        let msgs: Vec<String> =
            [list(moved).map(|l| format!("{l} couldn't be kept (the words moved)")), list(length).map(|l| format!("{l} couldn't be kept (another length)"))]
                .into_iter()
                .flatten()
                .collect();
        (!msgs.is_empty()).then(|| msgs.join(". "))
    }
}

/// `src`'s words in `covered` (media time) were replaced by words starting
/// at `starts` (sorted): every caption track's hand edits there (splits and merges, deleted
/// captions, quote marks) move to the nearest new word start within ±150 ms; the rest are
/// dropped and counted. Comps without such edits aren't touched.
/// And the caption layers keyed by a moved word ([`follow_layers`]), so the sync
/// updates them in place and they keep their own style, timing, position, keys and effects.
pub fn keep_hand_edits(proj: &mut Project, src: SourceKey, covered: &[(Tick, Tick)], starts: &[Tick]) -> Lost {
    let within = Tick::from_seconds_f64(KEEP_EDITS_WITHIN);
    // `Some(new)` (the same time outside `covered`), `None`: lost.
    let follow = |t: Tick| -> Option<Tick> {
        if !covered.iter().any(|&(a, b)| t >= a && t < b) {
            return Some(t);
        }
        let i = starts.partition_point(|s| *s < t);
        let near = [i.checked_sub(1).and_then(|j| starts.get(j)), starts.get(i)].into_iter().flatten().min_by_key(|s| (**s - t).0.abs()).copied();
        near.filter(|s| (*s - t).0.abs() <= within.0)
    };
    let moves = |t: Tick| follow(t) != Some(t);
    let touched = |c: &CaptionTrack| {
        c.breaks.iter().any(|b| b.source == src && moves(b.before))
            || c.hidden.iter().any(|k| k.source == src && moves(k.first))
            || c.marks.iter().any(|q| q.source == src && (moves(q.from) || moves(q.to)))
    };
    // And every comp with a caption layer keyed by a moved word.
    let layer_moves = |c: &Comp| c.layers.iter().any(|l| l.caption.as_ref().is_some_and(|m| m.key.source == src && moves(m.key.first)));
    let comps: Vec<ItemId> =
        proj.comps().filter(|(_, c)| c.captions.as_ref().is_some_and(|x| x.tracks.iter().any(touched)) || layer_moves(c)).map(|(id, _)| *id).collect();
    let mut lost = Lost::default();
    for cid in comps {
        let Some(comp) = proj.comp_mut(cid) else { continue };
        lost.layers += follow_layers(comp, src, &follow);
        let Some(c) = comp.captions.as_mut() else { continue };
        for t in c.tracks.iter_mut().filter(|t| touched(t)) {
            let mut breaks: Vec<Break> = vec![];
            for b in std::mem::take(&mut t.breaks) {
                match (b.source == src).then(|| follow(b.before)) {
                    None => breaks.push(b),
                    Some(Some(before)) => {
                        // Two edits landing on one word: the later one wins (as when made); the
                        // other is lost (counted, not dropped silently).
                        let n = breaks.len();
                        breaks.retain(|x| (x.source, x.before) != (src, before));
                        lost.breaks += n - breaks.len();
                        breaks.push(Break { before, ..b });
                    }
                    Some(None) => lost.breaks += 1,
                }
            }
            t.breaks = breaks;
            let mut hidden = std::collections::BTreeSet::new();
            for k in std::mem::take(&mut t.hidden) {
                match (k.source == src).then(|| follow(k.first)) {
                    None => {
                        hidden.insert(k);
                    }
                    Some(Some(first)) => {
                        // Two deleted captions now starting at one word: one key holds them.
                        if !hidden.insert(BlockKey { first, ..k }) {
                            lost.hidden += 1;
                        }
                    }
                    Some(None) => lost.hidden += 1,
                }
            }
            t.hidden = hidden;
            // Theme marks (quote marks before themes).
            let mut marks = vec![];
            for q in std::mem::take(&mut t.marks) {
                if q.source != src {
                    marks.push(q);
                    continue;
                }
                match (follow(q.from), follow(q.to)) {
                    (Some(from), Some(to)) if from <= to => marks.push(ThemeMark { from, to, ..q }),
                    _ => lost.quotes += 1,
                }
            }
            t.marks = marks;
        }
    }
    lost
}

/// `comp`'s caption layers keyed by a word of `src` that `follow` moves take the
/// new word's start as their key (`CaptionMeta.key.first`), so the sync finds them for the new
/// block instead of replacing them. A layer whose word moved too far (or whose new key another
/// layer of its track has) keeps its old key, so the sync replaces it: the ones with their own
/// edits (overrides or effects) are counted.
/// `generate` counts the lost ones after the sync instead
/// ([`own_edit_layers`]): a layer that followed its word can still be replaced, when that word
/// no longer starts a page.
pub fn follow_layers(comp: &mut Comp, src: SourceKey, follow: &dyn Fn(Tick) -> Option<Tick>) -> usize {
    let moves = |k: &BlockKey| k.source == src && follow(k.first) != Some(k.first);
    let mut taken: std::collections::HashSet<(u64, BlockKey)> =
        comp.layers.iter().filter_map(|l| l.caption.as_ref()).filter(|m| !moves(&m.key)).map(|m| (m.track, m.key)).collect();
    let mut lost = 0;
    for l in comp.layers.iter_mut() {
        let own = has_own_edits(l);
        let Some(m) = l.caption.as_mut().filter(|m| moves(&m.key)) else { continue };
        match follow(m.key.first) {
            Some(first) if taken.insert((m.track, BlockKey { first, ..m.key })) => m.key.first = first,
            _ => lost += usize::from(own),
        }
    }
    lost
}

/// A caption layer with its own edits (overrides or effects).
pub fn has_own_edits(l: &Layer) -> bool {
    l.caption.as_ref().is_some_and(|m| !m.overrides.is_empty()) || (l.caption.is_some() && l.effects().is_some_and(|g| !g.children.is_empty()))
}

/// Every caption layer with its own edits, in every comp: those gone
/// after `captions.generate`'s edit couldn't be kept.
pub fn own_edit_layers(p: &Project) -> std::collections::HashSet<(ItemId, LayerId)> {
    p.comps().flat_map(|(id, c)| c.layers.iter().filter(|l| has_own_edits(l)).map(move |l| (*id, l.id))).collect()
}

/// A track's mode (`captions.resegment`; and `captions.generate` with another
/// length): its rules and animation follow the mode, and its style too unless `keep_style`.
/// Returns how many manual splits and merges it cleared.
pub fn set_mode(t: &mut CaptionTrack, mode: Mode, keep_style: bool, w: u32, h: u32) -> usize {
    t.mode = mode;
    t.rules = effectcraft_project::captions::Rules::for_mode(mode);
    // The track's theme (and the themes sharing its animation).
    // In and Out too (`set_page`: the mode's preset pair).
    t.edit_theme_animation(|a| a.set_page(effectcraft_project::captions::Animation::for_mode(mode)));
    if !keep_style {
        let old = t.style();
        let mut s = effectcraft_project::captions::Style::for_comp(mode, w, h);
        // The font and colour the user chose stay; size, case and highlight follow the mode.
        if old.font != "Inter" {
            (s.font, s.font_style) = (old.font, old.font_style);
        }
        s.fill = old.fill;
        // The looks the old view now names (Glow, Bounce, Shake, Box,
        // Underline) stay through a Length change, as they did when it read them as "none".
        if !matches!(old.highlight, Highlight::None | Highlight::Colour | Highlight::Karaoke | Highlight::Supersize) {
            s.highlight = old.highlight;
        }
        t.set_style(&s);
    }
    let cleared = t.breaks.len();
    t.breaks.clear();
    cleared
}

/// A mark goes on the track; marks of its source and scope it covers go (it replaces them).
pub fn put_mark(t: &mut CaptionTrack, m: ThemeMark) {
    t.marks.retain(|x| !(x.source == m.source && x.scope == m.scope && x.from >= m.from && x.to <= m.to));
    t.marks.push(m);
}

/// The media starts of the words of `source` (its transcript's). on a
/// translating track (`task` Translate), its English translation's.
pub fn word_starts(p: &Project, cid: ItemId, source: SourceKey, task: effectcraft_project::captions::Task) -> Vec<Tick> {
    let words = |t: &Transcript| t.words.iter().map(|w| w.start).collect();
    if task == effectcraft_project::captions::Task::Translate {
        return p.comp(cid).and_then(|c| c.captions.as_ref()).and_then(|c| c.translation(source)).map(|t| words(t)).unwrap_or_default();
    }
    match source {
        SourceKey::Footage { item, track } => match p.item(item).map(|i| &i.kind) {
            Some(ItemKind::Footage(f)) => f.transcripts.get(&track).map(|t| words(t)).unwrap_or_default(),
            _ => vec![],
        },
        SourceKey::Mix => p.comp(cid).and_then(|c| c.captions.as_ref()).and_then(|c| c.mix.as_deref()).map(words).unwrap_or_default(),
    }
}
