//! String-out tools and Edit to Music, below the engine: which Project items a
//! selection or a bin lays on the timeline (and in which order), where Edit to Music cuts a song
//! (the beat markers), which part of each source a cut shows, and what "1 beat" is as a length.
//! Plain data in, plain data out: the engine's `clip.add` places the clips.

use std::cmp::Ordering;

use effectcraft_project::{FootageKind, Item, ItemId, ItemKind, Project};
use effectcraft_time::{FrameRate, Tick};

/// Whether an item of this kind can be a clip (not a folder, data file or 3D model).
pub fn can_be_clip(kind: &ItemKind) -> bool {
    !matches!(kind, ItemKind::Folder) && !matches!(kind, ItemKind::Footage(f) if matches!(f.kind, FootageKind::Data | FootageKind::Model))
}

/// Case-insensitive name order where digit runs compare as numbers (bars2 < bars10). Names equal
/// that way fall back to their plain order, so a sort never depends on the order items were added in.
pub fn natural_name_cmp(a: &str, b: &str) -> Ordering {
    natural_cmp(a, b).then_with(|| a.to_lowercase().cmp(&b.to_lowercase())).then_with(|| a.cmp(b))
}

fn natural_cmp(a: &str, b: &str) -> Ordering {
    let (mut a, mut b) = (a.chars().flat_map(char::to_lowercase).peekable(), b.chars().flat_map(char::to_lowercase).peekable());
    loop {
        match (a.peek().copied(), b.peek().copied()) {
            (None, None) => return Ordering::Equal,
            (None, _) => return Ordering::Less,
            (_, None) => return Ordering::Greater,
            (Some(x), Some(y)) if x.is_ascii_digit() && y.is_ascii_digit() => {
                let run = |it: &mut std::iter::Peekable<_>| {
                    let mut digits = String::new();
                    while let Some(d) = std::iter::Peekable::next_if(it, |c: &char| c.is_ascii_digit()) {
                        digits.push(d);
                    }
                    digits.trim_start_matches('0').to_owned()
                };
                let (da, db) = (run(&mut a), run(&mut b));
                let o = da.len().cmp(&db.len()).then_with(|| da.cmp(&db));
                if o != Ordering::Equal {
                    return o;
                }
            }
            (Some(x), Some(y)) => {
                if x != y {
                    return x.cmp(&y);
                }
                a.next();
                b.next();
            }
        }
    }
}

/// The natural name order as a folder sort (what the engine uses; the Project panel passes its own).
pub fn by_name(items: &mut [&Item]) {
    items.sort_by(|a, b| natural_name_cmp(&a.name, &b.name));
}

/// `roots` with every folder replaced by the clips in it (and in its folders, depth first), each
/// folder's children in `sort` order; items that can't be clips and `target` (the sequence being
/// edited, and any composition holding it) are left out; every item once. `None`: no folder among
/// `roots` (the caller keeps its own list).
pub fn folder_clips(project: &Project, roots: &[ItemId], target: Option<ItemId>, sort: &dyn Fn(&mut [&Item])) -> Option<Vec<ItemId>> {
    if !roots.iter().any(|i| project.item(*i).is_some_and(Item::is_folder)) {
        return None;
    }
    Some(expand(project, roots, target, sort))
}

/// [`folder_clips`] that also answers for a list without folders (they just get filtered).
pub fn expand(project: &Project, roots: &[ItemId], target: Option<ItemId>, sort: &dyn Fn(&mut [&Item])) -> Vec<ItemId> {
    fn walk(project: &Project, id: ItemId, depth: usize, sort: &dyn Fn(&mut [&Item]), out: &mut Vec<ItemId>) {
        let Some(it) = project.item(id) else { return };
        if !it.is_folder() {
            if !out.contains(&id) {
                out.push(id);
            }
            return;
        }
        if depth > 32 {
            return;
        }
        let mut kids: Vec<&Item> = project.items.values().filter(|i| i.parent == Some(id)).collect();
        sort(&mut kids);
        for k in kids {
            walk(project, k.id, depth + 1, sort, out);
        }
    }
    let mut out = vec![];
    for r in roots {
        walk(project, *r, 0, sort, &mut out);
    }
    out.retain(|i| target.is_none_or(|t| *i != t && !project.comp_contains(*i, t)) && project.item(*i).is_some_and(|it| can_be_clip(&it.kind)));
    out
}

/// How many beats / markers each cut of Edit to Music spans.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Every {
    /// Every n-th beat marker.
    Beats(u32),
    /// Every marker (of any kind).
    Markers,
}

/// The cuts of Edit to Music: the boundaries `from, …, end` (frame-snapped, strictly increasing,
/// at least a frame apart). `points` are the marker times (any order); `from` counts as beat 0, so
/// the cuts fall on the n-th, 2n-th … marker after it; the last cut is `end`, whatever is left
/// over. Empty when `end` is not after `from`.
pub fn boundaries(points: &[Tick], from: Tick, end: Tick, every: Every, fr: FrameRate) -> Vec<Tick> {
    let (from, end) = (fr.snap_nearest(from), fr.snap_nearest(end));
    let fd = fr.frame_duration();
    if end < from + fd {
        return vec![];
    }
    let step = match every {
        Every::Beats(n) => n.max(1) as usize,
        Every::Markers => 1,
    };
    let mut pts: Vec<Tick> = points.iter().map(|t| fr.snap_nearest(*t)).filter(|t| *t >= from + fd && *t + fd <= end).collect();
    pts.sort();
    pts.dedup();
    let mut out = vec![from];
    out.extend(pts.into_iter().skip(step - 1).step_by(step));
    out.push(end);
    out
}

/// In which order Edit to Music takes the items.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Order {
    /// As given (the selection's order, a bin's Project order).
    Selection,
    /// By name, numbers as numbers.
    Name,
    /// Shuffled, the same for the same seed.
    Random,
}

/// Which part of a source longer than its cut the clip shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    Start,
    Middle,
    Random,
}

/// A small seeded generator (splitmix64): the random order and part are the same for the same seed.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed)
    }
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// In `[0, 1)`.
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// `items` in `order` (`name` of an item is looked up in `project`; unknown ids sort last).
pub fn ordered(project: &Project, items: &[ItemId], order: Order, seed: u64) -> Vec<ItemId> {
    let mut v = items.to_vec();
    match order {
        Order::Selection => {}
        Order::Name => v.sort_by(|a, b| match (project.item(*a), project.item(*b)) {
            (Some(x), Some(y)) => natural_name_cmp(&x.name, &y.name),
            (Some(_), None) => Ordering::Less,
            (None, Some(_)) => Ordering::Greater,
            (None, None) => Ordering::Equal,
        }),
        Order::Random => {
            let mut rng = Rng::new(seed);
            for i in (1..v.len()).rev() {
                v.swap(i, (rng.next_u64() % (i as u64 + 1)) as usize);
            }
        }
    }
    v
}

/// The source range `[in, out)` a cut of `len` shows of a source whose usable range is `usable`
/// (its marks, else all of it): the start, the middle or a random part of it. A source no longer
/// than the cut gives all of it.
pub fn source_window(usable: (Tick, Tick), len: Tick, part: Part, rng: &mut Rng) -> (Tick, Tick) {
    let (a, b) = usable;
    let free = (b - a) - len;
    if free <= Tick::ZERO {
        return (a, b);
    }
    let offset = match part {
        Part::Start => Tick::ZERO,
        Part::Middle => Tick(free.0 / 2),
        Part::Random => Tick((free.0 as f64 * rng.next_f64()) as i64),
    };
    (a + offset, a + offset + len)
}

/// The random windows of one source used for several cuts (`lens`, in cut
/// order): its usable range split into as many slots as it has cuts, the slots in random order,
/// one random window of the cut's length inside its slot. A window no longer than a slot never
/// overlaps another (each cut drew its window on its own, and back-to-back cuts of one source
/// showed the same moment twice). A cut longer than its slot starts at the slot, kept inside the
/// range; a source no longer than a cut gives all of it (as [`source_window`]).
pub fn spread_windows(usable: (Tick, Tick), lens: &[Tick], rng: &mut Rng) -> Vec<(Tick, Tick)> {
    let (a, b) = usable;
    let n = lens.len();
    let mut slots: Vec<usize> = (0..n).collect();
    for i in (1..n).rev() {
        slots.swap(i, (rng.next_u64() % (i as u64 + 1)) as usize);
    }
    let span = i128::from((b - a).0.max(0));
    let edge = |slot: usize| a.0.saturating_add((span * slot as i128 / n.max(1) as i128) as i64);
    lens.iter()
        .zip(slots)
        .map(|(&len, slot)| {
            if b - a <= len {
                return (a, b);
            }
            let (s0, s1) = (edge(slot), edge(slot + 1));
            let free = (s1 - s0).saturating_sub(len.0);
            let start = if free >= 0 { s0 + (free as f64 * rng.next_f64()) as i64 } else { s0.min(b.0 - len.0).max(a.0) };
            (Tick(start), Tick(start + len.0))
        })
        .collect()
}

/// `Part::Random`'s window for each cut `(source, length)` of an edit, in cut
/// order: every source's cuts spread over its usable range ([`spread_windows`]); `None` where
/// `usable` has no range for the source (a still or a solid).
pub fn random_windows(cuts: &[(ItemId, Tick)], usable: impl Fn(ItemId) -> Option<(Tick, Tick)>, rng: &mut Rng) -> Vec<Option<(Tick, Tick)>> {
    let mut out = vec![None; cuts.len()];
    let mut sources: Vec<ItemId> = vec![];
    for (item, _) in cuts {
        if !sources.contains(item) {
            sources.push(*item);
        }
    }
    for item in sources {
        let Some(range) = usable(item) else { continue };
        let at: Vec<usize> = cuts.iter().enumerate().filter(|(_, c)| c.0 == item).map(|(k, _)| k).collect();
        let lens: Vec<Tick> = at.iter().filter_map(|k| cuts.get(*k).map(|c| c.1)).collect();
        for (k, w) in at.into_iter().zip(spread_windows(range, &lens, rng)) {
            if let Some(slot) = out.get_mut(k) {
                *slot = Some(w);
            }
        }
    }
    out
}

/// "1 beat", "2 beats", "1.5 beats", "beat": the number of beats a length text asks for.
pub fn parse_beats(text: &str) -> Option<f64> {
    let t = text.trim().to_ascii_lowercase();
    let n = t.strip_suffix("beats").or_else(|| t.strip_suffix("beat"))?.trim();
    if n.is_empty() {
        return Some(1.0);
    }
    n.parse::<f64>().ok().filter(|v| v.is_finite() && *v > 0.0)
}

/// The spacing of the beat markers around `at`: the gap between the two markers that bracket it
/// (before the first or after the last: the nearest gap). `None` with fewer than two markers.
pub fn beat_spacing(markers: &[Tick], at: Tick) -> Option<Tick> {
    let mut m: Vec<Tick> = markers.to_vec();
    m.sort();
    m.dedup();
    if m.len() < 2 {
        return None;
    }
    let next = m.partition_point(|t| *t <= at).clamp(1, m.len() - 1);
    Some(*m.get(next)? - *m.get(next - 1)?)
}

/// The (video, sound) tracks for every cut of Edit to Music over
/// `from..end`: the first ones no clip with sound there (the music: a sound-only clip, a music
/// video) and not `music` (the clip named) uses, and that are not locked or off, else V1 / A1. One
/// sound track for all cuts: clip by clip, the one-frame pad of the previous cut made the next
/// one's sound alternate between two tracks. Only sound-only clips were avoided, so the cuts
/// overwrote a music video on V1, sound and all. The music is a clip with sound that
/// spans every cut (or the clip named), not any clip with sound: a second run went one track up
/// past the first run's cuts, and both runs' sound played.
pub fn cut_lanes(comp: &effectcraft_project::Comp, from: Tick, end: Tick, music: Option<effectcraft_project::LayerId>) -> (u16, u16) {
    let kept: Vec<&effectcraft_project::edit_sequence::ClipMeta> = comp
        .layers
        .iter()
        .filter(|o| o.in_point < end && from < o.out_point)
        .filter_map(|o| {
            let spans = o.in_point <= from && end <= o.out_point;
            o.clip.as_ref().filter(|m| Some(o.id) == music || (m.audio.is_some() && (m.video.is_none() || spans)))
        })
        .collect();
    let edit = comp.edit.as_ref();
    let closed = |tracks: Option<&Vec<effectcraft_project::edit_sequence::Track>>, lane: u16| {
        tracks.and_then(|t| t.get(lane as usize)).is_some_and(|t| t.locked || t.off)
    };
    let video = (0..=64).find(|&lane| !kept.iter().any(|m| m.video == Some(lane)) && !closed(edit.map(|e| &e.video_tracks), lane));
    let sound = (0..=64).find(|&lane| !kept.iter().any(|m| m.audio == Some(lane)) && !closed(edit.map(|e| &e.audio_tracks), lane));
    (video.unwrap_or(0), sound.unwrap_or(0))
}
