//! frame-cache migration on edits.
//!
//! An edit that changes pixels gives its comp a new [`super::comp_content`] identity, and the
//! frames cached for the old one stopped matching: trimming one clip emptied the whole green
//! cache bar. [`kept_frames`] compares the two versions of a comp and says which frames the edit
//! can't have changed; [`Frames::identity`] then moves those frames to the new identity
//! ([`Frames::migrate_frames`]).
//!
//! The rule is conservative: a layer that changed only invalidates its own old and new spans
//! when nothing else can see it. Whenever an edit could reach other frames (parents, track mattes,
//! layers another layer's effect reads, adjustment layers, effects that read other times, frame
//! blending, motion blur, expressions, nested comps, project settings) every frame renders again,
//! as before.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::ops::Range;
use std::sync::Arc;

use effectcraft_engine::project::{Comp, FrameBlend, GroupKind, Item, ItemId, ItemKind, Layer, LayerId, Node, Project, PropGroup};

use super::frames_identity::{ProjectFlags, shell};
use super::{Cache, FrameKey, Frames};

/// Which cached frames of a comp an edit keeps (comp frame numbers, as in [`FrameKey::frame`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Kept {
    /// Every frame draws the same pixels.
    All,
    /// The edit can reach any frame: none is kept.
    None,
    /// Every frame but those in these ranges (sorted, disjoint).
    Except(Vec<Range<i64>>),
}

impl Kept {
    /// Whether frame `frame` is kept.
    pub fn keeps(&self, frame: i64) -> bool {
        match self {
            Kept::All => true,
            Kept::None => false,
            Kept::Except(r) => !r.iter().any(|r| r.contains(&frame)),
        }
    }
}

/// Whether `effect` reads its layer at other times than the frame's (the rule of
/// `render/src/cache.rs` `reads_other_times`: Echo, Timewarp, Flow Retime…, and package the
/// `effects::READS_OTHER_TIMES`: Jolt, Facet Trace; a test-only id in test builds).
pub fn reads_other_times(effect: &str) -> bool {
    const TEST_IDS: &[&str] = if cfg!(test) { &["ec.test.readsothertimes"] } else { &[] };
    effect.starts_with("ec.time.") || effectcraft_engine::effects::READS_OTHER_TIMES.contains(&effect) || TEST_IDS.contains(&effect)
}

/// The frames of `comp` that draw the same pixels in `old` and `new` (see the module docs).
pub fn kept_frames(old: &Project, new: &Project, comp: ItemId) -> Kept {
    kept_frames_with(old, new, comp, [ProjectFlags::of(old), ProjectFlags::of(new)])
}

/// [`kept_frames`] with both projects' [`ProjectFlags`] already known
/// ([`ProjectFlags::cached`]: `Frames::identity` walked both versions already).
pub(super) fn kept_frames_with(old: &Project, new: &Project, comp: ItemId, [fo, fnew]: [ProjectFlags; 2]) -> Kept {
    let (Some(a), Some(b)) = (old.comp(comp), new.comp(comp)) else { return Kept::None };
    // Expressions can read anything at any time; project settings change every pixel.
    if old.settings != new.settings || fo.expressions || fnew.expressions {
        return Kept::None;
    }
    // The same rules as `Frames::identity` for markers (Flow Retime's
    // `cut` / `hold` markers); layer names count only for expressions, which returned above.
    // And Flicker / Jolt's Trigger ▸ Sequence Markers.
    let markers_count = fo.flow_markers || fnew.flow_markers || fo.beat_markers || fnew.beat_markers;
    if !same_comp_fields(a, b, markers_count) || old.item(comp).map(|i| &i.proxy) != new.item(comp).map(|i| &i.proxy) {
        return Kept::None;
    }
    // Layers pair by id (a damaged comp with one id twice can't be paired), and
    // Solo is comp-wide: a soloed layer hides the others at every time, not only in its span.
    if has_duplicate_ids(a) || has_duplicate_ids(b) || any_solo(a) != any_solo(b) {
        return Kept::None;
    }
    // upstream's `same_pixels` leaves the audio out unless something draws it: a
    // visualiser's source (`heard_layers`), or an audio layer drawing its own sound.
    let (ho, hn) = (old.heard_layers(), new.heard_layers());
    let heard = |l: &Layer| {
        ho.contains(comp, l.id)
            || hn.contains(comp, l.id)
            || effectcraft_render::eval::audio_canvas(old, l).is_some()
            || effectcraft_render::eval::audio_canvas(new, l).is_some()
    };
    let changed = changed_layers(a, b, markers_count, &heard);
    // A visualiser hearing the comp's sound reads it around its own frames too
    // (its window, its release): a change to that sound renders all its frames again.
    if a.layers.iter().chain(b.layers.iter()).any(effectcraft_engine::project::mix_heard::hears_comp)
        && effectcraft_render::audio::processed_audio::comp_sound_key(old, comp) != effectcraft_render::audio::processed_audio::comp_sound_key(new, comp)
    {
        return Kept::None;
    }
    // (Also with no changed layer: what the unchanged ones draw, a nested comp, may have changed.)
    if reaches_other_frames(a, b, &changed) || !unchanged_sources_same(old, new, comp, b, &changed, markers_count) {
        return Kept::None;
    }
    if changed.is_empty() {
        return Kept::All;
    }
    let mut spans: Vec<Range<i64>> = Vec::new();
    for c in [a, b] {
        for l in c.layers.iter().filter(|l| changed.contains(&l.id)) {
            spans.push(span(c, l));
        }
    }
    Kept::Except(merge(spans))
}

/// The comp frames layer `l` of `c` can draw, rounded outward by one frame.
fn span(c: &Comp, l: &Layer) -> Range<i64> {
    let start = c.frame_rate.frame_at(l.in_point).saturating_sub(1);
    let end = c.frame_rate.frame_at(l.out_point).saturating_add(2);
    start..end.max(start)
}

/// Whether two layers of `c` share an id.
fn has_duplicate_ids(c: &Comp) -> bool {
    let mut seen = HashSet::with_capacity(c.layers.len());
    !c.layers.iter().all(|l| seen.insert(l.id))
}

/// `Renderer::visible_layers`' rule: some audio / video layer is soloed (at any
/// time), so only soloed layers draw.
fn any_solo(c: &Comp) -> bool {
    c.layers.iter().any(|l| l.switches.solo && l.source.is_av())
}

/// `spans` sorted, with overlapping and touching ranges joined.
fn merge(mut spans: Vec<Range<i64>>) -> Vec<Range<i64>> {
    spans.sort_by_key(|r| (r.start, r.end));
    let mut out: Vec<Range<i64>> = Vec::with_capacity(spans.len());
    for r in spans {
        match out.last_mut() {
            Some(last) if r.start <= last.end => last.end = last.end.max(r.end),
            _ => out.push(r),
        }
    }
    out
}

/// The comps' own settings (everything but the layers) draw the same pixels.
fn same_comp_fields(a: &Comp, b: &Comp, markers_count: bool) -> bool {
    // Copies without the layers (cloning the whole comp took ~150 ms per side on
    // 10 000 caption layers).
    super::same_pixels(&shell(a), &shell(b), markers_count)
}

/// Layer `a` draws the same pixels as `b`: [`Layer::same_pixels`], with markers and names
/// ignored as in [`super::same_pixels_but_names`] unless something reads them.
pub(super) fn same_layer(a: &Layer, b: &Layer, markers_count: bool, names_count: bool) -> bool {
    if a == b {
        return true;
    }
    if markers_count && names_count {
        return a.same_pixels(b);
    }
    let mut c = a.clone();
    if !markers_count {
        c.markers.clone_from(&b.markers);
        c.markers_locked = b.markers_locked;
    }
    if !names_count {
        c.name.clone_from(&b.name);
        c.label = b.label;
        c.comment.clone_from(&b.comment);
    }
    c.same_pixels(b)
}

/// Layers added, removed, edited or moved in the stack (relative to the layers both versions
/// have, so deleting a layer doesn't move the ones below it).
fn changed_layers(a: &Comp, b: &Comp, markers_count: bool, heard: &dyn Fn(&Layer) -> bool) -> HashSet<LayerId> {
    let olds: HashMap<LayerId, &Layer> = a.layers.iter().map(|l| (l.id, l)).collect();
    let news: HashMap<LayerId, &Layer> = b.layers.iter().map(|l| (l.id, l)).collect();
    let mut changed: HashSet<LayerId> = HashSet::new();
    for l in &a.layers {
        match news.get(&l.id) {
            Some(n) if same_layer(l, n, markers_count, false) && (!heard(l) || l.same_pixels_with(n, markers_count, true)) => {}
            _ => {
                changed.insert(l.id);
            }
        }
    }
    changed.extend(b.layers.iter().filter(|l| !olds.contains_key(&l.id)).map(|l| l.id));
    changed.extend(moved_layers(a, b));
    changed
}

/// The layers of both versions whose place among the others changed: those outside a longest run
/// that kept its order.
fn moved_layers(a: &Comp, b: &Comp) -> Vec<LayerId> {
    let pos: HashMap<LayerId, usize> = b.layers.iter().enumerate().map(|(i, l)| (l.id, i)).collect();
    let seq: Vec<(LayerId, usize)> = a.layers.iter().filter_map(|l| pos.get(&l.id).map(|p| (l.id, *p))).collect();
    if seq.windows(2).all(|w| w.first().map(|x| x.1) < w.get(1).map(|x| x.1)) {
        return Vec::new();
    }
    // Longest increasing run of new positions (patience sorting): `tails[k]` is the index in
    // `seq` of the smallest last position of a run of length k + 1.
    let mut tails: Vec<usize> = Vec::new();
    let mut prev: Vec<Option<usize>> = vec![None; seq.len()];
    for (i, (_, p)) in seq.iter().enumerate() {
        let k = tails.partition_point(|t| seq.get(*t).is_some_and(|x| x.1 < *p));
        if let Some(slot) = prev.get_mut(i) {
            *slot = k.checked_sub(1).and_then(|j| tails.get(j).copied());
        }
        match tails.get_mut(k) {
            Some(t) => *t = i,
            None => tails.push(i),
        }
    }
    let mut keep: HashSet<usize> = HashSet::new();
    let mut cur = tails.last().copied();
    while let Some(i) = cur {
        if !keep.insert(i) {
            break;
        }
        cur = prev.get(i).copied().flatten();
    }
    seq.iter().enumerate().filter(|(i, _)| !keep.contains(i)).map(|(_, (id, _))| *id).collect()
}

/// Every layer id a layer's properties refer to (effect layer pickers, static or keyframed).
fn layer_refs(g: &PropGroup, out: &mut Vec<u64>) {
    for c in &g.children {
        match c {
            Node::Prop(p) => {
                out.extend(p.value.as_layer());
                out.extend(p.keys.iter().filter_map(|k| k.value.as_layer()));
            }
            Node::Group(sub) => layer_refs(sub, out),
        }
    }
}

/// Whether the layer has an effect (on or off) that reads it at other times.
fn has_time_effect(g: &PropGroup) -> bool {
    matches!(&g.kind, GroupKind::Effect { effect } if reads_other_times(effect)) || g.groups().any(has_time_effect)
}

/// Whether a change to one of `changed` can show outside its own spans: it is a
/// parent, a track matte (or the layer above a matte user), a layer another layer's properties
/// refer to (Displacement Map, an audio visualiser's Audio Layer: a volume edit changes its
/// pixels), or a changed layer is an adjustment layer, reads other times or other layers, or
/// has frame blending or motion blur on. An adjustment layer reading other times sees the comp
/// below at those times, so then any change counts.
fn reaches_other_frames(a: &Comp, b: &Comp, changed: &HashSet<LayerId>) -> bool {
    for c in [a, b] {
        for (i, l) in c.layers.iter().enumerate() {
            if l.parent.is_some_and(|p| changed.contains(&p)) || l.switches.ai_protect.is_some_and(|p| changed.contains(&p)) {
                return true;
            }
            if let Some(tm) = l.track_matte {
                let above = i.checked_sub(1).and_then(|j| c.layers.get(j));
                if changed.contains(&tm.layer) || above.is_some_and(|x| changed.contains(&x.id)) {
                    return true;
                }
            }
            let mut refs = Vec::new();
            layer_refs(&l.props, &mut refs);
            // A layer reading itself (a visualiser on its own audio) stays inside its own span.
            if refs.iter().any(|r| *r != l.id.0 && changed.contains(&LayerId(*r))) {
                return true;
            }
            if l.switches.adjustment && has_time_effect(&l.props) {
                return true;
            }
            if changed.contains(&l.id)
                && (l.switches.adjustment
                    || has_time_effect(&l.props)
                    || l.switches.frame_blend != FrameBlend::Off
                    || l.switches.motion_blur
                    || l.switches.ai_protect.is_some()
                    || refs.iter().any(|r| *r != l.id.0))
            {
                return true;
            }
        }
    }
    // A matte user that gains, loses or switches its matte changes how that matte shows.
    changed.iter().any(|id| a.layer(*id).and_then(|l| l.track_matte) != b.layer(*id).and_then(|l| l.track_matte))
}

/// The items the unchanged layers draw (footage, solids, nested comps and everything those
/// draw) are the same in both projects. Items only changed layers draw only show inside those
/// layers' spans.
fn unchanged_sources_same(old: &Project, new: &Project, comp: ItemId, b: &Comp, changed: &HashSet<LayerId>, markers_count: bool) -> bool {
    let mut stack: Vec<ItemId> = b.layers.iter().filter(|l| !changed.contains(&l.id)).filter_map(|l| l.source.item()).collect();
    let mut seen: BTreeSet<ItemId> = BTreeSet::new();
    while let Some(id) = stack.pop() {
        if !seen.insert(id) {
            continue;
        }
        if id == comp {
            // A comp drawing itself: not worth reasoning about.
            return false;
        }
        let (Some(x), Some(y)) = (old.item(id), new.item(id)) else { return false };
        if !same_item(x, y, markers_count) {
            return false;
        }
        if let ItemKind::Comp(c) = &y.kind {
            stack.extend(c.layers.iter().filter_map(|l| l.source.item()));
        }
    }
    true
}

/// Item `x` draws the same pixels as `y` (comps by [`super::same_pixels_but_names`], other
/// items by value, proxies included).
fn same_item(x: &Item, y: &Item, markers_count: bool) -> bool {
    if x.proxy != y.proxy {
        return false;
    }
    match (&x.kind, &y.kind) {
        (ItemKind::Comp(p), ItemKind::Comp(q)) => Arc::ptr_eq(p, q) || super::same_pixels_but_names(p, q, markers_count, false),
        (ItemKind::Comp(_), _) | (_, ItemKind::Comp(_)) => false,
        (p, q) => p == q,
    }
}

impl Cache {
    /// Move the frames of identity `from` of `comp` that `kept` keeps to identity `to`. They keep
    /// their place in the eviction order and their `revision` (so [`Frames::get_for_viewer`]
    /// never takes one for a newer render). Where `to` already has the frame, both stay. Returns
    /// how many moved.
    fn rekey(&mut self, from: u64, to: u64, comp: u64, kept: &Kept) -> usize {
        let moved: HashSet<FrameKey> = self
            .map
            .keys()
            .filter(|k| k.content == from && k.comp == comp && kept.keeps(k.frame) && !self.map.contains_key(&FrameKey { content: to, ..**k }))
            .copied()
            .collect();
        if moved.is_empty() {
            return 0;
        }
        for k in &moved {
            if let Some(img) = self.map.remove(k) {
                self.map.insert(FrameKey { content: to, ..*k }, img);
                // The scale index follows.
                self.scales.removed(k);
                self.scales.added(&FrameKey { content: to, ..*k });
                self.provisional.moved(k, FrameKey { content: to, ..*k });
            }
        }
        // A stale `order` entry of a new key (its frame went, the entry stayed)
        // would leave the moved frame in line twice, evicted at the older place: drop those first.
        // A frame being read back past the GPU budget stays marked under its new key.
        let new_keys: HashSet<FrameKey> = moved.iter().map(|k| FrameKey { content: to, ..*k }).collect();
        self.order.retain(|k| !new_keys.contains(k));
        for k in &moved {
            if self.demoting.remove(k) {
                self.demoting.insert(FrameKey { content: to, ..*k });
            }
        }
        // (The keys compare without their revision.)
        for k in self.order.iter_mut() {
            if moved.contains(k) {
                k.content = to;
            }
        }
        self.generation += 1;
        moved.len()
    }
}

impl Frames {
    /// The comp got the new identity `to` in `project`; `from` is its previous identity and the
    /// project it was taken in. The cached frames of `from` the edit can't have changed
    /// ([`kept_frames`]) become frames of `to` (RAM cache only: disk frames keep their keys).
    /// `to`'s keeper (the snapshot [`Frames::content_of`] keeps for it) holds the comp addresses
    /// `to` hashes, so the moved frames stay valid as long as that identity is kept.
    pub(super) fn migrate_frames(&self, from: (u64, Arc<Project>), project: &Arc<Project>, to: u64, comp: ItemId) {
        let (from, old) = from;
        if from == to {
            return;
        }
        let has_frames = self.cache.lock().map(|c| c.map.keys().any(|k| k.content == from && k.comp == comp.0)).unwrap_or(false);
        // The old identity must still describe the old project: it also hashes state outside the
        // project (the installed AI interpolator and processor), whose change re-renders all.
        if !has_frames || super::comp_content(&old, comp) != from {
            return;
        }
        let kept = kept_frames_with(&old, project, comp, [ProjectFlags::cached(&old), ProjectFlags::cached(project)]);
        if kept == Kept::None {
            return;
        }
        if let Ok(mut c) = self.cache.lock() {
            let n = c.rekey(from, to, comp.0, &kept);
            log::debug!(target: "effectcraft::prefetch", "{n} cached frames kept across an edit ({kept:?})");
        }
    }
}

#[cfg(test)]
#[path = "tests_frame_migrate.rs"]
mod tests;
