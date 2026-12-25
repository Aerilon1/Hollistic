//! Hollistic: every comp is a sequence. A plain composition (an older project's,
//! an import's, a precomp made from one) becomes a sequence here without changing how it renders.
//!
//! Its layers become clips on tracks chosen **from the stack order**, so [`normalise`] (which
//! derives the stack from the lanes) gives back exactly the stack it had: render order, track
//! mattes (a matte sits directly above its target) and 3D order don't change.
//!
//! - Walking the stack from the bottom, each layer's picture goes to the lowest video track at or
//!   above the previous one where it overlaps nothing and starts no earlier than the clip under
//!   it on that track (on one track a later clip is above an earlier one).
//! - Cameras, lights and nulls stay on the FX lane. An adjustment layer becomes an adjustment
//!   clip on a video track (it then keeps its place among the clips like any other); when the
//!   check below fails it stays an untracked adjustment layer on the FX lane instead.
//! - A layer whose lane can't keep its place (a sound-only layer above a picture in the same run,
//!   a caption, a layer with neither picture nor sound) gets no lane: it keeps its place in the
//!   stack and shows on a *virtual* lane, as every layer of a comp opened with `sequence.view
//!   edit` did before. So does a layer whose sound plays: a clip's sound gets a 5 ms de-click
//!   ramp at a hard cut that the layer's sound doesn't have. It becomes a clip
//!   when an Edit-view command first moves or trims it.
//! - Finally the result is checked: [`normalise`] and [`sync_comp`] must change nothing. When
//!   they would (a case the rules above miss), adjustment layers go back to the FX lane, and if
//!   that still isn't exact no layer gets a lane (the stored stack is kept as it is).
//!
//! Nothing here touches the undo history; callers decide whether it is an edit.

use std::collections::HashMap;

use effectcraft_time::Tick;

use super::{ClipMeta, EditLayout, is_adjustment_layer, is_bus, is_fx, normalise, source_has_audio, source_has_video, sync_comp};
use crate::{Comp, ItemId, Layer, Project};

/// How a plain comp became a sequence ([`adopt_comp`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Adopted {
    /// Layers that became clips on stored tracks.
    pub clips: usize,
    /// Layers left without a lane (FX lane or a virtual lane), keeping their place.
    pub untracked: usize,
    /// Adjustment layers that became adjustment clips.
    pub adjustment_clips: usize,
}

/// Make every plain comp of `p` a sequence ([`adopt_comp`]) with `layout`'s tracks and editing
/// options. Returns the comps changed.
pub fn adopt_plain_comps(p: &mut Project, layout: &EditLayout) -> Vec<ItemId> {
    let ids: Vec<ItemId> = p.comps().filter(|(_, c)| c.edit.is_none()).map(|(id, _)| *id).collect();
    adopt_items(p, &ids, layout)
}

/// [`adopt_plain_comps`] for the items `ids` (items that aren't plain comps are skipped).
pub fn adopt_items(p: &mut Project, ids: &[ItemId], layout: &EditLayout) -> Vec<ItemId> {
    let mut out = vec![];
    for id in ids {
        let Some(c) = p.comp(*id).filter(|c| c.edit.is_none()) else { continue };
        let mut c = c.clone();
        adopt_comp(p, &mut c, layout.clone());
        if let Some(slot) = p.comp_mut(*id) {
            *slot = c;
            out.push(*id);
        }
    }
    out
}

/// Make plain comp `comp` (of project `p`; it need not be in it yet) a sequence with `layout`,
/// its lanes from its stack order (see the module docs). A sequence is left as it is.
pub fn adopt_comp(p: &Project, comp: &mut Comp, mut layout: EditLayout) -> Adopted {
    if comp.edit.is_some() {
        return Adopted::default();
    }
    // A plain comp's length is its own (Composition Settings), not its content's.
    layout.length_by_hand = true;
    // Clip metadata left on a plain comp's layers did nothing there; it would come alive now.
    for l in comp.layers.iter_mut_where(|l| l.clip.is_some()) {
        l.clip = None;
    }
    for adjustment_clips in [true, false] {
        let mut probe = comp.clone();
        probe.edit = Some(layout.clone());
        let got = assign(p, &mut probe, adjustment_clips);
        if exact(&probe) {
            *comp = probe;
            return got;
        }
    }
    // No exact mapping: every layer keeps its stored place on a virtual lane.
    comp.edit = Some(layout);
    Adopted { untracked: comp.layers.len(), ..Adopted::default() }
}

/// [`normalise`] and [`sync_comp`] leave `comp` as it is.
fn exact(comp: &Comp) -> bool {
    let mut probe = comp.clone();
    normalise(&mut probe);
    sync_comp(&mut probe);
    // A bus spans the sequence (`sync_comp`); the mixdown ignores its in and out points.
    let same = |x: &Layer, y: &Layer| x == y || (is_bus(x) && Layer { in_point: y.in_point, out_point: y.out_point, ..x.clone() } == *y);
    probe.layers.len() == comp.layers.len()
        && probe.layers.iter().zip(comp.layers.iter()).all(|(x, y)| same(x, y))
        && probe.edit == comp.edit
        && probe.duration == comp.duration
}

/// Give `comp`'s layers lanes from the bottom of the stack up (see the module docs).
fn assign(p: &Project, comp: &mut Comp, adjustment_clips: bool) -> Adopted {
    let n = comp.layers.len();
    // A track bus of a comp turned back into a composition comes alive with the tracks: no clip
    // is routed to one (sound keeps going to the master, as it did).
    let buses = comp.layers.iter().any(|l| matches!(l.audio_bus, Some(crate::audio_mix::AudioBus::Track(_))));
    let mut video: HashMap<u16, Vec<(Tick, Tick)>> = HashMap::new();
    let mut audio: HashMap<u16, Vec<(Tick, Tick)>> = HashMap::new();
    let free = |lane: &HashMap<u16, Vec<(Tick, Tick)>>, k: u16, a: Tick, b: Tick| lane.get(&k).is_none_or(|v| v.iter().all(|&(x, y)| !(a < y && x < b)));
    // The in point of the last clip put on each video lane (it must not start later than the next).
    let mut last_in: HashMap<u16, Tick> = HashMap::new();
    let mut floor = 0u16;
    // A picture clip is already in this run (between two untracked FX layers): a sound-only clip
    // above it would be sorted under it.
    let mut picture_in_run = false;
    let mut metas: Vec<Option<ClipMeta>> = vec![None; n];
    let mut got = Adopted::default();
    for i in (0..n).rev() {
        let Some(l) = comp.layers.get(i) else { continue };
        let adjustment = adjustment_clips && is_adjustment_layer(l);
        if is_bus(l) || l.caption.is_some() {
            got.untracked += 1;
            continue;
        }
        if is_fx(l) && !adjustment {
            picture_in_run = false; // runs end at an untracked FX layer
            got.untracked += 1;
            continue;
        }
        let (a, b) = (l.in_point, l.out_point);
        let (has_v, has_a) = if adjustment { (true, false) } else { (source_has_video(p, l), source_has_audio(p, l) && !buses) };
        // As `layout` shows them: the switches pick the bars, a layer keeps at least one.
        let show_v = has_v && (l.switches.video || !(has_a && l.switches.audio));
        let show_a = has_a && (l.switches.audio || !show_v);
        // A clip's sound is de-clicked at its cuts (and a remap's holds); a layer's isn't.
        let plays = has_a && l.switches.audio;
        if (!show_v && !show_a) || plays || (!show_v && picture_in_run) {
            got.untracked += 1;
            continue;
        }
        let mut meta = ClipMeta::default();
        if show_v {
            let mut lane = floor;
            while !(free(&video, lane, a, b) && last_in.get(&lane).is_none_or(|&t| t <= a)) {
                let Some(next) = lane.checked_add(1) else { break };
                lane = next;
            }
            floor = lane;
            video.entry(lane).or_default().push((a, b));
            last_in.insert(lane, a);
            meta.video = Some(lane);
            picture_in_run = true;
        }
        if show_a {
            let mut lane = meta.video.filter(|&v| free(&audio, v, a, b)).unwrap_or(0);
            while !free(&audio, lane, a, b) {
                let Some(next) = lane.checked_add(1) else { break };
                lane = next;
            }
            audio.entry(lane).or_default().push((a, b));
            meta.audio = Some(lane);
        }
        if adjustment {
            got.adjustment_clips += 1;
        }
        got.clips += 1;
        if let Some(m) = metas.get_mut(i) {
            *m = Some(meta);
        }
    }
    let Some(mut edit) = comp.edit.take() else { return got };
    for (i, meta) in metas.into_iter().enumerate() {
        let Some(m) = meta else { continue };
        if let Some(v) = m.video {
            edit.ensure(false, v);
        }
        if let Some(a) = m.audio {
            edit.ensure(true, a);
        }
        if let Some(l) = comp.layers.get_mut(i) {
            l.clip = Some(m);
        }
    }
    comp.edit = Some(edit);
    got
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use std::sync::Arc;

    use effectcraft_time::FrameRate;

    use super::super::{BarKind, Fade, is_adjustment_clip, layout};
    use super::*;
    use crate::{Footage, FootageKind, ItemKind, Label, LayerId, LayerSource, MatteKind, Solid, TrackMatte, build};

    fn secs(s: f64) -> Tick {
        Tick::from_seconds_f64(s)
    }

    /// A project with a plain 10 s comp (`cid`), a solid, an A/V clip and a music file.
    struct Fx {
        p: Project,
        cid: ItemId,
        solid: ItemId,
        av: ItemId,
        music: ItemId,
    }

    fn fixture() -> Fx {
        let mut p = Project::default();
        let c = Comp::new(640, 360, FrameRate::FPS_30, secs(10.0));
        let cid = p.add_item("Plain", Label::None, None, ItemKind::Comp(Arc::new(c)));
        let solid = p.add_item("Solid", Label::None, None, ItemKind::Solid(Solid { color: [1.0, 0.0, 0.0], width: 640, height: 360, pixel_aspect: 1.0 }));
        let foot = |video: bool, audio: bool| Footage {
            has_video: video,
            has_audio: audio,
            kind: if video { FootageKind::Video } else { FootageKind::Audio },
            width: 640,
            height: 360,
            duration: secs(20.0),
            frame_rate: FrameRate::FPS_30,
            ..Footage::default()
        };
        let av = p.add_item("a.mp4", Label::None, None, ItemKind::Footage(foot(true, true)));
        let music = p.add_item("music.wav", Label::None, None, ItemKind::Footage(foot(false, true)));
        Fx { p, cid, solid, av, music }
    }

    /// Put a layer of `source` at [a, b) at the bottom of the stack (so a test builds the stack
    /// top first).
    fn add(fx: &mut Fx, name: &str, source: LayerSource, a: f64, b: f64) -> LayerId {
        let comp = fx.p.comp(fx.cid).unwrap().clone();
        let mut l = build::layer(&mut fx.p, &comp, name, source, (640, 360), Some(secs(20.0)));
        l.start_time = secs(a);
        l.in_point = secs(a);
        l.out_point = secs(b);
        let id = l.id;
        fx.p.comp_mut(fx.cid).unwrap().layers.push(l);
        id
    }

    fn solid(fx: &mut Fx, name: &str, a: f64, b: f64) -> LayerId {
        let item = fx.solid;
        add(fx, name, LayerSource::Solid { item }, a, b)
    }

    fn order(c: &Comp) -> Vec<LayerId> {
        c.layers.iter().map(|l| l.id).collect()
    }

    /// Adopt the comp; check it is a sequence whose stack didn't move, that normalising and
    /// syncing it change nothing, and that only clip metadata was added.
    fn adopt(fx: &mut Fx) -> Adopted {
        let before = fx.p.comp(fx.cid).unwrap().clone();
        let p = fx.p.clone();
        let mut c = before.clone();
        let got = adopt_comp(&p, &mut c, EditLayout::default());
        assert!(c.edit.is_some(), "a sequence now");
        assert_eq!(order(&c), order(&before), "the stack order is kept");
        let mut probe = c.clone();
        normalise(&mut probe);
        sync_comp(&mut probe);
        assert_eq!(order(&probe), order(&before), "normalise gives the same order back");
        assert_eq!(probe.layers, c.layers, "normalise and sync change no layer");
        for (a, b) in c.layers.iter().zip(before.layers.iter()) {
            assert_eq!(Layer { clip: None, ..a.clone() }, Layer { clip: None, ..b.clone() }, "only clip metadata is added");
        }
        *fx.p.comp_mut(fx.cid).unwrap() = c;
        got
    }

    fn vlane(fx: &Fx, id: LayerId) -> Option<u16> {
        fx.p.comp(fx.cid).unwrap().layer(id).unwrap().clip.as_ref().and_then(|c| c.video)
    }

    #[test]
    fn a_track_matte_pair_keeps_the_matte_directly_above_its_target() {
        let mut fx = fixture();
        let top = solid(&mut fx, "Top", 0.0, 10.0);
        let matte = solid(&mut fx, "Matte", 0.0, 10.0);
        let target = solid(&mut fx, "Target", 0.0, 10.0);
        let bg = solid(&mut fx, "Bg", 0.0, 10.0);
        {
            let c = fx.p.comp_mut(fx.cid).unwrap();
            c.layer_mut(target).unwrap().track_matte = Some(TrackMatte { layer: matte, kind: MatteKind::Luma });
            c.layer_mut(matte).unwrap().switches.video = false;
        }
        let got = adopt(&mut fx);
        assert_eq!(got.clips, 4);
        assert_eq!([vlane(&fx, bg), vlane(&fx, target), vlane(&fx, matte), vlane(&fx, top)], [Some(0), Some(1), Some(2), Some(3)]);
        let c = fx.p.comp(fx.cid).unwrap();
        let (m, t) = (c.layers.iter().position(|l| l.id == matte).unwrap(), c.layers.iter().position(|l| l.id == target).unwrap());
        assert_eq!(m + 1, t, "the matte sits directly above its target");
    }

    #[test]
    fn interleaved_overlaps_get_their_own_tracks_and_keep_the_stack() {
        let mut fx = fixture();
        // Top first: an early layer over a late one over a middle one, all overlapping a neighbour.
        let a = solid(&mut fx, "A", 0.0, 3.0);
        let b = solid(&mut fx, "B", 6.0, 9.0);
        let c = solid(&mut fx, "C", 2.0, 7.0);
        let d = solid(&mut fx, "D", 5.0, 10.0);
        let e = solid(&mut fx, "E", 0.0, 4.0);
        adopt(&mut fx);
        // E (bottom) on V1; D misses E and starts later: V1 too; C overlaps both: V2; B overlaps C:
        // V3; A misses B but starts before it (on one track a later clip is on top): V4.
        assert_eq!([e, d, c, b, a].map(|id| vlane(&fx, id)), [Some(0), Some(0), Some(1), Some(2), Some(3)]);
        // The Edit view shows them on those tracks (stored, not virtual), one row each.
        let lay = layout(&fx.p, fx.p.comp(fx.cid).unwrap());
        assert!(lay.bars.iter().all(|b| !b.virtual_lane && b.row == 0), "{:?}", lay.bars);
    }

    #[test]
    fn three_d_layers_with_a_camera_and_a_null_keep_their_order() {
        let mut fx = fixture();
        let cam = add(&mut fx, "Cam", LayerSource::Camera, 0.0, 10.0);
        let card = solid(&mut fx, "Card", 0.0, 10.0);
        let flat = solid(&mut fx, "Flat 2D", 0.0, 10.0);
        let null = add(&mut fx, "Rig", LayerSource::Null, 0.0, 10.0);
        let floor = solid(&mut fx, "Floor", 0.0, 10.0);
        {
            let c = fx.p.comp_mut(fx.cid).unwrap();
            for id in [card, floor] {
                c.layer_mut(id).unwrap().switches.three_d = true;
            }
        }
        let got = adopt(&mut fx);
        assert_eq!((got.clips, got.untracked), (3, 2));
        assert_eq!((vlane(&fx, cam), vlane(&fx, null)), (None, None), "the camera and the null stay on the FX lane");
        let lay = layout(&fx.p, fx.p.comp(fx.cid).unwrap());
        assert!(lay.bar(cam, BarKind::Fx).is_some() && lay.bar(null, BarKind::Fx).is_some());
        assert_eq!([vlane(&fx, floor), vlane(&fx, flat), vlane(&fx, card)], [Some(0), Some(1), Some(2)]);
    }

    #[test]
    fn adjustment_layers_between_layers_become_adjustment_clips_in_place() {
        let mut fx = fixture();
        let top = solid(&mut fx, "Top", 0.0, 10.0);
        let adj = solid(&mut fx, "Adjust", 2.0, 8.0);
        let mid = solid(&mut fx, "Mid", 0.0, 10.0);
        let low = solid(&mut fx, "Low", 4.0, 6.0);
        let adj2 = solid(&mut fx, "Adjust 2", 0.0, 10.0);
        let bg = solid(&mut fx, "Bg", 0.0, 10.0);
        {
            let c = fx.p.comp_mut(fx.cid).unwrap();
            for id in [adj, adj2] {
                c.layer_mut(id).unwrap().switches.adjustment = true;
            }
        }
        let got = adopt(&mut fx);
        assert_eq!(got.adjustment_clips, 2);
        let c = fx.p.comp(fx.cid).unwrap();
        assert!(is_adjustment_clip(c.layer(adj).unwrap()) && is_adjustment_clip(c.layer(adj2).unwrap()));
        assert_eq!([bg, adj2, low, mid, adj, top].map(|id| vlane(&fx, id)), [0, 1, 2, 3, 4, 5].map(Some));
    }

    #[test]
    fn a_precomp_nest_and_its_parent_become_sequences() {
        let mut fx = fixture();
        let mut inner = Comp::new(640, 360, FrameRate::FPS_30, secs(4.0));
        for name in ["Wiggle", "Canvas"] {
            let l = build::layer(&mut fx.p, &inner, name, LayerSource::Solid { item: fx.solid }, (640, 360), None);
            inner.layers.push(l);
        }
        let nest = fx.p.add_item("Nest", Label::None, None, ItemKind::Comp(Arc::new(inner)));
        let title = solid(&mut fx, "Title", 0.0, 10.0);
        let pre = add(&mut fx, "Nest", LayerSource::Comp { item: nest }, 1.0, 5.0);
        let bg = solid(&mut fx, "Bg", 0.0, 10.0);
        let before = fx.p.clone();
        let changed = adopt_plain_comps(&mut fx.p, &EditLayout::default());
        assert_eq!(changed.len(), 2, "the comp and its precomp");
        for id in [fx.cid, nest] {
            assert_eq!(order(fx.p.comp(id).unwrap()), order(before.comp(id).unwrap()));
            assert!(fx.p.comp(id).unwrap().edit.as_ref().is_some_and(|e| e.length_by_hand), "a composition's length stays its own");
        }
        assert_eq!([vlane(&fx, bg), vlane(&fx, pre), vlane(&fx, title)], [Some(0), Some(1), Some(2)]);
        assert!(fx.p.comp(nest).unwrap().layers.iter().all(|l| l.clip.is_some()));
        // Twice is once: sequences are left alone.
        let again = fx.p.clone();
        assert!(adopt_plain_comps(&mut fx.p, &EditLayout::default()).is_empty());
        assert_eq!(fx.p, again);
    }

    #[test]
    fn layers_whose_sound_plays_keep_their_place_on_a_virtual_lane() {
        let mut fx = fixture();
        let (av, music) = (fx.av, fx.music);
        let song = add(&mut fx, "Song", LayerSource::Footage { item: music }, 0.0, 10.0);
        let clip = add(&mut fx, "Clip", LayerSource::Footage { item: av }, 0.0, 5.0);
        let muted = add(&mut fx, "Muted", LayerSource::Footage { item: music }, 0.0, 10.0);
        let quiet = add(&mut fx, "Quiet", LayerSource::Footage { item: av }, 2.0, 8.0);
        let under = add(&mut fx, "Under", LayerSource::Footage { item: music }, 0.0, 10.0);
        {
            let c = fx.p.comp_mut(fx.cid).unwrap();
            for id in [quiet, muted, under] {
                c.layer_mut(id).unwrap().switches.audio = false;
            }
        }
        let got = adopt(&mut fx);
        let c = fx.p.comp(fx.cid).unwrap();
        let lanes = |id: LayerId| c.layer(id).unwrap().clip.as_ref().map(|m| (m.video, m.audio));
        assert_eq!(lanes(song), None, "its sound plays: no lane (a clip's sound is de-clicked)");
        assert_eq!(lanes(clip), None);
        assert_eq!(lanes(quiet), Some((Some(0), None)), "muted: its picture is a clip");
        assert_eq!(lanes(under), Some((None, Some(0))), "a muted sound at the bottom is a clip");
        assert_eq!(lanes(muted), None, "a sound-only clip over a picture would be sorted under it");
        assert_eq!((got.clips, got.untracked), (2, 3));
        let lay = layout(&fx.p, c);
        assert!(lay.bar(song, BarKind::Audio).is_some_and(|b| b.virtual_lane));
    }

    #[test]
    fn stale_clip_metadata_on_a_plain_comp_is_dropped_not_baked() {
        let mut fx = fixture();
        let a = solid(&mut fx, "A", 0.0, 10.0);
        let fade = Fade { len: secs(1.0), curve: super::super::FadeCurve::Smooth, video: true, audio: true };
        fx.p.comp_mut(fx.cid).unwrap().layer_mut(a).unwrap().clip = Some(ClipMeta { video: Some(7), fade_in: Some(fade), ..ClipMeta::default() });
        let before = fx.p.comp(fx.cid).unwrap().clone();
        let mut c = before.clone();
        adopt_comp(&fx.p, &mut c, EditLayout::default());
        let l = c.layer(a).unwrap();
        assert_eq!(l.clip.as_ref().map(|m| (m.video, m.fade_in.is_none())), Some((Some(0), true)));
        assert_eq!(l.props, before.layer(a).unwrap().props, "no fade was baked");
    }

    #[test]
    fn a_sequence_is_left_as_it_is() {
        let fx = fixture();
        let mut c = fx.p.comp(fx.cid).unwrap().clone();
        c.edit = Some(EditLayout::default());
        let was = c.clone();
        assert_eq!(adopt_comp(&fx.p, &mut c, EditLayout::default()), Adopted::default());
        assert_eq!(c, was);
    }
}
