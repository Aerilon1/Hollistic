//! frame-cache migration on edits (`frame_migrate.rs`).
//!
//! The comp of most tests ([`seq`]) is 16 × 16 at 25 fps, 4 s long (frames 0..100). A layer from
//! `in` to `out` seconds invalidates frames `frame_at(in) - 1 .. frame_at(out) + 2`.

use std::sync::Arc;

use effectcraft_color::Label;
use effectcraft_engine::effects;
use effectcraft_engine::project::build::{self, Ids};
use effectcraft_engine::project::{
    Comp, Expression, Footage, FootageKind, FrameBlend, GroupKind, ItemId, ItemKind, Layer, LayerId, LayerSource, MatteKind, Project, PropGroup, Solid,
    TrackMatte, Value,
};
use effectcraft_engine::render::{FootageSource, Image, RenderOpts, Renderer};
use effectcraft_engine::time::{FrameRate, Tick};

use super::{Kept, kept_frames};
use crate::frames::{FrameImage, FrameKey, Frames};

const FRAMES: i64 = 100;

/// Every frame but those in these `[start, end)` ranges.
fn except(ranges: &[(i64, i64)]) -> Kept {
    Kept::Except(ranges.iter().map(|(a, b)| *a..*b).collect())
}

fn secs(s: f64) -> Tick {
    Tick::from_seconds_f64(s)
}

/// A `size` × `size` solid layer in `color`, from `from` to `to` seconds.
fn solid(p: &mut Project, comp: &Comp, name: &str, color: [f32; 3], size: u32, from: f64, to: f64) -> Layer {
    let item = p.add_item(name, Label::Red, None, ItemKind::Solid(Solid { color, width: size, height: size, pixel_aspect: 1.0 }));
    let mut l = build::layer(p, comp, name, LayerSource::Solid { item }, (size, size), None);
    l.in_point = secs(from);
    l.out_point = secs(to);
    l
}

/// The test sequence, top to bottom: a red 8 × 8 `clip` from 1 s to 2 s (frames 25..50), a green
/// 6 × 6 `g1` from 2.5 s to 3.25 s over a blue 6 × 6 `g2` from 3 s to 3.5 s (they overlap from
/// 3 s), and a grey `bg` over the whole comp.
struct Seq {
    p: Project,
    comp: ItemId,
    clip: LayerId,
    g1: LayerId,
    g2: LayerId,
    bg: LayerId,
}

fn seq() -> Seq {
    let mut p = Project::default();
    let mut c = Comp::new(16, 16, FrameRate::new(25, 1), secs(4.0));
    let clip = solid(&mut p, &c, "clip", [1.0, 0.0, 0.0], 8, 1.0, 2.0);
    let g1 = solid(&mut p, &c, "g1", [0.0, 1.0, 0.0], 6, 2.5, 3.25);
    let g2 = solid(&mut p, &c, "g2", [0.0, 0.0, 1.0], 6, 3.0, 3.5);
    let bg = solid(&mut p, &c, "bg", [0.3, 0.3, 0.3], 16, 0.0, 4.0);
    let ids = (clip.id, g1.id, g2.id, bg.id);
    c.layers = vec![clip, g1, g2, bg].into();
    let comp = p.add_item("Seq", Label::Sandstone, None, ItemKind::Comp(c.into()));
    Seq { p, comp, clip: ids.0, g1: ids.1, g2: ids.2, bg: ids.3 }
}

/// `p` with `f` applied to its comp `comp` (a new comp `Arc`, as an edit makes).
fn edited(p: &Project, comp: ItemId, f: impl FnOnce(&mut Comp)) -> Project {
    let mut q = p.clone();
    f(q.comp_mut(comp).expect("comp"));
    q
}

fn layer_mut(c: &mut Comp, id: LayerId) -> &mut Layer {
    c.layer_mut(id).expect("layer")
}

/// Layer `id` of `comp` in `p`, changed by `f`.
fn edit_layer(p: &mut Project, comp: ItemId, id: LayerId, f: impl FnOnce(&mut Layer)) {
    f(layer_mut(p.comp_mut(comp).expect("comp"), id));
}

/// A new solid on top of `comp` in `p`.
fn add_solid(p: &mut Project, comp: ItemId, name: &str, from: f64, to: f64) -> LayerId {
    let c = p.comp(comp).cloned().expect("comp");
    let l = solid(p, &c, name, [1.0, 1.0, 0.0], 4, from, to);
    let id = l.id;
    p.comp_mut(comp).expect("comp").layers.insert(0, l);
    id
}

/// Effect `id` added to layer `layer`.
fn add_effect(p: &mut Project, comp: ItemId, layer: LayerId, id: &str) {
    let mut next = p.next_id;
    let g = match effects::find(id) {
        Some(spec) => effects::instantiate(spec, &mut Ids(&mut next), spec.name, [16.0, 16.0]),
        // An effect this build no longer has, as an old project holds it.
        None => {
            next += 1;
            let mut g = effectcraft_engine::project::PropGroup::new(next, id, id);
            g.kind = effectcraft_engine::project::GroupKind::Effect { effect: id.into() };
            g
        }
    };
    p.next_id = next;
    edit_layer(p, comp, layer, |l| l.props.sub_mut("effects").expect("effects").children.push(g.into()));
}

/// Shorten layer `id`'s out point to 3.9 s.
fn trim(p: &Project, comp: ItemId, id: LayerId) -> Project {
    edited(p, comp, |c| layer_mut(c, id).out_point = secs(3.9))
}

// ---------------------------------------------------------------- item 1: the diff

#[test]
fn a_trim_invalidates_the_old_and_new_span() {
    let s = seq();
    let q = edited(&s.p, s.comp, |c| layer_mut(c, s.clip).out_point = secs(3.0));
    // Old 1..2 s (24..52) ∪ new 1..3 s (24..77).
    assert_eq!(kept_frames(&s.p, &q, s.comp), except(&[(24, 77)]));
}

#[test]
fn a_move_invalidates_both_spans() {
    let s = seq();
    let q = edited(&s.p, s.comp, |c| {
        let l = layer_mut(c, s.clip);
        l.start_time += secs(2.0);
        l.in_point = secs(3.0);
        l.out_point = secs(4.0);
    });
    assert_eq!(kept_frames(&s.p, &q, s.comp), except(&[(24, 52), (74, 102)]));
}

#[test]
fn a_deleted_layer_invalidates_its_span() {
    let s = seq();
    let q = edited(&s.p, s.comp, |c| c.layers.retain(|l| l.id != s.clip));
    assert_eq!(kept_frames(&s.p, &q, s.comp), except(&[(24, 52)]));
}

#[test]
fn an_added_layer_invalidates_its_span() {
    let s = seq();
    let mut q = s.p.clone();
    add_solid(&mut q, s.comp, "title", 3.0, 3.5);
    // A new solid item comes with it: only the new layer draws it.
    assert_eq!(kept_frames(&s.p, &q, s.comp), except(&[(74, 89)]));
}

#[test]
fn a_restack_invalidates_the_moved_layer_only() {
    let s = seq();
    // g2 to the top: the others keep their order.
    let q = edited(&s.p, s.comp, |c| {
        let at = c.layers.iter().position(|l| l.id == s.g2);
        if let Some(i) = at {
            let l = c.layers.remove(i);
            c.layers.insert(0, l);
        }
    });
    assert_eq!(kept_frames(&s.p, &q, s.comp), except(&[(74, 89)]));
}

#[test]
fn a_label_change_keeps_every_frame() {
    let s = seq();
    let q = edited(&s.p, s.comp, |c| layer_mut(c, s.clip).label = Label::Aqua);
    assert_eq!(kept_frames(&s.p, &q, s.comp), Kept::All);
}

#[test]
fn a_comp_size_change_invalidates_everything() {
    let s = seq();
    let q = edited(&s.p, s.comp, |c| c.width = 32);
    assert_eq!(kept_frames(&s.p, &q, s.comp), Kept::None);
}

#[test]
fn a_project_setting_change_invalidates_everything() {
    let s = seq();
    let mut q = s.p.clone();
    q.settings.linearize = !q.settings.linearize;
    assert_eq!(kept_frames(&s.p, &q, s.comp), Kept::None);
}

#[test]
fn a_changed_source_item_invalidates_everything() {
    let s = seq();
    let mut q = s.p.clone();
    let item = s.p.comp(s.comp).and_then(|c| c.layer(s.bg)).and_then(|l| l.source.item()).expect("bg's solid");
    if let Some(ItemKind::Solid(solid)) = q.item_mut(item).map(|i| &mut i.kind) {
        solid.color = [0.9, 0.1, 0.1];
    }
    // The layer is unchanged, but what it draws changed over its whole span.
    assert_eq!(kept_frames(&s.p, &q, s.comp), Kept::None);
}

/// [`seq`] with a precomp layer on top (the whole comp) of a comp `Inner` holding one blue 4 × 4
/// solid from 0.5 s to 1 s: (fixture, inner comp, inner solid).
fn with_precomp() -> (Seq, ItemId, LayerId) {
    let mut s = seq();
    let mut inner = Comp::new(16, 16, FrameRate::new(25, 1), secs(4.0));
    let blue = solid(&mut s.p, &inner, "blue", [0.0, 0.0, 1.0], 4, 0.5, 1.0);
    let blue_id = blue.id;
    inner.layers = vec![blue].into();
    let inner_id = s.p.add_item("Inner", Label::Sandstone, None, ItemKind::Comp(inner.into()));
    let c = s.p.comp(s.comp).cloned().expect("comp");
    let mut pre = build::layer(&mut s.p, &c, "Inner", LayerSource::Comp { item: inner_id }, (16, 16), None);
    pre.in_point = Tick::ZERO;
    pre.out_point = secs(4.0);
    s.p.comp_mut(s.comp).expect("comp").layers.insert(0, pre);
    (s, inner_id, blue_id)
}

#[test]
fn a_nested_comp_edit_invalidates_everything() {
    let (s, inner, blue) = with_precomp();
    let q = edited(&s.p, inner, |c| layer_mut(c, blue).out_point = secs(1.5));
    assert_eq!(kept_frames(&s.p, &q, s.comp), Kept::None, "the comp that draws the precomp");
    assert_eq!(kept_frames(&s.p, &q, inner), except(&[(11, 39)]), "the precomp itself");
}

#[test]
fn an_expression_anywhere_invalidates_everything() {
    let mut s = seq();
    // In a comp the sequence doesn't even draw.
    let mut other = Comp::new(16, 16, FrameRate::new(25, 1), secs(1.0));
    let l = solid(&mut s.p, &other, "x", [1.0; 3], 4, 0.0, 1.0);
    let lid = l.id;
    other.layers = vec![l].into();
    let other = s.p.add_item("Other", Label::Sandstone, None, ItemKind::Comp(other.into()));
    let mut q = s.p.clone();
    edit_layer(&mut q, other, lid, |l| {
        l.props.prop_mut("transform/opacity").expect("opacity").expr = Some(Expression { text: "50".into(), enabled: true });
    });
    // And an edit that alone would keep frames.
    edit_layer(&mut q, s.comp, s.clip, |l| l.out_point = secs(3.0));
    assert_eq!(kept_frames(&s.p, &q, s.comp), Kept::None);
}

// ---------------------------------------------------------------- item 2: dependents

#[test]
fn a_parent_edit_invalidates_everything() {
    let mut s = seq();
    let c = s.p.comp(s.comp).cloned().expect("comp");
    let mut null = build::layer(&mut s.p, &c, "null", LayerSource::Null, (100, 100), None);
    null.in_point = Tick::ZERO;
    null.out_point = secs(4.0);
    let nid = null.id;
    s.p.comp_mut(s.comp).expect("comp").layers.insert(0, null);
    edit_layer(&mut s.p, s.comp, s.clip, |l| l.parent = Some(nid));
    // The child moves with its parent at every time, whatever the parent's span.
    assert_eq!(kept_frames(&s.p, &trim(&s.p, s.comp, nid), s.comp), Kept::None);
}

#[test]
fn a_matte_source_edit_invalidates_everything() {
    let mut s = seq();
    let m = add_solid(&mut s.p, s.comp, "matte", 0.0, 4.0);
    edit_layer(&mut s.p, s.comp, s.clip, |l| l.track_matte = Some(TrackMatte { layer: m, kind: MatteKind::Alpha }));
    assert_eq!(kept_frames(&s.p, &trim(&s.p, s.comp, m), s.comp), Kept::None);
}

#[test]
fn a_new_track_matte_invalidates_everything() {
    let s = seq();
    let q = edited(&s.p, s.comp, |c| layer_mut(c, s.clip).track_matte = Some(TrackMatte { layer: s.g1, kind: MatteKind::Luma }));
    assert_eq!(kept_frames(&s.p, &q, s.comp), Kept::None);
}

#[test]
fn a_displacement_map_target_edit_invalidates_everything() {
    let mut s = seq();
    add_effect(&mut s.p, s.comp, s.bg, "ec.distort.displacementmap");
    let clip = s.clip.0;
    edit_layer(&mut s.p, s.comp, s.bg, |l| l.props.prop_mut("effects/#1/displacementMapLayer").expect("map layer").value = Value::Layer(Some(clip)));
    assert_eq!(kept_frames(&s.p, &trim(&s.p, s.comp, s.clip), s.comp), Kept::None);
}

#[test]
fn an_adjustment_layer_edit_invalidates_everything() {
    let mut s = seq();
    let adj = add_solid(&mut s.p, s.comp, "adjust", 1.0, 2.0);
    edit_layer(&mut s.p, s.comp, adj, |l| l.switches.adjustment = true);
    assert_eq!(kept_frames(&s.p, &trim(&s.p, s.comp, adj), s.comp), Kept::None);
}

#[test]
fn an_adjustment_layer_reading_other_times_sees_every_change_below() {
    let mut s = seq();
    let adj = add_solid(&mut s.p, s.comp, "adjust", 0.0, 4.0);
    edit_layer(&mut s.p, s.comp, adj, |l| l.switches.adjustment = true);
    add_effect(&mut s.p, s.comp, adj, "ec.time.echo");
    // The clip below changed, not the adjustment layer: Echo shows it at later times too.
    assert_eq!(kept_frames(&s.p, &trim(&s.p, s.comp, s.clip), s.comp), Kept::None);
}

#[test]
fn a_layer_with_echo_invalidates_everything() {
    let mut s = seq();
    add_effect(&mut s.p, s.comp, s.clip, "ec.time.echo");
    assert_eq!(kept_frames(&s.p, &trim(&s.p, s.comp, s.clip), s.comp), Kept::None);
}

#[test]
fn a_layer_with_flow_retime_invalidates_everything() {
    let mut s = seq();
    // Flow Retime isn't in the effect list yet: its group, by id.
    let mut g = PropGroup::new(9_000_001, "ec.time.flowRetime", "Flow Retime");
    g.kind = GroupKind::Effect { effect: "ec.time.flowRetime".into() };
    edit_layer(&mut s.p, s.comp, s.clip, |l| l.props.sub_mut("effects").expect("effects").children.push(g.into()));
    assert_eq!(kept_frames(&s.p, &trim(&s.p, s.comp, s.clip), s.comp), Kept::None);
}

/// An effect in `effects::READS_OTHER_TIMES` (the test-only id `frame_migrate` adds
/// in test builds) is treated like a Time effect: an edit to its layer keeps no frame. An
/// unlisted effect on the same layer keeps the frames outside the edit's span.
#[test]
fn kept_frames_drops_other_time_readers() {
    for (effect, other_times) in [("ec.test.readsothertimes", true), ("ec.test.plain", false)] {
        let mut s = seq();
        let mut g = PropGroup::new(9_000_002, effect, "Test");
        g.kind = GroupKind::Effect { effect: effect.into() };
        edit_layer(&mut s.p, s.comp, s.clip, |l| l.props.sub_mut("effects").expect("effects").children.push(g.into()));
        let kept = kept_frames(&s.p, &trim(&s.p, s.comp, s.clip), s.comp);
        assert_eq!(kept == Kept::None, other_times, "{effect}: {kept:?}");
    }
}

#[test]
fn frame_blending_or_motion_blur_invalidate_everything() {
    for (name, set) in [
        ("frame blending", (|l: &mut Layer| l.switches.frame_blend = FrameBlend::FrameMix) as fn(&mut Layer)),
        ("motion blur", (|l: &mut Layer| l.switches.motion_blur = true) as fn(&mut Layer)),
    ] {
        let mut s = seq();
        edit_layer(&mut s.p, s.comp, s.clip, set);
        assert_eq!(kept_frames(&s.p, &trim(&s.p, s.comp, s.clip), s.comp), Kept::None, "{name}");
    }
}

/// An audio-only clip on top of [`seq`] from 1 s to 2 s (frames 25..50).
fn add_audio(s: &mut Seq) -> LayerId {
    let footage = Footage {
        path: "tone.wav".into(),
        kind: FootageKind::Audio,
        frame_rate: FrameRate::new(25, 1),
        duration: secs(4.0),
        has_audio: true,
        loop_count: 1,
        pixel_aspect: 1.0,
        ..Default::default()
    };
    let item = s.p.add_item("tone.wav", Label::SeaFoam, None, ItemKind::Footage(footage));
    let c = s.p.comp(s.comp).cloned().expect("comp");
    let mut a = build::layer(&mut s.p, &c, "tone", LayerSource::Footage { item }, (16, 16), None);
    a.in_point = secs(1.0);
    a.out_point = secs(2.0);
    let id = a.id;
    s.p.comp_mut(s.comp).expect("comp").layers.insert(0, a);
    id
}

fn volume(p: &Project, comp: ItemId, id: LayerId, db: f64) -> Project {
    edited(p, comp, |c| layer_mut(c, id).props.prop_mut("audio/levels").expect("audio levels").value = Value::Vec2([db, db]))
}

#[test]
fn a_volume_edit_on_a_visualisers_audio_layer_invalidates_everything() {
    let mut s = seq();
    let a = add_audio(&mut s);
    add_effect(&mut s.p, s.comp, s.bg, "ec.generate.audiospectrum");
    edit_layer(&mut s.p, s.comp, s.bg, |l| l.props.prop_mut("effects/#1/audioLayer").expect("audio layer").value = Value::Layer(Some(a.0)));
    // The spectrum on the background draws the clip's audio at its level.
    assert_eq!(kept_frames(&s.p, &volume(&s.p, s.comp, a, -6.0), s.comp), Kept::None);
}

#[test]
fn a_volume_edit_on_a_plain_clip_invalidates_its_span_only() {
    let mut s = seq();
    let a = add_audio(&mut s);
    // upstream's `Layer::same_pixels` leaves the audio out unless something draws
    // it, so a volume edit nothing draws keeps every frame (it kept all but the clip's span).
    assert_eq!(kept_frames(&s.p, &volume(&s.p, s.comp, a, -6.0), s.comp), Kept::All);
}

// ---------------------------------------------------------------- item 3: re-keying

fn key(content: u64, revision: u64, comp: ItemId, frame: i64) -> FrameKey {
    FrameKey { revision, content, comp: comp.0, frame, scale: 1000, view: 0, opts: 0 }
}

/// Every frame of `comp` cached for identity `content` at `revision`.
fn fill(f: &Frames, content: u64, revision: u64, comp: ItemId) {
    let mut c = f.cache.lock().unwrap();
    for frame in 0..FRAMES {
        c.insert(key(content, revision, comp, frame), FrameImage::Cpu(Arc::new(egui::ColorImage::new([2, 2], vec![egui::Color32::BLACK; 4]))));
    }
}

fn cached(f: &Frames, content: u64, comp: ItemId) -> Vec<i64> {
    (0..FRAMES).filter(|frame| f.is_cached(&key(content, 0, comp, *frame))).collect()
}

/// re-keying a frame onto a key whose frame went (its `order` entry stayed) leaves
/// the moved frame in line once; a frame being read back past the GPU budget stays marked under
/// its new key.
#[test]
fn rekey_onto_a_stale_order_entry_leaves_one_entry() {
    let f = Frames::default();
    let comp = ItemId(7);
    let (a, b) = (11, 22);
    let img = || FrameImage::Cpu(Arc::new(egui::ColorImage::new([2, 2], vec![egui::Color32::BLACK; 4])));
    let mut c = f.cache.lock().unwrap();
    c.insert(key(b, 1, comp, 3), img());
    c.remove(&key(b, 1, comp, 3));
    c.insert(key(a, 1, comp, 3), img());
    c.demoting.insert(key(a, 1, comp, 3));
    assert_eq!(c.rekey(a, b, comp.0, &Kept::All), 1);
    assert_eq!(c.order.iter().filter(|k| **k == key(b, 0, comp, 3)).count(), 1, "{:?}", c.order);
    assert!(!c.order.contains(&key(a, 0, comp, 3)));
    assert!(c.demoting.contains(&key(b, 0, comp, 3)) && !c.demoting.contains(&key(a, 0, comp, 3)), "the mark moved");
}

#[test]
fn a_trimmed_clip_keeps_the_frames_outside_its_span() {
    let s = seq();
    let f = Frames::default();
    let p1 = Arc::new(s.p.clone());
    let a = f.content_of(&p1, 1, s.comp);
    fill(&f, a, 1, s.comp);
    let p2 = Arc::new(edited(&p1, s.comp, |c| layer_mut(c, s.clip).out_point = secs(3.0)));
    let b = f.content_of(&p2, 2, s.comp);
    assert_ne!(a, b, "a trim changes the identity");
    // upstream's dirty spans move the frames now: only the part the trim
    // added (2..3 s, a frame or two wider for rounding) renders again, not the clip's whole span.
    for frame in 0..FRAMES {
        assert_eq!(f.is_cached(&key(b, 2, s.comp, frame)), !(48..77).contains(&frame), "frame {frame}");
    }
    assert_eq!(f.cached_frames(&key(b, 2, s.comp, 0)).len(), 48 + 23, "the green bar shows them");
    assert!(f.keepers.lock().unwrap().1.contains_key(&b), "the new identity keeps its snapshot while its frames are cached");
    // Undo: the old identity gets its moved frames back and still has its own.
    assert_eq!(f.content_of(&p1, 3, s.comp), a);
    assert_eq!(cached(&f, a, s.comp).len() as i64, FRAMES, "undo shows the whole bar again");
}

#[test]
fn rekeyed_frames_are_not_newer_stand_ins() {
    let s = seq();
    let f = Frames::default();
    let p1 = Arc::new(s.p.clone());
    let a = f.content_of(&p1, 1, s.comp);
    fill(&f, a, 1, s.comp);
    let p2 = Arc::new(edited(&p1, s.comp, |c| layer_mut(c, s.clip).out_point = secs(3.0)));
    let b = f.content_of(&p2, 2, s.comp);
    {
        let c = f.cache.lock().unwrap();
        let moved: Vec<&FrameKey> = c.map.keys().filter(|k| k.content == b).collect();
        assert!(!moved.is_empty());
        assert!(moved.iter().all(|k| k.revision == 1), "re-keyed frames keep the revision they were rendered at");
    }
    // Another edit that changes frame 10 (the background starts later). was a trim
    // of its out point, which upstream's dirty spans keep frame 10 across.
    let p3 = Arc::new(edited(&p2, s.comp, |c| layer_mut(c, s.bg).in_point = secs(0.5)));
    let c = f.content_of(&p3, 3, s.comp);
    assert!(!f.is_cached(&key(c, 3, s.comp, 10)));
    // The viewer showed frame 10 from before both edits; while the new one renders it must not
    // take the re-keyed frame for a render of a revision in between.
    let shown = key(a, 1, s.comp, 10);
    assert!(f.get_for_viewer(&key(c, 3, s.comp, 10), Some(&shown)).is_none());
}

/// Was `a_parent_edit_keeps_no_frames`: upstream's dirty spans drop the
/// frames of the parent's change and of its child's whole span, and keep the rest.
#[test]
fn a_parent_edit_drops_its_childs_frames() {
    let mut s = seq();
    edit_layer(&mut s.p, s.comp, s.clip, |l| l.parent = Some(s.g1));
    let f = Frames::default();
    let p1 = Arc::new(s.p.clone());
    let a = f.content_of(&p1, 1, s.comp);
    fill(&f, a, 1, s.comp);
    let p2 = Arc::new(trim(&p1, s.comp, s.g1));
    let b = f.content_of(&p2, 2, s.comp);
    let kept = cached(&f, b, s.comp);
    assert!((23..52).all(|f| !kept.contains(&f)), "the child (1..2 s) renders again: {kept:?}");
    assert!((80..97).all(|f| !kept.contains(&f)), "and the parent's new tail (3.25..3.9 s): {kept:?}");
    assert!((0..20).chain(55..78).all(|f| kept.contains(&f)), "the rest stays: {kept:?}");
}

struct NoFootage;

impl FootageSource for NoFootage {
    fn frame(&self, _: ItemId, _: &Footage, _: Tick) -> Option<Arc<Image>> {
        None
    }
}

fn render(p: &Project, comp: ItemId, frame: i64) -> Image {
    let t = p.comp(comp).map_or(Tick::ZERO, |c| c.frame_rate.tick_of(frame));
    Renderer::new(p, &NoFootage, RenderOpts::default()).comp_frame_cpu(comp, t)
}

/// Every edit of item 1 that keeps frames: each kept frame of the old project is exactly the
/// new project's render of that frame (CPU), and the edit shows in some frame it doesn't keep.
#[test]
fn rekey_is_byte_identical() {
    let s = seq();
    let mut added = s.p.clone();
    add_solid(&mut added, s.comp, "title", 3.0, 3.5);
    let cases = [
        ("trim", edited(&s.p, s.comp, |c| layer_mut(c, s.clip).out_point = secs(3.0))),
        (
            "move",
            edited(&s.p, s.comp, |c| {
                let l = layer_mut(c, s.clip);
                l.start_time += secs(2.0);
                l.in_point = secs(3.0);
                l.out_point = secs(4.0);
            }),
        ),
        ("delete", edited(&s.p, s.comp, |c| c.layers.retain(|l| l.id != s.clip))),
        ("add", added),
        (
            "restack",
            edited(&s.p, s.comp, |c| {
                let at = c.layers.iter().position(|l| l.id == s.g2);
                if let Some(i) = at {
                    let l = c.layers.remove(i);
                    c.layers.insert(0, l);
                }
            }),
        ),
    ];
    for (name, q) in &cases {
        let kept = kept_frames(&s.p, q, s.comp);
        assert!(matches!(kept, Kept::Except(_)), "{name}: {kept:?}");
        let mut shows = false;
        for frame in 0..FRAMES {
            let (old, new) = (render(&s.p, s.comp, frame), render(q, s.comp, frame));
            if kept.keeps(frame) {
                assert!(old.data == new.data, "{name}: kept frame {frame} differs from a fresh render");
            } else {
                shows |= old.data != new.data;
            }
        }
        assert!(shows, "{name}: the edit changes no frame (the test edit is wrong)");
    }
}

// ---------------------------------------------------------------- item 4: nested comps

#[test]
fn a_precomp_edit_keeps_both_comps_frames_by_span() {
    let (s, inner, blue) = with_precomp();
    let f = Frames::default();
    let p1 = Arc::new(s.p.clone());
    let (o1, i1) = (f.content_of(&p1, 1, s.comp), f.content_of(&p1, 1, inner));
    fill(&f, o1, 1, s.comp);
    fill(&f, i1, 1, inner);
    let p2 = Arc::new(edited(&p1, inner, |c| layer_mut(c, blue).out_point = secs(1.5)));
    let (o2, i2) = (f.content_of(&p2, 2, s.comp), f.content_of(&p2, 2, inner));
    assert_ne!(o2, o1);
    assert_ne!(i2, i1);
    // upstream's dirty spans see into the precomp: the parent keeps its
    // frames outside where the precomp shows the change (1..1.5 s), and the precomp only re-renders
    // the part the trim added (was: every parent frame, and the blue layer's whole span).
    let outer: Vec<i64> = (0..FRAMES).filter(|f| !(22..41).contains(f)).collect();
    assert_eq!(cached(&f, o2, s.comp), outer, "the parent draws the precomp's change at 1..1.5 s only");
    let kept: Vec<i64> = (0..FRAMES).filter(|f| !(23..39).contains(f)).collect();
    assert_eq!(cached(&f, i2, inner), kept, "the precomp's own frames outside the trimmed part stay");
}

// ----------------------------------------------------------------

/// Solo is comp-wide: any soloed layer hides every other layer at every time
/// (`Renderer::visible_layers`' `any_solo` doesn't look at the time), so soloing a clip changes
/// the frames outside its span too.
#[test]
fn soloing_a_clip_invalidates_everything() {
    let s = seq();
    let q = edited(&s.p, s.comp, |c| layer_mut(c, s.clip).switches.solo = true);
    assert_ne!(render(&s.p, s.comp, 10).data, render(&q, s.comp, 10).data, "frame 10 (outside the clip) shows only the soloed clip now");
    assert_eq!(kept_frames(&s.p, &q, s.comp), Kept::None);
    // And back: un-soloing it shows the other layers again everywhere.
    assert_eq!(kept_frames(&q, &s.p, s.comp), Kept::None);
    // Deleting the only soloed layer too.
    let r = edited(&q, s.comp, |c| c.layers.retain(|l| l.id != s.clip));
    assert_eq!(kept_frames(&q, &r, s.comp), Kept::None);
}

/// While another layer stays soloed, a change to one more soloed layer is local.
#[test]
fn a_solo_edit_under_another_solo_stays_local() {
    let mut s = seq();
    edit_layer(&mut s.p, s.comp, s.bg, |l| l.switches.solo = true);
    let q = edited(&s.p, s.comp, |c| layer_mut(c, s.clip).switches.solo = true);
    assert_eq!(kept_frames(&s.p, &q, s.comp), except(&[(24, 52)]));
}

/// Layers are paired by id; a comp with two layers of one id (a damaged project)
/// can't be paired, so nothing is kept (an added copy used to keep every frame).
#[test]
fn duplicate_layer_ids_invalidate_everything() {
    let s = seq();
    let q = edited(&s.p, s.comp, |c| {
        let copy = c.layer(s.clip).cloned().expect("clip");
        c.layers.insert(0, copy);
    });
    assert_eq!(kept_frames(&s.p, &q, s.comp), Kept::None, "a copy added under the same id");
    assert_eq!(kept_frames(&q, &s.p, s.comp), Kept::None, "and removed again");
}

/// One rule moves the frames: with a fork reader (AI Protect here) in the project
/// the fork's `kept_frames` alone (the clip's whole old and new span renders again), without one
/// upstream's dirty spans alone (only the part the trim added). Both at once kept the frames
/// either kept.
#[test]
fn one_rule_moves_the_frames() {
    for fork in [false, true] {
        let mut s = seq();
        if fork {
            let g2 = s.g2;
            edit_layer(&mut s.p, s.comp, s.bg, |l| l.switches.ai_protect = Some(g2));
        }
        let f = Frames::default();
        let p1 = Arc::new(s.p.clone());
        let a = f.content_of(&p1, 1, s.comp);
        fill(&f, a, 1, s.comp);
        let p2 = Arc::new(edited(&p1, s.comp, |c| layer_mut(c, s.clip).out_point = secs(3.0)));
        let b = f.content_of(&p2, 2, s.comp);
        let dropped = if fork { 24..77 } else { 48..77 };
        let want: Vec<i64> = (0..FRAMES).filter(|f| !dropped.contains(f)).collect();
        assert_eq!(cached(&f, b, s.comp), want, "fork rules: {fork}");
    }
}
