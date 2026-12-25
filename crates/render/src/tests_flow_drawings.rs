//! Flow Retime's drawings analysis:
//! thumbnails made once (RAM, a temp file store), the Follow box, a footage map, the in-betweens
//! between drawings and keys that never mix pending and ready frames.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use effectcraft_cachestore::{FileStore, Kind};
use effectcraft_color::Label;
use effectcraft_effects::flow_retime::{self, DrawingsState};
use effectcraft_keyframe::Value;
use effectcraft_project::build::{self, Ids};
use effectcraft_project::{AlphaMode, BitDepth, Comp, DedupMap, Footage, FootageKind, ItemId, ItemKind, LayerId, LayerSource, Project};
use effectcraft_time::{FrameRate, Tick};

use super::*;
use crate::ai::{FrameInterpolator, Near, set_interpolator};
use crate::{FootageSource, Image, LayerCache, RenderOpts, Renderer};

fn s(x: f64) -> Tick {
    Tick::from_seconds_f64(x)
}

/// Animation on 2's: file frame `k` is a flat grey of `(k / 2) / 50` (drawing `k / 2`), counting
/// decodes.
#[derive(Default)]
struct Twos(AtomicUsize);

impl Twos {
    fn decodes(&self) -> usize {
        self.0.load(Ordering::SeqCst)
    }
}

impl FootageSource for Twos {
    fn frame(&self, _: ItemId, f: &Footage, t: Tick) -> Option<Arc<Image>> {
        self.0.fetch_add(1, Ordering::SeqCst);
        let g = (f.frame_rate.frame_at(t) / 2) as f32 / 50.0;
        Some(Arc::new(Image::filled(f.width, f.height, [g, g, g, 1.0])))
    }
}

/// 224 × 112 frames: on the left half a bar that moves on the even frames (the main movement, a
/// small change), on the right half a block that jumps on the odd frames (particles on the other
/// 2's, a large change).
struct Overlay;

impl FootageSource for Overlay {
    fn frame(&self, _: ItemId, f: &Footage, t: Tick) -> Option<Arc<Image>> {
        let k = f.frame_rate.frame_at(t);
        let (w, h) = (224u32, 112u32);
        let mut img = Image::filled(w, h, [0.2, 0.2, 0.2, 1.0]);
        let bar = 4 + 4 * (k / 2) as u32;
        let block = 112 + if (k + 1) / 2 % 2 == 0 { 8 } else { 56 };
        for y in 0..h {
            for x in bar..(bar + 8).min(112) {
                img.data[(y * w + x) as usize] = [0.8, 0.8, 0.8, 1.0];
            }
            for x in block..(block + 40).min(w) {
                img.data[(y * w + x) as usize] = [0.9, 0.9, 0.9, 1.0];
            }
        }
        Some(Arc::new(img))
    }
}

fn clip(path: &str, w: u32, h: u32) -> Footage {
    Footage {
        path: path.into(),
        kind: FootageKind::Video,
        width: w,
        height: h,
        pixel_aspect: 1.0,
        frame_rate: FrameRate::FPS_24,
        duration: s(2.0),
        has_video: true,
        alpha: AlphaMode::Ignore,
        loop_count: 1,
        ..Default::default()
    }
}

/// A 30 fps comp with one 24 fps, 2 s footage layer (`path` keeps each test's files apart) and
/// Flow Retime first in its stack with `vals` over its defaults.
fn setup(path: &str, w: u32, h: u32, vals: &[(&str, Value)]) -> (Project, ItemId, ItemId, LayerId) {
    let mut p = Project::default();
    p.settings.bit_depth = BitDepth::Bpc32;
    let comp = Comp::new(w, h, FrameRate::FPS_30, s(2.0));
    let cid = p.add_item("Comp", Label::Sandstone, None, ItemKind::Comp(comp.clone().into()));
    let fid = p.add_item("clip", Label::Aqua, None, ItemKind::Footage(clip(path, w, h)));
    let l = build::layer(&mut p, &comp, "clip", LayerSource::Footage { item: fid }, (w, h), None);
    let id = l.id;
    p.comp_mut(cid).unwrap().layers.push(l);
    let spec = flow_retime::spec().unwrap();
    let mut next = p.next_id;
    let mut g = effectcraft_effects::instantiate(spec, &mut Ids(&mut next), spec.name, [f64::from(w), f64::from(h)]);
    p.next_id = next;
    for (k, v) in vals {
        let pr = match k.split_once('/') {
            Some((grp, leaf)) => g.sub_mut(grp).and_then(|sg| sg.get_mut(leaf)),
            None => g.get_mut(k),
        };
        pr.unwrap_or_else(|| panic!("no param {k}")).value = v.clone();
    }
    p.comp_mut(cid).unwrap().layer_mut(id).unwrap().props.sub_mut("effects").unwrap().children.insert(0, g.into());
    (p, cid, fid, id)
}

fn layer_and_group(p: &Project, cid: ItemId, id: LayerId) -> (&effectcraft_project::Layer, &effectcraft_project::PropGroup) {
    let l = p.comp(cid).unwrap().layer(id).unwrap();
    let g = l.effects().unwrap().groups().next().unwrap();
    (l, g)
}

fn plan_of<'a>(p: &'a Project, cid: ItemId, id: LayerId) -> Box<Plan<'a>> {
    let (l, g) = layer_and_group(p, cid, id);
    match plan(p, cid, l, g) {
        Planned::Analyse(pl) => pl,
        Planned::Every => panic!("no analysis: every frame"),
        Planned::FromFootage => panic!("no analysis: from the footage"),
    }
}

fn no_cancel(_: u64, _: u64) -> bool {
    true
}

/// A folder under the system temp dir, removed afterwards.
struct TempDir(std::path::PathBuf);

impl TempDir {
    fn new(name: &str) -> TempDir {
        let p = std::env::temp_dir().join(format!("ec-0490-{name}-{}-{:?}", std::process::id(), std::thread::current().id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        TempDir(p)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// The analysis range is what the layer shows, widened by the cadence window and clamped: the
/// whole 48-frame clip here; the key moves with the settings.
#[test]
fn the_plan_covers_what_the_layer_shows() {
    let (p, cid, _, id) = setup("flow-drawings-plan.mov", 16, 8, &[]);
    let pl = plan_of(&p, cid, id);
    assert_eq!(pl.range, (0, 47));
    let key = pl.key;
    let (p2, cid2, _, id2) = setup("flow-drawings-plan.mov", 16, 8, &[("firstDrawing", Value::Scalar(1.0))]);
    assert_ne!(plan_of(&p2, cid2, id2).key, key, "First Drawing changes the key");
    let (p3, cid3, _, id3) = setup("flow-drawings-plan.mov", 16, 8, &[("interp", Value::Enum(0))]);
    assert_eq!(plan_of(&p3, cid3, id3).key, key, "Interp doesn't");
    // A layer trimmed to its first half (12 of 24 frames shown + 12 around).
    let (mut p4, cid4, _, id4) = setup("flow-drawings-plan.mov", 16, 8, &[]);
    p4.comp_mut(cid4).unwrap().layer_mut(id4).unwrap().out_point = s(0.5);
    assert_eq!(plan_of(&p4, cid4, id4).range, (0, 24));
    // Every frame: nothing to analyse.
    let (p5, cid5, _, id5) = setup("flow-drawings-plan.mov", 16, 8, &[("drawings", Value::Enum(0))]);
    let (l, g) = layer_and_group(&p5, cid5, id5);
    assert!(matches!(plan(&p5, cid5, l, g), Planned::Every));
    assert_eq!(state_hash(&p5, cid5, l), None);
}

/// Thumbs are made once: a second analysis of the same range decodes nothing (RAM, as a
/// headless session without a cache root), and the entries round-trip through a file store.
#[test]
fn thumbs_are_made_once_and_round_trip_through_a_file_store() {
    let footage = Twos::default();
    let f = clip("flow-drawings-thumbs.mov", 16, 8);
    let source = 0x0490_7401;
    let (a, st) = thumbs_in(None, &footage, ItemId(1), &f, source, 0..=47, &no_cancel).unwrap();
    assert_eq!((st.decoded, st.ram, footage.decodes()), (48, 0, 48));
    let (b, st) = thumbs_in(None, &footage, ItemId(1), &f, source, 0..=47, &no_cancel).unwrap();
    assert_eq!((st.decoded, st.ram, footage.decodes()), (0, 48, 48), "the second run decodes nothing");
    assert_eq!(a, b);
    // Through a temp file store: written while decoding, read back once RAM forgot them.
    let dir = TempDir::new("thumbs");
    let store = FileStore::open(&dir.0, Kind::Thumbs).unwrap();
    let source = 0x0490_7402;
    let (a, st) = thumbs_in(Some(&store), &footage, ItemId(1), &f, source, 10..=19, &no_cancel).unwrap();
    assert_eq!(st.decoded, 10);
    forget_thumbs(&f, source, 10..=19);
    let (b, st) = thumbs_in(Some(&store), &footage, ItemId(1), &f, source, 10..=19, &no_cancel).unwrap();
    assert_eq!((st.decoded, st.disk), (0, 10));
    assert_eq!(a, b);
    // A cancelled run stops.
    assert_eq!(thumbs_in(None, &footage, ItemId(1), &f, 0x0490_7403, 0..=47, &|_, _| false).unwrap_err(), CANCELLED);
}

/// Drawings ▸ Auto on 2's keeps the even frames; a second analysis decodes nothing.
#[test]
fn auto_finds_the_twos_and_a_second_analysis_decodes_nothing() {
    let footage = Twos::default();
    let (p, cid, _, id) = setup("flow-drawings-auto.mov", 16, 8, &[]);
    let pl = plan_of(&p, cid, id);
    let d = analyse(&pl, &footage, None, &no_cancel).unwrap();
    assert_eq!(d.kept, (0..48).step_by(2).collect::<Vec<u32>>());
    assert_eq!((d.step, d.exact), (2, true));
    let before = footage.decodes();
    assert_eq!(analyse(&pl, &footage, None, &no_cancel).unwrap(), d);
    assert_eq!(footage.decodes(), before, "decode counter 0");
}

/// The alternate-phase overlay: the whole frame follows the particles' phase (the larger change),
/// a Follow box around the main movement keeps its phase, a box around the particles theirs.
#[test]
fn follow_box_ignores_an_overlay_outside_it() {
    let kept_with = |vals: &[(&str, Value)]| {
        let (p, cid, _, id) = setup("flow-drawings-overlay.mov", 224, 112, vals);
        analyse(&plan_of(&p, cid, id), &Overlay, None, &no_cancel).unwrap().kept
    };
    let odd = |k: &[u32]| k.iter().skip(1).all(|i| i % 2 == 1);
    let even = |k: &[u32]| k.iter().all(|i| i % 2 == 0);
    let whole = kept_with(&[]);
    assert!(odd(&whole), "whole frame: the overlay's phase {whole:?}");
    let main = [("follow", Value::Enum(1)), ("followBox/center", Value::Vec2([56.0, 56.0])), ("followBox/size", Value::Vec2([112.0, 112.0]))];
    let inside = kept_with(&main);
    assert!(even(&inside) && inside.len() == 24, "box around the main movement: its phase {inside:?}");
    let over = [("follow", Value::Enum(1)), ("followBox/center", Value::Vec2([168.0, 56.0])), ("followBox/size", Value::Vec2([112.0, 112.0]))];
    let particles = kept_with(&over);
    assert!(odd(&particles), "box around the overlay: its phase {particles:?}");
    // First Drawing pins the main movement's phase over the whole frame too.
    let pinned = kept_with(&[("firstDrawing", Value::Scalar(0.0)), ("keepExtra", Value::Bool(false))]);
    assert!(even(&pinned), "{pinned:?}");
}

/// Footage with a Remove Dead Frames map has its drawings already: no analysis.
#[test]
fn a_footage_map_skips_the_analysis() {
    let (mut p, cid, fid, id) = setup("flow-drawings-map.mov", 16, 8, &[]);
    if let Some(ItemKind::Footage(f)) = p.items.get_mut(&fid).map(|i| &mut i.kind) {
        f.dedup = Some(DedupMap { kept: (0..48).step_by(2).collect(), total: 48, method: "cadence".into(), sensitivity: 2.0, timed: true, packed_from: None });
    }
    let (l, g) = layer_and_group(&p, cid, id);
    assert!(matches!(plan(&p, cid, l, g), Planned::FromFootage));
    assert_eq!(status(&p, cid, l, g).0, DrawingsState::FromFootage);
    assert_eq!(state_hash(&p, cid, l), None, "keys unchanged");
}

/// Records the file frames of each in-between asked for and its weight.
struct Pairs {
    ids: HashMap<u64, i64>,
    asked: Mutex<Vec<(i64, i64, f32)>>,
}

impl FrameInterpolator for Pairs {
    fn fingerprint(&self) -> u64 {
        0x0490
    }
    fn interpolate(&self, _: u64, a: &Image, _: &Image, t: f32) -> Option<Image> {
        Some(Image::filled(a.width, a.height, [t, 0.0, 0.0, 1.0]))
    }
    fn interpolate_with(&self, _: u64, frames: [u64; 2], a: &Image, _: &Image, t: f32, _: Option<&Near<'_>>, _: &crate::ai::InterpOpts) -> Option<Image> {
        let f = |id: u64| self.ids.get(&id).copied().unwrap_or(-1);
        self.asked.lock().unwrap().push((f(frames[0]), f(frames[1]), t));
        Some(Image::filled(a.width, a.height, [t, 0.0, 0.0, 1.0]))
    }
}

/// On a 2's clip, Neural asks only for (drawing, next drawing) pairs; a comp frame on a drawing
/// asks nothing; the weight rounds to 1/64 of the drawing gap (a final render analyses first).
#[test]
fn neural_asks_for_drawing_pairs_only() {
    let _turn = crate::tests_ai::TURN.lock().unwrap_or_else(|p| p.into_inner());
    let (p, cid, fid, _) = setup("flow-drawings-neural.mov", 16, 8, &[]);
    let ItemKind::Footage(f) = &p.item(fid).unwrap().kind else { panic!() };
    let m = Arc::new(Pairs { ids: (0..48).map(|k| (crate::ai_frame_id(fid, k, f), k)).collect(), asked: Mutex::new(vec![]) });
    set_interpolator(Some(m.clone() as Arc<dyn FrameInterpolator>));
    struct Off;
    impl Drop for Off {
        fn drop(&mut self) {
            set_interpolator(None);
        }
    }
    let _off = Off;
    let footage = Twos::default();
    let cache = LayerCache::default();
    let mut r = Renderer::new(&p, &footage, RenderOpts::default());
    r.cache = Some(&cache);
    // Comp frame 1 shows source 0.8: 0.4 of the way from drawing 0 to drawing 2 → 26/64.
    r.comp_frame(cid, FrameRate::FPS_30.tick_of(1));
    assert_eq!(m.asked.lock().unwrap().clone(), [(0, 2, 26.0 / 64.0)]);
    // Comp frame 5 shows source 4.0: drawing 4, held.
    r.comp_frame(cid, FrameRate::FPS_30.tick_of(5));
    assert_eq!(m.asked.lock().unwrap().len(), 1, "a drawing makes no request");
    for k in 0..45 {
        r.comp_frame(cid, FrameRate::FPS_30.tick_of(k));
    }
    let asked = m.asked.lock().unwrap().clone();
    assert!(asked.len() > 10);
    assert!(asked.iter().all(|(a, b, _)| a % 2 == 0 && *b == a + 2), "{asked:?}");
}

/// Rendered while the drawings are pending (a viewer frame job), a frame plays the frames as
/// they are; once the analysis lands the same frame has another key and uses the drawings.
#[test]
fn a_pending_frame_is_never_served_as_ready() {
    let footage = Twos::default();
    let (p, cid, _, id) = setup("flow-drawings-pending.mov", 16, 8, &[("interp", Value::Enum(1))]);
    let (l, g) = layer_and_group(&p, cid, id);
    let cache = LayerCache::default();
    let render = || {
        let mut r = Renderer::new(&p, &footage, RenderOpts::default());
        r.cache = Some(&cache);
        crate::ai::with_ticket(crate::ai::Ticket::new(crate::ai::RANK_VIEWER), || r.comp_frame(cid, FrameRate::FPS_30.tick_of(2)))
    };
    let pending_key = state_hash(&p, cid, l);
    assert!(pending_key.is_some());
    assert!(matches!(status(&p, cid, l, g).0, DrawingsState::Pending));
    // Comp frame 2 = source 1.6: frames 1 and 2 blended 0.6 (greys 0 and 0.02).
    let red = |img: &Image| img.get(8, 4)[0];
    assert!((red(&render()) - 0.012).abs() < 1e-5);
    let epoch0 = epoch();
    let (state, ran) = ensure(&p, &footage, cid, id, g.uid, &no_cancel).unwrap();
    assert!(ran && matches!(state, DrawingsState::Ready(_)));
    assert!(epoch() > epoch0);
    assert_ne!(state_hash(&p, cid, l), pending_key, "a different key");
    // Drawings 0 and 2 blended 0.8.
    assert!((red(&render()) - 0.016).abs() < 1e-5, "{}", red(&render()));
    // A second ensure finds it.
    assert!(!ensure(&p, &footage, cid, id, g.uid, &no_cancel).unwrap().1);
}

/// A final render's prepare analyses the comps it renders (and their nested comps) first.
#[test]
fn prepare_analyses_the_queued_comps() {
    let footage = Twos::default();
    let (mut p, cid, _, id) = setup("flow-drawings-prepare.mov", 16, 8, &[]);
    let outer = Comp::new(16, 8, FrameRate::FPS_30, s(2.0));
    let oid = p.add_item("Outer", Label::Sandstone, None, ItemKind::Comp(outer.clone().into()));
    let pl = build::layer(&mut p, &outer, "Comp", LayerSource::Comp { item: cid }, (16, 8), None);
    p.comp_mut(oid).unwrap().layers.push(pl);
    let mut notes = vec![];
    assert_eq!(prepare(&p, &footage, &[oid], &mut |n| notes.push(n.to_string()), &|| false).unwrap(), 1);
    assert_eq!(notes, ["Analysing drawings for clip"]);
    let (l, g) = layer_and_group(&p, cid, id);
    assert!(matches!(status(&p, cid, l, g).0, DrawingsState::Ready(_)));
    assert_eq!(prepare(&p, &footage, &[oid], &mut |_| {}, &|| false).unwrap(), 0, "nothing left");
    // A file that can't be decoded stops it and names the layer.
    struct Nothing;
    impl FootageSource for Nothing {
        fn frame(&self, _: ItemId, _: &Footage, _: Tick) -> Option<Arc<Image>> {
            None
        }
    }
    let (p2, cid2, ..) = setup("flow-drawings-missing.mov", 16, 8, &[]);
    let e = prepare(&p2, &Nothing, &[cid2], &mut |_| {}, &|| false).unwrap_err();
    assert!(e.contains("“clip”"), "{e}");
}

/// Animation on ones (every frame changes alike): Auto keeps every frame and reports a step of 1.
#[test]
fn auto_on_ones_keeps_every_frame() {
    struct Ones;
    impl FootageSource for Ones {
        fn frame(&self, _: ItemId, f: &Footage, t: Tick) -> Option<Arc<Image>> {
            let g = f.frame_rate.frame_at(t) as f32 / 50.0;
            Some(Arc::new(Image::filled(f.width, f.height, [g, g, g, 1.0])))
        }
    }
    let (p, cid, _, id) = setup("flow-drawings-ones.mov", 16, 8, &[]);
    let d = analyse(&plan_of(&p, cid, id), &Ones, None, &no_cancel).unwrap();
    assert_eq!(d.kept, (0..48).collect::<Vec<u32>>());
    assert_eq!(d.step, 1);
}

// ---------------------------------------------------------------- Follow ▸ Matte layer

/// The overlay clip plus matte clips: "…matte-left" is opaque over the left half (the main
/// movement), "…matte-right" over the right half (the overlay). Counts both kinds of decode.
#[derive(Default)]
struct MatteSource {
    clip: AtomicUsize,
    matte: AtomicUsize,
}

impl FootageSource for MatteSource {
    fn frame(&self, item: ItemId, f: &Footage, t: Tick) -> Option<Arc<Image>> {
        if f.path.contains("matte") {
            self.matte.fetch_add(1, Ordering::SeqCst);
            let right = f.path.contains("right");
            let mut img = Image::filled(f.width, f.height, [1.0, 1.0, 1.0, 0.0]);
            for y in 0..f.height {
                for x in 0..f.width {
                    if (x >= f.width / 2) == right {
                        img.data[(y * f.width + x) as usize] = [1.0, 1.0, 1.0, 1.0];
                    }
                }
            }
            return Some(Arc::new(img));
        }
        self.clip.fetch_add(1, Ordering::SeqCst);
        Overlay.frame(item, f, t)
    }
}

/// A matte footage layer (224 × 112, straight alpha) in comp `cid`.
fn add_matte(p: &mut Project, cid: ItemId, path: &str) -> (LayerId, ItemId) {
    let comp = p.comp(cid).unwrap().clone();
    let fid = p.add_item("matte", Label::Aqua, None, ItemKind::Footage(Footage { alpha: AlphaMode::Straight, ..clip(path, 224, 112) }));
    let l = build::layer(p, &comp, "matte", LayerSource::Footage { item: fid }, (224, 112), None);
    let lid = l.id;
    p.comp_mut(cid).unwrap().layers.push(l);
    (lid, fid)
}

/// Point layer `id`'s Flow Retime at `matte` (Follow ▸ Matte layer).
fn follow_matte(p: &mut Project, cid: ItemId, id: LayerId, matte: Option<LayerId>) {
    let fx = p.comp_mut(cid).unwrap().layer_mut(id).unwrap().props.sub_mut("effects").unwrap();
    let Some(effectcraft_project::Node::Group(g)) = fx.children.get_mut(0) else { panic!("no effect") };
    g.get_mut("follow").unwrap().value = Value::Enum(2);
    g.get_mut("followMatte").unwrap().value = Value::Layer(matte.map(|m| m.0));
}

fn phase(k: &[u32]) -> &'static str {
    if k.iter().all(|i| i % 2 == 0) {
        "even"
    } else if k.iter().skip(1).all(|i| i % 2 == 1) {
        "odd"
    } else {
        "mixed"
    }
}

/// Swapping the matte re-analyses (a new key, a new list) without decoding the footage again;
/// the matte renders; an overlay outside the matte is ignored like outside the box; a layer
/// without a matte measures the whole frame.
#[test]
fn a_matte_change_invalidates_only_the_drawings() {
    let src = MatteSource::default();
    let (mut p, cid, _, id) = setup("flow-drawings-follow-clip.mov", 224, 112, &[]);
    let (m, mf) = add_matte(&mut p, cid, "flow-drawings-matte-left.mov");
    // No matte layer chosen: the whole frame (the overlay's phase).
    follow_matte(&mut p, cid, id, None);
    let none = analyse(&plan_of(&p, cid, id), &src, None, &no_cancel).unwrap();
    assert_eq!((phase(&none.kept), matte_renders()), ("odd", 0), "no matte: whole frame, nothing rendered");
    // The matte over the main movement: its phase, 24 drawings.
    follow_matte(&mut p, cid, id, Some(m));
    let key_left = plan_of(&p, cid, id).key;
    assert_ne!(key_left, plan_of_with(&p, cid, id, None), "the matte is part of the key");
    let left = analyse(&plan_of(&p, cid, id), &src, None, &no_cancel).unwrap();
    assert_eq!((phase(&left.kept), left.kept.len()), ("even", 24), "{:?}", left.kept);
    let (clip0, renders0) = (src.clip.load(Ordering::SeqCst), matte_renders());
    assert!(renders0 > 0 && src.matte.load(Ordering::SeqCst) > 0, "the matte layer rendered");
    // Another matte file (over the overlay): a new key and list, the footage not decoded again.
    if let Some(ItemKind::Footage(f)) = p.items.get_mut(&mf).map(|i| &mut i.kind) {
        f.path = "flow-drawings-matte-right.mov".into();
    }
    let pl = plan_of(&p, cid, id);
    assert_ne!(pl.key, key_left, "a matte change re-keys the analysis");
    let right = analyse(&pl, &src, None, &no_cancel).unwrap();
    assert_eq!(phase(&right.kept), "odd", "{:?}", right.kept);
    assert_eq!(src.clip.load(Ordering::SeqCst), clip0, "the footage is not decoded again");
    assert!(matte_renders() > renders0, "the new matte rendered");
    // The same matte again: from the cache.
    let again = matte_renders();
    analyse(&plan_of(&p, cid, id), &src, None, &no_cancel).unwrap();
    assert_eq!(matte_renders(), again, "matte thumbs are made once");
}

/// A matte that is the layer itself counts as none.
#[test]
fn a_layer_cannot_follow_itself() {
    let (mut p, cid, _, id) = setup("flow-drawings-matte-self.mov", 16, 8, &[]);
    let whole = plan_of(&p, cid, id).key;
    follow_matte(&mut p, cid, id, Some(id));
    assert!(plan_of(&p, cid, id).matte.is_none());
    assert_ne!(plan_of(&p, cid, id).key, whole, "(the settings still differ)");
}

/// The matte is read where each source frame first shows, so a timing change
/// that leaves the analysis range alone (here a faster stretch: the whole 48-frame file either
/// way) still re-keys a Follow matte analysis; the whole-frame one doesn't depend on it.
#[test]
fn a_follow_matte_key_follows_the_layer_timing() {
    let (mut p, cid, _, id) = setup("flow-drawings-matte-timing.mov", 16, 8, &[]);
    let (m, _) = add_matte(&mut p, cid, "flow-drawings-matte-timing-m.mov");
    let whole = plan_of(&p, cid, id).key;
    let mut q = p.clone();
    q.comp_mut(cid).unwrap().layer_mut(id).unwrap().stretch = 50.0;
    assert_eq!(plan_of(&q, cid, id).range, (0, 47));
    assert_eq!(plan_of(&q, cid, id).key, whole, "whole frame: the frames alone decide");
    follow_matte(&mut p, cid, id, Some(m));
    follow_matte(&mut q, cid, id, Some(m));
    assert_ne!(plan_of(&q, cid, id).key, plan_of(&p, cid, id).key, "a Follow matte follows the timing");
}

/// The key of `id`'s plan with the matte set to `matte` (other layers untouched).
fn plan_of_with(p: &Project, cid: ItemId, id: LayerId, matte: Option<LayerId>) -> Key {
    let mut q = p.clone();
    follow_matte(&mut q, cid, id, matte);
    plan_of(&q, cid, id).key
}

/// The speed graph's ticks: the comp time where each kept drawing first shows, once
/// the list is ready; none before.
#[test]
fn drawing_times_mark_where_each_drawing_first_shows() {
    let footage = Twos::default();
    let (p, cid, _, id) = setup("flow-drawings-times.mov", 16, 8, &[]);
    let (l, g) = layer_and_group(&p, cid, id);
    assert!(drawing_times(&p, cid, l, g).is_empty(), "pending: no ticks");
    let pl = plan_of(&p, cid, id);
    let d = analyse(&pl, &footage, None, &no_cancel).unwrap();
    remember(pl.key, d, None);
    let t = drawing_times(&p, cid, l, g);
    // 48 source frames shown over 60 comp frames (24 fps clip in a 30 fps comp): 24 drawings; drawing
    // 2 shows from comp frame 2 (source position 0.8 × 2 = 1.6 rounds to 2).
    assert_eq!(t.len(), 24);
    assert!(t.windows(2).all(|w| w[0] < w[1]));
    assert_eq!((t[0], t[1]), (Tick::ZERO, FrameRate::FPS_30.tick_of(2)));
    // Every frame: nothing to tick.
    let (p2, cid2, _, id2) = setup("flow-drawings-times.mov", 16, 8, &[("drawings", Value::Enum(0))]);
    let (l2, g2) = layer_and_group(&p2, cid2, id2);
    assert!(drawing_times(&p2, cid2, l2, g2).is_empty());
}

/// Twos that takes its time per frame, so two analyses of one key would overlap.
struct SlowTwos(Twos);

impl FootageSource for SlowTwos {
    fn frame(&self, i: ItemId, f: &Footage, t: Tick) -> Option<Arc<Image>> {
        std::thread::sleep(std::time::Duration::from_millis(4));
        self.0.frame(i, f, t)
    }
}

/// Parallel frame renders of one layer (an export) that all need the same list
/// run `analyse` once: the others wait for it and read the list.
#[test]
fn two_threads_asking_for_one_key_analyse_once() {
    let footage = SlowTwos(Twos::default());
    let (p, cid, _, id) = setup("flow-drawings-inflight.mov", 16, 8, &[]);
    let (_, g) = layer_and_group(&p, cid, id);
    let uid = g.uid;
    let start = std::sync::Barrier::new(3);
    let (analysed, states) = std::thread::scope(|sc| {
        let run = || {
            let before = counters().1;
            start.wait();
            let (state, ran) = ensure(&p, &footage, cid, id, uid, &no_cancel).unwrap();
            (counters().1 - before, matches!(state, DrawingsState::Ready(_)), ran)
        };
        let (a, b) = (sc.spawn(run), sc.spawn(run));
        start.wait();
        (a.join().unwrap(), b.join().unwrap())
    })
    .pipe_ok();
    assert_eq!(analysed, 1, "one analysis for two threads");
    assert!(states.0 && states.1, "both got the list");
}

trait PipeOk {
    fn pipe_ok(self) -> (u64, (bool, bool));
}

impl PipeOk for ((u64, bool, bool), (u64, bool, bool)) {
    fn pipe_ok(self) -> (u64, (bool, bool)) {
        let (a, b) = self;
        assert!(a.2 ^ b.2, "exactly one call ran the analysis");
        (a.0 + b.0, (a.1, b.1))
    }
}

/// The strip's range is the source frames the layer's in and out points show, not
/// the analysis range widened by the cadence window and not the whole file.
#[test]
fn a_trimmed_layers_shown_range_is_its_own_frames() {
    let (mut p, cid, _, id) = setup("flow-drawings-shown.mov", 16, 8, &[]);
    {
        let l = p.comp_mut(cid).unwrap().layer_mut(id).unwrap();
        l.in_point = s(1.0);
        l.out_point = s(1.5);
    }
    let (l, g) = layer_and_group(&p, cid, id);
    // 24 fps clip in a 30 fps comp: comp 1.0 s is source frame 24; comp 1.5 s − one frame is source ~35.
    let (a, b) = shown_range(&p, cid, l, g).unwrap();
    assert_eq!(a, 24, "starts at the first shown source frame");
    assert!((35..=36).contains(&b), "{b}");
    let pl = plan_of(&p, cid, id);
    assert!(pl.range.0 < a && pl.range.1 > b, "the analysis widens it: {:?}", pl.range);
    // Speed / Source Frame can reach any frame: the whole file.
    let (p2, cid2, _, id2) = setup("flow-drawings-shown.mov", 16, 8, &[("time", Value::Enum(1))]);
    let (l2, g2) = layer_and_group(&p2, cid2, id2);
    assert_eq!(shown_range(&p2, cid2, l2, g2), Some((0, 47)));
}

/// Two threads whose analyses need each other's lists (Follow mattes that follow
/// each other) never wait on each other: the second analyses its key itself.
#[test]
fn threads_that_would_wait_for_each_other_do_not() {
    let (a, b) = {
        let spawn = || std::thread::spawn(|| std::thread::current().id());
        (spawn().join().unwrap(), spawn().join().unwrap())
    };
    let mut st = Inflight::default();
    st.owners.insert(1, a);
    assert!(!st.would_deadlock(a, b), "b waiting for a's key: a waits for nothing");
    st.owners.insert(2, b);
    st.waiting.insert(a, 2);
    assert!(st.would_deadlock(a, b), "a waits for b's key, so b waiting for a's would close the cycle");
    assert!(!st.would_deadlock(b, a), "b waits for nothing");
    st.waiting.clear();
    assert!(!st.would_deadlock(a, b));
}

// ---------------------------------------------------------------- shot events

/// A 24 fps clip on 2's that cuts at frame 24: a dark pattern before (it changes with each
/// drawing), a bright one after.
struct Cuts;

impl FootageSource for Cuts {
    fn frame(&self, _: ItemId, f: &Footage, t: Tick) -> Option<Arc<Image>> {
        let k = f.frame_rate.frame_at(t);
        let (drawing, base) = (k / 2, if k < 24 { 0.1 } else { 0.6 });
        let mut img = Image::new(f.width, f.height);
        for y in 0..f.height {
            for x in 0..f.width {
                let v = base + 0.3 * ((i64::from(x / 4) * 31 + i64::from(y / 4) * 17 + drawing * 5).rem_euclid(23)) as f32 / 23.0;
                img.set(x, y, [v, v, v, 1.0]);
            }
        }
        Some(Arc::new(img))
    }
}

/// The analysis finds the cut on its thumbs and keeps it with the drawings; Neural asks for no
/// in-between across it (the drawing before holds until the cut); a final render that analyses on
/// the spot (pending) equals one made after the analysis.
#[test]
fn the_analysis_finds_the_shot_events_and_a_render_holds_across_a_cut() {
    let _turn = crate::tests_ai::TURN.lock().unwrap_or_else(|p| p.into_inner());
    let (p, cid, fid, id) = setup("flow-drawings-events.mov", 64, 32, &[]);
    let (p2, cid2, fid2, id2) = setup("flow-drawings-events-2.mov", 64, 32, &[]);
    let d = analyse(&plan_of(&p, cid, id), &Cuts, None, &no_cancel).unwrap();
    assert_eq!(d.kept, (0..48).step_by(2).collect::<Vec<u32>>());
    let cuts: Vec<(u32, u32)> = d.events.iter().filter(|e| e.kind == effectcraft_flow::EventKind::Cut).map(|e| (e.from, e.to)).collect();
    assert_eq!(cuts, [(24, 24)], "{:?}", d.events);
    let frame_ids = |p: &Project, fid: ItemId| -> Vec<(u64, i64)> {
        let ItemKind::Footage(f) = &p.item(fid).unwrap().kind else { panic!() };
        (0..48).map(|k| (crate::ai_frame_id(fid, k, f), k)).collect()
    };
    let ids: HashMap<u64, i64> = frame_ids(&p, fid).into_iter().chain(frame_ids(&p2, fid2)).collect();
    let m = Arc::new(Pairs { ids, asked: Mutex::new(vec![]) });
    set_interpolator(Some(m.clone() as Arc<dyn FrameInterpolator>));
    struct Off;
    impl Drop for Off {
        fn drop(&mut self) {
            set_interpolator(None);
        }
    }
    let _off = Off;
    let frames = |p: &Project, cid: ItemId| -> Vec<Image> {
        let cache = LayerCache::default();
        let mut r = Renderer::new(p, &Cuts, RenderOpts::default());
        r.cache = Some(&cache);
        (24..36).map(|k| r.comp_frame(cid, FrameRate::FPS_30.tick_of(k))).collect()
    };
    // Pending: the final render analyses first.
    let pending = frames(&p, cid);
    let asked = m.asked.lock().unwrap().clone();
    assert!(!asked.is_empty() && asked.iter().all(|(a, b, _)| *b <= 24 || *a >= 24), "nothing across the cut: {asked:?}");
    assert!(!asked.iter().any(|(a, b, _)| (*a, *b) == (22, 24)));
    // Analysed first (the other file's key), then rendered: the same frames.
    let (l2, g2) = layer_and_group(&p2, cid2, id2);
    assert!(matches!(ensure(&p2, &Cuts, cid2, id2, g2.uid, &no_cancel).unwrap().0, DrawingsState::Ready(_)));
    let DrawingsState::Ready(d2) = status(&p2, cid2, l2, g2).0 else { panic!("ready") };
    assert_eq!(d2.events.iter().map(|e| (e.kind.name(), e.from, e.to)).collect::<Vec<_>>(), [("cut", 24, 24)]);
    assert_eq!(frames(&p2, cid2), pending);
    // Comp frame 29 shows source 23.2 (between drawings 22 and 24): drawing 22 holds.
    let (l, g) = layer_and_group(&p, cid, id);
    let st = status(&p, cid, l, g).0;
    let DrawingsState::Ready(dr) = st else { panic!("ready") };
    assert_eq!(flow_retime::event_plan(&dr.events, &flow_retime::settings(&flow_retime_params(&p, cid, id)), 22, 24, 0.6), Some(flow_retime::Plan::Frame(22)));
}

/// The settings of the layer's first Flow Retime instance.
fn flow_retime_params(p: &Project, cid: ItemId, id: LayerId) -> effectcraft_effects::Params {
    let (l, g) = layer_and_group(p, cid, id);
    let comp = p.comp(cid).unwrap();
    params_of(&EvalCtx::new(p, cid, comp, l.in_point), l, g)
}

// ---------------------------------------------------------------- Per region

/// A smooth value-noise texture (0..1) with features of `period`, `period / 2` and `period / 4`
/// pixels, seed `o`.
fn noise(x: f64, y: f64, period: f64, o: u64) -> f32 {
    let hash = |i: i64, j: i64, o: u64| {
        let mut v = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (j as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F) ^ o.wrapping_mul(0x1656_67B1_9E37_79F9);
        v ^= v >> 29;
        v = v.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        v ^= v >> 32;
        (v % 10_000) as f64 / 10_000.0
    };
    let mut acc = 0.0;
    for (k, p) in [period, period / 2.0, period / 4.0].into_iter().enumerate() {
        let (fx, fy) = (x / p, y / p);
        let (i, j) = (fx.floor(), fy.floor());
        let s = |t: f64| t * t * (3.0 - 2.0 * t);
        let (sx, sy) = (s(fx - i), s(fy - j));
        let (i, j, o) = (i as i64, j as i64, o + k as u64);
        let a = hash(i, j, o) + (hash(i + 1, j, o) - hash(i, j, o)) * sx;
        let b = hash(i, j + 1, o) + (hash(i + 1, j + 1, o) - hash(i, j + 1, o)) * sx;
        acc += (a + (b - a) * sy) / 3.0;
    }
    acc as f32
}

/// 448² frames: a textured background the camera pans across 2 px a frame (on 1's) and a
/// textured 96 px square, a character drawn on 2's, carried by the camera and moved 4 px right on
/// each of its drawings (it stays about where it is on screen).
struct PanTwos;

impl FootageSource for PanTwos {
    fn frame(&self, _: ItemId, f: &Footage, t: Tick) -> Option<Arc<Image>> {
        let k = f.frame_rate.frame_at(t) as f64;
        let own = 4.0 * (k / 2.0).floor();
        let (cx, cy) = (176.0 - 2.0 * k + own, 176.0);
        let mut img = Image::new(f.width, f.height);
        for y in 0..f.height {
            for x in 0..f.width {
                let (px, py) = (f64::from(x) + 0.5, f64::from(y) + 0.5);
                let v = if px >= cx && px < cx + 96.0 && py >= cy && py < cy + 96.0 {
                    0.1 + 0.9 * noise(px - cx - own + 1000.0, py - cy + 1000.0, 12.0, 7)
                } else {
                    0.2 + 0.6 * noise(px + 2.0 * k, py, 64.0, 1)
                };
                img.set(x, y, [v, v, v, 1.0]);
            }
        }
        Some(Arc::new(img))
    }
}

const PER_REGION: Value = Value::Enum(flow_retime::DRAWINGS_PER_REGION);

/// Per region on the pan with a character on 2's: two regions, the background on 1's and the
/// character on 2's; the whole frame's drawings are Auto's; Auto finds no regions.
#[test]
fn per_region_finds_the_pan_and_the_character() {
    let (p, cid, _, id) = setup("flow-regions-pan.mov", 448, 448, &[("drawings", PER_REGION)]);
    let d = analyse(&plan_of(&p, cid, id), &PanTwos, None, &no_cancel).unwrap();
    let (pa, cida, _, ida) = setup("flow-regions-pan-auto.mov", 448, 448, &[]);
    let auto = analyse(&plan_of(&pa, cida, ida), &PanTwos, None, &no_cancel).unwrap();
    assert!(auto.regions.is_empty());
    assert_eq!(d.kept, auto.kept, "the whole frame's drawings are Auto's");
    let lists: Vec<&Vec<u32>> = d.regions.iter().map(|r| &r.kept).collect();
    assert_eq!(d.regions.len(), 2, "{lists:?}");
    assert!(lists.contains(&&(0..48).collect::<Vec<u32>>()), "the background on 1's: {lists:?}");
    assert!(lists.contains(&&(0..48).step_by(2).collect::<Vec<u32>>()), "the character on 2's: {lists:?}");
    assert_eq!(Drawings::from_json(&d.to_json()).as_ref(), Some(&d), "the regions are cached with the list");
    // Analyze Motion fills the regions' pairs too.
    let (l, g) = layer_and_group(&p, cid, id);
    remember(plan_of(&p, cid, id).key, d.clone(), None);
    let pairs = motion_pairs(&p, cid, l, g).unwrap();
    assert!(pairs.contains(&(4, 6)) && pairs.contains(&(5, 6)), "{pairs:?}");
}

/// A shot whose parts all change together is one region: Per region keeps no regions and renders
/// exactly what Drawings ▸ Auto does.
#[test]
fn one_region_renders_as_auto_bit_for_bit() {
    let (p, cid, _, id) = setup("flow-regions-one.mov", 16, 8, &[("drawings", PER_REGION), ("interp", Value::Enum(1))]);
    let (pa, cida, _, ida) = setup("flow-regions-one-auto.mov", 16, 8, &[("interp", Value::Enum(1))]);
    let d = analyse(&plan_of(&p, cid, id), &Twos::default(), None, &no_cancel).unwrap();
    let auto = analyse(&plan_of(&pa, cida, ida), &Twos::default(), None, &no_cancel).unwrap();
    assert!(d.regions.is_empty());
    assert_eq!(d, auto);
    let frames = |p: &Project, cid: ItemId| -> Vec<Image> {
        let cache = LayerCache::default();
        let twos = Twos::default();
        let mut r = Renderer::new(p, &twos, RenderOpts::default());
        r.cache = Some(&cache);
        (0..12).map(|k| r.comp_frame(cid, FrameRate::FPS_30.tick_of(k))).collect()
    };
    assert_eq!(frames(&p, cid), frames(&pa, cida));
}

/// Per region with Follow ▸ Box: the box is one region (with Follow's drawings), the rest the
/// other (its own): on the alternate-phase overlay, the main movement's phase and the particles'.
#[test]
fn follow_box_and_per_region_are_the_box_and_the_rest() {
    let vals = [
        ("drawings", PER_REGION),
        ("follow", Value::Enum(1)),
        ("followBox/center", Value::Vec2([56.0, 56.0])),
        ("followBox/size", Value::Vec2([112.0, 112.0])),
    ];
    let (p, cid, _, id) = setup("flow-regions-follow.mov", 224, 112, &vals);
    let d = analyse(&plan_of(&p, cid, id), &Overlay, None, &no_cancel).unwrap();
    assert_eq!(d.regions.len(), 2, "{:?}", d.regions.iter().map(|r| &r.kept).collect::<Vec<_>>());
    let (boxed, rest) = (&d.regions[0], &d.regions[1]);
    assert_eq!(boxed.kept, d.kept, "the box keeps Follow's drawings");
    assert!(boxed.kept.iter().all(|k| k % 2 == 0), "{:?}", boxed.kept);
    assert!(rest.kept.iter().skip(1).all(|k| k % 2 == 1), "the rest: the particles' phase {:?}", rest.kept);
    assert!(boxed.mask.at(0.1, 0.5) > 0.9 && rest.mask.at(0.9, 0.5) > 0.9);
}

/// Rendered with Neural, each region asks for its own drawing pairs: the background between
/// consecutive frames at every in-between, the character between its drawings on 2's.
#[test]
fn per_region_makes_each_region_between_its_own_drawings() {
    let _turn = crate::tests_ai::TURN.lock().unwrap_or_else(|p| p.into_inner());
    let (p, cid, fid, _) = setup("flow-regions-neural.mov", 448, 448, &[("drawings", PER_REGION)]);
    let ItemKind::Footage(f) = &p.item(fid).unwrap().kind else { panic!() };
    let m = Arc::new(Pairs { ids: (0..48).map(|k| (crate::ai_frame_id(fid, k, f), k)).collect(), asked: Mutex::new(vec![]) });
    set_interpolator(Some(m.clone() as Arc<dyn FrameInterpolator>));
    struct Off;
    impl Drop for Off {
        fn drop(&mut self) {
            set_interpolator(None);
        }
    }
    let _off = Off;
    let cache = LayerCache::default();
    let mut r = Renderer::new(&p, &PanTwos, RenderOpts::default());
    r.cache = Some(&cache);
    // Comp frame 4 shows source 3.2: the background 3 → 4, the character 2 → 4.
    r.comp_frame(cid, FrameRate::FPS_30.tick_of(4));
    let mut asked: Vec<(i64, i64)> = m.asked.lock().unwrap().iter().map(|(a, b, _)| (*a, *b)).collect();
    asked.sort_unstable();
    assert_eq!(asked, [(2, 4), (3, 4)]);
    for k in 0..30 {
        r.comp_frame(cid, FrameRate::FPS_30.tick_of(k));
    }
    let asked = m.asked.lock().unwrap().clone();
    assert!(asked.iter().all(|(a, b, _)| *b == a + 1 || (a % 2 == 0 && *b == a + 2)), "{asked:?}");
    assert!(asked.iter().any(|(a, b, _)| a % 2 == 1 && *b == a + 1), "the background moves between odd and even frames too");
}

// ---------------------------------------------------------------- Timing

const KEEP: Value = Value::Enum(flow_retime::TIMING_KEEP);

/// `img` bilinear at normalised (`u`, `v`) (clamped at the edges).
fn bilinear(img: &Image, u: f64, v: f64) -> [f32; 4] {
    let (x, y) =
        ((u * f64::from(img.width) - 0.5).clamp(0.0, f64::from(img.width - 1)), (v * f64::from(img.height) - 0.5).clamp(0.0, f64::from(img.height - 1)));
    let (x0, y0) = (x.floor() as i64, y.floor() as i64);
    let (x1, y1) = ((x0 + 1).min(i64::from(img.width) - 1), (y0 + 1).min(i64::from(img.height) - 1));
    let (tx, ty) = ((x - x0 as f64) as f32, (y - y0 as f64) as f32);
    let (a, b, c, d) = (img.get(x0, y0), img.get(x1, y0), img.get(x0, y1), img.get(x1, y1));
    std::array::from_fn(|i| {
        let top = a[i] + (b[i] - a[i]) * tx;
        top + (c[i] + (d[i] - c[i]) * tx - top) * ty
    })
}

/// Timing ▸ Keep drawn feel on the pan with a character on 2's: the background is
/// Camera and the character Drawn (carried by the pan's camera); the character's pixels are its
/// held drawing moved by that camera (within 1/255 where only its mask weighs), the drawing
/// changing only where a new one starts; the background is exactly Smooth's.
#[test]
fn keep_drawn_feel_holds_the_character_and_smooths_the_pan() {
    let vals = |timing: Value| [("drawings", PER_REGION), ("interp", Value::Enum(1)), ("timing", timing)];
    let (p, cid, _, id) = setup("flow-keep-pan.mov", 448, 448, &vals(KEEP));
    let (ps, cids, _, ids) = setup("flow-keep-pan-smooth.mov", 448, 448, &vals(Value::Enum(0)));
    let d = analyse(&plan_of(&p, cid, id), &PanTwos, None, &no_cancel).unwrap();
    remember(plan_of(&p, cid, id).key, d.clone(), None);
    remember(plan_of(&ps, cids, ids).key, d.clone(), None);
    let bg = d.regions.iter().find(|r| r.kept.len() == 48).expect("the background on 1's");
    let ch = d.regions.iter().find(|r| r.kept.len() == 24).expect("the character on 2's");
    assert_eq!((bg.role, ch.role), (effectcraft_flow::Role::Camera, effectcraft_flow::Role::Drawn));
    // Its camera is the pan (2 px a frame to the left), within a pixel over the shot.
    for k in 0..48u32 {
        let c = ch.camera_at(f64::from(k)).unwrap().apply([0.5, 0.5]);
        assert!((c[0] * 448.0 - (224.0 - 2.0 * f64::from(k))).abs() < 1.0 && (c[1] * 448.0 - 224.0).abs() < 1.0, "frame {k}: {c:?}");
    }
    let s = flow_retime::settings(&flow_retime_params(&p, cid, id));
    assert!(s.keep_drawn);
    let render = |p: &Project, cid: ItemId, t: Tick| {
        let cache = LayerCache::default();
        let mut r = Renderer::new(p, &PanTwos, RenderOpts::default());
        r.cache = Some(&cache);
        r.comp_frame(cid, t)
    };
    let mut last: Option<i64> = None;
    for k in 0..30i64 {
        let t = FrameRate::FPS_30.tick_of(k);
        let pos = 0.8 * k as f64;
        let (keep, smooth) = (render(&p, cid, t), render(&ps, cids, t));
        let (_, held) = flow_retime::keep_plans(&d, &s, pos).unwrap();
        assert_eq!(held.len(), 1);
        let drawing = held[0].frame;
        assert_eq!(drawing, *ch.kept.iter().rfind(|f| f64::from(**f) <= pos + 1e-6).unwrap() as i64, "at {pos}");
        if let Some(l) = last {
            assert!(drawing == l || ch.kept.contains(&(drawing as u32)) && drawing > l, "the drawing changes only where a new one starts");
        }
        last = Some(drawing);
        // The held drawing as the renderer shows it at its own time.
        let shown = render(&ps, cids, Tick::from_seconds_f64(drawing as f64 / 24.0));
        let (mut inside, mut outside) = (0, 0);
        for y in 0..448u32 {
            for x in 0..448u32 {
                let (u, v) = ((f64::from(x) + 0.5) / 448.0, (f64::from(y) + 0.5) / 448.0);
                let (kc, kb) = (ch.mask.at(u, v), bg.mask.at(u, v));
                let got = keep.get(i64::from(x), i64::from(y));
                if kc <= 0.0 {
                    assert_eq!(got, smooth.get(i64::from(x), i64::from(y)), "{pos}: ({x}, {y}) the background is Smooth's");
                    outside += 1;
                } else if kb <= 0.0 {
                    let q = held[0].back.apply([u, v]);
                    if !(0.0..=1.0).contains(&q[0]) || !(0.0..=1.0).contains(&q[1]) {
                        continue;
                    }
                    let want = bilinear(&shown, q[0], q[1]);
                    assert!((0..4).all(|c| (got[c] - want[c]).abs() <= 1.0 / 255.0), "{pos}: ({x}, {y}) {got:?} vs the held drawing {want:?}");
                    inside += 1;
                }
            }
        }
        assert!(inside > 5_000 && outside > 50_000, "{pos}: {inside} / {outside}");
    }
}

/// Keep on a shot that is one region (no regions) renders exactly what Smooth does.
#[test]
fn keep_on_one_region_is_smooth_bit_for_bit() {
    let (p, cid, _, id) = setup("flow-keep-one.mov", 16, 8, &[("drawings", PER_REGION), ("interp", Value::Enum(1)), ("timing", KEEP)]);
    let (ps, cids, _, _) = setup("flow-keep-one-smooth.mov", 16, 8, &[("drawings", PER_REGION), ("interp", Value::Enum(1))]);
    let d = analyse(&plan_of(&p, cid, id), &Twos::default(), None, &no_cancel).unwrap();
    assert!(d.regions.is_empty());
    let frames = |p: &Project, cid: ItemId| -> Vec<Image> {
        let cache = LayerCache::default();
        let twos = Twos::default();
        let mut r = Renderer::new(p, &twos, RenderOpts::default());
        r.cache = Some(&cache);
        (0..12).map(|k| r.comp_frame(cid, FrameRate::FPS_30.tick_of(k))).collect()
    };
    assert_eq!(frames(&p, cid), frames(&ps, cids));
}

/// Timing moves the analysis' key only where it changes what is analysed (Follow
/// set outside Per region: Keep has Follow's two regions found, Follow's area Drawn); elsewhere
/// the key and the pixels stay Smooth's.
#[test]
fn timing_moves_the_analysis_only_where_it_applies() {
    let key = |vals: &[(&str, Value)]| {
        let (p, cid, _, id) = setup("flow-keep-key.mov", 224, 112, vals);
        plan_of(&p, cid, id).key
    };
    let per = ("drawings", PER_REGION);
    assert_eq!(key(&[per.clone(), ("timing", KEEP)]), key(std::slice::from_ref(&per)), "Per region finds the regions either way");
    assert_eq!(key(&[("timing", KEEP)]), key(&[]), "Auto, Whole frame: Timing doesn't apply");
    let boxed = [("follow", Value::Enum(1)), ("followBox/center", Value::Vec2([56.0, 56.0])), ("followBox/size", Value::Vec2([112.0, 112.0]))];
    let with_keep: Vec<(&str, Value)> = boxed.iter().cloned().chain([("timing", KEEP)]).collect();
    assert_ne!(key(&with_keep), key(&boxed), "Follow ▸ Box: Keep has the regions found");
    let (p, cid, _, id) = setup("flow-keep-follow.mov", 224, 112, &with_keep);
    let d = analyse(&plan_of(&p, cid, id), &Overlay, None, &no_cancel).unwrap();
    assert_eq!(d.regions.len(), 2);
    assert_eq!(d.regions[0].role, effectcraft_flow::Role::Drawn, "Follow's area");
    assert_eq!(d.regions[0].kept, d.kept);
    let (p, cid, _, id) = setup("flow-keep-follow-smooth.mov", 224, 112, &boxed);
    assert!(analyse(&plan_of(&p, cid, id), &Overlay, None, &no_cancel).unwrap().regions.is_empty());
    // Where it doesn't apply, Keep renders Smooth's pixels.
    let frames = |vals: &[(&str, Value)], path: &str| -> Vec<Image> {
        let (p, cid, _, _) = setup(path, 16, 8, vals);
        let cache = LayerCache::default();
        let twos = Twos::default();
        let mut r = Renderer::new(&p, &twos, RenderOpts::default());
        r.cache = Some(&cache);
        (0..12).map(|k| r.comp_frame(cid, FrameRate::FPS_30.tick_of(k))).collect()
    };
    let blend = ("interp", Value::Enum(1));
    assert_eq!(frames(&[blend.clone(), ("timing", KEEP)], "flow-keep-off.mov"), frames(&[blend], "flow-keep-off-smooth.mov"));
}

// ---------------------------------------------------------------- FG mattes feed the regions

/// [`PanTwos`] with a matte footage (path with "fg-matte"): the character's square opaque.
struct PanTwosMatte;

impl FootageSource for PanTwosMatte {
    fn frame(&self, i: ItemId, f: &Footage, t: Tick) -> Option<Arc<Image>> {
        if !f.path.contains("fg-matte") {
            return PanTwos.frame(i, f, t);
        }
        let k = f.frame_rate.frame_at(t) as f64;
        let cx = 176.0 - 2.0 * k + 4.0 * (k / 2.0).floor();
        let mut img = Image::filled(f.width, f.height, [1.0, 1.0, 1.0, 0.0]);
        for y in 0..f.height {
            for x in 0..f.width {
                let (px, py) = (f64::from(x) + 0.5, f64::from(y) + 0.5);
                if px >= cx && px < cx + 96.0 && (176.0..272.0).contains(&py) {
                    img.set(x, y, [1.0; 4]);
                }
            }
        }
        Some(Arc::new(img))
    }
}

/// Per region with FG Matte 1: the matte and the rest are the regions, with the
/// same kept lists the clustering finds (the character on 2's, the background on 1's), and the
/// character is Drawn.
#[test]
fn an_fg_matte_gives_per_region_the_clusterings_lists() {
    let (mut p, cid, _, id) = setup("flow-regions-fg.mov", 448, 448, &[("drawings", PER_REGION)]);
    let comp = p.comp(cid).unwrap().clone();
    let mf = p.add_item("fg", Label::Aqua, None, ItemKind::Footage(Footage { alpha: AlphaMode::Straight, ..clip("flow-regions-fg-matte.mov", 448, 448) }));
    let ml = build::layer(&mut p, &comp, "fg", LayerSource::Footage { item: mf }, (448, 448), None);
    let mid = ml.id;
    p.comp_mut(cid).unwrap().layers.push(ml);
    let fx = p.comp_mut(cid).unwrap().layer_mut(id).unwrap().props.sub_mut("effects").unwrap();
    let Some(effectcraft_project::Node::Group(g)) = fx.children.get_mut(0) else { panic!("no effect") };
    g.get_mut("fgMatte1").unwrap().value = Value::Layer(Some(mid.0));
    let d = analyse(&plan_of(&p, cid, id), &PanTwosMatte, None, &no_cancel).unwrap();
    let (pc, cidc, _, idc) = setup("flow-regions-fg-cluster.mov", 448, 448, &[("drawings", PER_REGION)]);
    let clustered = analyse(&plan_of(&pc, cidc, idc), &PanTwos, None, &no_cancel).unwrap();
    let lists = |d: &Drawings| {
        let mut v: Vec<Vec<u32>> = d.regions.iter().map(|r| r.kept.clone()).collect();
        v.sort();
        v
    };
    assert_eq!(d.regions.len(), 2, "{:?}", lists(&d));
    assert_eq!(lists(&d), lists(&clustered));
    let fg = d.regions.iter().find(|r| r.kept.len() < 30).unwrap();
    assert_eq!(fg.role, effectcraft_flow::Role::Drawn);
    // The matte is in the analysis key.
    assert_ne!(plan_of(&p, cid, id).key, plan_of(&pc, cidc, idc).key);
}

// ---------------------------------------------------------------- marker events

fn mark(p: &mut Project, cid: ItemId, id: LayerId, at: f64, comment: &str, dur: f64) {
    let l = p.comp_mut(cid).unwrap().layer_mut(id).unwrap();
    l.markers.push(effectcraft_project::Marker { time: s(at), duration: s(dur), comment: comment.into(), ..Default::default() });
}

/// A `cut` marker forces a Cut at the source frame it shows (the pair across it
/// holds); moving it moves the analysis key, removing it (undo) finds the old analysis in the
/// cache; `hold` markers span their duration, or up to the next drawing.
#[test]
fn cut_and_hold_markers_force_events_in_the_analysis() {
    use effectcraft_flow::EventKind;
    let footage = Twos::default();
    let (mut p, cid, _, id) = setup("flow-drawings-markers.mov", 16, 8, &[]);
    let k0 = plan_of(&p, cid, id).key;
    let d0 = analyse(&plan_of(&p, cid, id), &footage, None, &no_cancel).unwrap();
    assert!(d0.events.is_empty(), "a flat dissolve-free shot");
    remember(k0, d0.clone(), None);
    mark(&mut p, cid, id, 0.5, " Cut", 0.0);
    let k1 = plan_of(&p, cid, id).key;
    assert_ne!(k1, k0, "the marker is in the key");
    let d1 = analyse(&plan_of(&p, cid, id), &footage, None, &no_cancel).unwrap();
    assert_eq!(d1.events.iter().map(|e| (e.kind.name(), e.from, e.to)).collect::<Vec<_>>(), [("cut", 12, 12)]);
    let st = flow_retime::settings(&flow_retime_params(&p, cid, id));
    let st = flow_retime::Settings { interp: flow_retime::Interp::CelSynth, ..st };
    assert_eq!(flow_retime::event_plan(&d1.events, &st, 10, 12, 0.5), Some(flow_retime::Plan::Frame(10)), "the pair across the cut holds");
    // Moved: another key.
    p.comp_mut(cid).unwrap().layer_mut(id).unwrap().markers[0].time = s(0.75);
    assert_ne!(plan_of(&p, cid, id).key, k1);
    // Undo (the marker gone): the first key, its analysis cached.
    p.comp_mut(cid).unwrap().layer_mut(id).unwrap().markers.clear();
    assert_eq!(plan_of(&p, cid, id).key, k0);
    let before = footage.decodes();
    assert_eq!(lookup(k0, None).as_deref(), Some(&d0), "no re-analysis");
    assert_eq!(footage.decodes(), before);
    // Holds: to the next drawing, or over the marker's duration; a plain marker adds nothing.
    mark(&mut p, cid, id, 0.5, "hold", 0.0);
    mark(&mut p, cid, id, 1.0, "HOLD", 0.25);
    mark(&mut p, cid, id, 1.5, "a note", 0.0);
    let d = analyse(&plan_of(&p, cid, id), &footage, None, &no_cancel).unwrap();
    let holds: Vec<(u32, u32)> = d.events.iter().filter(|e| e.kind == EventKind::Hold).map(|e| (e.from, e.to)).collect();
    // 0.25 s from 1 s shows frames 24 ..= 29 (frame 30 is at its end).
    assert_eq!(holds, [(12, 13), (24, 29)]);
    assert_eq!(d.events.len(), 2);
}
