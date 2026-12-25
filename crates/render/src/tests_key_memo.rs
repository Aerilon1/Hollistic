//! Flow Retime's key inputs asked for once per project revision (`key_memo`): a
//! scrub of many frames stats the file and walks the precomp once; an edit starts afresh; a
//! project that isn't the live one is never memoised.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::sync::Arc;

use effectcraft_color::Label;
use effectcraft_effects::EffectHost;
use effectcraft_effects::flow_retime;
use effectcraft_project::build::{self, Ids};
use effectcraft_project::{AlphaMode, BitDepth, Comp, Footage, FootageKind, ItemId, ItemKind, LayerId, LayerSource, Node, Project};
use effectcraft_time::{FrameRate, Tick};

use super::*;
use crate::eval::EvalCtx;
use crate::{FootageSource, FxHost, Image, RenderOpts, Renderer};

/// The live project is process-wide: the tests that register one take turns (
/// across modules, `key_memo::TEST_TURN`).
use super::TEST_TURN as TURN;

/// Every test here keys a Flow Retime comp, and a content key folds the installed
/// interpolator's fingerprint (`ai::fingerprint()`), which `tests_ai` / `tests_flow_*` swap under
/// `tests_ai::TURN`. So each test holds both turns, always in this order (`tests_ai::TURN`
/// first, then the live-project turn), or an interpolator swapped between two reads of one key
/// (`a_nested_analysis_that_arrives_…`: the memo's, then the disk cache's) failed it 1 time in 15.
fn turns() -> (std::sync::MutexGuard<'static, ()>, std::sync::MutexGuard<'static, ()>) {
    let ai = crate::tests_ai::TURN.lock().unwrap_or_else(|e| e.into_inner());
    let memo = TURN.lock().unwrap_or_else(|e| e.into_inner());
    (ai, memo)
}

fn s(x: f64) -> Tick {
    Tick::from_seconds_f64(x)
}

struct Grey;

impl FootageSource for Grey {
    fn frame(&self, _: ItemId, f: &Footage, _: Tick) -> Option<Arc<Image>> {
        Some(Arc::new(Image::filled(f.width, f.height, [0.5, 0.5, 0.5, 1.0])))
    }
}

fn clip(path: &str) -> Footage {
    Footage {
        path: path.into(),
        kind: FootageKind::Video,
        width: 16,
        height: 8,
        pixel_aspect: 1.0,
        frame_rate: FrameRate::FPS_24,
        duration: s(2.0),
        has_video: true,
        alpha: AlphaMode::Ignore,
        loop_count: 1,
        ..Default::default()
    }
}

fn flow_group(p: &mut Project) -> effectcraft_project::PropGroup {
    let spec = flow_retime::spec().unwrap();
    let mut next = p.next_id;
    let g = effectcraft_effects::instantiate(spec, &mut Ids(&mut next), spec.name, [16.0, 8.0]);
    p.next_id = next;
    g
}

/// A comp with a footage layer (Flow Retime, Drawings ▸ Auto) and a precomp layer (Flow Retime).
fn setup() -> (Project, ItemId, LayerId, LayerId) {
    let mut p = Project::default();
    p.settings.bit_depth = BitDepth::Bpc32;
    let mut inner = Comp::new(16, 8, FrameRate::FPS_24, s(2.0));
    let fid = p.add_item("clip", Label::Aqua, None, ItemKind::Footage(clip("key-memo-clip.mov")));
    inner.layers.push(build::layer(&mut p, &inner, "clip", LayerSource::Footage { item: fid }, (16, 8), None));
    let iid = p.add_item("Inner", Label::Sandstone, None, ItemKind::Comp(inner.into()));
    let comp = Comp::new(16, 8, FrameRate::FPS_30, s(2.0));
    let cid = p.add_item("Comp", Label::Sandstone, None, ItemKind::Comp(comp.clone().into()));
    let foot = build::layer(&mut p, &comp, "clip", LayerSource::Footage { item: fid }, (16, 8), None);
    let pre = build::layer(&mut p, &comp, "Inner", LayerSource::Comp { item: iid }, (16, 8), None);
    let (a, b) = (foot.id, pre.id);
    p.comp_mut(cid).unwrap().layers.extend([foot, pre]);
    for id in [a, b] {
        let g = flow_group(&mut p);
        p.comp_mut(cid).unwrap().layer_mut(id).unwrap().props.sub_mut("effects").unwrap().children.insert(0, g.into());
    }
    (p, cid, a, b)
}

fn host<'r, 'a, 'c>(r: &'r Renderer<'a>, ctx: &'c EvalCtx<'a>, l: &'c effectcraft_project::Layer) -> FxHost<'r, 'a, 'c> {
    FxHost { r, ctx, layer: l, origin: [0.0; 2], index: Default::default(), stash: Default::default(), original: None }
}

/// 100 layer keys of a Drawings ▸ Auto layer at one revision stat the file once; an edit (a new
/// revision) stats it again; a project that isn't the live one is computed every time.
#[test]
fn layer_keys_stat_the_file_once_per_revision() {
    let _turns = turns();
    let (p, cid, foot, _) = setup();
    let p = Arc::new(p);
    advance(&p);
    reset_counters();
    let before = file_stats();
    let layer = p.comp(cid).unwrap().layer(foot).unwrap();
    let first = crate::flow_drawings::state_hash(&p, cid, layer);
    assert!(first.is_some(), "Drawings ▸ Auto needs an analysis");
    for _ in 0..99 {
        assert_eq!(crate::flow_drawings::state_hash(&p, cid, layer), first);
    }
    assert_eq!(file_stats() - before, 1, "one stat for 100 keys");
    assert_eq!(counters(), (100, 1), "100 asks, one computed");

    // An edit: the next revision's project asks again, and sees the change.
    let mut edited = (*p).clone();
    let fx = edited.comp_mut(cid).unwrap().layer_mut(foot).unwrap().props.sub_mut("effects").unwrap();
    let Some(Node::Group(g)) = fx.children.first_mut() else { panic!("no effect") };
    g.get_mut("drawings").unwrap().value = effectcraft_keyframe::Value::Enum(2);
    let edited = Arc::new(edited);
    advance(&edited);
    let layer2 = edited.comp(cid).unwrap().layer(foot).unwrap();
    let again = crate::flow_drawings::state_hash(&edited, cid, layer2);
    assert_ne!(again, first, "the edit is in the key");
    assert_eq!(file_stats() - before, 2, "and the file is stat'ed again");

    // The first project is no longer the live one: nothing is remembered for it.
    reset_counters();
    let before = file_stats();
    for _ in 0..3 {
        crate::flow_drawings::state_hash(&p, cid, layer);
    }
    assert_eq!(file_stats() - before, 3);
    clear();
}

/// 100 frames of a precomp layer's `source_position` walk the nested comps once, and a footage
/// layer's stats the file once; an edit of the precomp changes the id.
#[test]
fn source_positions_walk_the_precomp_once_per_revision() {
    let _turns = turns();
    let (p, cid, foot, pre) = setup();
    let p = Arc::new(p);
    advance(&p);
    reset_counters();
    let before = file_stats();
    let comp = p.comp(cid).unwrap();
    let r = Renderer::new(&p, &Grey, RenderOpts::default());
    let pos = |p: &Arc<Project>, r: &Renderer, layer: LayerId, k: i64| {
        let comp = p.comp(cid).unwrap();
        let ctx = EvalCtx::new(p, cid, comp, FrameRate::FPS_30.tick_of(k));
        let l = comp.layer(layer).unwrap();
        host(r, &ctx, l).source_position(ctx.time.seconds()).unwrap()
    };
    let _ = comp;
    let first = pos(&p, &r, pre, 0);
    for k in 1..100 {
        assert_eq!(pos(&p, &r, pre, k).id, first.id);
    }
    assert_eq!(counters(), (100, 1), "100 frames of the precomp: one walk");
    let a = pos(&p, &r, foot, 0);
    for k in 1..100 {
        assert_eq!(pos(&p, &r, foot, k).id, a.id);
    }
    assert_eq!(file_stats() - before, 1, "100 frames of the footage layer: one stat");
    assert_eq!(counters(), (200, 2));

    // Edit the nested comp: the next revision's id differs.
    let mut edited = (*p).clone();
    let LayerSource::Comp { item } = p.comp(cid).unwrap().layer(pre).unwrap().source else { panic!() };
    edited.comp_mut(item).unwrap().layers[0].stretch = 50.0;
    let edited = Arc::new(edited);
    advance(&edited);
    let r2 = Renderer::new(&edited, &Grey, RenderOpts::default());
    assert_ne!(pos(&edited, &r2, pre, 0).id, first.id, "an edit invalidates");
    clear();
}

/// The package's measurement: three Flow Retime layers (footage on Drawings ▸ Auto, a precomp, and
/// a footage layer Following a precomp matte), a viewer scrub of 100 frames. Before the memo every
/// ask computed (a file stat or a walk of the nested comps each); now one per revision.
#[test]
fn a_scrub_of_100_frames_computes_each_key_input_once() {
    let _turns = turns();
    // Flow Retime is Neural by default: no interpolator installed, so another test's mock isn't asked.
    crate::ai::set_interpolator(None);
    let (mut p, cid, foot, _) = setup();
    // A third layer: footage Following the precomp layer as its matte.
    let comp = p.comp(cid).unwrap().clone();
    let LayerSource::Footage { item } = comp.layer(foot).unwrap().source else { panic!() };
    let third = build::layer(&mut p, &comp, "followed", LayerSource::Footage { item }, (16, 8), None);
    let (tid, matte) = (third.id, comp.layers.last().unwrap().id);
    p.comp_mut(cid).unwrap().layers.push(third);
    let g = flow_group(&mut p);
    p.comp_mut(cid).unwrap().layer_mut(tid).unwrap().props.sub_mut("effects").unwrap().children.insert(0, g.into());
    let fx = p.comp_mut(cid).unwrap().layer_mut(tid).unwrap().props.sub_mut("effects").unwrap();
    let Some(Node::Group(g)) = fx.children.first_mut() else { panic!("no effect") };
    g.get_mut("follow").unwrap().value = effectcraft_keyframe::Value::Enum(2);
    g.get_mut("followMatte").unwrap().value = effectcraft_keyframe::Value::Layer(Some(matte.0));

    let p = Arc::new(p);
    advance(&p);
    reset_counters();
    let before = file_stats();
    let cache = crate::LayerCache::default();
    let mut r = Renderer::new(&p, &Grey, RenderOpts::default());
    r.cache = Some(&cache);
    for k in 0..100 {
        r.comp_frame(cid, FrameRate::FPS_30.tick_of(k % 60));
    }
    let (asks, computed) = counters();
    eprintln!("0525 scrub of 100 frames: {asks} key-input asks (each a stat or a walk before), {computed} computed; {} file stats", file_stats() - before);
    assert!(asks >= 100, "{asks} asks");
    // The two Drawings ▸ Auto lists land during the scrub (a final render
    // analyses inline) and each empties the memo once (`forget`): about 5 inputs, three times.
    assert!(computed <= 16, "{computed} of {asks} computed");
    assert!(file_stats() - before <= 12, "{} file stats for 100 frames", file_stats() - before);
    clear();
}

/// A nested comp's key folds whether its layers' drawings are analysed
/// (`flow_drawings::state_hash`). A list that arrives (the background analysis: no new revision)
/// re-keys the precomp at once, so Flow Retime's flow pairs over the precomp (keyed by its
/// `source_position` id) aren't read under the pending key for up to [`MAX_AGE`] and the frame
/// cached under the ready one.
#[test]
fn a_nested_analysis_that_arrives_rekeys_the_precomp_at_once() {
    let _turns = turns();
    let (mut p, cid, _, pre) = setup();
    let LayerSource::Comp { item: iid } = p.comp(cid).unwrap().layer(pre).unwrap().source else { panic!() };
    // The nested footage layer gets a Flow Retime of its own (Drawings ▸ Auto), on a file no other
    // test analyses.
    let LayerSource::Footage { item: fid } = p.comp(iid).unwrap().layers[0].source else { panic!() };
    if let Some(ItemKind::Footage(f)) = p.item_mut(fid).map(|i| &mut i.kind) {
        f.path = "key-memo-nested-arrives.mov".into();
    }
    let g = flow_group(&mut p);
    let (lid, uid) = (p.comp(iid).unwrap().layers[0].id, g.uid);
    p.comp_mut(iid).unwrap().layers[0].props.sub_mut("effects").unwrap().children.insert(0, g.into());
    let p = Arc::new(p);
    advance(&p);
    let pending = comp_content_key(&p, iid);
    assert_eq!(pending, crate::disk_cache::comp_content_key(&p, iid));
    let (state, ran) = crate::flow_drawings::ensure(&p, &Grey, iid, lid, uid, &|_, _| true).unwrap();
    assert!(ran && matches!(state, flow_retime::DrawingsState::Ready(_)), "the nested list is analysed");
    let ready = crate::disk_cache::comp_content_key(&p, iid);
    assert_ne!(ready, pending, "a ready nested list is in the precomp's key");
    assert_eq!(comp_content_key(&p, iid), ready, "the memo follows it without a new revision");
    clear();
}

/// Override copies whose values differ only as NaN / ±inf (JSON writes
/// them all as `null`) are different derivations: each builds its own remap chunk; an equal copy
/// shares it.
#[test]
fn override_copies_with_non_finite_values_keep_their_own_remap_chunks() {
    use effectcraft_keyframe::Value;
    use effectcraft_project::essential::Override;
    let _turns = turns();
    clear();
    let (p, cid, foot, _) = setup();
    let live = Arc::new(p);
    advance(&live);
    let key = (cid, foot, 0, 3);
    let chunk = |copy: &Project, v: f64, made: f64| {
        let _d = derive(&live, copy, cid, &[Override { control: 1, value: Value::Scalar(v) }]);
        remap_chunk(copy, key, false, || Arc::from(vec![(3.0, made)]))[0].1
    };
    let (a, b, c) = (Project::clone(&live), Project::clone(&live), Project::clone(&live));
    assert_eq!(chunk(&a, f64::NAN, 1.0), 1.0);
    assert_eq!(chunk(&b, f64::INFINITY, 2.0), 2.0, "an infinite override isn't the NaN copy's");
    assert_eq!(chunk(&c, f64::NEG_INFINITY, 3.0), 3.0);
    assert_eq!(chunk(&a, f64::NAN, 4.0), 1.0, "an equal copy shares the chunk");
    clear();
}

/// The lock order, read from the sources (a wrong order hangs the lib's
/// test binary instead of failing): every test here takes both turns through `turns()` (a new
/// one taking only the live-project turn races the AI tests' interpolator again), and no test
/// of the crate takes `key_memo::TEST_TURN` before `tests_ai::TURN`.
#[test]
fn the_key_memo_tests_take_the_ai_turn_before_the_live_project_turn() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    // A file's text up to this test (its own patterns would match).
    let before_me = |src: String| src.replace("\r\n", "\n").split("/// The lock order").next().unwrap_or_default().to_string();
    let own = before_me(std::fs::read_to_string(dir.join("tests_key_memo.rs")).unwrap());
    let mut tests = 0;
    for chunk in own.split("#[test]").skip(1) {
        let body = chunk.split("\n}\n").next().unwrap_or(chunk);
        let name = body.split("fn ").nth(1).and_then(|f| f.split('(').next()).unwrap_or("?");
        tests += 1;
        assert!(body.contains("let _turns = turns();"), "{name} takes `turns()`");
        assert!(!body.contains("TURN.lock"), "{name} takes no turn of its own besides `turns()`");
    }
    assert!(tests >= 5, "found {tests} tests: has the pattern drifted?");
    let helper = own.split("fn turns()").nth(1).and_then(|h| h.split("\n}\n").next()).unwrap();
    let (ai, memo) = (helper.find("tests_ai::TURN.lock").unwrap(), helper.find("let memo = TURN.lock").unwrap());
    assert!(ai < memo, "`turns()` takes `tests_ai::TURN` first");
    let mut wrong = vec![];
    for e in std::fs::read_dir(&dir).unwrap() {
        let path = e.unwrap().path();
        if path.extension().is_none_or(|x| x != "rs") {
            continue;
        }
        let src = before_me(std::fs::read_to_string(&path).unwrap());
        for chunk in src.split("#[test]").skip(1) {
            let body = chunk.split("\n}\n").next().unwrap_or(chunk);
            if let (Some(memo), Some(ai)) = (body.find("TEST_TURN.lock"), body.find("tests_ai::TURN.lock"))
                && memo < ai
            {
                wrong.push(path.file_name().unwrap().to_string_lossy().into_owned());
            }
        }
    }
    assert!(wrong.is_empty(), "take `tests_ai::TURN` before `key_memo::TEST_TURN` in: {wrong:?}");
}
