//! Caption page animation through the commands: every In and Out kind builds its
//! keys or its animator in a classic comp and in a sequence, the old `setAnimation` params give
//! the keys they gave before, overrides are kept, past words follow the spoken word, the idle loop
//! keeps its seed, and an unchanged caption renders the same on every sync.
//! Word, active-word and character animation: every kind builds its animators in
//! both views, words reveal as spoken (right-to-left in reading order), the glow lights only the
//! spoken word, characters run inside their words, and seeds and pages hold.

use std::sync::Arc;

use effectcraft_captions::anim;
use effectcraft_keyframe::{Interp, Keyframe, Value as KV};
use effectcraft_project::caption_theme::{ActiveKind, CharKind, WordKind};
use effectcraft_project::caption_theme::{Ease, PageAnim, PageKind};
use effectcraft_project::captions::{CaptionTrack, Field};
use effectcraft_project::{Footage, FootageKind, ItemId, Layer, PropGroup};
use effectcraft_render::{FootageSource, Image};
use effectcraft_time::{FrameRate, Tick};
use serde_json::{Value, json};

use effectcraft_engine::Session;

struct Silent;
impl FootageSource for Silent {
    fn frame(&self, _: ItemId, _: &Footage, _: Tick) -> Option<Arc<Image>> {
        None
    }
}

struct Media;
impl effectcraft_engine::Importer for Media {
    fn probe(&self, path: &str) -> std::result::Result<Footage, String> {
        Ok(Footage {
            path: path.to_string(),
            kind: FootageKind::Video,
            width: 64,
            height: 36,
            frame_rate: FrameRate::FPS_30,
            duration: Tick::from_seconds_f64(12.0),
            has_video: true,
            has_audio: true,
            loop_count: 1,
            ..Default::default()
        })
    }
}

/// Two sentences, a pause, then a third (Long: three captions).
const TALK: &[(&str, f64, f64)] = &[
    ("Welcome", 0.2, 0.6),
    ("to", 0.65, 0.75),
    ("the", 0.8, 0.9),
    ("show.", 0.95, 1.4),
    ("Today", 1.8, 2.1),
    ("we", 2.15, 2.25),
    ("talk", 2.3, 2.6),
    ("about", 2.65, 2.9),
    ("rivers", 2.95, 3.4),
    ("and", 3.45, 3.6),
    ("valleys.", 3.65, 3.95),
    ("They", 5.1, 5.3),
    ("take", 5.35, 5.6),
    ("millions", 5.65, 6.1),
    ("of", 6.15, 6.25),
    ("years.", 6.3, 6.8),
];

/// `TALK` captioned in `mode`, in a sequence (a clip at 0) or a classic comp (a footage layer).
fn story(mode: &str, sequence: bool) -> Session {
    let mut s = Session { footage: Arc::new(Silent), importer: Some(Arc::new(Media)), ..Default::default() };
    if sequence {
        s.execute("project.setup", json!({"name": "Story", "width": 1920, "height": 1080, "frameRate": 30, "duration": 20})).unwrap();
    } else {
        s.execute("comp.new", json!({"name": "Main", "width": 1920, "height": 1080, "duration": 20, "frameRate": 30})).unwrap();
    }
    let item = s.execute("file.import", json!({"paths": ["/m/story.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    let w: Vec<Value> = TALK.iter().map(|(w, a, b)| json!({"text": w, "start": a, "end": b})).collect();
    s.execute("captions.setTranscript", json!({"item": item, "words": w, "covered": [[0, 12]]})).unwrap();
    if sequence {
        s.execute("clip.add", json!({"item": item, "lane": 0, "time": 0})).unwrap();
    } else {
        s.execute("layer.addItem", json!({"item": item})).unwrap();
    }
    s.execute("captions.addTrack", json!({"mode": mode})).unwrap();
    s
}

fn one() -> Tick {
    FrameRate::FPS_30.frame_duration()
}

fn track0(s: &Session) -> CaptionTrack {
    s.active_comp().unwrap().captions.as_ref().unwrap().tracks[0].clone()
}

fn caption_layers(s: &Session) -> Vec<Layer> {
    let mut v: Vec<Layer> = s.active_comp().unwrap().layers.iter().filter(|l| l.caption.is_some()).cloned().collect();
    v.sort_by_key(|l| l.in_point);
    v
}

/// The first caption ("Welcome to the show.").
fn first(s: &Session) -> Layer {
    caption_layers(s).into_iter().next().expect("a caption")
}

fn dur(l: &Layer) -> Tick {
    l.out_point - l.in_point
}

/// A length capped at a third of the layer (`anim::fit`).
fn fit(l: &Layer, frames: i64) -> Tick {
    Tick(one().0 * frames).min(Tick(dur(l).0 / 3))
}

fn keys(l: &Layer, path: &str) -> Vec<Keyframe> {
    l.props.prop(path).map(|p| p.keys.clone()).unwrap_or_default()
}

fn value_at(l: &Layer, path: &str, t: Tick) -> KV {
    l.props.prop(path).map(|p| p.value_at(t)).unwrap_or(KV::Scalar(f64::NAN))
}

fn animator(l: &Layer, name: &str) -> Option<PropGroup> {
    l.props.group("text/animators")?.children.iter().filter_map(|c| c.as_group()).find(|g| g.name == name).cloned()
}

/// The `n`th selector of an animator.
fn selector(g: &PropGroup, n: usize) -> PropGroup {
    g.sub("selectors").and_then(|s| s.children.iter().filter_map(|c| c.as_group()).nth(n)).cloned().expect("a selector")
}

fn sel_at(g: &PropGroup, path: &str, t: Tick) -> f64 {
    match selector(g, 0).prop(path).map(|p| p.value_at(t)) {
        Some(KV::Scalar(v)) => v,
        _ => f64::NAN,
    }
}

fn anim_prop_at(g: &PropGroup, m: &str, t: Tick) -> KV {
    g.sub("properties").and_then(|p| p.get(m)).map(|p| p.value_at(t)).unwrap_or(KV::Scalar(f64::NAN))
}

fn set_anim(s: &mut Session, p: Value) {
    s.execute("captions.setAnimation", p).unwrap();
}

fn scalar(v: KV) -> f64 {
    match v {
        KV::Scalar(x) => x,
        _ => f64::NAN,
    }
}

fn xy(v: KV) -> [f64; 2] {
    match v {
        KV::Vec3(a) => [a[0], a[1]],
        KV::Vec2(a) => a,
        _ => [f64::NAN; 2],
    }
}

/// Every kind (but "words out") comes in: block kinds as opacity (a classic comp's keys, a
/// sequence's clip fade) plus scale or position keys; character and word kinds as the
/// `Caption Page In` animator. Checked at the page start, mid-in and at rest.
#[test]
fn every_in_kind_builds_its_keys_in_a_comp_and_a_sequence() {
    for sequence in [false, true] {
        let mut s = story("long", sequence);
        for kind in PageKind::ALL.into_iter().filter(|k| *k != PageKind::WordsOut) {
            let what = format!("{} ({})", kind.id(), if sequence { "sequence" } else { "comp" });
            set_anim(&mut s, json!({"pageIn": {"kind": kind.id(), "frames": 6, "ease": "linear"}, "pageOut": {"kind": "cut"}}));
            let l = first(&s);
            let d = fit(&l, 6);
            let fades = matches!(
                kind,
                PageKind::Fade
                    | PageKind::ScaleIn
                    | PageKind::SlideUp
                    | PageKind::SlideDown
                    | PageKind::SlideLeft
                    | PageKind::SlideRight
                    | PageKind::DropIn
                    | PageKind::Bounce
            );
            // Opacity.
            if sequence {
                let fade = l.clip.as_ref().and_then(|c| c.fade_in).map(|f| f.len);
                assert_eq!(fade, fades.then_some(d), "{what}: the clip's fade in");
                assert_eq!(l.clip.as_ref().and_then(|c| c.fade_out), None, "{what}: cut out");
            } else if fades {
                assert_eq!(scalar(value_at(&l, "transform/opacity", Tick::ZERO)), 0.0, "{what}");
                assert!((scalar(value_at(&l, "transform/opacity", Tick(d.0 / 2))) - 50.0).abs() < 1.0, "{what}: linear");
                assert_eq!(scalar(value_at(&l, "transform/opacity", d)), 100.0, "{what}");
            } else {
                assert!(keys(&l, "transform/opacity").is_empty(), "{what}: no opacity keys");
            }
            // Motion.
            let rest = xy(l.props.prop("transform/position").map(|p| p.value.clone()).unwrap_or(KV::Scalar(0.0)));
            let pos0 = xy(value_at(&l, "transform/position", Tick::ZERO));
            let moves =
                matches!(kind, PageKind::SlideUp | PageKind::SlideDown | PageKind::SlideLeft | PageKind::SlideRight | PageKind::DropIn | PageKind::Bounce);
            assert_eq!(!keys(&l, "transform/position").is_empty(), moves, "{what}: position keys");
            if moves {
                assert_ne!(pos0, rest, "{what}: starts away");
                assert_eq!(xy(value_at(&l, "transform/position", d)), rest, "{what}: at rest");
                let (dx, dy) = (pos0[0] - rest[0], pos0[1] - rest[1]);
                let side = match kind {
                    PageKind::SlideUp => dy > 0.0 && dx == 0.0,
                    PageKind::SlideDown | PageKind::DropIn | PageKind::Bounce => dy < 0.0 && dx == 0.0,
                    PageKind::SlideLeft => dx > 0.0 && dy == 0.0,
                    PageKind::SlideRight => dx < 0.0 && dy == 0.0,
                    _ => false,
                };
                assert!(side, "{what}: comes from its side ({dx}, {dy})");
            }
            let scales = matches!(kind, PageKind::Pop | PageKind::ScaleIn);
            assert_eq!(!keys(&l, "transform/scale").is_empty(), scales, "{what}: scale keys");
            if scales {
                assert_ne!(value_at(&l, "transform/scale", Tick::ZERO), KV::Vec3([100.0, 100.0, 100.0]), "{what}");
                assert_eq!(value_at(&l, "transform/scale", d), KV::Vec3([100.0, 100.0, 100.0]), "{what}");
            }
            // The animator.
            let g = animator(&l, anim::PAGE_IN);
            let animated = matches!(kind, PageKind::BlurIn | PageKind::Wipe | PageKind::TrackingIn | PageKind::Typewriter | PageKind::Build);
            assert_eq!(g.is_some(), animated, "{what}: {}", anim::PAGE_IN);
            assert!(animator(&l, anim::PAGE_OUT).is_none(), "{what}");
            let Some(g) = g else { continue };
            let chars = effectcraft_captions::sync::layer_text(&l).chars().count() as f64;
            match kind {
                PageKind::TrackingIn => {
                    assert_eq!(scalar(anim_prop_at(&g, "tracking", Tick::ZERO)), 300.0, "{what}");
                    assert_eq!(scalar(anim_prop_at(&g, "tracking", d)), 0.0, "{what}");
                    assert_eq!(scalar(anim_prop_at(&g, "opacity", Tick::ZERO)), 0.0, "{what}");
                    assert_eq!(scalar(anim_prop_at(&g, "opacity", d)), 100.0, "{what}");
                }
                PageKind::Build => {
                    // One word per spoken word, each over 6 frames (or until the next word).
                    let at = |c: f64| Tick::from_seconds_f64(c) - l.in_point;
                    assert!(sel_at(&g, "start", Tick::ZERO) < 0.5, "{what}: nothing shown before the first word");
                    assert!((sel_at(&g, "start", at(0.55)) - 1.0).abs() < 1e-9, "{what}: the first word");
                    assert!((sel_at(&g, "start", at(1.3)) - 4.0).abs() < 1e-9, "{what}: all four");
                    assert_eq!(sel_at(&g, "start", dur(&l)), 4.0, "{what}");
                }
                _ => {
                    assert_eq!(sel_at(&g, "start", Tick::ZERO), 0.0, "{what}");
                    assert!((sel_at(&g, "start", Tick(d.0 / 2)) - chars / 2.0).abs() < 1.0, "{what}: mid-in");
                    assert_eq!(sel_at(&g, "start", d), chars, "{what}: all shown");
                }
            }
        }
    }
}

/// Out plays In backwards (at rest until the out starts, away at the end); "words out" takes the
/// words in order over the out length.
#[test]
fn every_out_kind_builds_its_keys_in_a_comp_and_a_sequence() {
    for sequence in [false, true] {
        let mut s = story("long", sequence);
        for kind in PageKind::ALL {
            let what = format!("{} out ({})", kind.id(), if sequence { "sequence" } else { "comp" });
            set_anim(&mut s, json!({"pageIn": {"kind": "cut"}, "pageOut": {"kind": kind.id(), "frames": 6, "ease": "linear"}}));
            let l = first(&s);
            let (d, end) = (fit(&l, 6), dur(&l));
            let fades = matches!(
                kind,
                PageKind::Fade
                    | PageKind::Pop
                    | PageKind::ScaleIn
                    | PageKind::SlideUp
                    | PageKind::SlideDown
                    | PageKind::SlideLeft
                    | PageKind::SlideRight
                    | PageKind::DropIn
                    | PageKind::Bounce
            );
            if sequence {
                assert_eq!(l.clip.as_ref().and_then(|c| c.fade_out).map(|f| f.len), fades.then_some(d), "{what}");
                assert_eq!(l.clip.as_ref().and_then(|c| c.fade_in), None, "{what}");
            } else if fades {
                assert_eq!(scalar(value_at(&l, "transform/opacity", end - d)), 100.0, "{what}");
                assert_eq!(scalar(value_at(&l, "transform/opacity", end)), 0.0, "{what}");
            } else {
                assert!(keys(&l, "transform/opacity").is_empty(), "{what}");
            }
            let rest = xy(l.props.prop("transform/position").map(|p| p.value.clone()).unwrap_or(KV::Scalar(0.0)));
            if !keys(&l, "transform/position").is_empty() {
                assert_eq!(xy(value_at(&l, "transform/position", end - d)), rest, "{what}");
                assert_ne!(xy(value_at(&l, "transform/position", end)), rest, "{what}");
            }
            assert!(animator(&l, anim::PAGE_IN).is_none(), "{what}");
            let g = animator(&l, anim::PAGE_OUT);
            let animated =
                matches!(kind, PageKind::BlurIn | PageKind::Wipe | PageKind::TrackingIn | PageKind::Typewriter | PageKind::Build | PageKind::WordsOut);
            assert_eq!(g.is_some(), animated, "{what}");
            if let Some(g) = g
                && matches!(kind, PageKind::Build | PageKind::WordsOut)
            {
                assert_eq!(sel_at(&g, "end", end - d), 0.0, "{what}");
                assert!((sel_at(&g, "end", end - Tick(d.0 / 2)) - 2.0).abs() < 0.01, "{what}: half the words gone");
                assert_eq!(sel_at(&g, "end", end), 4.0, "{what}");
            }
        }
    }
}

/// `captions.setAnimation` with the old params (`preset`, `inFrames`, `outFrames`) gives the keys
/// it gave before In / Out: Slide Up rises 4 % with its first key eased, then fades out; Pop
/// scales 90 → 103 → 100 % with no fade in.
#[test]
fn old_animation_params_render_as_before() {
    let mut s = story("long", false);
    set_anim(&mut s, json!({"preset": "slideUp", "inFrames": 6, "outFrames": 4}));
    let a = track0(&s).track_theme().animation.clone();
    assert_eq!(a.page_in, PageAnim { kind: PageKind::SlideUp, frames: 6, ease: Ease::In });
    assert_eq!(a.page_out, PageAnim { kind: PageKind::Fade, frames: 4, ease: Ease::Linear });
    let l = first(&s);
    let (d_in, d_out, end) = (fit(&l, 6), fit(&l, 4), dur(&l));
    let pos = keys(&l, "transform/position");
    let rest = l.props.prop("transform/position").map(|p| p.value.clone()).unwrap();
    let KV::Vec3(r) = rest else { panic!("a 3D position") };
    assert_eq!(pos.len(), 2);
    assert_eq!((pos[0].time, pos[1].time), (Tick::ZERO, d_in));
    assert_eq!(pos[0].value, KV::Vec3([r[0], r[1] + 1080.0 * 0.04, r[2]]));
    assert_eq!(pos[1].value, rest);
    assert_eq!((pos[0].out_interp, pos[1].in_interp), (Interp::Bezier, Interp::Linear));
    assert!(pos[0].out_ease.is_empty() && pos[1].in_ease.is_empty());
    let op: Vec<(Tick, KV)> = keys(&l, "transform/opacity").into_iter().map(|k| (k.time, k.value)).collect();
    assert_eq!(op, vec![(Tick::ZERO, KV::Scalar(0.0)), (d_in, KV::Scalar(100.0)), (end - d_out, KV::Scalar(100.0)), (end, KV::Scalar(0.0))]);
    assert!(keys(&l, "transform/opacity").iter().all(|k| k.in_interp == Interp::Linear && k.out_interp == Interp::Linear));
    // Pop.
    set_anim(&mut s, json!({"preset": "pop", "inFrames": 5, "popAmount": 3}));
    let l = first(&s);
    let d = fit(&l, 5);
    let sc: Vec<(Tick, KV)> = keys(&l, "transform/scale").into_iter().map(|k| (k.time, k.value)).collect();
    assert_eq!(
        sc,
        vec![(Tick::ZERO, KV::Vec3([90.0, 90.0, 100.0])), (Tick(d.0 * 3 / 5), KV::Vec3([103.0, 103.0, 100.0])), (d, KV::Vec3([100.0, 100.0, 100.0]))]
    );
    assert_eq!(keys(&l, "transform/opacity").first().map(|k| k.time), Some(dur(&l) - fit(&l, 4)), "no fade in");
    assert!(keys(&l, "transform/position").is_empty());
    // A newer In kind keeps its kind through an old frames edit; a preset sets both again.
    set_anim(&mut s, json!({"pageIn": {"kind": "dropIn", "ease": "back"}}));
    set_anim(&mut s, json!({"inFrames": 9}));
    assert_eq!(track0(&s).track_theme().animation.page_in, PageAnim { kind: PageKind::DropIn, frames: 9, ease: Ease::Back });
    set_anim(&mut s, json!({"preset": "fade"}));
    let a = track0(&s).track_theme().animation.clone();
    assert_eq!((a.page_in.kind, a.page_out.kind), (PageKind::Fade, PageKind::Fade));
}

#[test]
fn bad_animation_params_are_refused() {
    let mut s = story("long", false);
    for p in [
        json!({"pageIn": {"kind": "wordsOut"}}),
        json!({"pageIn": {"kind": "spin"}}),
        json!({"pageOut": {"frames": 99}}),
        json!({"pageOut": {"ease": "elastic"}}),
        json!({"pageIn": "fade"}),
        json!({"past": {"kind": "glow"}}),
        json!({"idle": {"kind": "float", "speed": 50}}),
    ] {
        assert!(s.execute("captions.setAnimation", p.clone()).is_err(), "{p}");
    }
    // One undo step for a combined edit.
    let before = track0(&s);
    set_anim(&mut s, json!({"pageIn": {"kind": "wipe"}, "past": {"kind": "dim"}, "idle": {"kind": "pulse"}}));
    assert_ne!(track0(&s), before);
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(track0(&s), before);
}

/// A caption moved by hand keeps its position (no slide keys, only the fade); a caption moved
/// in time gets its keys from its own (moved) start and end.
#[test]
fn overrides_are_respected() {
    let mut s = story("long", false);
    let cid = s.active_comp_id().unwrap();
    let id = first(&s).id;
    s.edit("Place", None, |p, st| {
        st.captions_quiet = true;
        let l = effectcraft_engine::test_support::layer_mut(p, cid, id)?;
        if let Some(m) = l.caption.as_mut() {
            m.overrides.insert(Field::Position);
        }
        if let Some(pp) = l.props.prop_mut("transform/position") {
            pp.keys.clear();
            pp.value = KV::Vec3([100.0, 200.0, 0.0]);
        }
        Ok(())
    })
    .unwrap();
    set_anim(&mut s, json!({"pageIn": {"kind": "slideLeft", "frames": 6}, "pageOut": {"kind": "slideRight", "frames": 6}}));
    let l = caption_layers(&s).into_iter().find(|l| l.id == id).unwrap();
    assert!(keys(&l, "transform/position").is_empty(), "a moved caption gets no slide keys");
    assert_eq!(l.props.prop("transform/position").map(|p| p.value.clone()), Some(KV::Vec3([100.0, 200.0, 0.0])));
    assert_eq!(keys(&l, "transform/opacity").len(), 4, "only the fades");
    // Moved half a second later by hand: the fades are at its new ends.
    let second = caption_layers(&s)[1].id;
    s.edit("Drag", None, |p, _| {
        let l = effectcraft_engine::test_support::layer_mut(p, cid, second)?;
        let d = Tick::from_seconds_f64(0.5);
        l.start_time += d;
        l.in_point += d;
        l.out_point += d;
        Ok(())
    })
    .unwrap();
    let l = caption_layers(&s).into_iter().find(|l| l.id == second).unwrap();
    assert!(l.caption.as_ref().unwrap().overrides.contains(&Field::Timing));
    let op = keys(&l, "transform/opacity");
    assert_eq!(op.last().map(|k| k.time), Some(dur(&l)), "the fade out ends at the moved caption's end");
    assert_eq!(op.first().map(|k| k.time), Some(Tick::ZERO));
}

/// Words already spoken take the past look: while the third word is spoken, the first two are
/// past and the rest aren't. Single word mode has none.
#[test]
fn past_words_follow_the_spoken_word() {
    for sequence in [false, true] {
        let mut s = story("long", sequence);
        set_anim(&mut s, json!({"past": {"kind": "dim", "amount": 40}}));
        let l = first(&s);
        let g = animator(&l, anim::PAST).expect("the past-words animator");
        let at = |c: f64| Tick::from_seconds_f64(c) - l.in_point;
        assert_eq!(sel_at(&g, "start", at(0.85)), 0.0);
        assert_eq!(sel_at(&g, "end", at(0.3)), 0.0, "nothing past during the first word");
        assert_eq!(sel_at(&g, "end", at(0.85)), 2.0, "words 1-2 past while the third is spoken");
        assert_eq!(sel_at(&g, "end", at(1.2)), 3.0);
        assert_eq!(scalar(anim_prop_at(&g, "opacity", Tick::ZERO)), 40.0);
        // Over a few frames: half-way through the turn.
        set_anim(&mut s, json!({"past": {"kind": "shrink", "amount": 80, "frames": 4}}));
        let g = animator(&first(&s), anim::PAST).unwrap();
        assert_eq!(anim_prop_at(&g, "scale", Tick::ZERO), KV::Vec3([80.0, 80.0, 100.0]));
        let t2 = Tick::from_seconds_f64(0.8) - l.in_point;
        assert!(sel_at(&g, "end", t2 + Tick(one().0 * 2)) > 1.0 && sel_at(&g, "end", t2 + Tick(one().0 * 2)) < 2.0);
        // Keep removes it.
        set_anim(&mut s, json!({"past": {"kind": "keep"}}));
        assert!(animator(&first(&s), anim::PAST).is_none());
    }
    let mut s = story("single", false);
    set_anim(&mut s, json!({"past": {"kind": "colour", "colour": "#808080"}}));
    assert!(caption_layers(&s).iter().all(|l| animator(l, anim::PAST).is_none()), "single word: no past words");
}

/// The idle loop's seed comes from the caption's key: the same after a forced re-render.
#[test]
fn idle_seed_is_stable_across_syncs() {
    let mut s = story("long", false);
    set_anim(&mut s, json!({"idle": {"kind": "float", "amount": 6, "speed": 1.5}}));
    let seed = |s: &Session| -> Vec<KV> {
        caption_layers(s).iter().filter_map(|l| animator(l, anim::IDLE)).filter_map(|g| selector(&g, 1).prop("randomSeed").map(|p| p.value.clone())).collect()
    };
    let before = seed(&s);
    assert_eq!(before.len(), caption_layers(&s).len());
    let l = first(&s);
    let key = serde_json::to_string(&l.caption.as_ref().unwrap().key).unwrap();
    assert_eq!(before[0], KV::Scalar(anim::seed_of(&key) as f64));
    assert_fixed_point(&s, "idle");
    s.execute("captions.resegment", json!({"mode": "short"})).unwrap();
    s.execute("captions.resegment", json!({"mode": "long"})).unwrap();
    set_anim(&mut s, json!({"idle": {"kind": "float", "amount": 6, "speed": 1.5}}));
    assert_eq!(seed(&s), before, "the same captions, the same seeds");
    // Off by default.
    let s = story("short", false);
    assert!(caption_layers(&s).iter().all(|l| animator(l, anim::IDLE).is_none()));
}

/// A forced re-render of every caption changes nothing (the P8a fixed point).
fn assert_fixed_point(s: &Session, what: &str) {
    let cid = s.active_comp_id().unwrap();
    let mut p = (*s.project).clone();
    let mut before = (*s.project).clone();
    before.items.remove(&cid);
    let changed = effectcraft_captions::sync::sync_comp(&before, &mut p, cid, effectcraft_captions::sync::SyncOpts { quiet: true, this_scope: false });
    assert!(!changed, "{what}: a second render changed the captions");
    assert!(p.same_content(&s.project), "{what}");
}

/// `rendering_captions_again_changes_nothing` with every kind In and Out, past words and the idle
/// loop, in a classic comp and in a sequence.
#[test]
fn rendering_again_changes_nothing_with_every_kind() {
    for sequence in [false, true] {
        let mut s = story("short", sequence);
        set_anim(&mut s, json!({"past": {"kind": "fade", "frames": 3}, "idle": {"kind": "wiggle"}}));
        for kind in PageKind::ALL {
            let out = if kind == PageKind::WordsOut { "wordsOut" } else { kind.id() };
            let inn = if kind == PageKind::WordsOut { "build" } else { kind.id() };
            for ease in Ease::ALL {
                set_anim(&mut s, json!({"pageIn": {"kind": inn, "frames": 5, "ease": ease.id()}, "pageOut": {"kind": out, "frames": 4, "ease": ease.id()}}));
                assert_fixed_point(&s, &format!("{} / {} ({})", inn, out, ease.id()));
            }
        }
    }
}

/// Animation is paint, not layout: In / Out, past words and idle edits page nothing again (the
/// page cache's key is the theme's layout hash).
#[test]
fn animation_edits_keep_pages() {
    let mut s = story("long", true);
    let (h0, m0) = effectcraft_captions::sync::page_cache_thread_stats();
    set_anim(&mut s, json!({"pageIn": {"kind": "typewriter", "frames": 12}, "pageOut": {"kind": "wordsOut"}}));
    set_anim(&mut s, json!({"past": {"kind": "dim"}, "idle": {"kind": "pulse", "amount": 3}}));
    let (h1, m1) = effectcraft_captions::sync::page_cache_thread_stats();
    assert_eq!(m1, m0, "no run was paged again");
    assert!(h1 > h0, "the runs were looked up");
}

// ---------------------------------------------------------------- words and characters

/// `words` captioned in `mode` (as [`story`], with another transcript).
fn story_of(words: &[(&str, f64, f64)], mode: &str, sequence: bool) -> Session {
    let mut s = Session { footage: Arc::new(Silent), importer: Some(Arc::new(Media)), ..Default::default() };
    if sequence {
        s.execute("project.setup", json!({"name": "Story", "width": 1920, "height": 1080, "frameRate": 30, "duration": 20})).unwrap();
    } else {
        s.execute("comp.new", json!({"name": "Main", "width": 1920, "height": 1080, "duration": 20, "frameRate": 30})).unwrap();
    }
    let item = s.execute("file.import", json!({"paths": ["/m/words.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    let w: Vec<Value> = words.iter().map(|(w, a, b)| json!({"text": w, "start": a, "end": b})).collect();
    s.execute("captions.setTranscript", json!({"item": item, "words": w, "covered": [[0, 12]]})).unwrap();
    if sequence {
        s.execute("clip.add", json!({"item": item, "lane": 0, "time": 0})).unwrap();
    } else {
        s.execute("layer.addItem", json!({"item": item})).unwrap();
    }
    s.execute("captions.addTrack", json!({"mode": mode})).unwrap();
    s
}

/// A caption layer's laid-out, animated text at comp time `t` (seconds).
fn geom_at(s: &Session, l: &Layer, t: f64) -> effectcraft_render::text::TextGeom {
    let cid = s.active_comp_id().unwrap();
    let comp = s.project.comp(cid).unwrap();
    let ctx = effectcraft_render::EvalCtx::new(&s.project, cid, comp, Tick::from_seconds_f64(t));
    effectcraft_render::text::text_geom(&ctx, l).expect("a text layer")
}

/// The glyphs of word `w` (logical order) of a caption's text, and the others (spaces left out).
fn split_word(g: effectcraft_render::text::TextGeom, w: usize) -> (Vec<effectcraft_render::text::PlacedGlyph>, Vec<effectcraft_render::text::PlacedGlyph>) {
    let spans = anim::char_spans(&g.doc.text);
    let sp = spans.get(w).cloned().expect("the word");
    let chars: Vec<char> = g.doc.text.chars().collect();
    let space = |ci: usize| chars.get(ci).is_none_or(|c| c.is_whitespace());
    g.glyphs.into_iter().filter(|x| !space(x.char_index)).partition(|x| x.char_index >= sp.at && x.char_index < sp.at + sp.len())
}

/// Every Word In kind builds its animators (Pop / Scale bounce also the pop window; Single
/// word: per key, Pop as the layer's scale keys), the same in a classic comp and a sequence, and
/// renders the same twice.
#[test]
fn every_word_in_kind_builds_its_animators_in_a_comp_and_a_sequence() {
    for mode in ["long", "single"] {
        let mut starts: Vec<Vec<Vec<Keyframe>>> = vec![vec![], vec![]];
        for (v, sequence) in [false, true].into_iter().enumerate() {
            let mut s = story(mode, sequence);
            for kind in WordKind::ALL {
                let what = format!("{} {mode} ({})", kind.id(), if sequence { "sequence" } else { "comp" });
                set_anim(&mut s, json!({"wordIn": {"kind": kind.id(), "frames": 4, "ease": "linear"}}));
                assert_eq!(track0(&s).track_theme().animation.word_in.map(|w| w.kind), Some(kind), "{what}");
                let single = mode == "single";
                for l in caption_layers(&s) {
                    let word_in = animator(&l, anim::WORD_IN);
                    let expect = kind != WordKind::None && !(single && kind == WordKind::Pop);
                    assert_eq!(word_in.is_some(), expect, "{what}: Caption Word In");
                    let pops = matches!(kind, WordKind::Pop | WordKind::ScaleBounce) && !single;
                    assert_eq!(animator(&l, anim::WORD_POP).is_some(), pops, "{what}: Caption Word Pop");
                    if single && kind == WordKind::Pop {
                        assert!(!keys(&l, "transform/scale").is_empty(), "{what}: the word pop's scale keys");
                    }
                    if let Some(g) = word_in.filter(|_| !single) {
                        starts[v].push(selector(&g, 0).prop("start").map(|p| p.keys.clone()).unwrap_or_default());
                    }
                }
                assert_fixed_point(&s, &what);
            }
        }
        assert_eq!(starts[0], starts[1], "{mode}: a classic comp and a sequence key the words alike");
    }
}

/// A Fade word comes in as it is spoken: before its start not drawn, `frames` later drawn
/// (rendered: the glyphs' opacity); `future: dimmed` draws words to come at the future opacity.
#[test]
fn word_in_fade_reveals_each_word_as_spoken() {
    let mut s = story("long", false);
    set_anim(&mut s, json!({"wordIn": {"kind": "fade", "frames": 2}}));
    let l = first(&s);
    // "Welcome to the show.": "to" is spoken at 0.65 s, "the" at 0.8 s.
    let (to, rest) = split_word(geom_at(&s, &l, 0.6), 1);
    assert!(to.iter().all(|g| g.xf.opacity < 1.0), "not drawn before it is spoken");
    assert!(!rest.is_empty());
    let (to, _) = split_word(geom_at(&s, &l, 0.78), 1);
    assert!(to.iter().all(|g| g.xf.opacity > 99.0), "drawn once in");
    let (the, _) = split_word(geom_at(&s, &l, 0.78), 2);
    assert!(the.iter().all(|g| g.xf.opacity < 1.0), "the next word still to come");
    s.execute("captions.setStyle", json!({"futureAlpha": 0.4})).unwrap();
    set_anim(&mut s, json!({"wordIn": {"future": "dimmed"}}));
    let (the, _) = split_word(geom_at(&s, &first(&s), 0.78), 2);
    assert!(the.iter().all(|g| (g.xf.opacity - 40.0).abs() < 1.0), "dimmed: {:?}", the.iter().map(|g| g.xf.opacity).collect::<Vec<_>>());
    // Back to none: no animator.
    set_anim(&mut s, json!({"wordIn": null}));
    assert!(caption_layers(&s).iter().all(|l| animator(l, anim::WORD_IN).is_none()));
}

/// C-32b: right-to-left captions reveal in reading order: the first spoken word (rightmost on
/// screen) comes in first, the words being addressed in logical order.
#[test]
fn rtl_word_in_reveals_in_reading_order() {
    let hebrew: &[(&str, f64, f64)] =
        &[("\u{5e9}\u{5dc}\u{5d5}\u{5dd}", 0.2, 0.6), ("\u{5dc}\u{5db}\u{5dd}", 0.8, 1.2), ("\u{5d7}\u{5d1}\u{5e8}\u{5d9}\u{5dd}", 1.4, 1.9)];
    let arabic: &[(&str, f64, f64)] =
        &[("\u{645}\u{631}\u{62d}\u{628}\u{627}", 0.2, 0.6), ("\u{628}\u{643}\u{645}", 0.8, 1.2), ("\u{62c}\u{645}\u{64a}\u{639}\u{627}", 1.4, 1.9)];
    for (name, words) in [("hebrew", hebrew), ("arabic", arabic)] {
        let mut s = story_of(words, "long", false);
        set_anim(&mut s, json!({"wordIn": {"kind": "fade", "frames": 2}}));
        let l = first(&s);
        let g = geom_at(&s, &l, 0.5);
        let (shown, hidden) = split_word(g, 0);
        assert!(!shown.is_empty() && !hidden.is_empty(), "{name}");
        assert!(shown.iter().all(|x| x.xf.opacity > 99.0), "{name}: the first spoken word is in");
        assert!(hidden.iter().all(|x| x.xf.opacity < 1.0), "{name}: the others are still to come");
        let left_of_shown = shown.iter().map(|x| x.rest[0]).fold(f64::INFINITY, f64::min);
        let right_of_hidden = hidden.iter().map(|x| x.rest[0]).fold(f64::NEG_INFINITY, f64::max);
        assert!(left_of_shown > right_of_hidden, "{name}: the first word is the rightmost ({left_of_shown} vs {right_of_hidden})");
    }
}

/// An active-word Glow: at a frame inside word 3 only word 3's glyphs carry the glow's stroke.
#[test]
fn active_glow_lights_only_the_spoken_word() {
    let mut s = story("long", false);
    set_anim(&mut s, json!({"active": {"kind": "glow"}}));
    assert_eq!(track0(&s).track_theme().active.kind, ActiveKind::Glow);
    let l = first(&s);
    assert!(animator(&l, anim::ACTIVE).is_some());
    // "the" is spoken from 0.8 s to 0.9 s.
    let (the, others) = split_word(geom_at(&s, &l, 0.85), 2);
    let base = others.iter().map(|g| g.stroke_width).fold(0.0, f64::max);
    assert!(!the.is_empty() && the.iter().all(|g| g.stroke_width > base + 1.0), "{base} {:?}", the.iter().map(|g| g.stroke_width).collect::<Vec<_>>());
    // One look plus one motion.
    set_anim(&mut s, json!({"active": {"kind": "colour", "motion": "shake"}}));
    let l = first(&s);
    assert!(animator(&l, anim::ACTIVE).is_some() && animator(&l, anim::ACTIVE_MOTION).is_some());
    assert_eq!(l.props.prop("text/moreOptions/anchorGrouping").map(|p| p.value.clone()), Some(KV::Enum(1)), "turns about the word");
    set_anim(&mut s, json!({"active": {"motion": null}}));
    assert!(animator(&first(&s), anim::ACTIVE_MOTION).is_none());
}

/// The active word's wiggle is seeded by the caption's key: the same after a re-sync.
#[test]
fn active_motion_seed_is_stable_across_a_resync() {
    let mut s = story("long", false);
    set_anim(&mut s, json!({"active": {"kind": "bounce"}}));
    let seed = |s: &Session| -> Vec<KV> {
        caption_layers(s)
            .iter()
            .filter_map(|l| animator(l, anim::ACTIVE_MOTION))
            .filter_map(|g| selector(&g, 1).prop("randomSeed").map(|p| p.value.clone()))
            .collect()
    };
    let before = seed(&s);
    assert_eq!(before.len(), caption_layers(&s).len());
    let key = serde_json::to_string(&first(&s).caption.as_ref().unwrap().key).unwrap();
    assert_eq!(before[0], KV::Scalar(anim::seed_of(&key) as f64));
    assert_fixed_point(&s, "bounce");
    s.execute("captions.resegment", json!({"mode": "short"})).unwrap();
    s.execute("captions.resegment", json!({"mode": "long"})).unwrap();
    set_anim(&mut s, json!({"active": {"kind": "bounce"}}));
    assert_eq!(seed(&s), before, "the same captions, the same seeds");
}

/// With a character typewriter, the characters of word 2 appear between word 2's start and
/// word 3's start (rendered).
#[test]
fn character_animation_appears_inside_each_word() {
    let mut s = story("long", false);
    set_anim(&mut s, json!({"character": {"kind": "typewriter", "frames": 2}}));
    let l = first(&s);
    assert!(animator(&l, anim::CHARACTERS).is_some());
    // "Welcome to the show.": "to" from 0.65 s, "the" from 0.8 s.
    let (to, _) = split_word(geom_at(&s, &l, 0.6), 1);
    assert!(!to.is_empty() && to.iter().all(|g| g.xf.opacity < 1.0), "not before word 2 starts");
    let (to, _) = split_word(geom_at(&s, &l, 0.78), 1);
    assert!(to.iter().all(|g| g.xf.opacity > 99.0), "all in before word 3 starts");
    let (the, _) = split_word(geom_at(&s, &l, 0.78), 2);
    assert!(the.iter().all(|g| g.xf.opacity < 1.0), "word 3 not yet");
    for kind in ["scrambleIn", "drop", "none"] {
        set_anim(&mut s, json!({"character": {"kind": kind}}));
        assert_eq!(animator(&first(&s), anim::CHARACTERS).is_some(), kind != "none", "{kind}");
    }
}

/// Item 7: every word, active and character kind renders the same twice, in a classic comp and
/// a sequence, Short and Single word.
#[test]
fn rendering_again_changes_nothing_with_every_word_kind() {
    for sequence in [false, true] {
        for mode in ["short", "single"] {
            let mut s = story(mode, sequence);
            for (i, kind) in WordKind::ALL.into_iter().enumerate() {
                let ch = CharKind::ALL[i % CharKind::ALL.len()];
                let active = ActiveKind::ALL[i % ActiveKind::ALL.len()];
                let motion = if i % 2 == 0 { "bounce" } else { "none" };
                set_anim(
                    &mut s,
                    json!({"wordIn": {"kind": kind.id(), "frames": 3, "future": if i % 2 == 0 { "hidden" } else { "dimmed" }}, "character": {"kind": ch.id()}, "active": {"kind": active.id(), "motion": motion}}),
                );
                assert_fixed_point(&s, &format!("{} / {} / {} {mode} ({sequence})", kind.id(), ch.id(), active.id()));
            }
        }
    }
}

/// Word, character and active-word edits are paint, not layout: no run is paged again.
#[test]
fn word_animation_edits_keep_pages() {
    let mut s = story("long", true);
    let (h0, m0) = effectcraft_captions::sync::page_cache_thread_stats();
    set_anim(&mut s, json!({"wordIn": {"kind": "pop", "frames": 4}, "character": {"kind": "drop"}}));
    set_anim(&mut s, json!({"active": {"kind": "glow", "motion": "shake"}}));
    let (h1, m1) = effectcraft_captions::sync::page_cache_thread_stats();
    assert_eq!(m1, m0, "no run was paged again");
    assert!(h1 > h0, "the runs were looked up");
}

/// Bad word, character and active params are refused; a combined edit is one undo step; a new
/// kind takes its own amount.
#[test]
fn bad_word_params_are_refused() {
    let mut s = story("long", false);
    for p in [
        json!({"wordIn": {"kind": "spin"}}),
        json!({"wordIn": {"frames": 99}}),
        json!({"wordIn": {"amount": 500}}),
        json!({"wordIn": {"future": "faded"}}),
        json!({"wordIn": "pop"}),
        json!({"character": {"kind": "wave"}}),
        json!({"character": {"frames": 0}}),
        json!({"active": {"kind": "sparkle"}}),
        json!({"active": {"motion": "spin"}}),
    ] {
        assert!(s.execute("captions.setAnimation", p.clone()).is_err(), "{p}");
    }
    let before = track0(&s);
    set_anim(&mut s, json!({"wordIn": {"kind": "rise"}, "character": {"kind": "typewriter"}, "active": {"kind": "glow"}}));
    let w = track0(&s).track_theme().animation.word_in.unwrap();
    assert_eq!((w.kind, w.amount), (WordKind::Rise, WordKind::Rise.default_amount()));
    assert_ne!(track0(&s), before);
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(track0(&s), before);
}

// ---------------------------------------------------------------- page transitions

use effectcraft_project::caption_theme::{Transition, TransitionKind};
use effectcraft_project::{LayerId, Project};

fn set_transition(s: &mut Session, kind: &str, frames: u32) {
    set_anim(s, json!({"transition": {"kind": kind, "frames": frames, "ease": "linear"}}));
}

/// `n` frames.
fn frames(n: i64) -> Tick {
    Tick(one().0 * n)
}

/// How many caption layers are on screen at `t`.
fn on_screen(s: &Session, t: Tick) -> usize {
    caption_layers(s).iter().filter(|l| l.in_point <= t && t < l.out_point).count()
}

fn rest_of(l: &Layer) -> [f64; 2] {
    xy(l.props.prop("transform/position").map(|p| p.value.clone()).unwrap_or(KV::Scalar(0.0)))
}

fn near(a: f64, b: f64) -> bool {
    (a - b).abs() < 0.01
}

/// The placement row a caption sits on: its rest x and its block's bottom edge (comp space). A row
/// is placed by the block's bottom (`place::position`), so two pages on one row share it even when
/// one has descenders and the other hasn't (their positions, the blocks' centres, differ then).
fn row_of(l: &Layer) -> [f64; 2] {
    let [x, y] = rest_of(l);
    let anchor = xy(l.props.prop("transform/anchor").map(|p| p.value.clone()).unwrap_or(KV::Scalar(0.0)));
    let doc = l.props.prop("text/sourceText").map(|p| p.keys.first().map_or(&p.value, |k| &k.value)).and_then(|v| match v {
        KV::Text(d) => Some(d.as_ref().clone()),
        _ => None,
    });
    let bottom = doc.map_or(f64::NAN, |d| effectcraft_text::layout_doc(&d).bounds[3]);
    [x, ((y - anchor[1] + bottom) * 100.0).round() / 100.0]
}

fn times(s: &Session) -> Vec<(Tick, Tick)> {
    caption_layers(s).iter().map(|l| (l.in_point, l.out_point)).collect()
}

/// Each kind pairs the pages: the old page ends 6 frames after the new one starts, both are on
/// screen for exactly that long and one outside it, the outgoing page's Out and the incoming
/// page's In are the kind's keys (opacity, position, scale or blur values at the overlap's start,
/// middle and end), and the ends that aren't part of a transition keep the page animation. In a
/// classic comp and in a sequence.
#[test]
fn every_transition_kind_pairs_the_pages() {
    for sequence in [false, true] {
        let mut s = story("long", sequence);
        let before = caption_layers(&s);
        assert_eq!(before.len(), 3);
        for k in 0..2 {
            assert!(before[k].out_point <= before[k + 1].in_point, "pages never overlap with a cut");
        }
        for kind in TransitionKind::ALL.into_iter().filter(|k| *k != TransitionKind::Cut) {
            let what = format!("{} ({})", kind.id(), if sequence { "sequence" } else { "comp" });
            set_transition(&mut s, kind.id(), 6);
            let ls = caption_layers(&s);
            assert_eq!(ls.len(), 3, "{what}");
            let f6 = frames(6);
            for k in 0..2 {
                assert_eq!(ls[k].out_point - ls[k + 1].in_point, f6, "{what}: page {k} ends 6 frames after the next starts");
                assert_eq!(ls[k].in_point, before[k].in_point, "{what}: starts don't move");
            }
            assert_eq!(ls[2].in_point, before[2].in_point);
            assert_eq!(ls[2].out_point, before[2].out_point, "{what}: the last page ends as before");
            let (l0, l1) = (&ls[0], &ls[1]);
            // Both visible during the overlap, one outside it.
            assert_eq!(on_screen(&s, l1.in_point), 2, "{what}: overlap start");
            assert_eq!(on_screen(&s, l1.in_point + frames(3)), 2, "{what}: overlap middle");
            assert_eq!(on_screen(&s, l0.out_point - one()), 2, "{what}: overlap end");
            assert_eq!(on_screen(&s, l0.out_point), 1, "{what}: only the new page after it");
            assert_eq!(on_screen(&s, l1.in_point - one()), 1, "{what}: only the old page before it");
            // Opacity: the old page fades out, the new fades in (all but Flow, whose words fade).
            let fades = kind != TransitionKind::Flow;
            let (d0, d1) = (dur(l0), dur(l1));
            let _ = d1;
            if sequence {
                assert_eq!(l0.clip.as_ref().and_then(|c| c.fade_out).map(|f| f.len), fades.then_some(f6), "{what}: the old page's fade out");
                assert_eq!(l1.clip.as_ref().and_then(|c| c.fade_in).map(|f| f.len), fades.then_some(f6), "{what}: the new page's fade in");
                assert_eq!(l1.clip.as_ref().and_then(|c| c.fade_out).map(|f| f.len), fades.then_some(f6), "{what}: the middle page goes by a transition too");
                assert_eq!(l0.clip.as_ref().and_then(|c| c.fade_in).map(|f| f.len), Some(fit(l0, 3)), "{what}: the first page keeps the page In");
                assert_eq!(ls[2].clip.as_ref().and_then(|c| c.fade_out).map(|f| f.len), Some(fit(&ls[2], 3)), "{what}: the last page keeps the page Out");
            } else if fades {
                for (t, v) in [(d0 - f6, 100.0), (d0 - frames(3), 50.0), (d0, 0.0)] {
                    assert!(near(scalar(value_at(l0, "transform/opacity", t)), v), "{what}: old page opacity at {t:?}");
                }
                for (t, v) in [(Tick::ZERO, 0.0), (frames(3), 50.0), (f6, 100.0)] {
                    assert!(near(scalar(value_at(l1, "transform/opacity", t)), v), "{what}: new page opacity at {t:?}");
                }
                assert!(near(scalar(value_at(l0, "transform/opacity", Tick::ZERO)), 0.0), "{what}: the first page fades in as the theme says");
            }
            // Motion, at the start, middle and end of the overlap.
            let (r0, r1) = (rest_of(l0), rest_of(l1));
            let pos = |l: &Layer, t: Tick| xy(value_at(l, "transform/position", t));
            match kind {
                TransitionKind::Crossfade | TransitionKind::ScaleThrough | TransitionKind::BlurThrough | TransitionKind::Flow => {
                    assert!(keys(l0, "transform/position").is_empty() && keys(l1, "transform/position").is_empty(), "{what}: no position keys");
                }
                TransitionKind::PushUp => {
                    for (t, dy) in [(Tick::ZERO, 64.8), (frames(3), 32.4), (f6, 0.0)] {
                        assert!(near(pos(l1, t)[1] - r1[1], dy), "{what}: new page rises in at {t:?}");
                    }
                    for (t, dy) in [(d0 - f6, 0.0), (d0 - frames(3), -32.4), (d0, -64.8)] {
                        assert!(near(pos(l0, t)[1] - r0[1], dy), "{what}: old page rises out at {t:?}");
                    }
                }
                TransitionKind::Slide => {
                    for (t, dx) in [(Tick::ZERO, 115.2), (frames(3), 57.6), (f6, 0.0)] {
                        assert!(near(pos(l1, t)[0] - r1[0], dx), "{what}: new page slides in from the right at {t:?}");
                    }
                    for (t, dx) in [(d0 - f6, 0.0), (d0 - frames(3), -57.6), (d0, -115.2)] {
                        assert!(near(pos(l0, t)[0] - r0[0], dx), "{what}: old page slides out to the left at {t:?}");
                    }
                }
                TransitionKind::Cut => {}
            }
            let scale = |l: &Layer, t: Tick| match value_at(l, "transform/scale", t) {
                KV::Vec3(v) => v[0],
                _ => f64::NAN,
            };
            if kind == TransitionKind::ScaleThrough {
                for (t, v) in [(Tick::ZERO, 70.0), (frames(3), 85.0), (f6, 100.0)] {
                    assert!(near(scale(l1, t), v), "{what}: new page grows into place at {t:?}");
                }
                for (t, v) in [(d0 - f6, 100.0), (d0 - frames(3), 120.0), (d0, 140.0)] {
                    assert!(near(scale(l0, t), v), "{what}: old page grows away at {t:?}");
                }
            } else {
                assert!(keys(l1, "transform/scale").is_empty(), "{what}: no scale keys");
            }
            // Animators: the pair's, on the right ends.
            let a_in = animator(l1, anim::PAGE_IN);
            let a_out = animator(l0, anim::PAGE_OUT);
            let animated = matches!(kind, TransitionKind::BlurThrough | TransitionKind::Flow);
            assert_eq!((a_in.is_some(), a_out.is_some()), (animated, animated), "{what}: animators");
            if kind == TransitionKind::BlurThrough {
                let (gi, go) = (a_in.clone().unwrap(), a_out.clone().unwrap());
                let b = |g: &PropGroup, t: Tick| xy(anim_prop_at(g, "blur", t))[0];
                assert!(b(&gi, Tick::ZERO) > 1.0 && near(b(&gi, f6), 0.0), "{what}: new page comes into focus");
                assert!(near(b(&go, d0 - f6), 0.0) && b(&go, d0) > 1.0, "{what}: old page blurs out");
                assert!(near(b(&gi, Tick::ZERO), b(&go, d0)), "{what}: the same blur both ways");
            }
            if kind == TransitionKind::Flow {
                let (gi, go) = (a_in.clone().unwrap(), a_out.clone().unwrap());
                let n = effectcraft_captions::sync::layer_text(l1).split_whitespace().count() as f64;
                assert_eq!((sel_at(&gi, "start", Tick::ZERO), sel_at(&gi, "start", f6)), (0.0, n), "{what}: the new words fly in one by one");
                let n0 = effectcraft_captions::sync::layer_text(l0).split_whitespace().count() as f64;
                assert_eq!((sel_at(&go, "end", d0 - f6), sel_at(&go, "end", d0)), (0.0, n0), "{what}: the old words fly out one by one");
            }
        }
        // Back to a cut: today's times.
        set_transition(&mut s, "cut", 6);
        assert_eq!(times(&s), before.iter().map(|l| (l.in_point, l.out_point)).collect::<Vec<_>>());
        assert!(animator(&caption_layers(&s)[1], anim::PAGE_IN).is_none());
    }
}

/// A theme that cuts keeps the times it always had: setting a transition and clearing it again
/// leaves the pages where they were, and a cut with other frames (or a transition of no frames)
/// overlaps nothing.
#[test]
fn cut_keeps_todays_times() {
    for sequence in [false, true] {
        let mut s = story("long", sequence);
        let before = times(&s);
        assert_eq!(track0(&s).track_theme().animation.transition, Transition::default());
        set_transition(&mut s, "cut", 12);
        assert_eq!(times(&s), before, "a cut overlaps nothing, whatever its frames");
        set_transition(&mut s, "crossfade", 6);
        assert_ne!(times(&s), before);
        set_transition(&mut s, "cut", 6);
        assert_eq!(times(&s), before);
        set_transition(&mut s, "pushUp", 0);
        assert_eq!(times(&s), before, "no frames, no overlap");
    }
}

/// Bad params are refused (and change nothing); a combined edit is one undo step; a kind or ease
/// change pages nothing again, a change of the length does (the pages overlap by it).
#[test]
fn bad_transition_params_are_refused_and_edits_page_as_they_should() {
    let mut s = story("long", true);
    let before = track0(&s);
    for p in [
        json!({"transition": {"kind": "wipe"}}),
        json!({"transition": {"frames": 99}}),
        json!({"transition": {"ease": "elastic"}}),
        json!({"transition": "crossfade"}),
    ] {
        assert!(s.execute("captions.setAnimation", p.clone()).is_err(), "{p}");
    }
    assert_eq!(track0(&s), before);
    set_anim(&mut s, json!({"transition": {"kind": "slide", "frames": 8}, "pageIn": {"kind": "pop"}}));
    let tr = track0(&s).track_theme().animation.transition;
    assert_eq!((tr.kind, tr.frames), (TransitionKind::Slide, 8));
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(track0(&s), before);
    set_transition(&mut s, "crossfade", 6);
    let (_, m0) = effectcraft_captions::sync::page_cache_thread_stats();
    set_anim(&mut s, json!({"transition": {"kind": "flow", "ease": "back"}}));
    let (_, m1) = effectcraft_captions::sync::page_cache_thread_stats();
    assert_eq!(m1, m0, "kind and ease don't page");
    set_anim(&mut s, json!({"transition": {"frames": 4}}));
    let (_, m2) = effectcraft_captions::sync::page_cache_thread_stats();
    assert!(m2 > m1, "the length makes pages overlap, so they are paged again");
    assert_eq!(track0(&s).track_theme().animation.transition.frames, 4);
}

/// A page and its successor in a transition keep one placement row (the new page appears where the
/// old one was); two speakers' overlapping captions still stack.
#[test]
fn transition_pages_share_a_row() {
    // One speaker: a Crossfade has no motion, so the static positions are the rows.
    let mut s = story("long", false);
    set_transition(&mut s, "crossfade", 6);
    let ls = caption_layers(&s);
    let r: Vec<[f64; 2]> = ls.iter().map(row_of).collect();
    assert_eq!(r.len(), 3);
    assert_eq!(r[0], r[1], "the new page takes the old page's place: {r:?}");
    assert_eq!(r[1], r[2]);
    assert_eq!(ls[0].out_point - ls[1].in_point, frames(6), "and they do overlap");

    // Two speakers (two clips with transcripts), the second talking over the first.
    let mut s = Session { footage: Arc::new(Silent), importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("comp.new", json!({"name": "Main", "width": 1920, "height": 1080, "duration": 20, "frameRate": 30})).unwrap();
    let talk = |a: &[(&str, f64, f64)]| a.iter().map(|(w, x, y)| json!({"text": w, "start": x, "end": y})).collect::<Vec<_>>();
    let first =
        [("Welcome", 0.2, 0.6), ("to", 0.65, 0.75), ("the", 0.8, 0.9), ("show.", 0.95, 1.4), ("Today", 1.8, 2.1), ("we", 2.15, 2.25), ("talk.", 2.3, 2.6)];
    let second = [("Hello", 0.5, 0.8), ("from", 0.85, 1.0), ("far", 1.05, 1.2), ("away.", 1.25, 1.6)];
    for (path, words) in [("/m/a.mp4", &first[..]), ("/m/b.mp4", &second[..])] {
        let item = s.execute("file.import", json!({"paths": [path]})).unwrap()["items"][0].as_u64().unwrap();
        s.execute("captions.setTranscript", json!({"item": item, "words": talk(words), "covered": [[0, 12]]})).unwrap();
        s.execute("layer.addItem", json!({"item": item})).unwrap();
    }
    s.execute("captions.addTrack", json!({"mode": "long"})).unwrap();
    let text_of = |s: &Session, start: &str| {
        caption_layers(s)
            .into_iter()
            .find(|l| effectcraft_captions::sync::layer_text(l).starts_with(start))
            .unwrap_or_else(|| panic!("no caption starting {start}"))
    };
    set_transition(&mut s, "crossfade", 6);
    let (a1, b1, a2) = (text_of(&s, "Welcome"), text_of(&s, "Hello"), text_of(&s, "Today"));
    assert!(a1.out_point > a2.in_point, "the first speaker's pages overlap");
    assert_ne!(row_of(&a1), row_of(&b1), "the other speaker's caption stacks over it");
    assert_eq!(row_of(&a1), row_of(&a2), "the first speaker's next page takes its place");
    assert!(b1.in_point < a1.out_point && b1.out_point > a1.in_point);
}

/// A sequence with a Push Up transition (the footage clip sits behind a filler clip on its lane):
/// the overlapping caption clips stay on the caption lane (the later one on its overflow row,
/// `transition_in` stays unset), Tidy Tracks leaves them there, and a ripple delete of the clip
/// before the footage moves the speech, re-syncs the captions and the pages still overlap by the
/// transition. (C-37e)
#[test]
fn caption_transitions_survive_tidy_and_ripple() {
    use effectcraft_project::edit_sequence::{BarKind, layout};
    let mut s = Session { footage: Arc::new(Silent), importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("project.setup", json!({"name": "Story", "width": 1920, "height": 1080, "frameRate": 30, "duration": 40})).unwrap();
    let story_item = s.execute("file.import", json!({"paths": ["/m/story.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    let filler_item = s.execute("file.import", json!({"paths": ["/m/filler.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    let w: Vec<Value> = TALK.iter().map(|(w, a, b)| json!({"text": w, "start": a, "end": b})).collect();
    s.execute("captions.setTranscript", json!({"item": story_item, "words": w, "covered": [[0, 12]]})).unwrap();
    let filler = s.execute("clip.add", json!({"item": filler_item, "lane": 0, "time": 0})).unwrap()["layer"].as_u64().unwrap();
    s.execute("clip.add", json!({"item": story_item, "lane": 0, "time": 12})).unwrap();
    s.execute("captions.addTrack", json!({"mode": "long"})).unwrap();
    set_transition(&mut s, "pushUp", 6);

    // The captions' state: three clips on the caption lane, overlapping by the transition, the
    // overlap on the lane's overflow row. Returns where the first starts.
    let check = |s: &Session, what: &str| -> Tick {
        let ls = caption_layers(s);
        assert_eq!(ls.len(), 3, "{what}");
        let comp = s.active_comp().unwrap();
        let lane = comp.edit.as_ref().unwrap().video_tracks.iter().position(|t| t.captions.is_some()).expect("a caption lane") as u16;
        for l in &ls {
            let c = l.clip.as_ref().expect("a clip");
            assert_eq!(c.video, Some(lane), "{what}: on the caption lane");
            assert!(c.transition_in.is_none(), "{what}: no clip transition");
        }
        for k in 0..2 {
            assert_eq!(ls[k].out_point - ls[k + 1].in_point, frames(6), "{what}: pages {k} and {} overlap by the transition", k + 1);
        }
        let lay = layout(&s.project, comp);
        let rows: Vec<u16> = ls.iter().map(|l| lay.bar(l.id, BarKind::Video).map_or(99, |b| b.row)).collect();
        assert_eq!(rows, [0, 1, 0], "{what}: the overlap takes the lane's overflow row");
        ls[0].in_point
    };
    let first = check(&s, "after generate");
    assert!(first >= Tick::from_seconds_f64(12.0), "the speech starts after the filler: {first:?}");

    // Edit > Tidy Tracks moves nothing off the caption lane.
    let layers_before = times(&s);
    s.execute("sequence.tidy", json!({})).unwrap();
    assert_eq!(times(&s), layers_before);
    check(&s, "after Tidy Tracks");

    // Ripple delete the filler: the speech moves 12 s earlier, the captions follow it.
    s.execute("clip.rippleDelete", json!({"layers": [filler]})).unwrap();
    let moved = check(&s, "after the ripple delete");
    assert_eq!(first - moved, Tick::from_seconds_f64(12.0), "the captions moved with the speech");
    // And undo brings the old overlap back.
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(check(&s, "after undo"), first);
}

/// The same words give the same caption layers in a classic comp and in a sequence: only the
/// clip (and the opacity, which is layer keys in one and clip fades in the other) differs, for
/// every kind of transition.
#[test]
fn layer_and_edit_view_match() {
    fn plain(v: Value) -> Value {
        match v {
            Value::Object(m) => Value::Object(m.into_iter().filter(|(k, _)| k != "uid").map(|(k, v)| (k, plain(v))).collect()),
            Value::Array(a) => Value::Array(a.into_iter().map(plain).collect()),
            other => other,
        }
    }
    fn view(l: &Layer) -> Value {
        let group = |p: &str| l.props.group(p).map(|g| serde_json::to_value(g).unwrap_or_default()).unwrap_or_default();
        let prop = |p: &str| l.props.prop(p).map(|g| serde_json::to_value(g).unwrap_or_default()).unwrap_or_default();
        plain(json!({
            "in": l.in_point, "out": l.out_point, "start": l.start_time, "name": l.name, "caption": l.caption,
            "text": prop("text/sourceText"), "position": prop("transform/position"), "scale": prop("transform/scale"),
            "animators": group("text/animators"), "styles": l.layer_styles().map(|g| serde_json::to_value(g).unwrap_or_default()),
        }))
    }
    let mut classic = story("long", false);
    let mut seq = story("long", true);
    for kind in TransitionKind::ALL {
        set_transition(&mut classic, kind.id(), 6);
        set_transition(&mut seq, kind.id(), 6);
        let (a, b) = (caption_layers(&classic), caption_layers(&seq));
        assert_eq!(a.len(), b.len(), "{}", kind.id());
        for (k, (x, y)) in a.iter().zip(&b).enumerate() {
            assert_eq!(view(x), view(y), "{}: caption {k} differs between the views", kind.id());
        }
    }
}

/// A forced re-render of every caption changes nothing with every kind of transition, in both views.
#[test]
fn rendering_again_changes_nothing_with_every_transition() {
    for sequence in [false, true] {
        let mut s = story("long", sequence);
        for kind in TransitionKind::ALL {
            for ease in Ease::ALL {
                set_anim(&mut s, json!({"transition": {"kind": kind.id(), "frames": 7, "ease": ease.id()}}));
                assert_fixed_point(&s, &format!("{} ({})", kind.id(), ease.id()));
            }
        }
    }
}

// ---- what the transitions look like

/// The comp rendered at a quarter size with only `keep` of the caption layers shown.
fn solo(s: &Session, keep: LayerId, t: Tick) -> Image {
    let cid = s.active_comp_id().unwrap();
    let mut p: Project = (*s.project).clone();
    if let Some(c) = p.comp_mut(cid) {
        for l in c.layers.iter_mut().filter(|l| l.caption.is_some() && l.id != keep) {
            l.switches.video = false;
        }
    }
    effectcraft_render::render_frame(&p, cid, t, 0.25)
}

/// How much of a frame the text covers.
#[derive(Clone, Copy, Debug)]
struct Cover {
    /// Summed brightness.
    sum: f64,
    /// Pixels over a faint threshold.
    area: usize,
    cx: f64,
    cy: f64,
    /// Sum of squares over the square of the sum: lower when blurred.
    sharp: f64,
}

fn cover(img: &Image) -> Cover {
    let (mut sum, mut sq, mut area, mut sx, mut sy) = (0.0, 0.0, 0usize, 0.0, 0.0);
    for (i, px) in img.data.iter().enumerate() {
        let b = f64::from(px[0] + px[1] + px[2]) / 3.0;
        if b > 0.0 {
            let (x, y) = ((i % img.width as usize) as f64, (i / img.width as usize) as f64);
            sum += b;
            sq += b * b;
            sx += b * x;
            sy += b * y;
        }
        if b > 0.02 {
            area += 1;
        }
    }
    let t = sum.max(1e-9);
    Cover { sum, area, cx: sx / t, cy: sy / t, sharp: sq / (t * t) }
}

/// Pixel coverage moves the way each transition says, at the 1st, 3rd and 5th frame of the
/// overlap (a classic comp, quarter size).
#[test]
fn transitions_move_the_pixels_as_they_say() {
    let mut s = story("long", false);
    for kind in TransitionKind::ALL.into_iter().filter(|k| *k != TransitionKind::Cut) {
        set_transition(&mut s, kind.id(), 6);
        let ls = caption_layers(&s);
        let (l0, l1) = (ls[0].clone(), ls[1].clone());
        let steps = [1, 3, 5].map(|k| l1.in_point + frames(k));
        let old = steps.map(|t| cover(&solo(&s, l0.id, t)));
        let new = steps.map(|t| cover(&solo(&s, l1.id, t)));
        let what = kind.id();
        assert!(old.iter().chain(&new).all(|c| c.sum > 0.0), "{what}: both pages are drawn through the overlap");
        match kind {
            TransitionKind::PushUp => {
                assert!(old[0].cy > old[1].cy && old[1].cy > old[2].cy, "{what}: the old text rises out: {old:?}");
                assert!(new[0].cy > new[1].cy && new[1].cy > new[2].cy, "{what}: the new text rises into place: {new:?}");
            }
            TransitionKind::Slide => {
                assert!(old[0].cx > old[1].cx && old[1].cx > old[2].cx, "{what}: the old text slides left: {old:?}");
                assert!(new[0].cx > new[1].cx && new[1].cx > new[2].cx, "{what}: the new text slides left into place: {new:?}");
            }
            TransitionKind::ScaleThrough => {
                assert!(old[0].area < old[1].area && old[1].area < old[2].area, "{what}: the old text grows: {old:?}");
                assert!(new[0].area < new[1].area && new[1].area < new[2].area, "{what}: the new text grows then settles: {new:?}");
                let after = cover(&solo(&s, l1.id, l1.in_point + frames(8)));
                assert!(new[2].area <= after.area + after.area / 8 + 1, "{what}: settled: {} vs {}", new[2].area, after.area);
            }
            TransitionKind::BlurThrough => {
                assert!(old[0].sharp > old[2].sharp, "{what}: the old text blurs out: {old:?}");
                assert!(new[0].sharp < new[2].sharp, "{what}: the new text comes into focus: {new:?}");
            }
            TransitionKind::Flow => {
                assert!(old[0].area > old[1].area && old[1].area > old[2].area, "{what}: the old words fly out one by one: {old:?}");
                assert!(new[0].area < new[1].area && new[1].area < new[2].area, "{what}: the new words fly in one by one: {new:?}");
            }
            TransitionKind::Crossfade => {
                // Each page's coverage over its full-opacity coverage: they add to one.
                let full0 = cover(&solo(&s, l0.id, l0.in_point + Tick(dur(&l0).0 / 2))).sum;
                let full1 = cover(&solo(&s, l1.id, l1.in_point + Tick(dur(&l1).0 / 2))).sum;
                for k in 0..3 {
                    let total = old[k].sum / full0 + new[k].sum / full1;
                    assert!((total - 1.0).abs() < 0.05, "{what}: summed alpha at step {k} is {total}");
                }
            }
            TransitionKind::Cut => {}
        }
    }
}

/// Two speakers' captions on screen at once (the second talks over the first), classic comp, Long.
fn two_speakers() -> Session {
    let mut s = Session { footage: Arc::new(Silent), importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("comp.new", json!({"name": "Main", "width": 1920, "height": 1080, "duration": 20, "frameRate": 30})).unwrap();
    let talk = |a: &[(&str, f64, f64)]| a.iter().map(|(w, x, y)| json!({"text": w, "start": x, "end": y})).collect::<Vec<_>>();
    let first = [("Welcome", 0.2, 0.6), ("to", 0.65, 0.75), ("the", 0.8, 0.9), ("show.", 0.95, 1.4)];
    // Letters without descenders, as the first's: both blocks are as tall.
    let second = [("Hello", 0.5, 0.8), ("from", 0.85, 1.0), ("that", 1.05, 1.2), ("home.", 1.25, 1.6)];
    for (path, words) in [("/m/a.mp4", &first[..]), ("/m/b.mp4", &second[..])] {
        let item = s.execute("file.import", json!({"paths": [path]})).unwrap()["items"][0].as_u64().unwrap();
        s.execute("captions.setTranscript", json!({"item": item, "words": talk(words), "covered": [[0, 12]]})).unwrap();
        s.execute("layer.addItem", json!({"item": item})).unwrap();
    }
    s.execute("captions.addTrack", json!({"mode": "long"})).unwrap();
    s
}

/// A caption's text block in comp space, vertically: (top, bottom).
fn text_span(l: &Layer) -> (f64, f64) {
    let [_, y] = rest_of(l);
    let anchor = xy(l.props.prop("transform/anchor").map(|p| p.value.clone()).unwrap_or(KV::Scalar(0.0)));
    let doc = l.props.prop("text/sourceText").and_then(|p| match &p.value {
        KV::Text(d) => Some(d.as_ref().clone()),
        _ => None,
    });
    let b = doc.map_or([f64::NAN; 4], |d| effectcraft_text::layout_doc(&d).bounds);
    (y - anchor[1] + b[1], y - anchor[1] + b[3])
}

/// Two captions stacked at the same time with a Block box keep their boxes apart
/// (the rows leave room for the padding above and below); without a box the rows are spaced as
/// before (text height plus 0.3 font sizes).
#[test]
fn stacked_captions_with_a_box_do_not_overlap() {
    let mut s = two_speakers();
    let pair = |s: &Session| {
        let mut v: Vec<Layer> = caption_layers(s).into_iter().filter(|l| l.in_point < Tick::from_seconds_f64(1.0)).collect();
        v.sort_by(|a, b| text_span(a).0.total_cmp(&text_span(b).0));
        assert_eq!(v.len(), 2, "both speakers on screen");
        (v[0].clone(), v[1].clone())
    };
    let px = |s: &Session| effectcraft_captions::place::theme_size_px(track0(s).track_theme(), 1080);
    // No box: the upper row's bottom is the lower's text height plus 0.3 font sizes above the
    // lower's (the row below's height; it was the upper's own).
    let (up, low) = pair(&s);
    let before = rest_of(&up);
    let (ut, lt) = (text_span(&up), text_span(&low));
    assert!(((ut.1 - ut.0) - (lt.1 - lt.0)).abs() < 3.0, "about as tall: {ut:?} {lt:?}");
    let row_h = (lt.1 - lt.0) + px(&s) * 0.3;
    assert!((lt.1 - ut.1 - row_h).abs() < 0.5, "today's spacing: {ut:?} {lt:?} {row_h}");
    // A Block box: each box reaches `padding` font sizes beyond the text; they don't overlap.
    s.execute("captions.setTheme", json!({"background": {"kind": "block"}})).unwrap();
    let pad = track0(&s).track_theme().background.padding * px(&s);
    assert!(pad > px(&s) * 0.15, "a padding that overlapped before: {pad}");
    let (up, low) = pair(&s);
    let (ut, lt) = (text_span(&up), text_span(&low));
    assert!(ut.1 + pad <= lt.0 - pad + 0.5, "the boxes are apart: upper {ut:?}, lower {lt:?}, padding {pad}");
    // Off again: back where they were.
    s.execute("captions.setTheme", json!({"background": {"kind": "none"}})).unwrap();
    assert_eq!(rest_of(&pair(&s).0), before);
}

/// A Crossfade pair whose first caption was trimmed by hand by 5 frames: the
/// pair's keys follow the layers' real overlap (the old page starts fading where the new one
/// starts, and is gone where the new one is in); trimmed past the next page's start, the pair
/// has no transition (both ends take the theme's own In / Out), nothing drifts.
#[test]
fn a_trimmed_caption_keeps_its_transition_lined_up() {
    let mut s = story("long", false);
    set_transition(&mut s, "crossfade", 6);
    let cid = s.active_comp_id().unwrap();
    let trim = |s: &mut Session, by: i64| {
        let id = caption_layers(s)[0].id;
        s.edit("Trim", None, |p, _| {
            let l = effectcraft_engine::test_support::layer_mut(p, cid, id)?;
            l.out_point -= frames(by);
            Ok(())
        })
        .unwrap();
    };
    trim(&mut s, 5);
    let ls = caption_layers(&s);
    let (l0, l1) = (&ls[0], &ls[1]);
    assert!(l0.caption.as_ref().unwrap().overrides.contains(&Field::Timing));
    let overlap = l0.out_point - l1.in_point;
    assert_eq!(overlap, frames(1), "a 6-frame overlap trimmed by 5");
    // The old page: fully on until the new one starts, gone at its own end.
    let d0 = dur(l0);
    assert!(near(scalar(value_at(l0, "transform/opacity", d0 - overlap)), 100.0), "the old page fades from the new page's start");
    assert!(near(scalar(value_at(l0, "transform/opacity", d0)), 0.0));
    // The new page: in at the old page's end.
    assert!(near(scalar(value_at(l1, "transform/opacity", Tick::ZERO)), 0.0));
    assert!(near(scalar(value_at(l1, "transform/opacity", overlap)), 100.0), "the new page is in where the old one ends");
    // Trimmed past the next page's start: no pair.
    trim(&mut s, 10);
    let ls = caption_layers(&s);
    let (l0, l1) = (&ls[0], &ls[1]);
    assert!(l0.out_point < l1.in_point, "no overlap left");
    let page = |l: &Layer| fit(l, 3);
    // The theme's own In on the new page (not the 6-frame transition's fade) and Out on the old.
    assert!(near(scalar(value_at(l1, "transform/opacity", page(l1))), 100.0), "the new page's own fade in");
    let d0 = dur(l0);
    assert!(near(scalar(value_at(l0, "transform/opacity", d0 - page(l0))), 100.0), "the old page's own fade out");
    assert!(near(scalar(value_at(l0, "transform/opacity", d0)), 0.0));
    // Untrimmed pairs keep the plan's overlap.
    assert_eq!(ls[1].out_point - ls[2].in_point, frames(6));
}

/// `captions.info` says which pages transition: a Push Up pair reports matching
/// `transOut` / `transIn` (kind, overlap frames, the other block's index); a page without one has
/// neither.
#[test]
fn info_reports_a_push_up_pair() {
    let mut s = story("long", false);
    set_transition(&mut s, "pushUp", 6);
    let info = s.execute("captions.info", json!({})).unwrap();
    let bs = info["tracks"][0]["blocks"].as_array().unwrap();
    assert_eq!(bs.len(), 3);
    assert_eq!(bs[0]["transOut"], json!({"kind": "pushUp", "overlap": 6, "block": 1}), "{}", bs[0]);
    assert_eq!(bs[1]["transIn"], json!({"kind": "pushUp", "overlap": 6, "block": 0}), "{}", bs[1]);
    assert!(bs[0].get("transIn").is_none());
    // Off again: no links (and the reused blocks were built again).
    set_transition(&mut s, "cut", 6);
    let info = s.execute("captions.info", json!({})).unwrap();
    assert!(info["tracks"][0]["blocks"].as_array().unwrap().iter().all(|b| b.get("transIn").is_none() && b.get("transOut").is_none()));
}

/// A pair one side of which was trimmed by hand reports the transition as it
/// renders (`sync::retime_links`), not the plan's: a 6-frame Push Up trimmed by 5 overlaps 1
/// frame, trimmed past the next page's start it has none.
#[test]
fn info_reports_a_trimmed_pair_as_it_renders() {
    let mut s = story("long", false);
    set_transition(&mut s, "pushUp", 6);
    let cid = s.active_comp_id().unwrap();
    let trim = |s: &mut Session, by: i64| {
        let id = caption_layers(s)[0].id;
        s.edit("Trim", None, |p, _| {
            let l = effectcraft_engine::test_support::layer_mut(p, cid, id)?;
            l.out_point -= frames(by);
            Ok(())
        })
        .unwrap();
    };
    let blocks = |s: &mut Session| s.execute("captions.info", json!({})).unwrap()["tracks"][0]["blocks"].as_array().cloned().unwrap_or_default();
    trim(&mut s, 5);
    let bs = blocks(&mut s);
    assert_eq!(bs[0]["transOut"], json!({"kind": "pushUp", "overlap": 1, "block": 1}), "{}", bs[0]);
    assert_eq!(bs[1]["transIn"], json!({"kind": "pushUp", "overlap": 1, "block": 0}), "{}", bs[1]);
    assert_eq!(bs[1]["transOut"]["overlap"], 6, "an untrimmed pair keeps the plan's");
    trim(&mut s, 10);
    let bs = blocks(&mut s);
    assert!(bs[0].get("transOut").is_none() && bs[1].get("transIn").is_none(), "no pair left: {} {}", bs[0], bs[1]);
}

/// A one-line caption stacked over another speaker's two-line caption sits above
/// the whole of it (rows are spaced by the rows below, not by the upper caption's own height).
#[test]
fn a_caption_over_a_two_line_caption_does_not_overlap_it() {
    let mut s = Session { footage: Arc::new(Silent), importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("comp.new", json!({"name": "Main", "width": 1920, "height": 1080, "duration": 20, "frameRate": 30})).unwrap();
    let talk = |a: &[(&str, f64, f64)]| a.iter().map(|(w, x, y)| json!({"text": w, "start": x, "end": y})).collect::<Vec<_>>();
    let long: Vec<(&str, f64, f64)> = ["Welcome", "everybody", "watching", "tonight", "because", "together", "tomorrow", "something", "wonderful", "happens."]
        .iter()
        .enumerate()
        .map(|(i, w)| (*w, 0.2 + i as f64 * 0.2, 0.35 + i as f64 * 0.2))
        .collect();
    let short = [("Hello", 0.5, 0.8), ("there.", 0.85, 1.2)];
    for (path, words) in [("/m/a.mp4", &long[..]), ("/m/b.mp4", &short[..])] {
        let item = s.execute("file.import", json!({"paths": [path]})).unwrap()["items"][0].as_u64().unwrap();
        s.execute("captions.setTranscript", json!({"item": item, "words": talk(words), "covered": [[0, 12]]})).unwrap();
        s.execute("layer.addItem", json!({"item": item})).unwrap();
    }
    s.execute("captions.addTrack", json!({"mode": "long"})).unwrap();
    let mut v: Vec<Layer> = caption_layers(&s).into_iter().filter(|l| l.in_point < Tick::from_seconds_f64(0.6)).collect();
    v.sort_by(|a, b| text_span(a).0.total_cmp(&text_span(b).0));
    assert_eq!(v.len(), 2, "both speakers on screen");
    let (up, low) = (text_span(&v[0]), text_span(&v[1]));
    assert!((low.1 - low.0) > 1.6 * (up.1 - up.0), "a two-line caption under a one-line one: {up:?} {low:?}");
    let px = effectcraft_captions::place::theme_size_px(track0(&s).track_theme(), 1080);
    assert!(up.1 <= low.0 - 0.2 * px, "the upper caption is above the lower one: {up:?} {low:?}");
    // Its bottom is the lower row's height (text + 0.3 font sizes) above the lower's bottom.
    assert!((low.1 - up.1 - ((low.1 - low.0) + 0.3 * px)).abs() < 0.5, "{up:?} {low:?}");
}

/// A caption stacked over another speaker sits above every caption drawn
/// under it while it shows, including one that starts after it (a two-line page of the first
/// speaker coming in under a one-line caption of the second): the rows are placed in row order.
#[test]
fn a_stacked_caption_clears_a_lower_caption_that_starts_after_it() {
    let mut s = Session { footage: Arc::new(Silent), importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("comp.new", json!({"name": "Main", "width": 1920, "height": 1080, "duration": 20, "frameRate": 30})).unwrap();
    let talk = |a: &[(&str, f64, f64)]| a.iter().map(|(w, x, y)| json!({"text": w, "start": x, "end": y})).collect::<Vec<_>>();
    // Speaker A: a one-word page, a pause, then a two-line page.
    let mut a: Vec<(&str, f64, f64)> = vec![("Okay.", 0.2, 0.6)];
    a.extend(
        ["Welcome", "everybody", "watching", "tonight", "because", "together", "tomorrow", "something", "wonderful", "happens."]
            .iter()
            .enumerate()
            .map(|(i, w)| (*w, 3.0 + i as f64 * 0.2, 3.15 + i as f64 * 0.2)),
    );
    // Speaker B: one short line from during A's first page to past the start of A's second.
    let b = [("Hello", 0.4, 0.7), ("there", 1.2, 1.5), ("my", 2.0, 2.2), ("friend.", 2.6, 4.5)];
    for (path, words) in [("/m/a.mp4", &a[..]), ("/m/b.mp4", &b[..])] {
        let item = s.execute("file.import", json!({"paths": [path]})).unwrap()["items"][0].as_u64().unwrap();
        s.execute("captions.setTranscript", json!({"item": item, "words": talk(words), "covered": [[0, 12]]})).unwrap();
        s.execute("layer.addItem", json!({"item": item})).unwrap();
    }
    s.execute("captions.addTrack", json!({"mode": "long"})).unwrap();
    let ls = caption_layers(&s);
    let at = |t: f64| -> Vec<Layer> {
        let t = Tick::from_seconds_f64(t);
        let mut v: Vec<Layer> = ls.iter().filter(|l| l.in_point <= t && t < l.out_point).cloned().collect();
        v.sort_by(|a, b| text_span(a).0.total_cmp(&text_span(b).0));
        v
    };
    let v = at(3.5);
    assert_eq!(v.len(), 2, "both speakers on screen at 3.5 s");
    let (up, low) = (text_span(&v[0]), text_span(&v[1]));
    assert!((low.1 - low.0) > 1.6 * (up.1 - up.0), "a two-line caption under a one-line one: {up:?} {low:?}");
    assert!(up.1 <= low.0, "the upper caption is above the lower one: {up:?} {low:?}");
    // Before it, over A's one-word page, it is just as high (one place for the whole caption).
    let early = at(0.5);
    assert_eq!(early.len(), 2);
    assert!((text_span(&early[0]).1 - up.1).abs() < 0.01, "the same caption: {:?} {up:?}", text_span(&early[0]));
}

/// x-extent `[min, max]` of word `w`'s ink (layer space) at comp time `t`.
fn ink_x(s: &Session, l: &Layer, t: f64, w: usize) -> [f64; 2] {
    use kurbo::Shape;
    let (word, _) = split_word(geom_at(s, l, t), w);
    word.iter().fold([f64::INFINITY, f64::NEG_INFINITY], |a, g| {
        let b = g.path().bounding_box();
        [a[0].min(b.x0), a[1].max(b.x1)]
    })
}

/// Emphasis Size 125 % draws a word larger about its own centre; the words beside
/// it make room, so no two words' ink runs together ("then battle" -> "therbattle"). At 100 % the
/// caption has no room animators and every word sits where the text lays it.
#[test]
fn emphasised_words_push_their_neighbours_apart() {
    let words = [("then", 0.2, 0.5), ("battle", 0.55, 1.0), ("when", 1.05, 1.3), ("principles", 1.35, 2.0)];
    let mut s = story_of(&words, "long", false);
    let caption = |s: &Session| first(s);
    let at = |s: &Session| {
        let l = caption(s);
        (0..4).map(|w| ink_x(s, &l, 0.1, w)).collect::<Vec<_>>()
    };
    let plain = at(&s);
    let room =
        |s: &Session| caption(s).props.group("text/animators").map_or(0, |g| g.children.iter().filter(|c| c.name().starts_with(anim::EMPHASIS_ROOM)).count());
    let item = s.project.items.iter().find(|(_, i)| matches!(i.kind, effectcraft_project::ItemKind::Footage(_))).map(|(id, _)| id.0).unwrap();
    for from in [0.55, 1.35] {
        s.execute("captions.emphasis", json!({"words": {"item": item, "from": from, "to": from}})).unwrap();
    }
    // 100 %: nothing is added and the layout is the plain one.
    assert_eq!(room(&s), 0);
    assert_eq!(at(&s), plain);
    s.execute("captions.editTheme", json!({"target": "track", "patch": {"emphasis": {"scale": 125.0}}})).unwrap();
    assert!(room(&s) > 0, "room animators for the emphasised words");
    let big = at(&s);
    for w in big.windows(2) {
        assert!(w[0][1] < w[1][0], "two words' ink runs together: {big:?}");
    }
    // The line stays centred.
    let (a, b) = (plain[0][0] + plain[3][1], big[0][0] + big[3][1]);
    assert!(((a - b) / 2.0).abs() < 2.0, "the line moved: {plain:?} -> {big:?}");
}

/// Every word's ink `[x0, x1]` (layer space) at comp time `t`, with its
/// line (the text's line breaks before it).
fn ink_boxes(s: &Session, l: &Layer, t: f64) -> Vec<([f64; 2], usize)> {
    use kurbo::Shape;
    let text = geom_at(s, l, t).doc.text.clone();
    let spans = anim::char_spans(&text);
    let chars: Vec<char> = text.chars().collect();
    (0..spans.len())
        .map(|w| {
            let (word, _) = split_word(geom_at(s, l, t), w);
            let x = word.iter().fold([f64::INFINITY, f64::NEG_INFINITY], |a, g| {
                let b = g.path().bounding_box();
                [a[0].min(b.x0), a[1].max(b.x1)]
            });
            (x, chars[..spans[w].at].iter().filter(|c| matches!(c, '\n' | '\r')).count())
        })
        .collect()
}

/// No two words on the same line share ink.
fn assert_apart(boxes: &[([f64; 2], usize)], what: &str) {
    for (i, (a, la)) in boxes.iter().enumerate() {
        for (b, lb) in &boxes[i + 1..] {
            let same_line = la == lb;
            assert!(!same_line || a[1] < b[0] || b[1] < a[0], "{what}: two words' ink runs together: {a:?} {b:?} in {boxes:?}");
        }
    }
}

/// Emphasise the words starting at `from` (seconds) and set the size.
fn emphasise(s: &mut Session, from: &[f64], scale: f64) {
    let item = s.project.items.iter().find(|(_, i)| matches!(i.kind, effectcraft_project::ItemKind::Footage(_))).map(|(id, _)| id.0).unwrap();
    for f in from {
        s.execute("captions.emphasis", json!({"words": {"item": item, "from": f, "to": f}})).unwrap();
    }
    s.execute("captions.editTheme", json!({"target": "track", "patch": {"emphasis": {"scale": scale}}})).unwrap();
}

/// right-to-left lines: the word after an emphasised one (logical order)
/// is on its left, so the room goes the other way; both neighbours used to move into it.
#[test]
fn emphasis_room_on_a_right_to_left_line() {
    let hebrew: &[(&str, f64, f64)] =
        &[("\u{5e9}\u{5dc}\u{5d5}\u{5dd}", 0.2, 0.6), ("\u{5dc}\u{5db}\u{5dd}", 0.8, 1.2), ("\u{5d7}\u{5d1}\u{5e8}\u{5d9}\u{5dd}", 1.4, 1.9)];
    let arabic: &[(&str, f64, f64)] =
        &[("\u{645}\u{631}\u{62d}\u{628}\u{627}", 0.2, 0.6), ("\u{628}\u{643}\u{645}", 0.8, 1.2), ("\u{62c}\u{645}\u{64a}\u{639}\u{627}", 1.4, 1.9)];
    for (name, words) in [("hebrew", hebrew), ("arabic", arabic)] {
        let mut s = story_of(words, "long", false);
        emphasise(&mut s, &[0.8], 160.0);
        assert_apart(&ink_boxes(&s, &first(&s), 0.1), name);
    }
}

/// The first and last words of each line, a heavy face, two lines: the
/// room stays on each word's own line and no neighbours touch.
#[test]
fn emphasis_room_at_line_ends_and_in_a_heavy_face() {
    let words = [
        ("then", 0.2, 0.4),
        ("battle", 0.45, 0.8),
        ("when", 0.85, 1.0),
        ("principles", 1.05, 1.5),
        ("matter", 1.55, 1.8),
        ("most", 1.85, 2.0),
        ("to", 2.05, 2.1),
        ("everyone", 2.15, 2.6),
        ("watching", 2.65, 3.0),
        ("tonight", 3.05, 3.4),
    ];
    let mut s = story_of(&words, "long", false);
    s.execute("captions.editTheme", json!({"target": "track", "patch": {"text": {"fontStyle": "Black"}, "emphasis": {"weight": "Black"}}})).unwrap();
    let plain = ink_boxes(&s, &first(&s), 0.1);
    assert!(plain.iter().any(|b| b.1 > 0), "two lines: {plain:?}");
    let starts: Vec<f64> = words.iter().map(|w| w.1).collect();
    emphasise(&mut s, &starts, 140.0);
    assert_apart(&ink_boxes(&s, &first(&s), 0.1), "every word emphasised");
}

/// Supersize's room follows the line's direction: on a right-to-left line the words
/// after the spoken word sit on its left, so the room goes the other way (both neighbours used to
/// move into the grown word and overlap it).
#[test]
fn supersize_room_on_a_right_to_left_line() {
    let hebrew: &[(&str, f64, f64)] =
        &[("\u{5e9}\u{5dc}\u{5d5}\u{5dd}", 0.2, 0.6), ("\u{5dc}\u{5db}\u{5dd}", 0.8, 1.2), ("\u{5d7}\u{5d1}\u{5e8}\u{5d9}\u{5dd}", 1.4, 1.9)];
    let arabic: &[(&str, f64, f64)] =
        &[("\u{645}\u{631}\u{62d}\u{628}\u{627}", 0.2, 0.6), ("\u{628}\u{643}\u{645}", 0.8, 1.2), ("\u{62c}\u{645}\u{64a}\u{639}\u{627}", 1.4, 1.9)];
    for (name, words) in [("hebrew", hebrew), ("arabic", arabic)] {
        let mut s = story_of(words, "long", false);
        set_anim(&mut s, json!({"active": {"kind": "supersize"}}));
        s.execute("captions.editTheme", json!({"target": "track", "patch": {"active": {"scale": 160.0}}})).unwrap();
        // The middle word is spoken at 0.9 s.
        assert_apart(&ink_boxes(&s, &first(&s), 0.9), name);
    }
}

/// A Hebrew line holding Latin words: the rooms must follow the order the
/// words are drawn in (both used to flip and push "New" / "York" into the grown word).
/// The line now reads right to left with "New York" left to right inside it: each
/// run makes its own room.
#[test]
fn rooms_follow_the_drawn_word_order_on_a_mixed_line() {
    let phrase: &[(&str, f64, f64)] =
        &[("\u{5e9}\u{5dc}\u{5d5}\u{5dd}", 0.2, 0.6), ("New", 0.8, 1.2), ("York", 1.4, 1.9), ("\u{5d7}\u{5d1}\u{5e8}\u{5d9}\u{5dd}", 2.0, 2.4)];
    let mut s = story_of(phrase, "long", false);
    set_anim(&mut s, json!({"active": {"kind": "supersize"}}));
    s.execute("captions.editTheme", json!({"target": "track", "patch": {"active": {"scale": 160.0}}})).unwrap();
    for t in [0.1, 0.9, 1.5, 2.1] {
        assert_apart(&ink_boxes(&s, &first(&s), t), &format!("supersize at {t} s"));
    }
    let mut s = story_of(phrase, "long", false);
    emphasise(&mut s, &[0.8, 2.0], 160.0);
    assert_apart(&ink_boxes(&s, &first(&s), 0.1), "emphasis");
    // Hebrew with numbers: the numbers keep the line right to left.
    let numbers: &[(&str, f64, f64)] =
        &[("\u{5e9}\u{5dc}\u{5d5}\u{5dd}", 0.2, 0.6), ("2026", 0.8, 1.2), ("\u{5d7}\u{5d1}\u{5e8}\u{5d9}\u{5dd}", 1.4, 1.9), ("42", 2.0, 2.4)];
    let mut s = story_of(numbers, "long", false);
    set_anim(&mut s, json!({"active": {"kind": "supersize"}}));
    s.execute("captions.editTheme", json!({"target": "track", "patch": {"active": {"scale": 160.0}}})).unwrap();
    for t in [0.1, 0.9, 1.5, 2.1] {
        assert_apart(&ink_boxes(&s, &first(&s), t), &format!("numbers, supersize at {t} s"));
    }
}

/// A Hebrew line holding Latin words reads right to left as a whole: its document
/// takes a Right-to-Left paragraph (its first strong letter), so its first word sits on the right,
/// right of "New" (the default Left-to-Right paragraph drew it on the left). A Latin line keeps
/// the default paragraph and its order.
#[test]
fn a_right_to_left_caption_line_with_latin_words_reads_right_to_left() {
    use effectcraft_keyframe::text_doc::Direction;
    let phrase: &[(&str, f64, f64)] =
        &[("\u{5e9}\u{5dc}\u{5d5}\u{5dd}", 0.2, 0.6), ("New", 0.8, 1.2), ("York", 1.4, 1.9), ("\u{5d7}\u{5d1}\u{5e8}\u{5d9}\u{5dd}", 2.0, 2.4)];
    let s = story_of(phrase, "long", false);
    let l = first(&s);
    let doc = geom_at(&s, &l, 0.1).doc;
    assert!(doc.paras().iter().all(|p| p.direction == Direction::Rtl), "{:?}", doc.paras());
    let b = ink_boxes(&s, &l, 0.1);
    assert_eq!(b.len(), 4, "{b:?}");
    assert!(b[0].0[0] > b[1].0[1], "the first Hebrew word is right of New: {b:?}");
    assert!(b[3].0[1] < b[1].0[0], "the last Hebrew word is left of New: {b:?}");
    assert!(b[1].0[1] < b[2].0[0], "New York stays left to right: {b:?}");
    // A Latin line: the default paragraph, the first word on the left.
    let latin: &[(&str, f64, f64)] = &[("hello", 0.2, 0.6), ("New", 0.8, 1.2), ("York", 1.4, 1.9)];
    let s = story_of(latin, "long", false);
    let l = first(&s);
    let doc = geom_at(&s, &l, 0.1).doc;
    assert!(doc.paragraphs.is_empty() && doc.direction == Direction::Ltr, "{:?}", doc.paras());
    let b = ink_boxes(&s, &l, 0.1);
    assert!(b.windows(2).all(|w| w[0].0[1] < w[1].0[0]), "{b:?}");
}

/// A line with runs in both directions ("שלום עולם New York", drawn
/// "New York עולם שלום"): each run of words drawn on one side of the grown word gets its own room,
/// so under Supersize 160 % (and Emphasis 160 %) no two words' ink overlaps at any word's time.
/// One range a side moved "New" / "York" toward the grown Hebrew word.
#[test]
fn each_bidi_run_makes_its_own_room() {
    let phrase: &[(&str, f64, f64)] =
        &[("\u{5e9}\u{5dc}\u{5d5}\u{5dd}", 0.2, 0.6), ("\u{5e2}\u{5d5}\u{5dc}\u{5dd}", 0.8, 1.2), ("New", 1.4, 1.9), ("York", 2.0, 2.4)];
    let line = phrase.iter().map(|w| w.0).collect::<Vec<_>>().join(" ");
    assert_eq!(anim::words_drawn_order(&line), vec![3, 2, 0, 1], "drawn New York, then the Hebrew words right to left");
    assert_eq!(anim::words_drawn_order("one two three"), vec![0, 1, 2]);
    let mut s = story_of(phrase, "long", false);
    set_anim(&mut s, json!({"active": {"kind": "supersize"}}));
    s.execute("captions.editTheme", json!({"target": "track", "patch": {"active": {"scale": 160.0}}})).unwrap();
    let l = first(&s);
    let names: Vec<String> = l.props.group("text/animators").map(|g| g.children.iter().map(|c| c.name().to_string()).collect()).unwrap_or_default();
    assert!(
        names
            .iter()
            .any(|n| n.starts_with(anim::ACTIVE_ROOM_LEFT) && n != anim::ACTIVE_ROOM_LEFT
                || n.starts_with(anim::ACTIVE_ROOM_RIGHT) && n != anim::ACTIVE_ROOM_RIGHT),
        "a second run's room: {names:?}"
    );
    for t in [0.3, 0.9, 1.5, 2.1] {
        assert_apart(&ink_boxes(&s, &l, t), &format!("supersize at {t} s"));
    }
    // A sync keeps one set of rooms (the numbered ones are managed too).
    s.execute("captions.editTheme", json!({"target": "track", "patch": {"active": {"scale": 150.0}}})).unwrap();
    let again: Vec<String> = first(&s).props.group("text/animators").map(|g| g.children.iter().map(|c| c.name().to_string()).collect()).unwrap_or_default();
    assert_eq!(again, names, "rebuilt, not added");
    let mut s = story_of(phrase, "long", false);
    emphasise(&mut s, &[0.8, 1.4], 160.0);
    assert_apart(&ink_boxes(&s, &first(&s), 0.1), "emphasis");
}

/// The managed rooms' extra runs are named "… Left (2)", so a user's
/// animator whose name only starts like one stays through a sync: Edit ▸ Duplicate names a copy
/// of "Caption Active Room Left" "Caption Active Room Left 2", and the prefix match deleted it.
#[test]
fn a_user_animator_named_like_a_room_survives_a_sync() {
    assert!(anim::is_room_run(anim::ACTIVE_ROOM_LEFT, anim::ACTIVE_ROOM_LEFT));
    assert!(anim::is_room_run(&anim::room_run_name(anim::ACTIVE_ROOM_LEFT, 1), anim::ACTIVE_ROOM_LEFT));
    for user in ["Caption Active Room Left 2", "Caption Active Room Left (1)", "Caption Active Room Left (02)", "Caption Active Room Leftover"] {
        assert!(!anim::is_room_run(user, anim::ACTIVE_ROOM_LEFT), "{user}");
    }
    let phrase: &[(&str, f64, f64)] = &[("hello", 0.2, 0.6), ("New", 0.8, 1.2), ("York", 1.4, 1.9)];
    let mut s = story_of(phrase, "long", false);
    set_anim(&mut s, json!({"active": {"kind": "supersize"}}));
    let lid = first(&s).id.0;
    let mine = ["Caption Active Room Left 2", "Caption Active Room Right (mine)"];
    for name in mine {
        s.execute("layer.addTextAnimator", json!({"layer": lid, "properties": ["opacity"], "name": name})).unwrap();
    }
    s.execute("captions.editTheme", json!({"target": "track", "patch": {"active": {"scale": 160.0}}})).unwrap();
    let names: Vec<String> = first(&s).props.group("text/animators").map(|g| g.children.iter().map(|c| c.name().to_string()).collect()).unwrap_or_default();
    for name in mine {
        assert_eq!(names.iter().filter(|n| *n == name).count(), 1, "{name} kept: {names:?}");
    }
    assert_eq!(names.iter().filter(|n| *n == anim::ACTIVE_ROOM_LEFT).count(), 1, "{names:?}");
}

/// The emphasis rooms a sync replaces are the ones it built (by uid), not every
/// animator whose name starts "Caption Emphasis Room": a user's animator named like a room and a
/// duplicate of a room (Duplicate keeps the name) survive a sync, and ours are never doubled.
#[test]
fn a_user_animator_named_like_an_emphasis_room_survives_a_sync() {
    for ours in ["Caption Emphasis Room Left 1", "Caption Emphasis Room Right 0", "Caption Emphasis Room Left 12 (2)"] {
        assert!(anim::is_emphasis_room(ours), "{ours}");
    }
    for user in [
        "Caption Emphasis Room",
        "Caption Emphasis Room Left",
        "Caption Emphasis Room Left 01",
        "Caption Emphasis Room Left 1 (1)",
        "Caption Emphasis Room Left 1 copy",
        "Caption Emphasis Roomy Left 1",
    ] {
        assert!(!anim::is_emphasis_room(user), "{user}");
    }
    let words = [("then", 0.2, 0.5), ("battle", 0.55, 1.0), ("when", 1.05, 1.3), ("principles", 1.35, 2.0)];
    let mut s = story_of(&words, "long", false);
    emphasise(&mut s, &[0.55], 160.0);
    let lid = first(&s).id.0;
    let names = |s: &Session| -> Vec<String> {
        first(s).props.group("text/animators").map(|g| g.children.iter().map(|c| c.name().to_string()).collect()).unwrap_or_default()
    };
    let count = |s: &Session, name: &str| names(s).iter().filter(|n| *n == name).count();
    let left = "Caption Emphasis Room Left 1";
    assert_eq!(count(&s, left), 1, "the emphasised word's room: {:?}", names(&s));
    let mine = ["Caption Emphasis Room Left 2", "Caption Emphasis Room Right 1 (mine)"];
    for name in mine {
        s.execute("layer.addTextAnimator", json!({"layer": lid, "properties": ["opacity"], "name": name})).unwrap();
    }
    let uid = first(&s).props.group("text/animators").and_then(|g| g.children.iter().find(|c| c.name() == left).map(|c| c.uid())).unwrap();
    s.execute("prop.duplicateGroup", json!({"layer": lid, "prop": uid})).unwrap();
    for scale in [170.0, 180.0] {
        s.execute("captions.editTheme", json!({"target": "track", "patch": {"emphasis": {"scale": scale}}})).unwrap();
        for name in mine {
            assert_eq!(count(&s, name), 1, "{name} kept: {:?}", names(&s));
        }
        assert_eq!(count(&s, left), 2, "ours rebuilt once, the duplicate kept: {:?}", names(&s));
    }
    // At 100 % the sync removes its rooms and only the user's stay.
    s.execute("captions.editTheme", json!({"target": "track", "patch": {"emphasis": {"scale": 100.0}}})).unwrap();
    assert_eq!(count(&s, left), 1, "{:?}", names(&s));
    assert!(!names(&s).iter().any(|n| n.starts_with("Caption Emphasis Room Right 1") && anim::is_emphasis_room(n)), "{:?}", names(&s));
}

/// Project ▸ Duplicate of a captioned comp gives the copy's animators new
/// uids: the copy's caption kept the original's room uids (`CaptionMeta::rooms`), so its next
/// sync took its own rooms for the user's and built a second set (twice the room).
#[test]
fn a_duplicated_comp_keeps_one_set_of_emphasis_rooms() {
    let words = [("then", 0.2, 0.5), ("battle", 0.55, 1.0), ("when", 1.05, 1.3), ("principles", 1.35, 2.0)];
    let mut s = story_of(&words, "long", false);
    emphasise(&mut s, &[0.55], 160.0);
    let rooms = |s: &Session| -> Vec<String> {
        first(s)
            .props
            .group("text/animators")
            .map(|g| g.children.iter().map(|c| c.name().to_string()).filter(|n| n.starts_with(anim::EMPHASIS_ROOM)).collect())
            .unwrap_or_default()
    };
    let want = rooms(&s);
    assert!(!want.is_empty());
    let cid = s.active_comp_id().unwrap();
    let r = s.execute("project.duplicate", json!({"items": [cid.0]})).unwrap();
    let copy = r["items"][0].as_u64().unwrap();
    s.execute("comp.open", json!({"comp": copy})).unwrap();
    assert_eq!(s.active_comp_id().map(|c| c.0), Some(copy));
    assert_eq!(rooms(&s), want, "the copy as duplicated");
    for scale in [170.0, 180.0] {
        s.execute("captions.editTheme", json!({"target": "track", "patch": {"emphasis": {"scale": scale}}})).unwrap();
        assert_eq!(rooms(&s), want, "the copy's rooms rebuilt, not doubled");
    }
}

/// A caption cut and pasted back gets new property uids too (`reid`): its
/// rooms must follow them, or the pasted caption carries two sets.
#[test]
fn a_caption_cut_and_pasted_keeps_one_set_of_emphasis_rooms() {
    let words = [("then", 0.2, 0.5), ("battle", 0.55, 1.0), ("when", 1.05, 1.3), ("principles", 1.35, 2.0)];
    let mut s = story_of(&words, "long", false);
    emphasise(&mut s, &[0.55], 160.0);
    let rooms = |s: &Session| -> Vec<String> {
        first(s)
            .props
            .group("text/animators")
            .map(|g| g.children.iter().map(|c| c.name().to_string()).filter(|n| n.starts_with(anim::EMPHASIS_ROOM)).collect())
            .unwrap_or_default()
    };
    let want = rooms(&s);
    assert!(!want.is_empty());
    let lid = first(&s).id.0;
    s.execute("edit.cut", json!({"layers": [lid]})).unwrap();
    assert!(caption_layers(&s).is_empty());
    s.execute("edit.paste", json!({})).unwrap();
    assert_ne!(first(&s).id.0, lid, "a pasted copy");
    assert_eq!(rooms(&s), want, "pasted");
    s.execute("captions.editTheme", json!({"target": "track", "patch": {"emphasis": {"scale": 170.0}}})).unwrap();
    assert_eq!(rooms(&s), want, "rebuilt, not doubled");
}

/// Every animator a sync builds is replaced by uid (`CaptionMeta::built`), not by
/// name: a duplicate of Caption Emphasis or Caption Active Room Left (`prop.duplicateGroup` keeps
/// the name) was deleted by the next sync. A copied comp's caption keeps one set, and an older
/// file's caption (no `built`) is rebuilt once by the names, then by uid.
#[test]
fn a_duplicate_of_any_managed_animator_survives_a_sync() {
    let words = [("then", 0.2, 0.5), ("battle", 0.55, 1.0), ("when", 1.05, 1.3), ("principles", 1.35, 2.0)];
    let mut s = story_of(&words, "long", false);
    set_anim(&mut s, json!({"active": {"kind": "supersize"}}));
    emphasise(&mut s, &[0.55], 160.0);
    let names = |s: &Session| -> Vec<String> {
        let mut v: Vec<String> = first(s).props.group("text/animators").map(|g| g.children.iter().map(|c| c.name().to_string()).collect()).unwrap_or_default();
        v.sort();
        v
    };
    let count = |s: &Session, name: &str| names(s).iter().filter(|n| *n == name).count();
    let lid = first(&s).id.0;
    let dups = [anim::EMPHASIS, anim::ACTIVE_ROOM_LEFT];
    for name in dups {
        assert_eq!(count(&s, name), 1, "{name} built: {:?}", names(&s));
        let uid = first(&s).props.group("text/animators").and_then(|g| g.children.iter().find(|c| c.name() == name).map(|c| c.uid())).unwrap();
        s.execute("prop.duplicateGroup", json!({"layer": lid, "prop": uid})).unwrap();
        assert_eq!(count(&s, name), 2, "{name} duplicated: {:?}", names(&s));
    }
    let want = names(&s);
    for scale in [170.0, 180.0] {
        s.execute("captions.editTheme", json!({"target": "track", "patch": {"emphasis": {"scale": scale}}})).unwrap();
        assert_eq!(names(&s), want, "ours rebuilt once, both duplicates kept");
    }
    // A copied comp: its caption's animators got new uids, `built` follows them.
    let cid = s.active_comp_id().unwrap();
    let copy = s.execute("project.duplicate", json!({"items": [cid.0]})).unwrap()["items"][0].as_u64().unwrap();
    s.execute("comp.open", json!({"comp": copy})).unwrap();
    s.execute("captions.editTheme", json!({"target": "track", "patch": {"emphasis": {"scale": 175.0}}})).unwrap();
    assert_eq!(names(&s), want, "the copy: one set of ours, the duplicates kept");
    // An older file's caption: no `built`, found by the names once (no doubling), then by uid.
    let mut s = story_of(&words, "long", false);
    set_anim(&mut s, json!({"active": {"kind": "supersize"}}));
    emphasise(&mut s, &[0.55], 160.0);
    let want = names(&s);
    let (cid, lid) = (s.active_comp_id().unwrap(), first(&s).id);
    s.edit("Older file", None, |p, _| {
        p.comp_mut(cid).and_then(|c| c.layer_mut(lid)).and_then(|l| l.caption.as_mut()).unwrap().built = None;
        Ok(())
    })
    .unwrap();
    s.execute("captions.editTheme", json!({"target": "track", "patch": {"emphasis": {"scale": 170.0}}})).unwrap();
    assert_eq!(names(&s), want, "rebuilt by the names, not doubled");
    assert!(first(&s).caption.as_ref().unwrap().built.as_ref().is_some_and(|b| !b.is_empty()), "built recorded");
}

/// A managed animator the user renamed (`prop.renameGroup` keeps the uid) is the
/// user's: the next sync used to delete it (it was in `built`) and build it again under its name.
#[test]
fn a_renamed_managed_animator_survives_a_sync() {
    let words = [("then", 0.2, 0.5), ("battle", 0.55, 1.0), ("when", 1.05, 1.3), ("principles", 1.35, 2.0)];
    let mut s = story_of(&words, "long", false);
    set_anim(&mut s, json!({"active": {"kind": "supersize"}}));
    emphasise(&mut s, &[0.55], 160.0);
    let names = |s: &Session| -> Vec<String> {
        first(s).props.group("text/animators").map(|g| g.children.iter().map(|c| c.name().to_string()).collect()).unwrap_or_default()
    };
    let count = |s: &Session, name: &str| names(s).iter().filter(|n| *n == name).count();
    let lid = first(&s).id.0;
    for (name, renamed) in [(anim::ACTIVE, "My Pop"), (anim::EMPHASIS, "My Emphasis")] {
        assert_eq!(count(&s, name), 1, "{name} built: {:?}", names(&s));
        let uid = first(&s).props.group("text/animators").and_then(|g| g.children.iter().find(|c| c.name() == name).map(|c| c.uid())).unwrap();
        s.execute("prop.renameGroup", json!({"layer": lid, "prop": uid, "name": renamed})).unwrap();
        for scale in [170.0, 180.0] {
            s.execute("captions.editTheme", json!({"target": "track", "patch": {"emphasis": {"scale": scale}}})).unwrap();
            assert_eq!(count(&s, renamed), 1, "the renamed one stays: {:?}", names(&s));
            assert_eq!(count(&s, name), 1, "one {name} built again: {:?}", names(&s));
        }
        let still = first(&s).props.group("text/animators").is_some_and(|g| g.children.iter().any(|c| c.uid() == uid && c.name() == renamed));
        assert!(still, "the renamed animator keeps its uid");
    }
}

/// A title on top of a caption is listed, and moves clear of it in one undo step, keys and
/// all; one that is locked stays, and is said to.
#[test]
fn titles_move_clear_of_the_captions() {
    let mut s = story("long", false);
    let clashes = |s: &mut Session| s.execute("captions.titleClashes", json!({})).unwrap()["clashes"].as_array().unwrap().clone();
    assert!(clashes(&mut s).is_empty());
    let cap = first(&s);
    let KV::Vec3([_, y, _]) = value_at(&cap, "transform/position", cap.in_point) else { panic!("a caption's position") };
    let title = |s: &mut Session, name: &str| {
        s.execute("layer.newText", json!({"name": name, "text": "A LOWER THIRD", "size": 60, "position": [700, y]})).unwrap()["layer"].as_u64().unwrap()
    };
    let (a, b) = (title(&mut s, "a"), title(&mut s, "b"));
    s.execute("prop.addKey", json!({"layer": a, "path": "transform/position", "time": 0.0, "value": [700, y]})).unwrap();
    s.execute("prop.addKey", json!({"layer": a, "path": "transform/position", "time": 1.0, "value": [720, y]})).unwrap();
    s.execute("layer.setSwitch", json!({"layers": [b], "switch": "locked", "value": true})).unwrap();
    let found = clashes(&mut s);
    assert_eq!(found.len(), 2, "{found:?}");
    assert!(found.iter().all(|c| !c["captions"].as_array().unwrap().is_empty()));
    // Told when a title is put there, and before an export.
    let r = s.execute("clip.addTitle", json!({"text": "ON THE WORDS", "position": [700, y], "time": cap.in_point.seconds(), "duration": 1.0})).unwrap();
    assert!(r["titleClashes"] == 1 && r["warning"].as_str().unwrap().contains("ON THE WORDS"), "{r}");
    s.execute("edit.undo", json!({})).unwrap();
    let r = s.execute("renderQueue.add", json!({})).unwrap();
    assert_eq!(r["titleClashes"], 2, "{r}");
    s.execute("edit.undo", json!({})).unwrap();
    let r = s.execute("captions.clearTitles", json!({})).unwrap();
    assert_eq!((&r["moved"], &r["left"]), (&json!([a]), &json!([b])));
    let ks = |s: &Session| keys(s.active_comp().unwrap().layers.iter().find(|l| l.id.0 == a).unwrap(), "transform/position");
    let at = |k: &Keyframe| match k.value {
        KV::Vec3([x, y, _]) => (x, y),
        KV::Vec2([x, y]) => (x, y),
        _ => panic!("a position"),
    };
    let k = ks(&s);
    assert_eq!(k.len(), 2);
    let (p, q) = (at(&k[0]), at(&k[1]));
    assert_eq!((p.0, q.0), (700.0, 720.0));
    assert!((p.1 - q.1).abs() < 1e-9 && (p.1 - y).abs() > 20.0, "{p:?} {q:?} from {y}");
    assert_eq!(clashes(&mut s).iter().map(|c| c["title"].as_u64().unwrap()).collect::<Vec<_>>(), [b]);
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(at(&ks(&s)[0]).1, y);
    assert!(s.execute("captions.clearTitles", json!({"gap": -1})).is_err());
}
