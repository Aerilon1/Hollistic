//! A Resolution change shows the same frame at the scale it had (a provisional
//! stand-in) until the exact frame renders, never another frame or content.
//!
//! Every test here takes `crate::common::turn()`: the 8K ones render a 530 MB frame
//! per buffer at Full, and two of them (or one beside the module's other renders) ran out of
//! memory under load; the loaded gate lost the whole binary (`memory allocation of 530841600
//! bytes failed`, exit 0xc0000409).

use effectcraft_engine::Session;
use effectcraft_ui_egui::EffectcraftApp;
use effectcraft_ui_egui::frames::FrameKey;
use egui_kittest::Harness;
use serde_json::json;

fn shown(h: &Harness<'_, EffectcraftApp>) -> Option<FrameKey> {
    h.state().perf_probe().0
}

fn wanted(h: &Harness<'_, EffectcraftApp>, scale: f64) -> Option<FrameKey> {
    let app = h.state();
    let comp = app.session.active_comp_id()?;
    let frame = app.session.active_comp()?.frame_rate.frame_at(app.session.time());
    Some(app.frame_key(comp, frame, scale))
}

#[test]
fn a_resolution_change_shows_a_stand_in_of_the_same_frame_then_the_exact_one() {
    let _turn = crate::common::turn();
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "Big", "width": 3000, "height": 2000, "duration": 2})).unwrap();
    s.execute("layer.newSolid", json!({"name": "Plate", "color": "#406080"})).unwrap();
    let layer = s.active_comp().unwrap().layers[0].id.0;
    s.execute("effect.apply", json!({"layers": [layer], "effect": "Gaussian Blur"})).unwrap();
    s.execute("view.res.quarter", json!({})).unwrap();
    s.set_time(s.active_comp().unwrap().frame_rate.tick_of(5));
    let mut h = Harness::builder().with_size(egui::vec2(1600.0, 1000.0)).build_eframe(|_| EffectcraftApp::new(s));
    // The Quarter frame, exact and settled.
    let quarter = wanted(&h, 0.25).unwrap();
    for _ in 0..2000 {
        h.step();
        if shown(&h) == Some(quarter) && h.state().frames.inflight() == 0 {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    assert_eq!(shown(&h), Some(quarter));
    h.state_mut().session.execute("view.res.full", json!({})).unwrap();
    let full = wanted(&h, 1.0).unwrap();
    let mut stood_in = false;
    for _ in 0..4000 {
        h.step();
        let k = shown(&h).unwrap();
        assert_eq!((k.content, k.comp, k.frame, k.view), (full.content, full.comp, full.frame, full.view), "the same frame, always");
        if k == full {
            break;
        }
        // Not the exact frame yet: a stand-in for it, at the scale it had.
        let (w, from) = h.state().frames.stand_in_of(&k).expect("a stand-in is marked as one");
        assert_eq!((w, from), (full, 250));
        assert!(!h.state().frames.is_cached(&full) || k != full);
        stood_in = true;
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    assert_eq!(shown(&h), Some(full), "the exact frame replaces it");
    assert!(stood_in, "the Full frame took a while: the Quarter one stood in meanwhile");
    assert_eq!(h.state().frames.wanted_scale(&full), 1000);
}

fn click(h: &mut Harness<'_, EffectcraftApp>, pos: egui::Pos2) {
    h.event(egui::Event::PointerMoved(pos));
    h.step();
    h.event(egui::Event::PointerButton { pos, button: egui::PointerButton::Primary, pressed: true, modifiers: Default::default() });
    h.step();
    h.event(egui::Event::PointerButton { pos, button: egui::PointerButton::Primary, pressed: false, modifiers: Default::default() });
    h.step();
}

/// The pixel readers (Info panel, eyedroppers, histograms, Video Preview
/// output, Home thumbnail) never read a stand-in's softer pixels: while one shows, the exact
/// pixels are `None` and an eyedropper click leaves the pick armed; the exact frame is sampled.
#[test]
fn pixel_readers_wait_for_the_exact_frame_while_a_stand_in_shows() {
    let _turn = crate::common::turn();
    use effectcraft_engine::keyframe::Value as KV;
    use effectcraft_engine::project::LayerId;
    use effectcraft_ui_egui::state::FxPick;
    let mut s = Session::default();
    // Large and blurred: the Full render outlasts the click.
    s.execute("comp.new", json!({"name": "Big", "width": 7680, "height": 4320, "duration": 2})).unwrap();
    let back = s.execute("layer.newSolid", json!({"name": "Plate", "color": "#20c040"})).unwrap()["layer"].as_u64().unwrap();
    s.execute("effect.apply", json!({"layers": [back], "effect": "Gaussian Blur"})).unwrap();
    s.execute("effect.apply", json!({"layers": [back], "effect": "Color Control"})).unwrap();
    let layer = |s: &Session| s.active_comp().unwrap().layer(LayerId(back)).unwrap().clone();
    let prop = layer(&s).effects().unwrap().groups().find(|g| g.match_id == "ec.control.color").and_then(|g| g.get("color")).map(|p| p.uid).unwrap();
    s.execute("prop.set", json!({"layer": back, "prop": prop, "value": [0.0, 0.0, 1.0, 1.0]})).unwrap();
    s.execute("view.res.quarter", json!({})).unwrap();
    crate::common::two_render_threads(&mut s);
    let mut h = Harness::builder().with_size(egui::vec2(1600.0, 1000.0)).build_eframe(|_| EffectcraftApp::new(s));
    let quarter = wanted(&h, 0.25).unwrap();
    for _ in 0..4000 {
        h.step();
        if shown(&h) == Some(quarter) && h.state().frames.inflight() == 0 {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    assert_eq!(shown(&h), Some(quarter));
    assert!(h.state_mut().viewer_exact_pixels().is_some(), "the exact Quarter frame is read");
    h.state_mut().session.execute("view.res.full", json!({})).unwrap();
    let full = wanted(&h, 1.0).unwrap();
    h.step();
    let k = shown(&h).unwrap();
    assert_ne!(k, full, "the 8K Full frame can't be done yet");
    assert!(h.state().frames.stand_in_of(&k).is_some(), "a stand-in shows");
    assert!(h.state_mut().viewer_pixels().is_some(), "the stand-in is drawn");
    assert!(h.state_mut().viewer_exact_pixels().is_none(), "but not read");
    // An eyedropper click on it leaves the pick armed (no colour from the stand-in).
    let colour = |h: &Harness<'_, EffectcraftApp>| match layer(&h.state().session).effects().unwrap().find(prop).unwrap().value.clone() {
        KV::Color(c) => c,
        v => panic!("{v:?}"),
    };
    h.state_mut().ui.fx_pick = Some(FxPick { kind: "color".into(), layer: back, prop, name: "Color".into() });
    h.step();
    let pos = effectcraft_ui_egui::panels::viewer::comp_to_screen(&h.ctx, [400.0, 400.0]).unwrap();
    click(&mut h, pos);
    if shown(&h) != Some(full) {
        assert!(h.state().ui.fx_pick.is_some(), "a stand-in isn't sampled: the pick stays armed");
        assert_eq!(colour(&h), [0.0, 0.0, 1.0, 1.0], "nothing sampled yet");
    }
    // The exact frame arrives: it is read, and a click samples it.
    for _ in 0..8000 {
        h.step();
        if shown(&h) == Some(full) {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    assert_eq!(shown(&h), Some(full));
    assert!(h.state_mut().viewer_exact_pixels().is_some());
    if h.state().ui.fx_pick.is_some() {
        click(&mut h, pos);
    }
    assert!(h.state().ui.fx_pick.is_none(), "the pick is used up");
    let c = colour(&h);
    let want = [0x20 as f64 / 255.0, 0xc0 as f64 / 255.0, 0x40 as f64 / 255.0];
    for i in 0..3 {
        assert!((c[i] - want[i]).abs() < 0.02, "{c:?} vs {want:?}");
    }
}

/// Play on an uncached range of a slow comp (8K, blurred, at Full) shows
/// proxies of the frames ahead (Settings ▸ Previews ▸ Proxy Pre-render Resolution, Quarter by
/// default) instead of holding until each Full frame renders, and only frames of the comp as it
/// is now: never an older revision's content, though the old one's frames are still cached.
#[test]
fn plain_playback_of_a_slow_comp_plays_proxies_instead_of_holding() {
    let _turn = crate::common::turn();
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "Big", "width": 7680, "height": 4320, "duration": 4, "frameRate": 24})).unwrap();
    let back = s.execute("layer.newSolid", json!({"name": "Plate", "color": "#406080"})).unwrap()["layer"].as_u64().unwrap();
    s.execute("effect.apply", json!({"layers": [back], "effect": "Gaussian Blur"})).unwrap();
    s.execute("view.res.quarter", json!({})).unwrap();
    let sc = s.prefs.preview.current.id();
    s.execute("playback.settings.set", json!({"shortcut": sc, "resolution": "full", "cacheBeforePlayback": false})).unwrap();
    crate::common::two_render_threads(&mut s);
    let mut h = Harness::builder().with_size(egui::vec2(1600.0, 1000.0)).build_eframe(|_| EffectcraftApp::new(s));
    // An older revision's Quarter frame is cached; then the comp changes.
    let old = wanted(&h, 0.25).unwrap();
    for _ in 0..4000 {
        h.step();
        if h.state().frames.is_cached(&old) && h.state().frames.inflight() == 0 {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    assert!(h.state().frames.is_cached(&old));
    h.state_mut().session.execute("prop.set", json!({"layer": back, "path": "transform/rotation", "value": 30})).unwrap();
    h.state_mut().session.execute("view.res.full", json!({})).unwrap();
    let now = h.ctx.input(|i| i.time);
    h.state_mut().play(now);
    let started = std::time::Instant::now();
    let mut proxies = std::collections::BTreeSet::new();
    let mut last = shown(&h);
    while started.elapsed() < std::time::Duration::from_secs(60) && proxies.len() < 3 {
        h.step();
        let app = h.state();
        // Each frame put on screen while it plays (the one shown before Play stays until then).
        if let Some(k) = shown(&h).filter(|k| Some(*k) != last) {
            let content = app.frames.content_of(&app.session.project, app.session.revision, effectcraft_engine::project::ItemId(k.comp));
            assert_eq!(k.content, content, "only the comp as it is now");
            assert_ne!(k.content, old.content, "never the older revision");
            if app.playback.playing && k.scale == 250 && !app.frames.is_cached(&FrameKey { scale: 1000, ..k }) {
                proxies.insert(k.frame);
            }
            last = Some(k);
        }
        std::thread::sleep(std::time::Duration::from_millis(4));
    }
    assert!(proxies.len() >= 3, "the preview played on proxies while the Full frames rendered: {proxies:?}");
}

/// An 8K blurred comp played at Full on every frame thread (sixteen here: no
/// `two_render_threads`) renders no more frames at once than the in-flight frame budget holds.
/// On sixteen threads this comp alone committed 14.7 GB and, under an 8 GB commit cap,
/// aborted the process (`memory allocation of 530841600 bytes failed`). Here the budget is 2.5 8K
/// frames (a machine low on commit), so the frames that render at once stay within it. Half a
/// second long, and it waits for its frames before it ends: the queued Full frames would go on
/// rendering (and filling the frame cache) beside the next tests.
#[test]
fn an_8k_comp_at_full_on_every_frame_thread_stays_within_the_frame_budget() {
    let _turn = crate::common::turn();
    use effectcraft_engine::render::frame_budget::{FrameBudget, eight_k_frame};
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "Big", "width": 7680, "height": 4320, "duration": 0.5, "frameRate": 24})).unwrap();
    let back = s.execute("layer.newSolid", json!({"name": "Plate", "color": "#406080"})).unwrap()["layer"].as_u64().unwrap();
    s.execute("effect.apply", json!({"layers": [back], "effect": "Gaussian Blur"})).unwrap();
    s.execute("view.res.full", json!({})).unwrap();
    let sc = s.prefs.preview.current.id();
    s.execute("playback.settings.set", json!({"shortcut": sc, "resolution": "full", "cacheBeforePlayback": false})).unwrap();
    let mut h = Harness::builder().with_size(egui::vec2(1600.0, 1000.0)).build_eframe(|_| EffectcraftApp::new(s));
    let limit = eight_k_frame() * 5 / 2;
    let ledger: &'static FrameBudget = Box::leak(Box::new(FrameBudget::new(limit)));
    h.state().frames.set_frame_budget(ledger);
    let threads = h.state().frames.parallelism();
    assert!(threads > 2 || std::thread::available_parallelism().map_or(0, |n| n.get()) <= 2, "every core's frame thread ({threads})");
    let now = h.ctx.input(|i| i.time);
    h.state_mut().play(now);
    let started = std::time::Instant::now();
    let mut full = 0;
    while started.elapsed() < std::time::Duration::from_secs(60) && full < 2 {
        h.step();
        assert!(ledger.admitted() <= limit, "{} B rendering, budget {limit} B", ledger.admitted());
        let app = h.state();
        let comp = app.session.active_comp_id().unwrap();
        full = (0..12).filter(|f| app.frames.is_cached(&app.frame_key(comp, *f, 1.0))).count();
        std::thread::sleep(std::time::Duration::from_millis(4));
    }
    h.state_mut().stop();
    assert!(full >= 2, "Full frames rendered: {full}");
    let done = std::time::Instant::now();
    while h.state().frames.inflight() > 0 && done.elapsed() < std::time::Duration::from_secs(120) {
        h.step();
        assert!(ledger.admitted() <= limit);
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert!(ledger.peak() >= eight_k_frame() && ledger.peak() <= limit, "peak {} B of {limit} B", ledger.peak());
}
