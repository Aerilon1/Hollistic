//! multi-pass background pre-render: Cache Frames When Idle fills the work area at
//! the Proxy Pre-render Resolution first, then at the viewer's; Off keeps the viewer's scale only;
//! Cache Before Playback waits for the exact frames; held sound doesn't wait for exact frames
//! while stand-ins play.

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use effectcraft_engine::Session;
use effectcraft_engine::project::ItemId;
use effectcraft_ui_egui::EffectcraftApp;
use effectcraft_ui_egui::audio::{AudioDevice, AudioFeed};
use effectcraft_ui_egui::frames::FrameKey;
use egui_kittest::Harness;
use serde_json::json;

/// An output that records the feed it is given.
#[derive(Clone, Default)]
struct Fake(Arc<Mutex<Option<Arc<AudioFeed>>>>);

impl AudioDevice for Fake {
    fn sample_rate(&self) -> u32 {
        48000
    }
    fn start(&mut self, feed: Arc<AudioFeed>) -> Result<(), String> {
        *self.0.lock().unwrap() = Some(feed);
        Ok(())
    }
    fn stop(&mut self) {}
}

/// A `w` × `h`, 30 fps comp of `seconds` with a blurred solid (sounding a tone when `audible`),
/// the viewer at Resolution Full, and Proxy Pre-render Resolution `proxy`.
fn setup(w: u32, h: u32, seconds: f64, audible: bool, proxy: &str) -> (Session, ItemId) {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "P", "width": w, "height": h, "frameRate": 30, "duration": seconds})).unwrap();
    let cid = s.active_comp_id().unwrap();
    let l = s.execute("layer.newSolid", json!({"color": "#406080"})).unwrap()["layer"].as_u64().unwrap();
    s.execute("effect.apply", json!({"layers": [l], "effect": "Gaussian Blur"})).unwrap();
    s.execute("prop.set", json!({"layer": l, "path": "effects/#1/blurriness", "value": 40})).unwrap();
    if audible {
        s.execute("effect.apply", json!({"layers": [l], "effect": "ec.audio.tone"})).unwrap();
        s.execute("layer.setSwitch", json!({"layers": [l], "switch": "audio", "value": true})).unwrap();
    }
    s.execute("view.res.full", json!({})).unwrap();
    s.execute_checked("prefs.set", json!({"values": {"previews.proxyPrerenderResolution": proxy}})).unwrap();
    (s, cid)
}

fn harness(app: EffectcraftApp) -> Harness<'static, EffectcraftApp> {
    Harness::builder().with_size(egui::vec2(1400.0, 900.0)).with_step_dt(1.0 / 30.0).build_eframe(|_| app)
}

fn series(h: &Harness<'_, EffectcraftApp>, cid: ItemId, scale: f64) -> FrameKey {
    h.state().frame_series(cid, scale)
}

fn cached(h: &Harness<'_, EffectcraftApp>, k: &FrameKey) -> Vec<i64> {
    h.state().frames.cached_frames(k)
}

/// Plan item 8: Cache Frames When Idle caches every frame of the work area at the proxy scale
/// (or finer) before it asks for any viewer-scale frame (but the few the paused look-ahead asks
/// for next to the current time), then fills it at the viewer's scale.
#[test]
fn idle_caching_fills_the_range_with_proxies_before_any_exact_frame() {
    let (mut s, cid) = setup(960, 540, 2.0, false, "quarter");
    s.execute_checked("prefs.set", json!({"values": {"previews.cacheFramesWhenIdle": true}})).unwrap();
    let mut h = harness(EffectcraftApp::new(s));
    let (full, quarter) = (series(&h, cid, 1.0), series(&h, cid, 0.25));
    let n = 60;
    let deadline = Instant::now() + Duration::from_secs(180);
    let mut saw_proxies = false;
    while Instant::now() < deadline {
        h.step();
        let exact = cached(&h, &full);
        saw_proxies |= !cached(&h, &quarter).is_empty();
        // The paused look-ahead's frames (at most a few ahead of frame 0) aren't the idle passes'.
        if exact.iter().any(|f| *f > 8) {
            assert!(h.state().frames.all_playable(&full, 0..n), "a pass-2 frame before the whole range played: {exact:?}");
        }
        if exact.len() as i64 == n {
            break;
        }
        std::thread::sleep(Duration::from_millis(2));
    }
    assert_eq!(cached(&h, &full).len() as i64, n, "the range was filled at the viewer's scale");
    assert!(saw_proxies, "pass 1 rendered proxies");
}

/// Off pre-renders the viewer's scale only (as in earlier versions).
#[test]
fn off_pre_renders_the_viewers_scale_only() {
    let (mut s, cid) = setup(480, 270, 1.0, false, "off");
    s.execute_checked("prefs.set", json!({"values": {"previews.cacheFramesWhenIdle": true}})).unwrap();
    let mut h = harness(EffectcraftApp::new(s));
    let (full, quarter) = (series(&h, cid, 1.0), series(&h, cid, 0.25));
    let deadline = Instant::now() + Duration::from_secs(120);
    while Instant::now() < deadline && cached(&h, &full).len() < 30 {
        h.step();
        assert!(cached(&h, &quarter).is_empty(), "no proxy is rendered");
        std::thread::sleep(Duration::from_millis(2));
    }
    assert_eq!(cached(&h, &full).len(), 30);
}

/// Cache Before Playback ignores the proxy setting. It exists so
/// the preview plays fully cached; started on proxies it held and dropped frames while the
/// look-ahead rendered the exact ones. The clock starts once every exact frame is cached, with
/// Proxy Pre-render Resolution on or Off, and no proxy is rendered for it.
#[test]
fn cache_before_playback_waits_for_every_exact_frame_with_proxies_on_or_off() {
    for proxy in ["quarter", "off"] {
        let (mut s, cid) = setup(1920, 1080, 1.0, false, proxy);
        s.execute("playback.settings.set", json!({"cacheBeforePlayback": true})).unwrap();
        let mut h = harness(EffectcraftApp::new(s));
        h.run_steps(2);
        let full = series(&h, cid, 1.0);
        let now = h.ctx.input(|i| i.time);
        h.state_mut().play(now);
        assert!(h.state().playback.caching);
        let deadline = Instant::now() + Duration::from_secs(180);
        while Instant::now() < deadline && h.state().playback.caching {
            h.step();
            std::thread::sleep(Duration::from_millis(2));
        }
        assert!(!h.state().playback.caching, "{proxy}: the clock started");
        assert_eq!(cached(&h, &full).len(), 30, "{proxy}: every exact frame was cached first");
        assert!(cached(&h, &series(&h, cid, 0.25)).is_empty(), "{proxy}: no proxy was rendered");
    }
}

/// Item 0: a composition's held sound starts while the picture plays at real
/// time on stand-ins (here Quarter frames, cached before switching to Full), without waiting for
/// the slow exact Full frames ahead to be cached.
#[test]
fn held_sound_starts_on_stand_ins_without_waiting_for_exact_frames() {
    // The playing preview writes the process-wide meter (`audio.meter`)
    // every frame, which `loudness` reads.
    let _turn = crate::common::turn();
    let (mut s, cid) = setup(7680, 4320, 1.0, true, "off");
    s.execute("view.res.quarter", json!({})).unwrap();
    crate::common::two_render_threads(&mut s);
    let mut app = EffectcraftApp::new(s);
    let fake = Fake::default();
    let f = fake.clone();
    app.hooks.audio_device = Some(Box::new(move |_| Some(Box::new(f.clone()) as Box<dyn AudioDevice>)));
    let mut h = harness(app);
    h.run_steps(2);
    // Every frame at Quarter first.
    for fr in 0..30 {
        h.state().request_frame(cid, fr, 0.25);
    }
    let quarter = series(&h, cid, 0.25);
    let deadline = Instant::now() + Duration::from_secs(240);
    while Instant::now() < deadline && cached(&h, &quarter).len() < 30 {
        h.step();
        for fr in 0..30 {
            h.state().request_frame(cid, fr, 0.25);
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(cached(&h, &quarter).len(), 30, "the Quarter frames are cached");
    h.state_mut().session.execute("view.res.full", json!({})).unwrap();
    h.step();
    let full = series(&h, cid, 1.0);
    let now = h.ctx.input(|i| i.time);
    h.state_mut().play(now);
    assert!(h.state().playback.audio_held && h.state().audio.is_none(), "the sound waits at first");
    let mut started_with = None;
    for _ in 0..90 {
        h.step();
        if h.state().audio.is_some() {
            started_with = Some(cached(&h, &full).len());
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    let exact = started_with.expect("the sound started within 3 s of playback on stand-ins");
    assert!(fake.0.lock().unwrap().is_some(), "the device got the feed");
    assert!(exact < 30, "it didn't wait for every exact frame ({exact} of 30 cached)");
}
