//! The disk cache's background trimmer and playback: the frames the playing
//! preview shows next are the ones it takes last, and a preview read from the disk cache drops
//! no more frames while it trims.

use std::path::PathBuf;
use std::time::{Duration, Instant};

use effectcraft_engine::Session;
use effectcraft_engine::render::RenderOpts;
use effectcraft_engine::render::disk_cache::{self, DiskCache};
use effectcraft_ui_egui::EffectcraftApp;
use effectcraft_ui_egui::frames::{FrameKey, Frames, opts_hash};
use egui_kittest::Harness;
use serde_json::json;

fn scratch(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("ec-ui-2001-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// The playing preview's frames from the playhead on (and round the loop, and around the
/// playhead) are protected in the disk cache, at the series and options the viewer keys them by.
#[test]
fn the_playing_previews_next_frames_are_protected() {
    let _turn = crate::common::turn();
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "P", "width": 64, "height": 36, "frameRate": 10, "duration": 10})).unwrap();
    s.execute("sequence.convert", json!({"on": false})).unwrap(); // comp.new makes a sequence; this tests a plain comp
    s.execute("layer.newSolid", json!({"color": "#406080"})).unwrap();
    let cid = s.active_comp_id().unwrap();
    let dir = scratch("protect");
    let dc = DiskCache::open(&dir, 1 << 30).unwrap();
    let f = Frames::default();
    let series = FrameKey { revision: s.revision, content: 0, comp: cid.0, frame: 0, scale: 500, view: 0, opts: 0 };
    let opts = RenderOpts { scale: 0.5, ..Default::default() };
    // The comp is keyed on the frame pool first.
    let t = Instant::now();
    while dc.protected_len() == 0 {
        assert!(t.elapsed() < Duration::from_secs(20), "never protected anything");
        f.protect_disk(Some(&dc), &s.project, &series, &opts, 30, (0, 99), 1);
        std::thread::sleep(Duration::from_millis(5));
    }
    let content = disk_cache::comp_content_key(&s.project, cid);
    let key = |frame: i64| disk_cache::frame_key(content, frame, 500, opts_hash(&opts));
    assert!((30..=99).all(|fr| dc.is_protected(key(fr))), "the frames it plays next");
    assert!((0..30).all(|fr| dc.is_protected(key(fr))), "and round the loop");
    assert!(dc.is_protected(key(-50)) && dc.is_protected(key(150)), "and around the playhead");
    assert!(!dc.is_protected(key(400)), "not far outside the range");
    assert!(!dc.is_protected(disk_cache::frame_key(content, 40, 1000, opts_hash(&opts))), "nor at a scale it has no frames at");
    // Not taken again on every frame: a few frames on, the set stays; a new range replaces it.
    dc.set_protected([]);
    f.protect_disk(Some(&dc), &s.project, &series, &opts, 33, (0, 99), 1);
    assert_eq!(dc.protected_len(), 0, "the playhead moved 3 frames: nothing to do");
    f.protect_disk(Some(&dc), &s.project, &series, &opts, 33, (200, 299), 1);
    assert!(dc.is_protected(key(250)) && !dc.is_protected(key(170)), "a new range");
    drop(dc);
    let _ = std::fs::remove_dir_all(&dir);
}

/// Junk entries written before the comp's frames (the least recently used: the trim takes them).
const JUNK: u128 = 8000;

/// A 320 × 180, 30 fps, 6 s comp of fractal noise with Cache Frames When Idle on (no proxies), and
/// its own disk cache in `dir` (set on the session, so neither the settings nor the cache manager
/// change its limit) holding [`JUNK`] older entries.
fn playback_session(dir: &std::path::Path) -> Session {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "Play", "width": 320, "height": 180, "frameRate": 30, "duration": 6})).unwrap();
    s.execute("sequence.convert", json!({"on": false})).unwrap(); // comp.new makes a sequence; this tests a plain comp
    let l = s.execute("layer.newSolid", json!({"color": "#406080"})).unwrap()["layer"].as_u64().unwrap();
    s.execute("effect.apply", json!({"layers": [l], "effect": "Fractal Noise"})).unwrap();
    s.execute("view.res.full", json!({})).unwrap();
    s.execute_checked("prefs.set", json!({"values": {"previews.cacheFramesWhenIdle": true, "previews.proxyPrerenderResolution": "off"}})).unwrap();
    let dc = DiskCache::open(dir.join("Disk Cache"), 4 << 30).unwrap();
    add_junk(&dc, 1);
    s.disk_cache = Some(dc);
    s
}

/// [`JUNK`] entries the trim takes first, keyed apart by `tag` (each try adds its own).
fn add_junk(dc: &DiskCache, tag: u128) {
    for k in 0..JUNK {
        let px: Vec<u8> = (0..16 * 16 * 4).map(|i| (k as u32).wrapping_mul(2_654_435_761).wrapping_add(i * 40_503).to_le_bytes()[1]).collect();
        dc.put_frame_now(k | tag << 120, 16, 16, &px, &effectcraft_engine::render::reads::ReadFiles::default());
    }
}

/// What one playback of [`STEPS`] UI frames counted.
#[derive(Debug, Default)]
struct Played {
    dropped: u64,
    holds: u64,
    steps: u64,
    /// The trimmer ran during it.
    trimmed: bool,
}

/// UI frames a measured playback lasts (5 s at 30 fps).
const STEPS: u64 = 150;

/// Play the comp from its start with the RAM preview empty (every frame comes from the disk
/// cache), one UI frame every 33 ms of wall time; `trim` sets a limit that sends the trimmer after
/// the junk entries as the playback starts.
fn play(h: &mut Harness<'static, EffectcraftApp>, dc: &std::sync::Arc<DiskCache>, trim: Option<u64>) -> Played {
    h.state_mut().session.execute("time.set", json!({"time": 0})).unwrap();
    h.state().frames.clear();
    h.run_steps(2);
    if let Some(max) = trim {
        dc.set_max_bytes(max);
    }
    let now = h.ctx.input(|i| i.time);
    h.state_mut().play(now);
    let mut out = Played::default();
    let started = Instant::now();
    loop {
        let tally = h.state().playback_stats.run.as_ref().map(|r| (r.tally.dropped, r.tally.holds, r.tally.steps));
        if let Some((dropped, holds, steps)) = tally {
            (out.dropped, out.holds, out.steps) = (dropped, holds, steps);
        }
        if out.steps >= STEPS || started.elapsed() > Duration::from_secs(60) {
            break;
        }
        out.trimmed |= dc.trimming();
        h.step();
        std::thread::sleep(Duration::from_millis(33));
    }
    h.state_mut().stop();
    h.run_steps(2);
    out
}

/// Item 6: a preview playing from the disk cache while the trimmer deletes thousands of entries
/// drops no more frames than the same preview without the trim (a few frames of slack: the
/// machine is shared). Prints both counts.
#[test]
fn playback_from_the_disk_cache_keeps_up_while_it_trims() {
    let _turn = crate::common::turn();
    let dir = scratch("play");
    let s = playback_session(&dir);
    let dc = s.disk_cache.clone().unwrap();
    let junk = dc.stats();
    assert_eq!(junk.entries as u128, JUNK);
    let mut h = Harness::builder().with_size(egui::vec2(1280.0, 800.0)).with_step_dt(1.0 / 30.0).build_eframe(|_| EffectcraftApp::new(s));
    // The idle pre-render writes the work area's 180 frames to the disk cache.
    let t = Instant::now();
    while dc.stats().entries < junk.entries + 180 {
        assert!(t.elapsed() < Duration::from_secs(180), "the idle pre-render wrote {:?}", dc.stats());
        h.step();
        std::thread::sleep(Duration::from_millis(5));
    }
    dc.flush();
    let comp_bytes = dc.stats().bytes - junk.bytes;
    // Up to three tries, each trimming junk of its own: in a loaded gate (other
    // lanes compiling) one playback of a pair dropped frames and the other didn't, either way
    // round. A trim that really slows playback fails all three.
    let mut tries = vec![];
    for attempt in 0..3u64 {
        if attempt > 0 {
            dc.set_max_bytes(4 << 30);
            add_junk(&dc, u128::from(attempt) + 1);
            dc.flush();
        }
        let base = play(&mut h, &dc, None);
        // A limit whose low mark holds the comp's frames: the junk goes, a batch every 20 ms.
        let with = play(&mut h, &dc, Some(comp_bytes + comp_bytes / 9 + 2));
        dc.flush();
        let st = dc.stats();
        println!("2001 playback from the disk cache, {STEPS} UI frames: without a trim {base:?}; while trimming {with:?}; after {st:?}");
        assert!(base.steps >= STEPS && with.steps >= STEPS, "the previews ran: {base:?} {with:?}");
        assert!(with.trimmed, "the trimmer ran during the second playback");
        let junk_gone = (attempt + 1) * JUNK as u64;
        assert!(st.evictions + 2 * (attempt + 1) >= junk_gone && st.entries as u64 >= 180, "the junk went, the comp's frames stayed: {st:?}");
        tries.push((base.dropped, with.dropped));
        if with.dropped <= base.dropped + 3 {
            break;
        }
    }
    assert!(tries.iter().any(|(base, with)| *with <= *base + 3), "dropped frames while trimming, (without, with) per try: {tries:?}");
    drop(h);
    let _ = std::fs::remove_dir_all(&dir);
}

/// The protected keys are the keys the frames are really stored under: the
/// idle pre-render fills the work area of a comp at `res` (with proxies at `proxy`, or none), and
/// every frame entry it wrote to the disk cache is protected (keys computed apart from the
/// writes would protect nothing, silently).
fn the_stored_frames_are_protected(res: &str, proxy: &str, at_least: usize) {
    let _turn = crate::common::turn();
    let dir = scratch(&format!("stored-{res}-{proxy}"));
    let mut s = Session::default();
    // (A sequence: the Edit timeline's cache bars note the disk series it shows.)
    s.execute("comp.new", json!({"name": "S", "width": 96, "height": 54, "frameRate": 10, "duration": 3})).unwrap();
    let l = s.execute("layer.newSolid", json!({"color": "#406080"})).unwrap()["layer"].as_u64().unwrap();
    s.execute("effect.apply", json!({"layers": [l], "effect": "Fractal Noise"})).unwrap();
    s.execute(&format!("view.res.{res}"), json!({})).unwrap();
    s.execute_checked("prefs.set", json!({"values": {"previews.cacheFramesWhenIdle": true, "previews.proxyPrerenderResolution": proxy}})).unwrap();
    let dc = DiskCache::open(dir.join("Disk Cache"), 1 << 30).unwrap();
    s.disk_cache = Some(dc.clone());
    let mut h = Harness::builder().with_size(egui::vec2(1280.0, 800.0)).with_step_dt(1.0 / 30.0).build_eframe(|_| EffectcraftApp::new(s));
    let frames = || dc.keys(disk_cache::Kind::Frame);
    let t = Instant::now();
    // (proxies are made only for the frames not cached at full size yet: until the count holds)
    let (mut n, mut held) = (0, Instant::now());
    while n < at_least || held.elapsed() < Duration::from_secs(2) {
        assert!(t.elapsed() < Duration::from_secs(180), "the idle pre-render wrote {:?}", dc.stats());
        h.step();
        std::thread::sleep(Duration::from_millis(5));
        if frames().len() != n {
            (n, held) = (frames().len(), Instant::now());
        }
    }
    dc.flush();
    // (the set is taken again once the comp's disk series are all noted)
    h.run_steps(5);
    let keys = frames();
    let unprotected = keys.iter().filter(|k| !dc.is_protected(**k)).count();
    assert_eq!(
        unprotected,
        0,
        "{res} / proxies {proxy}: {unprotected} of {} stored frames are not protected ({} protected keys)",
        keys.len(),
        dc.protected_len()
    );
    drop(h);
    drop(dc);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn the_stored_frames_are_protected_at_full() {
    the_stored_frames_are_protected("full", "off", 30);
}

#[test]
fn the_stored_frames_are_protected_at_third() {
    the_stored_frames_are_protected("third", "off", 30);
}

#[test]
fn the_stored_frames_and_their_proxies_are_protected() {
    the_stored_frames_are_protected("full", "quarter", 31);
}
