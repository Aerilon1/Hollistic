//! Export decode-ahead: what the renders waited for their footage frames
//! (`decode_wait` in the timings), the planner's requests, and the media pool's decode-ahead
//! threads on a real H.264 movie (made by the exporter itself).

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use effectcraft_color::Label;
use effectcraft_export::render_queue::{AudioOutput, OutputFormat, OutputModule, RenderSettings, TimeSpan};
use effectcraft_export::{ExportError, Job, Sink, StageTimes, export, set_decode_ahead};
use effectcraft_keyframe::{Keyframe, Value};
use effectcraft_media::MediaPool;
use effectcraft_project::{Comp, Footage, FootageKind, ItemId, ItemKind, LayerSource, Project, Solid, build};
use effectcraft_render::{DecodeCounters, FloatCurve, FootageSource, Image};
use effectcraft_time::{FrameRate, Tick};

/// `set_decode_ahead` is process-wide: these tests take turns. with the
/// pipeline tests too (`overlap::PIPELINE`): the planner runs only on the overlapped pipeline, and
/// `overlap` / `loudness` switch it off (`set_render_overlap(false)`) and change the worker
/// count, so in the full `it` binary an export here sometimes ran as serial batches (no request
/// at all, a third decoder).
fn turn() -> std::sync::MutexGuard<'static, ()> {
    crate::overlap::PIPELINE.lock().unwrap_or_else(|e| e.into_inner())
}

fn fps() -> FrameRate {
    FrameRate::new(10, 1)
}

fn secs(s: f64) -> Tick {
    Tick::from_seconds_f64(s)
}

/// A movie whose every frame takes `slow` to decode.
struct Slow {
    slow: Duration,
}

impl FootageSource for Slow {
    fn frame(&self, _: ItemId, f: &Footage, _: Tick) -> Option<Arc<Image>> {
        std::thread::sleep(self.slow);
        Some(Arc::new(Image::filled(f.width, f.height, [1.0, 0.0, 0.0, 1.0])))
    }
}

fn movie_footage(path: &str, seconds: f64) -> Footage {
    Footage {
        path: path.into(),
        kind: FootageKind::Video,
        width: 32,
        height: 24,
        frame_rate: fps(),
        duration: secs(seconds),
        has_video: true,
        ..Default::default()
    }
}

/// A 2 s comp (20 frames) with one movie over its whole length.
fn movie_comp() -> (Project, ItemId, ItemId) {
    let mut p = Project::default();
    let item = p.add_item("clip.mp4", Default::default(), None, ItemKind::Footage(movie_footage("clip.mp4", 2.0)));
    let mut comp = Comp::new(32, 24, fps(), secs(2.0));
    let l = build::layer(&mut p, &comp, "clip", LayerSource::Footage { item }, (32, 24), Some(secs(2.0)));
    comp.layers.push(l);
    let cid = p.add_item("Comp", Default::default(), None, ItemKind::Comp(comp.into()));
    (p, cid, item)
}

fn png() -> OutputModule {
    let mut om = OutputModule::for_format(OutputFormat::PngSequence);
    om.audio = AudioOutput::Off;
    om
}

fn png_job<'a>(p: &'a Project, cid: ItemId, footage: &'a dyn FootageSource, settings: &'a RenderSettings, om: &'a OutputModule, sink: &'a Sink) -> Job<'a> {
    Job {
        project: p,
        footage,
        expr: None,
        accel: None,
        comp: cid,
        settings,
        output: om,
        path: "/mem/f_[#####].png",
        sink: Some(sink),
        options: Default::default(),
        nested_switches: true,
    }
}

/// The timings carry the time the renders spent inside the footage source's frame reads:
/// 20 frames of 20 ms each are at least 0.4 s, summed over the render threads.
#[test]
fn the_timings_carry_the_renders_decode_wait() {
    let (p, cid, _) = movie_comp();
    let (om, settings) = (png(), RenderSettings { time_span: TimeSpan::LengthOfComp, ..Default::default() });
    let sink: Box<Sink> = Box::new(|_: &str, _: Vec<u8>| {});
    let slow = Slow { slow: Duration::from_millis(20) };
    let r = export(&png_job(&p, cid, &slow, &settings, &om, &sink), &mut |_| true).expect("export");
    assert_eq!(r.frames, 20);
    let t = r.timings.expect("timings");
    assert!(t.decode_wait >= 0.4 && t.decode_wait <= t.render_busy + 1e-6, "{t:?}");
    assert!(t.line().contains(", decode wait "), "{}", t.line());
}

/// The bottleneck word reads the renders' wait, not the decode counter's seconds (which
/// decode-ahead threads add to off the renders).
#[test]
fn the_bottleneck_reads_the_decode_wait() {
    let busy = StageTimes { render_busy: 40.0, encoder_idle: 10.0, encode: 1.0, threads: 4, wall: 12.0, ..Default::default() };
    let counted = StageTimes { decode: Some(DecodeCounters { seconds: 30.0, decoded: 240, ..Default::default() }), ..busy };
    assert_eq!(counted.bottleneck(), "decode-bound", "no wait measured: the counter's seconds");
    assert_eq!(StageTimes { decode_wait: 1.0, ..counted }.bottleneck(), "render-bound");
    assert_eq!(StageTimes { decode_wait: 30.0, ..counted }.bottleneck(), "decode-bound");
}

// ---------------------------------------------------------------- the planner's requests

/// One `decode_ahead` request: item, path, times, level.
type Ask = (ItemId, String, Vec<Tick>, u8);

/// A source that records every `decode_ahead` request (frames are flat grey).
#[derive(Default)]
struct Asks(Mutex<Vec<Ask>>);

impl FootageSource for Asks {
    fn frame(&self, _: ItemId, f: &Footage, _: Tick) -> Option<Arc<Image>> {
        Some(Arc::new(Image::filled(f.width, f.height, [0.5, 0.5, 0.5, 1.0])))
    }
    fn frame_reduced(&self, _: ItemId, f: &Footage, _: Tick, level: u8) -> Option<Arc<Image>> {
        Some(Arc::new(Image::filled(f.width >> level, f.height >> level, [0.5, 0.5, 0.5, 1.0])))
    }
    fn decode_ahead(&self, item: ItemId, f: &Footage, times: &[Tick], level: u8, size: Option<(u32, u32)>, float: FloatCurve) {
        assert_eq!((size, float), (None, FloatCurve::Srgb), "plain frames: no size, sRGB");
        self.0.lock().unwrap_or_else(|e| e.into_inner()).push((item, f.path.clone(), times.to_vec(), level));
    }
}

/// Each request is the next frames (at most two) of a plain movie layer in display order, for
/// the comp's own layers only (not a still, not a guide layer, not a precomp's movie); at the end
/// every movie's queue is dropped (an empty request); at Half the frames are asked reduced.
#[test]
fn the_planner_asks_for_the_next_frames_of_plain_movies() {
    let _t = turn();
    set_decode_ahead(true);
    let mut p = Project::default();
    let movie = p.add_item("a.mp4", Default::default(), None, ItemKind::Footage(movie_footage("a.mp4", 2.0)));
    let guide = p.add_item("g.mp4", Default::default(), None, ItemKind::Footage(movie_footage("g.mp4", 2.0)));
    let inner = p.add_item("n.mp4", Default::default(), None, ItemKind::Footage(movie_footage("n.mp4", 2.0)));
    let still = p.add_item("s.png", Default::default(), None, ItemKind::Footage(Footage { kind: FootageKind::Still, ..movie_footage("s.png", 0.0) }));
    let len = secs(2.0);
    let mut pre = Comp::new(32, 24, fps(), len);
    let l = build::layer(&mut p, &pre, "n", LayerSource::Footage { item: inner }, (32, 24), Some(len));
    pre.layers.push(l);
    let pre_id = p.add_item("Pre", Default::default(), None, ItemKind::Comp(pre.into()));
    let mut comp = Comp::new(32, 24, fps(), len);
    for (name, item) in [("a", movie), ("s", still)] {
        let l = build::layer(&mut p, &comp, name, LayerSource::Footage { item }, (32, 24), Some(len));
        comp.layers.push(l);
    }
    let mut g = build::layer(&mut p, &comp, "g", LayerSource::Footage { item: guide }, (32, 24), Some(len));
    g.switches.guide = true;
    comp.layers.push(g);
    let l = build::layer(&mut p, &comp, "pre", LayerSource::Comp { item: pre_id }, (32, 24), Some(len));
    comp.layers.push(l);
    let cid = p.add_item("Comp", Default::default(), None, ItemKind::Comp(comp.into()));
    let om = png();
    let sink: Box<Sink> = Box::new(|_: &str, _: Vec<u8>| {});
    for (scale, level) in [(1.0, 0u8), (0.5, 1)] {
        let asks = Asks::default();
        let settings = RenderSettings { time_span: TimeSpan::LengthOfComp, resolution: scale, ..Default::default() };
        let r = export(&png_job(&p, cid, &asks, &settings, &om, &sink), &mut |_| true).expect("export");
        assert_eq!(r.frames, 20);
        let got = asks.0.into_inner().unwrap_or_else(|e| e.into_inner());
        assert!(got.iter().all(|(item, path, _, l)| *item == movie && path == "a.mp4" && *l == level), "only the plain movie of the comp itself: {got:?}");
        let (asked, ends): (Vec<&Ask>, Vec<&Ask>) = got.iter().partition(|a| !a.2.is_empty());
        assert_eq!(ends.len(), 1, "one drop at the end: {got:?}");
        assert!(got.last().is_some_and(|a| a.2.is_empty()), "the drop comes last");
        for a in &asked {
            assert!(a.2.len() <= 2 && a.2.windows(2).all(|w| w[0] < w[1]), "at most two frames ahead, in display order: {:?}", a.2);
            assert!(a.2.iter().all(|t| *t > Tick::ZERO && *t < len), "{:?}", a.2);
        }
        let firsts: std::collections::BTreeSet<i64> = asked.iter().map(|a| fps().frame_at(a.2[0])).collect();
        assert_eq!(firsts, (1..20).collect(), "every frame after the first is asked for ahead");
    }
}

/// Hollistic: movie layers drawn the usual way are planned too (they were decoded inside the
/// render, one after another): one with an effect (a Warp Stabilizer, a colour effect) is asked
/// for as it is read: as 8-bit levels at 8 bpc (`AHEAD_LEVELS8`), as the float frame at 32 bpc.
#[test]
fn the_planner_asks_for_movies_with_effects_as_they_are_read() {
    let _t = turn();
    set_decode_ahead(true);
    for (depth, want) in [(effectcraft_project::BitDepth::Bpc8, effectcraft_render::AHEAD_LEVELS8), (effectcraft_project::BitDepth::Bpc32, 0u8)] {
        let mut p = Project::default();
        p.settings.bit_depth = depth;
        let movie = p.add_item("a.mp4", Default::default(), None, ItemKind::Footage(movie_footage("a.mp4", 2.0)));
        let len = secs(2.0);
        let mut comp = Comp::new(32, 24, fps(), len);
        let mut l = build::layer(&mut p, &comp, "a", LayerSource::Footage { item: movie }, (32, 24), Some(len));
        let spec = effectcraft_effects::find("ec.color.tint").expect("effect");
        let mut next = p.next_id;
        let fx = effectcraft_effects::instantiate(spec, &mut build::Ids(&mut next), spec.name, [32.0, 24.0]);
        p.next_id = next;
        l.props.sub_mut("effects").expect("effects").children.push(fx.into());
        comp.layers.push(l);
        let cid = p.add_item("Comp", Default::default(), None, ItemKind::Comp(comp.into()));
        let (om, settings) = (png(), RenderSettings { time_span: TimeSpan::LengthOfComp, ..Default::default() });
        let sink: Box<Sink> = Box::new(|_: &str, _: Vec<u8>| {});
        let asks = Asks::default();
        let r = export(&png_job(&p, cid, &asks, &settings, &om, &sink), &mut |_| true).expect("export");
        assert_eq!(r.frames, 20);
        let got = asks.0.into_inner().unwrap_or_else(|e| e.into_inner());
        let asked: Vec<&Ask> = got.iter().filter(|a| !a.2.is_empty()).collect();
        assert!(!asked.is_empty(), "{depth:?}: the movie with an effect is planned");
        assert!(asked.iter().all(|a| a.0 == movie && a.3 == want), "{depth:?}: asked as it is read: {got:?}");
    }
}

/// Switched off (`set_decode_ahead(false)`), nothing is asked for but the end's drops.
#[test]
fn decode_ahead_switched_off_asks_for_nothing() {
    let _t = turn();
    set_decode_ahead(false);
    let (p, cid, _) = movie_comp();
    let (om, settings) = (png(), RenderSettings { time_span: TimeSpan::LengthOfComp, ..Default::default() });
    let sink: Box<Sink> = Box::new(|_: &str, _: Vec<u8>| {});
    let asks = Asks::default();
    let r = export(&png_job(&p, cid, &asks, &settings, &om, &sink), &mut |_| true);
    set_decode_ahead(true);
    assert_eq!(r.expect("export").frames, 20);
    assert!(asks.0.lock().unwrap_or_else(|e| e.into_inner()).iter().all(|a| a.2.is_empty()), "only the end's drops");
}

// ---------------------------------------------------------------- the media pool, a real movie

const W: u32 = 64;
const H: u32 = 48;

/// A 6 s, 10 fps H.264 movie whose every frame differs (made once per test binary run): its
/// bytes and its probed footage (the file is in the temp folder).
fn take() -> &'static (Vec<u8>, Footage) {
    static TAKE: std::sync::OnceLock<(Vec<u8>, Footage)> = std::sync::OnceLock::new();
    TAKE.get_or_init(|| {
        let mut p = Project::default();
        let mut comp = Comp::new(W, H, fps(), secs(6.0));
        comp.background = [0.1, 0.2, 0.4];
        let sid = p.add_item("Solid", Label::Red, None, ItemKind::Solid(Solid { color: [1.0, 0.5, 0.0], width: 16, height: H, pixel_aspect: 1.0 }));
        let mut l = build::layer(&mut p, &comp, "Solid", LayerSource::Solid { item: sid }, (16, H), None);
        l.props.prop_mut("transform/position").expect("position").keys =
            vec![Keyframe::new(Tick::ZERO, Value::Vec3([0.0, 24.0, 0.0])), Keyframe::new(secs(6.0), Value::Vec3([64.0, 24.0, 0.0]))];
        comp.layers.push(l);
        let cid = p.add_item("Take", Default::default(), None, ItemKind::Comp(comp.into()));
        let (bytes, _) = h264(&p, cid, &effectcraft_render::NoFootage);
        let dir = std::env::temp_dir().join(format!("ec-1760-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("mkdir");
        let path = dir.join("take.mp4");
        std::fs::write(&path, &bytes).expect("write take");
        let f = effectcraft_media::probe(&path).expect("probe the take");
        (bytes, f)
    })
}

fn mp4() -> OutputModule {
    let mut om = OutputModule::for_format(OutputFormat::H264);
    om.audio = AudioOutput::Off;
    om
}

/// Export comp `cid` as H.264 to memory: the file's bytes and the timings.
fn h264(p: &Project, cid: ItemId, footage: &dyn FootageSource) -> (Vec<u8>, StageTimes) {
    let settings = RenderSettings { time_span: TimeSpan::LengthOfComp, ..Default::default() };
    let om = mp4();
    let files: Arc<Mutex<BTreeMap<String, Vec<u8>>>> = Default::default();
    let into = files.clone();
    let sink: Box<Sink> = Box::new(move |name: &str, bytes: Vec<u8>| {
        into.lock().unwrap_or_else(|e| e.into_inner()).insert(name.to_string(), bytes);
    });
    let job = Job {
        project: p,
        footage,
        expr: None,
        accel: None,
        comp: cid,
        settings: &settings,
        output: &om,
        path: "/mem/out.mp4",
        sink: Some(&*sink),
        options: Default::default(),
        nested_switches: true,
    };
    let r = export(&job, &mut |_| true).expect("export");
    let bytes = files.lock().unwrap_or_else(|e| e.into_inner()).values().next().cloned().expect("a file");
    (bytes, r.timings.expect("timings"))
}

/// A 4.8 s (48-frame) sequence of two clips of the take: 0-2.4 s from its start, then 2.4-4.8 s
/// from 3 s in.
fn two_clips(f: &Footage) -> (Project, ItemId) {
    let mut p = Project::default();
    let item = p.add_item("take.mp4", Default::default(), None, ItemKind::Footage(f.clone()));
    let mut comp = Comp::new(W, H, fps(), secs(4.8));
    for (start, src) in [(0.0, 0.0), (2.4, 3.0)] {
        let mut l = build::layer(&mut p, &comp, "take", LayerSource::Footage { item }, (W, H), Some(secs(6.0)));
        l.start_time = secs(start - src);
        l.in_point = secs(start);
        l.out_point = secs(start + 2.4);
        comp.layers.push(l);
    }
    let cid = p.add_item("Seq", Default::default(), None, ItemKind::Comp(comp.into()));
    (p, cid)
}

/// 48 frames of a two-clip sequence: each source frame decoded once (no copies), by at most
/// three decoders, many of them ahead of the renders; the file is byte for byte the one exported
/// without decode-ahead. three, not two: the pool gives one file up to
/// `MAX_CURSORS` (3) decoders, and workers racing across the cut (a leader already in the second
/// clip, a straggler still in the first, which a loaded machine produces in 5 to 20 runs in 100 here)
/// open the third; `media::pool` `workers_racing_across_a_cut_open_at_most_the_cap` pins it.
#[test]
fn decode_ahead_decodes_each_frame_once_and_changes_no_byte() {
    let _t = turn();
    let (_, f) = take();
    let (p, cid) = two_clips(f);
    let mut out = vec![];
    for on in [false, true] {
        set_decode_ahead(on);
        let pool = MediaPool::new();
        let (bytes, t) = h264(&p, cid, &pool);
        let d = t.decode.expect("the pool counts");
        assert_eq!(d.decoded, 48, "each frame decoded once (decode-ahead {on}): {d:?}");
        assert!(d.opened <= 3, "at most three decoders (the pool's cursor cap): {d:?}");
        if on {
            // (how many of the 48 the thread wins is a race with the renders, and
            // on a loaded machine it can be none: `decode_ahead_frames_are_found_by_the_renders`
            // holds the renders back instead.)
            assert!(d.ahead_hits <= d.ahead, "{d:?}");
        } else {
            assert_eq!(d.ahead, 0, "{d:?}");
        }
        out.push(bytes);
    }
    set_decode_ahead(true);
    assert!(out[0] == out[1], "the same file with and without decode-ahead");
}

/// The decode-ahead thread decodes the frames asked for, in order, before any
/// render asks (the renders wait for the thread, not the other way round), and each render read
/// then finds its frame there: every read a hit. (Decoding each frame once is the 48-frame test's.)
#[test]
fn decode_ahead_frames_are_found_by_the_renders() {
    let (bytes, f) = take();
    let pool = MediaPool::new();
    let path = "/mem/ahead.mp4".to_string();
    pool.add_bytes(&path, bytes.clone().into());
    let movie = Footage { path, ..f.clone() };
    let item = Project::default().add_item("ahead.mp4", Default::default(), None, ItemKind::Footage(movie.clone()));
    let times: Vec<Tick> = (0..20).map(|k| fps().tick_of(k)).collect();
    pool.decode_ahead(&movie, &times, 0, None, FloatCurve::Srgb);
    let t0 = Instant::now();
    while pool.decode_counters().map_or(0, |d| d.ahead) < 20 && t0.elapsed() < Duration::from_secs(30) {
        std::thread::sleep(Duration::from_millis(20));
    }
    for t in &times {
        assert!(pool.frame(item, &movie, *t).is_some(), "{t:?}");
    }
    let d = pool.decode_counters().expect("the pool counts");
    assert_eq!((d.ahead, d.ahead_hits), (20, 20), "{d:?}");
    // Each of the 20 decoded once (by the thread); the 21st decode is this plain
    // (non-rayon) thread's own sequential read-ahead of frame 20 (`Inner::prefetch`), which an
    // export's renders (rayon workers) never start.
    let st = pool.stats();
    assert_eq!((st.misses, st.prefetched, d.decoded), (20, 1, 21), "{d:?}");
    // (the thread ends once idle)
    pool.decode_ahead(&movie, &[], 0, None, FloatCurve::Srgb);
}

/// A cancelled export leaves no decode-ahead thread behind once they are idle (5 s).
#[test]
fn a_cancelled_export_leaves_no_decode_ahead_thread() {
    let _t = turn();
    set_decode_ahead(true);
    let (_, f) = take();
    let (p, cid) = two_clips(f);
    let pool = MediaPool::new();
    let settings = RenderSettings { time_span: TimeSpan::LengthOfComp, ..Default::default() };
    let om = mp4();
    let sink: Box<Sink> = Box::new(|_: &str, _: Vec<u8>| {});
    let job = Job {
        project: &p,
        footage: &pool,
        expr: None,
        accel: None,
        comp: cid,
        settings: &settings,
        output: &om,
        path: "/mem/out.mp4",
        sink: Some(&*sink),
        options: Default::default(),
        nested_switches: true,
    };
    let r = export(&job, &mut |pr| pr.done < 10);
    assert!(matches!(r, Err(ExportError::Cancelled)), "{:?}", r.map(|r| r.frames));
    let t0 = Instant::now();
    while pool.decode_ahead_threads() > 0 && t0.elapsed() < Duration::from_secs(10) {
        std::thread::sleep(Duration::from_millis(100));
    }
    assert_eq!(pool.decode_ahead_threads(), 0, "every decode-ahead thread ended");
}

/// Ten movies asked for at once: at most `MAX_OPEN_MOVIES` (8) threads and open movies; the
/// rest are dropped (their renders decode them).
#[test]
fn decode_ahead_respects_the_open_movie_limit() {
    let (bytes, f) = take();
    let pool = MediaPool::new();
    let movies: Vec<Footage> = (0..10)
        .map(|i| {
            let path = format!("/mem/m{i}.mp4");
            pool.add_bytes(&path, bytes.clone().into());
            Footage { path, ..f.clone() }
        })
        .collect();
    let times: Vec<Tick> = (0..20).map(|k| fps().tick_of(k)).collect();
    for m in &movies {
        pool.decode_ahead(m, &times, 0, None, FloatCurve::Srgb);
        assert!(pool.decode_ahead_threads() <= 8);
    }
    let t0 = Instant::now();
    let mut most = 0;
    while (pool.decode_ahead_threads() > 0 || most == 0) && t0.elapsed() < Duration::from_secs(10) {
        let s = pool.stats();
        assert!(s.open_movies <= 8, "{s:?}");
        most = most.max(s.open_movies);
        std::thread::sleep(Duration::from_millis(20));
    }
    let ahead = pool.decode_counters().map_or(0, |d| d.ahead);
    assert!(most > 0 && ahead > 0 && ahead <= 8 * 20, "{ahead} {:?}", pool.stats());
}

/// A 2 s, 10 fps HEVC Main 10 movie (10-bit frames, as a TV show
/// clip) from a 16 bpc comp, made once per test binary run: its probed footage (in the temp folder).
fn ten_bit_take() -> &'static Footage {
    static TAKE: std::sync::OnceLock<Footage> = std::sync::OnceLock::new();
    TAKE.get_or_init(|| {
        let mut p = Project::default();
        p.settings.bit_depth = effectcraft_project::BitDepth::Bpc16;
        let mut comp = Comp::new(W, H, fps(), secs(2.0));
        comp.background = [0.1, 0.2, 0.4];
        let sid = p.add_item("Solid", Label::Red, None, ItemKind::Solid(Solid { color: [1.0, 0.5, 0.0], width: 16, height: H, pixel_aspect: 1.0 }));
        let mut l = build::layer(&mut p, &comp, "Solid", LayerSource::Solid { item: sid }, (16, H), None);
        l.props.prop_mut("transform/position").expect("position").keys =
            vec![Keyframe::new(Tick::ZERO, Value::Vec3([0.0, 24.0, 0.0])), Keyframe::new(secs(2.0), Value::Vec3([64.0, 24.0, 0.0]))];
        comp.layers.push(l);
        let cid = p.add_item("Take", Default::default(), None, ItemKind::Comp(comp.into()));
        let dir = std::env::temp_dir().join(format!("ec-2643p6-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("mkdir");
        let path = dir.join("ten.mp4").to_string_lossy().to_string();
        let mut om = OutputModule::for_format(OutputFormat::Hevc);
        om.audio = AudioOutput::Off;
        om.codec.profile = effectcraft_export::render_queue::CodecProfile::Main10;
        let settings = RenderSettings { time_span: TimeSpan::LengthOfComp, ..Default::default() };
        let job = Job {
            project: &p,
            footage: &effectcraft_render::NoFootage,
            expr: None,
            accel: None,
            comp: cid,
            settings: &settings,
            output: &om,
            path: &path,
            sink: None,
            options: Default::default(),
            nested_switches: true,
        };
        let r = export(&job, &mut |_| true).expect("export the 10-bit take");
        effectcraft_media::probe(std::path::Path::new(&r.path)).expect("probe the 10-bit take")
    })
}

/// A 10-bit movie has no 8-bit frames: frames asked for ahead as 8-bit levels
/// (`AHEAD_LEVELS8`: a movie with an effect at 8 bpc) are kept as the float frames the renders
/// then read, and each source frame is decoded once however many output frames show it (a
/// 23.976 fps clip in a 30 fps sequence shows some twice; each export worker's plan asks for the
/// next frames again). Before, the thread found nothing under the 8-bit key and decoded the frame
/// again for every request: a 150 s export decoded 4356 frames instead of about 2900.
#[test]
fn a_ten_bit_movie_asked_for_as_8_bit_levels_is_decoded_once_a_frame() {
    let f = ten_bit_take();
    let pool = MediaPool::new();
    let item = Project::default().add_item("ten.mp4", Default::default(), None, ItemKind::Footage(f.clone()));
    // Frames 0-9, each asked for twice (the second time half a frame later, as another output
    // frame showing the same source frame).
    let half = Tick::from_seconds_f64(0.05);
    let times: Vec<Tick> = (0..10).flat_map(|k| [fps().tick_of(k), fps().tick_of(k) + half]).collect();
    pool.decode_ahead(f, &times, effectcraft_render::AHEAD_LEVELS8, None, FloatCurve::Srgb);
    // (the thread ends once its queue is done and it has been idle for 5 s)
    let t0 = Instant::now();
    while (pool.decode_ahead_threads() > 0 || pool.decode_counters().map_or(0, |d| d.ahead) == 0) && t0.elapsed() < Duration::from_secs(60) {
        std::thread::sleep(Duration::from_millis(50));
    }
    let d = pool.decode_counters().expect("the pool counts");
    assert_eq!(d.ahead, 10, "each of the 10 frames decoded ahead once: {d:?}");
    for t in &times {
        assert!(pool.frame8(item, f, *t, FloatCurve::Srgb).is_none(), "no 8-bit frame of a 10-bit movie");
        assert!(pool.frame(item, f, *t).is_some(), "{t:?}");
    }
    let d = pool.decode_counters().expect("the pool counts");
    assert_eq!(d.ahead_hits, 10, "the renders' float reads find the frames decoded ahead: {d:?}");
}

/// The 10-bit take under a colour effect in an 8 bpc comp (planned as
/// 8-bit levels, `AHEAD_LEVELS8`, but read as float frames): the file is byte for byte the one
/// exported without decode-ahead (whose reads are those of earlier versions), and its 20 frames are decoded
/// once each (21 at most: a render that waited for the thread's first frame, before the movie was
/// known to be 10-bit, decodes its own; in earlier versions 21 to 24, here 20 in 30 runs of 30).
#[test]
fn a_ten_bit_movie_with_an_effect_exports_the_same_bytes_with_decode_ahead() {
    let _t = turn();
    let f = ten_bit_take();
    let mut p = Project::default();
    let item = p.add_item("ten.mp4", Default::default(), None, ItemKind::Footage(f.clone()));
    let len = secs(2.0);
    let mut comp = Comp::new(W, H, fps(), len);
    let mut l = build::layer(&mut p, &comp, "ten", LayerSource::Footage { item }, (W, H), Some(len));
    let spec = effectcraft_effects::find("ec.color.tint").expect("effect");
    let mut next = p.next_id;
    let fx = effectcraft_effects::instantiate(spec, &mut build::Ids(&mut next), spec.name, [f64::from(W), f64::from(H)]);
    p.next_id = next;
    l.props.sub_mut("effects").expect("effects").children.push(fx.into());
    comp.layers.push(l);
    let cid = p.add_item("Comp", Default::default(), None, ItemKind::Comp(comp.into()));
    let mut out = vec![];
    for on in [false, true] {
        set_decode_ahead(on);
        let pool = MediaPool::new();
        let (bytes, t) = h264(&p, cid, &pool);
        let d = t.decode.expect("the pool counts");
        assert!(d.decoded <= 21, "each frame decoded about once (decode-ahead {on}): {d:?}");
        out.push(bytes);
    }
    set_decode_ahead(true);
    assert!(out[0] == out[1], "the same file with and without decode-ahead");
}
