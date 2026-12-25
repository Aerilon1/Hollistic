//! The frame cache keeps movie frames as decoded (and stills' 8- / 16-bit
//! pixels), converting them again on a hit: a hit's picture is bit for bit a miss's, the budget
//! holds several times more frames, and the hot set stays at its size.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use effectcraft_media::MediaPool;
use effectcraft_project::{AlphaMode, Footage, FootageKind, ItemId};
use effectcraft_raster::Image;
use effectcraft_render::{FloatCurve, FootageSource};
use effectcraft_time::{FrameRate, TICKS_PER_SECOND, Tick};
use filmcraft_color::ColorInfo;
use filmcraft_frame::AudioBuffer;
use filmcraft_frame::{Chroma, PixelData, VideoFrame};
use filmcraft_media::{FrameRequest, MediaInfo, MediaKind, MediaSource, VideoStreamInfo};
use image::metadata::Orientation;

const RATE: FrameRate = FrameRate::FPS_24;

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Yuv420x8,
    Yuv422x10,
    Rgba8,
    Float,
}

/// A movie whose frame `i` is made of pseudo-random samples seeded by `i`.
struct Synth {
    info: MediaInfo,
    kind: Kind,
    w: u32,
    h: u32,
    reads: AtomicU64,
}

fn noise(seed: u64, n: usize, max: u32) -> impl Iterator<Item = u32> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n).map(move |_| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (x % u64::from(max + 1)) as u32
    })
}

impl Synth {
    fn new(kind: Kind, w: u32, h: u32) -> Arc<Self> {
        let video = VideoStreamInfo {
            width: w,
            hdr: None,
            height: h,
            frame_rate: filmcraft_time::FrameRate { num: RATE.num, den: RATE.den },
            par: (1, 1),
            codec: String::new(),
            pixel_format: String::new(),
            color: ColorInfo::REC709,
            has_alpha: false,
            bitrate: None,
        };
        let info = MediaInfo {
            name: "synth".into(),
            kind: MediaKind::Movie,
            duration: filmcraft_time::Tick(10 * TICKS_PER_SECOND),
            video: Some(video),
            audio_streams: vec![],
            container: String::new(),
            start_timecode: None,
            file_size: None,
        };
        Arc::new(Self { info, kind, w, h, reads: AtomicU64::new(0) })
    }

    fn frame(&self, i: u64) -> VideoFrame {
        let (w, h) = (self.w as usize, self.h as usize);
        let data = match self.kind {
            Kind::Yuv420x8 | Kind::Yuv422x10 => {
                let (cw, ch) = if self.kind == Kind::Yuv420x8 { (w / 2, h / 2) } else { (w / 2, h) };
                if self.kind == Kind::Yuv420x8 {
                    let p = |s, n| Arc::new(noise(i * 3 + s, n, 255).map(|v| v as u8).collect::<Vec<_>>());
                    PixelData::Yuv8 { planes: [p(0, w * h), p(1, cw * ch), p(2, cw * ch)], chroma: Chroma::C420, alpha: None }
                } else {
                    let p = |s, n| Arc::new(noise(i * 3 + s, n, 1023).map(|v| v as u16).collect::<Vec<_>>());
                    PixelData::Yuv16 { planes: [p(0, w * h), p(1, cw * ch), p(2, cw * ch)], chroma: Chroma::C422, bits: 10, alpha: None }
                }
            }
            Kind::Rgba8 => PixelData::Rgba8(Arc::new(noise(i, w * h * 4, 255).map(|v| v as u8).collect())),
            Kind::Float => PixelData::RgbaF32(Arc::new(noise(i, w * h * 4, 4000).map(|v| v as f32 / 1000.0).collect())),
        };
        VideoFrame { width: self.w, height: self.h, data, color: ColorInfo::REC709, par: (1, 1), pts: filmcraft_time::Tick(0) }
    }
}

impl MediaSource for Synth {
    fn info(&self) -> &MediaInfo {
        &self.info
    }
    fn video_frame(&self, req: FrameRequest) -> filmcraft_media::Result<Arc<VideoFrame>> {
        self.reads.fetch_add(1, Ordering::Relaxed);
        let i = (i128::from(req.time.0) * i128::from(RATE.num) / (i128::from(TICKS_PER_SECOND) * i128::from(RATE.den))).max(0) as u64;
        Ok(Arc::new(self.frame(i)))
    }
    fn audio(&self, _start: i64, frames: usize, sample_rate: u32) -> filmcraft_media::Result<AudioBuffer> {
        Ok(AudioBuffer::silence(sample_rate, 2, frames))
    }
}

/// A pool playing `src` as `path` (shown with `turn`) and the footage item for it.
fn movie(pool: &MediaPool, path: &str, src: &Arc<Synth>, turn: Orientation, alpha: AlphaMode) -> Footage {
    pool.test_install_source(path, src.clone(), turn);
    let (w, h) = if matches!(turn, Orientation::Rotate90 | Orientation::Rotate270) { (src.h, src.w) } else { (src.w, src.h) };
    Footage {
        path: path.into(),
        kind: FootageKind::Video,
        width: w,
        height: h,
        has_video: true,
        frame_rate: RATE,
        duration: Tick(10 * TICKS_PER_SECOND),
        alpha,
        ..Default::default()
    }
}

fn same(a: &Image, b: &Image) -> bool {
    a.width == b.width
        && a.height == b.height
        && a.data.len() == b.data.len()
        && a.data.iter().zip(&b.data).all(|(x, y)| x.map(f32::to_bits) == y.map(f32::to_bits))
}

/// The picture of `f` at frame `n`: a miss, the hot set's, a hit converted again, and the
/// compact cache off (today's pictures) all agree bit for bit.
fn hit_equals_miss(pool: &MediaPool, off: &MediaPool, f: &Footage, n: i64, float: FloatCurve) {
    let t = RATE.tick_of(n);
    let get = |p: &MediaPool| p.frame_with(ItemId(1), f, t, None, float).expect("frame");
    let miss = get(pool);
    let hot = get(pool);
    pool.test_drop_hot();
    let before = pool.stats().converted;
    let hit = get(pool);
    let reference = get(off);
    assert!(same(&miss, &hot) && same(&miss, &hit) && same(&miss, &reference), "{} frame {n} {float:?}", f.path);
    let st = pool.stats();
    assert!(st.hits >= 2, "{st:?}");
    if before < st.converted {
        assert!(!Arc::ptr_eq(&miss, &hit), "made again");
    }
}

fn pools() -> (MediaPool, MediaPool) {
    let off = MediaPool::new();
    off.set_compact_frames(false);
    (MediaPool::new(), off)
}

#[test]
fn movie_hits_are_bit_for_bit_misses() {
    for (kind, alpha) in [
        (Kind::Yuv420x8, AlphaMode::Ignore),
        (Kind::Yuv422x10, AlphaMode::Straight),
        (Kind::Rgba8, AlphaMode::Straight),
        (Kind::Rgba8, AlphaMode::Premultiplied),
    ] {
        let (pool, off) = pools();
        let src = Synth::new(kind, 64, 48);
        let f = movie(&pool, "/synth/a.mp4", &src, Orientation::NoTransforms, alpha);
        movie(&off, "/synth/a.mp4", &src, Orientation::NoTransforms, alpha);
        for n in [0, 5, 17] {
            hit_equals_miss(&pool, &off, &f, n, FloatCurve::Srgb);
        }
        assert!(pool.stats().converted >= 3, "hits made their picture from the planes");
    }
}

#[test]
fn a_rotated_movie_hit_is_turned_like_its_miss() {
    let (pool, off) = pools();
    let src = Synth::new(Kind::Yuv420x8, 64, 32);
    let f = movie(&pool, "/synth/phone.mp4", &src, Orientation::Rotate90, AlphaMode::Ignore);
    movie(&off, "/synth/phone.mp4", &src, Orientation::Rotate90, AlphaMode::Ignore);
    hit_equals_miss(&pool, &off, &f, 3, FloatCurve::Srgb);
    let img = pool.frame_at(&f, RATE.tick_of(3)).expect("frame");
    assert_eq!((img.width, img.height), (32, 64), "shown upright");
}

#[test]
fn float_frames_hit_equal_miss_under_each_curve() {
    for float in [FloatCurve::Srgb, FloatCurve::Linear, FloatCurve::Gamma24] {
        let (pool, off) = pools();
        let src = Synth::new(Kind::Float, 32, 16);
        let f = movie(&pool, "/synth/float.mov", &src, Orientation::NoTransforms, AlphaMode::Straight);
        movie(&off, "/synth/float.mov", &src, Orientation::NoTransforms, AlphaMode::Straight);
        hit_equals_miss(&pool, &off, &f, 2, float);
    }
    // A float OpenEXR still (kept as its picture) under each curve.
    let px: Vec<f32> = noise(7, 8 * 4 * 4, 3000).map(|v| v as f32 / 1000.0).collect();
    let img = image::DynamicImage::ImageRgba32F(image::ImageBuffer::from_raw(8, 4, px).expect("buffer"));
    let mut bytes = std::io::Cursor::new(Vec::new());
    img.write_to(&mut bytes, image::ImageFormat::OpenExr).expect("exr");
    let bytes: Arc<[u8]> = bytes.into_inner().into();
    for float in [FloatCurve::Srgb, FloatCurve::Linear, FloatCurve::Gamma24] {
        let (pool, off) = pools();
        for p in [&pool, &off] {
            p.add_bytes("/s/float.exr", bytes.clone());
        }
        let f = Footage { path: "/s/float.exr".into(), kind: FootageKind::Still, width: 8, height: 4, has_video: true, ..Default::default() };
        hit_equals_miss(&pool, &off, &f, 0, float);
        assert_eq!(pool.stats().converted, 0, "OpenEXR stays a picture");
    }
}

#[test]
fn png_still_hits_are_bit_for_bit_misses() {
    for sixteen in [false, true] {
        let raw: Vec<u32> = noise(u64::from(sixteen), 24 * 16 * 4, 255).collect();
        let img = if sixteen {
            image::DynamicImage::ImageRgba16(image::ImageBuffer::from_raw(24, 16, raw.iter().map(|v| (v * 257) as u16).collect()).expect("buffer"))
        } else {
            image::DynamicImage::ImageRgba8(image::ImageBuffer::from_raw(24, 16, raw.iter().map(|v| *v as u8).collect()).expect("buffer"))
        };
        let mut bytes = std::io::Cursor::new(Vec::new());
        img.write_to(&mut bytes, image::ImageFormat::Png).expect("png");
        let bytes: Arc<[u8]> = bytes.into_inner().into();
        let (pool, off) = pools();
        for p in [&pool, &off] {
            p.add_bytes("/s/seq1.png", bytes.clone());
        }
        // (an image sequence's frame: a single still stays its picture, see below)
        let f = Footage {
            path: "/s/seq1.png".into(),
            kind: FootageKind::Sequence,
            sequence: vec!["/s/seq1.png".into()],
            width: 24,
            height: 16,
            has_video: true,
            frame_rate: RATE,
            duration: RATE.tick_of(1),
            alpha: AlphaMode::Straight,
            ..Default::default()
        };
        hit_equals_miss(&pool, &off, &f, 0, FloatCurve::Srgb);
        assert_eq!(pool.stats().converted, 1, "the frame's pixels are kept, converted on the hit");
    }
}

/// A still (one file, read by every frame of its layers) stays its picture. Kept as
/// pixels it left the 4-picture hot set as soon as a comp read five or more frames per frame, so
/// it was converted again on nearly every read, and as a new picture each time the GPU uploaded
/// it again.
#[test]
fn a_still_stays_its_picture_among_other_frames() {
    let img = image::DynamicImage::ImageRgba8(image::ImageBuffer::from_raw(24, 16, noise(3, 24 * 16 * 4, 255).map(|v| v as u8).collect()).expect("buffer"));
    let mut bytes = std::io::Cursor::new(Vec::new());
    img.write_to(&mut bytes, image::ImageFormat::Png).expect("png");
    let pool = MediaPool::new();
    pool.set_read_ahead(false);
    pool.add_bytes("/s/logo.png", bytes.into_inner().into());
    let still = Footage { path: "/s/logo.png".into(), kind: FootageKind::Still, width: 24, height: 16, has_video: true, ..Default::default() };
    let src = Synth::new(Kind::Yuv420x8, 64, 48);
    let f = movie(&pool, "/synth/d.mp4", &src, Orientation::NoTransforms, AlphaMode::Ignore);
    let first = pool.frame_at(&still, Tick(0)).expect("still");
    for n in 0..3 {
        for k in 0..6 {
            pool.frame_at(&f, RATE.tick_of(n * 6 + k)).expect("frame");
        }
        let again = pool.frame_at(&still, Tick(0)).expect("still");
        assert!(Arc::ptr_eq(&first, &again), "the same picture (one GPU upload)");
    }
    assert_eq!(pool.stats().converted, 0, "{:?}", pool.stats());
}

#[test]
fn the_budget_holds_eight_times_more_420_frames() {
    let (w, h) = (640u32, 360u32);
    let picture = w as usize * h as usize * 16 + 64;
    let (pool, off) = pools();
    for p in [&pool, &off] {
        p.set_budget(4 * picture);
        p.set_read_ahead(false); // (its thread reads frames of its own)
    }
    let src = Synth::new(Kind::Yuv420x8, w, h);
    let f = movie(&pool, "/synth/b.mp4", &src, Orientation::NoTransforms, AlphaMode::Ignore);
    movie(&off, "/synth/b.mp4", &src, Orientation::NoTransforms, AlphaMode::Ignore);
    for n in 0..48 {
        for p in [&pool, &off] {
            p.frame_at(&f, RATE.tick_of(n)).expect("frame");
        }
        assert!(pool.stats().hot_frames <= 4, "the hot set stays at its size");
    }
    let (on, before) = (pool.stats(), off.stats());
    assert_eq!(before.frames, 4, "{before:?}");
    assert!(on.frames >= 8 * before.frames, "{on:?}");
    assert!(on.bytes <= pool.budget(), "compact bytes within the budget: {on:?}");
    assert_eq!(on.hot_frames, 4);
    assert_eq!(on.hot_bytes, 4 * (picture - 64), "the hot set is counted apart");
    // Replaying the cached stretch reads no frame again; hits convert, the hot set stays at 4.
    let reads = src.reads.load(Ordering::Relaxed);
    for n in 40..48 {
        pool.frame_at(&f, RATE.tick_of(n)).expect("frame");
        assert!(pool.stats().hot_frames <= 4);
    }
    assert_eq!(src.reads.load(Ordering::Relaxed), reads, "all hits");
    assert!(pool.stats().converted >= 4, "{:?}", pool.stats());
}

#[test]
fn a_frame_evicted_while_held_stays_valid() {
    let pool = MediaPool::new();
    let src = Synth::new(Kind::Yuv420x8, 64, 48);
    let f = movie(&pool, "/synth/c.mp4", &src, Orientation::NoTransforms, AlphaMode::Ignore);
    let held = pool.frame_at(&f, RATE.tick_of(1)).expect("frame");
    let copy = Image { width: held.width, height: held.height, data: held.data.clone() };
    pool.set_budget(0);
    for n in 2..12 {
        pool.frame_at(&f, RATE.tick_of(n)).expect("frame");
    }
    assert_eq!(pool.stats().frames, 1);
    assert!(same(&held, &copy), "the render's frame is untouched");
    assert!(same(&pool.frame_at(&f, RATE.tick_of(1)).expect("frame"), &copy), "decoded again, the same");
}

/// Item 1's measurement (ignored: it reads the perf harness's takes): play `frames` frames of
/// each movie in `EFFECTCRAFT_BENCH_MOVIES` (`path:frames;…`) twice at the default 1 GiB budget,
/// compact cache on and off in turn (no read-ahead), and print frames held, hit rate and ms per frame per pass.
/// `cargo test -p effectcraft-media --profile gate --test it compact::bench_ -- --ignored --nocapture`
#[test]
#[ignore = "reads EFFECTCRAFT_BENCH_MOVIES"]
fn bench_two_passes_compact_on_and_off() {
    let Ok(list) = std::env::var("EFFECTCRAFT_BENCH_MOVIES") else { return };
    for item in list.split(';').filter(|s| !s.is_empty()) {
        let (path, frames) = item.rsplit_once(':').map_or((item, 120), |(p, n)| (p, n.parse().unwrap_or(120)));
        let f = effectcraft_media::probe(std::path::Path::new(path)).expect("probe");
        for round in 0..3 {
            for compact in [false, true] {
                let pool = MediaPool::new();
                pool.set_compact_frames(compact);
                pool.set_read_ahead(false); // (the viewer's frame workers never read ahead)
                let mut line = format!("{} {}x{} round {round} compact {compact:5}:", path.rsplit(['/', '\\']).next().unwrap_or(path), f.width, f.height);
                for pass in 1..=2 {
                    let before = pool.stats();
                    let started = std::time::Instant::now();
                    for n in 0..frames {
                        pool.frame_at(&f, f.frame_rate.tick_of(n)).expect("frame");
                    }
                    let ms = started.elapsed().as_secs_f64() * 1000.0 / frames as f64;
                    let st = pool.stats();
                    let (hits, misses) = (st.hits - before.hits, st.misses - before.misses);
                    let conv = if st.converted > before.converted {
                        (st.convert_us - before.convert_us) as f64 / 1000.0 / (st.converted - before.converted) as f64
                    } else {
                        0.0
                    };
                    line += &format!(
                        " | pass {pass}: {ms:6.2} ms/frame, hits {:5.1} %, held {} ({} MB), convert {conv:.2} ms/hit",
                        100.0 * hits as f64 / (hits + misses).max(1) as f64,
                        st.frames,
                        st.bytes >> 20
                    );
                }
                println!("{line}");
            }
        }
    }
}
