//! Hollistic: a variable-frame-rate movie is noticed when it is probed, and its frames are
//! found by their real start times. The fixture is made here: a 16×16 Motion JPEG MOV whose eight
//! frames last different times, each a lighter grey than the one before.

use std::io::Cursor;

use craft_media::isobmff::{Brand, Mp4Writer, SampleEntry, TrackConfig, WriteSample, WriterOptions};
use effectcraft_media::MediaPool;
use effectcraft_project::ItemId;
use effectcraft_render::FootageSource;
use effectcraft_time::Tick;

/// Frame lengths in 1/600 s: frames start at 0, 20, 40, 103, 113, 123, 243 and 263 (the movie
/// ends at 300, half a second). Most frames last 20 (30 fps), so the movie's frame rate reads 30.
const LENGTHS: [u32; 8] = [20, 20, 63, 10, 10, 120, 20, 37];

fn starts() -> Vec<u32> {
    LENGTHS
        .iter()
        .scan(0, |at, d| {
            let s = *at;
            *at += d;
            Some(s)
        })
        .collect()
}

fn movie(lengths: &[u32]) -> Vec<u8> {
    let mut w = Mp4Writer::new(Cursor::new(Vec::new()), WriterOptions::new(Brand::Mov)).expect("writer");
    let v = w.add_track(TrackConfig::new(SampleEntry::jpeg(16, 16), 600)).expect("video track");
    for (k, d) in lengths.iter().enumerate() {
        let level = 20 + 30 * k as u8;
        let mut jpeg = Vec::new();
        image::RgbImage::from_pixel(16, 16, image::Rgb([level; 3])).write_to(&mut Cursor::new(&mut jpeg), image::ImageFormat::Jpeg).expect("jpeg");
        w.write_sample(v, WriteSample { data: &jpeg, duration: *d, composition_offset: 0, is_sync: true }).expect("frame");
    }
    w.finish_faststart().expect("finish").into_inner()
}

fn grey(pool: &MediaPool, f: &effectcraft_project::Footage, units: u32) -> f32 {
    let img = pool.frame(ItemId(1), f, Tick::from_units(i64::from(units), 600)).expect("frame");
    img.data.iter().map(|p| p[1]).sum::<f32>() / img.data.len().max(1) as f32
}

#[test]
fn variable_frame_rate_frames_are_found_by_their_real_times() {
    let dir = std::env::temp_dir().join(format!("hollistic-vfr-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("mkdir");
    let path = dir.join("vfr.mov");
    std::fs::write(&path, movie(&LENGTHS)).expect("write");
    let f = effectcraft_media::probe(&path).expect("probe");
    assert!(f.vfr, "the uneven frames are noticed");
    assert!((f.frame_rate.as_f64() - 30.0).abs() < 0.01, "{:?}", f.frame_rate);
    assert!((f.duration.seconds() - 0.5).abs() < 0.01, "{}", f.duration.seconds());
    let times = effectcraft_media::vfr::frame_times(&f.path).expect("frame times");
    assert_eq!(times.len(), 8);

    let pool = MediaPool::new();
    // Each frame in the middle of its time: eight greys, lighter and lighter.
    let s = starts();
    let refs: Vec<f32> = s.iter().zip(LENGTHS).map(|(a, d)| grey(&pool, &f, a + d / 2)).collect();
    assert!(refs.windows(2).all(|w| w[1] > w[0] + 0.03), "{refs:?}");
    let which = |g: f32| refs.iter().enumerate().min_by(|a, b| (a.1 - g).abs().total_cmp(&(b.1 - g).abs())).map(|(k, _)| k).unwrap();
    // (time in 1/600 s, the frame shown then)
    for (at, want) in
        [(0, 0), (19, 0), (24, 1), (60, 2), (101, 2), (102, 2), (103, 3), (108, 3), (120, 4), (180, 5), (242, 5), (252, 6), (270, 7), (299, 7), (900, 7)]
    {
        assert_eq!(which(grey(&pool, &f, at)), want, "at {at}/600 s");
    }

    // A steady movie is not variable.
    let steady = dir.join("steady.mov");
    std::fs::write(&steady, movie(&[20; 8])).expect("write");
    let g = effectcraft_media::probe(&steady).expect("probe");
    assert!(!g.vfr);
    assert!(effectcraft_media::vfr::frame_times(&g.path).is_none());
    let _ = std::fs::remove_dir_all(&dir);
}

// The movie reader's own timeline and the pool's cache.

/// [`movie`] with every picture `delay` (1/600 s) after its decode time and no edit list (a
/// B-frame stream written without `elst`), and a silent PCM track from 0 s beside it.
fn late_movie(lengths: &[u32], delay: i32) -> Vec<u8> {
    use craft_media::isobmff::PcmConfig;
    let mut w = Mp4Writer::new(Cursor::new(Vec::new()), WriterOptions::new(Brand::Mov)).expect("writer");
    let v = w.add_track(TrackConfig::new(SampleEntry::jpeg(16, 16), 600)).expect("video track");
    let pcm = PcmConfig { bits: 16, float: false, big_endian: false, signed: true, channels: 1, sample_rate: 8000.0 };
    let a = w.add_track(TrackConfig::new(SampleEntry::pcm(pcm), 8000)).expect("audio track");
    for (k, d) in lengths.iter().enumerate() {
        let level = 20 + 30 * k as u8;
        let mut jpeg = Vec::new();
        image::RgbImage::from_pixel(16, 16, image::Rgb([level; 3])).write_to(&mut Cursor::new(&mut jpeg), image::ImageFormat::Jpeg).expect("jpeg");
        w.write_sample(v, WriteSample { data: &jpeg, duration: *d, composition_offset: delay, is_sync: true }).expect("frame");
    }
    let silence = vec![0u8; 2 * 4000];
    w.write_sample(a, WriteSample { data: &silence, duration: 4000, composition_offset: 0, is_sync: true }).expect("sound");
    w.finish_faststart().expect("finish").into_inner()
}

/// The greys of the eight frames, each read in the middle of its time from the plain fixture.
fn reference_greys(dir: &std::path::Path) -> Vec<f32> {
    let path = dir.join("plain.mov");
    std::fs::write(&path, movie(&LENGTHS)).expect("write");
    let f = effectcraft_media::probe(&path).expect("probe");
    let pool = MediaPool::new();
    let refs: Vec<f32> = starts().iter().zip(LENGTHS).map(|(a, d)| grey(&pool, &f, a + d / 2)).collect();
    assert!(refs.windows(2).all(|w| w[1] > w[0] + 0.03), "{refs:?}");
    refs
}

fn nearest(refs: &[f32], g: f32) -> usize {
    refs.iter().enumerate().min_by(|a, b| (a.1 - g).abs().total_cmp(&(b.1 - g).abs())).map_or(usize::MAX, |(k, _)| k)
}

#[test]
fn a_late_picture_without_an_edit_list_keeps_its_delay_after_the_sound() {
    let dir = std::env::temp_dir().join(format!("hollistic-2638-vfr-late-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("mkdir");
    let refs = reference_greys(&dir);
    let path = dir.join("late.mov");
    std::fs::write(&path, late_movie(&LENGTHS, 40)).expect("write");
    let f = effectcraft_media::probe(&path).expect("probe");
    assert!(f.vfr && f.has_audio, "{f:?}");
    let pool = MediaPool::new();
    for (k, (s, d)) in starts().iter().zip(LENGTHS).enumerate() {
        let at = 40 + s + d / 2;
        assert_eq!(nearest(&refs, grey(&pool, &f, at)), k, "at {at}/600 s");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn real_time_and_conformed_frames_of_one_movie_are_cached_apart() {
    let dir = std::env::temp_dir().join(format!("hollistic-2638-vfr-conform-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("mkdir");
    let refs = reference_greys(&dir);
    let path = dir.join("vfr.mov");
    std::fs::write(&path, movie(&LENGTHS)).expect("write");
    let f = effectcraft_media::probe(&path).expect("probe");
    assert!(f.vfr);
    let conformed = effectcraft_project::Footage { frame_rate: effectcraft_time::FrameRate::new(15, 1), native_rate: Some(f.frame_rate), ..f.clone() };
    let at = effectcraft_time::FrameRate::new(15, 1).tick_of(3);
    let fresh = nearest(&refs, MediaPool::new().frame(ItemId(1), &conformed, at).map_or(-1.0, |i| i.data[0][1]));
    let pool = MediaPool::new();
    assert_eq!(nearest(&refs, grey(&pool, &f, 108)), 3, "real frame 3");
    let after = nearest(&refs, pool.frame(ItemId(1), &conformed, at).map_or(-1.0, |i| i.data[0][1]));
    assert_eq!(after, fresh, "the conformed frame doesn't depend on what the real-time lookup cached");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_movie_that_comes_back_is_read_again() {
    let dir = std::env::temp_dir().join(format!("hollistic-2638-vfr-back-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("mkdir");
    let path = dir.join("later.mov");
    let name = path.to_string_lossy().to_string();
    assert!(effectcraft_media::vfr::frame_times(&name).is_none(), "not there yet");
    std::fs::write(&path, movie(&LENGTHS)).expect("write");
    assert_eq!(effectcraft_media::vfr::frame_times(&name).map(|t| t.len()), Some(8), "read once it is back");
    let _ = std::fs::remove_dir_all(&dir);
}
