//! Audio ▸ Audio Track (personal fork): every audio track of a multi-track movie plays.
//!
//! Fixtures are generated with ffmpeg into `target/fixtures/media` (never committed), each audio
//! track a tone of its own pitch; tests skip (pass with a note) when ffmpeg is not installed.

use std::path::{Path, PathBuf};
use std::process::Command;

use effectcraft_media::{MediaPool, probe};
use effectcraft_render::FootageSource;
use effectcraft_time::Tick;

const PITCHES: [f64; 3] = [440.0, 1000.0, 2500.0];

fn fixture(name: &str, codecs: &[&str]) -> Option<PathBuf> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/fixtures/media");
    std::fs::create_dir_all(&dir).ok()?;
    let out = dir.join(name);
    if out.exists() {
        return Some(out);
    }
    let mut c = Command::new("ffmpeg");
    c.args(["-y", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=64x48:rate=24:duration=2"]);
    for p in PITCHES {
        c.args(["-f", "lavfi", "-i", &format!("sine=frequency={p}:sample_rate=48000:duration=2")]);
    }
    c.args(["-map", "0:v", "-c:v", "mjpeg"]);
    for (i, codec) in codecs.iter().enumerate() {
        c.args(["-map", &format!("{}:a", i + 1), &format!("-c:a:{i}"), codec]);
    }
    c.args(["-metadata:s:a:0", "language=eng", "-metadata:s:a:1", "language=jpn", "-metadata:s:a:1", "title=Commentary"]);
    match c.arg(&out).status() {
        Ok(s) if s.success() => Some(out),
        _ => {
            eprintln!("skipping: ffmpeg is not available");
            None
        }
    }
}

/// The pitch of `samples` (interleaved stereo at `rate`) from its zero crossings.
fn pitch(samples: &[f32], rate: u32) -> f64 {
    let left: Vec<f32> = samples.iter().step_by(2).copied().collect();
    let crossings = left.windows(2).filter(|w| (w[0] < 0.0) != (w[1] < 0.0)).count();
    crossings as f64 / 2.0 / (left.len() as f64 / rate as f64)
}

fn check(name: &str, codecs: &[&str]) {
    let Some(path) = fixture(name, codecs) else { return };
    let f = probe(&path).expect("probe");
    assert_eq!(f.audio_tracks.len(), 3, "{name}: {:?}", f.audio_tracks);
    assert!(f.audio_tracks[0].starts_with("1: "), "{:?}", f.audio_tracks);
    assert!(f.audio_tracks[1].contains("[jpn]"), "{:?}", f.audio_tracks);
    let pool = MediaPool::new();
    let rate = 48_000;
    for (track, want) in PITCHES.iter().enumerate() {
        let got = pool.audio_track(effectcraft_project::ItemId(1), &f, track as u32, Tick::from_seconds_f64(0.5), rate as usize / 2, rate).expect("audio");
        let hz = pitch(&got, rate);
        assert!((hz - want).abs() < want * 0.03, "{name} track {}: {hz:.0} Hz, want {want}", track + 1);
    }
    // The default (first) track is what plain `audio` plays.
    let first = pool.audio(effectcraft_project::ItemId(1), &f, Tick::from_seconds_f64(0.5), rate as usize / 2, rate).expect("audio");
    assert!((pitch(&first, rate) - PITCHES[0]).abs() < 20.0);
    // A track the file doesn't have is silent.
    let none = pool.audio_samples_track(&f, 7, Tick::ZERO, 100, rate);
    assert!(none.iter().all(|s| *s == 0.0));
}

#[test]
fn mov_audio_tracks_each_play() {
    check("tracks.mov", &["aac", "pcm_s16le", "aac"]);
}

#[test]
fn mp4_audio_tracks_each_play() {
    check("tracks.mp4", &["aac", "aac", "ac3"]);
}

#[test]
fn mkv_audio_tracks_each_play() {
    check("tracks.mkv", &["aac", "ac3", "flac"]);
}

#[test]
fn single_track_movies_list_one_track() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/fixtures/media");
    let out = dir.join("one-track.mkv");
    if !out.exists() {
        let _ = std::fs::create_dir_all(&dir);
        let ok = Command::new("ffmpeg")
            .args(["-y", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=64x48:rate=24:duration=1", "-f", "lavfi", "-i", "sine=frequency=440:duration=1"])
            .args(["-c:v", "mjpeg", "-c:a", "aac"])
            .arg(&out)
            .status()
            .is_ok_and(|s| s.success());
        if !ok {
            eprintln!("skipping: ffmpeg is not available");
            return;
        }
    }
    let f = probe(&out).expect("probe");
    assert_eq!(f.audio_tracks.len(), 1, "{:?}", f.audio_tracks);
}

/// The boxes directly inside `buf[from..to]`: (type, payload start, end).
fn boxes(buf: &[u8], from: usize, to: usize) -> Vec<([u8; 4], usize, usize)> {
    let mut out = vec![];
    let mut pos = from;
    while pos + 8 <= to {
        let size = u32::from_be_bytes(buf[pos..pos + 4].try_into().unwrap()) as usize;
        if size < 8 || pos + size > to {
            break;
        }
        out.push((buf[pos + 4..pos + 8].try_into().unwrap(), pos + 8, pos + size));
        pos += size;
    }
    out
}

/// A project saved when every audio track was listed (empty ones too) keeps playing
/// the track it picked; today's list (tracks with samples only) plays the track it names.
#[test]
fn a_track_index_saved_before_empty_tracks_were_left_out_plays_what_it_did() {
    let Some(src) = fixture("tracks.mp4", &["aac", "aac", "ac3"]) else { return };
    // The first audio track (440 Hz) loses its samples: its `stsz` sample count becomes 0.
    let mut bytes = std::fs::read(&src).unwrap();
    let (_, mb, me) = boxes(&bytes, 0, bytes.len()).into_iter().find(|b| &b.0 == b"moov").unwrap();
    let child = |bytes: &[u8], (b, e): (usize, usize), ty: &[u8; 4]| boxes(bytes, b, e).into_iter().find(|x| &x.0 == ty).map(|x| (x.1, x.2));
    let stsz = boxes(&bytes, mb, me)
        .into_iter()
        .filter(|t| &t.0 == b"trak")
        .find_map(|t| {
            let mdia = child(&bytes, (t.1, t.2), b"mdia")?;
            let hdlr = child(&bytes, mdia, b"hdlr")?;
            (&bytes[hdlr.0 + 8..hdlr.0 + 12] == b"soun").then_some(())?;
            child(&bytes, child(&bytes, child(&bytes, mdia, b"minf")?, b"stbl")?, b"stsz")
        })
        .expect("an audio stsz");
    bytes[stsz.0 + 8..stsz.0 + 12].copy_from_slice(&0u32.to_be_bytes());
    let path = src.with_file_name("tracks-first-empty.mp4");
    std::fs::write(&path, &bytes).unwrap();

    let f = probe(&path).expect("probe");
    assert_eq!(f.audio_tracks.len(), 2, "the empty track is not listed: {:?}", f.audio_tracks);
    let mut old = f.clone();
    old.audio_tracks = vec!["1: AAC Stereo".into(), "2: AAC Stereo".into(), "3: AC-3 Stereo".into()];
    let pool = MediaPool::new();
    let rate = 48_000;
    let hz = |f: &effectcraft_project::Footage, track: u32| {
        let got = pool.audio_track(effectcraft_project::ItemId(1), f, track, Tick::from_seconds_f64(0.5), rate as usize / 2, rate).expect("audio");
        pitch(&got, rate)
    };
    for (f, track, want) in [(&f, 0, PITCHES[1]), (&f, 1, PITCHES[2]), (&old, 0, PITCHES[1]), (&old, 1, PITCHES[1]), (&old, 2, PITCHES[2]), (&f, 1, PITCHES[2])]
    {
        let got = hz(f, track);
        assert!((got - want).abs() < want * 0.03, "a list of {} track {}: {got:.0} Hz, want {want}", f.audio_tracks.len(), track + 1);
    }
}

/// A preview that starts on a Matroska file's second audio track reads its first
/// block cold (a new pool: the file opens, its track's decoder starts, the read seeks to 3 s): the
/// block comes in the time of the device's first periods (well under the second E2 lost), holds
/// that track's sound from its first sample, and the blocks after it follow without a gap (the
/// feeder's 256, 512, 1024-frame ramp).
#[test]
fn an_mkv_second_tracks_first_block_is_ready_and_whole_after_a_cold_open() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/fixtures/media");
    let out = dir.join("two-aac-10s.mkv");
    if !out.exists() {
        let _ = std::fs::create_dir_all(&dir);
        let ok = Command::new("ffmpeg")
            .args(["-y", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=64x48:rate=24:duration=10"])
            .args(["-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=10"])
            .args(["-f", "lavfi", "-i", "sine=frequency=1000:sample_rate=48000:duration=10"])
            .args(["-map", "0:v", "-c:v", "mjpeg", "-map", "1:a", "-map", "2:a", "-c:a", "aac"])
            .arg(&out)
            .status()
            .is_ok_and(|s| s.success());
        if !ok {
            eprintln!("skipping: ffmpeg is not available");
            return;
        }
    }
    let f = probe(&out).expect("probe");
    assert_eq!(f.audio_tracks.len(), 2, "{:?}", f.audio_tracks);
    let rate = 48_000u32;
    for conform in [false, true] {
        let pool = MediaPool::new();
        let folder = std::env::temp_dir().join(format!("ec-2352-conform-{}-{conform}", std::process::id()));
        let _ = std::fs::remove_dir_all(&folder);
        if conform {
            std::fs::create_dir_all(&folder).unwrap();
            pool.set_conform_folder(Some(folder.clone()));
        }
        let (mut at, mut block) = (3 * i64::from(rate), 256usize);
        let t = std::time::Instant::now();
        let first = pool.audio_track(effectcraft_project::ItemId(1), &f, 1, Tick::from_units(at, i64::from(rate)), block, rate).expect("audio");
        let ms = t.elapsed().as_secs_f64() * 1000.0;
        assert!(ms < 500.0, "conform {conform}: the cold first block took {ms:.0} ms");
        assert!(first.iter().take(4).any(|v| v.abs() > 1e-3), "conform {conform}: sound from the block's first samples: {:?}", &first[..8]);
        let mut all = first;
        for _ in 0..6 {
            at += block as i64;
            block = (block * 2).min(1024);
            all.extend(pool.audio_track(effectcraft_project::ItemId(1), &f, 1, Tick::from_units(at, i64::from(rate)), block, rate).expect("audio"));
        }
        let hz = pitch(&all, rate);
        assert!((hz - 1000.0).abs() < 30.0, "conform {conform}: the second track (1000 Hz), whole: {hz:.0} Hz");
        // No silent run inside the blocks (a sine crosses zero, never sits at it for 2 ms).
        let left: Vec<f32> = all.iter().step_by(2).copied().collect();
        let longest = left.split(|v| v.abs() > 1e-3).map(<[f32]>::len).max().unwrap_or(0);
        assert!(longest < 96, "conform {conform}: a silent run of {longest} frames");
        let _ = std::fs::remove_dir_all(&folder);
    }
}
