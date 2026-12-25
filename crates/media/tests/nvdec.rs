//! NVIDIA NVDEC decoding (Preferences ▸ Import ▸ Hardware Accelerated Decoding).
//! ffmpeg-made clips (H.264 8-bit and High 4:2:2 10-bit, HEVC Main 10, AV1 10-bit, VP9) decode
//! through FilmCraft's registry with the hardware decoder on and off. Where FilmCraft can
//! decode the stream the frames must be bit-identical; H.264 4:2:2 10-bit (which FilmCraft
//! can't decode) must match ffmpeg's decode exactly. Skipped without ffmpeg or an NVIDIA GPU.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

use filmcraft_frame::PixelData;
use filmcraft_media::FrameRequest;

const FRAMES: i64 = 30;

fn have(tool: &str) -> bool {
    Command::new(tool).arg("-version").output().map(|o| o.status.success()).unwrap_or(false)
}

fn dir() -> PathBuf {
    let d = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/test-out/media/nvdec");
    std::fs::create_dir_all(&d).expect("mkdir");
    d
}

/// An ffmpeg test clip: 30 frames of testsrc2 at 320×180, 30 fps, GOP 10 (B-frames where the
/// encoder uses them).
fn clip(name: &str, args: &[&str]) -> PathBuf {
    let path = dir().join(name);
    let st = Command::new("ffmpeg")
        .args(["-hide_banner", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=30", "-frames:v", "30", "-g", "10"])
        .args(args)
        .arg(&path)
        .status()
        .expect("ffmpeg");
    assert!(st.success(), "ffmpeg failed making {name}");
    path
}

/// Decode `order` (frame numbers) through FilmCraft's registry; `None` frames failed.
fn decode(path: &Path, order: &[i64]) -> Vec<Option<Arc<filmcraft_frame::VideoFrame>>> {
    let bytes: Arc<[u8]> = std::fs::read(path).expect("read clip").into();
    let src = filmcraft_codecs::open_bytes(&path.to_string_lossy(), bytes).expect("open clip");
    let rate = src.info().video.as_ref().expect("video").frame_rate;
    order
        .iter()
        .map(|&k| {
            // Mid-frame, as the media pool asks.
            let t = filmcraft_time::Tick((rate.tick_of(k).0 + rate.tick_of(k + 1).0) / 2);
            src.video_frame(FrameRequest::full(t)).ok()
        })
        .collect()
}

fn planes(f: &filmcraft_frame::VideoFrame) -> Vec<u16> {
    match &f.data {
        PixelData::Yuv8 { planes, .. } => planes.iter().flat_map(|p| p.iter().map(|&v| v as u16)).collect(),
        PixelData::Yuv16 { planes, .. } => planes.iter().flat_map(|p| p.iter().copied()).collect(),
        _ => panic!("expected YUV"),
    }
}

/// The tests toggle the process-wide preference: one at a time.
static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn gpu() -> bool {
    if !have("ffmpeg") {
        eprintln!("skipping: no ffmpeg");
        return false;
    }
    if !effectcraft_media::hardware_decode_available() {
        eprintln!("skipping: no NVIDIA decoder");
        return false;
    }
    true
}

#[test]
fn nvdec_matches_software_and_ffmpeg() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    if !gpu() {
        return;
    }
    let sequential: Vec<i64> = (0..FRAMES).collect();
    let scattered = [20, 3, 29, 0, 15, 15, 7, 28, 1, 10, 9];
    let cases: [(&str, &[&str]); 4] = [
        ("h264.mp4", &["-c:v", "libx264", "-pix_fmt", "yuv420p", "-bf", "3"]),
        ("hevc10.mp4", &["-c:v", "libx265", "-pix_fmt", "yuv420p10le", "-tag:v", "hvc1", "-x265-params", "log-level=error:bframes=3"]),
        ("av1_10.mp4", &["-c:v", "libsvtav1", "-pix_fmt", "yuv420p10le"]),
        ("vp9.webm", &["-c:v", "libvpx-vp9", "-pix_fmt", "yuv420p", "-b:v", "1M"]),
    ];
    for (name, args) in cases {
        let path = clip(name, args);
        effectcraft_media::set_hardware_decode(false);
        let sw = decode(&path, &sequential);
        effectcraft_media::set_hardware_decode(true);
        let before = effectcraft_media::hardware_frames();
        let hw = decode(&path, &sequential);
        let hw_scattered = decode(&path, &scattered);
        assert!(effectcraft_media::hardware_frames() > before, "{name}: NVDEC decoded nothing");
        for (k, (a, b)) in sw.iter().zip(&hw).enumerate() {
            let (a, b) = (a.as_ref().expect("software frame"), b.as_ref().unwrap_or_else(|| panic!("{name}: NVDEC frame {k} failed")));
            assert_eq!((a.width, a.height), (b.width, b.height), "{name} frame {k}");
            assert!(planes(a) == planes(b), "{name}: frame {k} differs from FilmCraft's decode");
            assert_eq!(a.color, b.color, "{name} frame {k}: colour");
        }
        for (&k, f) in scattered.iter().zip(&hw_scattered) {
            let f = f.as_ref().unwrap_or_else(|| panic!("{name}: seek to {k} failed"));
            assert!(planes(f) == planes(sw[k as usize].as_ref().expect("software")), "{name}: seek to frame {k} differs");
        }
    }
    effectcraft_media::set_hardware_decode(false);
}

#[test]
fn nvdec_decodes_h264_422_10bit_like_ffmpeg() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    if !gpu() {
        return;
    }
    let path = clip("h264_422_10.mp4", &["-c:v", "libx264", "-pix_fmt", "yuv422p10le", "-profile:v", "high422"]);
    // FilmCraft alone can't decode it.
    effectcraft_media::set_hardware_decode(false);
    assert!(decode(&path, &[0]).iter().all(Option::is_none), "software decodes H.264 4:2:2 now: this test's premise is stale");
    effectcraft_media::set_hardware_decode(true);
    let hw = decode(&path, &(0..FRAMES).collect::<Vec<_>>());
    effectcraft_media::set_hardware_decode(false);
    // ffmpeg's decode as planar 4:2:2 10-bit little-endian.
    let raw = dir().join("h264_422_10.yuv");
    let st = Command::new("ffmpeg")
        .args(["-hide_banner", "-v", "error", "-y", "-i"])
        .arg(&path)
        .args(["-f", "rawvideo", "-pix_fmt", "yuv422p10le"])
        .arg(&raw)
        .status()
        .expect("ffmpeg");
    assert!(st.success());
    let bytes = std::fs::read(&raw).expect("raw");
    let samples: Vec<u16> = bytes.as_chunks::<2>().0.iter().map(|&b| u16::from_le_bytes(b)).collect();
    let per = 320 * 180 * 2;
    assert_eq!(samples.len(), per * FRAMES as usize);
    for (k, f) in hw.iter().enumerate() {
        let f = f.as_ref().unwrap_or_else(|| panic!("NVDEC 4:2:2 frame {k} failed"));
        match &f.data {
            PixelData::Yuv16 { chroma, bits, .. } => assert_eq!((*chroma, *bits), (filmcraft_frame::Chroma::C422, 10)),
            _ => panic!("4:2:2 10-bit comes back as Yuv16"),
        }
        assert!(planes(f) == samples[k * per..(k + 1) * per], "frame {k} differs from ffmpeg's decode");
    }
}

/// VP9 and AV1 allow odd frame sizes: NVDEC decodes them and every column and row (the last
/// chroma column and row included) matches FilmCraft's decode.
#[test]
fn nvdec_odd_sizes_match_software() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    if !gpu() {
        return;
    }
    let order: Vec<i64> = (0..FRAMES).collect();
    let cases: [(&str, &[&str]); 3] = [
        ("vp9_odd.webm", &["-vf", "scale=321:181", "-pix_fmt", "yuv420p", "-c:v", "libvpx-vp9", "-b:v", "1M"]),
        ("av1_odd.mp4", &["-vf", "scale=321:181", "-pix_fmt", "yuv420p", "-c:v", "libaom-av1", "-cpu-used", "8"]),
        // P8a review: 10-bit (a P016 surface, two bytes per sample) at an odd size.
        ("av1_10_odd.mp4", &["-vf", "scale=321:181", "-pix_fmt", "yuv420p10le", "-c:v", "libaom-av1", "-cpu-used", "8"]),
    ];
    for (name, args) in cases {
        let path = clip(name, args);
        effectcraft_media::set_hardware_decode(false);
        let sw = decode(&path, &order);
        effectcraft_media::set_hardware_decode(true);
        let before = effectcraft_media::hardware_frames();
        let hw = decode(&path, &order);
        effectcraft_media::set_hardware_decode(false);
        assert!(effectcraft_media::hardware_frames() > before, "{name}: NVDEC decoded nothing");
        for (k, (a, b)) in sw.iter().zip(&hw).enumerate() {
            let (a, b) = (a.as_ref().expect("software frame"), b.as_ref().unwrap_or_else(|| panic!("{name}: NVDEC frame {k} failed")));
            assert_eq!((a.width, a.height), (321, 181), "{name} frame {k}");
            assert_eq!((a.width, a.height), (b.width, b.height), "{name} frame {k}");
            assert!(planes(a) == planes(b), "{name}: frame {k} differs from FilmCraft's decode");
        }
    }
}

/// Sequential decode speed, software vs NVDEC, of 4K clips:
/// `cargo test -p effectcraft-media --release --test nvdec -- --ignored --nocapture`.
#[test]
#[ignore = "benchmark"]
fn bench_nvdec_4k() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    if !gpu() {
        return;
    }
    let n = 120;
    let make = |name: &str, args: &[&str]| -> PathBuf {
        let path = dir().join(name);
        let st = Command::new("ffmpeg")
            .args(["-hide_banner", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=3840x2160:rate=30", "-frames:v", "120", "-g", "60"])
            .args(args)
            .arg(&path)
            .status()
            .expect("ffmpeg");
        assert!(st.success());
        path
    };
    let cases = [
        ("bench_hevc10.mp4", make("bench_hevc10.mp4", &["-c:v", "hevc_nvenc", "-pix_fmt", "p010le", "-profile:v", "main10", "-b:v", "40M", "-tag:v", "hvc1"])),
        ("bench_av1.mp4", make("bench_av1.mp4", &["-c:v", "av1_nvenc", "-b:v", "30M"])),
        ("bench_h264.mp4", make("bench_h264.mp4", &["-c:v", "h264_nvenc", "-b:v", "60M"])),
    ];
    let order: Vec<i64> = (0..n).collect();
    for (name, path) in cases {
        for on in [false, true] {
            effectcraft_media::set_hardware_decode(on);
            let t = std::time::Instant::now();
            let frames = decode(&path, &order);
            let s = t.elapsed().as_secs_f64();
            assert!(frames.iter().all(Option::is_some), "{name}: a frame failed");
            eprintln!("{name} {}: {:.1} fps ({s:.2} s for {n} frames)", if on { "NVDEC   " } else { "software" }, n as f64 / s);
        }
    }
    effectcraft_media::set_hardware_decode(false);
}

/// An idle movie gives its hardware session back. Sessions were released only at a
/// seek while others waited, so movies left open (every clip a session played) held them all
/// and later footage decoded in software.
#[cfg(windows)]
#[test]
fn closing_idle_movies_releases_their_sessions() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    if !gpu() {
        return;
    }
    let path = clip("sessions.mp4", &["-c:v", "libx264", "-pix_fmt", "yuv420p"]);
    let f = effectcraft_media::probe(&path).expect("probe");
    let bytes: Arc<[u8]> = std::fs::read(&path).expect("read clip").into();
    effectcraft_media::set_hardware_decode(true);
    let base = effectcraft_media::nvdec::sessions();
    let pool = effectcraft_media::MediaPool::new();
    let n = effectcraft_media::nvdec::MAX_SESSIONS + 2;
    for i in 0..n {
        let footage = effectcraft_project::Footage { path: format!("/mem/sessions-{i}.mp4"), ..f.clone() };
        pool.add_bytes(&footage.path, bytes.clone());
        pool.frame_at(&footage, effectcraft_time::Tick::ZERO).expect("frame");
    }
    let held = effectcraft_media::nvdec::sessions() - base;
    assert!(held > 0 && held <= effectcraft_media::nvdec::MAX_SESSIONS, "{held} sessions for {n} open movies");
    assert_eq!(pool.close_idle_movies(std::time::Duration::ZERO), n);
    assert_eq!(effectcraft_media::nvdec::sessions(), base, "every session released");
    effectcraft_media::set_hardware_decode(false);
}

/// On a GPU without an H.264 10-bit decoder (Turing: run with
/// `CUDA_VISIBLE_DEVICES` naming the 2080 Ti, or the GTX 1660) a High 10 clip fails with
/// a message that says why and what to do, not FilmCraft's "only 8-bit" parser error. Skipped
/// where NVDEC decodes it (the 5060 Ti).
#[test]
fn h264_high10_without_a_hardware_decoder_says_why() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    if !gpu() {
        return;
    }
    use effectcraft_nvcodec::{Chroma, DecCodec, decode_caps};
    if decode_caps(DecCodec::H264, Chroma::C420, 10).is_ok_and(|c| c.supported) {
        eprintln!("skipping: this GPU decodes H.264 10-bit");
        return;
    }
    let path = clip("h264_high10.mp4", &["-c:v", "libx264", "-pix_fmt", "yuv420p10le", "-profile:v", "high10"]);
    effectcraft_media::set_hardware_decode(true);
    let bytes: Arc<[u8]> = std::fs::read(&path).expect("read clip").into();
    let r = filmcraft_codecs::open_bytes(&path.to_string_lossy(), bytes)
        .map_err(|e| e.to_string())
        .and_then(|src| src.video_frame(FrameRequest::full(filmcraft_time::Tick(0))).map(|_| ()).map_err(|e| e.to_string()));
    effectcraft_media::set_hardware_decode(false);
    let err = r.expect_err("decoded on a GPU without the decoder");
    eprintln!("{err}");
    assert!(err.contains("this GPU can't decode H.264 10-bit and there is no software decoder for it; transcode the clip"), "{err}");
}
