//! Footage decoding through NVDEC meets a CUDA fault (injected: the next driver
//! result reads `CUDA_ERROR_ILLEGAL_ADDRESS`): that GOP decodes in software (the same frames), and
//! the decoder's next GOP is hardware again once the context is reset; it used to stay software for
//! the rest of the session. A second fault within the reset window keeps it in software. The
//! fault, the reset and the hardware-decode switch are process-wide, so the work runs in a child
//! process of this test binary. Skipped without ffmpeg or an NVIDIA decoder.
#![cfg(windows)]

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

use filmcraft_frame::PixelData;
use filmcraft_media::FrameRequest;

const CHILD_ENV: &str = "EFFECTCRAFT_TEST_2011_CHILD";

#[test]
fn hardware_decoding_comes_back_after_a_cuda_fault() {
    let exe = std::env::current_exe().expect("this test binary");
    let out = Command::new(exe)
        .args(["nvdec_recover::in_own_process", "--exact", "--ignored", "--nocapture", "--test-threads", "1"])
        .env(CHILD_ENV, "1")
        .output()
        .expect("run the child");
    let text = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    eprintln!("{text}");
    assert!(out.status.success() && text.contains("1 passed"), "the child failed:\n{text}");
}

fn have(tool: &str) -> bool {
    Command::new(tool).arg("-version").output().map(|o| o.status.success()).unwrap_or(false)
}

/// 120 frames of testsrc2 at 320×180, H.264, a key frame every 10.
fn clip() -> PathBuf {
    let d = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/test-out/media/nvdec_recover");
    std::fs::create_dir_all(&d).expect("mkdir");
    let path = d.join("gop10.mp4");
    let st = Command::new("ffmpeg")
        .args(["-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=30", "-frames:v", "120"])
        .args(["-c:v", "libx264", "-pix_fmt", "yuv420p", "-g", "10", "-bf", "0"])
        .arg(&path)
        .status()
        .expect("run ffmpeg");
    assert!(st.success(), "ffmpeg");
    path
}

fn planes(f: &filmcraft_frame::VideoFrame) -> Vec<u8> {
    match &f.data {
        PixelData::Yuv8 { planes, .. } => planes.iter().flat_map(|p| p.iter().copied()).collect(),
        _ => panic!("expected 8-bit YUV"),
    }
}

struct Clip {
    src: filmcraft_media::SharedSource,
    rate: filmcraft_time::FrameRate,
}

impl Clip {
    fn open(path: &Path) -> Clip {
        let bytes: Arc<[u8]> = std::fs::read(path).expect("read clip").into();
        let src = filmcraft_codecs::open_bytes(&path.to_string_lossy(), bytes).expect("open clip");
        let rate = src.info().video.as_ref().expect("video").frame_rate;
        Clip { src, rate }
    }
    /// Frame `k` (asked mid-frame, as the media pool does): its planes, and whether NVDEC decoded it.
    fn frame(&self, k: i64) -> (Vec<u8>, bool) {
        let before = effectcraft_media::nvdec::frames();
        let t = filmcraft_time::Tick((self.rate.tick_of(k).0 + self.rate.tick_of(k + 1).0) / 2);
        let f = self.src.video_frame(FrameRequest::full(t)).expect("frame");
        (planes(&f), effectcraft_media::nvdec::frames() > before)
    }
}

#[test]
#[ignore = "runs in its own process, started by hardware_decoding_comes_back_after_a_cuda_fault"]
fn in_own_process() {
    if std::env::var_os(CHILD_ENV).is_none() {
        return;
    }
    if !have("ffmpeg") || !effectcraft_media::hardware_decode_available() {
        return eprintln!("skipping: no ffmpeg or no NVIDIA decoder");
    }
    let path = clip();
    effectcraft_media::set_hardware_decode(false);
    let soft = Clip::open(&path);
    let want = |k: i64| soft.frame(k).0;
    effectcraft_media::set_hardware_decode(true);
    let hw = Clip::open(&path);
    for k in 0..4 {
        assert_eq!(hw.frame(k), (want(k), true), "frame {k} on the hardware");
    }

    // The fault: this GOP finishes in software, frame for frame the same.
    effectcraft_nvcodec::inject_fault();
    for k in 4..10 {
        assert_eq!(hw.frame(k), (want(k), false), "frame {k} in software after the fault");
    }
    assert!(effectcraft_nvcodec::context_faulted());

    // A seek (far enough that the decoder restarts at a key frame, `reset`): the context resets
    // and that GOP decodes on the hardware again.
    for k in 100..105 {
        let (got, on_hw) = hw.frame(k);
        assert!(got == want(k), "frame {k} after the reset");
        assert!(
            on_hw,
            "frame {k} on the hardware again (resets {}, faulted {})",
            effectcraft_nvcodec::context_resets(),
            effectcraft_nvcodec::context_faulted()
        );
    }
    assert_eq!(effectcraft_nvcodec::context_resets(), 1);

    // A second fault within the window: software from then on, still the same frames.
    effectcraft_nvcodec::inject_fault();
    for k in 105..110 {
        assert_eq!(hw.frame(k), (want(k), false), "frame {k} after the second fault");
    }
    assert!(effectcraft_nvcodec::codecs_off().is_some());
    for k in 50..55 {
        assert_eq!(hw.frame(k), (want(k), false), "frame {k} stays in software after a seek");
    }
    let fresh = Clip::open(&path);
    assert_eq!(fresh.frame(0), (want(0), false), "new footage decodes in software too");
    assert_eq!(effectcraft_nvcodec::context_resets(), 1);
}
