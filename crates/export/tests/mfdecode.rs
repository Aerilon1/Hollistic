//! Hollistic: Windows Media Foundation hardware decoding (Settings ▸ Import ▸ Hardware
//! Decoding ▸ Windows). Clips made by Hollistic's own H.264 and HEVC encoders (8-bit, and HEVC Main
//! 10) decode through the media pool with Media Foundation forced and with software only; every
//! frame must be identical (the tolerance of the NVDEC comparisons: none), in order and after
//! seeks. A hardware failure mid-GOP and a corrupted GOP fall back to FilmCraft's decoder.
//!
//! Its own test binary (own process): it switches the process-wide decoder choice. Skipped off
//! Windows and where the GPU has no Media Foundation hardware decoder (HEVC: without the HEVC
//! Video Extensions).

#![cfg(windows)]

use std::path::{Path, PathBuf};
use std::sync::Arc;

use effectcraft_color::Label;
use effectcraft_export::render_queue::{AudioOutput, CodecProfile, OutputFormat, OutputModule, RateControlMode, RenderSettings, TimeSpan, VideoEncoder};
use effectcraft_export::{Job, export};
use effectcraft_keyframe::{Keyframe, Value};
use effectcraft_media::{HardwareDecode, MediaPool, mfdec, nvdec};
use effectcraft_project::{BitDepth, Comp, ItemId, ItemKind, LayerSource, Project, Solid, build};
use effectcraft_raster::Image;
use effectcraft_render::NoFootage;
use effectcraft_time::{FrameRate, Tick};

/// 180 rows: not a multiple of 16, so the decoder's surface is taller than the picture (the crop
/// is exercised).
const W: u32 = 320;
const H: u32 = 180;
/// 6 s at 5 fps: the software H.264 encoder puts a key frame every 2 s (10 frames), and the HEVC
/// one is told to, so there are three GOPs.
const FRAMES: u64 = 30;
const FPS: i64 = 5;
const KEYINT: u32 = 10;

/// The tests switch the process-wide decoder choice: one at a time.
static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn out_dir(name: &str) -> PathBuf {
    let d = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/test-out/export-mfdecode").join(name);
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).expect("mkdir");
    d
}

/// A full-frame gradient with two solids moving across it (inter frames code motion), 16 bpc when
/// `deep` (for Main 10).
fn project(deep: bool) -> (Project, ItemId) {
    let mut p = Project::default();
    if deep {
        p.settings.bit_depth = BitDepth::Bpc16;
    }
    let mut comp = Comp::new(W, H, FrameRate::new(FPS, 1), Tick::from_seconds_f64(FRAMES as f64 / FPS as f64));
    comp.background = [0.1, 0.2, 0.3];
    let sid = p.add_item("Ramp", Label::Red, None, ItemKind::Solid(Solid { color: [0.5, 0.5, 0.5], width: W, height: H, pixel_aspect: 1.0 }));
    let mut ramp_layer = build::layer(&mut p, &comp, "Ramp", LayerSource::Solid { item: sid }, (W, H), None);
    let mut next = p.next_id;
    let ramp = effectcraft_effects::find("ec.generate.gradientramp").expect("gradient ramp");
    let g = effectcraft_effects::instantiate(ramp, &mut build::Ids(&mut next), ramp.name, [W as f64, H as f64]);
    ramp_layer.props.sub_mut("effects").expect("effects").children.push(g.into());
    p.next_id = next;
    comp.layers.push(ramp_layer);
    for (k, (color, size)) in [([1.0, 0.4, 0.0], 70u32), ([0.0, 0.8, 1.0], 40)].into_iter().enumerate() {
        let sid = p.add_item(&format!("Solid {k}"), Label::Red, None, ItemKind::Solid(Solid { color, width: size, height: size, pixel_aspect: 1.0 }));
        let mut l = build::layer(&mut p, &comp, &format!("Solid {k}"), LayerSource::Solid { item: sid }, (size, size), None);
        l.props.prop_mut("transform/position").expect("position").keys = vec![
            Keyframe::new(Tick::ZERO, Value::Vec3([30.0 + 60.0 * k as f64, 40.0, 0.0])),
            Keyframe::new(comp.duration, Value::Vec3([290.0 - 80.0 * k as f64, 150.0, 0.0])),
        ];
        comp.layers.push(l);
    }
    let cid = p.add_item("Comp", Label::Sandstone, None, ItemKind::Comp(comp.into()));
    (p, cid)
}

/// Export a clip with Hollistic's software encoder (a key frame every [`KEYINT`] frames), at a
/// generous bitrate so inter frames carry real residuals.
fn clip(name: &str, format: OutputFormat, main10: bool) -> PathBuf {
    let (p, cid) = project(main10);
    let mut om = OutputModule::for_format(format);
    om.audio = AudioOutput::Off;
    om.encoder = VideoEncoder::Software;
    om.keyframe_interval = KEYINT;
    om.bitrate_auto = false;
    om.bitrate_kbps = 3000;
    if main10 {
        om.codec.profile = CodecProfile::Main10;
        om.codec.rate_control = RateControlMode::Quality;
        om.codec.quality = 90;
    }
    let path = out_dir(name).join(format!("{name}.mp4"));
    let s = RenderSettings { time_span: TimeSpan::LengthOfComp, ..Default::default() };
    let path_s = path.to_string_lossy().to_string();
    let job = Job {
        project: &p,
        footage: &NoFootage,
        expr: None,
        accel: None,
        comp: cid,
        settings: &s,
        output: &om,
        path: &path_s,
        sink: None,
        nested_switches: true,
        options: Default::default(),
    };
    let r = export(&job, &mut |_| true).expect("export");
    assert_eq!(r.frames, FRAMES);
    PathBuf::from(r.path)
}

/// Decode `order` (frame numbers) through a fresh media pool with `mode`; `None` frames failed.
fn decode(path: &Path, mode: HardwareDecode, order: &[i64]) -> Vec<Option<Arc<Image>>> {
    effectcraft_media::set_hardware_decoder(mode);
    let f = effectcraft_media::probe(path).expect("probe");
    assert_eq!((f.width, f.height), (W, H));
    let pool = MediaPool::new();
    let out = order.iter().map(|&k| pool.frame_at(&f, f.frame_rate.tick_of(k)).ok()).collect();
    effectcraft_media::set_hardware_decoder(HardwareDecode::Off);
    out
}

fn all() -> Vec<i64> {
    (0..FRAMES as i64).collect()
}

/// Media Foundation decodes H.264 here (else the test is skipped, saying why).
fn hardware() -> bool {
    if !effectcraft_media::windows_decode_available() {
        eprintln!("skipping: no Media Foundation hardware decoder on this GPU");
        return false;
    }
    true
}

fn same(name: &str, sw: &[Option<Arc<Image>>], hw: &[Option<Arc<Image>>], order: &[i64]) {
    for (&k, h) in order.iter().zip(hw) {
        let a = sw[k as usize].as_ref().unwrap_or_else(|| panic!("{name}: software frame {k} failed"));
        let b = h.as_ref().unwrap_or_else(|| panic!("{name}: Media Foundation frame {k} failed"));
        assert_eq!((a.width, a.height), (b.width, b.height), "{name} frame {k}");
        assert!(a.data == b.data, "{name}: frame {k} differs from the software decode");
    }
}

/// H.264 and HEVC (8-bit, Main 10) decode on the GPU through Media Foundation exactly as in
/// software, frame by frame and after seeks, and NVDEC is not used when Windows is chosen.
#[test]
fn media_foundation_matches_software() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    if !hardware() {
        return;
    }
    let scattered = [20, 3, 29, 0, 15, 15, 7, 9, 21, 1];
    for (name, format, main10, codec, bits) in [
        ("h264", OutputFormat::H264, false, mfdec::backend::Codec::H264, 8),
        ("hevc", OutputFormat::Hevc, false, mfdec::backend::Codec::Hevc, 8),
        ("hevc10", OutputFormat::Hevc, true, mfdec::backend::Codec::Hevc, 10),
    ] {
        if !mfdec::backend::supports(codec, bits, W, 192).unwrap_or(false) {
            eprintln!("skipping {name}: no Media Foundation hardware decoder for it here");
            continue;
        }
        let path = clip(name, format, main10);
        let sw = decode(&path, HardwareDecode::Off, &all());
        let (mf_before, nv_before, fb_before) = (mfdec::frames(), nvdec::frames(), mfdec::fallbacks());
        let hw = decode(&path, HardwareDecode::Windows, &all());
        let hw_scattered = decode(&path, HardwareDecode::Windows, &scattered);
        let decoded = mfdec::frames() - mf_before;
        eprintln!("{name}: {decoded} frames decoded by Media Foundation ({})", mfdec::backend::decoder_name(codec, bits).unwrap_or_default());
        assert!(decoded >= FRAMES, "{name}: Media Foundation decoded {decoded} frames");
        assert_eq!(nvdec::frames(), nv_before, "{name}: NVDEC decoded with Windows chosen");
        assert_eq!(mfdec::fallbacks(), fb_before, "{name}: fell back to software");
        same(name, &sw, &hw, &all());
        same(&format!("{name} (seeks)"), &sw, &hw_scattered, &scattered);
    }
}

/// Many players opening the clip and leaving it mid-GOP at once: every one of them gets its frames
/// and nobody waits long for a decoder to close (one could hold up all the others for minutes).
#[test]
fn closing_decoders_mid_gop_holds_nobody_up() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    if !hardware() {
        return;
    }
    let path = clip("churn", OutputFormat::H264, false);
    let sw = decode(&path, HardwareDecode::Off, &all());
    effectcraft_media::set_hardware_decoder(HardwareDecode::Windows);
    let before = mfdec::frames();
    let slowest = std::thread::scope(|s| {
        let players: Vec<_> = (0..6i64)
            .map(|t| {
                let (path, sw) = (&path, &sw);
                s.spawn(move || {
                    let mut slowest = std::time::Duration::ZERO;
                    for round in 0..12 {
                        let start = std::time::Instant::now();
                        let k = (t * 7 + round * 11) % FRAMES as i64;
                        let f = effectcraft_media::probe(path).expect("probe");
                        let pool = MediaPool::new();
                        let got = pool.frame_at(&f, f.frame_rate.tick_of(k)).expect("frame");
                        assert!(got.data == sw[k as usize].as_ref().expect("software frame").data, "frame {k}");
                        drop(pool);
                        slowest = slowest.max(start.elapsed());
                    }
                    slowest
                })
            })
            .collect();
        players.into_iter().map(|p| p.join().expect("a player")).max()
    });
    effectcraft_media::set_hardware_decoder(HardwareDecode::Off);
    assert!(mfdec::frames() > before, "nothing decoded on the GPU");
    assert!(slowest.is_some_and(|d| d.as_secs() < 20), "a player waited {slowest:?}");
}

/// The order: Automatic takes NVDEC where it decodes the stream (Media Foundation otherwise), and
/// NVIDIA only never uses Media Foundation; the frames are the same either way.
#[test]
fn automatic_prefers_nvdec_and_nvidia_only_never_uses_windows() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    if !hardware() {
        return;
    }
    let path = clip("h264_order", OutputFormat::H264, false);
    let sw = decode(&path, HardwareDecode::Off, &all());
    let nvdec_here = effectcraft_media::hardware_decode_available();
    for mode in [HardwareDecode::Auto, HardwareDecode::Nvidia] {
        let (mf_before, nv_before) = (mfdec::frames(), nvdec::frames());
        let hw = decode(&path, mode, &all());
        let (mf, nv) = (mfdec::frames() - mf_before, nvdec::frames() - nv_before);
        eprintln!("{mode:?}: {nv} frames by NVDEC, {mf} by Media Foundation");
        if nvdec_here || mode == HardwareDecode::Nvidia {
            assert_eq!(mf, 0, "{mode:?}: Media Foundation used");
        } else {
            assert!(mf >= FRAMES, "{mode:?} without NVDEC: Media Foundation decoded {mf} frames");
        }
        if nvdec_here {
            assert!(nv >= FRAMES, "{mode:?}: NVDEC decoded {nv} frames");
        }
        same(&format!("{mode:?}"), &sw, &hw, &all());
    }
}

/// The hardware failing mid-GOP: the decoder switches to software and replays the GOP, and every
/// frame still comes out identical.
#[test]
fn a_hardware_failure_mid_gop_falls_back_to_software() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    if !hardware() {
        return;
    }
    let path = clip("h264_fail", OutputFormat::H264, false);
    let sw = decode(&path, HardwareDecode::Off, &all());
    let before = mfdec::fallbacks();
    // The 13th sample: the third of the second GOP.
    mfdec::inject_failure(13);
    let hw = decode(&path, HardwareDecode::Windows, &all());
    mfdec::inject_failure(0);
    assert_eq!(mfdec::fallbacks(), before + 1, "one fallback");
    same("h264 (failure)", &sw, &hw, &all());
}

/// Garbage in an inter frame of the second GOP: nothing crashes. A decoder that reports the damage
/// falls back to FilmCraft's, which then decides every frame (FilmCraft fails such a stream); one
/// that conceals it keeps the first and the last GOP (before the damage, after the next key frame)
/// identical to the undamaged clip's software decode.
#[test]
fn a_corrupt_gop_does_not_crash_and_later_gops_recover() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    if !hardware() {
        return;
    }
    let path = clip("h264_corrupt", OutputFormat::H264, false);
    let clean = decode(&path, HardwareDecode::Off, &all());
    let mut bytes = std::fs::read(&path).expect("read clip");
    // The fourth sample of the second GOP (decode order), past its length prefix and slice header.
    let (at, len) = sample(&bytes, KEYINT as usize + 3).expect("the sample's place in the file");
    assert!(len > 16, "a {len}-byte sample");
    for (i, b) in bytes.iter_mut().skip(at + 8).take(len - 8).enumerate() {
        *b = (i as u8).wrapping_mul(97) ^ 0x5a;
    }
    let bad = path.with_file_name("h264_corrupt_damaged.mp4");
    std::fs::write(&bad, &bytes).expect("write damaged clip");
    let sw = decode(&bad, HardwareDecode::Off, &all());
    let before = mfdec::fallbacks();
    let hw = decode(&bad, HardwareDecode::Windows, &all());
    let fell_back = mfdec::fallbacks() > before;
    let failed: Vec<usize> = hw.iter().enumerate().filter(|(_, f)| f.is_none()).map(|(k, _)| k).collect();
    eprintln!("corrupt GOP: Media Foundation {}; frames that failed: {failed:?}", if fell_back { "fell back to software" } else { "concealed it on the GPU" });
    if fell_back {
        for (k, (a, b)) in sw.iter().zip(&hw).enumerate() {
            assert_eq!(a.as_ref().map(|i| &i.data), b.as_ref().map(|i| &i.data), "frame {k}: the fallback differs from FilmCraft's decode");
        }
        return;
    }
    let first: Vec<i64> = (0..KEYINT as i64).collect();
    same("first GOP", &clean, &hw, &first);
    let last: Vec<i64> = (2 * KEYINT as i64..FRAMES as i64).collect();
    same("last GOP", &clean, &hw, &last);
}

/// Where sample `n` (decode order) is in an MP4 we wrote: one track, its samples in one chunk.
fn sample(b: &[u8], n: usize) -> Option<(usize, usize)> {
    let find = |tag: &[u8]| b.windows(4).position(|w| w == tag).map(|i| i - 4);
    let be = |i: usize| b.get(i..i + 4).map(|x| u32::from_be_bytes([x[0], x[1], x[2], x[3]]) as usize);
    let (stsz, stco) = (find(b"stsz")?, find(b"stco")?);
    assert_eq!(be(stco + 12)?, 1, "one chunk");
    let base = be(stco + 16)?;
    assert_eq!(be(stsz + 12)?, 0, "sizes per sample");
    let sizes: Vec<usize> = (0..be(stsz + 16)?).map(|k| be(stsz + 20 + 4 * k)).collect::<Option<_>>()?;
    let at = base + sizes.iter().take(n).sum::<usize>();
    Some((at, *sizes.get(n)?))
}
