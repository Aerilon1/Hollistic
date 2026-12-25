//! NVENC → NVDEC round trips on the real GPU (skipped when there's no NVIDIA driver): every
//! codec and bit depth encodes a moving gradient, decodes it back, and must match closely.
#![cfg(all(windows, target_arch = "x86_64"))]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing, clippy::panic)]

use effectcraft_nvcodec::*;

const W: u32 = 320;
const H: u32 = 180;
const FRAMES: u64 = 30;

fn have_gpu() -> bool {
    match (encoder_available(), decoder_available()) {
        (Ok(()), Ok(())) => true,
        (e, d) => {
            eprintln!("skipping: no NVIDIA codecs ({e:?} / {d:?})");
            false
        }
    }
}

/// Frame `k`: a diagonal gradient that moves 3 px per frame, plus flat chroma ramps.
fn frame(k: u64, max: u32) -> ([Vec<u32>; 3], usize, usize) {
    let (w, h) = (W as usize, H as usize);
    let (cw, ch) = (w / 2, h / 2);
    let y = (0..w * h).map(|i| (((i % w) + (i / w) + k as usize * 3) % 256) as u32 * max / 255).collect();
    let u = (0..cw * ch).map(|i| ((i % cw) * 255 / cw) as u32 * max / 255).collect();
    let v = (0..cw * ch).map(|i| ((i / cw) * 255 / ch) as u32 * max / 255).collect();
    ([y, u, v], cw, ch)
}

fn round_trip(codec: EncCodec, ten_bit: bool) {
    let cfg = EncConfig { codec, width: W, height: H, fps_num: 30, fps_den: 1, ten_bit, rate: Rate::Quality(20), keyint: 15, bframes: 2, multi_pass: false };
    let mut enc = Encoder::new(cfg).expect("encoder");
    assert!(!enc.sequence_header().is_empty(), "{codec:?}: no sequence header");
    let max = if ten_bit { 1023 } else { 255 };
    let mut packets = Vec::new();
    for k in 0..FRAMES {
        let ([y, u, v], _, _) = frame(k, max);
        let ps = if ten_bit {
            let (y, u, v): (Vec<u16>, Vec<u16>, Vec<u16>) =
                (y.iter().map(|&s| s as u16).collect(), u.iter().map(|&s| s as u16).collect(), v.iter().map(|&s| s as u16).collect());
            enc.encode(&EncPicture::Yuv10 { y: &y, u: &u, v: &v }, k).expect("encode")
        } else {
            let (y, u, v): (Vec<u8>, Vec<u8>, Vec<u8>) =
                (y.iter().map(|&s| s as u8).collect(), u.iter().map(|&s| s as u8).collect(), v.iter().map(|&s| s as u8).collect());
            enc.encode(&EncPicture::Yuv8 { y: &y, u: &u, v: &v }, k).expect("encode")
        };
        packets.extend(ps);
    }
    packets.extend(enc.flush().expect("flush"));
    assert_eq!(packets.len() as u64, FRAMES, "{codec:?}: one packet per frame");
    assert!(packets[0].key, "{codec:?}: first packet is a key frame");
    let mut pts: Vec<u64> = packets.iter().map(|p| p.pts).collect();
    pts.sort_unstable();
    assert_eq!(pts, (0..FRAMES).collect::<Vec<_>>());

    let dcodec = match codec {
        EncCodec::H264 => DecCodec::H264,
        EncCodec::Hevc => DecCodec::Hevc,
        EncCodec::Av1 => DecCodec::Av1,
    };
    let mut dec = Decoder::new(dcodec).expect("decoder");
    let mut pics = Vec::new();
    for p in &packets {
        pics.extend(dec.decode(&p.data, p.pts as i64).expect("decode"));
    }
    pics.extend(dec.flush().expect("flush"));
    assert_eq!(pics.len() as u64, FRAMES, "{codec:?}: every frame decodes");
    for (k, pic) in pics.iter().enumerate() {
        assert_eq!(pic.pts, k as i64, "{codec:?}: display order");
        assert_eq!((pic.width, pic.height, pic.chroma), (W, H, Chroma::C420));
        assert_eq!(pic.bit_depth, if ten_bit { 10 } else { 8 });
        assert_eq!((pic.signal.primaries, pic.signal.transfer, pic.signal.matrix, pic.signal.full_range), (1, 1, 1, false), "{codec:?}: BT.709 signalled");
        let ([y, _, _], _, _) = frame(k as u64, max);
        let got: Vec<u32> = match &pic.planes {
            Planes::U8([y, _, _]) => y.iter().map(|&s| s as u32).collect(),
            Planes::U16([y, _, _]) => y.iter().map(|&s| s as u32).collect(),
        };
        let err = got.iter().zip(&y).map(|(&a, &b)| a.abs_diff(b) as f64).sum::<f64>() / y.len() as f64;
        assert!(err < max as f64 * 0.03, "{codec:?} {}-bit frame {k}: mean luma error {err:.2}", pic.bit_depth);
    }

    // Seeking: reset, then decode from the first key frame again.
    dec.reset();
    let mut again = Vec::new();
    for p in &packets {
        again.extend(dec.decode(&p.data, p.pts as i64).expect("decode after reset"));
    }
    again.extend(dec.flush().expect("flush"));
    assert_eq!(again.len() as u64, FRAMES, "{codec:?}: decodes again after reset");
}

#[test]
fn h264_8bit() {
    if have_gpu() {
        round_trip(EncCodec::H264, false);
    }
}

#[test]
fn hevc_8bit_and_10bit() {
    if have_gpu() {
        round_trip(EncCodec::Hevc, false);
        round_trip(EncCodec::Hevc, true);
    }
}

#[test]
fn av1_8bit_and_10bit() {
    // A GPU without an AV1 encoder (Turing: the GTX 1660) skips it.
    if have_gpu() && encode_codecs().is_ok_and(|c| c.contains(&EncCodec::Av1)) {
        round_trip(EncCodec::Av1, false);
        round_trip(EncCodec::Av1, true);
    }
}

#[test]
fn caps_answer() {
    if have_gpu() {
        let c = decode_caps(DecCodec::Hevc, Chroma::C420, 10).expect("caps");
        assert!(c.supported && c.max_width >= 4096, "{c:?}");
        eprintln!("GPU: {}", gpu_name().unwrap_or_default());
    }
}

#[test]
fn odd_sizes_are_refused_not_crashed() {
    if have_gpu() {
        let cfg = EncConfig {
            codec: EncCodec::H264,
            width: 63,
            height: 47,
            fps_num: 30,
            fps_den: 1,
            ten_bit: false,
            rate: Rate::Quality(20),
            keyint: 15,
            bframes: 0,
            multi_pass: false,
        };
        assert!(Encoder::new(cfg).is_err());
    }
}

/// The NV12 bytes of planar picture `y`, `u`, `v` (`W`×`H`, 8-bit).
fn nv12(y: &[u8], u: &[u8], v: &[u8]) -> Vec<u8> {
    let mut out = y.to_vec();
    for (ur, vr) in u.chunks(W as usize / 2).zip(v.chunks(W as usize / 2)) {
        for (a, b) in ur.iter().zip(vr) {
            out.extend([*a, *b]);
        }
    }
    out
}

/// A picture written into the encoder's (page-locked) staging and encoded with
/// `encode_staged` encodes to the bytes `encode` makes of the same planes.
#[test]
fn staged_pictures_encode_like_planar_ones() {
    if !have_gpu() {
        return;
    }
    let cfg = EncConfig {
        codec: EncCodec::H264,
        width: W,
        height: H,
        fps_num: 30,
        fps_den: 1,
        ten_bit: false,
        rate: Rate::Quality(20),
        keyint: 15,
        bframes: 2,
        multi_pass: false,
    };
    let (mut a, mut b) = (Encoder::new(cfg).expect("encoder"), Encoder::new(cfg).expect("encoder"));
    let (mut pa, mut pb) = (Vec::new(), Vec::new());
    for k in 0..FRAMES {
        let ([y, u, v], _, _) = frame(k, 255);
        let (y, u, v): (Vec<u8>, Vec<u8>, Vec<u8>) =
            (y.iter().map(|&s| s as u8).collect(), u.iter().map(|&s| s as u8).collect(), v.iter().map(|&s| s as u8).collect());
        pa.extend(a.encode(&EncPicture::Yuv8 { y: &y, u: &u, v: &v }, k).expect("encode"));
        let staging = b.staging();
        staging.copy_from_slice(&nv12(&y, &u, &v));
        pb.extend(b.encode_staged(k).expect("encode staged"));
    }
    pa.extend(a.flush().expect("flush"));
    pb.extend(b.flush().expect("flush"));
    assert_eq!(pa.len(), pb.len());
    assert!(pa.iter().zip(&pb).all(|(x, y)| x.data == y.data && x.pts == y.pts && x.key == y.key), "same packets");
    assert!(b.encode_staged(99).is_err(), "no pictures after flush");
}

/// `cargo test --release --manifest-path native/nvcodec/Cargo.toml bench_staged -- --ignored --nocapture`
#[test]
#[ignore = "needs an NVIDIA GPU with NVENC/NVDEC, slow"]
fn bench_staged_1080p() {
    if !have_gpu() {
        return;
    }
    let (w, h) = (1920u32, 1080u32);
    let cfg = EncConfig {
        codec: EncCodec::Hevc,
        width: w,
        height: h,
        fps_num: 30,
        fps_den: 1,
        ten_bit: false,
        rate: Rate::Quality(25),
        keyint: 60,
        bframes: 2,
        multi_pass: false,
    };
    let mut enc = Encoder::new(cfg).expect("encoder");
    let picture: Vec<u8> = (0..(w * h * 3 / 2) as usize).map(|i| (i % 251) as u8).collect();
    let t0 = std::time::Instant::now();
    for k in 0..120 {
        enc.staging().copy_from_slice(&picture);
        enc.encode_staged(k).expect("encode");
    }
    enc.flush().expect("flush");
    eprintln!("1080p HEVC staged: {:?} per frame", t0.elapsed() / 120);
}

/// The OBUs of an AV1 temporal unit: (type, show_existing_frame, show_frame) for
/// frame headers / frames, `(type, false, false)` for the rest.
fn obus(tu: &[u8]) -> Vec<(u8, bool, bool)> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < tu.len() {
        let h = tu[i];
        let ty = (h >> 3) & 0x0F;
        i += if h & 0x04 != 0 { 2 } else { 1 };
        let (mut size, mut shift) = (0usize, 0);
        loop {
            let b = tu[i];
            size |= ((b & 0x7F) as usize) << shift;
            i += 1;
            shift += 7;
            if b & 0x80 == 0 {
                break;
            }
        }
        let p = tu.get(i).copied().unwrap_or(0);
        let (existing, shown) = if ty == 3 || ty == 6 { (p & 0x80 != 0, p & 0x80 != 0 || p & 0x10 != 0) } else { (false, false) };
        out.push((ty, existing, shown));
        i += size;
    }
    out
}

/// What the MP4 writer relies on: with B-frames, NVENC's AV1
/// output is one temporal unit per packet in display order, the hidden (future reference)
/// frame packed into the unit of the next shown frame, and the later show-existing-frame header
/// a unit of its own. The writer still merges a unit with no shown frame into the next one.
#[test]
fn av1_b_frames_come_as_one_shown_frame_per_packet() {
    // And a GPU without an AV1 encoder (Turing) skips it.
    if !have_gpu() || !encode_codecs().is_ok_and(|c| c.contains(&EncCodec::Av1)) {
        return;
    }
    let vbr = Rate::Vbr { kbps: 2000, max_kbps: 3000 };
    let cfg =
        EncConfig { codec: EncCodec::Av1, width: W, height: H, fps_num: 30, fps_den: 1, ten_bit: false, rate: vbr, keyint: 60, bframes: 2, multi_pass: false };
    let mut enc = Encoder::new(cfg).expect("encoder");
    if enc.config().bframes == 0 {
        eprintln!("skipping: this GPU's AV1 encoder has no B-frames");
        return;
    }
    let mut packets = Vec::new();
    for k in 0..FRAMES {
        let ([y, u, v], _, _) = frame(k, 255);
        let (y, u, v): (Vec<u8>, Vec<u8>, Vec<u8>) =
            (y.iter().map(|&s| s as u8).collect(), u.iter().map(|&s| s as u8).collect(), v.iter().map(|&s| s as u8).collect());
        packets.extend(enc.encode(&EncPicture::Yuv8 { y: &y, u: &u, v: &v }, k).expect("encode"));
    }
    packets.extend(enc.flush().expect("flush"));
    assert_eq!(packets.iter().map(|p| p.pts).collect::<Vec<_>>(), (0..FRAMES).collect::<Vec<_>>(), "display order");
    let mut hidden = 0;
    for p in &packets {
        let o = obus(&p.data);
        let shown = o.iter().filter(|f| f.2).count();
        assert_eq!(shown, 1, "pts {}: {o:?}", p.pts);
        hidden += o.iter().filter(|f| (f.0 == 3 || f.0 == 6) && !f.2).count();
    }
    assert!(hidden > 0, "B-frames on, but no hidden frame was coded");
}

/// NVENC / NVDEC run on the NVIDIA GPU in the lowest PCI slot (`nvidia-smi` lists the
/// cards by bus id), whatever order CUDA numbers them in. Skipped without a driver or `nvidia-smi`.
#[test]
fn the_codecs_use_the_gpu_in_the_lowest_pci_slot() {
    let Ok(name) = gpu_name() else {
        eprintln!("skipping: no CUDA driver");
        return;
    };
    let Ok(out) = std::process::Command::new("nvidia-smi").args(["--query-gpu=pci.bus_id", "--format=csv,noheader"]).output() else {
        eprintln!("skipping: no nvidia-smi");
        return;
    };
    let text = String::from_utf8_lossy(&out.stdout).to_lowercase();
    let Some(lowest) = text.lines().map(str::trim).filter(|l| !l.is_empty()).min() else {
        eprintln!("skipping: nvidia-smi listed no GPU");
        return;
    };
    let bus = gpu_pci_bus_id().unwrap();
    eprintln!("NVENC / NVDEC GPU: {name} at {bus}; lowest slot per nvidia-smi: {lowest}");
    // CUDA writes the domain with 4 digits, nvidia-smi with 8: compare from the bus on.
    assert_eq!(bus.trim_start_matches('0'), lowest.trim_start_matches('0'), "{name}");
}

/// The GPU's facts straight from the driver (compute capability, memory, the
/// driver's CUDA version) and NVENC's own codec list: H.264 and HEVC on every card the app
/// supports, AV1 only from Ada (compute 8.9) on, so the 5060 Ti keeps it and Turing has none.
#[test]
fn device_facts_and_encode_codecs() {
    if !have_gpu() {
        return;
    }
    let f = device_facts().expect("facts");
    let dec = decode_support();
    eprintln!("{f:?}\nNVDEC: {dec:?}");
    assert_eq!(f.name, gpu_name().unwrap());
    let (major, minor) = f.compute.expect("compute capability");
    assert!(major >= 5, "{f:?}");
    assert!(f.total_memory.is_some_and(|m| m >= 1 << 30), "{f:?}");
    assert!(f.cuda_version().is_some_and(|(v, _)| v >= 11), "{f:?}");
    let codecs = encode_codecs().expect("codecs");
    assert!(codecs.contains(&EncCodec::H264) && codecs.contains(&EncCodec::Hevc), "{codecs:?}");
    if !denied("av1") {
        assert_eq!(codecs.contains(&EncCodec::Av1), (major, minor) >= (8, 9), "{f:?} {codecs:?}");
    }
    assert!(dec.iter().any(|&(c, ch, b, ok)| c == DecCodec::H264 && ch == Chroma::C420 && b == 8 && ok), "{dec:?}");
}

/// The card list (no CUDA context: the GPU memory cap's reading) holds every
/// NVIDIA card with its memory; the codecs' card is among them at its bus id with the memory
/// `device_facts` reports (on a PC with two cards it must not be another card's).
#[test]
fn the_card_list_holds_the_codecs_card() {
    if !have_gpu() {
        return;
    }
    let cards = cards().expect("cards");
    let f = device_facts().expect("facts");
    eprintln!("{cards:?}");
    assert!(cards.iter().all(|c| !c.name.is_empty() && c.total_memory.is_some_and(|m| m >= 1 << 30)), "{cards:?}");
    let same = cards.iter().find(|c| c.pci_bus_id.eq_ignore_ascii_case(&f.pci_bus_id)).expect("the codecs' card");
    assert_eq!((same.name.as_str(), same.total_memory), (f.name.as_str(), f.total_memory), "{cards:?} {f:?}");
}

/// The deny list names codecs case-insensitively, separated by commas or spaces.
#[test]
fn the_deny_list_names_codecs() {
    assert!(deny_names("av1", "av1") && deny_names("HEVC, Av1", "av1") && deny_names("h264 av1", "h264"));
    assert!(!deny_names("", "av1") && !deny_names("av10", "av1") && !deny_names("hevc", "av1"));
}

/// Xorshift for the stress test's choices.
fn next(s: &mut u64) -> u64 {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    *s
}

/// The export's CPU render path in one process: 8 threads decode 1080p H.264 GOPs
/// (opening, resetting, flushing and dropping decoders mid-GOP, as the footage pool does) while
/// 2 threads encode 1080p NVENC sessions back to back, all on the shared CUDA context, for
/// `EFFECTCRAFT_STRESS_SECS` seconds (default 60). Every call must succeed (the bug:
/// `CUDA_ERROR_ILLEGAL_ADDRESS`, which then fails every later call of the process). GPU turn:
/// `cargo test --profile gate --manifest-path native/nvcodec/Cargo.toml stress -- --ignored --nocapture`.
#[test]
#[ignore = "needs an NVIDIA GPU with NVENC/NVDEC, slow"]
fn stress_decoders_and_encoders_share_the_context() {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    if !have_gpu() {
        return;
    }
    let secs: u64 = std::env::var("EFFECTCRAFT_STRESS_SECS").ok().and_then(|s| s.parse().ok()).unwrap_or(60);
    let (w, h) = (1920u32, 1080u32);
    let cfg = EncConfig {
        codec: EncCodec::H264,
        width: w,
        height: h,
        fps_num: 30,
        fps_den: 1,
        ten_bit: false,
        rate: Rate::Quality(23),
        keyint: 30,
        bframes: 2,
        multi_pass: false,
    };
    let picture = |k: u64| -> Vec<u8> { (0..(w * h * 3 / 2) as usize).map(|i| ((i % w as usize) as u64 + (i / w as usize) as u64 + 5 * k) as u8).collect() };
    let mut enc = Encoder::new(cfg).expect("encoder");
    let header = enc.sequence_header().to_vec();
    let mut packets = Vec::new();
    for k in 0..90 {
        enc.staging().copy_from_slice(&picture(k));
        packets.extend(enc.encode_staged(k).expect("encode"));
    }
    packets.extend(enc.flush().expect("flush"));
    drop(enc);
    let gops: Vec<usize> = packets.iter().enumerate().filter(|(_, p)| p.key).map(|(i, _)| i).collect();
    assert!(gops.len() >= 3, "{} key frames", gops.len());
    let stop = AtomicBool::new(false);
    let errors = Mutex::new(Vec::<String>::new());
    let (decoded, encoded, destroyed) = (AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0));
    let fail = |what: String| {
        errors.lock().unwrap().push(what);
        stop.store(true, Ordering::SeqCst);
    };
    std::thread::scope(|s| {
        for t in 0..8u64 {
            let (packets, gops, header, stop, fail, decoded, destroyed) = (&packets, &gops, &header, &stop, &fail, &decoded, &destroyed);
            s.spawn(move || {
                let mut seed = 0x9E37_79B9_7F4A_7C15u64 ^ (t + 1).wrapping_mul(0x2545_F491_4F6C_DD1D);
                while !stop.load(Ordering::SeqCst) {
                    let mut dec = match Decoder::new(DecCodec::H264) {
                        Ok(d) => d,
                        Err(e) => return fail(format!("decoder {t}: new: {e}")),
                    };
                    for _ in 0..(1 + next(&mut seed) % 4) {
                        let g = (next(&mut seed) as usize) % gops.len();
                        let start = gops[g];
                        let end = gops.get(g + 1).copied().unwrap_or(packets.len());
                        let n = 1 + (next(&mut seed) as usize) % (end - start);
                        for (i, p) in packets[start..start + n].iter().enumerate() {
                            let data = if i == 0 { [header.as_slice(), &p.data].concat() } else { p.data.clone() };
                            match dec.decode(&data, p.pts as i64) {
                                Ok(pics) => decoded.fetch_add(pics.len() as u64, Ordering::Relaxed),
                                Err(e) => return fail(format!("decoder {t}: decode: {e}")),
                            };
                        }
                        match next(&mut seed) % 3 {
                            0 => dec.reset(),
                            1 => {
                                if let Err(e) = dec.flush() {
                                    return fail(format!("decoder {t}: flush: {e}"));
                                }
                            }
                            _ => break,
                        }
                    }
                    drop(dec);
                    destroyed.fetch_add(1, Ordering::Relaxed);
                }
            });
        }
        for t in 0..2u64 {
            let (stop, fail, encoded, picture) = (&stop, &fail, &encoded, &picture);
            s.spawn(move || {
                let pics: Vec<Vec<u8>> = (0..8).map(|k| picture(k * 7 + t)).collect();
                while !stop.load(Ordering::SeqCst) {
                    let mut enc = match Encoder::new(cfg) {
                        Ok(e) => e,
                        Err(e) => return fail(format!("encoder {t}: new: {e}")),
                    };
                    for k in 0..120u64 {
                        enc.staging().copy_from_slice(&pics[k as usize % pics.len()]);
                        if let Err(e) = enc.encode_staged(k) {
                            return fail(format!("encoder {t}: frame {k}: {e}"));
                        }
                        encoded.fetch_add(1, Ordering::Relaxed);
                        if stop.load(Ordering::SeqCst) {
                            return;
                        }
                    }
                    if let Err(e) = enc.flush() {
                        return fail(format!("encoder {t}: flush: {e}"));
                    }
                }
            });
        }
        // CPU load beside the codecs (the CPU render path keeps every core busy): `EFFECTCRAFT_STRESS_BUSY` threads.
        let busy: u64 = std::env::var("EFFECTCRAFT_STRESS_BUSY").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
        for b in 0..busy {
            let stop = &stop;
            s.spawn(move || {
                let mut x = b + 1;
                while !stop.load(Ordering::Relaxed) {
                    for _ in 0..100_000 {
                        x = std::hint::black_box(next(&mut x));
                    }
                }
            });
        }
        let t0 = std::time::Instant::now();
        while t0.elapsed().as_secs() < secs && !stop.load(Ordering::SeqCst) {
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
        stop.store(true, Ordering::SeqCst);
    });
    let (d, e, x) = (decoded.load(Ordering::Relaxed), encoded.load(Ordering::Relaxed), destroyed.load(Ordering::Relaxed));
    eprintln!("stress: {d} pictures decoded, {e} encoded, {x} decoders destroyed");
    let errors = errors.into_inner().unwrap();
    assert!(errors.is_empty(), "{errors:#?}");
    assert!(d > 0 && e > 0);
}
