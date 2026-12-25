//! A CUDA fault in the codecs (sticky: the context is unusable) costs the sessions
//! open at the time, not hardware decoding and encoding for the rest of the process. The fault is
//! injected (`inject_fault`: the next driver result reads `CUDA_ERROR_ILLEGAL_ADDRESS`), so what
//! follows is the real recovery on the real GPU: sessions refuse work, the context resets once no
//! encoder is open, new decoders and encoders work again, and a second fault within the window
//! turns the codecs off for the process. Its own test binary: the fault and the reset are
//! process-wide (they would fail the other GPU tests running beside them). Skipped without an
//! NVIDIA driver.
#![cfg(all(windows, target_arch = "x86_64"))]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing, clippy::panic)]

use std::sync::Mutex;
use std::time::{Duration, Instant};

use effectcraft_nvcodec::*;

const W: u32 = 320;
const H: u32 = 180;
const FRAMES: u64 = 12;

static LOG: Mutex<Vec<String>> = Mutex::new(Vec::new());

fn sink(line: &str) {
    LOG.lock().unwrap().push(line.to_string());
}

fn cfg() -> EncConfig {
    EncConfig {
        codec: EncCodec::H264,
        width: W,
        height: H,
        fps_num: 30,
        fps_den: 1,
        ten_bit: false,
        rate: Rate::Quality(20),
        keyint: 6,
        bframes: 0,
        multi_pass: false,
    }
}

/// Frame `k` as planes: a moving diagonal gradient, flat chroma.
fn planes(k: u64) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let (w, h) = (W as usize, H as usize);
    let y = (0..w * h).map(|i| (((i % w) + (i / w) + k as usize * 3) % 200 + 20) as u8).collect();
    (y, vec![128; w * h / 4], vec![128; w * h / 4])
}

fn encode_one(enc: &mut Encoder, k: u64) -> Result<Vec<EncPacket>> {
    let (y, u, v) = planes(k);
    enc.encode(&EncPicture::Yuv8 { y: &y, u: &u, v: &v }, k)
}

/// `FRAMES` pictures through a fresh encoder: its packets.
fn encode_clip() -> Result<Vec<EncPacket>> {
    let mut enc = Encoder::new(cfg())?;
    let mut out = Vec::new();
    for k in 0..FRAMES {
        out.extend(encode_one(&mut enc, k)?);
    }
    out.extend(enc.flush()?);
    Ok(out)
}

/// `packets` through a fresh decoder: the luma of every picture, checked against the source.
fn decode_clip(packets: &[EncPacket]) -> Result<usize> {
    let mut dec = Decoder::new(DecCodec::H264)?;
    let mut pics = Vec::new();
    for p in packets {
        pics.extend(dec.decode(&p.data, p.pts as i64)?);
    }
    pics.extend(dec.flush()?);
    for p in &pics {
        let Planes::U8([y, _, _]) = &p.planes else { panic!("8-bit") };
        let (src, _, _) = planes(p.pts as u64);
        let err = y.iter().zip(&src).map(|(&a, &b)| a.abs_diff(b) as f64).sum::<f64>() / src.len() as f64;
        assert!(err < 3.0, "picture {} decodes close to its source ({err})", p.pts);
    }
    Ok(pics.len())
}

#[test]
fn the_codecs_recover_from_a_cuda_fault_without_a_restart() {
    if let (Err(e), _) | (_, Err(e)) = (encoder_available(), decoder_available()) {
        return eprintln!("skipping: no NVIDIA codecs ({e})");
    }
    set_log(sink);
    let packets = encode_clip().expect("encode before the fault");
    assert_eq!(decode_clip(&packets).expect("decode before the fault"), FRAMES as usize);
    assert!(!context_faulted() && recover() && context_resets() == 0);

    // Open at the fault: an idle decoder (its hardware decoder made) and an encoder mid-stream.
    let mut idle = Decoder::new(DecCodec::H264).unwrap();
    idle.decode(&packets[0].data, 0).unwrap();
    let mut busy = Encoder::new(cfg()).unwrap();
    encode_one(&mut busy, 0).unwrap();

    // The fault: the next call reports it; every session of the context refuses work at once.
    inject_fault();
    let mut hit = Decoder::new(DecCodec::H264).unwrap();
    let e = hit.decode(&packets[0].data, 0).unwrap_err();
    assert!(e.0.contains("CUDA_ERROR_ILLEGAL_ADDRESS"), "{e}");
    assert!(context_faulted() && hit.context_lost() && idle.context_lost());
    let t = Instant::now();
    let e = encode_one(&mut busy, 1).unwrap_err();
    assert!(e.0.contains("faulted earlier"), "{e}");
    assert!(idle.decode(&packets[1].data, 1).is_err());
    assert!(t.elapsed() < Duration::from_secs(2), "refused without waiting on the GPU: {:?}", t.elapsed());

    // The open encoder holds the reset off (its page-locked picture is written outside any call):
    // no new session meanwhile, and no reset.
    assert!(!recover());
    let e = Decoder::new(DecCodec::H264).err().unwrap();
    assert!(e.0.contains("1 encoder session"), "{e}");
    assert_eq!(context_resets(), 0);
    let t = Instant::now();
    drop(busy);
    assert!(t.elapsed() < Duration::from_secs(5), "a faulted encoder closes without waiting for its last pictures: {:?}", t.elapsed());
    drop(hit);

    // The reset: new sessions decode and encode on the hardware again; the idle decoder stays
    // refused (its context is gone) and drops without touching the new one.
    assert!(recover(), "the context resets once no encoder is open");
    assert_eq!(context_resets(), 1);
    assert!(!context_faulted() && codecs_off().is_none());
    assert!(idle.context_lost() && idle.decode(&packets[0].data, 0).is_err());
    let again = encode_clip().expect("an encoder after the reset");
    assert_eq!(again.len(), packets.len());
    assert_eq!(decode_clip(&again).expect("a decoder after the reset"), FRAMES as usize);
    drop(idle);
    let lines = LOG.lock().unwrap().clone();
    assert_eq!(lines.len(), 1, "one line per reset: {lines:?}");
    assert!(
        lines[0].contains("CUDA_ERROR_ILLEGAL_ADDRESS")
            && lines[0].contains("2 session(s) ended, 1 idle decoder(s) left behind")
            && lines[0].contains("reset ok"),
        "{lines:?}"
    );

    // A second fault within the window: hardware stays off for the process, and the log says why.
    inject_fault();
    let mut dec = Decoder::new(DecCodec::H264).unwrap();
    assert!(dec.decode(&packets[0].data, 0).is_err());
    drop(dec);
    assert!(!recover());
    assert!(codecs_off().is_some_and(|w| w.contains("after the last reset")), "{:?}", codecs_off());
    assert!(decoder_available().is_err() && encoder_available().is_err());
    assert!(Decoder::new(DecCodec::H264).is_err() && Encoder::new(cfg()).is_err());
    assert_eq!(context_resets(), 1);
    let lines = LOG.lock().unwrap().clone();
    assert!(lines.len() == 2 && lines[1].contains("stay off until EffectCraft restarts"), "{lines:?}");
    eprintln!("{}", lines.join("\n"));
}
