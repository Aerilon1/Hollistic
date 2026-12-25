//! Hollistic: a CUDA fault in a context a stalled session holds (the GPU may still run it, so the
//! context is never reset) no longer keeps the hardware codecs in software until the app restarts:
//! the codecs leave it as it is and open a new context beside it. Found on a 3½-hour export whose
//! GPU timed out (Windows nvlddmkm event 153) 11 minutes in: a decoder stalled, the context
//! faulted, and the remaining 3 hours decoded and encoded in software. The stall and the fault are
//! injected (`inject_stall`, `inject_fault`); the new context, and the decoding and encoding in it,
//! are real. Its own test binary: both are process-wide. Skipped without an NVIDIA driver.
#![cfg(all(windows, target_arch = "x86_64"))]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing, clippy::panic)]

use std::sync::Mutex;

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

fn encode_clip() -> Result<Vec<EncPacket>> {
    let (w, h) = (W as usize, H as usize);
    let mut enc = Encoder::new(cfg())?;
    let mut out = Vec::new();
    for k in 0..FRAMES {
        let y: Vec<u8> = (0..w * h).map(|i| (((i % w) + (i / w) + k as usize * 3) % 200 + 20) as u8).collect();
        let c = vec![128; w * h / 4];
        out.extend(enc.encode(&EncPicture::Yuv8 { y: &y, u: &c, v: &c }, k)?);
    }
    out.extend(enc.flush()?);
    Ok(out)
}

fn decode_clip(packets: &[EncPacket]) -> Result<usize> {
    let mut dec = Decoder::new(DecCodec::H264)?;
    let mut n = 0;
    for p in packets {
        n += dec.decode(&p.data, p.pts as i64)?.len();
    }
    Ok(n + dec.flush()?.len())
}

#[test]
fn a_stalled_session_doesnt_keep_the_codecs_in_software() {
    if let (Err(e), _) | (_, Err(e)) = (encoder_available(), decoder_available()) {
        return eprintln!("skipping: no NVIDIA codecs ({e})");
    }
    set_log(sink);
    let packets = encode_clip().expect("encode before the fault");
    assert_eq!(decode_clip(&packets).expect("decode before the fault"), FRAMES as usize);

    // A decoder stalled and was leaked (its context is never reset), then the context faulted.
    inject_stall();
    inject_fault();
    let mut hit = Decoder::new(DecCodec::H264).unwrap();
    assert!(hit.decode(&packets[0].data, 0).is_err());
    assert!(context_faulted());
    drop(hit);

    // The codecs open a new context beside it: hardware decoding and encoding work again.
    assert!(recover(), "a new context beside the held one");
    assert!(!context_faulted() && codecs_off().is_none());
    assert_eq!(context_resets(), 1);
    let again = encode_clip().expect("an encoder in the new context");
    assert_eq!(again.len(), packets.len());
    assert_eq!(decode_clip(&again).expect("a decoder in the new context"), FRAMES as usize);
    let lines = LOG.lock().unwrap().clone();
    assert!(lines.len() == 1 && lines[0].contains("left as it is") && lines[0].contains("resume"), "{lines:?}");
    eprintln!("{}", lines.join("\n"));
}
