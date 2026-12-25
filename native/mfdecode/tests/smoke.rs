//! What this machine's Media Foundation offers, and that bad input is an error, not a crash.
//! Decoding real clips (and comparing them with the software decoder) is tested where an encoder
//! is at hand: `crates/export/tests/it/mfdecode.rs`. Skips itself where there is no GPU decoder.

#![cfg(windows)]

use effectcraft_mfdecode::{Codec, Config, Crop, Decoder, adapter, decode_support, decoder_name, supports};

#[test]
fn reports_the_adapter_and_its_decoders() {
    match adapter() {
        Ok(a) => eprintln!("adapter: {} ({}, {} MB)", a.name, a.vendor(), a.dedicated_memory >> 20),
        Err(e) => {
            eprintln!("skipping: {e}");
            return;
        }
    }
    for (codec, bits, ok) in decode_support() {
        let name = decoder_name(codec, bits).unwrap_or_else(|e| e.0);
        eprintln!("{} {bits}-bit: {} ({name})", codec.label(), if ok { "hardware" } else { "no" });
    }
    // Sizes no GPU decodes, and bit depths without a DXVA profile, are a clear "no".
    assert_eq!(supports(Codec::H264, 8, 1 << 20, 1 << 20).ok(), Some(false));
    assert_eq!(supports(Codec::H264, 10, 1920, 1080).ok(), Some(false));
    assert_eq!(supports(Codec::Hevc, 12, 1920, 1080).ok(), Some(false));
}

/// Garbage and truncated access units, a flush and a reset on a fresh decoder: errors or no
/// pictures, never a crash, and the decoder still answers afterwards.
#[test]
fn garbage_input_is_not_a_crash() {
    if !supports(Codec::H264, 8, 320, 192).unwrap_or(false) {
        eprintln!("skipping: no H.264 hardware decoder");
        return;
    }
    let cfg = Config { codec: Codec::H264, bits: 8, coded: (320, 192), crop: Crop { x: 0, y: 0, width: 320, height: 180 } };
    let mut d = Decoder::new(&cfg).unwrap();
    eprintln!("decoder: {}", d.name());
    let noise: Vec<u8> = (0..4096u32).map(|i| (i.wrapping_mul(2_654_435_761) >> 13) as u8).collect();
    let mut annexb = vec![0, 0, 0, 1, 0x65];
    annexb.extend_from_slice(&noise);
    for (k, unit) in [&noise[..], &annexb[..], &[0, 0, 1][..], &[][..]].into_iter().enumerate() {
        match d.decode(unit, k as i64) {
            Ok(p) => eprintln!("unit {k}: {} picture(s)", p.len()),
            Err(e) => eprintln!("unit {k}: {e}"),
        }
    }
    let _ = d.flush();
    d.reset();
    assert!(!d.device_lost());
    let _ = d.decode(&annexb, 9);
}
