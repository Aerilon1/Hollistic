//! NVDEC on cards that can do less (the GTX 1660): the session cap from the
//! card's memory, and a clear message for the streams only a hardware decoder could take.

use super::*;
use filmcraft_isobmff::{AvcConfig, FourCc, VideoParams};

/// An RBSP bit writer for the fixture's parameter sets.
#[derive(Default)]
struct Bits {
    out: Vec<u8>,
    cur: u8,
    n: u8,
}

impl Bits {
    fn bit(&mut self, b: u32) {
        self.cur = (self.cur << 1) | (b & 1) as u8;
        self.n += 1;
        if self.n == 8 {
            self.out.push(self.cur);
            (self.cur, self.n) = (0, 0);
        }
    }
    fn put(&mut self, v: u32, bits: u32) {
        for i in (0..bits).rev() {
            self.bit(v >> i);
        }
    }
    fn ue(&mut self, v: u32) {
        let x = v + 1;
        let len = 32 - x.leading_zeros();
        self.put(0, len - 1);
        self.put(x, len);
    }
    fn finish(mut self) -> Vec<u8> {
        self.bit(1);
        while self.n != 0 {
            self.bit(0);
        }
        self.out
    }
}

/// A 32×32 H.264 `avc1` entry of `profile` (110 High 10, 122 High 4:2:2) with `chroma`
/// (1 = 4:2:0, 2 = 4:2:2) and `bits` (8 or 10), as a camera's MP4 holds it: a small fixture,
/// since no encoder here writes H.264 High 10 (NVENC has no 10-bit H.264, FilmCraft's encoder
/// is 8-bit 4:2:0).
fn entry(profile: u8, chroma: u32, bits: u32) -> SampleEntry {
    let mut s = Bits::default();
    s.put(0x67, 8);
    s.put(u32::from(profile), 8);
    s.put(0, 8); // constraint flags
    s.put(40, 8); // level 4.0
    s.ue(0); // seq_parameter_set_id
    s.ue(chroma);
    s.ue(bits - 8);
    s.ue(bits - 8);
    s.put(0, 2); // qpprime_y_zero_transform_bypass, seq_scaling_matrix_present
    s.ue(0); // log2_max_frame_num_minus4
    s.ue(2); // pic_order_cnt_type
    s.ue(1); // max_num_ref_frames
    s.put(0, 1); // gaps_in_frame_num_value_allowed
    s.ue(1); // pic_width_in_mbs_minus1
    s.ue(1); // pic_height_in_map_units_minus1
    s.put(0b1100, 4); // frame_mbs_only, direct_8x8_inference, frame_cropping, vui
    let sps = s.finish();
    let mut p = Bits::default();
    p.put(0x68, 8);
    p.ue(0);
    p.ue(0);
    p.put(0, 2); // entropy_coding_mode, bottom_field_pic_order
    p.ue(0); // num_slice_groups_minus1
    p.ue(0);
    p.ue(0);
    p.put(0, 3); // weighted_pred, weighted_bipred_idc
    p.ue(0); // pic_init_qp_minus26 (se 0)
    p.ue(0); // pic_init_qs_minus26
    p.ue(0); // chroma_qp_index_offset
    p.put(0b100, 3); // deblocking_filter_control_present, constrained_intra_pred, redundant_pic_cnt
    let pps = p.finish();
    let mut avc = AvcConfig::new(vec![sps], vec![pps], 4);
    avc.ext = vec![0xfc | chroma as u8, 0xf8 | (bits - 8) as u8, 0xf8 | (bits - 8) as u8, 0];
    SampleEntry {
        format: FourCc(*b"avc1"),
        data_reference_index: 1,
        codec: CodecConfig::Avc(avc),
        video: Some(VideoParams { width: 32, height: 32, ..Default::default() }),
        audio: None,
        bitrate: None,
    }
}

/// H.264 High 10 and High 4:2:2 on a GPU without a decoder for them (Turing) fail with the
/// message, not FilmCraft's parser error; without NVDEC at all the message says what's needed.
#[test]
fn h264_10_bit_and_422_without_a_decoder_say_why() {
    for (profile, chroma, bits, what) in [(110u8, 1u32, 10u32, "10-bit"), (122, 2, 8, "4:2:2"), (122, 2, 10, "10-bit 4:2:2")] {
        let e = entry(profile, chroma, bits);
        let s = stream(&e).unwrap();
        assert_eq!((s.codec, s.bits), (nv::DecCodec::H264, bits));
        let Some(Err(err)) = no_decoder_error(&s, true) else { panic!("{what}: no message") };
        let msg = err.to_string();
        assert!(msg.contains(&format!("this GPU can't decode H.264 {what} and there is no software decoder for it; transcode the clip")), "{msg}");
        let Some(Err(err)) = no_decoder_error(&s, false) else { panic!("{what}: no message without NVDEC") };
        assert!(err.to_string().contains(&format!("H.264 {what} needs an NVIDIA GPU")), "{err}");
    }
    // 8-bit 4:2:0 H.264: FilmCraft decodes it, nothing to say.
    let e = entry(100, 1, 8);
    let s = stream(&e).unwrap();
    assert!(no_decoder_error(&s, true).is_none());
}

/// Only the streams without a software decoder get the message: HEVC Main 10 and AV1 / VP9
/// decode in software (AV1 falls back to the CPU decoder on Turing).
#[test]
fn only_hardware_only_streams_get_the_message() {
    use nv::{Chroma::*, DecCodec::*};
    assert!(no_decoder_message(Hevc, C420, 10, true).is_none());
    assert!(no_decoder_message(Hevc, C420, 8, true).is_none());
    assert!(no_decoder_message(Av1, C420, 10, true).is_none());
    assert!(no_decoder_message(Vp9, C444, 8, true).is_none());
    assert_eq!(
        no_decoder_message(Hevc, C422, 10, true).as_deref(),
        Some("this GPU can't decode HEVC 4:2:2 and there is no software decoder for it; transcode the clip")
    );
    // FilmCraft's HEVC decoder takes 4:2:0 up to 12-bit: a 12-bit clip
    // without NVDEC (or past its size limits) decodes in software, as in earlier versions.
    assert!(no_decoder_message(Hevc, C420, 12, false).is_none());
    assert!(no_decoder_message(Hevc, C420, 12, true).is_none());
    assert!(no_decoder_message(Hevc, C420, 16, true).is_some_and(|m| m.contains("HEVC 16-bit")));
}

/// Four hardware sessions below 8 GB (a 6 GB GTX 1660), eight from there (the 16 GB 5060 Ti, an
/// 8 GB card reporting a little less, unknown memory).
#[test]
fn the_session_cap_follows_the_cards_memory() {
    const GIB: u64 = 1 << 30;
    assert_eq!(session_cap(Some(6 * GIB)), 4);
    assert_eq!(session_cap(Some(4 * GIB)), 4);
    assert_eq!(session_cap(Some(16 * GIB)), MAX_SESSIONS);
    assert_eq!(session_cap(Some(8 * GIB - 200 * (1 << 20))), MAX_SESSIONS);
    assert_eq!(session_cap(None), MAX_SESSIONS);
}
