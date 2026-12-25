use super::*;

/// A WAV file: `fmt` with `tag` (1 PCM, 3 float, 0xFFFE extensible → `sub`), then `extra`
/// chunks, then `data`.
fn wav(tag: u16, sub: u16, channels: u16, rate: u32, bits: u16, data: &[u8], extra: &[(&[u8; 4], &[u8])]) -> Vec<u8> {
    let mut fmt = vec![];
    fmt.extend_from_slice(&tag.to_le_bytes());
    fmt.extend_from_slice(&channels.to_le_bytes());
    fmt.extend_from_slice(&rate.to_le_bytes());
    let align = channels * bits.div_ceil(8);
    fmt.extend_from_slice(&(rate * u32::from(align)).to_le_bytes());
    fmt.extend_from_slice(&align.to_le_bytes());
    fmt.extend_from_slice(&bits.to_le_bytes());
    if tag == 0xFFFE {
        fmt.extend_from_slice(&22u16.to_le_bytes());
        fmt.extend_from_slice(&bits.to_le_bytes());
        fmt.extend_from_slice(&0u32.to_le_bytes());
        fmt.extend_from_slice(&sub.to_le_bytes());
        fmt.extend_from_slice(&[0, 0, 0, 0, 0x10, 0, 0x80, 0, 0, 0xAA, 0, 0x38, 0x9B, 0x71]);
    }
    let mut chunks: Vec<(&[u8; 4], Vec<u8>)> = vec![(b"fmt ", fmt)];
    for (id, body) in extra {
        chunks.push((id, body.to_vec()));
    }
    chunks.push((b"data", data.to_vec()));
    let mut body = b"WAVE".to_vec();
    for (id, c) in chunks {
        body.extend_from_slice(id);
        body.extend_from_slice(&(c.len() as u32).to_le_bytes());
        body.extend_from_slice(&c);
        if c.len() % 2 == 1 {
            body.push(0);
        }
    }
    let mut out = b"RIFF".to_vec();
    out.extend_from_slice(&(body.len() as u32).to_le_bytes());
    out.extend_from_slice(&body);
    out
}

#[test]
fn every_pcm_and_float_layout_decodes() {
    let i16s: Vec<u8> = [0i16, 16384, -32768, 32767].iter().flat_map(|s| s.to_le_bytes()).collect();
    let a = decode_wav(&wav(1, 0, 1, 16_000, 16, &i16s, &[])).unwrap();
    assert_eq!((a.rate, a.channels), (16_000, 1));
    assert_eq!(a.samples, vec![0.0, 0.5, -1.0, 32767.0 / 32768.0]);
    // 8-bit is unsigned around 128.
    let a = decode_wav(&wav(1, 0, 1, 8000, 8, &[128, 192, 0], &[])).unwrap();
    assert_eq!(a.samples, vec![0.0, 0.5, -1.0]);
    // 24-bit, sign-extended.
    let a = decode_wav(&wav(1, 0, 1, 8000, 24, &[0, 0, 0x40, 0, 0, 0x80, 0xff, 0xff, 0xff], &[])).unwrap();
    assert_eq!(a.samples, vec![0.5, -1.0, -1.0 / 8_388_608.0]);
    // 12- and 20-bit PCM: left-justified in 2 and 3 bytes.
    let a = decode_wav(&wav(1, 0, 1, 8000, 12, &[0xF0, 0x7F, 0x00, 0x80], &[])).unwrap();
    assert_eq!(a.samples, vec![32_752.0 / 32_768.0, -1.0]);
    let a = decode_wav(&wav(1, 0, 1, 8000, 20, &[0, 0, 0x40], &[])).unwrap();
    assert_eq!(a.samples, vec![0.5]);
    let a = decode_wav(&wav(1, 0, 1, 8000, 32, &i32::MIN.to_le_bytes(), &[])).unwrap();
    assert_eq!(a.samples, vec![-1.0]);
    let f32s: Vec<u8> = [0.25f32, -0.75, f32::NAN].iter().flat_map(|s| s.to_le_bytes()).collect();
    let a = decode_wav(&wav(3, 0, 1, 24_000, 32, &f32s, &[])).unwrap();
    assert_eq!(a.samples, vec![0.25, -0.75, 0.0], "NaN reads as silence");
    let f64s: Vec<u8> = [0.125f64, 1.5].iter().flat_map(|s| s.to_le_bytes()).collect();
    assert_eq!(decode_wav(&wav(3, 0, 1, 48_000, 64, &f64s, &[])).unwrap().samples, vec![0.125, 1.5]);
    // WAVE_FORMAT_EXTENSIBLE (float), stereo mixed to mono, an odd-sized chunk before the data.
    let st: Vec<u8> = [0.5f32, -0.5, 1.0, 0.0].iter().flat_map(|s| s.to_le_bytes()).collect();
    let a = decode_wav(&wav(0xFFFE, 3, 2, 44_100, 32, &st, &[(b"LIST", b"abc")])).unwrap();
    assert_eq!((a.channels, a.frames()), (2, 2));
    assert_eq!(a.mono(), vec![0.0, 0.5]);
    // A data chunk that claims more than the file holds (a recording cut short) reads what is there.
    let mut cut = wav(1, 0, 1, 16_000, 16, &i16s, &[]);
    cut.truncate(cut.len() - 3); // 5 of 8 data bytes: two whole samples
    assert_eq!(decode_wav(&cut).unwrap().samples, vec![0.0, 0.5]);
    let mut cut = wav(1, 0, 1, 16_000, 16, &i16s, &[]);
    cut.truncate(cut.len() - 2);
    assert_eq!(decode_wav(&cut).unwrap().samples, vec![0.0, 0.5, -1.0]);
}

#[test]
fn other_files_are_refused_with_a_reason() {
    assert!(decode_wav(b"ID3\x04 not a wav").unwrap_err().contains("not a WAV"));
    assert!(decode_wav(b"").unwrap_err().contains("not a WAV"));
    assert!(decode_wav(&wav(0x55, 0, 1, 44_100, 16, &[0; 4], &[])).unwrap_err().contains("compressed"));
    assert!(decode_wav(&wav(1, 0, 1, 44_100, 40, &[0; 5], &[])).unwrap_err().contains("40-bit"));
    assert!(decode_wav(&wav(1, 0, 0, 44_100, 16, &[0; 4], &[])).is_err());
    let mut no_data = wav(1, 0, 1, 16_000, 16, &[], &[]);
    no_data.truncate(no_data.len() - 8);
    assert!(decode_wav(&no_data).unwrap_err().contains("no data"));
    let missing = std::env::temp_dir().join("effectcraft-ml-no-such-file.wav");
    assert!(load(&missing, None, None).unwrap_err().contains("effectcraft-ml-no-such-file.wav"));
}

#[test]
fn the_fixtures_decode_like_soundfile() {
    let parity = crate::testutil::parity();
    for (file, key) in [("speech_a.wav", "a"), ("speech_b.wav", "b")] {
        let x = load(&crate::testutil::testdata(file), None, None).unwrap();
        assert_eq!(x.len() as u64, parity["fixtures"][file]["samples"].as_u64().unwrap());
        let sum: f64 = x.iter().map(|s| f64::from(*s)).sum();
        let want = parity["fixtures"]["sampleSums"][key].as_f64().unwrap();
        assert!((sum - want).abs() < 1e-6, "{file}: {sum} vs {want}");
    }
}

// `resampling_keeps_the_pass_band_and_removes_aliases` moved to `effectcraft-resample`.

#[test]
fn a_span_resamples_like_the_whole_file_cut_afterwards() {
    for from in [44_100u32, 48_000, 22_050, 12_345] {
        let x: Vec<f32> = (0..from as usize * 2).map(|i| ((i * 7919) % 1000) as f32 / 1000.0 - 0.5).collect();
        let whole = resample(&x, from, RATE);
        for (s, e) in [(Some(0.3), Some(1.1)), (None, Some(0.5)), (Some(1.5), None), (Some(0.0), Some(0.0)), (Some(1.9), Some(5.0))] {
            let part = to_16k_span(&x, from, s, e).unwrap();
            let a = s.map_or(0, |t| sample_at(t, RATE, whole.len()));
            let b = e.map_or(whole.len(), |t| sample_at(t, RATE, whole.len()));
            assert_eq!(part.len(), b - a, "{from} {s:?} {e:?}");
            let diff = part.iter().zip(&whole[a..b]).map(|(p, w)| (p - w).abs()).fold(0f32, f32::max);
            assert!(diff < 1e-6, "{from} {s:?} {e:?}: {diff}");
        }
    }
    assert!(to_16k_span(&[0.0; 100], 48_000, Some(1.0), Some(0.5)).is_err());
    assert!(span(&[0.0; 100], RATE, Some(1.0), Some(0.5)).is_err());
    assert_eq!(span(&[1.0, 2.0, 3.0, 4.0], 2, Some(0.5), Some(1.5)).unwrap(), &[2.0, 3.0]);
    assert_eq!(span(&[1.0, 2.0], 2, Some(-3.0), Some(f64::NAN)).unwrap(), &[] as &[f32]);
}

#[test]
fn float_wav_written_reads_back() {
    let dir = crate::testutil::temp("wav-write");
    let p = dir.join("sub").join("t.wav");
    let x: Vec<f32> = (0..2400).map(|i| (i as f32 * 0.01).sin() * 0.5).collect();
    write_wav_f32(&p, &x, 24_000).unwrap();
    let a = read_wav(&p).unwrap();
    assert_eq!((a.rate, a.channels), (24_000, 1));
    assert_eq!(a.samples, x);
    // Replaced in place.
    write_wav_f32(&p, &x[..10], 24_000).unwrap();
    assert_eq!(read_wav(&p).unwrap().samples.len(), 10);
    let _ = std::fs::remove_dir_all(&dir);
}
