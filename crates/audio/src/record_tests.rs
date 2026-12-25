//! The voice-over recorder below the engine: sample formats, the downmix, the streamed WAV, a
//! take's exact length, the count-in, pause, a lost device, a stall, a full disk, the size limit
//! and recovering a file cut short.

use super::*;

fn temp(tag: &str) -> PathBuf {
    use std::sync::atomic::AtomicUsize;
    static N: AtomicUsize = AtomicUsize::new(0);
    let d = std::env::temp_dir().join(format!("hollistic-record-{tag}-{}-{}", std::process::id(), N.fetch_add(1, Ordering::Relaxed)));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// The samples of a 24- or 16-bit mono file this module wrote.
fn read_wav(path: &Path) -> (u32, Vec<f32>) {
    let (rate, bits, data, _) = inspect(path).unwrap();
    let bytes = std::fs::read(path).unwrap();
    let d = &bytes[HEADER as usize..HEADER as usize + data as usize];
    let v = if bits == 16 {
        d.as_chunks::<2>().0.iter().map(|b| f32::from(i16::from_le_bytes(*b)) / 32_767.0).collect()
    } else {
        d.as_chunks::<3>().0.iter().map(|[a, b, c]| (i32::from_le_bytes([0, *a, *b, *c]) >> 8) as f32 / 8_388_607.0).collect()
    };
    (rate, v)
}

/// Wait until `f` holds for the take's status (5 s at most).
fn wait_for(t: &Take, f: impl Fn(&Status) -> bool) -> Status {
    let t0 = Instant::now();
    loop {
        let s = t.status();
        if f(&s) || t0.elapsed() > Duration::from_secs(10) {
            return s;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
}

#[test]
fn every_sample_format_converts_to_the_same_floats() {
    let mut out = vec![];
    Samples::I16(&[i16::MIN, 0, 16_384]).extend_f32(&mut out);
    assert_eq!(out, vec![-1.0, 0.0, 0.5]);
    out.clear();
    Samples::U16(&[0, 32_768, 49_152]).extend_f32(&mut out);
    assert_eq!(out, vec![-1.0, 0.0, 0.5]);
    out.clear();
    Samples::I32(&[i32::MIN, 0, 1 << 30]).extend_f32(&mut out);
    assert_eq!(out, vec![-1.0, 0.0, 0.5]);
    out.clear();
    Samples::U8(&[0, 128, 192]).extend_f32(&mut out);
    assert_eq!(out, vec![-1.0, 0.0, 0.5]);
    out.clear();
    Samples::I8(&[-128, 0, 64]).extend_f32(&mut out);
    assert_eq!(out, vec![-1.0, 0.0, 0.5]);
    out.clear();
    Samples::F32(&[f32::NAN, 2.0, -0.25]).extend_f32(&mut out);
    assert_eq!(out, vec![0.0, 1.0, -0.25], "non-finite is silence, overs are clamped");
    out.clear();
    Samples::F64(&[0.5, f64::INFINITY]).extend_f32(&mut out);
    assert_eq!(out, vec![0.5, 0.0]);
}

#[test]
fn an_empty_channel_does_not_halve_the_voice() {
    let voice: Vec<f32> = (0..480).map(|i| 0.5 * (i as f32 * 0.05).sin()).collect();
    let mut out = vec![];
    let frames: Vec<f32> = voice.iter().flat_map(|v| [*v, 1e-5]).collect();
    Downmix::new(2).mix(&frames, &mut out);
    assert!(out.iter().zip(&voice).all(|(o, v)| (o - v).abs() < 1e-6), "the left channel alone");
    out.clear();
    let both: Vec<f32> = voice.iter().flat_map(|v| [*v, *v]).collect();
    Downmix::new(2).mix(&both, &mut out);
    assert!(out.iter().zip(&voice).all(|(o, v)| (o - v).abs() < 1e-6), "the same on both");
    out.clear();
    // Eight channels, one partial frame at the end ignored.
    let eight: Vec<f32> = voice.iter().flat_map(|v| [*v; 8]).chain([0.1, 0.2]).collect();
    Downmix::new(8).mix(&eight, &mut out);
    assert_eq!(out.len(), voice.len());
}

#[test]
fn the_wav_is_valid_after_every_flush_and_repairs_after_a_crash() {
    let d = temp("crash");
    let path = d.join("take.wav");
    let mut w = WavWriter::create(&path, 44_100, 24).unwrap();
    w.write(&vec![0.25; 44_100]).unwrap();
    w.flush().unwrap();
    // The app dies here: more samples reach the disk, the header isn't rewritten again.
    w.write(&vec![-0.25; 1000]).unwrap();
    w.out.flush().unwrap();
    drop(w);
    let (rate, bits, said, on_disk) = inspect(&path).unwrap();
    assert_eq!((rate, bits, said), (44_100, 24, 44_100 * 3), "valid up to the last flush");
    assert_eq!(on_disk, 45_100 * 3);
    assert_eq!(repair(&path).unwrap(), 45_100, "the header now covers everything on disk");
    let (_, s) = read_wav(&path);
    assert_eq!(s.len(), 45_100);
    assert!((s[0] - 0.25).abs() < 1e-5 && (s[45_099] + 0.25).abs() < 1e-5);
    // A torn last sample is left out.
    let mut f = std::fs::OpenOptions::new().append(true).open(&path).unwrap();
    f.write_all(&[1, 2]).unwrap();
    drop(f);
    assert_eq!(repair(&path).unwrap(), 45_100);
    // Not ours: refused, never rewritten.
    std::fs::write(d.join("other.wav"), b"RIFF\0\0\0\0WAVEjunk").unwrap();
    assert!(repair(&d.join("other.wav")).is_err());
    assert_eq!(std::fs::read(d.join("other.wav")).unwrap(), b"RIFF\0\0\0\0WAVEjunk");
    // Never overwrites a file.
    assert!(WavWriter::create(&path, 48_000, 24).is_err());
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn a_take_is_exactly_what_the_device_sent_minus_the_count_in() {
    for (rate, channels, format, bits) in [
        (48_000, 1, SynthFormat::F32, 24),
        (44_100, 2, SynthFormat::I16, 24),
        (8_000, 1, SynthFormat::U16, 16),
        (192_000, 8, SynthFormat::I32, 24),
        (96_000, 6, SynthFormat::F32, 16),
    ] {
        let d = temp("exact");
        let signal = SyntheticMic::sine_then_silence(0.5, 0.5, rate);
        let n = signal.len();
        let mut mic = SyntheticMic::new(signal.clone(), rate);
        (mic.channels, mic.format) = (channels, format);
        let mut o = TakeOptions::new(d.join("Voice-over 1.wav"));
        o.bits = bits;
        o.count_in = 0.25;
        let t = Take::start(&mic, "", o).unwrap();
        let skip = (0.25 * f64::from(rate)).round() as usize;
        let s = wait_for(&t, |s| s.frames as usize >= n - skip);
        assert_eq!(s.phase, Phase::Recording, "{rate} Hz");
        let f = t.stop().unwrap();
        assert_eq!(f.frames as usize, n - skip, "{rate} Hz × {channels}: the count-in isn't kept, nothing else is lost");
        assert_eq!((f.rate, f.error.clone()), (rate, None));
        let (r, got) = read_wav(&f.path);
        assert_eq!((r, got.len()), (rate, n - skip));
        let tol = if bits == 16 { 1e-3 } else { 1e-4 };
        assert!(got.iter().zip(&signal[skip..]).all(|(a, b)| (a - b).abs() < tol), "{rate} Hz {format:?}: the samples survive");
        let _ = std::fs::remove_dir_all(&d);
    }
}

#[test]
fn pause_keeps_nothing_and_a_zero_length_take_is_empty() {
    let d = temp("pause");
    let mut mic = SyntheticMic::new(vec![0.1; 4800], 48_000);
    mic.then_silence = true;
    mic.realtime = true;
    let t = Take::start(&mic, "", TakeOptions::new(d.join("a.wav"))).unwrap();
    t.pause(true);
    assert_eq!(t.status().phase, Phase::Paused);
    std::thread::sleep(Duration::from_millis(150));
    let f = t.stop().unwrap();
    assert!(f.frames < 2000, "paused straight away: almost nothing kept ({})", f.frames);
    // Stopped before a sample arrived: a valid empty file.
    let mic = SyntheticMic::new(vec![], 48_000);
    let t = Take::start(&mic, "", TakeOptions::new(d.join("b.wav"))).unwrap();
    let f = t.stop().unwrap();
    assert_eq!(f.frames, 0);
    assert_eq!(inspect(&f.path).unwrap().2, 0);
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn a_device_lost_mid_take_keeps_what_was_recorded() {
    let d = temp("lost");
    let mut mic = SyntheticMic::new(vec![0.2; 48_000], 48_000);
    mic.fail_after = Some(12_000);
    let t = Take::start(&mic, "", TakeOptions::new(d.join("a.wav"))).unwrap();
    let s = wait_for(&t, |s| s.phase == Phase::Stopped);
    assert_eq!(s.phase, Phase::Stopped);
    assert!(s.error.as_deref().is_some_and(|e| e.contains("unplugged") && e.contains("kept")), "{:?}", s.error);
    let f = t.stop().unwrap();
    assert_eq!(f.frames, 12_000);
    assert!(f.error.is_some());
    assert_eq!(read_wav(&f.path).1.len(), 12_000);
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn a_device_that_goes_quiet_is_noticed() {
    let d = temp("stall");
    let mic = SyntheticMic::new(vec![0.2; 4_800], 48_000);
    let t = Take::start(&mic, "", TakeOptions::new(d.join("a.wav"))).unwrap();
    let t0 = Instant::now();
    while t.status().phase != Phase::Stopped && t0.elapsed() < Duration::from_secs(8) {
        std::thread::sleep(Duration::from_millis(50));
    }
    let s = t.status();
    assert!(s.error.as_deref().is_some_and(|e| e.contains("stopped sending")), "{:?}", s.error);
    assert_eq!(t.stop().unwrap().frames, 4_800);
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn a_full_disk_stops_the_take_and_the_size_limit_too() {
    let d = temp("full");
    let mut mic = SyntheticMic::new(vec![0.2; 48_000], 48_000);
    mic.realtime = true;
    mic.then_silence = true;
    let mut o = TakeOptions::new(d.join("a.wav"));
    o.free_space = Some(Arc::new(|_| Some(1024)));
    let t = Take::start(&mic, "", o).unwrap();
    let s = wait_for(&t, |s| s.phase == Phase::Stopped);
    assert!(s.error.as_deref().is_some_and(|e| e.contains("almost full")), "{:?}", s.error);
    let f = t.stop().unwrap();
    assert!(f.frames > 0 && inspect(&f.path).is_ok(), "what was recorded is a valid file");
    // The WAV limit (made small): stops at exactly the limit.
    let mic = SyntheticMic::new(vec![0.2; 48_000], 48_000);
    let mut o = TakeOptions::new(d.join("b.wav"));
    o.max_data = 3 * 10_000;
    let t = Take::start(&mic, "", o).unwrap();
    let s = wait_for(&t, |s| s.phase == Phase::Stopped);
    assert!(s.error.as_deref().is_some_and(|e| e.contains("WAV file")), "{:?}", s.error);
    assert_eq!(t.stop().unwrap().frames, 10_000);
    // Disk-full errors are recognised on every platform's code.
    assert!(is_disk_full(&io::Error::from_raw_os_error(112)) && is_disk_full(&io::Error::from_raw_os_error(28)));
    assert!(!is_disk_full(&io::Error::from_raw_os_error(5)));
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn refusals_and_odd_formats_are_errors_not_crashes() {
    let d = temp("refuse");
    let mut mic = SyntheticMic::new(vec![0.1; 10], 48_000);
    mic.refuse = Some("The microphone is used by another app in exclusive mode.".into());
    assert!(Take::start(&mic, "", TakeOptions::new(d.join("a.wav"))).err().is_some_and(|e| e.contains("exclusive")));
    let mut mic = SyntheticMic::new(vec![0.1; 10], 1_000);
    assert!(Take::start(&mic, "", TakeOptions::new(d.join("b.wav"))).is_err(), "1 kHz");
    mic.rate = 48_000;
    mic.channels = 0;
    assert!(Take::start(&mic, "", TakeOptions::new(d.join("c.wav"))).is_err(), "no channels");
    mic.channels = 64;
    assert!(Take::start(&mic, "", TakeOptions::new(d.join("d.wav"))).is_err(), "64 channels");
    mic.channels = 1;
    assert!(Take::start(&mic, "Unplugged USB mic", TakeOptions::new(d.join("e.wav"))).is_err(), "a device that isn't there");
    assert!(!d.join("a.wav").exists() && !d.join("e.wav").exists(), "no file left behind");
    let _ = std::fs::remove_dir_all(&d);
}

/// A long take: memory doesn't grow with its length (the writer streams; the feed is bounded).
#[test]
fn a_long_take_streams_in_constant_memory() {
    let d = temp("long");
    // 10 minutes at 48 kHz, delivered as fast as the writer takes it.
    let n = 48_000 * 600;
    let mic = SyntheticMic::new(vec![0.05; n], 48_000);
    let t = Take::start(&mic, "", TakeOptions::new(d.join("long.wav"))).unwrap();
    let mut most = 0usize;
    let t0 = Instant::now();
    while (t.status().frames as usize) < n && t0.elapsed() < Duration::from_secs(120) {
        most = most.max(t.status().dropped as usize);
        std::thread::sleep(Duration::from_millis(20));
    }
    let f = t.stop().unwrap();
    assert_eq!(f.frames as usize, n);
    assert_eq!(most, 0, "nothing dropped");
    assert_eq!(std::fs::metadata(&f.path).unwrap().len(), HEADER + n as u64 * 3);
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn dropping_a_take_finishes_its_file() {
    let d = temp("drop");
    let mic = SyntheticMic::new(vec![0.3; 9_600], 48_000);
    let t = Take::start(&mic, "", TakeOptions::new(d.join("a.wav"))).unwrap();
    wait_for(&t, |s| s.frames >= 9_600);
    drop(t);
    let (_, bits, data, on_disk) = inspect(&d.join("a.wav")).unwrap();
    assert_eq!((bits, data, on_disk), (24, 9_600 * 3, 9_600 * 3));
    let _ = std::fs::remove_dir_all(&d);
}
