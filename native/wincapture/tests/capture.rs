//! Real capture on this machine: the lists, 1.5 s of the main screen, a webcam when there is
//! one, and the system sound. Each test skips (and says why) without a desktop session, a
//! camera or a sound output; `HOLLISTIC_NO_DISPLAY=1` skips the screen tests on purpose.
#![cfg(windows)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing, clippy::panic)]

use std::time::{Duration, Instant};

use effectcraft_wincapture as wc;

fn no_display() -> Option<String> {
    if std::env::var_os("HOLLISTIC_NO_DISPLAY").is_some() {
        return Some("HOLLISTIC_NO_DISPLAY is set".into());
    }
    if !wc::supported() {
        return Some("Windows.Graphics.Capture isn't supported here".into());
    }
    match wc::displays() {
        Ok(d) if !d.is_empty() => None,
        Ok(_) => Some("no screens".into()),
        Err(e) => Some(format!("no screens: {e}")),
    }
}

#[test]
fn the_lists_come_back() {
    if let Some(why) = no_display() {
        eprintln!("skipped: {why}");
        return;
    }
    let d = wc::displays().unwrap();
    eprintln!("screens: {d:?}");
    assert_eq!(d.iter().filter(|d| d.primary).count(), 1, "one main screen: {d:?}");
    assert!(d[0].primary, "the main screen comes first");
    assert!(d.iter().all(|d| d.width > 0 && d.height > 0 && !d.id.is_empty()));
    let w = wc::windows().unwrap();
    eprintln!("{} windows, e.g. {:?}", w.len(), w.iter().take(3).map(|w| &w.title).collect::<Vec<_>>());
    assert!(w.iter().all(|w| !w.title.trim().is_empty() && w.id.parse::<usize>().is_ok()));
    let c = wc::cameras().unwrap();
    eprintln!("cameras: {c:?}");
}

#[test]
fn the_main_screen_records_for_a_second_and_a_half() {
    if let Some(why) = no_display() {
        eprintln!("skipped: {why}");
        return;
    }
    let mut cap = wc::ScreenCapture::open(&wc::Target::Display(String::new()), true).unwrap();
    let (w, h) = cap.size();
    assert!(w > 0 && h > 0);
    let t0 = Instant::now();
    let (mut frames, mut last) = (0, None);
    while t0.elapsed() < Duration::from_millis(1500) {
        if let Some(f) = cap.grab().unwrap() {
            assert_eq!(f.data.len(), f.width as usize * f.height as usize * 4);
            frames += 1;
            last = Some(f);
        }
        std::thread::sleep(Duration::from_millis(33));
    }
    // The first frame always arrives; later ones only when something changed on screen.
    let f = last.expect("at least one frame in 1.5 s");
    eprintln!("{frames} new frames of {}x{} (opened at {w}x{h})", f.width, f.height);
    assert_eq!((f.width, f.height), (w, h));
    assert!(f.data.iter().any(|b| *b != 0), "the picture isn't all black");
}

#[test]
fn a_closed_window_handle_is_refused() {
    if let Some(why) = no_display() {
        eprintln!("skipped: {why}");
        return;
    }
    let e = wc::ScreenCapture::open(&wc::Target::Window("1".into()), false).err().unwrap();
    assert!(e.0.contains("closed"), "{e}");
    let e = wc::ScreenCapture::open(&wc::Target::Display("\\\\.\\NO-SUCH-SCREEN".into()), false).err().unwrap();
    assert!(e.0.contains("isn't connected"), "{e}");
}

#[test]
fn a_webcam_records_when_there_is_one() {
    let cams = match wc::cameras() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("skipped: {e}");
            return;
        }
    };
    let Some(cam) = cams.first() else {
        eprintln!("skipped: no camera on this machine");
        // No camera: opening says so instead of failing oddly.
        let e = wc::CameraCapture::open("", 1080).err().unwrap();
        assert!(e.0.contains("No camera"), "{e}");
        return;
    };
    let mut cap = match wc::CameraCapture::open(&cam.id, 1080) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("skipped: the camera didn't open: {e}");
            return;
        }
    };
    let (w, h) = cap.size();
    let t0 = Instant::now();
    let mut got = None;
    while t0.elapsed() < Duration::from_secs(4) && got.is_none() {
        got = cap.grab().unwrap();
        std::thread::sleep(Duration::from_millis(30));
    }
    let f = got.expect("a camera frame within 4 s");
    assert_eq!((f.width, f.height), (w, h));
    assert_eq!(f.data.len(), w as usize * h as usize * 4);
}

#[test]
fn the_system_sound_is_continuous() {
    use std::sync::{Arc, Mutex};
    let n = Arc::new(Mutex::new(0usize));
    let m = n.clone();
    let lb = match wc::Loopback::start(Box::new(move |s: &[f32]| *m.lock().unwrap() += s.len())) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("skipped: {e}");
            return;
        }
    };
    std::thread::sleep(Duration::from_millis(1200));
    let (rate, ch) = (lb.rate(), lb.channels());
    drop(lb);
    let frames = *n.lock().unwrap() / usize::from(ch);
    eprintln!("{frames} frames at {rate} Hz, {ch} channels");
    // At least a second's worth, playing or not.
    assert!(frames as f64 >= f64::from(rate) * 0.9, "{frames} frames at {rate} Hz");
}
