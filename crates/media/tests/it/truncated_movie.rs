//! Hollistic: a movie cut short (its index lists samples past the end of the file) is reported
//! at import instead of importing silently and showing black past the cut.

use std::io::Cursor;

use craft_media::isobmff::{Brand, Mp4Writer, SampleEntry, TrackConfig, WriteSample, WriterOptions};

/// A 48-frame (2 s) 24 fps Motion JPEG MOV with its index in front of the frames.
fn mov() -> Vec<u8> {
    let mut jpeg = Vec::new();
    image::RgbImage::from_fn(16, 16, |x, y| image::Rgb([(x * 15) as u8, (y * 15) as u8, 90]))
        .write_to(&mut Cursor::new(&mut jpeg), image::ImageFormat::Jpeg)
        .expect("jpeg");
    let mut w = Mp4Writer::new(Cursor::new(Vec::new()), WriterOptions::new(Brand::Mov)).expect("writer");
    let v = w.add_track(TrackConfig::new(SampleEntry::jpeg(16, 16), 24)).expect("video track");
    for _ in 0..48 {
        w.write_sample(v, WriteSample { data: &jpeg, duration: 1, composition_offset: 0, is_sync: true }).expect("frame");
    }
    w.finish_faststart().expect("finish").into_inner()
}

#[test]
fn a_movie_cut_short_is_reported_at_import() {
    let dir = std::env::temp_dir().join(format!("hollistic-truncated-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("mkdir");
    let whole = mov();
    let full = dir.join("whole.mov");
    std::fs::write(&full, &whole).expect("write");
    let (_, warning) = effectcraft_media::probe_noting(&full).expect("probe");
    assert_eq!(warning, None, "a whole movie imports quietly");
    // The last third of the frames gone, as when a copy stopped.
    let cut = dir.join("cut.mov");
    std::fs::write(&cut, &whole[..whole.len() * 2 / 3]).expect("write");
    let (f, warning) = effectcraft_media::probe_noting(&cut).expect("a cut movie still imports");
    let warning = warning.expect("a warning");
    assert!(warning.contains("cut.mov") && warning.contains("incomplete") && warning.contains("of 2.0 s"), "{warning}");
    assert!(f.duration.seconds() > 1.9, "its length is still the one the file says");
    let _ = std::fs::remove_dir_all(&dir);
}
