//! Generative Fill's held frames repeat a file in `footage.sequence` instead of copying
//! it. With Force Alphabetical Order the real reader shows it at each place (numbered names would be
//! read by their numbers); and a fill frame, an alpha-limited 16-bit PNG, comes in
//! premultiplied, its colours as stored (Preserve RGB).

use effectcraft_media::MediaPool;
use effectcraft_project::{Footage, FootageKind, ItemId};
use effectcraft_render::FootageSource;
use effectcraft_time::FrameRate;

fn write_png(path: &std::path::Path, rgba: [u16; 4]) {
    let px: Vec<u16> = (0..16).flat_map(|_| rgba).collect();
    let bytes: Vec<u8> = px.iter().flat_map(|v| v.to_ne_bytes()).collect();
    image::save_buffer(path, &bytes, 4, 4, image::ExtendedColorType::Rgba16).unwrap();
}

#[test]
fn repeated_paths_render_the_same_frame() {
    let d = std::env::temp_dir().join(format!("ec-sequence-repeats-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    let (a, b) = (d.join("fill_00000.png"), d.join("fill_00001.png"));
    write_png(&a, [40000, 20000, 10000, 65535]);
    write_png(&b, [10000, 30000, 50000, 32768]);
    let (pa, pb) = (a.to_string_lossy().to_string(), b.to_string_lossy().to_string());
    let rate = FrameRate::new(30, 1);
    let footage = Footage {
        path: pa.clone(),
        kind: FootageKind::Sequence,
        width: 4,
        height: 4,
        has_video: true,
        codec: "PNG".into(),
        preserve_rgb: true,
        alphabetical: true,
        sequence: vec![pa.clone(), pa.clone(), pb.clone(), pb, pa],
        frame_rate: rate,
        duration: rate.tick_of(5),
        ..Default::default()
    };
    let pool = MediaPool::new();
    let frame = |k: i64| pool.frame(ItemId(1), &footage, rate.tick_of(k)).expect("a frame");
    let close = |a: f32, b: f32| (a - b).abs() < 1e-3;
    let v = |x: u16| f32::from(x) / 65535.0;
    for k in [0, 1, 4] {
        let p = frame(k).data[0];
        assert!(close(p[0], v(40000)) && close(p[1], v(20000)) && p[3] == 1.0, "frame {k}: {p:?}");
    }
    for k in [2, 3] {
        let p = frame(k).data[0];
        let a = v(32768);
        assert!(close(p[3], a) && close(p[2], v(50000) * a), "frame {k} is premultiplied: {p:?}");
    }
    let _ = std::fs::remove_dir_all(&d);
}
