//! AI Upscale's temporal upscalers (RealViformer): a frame depends on its chunk
//! (fixed every 8 frames, restarted at a scene cut or a size change), its tags name the
//! frames in order, and the restorer gets the chunk's frames.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::sync::Mutex;

use effectcraft_effects::ai_filters::Restorer;
use effectcraft_effects::ai_upscale_seq::{CHUNK, Chunk, chunk_of, chunk_start, is_temporal, run, tags_of};
use effectcraft_effects::{Buf, EffectCtx, EffectEnv, EffectHost, LayerPixels, Params};
use effectcraft_raster::Image;

const FPS: f64 = 24.0;

/// Frame `t` of a texture moving 1 px a frame; `cut` from frame `cut` on: another picture.
fn frame(t: i64, w: u32, cut: Option<i64>) -> Image {
    let mut img = Image::new(w, 24);
    let other = cut.is_some_and(|c| t >= c);
    for y in 0..img.height {
        for x in 0..img.width {
            let u = (x as f32 + t as f32) * 0.3;
            let v = if other {
                [0.9, 0.1 + 0.05 * (y as f32 * 0.7).sin(), 0.8, 1.0]
            } else {
                [0.5 + 0.4 * u.sin(), 0.3 + 0.002 * y as f32, 0.6 - 0.3 * (u * 0.5).cos(), 1.0]
            };
            img.set(x, y, v);
        }
    }
    img
}

/// A host whose layer at layer time `t` is [`frame`] (32 px wide, or `narrow_before`'s frames
/// 16 px wide), with a cut from frame `cut` on.
#[derive(Default)]
struct Host {
    cut: Option<i64>,
    narrow_before: Option<i64>,
    asked: Mutex<Vec<i64>>,
}

impl Host {
    fn at(&self, i: i64) -> Buf {
        let w = if self.narrow_before.is_some_and(|n| i < n) { 16 } else { 32 };
        Buf { img: frame(i, w, self.cut), offset: [0.0, 0.0], scale: 1.0, draw_scale: 1.0 }
    }
}

impl EffectHost for Host {
    fn layer(&self, _: u64, _: bool) -> Option<LayerPixels> {
        None
    }
    fn audio(&self, _: u64, _: f64, _: usize, _: u32) -> Option<Vec<f32>> {
        None
    }
    fn self_at(&self, layer_time: f64, effects: usize) -> Option<Buf> {
        assert_eq!(effects, 2, "the input of the effect: the effects before it");
        let i = (layer_time * FPS).round() as i64;
        self.asked.lock().unwrap().push(i);
        Some(self.at(i))
    }
}

/// The chunk of frame `i` on `host` (none: no host), the source starting at `first`.
fn chunk(i: i64, host: Option<&Host>, first: Option<f64>) -> Chunk {
    let pr = Params::default();
    let h: Option<&dyn EffectHost> = host.map(|h| h as &dyn EffectHost);
    let ctx = EffectCtx {
        params: &pr,
        time: i as f64 / FPS,
        layer_size: [32.0, 24.0],
        seed: 7,
        adjustment: false,
        env: EffectEnv { host: h, frame_rate: FPS, effect_index: 2, layer_span: first.map(|f| (f, 100.0)), ..Default::default() },
    };
    let b = Host::default().at(i);
    let b = host.map_or(b, |h| h.at(i));
    chunk_of(&ctx, &b, effectcraft_effects::ai_filters::digest(&b.img))
}

#[test]
fn chunks_start_every_eight_frames_and_not_before_the_source() {
    assert_eq!(CHUNK, 8);
    let starts: Vec<i64> = (0..18).map(|i| chunk_start(i, None)).collect();
    assert_eq!(starts, [0, 0, 0, 0, 0, 0, 0, 0, 8, 8, 8, 8, 8, 8, 8, 8, 16, 16]);
    assert_eq!((chunk_start(-1, None), chunk_start(-8, None), chunk_start(-9, None)), (-8, -8, -16));
    assert_eq!(chunk_start(10, Some(9)), 9, "the source's first frame starts its chunk");
    assert_eq!(chunk_start(10, Some(3)), 8);
    assert_eq!(chunk_start(10, Some(12)), 8, "a first frame after this one changes nothing");
    assert!(is_temporal("realviformer") && !is_temporal("bhi_realplksr"));
}

/// The popup doesn't promise steadiness the measurements refuted (in order it
/// flickered more than frame by frame and than 4xBHI, the package's Written).
#[test]
fn the_label_says_temporal_not_steady() {
    let label = effectcraft_effects::ai_upscale::MODELS.iter().find(|m| m.0 == "realviformer").map(|m| m.1);
    assert_eq!(label, Some("Live action 4× · Temporal (RealViformer)"));
}

#[test]
fn tags_name_the_frames_in_order() {
    let a = tags_of(&[1, 2, 3]);
    assert_eq!(a, tags_of(&[1, 2, 3]), "the same in every run");
    assert_eq!(a[..2], tags_of(&[1, 2])[..], "a frame's tag is its prefix's");
    let b = tags_of(&[9, 2, 3]);
    assert!(a.iter().zip(&b).all(|(x, y)| x != y), "an earlier frame moves every later tag");
    assert_ne!(tags_of(&[2, 1]).last(), tags_of(&[1, 2]).last(), "the order counts");
    assert!(a.iter().all(|t| *t != 0), "0 means no frame before");
    assert!(tags_of(&[]).is_empty());
}

#[test]
fn a_frame_depends_on_its_chunk_back_to_a_cut() {
    // Frame 11: frames 8, 9 and 10 before it.
    let h = Host::default();
    let c = chunk(11, Some(&h), None);
    assert_eq!((c.earlier.len(), c.tags.len()), (3, 4));
    assert_eq!(*h.asked.lock().unwrap(), [10, 9, 8], "read back from the frame before");
    assert_eq!(c.earlier[0].data, frame(8, 32, None).data, "oldest first");
    assert_eq!(c.key, "ai-upscale-00000007-2", "the effect instance");
    // The chunk start: no earlier frame.
    assert!(chunk(8, Some(&Host::default()), None).earlier.is_empty());
    // A cut before frame 10: frames 10 and 11 only.
    let cut = chunk(11, Some(&Host { cut: Some(10), ..Host::default() }), None);
    assert_eq!(cut.earlier.len(), 1, "only frame 10, after the cut");
    // A frame of another size ends the chunk too.
    assert_eq!(chunk(11, Some(&Host { narrow_before: Some(9), ..Host::default() }), None).earlier.len(), 2);
    // The source starts at frame 10.
    assert_eq!(chunk(11, Some(&Host::default()), Some(10.0 / FPS)).earlier.len(), 1);
    // No host: the frame alone (the first-frame step), its tag its own.
    let alone = chunk(11, None, None);
    assert!(alone.earlier.is_empty());
    assert_eq!(alone.tags.len(), 1);
    // The result's key moves with an earlier frame (another cut) but not with the frame alone.
    assert_ne!(c.tag(), cut.tag());
    assert_eq!(
        c.tags[3],
        tags_of(
            &c.earlier
                .iter()
                .map(effectcraft_effects::ai_filters::digest)
                .chain([effectcraft_effects::ai_filters::digest(&frame(11, 32, None))])
                .collect::<Vec<_>>()
        )[3]
    );
}

/// Records what the effect asks for.
#[derive(Default)]
struct Rec {
    seq: Mutex<Vec<(String, usize, Vec<u64>)>>,
    single: Mutex<usize>,
}

impl Restorer for Rec {
    fn fingerprint(&self) -> u64 {
        1
    }
    fn restore(&self, _: &str, _: &std::collections::BTreeMap<String, f64>, _: &Image) -> Option<Image> {
        None
    }
    fn upscale(&self, _: &str, f: u8, img: &Image) -> Option<Image> {
        *self.single.lock().unwrap() += 1;
        Some(Image::new(img.width * u32::from(f), img.height * u32::from(f)))
    }
    fn upscale_seq(&self, _: &str, f: u8, key: &str, frames: &[&Image], tags: &[u64]) -> Option<Image> {
        self.seq.lock().unwrap().push((key.to_string(), frames.len(), tags.to_vec()));
        let last = frames.last()?;
        Some(Image::new(last.width * u32::from(f), last.height * u32::from(f)))
    }
}

#[test]
fn a_temporal_model_gets_its_chunk_and_the_others_the_frame() {
    let h = Host::default();
    let c = chunk(10, Some(&h), None);
    let img = h.at(10).img;
    let r = Rec::default();
    let out = run(&r, "realviformer", 4, &img, Some(&c)).unwrap();
    assert_eq!((out.width, out.height), (128, 96));
    let seq = r.seq.lock().unwrap().clone();
    assert_eq!(seq, [(c.key.clone(), 3, c.tags.clone())]);
    run(&r, "bhi_realplksr", 4, &img, None).unwrap();
    assert_eq!(*r.single.lock().unwrap(), 1);
    // A restorer without sequences runs the frame alone (the default `upscale_seq`).
    struct Plain;
    impl Restorer for Plain {
        fn fingerprint(&self) -> u64 {
            2
        }
        fn restore(&self, _: &str, _: &std::collections::BTreeMap<String, f64>, _: &Image) -> Option<Image> {
            None
        }
        fn upscale(&self, _: &str, f: u8, img: &Image) -> Option<Image> {
            Some(Image::new(img.width * u32::from(f), 1))
        }
    }
    assert_eq!(run(&Plain, "realviformer", 2, &img, Some(&c)).map(|i| i.width), Some(64));
}
