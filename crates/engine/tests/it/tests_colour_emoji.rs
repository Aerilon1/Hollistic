//! A caption with an emoji draws it in colour (captions are text layers: the same
//! colour-glyph path as titles).

use std::sync::Arc;

use effectcraft_engine::Session;
use effectcraft_project::{Footage, FootageKind, ItemId, Layer};
use effectcraft_render::{FootageSource, Image};
use effectcraft_time::{FrameRate, Tick};
use serde_json::json;

struct Silent;
impl FootageSource for Silent {
    fn frame(&self, _: ItemId, _: &Footage, _: Tick) -> Option<Arc<Image>> {
        None
    }
}

struct Media;
impl effectcraft_engine::Importer for Media {
    fn probe(&self, path: &str) -> std::result::Result<Footage, String> {
        Ok(Footage {
            path: path.to_string(),
            kind: FootageKind::Video,
            width: 64,
            height: 36,
            frame_rate: FrameRate::FPS_30,
            duration: Tick::from_seconds_f64(4.0),
            has_video: true,
            has_audio: true,
            loop_count: 1,
            ..Default::default()
        })
    }
}

/// Whether the machine has a colour emoji font for "🔥" (Windows ships Segoe UI Emoji).
fn colour_emoji_font() -> bool {
    use effectcraft_text::fonts;
    fonts::scan_system();
    let inter = fonts::resolve("Inter", "Regular").face;
    let id = fonts::fallback_for('🔥', inter);
    let ok = fonts::face(id).glyph('🔥').is_some_and(|g| effectcraft_text::color_glyphs::color_glyph(id, g).is_some());
    if !ok {
        eprintln!("no colour emoji font installed: nothing to check");
    }
    ok
}

#[test]
fn a_caption_with_an_emoji_draws_it_in_colour() {
    if !colour_emoji_font() {
        return;
    }
    let mut s = Session { footage: Arc::new(Silent), importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("comp.new", json!({"name": "Main", "width": 1280, "height": 720, "duration": 4, "frameRate": 30})).unwrap();
    let item = s.execute("file.import", json!({"paths": ["/m/fire.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    let words = json!([{"text": "Fire", "start": 0.2, "end": 0.5}, {"text": "🔥", "start": 0.55, "end": 0.8}, {"text": "here", "start": 0.85, "end": 1.6}]);
    s.execute("captions.setTranscript", json!({"item": item, "words": words, "covered": [[0, 4]]})).unwrap();
    s.execute("layer.addItem", json!({"item": item})).unwrap();
    s.execute("captions.addTrack", json!({"mode": "long"})).unwrap();
    let cid = s.active_comp_id().unwrap();
    let comp = s.project.comp(cid).unwrap();
    let l: &Layer =
        comp.layers.iter().find(|l| l.caption.is_some() && effectcraft_captions::sync::layer_text(l).contains('🔥')).expect("a caption with the emoji");
    let t = Tick::from_seconds_f64(1.0);
    let ctx = effectcraft_render::EvalCtx::new(&s.project, cid, comp, t);
    let geom = effectcraft_render::text::text_geom(&ctx, l).expect("a text layer");
    let fire = geom.glyphs.iter().find(|g| g.color.is_some()).expect("the emoji is a colour glyph");
    let b = effectcraft_path::bounds(&[fire.path()]).expect("its ink");
    let buf = effectcraft_render::text::render(&ctx, l, 1.0);
    let (w, h) = (buf.img.width as i64, buf.img.height as i64);
    let (mut opaque, mut coloured) = (0, 0);
    for y in (b.y0 + buf.offset[1]).floor() as i64..(b.y1 + buf.offset[1]).ceil() as i64 {
        for x in (b.x0 + buf.offset[0]).floor() as i64..(b.x1 + buf.offset[0]).ceil() as i64 {
            if x < 0 || y < 0 || x >= w || y >= h {
                continue;
            }
            let p = buf.img.data[(y * w + x) as usize];
            if p[3] > 0.6 {
                opaque += 1;
                let c = [p[0] / p[3], p[1] / p[3], p[2] / p[3]];
                if c[0].max(c[1]).max(c[2]) - c[0].min(c[1]).min(c[2]) > 0.25 {
                    coloured += 1;
                }
            }
        }
    }
    assert!(opaque > 200, "the emoji is drawn: {opaque} opaque pixels in its box");
    assert!(coloured * 2 > opaque, "in colour: {coloured} of {opaque}");
}
