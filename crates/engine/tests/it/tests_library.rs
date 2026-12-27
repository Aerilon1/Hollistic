//! The Library's commands: the sounds written on first use and added on a free audio
//! track, the vector and emoji stickers added as animated clips.

use std::sync::Arc;

use effectcraft_library::{sfx, stickers};
use effectcraft_project::edit_sequence::{self, BarKind};
use effectcraft_project::{Footage, FootageKind, Layer, LayerId};
use effectcraft_time::{FrameRate, Tick};
use serde_json::json;

use effectcraft_engine::Session;

/// `*.mp4`: 10 s of picture and sound; `*.wav`: 0.5 s of sound.
struct Media;
impl effectcraft_engine::Importer for Media {
    fn probe(&self, path: &str) -> std::result::Result<Footage, String> {
        let wav = path.ends_with(".wav");
        Ok(Footage {
            path: path.to_string(),
            kind: if wav { FootageKind::Audio } else { FootageKind::Video },
            width: 64,
            height: 36,
            frame_rate: FrameRate::FPS_30,
            duration: Tick::from_seconds_f64(match std::fs::metadata(path) {
                // A background sound: as long as the file that was written.
                Ok(m) if path.contains("rain") => (m.len() - 44) as f64 / 2.0 / f64::from(sfx::RATE),
                _ if wav => 0.5,
                _ => 10.0,
            }),
            has_video: !wav,
            has_audio: true,
            loop_count: 1,
            ..Default::default()
        })
    }
}

fn session() -> Session {
    let mut s = Session { importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("project.setup", json!({"name": "Master", "width": 192, "height": 108, "frameRate": 30, "duration": 60})).unwrap();
    s
}

fn layer(s: &Session, id: u64) -> Layer {
    s.active_comp().unwrap().layer(LayerId(id)).unwrap().clone()
}

fn layers(s: &Session) -> usize {
    s.active_comp().unwrap().layers.len()
}

#[test]
fn the_library_lists_its_sounds_and_writes_their_wavs() {
    let mut s = session();
    let r = s.execute("library.sounds", json!({})).unwrap();
    let sounds = r["sounds"].as_array().unwrap();
    assert_eq!(sounds.len(), sfx::SOUNDS.len());
    for (row, sound) in sounds.iter().zip(&sfx::SOUNDS) {
        assert_eq!(row["id"], sound.id);
        let bytes = std::fs::read(row["path"].as_str().unwrap()).unwrap();
        assert_eq!(bytes, sfx::wav(sound), "{}", sound.id);
    }
    // Five vector stickers and six emoji.
    assert_eq!(r["stickers"].as_array().unwrap().len(), 11);
    // A second call keeps the files.
    assert_eq!(s.execute("library.sounds", json!({})).unwrap(), r);
}

#[test]
fn a_sound_goes_on_a_free_audio_track_at_the_given_time_without_moving_anything() {
    let mut s = session();
    let mp4 = s.execute("file.import", json!({"paths": ["/m/a.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    let a = s.execute("clip.add", json!({"item": mp4, "lane": 0, "time": 0.0})).unwrap()["layer"].as_u64().unwrap();
    let before = layer(&s, a);
    let r = s.execute("library.addSound", json!({"id": "pop", "time": 2.0})).unwrap();
    // A1 is busy under the picture's sound: the pop takes A2.
    assert_eq!(r["lane"], 1);
    let l = layer(&s, r["layer"].as_u64().unwrap());
    assert_eq!(l.in_point, Tick::from_seconds_f64(2.0));
    let c = s.active_comp().unwrap();
    assert_eq!(edit_sequence::layout(&s.project, c).bar(l.id, BarKind::Audio).map(|b| b.lane), Some(1));
    let after = layer(&s, a);
    assert_eq!((after.in_point, after.out_point), (before.in_point, before.out_point));
    // The same sound again reuses its footage; where the first one has ended, A1 is not free (the
    // picture's sound), so A2 again.
    let again = s.execute("library.addSound", json!({"id": "pop", "time": 5.0})).unwrap();
    assert_eq!(again["item"], r["item"]);
    // One undo step takes the clip and its footage back.
    let n = layers(&s);
    assert!(s.undo());
    assert_eq!(layers(&s), n - 1);
    assert!(s.undo());
    assert_eq!(layers(&s), n - 2);
    assert!(s.project.items.values().all(|i| !matches!(&i.kind, effectcraft_project::ItemKind::Footage(f) if f.path.ends_with("pop.wav"))));
}

#[test]
fn an_unknown_sound_or_sticker_and_a_plain_composition_are_refused() {
    let mut s = session();
    let e = s.execute("library.addSound", json!({"id": "kazoo"})).unwrap_err().to_string();
    assert!(e.contains("whoosh"), "{e}");
    let e = s.execute("library.addSticker", json!({"id": "kazoo"})).unwrap_err().to_string();
    assert!(e.contains("arrow") && e.contains("fire"), "{e}");
    assert!(s.execute("library.addSound", json!({})).is_err());
    let mut plain = Session::default();
    plain.execute("project.setup", json!({"kind": "comp"})).unwrap();
    plain.execute("sequence.convert", json!({"on": false})).unwrap(); // the classic start is a sequence now
    assert!(plain.execute("library.addSound", json!({"id": "pop"})).is_err());
    assert!(plain.execute("library.addSticker", json!({"id": "arrow"})).is_err());
    assert_eq!(layers(&s), 0);
}

#[test]
fn every_vector_sticker_adds_one_animated_clip_in_one_undo_step() {
    for st in stickers::stickers() {
        let mut s = session();
        let r = s.execute("library.addSticker", json!({"id": st.id, "time": 1.0})).unwrap();
        let l = layer(&s, r["layer"].as_u64().unwrap());
        assert_eq!(layers(&s), 1, "{}", st.id);
        assert_eq!(l.name, st.name);
        assert_eq!(l.in_point, Tick::from_seconds_f64(1.0), "{}", st.id);
        assert_eq!(l.out_point - l.in_point, Tick::from_seconds_f64(st.seconds), "{}", st.id);
        // It pops (scale keys, 0 % at the start), and fades out to nothing at the end.
        let scale = l.props.prop("transform/scale").unwrap();
        assert!(scale.keys.len() >= 3, "{} doesn't pop", st.id);
        assert_eq!(scale.value_at(Tick::ZERO), effectcraft_keyframe::Value::Vec3([0.0, 0.0, 100.0]), "{}", st.id);
        let opacity = l.props.prop("transform/opacity").unwrap();
        assert_eq!(opacity.value_at(Tick::from_seconds_f64(st.seconds)), effectcraft_keyframe::Value::Scalar(0.0), "{}", st.id);
        // It has shapes: a path / ellipse / star group with a stroke or a fill.
        let contents = l.props.sub("contents").unwrap();
        assert_eq!(contents.children.len(), 1, "{}", st.id);
        let json = serde_json::to_string(contents).unwrap();
        assert!(json.contains("\"stroke\"") || json.contains("\"fill\""), "{}", st.id);
        assert_eq!(json.contains("\"trim\""), st.draw_on.is_some(), "{} draws on", st.id);
        assert!(s.undo(), "{}", st.id);
        assert_eq!(layers(&s), 0, "{}: more than one undo step", st.id);
    }
}

#[test]
fn the_circle_draws_on_and_the_arrow_nudges_and_the_star_turns() {
    let mut s = session();
    let circle = s.execute("library.addSticker", json!({"id": "circle"})).unwrap()["layer"].as_u64().unwrap();
    let arrow = s.execute("library.addSticker", json!({"id": "arrow", "time": 3.0})).unwrap()["layer"].as_u64().unwrap();
    let star = s.execute("library.addSticker", json!({"id": "star-burst", "time": 6.0, "duration": 4.0})).unwrap()["layer"].as_u64().unwrap();
    // The circle's trim end runs 0 → 100 % in half a second.
    let c = layer(&s, circle);
    let trim = effectcraft_project::PropGroup::clone(c.props.sub("contents").unwrap());
    let text = serde_json::to_string(&trim).unwrap();
    assert!(text.contains("\"trim\""));
    // The arrow's position moves; the star's rotation reaches 30 degrees at its end.
    let a = layer(&s, arrow);
    let pos = a.props.prop("transform/position").unwrap();
    assert_ne!(pos.value_at(Tick::from_seconds_f64(0.5)), pos.value_at(Tick::ZERO));
    let st = layer(&s, star);
    assert_eq!(st.out_point - st.in_point, Tick::from_seconds_f64(4.0));
    let rot = st.props.prop("transform/rotation").unwrap();
    assert_eq!(rot.value_at(Tick::from_seconds_f64(4.0)), effectcraft_keyframe::Value::Scalar(30.0));
}

#[test]
fn an_emoji_sticker_is_a_one_emoji_text_layer_that_pops() {
    let mut s = session();
    let r = s.execute("library.addSticker", json!({"id": "fire", "time": 0.5, "duration": 1.5})).unwrap();
    let l = layer(&s, r["layer"].as_u64().unwrap());
    assert_eq!(l.in_point, Tick::from_seconds_f64(0.5));
    assert_eq!(l.out_point - l.in_point, Tick::from_seconds_f64(1.5));
    let text = serde_json::to_string(&l.props).unwrap();
    assert!(text.contains('\u{1F525}'), "the layer's text is the emoji");
    let scale = l.props.prop("transform/scale").unwrap();
    assert!(scale.keys.len() >= 3);
    assert_eq!(scale.value_at(Tick::ZERO), effectcraft_keyframe::Value::Vec3([0.0, 0.0, 100.0]));
    assert_eq!(layers(&s), 1);
    assert!(s.undo());
    assert_eq!(layers(&s), 0);
}

/// A vector sticker went through `clip.addLayer`'s placement: onto the track
/// above the clips under the playhead whatever was later on it, overwriting (cutting) a title that
/// started inside the sticker's two seconds, or with ripple on pushing the clips after it. It now
/// takes the first track that is free (and neither locked nor hidden) for its whole length, as an
/// emoji sticker (`clip.addTitle`) does, and moves nothing.
#[test]
fn a_sticker_takes_a_free_track_and_never_cuts_or_pushes_a_clip() {
    for ripple in ["off", "all"] {
        for id in ["arrow", "fire"] {
            let mut s = session();
            s.execute("sequence.settings", json!({"ripple": ripple})).unwrap();
            let mp4 = s.execute("file.import", json!({"paths": ["/m/a.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
            let a = s.execute("clip.add", json!({"item": mp4, "lane": 0, "time": 0.0, "mode": "overwrite"})).unwrap()["layer"].as_u64().unwrap();
            let title = s.execute("clip.addTitle", json!({"text": "Hi", "time": 1.0, "duration": 3.0})).unwrap();
            assert_eq!(title["lane"], 1);
            let later = s.execute("clip.add", json!({"item": mp4, "lane": 2, "time": 20.0, "mode": "overwrite"})).unwrap()["layer"].as_u64().unwrap();
            let spans = |s: &Session| [a, title["layer"].as_u64().unwrap(), later].map(|id| (layer(s, id).in_point, layer(s, id).out_point));
            let before = spans(&s);
            let r = s.execute("library.addSticker", json!({"id": id, "time": 0.5})).unwrap();
            assert_eq!(spans(&s), before, "{id}, ripple {ripple}: a clip was cut or moved");
            let st = layer(&s, r["layer"].as_u64().unwrap());
            let c = s.active_comp().unwrap();
            let lane = edit_sequence::layout(&s.project, c).bar(st.id, BarKind::Video).map(|b| b.lane);
            assert_eq!(lane, Some(2), "{id}, ripple {ripple}: V2 is busy from 1 s, V3 is free for 0.5 .. 2.5 s");
            assert_eq!((st.in_point, st.out_point), (Tick::from_seconds_f64(0.5), Tick::from_seconds_f64(2.5)), "{id}");
            assert!(s.undo());
            assert_eq!(spans(&s), before);
        }
    }
}

/// A hidden video track is no place for a sticker, a muted or locked audio
/// track none for a sound, and a sound given a busy `lane` moves up instead of overwriting the
/// sound there.
#[test]
fn stickers_and_sounds_skip_hidden_muted_locked_and_busy_tracks() {
    let mut s = session();
    let mp4 = s.execute("file.import", json!({"paths": ["/m/a.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    let a = s.execute("clip.add", json!({"item": mp4, "lane": 0, "time": 0.0, "mode": "overwrite"})).unwrap()["layer"].as_u64().unwrap();
    s.execute("clip.add", json!({"item": mp4, "lane": 2, "time": 20.0, "mode": "overwrite"})).unwrap();
    s.execute("tracks.set", json!({"index": 1, "off": true})).unwrap();
    s.execute("tracks.set", json!({"audio": true, "index": 1, "off": true})).unwrap();
    let r = s.execute("library.addSticker", json!({"id": "star-burst", "time": 1.0})).unwrap();
    let c = s.active_comp().unwrap();
    assert_eq!(edit_sequence::layout(&s.project, c).bar(LayerId(r["layer"].as_u64().unwrap()), BarKind::Video).map(|b| b.lane), Some(2), "V2 is hidden");
    let r = s.execute("library.addSound", json!({"id": "pop", "time": 1.0})).unwrap();
    assert_eq!(r["lane"], 2, "A1 is busy and A2 muted");
    s.execute("tracks.set", json!({"audio": true, "index": 1, "off": false, "locked": true})).unwrap();
    let before = layer(&s, a);
    let r = s.execute("library.addSound", json!({"id": "ding", "time": 1.0, "lane": 0})).unwrap();
    assert_eq!(r["lane"], 3, "A1 busy, A2 locked, A3 has the pop");
    let after = layer(&s, a);
    assert_eq!((after.in_point, after.out_point), (before.in_point, before.out_point), "the picture's sound wasn't overwritten");
}

/// The emoji sticker's text size already follows the sequence's height
/// (220 px at 1080), and its scale did again: twice the size on a 4K sequence, a tenth of a tenth on
/// a 108-pixel one. Its scale now settles at 100 %, a vector sticker's at height / 1080.
#[test]
fn an_emoji_sticker_is_scaled_by_the_height_once() {
    let mut s = Session { importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("project.setup", json!({"name": "UHD", "width": 3840, "height": 2160, "frameRate": 30, "duration": 60})).unwrap();
    let e = s.execute("library.addSticker", json!({"id": "fire", "time": 0.0})).unwrap()["layer"].as_u64().unwrap();
    let v = s.execute("library.addSticker", json!({"id": "arrow", "time": 0.0})).unwrap()["layer"].as_u64().unwrap();
    let settled = |id: u64| layer(&s, id).props.prop("transform/scale").unwrap().value_at(Tick::from_seconds_f64(1.0));
    assert_eq!(settled(e), effectcraft_keyframe::Value::Vec3([100.0, 100.0, 100.0]));
    assert_eq!(settled(v), effectcraft_keyframe::Value::Vec3([200.0, 200.0, 100.0]));
    let text = serde_json::to_string(&layer(&s, e).props).unwrap();
    assert!(text.contains("440"), "the emoji is 440 px at 2160");
}

/// A cached sound was kept when its size matched, so a sound re-tuned in a
/// later build (same length) stayed the old one for good; rewriting it in place would change the
/// projects already using it. Each version of a sound now has its own file: a stale file where the
/// old layout kept it is neither used nor touched.
#[test]
fn a_retuned_sound_gets_its_own_file_and_the_old_one_stays() {
    let mut s = session();
    let folder = std::path::PathBuf::from(s.execute("library.sounds", json!({})).unwrap()["folder"].as_str().unwrap());
    let ding = sfx::find("ding").unwrap();
    let stale = vec![7u8; sfx::wav(ding).len()];
    std::fs::create_dir_all(&folder).unwrap();
    std::fs::write(folder.join("ding.wav"), &stale).unwrap();
    let r = s.execute("library.sounds", json!({})).unwrap();
    let row = r["sounds"].as_array().unwrap().iter().find(|x| x["id"] == "ding").unwrap().clone();
    let path = std::path::PathBuf::from(row["path"].as_str().unwrap());
    assert_ne!(path, folder.join("ding.wav"));
    assert_eq!(std::fs::read(&path).unwrap(), sfx::wav(ding));
    assert_eq!(std::fs::read(folder.join("ding.wav")).unwrap(), stale, "the old file is left alone");
    let added = s.execute("library.addSound", json!({"id": "ding", "time": 0.0})).unwrap();
    assert_eq!(added["path"].as_str(), Some(path.to_string_lossy().as_ref()));
}

/// Every emoji sticker draws in colour (the colour glyphs through
/// `clip.addTitle`, no stroke), at its settled size, on a machine with a colour emoji font.
#[test]
fn every_emoji_sticker_draws_in_colour() {
    use effectcraft_text::fonts;
    fonts::scan_system();
    let inter = fonts::resolve("Inter", "Regular").face;
    for (id, _, e) in stickers::EMOJI {
        let Some(ch) = e.chars().next() else { continue };
        let face = fonts::fallback_for(ch, inter);
        if !fonts::face(face).glyph(ch).is_some_and(|g| effectcraft_text::color_glyphs::color_glyph(face, g).is_some()) {
            eprintln!("{id}: no colour emoji font for it here: nothing to check");
            continue;
        }
        let mut s = Session { importer: Some(Arc::new(Media)), ..Default::default() };
        s.execute("project.setup", json!({"name": "Master", "width": 640, "height": 360, "frameRate": 30, "duration": 10})).unwrap();
        let lid = s.execute("library.addSticker", json!({"id": id, "time": 0.0})).unwrap()["layer"].as_u64().unwrap();
        let cid = s.active_comp_id().unwrap();
        let comp = s.project.comp(cid).unwrap();
        let l = comp.layer(LayerId(lid)).unwrap();
        let ctx = effectcraft_render::EvalCtx::new(&s.project, cid, comp, Tick::from_seconds_f64(1.0));
        let geom = effectcraft_render::text::text_geom(&ctx, l).expect("a text layer");
        assert!(geom.glyphs.iter().any(|g| g.color.is_some()), "{id}: the emoji is a colour glyph");
        let buf = effectcraft_render::text::render(&ctx, l, 1.0);
        let (mut opaque, mut coloured) = (0, 0);
        for p in &buf.img.data {
            if p[3] > 0.6 {
                opaque += 1;
                let c = [p[0] / p[3], p[1] / p[3], p[2] / p[3]];
                if c[0].max(c[1]).max(c[2]) - c[0].min(c[1]).min(c[2]) > 0.25 {
                    coloured += 1;
                }
            }
        }
        assert!(opaque > 200, "{id}: drawn ({opaque} opaque pixels)");
        assert!(coloured * 3 > opaque, "{id}: in colour ({coloured} of {opaque})");
    }
}

/// A background sound lasts as long as it is asked to, from one file with the sound repeated.
#[test]
fn a_background_sound_fills_the_time_it_is_given() {
    let mut s = session();
    let r = s.execute_checked("library.addSound", json!({"id": "rain", "time": 1.0, "duration": 45.0})).unwrap();
    let l = layer(&s, r["layer"].as_u64().unwrap());
    assert_eq!((l.in_point, l.out_point), (Tick::from_seconds_f64(1.0), Tick::from_seconds_f64(46.0)));
    let rain = sfx::find("rain").unwrap();
    assert_eq!(std::fs::metadata(r["path"].as_str().unwrap()).unwrap().len(), 44 + 2 * 3 * (rain.seconds * f64::from(sfx::RATE)) as u64);
    let e = s.execute_checked("library.addSound", json!({"id": "pop", "duration": 5.0})).unwrap_err().to_string();
    assert!(e.contains("background"), "{e}");
    assert!(s.execute_checked("library.addSound", json!({"id": "rain", "duration": 1e9})).is_err());
}
