//! Cut to Active Speaker (`edit.cutToSpeaker`) on generated media: two cameras on
//! V1 / V2, two microphones on A1 / A2 with a voice on each (and the other's bleed), or a room
//! microphone with Find Speakers' ids. The picture track is cut within a frame of each turn, in
//! one undo step.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::sync::Arc;

use effectcraft_project::captions::{CaptionTrack, Captions, Mode, SourceKey};
use effectcraft_project::{Footage, FootageKind, ItemId, Layer, LayerId};
use effectcraft_render::{FootageSource, Image};
use effectcraft_time::{FrameRate, Tick};
use serde_json::{Value, json};

use effectcraft_engine::Session;

/// A's turns and B's (seconds): B's "yes" at 11.3 is a short reply.
const A_TURNS: [(f64, f64); 2] = [(0.2, 3.0), (7.5, 11.0)];
const B_TURNS: [(f64, f64); 3] = [(3.4, 7.0), (11.3, 11.7), (12.5, 16.0)];

fn talking(turns: &[(f64, f64)], t: f64) -> bool {
    turns.iter().any(|(a, b)| (*a..*b).contains(&t))
}

/// `mic-a.wav` hears A at about -20 dBFS and B 20 dB lower; `mic-b.wav` the other way round; a
/// voice is two harmonics with a syllable rate. Cameras have no sound unless the name has `snd`.
struct Voices;
impl FootageSource for Voices {
    fn frame(&self, _: ItemId, _: &Footage, _: Tick) -> Option<Arc<Image>> {
        None
    }
    fn audio(&self, item: ItemId, f: &Footage, t: Tick, frames: usize, rate: u32) -> Option<Vec<f32>> {
        self.audio_track(item, f, 0, t, frames, rate)
    }
    fn audio_track(&self, _: ItemId, f: &Footage, _: u32, t: Tick, frames: usize, rate: u32) -> Option<Vec<f32>> {
        let (own, other): (&[(f64, f64)], &[(f64, f64)]) = if f.path.contains("mic-b") { (&B_TURNS, &A_TURNS) } else { (&A_TURNS, &B_TURNS) };
        let room = f.path.contains("room");
        let mut out = Vec::with_capacity(frames * 2);
        for i in 0..frames {
            let s = t.seconds() + i as f64 / rate as f64;
            let voice = |f0: f64| {
                (0.7 * (std::f64::consts::TAU * f0 * s).sin() + 0.3 * (std::f64::consts::TAU * 2.0 * f0 * s).sin())
                    * (0.75 + 0.25 * (std::f64::consts::TAU * 4.0 * s).sin())
            };
            let mut v = 0.0005 * (s * 7919.0).sin();
            if talking(own, s) {
                v += 0.14 * voice(140.0);
            }
            if talking(other, s) {
                v += if room { 0.14 } else { 0.014 } * voice(210.0);
            }
            out.push(v as f32);
            out.push(v as f32);
        }
        Some(out)
    }
}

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
            duration: Tick::from_seconds_f64(18.0),
            has_video: !wav,
            has_audio: wav || path.contains("snd"),
            loop_count: 1,
            ..Default::default()
        })
    }
}

fn import(s: &mut Session, path: &str) -> u64 {
    s.execute("file.import", json!({"paths": [path]})).unwrap()["items"][0].as_u64().unwrap()
}

fn add(s: &mut Session, item: u64, p: Value) -> LayerId {
    let mut p = p;
    p["item"] = json!(item);
    p["time"] = json!(0.0);
    // Overwrite: an insert at 0 would ripple the clips already there.
    p["mode"] = json!("overwrite");
    LayerId(s.execute("clip.add", p).unwrap()["layer"].as_u64().unwrap())
}

/// A sequence with the two cameras on V1 / V2 and (`mics`) the two microphones on A1 / A2. Each
/// test names its files apart: the silence envelopes are cached per file for the process.
struct Podcast {
    s: Session,
    cam_a: (u64, LayerId),
    cam_b: (u64, LayerId),
}

fn podcast(tag: &str, mics: bool, cam_sound: bool) -> Podcast {
    let mut s = Session { footage: Arc::new(Voices), importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("project.setup", json!({"name": "Podcast", "width": 64, "height": 36, "frameRate": 30, "duration": 18})).unwrap();
    let snd = if cam_sound { "-snd" } else { "" };
    let a = import(&mut s, &format!("/sc/{tag}-cam-a{snd}.mp4"));
    let b = import(&mut s, &format!("/sc/{tag}-cam-b.mp4"));
    let la = add(&mut s, a, json!({"lane": 0}));
    let lb = add(&mut s, b, json!({"lane": 1}));
    if mics {
        // Under camera A's own sound (A1) when it has some.
        let first = u64::from(cam_sound);
        let ma = import(&mut s, &format!("/sc/{tag}-mic-a.wav"));
        let mb = import(&mut s, &format!("/sc/{tag}-mic-b.wav"));
        add(&mut s, ma, json!({"audioLane": first}));
        add(&mut s, mb, json!({"audioLane": first + 1}));
    }
    Podcast { s, cam_a: (a, la), cam_b: (b, lb) }
}

/// The picture clips on video lane `lane`, by in point.
fn track(s: &Session, lane: u16) -> Vec<Layer> {
    let mut v: Vec<Layer> = s.active_comp().unwrap().layers.iter().filter(|l| l.clip.as_ref().and_then(|m| m.video) == Some(lane)).cloned().collect();
    v.sort_by_key(|l| l.in_point);
    v
}

/// (in, out, source item) of each piece, seconds.
fn pieces(s: &Session, lane: u16) -> Vec<(f64, f64, u64)> {
    track(s, lane).iter().map(|l| (l.in_point.seconds(), l.out_point.seconds(), l.source.item().map_or(0, |i| i.0))).collect()
}

const FRAME: f64 = 1.0 / 30.0;

fn assert_cuts(got: &[(f64, f64, u64)], want: &[(f64, u64)]) {
    assert_eq!(got.len(), want.len(), "{got:?}");
    for (g, w) in got.iter().zip(want) {
        assert!((g.0 - w.0).abs() <= FRAME + 1e-9, "a cut at {} for a turn at {}: {got:?}", g.0, w.0);
        assert_eq!(g.2, w.1, "{got:?}");
    }
    assert!(got.windows(2).all(|w| (w[0].1 - w[1].0).abs() < 1e-9), "back to back: {got:?}");
    assert!((got.last().unwrap().1 - 18.0).abs() < 1e-9, "{got:?}");
}

#[test]
fn two_voices_cut_the_picture_track_at_each_turn_and_undo_restores_it() {
    let Podcast { mut s, cam_a, cam_b } = podcast("turns", true, false);
    let p = json!({"pictures": [{"clip": cam_a.1.0, "voiceLane": 0}, {"clip": cam_b.1.0, "voiceLane": 1}]});
    // The preview measures nothing by itself: the voices aren't measured yet.
    let mut q = p.clone();
    q["preview"] = json!(true);
    assert_eq!(s.execute("edit.cutToSpeaker", q.clone()).unwrap()["analysed"], false);
    let rev = s.revision;
    let steps = s.history.undo.len();
    let r = s.execute("edit.cutToSpeaker", json!({"pictures": p["pictures"], "wait": true})).unwrap();
    // B's "yes" (0.4 s) is held through; every other turn takes a cut at its first word.
    let want = [(0.0, cam_a.0), (3.4, cam_b.0), (7.5, cam_a.0), (12.5, cam_b.0)];
    assert_cuts(&pieces(&s, 0), &want);
    assert_eq!(r["cuts"], 3, "{r}");
    assert_eq!(s.history.undo.len(), steps + 1, "one undo step");
    assert!(s.revision > rev);
    // A copied piece keeps camera B's sync (same start) and shows only the picture; camera B's
    // own clip on V2 is hidden.
    let v1 = track(&s, 0);
    assert!(v1.iter().all(|l| l.start_time == Tick::ZERO && l.switches.video), "{v1:?}");
    assert!(v1.iter().filter(|l| l.source.item() == Some(ItemId(cam_b.0))).all(|l| !l.switches.audio && l.clip.as_ref().unwrap().audio.is_none()));
    let ids: std::collections::HashSet<LayerId> = v1.iter().map(|l| l.id).collect();
    assert_eq!(ids.len(), 4, "every piece its own layer");
    let v2 = track(&s, 1);
    assert_eq!(v2.len(), 1);
    assert!(!v2[0].switches.video, "camera B's own clip is hidden");
    // Measured now: the preview gives the same shots without editing.
    let rev = s.revision;
    let pv = s.execute("edit.cutToSpeaker", q).unwrap();
    assert_eq!(pv["analysed"], true);
    assert_eq!(s.revision, rev);
    assert!(s.undo());
    assert_eq!(pieces(&s, 0), vec![(0.0, 18.0, cam_a.0)]);
    assert!(track(&s, 1)[0].switches.video, "Undo shows camera B again");
}

#[test]
fn hold_short_decides_whether_a_short_reply_takes_a_cut() {
    let Podcast { mut s, cam_a, cam_b } = podcast("hold", true, false);
    let pictures = json!([{"clip": cam_a.1.0, "voiceLane": 0}, {"clip": cam_b.1.0, "voiceLane": 1}]);
    s.execute("edit.analyzeSilence", json!({"scope": "all", "wait": true})).unwrap();
    let starts = |s: &mut Session, extra: Value| -> Vec<(f64, Value)> {
        let mut p = json!({"pictures": pictures, "preview": true});
        for (k, v) in extra.as_object().unwrap() {
            p[k] = v.clone();
        }
        let r = s.execute("edit.cutToSpeaker", p).unwrap();
        r["shots"].as_array().unwrap().iter().map(|x| (x[0].as_f64().unwrap(), x[2].clone())).collect()
    };
    let held = starts(&mut s, json!({}));
    assert_eq!(held.len(), 4, "{held:?}");
    assert!((held[3].0 - 12.5).abs() <= FRAME + 1e-9, "{held:?}");
    // A shorter hold: B's "yes" takes the cut, and B's picture holds on into B's next turn.
    let short = starts(&mut s, json!({"holdShort": 0.2, "minShot": 0.3}));
    assert_eq!(short.len(), 4, "{short:?}");
    assert!((short[3].0 - 11.3).abs() <= FRAME + 1e-9 && short[3].1 == json!(1), "{short:?}");
    // A minimum shot longer than B's middle turn folds it into A's.
    let long = starts(&mut s, json!({"minShot": 5.0}));
    assert!(long.iter().all(|w| w.1 == json!(0) || w.1 == json!(1)), "{long:?}");
    assert!(long.len() < held.len(), "{long:?}");
}

#[test]
fn a_camera_with_its_own_sound_keeps_it() {
    let Podcast { mut s, cam_a, cam_b } = podcast("joined", true, true);
    let r =
        s.execute("edit.cutToSpeaker", json!({"pictures": [{"clip": cam_a.1.0, "voiceLane": 1}, {"clip": cam_b.1.0, "voiceLane": 2}], "wait": true})).unwrap();
    assert_eq!(r["cuts"], 3, "{r}");
    assert_eq!(pieces(&s, 0).iter().map(|x| x.2).collect::<Vec<_>>(), vec![cam_a.0, cam_b.0, cam_a.0, cam_b.0]);
    // Camera A's sound was detached and plays on whole: its pieces cover 0-18 from camera A.
    let comp = s.active_comp().unwrap();
    let mut snd: Vec<&Layer> =
        comp.layers.iter().filter(|l| l.clip.as_ref().is_some_and(|m| m.audio.is_some()) && l.source.item() == Some(ItemId(cam_a.0))).collect();
    snd.sort_by_key(|l| l.in_point);
    assert!(!snd.is_empty());
    assert_eq!(snd.first().unwrap().in_point, Tick::ZERO);
    assert_eq!(snd.last().unwrap().out_point.seconds(), 18.0);
    assert!(snd.windows(2).all(|w| w[0].out_point == w[1].in_point && w[1].start_time == Tick::ZERO), "{snd:?}");
    assert!(comp.layers.iter().filter(|l| l.clip.as_ref().is_some_and(|m| m.audio.is_some())).all(|l| l.source.item() != Some(ItemId(cam_b.0))));
    // The sound is detached linked (`keepLink`), so it stays in sync with
    // camera A's pictures.
    let link = |l: &Layer| l.clip.as_ref().and_then(|m| m.link);
    for l in &snd {
        let k = link(l);
        assert!(k.is_some(), "camera A's sound is linked: {l:?}");
        assert!(comp.layers.iter().any(|p| p.id != l.id && p.clip.as_ref().is_some_and(|m| m.video.is_some()) && link(p) == k), "to a picture: {l:?}");
    }
}

#[test]
fn find_speakers_ids_drive_the_cuts_and_an_item_picture_is_replaced_in() {
    let Podcast { mut s, cam_a, cam_b } = podcast("speakers", false, false);
    let room = import(&mut s, "/sc/speakers-room.wav");
    add(&mut s, room, json!({"audioLane": 0}));
    // Find Speakers' result, written directly: a word every 0.4 s of each turn.
    let cid = s.active_comp_id().unwrap();
    let mut track = CaptionTrack::new(1, Mode::Long, 64, 36);
    track.edit_speaker_ids(SourceKey::Footage { item: ItemId(room), track: 0 }, |m| {
        for (turns, id) in [(&A_TURNS[..], 1u32), (&B_TURNS[..], 2u32)] {
            for (a, b) in turns {
                let mut t = *a;
                while t < *b - 1e-9 {
                    let e = (t + 0.35).min(*b);
                    m.insert(Tick::from_seconds_f64(t), (Tick::from_seconds_f64(e), id));
                    t += 0.4;
                }
            }
        }
    });
    Arc::make_mut(&mut s.project).comp_mut(cid).unwrap().captions = Some(Captions { tracks: vec![track], ..Default::default() });
    // Picture 2 is camera B's Project item; picture 1 named by speaker id, picture 2 by name.
    let r = s.execute("edit.cutToSpeaker", json!({"pictures": [{"clip": cam_a.1.0, "speaker": 1}, {"item": cam_b.0, "speaker": "Speaker 2"}]})).unwrap();
    assert_eq!(r["cuts"], 3, "{r}");
    assert_cuts(&pieces(&s, 0), &[(0.0, cam_a.0), (3.4, cam_b.0), (7.5, cam_a.0), (12.5, cam_b.0)]);
    assert!(track_of(&s, cam_b.1).switches.video, "an item picture hides no clip");
    assert!(s.undo());
    assert_eq!(pieces(&s, 0), vec![(0.0, 18.0, cam_a.0)]);
}

fn track_of(s: &Session, id: LayerId) -> Layer {
    s.active_comp().unwrap().layer(id).unwrap().clone()
}

#[test]
fn bad_pictures_are_refused_with_a_reason() {
    let Podcast { mut s, cam_a, cam_b } = podcast("refused", true, false);
    let steps = s.history.undo.len();
    let err = |s: &mut Session, p: Value| s.execute("edit.cutToSpeaker", p).unwrap_err().to_string();
    assert!(err(&mut s, json!({})).contains("pictures"));
    assert!(err(&mut s, json!({"pictures": [{"clip": cam_a.1.0}]})).contains("at least two"));
    assert!(err(&mut s, json!({"pictures": [{"clip": cam_a.1.0, "voiceLane": 0}, {"item": cam_b.0}]})).contains("give its voice"));
    assert!(err(&mut s, json!({"pictures": [{"clip": cam_a.1.0, "voiceLane": 0}, {"clip": cam_b.1.0, "voiceLane": 7}]})).contains("A8"));
    assert!(err(&mut s, json!({"pictures": [{"clip": cam_a.1.0, "voiceLane": 0}, {"clip": cam_b.1.0, "speaker": 2}]})).contains("Find Speakers"));
    assert!(err(&mut s, json!({"pictures": [{"clip": 99999, "voiceLane": 0}, {"clip": cam_b.1.0, "voiceLane": 1}]})).contains("not a clip"));
    assert_eq!(s.history.undo.len(), steps, "nothing edited");
}

#[test]
fn the_sequence_menu_row_opens_the_dialog() {
    let Podcast { mut s, .. } = podcast("menu", false, false);
    let row = effectcraft_engine::menus::entries().into_iter().find(|(_, e)| e.command == "edit.cutToSpeakerDialog").expect("menu row");
    assert_eq!((row.0, row.1.label.as_str()), (vec!["Clip".to_string()], "Cut to Active Speaker..."));
    assert!(s.is_enabled("edit.cutToSpeakerDialog"));
    assert!(s.is_enabled("edit.cutToSpeaker"));
    // The frontend opens it (`ui-egui` `edit_timeline::speaker_cut`).
    assert_eq!(s.execute("edit.cutToSpeakerDialog", json!({})).unwrap()["frontend"], "edit.cutToSpeakerDialog");
}

/// The preview keeps the last speech activity (the dialog asks on every
/// setting change); a changed level setting or an edit to a voice clip measures afresh.
#[test]
fn the_preview_follows_level_settings_and_edits() {
    let Podcast { mut s, cam_a, cam_b } = podcast("cache", true, false);
    s.execute("edit.analyzeSilence", json!({"scope": "all", "wait": true})).unwrap();
    let pictures = json!([{"clip": cam_a.1.0, "voiceLane": 0}, {"clip": cam_b.1.0, "voiceLane": 1}]);
    let preview = |s: &mut Session, extra: Value| -> Value {
        let mut p = json!({"pictures": pictures, "preview": true});
        for (k, v) in extra.as_object().unwrap() {
            p[k] = v.clone();
        }
        s.execute("edit.cutToSpeaker", p).unwrap()
    };
    assert_eq!(preview(&mut s, json!({}))["cuts"], 3);
    // Nobody is above -5 dB: no cuts; the default threshold again: the same cuts.
    assert_eq!(preview(&mut s, json!({"threshold": -5.0}))["cuts"], 0);
    assert_eq!(preview(&mut s, json!({}))["cuts"], 3);
    assert_eq!(preview(&mut s, json!({"holdShort": 0.2, "minShot": 0.3}))["cuts"], 3);
    // Mic B one second later: B's turns (and the cuts to B) move with it.
    let mic_b = s.active_comp().unwrap().layers.iter().find(|l| l.clip.as_ref().and_then(|m| m.audio) == Some(1)).unwrap().id;
    s.execute("clip.move", json!({"layers": [mic_b.0], "delta": 1.0})).unwrap();
    let r = preview(&mut s, json!({}));
    let shots = r["shots"].as_array().unwrap();
    assert!((shots[1][0].as_f64().unwrap() - 4.4).abs() <= FRAME + 1e-9, "{r}");
}

/// A camera clip that plays on past the picture track (V1 0-12 s, camera B's V2
/// 0-18 s) is hidden only where the picture track plays: it went dark from 12 s.
#[test]
fn a_camera_past_the_picture_track_shows_there() {
    let Podcast { mut s, cam_a, cam_b } = podcast("past", true, false);
    s.execute("clip.trim", json!({"layers": [cam_a.1.0], "edge": "out", "delta": -6.0, "ripple": false})).unwrap();
    assert_eq!(pieces(&s, 0), vec![(0.0, 12.0, cam_a.0)]);
    let p = json!({"pictures": [{"clip": cam_a.1.0, "voiceLane": 0}, {"clip": cam_b.1.0, "voiceLane": 1}], "wait": true});
    let r = s.execute("edit.cutToSpeaker", p).unwrap();
    assert_eq!(r["cuts"], 2, "{r}");
    let v2 = track(&s, 1);
    let shown: Vec<(f64, f64)> = v2.iter().filter(|l| l.switches.video).map(|l| (l.in_point.seconds(), l.out_point.seconds())).collect();
    let hidden: Vec<(f64, f64)> = v2.iter().filter(|l| !l.switches.video).map(|l| (l.in_point.seconds(), l.out_point.seconds())).collect();
    assert_eq!(shown, vec![(12.0, 18.0)], "camera B shows past the picture track: {v2:?}");
    assert_eq!(hidden, vec![(0.0, 12.0)], "and is hidden under it");
    assert!(v2.iter().all(|l| l.start_time == Tick::ZERO && l.source.item() == Some(ItemId(cam_b.0))), "one camera, in sync");
    assert!(s.undo());
    assert_eq!(track(&s, 1).iter().map(|l| (l.in_point.seconds(), l.out_point.seconds(), l.switches.video)).collect::<Vec<_>>(), vec![(0.0, 18.0, true)]);
}

/// A camera recorded in several clips on its track (`pictureLane`): every one of
/// them is copied in where its speaker talks and hidden; the clip form took the first clip only,
/// so camera B's second clip stayed on above the cut.
#[test]
fn a_camera_track_with_several_clips_is_one_picture() {
    let Podcast { mut s, cam_a, cam_b } = podcast("lanes", true, false);
    s.execute("clip.split", json!({"layers": [cam_b.1.0], "time": 9.0})).unwrap();
    assert_eq!(track(&s, 1).len(), 2, "camera B in two clips");
    let p = json!({"pictures": [{"pictureLane": 0, "voiceLane": 0}, {"pictureLane": 1, "voiceLane": 1}], "wait": true});
    let r = s.execute("edit.cutToSpeaker", p).unwrap();
    assert_eq!(r["cuts"], 3, "{r}");
    assert_cuts(&pieces(&s, 0), &[(0.0, cam_a.0), (3.4, cam_b.0), (7.5, cam_a.0), (12.5, cam_b.0)]);
    assert!(track(&s, 1).iter().all(|l| !l.switches.video), "both of camera B's clips hidden: {:?}", track(&s, 1));
    // Camera B's second clip (from 9 s) is what the last piece shows: its sync.
    let last = track(&s, 0).into_iter().last().unwrap();
    assert_eq!(last.start_time, Tick::ZERO);
    let err =
        s.execute("edit.cutToSpeaker", json!({"pictures": [{"pictureLane": 0, "voiceLane": 0}, {"pictureLane": 5, "voiceLane": 1}]})).unwrap_err().to_string();
    assert!(err.contains("V6"), "{err}");
}

/// Locked microphone tracks are only listened to: they were refused ("no unlocked
/// clip with sound on A1"), as Remove Silence refuses to cut locked clips.
#[test]
fn locked_voice_tracks_still_count() {
    let Podcast { mut s, cam_a, cam_b } = podcast("locked", true, false);
    for index in [0, 1] {
        s.execute("tracks.set", json!({"audio": true, "index": index, "locked": true})).unwrap();
    }
    let pictures = json!([{"clip": cam_a.1.0, "voiceLane": 0}, {"clip": cam_b.1.0, "voiceLane": 1}]);
    let r = s.execute("edit.cutToSpeaker", json!({"pictures": pictures, "wait": true})).unwrap();
    assert_eq!(r["cuts"], 3, "{r}");
    assert_eq!(s.execute("edit.cutToSpeaker", json!({"pictures": pictures, "preview": true})).unwrap()["cuts"], 3);
    let mics: Vec<Layer> = s.active_comp().unwrap().layers.iter().filter(|l| l.clip.as_ref().is_some_and(|m| m.video.is_none())).cloned().collect();
    assert_eq!(mics.len(), 2, "the microphones are not cut");
    assert!(mics.iter().all(|l| l.in_point == Tick::ZERO && l.out_point.seconds() == 18.0));
}
