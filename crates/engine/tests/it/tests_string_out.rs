//! String-out tools (`clip.addItems`, `sequence.fromFootage` of a bin, `edit.toMusic`,
//! transition lengths in beats; `engine/src/cmd/edit_tracks/string_out.rs`) on synthetic media.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::sync::Arc;

use effectcraft_cuts::beats::{BEAT_LABEL, comment};
use effectcraft_project::{Footage, FootageKind, ItemId, LayerId, Marker};
use effectcraft_time::{FrameRate, Tick};
use serde_json::json;

use effectcraft_engine::Session;

/// Every file is 10 s of picture at 30 fps; a name with `snd` also has sound, `music` is 20 s of
/// sound only, `still` a still image.
struct Media;
impl effectcraft_engine::Importer for Media {
    fn probe(&self, path: &str) -> std::result::Result<Footage, String> {
        let music = path.contains("music");
        let still = path.contains("still");
        Ok(Footage {
            path: path.to_string(),
            kind: if music {
                FootageKind::Audio
            } else if still {
                FootageKind::Still
            } else {
                FootageKind::Video
            },
            width: if music { 0 } else { 64 },
            height: if music { 0 } else { 36 },
            frame_rate: FrameRate::FPS_30,
            duration: Tick::from_seconds_f64(if music {
                20.0
            } else if still {
                0.0
            } else {
                10.0
            }),
            has_video: !music,
            has_audio: music || path.contains("snd"),
            loop_count: 1,
            ..Default::default()
        })
    }
}

fn t(s: f64) -> Tick {
    Tick::from_seconds_f64(s)
}

fn session() -> Session {
    let mut s = Session { importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("project.setup", json!({"name": "Master", "width": 64, "height": 36, "frameRate": 30, "duration": 60})).unwrap();
    s
}

fn import(s: &mut Session, name: &str) -> u64 {
    s.execute("file.import", json!({"paths": [format!("/m/{name}.mp4")]})).unwrap()["items"][0].as_u64().unwrap()
}

/// Beat markers 120 bpm: every half second from 0.5 to `to` s (a downbeat marker every 4th).
fn beat_markers(s: &mut Session, to: f64) {
    let cid = s.active_comp_id().unwrap();
    s.edit("Beats", None, |p, _| {
        let c = p.comp_mut(cid).unwrap();
        let mut k = 1;
        while (k as f64) * 0.5 <= to + 1e-9 {
            c.markers.push(Marker {
                time: t((k as f64) * 0.5),
                comment: comment(1 + (k - 1) / 4, 1 + ((k - 1) % 4) as u32, false),
                label: BEAT_LABEL,
                ..Default::default()
            });
            k += 1;
        }
        Ok(())
    })
    .unwrap();
}

/// The clips of the active sequence by start: (source item, in, out).
fn clips(s: &Session) -> Vec<(u64, Tick, Tick)> {
    let mut v: Vec<(u64, Tick, Tick)> =
        s.active_comp().unwrap().layers.iter().filter_map(|l| l.source.item().map(|i| (i.0, l.in_point, l.out_point))).collect();
    v.sort_by_key(|x| x.1);
    v
}

fn rename(s: &mut Session, id: u64, name: &str, parent: Option<u64>) {
    s.edit("Rename", None, |p, _| {
        let it = p.items.get_mut(&ItemId(id)).unwrap();
        it.name = name.to_owned();
        it.parent = parent.map(ItemId);
        Ok(())
    })
    .unwrap();
}

#[test]
fn edit_to_music_cuts_twelve_clips_on_every_second_beat() {
    let mut s = session();
    let items: Vec<u64> = (0..12).map(|i| import(&mut s, &format!("c{i:02}"))).collect();
    beat_markers(&mut s, 12.0);
    let steps = s.history.undo.len();
    let r = s.execute("edit.toMusic", json!({"items": items, "every": 2, "from": 0.0})).unwrap();
    assert_eq!(s.history.undo.len(), steps + 1, "one undo step");
    assert_eq!(r["clips"], 12);
    let c = clips(&s);
    assert_eq!(c.len(), 12);
    let fd = FrameRate::FPS_30.frame_duration();
    for (k, (item, a, b)) in c.iter().enumerate() {
        assert_eq!(*item, items[k], "the selection's order");
        assert!((*a - t(k as f64)).0.abs() <= fd.0, "clip {k} starts within a frame of beat {}", 2 * k);
        assert!((*b - t(k as f64 + 1.0)).0.abs() <= fd.0, "clip {k} ends on the next cut: {b:?}");
    }
    assert!(c.windows(2).all(|w| w[0].2 == w[1].1), "butted, no gap or overlap");
}

#[test]
fn edit_to_music_orders_loops_and_picks_the_part() {
    let mut s = session();
    let b = import(&mut s, "b");
    let a = import(&mut s, "a");
    beat_markers(&mut s, 6.0);
    // Two items over 6 cuts of 1 beat each (0.5 s): by name a, b, a, b, ...
    s.execute("edit.toMusic", json!({"items": [b, a], "every": 1, "from": 0.0, "order": "name", "part": "middle"})).unwrap();
    let c = clips(&s);
    assert_eq!(c.len(), 12, "12 half-second cuts");
    assert_eq!(c.iter().take(4).map(|x| x.0).collect::<Vec<_>>(), vec![a, b, a, b]);
    // The middle of a 10 s source for a 0.5 s cut starts at 4.75 s: layer start = cut - 4.75.
    let comp = s.active_comp().unwrap();
    let first = comp.layers.iter().find(|l| l.in_point == Tick::ZERO).unwrap();
    assert!((first.start_time - t(-4.75)).0.abs() <= FrameRate::FPS_30.frame_duration().0);
}

#[test]
fn edit_to_music_random_is_seeded_and_refuses_without_beats() {
    let mut s = session();
    let items: Vec<u64> = (0..5).map(|i| import(&mut s, &format!("r{i}"))).collect();
    let err = s.execute("edit.toMusic", json!({"items": items})).unwrap_err().to_string();
    assert!(err.contains("beat markers"), "{err}");
    beat_markers(&mut s, 5.0);
    let order = |s: &mut Session, seed: u64| {
        s.execute("edit.toMusic", json!({"items": items, "every": 2, "from": 0.0, "order": "random", "seed": seed})).unwrap();
        let o: Vec<u64> = clips(s).iter().map(|x| x.0).collect();
        s.execute("edit.undo", json!({})).unwrap();
        o
    };
    let (x, y) = (order(&mut s, 7), order(&mut s, 7));
    assert_eq!(x, y, "same seed, same order");
    assert_eq!(x.len(), 5);
    let mut sorted = x.clone();
    sorted.sort();
    let mut want = items.clone();
    want.sort();
    assert_eq!(sorted, want, "every item once");
}

#[test]
fn add_items_appends_in_order_moves_the_playhead_and_inserts_at_it() {
    let mut s = session();
    let ids: Vec<u64> = (0..3).map(|i| import(&mut s, &format!("p{i}"))).collect();
    let steps = s.history.undo.len();
    s.execute("clip.addItems", json!({"items": ids, "at": "end"})).unwrap();
    assert_eq!(s.history.undo.len(), steps + 1, "one undo step");
    let c = clips(&s);
    assert_eq!(c.iter().map(|x| x.0).collect::<Vec<_>>(), ids);
    assert_eq!((c[0].1, c[2].2), (Tick::ZERO, t(30.0)));
    let cid = s.active_comp_id().unwrap();
    assert_eq!(s.time_of(cid), t(30.0), "the playhead is at the end");
    // Appending again starts at the end of the clips.
    let extra = import(&mut s, "p3");
    s.execute("clip.addItems", json!({"items": [extra], "at": "end"})).unwrap();
    assert_eq!(clips(&s).last().unwrap().1, t(30.0));
    // Insert at the playhead pushes what follows.
    s.set_time_of(cid, t(10.0));
    let ins = import(&mut s, "p4");
    s.execute("clip.addItems", json!({"items": [ins]})).unwrap();
    let c = clips(&s);
    assert_eq!(c[1].0, ins);
    assert_eq!((c[1].1, c[1].2), (t(10.0), t(20.0)));
    assert_eq!(c[2].1, t(20.0), "the next clip moved right");
    assert_eq!(s.time_of(cid), t(20.0));
}

#[test]
fn a_bin_becomes_one_sequence_with_its_clips_in_order() {
    let mut s = session();
    s.execute("project.newFolder", json!({})).unwrap();
    s.execute("project.newFolder", json!({})).unwrap();
    let folders: Vec<u64> = s.project.items.values().filter(|i| i.is_folder()).map(|i| i.id.0).collect();
    let (bin, sub) = (folders[0], folders[1]);
    rename(&mut s, bin, "Interview", None);
    rename(&mut s, sub, "B-roll", Some(bin));
    let (a, d, c) = (import(&mut s, "a1"), import(&mut s, "d4"), import(&mut s, "c3"));
    let outside = import(&mut s, "z9");
    rename(&mut s, a, "a1.mp4", Some(bin));
    rename(&mut s, d, "d4.mp4", Some(bin));
    rename(&mut s, c, "c3.mp4", Some(sub));
    let r = s.execute("sequence.fromFootage", json!({"item": bin})).unwrap();
    let cid = ItemId(r["comp"].as_u64().unwrap());
    let comp = s.project.comp(cid).unwrap();
    let mut v: Vec<(u64, Tick)> = comp.layers.iter().filter_map(|l| l.source.item().map(|i| (i.0, l.in_point))).collect();
    v.sort_by_key(|x| x.1);
    // Name order inside the bin: a1, the sub-bin (B-roll: c3), d4; z9 is outside it.
    assert_eq!(v.iter().map(|x| x.0).collect::<Vec<_>>(), vec![a, c, d]);
    assert!(!v.iter().any(|x| x.0 == outside));
    assert_eq!(s.project.item(cid).unwrap().name, "Interview 2", "named after the bin (made unique)");
    // Through the selection too: items with a bin among them.
    let r = s.execute("sequence.fromFootage", json!({"items": [bin, outside]})).unwrap();
    let comp = s.project.comp(ItemId(r["comp"].as_u64().unwrap())).unwrap();
    assert_eq!(comp.layers.iter().filter(|l| l.source.item().is_some()).count(), 4);
}

#[test]
fn a_transition_length_in_beats_is_the_marker_spacing() {
    let mut s = session();
    let m = import(&mut s, "t");
    s.execute("clip.add", json!({"item": m, "lane": 0, "time": 0.0})).unwrap();
    let b = s.execute("clip.add", json!({"item": m, "lane": 0, "time": 10.0})).unwrap()["layer"].as_u64().unwrap();
    // No beat markers: refused.
    assert!(s.execute("clip.transition", json!({"ripple": true, "layer": b, "length": "2 beats"})).is_err());
    beat_markers(&mut s, 20.0);
    s.execute("clip.transition", json!({"ripple": true, "layer": b, "length": "2 beats"})).unwrap();
    // 120 bpm: 2 beats = 1 s; b moved 1 s left over a.
    let l = s.active_comp().unwrap().layer(LayerId(b)).unwrap();
    assert_eq!(l.in_point, t(9.0));
}

/// The clips of the active sequence by start: (source item, in, out, sound track).
fn clips_with_sound(s: &Session) -> Vec<(u64, Tick, Tick, Option<u16>)> {
    let mut v: Vec<(u64, Tick, Tick, Option<u16>)> = s
        .active_comp()
        .unwrap()
        .layers
        .iter()
        .filter_map(|l| l.source.item().map(|i| (i.0, l.in_point, l.out_point, l.clip.as_ref().and_then(|m| m.audio))))
        .collect();
    v.sort_by_key(|x| x.1);
    v
}

#[test]
fn edit_to_music_keeps_the_clips_sound_on_one_track_beside_the_music() {
    // the one-frame pad overlapped the next clip's sound lane check, so with the music
    // on A1 the clips' sound alternated between A2 and A3.
    let mut s = session();
    let music = import(&mut s, "music");
    let ml = s.execute("clip.add", json!({"item": music, "lane": 0, "time": 0.0})).unwrap()["layer"].as_u64().unwrap();
    let items: Vec<u64> = (0..6).map(|i| import(&mut s, &format!("snd{i}"))).collect();
    beat_markers(&mut s, 12.0);
    s.execute("edit.toMusic", json!({"items": items, "every": 2, "from": 0.0, "music": ml})).unwrap();
    let c: Vec<_> = clips_with_sound(&s).into_iter().filter(|x| x.0 != music).collect();
    assert_eq!(c.len(), 13, "12 one-second cuts on the beats, then the rest of the music, each clip whole: {c:?}");
    let tracks: std::collections::BTreeSet<Option<u16>> = c.iter().map(|x| x.3).collect();
    assert_eq!(tracks.len(), 1, "every clip's sound on one track: {tracks:?}");
    assert_ne!(tracks.first().copied().flatten(), Some(0), "not on the music's track");
    let m = s.active_comp().unwrap().layer(LayerId(ml)).unwrap();
    assert_eq!((m.in_point, m.out_point), (Tick::ZERO, t(20.0)), "the music is untouched");
    assert!(c.windows(2).all(|w| w[0].2 == w[1].1), "butted");
}

#[test]
fn edit_to_music_gives_a_still_exactly_its_cut() {
    // a still kept its default length (5 s): a gap when its cut is longer, past the
    // music's end when it is the last clip.
    let mut s = session();
    let still = import(&mut s, "still");
    let v = import(&mut s, "v");
    let music = import(&mut s, "music");
    let ml = s.execute("clip.add", json!({"item": music, "lane": 0, "time": 0.0})).unwrap()["layer"].as_u64().unwrap();
    // Plain markers at 8 s and 16 s: cuts of 8, 8 and 4 s up to the music's end (20 s).
    let cid = s.active_comp_id().unwrap();
    s.edit("Markers", None, |p, _| {
        let c = p.comp_mut(cid).unwrap();
        for k in [8.0, 16.0] {
            c.markers.push(Marker { time: t(k), ..Default::default() });
        }
        Ok(())
    })
    .unwrap();
    s.execute("edit.toMusic", json!({"items": [still, v, still], "every": "markers", "from": 0.0, "music": ml})).unwrap();
    let c: Vec<_> = clips(&s).into_iter().filter(|x| x.0 != music).collect();
    assert_eq!(c.iter().map(|x| (x.0, x.1, x.2)).collect::<Vec<_>>(), vec![(still, t(0.0), t(8.0)), (v, t(8.0), t(16.0)), (still, t(16.0), t(20.0))]);
}

#[test]
fn edit_to_music_leaves_a_music_clip_with_pictures_whole() {
    // The cuts went onto V1 over a music video (a clip with pictures and sound), and
    // its sound track was free to share A1 with it: the music was trimmed away. With `music` named
    // and without it (any clip with pictures and sound under the cuts is kept).
    for named in [true, false] {
        let mut s = session();
        let mv = import(&mut s, "mv_snd");
        let ml = s.execute("clip.add", json!({"item": mv, "lane": 0, "time": 0.0})).unwrap()["layer"].as_u64().unwrap();
        let items: Vec<u64> = (0..3).map(|i| import(&mut s, &format!("v{i}_snd"))).collect();
        beat_markers(&mut s, 10.0);
        let mut p = json!({"items": items, "every": 2, "from": 0.0});
        if named {
            p["music"] = json!(ml);
        }
        s.execute("edit.toMusic", p).unwrap();
        let comp = s.active_comp().unwrap();
        let m = comp.layer(LayerId(ml)).unwrap();
        let mm = m.clip.as_ref().unwrap();
        assert_eq!((m.in_point, m.out_point, mm.video, mm.audio), (Tick::ZERO, t(10.0), Some(0), Some(0)), "named {named}: the music clip is whole");
        let cuts: Vec<_> = comp.layers.iter().filter(|l| l.id != LayerId(ml)).filter_map(|l| l.clip.as_ref()).collect();
        assert_eq!(cuts.len(), 10, "named {named}: ten one-second cuts");
        assert!(cuts.iter().all(|c| c.video == Some(1) && c.audio == Some(1)), "named {named}: cuts on V2 / A2: {cuts:?}");
    }
}

#[test]
fn edit_to_music_run_again_replaces_its_earlier_cuts() {
    // The cuts steered around every clip with sound under them, the earlier run's
    // cuts too, so a second run (another seed, without undo) went one track up and both runs'
    // sound played together. The music (sound only, or a music video spanning the cuts) is still
    // left whole.
    for video in [false, true] {
        let mut s = session();
        let mv = import(&mut s, if video { "mv_snd" } else { "music" });
        let ml = s.execute("clip.add", json!({"item": mv, "lane": 0, "time": 0.0})).unwrap()["layer"].as_u64().unwrap();
        let whole = {
            let l = s.active_comp().unwrap().layer(LayerId(ml)).unwrap().clone();
            (l.in_point, l.out_point)
        };
        let items: Vec<u64> = (0..3).map(|i| import(&mut s, &format!("v{i}_snd"))).collect();
        beat_markers(&mut s, 10.0);
        for seed in [1, 2] {
            s.execute("edit.toMusic", json!({"items": items, "every": 2, "from": 0.0, "order": "random", "seed": seed})).unwrap();
        }
        let comp = s.active_comp().unwrap();
        let m = comp.layer(LayerId(ml)).unwrap();
        assert_eq!((m.in_point, m.out_point), whole, "video {video}: the music is whole");
        let cuts: Vec<_> = comp.layers.iter().filter(|l| l.id != LayerId(ml)).filter_map(|l| l.clip.as_ref()).collect();
        assert_eq!(cuts.len(), 10, "video {video}: one set of ten cuts: {cuts:?}");
        let lanes: std::collections::BTreeSet<_> = cuts.iter().map(|c| (c.video, c.audio)).collect();
        assert_eq!(lanes.len(), 1, "video {video}: on one pair of tracks: {lanes:?}");
    }
}

/// Edit to Music is in Sequence after Cut to Active Speaker; with
/// a sequence it is enabled, and without footage picked its error says where to pick it.
#[test]
fn edit_to_music_is_in_the_sequence_menu() {
    let mut s = session();
    let rows = effectcraft_engine::menus::entries();
    let at = rows.iter().position(|(_, e)| e.command == "edit.toMusic").expect("a menu row");
    let (path, row) = &rows[at];
    assert_eq!((path.clone(), row.label.as_str()), (vec!["Clip".to_string()], "Edit to Music"));
    assert_eq!(rows[at - 1].1.command, "edit.cutToSpeakerDialog", "after Cut to Active Speaker");
    assert!(s.is_enabled("edit.toMusic"));
    beat_markers(&mut s, 4.0);
    let err = s.execute("edit.toMusic", row.params.clone()).unwrap_err().to_string();
    assert!(err.contains("Project panel"), "{err}");
}

/// The random parts of one source used for many cuts never show the same
/// moment twice (each cut drew its part on its own: 65.9-67.9 s, then 67.8-69.8 s).
#[test]
fn edit_to_music_random_parts_of_one_source_do_not_overlap() {
    let mut s = session();
    let a = import(&mut s, "long");
    beat_markers(&mut s, 6.0);
    for seed in [1, 2, 3, 9] {
        s.execute("edit.toMusic", json!({"items": [a], "every": 1, "from": 0.0, "part": "random", "seed": seed})).unwrap();
        let comp = s.active_comp().unwrap();
        let mut parts: Vec<(Tick, Tick)> =
            comp.layers.iter().filter(|l| l.source.item() == Some(ItemId(a))).map(|l| (l.in_point - l.start_time, l.out_point - l.start_time)).collect();
        assert_eq!(parts.len(), 12, "12 half-second cuts");
        parts.sort();
        assert!(parts.iter().all(|p| p.0 >= Tick::ZERO && p.1 <= t(10.0)), "{parts:?}");
        assert!(parts.windows(2).all(|w| w[0].1 <= w[1].0), "seed {seed}: two cuts show the same moment: {parts:?}");
        s.execute("edit.undo", json!({})).unwrap();
    }
}
