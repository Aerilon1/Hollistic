#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::io::{Cursor, Write};
use std::sync::Arc;

use effectcraft_project::edit_sequence as es;
use effectcraft_project::{Footage, FootageKind, ItemKind, LayerSource};
use effectcraft_time::{FrameRate, Tick};
use serde_json::{Value, json};

use crate::Session;

const S: i64 = effectcraft_filmora::UNITS_PER_SECOND;

/// Every probed file is a 10 s 1280×720 movie with sound.
struct Probe;
impl crate::Importer for Probe {
    fn probe(&self, path: &str) -> std::result::Result<Footage, String> {
        Ok(Footage {
            path: path.into(),
            kind: FootageKind::Video,
            width: 1280,
            height: 720,
            has_video: true,
            has_audio: true,
            frame_rate: FrameRate::from_f64(25.0),
            duration: Tick::from_seconds_f64(10.0),
            ..Default::default()
        })
    }
}

fn wfp(timelines: Value) -> Vec<u8> {
    let info = json!({"project_timeline_resolution": [1920, 1080], "project_timeline_framerate": [30, 1], "timeline_mediaId": "{t}"});
    let current = timelines[0]["timelineId"].clone();
    let wes = json!({"currentTimelineId": current, "resources": [], "timelineInfos": timelines});
    let mut w = zip::ZipWriter::new(Cursor::new(Vec::new()));
    let opts = zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored);
    for (name, v) in [("ProjectFolder/project_info.json", info), ("ProjectFolder/Medias/{t}/timeline.wesproj", wes)] {
        w.start_file(name, opts).unwrap();
        w.write_all(&serde_json::to_vec(&v).unwrap()).unwrap();
    }
    w.finish().unwrap().into_inner()
}

fn media_clip(kind: i64, file: &str, tl: (i64, i64), src: (i64, i64)) -> Value {
    json!({"type": kind, "filename": format!("file:/{file}"), "tlBegin": tl.0, "tlEnd": tl.1, "inPoint": src.0, "outPoint": src.1, "effectChainList": []})
}

/// A project: on V1 the present movie cut to a transition into its later part, its sound on A1;
/// a missing movie on V2 at half size; a title on V3; a compound clip on V4 (with its sound on A2).
fn sample(dir: &std::path::Path) -> (String, String, String) {
    let present = dir.join("present.mp4").to_string_lossy().replace('\\', "/");
    std::fs::write(&present, b"not really a movie").unwrap();
    let missing = dir.join("gone").join("missing.mov").to_string_lossy().replace('\\', "/");
    let mut a = media_clip(1, &present, (0, 2 * S), (0, 2 * S));
    a["postTransition"] = json!({"id": "2981D185-D52E-44f4-ABD5-3CE83890E32E", "display": "Dissolve", "tlBegin": 2 * S - S / 2, "tlEnd": 2 * S});
    let mut b = media_clip(1, &present, (2 * S, 4 * S), (5 * S, 7 * S));
    b["preTransition"] = json!({"id": "2981D185-D52E-44f4-ABD5-3CE83890E32E", "display": "", "tlBegin": 2 * S, "tlEnd": 2 * S + S / 2});
    let mut sound = media_clip(2, &present, (0, 2 * S), (0, 2 * S));
    sound["gain"] = json!(-6.0);
    let mut gone = media_clip(1, &missing, (S, 3 * S), (0, 2 * S));
    gone["pipBuf"] = json!("{\"Opacity\":50.0}");
    gone["effectChainList"] = json!([{"name": "Basic", "effectList": [{"id": "video/effect/transform", "paramList": [
        {"name": "Position_x", "fxParam": {"unValue": 0.25}}, {"name": "Scale_x", "fxParam": {"unValue": 50.0}}, {"name": "Scale_y", "fxParam": {"unValue": 50.0}}]}]}]);
    let script =
        json!({"Text": "Hello", "ViewSize": "1920:1080", "TextData": [{"Basic": {"FontName": "Arial", "FontSize": 60.0, "TextColor": [{"Color": 16776960}]}}]});
    let title = json!({"type": 4, "tlBegin": 0, "tlEnd": S, "inPoint": 0, "outPoint": S, "scriptBuf": script.to_string(), "effectChainList": []});
    let compound = |kind: i64| json!({"type": kind, "timelineId": 5, "tlBegin": 4 * S, "tlEnd": 5 * S, "inPoint": 0, "outPoint": S, "effectChainList": []});
    let main = json!({"timelineId": 1, "type": 0, "resolutionWidth": 1920, "resolutionHeight": 1080, "frameRate": {"num": 30, "den": 1}, "trackInfos": [
        {"trackType": 1, "trackTag": 1, "clipList": [a, b]},
        {"trackType": 2, "trackTag": 2, "clipList": [sound]},
        {"trackType": 1, "trackTag": 3, "clipList": [gone]},
        {"trackType": 1, "trackTag": 4, "clipList": [title]},
        {"trackType": 1, "trackTag": 5, "clipList": [compound(6)]},
        {"trackType": 2, "trackTag": 6, "clipList": [compound(16)]},
    ]});
    let inner = json!({"timelineId": 5, "type": 0, "resolutionWidth": 1920, "resolutionHeight": 1080, "frameRate": {"num": 30, "den": 1},
        "userData": [{"key": 50, "data": "Q29tcG91bmQgQ2xpcCAxAA=="}],
        "trackInfos": [{"trackType": 1, "clipList": [media_clip(1, &present, (0, S), (0, S))]}, {"trackType": 2, "clipList": [media_clip(2, &present, (0, S), (0, S))]}]});
    let path = dir.join("My Edit.wfp");
    std::fs::write(&path, wfp(json!([main, inner]))).unwrap();
    (path.to_string_lossy().to_string(), present, missing)
}

fn session() -> Session {
    Session { importer: Some(Arc::new(Probe)), ..Default::default() }
}

#[test]
fn a_filmora_project_opens_as_an_edit_view_sequence() {
    let dir = tempfile::tempdir().unwrap();
    let (path, present, missing) = sample(dir.path());
    let mut s = session();
    let r = s.execute("file.importFilmora", json!({"path": path})).unwrap();
    assert_eq!(r["missingMedia"], json!([missing]));
    assert_eq!(r["sequences"], 2);
    let master = effectcraft_project::ItemId(r["comp"].as_u64().unwrap());
    assert_eq!(s.project.settings.master, Some(master));
    assert_eq!(s.state.active_comp, Some(master));
    assert!(s.path.is_none() && s.is_dirty(), "untitled and modified");
    assert_eq!(s.project.item(master).unwrap().name, "My Edit");
    let comp = s.project.comp(master).unwrap();
    let edit = comp.edit.as_ref().expect("an Edit-view sequence");
    assert_eq!((comp.width, comp.height, comp.frame_rate), (1920, 1080, FrameRate::new(30, 1)));
    assert!(edit.video_tracks.len() >= 4 && edit.audio_tracks.len() >= 2);

    // Footage: the present file probed, the missing one a placeholder.
    let footage = |p: &str| {
        s.project.items.values().find_map(|it| match &it.kind {
            ItemKind::Footage(f) if f.path == p => Some((it.id, f.clone())),
            _ => None,
        })
    };
    let (present_id, pf) = footage(&present).unwrap();
    assert!(!pf.missing && pf.width == 1280);
    let (missing_id, mf) = footage(&missing).unwrap();
    assert!(mf.missing, "missing media is offline footage");

    let on =
        |item, lane: u16| comp.layers.iter().filter(move |l| l.source == LayerSource::Footage { item } && l.clip.as_ref().and_then(|c| c.video) == Some(lane));
    // V1: two clips; the first joined with its sound (A1); the second starts earlier by the
    // transition's length (1 s), over the first clip's end, and plays its source from 4 s.
    let v1: Vec<_> = on(present_id, 0).collect();
    assert_eq!(v1.len(), 2);
    // The 1 s dissolve is centred on the cut at 2 s: the first clip runs on to 2.5 s, the second
    // starts at 1.5 s, both from their spare footage.
    let first = v1.iter().find(|l| l.in_point == Tick::ZERO).unwrap();
    assert_eq!(first.out_point, Tick::from_seconds_f64(2.5));
    let second = v1.iter().find(|l| l.in_point != Tick::ZERO).unwrap();
    assert_eq!(second.in_point, Tick::from_seconds_f64(1.5));
    assert_eq!(second.out_point, Tick::from_seconds_f64(4.0));
    assert!(second.clip.as_ref().unwrap().transition_in.is_some());
    // Source 5 s at the cut (plus half a source frame: the nearest frame is shown, as Filmora does).
    let at_cut = second.layer_time(Tick::from_seconds_f64(2.0)).seconds();
    assert!((at_cut - (5.0 + 0.5 / 25.0)).abs() < 1e-6, "{at_cut}");
    // The first clip's sound stays its own clip on A1 (its picture now runs past it), at -6 dB,
    // linked to its picture.
    let sound = comp.layers.iter().find(|l| l.clip.as_ref().is_some_and(|c| c.audio == Some(0) && c.video.is_none())).unwrap();
    assert!(sound.switches.audio && !sound.switches.video);
    assert_eq!(es::level_db(sound), Some(-6.0));
    assert!(sound.clip.as_ref().unwrap().link.is_some());
    assert_eq!(first.clip.as_ref().unwrap().link, sound.clip.as_ref().unwrap().link);

    // V2: the missing movie (a 1920×1080 placeholder: the project recorded no size), half size
    // at a quarter of the width, half opacity.
    assert_eq!((mf.width, mf.height, mf.duration), (1920, 1080, Tick::from_seconds_f64(2.0)));
    let gone = on(missing_id, 1).next().expect("a clip of the missing file");
    let scale = gone.props.prop("transform/scale").unwrap().value.as_vec3();
    assert!((scale[0] - 50.0).abs() < 1e-6, "{scale:?}");
    assert_eq!(gone.props.prop("transform/position").unwrap().value.as_vec3()[0], 480.0);
    assert_eq!(gone.props.prop("transform/opacity").unwrap().value.as_f64(), 50.0);

    // V3: the title.
    let title = comp.layers.iter().find(|l| l.source == LayerSource::Text).unwrap();
    let Some(effectcraft_keyframe::Value::Text(doc)) = title.props.prop("text/sourceText").map(|p| p.value.clone()) else { panic!("text") };
    assert_eq!((doc.text.as_str(), doc.font.as_str()), ("Hello", "Arial"));
    assert!((doc.size - 60.0 * 2.2).abs() < 1e-9, "{}", doc.size);
    assert_eq!(doc.fill, [1.0, 1.0, 0.0, 1.0]);

    // V4 + A2: the compound clip is one clip of a nested sequence.
    let nested = comp.layers.iter().filter(|l| matches!(l.source, LayerSource::Comp { .. })).collect::<Vec<_>>();
    assert_eq!(nested.len(), 1, "the compound clip's picture and sound parts are joined");
    let LayerSource::Comp { item } = nested[0].source else { panic!("a nested sequence") };
    assert_eq!(s.project.item(item).unwrap().name, "Compound Clip 1");
    let inner = s.project.comp(item).unwrap();
    assert!(inner.edit.is_some() && inner.layers.len() == 1);
    let joined = inner.layers[0].clip.as_ref().unwrap();
    assert_eq!((joined.video, joined.audio), (Some(0), Some(0)), "video and sound of one file and timing are one clip");
    // A report lists the missing file.
    let events = s.drain_events();
    let report = events.iter().find_map(|e| match e {
        crate::Event::Frontend { command, params } if command == "app.showReport" => params["text"].as_str().map(str::to_string),
        _ => None,
    });
    assert!(report.is_some_and(|t| t.contains("missing.mov")));
}

#[test]
fn file_open_takes_a_filmora_project_and_bad_files_keep_the_open_project() {
    let dir = tempfile::tempdir().unwrap();
    let (path, _, _) = sample(dir.path());
    let mut s = session();
    s.execute("comp.new", json!({"name": "Keep"})).unwrap();
    // Garbage and a missing file: errors in plain words, and the open project stays.
    let junk = dir.path().join("junk.wfp");
    std::fs::write(&junk, b"PK\x03\x04 truncated").unwrap();
    let e = s.execute("file.importFilmora", json!({"path": junk.to_string_lossy()})).unwrap_err().to_string();
    assert!(e.contains("This file is not a Filmora project or is damaged") && !e.contains("EOCD"), "{e}");
    assert!(s.execute("file.importFilmora", json!({"path": dir.path().join("nope.wfp").to_string_lossy()})).is_err());
    assert!(s.project.find_by_name("Keep").is_some());
    // A project of the older layout (Filmora 9 / 10) opens too.
    let old = dir.path().join("old.wfp");
    let mut w = zip::ZipWriter::new(Cursor::new(Vec::new()));
    w.start_file("WSVEFolder/Project/project.xml", zip::write::SimpleFileOptions::default()).unwrap();
    w.write_all(b"<TimeLine/>").unwrap();
    std::fs::write(&old, w.finish().unwrap().into_inner()).unwrap();
    assert!(s.execute("file.importFilmora", json!({"path": old.to_string_lossy()})).is_ok());
    s.execute("comp.new", json!({"name": "Keep"})).unwrap();
    let r = s.execute("file.open", json!({"path": path})).unwrap();
    assert!(r["comp"].is_u64());
    assert!(s.project.find_by_name("Keep").is_none());
}

/// Every `.wfp` in `HOLLISTIC_FILMORA_SAMPLES` opens as a project (or is refused as an older
/// version) without a panic; prints the counts.
#[test]
#[ignore = "needs HOLLISTIC_FILMORA_SAMPLES, a folder of real Filmora projects"]
fn sample_projects_open() {
    let Ok(dir) = std::env::var("HOLLISTIC_FILMORA_SAMPLES") else { return };
    let (mut ok, old, mut failed, mut layers) = (0, 0, 0, 0usize);
    for e in std::fs::read_dir(dir).unwrap().flatten() {
        let p = e.path();
        if !effectcraft_filmora::is_wfp_path(&p.to_string_lossy()) {
            continue;
        }
        let mut s = session();
        match s.execute("file.importFilmora", json!({"path": p.to_string_lossy()})) {
            Ok(_) => {
                ok += 1;
                layers += s.project.comps().map(|(_, c)| c.layers.len()).sum::<usize>();
            }
            Err(e) => {
                failed += 1;
                println!("error: {e}");
            }
        }
    }
    println!("{ok} opened, {old} older-version (refused), {failed} failed; {layers} layers");
    assert_eq!(failed, 0);
}

/// A `.wfp` with `resources` and a main timeline at `fps`.
fn wfp_full(fps: i64, resources: Value, timelines: Value) -> Vec<u8> {
    let info = json!({"project_timeline_resolution": [1920, 1080], "project_timeline_framerate": [fps, 1], "timeline_mediaId": "{t}"});
    let current = timelines[0]["timelineId"].clone();
    let wes = json!({"currentTimelineId": current, "resources": resources, "timelineInfos": timelines});
    let mut w = zip::ZipWriter::new(Cursor::new(Vec::new()));
    let opts = zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored);
    for (name, v) in [("ProjectFolder/project_info.json", info), ("ProjectFolder/Medias/{t}/timeline.wesproj", wes)] {
        w.start_file(name, opts).unwrap();
        w.write_all(&serde_json::to_vec(&v).unwrap()).unwrap();
    }
    w.finish().unwrap().into_inner()
}

fn import(s: &mut Session, dir: &std::path::Path, bytes: Vec<u8>) -> (Value, effectcraft_project::ItemId) {
    let path = dir.join("p.wfp");
    std::fs::write(&path, bytes).unwrap();
    let r = s.execute("file.importFilmora", json!({"path": path.to_string_lossy()})).unwrap();
    let master = effectcraft_project::ItemId(r["comp"].as_u64().unwrap());
    (r, master)
}

fn param(n: &str, v: f64) -> Value {
    json!({"name": n, "fxParam": {"paramType": 3, "unValue": v}})
}

/// As in the Filmora 16 sample: a title is a nested timeline holding one title clip whose
/// Position and the title's own PosY are the same value; the nested clip is scaled to 35 %.
#[test]
fn a_title_lands_in_the_frame_at_filmoras_size() {
    let dir = tempfile::tempdir().unwrap();
    let script = json!({"Text": "Deleted Scene #1", "ViewSize": "1920:1080", "PosX": 0.5, "PosY": 0.8633, "ScaleX": 1.263, "ScaleY": 0.1778,
        "TextData": [{"Basic": {"FontName": "Arial", "FontSize": 64.0, "FontItalic": 1, "TextColor": [{"Color": 16507978}]}}]});
    let inner_clip = json!({"type": 4, "tlBegin": 0, "tlEnd": 5 * S, "inPoint": 0, "outPoint": 5 * S, "scriptBuf": script.to_string(),
        "effectChainList": [{"name": "Basic", "effectList": [{"id": "video/effect/transform", "paramList": [param("Position_y", 0.8633), param("Scale_x", 126.3), param("Scale_y", 17.78)]}]}]});
    let inner = json!({"timelineId": 55, "type": 1, "resolutionWidth": 1920, "resolutionHeight": 1080, "frameRate": {"num": 24, "den": 1},
        "trackInfos": [{"trackType": 1, "clipList": [inner_clip]}]});
    let outer = json!({"type": 7, "timelineId": 55, "tlBegin": 10 * S, "tlEnd": 15 * S, "inPoint": 0, "outPoint": 5 * S,
        "effectChainList": [{"name": "Basic", "effectList": [{"id": "video/effect/transform", "paramList": [param("Position_x", 0.28125), param("Position_y", 0.75), param("Scale_x", 35.0), param("Scale_y", 35.0)]}]}]});
    let main = json!({"timelineId": 1, "type": 0, "resolutionWidth": 1920, "resolutionHeight": 1080, "frameRate": {"num": 24, "den": 1},
        "trackInfos": [{"trackType": 1, "trackTag": 1, "clipList": [outer]}]});
    let mut s = session();
    let (_, master) = import(&mut s, dir.path(), wfp_full(24, json!([]), json!([main, inner])));
    // The nested timeline holding only the title becomes a text clip on the main sequence (a
    // nested sequence cut the text off at its frame: the box is 2425 px wide), named after it.
    assert_eq!(s.project.comps().count(), 1, "no \"Nested Timeline 55\"");
    let comp = s.project.comp(master).unwrap();
    let title = &comp.layers[0];
    assert_eq!(title.source, LayerSource::Text);
    assert_eq!(title.name, "Deleted Scene #1");
    // The text's centre where Filmora's render has it: x 540, y 947 on the lower third (it was
    // at y = 1324.8 of its nested sequence, below the frame: the position was counted twice) ...
    let pos = title.props.prop("transform/position").unwrap().value.as_vec3();
    let y = (0.75 + (0.8633 - 0.5) * 0.35) * 1080.0;
    assert!((pos[0] - 540.0).abs() < 1e-6 && (pos[1] - y).abs() < 1e-6 && (y - 947.0).abs() < 1.0, "{pos:?}");
    // ... drawn 2.2 × Filmora's font size (Filmora 16 draws size 64 at 140.8 px) at the clip's
    // 35 %: the 49 px measured on Filmora's render (it was 64 × 35 % = 22 px).
    let Some(effectcraft_keyframe::Value::Text(doc)) = title.props.prop("text/sourceText").map(|p| p.value.clone()) else { panic!("text") };
    assert!((doc.size - 140.8 * 0.35).abs() < 1e-6, "{}", doc.size);
    assert!((title.props.prop("transform/scale").unwrap().value.as_vec3()[0] - 100.0).abs() < 1e-6);
    assert!(doc.faux_italic);
    // Centred on its position: the anchor is the middle of the line, above the baseline.
    let anchor = title.props.prop("transform/anchor").unwrap().value.as_vec3();
    assert!(anchor[1] < 0.0 && anchor[1] > -doc.size, "{anchor:?}");
}

/// Filmora's own empty audio tracks (one paired with every video track) are not created.
#[test]
fn tracks_left_empty_are_not_created() {
    let dir = tempfile::tempdir().unwrap();
    let present = dir.path().join("a.mp4").to_string_lossy().replace('\\', "/");
    std::fs::write(&present, b"x").unwrap();
    let main = json!({"timelineId": 1, "type": 0, "resolutionWidth": 1920, "resolutionHeight": 1080, "frameRate": {"num": 30, "den": 1}, "trackInfos": [
        {"trackType": 2, "trackTag": 0, "clipList": []},
        {"trackType": 2, "trackTag": 1, "clipList": [media_clip(2, &present, (0, S), (0, S))]},
        {"trackType": 1, "trackTag": 2, "clipList": [media_clip(1, &present, (0, S), (0, S))]},
        {"trackType": 2, "trackTag": 3, "clipList": []},
        {"trackType": 1, "trackTag": 4, "clipList": []},
        {"trackType": 2, "trackTag": 5, "clipList": []},
        {"trackType": 1, "trackTag": 6, "clipList": [media_clip(1, &present, (2 * S, 3 * S), (0, S))]},
    ]});
    let mut s = session();
    let (_, master) = import(&mut s, dir.path(), wfp_full(30, json!([]), json!([main])));
    let comp = s.project.comp(master).unwrap();
    let edit = comp.edit.as_ref().unwrap();
    // The picture and its sound are one clip; the second picture has no sound clip: one audio
    // track and two video tracks are left of Filmora's seven.
    assert_eq!(edit.audio_tracks.len(), 1, "{:?}", edit.audio_tracks);
    assert_eq!(edit.video_tracks.iter().map(|t| t.name.as_str()).collect::<Vec<_>>(), ["V1", "V2"]);
    let lanes: Vec<_> = comp.layers.iter().map(|l| l.clip.as_ref().map(|c| (c.video, c.audio)).unwrap()).collect();
    assert!(lanes.contains(&(Some(0), Some(0))) && lanes.iter().any(|l| l.0 == Some(1)), "{lanes:?}");
}

/// Every probed file is a 60 s 1280×720 movie at 23.976 fps.
struct ProbeNtscFilm;
impl crate::Importer for ProbeNtscFilm {
    fn probe(&self, path: &str) -> std::result::Result<Footage, String> {
        Ok(Footage { frame_rate: FrameRate::new(24000, 1001), duration: Tick::from_seconds_f64(60.0), ..Probe.probe(path)? })
    }
}

/// Filmora shows the source frame nearest each sequence frame; a 23.976 fps file on a 24 fps
/// sequence showed, from its second frame on, the frame before Filmora's.
#[test]
fn a_23976_file_on_a_24_fps_sequence_shows_filmoras_frames() {
    let dir = tempfile::tempdir().unwrap();
    let present = dir.path().join("a.mkv").to_string_lossy().replace('\\', "/");
    std::fs::write(&present, b"x").unwrap();
    // At 0.8333 s (frame 20), from the start of the file, and later from 18.125 s.
    let main = json!({"timelineId": 1, "type": 0, "resolutionWidth": 1920, "resolutionHeight": 1080, "frameRate": {"num": 24, "den": 1}, "trackInfos": [
        {"trackType": 1, "clipList": [media_clip(1, &present, (8_333_333, 97_083_333), (0, 88_750_000)), media_clip(1, &present, (97_083_333, 165_833_333), (181_250_000, 250_000_000))]}]});
    let mut s = Session { importer: Some(Arc::new(ProbeNtscFilm)), ..Default::default() };
    let (_, master) = import(&mut s, dir.path(), wfp_full(24, json!([]), json!([main])));
    let comp = s.project.comp(master).unwrap();
    let src = FrameRate::new(24000, 1001);
    let seq = FrameRate::new(24, 1);
    assert_eq!(comp.layers.len(), 2);
    for l in &comp.layers {
        let first = seq.frame_at(l.in_point);
        let src_in = if first == 20 { 0.0 } else { 18.125 };
        for k in [0i64, 1, 9, 11, 12, 19, 100] {
            let shown = src.frame_at(l.layer_time(seq.tick_of(first + k)));
            // Filmora shows the source frame nearest the time, measured on its render: 10, 12
            // and 20 at 10, 12 and 20 frames into the first clip (Hollistic showed 9, 11, 19).
            let nearest = ((src_in + k as f64 / 24.0) * 24000.0 / 1001.0).round() as i64;
            assert_eq!(shown, nearest, "clip from {src_in} s, sequence frame +{k}");
        }
    }
    // The measured frame: 11 s into the sequence the second clip shows source frame 466.
    let second = comp.layers.iter().find(|l| l.in_point > Tick::from_seconds_f64(5.0)).unwrap();
    assert_eq!(src.frame_at(second.layer_time(Tick::from_seconds_f64(11.0))), 466);
}

/// Media an import could not find is relinked by name with a loose check (its recorded length is
/// Filmora's, which differs from the file's), takes the file's own details, and warns when the
/// file is shorter than its clips need.
#[test]
fn imported_offline_media_relinks_by_name_and_warns_when_short() {
    let dir = tempfile::tempdir().unwrap();
    let gone = "Z:/no/such/folder/clip.mp4";
    // Filmora recorded 10.04 s; the clip uses its source up to 10.5 s; the file is 10 s.
    let res = json!([{"sourceUuid": "u", "filename": format!("file:{gone}"), "videoStreamCount": 1, "audioStreamCount": 1, "mediaLength": 100_400_000,
        "vidStreamInfo": [{"width": 1280, "height": 720, "frameRate": {"num": 25, "den": 1}}]}]);
    let main = json!({"timelineId": 1, "type": 0, "resolutionWidth": 1920, "resolutionHeight": 1080, "frameRate": {"num": 25, "den": 1}, "trackInfos": [
        {"trackType": 1, "clipList": [{"type": 1, "sourceUuid": "u", "filename": format!("file:{gone}"), "tlBegin": 0, "tlEnd": 105_000_000, "inPoint": 0, "outPoint": 105_000_000, "effectChainList": []}]}]});
    let mut s = session();
    let (r, _) = import(&mut s, dir.path(), wfp_full(25, res, json!([main])));
    assert_eq!(r["missingMedia"], json!([gone]));
    let found = dir.path().join("found");
    std::fs::create_dir(&found).unwrap();
    std::fs::write(found.join("clip.mp4"), b"x").unwrap();
    let out = s.execute("file.relinkFootage", json!({"folder": found.to_string_lossy(), "wait": true})).unwrap();
    assert_eq!(out["items"][0]["status"], "matched", "{out}");
    assert_eq!(out["relinked"], 1);
    let f = s
        .project
        .items
        .values()
        .find_map(|it| match &it.kind {
            ItemKind::Footage(f) => Some(f.clone()),
            _ => None,
        })
        .unwrap();
    assert!(!f.missing && f.path.ends_with("clip.mp4"));
    assert_eq!(f.duration, Tick::from_seconds_f64(10.0), "the file's own length, not Filmora's");
    assert_ne!(f.codec, super::super::relink::GUESSED_CODEC);
    let toast = out["toast"].as_str().unwrap();
    assert!(toast.contains("Relinked 1 file.") && toast.contains("shorter") && !toast.contains("Duplicate"), "{toast}");
}

/// A Filmora 9 / 10 project: a video file's clip keeps its own sound (one clip with both bars),
/// and a title becomes a text layer.
#[test]
fn an_older_filmora_project_opens() {
    let dir = tempfile::tempdir().unwrap();
    let present = dir.path().join("talk.mp4").to_string_lossy().replace('\\', "/");
    std::fs::write(&present, b"x").unwrap();
    let p = |k: &str, v: &str| format!(r#"<Property key="{k}" type="t" value="{v}"/>"#);
    let props = |v: Vec<String>| format!(r#"<Properties Count="{}">{}</Properties>"#, v.len(), v.concat());
    let media = format!(
        r#"<Property key="MediaInfo" type="i" value="Interface:0">{}</Property>"#,
        props(vec![
            p("Absolute.FilePath", &present),
            p("Source_FileType", "1"),
            p("kAudio_Disable", "0"),
            p("kMedia.Info.MediaLength", "10.0"),
            format!(r#"<Property key="kSource.Stream_1" type="i" value="Interface:0">{}</Property>"#, props(vec![p("kStream_Type", "3")])),
        ])
    );
    let clip = format!(
        "<TimeLine>{}</TimeLine>",
        props(vec![
            p("Level", "0"),
            p("TimelineType", "4"),
            p("Render.Framerate", "[30, 1]: 30.0 "),
            p("Render.Position", "30"),
            p("Render.RangeFrameNumber", "Start:0, End:59"),
            p("Volume.Volume", "-6.000000"),
            media,
        ])
    );
    let hex: String = "Hi".encode_utf16().map(|u| format!("{u:04X}")).collect();
    let caption = format!(
        r#"&lt;NLETitleArray&gt;&lt;TextNode&gt;&lt;TextParam&gt;&lt;TextData Align="1"&gt;&lt;CharData Title="{hex}"&gt;&lt;Font FontName="Arial" Size="80"/&gt;&lt;Face Color1="16777215" Alpha="255"/&gt;&lt;/CharData&gt;&lt;/TextData&gt;&lt;/TextParam&gt;&lt;/TextNode&gt;&lt;/NLETitleArray&gt;"#
    )
    .replace('"', "&quot;");
    let text = format!(
        "<TimeLine>{}</TimeLine>",
        props(vec![p("Level", "2"), p("TimelineType", "8"), p("Text.Section.CaptionData", &caption), p("Text.Section.CaptionOutputSize", "x:120, y:100")])
    );
    let title = format!(
        "<TimeLine>{}{text}</TimeLine>",
        props(vec![
            p("Level", "1"),
            p("TimelineType", "16"),
            p("Render.Framerate", "[30, 1]: 30.0 "),
            p("Render.Position", "0"),
            p("Render.RangeFrameNumber", "Start:0, End:89")
        ])
    );
    let xml = format!(
        "<TimeLine>{}{clip}{title}</TimeLine>",
        props(vec![p("Project.Video.FrameRate", "[30000000, 1000000]: 30.0 "), p("Project.Video.Resolution", "x:1920, y:1080")])
    );
    let mut w = zip::ZipWriter::new(Cursor::new(Vec::new()));
    w.start_file("WSVEFolder/Project/project.xml", zip::write::SimpleFileOptions::default()).unwrap();
    w.write_all(xml.as_bytes()).unwrap();
    let mut s = session();
    let (r, master) = import(&mut s, dir.path(), w.finish().unwrap().into_inner());
    assert_eq!(r["missingMedia"], json!([]));
    let comp = s.project.comp(master).unwrap();
    assert_eq!((comp.width, comp.height, comp.frame_rate), (1920, 1080, FrameRate::new(30, 1)));
    let edit = comp.edit.as_ref().unwrap();
    assert_eq!((edit.video_tracks.len(), edit.audio_tracks.len()), (2, 1));
    let movie = comp.layers.iter().find(|l| matches!(l.source, LayerSource::Footage { .. })).unwrap();
    let m = movie.clip.as_ref().unwrap();
    assert_eq!((m.video, m.audio), (Some(0), Some(0)), "its own sound joined to its picture");
    assert!(movie.switches.audio && movie.switches.video);
    assert_eq!(es::level_db(movie), Some(-6.0));
    assert_eq!((movie.in_point, movie.out_point), (Tick::from_seconds_f64(1.0), Tick::from_seconds_f64(3.0)));
    let text = comp.layers.iter().find(|l| l.source == LayerSource::Text).unwrap();
    assert_eq!(text.name, "Hi");
    assert_eq!(text.clip.as_ref().unwrap().video, Some(1));
}

/// Hollistic: Filmora's adjustment layers (effect clips) become adjustment clips on
/// their tracks, over the clips below, with their timing, opacity and position; the effects
/// Hollistic can't map are reported, and Filmora's own "adjustment layer" marker is not.
#[test]
fn filmora_adjustment_layers_become_adjustment_clips() {
    let dir = tempfile::tempdir().unwrap();
    let movie = dir.path().join("walk.mp4").to_string_lossy().replace('\\', "/");
    std::fs::write(&movie, b"x").unwrap();
    let effect = |id: &str, display: &str, params: Value| json!({"id": id, "display": display, "paramList": params});
    // V2: an effect clip with a Filmora effect, 1-3 s, at 60 % opacity, moved right.
    let mut glitch = json!({"type": 8, "tlBegin": S, "tlEnd": 3 * S, "inPoint": 0, "outPoint": 0, "pipBuf": "{\"Opacity\":60.0}"});
    glitch["effectChainList"] = json!([{"name": "Basic", "effectList": [
        effect("video/effect/transform", "", json!([param("Position_x", 0.75)])),
        effect("video/effect/glitch_lines", "GlitchLines", json!([])),
    ]}]);
    // V3: Filmora's own adjustment layer, 0-4 s, with nothing changed on it.
    let plain = json!({"type": 8, "tlBegin": 0, "tlEnd": 4 * S, "inPoint": 0, "outPoint": 4 * S,
        "effectChainList": [{"name": "Basic", "effectList": [effect("video/effect/adjustment_layer", "Adjustment Layer", json!([]))]}]});
    let main = json!({"timelineId": 1, "type": 0, "resolutionWidth": 1920, "resolutionHeight": 1080, "frameRate": {"num": 30, "den": 1}, "trackInfos": [
        {"trackType": 1, "trackTag": 1, "clipList": [media_clip(1, &movie, (0, 4 * S), (0, 4 * S))]},
        {"trackType": 1, "trackTag": 2, "clipList": [glitch]},
        {"trackType": 1, "trackTag": 3, "clipList": [plain]},
    ]});
    let mut s = session();
    let (r, master) = import(&mut s, dir.path(), wfp_full(30, json!([]), json!([main])));
    let comp = s.project.comp(master).unwrap();
    let adjustments: Vec<_> = comp.layers.iter().filter(|l| es::is_adjustment_clip(l)).collect();
    assert_eq!(adjustments.len(), 2, "both effect clips are adjustment clips");
    let by_lane = |lane: u16| adjustments.iter().find(|l| l.clip.as_ref().and_then(|c| c.video) == Some(lane)).copied().unwrap();
    let g = by_lane(1);
    assert_eq!(g.name, "Glitch Lines");
    assert_eq!((g.in_point, g.out_point, g.start_time), (Tick::from_seconds_f64(1.0), Tick::from_seconds_f64(3.0), Tick::from_seconds_f64(1.0)));
    assert_eq!(g.props.prop("transform/opacity").unwrap().value.as_f64(), 60.0);
    assert_eq!(g.props.prop("transform/position").unwrap().value.as_vec3()[0], 1440.0);
    let LayerSource::Solid { item } = g.source else { panic!("an adjustment layer is a solid") };
    let Some(ItemKind::Solid(solid)) = s.project.item(item).map(|i| &i.kind) else { panic!("a solid item") };
    assert_eq!((solid.width, solid.height), (1920, 1080), "the sequence's size");
    let a = by_lane(2);
    assert_eq!(a.name, "Adjustment layer");
    assert_eq!((a.in_point, a.out_point), (Tick::ZERO, Tick::from_seconds_f64(4.0)));
    // Above the movie in the stack (it changes the clips below).
    let pos = |id| comp.layers.iter().position(|l| l.id == id).unwrap();
    let movie_layer = comp.layers.iter().find(|l| matches!(l.source, LayerSource::Footage { .. })).unwrap();
    assert!(pos(a.id) < pos(g.id) && pos(g.id) < pos(movie_layer.id), "V3 over V2 over V1");
    // The effect that didn't come over is listed; the adjustment layer itself is not.
    let report: Vec<String> = r["report"].as_array().unwrap().iter().map(|v| v.as_str().unwrap().to_string()).collect();
    assert!(report.iter().any(|l| l.contains("Glitch Lines")), "{report:?}");
    assert!(!report.iter().any(|l| l.contains("Adjustment") || l.contains("effect clip") || l.contains("left out")), "{report:?}");
    // An effect put on it applies as on any adjustment clip.
    let fx = s.execute("effect.apply", json!({"comp": master.0, "layers": [g.id.0], "effect": "ec.blur.gaussian"}));
    assert!(fx.is_ok(), "{fx:?}");
}

#[test]
fn the_command_is_on_the_import_menu() {
    assert!(crate::commands::find("file.importFilmora").is_some());
    assert!(crate::menus::TREE.contains("Filmora Project... | file.importFilmora"));
}

/// Files asked for while a project is read.
#[derive(Default)]
struct Asked(std::sync::Mutex<Vec<String>>);
impl crate::Services for Asked {
    fn read_file(&self, path: &str) -> std::io::Result<Vec<u8>> {
        std::fs::read(path)
    }
    fn write_file(&self, path: &str, data: &[u8]) -> std::io::Result<()> {
        std::fs::write(path, data)
    }
    fn exists(&self, path: &str) -> bool {
        self.0.lock().unwrap().push(path.to_string());
        false
    }
}

/// A `.wfp` from someone else can't make this computer contact a server: media on a network share
/// is missing media, never looked for (that hands the server the user's sign-in, and hangs).
#[test]
fn media_on_another_computer_is_not_looked_for() {
    let dir = std::env::temp_dir().join(format!("hollistic-wfp-unc-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let local = dir.join("a.mp4").to_string_lossy().replace('\\', "/");
    let mut clips = vec![media_clip(1, &local, (0, S), (0, S))];
    for (i, far) in [r"\\evil\share\a.mp4", "//evil/share/b.mp4", r"\\?\UNC\evil\share\c.mp4"].into_iter().enumerate() {
        let at = i as i64 + 1;
        let mut c = media_clip(1, &local, (at * S, (at + 1) * S), (0, S));
        c["filename"] = json!(far);
        clips.push(c);
    }
    let t = json!([{"timelineId": 1, "type": 0, "resolutionWidth": 1920, "resolutionHeight": 1080, "frameRate": {"num": 30, "den": 1},
        "trackInfos": [{"trackType": 1, "trackTag": 1, "clipList": clips}]}]);
    let asked = Arc::new(Asked::default());
    let mut s = Session { services: asked.clone(), ..session() };
    let path = dir.join("p.wfp");
    std::fs::write(&path, wfp(t)).unwrap();
    s.execute("file.importFilmora", json!({"path": path.to_string_lossy()})).unwrap();
    let asked = asked.0.lock().unwrap().clone();
    assert!(!asked.iter().any(|p| p.contains("evil")), "{asked:?}");
    assert!(asked.iter().any(|p| p.replace('\\', "/") == local), "local media is still found: {asked:?}");
    let far = s.project.items.values().filter(|i| matches!(&i.kind, ItemKind::Footage(f) if f.path.contains("evil") && f.missing)).count();
    assert_eq!(far, 3, "they stay as missing media");
    let _ = std::fs::remove_dir_all(&dir);
}

/// A project moved to another drive or folder with its media (F: became D:) finds it beside the
/// .wfp, instead of calling every file missing.
#[test]
fn media_moved_with_the_project_is_found_beside_it() {
    let tmp = tempfile::tempdir().unwrap();
    std::fs::create_dir(tmp.path().join("assets")).unwrap();
    std::fs::write(tmp.path().join("assets").join("arrow.png"), b"x").unwrap();
    let old = "Q:/Old place/sample/assets/arrow.png";
    let gone = "Q:/Old place/sample/assets/gone.png";
    let clips = json!([media_clip(1, old, (0, S), (0, S)), media_clip(1, gone, (S, 2 * S), (0, S))]);
    let main = json!({"timelineId": 1, "type": 0, "resolutionWidth": 1920, "resolutionHeight": 1080, "frameRate": {"num": 30, "den": 1},
        "trackInfos": [{"trackType": 1, "trackTag": 1, "clipList": clips}]});
    let mut s = session();
    let (r, _) = import(&mut s, tmp.path(), wfp(json!([main])));
    assert_eq!(r["missingMedia"], json!([gone]), "{r}");
    let found = s.project.items.values().any(|i| {
        matches!(&i.kind, ItemKind::Footage(f) if !f.missing && f.path.replace('\\', "/").ends_with("/assets/arrow.png") && std::path::Path::new(&f.path).is_file())
    });
    assert!(found, "the moved picture is linked to the file beside the project");
}
