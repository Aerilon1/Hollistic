#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::io::{Cursor, Write};

use serde_json::{Value, json};

use super::*;

const S: i64 = UNITS_PER_SECOND;

/// A `.wfp` archive (stored, uncompressed) with these entries.
fn zip_of(entries: &[(&str, Vec<u8>)]) -> Vec<u8> {
    let mut w = zip::ZipWriter::new(Cursor::new(Vec::new()));
    let opts = zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored);
    for (name, bytes) in entries {
        w.start_file(*name, opts).unwrap();
        w.write_all(bytes).unwrap();
    }
    w.finish().unwrap().into_inner()
}

/// A project of `timelines` (the first is the main one) using `resources`.
fn wfp(resources: Value, timelines: Value) -> Vec<u8> {
    let info = json!({
        "project_file_name": "Test",
        "project_timeline_resolution": [1920, 1080],
        "project_timeline_framerate": [30, 1],
        "timeline_mediaId": "{abc}",
    });
    let current = timelines[0]["timelineId"].clone();
    let wes = json!({"currentTimelineId": current, "resources": resources, "timelineInfos": timelines});
    zip_of(&[
        ("ProjectFolder/project_info.json", serde_json::to_vec(&info).unwrap()),
        ("ProjectFolder/Medias/{abc}/timeline.wesproj", serde_json::to_vec(&wes).unwrap()),
    ])
}

fn timeline(id: i64, tracks: Value) -> Value {
    json!({"timelineId": id, "type": 0, "resolutionWidth": 1920, "resolutionHeight": 1080, "frameRate": {"num": 30, "den": 1}, "sampleRate": 44100, "trackInfos": tracks})
}

fn resource(uuid: &str, file: &str, video: bool, audio: bool, len: i64) -> Value {
    json!({
        "sourceUuid": uuid, "filename": format!("file:/{file}"), "streamType": if video { 2 } else { 3 },
        "videoStreamCount": i32::from(video), "audioStreamCount": i32::from(audio), "mediaLength": len,
        "vidStreamInfo": if video { json!([{"width": 1280, "height": 720, "frameRate": {"num": 25, "den": 1}}]) } else { json!([]) },
    })
}

fn video_clip(uuid: &str, file: &str, tl: (i64, i64), src: (i64, i64)) -> Value {
    json!({
        "type": 1, "filename": format!("file:/{file}"), "sourceUuid": uuid, "streamId": 0,
        "tlBegin": tl.0, "tlEnd": tl.1, "inPoint": src.0, "outPoint": src.1,
        "speed": {"reverse": false, "speedParam": "{\"keyframeSets\": [{\"_time\": 0.0, \"_value\": 1.0}]}"},
        "pipBuf": "{\"BlendMode\":0,\"Opacity\":100.0}",
        "effectChainList": [],
    })
}

fn audio_clip(uuid: &str, file: &str, tl: (i64, i64), src: (i64, i64)) -> Value {
    json!({
        "type": 2, "filename": format!("file:/{file}"), "sourceUuid": uuid, "streamId": 1,
        "tlBegin": tl.0, "tlEnd": tl.1, "inPoint": src.0, "outPoint": src.1, "effectChainList": [],
    })
}

fn transform(x: f64, y: f64, sx: f64, sy: f64, rot: f64) -> Value {
    let p = |n: &str, v: f64| json!({"name": n, "fxParam": {"paramType": 3, "unValue": v}});
    json!({"name": "Basic", "effectList": [{"id": "video/effect/transform", "display": "transform", "paramList": [
        {"name": "EnableTransform", "fxParam": {"paramType": 5, "unValue": 1}},
        p("Position_x", x), p("Position_y", y), p("Scale_x", sx), p("Scale_y", sy), p("Rotation", rot)
    ]}]})
}

fn main_clips(p: &Project) -> Vec<&Clip> {
    p.main_timeline().unwrap().video_tracks.iter().flat_map(|t| &t.clips).collect()
}

#[test]
fn cuts_keep_their_timing_and_source_ranges() {
    let res = json!([resource("u1", "C:/media/a.mp4", true, true, 60 * S)]);
    let tracks = json!([{"trackType": 1, "trackTag": 1, "clipList": [
        video_clip("u1", "C:/media/a.mp4", (0, 2 * S), (10 * S, 12 * S)),
        video_clip("u1", "C:/media/a.mp4", (2 * S, 5 * S), (30 * S, 33 * S)),
    ]}]);
    let p = read(&wfp(res, json!([timeline(1, tracks)]))).unwrap();
    let t = p.main_timeline().unwrap();
    assert_eq!((t.width, t.height, t.frame_rate), (1920, 1080, Rate { num: 30, den: 1 }));
    assert_eq!(t.duration, 5 * S);
    let c = main_clips(&p);
    assert_eq!(c.len(), 2);
    assert_eq!((c[0].start, c[0].end, c[0].source_in, c[0].source_out), (0, 2 * S, 10 * S, 12 * S));
    assert_eq!((c[1].start, c[1].end, c[1].source_in, c[1].source_out), (2 * S, 5 * S, 30 * S, 33 * S));
    assert!((c[0].speed - 1.0).abs() < 1e-9);
    assert_eq!(p.media.len(), 1, "one file, used twice");
    let m = &p.media[0];
    assert_eq!((m.path.as_str(), m.name.as_str(), m.has_video, m.has_audio, m.width, m.duration), ("C:/media/a.mp4", "a.mp4", true, true, 1280, 60 * S));
    assert!(p.report.is_empty(), "{:?}", p.report.lines());
}

#[test]
fn speed_is_the_source_range_over_the_timeline_range() {
    let res = json!([resource("u1", "C:/a.mp4", true, false, 60 * S)]);
    let mut fast = video_clip("u1", "C:/a.mp4", (0, 2 * S), (0, 4 * S));
    fast["speed"]["reverse"] = json!(true);
    let mut ramp = video_clip("u1", "C:/a.mp4", (2 * S, 4 * S), (0, S));
    ramp["speed"]["speedParam"] = json!("{\"keyframeSets\": [{\"_value\": 0.25}, {\"_value\": 0.75}, {\"_value\": 0.5}]}");
    // Filmora 16: a 1.5x clip stores in / out divided by the speed; `speed.offset` / `offsetEnd`
    // (seconds) hold the real source range, and a constant speed is two keys (1.5, then 1).
    let mut steady = video_clip("u1", "C:/a.mp4", (4 * S, 6 * S), (100 * S / 15, 130 * S / 15));
    steady["speed"] = json!({"offset": 10.0, "offsetEnd": 13.0, "reverse": false,
        "speedParam": "{\"keyframeSets\": [{\"_time\": 0.0, \"_value\": 1.5}, {\"_time\": 60.0, \"_value\": 1.0}]}"});
    let tracks = json!([{"trackType": 1, "clipList": [fast, ramp, steady]}]);
    let p = read(&wfp(res, json!([timeline(1, tracks)]))).unwrap();
    let c = main_clips(&p);
    assert!((c[0].speed - 2.0).abs() < 1e-9 && c[0].reverse);
    assert!((c[1].speed - 0.5).abs() < 1e-9 && !c[1].reverse);
    assert_eq!((c[2].source_in, c[2].source_out), (10 * S, 13 * S));
    assert!((c[2].speed - 1.5).abs() < 1e-9);
    assert_eq!(p.report.lines(), ["Speed ramps (played at the clip's average speed) (1)"], "only the three-key clip is a ramp");
}

#[test]
fn named_blend_modes_and_fade_animations_are_read() {
    let res = json!([resource("u1", "C:/a.png", true, false, 0)]);
    let mut c = video_clip("u1", "C:/a.png", (0, 5 * S), (3600 * S, 3605 * S));
    c["pipBuf"] = json!("{\"BlendMode\":\"Screen\",\"Opacity\":60.0}");
    let fade = |name: &str| {
        json!({"duration": 2 * S, "name": name, "effectChain": {"effectList": [{"id": "video/effect/motion", "paramList": [{"name": "Opacity", "fxParam": {"unValue": 100.0}}],
        "paramMapList": [{"name": "Opacity", "keyFrame": {"parameter": "{}"}}]}]}})
    };
    c["inAnimation"] = fade("Fade");
    let mut spin = fade("Spin");
    spin["effectChain"]["effectList"][0]["paramMapList"][0]["name"] = json!("Rotation");
    c["outAnimation"] = spin;
    let tracks = json!([{"trackType": 1, "clipList": [c]}]);
    let p = read(&wfp(res, json!([timeline(1, tracks)]))).unwrap();
    let c = main_clips(&p)[0];
    assert_eq!((c.blend.as_deref(), c.opacity, c.fade_in, c.fade_out), (Some("Screen"), 60.0, 2 * S, 0));
    assert_eq!(p.report.lines(), ["Animation “Spin” (left out) (1)"]);
}

#[test]
fn opacity_transform_flip_and_crop_are_read() {
    let res = json!([resource("u1", "C:/a.mp4", true, false, 60 * S)]);
    let mut c = video_clip("u1", "C:/a.mp4", (0, S), (0, S));
    c["pipBuf"] = json!("{\"BlendMode\":3,\"Opacity\":40.0}");
    let crop = json!({"name": "Basic", "effectList": [
        {"id": "video/effect/crop-pan-zoom", "display": "crop-pan-zoom", "paramList": [
            {"name": "SettingScript", "fxParam": {"paramType": 6, "unValue": "[{\"X\":0.25,\"Y\":0.0,\"Width\":0.5,\"Height\":1.0,\"Time\":0.0}]"}}]},
        {"id": "video/effect/horizontal_filp", "display": "horizontal_filp"},
        {"id": "video/effect/vertical_filp", "display": "vertical_filp", "enable": false},
        {"id": "ABCDEF01-0000", "display": "Glitch Lines"},
    ]});
    c["effectChainList"] = json!([transform(0.25, 0.75, 150.0, 120.0, 30.0), crop]);
    let tracks = json!([{"trackType": 1, "clipList": [c]}]);
    let p = read(&wfp(res, json!([timeline(1, tracks)]))).unwrap();
    let c = main_clips(&p)[0];
    assert_eq!(c.opacity, 40.0);
    assert_eq!(c.transform, Transform { x: 0.25, y: 0.75, scale_x: 150.0, scale_y: 120.0, rotation: 30.0 });
    assert!(c.flip_h && !c.flip_v, "a switched-off flip stays off");
    assert_eq!(c.crop, Some(Crop { x: 0.25, y: 0.0, width: 0.5, height: 1.0 }));
    let lines = p.report.lines();
    assert!(lines.contains(&"Blend modes stored as numbers (shown as Normal) (1)".to_string()), "{lines:?}");
    assert!(lines.contains(&"Effects not carried over: “Glitch Lines” (1)".to_string()), "{lines:?}");
}

#[test]
fn audio_volume_fades_mute_and_track_order() {
    let res = json!([resource("m", "D:/music.mp3", false, true, 300 * S)]);
    let mut loud = audio_clip("m", "D:/music.mp3", (0, 10 * S), (0, 10 * S));
    loud["gain"] = json!(6.0);
    loud["fadeIn"] = json!(S);
    let mut quiet = audio_clip("m", "D:/music.mp3", (0, 10 * S), (0, 10 * S));
    quiet["mute"] = json!(true);
    quiet["effectChainList"] = json!([{"name": "Basic", "effectList": [
        {"id": "audio/effect/volume", "paramList": [{"name": "VolumeGain", "fxParam": {"paramType": 2, "unValue": -12.0}}]},
        {"id": "audio/effect/fade", "paramList": [{"name": "FadeOutTime", "fxParam": {"paramType": 2, "unValue": 2.5}}]},
    ]}]);
    // Listed in another order than they stack: the tags decide.
    let tracks = json!([
        {"trackType": 2, "trackTag": 3, "mute": true, "clipList": [quiet]},
        {"trackType": 2, "trackTag": 1, "clipList": [loud]},
    ]);
    let p = read(&wfp(res, json!([timeline(1, tracks)]))).unwrap();
    let a = &p.main_timeline().unwrap().audio_tracks;
    assert_eq!(a.len(), 2);
    let (first, second) = (&a[0].clips[0], &a[1].clips[0]);
    assert!(!a[0].off && a[1].off);
    assert_eq!((first.volume_db, first.fade_in, first.mute), (6.0, S, false));
    assert_eq!((second.volume_db, second.fade_out, second.mute), (-12.0, 25 * S / 10, true));
    assert!(!p.media[0].has_video && p.media[0].has_audio);
}

#[test]
fn transitions_join_touching_clips_and_free_ends_fade() {
    let res = json!([resource("u1", "C:/a.mp4", true, false, 60 * S)]);
    let mut a = video_clip("u1", "C:/a.mp4", (0, 2 * S), (0, 2 * S));
    a["postTransition"] = json!({"id": "2981D185-D52E-44f4-ABD5-3CE83890E32E", "display": "Dissolve", "tlBegin": 2 * S - S / 2, "tlEnd": 2 * S});
    let mut b = video_clip("u1", "C:/a.mp4", (2 * S, 4 * S), (10 * S, 12 * S));
    b["preTransition"] = json!({"id": "2981D185-D52E-44f4-ABD5-3CE83890E32E", "display": "", "tlBegin": 2 * S, "tlEnd": 2 * S + S / 2});
    b["postTransition"] = json!({"id": "x", "display": "Warp Zoom", "tlBegin": 4 * S - S, "tlEnd": 4 * S});
    let tracks = json!([{"trackType": 1, "clipList": [b, a]}]);
    let p = read(&wfp(res, json!([timeline(1, tracks)]))).unwrap();
    let c = main_clips(&p);
    assert_eq!(c[0].start, 0, "sorted by time");
    assert_eq!(c[1].transition_in, Some(Transition { kind: TransitionKind::Dissolve, length: S }));
    assert_eq!(c[1].fade_out, S, "a transition at the track's end is a fade");
    assert!(p.report.lines().iter().any(|l| l.starts_with("Transition styles")));
}

#[test]
fn compound_clips_and_titles_nest() {
    let res = json!([resource("u1", "C:/a.mp4", true, true, 60 * S)]);
    let inner_tl = json!({"timelineId": 7, "type": 0, "resolutionWidth": 1080, "resolutionHeight": 1920, "frameRate": {"num": 24, "den": 1},
        "userData": [{"key": 50, "data": "Q29tcG91bmQgQ2xpcCAxAA==", "size": 16}],
        "trackInfos": [{"trackType": 1, "clipList": [video_clip("u1", "C:/a.mp4", (0, 3 * S), (0, 3 * S))]}]});
    let script = json!({"Text": "Hello", "ViewSize": "1920:1080", "PosX": 0.5, "PosY": 0.9,
        "Layout": {"TextAlign": "left"},
        "TextData": [{"Basic": {"FontName": "Arial", "FontSize": 54.0, "FontBold": 1, "TextAlpha": 255, "TextColor": [{"Color": 16711680}]},
            "Border": {"Enable": 1, "Size": 4, "Color": 0, "Alpha": 255}}]});
    let title_tl = json!({"timelineId": 9, "type": 1, "trackInfos": [{"trackType": 1, "clipList": [
        {"type": 4, "tlBegin": 0, "tlEnd": 2 * S, "inPoint": 0, "outPoint": 2 * S, "scriptBuf": script.to_string(), "effectChainList": []}]}]});
    let tracks = json!([
        {"trackType": 1, "trackTag": 2, "clipList": [{"type": 6, "timelineId": 7, "tlBegin": 0, "tlEnd": 3 * S, "inPoint": 0, "outPoint": 3 * S, "effectChainList": []}]},
        {"trackType": 2, "trackTag": 1, "clipList": [{"type": 16, "timelineId": 7, "tlBegin": 0, "tlEnd": 3 * S, "inPoint": 0, "outPoint": 3 * S, "effectChainList": []}]},
        {"trackType": 1, "trackTag": 3, "clipList": [{"type": 7, "timelineId": 9, "tlBegin": S, "tlEnd": 3 * S, "inPoint": 0, "outPoint": 2 * S, "effectChainList": []}]},
    ]);
    // A title in a nested timeline of another frame size stays nested.
    let script2 = json!({"Text": "Hi there\nsecond line", "TextData": [{"Basic": {"FontSize": 10.0}}]});
    let tall_title = json!({"timelineId": 11, "type": 1, "resolutionWidth": 1080, "resolutionHeight": 1920, "trackInfos": [{"trackType": 1, "clipList": [
        {"type": 4, "tlBegin": 0, "tlEnd": S, "inPoint": 0, "outPoint": S, "scriptBuf": script2.to_string(), "effectChainList": []}]}]});
    let mut tracks = tracks;
    tracks.as_array_mut().unwrap().push(json!({"trackType": 1, "trackTag": 4, "clipList": [{"type": 7, "timelineId": 11, "tlBegin": 0, "tlEnd": S, "inPoint": 0, "outPoint": S, "effectChainList": []}]}));
    let p = read(&wfp(res, json!([timeline(1, tracks), inner_tl, title_tl, tall_title]))).unwrap();
    // The main one, the compound clip and the tall title's (the plain title's is not kept).
    assert_eq!(p.timelines.len(), 3);
    let main = p.main_timeline().unwrap();
    let Content::Nested(compound) = main.video_tracks[0].clips[0].content else { panic!("compound") };
    assert_eq!(main.audio_tracks[0].clips[0].content, Content::Nested(compound));
    let ct = &p.timelines[compound];
    assert_eq!((ct.name.as_str(), ct.width, ct.height, ct.frame_rate.num), ("Compound Clip 1", 1080, 1920, 24));
    // The nested timeline holding just a title of the frame's size became the title itself.
    let c = &main.video_tracks[1].clips[0];
    let Content::Title(title) = &c.content else { panic!("the title, not its nested timeline") };
    assert_eq!((c.start, c.end), (S, 3 * S));
    // Filmora's font size 54 draws 2.2 × as many pixels of its 1080-high view (and its outline).
    assert_eq!((title.text.as_str(), title.font.as_str(), title.bold, title.align), ("Hello", "Arial", true, Align::Left));
    assert!((title.size - 54.0 * 2.2).abs() < 1e-9, "{}", title.size);
    assert_eq!(title.color, [1.0, 0.0, 0.0, 1.0]);
    assert!(title.stroke.is_some_and(|(c, w)| c == [0.0, 0.0, 0.0, 1.0] && (w - 4.0 * 2.2).abs() < 1e-9), "{:?}", title.stroke);
    // Its place (PosY 0.9) is now the clip's.
    assert_eq!(title.position, None);
    assert!((c.transform.x - 0.5).abs() < 1e-9 && (c.transform.y - 0.9).abs() < 1e-9, "{:?}", c.transform);
    // The tall one stays nested, named after its text.
    let Content::Nested(t) = main.video_tracks[2].clips[0].content else { panic!("the tall title's timeline") };
    assert_eq!(p.timelines[t].name, "Hi there");
}

#[test]
fn internal_effect_names_and_library_errors_are_not_shown() {
    assert_eq!(parse::effect_name("matchcolor", "8F0E…"), "Color match");
    assert_eq!(parse::effect_name("ChromeKeyEffect", ""), "Green screen (chroma key)");
    assert_eq!(parse::effect_name("SquareBlur", ""), "Square blur");
    assert_eq!(parse::effect_name("OldVideo", ""), "Old video");
    assert_eq!(parse::effect_name("Glitch Lines", ""), "Glitch Lines");
    assert_eq!(parse::effect_name("", "43E7D729-DCA4-420D-A6CB-0DDCA64F8C51"), "Unnamed effect");
    assert_eq!(parse::effect_name("CamelCaseThing", ""), "Camel Case Thing");
    // The archive and JSON readers' own words ("Could not find EOCD", "recursion limit
    // exceeded") never reach people.
    for bad in [&b"PK\x03\x04 truncated"[..], b"garbage"] {
        let e = read(bad).unwrap_err().to_string();
        assert_eq!(e, "This file is not a Filmora project or is damaged");
    }
    let deep = format!("{}{}", "[".repeat(5000), "]".repeat(5000));
    let z = zip_of(&[
        ("ProjectFolder/project_info.json", b"{\"timeline_mediaId\": \"x\"}".to_vec()),
        ("ProjectFolder/Medias/x/timeline.wesproj", deep.into_bytes()),
    ]);
    let e = read(&z).unwrap_err().to_string();
    assert_eq!(e, "This Filmora project is damaged: its timeline cannot be read");
    // An effect with an internal name in a project: the report says it plainly.
    let res = json!([resource("u", "C:/a.mp4", true, false, 10 * S)]);
    let mut c = video_clip("u", "C:/a.mp4", (0, S), (0, S));
    c["effectChainList"] = json!([{"name": "Basic", "effectList": [{"id": "8F0E0000-0000-0000-0000-000000000000", "display": "matchcolor"}]}]);
    let p = read(&wfp(res, json!([timeline(1, json!([{"trackType": 1, "clipList": [c]}]))]))).unwrap();
    assert!(p.report.lines().contains(&"Effects not carried over: “Color match” (1)".to_string()), "{:?}", p.report.lines());
}

#[test]
fn a_timeline_that_contains_itself_is_cut() {
    let tracks =
        json!([{"trackType": 1, "clipList": [{"type": 7, "timelineId": 2, "tlBegin": 0, "tlEnd": S, "inPoint": 0, "outPoint": S, "effectChainList": []}]}]);
    let loop_tl = json!({"timelineId": 2, "type": 1, "trackInfos": [{"trackType": 1, "clipList": [
        {"type": 7, "timelineId": 1, "tlBegin": 0, "tlEnd": S, "inPoint": 0, "outPoint": S, "effectChainList": []},
        {"type": 7, "timelineId": 2, "tlBegin": 0, "tlEnd": S, "inPoint": 0, "outPoint": S, "effectChainList": []}]}]});
    let p = read(&wfp(json!([]), json!([timeline(1, tracks), loop_tl]))).unwrap();
    assert_eq!(p.timelines.len(), 2);
    assert_eq!(main_clips(&p).len(), 1, "the main timeline keeps its compound clip");
    assert!(p.timelines[1].video_tracks[0].clips.is_empty(), "the references back into the chain are cut");
    assert_eq!(p.report.lines(), ["Compound clips that contain themselves (left out) (2)"]);
}

#[test]
fn deep_nesting_stops_at_the_limit() {
    let mut tls = vec![];
    for id in 1..=(MAX_NESTING as i64 + 10) {
        let tracks = json!([{"trackType": 1, "clipList": [{"type": 7, "timelineId": id + 1, "tlBegin": 0, "tlEnd": S, "inPoint": 0, "outPoint": S, "effectChainList": []}]}]);
        tls.push(timeline(id, tracks));
    }
    let p = read(&wfp(json!([]), Value::Array(tls))).unwrap();
    assert_eq!(p.timelines.len(), MAX_NESTING + 1);
    assert!(p.report.lines().iter().any(|l| l.starts_with("Compound clips nested too deeply")), "{:?}", p.report.lines());
}

#[test]
fn a_missing_media_file_is_still_a_clip() {
    // No resource entry: the clip names its file only.
    let tracks = json!([{"trackType": 1, "clipList": [video_clip("nope", "E:/gone/clip.mov", (0, S), (0, S))]}]);
    let p = read(&wfp(json!([]), json!([timeline(1, tracks)]))).unwrap();
    assert_eq!(main_clips(&p).len(), 1);
    assert_eq!(p.media[0].path, "E:/gone/clip.mov");
    assert!(p.media[0].has_video && p.media[0].has_audio && !p.media[0].still);
}

#[test]
fn garbage_and_truncated_archives_are_errors() {
    assert_eq!(read(b"not a zip at all"), Err(Error::NotZip));
    assert_eq!(read(&[]), Err(Error::NotZip));
    let good = wfp(json!([]), json!([timeline(1, json!([]))]));
    for cut in [10, good.len() / 2, good.len() - 10] {
        assert!(read(&good[..cut]).is_err(), "cut at {cut}");
    }
    // Flipped bytes anywhere: an error or a project, never a panic.
    for i in (0..good.len()).step_by(7) {
        let mut b = good.clone();
        b[i] ^= 0x5A;
        let _ = read(&b);
    }
    let other = zip_of(&[("readme.txt", b"hi".to_vec())]);
    assert_eq!(read(&other), Err(Error::NotFilmora));
    // An older project (the XML layout) with an empty sequence reads as one.
    let old = zip_of(&[("WSVEFolder/Project/project.xml", b"<TimeLine/>".to_vec())]);
    assert_eq!(read(&old).unwrap().main_timeline().unwrap().duration, 0);
    let bad_json =
        zip_of(&[("ProjectFolder/project_info.json", b"{\"timeline_mediaId\": \"x\"}".to_vec()), ("ProjectFolder/Medias/x/timeline.wesproj", b"{[".to_vec())]);
    assert!(matches!(read(&bad_json), Err(Error::Damaged(_))));
}

#[test]
fn absurd_numbers_are_clamped() {
    let res = json!([{"sourceUuid": "u", "filename": "file:/C:/a.mp4", "videoStreamCount": 1, "audioStreamCount": 0, "mediaLength": -5,
        "vidStreamInfo": [{"width": 9_000_000_000_i64, "height": -3, "frameRate": {"num": 0, "den": 0}}]}]);
    let mut huge = video_clip("u", "C:/a.mp4", (0, i64::MAX), (i64::MIN, 1e300 as i64));
    huge["pipBuf"] = json!("{\"Opacity\": 1e308}");
    huge["effectChainList"] = json!([transform(1e300, -1e300, 1e300, -5.0, f64::MAX)]);
    let mut backwards = video_clip("u", "C:/a.mp4", (10 * S, 5 * S), (0, S));
    backwards["type"] = json!(1);
    let zero_speed = video_clip("u", "C:/a.mp4", (0, S), (0, 1));
    let tl = json!({"timelineId": 1, "resolutionWidth": -1, "resolutionHeight": 1u64 << 40, "frameRate": {"num": 1_000_000, "den": 1},
        "trackInfos": [{"trackType": 1, "clipList": [huge, backwards, zero_speed]}]});
    let p = read(&wfp(res, json!([tl]))).unwrap();
    let t = p.main_timeline().unwrap();
    assert!(t.width >= 1 && t.width <= 30_000 && t.height <= 30_000);
    assert!(t.frame_rate.fps() <= 1000.0 && t.frame_rate.fps() > 0.0);
    let c = main_clips(&p);
    assert_eq!(c.len(), 2, "the clip that ends before it starts is left out");
    for c in c {
        assert!(c.end <= MAX_TIME && c.start >= 0 && c.end > c.start);
        assert!(c.speed >= 0.01 && c.speed <= 100.0);
        assert!(c.opacity <= 100.0);
        assert!(c.transform.scale_x.is_finite() && c.transform.x.is_finite() && c.transform.rotation.is_finite());
    }
    assert!(p.media[0].width <= 30_000 && p.media[0].duration == 0);
}

#[test]
fn file_names_become_paths() {
    assert_eq!(parse::path_of("file:/C:/Users/x/a b.mp4"), "C:/Users/x/a b.mp4");
    assert_eq!(parse::path_of("file:///home/x/a.mp4"), "/home/x/a.mp4");
    assert_eq!(parse::path_of("D:/x.mp4"), "D:/x.mp4");
    assert!(is_wfp_path("A/B.WFP") && !is_wfp_path("a.wfpx"));
}

/// Prints what `HOLLISTIC_FILMORA_FILE` (one `.wfp`) reads as, clip by clip, to compare by eye
/// with what was edited in Filmora.
#[test]
#[ignore = "needs HOLLISTIC_FILMORA_FILE, a Filmora project"]
fn dump_one_project() {
    let Ok(path) = std::env::var("HOLLISTIC_FILMORA_FILE") else { return };
    let p = read(&std::fs::read(path).unwrap()).unwrap();
    let sec = |t: i64| t as f64 / S as f64;
    for (i, t) in p.timelines.iter().enumerate() {
        println!("timeline {i} “{}” {}x{} @ {}/{} ({:.3} s)", t.name, t.width, t.height, t.frame_rate.num, t.frame_rate.den, sec(t.duration));
        for (kind, tracks) in [("V", &t.video_tracks), ("A", &t.audio_tracks)] {
            for (n, tr) in tracks.iter().enumerate() {
                for c in &tr.clips {
                    let what = match &c.content {
                        Content::Media(m) => p.media[*m].name.clone(),
                        Content::Title(t) => format!("title “{}” {} {} italic={} {:?}", t.text, t.font, t.size, t.italic, t.color),
                        Content::Nested(k) => format!("nested {k}"),
                        Content::Adjustment(n) => format!("adjustment layer “{n}”"),
                    };
                    println!(
                        "  {kind}{} {what}: {:.3}–{:.3} src {:.3}–{:.3} speed {:.3} opacity {} {:?} blend {:?} vol {} fades {:.2}/{:.2} transition {:?}",
                        n + 1,
                        sec(c.start),
                        sec(c.end),
                        sec(c.source_in),
                        sec(c.source_out),
                        c.speed,
                        c.opacity,
                        c.transform,
                        c.blend,
                        c.volume_db,
                        sec(c.fade_in),
                        sec(c.fade_out),
                        c.transition_in
                    );
                }
            }
        }
    }
    for l in p.report.lines() {
        println!("report: {l}");
    }
}

/// Every `.wfp` in `HOLLISTIC_FILMORA_SAMPLES` reads (newer projects) or is refused as an older
/// version, without a panic; prints the pass rate and the most common report lines.
#[test]
#[ignore = "needs HOLLISTIC_FILMORA_SAMPLES, a folder of real Filmora projects"]
fn sample_projects() {
    let Ok(dir) = std::env::var("HOLLISTIC_FILMORA_SAMPLES") else { return };
    let mut files: Vec<_> = std::fs::read_dir(&dir).unwrap().flatten().map(|e| e.path()).filter(|p| is_wfp_path(&p.to_string_lossy())).collect();
    files.sort();
    let (mut ok, old, mut failed) = (0usize, 0usize, 0usize);
    let mut worst = (std::time::Duration::ZERO, String::new());
    let (mut clips, mut timelines) = (0usize, 0usize);
    let mut totals: std::collections::BTreeMap<String, usize> = Default::default();
    let mut errors: std::collections::BTreeMap<String, usize> = Default::default();
    for f in &files {
        let bytes = std::fs::read(f).unwrap();
        let t0 = std::time::Instant::now();
        let got = std::panic::catch_unwind(|| read(&bytes));
        if t0.elapsed() > worst.0 {
            // (the file's position in the sorted list, not its name: the corpus is private)
            worst = (t0.elapsed(), format!("#{}", files.iter().position(|x| x == f).unwrap_or(0)));
        }
        match got {
            Ok(Ok(p)) => {
                ok += 1;
                timelines += p.timelines.len();
                clips += p.timelines.iter().flat_map(|t| t.video_tracks.iter().chain(&t.audio_tracks)).map(|t| t.clips.len()).sum::<usize>();
                for (k, n) in p.report.entries() {
                    *totals.entry(k.to_string()).or_default() += n;
                }
            }
            Ok(Err(e)) => {
                failed += 1;
                *errors.entry(e.to_string()).or_default() += 1;
            }
            Err(_) => panic!("a sample project panicked the reader"),
        }
    }
    println!(
        "{} files: {ok} read, {old} older-version (refused), {failed} failed; {timelines} timelines, {clips} clips; slowest {:?} ({})",
        files.len(),
        worst.0,
        worst.1
    );
    let mut v: Vec<_> = totals.into_iter().collect();
    v.sort_by_key(|a| std::cmp::Reverse(a.1));
    for (k, n) in v.iter().take(30) {
        println!("  {n:>6}  {k}");
    }
    for (e, n) in &errors {
        println!("  error ×{n}: {e}");
    }
    assert_eq!(failed, 0, "{errors:?}");
}
