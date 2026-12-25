//! The Filmora 9 / 10 layout (`old.rs`), on small hand-written projects zipped here. Two schema
//! variants occur: Filmora 9.3 items carry `z.Marker` trim details, Filmora 9.5 and 10 items
//! `time.position.*` rationals; both carry the `Render.*` frame numbers that are read.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::io::{Cursor, Write};

use super::*;

const S: i64 = UNITS_PER_SECOND;

fn esc(v: &str) -> String {
    v.replace('&', "&amp;").replace('"', "&quot;").replace('<', "&lt;").replace('>', "&gt;")
}

fn p(k: &str, v: &str) -> String {
    format!(r#"<Property key="{k}" type="std::wstring" value="{}"/>"#, esc(v))
}

/// A property holding a nested list.
fn nest(k: &str, inner: &[String]) -> String {
    format!(
        r#"<Property key="{k}" type="CNLEPtr&lt;IUnknown&gt;" value="Interface:0000000000000000"><Properties Count="{}">{}</Properties></Property>"#,
        inner.len(),
        inner.concat()
    )
}

fn item(props: &[String], children: &[String]) -> String {
    format!(r#"<TimeLine><Properties Count="{}">{}</Properties>{}</TimeLine>"#, props.len(), props.concat(), children.concat())
}

#[derive(Clone, Copy, PartialEq)]
enum Variant {
    /// Filmora 9.3: `z.Marker` trim details.
    Nine,
    /// Filmora 9.5 / 10: `time.position.*` and `time.trim.start` rationals.
    Ten,
}

/// The timing properties of an item at `fps` (whole frames): at `pos`, source frames `a ..= b`.
fn timing(v: Variant, fps: i64, level: i64, pos: i64, (a, b): (i64, i64)) -> Vec<String> {
    let mut out = vec![
        p("Level", &level.to_string()),
        p("Render.Framerate", &format!("[{fps}, 1]: {fps}.0000000 ")),
        p("Render.Position", &pos.to_string()),
        p("Render.RationPosition", &format!("[{pos}, 1]: {pos}.0000000 ")),
        p("Render.RangeFrameNumber", &format!("Start:{a}, End:{b}")),
        p("Render.ContentRange", &format!("Start:0, End:{}", b + 100)),
        p("base.Enable", "1"),
    ];
    match v {
        Variant::Nine => out.push(nest(
            "z.Marker",
            &[p("trimStart", &format!("[{a}, 1]: {a}.0 ")), p("trimEnd", &format!("[{b}, 1]: {b}.0 ")), p("framerate", &format!("[{fps}, 1]: {fps}.0 "))],
        )),
        Variant::Ten => {
            let n = b - a + 1;
            out.push(p("time.position.start", &format!("[{pos}, {fps}]: 0 ")));
            out.push(p("time.position.end", &format!("[{}, {fps}]: 0 ", pos + n)));
            out.push(p("time.trim.start", &format!("[{a}, {fps}]: 0 ")));
        }
    }
    out
}

/// What a media file's clip says about it: `kind` 1 video, 2 audio, 3 image.
fn media_info(path: &str, kind: i64, with_sound: bool) -> String {
    let mut streams = vec![];
    if kind != 2 {
        streams.push(nest(
            "kSource.Stream_0",
            &[p("kStream_Type", "2"), p("kVideo_Width", "1280"), p("kVideo_Height", "720"), p("kVideo_FrameRate", "23.976025")],
        ));
    }
    if with_sound || kind == 2 {
        streams.push(nest(&format!("kSource.Stream_{}", streams.len()), &[p("kStream_Type", "3"), p("kAudio_SampleRate", "48000")]));
    }
    let mut props = vec![
        p("Absolute.FilePath", path),
        p("Source_FileType", &kind.to_string()),
        p("kAudio_Disable", if with_sound || kind == 2 { "0" } else { "1" }),
        p("kMedia.Info.MediaLength", "60.500000"),
        p("kSource.StreamCount", &streams.len().to_string()),
    ];
    props.extend(streams);
    nest("MediaInfo", &props)
}

/// The key of a property written by [`p`] or [`nest`].
fn key_of(prop: &str) -> &str {
    prop.split_once("key=\"").and_then(|(_, r)| r.split_once('"')).map_or("", |(k, _)| k)
}

fn clip(v: Variant, level: i64, pos: i64, range: (i64, i64), path: &str, kind: i64, sound: bool, extra: &[String]) -> String {
    let mut props = timing(v, 30, level, pos, range);
    // `extra` replaces what `timing` wrote (each key once, as in real files).
    props.retain(|x| !extra.iter().any(|e| key_of(e) == key_of(x)));
    props.push(p("TimelineType", "4"));
    props.push(media_info(path, kind, sound));
    props.extend(extra.iter().cloned());
    item(&props, &[])
}

/// A `.wfp` of the older layout: a 1920 × 1080, 30 fps sequence holding `items`.
fn wfp_with(items: &[String], tracks_info: Option<&str>, xml_prefix: &str) -> Vec<u8> {
    let root = [
        p("Project.Video.FrameRate", "[30000000, 1000000]: 30.0000000 "),
        p("Project.Video.Resolution", "x:1920, y:1080"),
        p("Project.Audio.Samplerate", "44100"),
        p("TimelineType", "16"),
        p("Children.Count", &items.len().to_string()),
    ];
    let xml = format!("{xml_prefix}{}", item(&root, items));
    let info =
        r#"{"document_name": "Old Test", "document_framerate": 30, "document_size": {"width": 1920, "height": 1080}, "document_create_version": "9.5.0.0"}"#;
    let mut entries: Vec<(&str, Vec<u8>)> = vec![
        ("WSVEFolder/project_info.json", info.as_bytes().to_vec()),
        ("WSVEFolder/Project/project.xml", xml.into_bytes()),
        ("WSVEFolder/Medias/Config.json", b"{}".to_vec()),
    ];
    if let Some(t) = tracks_info {
        entries.push(("WSVEFolder/Project/tracks_info.json", t.as_bytes().to_vec()));
    }
    zip_of(&entries)
}

fn wfp(items: &[String]) -> Vec<u8> {
    wfp_with(items, None, "")
}

fn zip_of(entries: &[(&str, Vec<u8>)]) -> Vec<u8> {
    let mut w = zip::ZipWriter::new(Cursor::new(Vec::new()));
    let opts = zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Deflated);
    for (name, bytes) in entries {
        w.start_file(*name, opts).unwrap();
        w.write_all(bytes).unwrap();
    }
    w.finish().unwrap().into_inner()
}

fn main(p: &Project) -> &Timeline {
    p.main_timeline().unwrap()
}

/// Frames at 30 fps → 100 ns units (rounded as the reader does).
fn f30(n: i64) -> i64 {
    ((n as f64) / 30.0 * S as f64).round() as i64
}

#[test]
fn both_schema_variants_read_the_same_timing() {
    for v in [Variant::Nine, Variant::Ten] {
        let items = [
            clip(v, 0, 20, (4, 797), "C:/media/a.mp4", 1, false, &[]),
            clip(v, 0, 814, (0, 733), "C:/media/a.mp4", 1, false, &[]),
            clip(v, 1000, 0, (34, 148), "C:/media/song.mp3", 2, true, &[]),
        ];
        let p = read(&wfp(&items)).unwrap();
        let t = main(&p);
        assert_eq!((t.width, t.height, t.frame_rate), (1920, 1080, Rate { num: 30, den: 1 }));
        assert_eq!(p.sample_rate, 44100);
        assert_eq!(p.name, "Old Test");
        let v1 = &t.video_tracks[0].clips;
        assert_eq!(v1.len(), 2);
        // Frame 20 to 20 + 794 frames (the source range 4 ..= 797 is inclusive).
        assert_eq!((v1[0].start, v1[0].end), (f30(20), f30(814)));
        assert_eq!((v1[0].source_in, v1[0].source_out), (f30(4), f30(798)));
        assert!((v1[0].speed - 1.0).abs() < 1e-9);
        assert_eq!(v1[1].start, v1[0].end, "the next clip starts where the first ends");
        let a1 = &t.audio_tracks[0].clips;
        assert_eq!((a1[0].start, a1[0].end, a1[0].source_in), (0, f30(115), f30(34)));
        assert_eq!(t.duration, f30(814 + 734));
        // Media: what the clip recorded about its file.
        let m = &p.media[0];
        assert_eq!((m.path.as_str(), m.name.as_str(), m.width, m.height), ("C:/media/a.mp4", "a.mp4", 1280, 720));
        assert_eq!(m.frame_rate, Some(Rate { num: 24000, den: 1001 }));
        assert_eq!(m.duration, 605_000_000);
        assert!(m.has_video && !m.has_audio && !m.still);
        let song = &p.media[1];
        assert!(!song.has_video && song.has_audio);
    }
}

#[test]
fn a_video_clip_keeps_its_own_sound_unless_moved_or_off() {
    let sound = [p("Volume.Volume", "-6.000000"), p("fade.aud.in.enabled", "1"), p("fade.aud.in.range", "45"), p("fade.aud.renderframerate", "[30, 1]: 30.0 ")];
    let items = [
        clip(Variant::Ten, 0, 0, (0, 89), "C:/m/talk.mp4", 1, true, &sound),
        // Its sound was detached to an audio track: the picture is silent.
        clip(Variant::Ten, 0, 90, (0, 89), "C:/m/talk.mp4", 1, true, &[nest("UserData", &[p("Mark_TimelineDetach", "1")])]),
        clip(Variant::Ten, 1000, 90, (0, 89), "C:/m/talk.mp4", 1, true, &[]),
        // On a second video track, sound switched off in Filmora.
        clip(Variant::Ten, 1, 0, (0, 29), "C:/m/b.mp4", 1, false, &[]),
    ];
    let p = read(&wfp(&items)).unwrap();
    let t = main(&p);
    // A1 holds the detached sound; A2 the sound of V1's first clip, timed as its picture.
    assert_eq!(t.audio_tracks.len(), 2);
    let own = &t.audio_tracks[1].clips;
    assert_eq!(own.len(), 1);
    let pic = &t.video_tracks[0].clips[0];
    assert_eq!((own[0].start, own[0].end, own[0].source_in, own[0].source_out), (pic.start, pic.end, pic.source_in, pic.source_out));
    assert_eq!(own[0].content, pic.content);
    assert_eq!(own[0].volume_db, -6.0);
    assert_eq!(own[0].fade_in, f30(45));
    assert_eq!(t.audio_tracks[0].clips.len(), 1);
}

#[test]
fn transitions_are_stored_whole_on_both_clips() {
    let x = |side: &str, frames: i64, name: &str| {
        vec![
            p(&format!("xfer.{side}.range"), &frames.to_string()),
            p(&format!("xfer.{side}.video.xfer.id"), &format!("DefaultPackage/2_{name}/Data/filter.xml")),
        ]
    };
    let items = [
        clip(Variant::Ten, 0, 0, (0, 89), "C:/m/a.mp4", 1, false, &x("right", 60, "Dissolve")),
        clip(Variant::Ten, 0, 90, (0, 89), "C:/m/b.mp4", 1, false, &[x("left", 60, "Dissolve"), x("right", 30, "Warp_Zoom_6")].concat()),
        clip(Variant::Ten, 0, 180, (0, 89), "C:/m/c.mp4", 1, false, &[x("left", 30, "Warp_Zoom_6"), x("right", 45, "Fade")].concat()),
        // A free end: nothing after it on the track.
        clip(Variant::Ten, 1, 0, (0, 89), "C:/m/d.mp4", 1, false, &x("left", 15, "Fade")),
    ];
    let p = read(&wfp(&items)).unwrap();
    let v1 = &main(&p).video_tracks[0].clips;
    // 2 s, not 4: each clip stores the whole transition.
    assert_eq!(v1[1].transition_in, Some(Transition { kind: TransitionKind::Dissolve, length: 2 * S }));
    assert_eq!(v1[2].transition_in, Some(Transition { kind: TransitionKind::Dissolve, length: S }));
    assert_eq!(v1[2].fade_out, f30(45), "a transition at a free end is a fade");
    assert_eq!(main(&p).video_tracks[1].clips[0].fade_in, f30(15));
    // The styled transition is counted once, though both of its clips store it.
    assert!(p.report.lines().contains(&"Transition styles (shown as cross dissolves) (1)".to_string()), "{:?}", p.report.lines());
    // "Fade" between two clips dips through black.
    let fade = [
        clip(Variant::Nine, 0, 0, (0, 29), "C:/m/a.mp4", 1, false, &x("right", 20, "Fade")),
        clip(Variant::Nine, 0, 30, (0, 29), "C:/m/b.mp4", 1, false, &x("left", 20, "Fade")),
    ];
    let p = read(&wfp(&fade)).unwrap();
    assert_eq!(main(&p).video_tracks[0].clips[1].transition_in.map(|t| t.kind), Some(TransitionKind::DipToBlack));
}

fn speed_marker(fps: i64, segs: &[(f64, f64, f64, f64, bool, bool)]) -> String {
    let nodes: Vec<String> = segs
        .iter()
        .map(|(rr0, rr1, sr0, speed, freeze, rev)| {
            format!(
                r#"{{"rr.start":{rr0},"rr.end":{rr1},"sr.start":{sr0},"sr.end":0,"speed.num":{},"speed.den":1000000,"freeze":{},"reverse":{}}}"#,
                (speed * 1e6).round(),
                i32::from(*freeze),
                i32::from(*rev)
            )
        })
        .collect();
    format!(r#"{{"fr.num":{fps},"fr.den":1,"nodes":[{}],"trim.sr.start":0,"trim.sr.end":0}}"#, nodes.join(","))
}

#[test]
fn speed_reverse_and_freeze_frames() {
    let items = [
        // 2× speed: render frames 62 ..= 147 play source frames 124 ..= 295.
        clip(Variant::Nine, 0, 0, (62, 147), "C:/m/a.mp4", 1, false, &[p("Timeline.SpeedMarker", &speed_marker(30, &[(0.0, 9000.0, 0.0, 2.0, false, false)]))]),
        // Backwards at normal speed.
        clip(Variant::Ten, 1, 0, (100, 129), "C:/m/a.mp4", 1, false, &[p("Timeline.SpeedMarker", &speed_marker(30, &[(0.0, 9000.0, 0.0, 1.0, false, true)]))]),
        // Normal, then a freeze frame inside the clip.
        clip(
            Variant::Ten,
            2,
            0,
            (0, 59),
            "C:/m/a.mp4",
            1,
            false,
            &[p(
                "Timeline.SpeedMarker",
                &speed_marker(30, &[(0.0, 29.0, 0.0, 1.0, false, false), (30.0, 179.0, 30.0, 1.0, true, false), (180.0, 900.0, 30.0, 1.0, false, false)]),
            )],
        ),
    ];
    let p = read(&wfp(&items)).unwrap();
    let t = main(&p);
    let fast = &t.video_tracks[0].clips[0];
    assert_eq!((fast.start, fast.end), (0, f30(86)));
    assert_eq!((fast.source_in, fast.source_out), (f30(124), f30(296)));
    assert!((fast.speed - 2.0).abs() < 1e-6, "{}", fast.speed);
    let back = &t.video_tracks[1].clips[0];
    assert!(back.reverse);
    assert_eq!((back.source_in, back.source_out), (f30(100), f30(130)));
    assert!(p.report.lines().iter().any(|l| l.starts_with("Freeze frames and speed changes inside a clip")), "{:?}", p.report.lines());
}

/// UTF-16 code units as 4 hex digits each, as titles store their text.
fn hex16(s: &str) -> String {
    s.encode_utf16().map(|u| format!("{u:04X}")).collect()
}

fn caption(text: &str, size: f64, colour: i64, align: i64, shadow: bool) -> String {
    format!(
        r#"<?xml version="1.0" encoding="UTF-8"?><NLETitleArray><NLETitleItem><ShapeParam ShapeID="1"/><TextNode><TextParam><TextData AlignModel="0" Align="{align}" Radius="0" Angle="0" TextMode="1"><CharData Title="{}" LineSpace="0" RowSpace="0"><Border Alpha="255" BlurRadius="0" Color1="0" Enable="1" Size="4"/><Face Alpha="255" BlurRadius="0" Color1="{colour}" Effect="6" Enable="1"/><Font Bold="1" FontName="Arial" Italic="0" Size="{size}" Version="1"/><Shadow Alpha="255" BlurRadius="0" Color="0" Direction="3" Distance="1" Enable="{}"/></CharData></TextData><Gradient Enable="0" Color1="16777215" Color2="16777215" GradType="0"/></TextParam><EffectParam VZoom="1" HZoom="1"/><AnimationParam Type="0"/></TextNode></NLETitleItem></NLETitleArray>"#,
        hex16(text),
        i32::from(shadow)
    )
}

fn title(pos: i64, frames: i64, cap: &str, centre: (f64, f64), scale: f64, out: (f64, f64)) -> String {
    let mut outer = timing(Variant::Ten, 30, 2, pos, (0, frames - 1));
    outer.push(p("TimelineType", "16"));
    outer.push(p("Transform.CenterPoint", "x:0.50000000000000000000, y:0.50000000000000000000"));
    outer.push(p("Transform.ResizeScale", "x:1.00000000000000000000, y:1.00000000000000000000"));
    let shape = item(&[p("Level", "1"), p("TimelineType", "8"), p("Text.Section.CaptionData", &caption("", 80.0, 0, 0, false))], &[]);
    let text = item(
        &[
            p("Level", "2"),
            p("TimelineType", "8"),
            p("Text.Section.CaptionData", cap),
            p("Text.Section.CaptionOutputSize", &format!("x:{}, y:{}", out.0, out.1)),
            p("Transform.CenterPoint", &format!("x:{}, y:{}", centre.0, centre.1)),
            p("Transform.ResizeScale", &format!("x:{scale}, y:{scale}")),
            p("Transform.Angle", "0.000000"),
        ],
        &[],
    );
    item(&outer, &[shape, text])
}

#[test]
fn titles_keep_text_style_size_and_place() {
    let items = [title(30, 90, &caption("Hi\r\nthere é", 80.0, 0xFFF700, 2, true), (0.5, 0.85), 0.8514, (694.0, 206.0))];
    let p = read(&wfp(&items)).unwrap();
    let c = &main(&p).video_tracks[2].clips[0];
    assert_eq!((c.start, c.end), (f30(30), f30(120)));
    let Content::Title(t) = &c.content else { panic!("a title") };
    assert_eq!(t.text, "Hi\nthere é");
    assert_eq!((t.font.as_str(), t.bold, t.italic, t.align), ("Arial", true, false, Align::Right));
    assert_eq!(t.color, [1.0, 247.0 / 255.0, 0.0, 1.0]);
    // The text box (694 × 206 at its font size) fits the 1920 × 1080 frame 2.77 ×, then is
    // scaled to 85 %: the text is drawn at 80 × 2.355 px.
    let k = 0.8514 * (1920.0f64 / 694.0).min(1080.0 / 206.0);
    assert!((t.size - 80.0 * k).abs() < 1e-6, "{} vs {}", t.size, 80.0 * k);
    assert_eq!(t.view_height, 1080.0);
    assert!(t.stroke.is_some_and(|(_, w)| (w - 4.0 * k).abs() < 1e-6));
    assert_eq!(t.position, None);
    assert!((c.transform.x - 0.5).abs() < 1e-9 && (c.transform.y - 0.85).abs() < 1e-9);
    assert!(p.report.lines().contains(&"Title shadows (1)".to_string()), "{:?}", p.report.lines());
}

#[test]
fn picture_settings_and_what_is_reported() {
    let basin = nest(
        "EffectBasinProp",
        &[
            p("Mirror.Enable", "1"),
            p("FlipUp.Enable", "0"),
            p("ChromaKey.Enabled", "1"),
            p("ColorAdjust.Color.Enabled", "1"),
            p("ColorAdjust.Color.Brightness", "15.000000"),
            p("ColorAdjust.Vignette.Size", "100.000000"),
            p("ColorAdjust.WhiteBalance.RGain", "1.000000"),
        ],
    );
    let quiet = nest(
        "EffectBasinProp",
        &[p("ColorAdjust.Vignette.Size", "100.000000"), p("ColorAdjust.WhiteBalance.RGain", "1.000000"), p("ColorAdjust.AutoColor.Enabled", "1")],
    );
    let items = [
        clip(
            Variant::Ten,
            0,
            0,
            (0, 29),
            "C:/m/a.png",
            3,
            false,
            &[
                p("Composition.Opacity", "51"),
                p("Transform.CenterPoint", "x:0.25, y:0.75"),
                p("Transform.ResizeScale", "x:0.5, y:0.4"),
                p("Transform.Angle", "12.5"),
                p("Crop.Enabled", "1"),
                p("Crop.Region", "left:0.1, top:0.2, width:0.5, height:0.6"),
                basin,
            ],
        ),
        clip(Variant::Ten, 0, 30, (0, 29), "C:/m/b.png", 3, false, &[quiet]),
        // An effect clip over the track and a switched-off clip.
        item(&[timing(Variant::Ten, 30, 3, 0, (0, 59)), vec![p("TimelineType", "2"), p("z.FilterName", "Glitch Lines")]].concat(), &[]),
        clip(Variant::Ten, 4, 0, (0, 29), "C:/m/c.mp4", 1, false, &[p("base.Enable", "0")]),
    ];
    let p = read(&wfp(&items)).unwrap();
    let c = &main(&p).video_tracks[0].clips[0];
    assert!((c.opacity - 20.0).abs() < 1e-9);
    assert_eq!((c.transform.x, c.transform.y, c.transform.scale_x, c.transform.scale_y, c.transform.rotation), (0.25, 0.75, 50.0, 40.0, 12.5));
    assert!(c.flip_h && !c.flip_v);
    assert_eq!(c.crop, Some(Crop { x: 0.1, y: 0.2, width: 0.5, height: 0.6 }));
    assert!(p.media[0].still);
    let lines = p.report.lines();
    for want in [
        "Effects not carried over: “Green screen (chroma key)” (1)",
        "Color adjustments (1)",
        "Effects not carried over: “Glitch Lines” (1)",
        "Clips switched off in Filmora (left out) (1)",
    ] {
        assert!(lines.contains(&want.to_string()), "{want}: {lines:?}");
    }
    // Hollistic: the effect clip is an adjustment layer on its track (level 3), named after its
    // effect; no track is made for the switched-off clip.
    let tracks = &main(&p).video_tracks;
    assert_eq!(tracks.len(), 4);
    let adj = &tracks[3].clips[0];
    assert_eq!(adj.content, Content::Adjustment("Glitch Lines".into()));
    assert_eq!((adj.start, adj.end, adj.speed), (0, 2 * UNITS_PER_SECOND, 1.0));
    assert!(tracks[1].clips.is_empty() && tracks[2].clips.is_empty());
}

#[test]
fn track_switches_and_overlapping_neighbours() {
    let info = r#"{"video_tracks": [{"key_track_level": 0, "key_track_visibled": true, "key_track_locked": false},
        {"key_track_level": 1, "key_track_visibled": false, "key_track_locked": true}],
        "audio_tracks": [{"key_track_level": 1000, "key_track_visibled": false, "key_track_locked": false}]}"#;
    let items = [
        clip(Variant::Nine, 0, 0, (0, 30), "C:/m/a.mp4", 1, false, &[]),
        // Starts a frame before the first one ends (the stored ranges round).
        clip(Variant::Nine, 0, 30, (0, 29), "C:/m/b.mp4", 1, false, &[]),
        clip(Variant::Nine, 1, 0, (0, 29), "C:/m/c.mp4", 1, false, &[]),
        clip(Variant::Nine, 1000, 0, (0, 29), "C:/m/s.wav", 2, true, &[]),
    ];
    let p = read(&wfp_with(&items, Some(info), "")).unwrap();
    let t = main(&p);
    assert!(!t.video_tracks[0].off && t.video_tracks[1].off && t.video_tracks[1].locked && t.audio_tracks[0].off);
    let v1 = &t.video_tracks[0].clips;
    assert_eq!(v1[0].end, v1[1].start, "the overlap is trimmed");
    assert_eq!(v1[0].source_out - v1[0].source_in, v1[0].end - v1[0].start);
}

#[test]
fn utf16_and_bom_files_read() {
    let items = [clip(Variant::Ten, 0, 0, (0, 29), "C:/m/a.mp4", 1, false, &[])];
    let xml = String::from_utf8(wfp_xml(&items)).unwrap();
    for bytes in [
        [b"\xEF\xBB\xBF".to_vec(), xml.clone().into_bytes()].concat(),
        [vec![0xFF, 0xFE], xml.encode_utf16().flat_map(u16::to_le_bytes).collect()].concat(),
        [vec![0xFE, 0xFF], xml.encode_utf16().flat_map(u16::to_be_bytes).collect()].concat(),
    ] {
        let z = zip_of(&[("WSVEFolder/Project/project.xml", bytes)]);
        assert_eq!(main(&read(&z).unwrap()).video_tracks[0].clips.len(), 1);
    }
    // Not text at all.
    let z = zip_of(&[("WSVEFolder/Project/project.xml", vec![0x3C, 0xFF, 0xFE, 0x80, 0x3E])]);
    assert_eq!(read(&z).unwrap_err().to_string(), "This Filmora project is damaged: its timeline cannot be read");
}

/// The project.xml of [`wfp`].
fn wfp_xml(items: &[String]) -> Vec<u8> {
    let z = wfp(items);
    let mut a = zip::ZipArchive::new(Cursor::new(z)).unwrap();
    let mut f = a.by_name("WSVEFolder/Project/project.xml").unwrap();
    let mut out = vec![];
    std::io::Read::read_to_end(&mut f, &mut out).unwrap();
    out
}

fn damaged(z: &[u8]) -> String {
    read(z).unwrap_err().to_string()
}

#[test]
fn hostile_xml_is_refused_or_capped() {
    let one = |xml: String| zip_of(&[("WSVEFolder/Project/project.xml", xml.into_bytes())]);
    // "Billion laughs": entities defined in a document type declaration. None is accepted.
    let laughs = r#"<?xml version="1.0"?><!DOCTYPE TimeLine [<!ENTITY a "aaaaaaaaaa"><!ENTITY b "&a;&a;&a;&a;&a;&a;&a;&a;&a;&a;"><!ENTITY c "&b;&b;&b;&b;&b;&b;&b;&b;&b;&b;"><!ENTITY d "&c;&c;&c;&c;&c;&c;&c;&c;&c;&c;">]><TimeLine><Properties><Property key="z.Alias" type="std::wstring" value="&d;&d;&d;&d;&d;&d;"/></Properties></TimeLine>"#;
    assert_eq!(damaged(&one(laughs.into())), "This Filmora project is damaged: its timeline cannot be read");
    // An external entity (a file on this computer): refused the same way, nothing is read.
    let external = r#"<?xml version="1.0"?><!DOCTYPE TimeLine [<!ENTITY x SYSTEM "file:///etc/passwd">]><TimeLine><Properties><Property key="z.Alias" type="std::wstring" value="&x;"/></Properties></TimeLine>"#;
    assert!(read(&one(external.into())).is_err());
    // An undefined entity reference.
    assert!(read(&one(r#"<TimeLine><Properties><Property key="a" value="&nope;"/></Properties></TimeLine>"#.into())).is_err());
    // Very deep nesting: no stack overflow (an error or an empty project).
    let deep = format!("<TimeLine>{}{}</TimeLine>", "<TimeLine><Properties>".repeat(100_000), "</Properties></TimeLine>".repeat(100_000));
    let _ = read(&one(deep));
    // Too many nodes: refused past the limit (shown with a small one; the real one is a few
    // times the largest real project's count).
    let wide = format!("<TimeLine>{}</TimeLine>", "<a/>".repeat(2_000));
    assert!(old::parse_xml(&wide, 1_000).is_none());
    assert!(old::parse_xml(&wide, 10_000).is_some());
    assert!((500_000..=4_000_000).contains(&old::MAX_NODES));
    // A wrong root, an empty file, a truncated one.
    assert!(read(&one("<Project/>".into())).is_err());
    assert!(read(&one(String::new())).is_err());
    let good = String::from_utf8(wfp_xml(&[clip(Variant::Ten, 0, 0, (0, 29), "C:/m/a.mp4", 1, false, &[])])).unwrap();
    for cut in [1, good.len() / 3, good.len() - 3] {
        assert!(read(&one(good.get(..cut).unwrap_or_default().to_string())).is_err(), "cut at {cut}");
    }
    // A title whose text XML declares entities: its text is not read, the rest is.
    let evil_caption = format!(r#"<?xml version="1.0"?><!DOCTYPE x [<!ENTITY a "{}">]><NLETitleArray>&a;</NLETitleArray>"#, "a".repeat(100));
    let p = read(&wfp(&[title(0, 30, &evil_caption, (0.5, 0.5), 1.0, (100.0, 50.0))])).unwrap();
    assert!(p.report.lines().iter().any(|l| l.starts_with("Titles whose text could not be read")), "{:?}", p.report.lines());
}

#[test]
fn absurd_numbers_are_clamped() {
    let mut weird = timing(Variant::Ten, 30, 0, 0, (0, 0));
    weird.retain(|x| !x.contains("Render.Framerate") && !x.contains("Render.Position") && !x.contains("Render.RangeFrameNumber"));
    weird.extend([
        p("Render.Framerate", "[0, 0]: nan "),
        p("Render.Position", "-99999999999999999999"),
        p("Render.RangeFrameNumber", "Start:-5, End:1e300"),
        p("TimelineType", "4"),
        p("Composition.Opacity", "1e308"),
        p("Transform.CenterPoint", "x:inf, y:-1e300"),
        p("Transform.ResizeScale", "x:NaN, y:1e300"),
        p("Volume.Volume", "-1e300"),
        p("Timeline.SpeedMarker", r#"{"nodes":[{"rr.start":0,"rr.end":1e308,"sr.start":-1e308,"speed.num":1e308,"speed.den":1e-308}]}"#),
        media_info("C:/m/a.mp4", 1, true),
    ]);
    let items = [
        item(&weird, &[]),
        // A track level far past the limit, a negative one and a missing range.
        clip(Variant::Ten, 999_999, 0, (0, 29), "C:/m/a.mp4", 1, false, &[]),
        clip(Variant::Ten, -7, 0, (0, 29), "C:/m/a.mp4", 1, false, &[]),
        item(&[p("TimelineType", "4"), p("Level", "0")], &[]),
        // Ends before it starts.
        clip(Variant::Ten, 0, 10, (50, 20), "C:/m/a.mp4", 1, false, &[]),
    ];
    let p = read(&wfp(&items)).unwrap();
    let t = main(&p);
    assert!(t.video_tracks.len() <= MAX_TRACKS && t.audio_tracks.len() <= MAX_TRACKS);
    for c in t.video_tracks.iter().chain(&t.audio_tracks).flat_map(|t| &t.clips) {
        assert!(c.start >= 0 && c.end > c.start && c.end <= MAX_TIME);
        assert!(c.speed.is_finite() && (0.01..=100.0).contains(&c.speed));
        assert!(c.opacity.is_finite() && (0.0..=100.0).contains(&c.opacity));
        assert!(c.transform.x.is_finite() && c.transform.scale_x.is_finite() && c.transform.scale_y.is_finite());
        assert!(c.volume_db.is_finite());
    }
}

#[test]
fn an_archive_entry_that_unpacks_too_large_is_refused() {
    // 70 MB of spaces deflate to a few kilobytes ("zip bomb"); the reader stops at its cap.
    let big = vec![b' '; (MAX_ENTRY_BYTES + 6 * 1024 * 1024) as usize];
    let z = zip_of(&[("WSVEFolder/Project/project.xml", big)]);
    assert!(z.len() < 1024 * 1024);
    assert_eq!(damaged(&z), "This Filmora project is damaged: its timeline is too large");
}
