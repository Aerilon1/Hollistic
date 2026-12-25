//! Solo Switches "All Off" on a sequence. A track's solo isn't only a flag:
//! the sequence sync holds the other tracks' clips off in their Video / Audio switches, so the
//! render has to give those back. The written mix and frame equal the same sequence with no solo.

use effectcraft_color::Label;
use effectcraft_export::render_queue::*;
use effectcraft_export::{Job, JobOptions, Sink, export, wants_audio};
use effectcraft_keyframe::Value;
use effectcraft_project::build::{self, Ids};
use effectcraft_project::edit_sequence::{self, ClipMeta, EditLayout, Track};
use effectcraft_project::{Comp, ItemId, ItemKind, Layer, LayerSource, Project, Solid};
use effectcraft_render::NoFootage;
use effectcraft_time::{FrameRate, Tick};
use std::sync::{Arc, Mutex};

/// A solid at `x` on video and audio track `lane`, with a Tone at `hz`.
fn clip(p: &mut Project, comp: &Comp, color: [f32; 3], x: f64, lane: u16, hz: f64) -> Layer {
    let item = p.add_item("S", Label::Red, None, ItemKind::Solid(Solid { color, width: 16, height: 48, pixel_aspect: 1.0 }));
    let mut l = build::layer(p, comp, "S", LayerSource::Solid { item }, (16, 48), None);
    l.props.prop_mut("transform/position").unwrap().value = Value::Vec3([x, 24.0, 0.0]);
    l.out_point = comp.duration;
    l.clip = Some(ClipMeta { video: Some(lane), audio: Some(lane), ..ClipMeta::default() });
    let spec = effectcraft_effects::find("ec.audio.tone").unwrap();
    let mut next = p.next_id;
    let mut g = effectcraft_effects::instantiate(spec, &mut Ids(&mut next), spec.name, [64.0, 48.0]);
    p.next_id = next;
    for (k, v) in [("frequency1", hz), ("frequency2", 0.0), ("frequency3", 0.0), ("frequency4", 0.0), ("frequency5", 0.0)] {
        g.prop_mut(k).unwrap().value = Value::Scalar(v);
    }
    l.props.sub_mut("effects").unwrap().children.push(g.into());
    l
}

/// A sequence: a red 500 Hz clip on V1 / A1 and a blue 900 Hz clip on V2 / A2, with `tracks`
/// applied and synced as an edit in the app would.
fn sequence(tracks: impl FnOnce(&mut EditLayout)) -> (Project, ItemId) {
    let mut p = Project::default();
    let mut comp = Comp::new(64, 48, FrameRate::new(25, 1), Tick::from_seconds_f64(1.0));
    comp.background = [0.0, 0.0, 0.0];
    let mut edit = EditLayout {
        video_tracks: vec![Track::new("V1"), Track::new("V2")],
        audio_tracks: vec![Track::new("A1"), Track::new("A2"), Track::new("A3")],
        ..EditLayout::default()
    };
    tracks(&mut edit);
    comp.edit = Some(edit);
    let red = clip(&mut p, &comp, [1.0, 0.0, 0.0], 16.0, 0, 500.0);
    let blue = clip(&mut p, &comp, [0.0, 0.0, 1.0], 48.0, 1, 900.0);
    comp.layers = vec![red, blue].into();
    edit_sequence::sync_comp(&mut comp);
    let cid = p.add_item("Comp", Label::Sandstone, None, ItemKind::Comp(comp.into()));
    (p, cid)
}

fn settings(solo: CurrentOrOff) -> RenderSettings {
    RenderSettings { solo, time_span: TimeSpan::Custom { start: Tick::ZERO, end: Tick::from_seconds_f64(0.2) }, ..Default::default() }
}

/// The first file `om` writes for the sequence, rendered with Solo Switches `solo`.
fn render(seq: &(Project, ItemId), solo: CurrentOrOff, om: &OutputModule, path: &str) -> Vec<u8> {
    let files: Arc<Mutex<Vec<(String, Vec<u8>)>>> = Default::default();
    let f = files.clone();
    let sink: Box<Sink> = Box::new(move |path: &str, data: Vec<u8>| f.lock().unwrap().push((path.to_string(), data)));
    let settings = settings(solo);
    let job = Job {
        project: &seq.0,
        footage: &NoFootage,
        expr: None,
        accel: None,
        comp: seq.1,
        settings: &settings,
        output: om,
        path,
        sink: Some(&*sink),
        options: JobOptions::default(),
        nested_switches: true,
    };
    export(&job, &mut |_| true).expect("export");
    let mut files = files.lock().unwrap();
    files.sort_by(|a, b| a.0.cmp(&b.0));
    files.remove(0).1
}

fn wav(seq: &(Project, ItemId), solo: CurrentOrOff) -> Vec<u8> {
    let mut om = OutputModule::for_format(OutputFormat::Wav);
    om.audio_format = AudioFormat::F32;
    render(seq, solo, &om, "/s/a.wav")
}

fn frame(seq: &(Project, ItemId), solo: CurrentOrOff) -> image::RgbaImage {
    let om = OutputModule::for_format(OutputFormat::PngSequence);
    image::load_from_memory(&render(seq, solo, &om, "/s/f_[#####].png")).expect("png").to_rgba8()
}

#[test]
fn all_off_mixes_a_soloed_sequence_like_one_with_no_solo() {
    let plain = wav(&sequence(|_| {}), CurrentOrOff::Current);
    let soloed = sequence(|e| e.audio_tracks[1].solo = true);
    assert_ne!(wav(&soloed, CurrentOrOff::Current), plain, "Current Settings: only A2 sounds");
    assert!(wav(&soloed, CurrentOrOff::AllOff) == plain, "All Off: both tracks sound");
    // A muted track stays muted: All Off is about solo only.
    let muted = wav(&sequence(|e| e.audio_tracks[0].off = true), CurrentOrOff::Current);
    assert_ne!(muted, plain);
    assert!(wav(&sequence(|e| (e.audio_tracks[0].off, e.audio_tracks[1].solo) = (true, true)), CurrentOrOff::AllOff) == muted);
}

#[test]
fn all_off_draws_a_soloed_sequence_like_one_with_no_solo() {
    let plain = frame(&sequence(|_| {}), CurrentOrOff::Current);
    assert_eq!((plain.get_pixel(16, 24).0[0], plain.get_pixel(48, 24).0[2]), (255, 255), "both clips draw");
    let soloed = sequence(|e| e.video_tracks[1].solo = true);
    let cur = frame(&soloed, CurrentOrOff::Current);
    assert_eq!((cur.get_pixel(16, 24).0[0], cur.get_pixel(48, 24).0[2]), (0, 255), "Current Settings: only V2 draws");
    assert!(frame(&soloed, CurrentOrOff::AllOff) == plain, "All Off: both clips draw");
    // A hidden track stays hidden.
    let hidden = frame(&sequence(|e| e.video_tracks[0].off = true), CurrentOrOff::Current);
    assert_eq!(hidden.get_pixel(16, 24).0[0], 0);
    assert!(frame(&sequence(|e| (e.video_tracks[0].off, e.video_tracks[1].solo) = (true, true)), CurrentOrOff::AllOff) == hidden);
}

/// Output Audio: Auto decides on what the render will hear: with an empty track soloed nothing
/// sounds as saved, but All Off brings the clips back, so the file needs its audio track.
#[test]
fn auto_audio_follows_the_solo_override() {
    let (p, cid) = sequence(|e| e.audio_tracks[2].solo = true);
    let mut om = OutputModule::for_format(OutputFormat::H264);
    om.audio = AudioOutput::Auto;
    let wants = |solo| {
        let settings = settings(solo);
        wants_audio(&Job {
            project: &p,
            footage: &NoFootage,
            expr: None,
            accel: None,
            comp: cid,
            settings: &settings,
            output: &om,
            path: "/s/a.mp4",
            sink: None,
            options: JobOptions::default(),
            nested_switches: true,
        })
    };
    assert!(!wants(CurrentOrOff::Current));
    assert!(wants(CurrentOrOff::AllOff));
}

/// Segment Movie Files' sound-track rate follows the same rule: no track
/// with Current Settings, the encoder's AAC rate once All Off brings the clips back.
#[test]
fn segment_audio_rate_follows_the_solo_override() {
    let (p, cid) = sequence(|e| e.audio_tracks[2].solo = true);
    let mut om = OutputModule::for_format(OutputFormat::H264);
    (om.audio, om.audio_channels) = (AudioOutput::Auto, 2);
    let rate = |solo| {
        let settings = settings(solo);
        effectcraft_export::audio_track_bitrate(&Job {
            project: &p,
            footage: &NoFootage,
            expr: None,
            accel: None,
            comp: cid,
            settings: &settings,
            output: &om,
            path: "/s/a.mp4",
            sink: None,
            options: JobOptions::default(),
            nested_switches: true,
        })
    };
    assert_eq!(rate(CurrentOrOff::Current), 0.0);
    assert_eq!(rate(CurrentOrOff::AllOff), 320_000.0);
}
