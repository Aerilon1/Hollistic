//! True 10-bit export. A 16 bpc gradient exported to HEVC Main10, AV1 10-bit and
//! ProRes decodes back (through Hollistic's own import path) with far more than the 256 levels
//! an 8-bit stage leaves, and ProRes 4444 keeps a 10-bit alpha ramp.
//!
//! The comp: 64×1024 @ 10 fps, 3 frames, 16 bpc, a full-frame solid with Gradient Ramp (black at
//! the top to white at the bottom: one 10-bit step per row). The counts are of row means (the
//! mean of a row's 64 pixels, rounded to 1/1023), so codec noise doesn't add levels: an 8-bit
//! path gives about 220 (limited range), a 10-bit one about 876.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use effectcraft_color::Label;
use effectcraft_export::render_queue::{
    AudioOutput, Channels, CodecProfile, OutputFormat, OutputModule, ProResProfile, RateControlMode, RenderSettings, TimeSpan,
};
use effectcraft_export::{Job, export};
use effectcraft_keyframe::Value;
use effectcraft_media::MediaPool;
use effectcraft_project::{BitDepth, Comp, ItemId, ItemKind, LayerSource, Project, Solid, build};
use effectcraft_raster::Image;
use effectcraft_render::NoFootage;
use effectcraft_time::{FrameRate, Tick};

const W: u32 = 64;
const H: u32 = 1024;
const FRAMES: u64 = 3;
/// Far above an 8-bit path's ~220 levels and well below a 10-bit path's ~876.
const MIN_LEVELS: usize = 400;

fn out_dir(name: &str) -> PathBuf {
    let d = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/test-out/export-ten-bit").join(name);
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).expect("mkdir");
    d
}

/// The gradient comp; with `alpha_ramp`, Shift Channels takes the alpha from red (an alpha ramp
/// of the same steps).
fn project(alpha_ramp: bool) -> (Project, ItemId) {
    let mut p = Project::default();
    p.settings.bit_depth = BitDepth::Bpc16;
    let mut comp = Comp::new(W, H, FrameRate::new(10, 1), Tick::from_seconds_f64(FRAMES as f64 / 10.0));
    comp.background = [0.0, 0.0, 0.0];
    let sid = p.add_item("Ramp", Label::Red, None, ItemKind::Solid(Solid { color: [0.5, 0.5, 0.5], width: W, height: H, pixel_aspect: 1.0 }));
    let mut l = build::layer(&mut p, &comp, "Ramp", LayerSource::Solid { item: sid }, (W, H), None);
    let mut next = p.next_id;
    let size = [W as f64, H as f64];
    let ramp = effectcraft_effects::find("ec.generate.gradientramp").expect("gradient ramp");
    let g = effectcraft_effects::instantiate(ramp, &mut build::Ids(&mut next), ramp.name, size);
    l.props.sub_mut("effects").expect("effects").children.push(g.into());
    if alpha_ramp {
        let shift = effectcraft_effects::find("ec.channel.shiftchannels").expect("shift channels");
        let mut g = effectcraft_effects::instantiate(shift, &mut build::Ids(&mut next), shift.name, size);
        // Shift Channels' sources: 0 Alpha, 1 Red, …
        g.prop_mut("takeAlphaFrom").expect("takeAlphaFrom").value = Value::Enum(1);
        l.props.sub_mut("effects").expect("effects").children.push(g.into());
    }
    p.next_id = next;
    comp.layers.push(l);
    let cid = p.add_item("Ramp", Label::Sandstone, None, ItemKind::Comp(comp.into()));
    (p, cid)
}

fn run(p: &Project, cid: ItemId, om: &OutputModule, path: &Path) -> String {
    let s = RenderSettings { time_span: TimeSpan::LengthOfComp, ..Default::default() };
    let path = path.to_string_lossy().to_string();
    let job = Job {
        project: p,
        footage: &NoFootage,
        expr: None,
        accel: None,
        comp: cid,
        settings: &s,
        output: om,
        path: &path,
        sink: None,
        nested_switches: true,
        options: Default::default(),
    };
    let r = export(&job, &mut |_| true).expect("export");
    assert_eq!(r.frames, FRAMES);
    r.path
}

/// The middle frame of a movie, through the footage path.
fn decode(path: &str) -> std::sync::Arc<Image> {
    let f = effectcraft_media::probe(Path::new(path)).expect("probe our output");
    assert_eq!((f.width, f.height), (W, H));
    MediaPool::new().frame_at(&f, f.frame_rate.tick_of(1)).expect("decode")
}

/// Distinct row means of `value` (straight colour → 0–1), rounded to 1/1023.
fn row_levels(img: &Image, value: impl Fn([f32; 4]) -> f32) -> usize {
    let mut levels = BTreeSet::new();
    for y in 0..img.height {
        let sum: f32 = (0..img.width).map(|x| value(img.data[img.idx(x, y)])).sum();
        levels.insert((sum / img.width as f32 * 1023.0).round() as i32);
    }
    levels.len()
}

fn luma(p: [f32; 4]) -> f32 {
    let l = 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2];
    if p[3] > 0.0 { l / p[3] } else { 0.0 }
}

fn module(format: OutputFormat) -> OutputModule {
    let mut om = OutputModule::for_format(format);
    om.audio = AudioOutput::Off;
    om
}

#[test]
fn main10_from_16_bit_has_more_than_256_luma_codes() {
    let dir = out_dir("main10");
    let (p, cid) = project(false);
    for format in [OutputFormat::Hevc, OutputFormat::Av1] {
        let mut om = module(format);
        om.codec.profile = CodecProfile::Main10;
        om.codec.rate_control = RateControlMode::Quality;
        om.codec.quality = 100;
        let path = run(&p, cid, &om, &dir.join(format!("{format:?}.mp4")));
        let n = row_levels(&decode(&path), luma);
        assert!(n > MIN_LEVELS, "{format:?} 10-bit: {n} luma levels from a 1024-step ramp");
    }
}

#[test]
fn prores_keeps_ten_bit_luma_and_alpha() {
    let dir = out_dir("prores");
    let (p, cid) = project(false);
    let mut om = module(OutputFormat::ProRes);
    om.prores_profile = ProResProfile::Hq;
    let path = run(&p, cid, &om, &dir.join("hq.mov"));
    let n = row_levels(&decode(&path), luma);
    assert!(n > MIN_LEVELS, "ProRes 422 HQ: {n} luma levels from a 1024-step ramp");

    let (p, cid) = project(true);
    let mut om = module(OutputFormat::ProRes);
    om.prores_profile = ProResProfile::P4444;
    om.channels = Channels::Rgba;
    let path = run(&p, cid, &om, &dir.join("4444.mov"));
    let img = decode(&path);
    let n = row_levels(&img, |p| p[3]);
    assert!(n > MIN_LEVELS, "ProRes 4444: {n} alpha levels from a 1024-step alpha ramp");
}

/// The 8-bit flavours still go through 8 bits (so their files don't change): the same ramp has
/// at most 256 levels.
#[test]
fn main_8_bit_export_keeps_eight_bit_levels() {
    let dir = out_dir("main8");
    let (p, cid) = project(false);
    let mut om = module(OutputFormat::Hevc);
    om.codec.profile = CodecProfile::Main;
    om.codec.rate_control = RateControlMode::Quality;
    om.codec.quality = 100;
    let path = run(&p, cid, &om, &dir.join("main.mp4"));
    // Upstream dithers a render above 8 bpc on its way to 8 bits, so row
    // means take in-between values; each pixel still holds an 8-bit code, so count pixels.
    let n = pixel_levels(&decode(&path), luma);
    assert!(n <= 300, "HEVC Main: {n} luma levels (an 8-bit stage leaves about 220)");
}

/// Distinct pixel values of `value` (straight colour → 0–1), rounded to 1/1023.
fn pixel_levels(img: &Image, value: impl Fn([f32; 4]) -> f32) -> usize {
    img.data.iter().map(|&p| (value(p) * 1023.0).round() as i32).collect::<BTreeSet<_>>().len()
}
