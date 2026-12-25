//! Render Settings ▸ AI upscale output: every rendered frame goes through the
//! installed footage processor's `Upscale` step before the Output Module (its own test binary:
//! the processor is process-wide).

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use effectcraft_color::Label;
use effectcraft_export::render_queue::*;
use effectcraft_export::{Job, JobOptions, Sink, export};
use effectcraft_keyframe::Value;
use effectcraft_project::{Comp, FrameProcess, ItemId, ItemKind, LayerSource, Project, Solid, build};
use effectcraft_render::ai::{FrameProcessor, set_processor};
use effectcraft_render::{Image, NoFootage};
use effectcraft_time::{FrameRate, Tick};

/// The tests share the process-wide processor: they take turns.
static TURN: Mutex<()> = Mutex::new(());

/// Nearest-neighbour by the chain's factor, with blue set to 0.5 so its frames can be told apart.
struct Fake {
    calls: AtomicUsize,
    chains: Mutex<Vec<Vec<FrameProcess>>>,
}

impl FrameProcessor for Fake {
    fn fingerprint(&self) -> u64 {
        1
    }
    fn process(&self, _frame: u64, chain: &[FrameProcess], img: &Image) -> Option<Image> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.chains.lock().unwrap().push(chain.to_vec());
        let k: u32 = chain.iter().map(|s| s.factor()).product();
        let mut out = Image::new(img.width * k, img.height * k);
        for y in 0..out.height {
            for x in 0..out.width {
                let p = img.data[((y / k) * img.width + x / k) as usize];
                out.data[(y * out.width + x) as usize] = [p[0], p[1], 0.5 * p[3], p[3]];
            }
        }
        Some(out)
    }
}

/// A 32×24 black comp with a red 8×8 block whose top-left corner is at (8, 8).
fn project() -> (Project, ItemId) {
    let mut p = Project::default();
    let mut comp = Comp::new(32, 24, FrameRate::new(24, 1), Tick::from_seconds_f64(1.0));
    comp.background = [0.0, 0.0, 0.0];
    let red = p.add_item("Block", Label::Red, None, ItemKind::Solid(Solid { color: [1.0, 0.0, 0.0], width: 8, height: 8, pixel_aspect: 1.0 }));
    let mut b = build::layer(&mut p, &comp, "Block", LayerSource::Solid { item: red }, (8, 8), None);
    b.props.prop_mut("transform/position").unwrap().value = Value::Vec3([12.0, 12.0, 0.0]);
    comp.layers.push(b);
    let cid = p.add_item("Comp", Label::Sandstone, None, ItemKind::Comp(comp.into()));
    (p, cid)
}

type Files = Arc<Mutex<Vec<(String, Vec<u8>)>>>;

fn run(p: &Project, cid: ItemId, s: &RenderSettings, om: &OutputModule, options: JobOptions) -> (effectcraft_export::Report, Files) {
    let files: Files = Default::default();
    let f = files.clone();
    let sink: Box<Sink> = Box::new(move |path: &str, data: Vec<u8>| f.lock().unwrap().push((path.to_string(), data)));
    let job = Job {
        project: p,
        footage: &NoFootage,
        expr: None,
        accel: None,
        comp: cid,
        settings: s,
        output: om,
        path: "/up/frame_[#####].png",
        sink: Some(&*sink),
        options,
        nested_switches: true,
    };
    (export(&job, &mut |_| true).expect("export"), files)
}

fn first_png(files: &Files) -> image::RgbaImage {
    let f = files.lock().unwrap();
    let png = f.iter().find(|(p, _)| p.ends_with(".png")).expect("a png");
    image::load_from_memory(&png.1).expect("png").to_rgba8()
}

fn settings(factor: u8) -> RenderSettings {
    RenderSettings {
        time_span: TimeSpan::Custom { start: Tick::ZERO, end: Tick::from_seconds_f64(2.0 / 24.0) },
        ai_upscale: Some(OutputUpscale { model: "compact".into(), factor }),
        ..Default::default()
    }
}

/// The frames go through the processor (one call per frame, the model and factor asked) at the
/// output size; Crop and Resize then work in output pixels; the sizes reported agree.
#[test]
fn ai_upscale_output_runs_every_frame_through_the_processor() {
    let _turn = TURN.lock().unwrap_or_else(|p| p.into_inner());
    let fake = Arc::new(Fake { calls: AtomicUsize::new(0), chains: Mutex::new(vec![]) });
    set_processor(Some(fake.clone()));
    let (p, cid) = project();
    let om = OutputModule::for_format(OutputFormat::PngSequence);
    let s = settings(2);
    assert_eq!(om.output_size(p.comp(cid).unwrap(), &s), (64, 48));
    let (r, files) = run(&p, cid, &s, &om, JobOptions::default());
    assert_eq!((r.width, r.height, r.frames), (64, 48, 2));
    assert_eq!(fake.calls.load(Ordering::SeqCst), 2);
    assert_eq!(fake.chains.lock().unwrap()[0], [FrameProcess::Upscale { model: "compact".into(), factor: 2 }]);
    let img = first_png(&files);
    assert_eq!(img.dimensions(), (64, 48));
    // The block now covers (16..32, 16..32), marked by the processor.
    assert_eq!(img.get_pixel(20, 20).0[..3], [255, 0, 128]);
    assert_eq!(img.get_pixel(14, 20).0[..3], [0, 0, 0]);
    // 4× with Resize to 64×48 (back to 2× the comp): the Output Module sees the 128×96 frame.
    let mut om4 = om.clone();
    om4.resize.enabled = true;
    om4.resize.width = 64;
    om4.resize.height = 48;
    om4.resize.lock_aspect = false;
    let (r, files) = run(&p, cid, &settings(4), &om4, JobOptions::default());
    assert_eq!((r.width, r.height), (64, 48));
    assert_eq!(first_png(&files).get_pixel(20, 20).0[2], 128);
    set_processor(None);
}

/// Without a processor (or when it fails) the frames are enlarged bicubically — the output keeps
/// its size — and the render log says so once.
#[test]
fn ai_upscale_output_without_a_processor_enlarges_and_notes_it() {
    let _turn = TURN.lock().unwrap_or_else(|p| p.into_inner());
    set_processor(None);
    let (p, cid) = project();
    let om = OutputModule::for_format(OutputFormat::PngSequence);
    let options = JobOptions { log: RenderLog::PlusSettings, ..JobOptions::default() };
    let (r, files) = run(&p, cid, &settings(2), &om, options);
    assert_eq!((r.width, r.height), (64, 48));
    let img = first_png(&files);
    assert_eq!(img.dimensions(), (64, 48));
    assert_eq!(img.get_pixel(24, 24).0[..3], [255, 0, 0], "enlarged, not marked");
    let f = files.lock().unwrap();
    let log = f.iter().find(|(p, _)| !p.ends_with(".png")).map(|(_, d)| String::from_utf8_lossy(d).to_string()).expect("a render log");
    assert_eq!(log.matches("AI upscale output: the model is not available").count(), 1, "{log}");
    assert!(log.contains("AI Upscale"), "the setting is in the log: {log}");
}

/// With Field Render each field's render is upscaled before the fields are
/// interleaved: output lines alternate between the two field times (upscaling the interleaved
/// frame gave each field line two output lines). The block moves 8 px between the fields.
#[test]
fn ai_upscale_output_with_field_render_upscales_each_field() {
    let _turn = TURN.lock().unwrap_or_else(|p| p.into_inner());
    let fake = Arc::new(Fake { calls: AtomicUsize::new(0), chains: Mutex::new(vec![]) });
    set_processor(Some(fake.clone()));
    let (mut p, cid) = project();
    let pos = p.comp_mut(cid).unwrap().layers[0].props.prop_mut("transform/position").unwrap();
    pos.keys = vec![
        effectcraft_keyframe::Keyframe::new(Tick::ZERO, Value::Vec3([4.0, 12.0, 0.0])),
        effectcraft_keyframe::Keyframe::new(Tick::from_seconds_f64(1.0 / 24.0), Value::Vec3([20.0, 12.0, 0.0])),
    ];
    let om = OutputModule::for_format(OutputFormat::PngSequence);
    let one = TimeSpan::Custom { start: Tick::ZERO, end: Tick::from_seconds_f64(1.0 / 24.0) };
    let s = RenderSettings { field_render: FieldRender::UpperFirst, time_span: one, ..settings(2) };
    let (r, files) = run(&p, cid, &s, &om, JobOptions::default());
    assert_eq!((r.width, r.height), (64, 48));
    let img = first_png(&files);
    // Upper field (even lines): the block at x 0..8 (comp) → 0..16; lower field: x 8..16 → 16..32.
    let red = |x: u32, y: u32| img.get_pixel(x, y).0[0] > 200;
    assert!(red(8, 20) && !red(24, 20), "an upper-field line shows the first time");
    assert!(red(24, 21) && !red(8, 21), "a lower-field line shows the second time");
    assert_eq!(fake.calls.load(Ordering::SeqCst), 2, "one call per field");
    set_processor(None);
}

/// Records the AI ticket each frame's processing ran under.
struct TicketSpy(Mutex<Vec<Option<Arc<effectcraft_render::ai::Ticket>>>>);

impl FrameProcessor for TicketSpy {
    fn fingerprint(&self) -> u64 {
        2
    }
    fn process(&self, _frame: u64, _chain: &[FrameProcess], _img: &Image) -> Option<Image> {
        self.0.lock().unwrap().push(effectcraft_render::ai::ticket());
        None
    }
}

/// Every frame of an export renders under the export's AI ticket on whichever
/// pool thread runs it: the caller's (the Render Queue's, linked to its Cancel), else one of
/// the export's own; never a viewer frame's or none.
#[test]
fn every_frame_renders_under_the_exports_ticket() {
    use effectcraft_render::ai::{RANK_UNTAGGED, RANK_VIEWER, Ticket, with_ticket};
    let _turn = TURN.lock().unwrap_or_else(|p| p.into_inner());
    let spy = Arc::new(TicketSpy(Mutex::new(vec![])));
    set_processor(Some(spy.clone()));
    let (p, cid) = project();
    let om = OutputModule::for_format(OutputFormat::PngSequence);
    let mut s = settings(2);
    s.time_span = TimeSpan::Custom { start: Tick::ZERO, end: Tick::from_seconds_f64(12.0 / 24.0) };
    let caller = Ticket::new(RANK_UNTAGGED);
    let _ = with_ticket(caller.clone(), || run(&p, cid, &s, &om, JobOptions::default()));
    let seen = std::mem::take(&mut *spy.0.lock().unwrap());
    assert_eq!(seen.len(), 12);
    assert!(seen.iter().all(|t| t.as_ref().is_some_and(|t| Arc::ptr_eq(t, &caller))), "the caller's ticket");
    // A caller without one (or with a viewer frame's): the export's own.
    let viewer = Ticket::new(RANK_VIEWER);
    let _ = with_ticket(viewer.clone(), || run(&p, cid, &s, &om, JobOptions::default()));
    let seen = std::mem::take(&mut *spy.0.lock().unwrap());
    let own = seen.first().cloned().flatten().expect("a ticket");
    assert!(own.is_export() && !Arc::ptr_eq(&own, &viewer));
    assert!(seen.iter().all(|t| t.as_ref().is_some_and(|t| Arc::ptr_eq(t, &own))));
    // Nor a one-off render's (`Ticket::local`), whose failures stop no
    // export: an export started inside one still stops on its own failed AI steps.
    let local = Ticket::local();
    let _ = with_ticket(local.clone(), || run(&p, cid, &s, &om, JobOptions::default()));
    let seen = std::mem::take(&mut *spy.0.lock().unwrap());
    let own = seen.first().cloned().flatten().expect("a ticket");
    assert!(own.is_export() && !own.is_local() && !Arc::ptr_eq(&own, &local));
    assert!(seen.iter().all(|t| t.as_ref().is_some_and(|t| Arc::ptr_eq(t, &own))));
    set_processor(None);
}
