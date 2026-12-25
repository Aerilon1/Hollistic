use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use effectcraft_audio::Fault;
use effectcraft_audio::measure::{CANCELLED, SpanRequest, analysis_rate, analysis_span, measure_in, sample_start, toast};
use effectcraft_effects::loudness::{LoudnessMeter, Snapshot};
use effectcraft_project::build::{self, Ids};
use effectcraft_project::{Comp, Footage, FootageKind, ItemId, ItemKind, LayerSource, Project};
use effectcraft_render::audio::{AudioChunks, mix_comp_cached};
use effectcraft_render::{FootageSource, Image};
use effectcraft_time::{FrameRate, Tick};

fn comp() -> Comp {
    let mut c = Comp::new(64, 36, FrameRate::FPS_30, Tick::from_seconds_f64(10.0));
    c.work_area = (Tick::from_seconds_f64(2.0), Tick::from_seconds_f64(5.0));
    c
}

fn req(span: Option<&str>, bounds_given: bool, start: Option<f64>, end: Option<f64>) -> SpanRequest<'_> {
    SpanRequest { span, bounds_given, start, end }
}

#[test]
fn the_span_defaults_to_the_work_area_or_custom_when_bounds_are_given() {
    let c = comp();
    let secs = Tick::from_seconds_f64;
    assert_eq!(analysis_span(&c, &req(None, false, None, None)), Ok((secs(2.0), secs(5.0))));
    assert_eq!(analysis_span(&c, &req(Some("comp"), false, None, None)), Ok((Tick::ZERO, secs(10.0))));
    assert_eq!(analysis_span(&c, &req(None, true, Some(1.0), None)), Ok((secs(1.0), secs(10.0))), "a missing end is the comp's end");
    // `start: null` still counts as given (custom), and then means the comp's start.
    assert_eq!(analysis_span(&c, &req(None, true, None, None)), Ok((Tick::ZERO, secs(10.0))));
    assert_eq!(analysis_span(&c, &req(Some("custom"), true, Some(-3.0), Some(99.0))), Ok((Tick::ZERO, secs(10.0))), "clamped to the comp");
}

#[test]
fn a_bad_or_empty_span_is_refused() {
    let c = comp();
    assert_eq!(analysis_span(&c, &req(Some("nonsense"), false, None, None)), Err(Fault::bad("span: workArea|comp|custom, not `nonsense`")));
    assert_eq!(analysis_span(&c, &req(None, true, Some(3.0), Some(2.0))), Err(Fault::bad("the span to measure is empty")));
}

#[test]
fn the_rate_is_rounded_and_clamped() {
    assert_eq!(analysis_rate(None), 48_000);
    assert_eq!(analysis_rate(Some(1.0)), 8_000);
    assert_eq!(analysis_rate(Some(44_100.4)), 44_100);
    assert_eq!(analysis_rate(Some(1e9)), 192_000);
}

#[test]
fn a_sample_start_names_its_own_sample_on_the_tick_grid() {
    for rate in [8_000u32, 44_100, 48_000, 96_000, 192_000] {
        for i in [0i64, 1, 7, 12_345, 1_000_003] {
            assert_eq!(sample_start(i, rate).to_units_floor(i64::from(rate)), i, "{i} at {rate}");
        }
    }
}

#[test]
fn the_toast_reads_silent_when_nothing_was_measured() {
    assert_eq!(toast(&Snapshot::default()), "Loudness: silent, range -, true peak -");
    let s = Snapshot { integrated: Some(-23.04), lra: Some(5.0), true_peak: Some(-1.26), ..Default::default() };
    assert_eq!(toast(&s), "Loudness: -23.0 LUFS, range 5.0 LU, true peak -1.3 dBTP");
    assert_eq!(CANCELLED, "cancelled");
}

/// A 220 Hz tone with a slow swell, counting the sample frames read.
struct Counted(AtomicU64);
impl FootageSource for Counted {
    fn frame(&self, _: ItemId, _: &Footage, _: Tick) -> Option<Arc<Image>> {
        None
    }
    fn audio(&self, _: ItemId, _: &Footage, start: Tick, frames: usize, rate: u32) -> Option<Vec<f32>> {
        self.0.fetch_add(frames as u64, Ordering::Relaxed);
        let first = start.to_units_floor(i64::from(rate));
        Some(
            (0..frames as i64)
                .flat_map(|k| {
                    let t = (first + k) as f64 / f64::from(rate);
                    let v = (0.5 + 0.4 * (t * 0.7).sin()) * (std::f64::consts::TAU * 220.0 * t).sin();
                    [v as f32; 2]
                })
                .collect(),
        )
    }
}

/// A 20 s comp with one audio layer carrying a default Compressor (8.2 s of Auto
/// Release pre-roll).
fn compressed() -> (Project, ItemId) {
    let mut p = Project::default();
    let f = Footage {
        path: "measure-9120.wav".into(),
        kind: FootageKind::Audio,
        frame_rate: FrameRate::new(25, 1),
        duration: Tick::from_seconds_f64(20.0),
        has_audio: true,
        loop_count: 1,
        pixel_aspect: 1.0,
        ..Default::default()
    };
    let fid = p.add_item("a", effectcraft_color::Label::SeaFoam, None, ItemKind::Footage(f));
    let mut comp = Comp::new(64, 36, FrameRate::new(25, 1), Tick::from_seconds_f64(20.0));
    let mut a = build::layer(&mut p, &comp, "a", LayerSource::Footage { item: fid }, (0, 0), None);
    let spec = effectcraft_effects::find("ec.audio.compressor").expect("Compressor");
    let mut next = p.next_id;
    let g = effectcraft_effects::instantiate(spec, &mut Ids(&mut next), spec.name, [64.0, 36.0]);
    p.next_id = next;
    a.props.sub_mut("effects").expect("effects").children.push(g.into());
    comp.layers = vec![a].into();
    let cid = p.add_item("C", effectcraft_color::Label::Sandstone, None, ItemKind::Comp(comp.into()));
    (p, cid)
}

#[test]
fn a_measurement_pre_rolls_once_per_chunk_and_hears_what_the_export_writes() {
    // Measured in 1 s blocks with the uncached mix, every
    // block re-ran the Compressor's 8.2 s pre-roll (about 9.2 s of source read per second).
    let (p, cid) = compressed();
    let (start, end, rate) = (Tick::from_seconds_f64(2.0), Tick::from_seconds_f64(14.0), 48_000u32);
    let src = Counted(AtomicU64::new(0));
    let chunks = AudioChunks::for_export();
    let m = measure_in(&p, &src, None, cid, start, end, rate, false, &|_, _| true, &chunks).expect("measured");
    let span = 12 * u64::from(rate);
    let read = src.0.load(Ordering::Relaxed);
    let stats = chunks.stats();
    assert_eq!(stats.per_block, 0, "the Compressor's chain is cached: {stats:?}");
    assert!(stats.misses <= 5 && stats.hits > 0, "each chunk is built once (12 s in chunks of at least 4 s): {stats:?}");
    assert!(read < 6 * span, "one pre-roll per chunk: {:.1} s of source read for 12 s measured", read as f64 / f64::from(rate));
    // The export normaliser's pass 1: the job's fresh export chunk cache, 1 s blocks by sample index.
    let mut pass1 = LoudnessMeter::new(rate, 2, false).expect("meter");
    let export = AudioChunks::for_export();
    let (mut at, last) = (start.to_units_floor(i64::from(rate)), end.to_units_floor(i64::from(rate)));
    while at < last {
        let k = (last - at).min(i64::from(rate));
        pass1.push(&mix_comp_cached(&p, &src, None, cid, sample_start(at, rate), k as usize, rate, &export));
        at += k;
    }
    let want = pass1.snapshot();
    assert!(m.snapshot.integrated.is_some(), "{:?}", m.snapshot);
    assert_eq!(m.snapshot.integrated, want.integrated, "the integrated loudness is the export's pass 1");
    assert_eq!(m.snapshot.true_peak, want.true_peak);
}
