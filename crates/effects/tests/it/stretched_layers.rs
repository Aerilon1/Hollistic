//! A layer at Stretch ≠ 100 % reads other layers at the comp time it means.
//!
//! Effects turn a layer time into a comp time through `EffectHost::comp_time_of` (the running
//! layer's own timing, `Layer::comp_time`); before it they used `env.comp_time - ctx.time + t`,
//! right only at 100 %. A mock host with `start` and `stretch` records the comp times the
//! effects ask other layers for.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::sync::Mutex;

use effectcraft_effects::{Buf, EffectCtx, EffectEnv, EffectHost, LayerPixels, Params, default_value, find, timewarp_plan};
use effectcraft_keyframe::Value;
use effectcraft_raster::Image;

const W: u32 = 32;
const H: u32 = 24;
const FPS: f64 = 24.0;
const OTHER: u64 = 5;

/// The layer starts at `start` (comp seconds) and plays at `100 / stretch` speed; `report`
/// says whether the host knows (`comp_time_of`) or leaves the effects their old formula.
struct Host {
    start: f64,
    stretch: f64,
    report: bool,
    asked: Mutex<Vec<f64>>,
    selves: Mutex<Vec<f64>>,
}

impl Host {
    fn new(stretch_percent: f64, report: bool) -> Host {
        Host { start: 1.0, stretch: stretch_percent / 100.0, report, asked: Mutex::new(vec![]), selves: Mutex::new(vec![]) }
    }
    /// The comp time of layer time `t` on the running layer.
    fn comp(&self, t: f64) -> f64 {
        self.start + t * self.stretch
    }
    fn asked(&self) -> Vec<f64> {
        self.asked.lock().unwrap().clone()
    }
}

fn grey(v: f32) -> Buf {
    Buf { img: Image::filled(W, H, [v, v, v, 1.0]), offset: [0.0; 2], scale: 1.0, draw_scale: 1.0 }
}

impl EffectHost for Host {
    fn layer(&self, _: u64, _: bool) -> Option<LayerPixels> {
        Some(LayerPixels { buf: grey(0.5), size: [W as f64, H as f64] })
    }
    fn layer_at(&self, _: u64, comp_time: f64, _: bool) -> Option<LayerPixels> {
        self.asked.lock().unwrap().push(comp_time);
        Some(LayerPixels { buf: grey(0.5), size: [W as f64, H as f64] })
    }
    fn self_at(&self, t: f64, _: usize) -> Option<Buf> {
        self.selves.lock().unwrap().push(t);
        Some(grey(0.25))
    }
    fn audio(&self, _: u64, _: f64, _: usize, _: u32) -> Option<Vec<f32>> {
        None
    }
    fn comp_time_of(&self, layer_time: f64) -> Option<f64> {
        self.report.then(|| self.comp(layer_time))
    }
}

fn params(id: &str, vals: &[(&str, Value)]) -> Params {
    let spec = find(id).unwrap_or_else(|| panic!("no effect {id}"));
    let size = [W as f64, H as f64];
    let mut p = Params { values: spec.params.iter().map(|ps| (ps.id.to_string(), default_value(ps, size))).collect() };
    for (k, v) in vals {
        assert!(p.values.contains_key(*k), "{id}: no param {k}");
        p.values.insert(k.to_string(), v.clone());
    }
    p
}

/// The effect's context at layer time `lt` on `host`'s layer.
fn at<'a>(p: &'a Params, lt: f64, host: &'a Host) -> EffectCtx<'a> {
    let env = EffectEnv { host: Some(host), frame_rate: FPS, comp_time: host.comp(lt), ..Default::default() };
    EffectCtx { params: p, time: lt, layer_size: [W as f64, H as f64], seed: 3, adjustment: false, env }
}

fn near(got: &[f64], want: &[f64]) {
    assert_eq!(got.len(), want.len(), "{got:?} vs {want:?}");
    for (g, w) in got.iter().zip(want) {
        assert!((g - w).abs() < 1e-5, "{got:?} vs {want:?}");
    }
}

const STRETCHES: [f64; 3] = [200.0, 50.0, 100.0];

/// The second layer is fetched at the comp times of the layer times the effect's own frames
/// are taken at (sorted, de-duplicated).
fn asked_vs_frames(host: &Host, comp_of: impl Fn(f64) -> f64) -> (Vec<f64>, Vec<f64>) {
    let mut frames: Vec<f64> = host.selves.lock().unwrap().iter().map(|&t| comp_of(t)).collect();
    let mut asked = host.asked();
    frames.sort_by(f64::total_cmp);
    asked.sort_by(f64::total_cmp);
    asked.dedup_by(|a, b| (*a - *b).abs() < 1e-9);
    frames.dedup_by(|a, b| (*a - *b).abs() < 1e-9);
    (asked, frames)
}

#[test]
fn a_time_effects_second_layer_is_read_at_the_comp_times_of_the_frames_it_shows() {
    for stretch in STRETCHES {
        let host = Host::new(stretch, true);
        let p = params("ec.time.timewarp", &[("method", Value::Enum(0)), ("matteLayer", Value::Layer(Some(OTHER)))]);
        timewarp_plan(&at(&p, 0.75, &host)).expect("a plan");
        let (asked, frames) = asked_vs_frames(&host, |t| host.comp(t));
        near(&asked, &frames);
    }
}

#[test]
fn a_host_that_does_not_report_keeps_the_old_formula_in_a_time_effect() {
    let host = Host::new(200.0, false);
    let p = params("ec.time.timewarp", &[("method", Value::Enum(0)), ("matteLayer", Value::Layer(Some(OTHER)))]);
    let lt = 0.75;
    let ctx = at(&p, lt, &host);
    timewarp_plan(&ctx).expect("a plan");
    let (asked, frames) = asked_vs_frames(&host, |t| t + ctx.env.comp_time - lt);
    near(&asked, &frames);
}
