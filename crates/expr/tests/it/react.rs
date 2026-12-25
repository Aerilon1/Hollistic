//! React to: the canonical expression, the
//! runtime's ops 900 / 901, the sources, the shaping and the frame cache.

use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use effectcraft_effects::audio_feat;
use effectcraft_effects::signal;
use effectcraft_expr::Expressions;
use effectcraft_keyframe::Value;
use effectcraft_project::build::{self, Ids};
use effectcraft_project::{Comp, Expression, Footage, FootageKind, ItemId, ItemKind, Layer, LayerId, LayerSource, Project, Solid};
use effectcraft_render::react::{self, AudioFeature, AudioSrc, LumaSrc, MapMode, PropSrc, Range, ReactSpec, SigMode, SignalSpec, SmoothSpec, Source};
use effectcraft_render::{EvalCtx, ExprHost, FootageSource, Image};
use effectcraft_time::{FrameRate, Tick};

/// The audio tests share the process-wide feature cache and its analysis counter.
static AUDIO: Mutex<()> = Mutex::new(());
fn audio_turn() -> MutexGuard<'static, ()> {
    AUDIO.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Footage whose sound is `wave(source seconds)` on both channels.
struct Synth(fn(f64) -> f32);
impl FootageSource for Synth {
    fn frame(&self, _: ItemId, _: &Footage, _: Tick) -> Option<Arc<Image>> {
        None
    }
    fn audio(&self, _: ItemId, _: &Footage, start: Tick, frames: usize, rate: u32) -> Option<Vec<f32>> {
        let first = start.to_units_floor(i64::from(rate));
        Some((0..frames as i64).flat_map(|i| [(self.0)((first + i) as f64 / f64::from(rate)); 2]).collect())
    }
}

fn sine(f: f64, t: f64) -> f32 {
    (2.0 * std::f64::consts::PI * f * t).sin() as f32
}
/// A full-scale 440 Hz sine from 1 s to 2 s, silence around it.
fn burst(t: f64) -> f32 {
    if (1.0..2.0).contains(&t) { sine(440.0, t) } else { 0.0 }
}

struct Fixture {
    p: Project,
    cid: ItemId,
    /// The reacting solid and the audio footage layer.
    solid: LayerId,
    music: LayerId,
    precomp: LayerId,
}

/// A comp with a 10-minute audio footage layer "Music" at `path`, a precomp layer "Pre" and a red
/// solid "S" whose `prop` (default Opacity, static 0) carries `expr`.
fn fixture(path: &str, expr: Option<&str>) -> Fixture {
    let mut p = Project::default();
    let len = Tick::from_seconds_f64(600.0);
    let comp = Comp::new(64, 64, FrameRate::new(30, 1), len);
    let footage = Footage {
        path: path.into(),
        kind: FootageKind::Audio,
        frame_rate: FrameRate::new(30, 1),
        duration: len,
        has_audio: true,
        loop_count: 1,
        pixel_aspect: 1.0,
        ..Default::default()
    };
    let fid = p.add_item("music", effectcraft_color::Label::SeaFoam, None, ItemKind::Footage(footage));
    let music = build::layer(&mut p, &comp, "Music", LayerSource::Footage { item: fid }, (64, 64), None);
    let inner = p.add_item("inner", effectcraft_color::Label::Red, None, ItemKind::Comp(Comp::new(64, 64, FrameRate::new(30, 1), len).into()));
    let pre = build::layer(&mut p, &comp, "Pre", LayerSource::Comp { item: inner }, (64, 64), None);
    let sid =
        p.add_item("red", effectcraft_color::Label::Red, None, ItemKind::Solid(Solid { color: [1.0, 0.0, 0.0], width: 64, height: 64, pixel_aspect: 1.0 }));
    let mut s = build::layer(&mut p, &comp, "S", LayerSource::Solid { item: sid }, (64, 64), None);
    let spec = effectcraft_effects::find("ec.generate.fill").expect("fill");
    let mut next = p.next_id;
    let fill = effectcraft_effects::instantiate(spec, &mut Ids(&mut next), spec.name, [64.0, 64.0]);
    p.next_id = next;
    s.props.sub_mut("effects").expect("effects").children.push(fill.into());
    let op = s.props.prop_mut("transform/opacity").expect("opacity");
    op.value = Value::Scalar(0.0);
    op.expr = expr.map(|t| Expression { text: t.into(), enabled: true });
    let ids = (s.id, music.id, pre.id);
    let mut comp = comp;
    comp.layers = vec![s, music, pre].into();
    let cid = p.add_item("C", effectcraft_color::Label::Sandstone, None, ItemKind::Comp(comp.into()));
    Fixture { p, cid, solid: ids.0, music: ids.1, precomp: ids.2 }
}

fn audio_spec(feature: AudioFeature, band: Option<[f64; 2]>, amount: f64) -> ReactSpec {
    ReactSpec {
        src: Source::Audio(AudioSrc { layer: "Music".into(), feature, band }),
        amount: react::Amount::One(amount),
        range: None,
        smooth: None,
        invert: false,
        map: MapMode::Add,
    }
}

impl Fixture {
    fn layer(&self) -> &Layer {
        self.p.comp(self.cid).and_then(|c| c.layer(self.solid)).expect("solid")
    }
    fn set_expr(&mut self, path: &str, text: &str) {
        let c = self.p.comp_mut(self.cid).expect("comp");
        let pr = c.layers.iter_mut().find(|l| l.id == self.solid).and_then(|l| l.props.prop_mut(path)).expect("prop");
        pr.expr = Some(Expression { text: text.into(), enabled: true });
    }
    /// The property at `path` of the solid, evaluated at comp time `t` (errors reported).
    fn eval_at(&self, path: &str, t: f64, footage: Option<&dyn FootageSource>) -> Value {
        let comp = self.p.comp(self.cid).expect("comp");
        let l = self.layer();
        let pr = l.props.prop(path).expect("prop");
        let ctx = EvalCtx { expr: Some(&Expressions), footage, ..EvalCtx::new(&self.p, self.cid, comp, Tick::from_seconds_f64(t)) };
        let value = pr.value_at(l.layer_time(ctx.time));
        Expressions.eval(&ctx, l, pr, &value).unwrap_or_else(|e| panic!("{path} at {t}: {e}"))
    }
    fn opacity(&self, t: f64, footage: &dyn FootageSource) -> f64 {
        self.eval_at("transform/opacity", t, Some(footage)).as_f64()
    }
}

/// The uid path of the Fill effect's colour on the solid.
fn colour_path(f: &Fixture) -> String {
    let mut colour = None;
    f.layer().props.walk("", &mut |path, p| {
        if colour.is_none() && matches!(p.value, Value::Color(_)) {
            colour = Some(path.to_string());
        }
    });
    colour.expect("Fill has a colour")
}

fn every_source() -> Vec<ReactSpec> {
    let mut band = audio_spec(AudioFeature::Band, Some([60.0, 250.0]), 40.0);
    band.smooth = Some(SmoothSpec { attack: 0.01, release: 0.25 });
    band.range = Some(Range { input: [0.2, 0.8], out: [0.0, 1.0] });
    let luma = ReactSpec {
        src: Source::Luma(LumaSrc { layer: "S".into(), rect: Some([0.0, 0.0, 32.0, 16.0]) }),
        invert: true,
        ..audio_spec(AudioFeature::Level, None, 1.0)
    };
    let prop = ReactSpec {
        src: Source::Prop(PropSrc { layer: Some("Music".into()), path: "transform/rotation".into() }),
        amount: react::Amount::Per(vec![1.0, 0.5]),
        map: MapMode::Multiply,
        ..audio_spec(AudioFeature::Level, None, 1.0)
    };
    let sig = ReactSpec {
        src: Source::Signal(SignalSpec { mode: SigMode::Burst, frequency: 3.0, seed: 7.0, ..SignalSpec::default() }),
        map: MapMode::Replace,
        ..audio_spec(AudioFeature::Level, None, -12.5)
    };
    vec![band, audio_spec(AudioFeature::Onset, None, 1.0), luma, prop, sig]
}

#[test]
fn react_parse_and_write_round_trip_for_every_source() {
    for spec in every_source() {
        let text = react::write(&spec);
        assert!(text.starts_with("// react\nreact(value, {"), "{text}");
        assert_eq!(react::parse(&text).as_ref(), Some(&spec), "{text}");
        // Whitespace doesn't matter; a trailing semicolon is fine.
        let spaced = text.replace("react(value, ", "  react ( value ,\n  ").replace("\n", "\r\n") + " ;\n";
        assert_eq!(react::parse(&spaced).as_ref(), Some(&spec), "{spaced}");
        assert!(react::looks_like(&text));
    }
    let text = react::write(&every_source()[0]);
    for edited in [
        format!("{text} + 5"),
        format!("{text};\nvalue"),
        format!("var x = 1;\n{text}"),
        text.replace("// react\n", ""),
        text.replace("value,", "value * 2,"),
        text.replace("\"amount\"", "\"amount\":1,\"extra\""),
    ] {
        assert_eq!(react::parse(&edited), None, "a custom expression: {edited}");
    }
}

#[test]
fn react_signal_evaluates_in_a_fresh_runtime_and_equals_sig() {
    // A thread of its own: its runtime is created for this evaluation.
    std::thread::spawn(|| {
        let spec = ReactSpec {
            src: Source::Signal(SignalSpec { mode: SigMode::Sine, frequency: 1.5, seed: 3.0, ..SignalSpec::default() }),
            ..audio_spec(AudioFeature::Level, None, 80.0)
        };
        let f = fixture("react-signal.wav", Some(&react::write(&spec)));
        let Source::Signal(s) = &spec.src else { unreachable!() };
        for t in [0.0, 0.1, 0.37, 1.0, 2.25] {
            let want = 80.0 * f64::from(signal::sig(s.seed(), t, &s.params()));
            let got = f.opacity(t, &Synth(burst));
            assert!((got - want).abs() < 1e-9, "t {t}: {got} vs {want}");
        }
    })
    .join()
    .expect("thread");
}

#[test]
fn react_ops_900_and_901_with_bad_arguments_give_the_static_value() {
    let mut f = fixture("react-bad.wav", None);
    let src = Synth(burst);
    for text in [
        "// react\nreact(value, {src: \"signal\"})",
        "react(value, null)",
        "react(value, 5)",
        "react(value, {src: {audio: {layer: \"Nope\", feature: \"level\"}}, amount: 3})",
        "__h(901, \"not json\", 1, value)",
        "__h(901, '{\"src\":{\"signal\":{}}}', \"x\", value)",
        "__h(900, 0, 0, \"nonsense\", 0) === null ? value : 99",
    ] {
        f.set_expr("transform/opacity", text);
        assert_eq!(f.opacity(1.5, &src), 0.0, "{text}");
    }
}

#[test]
fn react_canonical_text_survives_the_array_maths_rewrite() {
    let spec = audio_spec(AudioFeature::Peak, None, 40.0);
    let text = react::write(&spec);
    // The rewrite blanks the `// react` comment and leaves the call alone.
    assert_eq!(effectcraft_expr::rewrite::rewrite(&text).lines().nth(1), text.lines().nth(1), "no operator in the canonical text");
    // Negative numbers become `__neg(…)` calls, which evaluate to the same spec.
    let neg = ReactSpec { range: Some(Range { input: [-1.0, 1.0], out: [-50.0, 50.0] }), ..every_source()[4].clone() };
    let f = fixture("react-rewrite.wav", Some(&react::write(&neg)));
    let Source::Signal(s) = &neg.src else { unreachable!() };
    let t = 0.4;
    let raw = f64::from(signal::sig(s.seed(), t, &s.params()));
    let want = react::shape(&neg, &[raw], &[0.0])[0];
    assert!((f.opacity(t, &Synth(burst)) - want).abs() < 1e-9);
}

#[test]
fn react_a_sine_burst_drives_the_value_from_0_to_the_amount() {
    let _turn = audio_turn();
    let f = fixture("react-burst.wav", Some(&react::write(&audio_spec(AudioFeature::Level, None, 50.0))));
    let src = Synth(burst);
    assert!(f.opacity(0.5, &src).abs() < 1e-6, "silence: {}", f.opacity(0.5, &src));
    for t in [1.2, 1.5, 1.8] {
        let v = f.opacity(t, &src);
        assert!((v - 50.0).abs() <= 1.0, "inside the burst at {t}: {v} (50 ± 2 %)");
    }
    assert!(f.opacity(2.5, &src).abs() < 1e-6);
}

#[test]
fn react_the_100_hz_band_follows_a_100_hz_tone_and_not_5_khz() {
    let _turn = audio_turn();
    let spec = react::write(&audio_spec(AudioFeature::Band, Some([80.0, 125.0]), 100.0));
    let low = fixture("react-100hz.wav", Some(&spec)).opacity(3.0, &Synth(|t| sine(100.0, t)));
    let high = fixture("react-5khz.wav", Some(&spec)).opacity(3.0, &Synth(|t| sine(5000.0, t)));
    assert!(low > 80.0, "100 Hz tone in the 100 Hz band: {low}");
    assert!(high < 5.0, "5 kHz tone in the 100 Hz band: {high}");
}

#[test]
fn react_a_precomp_audio_source_is_static_with_the_footage_only_reason() {
    let spec = ReactSpec {
        src: Source::Audio(AudioSrc { layer: "Pre".into(), feature: AudioFeature::Level, band: None }),
        ..audio_spec(AudioFeature::Level, None, 50.0)
    };
    let f = fixture("react-precomp.wav", Some(&react::write(&spec)));
    assert!(f.p.comp(f.cid).and_then(|c| c.layer(f.precomp)).is_some());
    let src = Synth(burst);
    assert_eq!(f.opacity(1.5, &src), 0.0);
    let comp = f.p.comp(f.cid).expect("comp");
    let ctx = EvalCtx { footage: Some(&src), ..EvalCtx::new(&f.p, f.cid, comp, Tick::from_seconds_f64(1.5)) };
    assert_eq!(react::why_static(&ctx, f.layer(), &spec).as_deref(), Some(react::FOOTAGE_ONLY));
    // A footage layer with sound has no reason.
    assert_eq!(react::why_static(&ctx, f.layer(), &audio_spec(AudioFeature::Level, None, 1.0)), None);
}

#[test]
fn react_frames_in_random_order_equal_frames_in_order() {
    let _turn = audio_turn();
    let mut spec = audio_spec(AudioFeature::Peak, None, 100.0);
    spec.smooth = Some(SmoothSpec { attack: 0.0, release: 0.25 });
    let f = fixture("react-order.wav", Some(&react::write(&spec)));
    let src = Synth(|t| if (t * 2.0).fract() < 0.2 { sine(220.0, t) } else { 0.0 });
    let times: Vec<f64> = (0..300).map(|i| f64::from(i) / 30.0).collect();
    let mut order: Vec<usize> = (0..300).collect();
    let mut x = 0x9e37_79b9_u64;
    for i in (1..order.len()).rev() {
        x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        order.swap(i, (x >> 33) as usize % (i + 1));
    }
    let mut shuffled = vec![0.0; 300];
    for &i in &order {
        shuffled[i] = f.opacity(times[i], &src);
    }
    let in_order: Vec<f64> = times.iter().map(|&t| f.opacity(t, &src)).collect();
    assert_eq!(shuffled, in_order);
    // The release holds the value up after each pulse (0.1 s after a 0.1 s pulse: e^-0.4 ≈ 0.67).
    let after = f.opacity(0.2, &src);
    assert!(after > 50.0 && after < 85.0, "release tail: {after}");
}

#[test]
fn react_multiply_with_amount_0_leaves_the_value_and_colours_take_per_channel_amounts() {
    let _turn = audio_turn();
    let mut f = fixture("react-colour.wav", None);
    let mut spec = audio_spec(AudioFeature::Level, None, 0.0);
    spec.map = MapMode::Multiply;
    let path = colour_path(&f);
    let static_colour = f.layer().props.prop(&path).expect("colour").value.clone();
    // Scale: static 100 %.
    f.set_expr("transform/scale", &react::write(&spec));
    let src = Synth(burst);
    let scale = f.eval_at("transform/scale", 1.5, Some(&src)).components();
    assert_eq!(&scale[..2], &[100.0, 100.0]);
    // Colour: + [0, 0.5, 1, 0] × level.
    let per = ReactSpec { amount: react::Amount::Per(vec![0.0, 0.5, 1.0, 0.0]), ..audio_spec(AudioFeature::Level, None, 0.0) };
    f.set_expr(&path, &react::write(&per));
    let quiet = f.eval_at(&path, 0.5, Some(&src)).components();
    assert_eq!(quiet, static_colour.components(), "silence leaves the colour");
    let loud = f.eval_at(&path, 1.5, Some(&src)).components();
    let base = static_colour.components();
    assert!((loud[0] - base[0]).abs() < 1e-9, "red keeps its value");
    assert!((loud[1] - base[1] - 0.5).abs() < 0.02, "green + 0.5: {loud:?}");
    assert!((loud[2] - base[2] - 1.0).abs() < 0.02, "blue + 1: {loud:?}");
    assert!((loud[3] - base[3]).abs() < 1e-9, "alpha keeps its value");
}

#[test]
fn react_without_footage_reads_only_what_a_render_analysed() {
    let _turn = audio_turn();
    let f = fixture("react-panel.wav", Some(&react::write(&audio_spec(AudioFeature::Level, None, 50.0))));
    let panel = || f.eval_at("transform/opacity", 1.5, None).as_f64();
    let before = audio_feat::cache().analyses();
    assert_eq!(panel(), 0.0, "nothing analysed: the static value");
    assert!((f.opacity(1.5, &Synth(burst)) - 50.0).abs() <= 1.0, "a render analyses");
    assert!((panel() - 50.0).abs() <= 1.0, "the panel now reads the cached chunk: {}", panel());
    // The panel's failed lookups analysed nothing (only the render's chunk counts, plus the panel's
    // attempts that found no samples).
    assert!(audio_feat::cache().analyses() - before <= 3);
}

#[test]
fn react_an_unanalysed_long_file_reacts_within_the_step_budget() {
    let _turn = audio_turn();
    // 10 minutes of sound; the first evaluation in the middle analyses only the chunks around it
    // (outside the script's counted steps), never the whole file, and never times out.
    let f = fixture(
        "react-long.wav",
        Some(&react::write(&ReactSpec { smooth: Some(SmoothSpec { attack: 0.1, release: 0.2 }), ..audio_spec(AudioFeature::Level, None, 50.0) })),
    );
    let before = audio_feat::cache().analyses();
    let started = std::time::Instant::now();
    let v = f.opacity(300.0, &Synth(|t| sine(330.0, t)));
    assert!((v - 50.0).abs() <= 1.5, "{v}");
    let chunks = audio_feat::cache().analyses() - before;
    assert!(chunks <= 2, "{chunks} chunks analysed for one lookup");
    assert!(started.elapsed() < effectcraft_expr::MAX_TIME / 4, "{:?}", started.elapsed());
}

#[test]
fn react_layer_key_differs_when_the_audio_level_differs() {
    let _turn = audio_turn();
    // An effect parameter: the key covers the processed buffer (source → masks → effects).
    let text = react::write(&ReactSpec { amount: react::Amount::Per(vec![0.0, 1.0, 0.0, 0.0]), ..audio_spec(AudioFeature::Level, None, 0.0) });
    let mut loud = fixture("react-key-loud.wav", None);
    let mut quiet = fixture("react-key-quiet.wav", None);
    let path = colour_path(&loud);
    loud.set_expr(&path, &text);
    quiet.set_expr(&path, &text);
    let key = |f: &Fixture, src: &dyn FootageSource| {
        let comp = f.p.comp(f.cid).expect("comp");
        let ctx = EvalCtx { expr: Some(&Expressions), footage: Some(src), ..EvalCtx::new(&f.p, f.cid, comp, Tick::from_seconds_f64(1.5)) };
        effectcraft_render::cache::layer_key(&ctx, f.layer(), 1.0, false, false).expect("cacheable")
    };
    let a = key(&loud, &Synth(burst));
    let b = key(&quiet, &Synth(|_| 0.0));
    assert_ne!(a, b, "the reacting layer re-keys when the sound differs");
    assert_eq!(a, key(&loud, &Synth(burst)), "and keeps its key for the same sound");
    let _ = loud.music;
}

/// The Property source: another property's value (own layer or a named
/// one), and a property that reacts to itself reads its static value (the cycle check), never a
/// hang or an error.
#[test]
fn react_a_property_source_follows_the_property_and_a_self_reference_reads_the_static_value() {
    let mut f = fixture("react-prop.wav", None);
    let src = Synth(burst);
    let spec = |layer: Option<&str>, path: &str, amount: f64| ReactSpec {
        src: Source::Prop(PropSrc { layer: layer.map(str::to_string), path: path.into() }),
        ..audio_spec(AudioFeature::Level, None, amount)
    };
    {
        let c = f.p.comp_mut(f.cid).expect("comp");
        for l in c.layers.iter_mut() {
            let rot = l.props.prop_mut("transform/rotation").expect("rotation");
            rot.value = Value::Scalar(if l.name == "S" { 15.0 } else { 40.0 });
            if l.name == "S" {
                l.props.prop_mut("transform/opacity").expect("opacity").value = Value::Scalar(10.0);
            }
        }
    }
    f.set_expr("transform/opacity", &react::write(&spec(None, "transform/rotation", 2.0)));
    assert!((f.opacity(1.0, &src) - 40.0).abs() < 1e-9, "10 + 2 × 15: {}", f.opacity(1.0, &src));
    f.set_expr("transform/opacity", &react::write(&spec(Some("Music"), "transform/rotation", 0.5)));
    assert!((f.opacity(1.0, &src) - 30.0).abs() < 1e-9, "10 + 0.5 × 40: {}", f.opacity(1.0, &src));
    f.set_expr("transform/opacity", &react::write(&spec(None, "transform/opacity", 1.0)));
    assert!((f.opacity(1.0, &src) - 20.0).abs() < 1e-9, "10 + its static 10: {}", f.opacity(1.0, &src));
}

/// The Brightness source equals Rec. 709 luma × alpha of `sampleImage` over
/// the same rect (after the layer's effects).
#[test]
fn react_a_brightness_source_equals_the_sampled_luma() {
    let mut f = fixture("react-luma.wav", None);
    let src = Synth(burst);
    let spec =
        ReactSpec { src: Source::Luma(LumaSrc { layer: "S".into(), rect: Some([0.0, 0.0, 32.0, 16.0]) }), ..audio_spec(AudioFeature::Level, None, 100.0) };
    f.set_expr("transform/opacity", &react::write(&spec));
    f.set_expr(
        "transform/rotation",
        "var c = thisComp.layer(\"S\").sampleImage([16, 8], [16, 8], true, time); (0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]) * c[3] * 100",
    );
    let got = f.opacity(1.0, &src);
    let want = f.eval_at("transform/rotation", 1.0, Some(&src)).as_f64();
    assert!(got > 1.0, "the layer isn't black: {got}");
    assert!((got - want).abs() < 1e-6, "{got} vs {want}");
}
