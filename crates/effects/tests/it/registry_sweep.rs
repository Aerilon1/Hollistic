//! The final sweep's fixes in `effectcraft-effects`: AI Upscale's time dependence
//! by model (9030-02), the one "reads other times" list (9030-03), the fork popups' pins (9030-04)
//! and the frozen cutouts' plane cap (9080-09).
#![allow(clippy::expect_used, clippy::panic)] // Test setup and assertions.

use effectcraft_effects::ai_upscale::{self, popup_index_of};
use effectcraft_keyframe::Value;

/// A temporal upscaler (RealViformer) reads its chunk's earlier frames: its instance depends on
/// the layer time, a single-frame model's and Classic's don't.
#[test]
fn instance_time_dependent_follows_ai_upscale_s_model() {
    let dependent = |index: u32| effectcraft_effects::instance_time_dependent(ai_upscale::ID, &|id| (id == "model").then_some(Value::Enum(index)));
    assert!(dependent(popup_index_of("realviformer")), "temporal");
    for single in ["compact", "liveaction_span"] {
        assert!(!dependent(popup_index_of(single)), "{single}");
    }
    assert!(!dependent(ai_upscale::CLASSIC_INDEX), "Classic");
    assert!(!effectcraft_effects::is_time_dependent(ai_upscale::ID), "not listed: Classic stays in its GPU run");
}

/// 9030-03: one list of the fork's effects that read their layer at other times, shared with the
/// dirty spans: each id a registered effect the dirty spans count, the effects' own ids in it.
#[test]
fn reads_other_times_is_the_dirty_spans_list() {
    use effectcraft_effects::{READS_OTHER_TIMES, facet, pinfield};
    assert_eq!(READS_OTHER_TIMES, effectcraft_project::FORK_READS_OTHER_TIMES);
    for id in READS_OTHER_TIMES {
        assert!(effectcraft_effects::find(id).is_some(), "{id} is registered");
        assert!(effectcraft_project::reads_other_frames(id), "{id}");
    }
    let ids = [pinfield::ID, facet::ID, ai_upscale::ID];
    for id in ids {
        assert!(READS_OTHER_TIMES.contains(&id), "{id} is listed");
    }
}

/// The options of effect `fx`'s popup `param`, as registered.
fn popup(fx: &str, param: &str) -> Vec<String> {
    let spec = effectcraft_effects::find(fx).expect("registered");
    let ps = spec.params.iter().find(|p| p.id == param).unwrap_or_else(|| panic!("{fx} has {param}"));
    let effectcraft_project::ParamUi::Popup { options } = &ps.ui else { panic!("{fx} {param} is a popup") };
    options.clone()
}

/// 9030-04: the fork's popups store an index, so their lists only grow at the end (ruling 2), and
/// AI Depth Blur / Reveal keep their parameters' order after the depth source's.
#[test]
fn fork_popups_are_append_only() {
    use effectcraft_effects::{ai_detect, ai_matte, autoreframe, moblur, smooth_spectrum as ss};
    // AI Matte.
    assert_eq!(ai_matte::MODELS, [("isnet-anime", "Animation Segmentation (ISNet)")]);
    assert_eq!(popup(ai_matte::MATTE_ID, "model"), ["Animation Segmentation (ISNet)"]);
    assert_eq!(ai_matte::OUTPUTS, ["Replace Alpha", "Multiply Alpha", "Show Matte"]);
    assert_eq!(popup(ai_matte::MATTE_ID, "output"), ai_matte::OUTPUTS);
    // AI Object Detection: the models and COCO's classes after All Classes.
    assert_eq!(ai_detect::MODELS.iter().map(|m| m.0).collect::<Vec<_>>(), ["yolov9-s", "yolov9-m", "yolov9-c"]);
    assert_eq!(popup(ai_detect::DETECT_ID, "model"), ["YOLOv9 S (fast)", "YOLOv9 M", "YOLOv9 C (large, most accurate)"]);
    #[rustfmt::skip]
    let coco = ["person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light", "fire hydrant",
        "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe",
        "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat",
        "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl",
        "banana", "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
        "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave",
        "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"];
    assert_eq!(ai_detect::COCO, coco);
    assert_eq!(popup(ai_detect::DETECT_ID, "class"), std::iter::once("All Classes").chain(coco).collect::<Vec<_>>());
    // Smooth Spectrum (named lists now, same labels and order).
    assert_eq!(ss::LAYOUTS, ["Line", "Circle"]);
    assert_eq!(ss::SIDES, ["Up / Outward", "Down / Inward", "Both (Mirrored)"]);
    assert_eq!(ss::STYLES, ["Fill", "Line", "Fill & Line"]);
    assert_eq!(ss::FREQUENCY_SCALES, ["Logarithmic", "Linear"]);
    assert_eq!(ss::MIRRORS, ["Off", "Bass in Center", "Treble in Center"]);
    for (param, list) in
        [("layout", ss::LAYOUTS), ("side", ss::SIDES), ("style", ss::STYLES), ("frequencyScale", ss::FREQUENCY_SCALES), ("mirror", ss::MIRRORS)]
    {
        assert_eq!(popup(ss::ID, param), list, "{param}");
    }
    // Auto Reframe.
    assert_eq!(autoreframe::ASPECTS, ["9:16", "1:1", "4:5", "16:9", "4:3"]);
    assert_eq!(autoreframe::SUBJECTS, ["Auto", "Faces", "Motion", "Centre", "Detected Object"]);
    assert_eq!(autoreframe::AXES, ["Both", "Pan", "Tilt"]);
    assert_eq!(popup(autoreframe::ID, "aspect"), autoreframe::ASPECTS);
    assert_eq!(popup(autoreframe::ID, "subject"), autoreframe::SUBJECTS);
    assert_eq!(popup(autoreframe::ID, "axis"), autoreframe::AXES);
    assert_eq!(popup(autoreframe::ID, autoreframe::OBJECT_CLASS), coco);
    // Pixel Motion Blur's AI Frames Weights.
    assert_eq!(moblur::WEIGHTS, ["Equal", "Gaussian", "Pyramid", "Ascending", "Descending"]);
    assert_eq!(popup("ec.time.pixelmotionblur", "aiWeights"), moblur::WEIGHTS);
}

/// 9080-09: frozen cutouts decode planes up to Roto Brush's frozen-matte cap, the same constant
/// (256 MiB), not a copy.
#[test]
fn autocutout_frozen_plane_cap_is_roto_s() {
    assert_eq!(effectcraft_effects::autocutout::frozen::MAX_PLANE_BYTES, effectcraft_track::roto::rle::MAX_PLANE_BYTES);
    assert_eq!(effectcraft_effects::autocutout::frozen::MAX_PLANE_BYTES, 256 << 20);
}

/// Upstream's Camera Lens Blur reads only its own frame and its Blur Map layer at
/// that time, never its layer or another layer at other times: it is off the "reads other times"
/// list (on it, a layer with Camera Lens Blur and an expression lost its layer cache).
#[test]
fn camera_lens_blur_reads_only_its_own_time() {
    use effectcraft_effects::{Buf, EffectCtx, EffectEnv, EffectHost, LayerPixels, Params};
    use effectcraft_raster::Image;
    use std::sync::atomic::{AtomicUsize, Ordering};
    #[derive(Default)]
    struct Host {
        now: AtomicUsize,
        elsewhen: AtomicUsize,
    }
    impl EffectHost for Host {
        fn layer(&self, _: u64, _: bool) -> Option<LayerPixels> {
            self.now.fetch_add(1, Ordering::SeqCst);
            let m = Image::filled(40, 20, [1.0, 1.0, 1.0, 1.0]);
            Some(LayerPixels { buf: Buf { img: m, offset: [0.0; 2], scale: 1.0, draw_scale: 1.0 }, size: [40.0, 20.0] })
        }
        fn audio(&self, _: u64, _: f64, _: usize, _: u32) -> Option<Vec<f32>> {
            None
        }
        fn self_at(&self, _: f64, _: usize) -> Option<Buf> {
            self.elsewhen.fetch_add(1, Ordering::SeqCst);
            None
        }
        fn layer_at(&self, _: u64, _: f64, _: bool) -> Option<LayerPixels> {
            self.elsewhen.fetch_add(1, Ordering::SeqCst);
            None
        }
        fn layer_param_at(&self, _: u64, _: f64, _: u32) -> Option<LayerPixels> {
            self.elsewhen.fetch_add(1, Ordering::SeqCst);
            None
        }
        fn params_at(&self, _: f64) -> Option<Params> {
            self.elsewhen.fetch_add(1, Ordering::SeqCst);
            None
        }
        fn param_at(&self, _: usize, _: &str, _: f64) -> Option<Value> {
            self.elsewhen.fetch_add(1, Ordering::SeqCst);
            None
        }
        fn prefetch_at(&self, _: &[f64]) {
            self.elsewhen.fetch_add(1, Ordering::SeqCst);
        }
    }
    let id = "ec.blur.cameralens";
    let spec = effectcraft_effects::find(id).expect("registered");
    let size = [40.0, 20.0];
    let mut p = Params { values: spec.params.iter().map(|ps| (ps.id.to_string(), effectcraft_effects::default_value(ps, size))).collect() };
    for (k, v) in [
        ("blurRadius", Value::Scalar(6.0)),
        ("blurMap/blurMapLayer", Value::Layer(Some(1))),
        ("blurMap/preventBleed", Value::Bool(true)),
        ("irisProperties/diffractionFringe", Value::Scalar(50.0)),
        ("highlight/specularBrightness", Value::Scalar(50.0)),
    ] {
        p.values.insert(k.to_string(), v);
    }
    let host = Host::default();
    let img = Image::filled(40, 20, [0.5, 0.25, 0.75, 1.0]);
    for t in [0.0, 1.0, 2.5] {
        let env = EffectEnv { host: Some(&host), frame_rate: 30.0, ..Default::default() };
        let ctx = EffectCtx { params: &p, time: t, layer_size: size, seed: 1, adjustment: false, env };
        let _ = effectcraft_effects::apply(spec, &ctx, Buf { img: img.clone(), offset: [0.0; 2], scale: 1.0, draw_scale: 1.0 });
    }
    assert!(host.now.load(Ordering::SeqCst) > 0, "the Blur Map layer is read");
    assert_eq!(host.elsewhen.load(Ordering::SeqCst), 0, "no read at another time");
    assert!(!effectcraft_effects::READS_OTHER_TIMES.contains(&id) && !effectcraft_project::reads_other_frames(id));
}
