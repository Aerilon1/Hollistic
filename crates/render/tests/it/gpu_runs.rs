//! Which effect steps a layer sends to the accelerator in one run.

use std::sync::Mutex;

use effectcraft_color::Label;
use effectcraft_effects::Buf;
use effectcraft_keyframe::Value;
use effectcraft_project::build::{self, Ids};
use effectcraft_project::{Comp, ItemId, ItemKind, LayerSource, Project, Solid};
use effectcraft_render::{Accelerator, Backend, FxStep, Image, NoFootage, RenderOpts, Renderer};
use effectcraft_time::{FrameRate, Tick};

/// Records each run's effect ids and runs them as pass-throughs (the GPU "succeeds").
#[derive(Default)]
struct Runs(Mutex<Vec<Vec<String>>>);

impl Accelerator for Runs {
    fn name(&self) -> String {
        "runs".into()
    }
    fn comp_frame(&self, _r: &Renderer, _comp: ItemId, _t: Tick) -> Option<Image> {
        None
    }
    fn supports_effect(&self, _id: &str) -> bool {
        true
    }
    fn effects(&self, chain: &[FxStep], buf: &Buf, _levels: Option<f32>) -> Option<Buf> {
        let ids = chain.iter().map(|s| s.spec.id.to_string()).collect();
        self.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner).push(ids);
        // As the GPU does: a model AI Upscale declines the whole run.
        if chain.iter().any(|s| effectcraft_effects::gpu_declines(s.spec.id, &mut || s.ctx.params.clone())) {
            return None;
        }
        Some(buf.clone())
    }
}

/// The runs of a solid with Gaussian Blur, AI Upscale (`model` popup index) and Gaussian Blur.
fn runs(model: u32) -> Vec<Vec<String>> {
    let mut p = Project::default();
    let comp = Comp::new(64, 48, FrameRate::FPS_30, Tick::from_seconds_f64(1.0));
    let cid = p.add_item("Comp", Label::Sandstone, None, ItemKind::Comp(comp.clone().into()));
    let sid = p.add_item("Solid", Label::Red, None, ItemKind::Solid(Solid { color: [1.0, 0.5, 0.0], width: 64, height: 48, pixel_aspect: 1.0 }));
    let mut l = build::layer(&mut p, &comp, "Solid", LayerSource::Solid { item: sid }, (64, 48), None);
    let up = effectcraft_effects::ai_upscale::ID;
    for (id, vals) in [("ec.blur.gaussian", vec![]), (up, vec![("model", Value::Enum(model)), ("scale", Value::Enum(0))]), ("ec.blur.gaussian", vec![])] {
        let spec = effectcraft_effects::find(id).expect("registered");
        assert!(spec.gpu, "{id} is a GPU effect");
        let mut next = p.next_id;
        let mut g = effectcraft_effects::instantiate(spec, &mut Ids(&mut next), spec.name, [64.0, 48.0]);
        p.next_id = next;
        for (k, v) in vals {
            g.prop_mut(k).expect("param").value = v;
        }
        l.props.sub_mut("effects").expect("effects").children.push(g.into());
    }
    p.comp_mut(cid).expect("comp").layers.push(l);
    let a = Runs::default();
    let mut r = Renderer::new(&p, &NoFootage, RenderOpts { backend: Backend::Gpu, ..Default::default() });
    r.accel = Some(&a);
    let _ = r.comp_frame(cid, Tick::ZERO);
    a.0.into_inner().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Regression: AI Upscale joined the GPU effects (Classic runs there), but the GPU declines a
/// model, which failed its whole run every frame: the blur before it was then redone on the CPU.
/// A model AI Upscale is now never sent: the blurs run on the GPU around it. Classic joins the run.
#[test]
fn a_model_ai_upscale_leaves_the_gpu_effects_around_it_on_the_gpu() {
    let blur = "ec.blur.gaussian".to_string();
    let up = effectcraft_effects::ai_upscale::ID.to_string();
    assert_eq!(runs(1), [vec![blur.clone()], vec![blur.clone()]], "Compact: on the CPU, between two GPU runs");
    let classic = effectcraft_effects::ai_upscale::CLASSIC_INDEX;
    assert_eq!(runs(classic), [vec![blur.clone(), up, blur]], "Classic: one GPU run");
}
