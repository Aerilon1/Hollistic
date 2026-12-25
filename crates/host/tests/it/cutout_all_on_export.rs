//! An Effects ▸ All On export of a prompted Remove Background layer whose Effects
//! switch is off, through the host's own exporter (`effectcraft_export`, its Render Settings
//! overrides and its strict missing-mask rule): the Render Queue's pre-stage propagates the
//! masks on the project as the item renders it, so the export finishes. Before 2694 the
//! pre-stage read the saved project, skipped the layer, and the export stopped "Remove Background:
//! source frame 0 isn't ready". A mock model stands in for the network.

use std::sync::Arc;

use effectcraft_engine::color::Label;
use effectcraft_engine::effects::autocutout as ac;
use effectcraft_engine::project::render_queue::{EffectsMode, RenderStatus};
use effectcraft_engine::project::{Footage, FootageKind, ItemId, ItemKind, LayerSource, build};
use effectcraft_engine::raster::Image;
use effectcraft_engine::render::FootageSource;
use effectcraft_engine::render::cutout_model::{CutoutModel, Decode, Decoded};
use effectcraft_engine::render::cutout_prop::{PassError, PassFrame, PassReq, PassSource};
use effectcraft_engine::render::cutout_store::Embedding;
use effectcraft_engine::time::{FrameRate, Tick};
use serde_json::json;

/// Mid-grey frames at the footage's size.
struct Grey;

impl FootageSource for Grey {
    fn frame(&self, _: ItemId, ft: &Footage, _: Tick) -> Option<Arc<Image>> {
        let mut img = Image::new(ft.width, ft.height);
        img.data.iter_mut().for_each(|p| *p = [0.5, 0.5, 0.5, 1.0]);
        Some(Arc::new(img))
    }
}

/// Full masks for every prompt and every propagated frame.
struct Full;

fn full(w: u32, h: u32) -> ac::Mask {
    ac::Mask { w: w as usize, h: h as usize, matte: vec![255; (w * h) as usize], ..Default::default() }
}

impl CutoutModel for Full {
    fn embed(&self, _: &str, _: &Image, _: u64, _: bool) -> Result<Embedding, String> {
        Ok(Embedding { top: vec![1.0], ..Default::default() })
    }
    fn decode(&self, _: &str, _: &Embedding, _: u64, (w, h): (u32, u32), _: &Decode, _: bool) -> Result<Decoded, String> {
        Ok(Decoded { mask: full(w, h), logits: vec![1.0; 256 * 256], iou: 0.95 })
    }
    fn propagate(&self, pass: &PassReq, src: &PassSource, out: &mut dyn FnMut(PassFrame) -> bool) -> Result<(), PassError> {
        for f in &pass.frames {
            (src.pixels)(*f).ok_or_else(|| PassError::Failed("no pixels".into()))?;
            if !out(PassFrame { index: *f, mask: full(pass.size.0, pass.size.1), iou: 0.9, occluded: false, embedding: None }) {
                return Err(PassError::Cancelled);
            }
        }
        Ok(())
    }
}

struct Installed;

impl Drop for Installed {
    fn drop(&mut self) {
        effectcraft_engine::render::cutout_model::set_model(None);
    }
}

fn out(name: &str) -> String {
    let d = std::env::temp_dir().join(format!("effectcraft-host-cutout-2694-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d.join(name).to_string_lossy().to_string()
}

#[test]
fn an_effects_all_on_export_renders_the_cutout_of_a_layer_whose_effects_switch_is_off() {
    let _ai = effectcraft_engine::test_support::ai_failure_lock();
    effectcraft_engine::render::cutout_model::set_model(Some(Arc::new(Full)));
    let _model = Installed;
    let mut s = effectcraft_host::session();
    s.execute("comp.new", json!({"name": "Cutout", "width": 32, "height": 16, "frameRate": 10, "duration": 2})).unwrap();
    let cid = s.active_comp_id().unwrap();
    let path = out("clip-2694.mov");
    let lid = s
        .edit("clip", None, |p, _| {
            let footage = Footage {
                path: path.clone(),
                kind: FootageKind::Video,
                width: 32,
                height: 16,
                frame_rate: FrameRate::new(10, 1),
                duration: Tick::from_seconds_f64(2.0),
                has_video: true,
                codec: "SYN".into(),
                ..Default::default()
            };
            let item = p.add_item("clip", Label::Aqua, None, ItemKind::Footage(footage));
            let comp = p.comp(cid).unwrap().clone();
            let l = build::layer(p, &comp, "Clip", LayerSource::Footage { item }, (32, 16), None);
            let id = l.id;
            p.comp_mut(cid).unwrap().layers.insert(0, l);
            Ok(id)
        })
        .unwrap();
    s.footage = Arc::new(Grey);
    s.execute("layer.select", json!({"layers": [lid.0]})).unwrap();
    s.execute_checked("cutout.pick", json!({"layer": lid.0, "time": 0.5, "point": [10, 8], "wait": true})).unwrap();
    s.execute_checked("cutout.pick", json!({"layer": lid.0, "time": 1.5, "point": [12, 8], "wait": true})).unwrap();
    Arc::make_mut(&mut s.project).comp_mut(cid).unwrap().layer_mut(lid).unwrap().switches.effects = false;
    s.bump();
    let file = out("all-on.webm");
    s.execute_checked("renderQueue.add", json!({"comp": cid.0, "format": "webm", "output": file})).unwrap();
    Arc::make_mut(&mut s.project).render_queue[0].settings.effects = EffectsMode::AllOn;
    s.bump();
    s.execute_checked("renderQueue.render", json!({"wait": true})).unwrap();
    let status = &s.project.render_queue[0].status;
    assert!(matches!(status, RenderStatus::Done), "the export propagated first and finished: {status:?}");
    assert!(std::fs::metadata(&file).is_ok_and(|m| m.len() > 0), "the file was written");
    let _ = std::fs::remove_file(&file);
}
