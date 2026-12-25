//! Hollistic: a large still shown much smaller than its own pixels is asked for at about its
//! shown size, in whole octaves (`Renderer::still_scale`), and the frame is the one the full
//! image gives within a few levels.

use std::sync::{Arc, Mutex};

use rayon::prelude::*;

use effectcraft_color::Label;
use effectcraft_keyframe::Value;
use effectcraft_project::build;
use effectcraft_project::{AlphaMode, Comp, Footage, FootageKind, ItemId, ItemKind, LayerSource, Project};
use effectcraft_time::{FrameRate, Tick};

use crate::{FootageSource, Image, RenderOpts, Renderer};

/// A photo-like still (smooth gradients); `sizes` (when set) resamples it itself and records
/// the sizes it was asked for, as the media pool does.
struct Photo {
    sizes: Option<Mutex<Vec<(u32, u32)>>>,
}

impl FootageSource for Photo {
    fn frame(&self, _: ItemId, f: &Footage, _: Tick) -> Option<Arc<Image>> {
        let mut img = Image::new(f.width, f.height);
        img.rows_mut().for_each(|(y, row)| {
            for (x, p) in row.iter_mut().enumerate() {
                let s = 0.5 + 0.4 * (x as f32 * 0.01).sin() * (y as f32 * 0.013).cos();
                *p = [s, 1.0 - s, 0.3, 1.0];
            }
        });
        Some(Arc::new(img))
    }
    fn frame_at_size(&self, item: ItemId, f: &Footage, t: Tick, w: u32, h: u32) -> Option<Arc<Image>> {
        let Some(sizes) = &self.sizes else { return self.frame(item, f, t) };
        sizes.lock().unwrap().push((w, h));
        Some(Arc::new(effectcraft_raster::resample(&*self.frame(item, f, t)?, w, h)))
    }
}

/// A 400×225 comp showing a 1600×900 still at `scale` percent, centred.
fn project(scale: f64, effect: bool) -> (Project, ItemId) {
    let mut p = Project::default();
    let comp = Comp::new(400, 225, FrameRate::FPS_30, Tick::from_seconds_f64(1.0));
    let cid = p.add_item("Comp", Label::Sandstone, None, ItemKind::Comp(comp.clone().into()));
    let f = Footage {
        path: "photo.jpg".into(),
        kind: FootageKind::Still,
        width: 1600,
        height: 900,
        pixel_aspect: 1.0,
        frame_rate: FrameRate::FPS_30,
        duration: Tick::from_seconds_f64(1.0),
        has_video: true,
        alpha: AlphaMode::Ignore,
        loop_count: 1,
        ..Default::default()
    };
    let fid = p.add_item("photo", Label::Aqua, None, ItemKind::Footage(f));
    let mut l = build::layer(&mut p, &comp, "photo", LayerSource::Footage { item: fid }, (1600, 900), None);
    l.props.prop_mut("transform/scale").unwrap().value = Value::Vec3([scale, scale, 100.0]);
    if effect {
        super::add_effect(&mut p, &mut l, "ec.color.tint", [1600.0, 900.0], &[]);
    }
    p.comp_mut(cid).unwrap().layers.push(l);
    (p, cid)
}

fn mean_diff(a: &Image, b: &Image) -> f32 {
    let n = (a.data.len() * 4).max(1) as f32;
    a.data.iter().zip(&b.data).flat_map(|(p, q)| (0..4).map(move |c| (p[c] - q[c]).abs())).sum::<f32>() / n
}

#[test]
fn a_still_shown_small_is_asked_for_at_a_whole_octave_of_its_shown_size() {
    // (scale %, the size asked for): shown at 320 px → a quarter (400 px); at 640 px → half;
    // at 960 px (over half its size) → the whole image, unsized.
    for (scale, asked) in [(20.0, Some((400, 225))), (40.0, Some((800, 450))), (60.0, None)] {
        let (p, cid) = project(scale, false);
        let opts = RenderOpts::default();
        let full = Renderer::new(&p, &Photo { sizes: None }, opts).comp_frame(cid, Tick::ZERO);
        let sized = Photo { sizes: Some(Mutex::default()) };
        let frame = Renderer::new(&p, &sized, opts).comp_frame(cid, Tick::ZERO);
        assert_eq!((frame.width, frame.height), (full.width, full.height));
        let got = sized.sizes.unwrap().into_inner().unwrap();
        assert!(got.iter().all(|s| Some(*s) == asked), "at {scale}%: asked {got:?}, wanted {asked:?}");
        assert_eq!(got.is_empty(), asked.is_none(), "at {scale}%");
        let d = mean_diff(&frame, &full);
        assert!(d < 0.01, "at {scale}% the frame moved {d} from the full image's");
    }
}

/// A still another layer's effect reads (Set Matte's Take Matte From Layer)
/// is read in that layer's space at its own size, so it comes whole even where it is shown small
/// itself (it was asked for at a quarter, and the matte lost its detail).
#[test]
fn a_still_another_layers_effect_reads_is_always_whole() {
    let (mut p, cid) = project(20.0, false);
    let photo = p.comp(cid).unwrap().layers.iter().next().unwrap().id;
    let comp = p.comp(cid).unwrap().clone();
    let mut l = super::solid(&mut p, &comp, [0.9, 0.3, 0.1], 400, 225);
    super::add_effect(&mut p, &mut l, "ec.channel.setmatte", [400.0, 225.0], &[("takeMatteFromLayer", Value::Layer(Some(photo.0)))]);
    p.comp_mut(cid).unwrap().layers.push(l);
    let sized = Photo { sizes: Some(Mutex::default()) };
    let _ = Renderer::new(&p, &sized, RenderOpts::default()).comp_frame(cid, Tick::ZERO);
    let got = sized.sizes.unwrap().into_inner().unwrap();
    assert!(got.is_empty(), "the picked still was asked for at {got:?}");
}

#[test]
fn a_still_with_effects_is_always_whole() {
    // Effects may read the layer's pixels at its own size: the still comes whole.
    let (p, cid) = project(20.0, true);
    let sized = Photo { sizes: Some(Mutex::default()) };
    let _ = Renderer::new(&p, &sized, RenderOpts::default()).comp_frame(cid, Tick::ZERO);
    assert!(sized.sizes.unwrap().into_inner().unwrap().is_empty());
}
