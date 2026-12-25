//! The tests of `effectcraft-cuts` (one binary: modules, no per-file executables).

mod auto_clip;
mod beats;
mod cuts;
mod detect;
mod reframe;
mod speaker_cut;

use effectcraft_color::Label;
use effectcraft_project::{Comp, Footage, FootageKind, ItemId, ItemKind, Layer, LayerSource, Project, build};
use effectcraft_time::{FrameRate, Tick};

/// A project with a `secs`-long comp at 10 fps and one footage layer filling it.
pub fn project_with_layer(w: u32, h: u32, secs: f64, audio: bool) -> (Project, Comp, Layer, ItemId) {
    let mut p = Project::default();
    let footage = Footage {
        path: "synthetic.mov".into(),
        kind: FootageKind::Video,
        width: w,
        height: h,
        frame_rate: FrameRate::new(10, 1),
        duration: Tick::from_seconds_f64(secs),
        has_video: true,
        has_audio: audio,
        codec: "SYN".into(),
        ..Default::default()
    };
    let item = p.add_item("clip", Label::Aqua, None, ItemKind::Footage(footage));
    let comp = Comp::new(w, h, FrameRate::new(10, 1), Tick::from_seconds_f64(secs));
    let layer = build::layer(&mut p, &comp, "Clip", LayerSource::Footage { item }, (w, h), None);
    (p, comp, layer, item)
}
