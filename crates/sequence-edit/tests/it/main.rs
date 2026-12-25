//! Tests of the Edit view's clip logic without a `Session`: a sequence is a `Project`
//! with one comp, clips are layers with `ClipMeta`. (The command-level tests stay in
//! `effectcraft-engine`'s `tests/it`, `tests_edit_tracks`.)

mod clips;
mod footage_marks;
mod hold;
mod levels;
mod locked;
mod ripple;
mod speaker_cut;
mod split;
mod string_out;
mod titles;

use std::sync::Arc;

use effectcraft_color::Label;
use effectcraft_project::edit_sequence::{ClipMeta, EditLayout};
use effectcraft_project::{Comp, Footage, FootageKind, ItemId, ItemKind, LayerId, LayerSource, Project, build};
use effectcraft_time::{FrameRate, Tick};

pub fn secs(s: f64) -> Tick {
    Tick::from_seconds_f64(s)
}

/// A sequence (60 s, 30 fps) with a video footage item and a video + sound one.
pub struct Fx {
    pub p: Project,
    pub cid: ItemId,
    pub video: ItemId,
    pub av: ItemId,
}

pub fn fixture() -> Fx {
    let mut p = Project::default();
    let mut c = Comp::new(1920, 1080, FrameRate::FPS_30, secs(60.0));
    c.edit = Some(EditLayout::default());
    let cid = p.add_item("Sequence", Label::None, None, ItemKind::Comp(Arc::new(c)));
    let mut footage = |name: &str, audio: bool| {
        let f = Footage {
            has_video: true,
            has_audio: audio,
            kind: FootageKind::Video,
            width: 1920,
            height: 1080,
            duration: secs(20.0),
            frame_rate: FrameRate::FPS_30,
            ..Footage::default()
        };
        p.add_item(name, Label::Aqua, None, ItemKind::Footage(f))
    };
    let video = footage("v.mp4", false);
    let av = footage("av.mp4", true);
    Fx { p, cid, video, av }
}

impl Fx {
    pub fn comp(&self) -> &Comp {
        self.p.comp(self.cid).expect("the sequence")
    }

    /// A clip of `[a, b)` seconds on video lane `lane` (a picture-only item), or with sound on
    /// audio lane `lane` too when `joined`. `link` joins clips into a group.
    pub fn clip(&mut self, a: f64, b: f64, lane: u16, joined: bool, link: Option<u64>) -> LayerId {
        let item = if joined { self.av } else { self.video };
        let comp = self.comp().clone();
        let mut l = build::layer(&mut self.p, &comp, "clip", LayerSource::Footage { item }, (1920, 1080), Some(secs(20.0)));
        l.start_time = secs(a);
        l.in_point = secs(a);
        l.out_point = secs(b);
        l.clip = Some(ClipMeta { video: Some(lane), audio: joined.then_some(lane), link, ..ClipMeta::default() });
        let id = l.id;
        if let Some(c) = self.p.comp_mut(self.cid) {
            c.layers.insert(0, l);
        }
        id
    }

    pub fn span(&self, id: LayerId) -> (f64, f64) {
        let l = self.comp().layer(id).expect("the layer");
        (l.in_point.seconds(), l.out_point.seconds())
    }

    pub fn name(&self, id: LayerId) -> String {
        self.comp().layer(id).map(|l| l.name.clone()).unwrap_or_default()
    }

    pub fn lock(&mut self, id: LayerId) {
        if let Some(l) = self.p.comp_mut(self.cid).and_then(|c| c.layer_mut(id)) {
            l.switches.locked = true;
        }
    }
}
