//! What in a project only this build of Hollistic understands, for the warning
//! when it is saved.
//!
//! Upstream EffectCraft can't open a project with a value its enums don't have (a layer's
//! Frame Blending set to AI): the whole file fails to load. The other additions are fields and
//! effects upstream doesn't know: it opens the project without them (sequences become plain
//! comps, captions plain text layers, the custom effects draw nothing).

use effectcraft_project::render_queue::VideoEncoder;
use effectcraft_project::{FrameBlend, GroupKind, ItemKind, Project};

/// Effects that exist only in this build.
const EFFECTS: &[(&str, &str)] = &[
    (effectcraft_effects::smooth_spectrum::ID, "the Smooth Spectrum effect"),
    (effectcraft_effects::autoreframe::ID, "the Auto Reframe effect"),
    (effectcraft_effects::faceblur::ID, "the Face Blur effect"), // Blur Faces
    (effectcraft_effects::ai_filters::RESTORE_ID, "the AI Restore effect"),
    (effectcraft_effects::ai_filters::SHARPEN_ID, "the CAS Sharpen effect"),
    (effectcraft_effects::ai_filters::LINE_DARKEN_ID, "the Line Darken effect"),
    (effectcraft_effects::ai_filters::LINE_THIN_ID, "the Line Thin effect"),
    (effectcraft_effects::ai_matte::MATTE_ID, "the AI Matte effect"),
    (effectcraft_effects::ai_detect::DETECT_ID, "the AI Object Detection effect"),
    (effectcraft_effects::ai_upscale::ID, "the AI Upscale effect"),
    (effectcraft_effects::audio_dyn::LIMITER_ID, "the Limiter effect"),
    (effectcraft_effects::audio_dyn::DEESSER_ID, "the De-esser effect"),
    (effectcraft_effects::audio_dyn::EXPANDER_ID, "the Expander effect"),
    (effectcraft_effects::audio_dyn::MULTIBAND_ID, "the Multiband Compressor effect"),
    (effectcraft_effects::audio_dyn::STEREO_WIDTH_ID, "the Stereo Width effect"),
    (effectcraft_effects::audio_fx2::MULTITAP_ID, "the Multi-Tap Delay effect"),
    (effectcraft_effects::audio_fx2::PHASER_ID, "the Phaser effect"),
    (effectcraft_effects::audio_fx2::WAH_ID, "the Wah-Wah effect"),
    (effectcraft_effects::audio_eq::ID, "the EQ effect"),
    (effectcraft_effects::audio_geq::ID, "the Graphic EQ effect"),
    (effectcraft_effects::audio_side::AUTODUCK_ID, "the Auto Duck effect"),
    (effectcraft_effects::flow_retime::ID, "the Flow Retime effect"),
    (effectcraft_effects::radiant_glow::ID, "the Radiant Glow effect"),
    (effectcraft_effects::flicker::ID, "the Flicker effect"),
    (effectcraft_effects::bokeh::ID, "the Bokeh Blur effect"),
    (effectcraft_effects::outline::ID, "the Outline effect"),
    (effectcraft_effects::facet::ID, "the Facet Trace effect"),
    (effectcraft_effects::pinfield::ID, "the Pin Field 3D effect"),
    // aep3-fx
    (effectcraft_effects::peak_glow::ID, "the Peak Glow effect"),
    // Fork effects that had no row
    (effectcraft_effects::autocutout::ID, "the Remove Background effect"),
    (effectcraft_effects::audio_convreverb::ID, "the Convolution Reverb effect"),
    (effectcraft_effects::audio_pitch::ID, "the Pitch Shift effect"),
    (effectcraft_effects::audio_restore::NOISE_ID, "the Noise Reduction effect"),
    (effectcraft_effects::audio_restore::HUM_ID, "the Hum Removal effect"),
    (effectcraft_effects::audio_restore::DECLICK_ID, "the Click Removal effect"),
    (effectcraft_effects::audio_restore::DECLIP_ID, "the Clip Fix effect"),
    (effectcraft_effects::audio_voice::ID, "the Voice Isolation effect"),
];

/// This build's additions a project uses: (upstream can't open the file because of these, upstream
/// opens it without these). Labels as the user knows the features, each once.
pub fn features(p: &Project) -> (Vec<&'static str>, Vec<&'static str>) {
    let mut blocking: Vec<&'static str> = vec![];
    let mut dropped: Vec<&'static str> = vec![];
    let add = |v: &mut Vec<&'static str>, s: &'static str| {
        if !v.contains(&s) {
            v.push(s);
        }
    };
    if p.settings.master.is_some() {
        add(&mut dropped, "Edit mode sequences");
    }
    for it in p.items.values() {
        match &it.kind {
            ItemKind::Comp(c) => {
                if c.edit.is_some() {
                    add(&mut dropped, "Edit mode sequences");
                }
                if c.captions.is_some() {
                    add(&mut dropped, "Auto Captions");
                }
                if crate::commands::comp_ai::has_options(c) {
                    add(&mut dropped, "Timeline Settings ▸ AI");
                }
                for l in &c.layers {
                    if l.switches.frame_blend == FrameBlend::Ai {
                        add(&mut blocking, "Smooth Motion ▸ AI");
                    }
                    if l.switches.ai_protect.is_some() {
                        add(&mut dropped, "Smooth Motion ▸ AI Protected Regions");
                    }
                    if l.clip.is_some() {
                        add(&mut dropped, "Edit mode sequences");
                    }
                    if l.caption.is_some() {
                        add(&mut dropped, "Auto Captions");
                    }
                    // Upstream keeps the group but draws no box.
                    if effectcraft_project::caption_box::get(l).is_some() {
                        add(&mut dropped, "Caption boxes");
                    }
                    if effectcraft_project::audio_tracks::layer_track(l) != 0 {
                        add(&mut dropped, "Audio ▸ Audio Track");
                    }
                    // Upstream evaluates `react` as undefined and shows the value.
                    if effectcraft_render::react::layer_reacts(l) {
                        add(&mut dropped, "React to (expressions)");
                    }
                    for g in l.effects().into_iter().flat_map(|e| e.groups()) {
                        if let GroupKind::Effect { effect } = &g.kind
                            && let Some((_, label)) = EFFECTS.iter().find(|(id, _)| id == effect)
                        {
                            add(&mut dropped, label);
                        }
                    }
                }
            }
            ItemKind::Footage(f) => {
                if f.dedup.is_some() {
                    add(&mut dropped, "Remove Duplicate Frames");
                }
                if !f.transcripts.is_empty() {
                    add(&mut dropped, "transcripts");
                }
                if !f.ai.is_empty() {
                    add(&mut dropped, "Clip Properties ▸ AI Processing");
                }
            }
            _ => {}
        }
    }
    if p.render_queue.iter().flat_map(|q| std::iter::once(&q.output).chain(&q.extra_outputs)).any(|o| o.encoder == VideoEncoder::Nvenc) {
        add(&mut dropped, "NVENC export");
    }
    // Output Module ▸ Encoder ▸ Automatic (older builds of this fork can't read it).
    if p.render_queue
        .iter()
        .flat_map(|q| std::iter::once(&q.output).chain(&q.extra_outputs))
        .any(|o| o.encoder == VideoEncoder::Auto && VideoEncoder::applies_to(o.format))
    {
        add(&mut dropped, "Automatic encoder (NVENC when available)");
    }
    if p.render_queue.iter().any(|q| q.settings.ai_upscale.is_some()) {
        add(&mut dropped, "Render Settings ▸ AI upscale output");
    }
    (blocking, dropped)
}

/// The log line (debug level) about [`features`] when a project is saved (`None`: nothing to say).
/// Upstream can't open it: always. Upstream would drop something: only when saving to a new file
/// (Save As, a first save). Hollistic: never shown to users (they have no other build to open it in).
pub fn save_note(blocking: &[&str], dropped: &[&str], new_file: bool) -> Option<String> {
    if !blocking.is_empty() {
        return Some(format!("an upstream EffectCraft build can't open this project: it uses {}", blocking.join(", ")));
    }
    (new_file && !dropped.is_empty()).then(|| format!("an upstream EffectCraft build opens this project without {}", dropped.join(", ")))
}

#[cfg(test)]
mod tests {
    use effectcraft_project::build::{self, Ids};
    use effectcraft_project::{Comp, ItemKind, LayerSource, Project, Solid};
    use effectcraft_time::{FrameRate, Tick};

    /// A project using the audio dynamics and utility effects or the EQ is
    /// named in the save note.
    #[test]
    fn audio_dynamics_effects_are_named() {
        let mut p = Project::default();
        let comp = Comp::new(64, 64, FrameRate::new(25, 1), Tick::from_seconds_f64(2.0));
        let solid =
            p.add_item("s", effectcraft_color::Label::Red, None, ItemKind::Solid(Solid { color: [1.0, 0.0, 0.0], width: 64, height: 64, pixel_aspect: 1.0 }));
        let mut l = build::layer(&mut p, &comp, "a", LayerSource::Solid { item: solid }, (64, 64), None);
        let ids = [
            effectcraft_effects::audio_dyn::LIMITER_ID,
            effectcraft_effects::audio_dyn::DEESSER_ID,
            effectcraft_effects::audio_dyn::EXPANDER_ID,
            effectcraft_effects::audio_dyn::MULTIBAND_ID,
            effectcraft_effects::audio_dyn::STEREO_WIDTH_ID,
            effectcraft_effects::audio_fx2::MULTITAP_ID,
            effectcraft_effects::audio_fx2::PHASER_ID,
            effectcraft_effects::audio_fx2::WAH_ID,
            effectcraft_effects::audio_eq::ID,
            effectcraft_effects::audio_geq::ID,
        ];
        for id in ids {
            let spec = effectcraft_effects::find(id).unwrap_or_else(|| panic!("{id}"));
            let mut next = p.next_id;
            let g = effectcraft_effects::instantiate(spec, &mut Ids(&mut next), spec.name, [64.0, 64.0]);
            p.next_id = next;
            l.props.sub_mut("effects").unwrap().children.push(g.into());
        }
        let mut comp = comp;
        comp.layers = vec![l].into();
        p.add_item("C", effectcraft_color::Label::Sandstone, None, ItemKind::Comp(comp.into()));
        let (blocking, dropped) = super::features(&p);
        assert!(blocking.is_empty(), "{blocking:?}");
        for label in [
            "the Limiter effect",
            "the De-esser effect",
            "the Expander effect",
            "the Multiband Compressor effect",
            "the Stereo Width effect",
            "the Multi-Tap Delay effect",
            "the Phaser effect",
            "the Wah-Wah effect",
            "the EQ effect",
            "the Graphic EQ effect",
        ] {
            assert!(dropped.contains(&label), "{label} missing from {dropped:?}");
        }
        let note = super::save_note(&blocking, &dropped, true).unwrap_or_default();
        assert!(note.contains("the Limiter effect"), "{note}");
    }

    /// A layer with Flow Retime: upstream opens the project without the effect.
    #[test]
    fn flow_retime_is_named_as_dropped() {
        use effectcraft_project::{GroupKind, PropGroup};
        let mut p = Project::default();
        let comp = Comp::new(64, 64, FrameRate::new(25, 1), Tick::from_seconds_f64(2.0));
        let solid =
            p.add_item("s", effectcraft_color::Label::Red, None, ItemKind::Solid(Solid { color: [1.0, 0.0, 0.0], width: 64, height: 64, pixel_aspect: 1.0 }));
        let mut l = build::layer(&mut p, &comp, "a", LayerSource::Solid { item: solid }, (64, 64), None);
        let id = effectcraft_effects::flow_retime::ID;
        let mut g = PropGroup::new(9_460_101, id, "Flow Retime");
        g.kind = GroupKind::Effect { effect: id.into() };
        l.props.sub_mut("effects").unwrap().children.push(g.into());
        let mut comp = comp;
        comp.layers = vec![l].into();
        p.add_item("C", effectcraft_color::Label::Sandstone, None, ItemKind::Comp(comp.into()));
        let (blocking, dropped) = super::features(&p);
        assert!(blocking.is_empty(), "{blocking:?}");
        assert!(dropped.contains(&"the Flow Retime effect"), "{dropped:?}");
    }

    /// A caption box: upstream opens the project (the group is plain property data
    /// inside Layer Styles, kept through a load and a save) and draws no box.
    #[test]
    fn caption_boxes_are_named_as_dropped() {
        use effectcraft_keyframe::Value;
        let mut p = Project::default();
        let comp = Comp::new(64, 64, FrameRate::new(25, 1), Tick::from_seconds_f64(2.0));
        let mut l = build::layer(&mut p, &comp, "t", LayerSource::Text, (64, 64), None);
        let mut next = p.next_id;
        let g = effectcraft_project::caption_box::ensure(&mut l, &mut Ids(&mut next)).unwrap();
        g.get_mut("kind").unwrap().value = Value::Enum(effectcraft_project::caption_box::KIND_LINES);
        p.next_id = next;
        let mut comp = comp;
        comp.layers = vec![l].into();
        p.add_item("C", effectcraft_color::Label::Sandstone, None, ItemKind::Comp(comp.into()));
        let (blocking, dropped) = super::features(&p);
        assert!(blocking.is_empty(), "{blocking:?}");
        assert!(dropped.contains(&"Caption boxes"), "{dropped:?}");
        // The loader keeps the group (upstream's load path: `Project::from_json`).
        let back = Project::from_json(&p.to_json()).unwrap();
        let has = |p: &Project| {
            p.items.values().any(|it| matches!(&it.kind, ItemKind::Comp(c) if c.layers.iter().any(|l| effectcraft_project::caption_box::get(l).is_some())))
        };
        assert!(has(&back));
    }
}
