//! The moved composition AI options logic.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use effectcraft_comp_tools::ai::*;
use effectcraft_ml_protocol::UPSCALE_MODELS;
use effectcraft_project::Comp;
use effectcraft_project::comp_ai::{AUTO_MODEL, CompAi, Fill, FillQuality, Upscale};
use effectcraft_time::{FrameRate, Tick};

fn comp(w: u32, h: u32) -> Comp {
    Comp::new(w, h, FrameRate::FPS_24, Tick::from_seconds_f64(1.0))
}

#[test]
fn a_patch_sets_only_what_it_names_and_stores_nothing_at_the_defaults() {
    let mut c = comp(1920, 1080);
    let patch = AiPatch { fill: Some(Fill::Auto), fill_quality: Some(FillQuality::Good), ..Default::default() };
    assert!(!patch.is_empty() && AiPatch::default().is_empty());
    patch.apply(&mut c);
    let a = c.ai.clone().unwrap();
    assert_eq!((a.fill, a.fill_quality, a.upscale, a.upscale_model.as_str()), (Fill::Auto, FillQuality::Good, Upscale::Off, AUTO_MODEL));
    // A later patch keeps those and adds its own.
    AiPatch { model: Some(UPSCALE_MODELS[0].to_string()), ..Default::default() }.apply(&mut c);
    let a = c.ai.clone().unwrap();
    assert_eq!((a.fill, a.upscale_model.as_str()), (Fill::Auto, UPSCALE_MODELS[0]));
    // Back to every default: nothing stored.
    AiPatch { fill: Some(Fill::Off), fill_quality: Some(FillQuality::Neural), model: Some(AUTO_MODEL.to_string()), ..Default::default() }.apply(&mut c);
    assert_eq!(c.ai, None);
}

#[test]
fn whole_composition_to_uhd_is_stored_as_off() {
    let mut c = comp(1920, 1080);
    let patch = AiPatch { upscale: Some(Upscale::Uhd), ..Default::default() };
    assert!(patch.uhd());
    patch.apply(&mut c);
    assert!(c.ai.is_none(), "Off is the default, so nothing is stored");
}

#[test]
fn a_model_choice_resolves_to_a_known_upscaler() {
    for m in UPSCALE_MODELS {
        assert_eq!(resolved_model(m), *m);
    }
    // An upscaler: a worker model, or Classic (no AI) when none is installed.
    assert!(is_upscaler(&resolved_model(AUTO_MODEL)), "Auto resolves to an upscaler");
    assert!(is_upscaler(&resolved_model("nonsense")));
    assert_eq!(resolved_model("classic"), "classic", "Classic is a choice of its own");
}

/// Composition AI's Auto with no upscaler installed (no AI runtime, or nothing on disk)
/// is Classic (no AI), and so is At render's output upscale: neither fails for lack of a model. With
/// an installed upscaler Auto is that one (the resolver's order is unchanged).
#[test]
fn auto_without_an_installed_upscaler_is_classic() {
    use effectcraft_effects::ai_auto::{self, AutoKind, AutoResolver, Resolved, Why};
    struct Answer(&'static str, Why);
    impl AutoResolver for Answer {
        fn resolve(&self, kind: AutoKind) -> Option<Resolved> {
            (kind == AutoKind::Upscale).then(|| Resolved { id: self.0.into(), why: self.1.clone() })
        }
    }
    let with = |r: Option<Answer>| {
        ai_auto::set_resolver(r.map(|r| std::sync::Arc::new(r) as std::sync::Arc<dyn AutoResolver>));
        let mut c = comp(1920, 1080);
        c.ai = Some(CompAi { upscale: Upscale::Render, ..CompAi::default() });
        let out = (resolved_model(AUTO_MODEL), render_upscale(&c).map(|u| u.model));
        assert!(out.1.is_none(), "At render does not stamp a queue item");
        ai_auto::set_resolver(None);
        out
    };
    assert_eq!(with(None).0, "classic".to_string(), "no AI runtime");
    assert_eq!(with(Some(Answer("compact", Why::NothingInstalled))).0, "classic", "nothing installed");
    assert_eq!(with(Some(Answer("classic", Why::Default))).0, "classic", "Classic made the default");
    assert_eq!(with(Some(Answer("liveaction_span", Why::Default))).0, "liveaction_span", "an installed default");
    let not_installed = Why::DefaultNotInstalled { default: "vhs2hd".into() };
    assert_eq!(with(Some(Answer("compact", not_installed))).0, "compact", "the first installed one");
}

#[test]
fn at_render_gives_new_queue_items_a_4k_output_upscale() {
    let at_render = |w, h| {
        let mut c = comp(w, h);
        c.ai = Some(CompAi { upscale: Upscale::Render, ..CompAi::default() });
        c
    };
    assert!(render_upscale(&at_render(1920, 1080)).is_none());
    assert!(render_upscale(&at_render(1280, 720)).is_none());
    assert!(render_upscale(&at_render(1080, 1920)).is_none());
    assert!(render_upscale(&at_render(3840, 2160)).is_none());
    assert!(render_upscale(&at_render(5000, 100)).is_none());
    let mut other = comp(1920, 1080);
    other.ai = Some(CompAi { upscale: Upscale::Auto, ..CompAi::default() });
    assert!(render_upscale(&other).is_none(), "only At render");
    assert!(render_upscale(&comp(1920, 1080)).is_none());
}

#[test]
fn options_are_stored_when_not_all_defaults() {
    let mut c = comp(16, 9);
    assert!(!has_options(&c));
    assert_eq!(model_of(&c), AUTO_MODEL);
    c.ai = Some(CompAi { fill: Fill::Auto, upscale_model: UPSCALE_MODELS[0].to_string(), ..CompAi::default() });
    assert!(has_options(&c));
    assert_eq!(model_of(&c), UPSCALE_MODELS[0]);
}
