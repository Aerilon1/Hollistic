//! Classic (no AI) wherever an upscaler is picked: the pickers' "installed" marks,
//! the label and the Auto tooltip naming it (AI Add-ons ▸ Details for experts ▸ Defaults ▸ Default upscaler).

use effectcraft_engine::effects::ai_auto::{AutoKind, Resolved, Why};
use effectcraft_engine::effects::ai_upscale::CLASSIC;
use effectcraft_ui_egui::panels::ai_process;
use effectcraft_ui_egui::panels::auto_choice::{self, OptState};

fn list(v: &[&str]) -> Vec<String> {
    v.iter().map(|s| s.to_string()).collect()
}

/// Classic is offered by name in every upscaler list (AI Add-ons ▸ Details for experts ▸ Defaults
/// ▸ Default upscaler) and is always ready; a model is ready only when installed.
#[test]
fn classic_is_offered_and_always_ready() {
    let _turn = crate::common::turn();
    assert!(ai_process::UPSCALERS.contains(&CLASSIC), "listed");
    assert!(ai_process::offered(CLASSIC.0));
    assert!(ai_process::upscaler_ready("classic", &[]));
    assert!(!ai_process::upscaler_ready("compact", &[]));
    assert!(ai_process::upscaler_ready("compact", &list(&["compact"])));
    assert_eq!(auto_choice::label_of(AutoKind::Upscale, "classic"), CLASSIC.1);
    assert_eq!(auto_choice::short_label(AutoKind::Upscale, "classic"), "Classic");
    let opts = auto_choice::options_with(AutoKind::Upscale, &["classic", "compact"], Some(&[]), None);
    assert_eq!(opts.iter().map(|o| o.state.clone()).collect::<Vec<_>>(), [OptState::Installed, OptState::Download]);
    assert!(effectcraft_engine::effects::ai_upscale::POPUP_IDS.contains(&"classic"), "Composition AI's model list (the effect's popup)");
}

/// Auto's tooltip says Classic runs when no upscaler is installed; other kinds keep theirs.
#[test]
fn autos_tooltip_names_classic() {
    let _turn = crate::common::turn();
    let up = Resolved { id: "classic".into(), why: Why::NothingInstalled };
    let tip = auto_choice::why_text(&up, "Classic").unwrap_or_default();
    assert!(tip.contains("Classic (no AI)"), "{tip}");
    let depth = Resolved { id: "v3-mono-large".into(), why: Why::NothingInstalled };
    assert!(!auto_choice::why_text(&depth, "Mono Large").unwrap_or_default().contains("Classic"));
}
