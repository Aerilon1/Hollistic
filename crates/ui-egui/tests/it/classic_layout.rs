//! The After Effects-style Default layout that docking tests were written in. The
//! built-in workspaces no longer have it (Editing is the default); the tests about docking
//! mechanics set it up themselves: `ui_tabs` (tab drags and drops, gutters, the stacked Preview
//! frame and its divider, comp tabs in the Timeline's row) and `ui_workspace_focus`'s control
//! driver (it drags this layout's gutters). The accessibility audit and the dock-tab keyboard
//! traversal run in the Editing workspace. The Info panel stands in the old
//! Properties frame (Properties is now a page of the Inspector).

use effectcraft_ui_egui::dock::{self, PREVIEW_FRAME, PanelKind, SplitSize, Workspace, hsplit, tabs, vsplit};

pub fn classic() -> Workspace {
    use PanelKind::*;
    use SplitSize::*;
    dock::docked(hsplit(
        FixedSecond(300.0),
        vsplit(Ratio(0.56), hsplit(FixedFirst(300.0), tabs(&[Project, EffectControls], 0), tabs(&[Composition, Layer], 0)), tabs(&[Timeline], 0)),
        vsplit(Ratio(0.4), tabs(&[EffectsPresets], 0), vsplit(FixedFirst(PREVIEW_FRAME), tabs(&[Preview], 0), tabs(&[Info, Progress, Character, Audio], 0))),
    ))
}
