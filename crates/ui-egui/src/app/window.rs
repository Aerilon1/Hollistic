use super::*;

impl EffectcraftApp {
    /// Keep the saved workspaces for the next session (see [`EffectcraftApp::new`]): After
    /// Effects' saved workspaces last until they are deleted. `Err` when they weren't
    /// written: the change applies for this session and a later save retries it, but until
    /// then a restart brings back what is on disk.
    pub(crate) fn store_saved_workspaces(&mut self) -> Result<(), String> {
        let Err(error) = self.workspace_store.save_now(self.session.config.as_deref(), &self.ui) else { return Ok(()) };
        let message = format!("Workspace changes couldn't be saved and may be lost after a restart: {error}");
        log::warn!("{message}");
        self.ui.status = message.clone();
        // The raw error, so the background retry doesn't report the same failure again.
        self.workspace_store.error = Some(error);
        Err(message)
    }

    pub fn set_workspace(&mut self, name: &str) {
        self.ui.workspace = name.to_string();
        self.ui.dock = self.ui.saved_workspaces.get(name).cloned().unwrap_or_else(|| dock::Workspace::new(dock::workspace(name)));
        self.ui.maximized = None;
    }

    /// Built-in workspaces followed by the saved ones (Window ▸ Workspace ▸ Save as New Workspace).
    pub fn workspace_names(&self) -> Vec<String> {
        let mut v: Vec<String> = dock::WORKSPACES.iter().map(|s| s.to_string()).collect();
        v.extend(self.saved_workspace_names());
        v
    }

    /// The workspaces the user saved under a new name (built-ins whose changes were saved are
    /// not repeated), in name order.
    pub fn saved_workspace_names(&self) -> Vec<String> {
        self.ui.saved_workspaces.keys().filter(|k| !dock::WORKSPACES.contains(&k.as_str())).cloned().collect()
    }

    /// The open Gradient Editor's draft (`panels::gradient_editor`): what OK would set.
    pub fn gradient_draft(&self) -> &panels::gradient_editor::Draft {
        &self.dialog_state.gradient
    }

    /// The open Gradient Editor's draft, to edit (tests and automation; the editor's own fields
    /// do the same).
    pub fn gradient_draft_mut(&mut self) -> &mut panels::gradient_editor::Draft {
        &mut self.dialog_state.gradient
    }

    /// The open settings dialog's draft and Preview state (`panels::dialogs`): Solid, Camera,
    /// Light and Composition Settings keep what OK would apply here.
    pub fn dialog_state(&self) -> &panels::dialogs::DialogState {
        &self.dialog_state
    }

    /// The open settings dialog's draft, to edit (tests and automation; the dialog's own fields
    /// do the same).
    pub fn dialog_state_mut(&mut self) -> &mut panels::dialogs::DialogState {
        &mut self.dialog_state
    }

    /// Show panel `p` (opening it in its usual place if it is closed), bring it to the front and
    /// give it the focus: Window ▸ `<panel>`.
    pub fn show_panel(&mut self, p: PanelKind) {
        // A maximized frame hides every floating window too, so showing a floating panel ends
        // the maximize as showing another docked one does.
        if self.ui.maximized.is_some_and(|m| m != p) {
            self.ui.maximized = None;
        }
        self.raise_panel(p);
        self.ui.focused = p;
    }

    /// Show the panel `page` is in, on that page, with the focus (Window ▸ Effects then
    /// its Transitions tab).
    pub fn show_page(&mut self, page: dock::Page) {
        panels::pages::set_front(&mut self.ui, page);
        self.show_panel(page.host());
    }

    /// Bring the panel `page` is in to the front, on that page, without moving the focus
    /// (an effect applied shows the Inspector's Effect Controls page).
    pub fn raise_page(&mut self, page: dock::Page) {
        panels::pages::set_front(&mut self.ui, page);
        self.raise_panel(page.host());
    }

    /// Open what panel name `name` names: a panel, or a merged panel's page
    /// ([`panels::pages::resolve`]). `false` for an unknown name.
    pub fn show_named(&mut self, name: &str) -> bool {
        match panels::pages::resolve(name) {
            Some((_, Some(page))) => self.show_page(page),
            Some((p, None)) => self.show_panel(p),
            None => return false,
        }
        true
    }

    /// Bring panel `p` to the front of its group, opening it if it is closed, without moving the
    /// focus (a comp opening brings up its viewer, an effect applied brings up Effect Controls).
    /// A closed panel goes back where it was; one never laid out goes to its usual place: the
    /// Composition panel in the centre with the Layer panel and other viewers (with none of
    /// those left, above the Timeline), Layer and the viewers beside the Composition panel, and
    /// so on.
    pub fn raise_panel(&mut self, p: PanelKind) {
        if !self.ui.dock.is_open(p) {
            let docked = |q: &PanelKind| self.ui.dock.is_docked(*q);
            let near = match p {
                PanelKind::Composition => {
                    self.ui.dock.panels().into_iter().find(|q| matches!(q, PanelKind::Layer | PanelKind::Viewer(_) | PanelKind::Footage) && docked(q))
                }
                PanelKind::Layer | PanelKind::Viewer(_) | PanelKind::Footage => Some(PanelKind::Composition),
                PanelKind::RenderQueue => Some(PanelKind::Timeline),
                PanelKind::EffectControls | PanelKind::History => Some(PanelKind::Project),
                // The Paint and Text panels open beside the Inspector.
                PanelKind::Paint | PanelKind::Character => Some(PanelKind::EffectControls),
                _ => Some(PanelKind::EffectsPresets),
            }
            .filter(|q| self.ui.dock.is_open(*q));
            let mut workspace = self.ui.dock.clone();
            let known = workspace.hidden.iter().any(|(q, _)| *q == p);
            // The Curve Editor's first place (`curve_editor_place`).
            let curve = (p == PanelKind::CurveEditor && !known).then(|| curve_editor_place(&workspace, &self.dock_rects)).flatten();
            let opened = if p == PanelKind::Composition && near.is_none() && !known && self.ui.dock.is_docked(PanelKind::Timeline) {
                workspace
                    .apply(
                        craft_ui::docking::Action::OpenAt {
                            panel: p,
                            anchor: PanelKind::Timeline,
                            placement: craft_ui::docking::Placement::Split(craft_ui::docking::Zone::Top),
                        },
                        dock::permissions,
                    )
                    .map(|_| ())
            } else if let Some((anchor, zone, _)) = curve {
                workspace
                    .apply(craft_ui::docking::Action::OpenAt { panel: p, anchor, placement: craft_ui::docking::Placement::Split(zone) }, dock::permissions)
                    .map(|_| ())
            } else if known {
                workspace.set_visible(p, true, near, dock::permissions)
            } else {
                workspace.apply(craft_ui::docking::Action::Open { panel: p, anchor: near }, dock::permissions).map(|_| ())
            };
            // The Curve Editor's column at its width.
            if opened.is_ok()
                && let Some((_, _, width)) = curve
                && let Some(root) = workspace.layout.root.as_mut()
            {
                size_split_of(root, p, width);
            }
            match opened {
                Ok(()) => self.ui.dock = workspace,
                Err(e) => {
                    self.ui.status = format!("can't open {}: {e}", p.title());
                    return;
                }
            }
        }
        let _ = self.ui.dock.apply(craft_ui::docking::Action::Activate { panel: p }, dock::permissions);
        if self.ui.dock.is_floating(p) {
            self.pending_panel_raise = Some(p);
        }
    }
}

/// Where the Curve Editor opens the first time: a column to the left of the
/// Composition group, 40 % of that group's width (as `dock_rects` drew it last frame) but at least
/// 520 px (560 when the last frame drew no such group); with no Composition docked, to the right
/// of the Timeline at 700 px (next to the Graph Editor). (anchor, side, width of the new column);
/// `None` when neither is docked (it then opens in the usual place).
fn curve_editor_place(workspace: &dock::Workspace, dock_rects: &[(PanelKind, egui::Rect)]) -> Option<(PanelKind, craft_ui::docking::Zone, f32)> {
    use craft_ui::docking::Zone;
    if workspace.is_docked(PanelKind::Composition) {
        let group = workspace.group_of(PanelKind::Composition);
        let group_w = dock_rects.iter().find(|(k, _)| group.contains(k)).map(|(_, r)| r.width());
        return Some((PanelKind::Composition, Zone::Left, group_w.map_or(560.0, |w| (w * 0.4).max(520.0))));
    }
    workspace.is_docked(PanelKind::Timeline).then_some((PanelKind::Timeline, Zone::Right, 700.0))
}

/// Give the split beside `p`'s own tab group (the one it was just opened into) a
/// fixed `width` on `p`'s side. False when no split has such a group.
fn size_split_of(node: &mut dock::Node<PanelKind>, p: PanelKind, width: f32) -> bool {
    let alone = |n: &dock::Node<PanelKind>| matches!(n, dock::Node::Tabs { panels, .. } if panels.as_slice() == [p]);
    let dock::Node::Split { size, first, second, .. } = node else { return false };
    if alone(first) {
        *size = dock::SplitSize::FixedFirst(width);
        true
    } else if alone(second) {
        *size = dock::SplitSize::FixedSecond(width);
        true
    } else {
        size_split_of(first, p, width) || size_split_of(second, p, width)
    }
}

/// Maximize a first window that doesn't fit the screen, which fits it to the space beside the
/// taskbar or dock. The 1680 × 1020 window on a smaller screen is only shrunk to the monitor's
/// size, so with its title bar it ran under the taskbar and cut menus off at the bottom of the
/// screen.
pub(super) fn fit_window(ctx: &egui::Context) {
    let (monitor, window) = ctx.input(|i| (i.viewport().monitor_size, i.viewport().outer_rect.or(i.viewport().inner_rect)));
    if let (Some(monitor), Some(window)) = (monitor, window)
        && overflows_screen(window.size(), monitor)
    {
        ctx.send_viewport_cmd(egui::ViewportCommand::Maximized(true));
    }
}

/// Whether a window `size` leaves no room on a `monitor` for a taskbar or dock (points).
fn overflows_screen(size: egui::Vec2, monitor: egui::Vec2) -> bool {
    const TASKBAR: f32 = 64.0;
    size.x > monitor.x || size.y > monitor.y - TASKBAR
}

#[cfg(test)]
mod fit_window_tests {
    use super::overflows_screen;
    use egui::vec2;

    #[test]
    fn a_window_taller_than_the_screen_beside_its_taskbar_overflows() {
        // The default window on a 1366 × 768 laptop (shrunk to the monitor) and on 1080p.
        assert!(overflows_screen(vec2(1366.0, 799.0), vec2(1366.0, 768.0)));
        assert!(overflows_screen(vec2(1680.0, 1051.0), vec2(1920.0, 1080.0)));
        assert!(!overflows_screen(vec2(1680.0, 1051.0), vec2(2560.0, 1440.0)));
    }
}
