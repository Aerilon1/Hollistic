use super::{EffectcraftApp, Tokens, json, theme};

/// The editor's GPU budgets' per mille last logged ([`EffectcraftApp::apply_prefs`]).
static LOGGED_PERMILLE: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(1000);

impl EffectcraftApp {
    /// Apply changed settings: theme and brightness, label colours, tool tips, preview caches.
    pub fn apply_prefs(&mut self, ctx: &egui::Context) {
        // Sync with System re-applies when the system appearance changes (the host wakes the UI;
        // nothing polls).
        let system = if self.session.prefs.appearance.appearance_mode == "auto" { self.system_light(ctx) } else { None };
        // The physical-core read landed after launch: the core reserve applies now.
        #[cfg(not(target_arch = "wasm32"))]
        if self.frames.take_reserve_landed() {
            self.apply_hardware_allowance();
        }
        if self.applied_prefs == Some((self.session.prefs_revision, system)) {
            return;
        }
        self.applied_prefs = Some((self.session.prefs_revision, system));
        let p = &self.session.prefs;
        self.ui.theme = theme::ThemeKind::from_name(p.appearance.resolved_theme(system)).unwrap_or_default();
        self.tokens = Tokens::from_prefs(p, self.ui.theme);
        theme::apply_visuals(ctx, &self.tokens);
        ctx.set_theme(theme::theme_preference(&p.appearance.appearance_mode, self.ui.theme.is_light()));
        let tips = p.general.show_tool_tips;
        ctx.all_styles_mut(|s| s.interaction.tooltip_delay = if tips { 0.5 } else { f32::INFINITY });
        // Settings ▸ Appearance ▸ UI Scale. egui's own Ctrl+= / Ctrl+- / Ctrl+0 zoom stays
        // off: Ctrl+0 is Window ▸ Project, and the scale is a setting.
        ctx.options_mut(|o| o.zoom_with_keyboard = false);
        ctx.set_zoom_factor(p.appearance.ui_scale as f32 / 100.0);
        self.ui.cache_when_idle = p.previews.cache_frames_when_idle;
        self.frames.set_proxy_scale(crate::frames::frames_passes::proxy_scale(&p.previews.proxy_prerender_resolution));
        self.ui.viewer.fast_preview = p.previews.fast_previews;
        self.frames.set_budget(self.session.cache_budgets().preview); // Hollistic: parked while an export runs
        self.apply_hardware_allowance();
    }

    /// The hardware allowance's editor side: the preview render threads (CPU %)
    /// and the editor's GPU budgets within the VRAM allowance. Automatic keeps today's sizes.
    fn apply_hardware_allowance(&mut self) {
        let a = self.session.hardware.current();
        #[cfg(not(target_arch = "wasm32"))]
        {
            // Automatic on 12 threads or fewer: the frame pool holds a whole core back.
            self.frames.set_core_reserved(a.render_reserved(effectcraft_engine::sysinfo::cpu_cores()));
            self.frames.set_threads(a.render_threads(effectcraft_engine::sysinfo::cpu_cores()));
        }
        let defaults = effectcraft_engine::render::ai::editor_vram();
        let permille = a.editor_vram_permille(defaults);
        // Logged when the editor's budgets follow a small card under Automatic.
        if a.is_automatic() && permille < 1000 && LOGGED_PERMILLE.swap(permille, std::sync::atomic::Ordering::Relaxed) != permille {
            let card = a.vram.map_or(0.0, effectcraft_engine::hardware::gb1);
            log::info!("hardware: the editor's GPU budgets are {permille} ‰ of their defaults on the {card} GB card (Automatic)");
        }
        // Hollistic: on a machine with little RAM the GPU caches are capped too (they commit
        // system memory beside the video memory: the GPU path held 2.3-2.6 GB more than the CPU's).
        let cap = effectcraft_engine::hardware::gpu_cache_cap(self.session.sys_memory.map(|m| m.total));
        if let Some(g) = &self.gpu {
            g.context().set_upload_cap(cap);
            g.context().scale_editor_budgets(permille);
        }
        let frames_gpu = effectcraft_gpu::scaled_budgets((crate::frames::GPU_BUDGET, 0), permille).0;
        let frames_gpu = cap.map_or(frames_gpu, |c| frames_gpu.min(c));
        // Hollistic: on a small card shared with the AI the editor yields to its jobs: what it keeps
        // meanwhile (the yielded upload cache and pool, plus the viewer's GPU frames) is what the
        // worker is told to plan with. Nothing yields without a compositor or on a big card.
        let keeps = self.gpu.as_ref().filter(|_| a.editor_yields()).map(|g| {
            let d = g.context().editor_defaults_split();
            let (upload, pool) = effectcraft_gpu::yielded_budgets(d, permille, effectcraft_engine::render::ai::AI_YIELD_PERMILLE);
            let upload = cap.map_or(upload, |c| upload.min(c));
            (upload + pool + frames_gpu) as u64
        });
        effectcraft_engine::render::ai::set_editor_yield(keeps);
        if frames_gpu != self.applied_frames_gpu {
            self.applied_frames_gpu = frames_gpu;
            self.frames.set_gpu_budget(frames_gpu);
        }
    }

    /// Change settings from the UI (applied next frame and saved).
    pub fn set_pref(&mut self, key: &str, value: serde_json::Value) -> Result<(), String> {
        self.session.prefs.set(key, value)?;
        self.session.prefs_changed();
        self.session.save_prefs();
        Ok(())
    }

    /// Show theme `k`: the appearance mode becomes its family's (Dark or Light), and `k` that
    /// family's theme.
    pub fn set_theme(&mut self, ctx: &egui::Context, k: theme::ThemeKind) {
        if let Err(e) = self.set_pref("appearance.theme", json!(k.name())) {
            self.ui.status = e;
        }
        self.apply_prefs(ctx);
    }

    /// The system appearance: light (`Some(true)`), dark, or unknown. The host's answer (the Linux
    /// desktop portal) wins over egui's, which Wayland compositors often leave empty.
    pub fn system_light(&self, ctx: &egui::Context) -> Option<bool> {
        self.hooks.system_theme.as_ref().and_then(|read| read(ctx)).or_else(|| ctx.system_theme()).map(|t| t == egui::Theme::Light)
    }

    /// The Tools bar's appearance button (`view.theme.toggle`): Sync with System, then Light, then
    /// Dark, then Sync with System again. The light and dark theme choices are kept.
    pub fn cycle_appearance(&mut self, ctx: &egui::Context) {
        let next = match self.session.prefs.appearance.appearance_mode.as_str() {
            "auto" => "light",
            "light" => "dark",
            _ => "auto",
        };
        if let Err(e) = self.set_pref("appearance.appearanceMode", json!(next)) {
            self.ui.status = e;
        }
        self.apply_prefs(ctx);
    }
}

#[cfg(test)]
mod appearance_tests {
    use super::*;
    use crate::menus;
    use crate::theme::ThemeKind;

    fn app() -> EffectcraftApp {
        EffectcraftApp::new(effectcraft_engine::Session::default())
    }

    /// The Tools bar's appearance button: Sync with System, Light, Dark, then Sync with System
    /// again, showing the saved theme of each family without losing either choice.
    #[test]
    fn appearance_button_cycles_modes_without_losing_theme_choices() {
        let ctx = egui::Context::default();
        let mut app = app();
        app.hooks.system_theme = Some(Box::new(|_| Some(egui::Theme::Dark)));
        app.set_pref("appearance.darkTheme", json!("darker")).unwrap();
        app.apply_prefs(&ctx);
        assert_eq!(app.ui.theme, ThemeKind::Darker);
        for (mode, shown) in [("auto", ThemeKind::Darker), ("light", ThemeKind::Light), ("dark", ThemeKind::Darker), ("auto", ThemeKind::Darker)] {
            menus::invoke(&mut app, &ctx, "view.theme.toggle", json!({})).unwrap();
            assert_eq!(app.session.prefs.appearance.appearance_mode, mode);
            assert_eq!(app.ui.theme, shown, "{mode}");
            assert_eq!(app.tokens.kind, shown);
            assert_eq!(app.session.prefs.appearance.dark_theme, "darker");
            assert_eq!(app.session.prefs.appearance.light_theme, "light");
        }
    }

    /// Sync with System follows the host's answer (the Linux portal) when it changes, and falls
    /// back to Dark when nothing reports a system appearance.
    #[test]
    fn auto_follows_a_stubbed_system_theme() {
        use std::sync::{Arc, Mutex};
        let ctx = egui::Context::default();
        let mut app = app();
        let system = Arc::new(Mutex::new(Some(egui::Theme::Light)));
        let read = Arc::clone(&system);
        app.hooks.system_theme = Some(Box::new(move |_| *read.lock().unwrap_or_else(std::sync::PoisonError::into_inner)));
        app.set_pref("appearance.appearanceMode", json!("auto")).unwrap();
        app.apply_prefs(&ctx);
        assert_eq!(app.ui.theme, ThemeKind::Light);
        *system.lock().unwrap() = Some(egui::Theme::Dark);
        app.apply_prefs(&ctx);
        assert_eq!(app.ui.theme, ThemeKind::Dark, "a system change applies without a settings change");
        *system.lock().unwrap() = None;
        app.apply_prefs(&ctx);
        assert_eq!(app.ui.theme, ThemeKind::Dark);
        // A fixed mode ignores the system.
        *system.lock().unwrap() = Some(egui::Theme::Light);
        app.set_pref("appearance.appearanceMode", json!("dark")).unwrap();
        app.apply_prefs(&ctx);
        assert_eq!(app.ui.theme, ThemeKind::Dark);
    }

    /// Sync with System leaves egui's theme preference at System, so egui never gives the native
    /// window an appearance of its own (on macOS that stops system appearance changes reaching
    /// the app); egui's light and dark styles both carry the resolved theme. Fixed modes
    /// pin the window to their family.
    #[test]
    fn auto_mode_leaves_the_native_window_following_the_system() {
        let ctx = egui::Context::default();
        let mut app = app();
        app.hooks.system_theme = Some(Box::new(|_| Some(egui::Theme::Light)));
        app.set_pref("appearance.appearanceMode", json!("auto")).unwrap();
        app.apply_prefs(&ctx);
        assert_eq!(app.ui.theme, ThemeKind::Light);
        assert_eq!(ctx.options(|o| o.theme_preference), egui::ThemePreference::System);
        for theme in [egui::Theme::Light, egui::Theme::Dark] {
            assert_eq!(ctx.style_of(theme).visuals.panel_fill, app.tokens.panel_bg, "{theme:?}");
        }
        // egui asks the window to follow the system, never to take Light or Dark.
        let mut out = ctx.run_ui(egui::RawInput::default(), |_| {});
        out.textures_delta.clear();
        let cmds = out.viewport_output.values().flat_map(|v| v.commands.iter()).collect::<Vec<_>>();
        assert!(!cmds.iter().any(|c| matches!(c, egui::ViewportCommand::SetTheme(t) if t != &egui::SystemTheme::SystemDefault)), "{cmds:?}");
        for (mode, pref) in [("light", egui::ThemePreference::Light), ("dark", egui::ThemePreference::Dark)] {
            app.set_pref("appearance.appearanceMode", json!(mode)).unwrap();
            app.apply_prefs(&ctx);
            assert_eq!(ctx.options(|o| o.theme_preference), pref, "{mode}");
            assert_eq!(ctx.global_style().visuals.panel_fill, app.tokens.panel_bg, "{mode}");
        }
    }

    /// Picking a theme (`view.theme.*`, `ui.set {theme}`) fixes the mode to its family.
    #[test]
    fn picking_a_theme_fixes_its_mode() {
        let ctx = egui::Context::default();
        let mut app = app();
        app.set_pref("appearance.appearanceMode", json!("auto")).unwrap();
        menus::invoke(&mut app, &ctx, "view.theme.light", json!({})).unwrap();
        assert_eq!(app.session.prefs.appearance.appearance_mode, "light");
        assert_eq!(app.ui.theme, ThemeKind::Light);
        menus::invoke(&mut app, &ctx, "view.theme.darker", json!({})).unwrap();
        assert_eq!(app.session.prefs.appearance.appearance_mode, "dark");
        assert_eq!(app.session.prefs.appearance.dark_theme, "darker");
        assert_eq!(app.ui.theme, ThemeKind::Darker);
    }
}

/// What applying the settings does on a small card.
#[cfg(test)]
mod lowend_tests {
    use super::*;

    const GIB: u64 = 1 << 30;

    /// Automatic on a 6 GB card the worker measured: the viewer's GPU frames take 375 ‰ of their
    /// 1 GiB; a 16 GB card keeps them whole.
    #[test]
    fn a_small_card_scales_the_viewers_gpu_frames_under_automatic() {
        use effectcraft_engine::hardware::{HardwareFacts, resolve};
        let ctx = egui::Context::default();
        for (gib, want) in [(6, crate::frames::GPU_BUDGET * 375 / 1000), (16, crate::frames::GPU_BUDGET)] {
            let mut app = EffectcraftApp::new(effectcraft_engine::Session::default());
            let facts = HardwareFacts { vram_total: Some(gib * GIB), ram_total: Some(32 * GIB), cores: 8, cuda: true, ..Default::default() };
            app.session.hardware.allowance = Some(resolve(&app.session.prefs.hardware, 6, &facts));
            app.apply_prefs(&ctx);
            assert_eq!(app.applied_frames_gpu, want, "{gib} GB");
        }
    }
}
