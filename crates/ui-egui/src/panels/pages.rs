//! Panels merged into one. Each of these panels shows the old panels' bodies as tabs
//! (pages) along its top:
//!
//! - **Effects** ([`PanelKind::EffectsPresets`]): Effects, Filters, Transitions, Titles, Sounds & Stickers, My Assets;
//! - **Inspector** ([`PanelKind::EffectControls`]): Effect Controls, Properties;
//! - **Media** ([`PanelKind::Project`]): Project, Media Browser, Metadata;
//! - **Audio** ([`PanelKind::Audio`]): Meters, Mixer;
//! - **Text** ([`PanelKind::Character`]): Character, Paragraph, Align;
//! - **Paint** ([`PanelKind::Paint`]): Paint, Brushes.
//!
//! The old panel names still resolve ([`resolve`]): Window ▸ `<panel>`, the control protocol's
//! `ui.panel.show` and saved shortcuts open the panel on the right page. A saved layout that
//! still names a merged panel loses it on load (`workspace_prune`): the panel it went into is
//! in every built-in workspace or opens from the Window menu.
//!
//! Automation ids: `page.<id>` (a page's tab, [`Page::id`]) and, over the body of a page other
//! than its panel's first, `panel.<OldPanel>` ([`Page::legacy_panel`]), the id the old panel's
//! body had.

use egui::{Rect, Stroke, pos2, vec2};
use serde::{Deserialize, Serialize};

use crate::EffectcraftApp;
use crate::dock::PanelKind;
use crate::state::UiState;

/// A page of a merged panel.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Page {
    Effects,
    /// Colour filters (`filters.rs`).
    Filters,
    Transitions,
    /// Hollistic: the title and lower-third styles (`titles_panel.rs`).
    Titles,
    /// Sound effects and stickers (the Library's first two tabs).
    Library,
    MyAssets,
    EffectControls,
    Properties,
    Project,
    MediaBrowser,
    Metadata,
    Meters,
    Mixer,
    Character,
    Paragraph,
    Align,
    Paint,
    Brushes,
}

/// The height of the page tabs.
pub const STRIP: f32 = 26.0;

impl Page {
    pub const ALL: [Page; 18] = [
        Page::Effects,
        Page::Filters,
        Page::Transitions,
        Page::Titles,
        Page::Library,
        Page::MyAssets,
        Page::EffectControls,
        Page::Properties,
        Page::Project,
        Page::MediaBrowser,
        Page::Metadata,
        Page::Meters,
        Page::Mixer,
        Page::Character,
        Page::Paragraph,
        Page::Align,
        Page::Paint,
        Page::Brushes,
    ];

    /// The panel the page is in.
    pub fn host(self) -> PanelKind {
        match self {
            Page::Effects | Page::Filters | Page::Transitions | Page::Titles | Page::Library | Page::MyAssets => PanelKind::EffectsPresets,
            Page::EffectControls | Page::Properties => PanelKind::EffectControls,
            Page::Project | Page::MediaBrowser | Page::Metadata => PanelKind::Project,
            Page::Meters | Page::Mixer => PanelKind::Audio,
            Page::Character | Page::Paragraph | Page::Align => PanelKind::Character,
            Page::Paint | Page::Brushes => PanelKind::Paint,
        }
    }

    /// The pages of `host`, in tab order (empty for a panel without pages).
    pub fn of(host: PanelKind) -> &'static [Page] {
        match host {
            PanelKind::EffectsPresets => &[Page::Effects, Page::Filters, Page::Transitions, Page::Titles, Page::Library, Page::MyAssets],
            PanelKind::EffectControls => &[Page::EffectControls, Page::Properties],
            PanelKind::Project => &[Page::Project, Page::MediaBrowser, Page::Metadata],
            PanelKind::Audio => &[Page::Meters, Page::Mixer],
            PanelKind::Character => &[Page::Character, Page::Paragraph, Page::Align],
            PanelKind::Paint => &[Page::Paint, Page::Brushes],
            _ => &[],
        }
    }

    /// The tab's text.
    pub fn label(self) -> &'static str {
        match self {
            Page::Effects => "Effects",
            Page::Filters => "Filters",
            Page::Transitions => "Transitions",
            Page::Titles => "Titles",
            Page::Library => "Sounds & Stickers",
            Page::MyAssets => "My Assets",
            Page::EffectControls => "Effect Controls",
            Page::Properties => "Properties",
            Page::Project => "Project",
            Page::MediaBrowser => "Media Browser",
            Page::Metadata => "Metadata",
            Page::Meters => "Meters",
            Page::Mixer => "Mixer",
            Page::Character => "Character",
            Page::Paragraph => "Paragraph",
            Page::Align => "Align",
            Page::Paint => "Paint",
            Page::Brushes => "Brushes",
        }
    }

    /// The tab's automation id is `page.<id>`.
    pub fn id(self) -> &'static str {
        match self {
            Page::Effects => "effects",
            Page::Filters => "filters",
            Page::Transitions => "transitions",
            Page::Titles => "titles",
            Page::Library => "library",
            Page::MyAssets => "myAssets",
            Page::EffectControls => "effectControls",
            Page::Properties => "properties",
            Page::Project => "project",
            Page::MediaBrowser => "mediaBrowser",
            Page::Metadata => "metadata",
            Page::Meters => "meters",
            Page::Mixer => "audioMixer",
            Page::Character => "character",
            Page::Paragraph => "paragraph",
            Page::Align => "align",
            Page::Paint => "paint",
            Page::Brushes => "brushes",
        }
    }

    /// The panel the page was before lite merged it (its `PanelKind` name).
    pub fn legacy_panel(self) -> &'static str {
        match self {
            Page::Effects => "EffectsPresets",
            Page::Filters => "Filters",
            Page::Transitions => "Transitions",
            Page::Titles => "Titles",
            Page::Library => "Library",
            Page::MyAssets => "MyAssets",
            Page::EffectControls => "EffectControls",
            Page::Properties => "Properties",
            Page::Project => "Project",
            Page::MediaBrowser => "MediaBrowser",
            Page::Metadata => "Metadata",
            Page::Meters => "Audio",
            Page::Mixer => "AudioMixer",
            Page::Character => "Character",
            Page::Paragraph => "Paragraph",
            Page::Align => "Align",
            Page::Paint => "Paint",
            Page::Brushes => "Brushes",
        }
    }

    /// The page named `s`: its id, its tab text or its old panel's name ("Transitions",
    /// "audioMixer", "Audio Mixer", "Media Browser"), in any case, with or without spaces.
    pub fn from_name(s: &str) -> Option<Page> {
        let norm = |s: &str| s.to_ascii_lowercase().replace([' ', '_', '-', '&'], "");
        let n = norm(s);
        Self::ALL.iter().copied().find(|p| norm(p.id()) == n || norm(p.label()) == n || norm(p.legacy_panel()) == n)
    }
}

/// What panel name `s` opens: a panel (shown on whatever page it shows), or the page of a merged
/// panel ("Transitions": the Effects panel on its Transitions page).
pub fn resolve(s: &str) -> Option<(PanelKind, Option<Page>)> {
    if let Some(p) = PanelKind::from_name_exact(s) {
        return Some((p, None));
    }
    Page::from_name(s).map(|page| (page.host(), Some(page)))
}

/// The page `host` shows: the one last picked, else its first. `None` for a panel without pages.
pub fn front(ui: &UiState, host: PanelKind) -> Option<Page> {
    let first = Page::of(host).first().copied()?;
    Some(ui.pages.iter().copied().find(|p| p.host() == host).unwrap_or(first))
}

/// Make `page` the one its panel shows.
pub fn set_front(ui: &mut UiState, page: Page) {
    ui.pages.retain(|p| p.host() != page.host());
    ui.pages.push(page);
    if page == Page::Mixer
        && let Some(root) = ui.dock.layout.root.as_mut()
    {
        widen_alone(root, PanelKind::Audio, MIXER_MIN, 0);
    }
}

/// The width the Mixer page needs: one track strip and the Master strip, with their gaps.
pub const MIXER_MIN: f32 = super::audio_mixer::STRIP_W + super::audio_mixer::MASTER_W + 24.0;

/// Widen the fixed-width column that holds only panel `p` to at least `min` points (the Editing
/// workspace's Audio column is sized for the meters). Other layouts are left as they are.
fn widen_alone(node: &mut crate::dock::Node<PanelKind>, p: PanelKind, min: f32, depth: usize) -> bool {
    use crate::dock::{Node, SplitSize};
    if depth > craft_ui::docking::MAX_DEPTH {
        return false;
    }
    let alone = |n: &Node<PanelKind>| matches!(n, Node::Tabs { panels, .. } if panels.as_slice() == [p]);
    let Node::Split { size, first, second, .. } = node else { return false };
    match size {
        SplitSize::FixedFirst(w) if alone(first) => {
            *w = w.max(min);
            true
        }
        SplitSize::FixedSecond(w) if alone(second) => {
            *w = w.max(min);
            true
        }
        _ => widen_alone(first, p, min, depth + 1) || widen_alone(second, p, min, depth + 1),
    }
}

/// Panel `p` has the focus and shows its first page: what "the Project panel has the focus"
/// meant before the merge (Delete in the Media Browser page must not delete project items).
pub fn focused_on(ui: &UiState, p: PanelKind) -> bool {
    ui.focused == p && front(ui, p).is_none_or(|f| Page::of(p).first() == Some(&f))
}

/// Whether the press now under way started on one of the page tabs (last frame's places): a
/// press there changes the page, not what the panel is working on (an open text edit stays).
pub fn press_on_tab(app: &EffectcraftApp, ctx: &egui::Context) -> bool {
    let Some(at) = ctx.input(|i| i.pointer.press_origin().or_else(|| i.pointer.interact_pos())) else { return false };
    app.auto.query("page.").into_iter().any(|e| Rect::from_min_size(pos2(e.rect[0], e.rect[1]), vec2(e.rect[2], e.rect[3])).contains(at))
}

/// How many rows `host`'s tabs take in `width` points, laid out as `show` wraps them (at least 1).
fn tab_rows(ui: &egui::Ui, host: PanelKind, width: f32) -> usize {
    let font = egui::TextStyle::Button.resolve(ui.style());
    let pad = ui.spacing().button_padding.x * 2.0;
    let (mut rows, mut x) = (1usize, 0.0f32);
    for &page in Page::of(host) {
        let w = ui.painter().layout_no_wrap(page.label().to_string(), font.clone(), egui::Color32::WHITE).size().x + pad;
        if x > 0.0 && x + w > width {
            rows += 1;
            x = 0.0;
        }
        x += w + 2.0;
    }
    rows
}

/// Draw `host`'s page tabs over the front page's body. `false` when `host` has no pages.
pub fn show(app: &mut EffectcraftApp, ui: &mut egui::Ui, host: PanelKind, rect: Rect) -> bool {
    let Some(front) = front(&app.ui, host) else { return false };
    let t = app.tokens;
    // Hollistic: the tabs wrap onto more rows when the panel is too narrow for them (the Effects
    // panel's six tabs need about 450 points; the Editing workspace gives it about 400), so no tab
    // ends up hidden under the next panel.
    let rows = tab_rows(ui, host, rect.width() - 10.0);
    let strip = Rect::from_min_size(rect.min, vec2(rect.width(), (STRIP * rows as f32).min(rect.height())));
    ui.painter().rect_filled(strip, 0.0, t.panel_bg);
    let mut picked = None;
    let inner = Rect::from_min_max(pos2(strip.min.x + 6.0, strip.min.y + 2.0), pos2(strip.max.x - 4.0, strip.max.y - 2.0));
    let layout = egui::Layout::left_to_right(egui::Align::Min).with_main_wrap(true);
    let mut child = ui.new_child(egui::UiBuilder::new().max_rect(inner).layout(layout).id_salt(("pages", host.id())));
    child.spacing_mut().item_spacing.y = STRIP - 22.0;
    child.set_clip_rect(strip.intersect(ui.clip_rect()));
    child.spacing_mut().item_spacing.x = 2.0;
    for &page in Page::of(host) {
        let r = child.selectable_label(page == front, page.label());
        app.auto.add(&format!("page.{}", page.id()), r.rect, page.label());
        if r.clicked() {
            picked = Some(page);
        }
    }
    ui.painter().hline(strip.x_range(), strip.max.y - 0.5, Stroke::new(1.0, t.separator));
    if let Some(page) = picked {
        set_front(&mut app.ui, page);
        app.ui.focused = host;
    }
    let page = picked.unwrap_or(front);
    let body = Rect::from_min_max(pos2(rect.min.x, strip.max.y), rect.max);
    if body.height() <= 0.0 {
        return true;
    }
    if Page::of(host).first() != Some(&page) {
        // Out to the frame's edges, as the dock's own `panel.<id>` (the body is drawn 1 point in).
        let frame = Rect::from_min_max(pos2(body.min.x - 1.0, body.min.y), pos2(body.max.x + 1.0, body.max.y + 1.0));
        app.auto.add(&format!("panel.{}", page.legacy_panel()), frame, page.label());
    }
    let mut body_ui = ui.new_child(egui::UiBuilder::new().max_rect(body).id_salt(("page", page.id())));
    body_ui.set_clip_rect(body.intersect(ui.clip_rect()));
    let ui = &mut body_ui;
    match page {
        Page::Effects => super::effects_presets::show(app, ui, body),
        Page::Filters => super::filters::show(app, ui, body),
        Page::Transitions => super::transitions_panel::show(app, ui, body),
        Page::Titles => super::titles_panel::show(app, ui, body),
        Page::Library => super::library::show_page(app, ui, body, false),
        Page::MyAssets => super::library::show_page(app, ui, body, true),
        Page::EffectControls => super::effect_controls::show(app, ui, body),
        Page::Properties => super::properties::show(app, ui, body),
        Page::Project => super::project::show(app, ui, body),
        Page::MediaBrowser => super::media_panels::media_browser(app, ui, body),
        Page::Metadata => super::media_panels::metadata(app, ui, body),
        Page::Meters => super::misc::audio(app, ui, body),
        Page::Mixer => super::audio_mixer::show(app, ui, body),
        Page::Character => super::text_panels::character(app, ui, body),
        Page::Paragraph => super::text_panels::paragraph(app, ui, body),
        Page::Align => super::text_panels::align(app, ui, body),
        Page::Paint => super::paint_panels::paint(app, ui, body),
        Page::Brushes => super::paint_panels::brushes(app, ui, body),
    }
    // Hollistic: the inspector's pick whips, drawn and dropped after its page.
    if host == PanelKind::EffectControls {
        let ctx = ui.ctx().clone();
        super::inspector_whip::finish(app, &ctx);
    }
    true
}

/// Picking the Brush, Clone Stamp or Eraser tool brings up the Paint panel (opening it
/// where it was, or beside the viewer), once per pick.
pub fn open_paint_on_tool(app: &mut EffectcraftApp, ctx: &egui::Context) {
    use crate::state::Tool;
    let id = egui::Id::unique("lite-paint-tool-seen");
    let tool = app.ui.tool;
    let painting = matches!(tool, Tool::Brush | Tool::Clone | Tool::Eraser);
    let was = ctx.data(|d| d.get_temp::<Tool>(id));
    if was == Some(tool) {
        return;
    }
    ctx.data_mut(|d| d.insert_temp(id, tool));
    // The first frame only records the tool: a restored session doesn't open panels on start.
    if was.is_some() && painting {
        app.raise_panel(PanelKind::Paint);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_page_is_in_its_host_and_every_name_resolves() {
        for page in Page::ALL {
            assert!(Page::of(page.host()).contains(&page), "{page:?}");
            assert_eq!(Page::from_name(page.id()), Some(page));
            assert_eq!(Page::from_name(page.label()), Some(page));
        }
        let pages: usize = PanelKind::ALL.iter().map(|p| Page::of(*p).len()).sum();
        assert_eq!(pages, Page::ALL.len());
        // The merged panels' old names open their page.
        for (old, host, page) in [
            ("Transitions", PanelKind::EffectsPresets, Page::Transitions),
            ("library", PanelKind::EffectsPresets, Page::Library),
            ("Properties", PanelKind::EffectControls, Page::Properties),
            ("mediaBrowser", PanelKind::Project, Page::MediaBrowser),
            ("Media Browser", PanelKind::Project, Page::MediaBrowser),
            ("metadata", PanelKind::Project, Page::Metadata),
            ("audioMixer", PanelKind::Audio, Page::Mixer),
            ("Audio Mixer", PanelKind::Audio, Page::Mixer),
            ("paragraph", PanelKind::Character, Page::Paragraph),
            ("align", PanelKind::Character, Page::Align),
            ("brushes", PanelKind::Paint, Page::Brushes),
        ] {
            assert_eq!(resolve(old), Some((host, Some(page))), "{old}");
            assert_eq!(PanelKind::from_name(old), Some(host), "{old}");
        }
        // A panel's own names (old and new) open the panel as it is.
        for (name, host) in [
            ("effectsPresets", PanelKind::EffectsPresets),
            ("Effects & Presets", PanelKind::EffectsPresets),
            ("Effects", PanelKind::EffectsPresets),
            ("effectControls", PanelKind::EffectControls),
            ("Inspector", PanelKind::EffectControls),
            ("project", PanelKind::Project),
            ("Media", PanelKind::Project),
            ("character", PanelKind::Character),
            ("Text", PanelKind::Character),
            ("audio", PanelKind::Audio),
            ("paint", PanelKind::Paint),
        ] {
            assert_eq!(resolve(name), Some((host, None)), "{name}");
        }
    }

    #[test]
    fn picking_a_paint_tool_opens_the_paint_panel_once() {
        use crate::dock::WorkspaceExt as _;
        use crate::state::Tool;
        let mut app = EffectcraftApp::new(effectcraft_engine::Session::default());
        let ctx = egui::Context::default();
        app.ui.tool = Tool::Brush;
        open_paint_on_tool(&mut app, &ctx);
        assert!(!app.ui.dock.is_open(PanelKind::Paint), "a session starting with the Brush doesn't open it");
        for tool in [Tool::Clone, Tool::Eraser, Tool::Brush] {
            app.ui.tool = Tool::Selection;
            open_paint_on_tool(&mut app, &ctx);
            assert!(!app.ui.dock.is_open(PanelKind::Paint));
            app.ui.tool = tool;
            open_paint_on_tool(&mut app, &ctx);
            assert!(app.ui.dock.is_visible(PanelKind::Paint), "{tool:?}");
            // Closed while the tool stays picked, it stays closed.
            app.close_panel(PanelKind::Paint);
            open_paint_on_tool(&mut app, &ctx);
            assert!(!app.ui.dock.is_open(PanelKind::Paint), "{tool:?}");
        }
    }

    #[test]
    fn the_mixer_page_widens_the_editing_audio_column() {
        use crate::dock::{Node, SplitSize};
        fn audio_width(n: &Node<PanelKind>) -> Option<f32> {
            match n {
                Node::Split { size: SplitSize::FixedSecond(w), second, .. } if matches!(second.as_ref(), Node::Tabs { panels, .. } if panels.as_slice() == [PanelKind::Audio]) => {
                    Some(*w)
                }
                Node::Split { first, second, .. } => audio_width(first).or_else(|| audio_width(second)),
                _ => None,
            }
        }
        let mut ui = UiState::default();
        let width = |ui: &UiState| ui.dock.layout.root.as_ref().and_then(audio_width);
        assert_eq!(width(&ui), Some(110.0), "the meters' column");
        set_front(&mut ui, Page::Mixer);
        assert_eq!(width(&ui), Some(MIXER_MIN));
        set_front(&mut ui, Page::Meters);
        assert_eq!(width(&ui), Some(MIXER_MIN), "a column the user widened stays");
    }

    #[test]
    fn the_front_page_is_per_panel_and_focus_on_a_panel_means_its_first_page() {
        let mut ui = UiState::default();
        assert_eq!(front(&ui, PanelKind::Project), Some(Page::Project));
        assert_eq!(front(&ui, PanelKind::Timeline), None);
        set_front(&mut ui, Page::MediaBrowser);
        set_front(&mut ui, Page::Transitions);
        assert_eq!(front(&ui, PanelKind::Project), Some(Page::MediaBrowser));
        assert_eq!(front(&ui, PanelKind::EffectsPresets), Some(Page::Transitions));
        ui.focused = PanelKind::Project;
        assert!(!focused_on(&ui, PanelKind::Project), "the Media Browser page is not the Project panel");
        set_front(&mut ui, Page::Project);
        assert!(focused_on(&ui, PanelKind::Project));
        ui.focused = PanelKind::Timeline;
        assert!(focused_on(&ui, PanelKind::Timeline) && !focused_on(&ui, PanelKind::Project));
    }
}
