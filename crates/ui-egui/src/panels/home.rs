//! The Home screen (shown over the whole workspace at launch and from the Tools bar's Home
//! button). A left rail holds Open Project and the Home / Templates / Learn pages. The Home page
//! starts a project three ways: from footage (the project matches the clips), from a shape
//! (16:9, 9:16, 1:1, 4:3, 4:5, 21:9 with a size and frame rate), or from the recent projects: a
//! filterable table with thumbnails and Name / Opened / Size / Kind columns.
//!
//! Thumbnails: when a project is opened or saved and the viewer has its frame, a 96×54 RGB
//! thumbnail is stored in the config store (`thumb-<hash>.txt`, hex) and shown here.

use std::hash::{Hash, Hasher};
use std::sync::{Arc, Mutex};

use egui::{Align2, Color32, Rect, Sense, Stroke, StrokeKind, pos2, vec2};
use serde::Serialize;
use serde_json::json;

use crate::i18n::{tr, tr_args};
use crate::icons::{self, Icon};
use crate::theme::Tokens;
use crate::{EffectcraftApp, widgets};

pub const THUMB_W: usize = 96;
pub const THUMB_H: usize = 54;

/// One row of the recent projects list.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct RecentEntry {
    pub index: usize,
    pub path: String,
    pub name: String,
    pub folder: String,
    /// Last modified (`2026-10-02 14:05`, UTC), when the file is readable.
    pub modified: Option<String>,
    /// Last modified, Unix seconds.
    pub modified_secs: Option<i64>,
    /// File size in bytes.
    pub size: Option<u64>,
    pub exists: bool,
}

/// The recent projects, most recent first (Settings ▸ General ▸ recent items).
pub fn recent_entries(prefs: &effectcraft_engine::prefs::Prefs) -> Vec<RecentEntry> {
    entries_of(&prefs.recent_projects, true)
}

/// The entries of `paths`; without `look` the files aren't asked for (their dates and sizes are
/// left out and they count as there).
fn entries_of(paths: &[String], look: bool) -> Vec<RecentEntry> {
    paths
        .iter()
        .enumerate()
        .map(|(index, p)| {
            let path = std::path::Path::new(p);
            let meta = if look { std::fs::metadata(path).ok() } else { None };
            let modified_secs = meta
                .as_ref()
                .and_then(|m| m.modified().ok())
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map(|d| i64::try_from(d.as_secs()).unwrap_or(i64::MAX));
            RecentEntry {
                index,
                path: p.clone(),
                name: path.file_stem().map(|n| n.to_string_lossy().to_string()).unwrap_or_else(|| p.clone()),
                folder: path.parent().map(|d| d.to_string_lossy().to_string()).unwrap_or_default(),
                modified: modified_secs.map(format_utc),
                modified_secs,
                size: meta.as_ref().filter(|m| m.is_file()).map(|m| m.len()),
                exists: meta.is_some() || !look,
            }
        })
        .collect()
}

/// Unix seconds → (proleptic Gregorian year, the same wall-clock instant moved into chrono's range
/// by whole 400-year cycles). The Gregorian calendar repeats every 400 years (146_097 days), so
/// month, day and time of day come from chrono and only the year is carried, which keeps every
/// `i64` exact instead of collapsing out-of-range years to the epoch.
fn utc_parts(secs: i64) -> (i64, chrono::NaiveDateTime) {
    use chrono::Datelike;
    let (days, sod) = (secs.div_euclid(86_400), secs.rem_euclid(86_400));
    let (cycles, rest) = (days.div_euclid(146_097), days.rem_euclid(146_097));
    // `rest + 719_163` (1970-01-01 is CE day 719_163) is always a valid CE day, and `sod` < 86_400.
    let date = i32::try_from(rest + 719_163).ok().and_then(chrono::NaiveDate::from_num_days_from_ce_opt);
    let time = u32::try_from(sod).ok().and_then(|s| chrono::NaiveTime::from_num_seconds_from_midnight_opt(s, 0));
    match (date, time) {
        (Some(d), Some(t)) => {
            let y = i128::from(d.year()) + i128::from(cycles) * 400;
            (i64::try_from(y).unwrap_or(if y < 0 { i64::MIN } else { i64::MAX }), d.and_time(t))
        }
        _ => (1970, chrono::NaiveDateTime::default()), // unreachable
    }
}

/// Unix seconds → `YYYY-MM-DD HH:MM` (UTC). Years far outside chrono's own range are preserved
/// (the old hand-rolled conversion kept them) rather than collapsing to the epoch.
pub fn format_utc(secs: i64) -> String {
    let (y, t) = utc_parts(secs);
    // `{:04}` rather than `%Y`, which writes a `+` before years past 9999.
    format!("{y:04}-{}", t.format("%m-%d %H:%M"))
}

/// How long ago `then` was, as the Home screen's Opened column shows it ("3 hours ago", then the
/// date after a week).
pub fn format_ago(now: i64, then: i64) -> String {
    let d = now.saturating_sub(then);
    let plural = |n: i64, one: &str, many: &str| tr_args(if n == 1 { one } else { many }, &[&n]);
    match d {
        i64::MIN..60 => tr("Just now").to_string(),
        60..3_600 => plural(d / 60, "{} minute ago", "{} minutes ago"),
        3_600..86_400 => plural(d / 3_600, "{} hour ago", "{} hours ago"),
        86_400..172_800 => tr("Yesterday").to_string(),
        172_800..604_800 => plural(d / 86_400, "{} day ago", "{} days ago"),
        // The date part: up to the space, not a fixed 10 bytes, so a year past 9999 stays whole.
        _ => format_utc(then).split(' ').next().unwrap_or_default().to_string(),
    }
}

/// A file size as the Home screen shows it (`12 KB`, `3.4 MB`).
pub fn format_size(bytes: u64) -> String {
    let b = bytes as f64;
    if b < 1024.0 {
        format!("{bytes} B")
    } else if b < 1024.0 * 1024.0 {
        format!("{:.0} KB", b / 1024.0)
    } else if b < 1024.0 * 1024.0 * 1024.0 {
        format!("{:.1} MB", b / (1024.0 * 1024.0))
    } else {
        format!("{:.1} GB", b / (1024.0 * 1024.0 * 1024.0))
    }
}

/// The Kind column: what a recent file is, by its extension, in the interface language.
fn kind_of(path: &str) -> &'static str {
    tr(match std::path::Path::new(path).extension().and_then(std::ffi::OsStr::to_str).map(str::to_ascii_lowercase).as_deref() {
        Some("ecproj") => "Hollistic project",
        _ => "Project",
    })
}

/// The config-store name of a project's thumbnail.
pub fn thumb_name(path: &str) -> String {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    path.hash(&mut h);
    format!("thumb-{:016x}.txt", h.finish())
}

/// Downscale an image to a letterboxed THUMB_W×THUMB_H RGB thumbnail (hex text).
pub fn encode_thumb(img: &egui::ColorImage) -> String {
    let [w, h] = img.size;
    let mut out = String::with_capacity(THUMB_W * THUMB_H * 6);
    let k = (THUMB_W as f32 / w.max(1) as f32).min(THUMB_H as f32 / h.max(1) as f32);
    let (dw, dh) = (w as f32 * k, h as f32 * k);
    let (ox, oy) = ((THUMB_W as f32 - dw) / 2.0, (THUMB_H as f32 - dh) / 2.0);
    for y in 0..THUMB_H {
        for x in 0..THUMB_W {
            let (fx, fy) = ((x as f32 + 0.5 - ox) / k, (y as f32 + 0.5 - oy) / k);
            let c = if fx >= 0.0 && fy >= 0.0 && (fx as usize) < w && (fy as usize) < h {
                let p = img.pixels[fy as usize * w + fx as usize];
                [p.r(), p.g(), p.b()]
            } else {
                [0x16, 0x17, 0x1c]
            };
            for v in c {
                out.push_str(&format!("{v:02x}"));
            }
        }
    }
    out
}

/// Decode a stored hex thumbnail, rejecting malformed or non-ASCII text.
pub fn decode_thumb(text: &str) -> Option<egui::ColorImage> {
    let t = text.trim();
    if t.len() != THUMB_W * THUMB_H * 6 || !t.is_ascii() {
        return None;
    }
    let b: Vec<u8> = (0..t.len()).step_by(2).map(|i| u8::from_str_radix(t.get(i..i + 2)?, 16).ok()).collect::<Option<_>>()?;
    let px = b.as_chunks::<3>().0.iter().map(|c| Color32::from_rgb(c[0], c[1], c[2])).collect();
    Some(egui::ColorImage::new([THUMB_W, THUMB_H], px))
}

/// Store the viewer's frame as the open project's thumbnail after it is opened or saved (once per
/// saved revision, when the viewer shows that revision).
pub fn capture_thumbnail(app: &mut EffectcraftApp) {
    let s = &app.session;
    let (Some(path), Some(_)) = (s.path.clone(), s.config.as_ref()) else { return };
    if s.is_dirty() {
        return;
    }
    let key = (path.clone(), s.saved_revision);
    if app.home_thumb_saved.as_ref() == Some(&key) {
        return;
    }
    if app.viewer_shown.as_ref().map(|(_, k)| k.revision) != Some(s.revision) {
        return;
    }
    let Some(img) = app.viewer_exact_pixels() else { return };
    let text = encode_thumb(&img);
    if let Some(c) = &app.session.config
        && let Err(e) = c.write(&thumb_name(&path), &text)
    {
        log::warn!("project thumbnail: {e}");
    }
    app.home_thumbs.remove(&path);
    app.home_thumb_saved = Some(key);
}

fn thumb_texture(app: &mut EffectcraftApp, ctx: &egui::Context, path: &str) -> Option<egui::TextureHandle> {
    if let Some(t) = app.home_thumbs.get(path) {
        return t.clone();
    }
    let tex = app
        .session
        .config
        .as_ref()
        .and_then(|c| c.read(&thumb_name(path)))
        .and_then(|t| decode_thumb(&t))
        .map(|img| ctx.load_texture(format!("home-thumb-{path}"), img, egui::TextureOptions::LINEAR));
    app.home_thumbs.insert(path.to_string(), tex.clone());
    tex
}

/// Width of the Home screen's left rail.
const RAIL_W: f32 = 208.0;

/// The New Project shapes: (label, what it is for, ratio width, ratio height).
pub const ASPECTS: &[(&str, &str, u32, u32)] = &[
    ("16:9", "Widescreen", 16, 9),
    ("9:16", "Vertical", 9, 16),
    ("1:1", "Square", 1, 1),
    ("4:3", "Classic", 4, 3),
    ("4:5", "Portrait", 4, 5),
    ("21:9", "Cinematic", 21, 9),
];
/// The New Project sizes: (label, the short side in pixels).
pub const QUALITIES: &[(&str, u32)] = &[("720p", 720), ("1080p", 1080), ("1440p", 1440), ("4K", 2160)];
/// The New Project frame rates.
pub const FRAME_RATES: &[f64] = &[24.0, 25.0, 30.0, 50.0, 60.0];

/// What the New Project row has selected: indexes into `ASPECTS`, `QUALITIES` and `FRAME_RATES`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, serde::Deserialize)]
pub struct NewProjectChoice {
    pub aspect: usize,
    pub quality: usize,
    pub rate: usize,
}

impl Default for NewProjectChoice {
    /// 16:9, 1080p, 30 fps.
    fn default() -> Self {
        NewProjectChoice { aspect: 0, quality: 1, rate: 2 }
    }
}

impl NewProjectChoice {
    /// The frame size in pixels: the short side is the quality's, the long side follows the shape
    /// (rounded up to an even number, which every video encoder accepts).
    pub fn size(&self) -> (u32, u32) {
        let (rw, rh) = ASPECTS.get(self.aspect).map_or((16, 9), |a| (a.2, a.3));
        let short = QUALITIES.get(self.quality).map_or(1080, |q| q.1);
        let (big, small) = (rw.max(rh), rw.min(rh).max(1));
        let long = (u64::from(short) * u64::from(big)).div_ceil(u64::from(small));
        let long = u32::try_from(long + long % 2).unwrap_or(short);
        if rw >= rh { (long, short) } else { (short, long) }
    }

    pub fn fps(&self) -> f64 {
        FRAME_RATES.get(self.rate).copied().unwrap_or(30.0)
    }

    /// The `project.setup` parameters of this choice: a one-minute sequence to start with.
    pub fn params(&self) -> serde_json::Value {
        let (w, h) = self.size();
        json!({"name": "Sequence 1", "width": w, "height": h, "frameRate": self.fps(), "duration": 60})
    }
}

/// The Recent list as last looked up, and a newer look on its way.
#[derive(Clone, Default)]
struct RecentCache {
    paths: Vec<String>,
    /// When the files were last asked for (egui's seconds).
    at: f64,
    entries: Arc<Vec<RecentEntry>>,
    pending: Option<Arc<Mutex<Option<Vec<RecentEntry>>>>>,
}

/// How often Home looks at the recent files again (seconds).
const RECENT_EVERY: f64 = 5.0;

/// [`recent_entries`] without waiting for the disk: the files are looked at on a thread of their
/// own when the list changes and every few seconds (each frame asked for every file, so one on a
/// sleeping or disconnected drive froze the window).
fn recent_cached(app: &EffectcraftApp, ctx: &egui::Context) -> Arc<Vec<RecentEntry>> {
    let id = egui::Id::unique("home-recent-cache");
    let now = ctx.input(|i| i.time);
    let mut c: RecentCache = ctx.data(|d| d.get_temp(id)).unwrap_or_default();
    let list = &app.session.prefs.recent_projects;
    let changed = c.paths != *list;
    if changed {
        c = RecentCache { paths: list.clone(), at: now, entries: Arc::new(entries_of(list, false)), pending: None };
    }
    let landed = c.pending.as_ref().and_then(|p| p.lock().unwrap_or_else(std::sync::PoisonError::into_inner).take());
    if let Some(entries) = landed {
        c.entries = Arc::new(entries);
        c.pending = None;
        c.at = now;
    }
    if !list.is_empty() && c.pending.is_none() && (changed || now - c.at >= RECENT_EVERY) {
        let slot = Arc::new(Mutex::new(None));
        let (paths, out, wake) = (c.paths.clone(), slot.clone(), ctx.clone());
        let started = std::thread::Builder::new().name("hollistic-recent".into()).spawn(move || {
            let entries = entries_of(&paths, true);
            *out.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(entries);
            wake.request_repaint();
        });
        if started.is_ok() {
            c.pending = Some(slot);
        } else {
            c.entries = Arc::new(entries_of(&c.paths, true));
            c.at = now;
        }
    }
    let entries = c.entries.clone();
    ctx.data_mut(|d| d.insert_temp(id, c));
    entries
}

fn choice_id() -> egui::Id {
    egui::Id::unique("home-new-project-choice")
}

/// Draw the Home screen over `rect` (the whole workspace).
pub fn show(app: &mut EffectcraftApp, ui: &mut egui::Ui, rect: Rect) {
    let t = app.tokens;
    let ctx = ui.ctx().clone();
    let p = ui.painter().with_clip_rect(rect);
    p.rect_filled(rect, 0.0, t.app_bg);
    let mut actions: Vec<(&str, serde_json::Value)> = vec![];
    let rail = Rect::from_min_size(rect.min, vec2(RAIL_W.min(rect.width() * 0.4), rect.height()));
    p.rect_filled(rail, 0.0, t.panel_bg);
    p.line_segment([rail.right_top(), rail.right_bottom()], Stroke::new(1.0, t.separator));
    rail_ui(app, ui, &p, rail, &mut actions);
    let main = Rect::from_min_max(pos2(rail.max.x + 40.0, rect.min.y + 28.0), pos2(rect.max.x - 40.0, rect.max.y - 16.0));
    if app.ui.home_learn {
        super::learn::home_tab(app, ui, main);
    } else if app.ui.home_templates {
        super::templates::home_tab(app, ui, main);
    } else {
        home_page(app, ui, &p, main, &ctx, &mut actions);
    }
    run_actions(app, &ctx, actions);
}

/// The left rail: the product name, Open Project and the pages.
fn rail_ui(app: &mut EffectcraftApp, ui: &mut egui::Ui, p: &egui::Painter, rail: Rect, actions: &mut Vec<(&'static str, serde_json::Value)>) {
    let t = app.tokens;
    let x0 = rail.min.x + 16.0;
    let w = rail.width() - 32.0;
    let mut y = rail.min.y + 22.0;
    p.text(pos2(x0, y + 10.0), Align2::LEFT_CENTER, "Hollistic", Tokens::semibold(20.0), t.tab_text_active);
    p.text(pos2(x0, y + 32.0), Align2::LEFT_CENTER, format!("Version {}", env!("CARGO_PKG_VERSION")), Tokens::ui(11.0), t.text_faint);
    y += 60.0;
    let r = Rect::from_min_size(pos2(x0, y), vec2(w, 34.0));
    if widgets::text_button(ui, r, tr("Open Project…"), false, &t, egui::Id::unique(("home", "file.open"))).clicked() {
        actions.push(("file.open", json!({})));
    }
    app.auto.add("home.file.open", r, "Open Project…");
    y += 52.0;
    let page = if app.ui.home_learn {
        2
    } else if app.ui.home_templates {
        1
    } else {
        0
    };
    for (k, (label, icon)) in [("Home", Icon::Home), ("Templates", Icon::Grid), ("Learn", Icon::Sparkle)].into_iter().enumerate() {
        let r = Rect::from_min_size(pos2(rail.min.x + 8.0, y), vec2(rail.width() - 16.0, 34.0));
        let resp = ui.interact(r, egui::Id::unique(("home-tab", label)), Sense::click());
        let on = page == k;
        if on || resp.hovered() {
            p.rect_filled(r, 6.0, if on { t.row_selected } else { t.hover });
        }
        let col = if on { t.tab_text_active } else { t.text_dim };
        icons::paint(p, Rect::from_center_size(pos2(r.min.x + 20.0, r.center().y), vec2(16.0, 16.0)), icon, col);
        p.text(pos2(r.min.x + 40.0, r.center().y), Align2::LEFT_CENTER, tr(label), Tokens::medium(13.0), col);
        app.auto.add(&format!("home.tab.{}", label.to_ascii_lowercase()), r, label);
        if resp.clicked() {
            app.ui.home_learn = k == 2;
            app.ui.home_templates = k == 1;
        }
        y += 38.0;
    }
    // The setup guide, at the bottom of the rail.
    let r = Rect::from_min_size(pos2(x0, (rail.max.y - 50.0).max(y + 12.0)), vec2(w, 32.0));
    if widgets::text_button(ui, r, tr("Set Up AI Features…"), false, &t, egui::Id::unique(("home", "setup.guide"))).clicked() {
        super::addons::open(app, super::addons::Mode::Guide);
    }
    app.auto.add("home.setupGuide", r, "Set Up AI Features…");
}

/// One of the large start tiles: an icon, a title and a line saying what it does.
fn start_tile(app: &mut EffectcraftApp, ui: &mut egui::Ui, p: &egui::Painter, r: Rect, id: &str, icon: Icon, title: &str, note: &str, primary: bool) -> bool {
    let t = app.tokens;
    let resp = ui.interact(r, egui::Id::unique(("home-tile", id)), Sense::click());
    let fill = match (primary, resp.hovered()) {
        (true, true) => t.accent,
        (true, false) => t.accent.gamma_multiply(0.85),
        (false, true) => t.hover,
        (false, false) => t.panel_bg,
    };
    p.rect_filled(r, 10.0, fill);
    if !primary {
        p.rect_stroke(r, 10.0, Stroke::new(1.0, if resp.hovered() { t.accent } else { t.separator }), StrokeKind::Inside);
    }
    let (fg, sub) = if primary { (Color32::WHITE, Color32::from_white_alpha(215)) } else { (t.text, t.text_dim) };
    let ir = Rect::from_center_size(pos2(r.min.x + 34.0, r.center().y), vec2(36.0, 36.0));
    p.rect_filled(ir, 8.0, if primary { Color32::from_white_alpha(40) } else { t.accent.gamma_multiply(0.18) });
    icons::paint(p, ir.shrink(9.0), icon, if primary { Color32::WHITE } else { t.accent });
    let text = p.with_clip_rect(r.shrink(4.0));
    text.text(pos2(ir.max.x + 14.0, r.center().y - 9.0), Align2::LEFT_CENTER, tr(title), Tokens::semibold(14.0), fg);
    text.text(pos2(ir.max.x + 14.0, r.center().y + 10.0), Align2::LEFT_CENTER, tr(note), Tokens::ui(11.5), sub);
    app.auto.add(&format!("home.{id}"), r, title);
    resp.clicked()
}

/// A selectable pill (the Size and Frame rate rows): its right edge, and whether it was clicked.
fn chip(app: &mut EffectcraftApp, ui: &mut egui::Ui, p: &egui::Painter, at: egui::Pos2, id: &str, label: &str, on: bool) -> (f32, bool) {
    let t = app.tokens;
    let fg = if on { Color32::WHITE } else { t.text };
    let g = p.layout_no_wrap(label.to_string(), Tokens::medium(12.0), fg);
    let r = Rect::from_min_size(at, vec2(g.size().x + 26.0, 28.0));
    let resp = ui.interact(r, egui::Id::unique(("home-chip", id)), Sense::click());
    p.rect_filled(
        r,
        14.0,
        if on {
            t.accent
        } else if resp.hovered() {
            t.hover
        } else {
            t.field_bg
        },
    );
    p.galley(pos2(r.min.x + 13.0, r.center().y - g.size().y / 2.0), g, fg);
    app.auto.add(&format!("home.{id}"), r, label);
    (r.max.x, resp.clicked())
}

/// The New Project block: shape cards, then the size and frame-rate pills and Create. Returns the y below it.
fn new_project_ui(
    app: &mut EffectcraftApp,
    ui: &mut egui::Ui,
    p: &egui::Painter,
    (x0, w, mut y): (f32, f32, f32),
    ctx: &egui::Context,
    actions: &mut Vec<(&'static str, serde_json::Value)>,
) -> f32 {
    let t = app.tokens;
    let mut choice: NewProjectChoice = ctx.data_mut(|d| d.get_persisted(choice_id())).unwrap_or_default();
    let before = choice;
    p.text(pos2(x0, y + 10.0), Align2::LEFT_CENTER, tr("New project"), Tokens::semibold(17.0), t.tab_text_active);
    y += 34.0;
    // Shape cards: each shows its outline in proportion.
    let gap = 10.0;
    let n = ASPECTS.len() as f32;
    let cw = ((w - gap * (n - 1.0)) / n).clamp(84.0, 150.0);
    let ch = 104.0;
    for (k, (label, hint, rw, rh)) in ASPECTS.iter().enumerate() {
        let r = Rect::from_min_size(pos2(x0 + k as f32 * (cw + gap), y), vec2(cw, ch));
        let resp = ui.interact(r, egui::Id::unique(("home-aspect", *label)), Sense::click());
        let on = choice.aspect == k;
        p.rect_filled(
            r,
            8.0,
            if on {
                t.row_selected
            } else if resp.hovered() {
                t.hover
            } else {
                t.panel_bg
            },
        );
        p.rect_stroke(r, 8.0, Stroke::new(if on { 2.0 } else { 1.0 }, if on || resp.hovered() { t.accent } else { t.separator }), StrokeKind::Inside);
        let fit = (48.0 / *rw as f32).min(40.0 / *rh as f32);
        let shape = Rect::from_center_size(pos2(r.center().x, r.min.y + 34.0), vec2(*rw as f32 * fit, *rh as f32 * fit));
        p.rect_filled(shape, 3.0, if on { t.accent } else { t.accent.gamma_multiply(0.35) });
        p.text(pos2(r.center().x, r.min.y + 70.0), Align2::CENTER_CENTER, *label, Tokens::semibold(13.0), if on { t.tab_text_active } else { t.text });
        p.with_clip_rect(r.shrink(3.0)).text(pos2(r.center().x, r.min.y + 88.0), Align2::CENTER_CENTER, tr(hint), Tokens::ui(11.0), t.text_faint);
        app.auto.add(&format!("home.aspect.{label}"), r, label);
        if resp.clicked() {
            choice.aspect = k;
        }
        if resp.double_clicked() {
            actions.push(("project.setup", choice.params()));
        }
    }
    y += ch + 16.0;
    // Size and frame rate.
    p.text(pos2(x0, y + 14.0), Align2::LEFT_CENTER, tr("Size"), Tokens::ui(12.0), t.text_dim);
    let mut x = x0 + 44.0;
    for (k, (label, _)) in QUALITIES.iter().enumerate() {
        let (right, clicked) = chip(app, ui, p, pos2(x, y), &format!("quality.{label}"), label, choice.quality == k);
        if clicked {
            choice.quality = k;
        }
        x = right + 6.0;
    }
    x += 22.0;
    p.text(pos2(x, y + 14.0), Align2::LEFT_CENTER, tr("Frame rate"), Tokens::ui(12.0), t.text_dim);
    x += 76.0;
    for (k, fps) in FRAME_RATES.iter().enumerate() {
        let label = format!("{fps:.0} fps");
        let (right, clicked) = chip(app, ui, p, pos2(x, y), &format!("rate.{fps:.0}"), &label, choice.rate == k);
        if clicked {
            choice.rate = k;
        }
        x = right + 6.0;
    }
    y += 44.0;
    let (pw, ph) = choice.size();
    let create = Rect::from_min_size(pos2(x0, y), vec2(170.0, 36.0));
    if widgets::text_button(ui, create, tr("Create project"), true, &t, egui::Id::unique(("home", "create"))).clicked() {
        actions.push(("project.setup", choice.params()));
    }
    app.auto.add("home.create", create, "Create project");
    let summary = format!("{pw} × {ph} · {:.0} fps", choice.fps());
    p.text(pos2(create.max.x + 14.0, create.center().y), Align2::LEFT_CENTER, &summary, Tokens::ui(12.5), t.text_dim);
    app.auto.add("home.create.summary", Rect::from_min_size(pos2(create.max.x + 14.0, create.min.y), vec2(150.0, 36.0)), &summary);
    // Any other size, rate, length or track count: the full Project Setup dialog.
    let custom = Rect::from_min_size(pos2(create.max.x + 176.0, y + 3.0), vec2(124.0, 30.0));
    if widgets::text_button(ui, custom, tr("Custom size…"), false, &t, egui::Id::unique(("home", "app.projectSetup"))).clicked() {
        actions.push(("app.projectSetup", json!({})));
    }
    app.auto.add("home.app.projectSetup", custom, "Custom size…");
    if choice != before {
        ctx.data_mut(|d| d.insert_persisted(choice_id(), choice));
    }
    y + 36.0
}

/// The Home page: start from footage, a new project by shape, and the recent projects.
fn home_page(
    app: &mut EffectcraftApp,
    ui: &mut egui::Ui,
    p: &egui::Painter,
    area: Rect,
    ctx: &egui::Context,
    actions: &mut Vec<(&'static str, serde_json::Value)>,
) {
    let t = app.tokens;
    // The whole page scrolls: on a small screen the recent projects start near its bottom edge.
    let page = Rect::from_min_max(area.min, pos2(area.max.x + 12.0, area.max.y));
    let scroll = widgets::PanelScroll::begin(ui, egui::Id::unique("home-scroll"), page);
    // (the outlines of the cards at the left edge are drawn just outside the page)
    let scroll_offset = scroll.offset;
    let clipped = p.with_clip_rect(Rect::from_min_max(pos2(page.min.x - 4.0, page.min.y), page.max).intersect(p.clip_rect()));
    let p = &clipped;
    let (x0, w) = (area.min.x, area.width().min(scroll.content.width()));
    let mut y = area.min.y - scroll.offset;
    p.text(pos2(x0, y + 14.0), Align2::LEFT_CENTER, tr("What would you like to make?"), Tokens::semibold(24.0), t.tab_text_active);
    y += 46.0;
    // Start tiles. The Filmora tile shows when this build has the importer.
    let mut tiles: Vec<(&'static str, Icon, &str, &str, bool)> =
        vec![("file.import", Icon::Footage, "Start from media", "Pick your clips; the project matches them", true)];
    if effectcraft_engine::commands::find("file.importFilmora").is_some() {
        tiles.push(("file.importFilmora", Icon::Folder, "Open a Filmora project", "Bring in a .wfp timeline", false));
    }
    tiles.push(("file.openDemoProject", Icon::Play, "Try the demo project", "Look around with sample content", false));
    let gap = 12.0;
    let tw = ((w - gap * (tiles.len() as f32 - 1.0)) / tiles.len() as f32).clamp(150.0, 330.0);
    for (k, (id, icon, title, note, primary)) in tiles.into_iter().enumerate() {
        let r = Rect::from_min_size(pos2(x0 + k as f32 * (tw + gap), y), vec2(tw, 72.0));
        if start_tile(app, ui, p, r, id, icon, title, note, primary) {
            // The picked footage becomes a sequence of its size, rate and length.
            actions.push((id, if id == "file.import" { json!({"newSequence": true}) } else { json!({}) }));
        }
    }
    y += 72.0 + 30.0;
    y = new_project_ui(app, ui, p, (x0, w, y), ctx, actions) + 30.0;

    // Recent: heading, filter, clear.
    p.text(pos2(x0, y + 12.0), Align2::LEFT_CENTER, tr("Recent"), Tokens::semibold(17.0), t.tab_text_active);
    let entries = recent_cached(app, ctx);
    let fid = egui::Id::unique("home-filter");
    let mut filter: String = ctx.data(|d| d.get_temp(fid)).unwrap_or_default();
    let fr = Rect::from_min_size(pos2(x0 + w - 240.0, y), vec2(240.0, 26.0));
    // Hollistic: with no recent files, no filter and no column headings: the friendly empty state.
    if !entries.is_empty() {
        widgets::search_field(ui, fr, &mut filter, tr("Filter recent files"), &t);
        app.auto.add("home.filter", fr, "Filter recent files");
    }
    ctx.data_mut(|d| d.insert_temp(fid, filter.clone()));
    if !entries.is_empty() {
        let cr = Rect::from_min_size(pos2(fr.min.x - 96.0, y + 3.0), vec2(84.0, 20.0));
        let resp = ui.interact(cr, egui::Id::unique("home-clear-recent"), Sense::click());
        p.text(cr.right_center(), Align2::RIGHT_CENTER, tr("Clear list"), Tokens::ui(11.5), if resp.hovered() { t.text } else { t.text_faint });
        app.auto.add("home.clearRecent", cr, "Clear Recent Projects");
        if resp.clicked() {
            actions.push(("file.clearRecent", json!({})));
        }
    }
    y += 42.0;
    // Column headings (Name / Opened / Size / Kind, as in After Effects).
    let (opened_x, size_x, kind_x) = (x0 + w * 0.52, x0 + w * 0.68, x0 + w * 0.80);
    if !entries.is_empty() {
        for (label, x) in [("NAME", x0 + 76.0), ("OPENED", opened_x), ("SIZE", size_x), ("KIND", kind_x)] {
            p.text(pos2(x, y), Align2::LEFT_CENTER, tr(label), Tokens::medium(10.5), t.text_faint);
        }
        y += 12.0;
        p.line_segment([pos2(x0, y), pos2(x0 + w, y)], Stroke::new(1.0, t.separator));
    } else {
        y += 12.0;
    }
    y += 4.0;
    let q = filter.trim().to_lowercase();
    let shown: Vec<&RecentEntry> =
        entries.iter().filter(|e| q.is_empty() || e.name.to_lowercase().contains(&q) || e.folder.to_lowercase().contains(&q)).collect();
    if shown.is_empty() {
        // Lower down when there is room, always whole.
        let c = pos2(area.center().x, (y + 90.0).min(area.max.y - scroll.offset - 74.0).max(y + 26.0));
        icons::paint(p, Rect::from_center_size(c, vec2(40.0, 40.0)), Icon::Folder, t.text_faint);
        let (head, sub) = if entries.is_empty() {
            ("No projects yet", "Start a new project above, or open the demo project to look around.")
        } else {
            ("No recent files match the filter", "Try another name or folder.")
        };
        p.text(c + vec2(0.0, 40.0), Align2::CENTER_CENTER, tr(head), Tokens::semibold(14.0), t.text);
        p.text(c + vec2(0.0, 62.0), Align2::CENTER_CENTER, tr(sub), Tokens::ui(12.0), t.text_faint);
        y = c.y + 72.0;
    }
    let now = web_time::SystemTime::now().duration_since(web_time::UNIX_EPOCH).map_or(0, |d| i64::try_from(d.as_secs()).unwrap_or(i64::MAX));
    let row_h = 48.0;
    for e in shown {
        let r = Rect::from_min_size(pos2(x0, y), vec2(w, row_h - 2.0));
        if r.min.y > area.max.y || r.max.y < area.min.y {
            y += row_h;
            continue;
        }
        let resp = ui.interact(r, egui::Id::unique(("home-recent", e.index)), Sense::click()).on_hover_text(&e.path);
        if resp.hovered() {
            p.rect_filled(r, 6.0, t.hover);
        }
        let tr = Rect::from_min_size(pos2(r.min.x + 6.0, r.center().y - 18.0), vec2(64.0, 36.0));
        match thumb_texture(app, ctx, &e.path) {
            Some(tex) => {
                p.image(tex.id(), tr, Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)), Color32::WHITE);
            }
            None => {
                p.rect_filled(tr, 3.0, t.field_bg);
                icons::paint(p, Rect::from_center_size(tr.center(), vec2(16.0, 16.0)), Icon::Comp, t.text_faint);
            }
        }
        p.rect_stroke(tr, 3.0, Stroke::new(1.0, t.separator), StrokeKind::Inside);
        let name_clip = p.with_clip_rect(Rect::from_min_max(pos2(tr.max.x + 6.0, r.min.y), pos2(opened_x - 12.0, r.max.y)));
        name_clip.text(
            pos2(tr.max.x + 6.0, r.center().y - 8.0),
            Align2::LEFT_CENTER,
            &e.name,
            Tokens::medium(13.0),
            if e.exists { t.tab_text_active } else { t.text_dim },
        );
        let sub = if e.exists { e.folder.clone() } else { format!("{} {}", e.folder, crate::i18n::tr("(missing)")) };
        name_clip.text(pos2(tr.max.x + 6.0, r.center().y + 9.0), Align2::LEFT_CENTER, sub, Tokens::ui(11.0), t.text_faint);
        let cell = |x: f32, x1: f32, text: String| {
            p.with_clip_rect(Rect::from_min_max(pos2(x, r.min.y), pos2(x1 - 8.0, r.max.y))).text(
                pos2(x, r.center().y),
                Align2::LEFT_CENTER,
                text,
                Tokens::ui(12.0),
                t.text_dim,
            );
        };
        cell(opened_x, size_x, e.modified_secs.map(|m| format_ago(now, m)).unwrap_or_else(|| "—".into()));
        cell(size_x, kind_x, e.size.map(format_size).unwrap_or_else(|| "—".into()));
        cell(kind_x, r.max.x, kind_of(&e.path).to_string());
        app.auto.add(&format!("home.recent.{}", e.index), r, &e.path);
        if resp.clicked() {
            actions.push(("file.openRecent", json!({"index": e.index})));
        }
        // right-click a recent project: open it and add captions.
        crate::widgets::context_menu(&resp, |ui| {
            if ui.button(crate::i18n::tr("Open")).clicked() {
                actions.push(("file.openRecent", json!({"index": e.index})));
                ui.close();
            }
            if ui.button(crate::i18n::tr("Open and Add Captions")).clicked() {
                actions.push(("captions.openRecent", json!({"index": e.index})));
                ui.close();
            }
        });
        y += row_h;
    }
    scroll.end(ui, &mut app.auto, "home.scroll", y + scroll_offset - area.min.y, &t);
}

/// Run the commands the Home screen's buttons and recent files asked for, and leave Home once one
/// opened something (not while a dialog it opened waits, nor when only the list changed).
fn run_actions(app: &mut EffectcraftApp, ctx: &egui::Context, actions: Vec<(&str, serde_json::Value)>) {
    for (id, params) in actions {
        // Open and Add Captions: the project opens, then the Auto Captions popover.
        if id == "captions.openRecent" {
            match crate::panels::captions::open_recent(app, ctx, params) {
                Err(e) => app.ui.status = e,
                Ok(true) => app.ui.start_screen = false,
                Ok(false) => {}
            }
            continue;
        }
        let before = (app.session.path.clone(), app.session.revision);
        match crate::menus::invoke(app, ctx, id, params) {
            Err(e) => app.ui.status = e,
            // A picked file that asks how to import it (Photoshop, PDF, numbered stills):
            // its form follows the import out of Home, which nothing would close afterwards.
            Ok(r) if id == "file.import" && r.get("dialog").is_some() => app.ui.start_screen = false,
            // Asking to save the open project first: Home stays until it is answered.
            Ok(r) if crate::menus::waits_on_dialog(&r) => {}
            // Leave Home unless only the list changed or a file dialog was cancelled.
            Ok(r) => {
                // A background import (`job`) changes nothing until it ends, but wasn't cancelled.
                let cancelled = matches!(id, "file.open" | "file.import" | "file.importFilmora")
                    && r.get("job").is_none()
                    && (app.session.path.clone(), app.session.revision) == before;
                if id != "file.clearRecent" && !cancelled {
                    app.ui.start_screen = false;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn non_ascii_thumbnail_is_rejected_without_panicking() {
        let malformed = format!("aé{}", "0".repeat(THUMB_W * THUMB_H * 6 - 3));
        assert!(decode_thumb(&malformed).is_none());
    }

    #[test]
    fn recent_list_comes_from_settings() {
        let mut prefs = effectcraft_engine::prefs::Prefs::default();
        prefs.push_recent("/projects/a/Alpha.ecproj");
        prefs.push_recent("/projects/b/Beta.ecproj");
        let e = recent_entries(&prefs);
        assert_eq!(e.len(), 2);
        assert_eq!((e[0].name.as_str(), e[0].folder.as_str(), e[0].index), ("Beta", "/projects/b", 0));
        assert_eq!(e[1].name, "Alpha");
        assert!(!e[0].exists && e[0].modified.is_none());
        // A real file has a date.
        let dir = std::env::temp_dir().join(format!("ec-home-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let f = dir.join("Real.ecproj");
        std::fs::write(&f, "{}").unwrap();
        prefs.push_recent(&f.to_string_lossy());
        let e = recent_entries(&prefs);
        assert!(e[0].exists && e[0].modified.as_ref().is_some_and(|d| d.len() == 16), "{:?}", e[0]);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn dates_and_thumbnails() {
        assert_eq!(format_utc(0), "1970-01-01 00:00");
        assert_eq!(format_utc(1_790_000_000), "2026-09-21 14:13");
        assert_eq!(format_utc(951_782_400), "2000-02-29 00:00");
        // Years far outside chrono's own range are preserved (the old hand-rolled conversion kept
        // them), including negatives and the i64 extremes, rather than collapsing to the epoch.
        assert_eq!(format_utc(10_000_000_000_000), "318857-05-20 17:46");
        assert_eq!(format_utc(-10_000_000_000_000), "-314918-08-13 06:13");
        assert_eq!(format_utc(i64::MAX), "292277026596-12-04 15:30");
        assert_eq!(format_utc(i64::MIN), "-292277022657-01-27 08:29");
        let img = egui::ColorImage::new([200, 100], vec![Color32::from_rgb(10, 200, 30); 200 * 100]);
        let text = encode_thumb(&img);
        let back = decode_thumb(&text).unwrap();
        assert_eq!(back.size, [THUMB_W, THUMB_H]);
        // Letterboxed: the middle is the image, the top row is the background (2:1 into 16:9).
        assert_eq!(back.pixels[THUMB_H / 2 * THUMB_W + THUMB_W / 2], Color32::from_rgb(10, 200, 30));
        assert_ne!(back.pixels[THUMB_W / 2], Color32::from_rgb(10, 200, 30));
        assert!(decode_thumb("abc").is_none());
        assert_ne!(thumb_name("/a.ecproj"), thumb_name("/b.ecproj"));
    }

    #[test]
    fn opened_and_size_columns() {
        let now = 1_790_000_000;
        assert_eq!(format_ago(now, now - 5), "Just now");
        assert_eq!(format_ago(now, now - 60), "1 minute ago");
        assert_eq!(format_ago(now, now - 3 * 3_600), "3 hours ago");
        assert_eq!(format_ago(now, now - 90_000), "Yesterday");
        assert_eq!(format_ago(now, now - 3 * 86_400), "3 days ago");
        assert_eq!(format_ago(now, now - 30 * 86_400), "2026-08-22");
        assert_eq!(format_ago(now, now + 100), "Just now");
        assert_eq!((format_size(900), format_size(13_000), format_size(3_500_000)), ("900 B".into(), "13 KB".into(), "3.3 MB".into()));
        assert_eq!((kind_of("/a/B.ecproj"), kind_of("c.AEP"), kind_of("x")), ("Hollistic project", "Project", "Project"));
        // After a week it is the date, whole even for a five-digit year.
        assert_eq!(format_ago(i64::MAX, 253_402_300_800), "10000-01-01");
    }

    /// The New Project shapes give the usual frame sizes, always even.
    #[test]
    fn new_project_sizes_follow_the_shape_and_quality() {
        let size = |aspect: &str, quality: &str| {
            let a = ASPECTS.iter().position(|x| x.0 == aspect).unwrap();
            let q = QUALITIES.iter().position(|x| x.0 == quality).unwrap();
            NewProjectChoice { aspect: a, quality: q, rate: 2 }.size()
        };
        assert_eq!(size("16:9", "1080p"), (1920, 1080));
        assert_eq!(size("9:16", "1080p"), (1080, 1920));
        assert_eq!(size("1:1", "1080p"), (1080, 1080));
        assert_eq!(size("4:3", "1080p"), (1440, 1080));
        assert_eq!(size("4:5", "1080p"), (1080, 1350));
        assert_eq!(size("21:9", "1080p"), (2520, 1080));
        assert_eq!(size("16:9", "720p"), (1280, 720));
        assert_eq!(size("16:9", "4K"), (3840, 2160));
        assert_eq!(size("9:16", "4K"), (2160, 3840));
        for a in 0..ASPECTS.len() {
            for q in 0..QUALITIES.len() {
                let (w, h) = NewProjectChoice { aspect: a, quality: q, rate: 0 }.size();
                assert!(w % 2 == 0 && h % 2 == 0, "{w}x{h}");
            }
        }
        // An out-of-range choice (an old saved one) falls back instead of panicking.
        let odd = NewProjectChoice { aspect: 99, quality: 99, rate: 99 };
        assert_eq!((odd.size(), odd.fps()), ((1920, 1080), 30.0));
        // The default makes a 1080p 30 fps sequence the engine accepts.
        let mut s = effectcraft_engine::Session::default();
        s.execute("project.setup", NewProjectChoice::default().params()).unwrap();
        let c = s.active_comp().unwrap();
        assert_eq!((c.width, c.height), (1920, 1080));
    }

    #[test]
    fn home_screen_registers_its_controls() {
        let mut s = effectcraft_engine::Session::default();
        s.prefs.push_recent("/projects/Alpha.ecproj");
        let mut app = EffectcraftApp::new(s);
        let ctx = egui::Context::default();
        crate::theme::install(&ctx, &app.tokens, crate::i18n::language(&app));
        ctx.run_ui(Default::default(), |_| {}).textures_delta.clear();
        ctx.run_ui(Default::default(), |ui| {
            app.auto.begin_frame();
            show(&mut app, ui, Rect::from_min_size(pos2(0.0, 0.0), vec2(1200.0, 800.0)));
        })
        .textures_delta
        .clear();
        for id in [
            "home.file.open",
            "home.file.openDemoProject",
            "home.recent.0",
            "home.filter",
            "home.file.import",
            "home.aspect.16:9",
            "home.aspect.9:16",
            "home.aspect.4:3",
            "home.aspect.1:1",
            "home.quality.1080p",
            "home.rate.30",
            "home.create",
            "home.app.projectSetup",
            "home.tab.home",
            "home.tab.templates",
            "home.tab.learn",
        ] {
            assert!(app.auto.find(id).is_some(), "{id}");
        }
    }

    /// Hollistic: with no recent files, Home shows the empty state, not a filter and column headings.
    #[test]
    fn an_empty_recent_list_shows_no_filter() {
        let mut app = EffectcraftApp::new(effectcraft_engine::Session::default());
        app.session.prefs.recent_projects.clear();
        let ctx = egui::Context::default();
        crate::theme::install(&ctx, &app.tokens, crate::i18n::language(&app));
        ctx.run_ui(Default::default(), |_| {}).textures_delta.clear();
        ctx.run_ui(Default::default(), |ui| {
            app.auto.begin_frame();
            show(&mut app, ui, Rect::from_min_size(pos2(0.0, 0.0), vec2(1200.0, 800.0)));
        })
        .textures_delta
        .clear();
        assert!(app.auto.find("home.create").is_some());
        assert!(app.auto.find("home.filter").is_none() && app.auto.find("home.clearRecent").is_none());
    }

    #[test]
    fn learn_tab_lists_and_starts_tutorials() {
        let mut app = EffectcraftApp::new(effectcraft_engine::Session::default());
        app.ui.start_screen = true;
        app.ui.home_learn = true;
        let ctx = egui::Context::default();
        crate::theme::install(&ctx, &app.tokens, crate::i18n::language(&app));
        let frame = |app: &mut EffectcraftApp| {
            ctx.run_ui(Default::default(), |ui| {
                app.auto.begin_frame();
                show(app, ui, Rect::from_min_size(pos2(0.0, 0.0), vec2(1200.0, 800.0)));
                crate::panels::learn::coach(app, ui.ctx());
            })
            .textures_delta
            .clear();
        };
        frame(&mut app);
        frame(&mut app);
        for t in effectcraft_engine::learn::tutorials() {
            assert!(app.auto.find(&format!("home.learn.{}.start", t.id)).is_some(), "{}", t.id);
        }
        assert!(app.auto.find("home.recent.0").is_none());
        // Start through the session (as the Start button does); the coach card appears.
        app.session.execute("learn.start", json!({"id": "animate-title"})).unwrap();
        app.ui.start_screen = false;
        frame(&mut app);
        frame(&mut app);
        for id in ["learn.coach", "learn.showMe", "learn.next", "learn.close"] {
            assert!(app.auto.find(id).is_some(), "{id}");
        }
        // Show me performs the step and the coach moves on.
        app.session.execute("learn.step", json!({"action": "showMe"})).unwrap();
        assert_eq!(app.session.learn.as_ref().unwrap().step, 1);
        assert!(app.session.active_comp().is_some());
    }
}
