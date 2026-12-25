//! Hollistic: what is left of the Look browser. The browser popup,
//! its rendered thumbnails and the hover preview are gone; the Filters grid (`filter:<id>`) is
//! the place for colour looks now. What stays:
//! - **Look ▾** in an effect's header (Effect Controls), only for an effect with looks (the
//!   audio visualisers', the EQ presets, the user's own and single-effect presets): a plain list,
//!   a click runs `effect.applyLook`; the header menu's **Look ▸** lists the same.
//! - The caption theme strip ([`strip_with`]) and its **More…** grid ([`more_popup`]), used by the
//!   caption Style panel and the Auto Captions popover. A tile shows the theme's colours as a
//!   drawn sample, not a render.
//!
//! Looks come from `looks.list`, cached for a few seconds. Automation ids:
//! `effectControls.effect.<uid>.look` (the button), `looks.tile.<id>` (a row or tile),
//! `looks.strip.prev` / `.next`, `looks.more.<id>`, and `<prefix>.<id>` for a strip's tiles.

use std::sync::Arc;

use egui::{Align2, Color32, Rect, RichText, Sense, Stroke, Ui, pos2, vec2};
use serde_json::{Value, json};

use crate::i18n::tr;
use crate::theme::Tokens;
use crate::{EffectcraftApp, widgets};

/// The commands a panel collects while it draws (Effect Controls' own list).
pub type Actions = Vec<(String, Value)>;

/// `looks.list`'s kind of an effect's settings.
pub const EFFECT_LOOK: &str = "effectLook";
/// `looks.list`'s kind of a caption theme.
pub const CAPTION_THEME: &str = "captionTheme";

const POPUP_W: f32 = 300.0;
/// A strip tile's width.
const TILE_W: f32 = 104.0;
/// The name row under a tile's sample.
const NAME_H: f32 = 20.0;
const GAP: f32 = 6.0;
/// The header button's width; [`reserve`] adds the gap before Reset.
const BUTTON_W: f32 = 50.0;
const REFRESH_SECS: f64 = 3.0;

// ---------------------------------------------------------------- the listing

/// A caption theme's colours, for its tile.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Swatch {
    pub text: Color32,
    pub stroke: Option<Color32>,
    pub boxed: Option<Color32>,
    pub active: Option<Color32>,
}

/// One row of `looks.list`.
#[derive(Clone, Debug, PartialEq)]
pub struct Row {
    pub id: String,
    pub name: String,
    /// `effectLook` or `captionTheme`.
    pub kind: String,
    pub effect: Option<String>,
    pub favourite: bool,
    /// A caption theme's colours (filled in by [`listing`]).
    pub swatch: Option<Swatch>,
}

impl Row {
    fn from_json(v: &Value) -> Option<Row> {
        Some(Row {
            id: v["id"].as_str()?.to_string(),
            name: v["name"].as_str()?.to_string(),
            kind: v["kind"].as_str().unwrap_or(EFFECT_LOOK).to_string(),
            effect: v["effect"].as_str().map(str::to_string),
            favourite: v["favourite"].as_bool().unwrap_or(false),
            swatch: None,
        })
    }
}

/// `looks.list`'s answer.
#[derive(Debug, Default)]
pub struct Listing {
    pub rows: Vec<Row>,
    /// The recently applied ids, newest first.
    pub recent: Vec<String>,
}

impl Listing {
    pub fn parse(v: &Value) -> Listing {
        Listing {
            rows: v["looks"].as_array().map(|a| a.iter().filter_map(Row::from_json).collect()).unwrap_or_default(),
            recent: v["recent"].as_array().map(|a| a.iter().filter_map(Value::as_str).map(str::to_string).collect()).unwrap_or_default(),
        }
    }

    /// The effect looks of effect `effect` (a match id).
    pub fn for_effect(&self, effect: &str) -> Vec<&Row> {
        self.of_kind(EFFECT_LOOK, Some(effect))
    }

    /// The looks of `kind`, of one effect when `effect` is given.
    pub fn of_kind(&self, kind: &str, effect: Option<&str>) -> Vec<&Row> {
        self.rows.iter().filter(|r| r.kind == kind && effect.is_none_or(|e| r.effect.as_deref() == Some(e))).collect()
    }

    pub fn has_effect_looks(&self, effect: &str) -> bool {
        self.rows.iter().any(|r| r.kind == EFFECT_LOOK && r.effect.as_deref() == Some(effect))
    }
}

#[derive(Clone)]
struct Cached {
    at: f64,
    pass: u64,
    listing: Arc<Listing>,
}

fn cache_id() -> egui::Id {
    egui::Id::unique("looks-listing")
}

fn dirty_id() -> egui::Id {
    egui::Id::unique("looks-listing-dirty")
}

/// The cached listing, if any (no refresh).
pub fn cached(ctx: &egui::Context) -> Option<Arc<Listing>> {
    ctx.data(|d| d.get_temp::<Cached>(cache_id())).map(|c| c.listing)
}

/// Forget the cached listing: the next [`listing`] reads `looks.list` again (from the next pass
/// on: the command it follows runs at the end of the frame).
pub fn invalidate(ctx: &egui::Context) {
    let pass = ctx.cumulative_pass_nr();
    ctx.data_mut(|d| d.insert_temp(dirty_id(), pass));
}

fn colour(c: [f32; 4]) -> Color32 {
    let b = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
    Color32::from_rgba_unmultiplied(b(c[0]), b(c[1]), b(c[2]), b(c[3]))
}

/// The colours of caption theme `id` (`None`: not a theme the library has).
fn swatch(app: &EffectcraftApp, id: &str) -> Option<Swatch> {
    use effectcraft_engine::project::caption_theme::{ActiveKind, BoxKind, Fill};
    let theme = effectcraft_engine::looks::find_caption_theme(app.session.config.as_deref(), id)?.caption_theme().ok()?;
    let text = match &theme.fill {
        Fill::Solid(c) => colour(*c),
        Fill::Gradient { stops, .. } => stops.first().map_or(Color32::WHITE, |(_, c)| colour(*c)),
    };
    let stroke = (theme.stroke.width > 0.0).then(|| colour(theme.stroke.colour));
    let boxed = (theme.background.kind != BoxKind::None).then(|| {
        let mut c = theme.background.colour;
        c[3] *= (theme.background.opacity / 100.0).clamp(0.0, 1.0) as f32;
        colour(c)
    });
    let active = (theme.active.kind != ActiveKind::None).then(|| colour(theme.active.colour));
    Some(Swatch { text, stroke, boxed, active })
}

/// `looks.list` for every look, read again every few seconds and after [`invalidate`].
pub fn listing(app: &mut EffectcraftApp, ctx: &egui::Context) -> Arc<Listing> {
    let now = ctx.input(|i| i.time);
    let pass = ctx.cumulative_pass_nr();
    let dirty: Option<u64> = ctx.data(|d| d.get_temp(dirty_id()));
    if let Some(c) = ctx.data(|d| d.get_temp::<Cached>(cache_id()))
        && (now - c.at).abs() < REFRESH_SECS
        && dirty.is_none_or(|p| c.pass > p)
    {
        return c.listing;
    }
    let mut l = match app.session.execute("looks.list", json!({})) {
        Ok(v) => Listing::parse(&v),
        Err(e) => {
            log::debug!("looks.list: {e}");
            Listing::default()
        }
    };
    for r in l.rows.iter_mut().filter(|r| r.kind == CAPTION_THEME) {
        r.swatch = swatch(app, &r.id);
    }
    let listing = Arc::new(l);
    ctx.data_mut(|d| d.insert_temp(cache_id(), Cached { at: now, pass, listing: listing.clone() }));
    listing
}

// ---------------------------------------------------------------- the effect header

fn pop_id(uid: u64) -> egui::Id {
    egui::Id::unique(("ec-look-pop", uid))
}

/// Room the header reserves left of Reset for the button: 0 when the effect has no looks.
pub fn reserve(app: &mut EffectcraftApp, ctx: &egui::Context, effect: &str) -> f32 {
    if listing(app, ctx).has_effect_looks(effect) { BUTTON_W + 4.0 } else { 0.0 }
}

/// **Look ▾** in the header of effect instance `uid` on layer `layer`, with its list: drawn only
/// when the effect has looks, at `rx` (the left edge [`reserve`] made room for).
#[allow(clippy::too_many_arguments)]
pub fn header_button(app: &mut EffectcraftApp, ui: &mut Ui, bp: &egui::Painter, r: Rect, rx: f32, layer: u64, uid: u64, effect: &str, actions: &mut Actions) {
    let ctx = ui.ctx().clone();
    let all = listing(app, &ctx);
    if !all.has_effect_looks(effect) {
        return;
    }
    let t = app.tokens;
    let look = Rect::from_min_size(pos2(rx, r.center().y - 9.0), vec2(BUTTON_W, 18.0));
    let resp = ui.interact(look, egui::Id::unique(("ec-look", uid)), Sense::click());
    bp.text(look.center(), Align2::CENTER_CENTER, format!("{} ▾", tr("Look")), Tokens::ui(11.5), if resp.hovered() { t.hot_text } else { t.text_dim });
    app.auto.add(&format!("effectControls.effect.{uid}.look"), look, "Look");
    let open = pop_id(uid).with("open");
    let is_open = ctx.data(|d| d.get_temp::<bool>(open)).unwrap_or(false);
    if resp.clicked() {
        ctx.data_mut(|d| d.insert_temp(open, !is_open));
    }
    if !ctx.data(|d| d.get_temp::<bool>(open)).unwrap_or(false) {
        return;
    }
    let rows = all.for_effect(effect);
    let screen = ctx.content_rect();
    let pos = pos2(look.min.x.min(screen.right() - POPUP_W - 16.0).max(screen.left() + 4.0), look.max.y + 2.0);
    let picked = widgets::popup_list_below(ui, pop_id(uid), pos, look, rows.len(), 0, |ui| {
        ui.set_min_width(180.0);
        let mut out = None;
        for row in &rows {
            let b = ui.button(&row.name);
            app.auto.add(&format!("looks.tile.{}", row.id), b.rect, &row.name);
            if b.clicked() {
                out = Some(row.id.clone());
            }
        }
        out
    });
    if let Some(id) = picked {
        actions.push(("effect.applyLook".into(), json!({"layer": layer, "effect": uid, "look": id})));
        invalidate(&ctx);
    }
}

/// **Look ▸** in an effect header's context menu: the effect's looks. Nothing for an effect
/// without looks. Reads the listing the header already cached.
pub fn context_menu(ui: &mut Ui, layer: u64, uid: u64, effect: &str, actions: &mut Actions) {
    // An audio visualiser's line across the frame (`effect.fitToFrame`).
    if effectcraft_engine::effects::visualiser::WITH_SOURCE.contains(&effect) && ui.button("Fit to Frame Width").clicked() {
        actions.push(("effect.fitToFrame".into(), json!({"layer": layer, "effect": uid})));
        ui.close();
    }
    let ctx = ui.ctx().clone();
    let Some(all) = cached(&ctx) else { return };
    if !all.has_effect_looks(effect) {
        return;
    }
    ui.menu_button(tr("Look"), |ui| {
        ui.set_min_width(180.0);
        for r in all.for_effect(effect) {
            if ui.button(&r.name).clicked() {
                actions.push(("effect.applyLook".into(), json!({"layer": layer, "effect": uid, "look": r.id})));
                invalidate(&ctx);
                ui.close();
            }
        }
    });
}

// ---------------------------------------------------------------- caption theme tiles

/// Draw one tile in `rect` (clipped to `p`): a sample of the theme's colours over the name.
/// Returns whether it was clicked.
fn tile(app: &EffectcraftApp, ui: &mut Ui, p: &egui::Painter, rect: Rect, row: &Row, scope: &str) -> bool {
    let t = app.tokens;
    let vis = rect.intersect(p.clip_rect());
    if !vis.is_positive() {
        return false;
    }
    let resp = ui.interact(vis, egui::Id::unique(("looks-tile", scope, &row.id)), Sense::click());
    p.rect_filled(rect, 4.0, if resp.hovered() { t.hover } else { t.field_bg });
    p.rect_stroke(rect, 4.0, Stroke::new(1.0, t.field_border), egui::StrokeKind::Inside);
    let img = Rect::from_min_max(rect.min + vec2(1.0, 1.0), pos2(rect.max.x - 1.0, rect.max.y - NAME_H));
    p.rect_filled(img, 3.0, Color32::from_gray(0x4c));
    if let Some(s) = row.swatch {
        let font = Tokens::semibold((img.height() * 0.36).clamp(10.0, 20.0));
        let at = img.center();
        let words = if s.active.is_some() { "Aa Bb" } else { "Aa" };
        let size = p.layout_no_wrap(words.into(), font.clone(), s.text).size();
        if let Some(b) = s.boxed {
            p.rect_filled(Rect::from_center_size(at, size + vec2(10.0, 4.0)), 3.0, b);
        }
        let left = pos2(at.x - size.x / 2.0, at.y);
        let draw = |p: &egui::Painter, text: &str, x: f32, c: Color32| {
            if let Some(sc) = s.stroke {
                for d in [vec2(-1.0, 0.0), vec2(1.0, 0.0), vec2(0.0, -1.0), vec2(0.0, 1.0)] {
                    p.text(pos2(x, left.y) + d, Align2::LEFT_CENTER, text, font.clone(), sc);
                }
            }
            p.text(pos2(x, left.y), Align2::LEFT_CENTER, text, font.clone(), c)
        };
        let first = draw(p, "Aa ", left.x, s.text);
        if let Some(a) = s.active {
            draw(p, "Bb", first.max.x, a);
        }
    }
    widgets::text_fit(p, pos2(rect.min.x + 8.0, rect.max.y - NAME_H / 2.0), Align2::LEFT_CENTER, &row.name, Tokens::ui(12.0), rect.width() - 12.0, t.text);
    resp.clicked()
}

/// How a [`strip_with`] shows its looks.
#[derive(Clone, Debug, Default)]
pub struct StripOpts<'a> {
    /// The look in use (outlined).
    pub current: Option<&'a str>,
    /// Only this many: the recently used first, then the favourites, then the rest (0: all).
    pub most_used: usize,
    /// The automation id of a tile is `<prefix>.<look id>` (empty: `looks.tile`); two strips on
    /// screen at once keep their own ids and scroll.
    pub prefix: &'a str,
}

/// The offset that brings tile `i` (of width [`TILE_W`], `step` apart) into a strip
/// `view` wide, moving `off` as little as possible.
fn scroll_to_show(off: f32, i: usize, step: f32, view: f32) -> f32 {
    let (a, b) = (i as f32 * step, i as f32 * step + TILE_W);
    if a < off {
        a
    } else if b > off + view {
        b - view
    } else {
        off
    }
}

/// The looks a strip of `n` tiles shows: recent first, then the favourites, then
/// the library's order.
fn most_used(rows: Vec<Row>, recent: &[String], n: usize) -> Vec<Row> {
    if n == 0 {
        return rows;
    }
    let mut out: Vec<Row> = vec![];
    let ids = recent.iter().filter_map(|id| rows.iter().find(|r| &r.id == id)).chain(rows.iter().filter(|r| r.favourite)).chain(rows.iter());
    for r in ids {
        if out.len() < n && !out.iter().any(|o| o.id == r.id) {
            out.push(r.clone());
        }
    }
    out
}

/// A look picked in More… that isn't among the `n` most used joins the strip, first.
fn with_current(mut rows: Vec<Row>, every: &[Row], current: Option<&str>, n: usize) -> Vec<Row> {
    if let Some(cur) = current.filter(|c| n > 0 && !rows.iter().any(|r| r.id == *c))
        && let Some(r) = every.iter().find(|r| r.id == cur)
    {
        rows.insert(0, r.clone());
        rows.truncate(n);
    }
    rows
}

/// The looks of `kind` (of one `effect` when given) as one row of tiles in `rect`, scrolled with
/// ‹ ›; a click on a tile calls `on_pick` (the caption theme gallery and the Auto Captions
/// popover's themes).
pub fn strip_with(app: &mut EffectcraftApp, ui: &mut Ui, rect: Rect, kind: &str, effect: Option<&str>, opts: &StripOpts, on_pick: &mut dyn FnMut(&Row)) {
    let ctx = ui.ctx().clone();
    let t = app.tokens;
    let all = listing(app, &ctx);
    let every: Vec<Row> = all.of_kind(kind, effect).into_iter().cloned().collect();
    let rows = with_current(most_used(every.clone(), &all.recent, opts.most_used), &every, opts.current, opts.most_used);
    let key = egui::Id::unique(("looks-strip", kind, effect, opts.prefix));
    let btn = 20.0;
    let left = Rect::from_min_size(rect.min, vec2(btn, rect.height()));
    let right = Rect::from_min_size(pos2(rect.max.x - btn, rect.min.y), vec2(btn, rect.height()));
    let inner = Rect::from_min_max(pos2(left.max.x + 2.0, rect.min.y), pos2(right.min.x - 2.0, rect.max.y));
    let step = TILE_W + GAP;
    let max_off = (rows.len() as f32 * step - GAP - inner.width()).max(0.0);
    let mut off: f32 = ctx.data(|d| d.get_temp(key)).unwrap_or(0.0);
    // When the look in use changes, scroll the strip so its tile is in view.
    let cur_key = key.with("current");
    let shown_cur: Option<String> = ctx.data(|d| d.get_temp(cur_key)).unwrap_or(None);
    let cur_now = opts.current.map(str::to_string);
    if shown_cur != cur_now {
        if let Some(i) = opts.current.and_then(|c| rows.iter().position(|r| r.id == c)) {
            off = scroll_to_show(off, i, step, inner.width());
        }
        ctx.data_mut(|d| d.insert_temp(cur_key, cur_now));
    }
    if widgets::text_button(ui, left, "‹", false, &t, key.with("prev")).clicked() {
        off -= step;
    }
    if widgets::text_button(ui, right, "›", false, &t, key.with("next")).clicked() {
        off += step;
    }
    app.auto.add("looks.strip.prev", left, "Previous");
    app.auto.add("looks.strip.next", right, "Next");
    let off = off.clamp(0.0, max_off);
    ctx.data_mut(|d| d.insert_temp(key, off));
    let p = ui.painter().with_clip_rect(inner);
    let h = rect.height().min((TILE_W * 9.0 / 16.0).round() + NAME_H);
    for (i, row) in rows.iter().enumerate() {
        let tr_ = Rect::from_min_size(pos2(inner.min.x + i as f32 * step - off, inner.center().y - h / 2.0), vec2(TILE_W, h));
        if tr_.max.x < inner.min.x || tr_.min.x > inner.max.x {
            continue;
        }
        let prefix = if opts.prefix.is_empty() { "looks.tile" } else { opts.prefix };
        let picked = tile(app, ui, &p, tr_, row, prefix);
        app.auto.add(&format!("{prefix}.{}", row.id), tr_.intersect(inner), &row.name);
        if opts.current == Some(row.id.as_str()) {
            p.rect_stroke(tr_, 4.0, Stroke::new(2.0, t.accent), egui::StrokeKind::Inside);
        }
        if picked {
            on_pick(row);
        }
    }
}

/// "More…" of a strip: every look of `kind` in a grid under `anchor` (`current`
/// outlined), open while `id`'s `open` flag is set ([`open_more`]). The look clicked, once (the
/// popup closes).
pub fn more_popup(app: &mut EffectcraftApp, ui: &mut Ui, id: egui::Id, anchor: Rect, kind: &str, current: Option<&str>) -> Option<Row> {
    let ctx = ui.ctx().clone();
    if !ctx.data(|d| d.get_temp::<bool>(id.with("open"))).unwrap_or(false) {
        return None;
    }
    let t = app.tokens;
    let all = listing(app, &ctx);
    let rows = all.of_kind(kind, None);
    let cols = 3;
    let w = 3.0 * TILE_W + 2.0 * GAP;
    let th = (TILE_W * 9.0 / 16.0).round() + NAME_H;
    let screen = ctx.content_rect();
    let pos = pos2(anchor.min.x.min(screen.right() - w - 16.0).max(screen.left() + 4.0), anchor.max.y + 2.0);
    widgets::popup_list(ui, id, pos, anchor, rows.len().div_ceil(cols) * 3, 0, |ui| {
        ui.set_width(w);
        let p = ui.painter().clone();
        let mut out = None;
        for chunk in rows.chunks(cols) {
            let (rr, _) = ui.allocate_exact_size(vec2(w, th), Sense::hover());
            for (i, row) in chunk.iter().enumerate() {
                let rect = Rect::from_min_size(pos2(rr.min.x + i as f32 * (TILE_W + GAP), rr.min.y), vec2(TILE_W, th));
                let hit = tile(app, ui, &p, rect, row, "more");
                app.auto.add(&format!("looks.more.{}", row.id), rect, &row.name);
                if current == Some(row.id.as_str()) {
                    p.rect_stroke(rect, 4.0, Stroke::new(2.0, t.accent), egui::StrokeKind::Inside);
                }
                if hit {
                    out = Some((*row).clone());
                }
            }
            ui.add_space(GAP);
        }
        if rows.is_empty() {
            ui.label(RichText::new(tr("No matching looks")).color(t.text_faint));
        }
        out
    })
}

/// Open (or close) the [`more_popup`] `id`.
pub fn open_more(ctx: &egui::Context, id: egui::Id, on: bool) {
    ctx.data_mut(|d| d.insert_temp(id.with("open"), on));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(id: &str) -> Row {
        Row { id: id.into(), name: id.into(), kind: CAPTION_THEME.into(), effect: None, favourite: false, swatch: None }
    }

    #[test]
    fn listing_parses_looks_list() {
        let v = json!({"looks": [
            {"id": "a", "name": "A", "kind": "effectLook", "effect": "ec.audio.eq", "favourite": true, "source": "builtIn"},
            {"id": "c", "name": "Theme", "kind": "captionTheme", "effect": null, "favourite": false, "source": "user"},
            {"name": "no id"}
        ], "recent": ["a"]});
        let l = Listing::parse(&v);
        assert_eq!(l.rows.len(), 2, "a row without an id is left out");
        assert_eq!(l.recent, vec!["a"]);
        assert_eq!(l.for_effect("ec.audio.eq").len(), 1);
        assert!(l.has_effect_looks("ec.audio.eq") && !l.has_effect_looks("ec.color.tint"));
        assert_eq!(l.of_kind(CAPTION_THEME, None).len(), 1);
        assert!(l.rows[0].favourite);
    }

    /// A strip scrolls just enough to show the look in use.
    #[test]
    fn the_strip_scrolls_to_show_the_current_tile() {
        let step = TILE_W + GAP;
        assert_eq!(scroll_to_show(0.0, 0, step, 300.0), 0.0);
        assert_eq!(scroll_to_show(0.0, 1, step, 300.0), 0.0, "already in view");
        assert_eq!(scroll_to_show(0.0, 4, step, 300.0), 4.0 * step + TILE_W - 300.0, "scrolled right");
        assert_eq!(scroll_to_show(500.0, 1, step, 300.0), step, "scrolled left");
    }

    /// A look picked in More… joins the most-used strip, first.
    #[test]
    fn a_look_picked_elsewhere_joins_the_strip_first() {
        let every: Vec<Row> = ["a", "b", "c", "d"].map(row).to_vec();
        let ids = |rows: Vec<Row>| rows.into_iter().map(|r| r.id).collect::<Vec<_>>();
        let top = || most_used(every.clone(), &[], 2);
        assert_eq!(ids(with_current(top(), &every, Some("d"), 2)), ["d", "a"]);
        assert_eq!(ids(with_current(top(), &every, Some("b"), 2)), ["a", "b"], "already shown: unchanged");
        assert_eq!(ids(with_current(top(), &every, Some("zz"), 2)), ["a", "b"], "not a look of this strip");
        assert_eq!(ids(with_current(every.clone(), &every, Some("d"), 0)).len(), 4, "a full strip");
    }

    #[test]
    fn colours_clamp() {
        assert_eq!(colour([2.0, -1.0, 0.5, 1.0]), Color32::from_rgba_unmultiplied(255, 0, 128, 255));
    }
}
