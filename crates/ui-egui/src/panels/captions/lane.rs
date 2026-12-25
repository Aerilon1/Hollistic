//! The caption lane of the Edit view. A sequence's caption lane (a video track the
//! caption sync made, `Track::captions`) looks and acts like captions: its header has a CC badge,
//! the caption colour and a menu (Theme, Length, Generate for new clips, Hide / Lock, Export, Delete);
//! its clips show their text with a tick at every word (hover shows the word and its time); trimming
//! an edge snaps to word starts and ends; a double-click opens the caption in the Transcript tab; the
//! clip menu has the caption rows.
//!
//! Everything here is drawing and routing: each gesture runs a `captions.*` / `tracks.*` command, so
//! it is one undo step and agents can do the same. `edit_timeline` calls in through single hook
//! lines (`// 1030`). The words come from `captions.info`, read through the engine's shared,
//! incremental build and kept here once per (composition, revision) ([`info_cached`]).

use std::collections::HashMap;
use std::sync::Arc;

use effectcraft_engine::project::captions::Field;
use effectcraft_engine::project::edit_sequence::Track;
use effectcraft_engine::project::{Comp, ItemId, Layer, LayerId};
use effectcraft_engine::time::Tick;
use egui::{Align2, Color32, Rect, Shape, Stroke, StrokeKind, pos2, vec2};
use serde_json::{Value, json};

use super::transcript;
use crate::EffectcraftApp;
use crate::dock::PanelKind;
use crate::i18n::{tr, tr_args};
use crate::icons::{self, Icon};
use crate::panels::timeline_core::{TMap, bar_color};
use crate::theme::Tokens;

/// The room the CC badge takes at the left of a caption lane's header (the name starts after it).
const CC_W: f32 = 30.0;
/// Clips narrower than this show no word ticks.
const TICKS_MIN_W: f32 = 40.0;
/// And its words have this many points each on average.
const TICKS_MIN_STEP: f32 = 8.0;
/// Most ticks drawn on one clip.
const TICKS_MAX: usize = 64;

// ---------------------------------------------------------------- the words of the lane

/// `captions.info` of one composition at one revision, with its caption layers found by id.
pub struct LaneInfo {
    key: (u64, u64),
    info: Arc<Value>,
    /// Caption layer → (track index, block index) in `info`.
    index: HashMap<u64, (usize, usize)>,
}

/// One caption of [`LaneInfo`].
pub struct Block<'a> {
    pub track: usize,
    pub index: usize,
    pub value: &'a Value,
}

/// A word of a caption: its text and its times in the composition (before the caption's own timing
/// offset: [`shift`]).
pub struct Word<'a> {
    pub text: &'a str,
    pub start: f64,
    pub end: f64,
}

impl LaneInfo {
    fn blocks(&self, track: usize) -> &[Value] {
        self.info["tracks"].get(track).and_then(|t| t["blocks"].as_array()).map_or(&[], Vec::as_slice)
    }

    /// The caption of layer `layer`.
    pub fn block(&self, layer: u64) -> Option<Block<'_>> {
        let &(track, index) = self.index.get(&layer)?;
        Some(Block { track, index, value: self.blocks(track).get(index)? })
    }

    /// The captions before and after `b` in its track (a deleted caption has no layer, but its
    /// words still bound the ones next to it).
    fn neighbours(&self, b: &Block<'_>) -> Vec<&Value> {
        let all = self.blocks(b.track);
        [b.index.checked_sub(1), Some(b.index + 1)].into_iter().flatten().filter_map(|i| all.get(i)).collect()
    }
}

/// The words of a `captions.info` block.
pub fn words(block: &Value) -> Vec<Word<'_>> {
    let num = |w: &Value, k: &str| w.get(k).and_then(Value::as_f64).filter(|v| v.is_finite());
    block["words"]
        .as_array()
        .map(|ws| ws.iter().filter_map(|w| Some(Word { text: w["text"].as_str().unwrap_or(""), start: num(w, "start")?, end: num(w, "end")? })).collect())
        .unwrap_or_default()
}

/// How far the caption's words are shifted on the timeline (seconds): a caption moved by hand keeps
/// its words and stores the move; when only one edge was trimmed the words stay where they were.
pub fn shift(l: Option<&Layer>) -> f64 {
    let Some(m) = l.and_then(|l| l.caption.as_ref()) else { return 0.0 };
    if m.overrides.contains(&Field::Timing) && m.offset == m.end_offset { m.offset.seconds() } else { 0.0 }
}

fn cache_id() -> egui::Id {
    egui::Id::unique("captions-lane-info")
}

/// `captions.info` of composition `comp`, built once per revision (the engine builds it
/// incrementally: an edit of one caption builds one block again) and kept in egui's memory. The
/// previous value goes first, ours and the Captions panel's, so the engine can move the unchanged
/// blocks out of it instead of copying them. A failed build is kept as an empty value.
pub fn info_cached(app: &mut EffectcraftApp, ctx: &egui::Context, comp: ItemId) -> Arc<LaneInfo> {
    let key = (comp.0, app.session.revision);
    if let Some(c) = ctx.data(|d| d.get_temp::<Arc<LaneInfo>>(cache_id())).filter(|c| c.key == key) {
        return c;
    }
    ctx.data_mut(|d| d.remove::<Arc<LaneInfo>>(cache_id()));
    crate::panels::captions_panel::release_info(ctx);
    let info = effectcraft_engine::commands::captions::info_shared(&mut app.session, comp).unwrap_or_default();
    let mut index = HashMap::new();
    for (ti, t) in info["tracks"].as_array().map_or(&[][..], Vec::as_slice).iter().enumerate() {
        for (bi, b) in t["blocks"].as_array().map_or(&[][..], Vec::as_slice).iter().enumerate() {
            if let Some(layer) = b["layer"].as_u64() {
                index.insert(layer, (ti, bi));
            }
        }
    }
    let c = Arc::new(LaneInfo { key, info, index });
    ctx.data_mut(|d| d.insert_temp(cache_id(), c.clone()));
    c
}

/// The words the caption clip menu reads ([`cached`]) while a caption is
/// selected (a right-click selects the clip first): narrow clips draw no ticks, which were the
/// only other reader, so after an edit the menu found no current value and greyed Split at Playhead
/// and Merge with Next.
pub fn keep_for_menu(app: &mut EffectcraftApp, ctx: &egui::Context) {
    let Some(cid) = app.session.active_comp_id() else { return };
    let selected =
        app.session.active_comp().is_some_and(|c| app.session.state.selected_layers.iter().any(|id| c.layer(*id).is_some_and(|l| l.caption.is_some())));
    if selected {
        info_cached(app, ctx, cid);
    }
}

/// The cached value, when it is current (a menu has no `&mut` app to build one).
/// by revision (the Timeline's layer menu has no app at all: [`MenuCx`]).
fn cached(ctx: &egui::Context, comp: ItemId, revision: u64) -> Option<Arc<LaneInfo>> {
    let key = (comp.0, revision);
    ctx.data(|d| d.get_temp::<Arc<LaneInfo>>(cache_id())).filter(|c| c.key == key)
}

/// What the caption menus read from the app, for a menu drawn without `&app`.
#[derive(Clone)]
pub struct MenuCx {
    /// The active composition.
    pub cid: ItemId,
    /// The current time (seconds).
    pub now: f64,
    pub revision: u64,
    config: Option<Arc<dyn effectcraft_engine::config::ConfigStore>>,
    text_dim: Color32,
}

impl MenuCx {
    pub fn of(app: &EffectcraftApp) -> Option<MenuCx> {
        Some(MenuCx {
            cid: app.session.active_comp_id()?,
            now: app.session.time().seconds(),
            revision: app.session.revision,
            config: app.session.config.clone(),
            text_dim: app.tokens.text_dim,
        })
    }
}

// ---------------------------------------------------------------- the header

/// How far a caption lane's name moves right to make room for the CC badge (0 for any other track).
pub fn name_shift(audio: bool, tr: &Track) -> f32 {
    if !audio && tr.captions.is_some() { CC_W } else { 0.0 }
}

/// The caption lane's header: the caption colour over the row and the CC badge (`edit.track.v.<lane>.cc`).
pub fn header(app: &mut EffectcraftApp, hp: &egui::Painter, t: &Tokens, hr: Rect, audio: bool, lane: u16, tr: &Track) {
    if name_shift(audio, tr) == 0.0 {
        return;
    }
    hp.rect_filled(hr.shrink2(vec2(0.0, 0.5)), 0.0, t.accent.gamma_multiply(0.16));
    let cy = hr.min.y + hr.height().min(30.0) / 2.0;
    let badge = Rect::from_min_size(pos2(hr.min.x + 8.0, cy - 8.0), vec2(CC_W - 6.0, 16.0));
    hp.rect_filled(badge, 3.0, t.accent);
    hp.text(badge.center(), Align2::CENTER_CENTER, "CC", Tokens::semibold(9.5), Color32::WHITE);
    app.auto.add(&format!("edit.track.v.{lane}.cc"), badge, "Captions");
}

/// A theme the Theme menus offer: (key or library id, name, is the current one).
struct ThemeRow {
    key: String,
    name: String,
    current: bool,
}

/// The themes of caption track `track`, then the library's that the track has no copy of yet
/// (built-in ones first, your own after): ([track's], [built-in], [yours]).
fn theme_rows(cx: &MenuCx, comp: &Comp, track: u64, current: Option<&str>) -> (Vec<ThemeRow>, Vec<ThemeRow>, Vec<ThemeRow>) {
    let Some(t) = comp.captions.as_ref().and_then(|c| c.track(track)) else { return Default::default() };
    let current = current.unwrap_or(&t.theme);
    let own: Vec<ThemeRow> = t
        .themes
        .iter()
        .map(|(k, th)| ThemeRow { key: k.clone(), name: if th.name.is_empty() { k.clone() } else { th.name.clone() }, current: k == current })
        .collect();
    let (mut built_in, mut yours) = (vec![], vec![]);
    for l in effectcraft_engine::looks::caption_theme_looks(cx.config.as_deref()) {
        if own.iter().any(|r| r.key == l.id) || t.themes.values().any(|x| x.library_id.as_deref() == Some(l.id.as_str())) {
            continue;
        }
        let row = ThemeRow { key: l.id.clone(), name: l.name.clone(), current: false };
        if l.source.read_only() { built_in.push(row) } else { yours.push(row) }
    }
    (own, built_in, yours)
}

/// The Theme ▸ submenu: the track's themes, then the library's. `apply` builds the command's
/// parameters for the theme picked.
fn theme_menu(
    ui: &mut egui::Ui,
    cx: &MenuCx,
    comp: &Comp,
    track: u64,
    current: Option<&str>,
    apply: &dyn Fn(&str) -> Value,
    actions: &mut Vec<(String, Value)>,
) {
    ui.menu_button(tr("Theme"), |ui| {
        let (own, built_in, yours) = theme_rows(cx, comp, track, current);
        crate::widgets::menu_scroll(ui, false, |ui| {
            let mut row = |ui: &mut egui::Ui, r: &ThemeRow| {
                if ui.selectable_label(r.current, &r.name).clicked() {
                    actions.push(("captions.applyTheme".into(), apply(&r.key)));
                    ui.close();
                }
            };
            own.iter().for_each(|r| row(ui, r));
            if !own.is_empty() && !(built_in.is_empty() && yours.is_empty()) {
                ui.separator();
            }
            built_in.iter().for_each(|r| row(ui, r));
            if !yours.is_empty() {
                ui.label(egui::RichText::new(tr("Your themes")).size(11.0).color(cx.text_dim));
                yours.iter().for_each(|r| row(ui, r));
            }
        });
    });
}

/// The caption lane's header menu rows, above the ones every track has (Height, Delete): Theme,
/// Length, Generate for New Clips, Hide / Lock and Export. `lane` is the track's index among the
/// video tracks.
pub fn header_menu(ui: &mut egui::Ui, app: &EffectcraftApp, lane: u16, tr_: &Track, actions: &mut Vec<(String, Value)>) {
    let (Some(track), Some(cx)) = (tr_.captions, MenuCx::of(app)) else { return };
    let cid = cx.cid;
    let Some(comp) = app.session.project.comp(cid) else { return };
    let base = json!({"comp": cid.0, "track": track});
    let with = |extra: Value| {
        let mut p = base.clone();
        if let (Some(o), Some(e)) = (p.as_object_mut(), extra.as_object()) {
            o.extend(e.iter().map(|(k, v)| (k.clone(), v.clone())));
        }
        p
    };
    theme_menu(ui, &cx, comp, track, None, &|key| with(json!({"theme": key, "target": "track"})), actions);
    let mode = comp.captions.as_ref().and_then(|c| c.track(track)).map(|t| t.mode.id());
    ui.menu_button(tr("Length"), |ui| {
        for (id, label) in [("long", tr("Long")), ("short", tr("Short")), ("single", tr("Single word"))] {
            if ui.selectable_label(mode == Some(id), label).clicked() {
                actions.push(("captions.resegment".into(), with(json!({"mode": id}))));
                ui.close();
            }
        }
    });
    // Only the clips that have no transcript yet are recognised; the track keeps its length.
    // And only the clips this track may take ([`new_clips`]).
    let clips = new_clips(comp, track);
    let r = ui.add_enabled(clips.as_ref().is_none_or(|c| !c.is_empty()), egui::Button::new(tr("Generate for New Clips")));
    if r.on_disabled_hover_text(tr("Every clip is captioned on another caption track")).clicked() {
        let mut p = match clips {
            Some(layers) => with(json!({"again": false, "layers": layers})),
            None => with(json!({"again": false, "scope": "all"})),
        };
        if let Some(m) = mode {
            p["mode"] = json!(m);
        }
        actions.push(("captions.generate".into(), p));
        ui.close();
    }
    ui.separator();
    for (label, field, on) in [(tr("Hide Track"), "off", tr_.off), (tr("Lock Track"), "locked", tr_.locked)] {
        let mut v = on;
        if ui.checkbox(&mut v, label).clicked() {
            actions.push(("tracks.set".into(), json!({"audio": false, "index": lane, field: v})));
            ui.close();
        }
    }
    if ui.button(tr("Export…")).clicked() {
        actions.push(("captions.exportDialog".into(), json!({"track": track})));
        ui.close();
    }
    ui.separator();
}

/// Whether video track `lane` (its index among the video tracks) is a
/// caption track, whose empty space gets [`empty_menu`] in place of the gap menu.
pub fn is_caption_lane(comp: &Comp, lane: u16) -> bool {
    comp.edit.as_ref().and_then(|e| e.video_tracks.get(lane as usize)).is_some_and(|t| t.captions.is_some())
}

/// The menu of a caption lane's empty space, in place of the gap menu
/// (whose New / Fill rows put a title or a solid on the caption track): Auto Captions…, Import
/// Captions… and the Captions panel. first, Add Caption Here at the click's
/// `time` (comp seconds) on the lane's caption track.
pub fn empty_menu(ui: &mut egui::Ui, comp: &Comp, cid: u64, lane: u16, time: f64, actions: &mut Vec<(String, Value)>) {
    if let Some(track) = comp.edit.as_ref().and_then(|e| e.video_tracks.get(lane as usize)).and_then(|t| t.captions) {
        add_caption_menu(ui, cid, track, time, crate::i18n::tr("Add Caption Here"), actions);
        ui.separator();
    }
    let rows = [
        ("captions.generate", json!({}), "Auto Captions…"),
        ("captions.importDialog", json!({}), "Import Captions…"),
        ("window.panel", json!({"panel": "captions"}), "Captions Panel"),
    ];
    for (cmd, p, label) in rows {
        if ui.button(crate::i18n::context_item(cmd, &p, label)).clicked() {
            actions.push((cmd.into(), p));
            ui.close();
        }
    }
}

/// `label` ▸ a box to type the caption in and Add (Enter adds too): `captions.add`
/// at `time` (comp seconds) on caption track `track`. The typed text is kept per place until added.
pub(crate) fn add_caption_menu(ui: &mut egui::Ui, comp: u64, track: u64, time: f64, label: &str, actions: &mut Vec<(String, Value)>) {
    ui.menu_button(label, |ui| {
        let id = egui::Id::unique("captions-add-here").with((comp, track));
        let mut text: String = ui.data(|d| d.get_temp(id)).unwrap_or_default();
        let r = ui.add(egui::TextEdit::singleline(&mut text).desired_width(220.0).hint_text(crate::i18n::tr("Type the caption")));
        if !r.has_focus() && !r.lost_focus() {
            r.request_focus();
        }
        let enter = r.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
        let add = ui.add_enabled(!text.trim().is_empty(), egui::Button::new(crate::i18n::tr("Add caption"))).clicked();
        if (enter || add) && !text.trim().is_empty() {
            actions.push(("captions.add".into(), json!({"comp": comp, "track": track, "time": time.max(0.0), "text": text.trim()})));
            ui.data_mut(|d| d.remove::<String>(id));
            ui.close();
            return;
        }
        ui.data_mut(|d| d.insert_temp(id, text));
    });
}

/// The clips Generate for New Clips gives caption track `track`: those it
/// reads already and those no other caption track reads (`captions.generate` adds their footage to
/// the track's sources, so with `scope: all` a clip another track captions joined this one too and
/// both lanes showed its words). `None`: the track reads every clip (no sources of its own).
fn new_clips(comp: &Comp, track: u64) -> Option<Vec<u64>> {
    use effectcraft_engine::project::LayerSource;
    use effectcraft_engine::project::audio_tracks::layer_track;
    use effectcraft_engine::project::captions::SourceKey;
    let caps = comp.captions.as_ref()?;
    let own = caps.track(track)?;
    if own.sources.is_empty() {
        return None;
    }
    let elsewhere = |key: &SourceKey| caps.tracks.iter().any(|t| t.id != track && (t.sources.is_empty() || t.sources.contains(key)));
    Some(
        comp.layers
            .iter()
            .filter(|l| l.caption.is_none())
            .filter_map(|l| match &l.source {
                LayerSource::Footage { item } => Some((l.id.0, SourceKey::Footage { item: *item, track: layer_track(l) })),
                _ => None,
            })
            .filter(|(_, key)| own.sources.contains(key) || !elsewhere(key))
            .map(|(id, _)| id)
            .collect(),
    )
}

// ---------------------------------------------------------------- the clips

/// `text` on one line.
fn one_line(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// One caption clip's bar: the caption colour, its text on one line (ellipsised), the dashed outline
/// of an overflow row. The word ticks are [`word_ticks`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn draw_clip(p: &egui::Painter, t: &Tokens, l: &Layer, row: u16, r: Rect, tm: &TMap, selected: bool, hovered: bool) -> Option<(Rect, String)> {
    let off = !l.switches.video;
    let mut fill = bar_color(t.accent, selected);
    if off {
        fill = fill.gamma_multiply(0.45);
    }
    p.rect_filled(r, 3.0, fill);
    if row > 0 {
        // (the overlap of a page transition: the later page sits on the lane's overflow row)
        p.add(Shape::dashed_line(&[r.left_top(), r.right_top(), r.right_bottom(), r.left_bottom(), r.left_top()], Stroke::new(1.0, t.warning), 4.0, 3.0));
    }
    // The page's fades (the caption sync stores them as the clip's video fades): the faded part
    // shaded above the curve and a handle at each top corner, as every clip has.
    if let Some(m) = &l.clip {
        for (out, f) in [(false, m.fade_in), (true, m.fade_out)] {
            let len_px = f.filter(|f| f.video).map_or(0.0, |f| (f.len.seconds() * tm.pps) as f32).min(r.width());
            let hx = if out { r.max.x - len_px } else { r.min.x + len_px };
            if let (true, Some(f)) = (len_px > 1.0, f) {
                let pts: Vec<egui::Pos2> = (0..=16)
                    .map(|i| {
                        let fr = i as f32 / 16.0;
                        let prog = f.curve.at(f64::from(fr)) as f32;
                        pos2(if out { hx + fr * len_px } else { r.min.x + fr * len_px }, r.max.y - (if out { 1.0 - prog } else { prog }) * r.height())
                    })
                    .collect();
                let mut poly = pts.clone();
                poly.push(pos2(if out { r.max.x } else { hx }, r.min.y));
                poly.push(pos2(if out { hx } else { r.min.x }, r.min.y));
                p.add(Shape::Path(egui::epaint::PathShape { points: poly, closed: true, fill: Color32::from_black_alpha(90), stroke: Stroke::NONE.into() }));
                p.add(Shape::line(pts, Stroke::new(1.5, Color32::from_white_alpha(200))));
            }
            let dx = if out { -7.0 } else { 7.0 };
            let alpha = if selected {
                230
            } else if hovered {
                200
            } else {
                140
            };
            p.add(Shape::convex_polygon(
                vec![pos2(hx, r.min.y), pos2(hx + dx, r.min.y), pos2(hx, r.min.y + 7.0)],
                Color32::from_white_alpha(alpha),
                Stroke::NONE,
            ));
        }
    }
    let tp = p.with_clip_rect(r.shrink(1.0).intersect(p.clip_rect()));
    if off {
        // The hatch of a hidden bar.
        let hatch = Stroke::new(1.0, Color32::from_black_alpha(80));
        let mut hx = (r.min.x.max(tp.clip_rect().min.x) - r.height()).floor();
        while hx < r.max.x.min(tp.clip_rect().max.x) {
            tp.line_segment([pos2(hx, r.max.y), pos2(hx + r.height(), r.min.y)], hatch);
            hx += 7.0;
        }
    }
    let label_y = r.min.y + 8.0;
    if r.width() > 22.0 {
        let mut nx = r.min.x + 6.0;
        if l.switches.locked {
            icons::paint(&tp, Rect::from_center_size(pos2(nx + 5.0, label_y), vec2(10.0, 10.0)), Icon::Lock, Color32::from_white_alpha(220));
            nx += 13.0;
        }
        let text = one_line(&effectcraft_engine::captions::sync::layer_text(l));
        let text = if text.is_empty() { l.name.clone() } else { text };
        let mut job = egui::text::LayoutJob::simple_singleline(text, Tokens::ui(10.5), Color32::WHITE);
        job.wrap.max_width = (r.max.x - nx - 3.0).max(1.0);
        job.wrap.max_rows = 1;
        job.wrap.break_anywhere = true;
        job.wrap.overflow_character = Some('…');
        let galley = tp.layout_job(job);
        tp.galley(pos2(nx, label_y - galley.size().y / 2.0), galley, Color32::WHITE);
    }
    p.rect_stroke(r, 3.0, Stroke::new(1.0, Color32::from_black_alpha(150)), StrokeKind::Inside);
    if selected {
        p.rect_stroke(r, 3.0, Stroke::new(1.5, Color32::WHITE), StrokeKind::Inside);
    } else if hovered {
        p.rect_stroke(r, 3.0, Stroke::new(1.5, Color32::from_white_alpha(170)), StrokeKind::Inside);
    }
    // (no ⚠ badge: a caption has no footage to warn about)
    None
}

/// A tick at the start of each word of caption clip `l` (drawn over its bar `r`, shown within `lanes`),
/// the automation ids `edit.clip.<layer>.word.<k>` (label = the word) and, while `tips` and the
/// pointer is over the clip, the hover text "word · time". Hover only: clicks still reach the clip.
#[allow(clippy::too_many_arguments)]
pub(crate) fn word_ticks(
    app: &mut EffectcraftApp,
    ui: &egui::Ui,
    p: &egui::Painter,
    comp: &Comp,
    l: &Layer,
    r: Rect,
    lanes: Rect,
    tm: &TMap,
    hovered: bool,
    tips: bool,
) {
    if r.width() < TICKS_MIN_W {
        return;
    }
    let Some(cid) = app.session.active_comp_id() else { return };
    let info = info_cached(app, ui.ctx(), cid);
    let Some(b) = info.block(l.id.0) else { return };
    let off = shift(Some(l));
    let (a, z) = (r.min.x, r.max.x);
    let tick = Stroke::new(1.0, Color32::from_white_alpha(150));
    let words = words(b.value);
    // Zoomed out, the ticks ran together into a bar code.
    if r.width() < words.len() as f32 * TICKS_MIN_STEP {
        return;
    }
    for (k, w) in words.into_iter().enumerate().take(TICKS_MAX) {
        let x = tm.x(w.start + off);
        // (Words outside what the clip shows — trimmed away — have no tick.)
        if x < a - 1.0 || x > z + 1.0 {
            continue;
        }
        p.line_segment([pos2(x, r.min.y + 16.0), pos2(x, r.max.y - 2.0)], tick);
        let hit = Rect::from_min_max(pos2(x - 1.0, r.min.y + 14.0), pos2(x + 1.0, r.max.y - 2.0)).intersect(lanes);
        if !hit.is_positive() {
            continue;
        }
        app.auto.add(&format!("edit.clip.{}.word.{k}", l.id.0), hit, w.text);
        if hovered && tips && ui.input(|i| i.pointer.hover_pos()).is_some_and(|p| hit.expand2(vec2(2.0, 0.0)).contains(p)) {
            let tip = tr_args("{} · {}", &[&w.text, &crate::panels::timecode(&app.session, comp, Tick::from_seconds_f64(w.start + off))]);
            // (agents and tests read the tip by this; `show_tip` shows it)
            app.auto.add(&format!("edit.clip.{}.wordTip", l.id.0), hit, &tip);
            ui.ctx().data_mut(|d| d.insert_temp(tip_id(), tip));
        }
    }
}

fn tip_id() -> egui::Id {
    egui::Id::unique("captions-lane-word-tip")
}

/// The hover text of the word tick under the pointer ([`word_ticks`] found it this frame), on the
/// lanes' own response: the clips' bars lie under it, so a widget of theirs would not be hovered.
pub fn show_tip(resp: &egui::Response, ctx: &egui::Context) {
    if let Some(tip) = ctx.data_mut(|d| d.remove_temp::<String>(tip_id()))
        && resp.hovered()
    {
        resp.clone().on_hover_text_at_pointer(tip);
    }
}

// ---------------------------------------------------------------- trims

/// `targets` with the word starts and ends of the captions among `layers` and of the captions
/// next to them, so a trimmed edge can land on a word boundary. `layers` without a caption: the
/// targets as they were.
pub fn with_words(app: &mut EffectcraftApp, ctx: &egui::Context, comp: &Comp, layers: &[u64], mut targets: Vec<f64>) -> Vec<f64> {
    if !layers.iter().any(|id| comp.layer(LayerId(*id)).is_some_and(|l| l.caption.is_some())) {
        return targets;
    }
    let Some(cid) = app.session.active_comp_id() else { return targets };
    let info = info_cached(app, ctx, cid);
    let mut add = |block: &Value| {
        let off = shift(block["layer"].as_u64().and_then(|id| comp.layer(LayerId(id))));
        for w in words(block) {
            targets.extend([w.start + off, w.end + off]);
        }
    };
    for id in layers {
        let Some(b) = info.block(*id) else { continue };
        add(b.value);
        info.neighbours(&b).into_iter().for_each(&mut add);
    }
    targets
}

// ---------------------------------------------------------------- double-click

/// A double-click on a caption clip: the Captions panel comes up on its Transcript tab with the
/// caption in its editor.
pub fn open_transcript(app: &mut EffectcraftApp, ctx: &egui::Context, layer: LayerId) {
    app.raise_panel(PanelKind::Captions);
    transcript::reveal_edit(ctx, layer.0);
}

// ---------------------------------------------------------------- the clip menu

/// The caption rows at the top of the clip menu when the selection `sel` holds captions: Theme,
/// Split at Playhead, Merge, Quote, Reset Style, Delete. Returns whether the selection is only
/// captions (the rows that make no sense for them — speed, reverse, audio — are left out then).
pub fn clip_menu(ui: &mut egui::Ui, app: &EffectcraftApp, comp: &Comp, sel: &[u64], actions: &mut Vec<(String, Value)>) -> bool {
    MenuCx::of(app).is_some_and(|cx| clip_menu_in(ui, &cx, comp, sel, actions))
}

/// [`clip_menu`] from a [`MenuCx`] (the Layer view's layer menu has no `&app`).
pub fn clip_menu_in(ui: &mut egui::Ui, cx: &MenuCx, comp: &Comp, sel: &[u64], actions: &mut Vec<(String, Value)>) -> bool {
    let caps: Vec<&Layer> = sel.iter().filter_map(|id| comp.layer(LayerId(*id))).filter(|l| l.caption.is_some()).collect();
    let cid = cx.cid;
    let Some(first) = caps.first() else { return false };
    let Some(track) = first.caption.as_ref().map(|m| m.track) else { return false };
    let layers: Vec<u64> = caps.iter().map(|l| l.id.0).collect();
    let info = cached(ui.ctx(), cid, cx.revision);
    let block = |l: &Layer| info.as_ref().and_then(|i| i.block(l.id.0).map(|b| (b.track, b.index, b.value.clone())));
    // The theme the captions have now, when they all have the same.
    let themes: Vec<Option<String>> = caps.iter().map(|l| block(l).and_then(|(_, _, v)| v["theme"].as_str().map(str::to_string))).collect();
    let current = themes.first().cloned().flatten().filter(|t| themes.iter().all(|x| x.as_ref() == Some(t)));
    theme_menu(ui, cx, comp, track, current.as_deref(), &|key| json!({"comp": cid.0, "track": track, "theme": key, "target": {"layers": layers}}), actions);
    // Split at Playhead: a page starts at the word under the playhead (not the first word).
    let now = cx.now;
    let split = caps.iter().find_map(|l| {
        let (_, _, v) = block(l)?;
        let off = shift(Some(*l));
        let ws = words(&v);
        let k = ws.iter().position(|w| w.end + off > now)?;
        (k >= 1 && l.in_point.seconds() <= now && now < l.out_point.seconds()).then_some((l.id.0, k))
    });
    let r = ui.add_enabled(split.is_some(), egui::Button::new(tr("Split at Playhead")));
    if let (true, Some((layer, at))) = (r.clicked(), split) {
        actions.push(("captions.split".into(), json!({"comp": cid.0, "layer": layer, "at": at})));
        ui.close();
    }
    // Merge: the selected captions, or the caption with the next one of its track.
    let next = (caps.len() == 1)
        .then(|| {
            let (ti, bi, _) = block(first)?;
            let i = info.as_ref()?;
            i.blocks(ti).iter().skip(bi + 1).find_map(|b| b["layer"].as_u64())
        })
        .flatten();
    let merge: Option<Vec<u64>> = if caps.len() > 1 { Some(layers.clone()) } else { next.map(|n| vec![first.id.0, n]) };
    let label = if caps.len() > 1 { tr("Merge") } else { tr("Merge with Next") };
    if ui.add_enabled(merge.is_some(), egui::Button::new(label)).clicked()
        && let Some(ids) = merge
    {
        actions.push(("captions.merge".into(), json!({"comp": cid.0, "layers": ids})));
        ui.close();
    }
    let all_quotes = !caps.is_empty() && caps.iter().all(|l| block(l).is_some_and(|(_, _, v)| v["quote"].as_bool() == Some(true)));
    if ui.button(if all_quotes { tr("Not a Quote") } else { tr("Quote") }).clicked() {
        actions.push(("captions.markQuote".into(), json!({"comp": cid.0, "layers": layers, "on": !all_quotes})));
        ui.close();
    }
    // Emphasis: every word of the selected captions stands out (or no longer does).
    let all_emphasised = caps.iter().all(|l| {
        block(l).is_some_and(|(_, _, v)| v["words"].as_array().is_some_and(|w| !w.is_empty() && w.iter().all(|x| x["emphasis"].as_bool() == Some(true))))
    });
    if ui.button(if all_emphasised { tr("Remove Emphasis") } else { tr("Emphasis") }).clicked() {
        actions.push(("captions.emphasis".into(), json!({"comp": cid.0, "track": track, "layers": layers, "on": !all_emphasised})));
        ui.close();
    }
    if ui.button(tr("Reset Style")).clicked() {
        actions.push(("captions.resetStyle".into(), json!({"comp": cid.0, "layers": layers})));
        ui.close();
    }
    // (`edit.clear`: the caption becomes a tombstone the sync keeps gone.)
    if ui.button(tr("Delete")).clicked() {
        actions.push(("edit.clear".into(), json!({"layers": layers})));
        ui.close();
    }
    ui.separator();
    caps.len() == sel.len()
}
