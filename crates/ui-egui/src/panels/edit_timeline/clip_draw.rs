//! The level-line mapping and drawing one bar of a clip (split out of `panels/edit_timeline.rs`; a pure move).

use super::*;

// ---------------------------------------------------------------- level line mapping

/// Audio Levels (dB) → height share of an audio bar: amplitude-linear below 0 dB (0 dB at 70 %),
/// +12 dB at the top.
pub(super) fn level_frac(db: f64) -> f32 {
    if db >= 0.0 {
        (0.7 + 0.3 * (db / 12.0).min(1.0)) as f32
    } else if db <= edit_sequence::SILENT_DB {
        0.0
    } else {
        (0.7 * 10f64.powf(db / 20.0)) as f32
    }
}

pub(super) fn frac_level(f: f32) -> f64 {
    let f = f.clamp(0.0, 1.0) as f64;
    if f >= 0.7 {
        (f - 0.7) / 0.3 * 12.0
    } else if f <= 1e-4 {
        edit_sequence::SILENT_DB
    } else {
        (20.0 * (f / 0.7).log10()).max(edit_sequence::SILENT_DB)
    }
}

/// Which of a clip's bars carries its layer markers: the picture's (or the effect
/// bar's); the sound's when the clip has no picture.
pub(super) fn marker_bar(l: &Layer, kind: BarKind) -> bool {
    kind != BarKind::Audio || l.clip.as_ref().is_none_or(|c| c.video.is_none())
}

/// How far down a bar its marker tabs reach for clicks and hover text.
pub(super) const MARKER_BAND: f32 = 12.0;

/// Draw one bar of a clip.
#[allow(clippy::too_many_arguments)]
/// Where [`draw_clip`] leaves the label's rect for the caller to register.
pub(super) fn name_rect_id(layer: u64, kind: BarKind) -> egui::Id {
    egui::Id::unique(("edit-clip-name", layer, kind == BarKind::Audio))
}

pub(super) fn draw_clip(
    app: &EffectcraftApp,
    ctx: &egui::Context,
    p: &egui::Painter,
    t: &Tokens,
    comp: &Comp,
    l: &Layer,
    b: &Bar,
    r: Rect,
    tm: &TMap,
    selected: bool,
    hovered: bool,
) -> Option<(Rect, String)> {
    if l.caption.is_some() {
        return super::captions::lane::draw_clip(p, t, l, b.row, r, tm, selected, hovered); // A caption's bar
    }
    // Adjustment clips — their own violet, icon and label; no filmstrip (no footage).
    let adj = b.kind == BarKind::Video && edit_sequence::is_adjustment_clip(l);
    let lc = if adj { ADJUSTMENT_COLOR } else { t.label(l.label) };
    let mut fill = bar_color(lc, selected);
    let off = bar_off(l, b.kind);
    // The speed, effects, time remap, hand-key and transition pills after the name.
    let mut pills: Vec<String> = vec![];
    if off {
        fill = fill.gamma_multiply(0.45);
    }
    p.rect_filled(r, 3.0, fill);
    // Overflow rows and virtual (never edited here) clips get a dashed / thin outline.
    if b.row > 0 {
        p.add(Shape::dashed_line(&[r.left_top(), r.right_top(), r.right_bottom(), r.left_bottom(), r.left_top()], Stroke::new(1.0, t.warning), 4.0, 3.0));
    } else if b.virtual_lane {
        // A layer that isn't on a track yet (made outside the Edit view).
        let dash = Stroke::new(1.0, Color32::from_white_alpha(170));
        p.add(Shape::dashed_line(&[r.left_top(), r.right_top(), r.right_bottom(), r.left_bottom(), r.left_top()], dash, 3.0, 3.0));
    }
    let m = l.clip.clone().unwrap_or_default();
    let label_y = r.min.y + 8.0;
    // Waveform and volume line on audio bars.
    if b.kind == BarKind::Audio {
        let wr = Rect::from_min_max(pos2(r.min.x, r.min.y + 2.0), pos2(r.max.x, r.max.y - 2.0));
        if let Some(item) = super::waveform::audio_item(&app.session.project, l) {
            let track = effectcraft_engine::project::audio_tracks::layer_track(l);
            if let Some(s) = super::waveform::summary(app, ctx, item, track) {
                super::waveform::draw(p, wr, tm, l, &s, lc.gamma_multiply(0.9));
            }
        } else if let LayerSource::Comp { item } = l.source
            && let Some(s) = super::super::waveform_comp::comp_summary(app, ctx, item)
        {
            // A precomp's own mix (the clip's Audio Levels applied once, by `draw`).
            super::waveform::draw(p, wr, tm, l, &s, lc.gamma_multiply(0.9));
        } else {
            p.line_segment([pos2(r.min.x, r.center().y), pos2(r.max.x, r.center().y)], Stroke::new(1.0, lc.gamma_multiply(0.6)));
        }
        // Hollistic: the level line, flat or through its volume points (`level_keys`).
        super::level_keys::paint_line(p, r, tm, l);
    } else if adj {
        adjustment_stripes(p, r); // Adjustment clips
    } else if b.kind == BarKind::Video && r.height() >= 38.0 && super::edit_thumbs::shows(app, l) {
        // A filmstrip under the name (the colour strip until its frames are ready).
        let strip = Rect::from_min_max(pos2(r.min.x + 1.0, r.min.y + 16.0), pos2(r.max.x - 1.0, r.max.y - 1.0));
        p.rect_filled(strip, 0.0, lc.gamma_multiply(0.35));
        super::edit_thumbs::draw(app, ctx, p, comp, l, strip, p.clip_rect(), tm);
    } else if b.kind == BarKind::Video && r.height() > 30.0 {
        // A strip along the bottom: the source's own colour as a filmstrip stand-in.
        p.rect_filled(Rect::from_min_max(pos2(r.min.x, r.max.y - 6.0), r.max), 0.0, lc.gamma_multiply(0.35));
    }
    // Fades: shade the faded part above the curve, a handle at the corner.
    if b.kind != BarKind::Fx {
        for (out, f) in [(false, m.fade_in), (true, m.fade_out)] {
            // Nor its triangle (it was drawn there but did nothing).
            if !out && m.transition_in.is_some() {
                continue;
            }
            let applies = f.is_some_and(|f| if b.kind == BarKind::Audio { f.audio } else { f.video });
            let len_px = f.filter(|_| applies).map(|f| (f.len.seconds() * tm.pps) as f32).unwrap_or(0.0).min(r.width());
            let hx = if out { r.max.x - len_px } else { r.min.x + len_px };
            if len_px > 1.0
                && let Some(f) = f
            {
                let n = 16;
                let mut pts = vec![];
                for i in 0..=n {
                    let fr = i as f32 / n as f32;
                    let x = if out { hx + fr * len_px } else { r.min.x + fr * len_px };
                    let prog = f.curve.at(fr as f64) as f32;
                    let level = if out { 1.0 - prog } else { prog };
                    pts.push(pos2(x, r.max.y - level * r.height()));
                }
                // Region above the curve.
                let mut poly = pts.clone();
                poly.push(pos2(if out { r.max.x } else { hx }, r.min.y));
                poly.push(pos2(if out { hx } else { r.min.x }, r.min.y));
                p.add(Shape::Path(egui::epaint::PathShape { points: poly, closed: true, fill: Color32::from_black_alpha(90), stroke: Stroke::NONE.into() }));
                p.add(Shape::line(pts, Stroke::new(1.5, Color32::from_white_alpha(200))));
            }
            // On a sliver of a clip the two corners covered it whole; they come back on hover.
            if r.width() < 24.0 && len_px <= 1.0 && !selected && !hovered {
                continue;
            }
            let tri = if out {
                vec![pos2(hx, r.min.y), pos2(hx - 7.0, r.min.y), pos2(hx, r.min.y + 7.0)]
            } else {
                vec![pos2(hx, r.min.y), pos2(hx + 7.0, r.min.y), pos2(hx, r.min.y + 7.0)]
            };
            // Brighter while the pointer is over the clip.
            let alpha = if selected {
                230
            } else if hovered {
                200
            } else {
                140
            };
            p.add(Shape::convex_polygon(tri, Color32::from_white_alpha(alpha), Stroke::NONE));
        }
    }
    // Transition on the in edge: an X over the overlap.
    if let Some(tr) = m.transition_in
        && let Some(j) = comp.layers.iter().position(|o| o.id == l.id).and_then(|i| edit_sequence::partner(comp, i, b.kind == BarKind::Audio))
        && let Some(prev) = comp.layers.get(j)
    {
        let xr = tm.x(prev.out_point.min(l.out_point).seconds());
        let xr_rect = Rect::from_min_max(r.min, pos2(xr.min(r.max.x), r.max.y));
        p.rect_filled(xr_rect, 0.0, Color32::from_black_alpha(60));
        let c = Color32::from_white_alpha(170);
        // The glyph says what the transition does: a Dissolve is the X (one picture
        // out, the other in), a Dip to Colour the V (down to the colour and back up).
        if tr.kind == TransitionKind::DipToColour {
            p.line_segment([xr_rect.left_top(), xr_rect.center_bottom()], Stroke::new(1.0, c));
            p.line_segment([xr_rect.center_bottom(), xr_rect.right_top()], Stroke::new(1.0, c));
        } else {
            p.line_segment([xr_rect.left_top(), xr_rect.right_bottom()], Stroke::new(1.0, c));
            p.line_segment([xr_rect.left_bottom(), xr_rect.right_top()], Stroke::new(1.0, c));
        }
        let mut name = transition_name(tr);
        // A push that leaves a clip with its own Position keys alone says so.
        // Hollistic: and so does every other kind that moves its clips.
        if tr.kind.moves() && comp.layers.iter().position(|o| o.id == l.id).is_some_and(|i| edit_sequence::push_warning(comp, i)) {
            name = format!("⚠ {name}");
        }
        if xr_rect.width() > 40.0 {
            // "Dissolve · 0:12" when it fits, else just the name.
            let fr = comp.frame_rate;
            let dur = duration_text(&app.session, comp, fr.frame_at(prev.out_point.min(l.out_point)) - fr.frame_at(l.in_point));
            let full = crate::i18n::tr_args("{} · {}", &[&name, &dur]);
            let label = if p.layout_no_wrap(full.clone(), Tokens::ui(9.5), Color32::WHITE).size().x <= xr_rect.width() - 6.0 { full } else { name };
            p.text(xr_rect.center_bottom() - vec2(0.0, 3.0), Align2::CENTER_BOTTOM, label, Tokens::ui(9.5), Color32::WHITE);
        } else {
            // Too short for the label: a pill after the clip's name says it.
            pills.push(name);
        }
    }
    // Name and badges.
    let tp = p.with_clip_rect(r.shrink(1.0).intersect(p.clip_rect()));
    // The hatch of a muted or hidden bar (diagonals over what is drawn so far).
    if off {
        let clip = tp.clip_rect();
        let mut hx = (r.min.x.max(clip.min.x) - r.height()).floor();
        let hatch = Stroke::new(1.0, Color32::from_black_alpha(80));
        while hx < r.max.x.min(clip.max.x) {
            tp.line_segment([pos2(hx, r.max.y), pos2(hx + r.height(), r.min.y)], hatch);
            hx += 7.0;
        }
    }
    let warning = super::clip_inspector::bar_warning(&app.session.project, comp, l, b.kind);
    if (l.stretch - 100.0).abs() > 1e-6 {
        pills.insert(0, format!("{:.0}%", 100.0 * 100.0 / l.stretch));
    }
    // Hollistic: a sound bar marks sound effects, a picture bar picture effects.
    let on_this_bar =
        |g: &effectcraft_engine::project::PropGroup| effectcraft_engine::effects::audio_fx::is_audio_effect(&g.match_id) == (b.kind == BarKind::Audio);
    if l.effects().is_some_and(|fx| fx.groups().any(on_this_bar)) {
        pills.push("fx".into());
    }
    if l.props.get("timeRemap").is_some() {
        pills.push("TR".into());
    }
    if edit_sequence::hand_keyed(l) {
        pills.push("◆".into());
    }
    // Adjustment clips — say what it is when the name doesn't.
    if adj && !l.name.to_lowercase().contains("adjust") {
        pills.insert(0, crate::i18n::tr("Adjustment layer").to_string());
    }
    let icon = match &l.source {
        _ if adj => Icon::Adjustment, // Adjustment clips
        LayerSource::Comp { .. } => Icon::Comp,
        LayerSource::Text => Icon::TextLayer,
        LayerSource::Solid { .. } => Icon::Solid,
        LayerSource::Shape => Icon::ShapeLayer,
        LayerSource::Camera => Icon::Camera,
        LayerSource::Light { .. } => Icon::Light,
        LayerSource::Null => Icon::Null,
        _ if b.kind == BarKind::Audio => Icon::Audio,
        _ => Icon::Footage,
    };
    if r.width() > 22.0 {
        let white = |a: u8| Color32::from_white_alpha(a);
        icons::paint(&tp, Rect::from_center_size(pos2(r.min.x + 10.0, label_y), vec2(10.0, 10.0)), icon, white(200));
        let mut nx = r.min.x + 18.0;
        // A lock icon (not an emoji) for a locked clip, a struck eye / speaker for a hidden / muted one.
        if l.switches.locked {
            icons::paint(&tp, Rect::from_center_size(pos2(nx + 5.0, label_y), vec2(10.0, 10.0)), Icon::Lock, white(220));
            nx += 13.0;
        }
        if off {
            let c = pos2(nx + 5.0, label_y);
            icons::paint(&tp, Rect::from_center_size(c, vec2(10.0, 10.0)), if b.kind == BarKind::Audio { Icon::Speaker } else { Icon::Eye }, white(200));
            tp.line_segment([c + vec2(-5.0, 5.0), c + vec2(5.0, -5.0)], Stroke::new(1.5, white(235)));
            nx += 13.0;
        }
        let name = tp.layout_no_wrap(l.name.clone(), Tokens::ui(10.5), Color32::WHITE);
        let name_w = name.size().x;
        // The label's rect (`edit.clip.<layer>.name`, `.name.audio` on the sound bar): a double-click on it renames the clip.
        let name_r = Rect::from_min_size(pos2(nx, label_y - name.size().y / 2.0), vec2(name_w.max(6.0), name.size().y)).intersect(r);
        ctx.data_mut(|d| d.insert_temp(name_rect_id(l.id.0, b.kind), name_r));
        tp.galley(pos2(nx, label_y - name.size().y / 2.0), name, Color32::WHITE);
        // The pills, then the length at the right end, left of the badges, each only where it fits.
        let right = r.max.x - 2.0 - badges_width(l, b.kind, r.width(), warning.is_some());
        let mut px = nx + name_w + 6.0;
        for pill in &pills {
            let g = tp.layout_no_wrap(pill.clone(), Tokens::ui(9.0), Color32::WHITE);
            let w = g.size().x + 8.0;
            if px + w > right {
                break;
            }
            tp.rect_filled(Rect::from_min_size(pos2(px, label_y - 6.0), vec2(w, 12.0)), 6.0, Color32::from_black_alpha(110));
            tp.galley(pos2(px + 4.0, label_y - g.size().y / 2.0), g, Color32::WHITE);
            px += w + 3.0;
        }
        let fr = comp.frame_rate;
        let dur = tp.layout_no_wrap(duration_text(&app.session, comp, fr.frame_at(l.out_point) - fr.frame_at(l.in_point)), Tokens::ui(9.5), white(190));
        if px + 6.0 + dur.size().x <= right {
            tp.galley(pos2(right - dur.size().x, label_y - dur.size().y / 2.0), dur, white(190));
        }
    }
    // The layer's markers as tabs along the top of its bar.
    if marker_bar(l, b.kind) {
        for (i, _, x) in super::markers_ui::layer_tabs(l, |t| tm.x(t.seconds())) {
            if let Some(m) = l.markers.get(i)
                && x >= r.min.x
                && x <= r.max.x
            {
                super::markers_ui::paint_tab(&tp, t, m.label, x, r.min.y + 1.0, 7.0);
            }
        }
    }
    // Clips butting against each other stay distinct.
    p.rect_stroke(r, 3.0, Stroke::new(1.0, Color32::from_black_alpha(150)), StrokeKind::Inside);
    if selected {
        p.rect_stroke(r, 3.0, Stroke::new(1.5, Color32::WHITE), StrokeKind::Inside);
    } else if hovered {
        // A lighter outline under the pointer.
        p.rect_stroke(r, 3.0, Stroke::new(1.5, Color32::from_white_alpha(170)), StrokeKind::Inside);
    }
    // A ⚠ at the top right when a track holds the clip's switch off or the footage's
    // frame rate differs from the sequence's (the clip inspector explains it).
    let warning = warning?;
    if r.width() < 36.0 {
        return None;
    }
    let badge = Rect::from_min_size(pos2(r.max.x - 15.0, r.min.y + 2.0), vec2(13.0, 13.0));
    p.rect_filled(badge, 3.0, Color32::from_black_alpha(150));
    p.text(badge.center(), Align2::CENTER_CENTER, "⚠", Tokens::ui(10.0), t.warning);
    Some((badge, warning))
}

/// Adjustment clips — the bar colour of an adjustment layer clip (whatever its label).
pub(crate) const ADJUSTMENT_COLOR: Color32 = Color32::from_rgb(0x8a, 0x5c, 0xd6);

/// Adjustment clips — light diagonal stripes over an adjustment clip's bar, under its name:
/// a layer that changes what is under it rather than showing a picture.
fn adjustment_stripes(p: &egui::Painter, r: Rect) {
    let tp = p.with_clip_rect(r.shrink(1.0).intersect(p.clip_rect()));
    let clip = tp.clip_rect();
    let stroke = Stroke::new(1.0, Color32::from_white_alpha(36));
    let mut x = (r.min.x.max(clip.min.x) - r.height()).floor();
    while x < r.max.x.min(clip.max.x) {
        tp.line_segment([pos2(x, r.max.y), pos2(x + r.height(), r.min.y)], stroke);
        x += 10.0;
    }
}

/// The layer's parent, track matte and 3D state as small badges at the top right of
/// its bar, left of the ⚠ (`warned`) when there is one: (automation key, rect, tooltip) each.
/// Not on bars too narrow to read them.
pub(super) fn draw_layer_badges(p: &egui::Painter, t: &Tokens, comp: &Comp, l: &Layer, r: Rect, warned: bool) -> Vec<(&'static str, Rect, String)> {
    let name_of = |id: LayerId| comp.layer(id).map(|o| o.name.clone()).unwrap_or_default();
    let mut list: Vec<(&'static str, Icon, String)> = vec![];
    if let Some(parent) = l.parent {
        list.push(("parent", Icon::PickWhip, format!("{}: {}", crate::i18n::tr("Parent"), name_of(parent))));
    }
    if let Some(m) = l.track_matte {
        list.push(("matte", Icon::MaskVis, format!("{}: {} ({})", crate::i18n::tr("Masked by"), name_of(m.layer), crate::i18n::tr(m.kind.label()))));
    }
    if l.switches.three_d {
        list.push(("threeD", Icon::Cube, crate::i18n::tr("3D Clip").to_string()));
    }
    let size = 13.0;
    let mut x = r.max.x - 2.0 - if warned { size + 2.0 } else { 0.0 };
    if list.is_empty() || r.width() < 36.0 + (size + 2.0) * list.len() as f32 {
        return vec![];
    }
    let mut out = vec![];
    for (key, icon, text) in list {
        let badge = Rect::from_min_size(pos2(x - size, r.min.y + 2.0), vec2(size, size));
        p.rect_filled(badge, 3.0, Color32::from_black_alpha(150));
        icons::paint(p, badge.shrink(2.0), icon, t.text);
        out.push((key, badge, text));
        x -= size + 2.0;
    }
    out
}
