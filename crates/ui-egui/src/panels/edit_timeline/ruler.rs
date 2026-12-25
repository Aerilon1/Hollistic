//! The ruler and its marker comments (split out of `panels/edit_timeline.rs`; a pure move).

use super::*;

/// Where a marker's range bar sits under the tab row (2..10, the comments up to 12), and the time labels' centre line (below the bar).
const RANGE_BAR_Y: f32 = 12.0;
const TIME_LABEL_Y: f32 = 22.0;

/// The labels are the toolbar's own time display ([`super::timecode`]: Start Timecode
/// included, frame numbers in the Frames style), so the ruler and the current time agree.
/// The composition markers' comments on the ruler, to the right of their tabs, each
/// cut to the room before the next marker (nothing under 24 points: the tab alone), and the
/// automation id `edit.marker.<index>` (label = the comment, "Marker" without one) covering the tab
/// and its text.
/// Returns each drawn comment's area (marker index, rect), where a
/// double-click opens Marker Settings as on the flag.
pub(super) fn ruler_marker_comments(app: &mut EffectcraftApp, p: &egui::Painter, t: &Tokens, comp: &Comp, tm: &TMap, ruler: Rect) -> Vec<(usize, Rect)> {
    let mut labels = vec![];
    let mut xs: Vec<(usize, f32)> = comp.markers.iter().enumerate().map(|(i, m)| (i, tm.x(m.time.seconds()))).collect();
    xs.sort_by(|a, b| a.1.total_cmp(&b.1));
    let pr = p.with_clip_rect(ruler);
    let font = Tokens::ui(9.5);
    for (k, (i, x)) in xs.iter().enumerate() {
        let Some(m) = comp.markers.get(*i) else { continue };
        if *x < ruler.min.x - 4.0 || *x > ruler.max.x + 4.0 {
            continue;
        }
        let first = m.comment.lines().next().unwrap_or_default();
        let (y0, h) = (ruler.min.y + 2.0, 8.0);
        let mut tab = Rect::from_min_max(pos2(*x - 4.0, y0), pos2(*x + 4.0, y0 + h));
        let next = xs.iter().skip(k + 1).map(|(_, nx)| *nx - 6.0).find(|nx| *nx > *x).unwrap_or(ruler.max.x - 2.0);
        // A marker with a duration: a thin bar under the tab row over its range, and the comment cut to that range.
        let end_x = (m.duration > Tick(0)).then(|| tm.x((m.time + m.duration).seconds()));
        if let Some(ex) = end_x {
            let bar = Rect::from_min_max(pos2(*x, ruler.min.y + RANGE_BAR_Y), pos2(ex.max(*x + 1.0), ruler.min.y + RANGE_BAR_Y + 2.0));
            pr.rect_filled(bar, 1.0, super::markers_ui::marker_color(t, m.label).gamma_multiply(0.7));
            app.auto.add(&format!("edit.marker.{i}.range"), bar.intersect(ruler), "Marker range");
        }
        let limit = end_x.map_or(next, |ex| ex - 2.0).min(ruler.max.x - 2.0);
        let room = limit - (*x + 7.0);
        if !first.is_empty() && room >= 24.0 {
            let text = truncate_to(first, room, |s| pr.layout_no_wrap(s.to_string(), font.clone(), t.text).size().x);
            let galley = pr.layout_no_wrap(text, font.clone(), t.text);
            let at = pos2(*x + 7.0, y0 + h / 2.0 - galley.size().y / 2.0);
            let back = Rect::from_min_size(at - vec2(2.0, 0.0), galley.size() + vec2(4.0, 0.0));
            pr.rect_filled(back, 2.0, Color32::from_black_alpha(150));
            tab = tab.union(back);
            labels.push((*i, back.intersect(ruler)));
            pr.galley(at, galley, t.text);
        }
        let label = if m.comment.is_empty() { "Marker".to_string() } else { m.comment.clone() };
        app.auto.add(&format!("edit.marker.{i}"), tab.intersect(ruler), &label);
    }
    labels
}

pub(super) fn draw_ruler(p: &egui::Painter, t: &Tokens, session: &effectcraft_engine::Session, comp: &Comp, tm: &TMap, ruler: Rect) {
    let fd = comp.frame_duration().seconds();
    let fps_i = comp.frame_rate.as_f64().round().max(1.0) as i64;
    let label_frames = [1, 2, 5, 10, (fps_i / 2).max(1), fps_i, 2 * fps_i, 5 * fps_i, 10 * fps_i, 30 * fps_i, 60 * fps_i, 300 * fps_i, 600 * fps_i]
        .into_iter()
        .find(|f| *f as f64 * fd * tm.pps >= 70.0)
        .unwrap_or(600 * fps_i);
    let step = label_frames as f64 * fd;
    let pr = p.with_clip_rect(ruler);
    let mut s = (tm.start / step).floor() * step;
    while tm.x(s) <= ruler.max.x + 1.0 {
        let x = tm.x(s);
        pr.line_segment([pos2(x, ruler.max.y - 10.0), pos2(x, ruler.max.y)], Stroke::new(1.0, t.tl_ruler_tick));
        let f = (s / fd).round() as i64;
        let label = super::timecode(session, comp, comp.frame_rate.tick_of(f));
        pr.text(pos2(x + 3.0, ruler.min.y + TIME_LABEL_Y), Align2::LEFT_CENTER, label, Tokens::ui(10.0), t.tl_ruler_text);
        for k in 1..5 {
            let xx = tm.x(s + step * k as f64 / 5.0);
            pr.line_segment([pos2(xx, ruler.max.y - 4.0), pos2(xx, ruler.max.y)], Stroke::new(1.0, t.tl_ruler_tick.gamma_multiply(0.6)));
        }
        s += step;
    }
}

/// The cache bars along the bottom of the ruler: green
/// where the frames the viewer shows (its resolution, view and options) are in RAM, blue where
/// they are only in the disk cache, and the lighter proxy band. The count of green frames is `edit.ruler.cache`'s label.
pub(super) fn cache_bars(app: &mut EffectcraftApp, p: &egui::Painter, comp: &Comp, cid: effectcraft_engine::project::ItemId, tm: &TMap, ruler: Rect) {
    let t = app.tokens;
    let fd = comp.frame_duration().seconds();
    if !fd.is_finite() || fd <= 0.0 {
        return;
    }
    let cy0 = ruler.max.y - 4.0;
    let p = p.with_clip_rect(ruler.intersect(p.clip_rect()));
    let series = app.shown_series(cid);
    let cached = app.frames.cached_frames(&series);
    app.draw_proxy_band(&series, &p, cy0, |f| tm.x(f as f64 * fd), (t.cache_green, t.cache_blue));
    let bar = |a: i64, b: i64, colour: Color32| {
        p.rect_filled(Rect::from_min_max(pos2(tm.x(a as f64 * fd), cy0), pos2(tm.x((b + 1) as f64 * fd), cy0 + 2.5)), 0.0, colour);
    };
    let mut green = 0;
    for (a, b) in runs(&cached) {
        bar(a, b, t.cache_green);
        green += b - a + 1;
    }
    app.auto.add("edit.ruler.cache", Rect::from_min_max(pos2(ruler.min.x, cy0), pos2(ruler.max.x, cy0 + 2.5)), &green.to_string());
    // Disk-cached frames not in RAM (blue), like After Effects.
    if app.session.disk_cache.is_some() || app.frames.remote_disk() {
        let frames = comp.frame_rate.frame_at(comp.duration);
        let opts = app.frame_opts(cid, series.scale as f64 / 1000.0);
        let range = disk_bar_range(tm, ruler, fd, frames);
        let disk = app.frames.disk_frames(&app.render_source(), &series, range, &opts);
        for (a, b) in runs(&disk) {
            bar(a, b, t.cache_blue);
        }
    }
}

/// Runs of consecutive frames in sorted `frames`: (first, last).
fn runs(frames: &[i64]) -> Vec<(i64, i64)> {
    let mut out: Vec<(i64, i64)> = vec![];
    for &f in frames {
        match out.last_mut() {
            Some((_, b)) if f == *b + 1 => *b = f,
            _ => out.push((f, f)),
        }
    }
    out
}

/// The frames whose disk-cache state the blue bar asks for: those under `clip` (at most 100 000).
fn disk_bar_range(tm: &TMap, clip: Rect, fd: f64, frames: i64) -> std::ops::Range<i64> {
    if clip.width() <= 0.0 || clip.height() <= 0.0 || !fd.is_finite() || fd <= 0.0 || !tm.pps.is_finite() || tm.pps <= 0.0 {
        return 0..0;
    }
    let start = tm.t(clip.min.x) / fd;
    let end = tm.t(clip.max.x) / fd;
    if !start.is_finite() || !end.is_finite() {
        return 0..0;
    }
    let limit = frames.clamp(0, 100_000) as f64;
    (start.clamp(0.0, limit).floor() as i64)..(end.clamp(0.0, limit).ceil() as i64)
}

#[cfg(test)]
mod cache_tests {
    use super::*;

    #[test]
    fn runs_group_consecutive_frames() {
        assert_eq!(runs(&[1, 2, 3, 7, 9, 10]), vec![(1, 3), (7, 7), (9, 10)]);
        assert!(runs(&[]).is_empty());
    }

    #[test]
    fn disk_bar_range_covers_partial_frames_and_rejects_bad_maps() {
        let tm = TMap { x0: 0.0, start: 0.0, pps: 10.0 };
        let clip = Rect::from_min_max(pos2(5.0, 0.0), pos2(25.0, 4.0));
        assert_eq!(disk_bar_range(&tm, clip, 1.0, 100), 0..3);
        assert_eq!(disk_bar_range(&TMap { pps: f64::NAN, ..tm }, clip, 1.0, 100), 0..0);
        assert_eq!(disk_bar_range(&tm, clip, 0.0, 100), 0..0);
    }
}
