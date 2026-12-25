//! Lumetri Scopes panel (Window ▸ Lumetri Scopes): waveform (RGB / Luma / YC), vectorscope
//! (YUV / HLS), histogram and parade (RGB / YUV) of the active composition's frame at the current
//! time, with the colour standard (Rec. 601 / 709 / 2020), 8-bit or float scale and clamp. The
//! maths is `effectcraft_raster::scopes`; agents read the same numbers with `scopes.analyze`.

use std::sync::{Arc, Mutex};

use crate::i18n::tr;
use effectcraft_engine::raster::scopes::{self, ColorStandard, Scope, ScopeKind, ScopeOpts};
use effectcraft_engine::render::{Image, RenderOpts, Renderer};
use egui::{Align2, Color32, Rect, Stroke, pos2, vec2};
use serde::{Deserialize, Serialize};

use super::panel_kit as kit;
use crate::EffectcraftApp;
use crate::theme::Tokens;

/// Panel options (serde in the UI state).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ScopesState {
    pub scope: String,
    pub standard: String,
    pub float: bool,
    pub clamp: bool,
}

impl Default for ScopesState {
    fn default() -> Self {
        ScopesState { scope: "waveformRgb".into(), standard: "rec709".into(), float: false, clamp: true }
    }
}

const STANDARDS: [&str; 3] = ["Rec. 601", "Rec. 709", "Rec. 2020"];

type ScopeKey = (u64, u64, i64, ScopeKind, ColorStandard, bool, bool, u32, u32);

struct Cached {
    key: ScopeKey,
    scope: Scope,
    tex: Option<egui::TextureHandle>,
}

#[derive(Default)]
struct ScopeJob {
    in_flight: Option<ScopeKey>,
    ready: Option<(ScopeKey, Scope, ScopeKind)>,
}

fn image_from_color_image(img: &egui::ColorImage, max_side: u32, bg: [f32; 3]) -> Image {
    let [sw, sh] = img.size;
    let long = sw.max(sh).max(1) as f64;
    let scale = (f64::from(max_side) / long).min(1.0);
    let tw = ((sw as f64 * scale).round() as usize).max(1);
    let th = ((sh as f64 * scale).round() as usize).max(1);
    let mut out = Image::new(tw as u32, th as u32);
    for y in 0..th {
        let sy = (y * sh / th).min(sh.saturating_sub(1));
        for x in 0..tw {
            let sx = (x * sw / tw).min(sw.saturating_sub(1));
            let c = img.pixels.get(sy * sw + sx).copied().unwrap_or(Color32::TRANSPARENT);
            let k = 1.0 - (c.a() as f32 / 255.0).clamp(0.0, 1.0);
            if let Some(dst) = out.data.get_mut(y * tw + x) {
                *dst = [c.r() as f32 / 255.0 + bg[0] * k, c.g() as f32 / 255.0 + bg[1] * k, c.b() as f32 / 255.0 + bg[2] * k, 1.0];
            }
        }
    }
    out
}

/// The Scopes panel: the scope kind, colour standard, 8-bit/Float scale and Clamp Signal controls,
/// then the chosen scope for the active comp's frame at the current time, cached per revision,
/// comp, time, settings and plot size (drawn as a texture, or bars for the histogram) over its
/// graticule. The controls update `app.ui.scopes`; the scope itself is computed off the UI thread.
pub fn show(app: &mut EffectcraftApp, ui: &mut egui::Ui, rect: Rect) {
    let t = app.tokens;
    let p = ui.painter().with_clip_rect(rect);
    p.rect_filled(rect, 0.0, t.panel_bg);
    let mut st = app.ui.scopes.clone();
    let kind = ScopeKind::from_name(&st.scope).unwrap_or(ScopeKind::WaveformRgb);
    let standard = ColorStandard::from_name(&st.standard).unwrap_or_default();
    // Top bar: scope, standard, 8-bit / float, clamp.
    // Wrap the header row instead of overflowing a narrow panel
    let x0 = rect.min.x + 8.0;
    let y0 = rect.min.y + 6.0;
    let bar = Rect::from_min_max(pos2(x0, y0), pos2((rect.max.x - 8.0).max(x0), rect.max.y.max(y0)));
    let mut bar_ui = ui.new_child(egui::UiBuilder::new().max_rect(bar).id_salt("scopes-header"));
    let header = bar_ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(8.0, 6.0);
        ui.set_row_height(20.0);
        let labels: Vec<&str> = ScopeKind::ALL.iter().map(|k| k.label()).collect();
        let cur = ScopeKind::ALL.iter().position(|k| *k == kind).unwrap_or(0);
        let (_, r) = ui.allocate_space(vec2(150.0, 20.0));
        if let Some(i) = kit::dropdown(app, ui, r, "scopes.kind", &labels, cur) {
            st.scope = ScopeKind::ALL[i].name().into();
        }
        let si = ColorStandard::ALL.iter().position(|c| *c == standard).unwrap_or(1);
        let (_, r) = ui.allocate_space(vec2(90.0, 20.0));
        if let Some(i) = kit::dropdown(app, ui, r, "scopes.standard", &STANDARDS, si) {
            st.standard = ColorStandard::ALL[i].name().into();
        }
        let (_, r) = ui.allocate_space(vec2(70.0, 20.0));
        if let Some(i) = kit::dropdown(app, ui, r, "scopes.scale", &["8 Bit", "Float"], usize::from(st.float)) {
            st.float = i == 1;
        }
        let (_, r) = ui.allocate_space(vec2(110.0, 20.0));
        st.clamp = kit::checkbox(app, ui, pos2(r.min.x, r.min.y + 2.0), "scopes.clamp", "Clamp Signal", st.clamp);
    });
    let top = header.response.rect.max.y - rect.min.y + 8.0;
    if st != app.ui.scopes {
        app.ui.scopes = st.clone();
    }
    let area = Rect::from_min_max(pos2(rect.min.x + 8.0, rect.min.y + top), pos2(rect.max.x - 8.0, rect.max.y - 8.0));
    if area.width() < 40.0 || area.height() < 40.0 {
        return;
    }
    p.rect_filled(area, 2.0, Color32::from_rgb(0x10, 0x10, 0x10));
    app.auto.add("scopes.plot", area, kind.label());
    let Some(cid) = app.session.active_comp_id() else {
        p.text(area.center(), Align2::CENTER_CENTER, tr("Open a timeline to see its scopes"), Tokens::ui(12.0), t.text_faint);
        return;
    };
    // Plot rectangle: square for vectorscopes.
    let plot = if kind.is_vectorscope() {
        let s = area.width().min(area.height()) - 16.0;
        Rect::from_center_size(area.center(), vec2(s, s))
    } else {
        Rect::from_min_max(area.min + vec2(34.0, 8.0), area.max - vec2(8.0, 8.0))
    };
    let size = (plot.width().max(plot.height()) as u32).clamp(64, 512);
    let o = ScopeOpts {
        standard,
        float: st.float,
        clamp: st.clamp,
        width: if kind.is_vectorscope() { size } else { (plot.width() as u32).clamp(64, 768) },
        height: if kind.is_vectorscope() { size } else { (plot.height() as u32).clamp(32, 512) },
    };
    let time = app.session.time();
    let key: ScopeKey = (app.session.revision, cid.0, time.0, kind, standard, st.float, st.clamp, o.width, o.height);
    let ctx = ui.ctx().clone();
    let id = egui::Id::unique("scopes-cache");
    let job_id = egui::Id::unique("scopes-job");
    let job_slot: Arc<Mutex<ScopeJob>> = ctx.data_mut(|d| d.get_temp_mut_or_default::<Arc<Mutex<ScopeJob>>>(job_id).clone());
    if let Ok(mut job) = job_slot.lock()
        && let Some((rkey, scope, rkind)) = job.ready.take()
        && rkey == key
    {
        let tex = (rkind != ScopeKind::Histogram).then(|| {
            let mono = matches!(rkind, ScopeKind::WaveformLuma | ScopeKind::VectorscopeYuv | ScopeKind::VectorscopeHls);
            let img = egui::ColorImage::from_rgba_unmultiplied([scope.width as usize, scope.height as usize], &tint(&scope, mono));
            ctx.load_texture("lumetri-scope", img, egui::TextureOptions::LINEAR)
        });
        ctx.data_mut(|d| d.insert_temp(id, Arc::new(Cached { key: rkey, scope, tex })));
    }
    let cached: Option<Arc<Cached>> = ctx.data(|d| d.get_temp(id));
    let needs_compute = cached.as_ref().is_none_or(|c| c.key != key);
    if needs_compute
        && let Ok(mut job) = job_slot.lock()
        && job.in_flight.is_none()
    {
        let Some(comp) = app.session.project.comp(cid) else { return };
        job.in_flight = Some(key);
        let target_frame = comp.frame_rate.frame_at(time);
        let viewer_reuse =
            (!st.float && st.clamp && app.session.state.region_of_interest.is_none() && app.ui.viewer.extended.is_none()).then_some(()).and_then(|()| {
                app.viewer_shown
                    .as_ref()
                    .filter(|(_, k)| k.comp == cid.0 && k.frame == target_frame && k.revision == app.session.revision && k.view == 0 && !app.viewer_stand_in)
                    .and_then(|_| app.viewer_image.clone())
            });
        let project = app.session.project.clone();
        let footage = app.session.footage.clone();
        let expr = app.session.expr.clone();
        let accel = app.session.accel.clone();
        let nested_switches = app.session.prefs.general.switches_affect_nested_comps;
        let bg = comp.background;
        let long = comp.width.max(comp.height).max(1) as f64;
        let slot = job_slot.clone();
        let wctx = ctx.clone();
        std::thread::Builder::new()
            .name("ec-scopes".into())
            .spawn(move || {
                let frame = match viewer_reuse {
                    Some(v) => image_from_color_image(&v, 480, bg),
                    None => {
                        let scale = (480.0 / long).min(1.0);
                        let mut r = Renderer::new(&project, footage.as_ref(), RenderOpts { scale, nested_switches, ..Default::default() });
                        r.expr = expr.as_deref();
                        r.accel = accel.as_deref();
                        let mut img = r.comp_frame(cid, time);
                        for p in &mut img.data {
                            let k = 1.0 - p[3].clamp(0.0, 1.0);
                            *p = [p[0] + bg[0] * k, p[1] + bg[1] * k, p[2] + bg[2] * k, 1.0];
                        }
                        img
                    }
                };
                let scope = scopes::compute(&frame, kind, &o);
                if let Ok(mut job) = slot.lock() {
                    job.in_flight = None;
                    job.ready = Some((key, scope, kind));
                }
                wctx.request_repaint();
            })
            .ok();
    }
    graticule(&p, plot, kind, &o, &t);
    if let Some(c) = &cached {
        if let Some(tex) = &c.tex {
            p.image(tex.id(), plot, Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)), Color32::WHITE);
        } else {
            histogram(&p, plot, &c.scope);
        }
    }
}

/// Trace colours: green-tinted mono for luma/vectorscope, per-channel colours otherwise.
fn tint(s: &Scope, mono: bool) -> Vec<u8> {
    let n = s.width as usize * s.height as usize;
    let mut out = vec![0u8; n * 4];
    for i in 0..n {
        let (r, g, b) = (s.planes[0][i], s.planes[1][i], s.planes[2][i]);
        let (r, g, b) = if mono {
            let m = r.max(g).max(b);
            (m * 0.75, m, m * 0.75)
        } else {
            (r, g, b)
        };
        let a = r.max(g).max(b).min(1.0);
        out[i * 4] = (r.min(1.0) * 255.0) as u8;
        out[i * 4 + 1] = (g.min(1.0) * 255.0) as u8;
        out[i * 4 + 2] = (b.min(1.0) * 255.0) as u8;
        out[i * 4 + 3] = (a * 255.0) as u8;
    }
    out
}

fn graticule(p: &egui::Painter, plot: Rect, kind: ScopeKind, o: &ScopeOpts, t: &Tokens) {
    let line = Stroke::new(1.0, Color32::from_rgba_unmultiplied(255, 255, 255, 28));
    if kind.is_vectorscope() {
        let c = plot.center();
        for r in [0.25f32, 0.5, 0.75, 1.0] {
            p.circle_stroke(c, plot.width() / 2.0 * r, line);
        }
        p.line_segment([pos2(plot.min.x, c.y), pos2(plot.max.x, c.y)], line);
        p.line_segment([pos2(c.x, plot.min.y), pos2(c.x, plot.max.y)], line);
        for (name, [u, v]) in scopes::vector_targets(o.standard, kind == ScopeKind::VectorscopeHls) {
            let q = pos2(plot.min.x + (u + 0.5) * plot.width(), plot.min.y + (0.5 - v) * plot.height());
            p.rect_stroke(Rect::from_center_size(q, vec2(8.0, 8.0)), 0.0, Stroke::new(1.0, Color32::from_rgb(0xc8, 0x6a, 0x6a)), egui::StrokeKind::Middle);
            p.text(q + vec2(7.0, -7.0), Align2::LEFT_BOTTOM, name, Tokens::ui(10.0), t.text_dim);
        }
        return;
    }
    if kind == ScopeKind::Histogram {
        return;
    }
    let (lo, hi) = o.range();
    let marks: &[f32] = if o.float { &[-0.25, 0.0, 0.25, 0.5, 0.75, 1.0, 1.25] } else { &[0.0, 0.25, 0.5, 0.75, 1.0] };
    for v in marks {
        let y = plot.max.y - (v - lo) / (hi - lo) * plot.height();
        p.line_segment([pos2(plot.min.x, y), pos2(plot.max.x, y)], line);
        let label = if o.float { format!("{v:.2}") } else { format!("{}", (v * 255.0).round() as i32) };
        p.text(pos2(plot.min.x - 4.0, y), Align2::RIGHT_CENTER, label, Tokens::ui(9.5), t.text_faint);
    }
    if matches!(kind, ScopeKind::ParadeRgb | ScopeKind::ParadeYuv) {
        for k in 1..3 {
            let x = plot.min.x + plot.width() * k as f32 / 3.0;
            p.line_segment([pos2(x, plot.min.y), pos2(x, plot.max.y)], line);
        }
    }
}

fn histogram(p: &egui::Painter, plot: Rect, s: &Scope) {
    let bars = scopes::histogram_bars(s);
    let max = bars.iter().flat_map(|b| b.iter()).copied().max().unwrap_or(1).max(1) as f32;
    let cols = [
        Color32::from_rgba_unmultiplied(230, 70, 70, 150),
        Color32::from_rgba_unmultiplied(70, 220, 90, 150),
        Color32::from_rgba_unmultiplied(80, 120, 255, 150),
    ];
    let n = bars[0].len().max(1) as f32;
    for (c, b) in bars.iter().enumerate() {
        let pts: Vec<egui::Pos2> =
            b.iter().enumerate().map(|(i, v)| pos2(plot.min.x + i as f32 / n * plot.width(), plot.max.y - (*v as f32 / max).sqrt() * plot.height())).collect();
        for (i, q) in pts.iter().enumerate() {
            p.line_segment([pos2(q.x, plot.max.y), *q], Stroke::new((plot.width() / n).max(1.0), cols[c].gamma_multiply(0.5)));
            if i > 0 {
                p.line_segment([pts[i - 1], *q], Stroke::new(1.0, cols[c]));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn image_from_color_image_composites_bg_over_premultiplied_alpha() {
        let pixels = vec![
            Color32::from_rgba_premultiplied(0, 0, 0, 0),
            Color32::from_rgba_premultiplied(128, 0, 0, 128),
            Color32::from_rgba_premultiplied(255, 128, 0, 255),
        ];
        let img = egui::ColorImage { size: [3, 1], source_size: egui::vec2(3.0, 1.0), pixels };
        let bg = [0.2, 0.4, 0.6];
        let out = image_from_color_image(&img, 480, bg);
        assert_eq!(out.width, 3);
        assert_eq!(out.height, 1);
        for (got, want) in out.data[0].iter().zip([0.2, 0.4, 0.6, 1.0]) {
            assert!((got - want).abs() < 1e-4, "{got} vs {want}");
        }
        let a = 128.0 / 255.0;
        let k = 1.0 - a;
        for (got, want) in out.data[1].iter().zip([a + bg[0] * k, bg[1] * k, bg[2] * k, 1.0]) {
            assert!((got - want).abs() < 1e-4, "{got} vs {want}");
        }
        for (got, want) in out.data[2].iter().zip([1.0, 128.0 / 255.0, 0.0, 1.0]) {
            assert!((got - want).abs() < 1e-4, "{got} vs {want}");
        }
    }
}
