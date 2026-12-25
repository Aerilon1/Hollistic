//! The clip inspector, drawn at the top of Effect Controls in the Edit view (it
//! scrolls with the settings).
//!
//! The selected clip's In, Out, Duration, Speed, Volume, fades, tracks and link, each an edit
//! through the same commands the timeline uses (`clip.trim`, `clip.stretch`, `clip.gain`,
//! `clip.fade`, `clip.ungroup`, `clip.detachAudio`, `clip.relink`), one undo step per drag
//! (merge keys `inspector.<field>.<layer>`). Two notices explain what would otherwise surprise:
//! a track that holds the clip's Video / Audio switch off (a change comes back when the track
//! does) and footage whose frame rate differs from the sequence's (it judders).
//!
//! Hollistic (In / Out animations): and the clip's In and Out Animation (`anim.applyInOut`; ids
//! `clipInspector.animIn`, `animOut`, at the end of the fade rows; their lengths and a row that
//! opens the Animations panel are in their popups).
//!
//! Automation ids: `clipInspector.<field>`. Hidden in Layer view and for layers without clip
//! metadata.

use effectcraft_engine::project::edit_sequence::{self, BarKind, FadeCurve, OverrideWhy};
use effectcraft_engine::project::{Comp, FrameBlend, Layer, LayerId, Project};
use effectcraft_engine::time::Tick;
use effectcraft_engine::time::{FrameRate, format_timecode_ae, parse_timecode};
use egui::{Align, Rect, pos2, vec2};
use serde_json::{Value, json};

use crate::automation::Registry;
use crate::i18n::{tr, tr_args};
use crate::widgets;
use crate::{EffectcraftApp, theme::Tokens};

type Cmds = Vec<(String, Value)>;

/// The Audio Track… dialog for the layers `p` names (default the selection): the
/// first of them with a choice of tracks gives the options and the current pick.
pub fn audio_track_form(s: &effectcraft_engine::Session, p: &Value) -> Option<(String, Vec<super::forms::Field>)> {
    use effectcraft_engine::project::audio_tracks;
    let comp = s.active_comp()?;
    let ids: Vec<LayerId> = match p.get("layers").and_then(Value::as_array) {
        Some(a) => a.iter().filter_map(|v| v.as_u64().map(LayerId)).collect(),
        None => s.state.selected_layers.clone(),
    };
    let l = ids.iter().filter_map(|id| comp.layer(*id)).find(|l| !audio_tracks::layer_options(l).is_empty())?;
    let options: Vec<(&str, Value)> = audio_tracks::layer_options(l).iter().enumerate().map(|(i, o)| (o.as_str(), json!(i))).collect();
    Some(("Audio Track".into(), vec![super::forms::Field::choice("track", "Audio Track", &options, audio_tracks::layer_track(l) as usize)]))
}

// ---------------------------------------------------------------- notices

/// Something about a clip that the user should know before editing it.
#[derive(Clone, Debug, PartialEq)]
pub enum Notice {
    /// A track holds the clip's Video (`audio` false) or Audio switch off.
    Override { audio: bool, why: OverrideWhy, track: String },
    /// The footage's frame rate differs from the sequence's.
    Rate { fps: f64, seq: f64 },
    /// The clip's file (or its proxy) is missing: why, and whether the clip
    /// has only sound (the layer timeline marked it by the layer's name).
    Missing { why: String, audio: bool },
}

/// `23.976`, `24`, `29.97`: a rate without trailing zeros.
pub fn fps_text(v: f64) -> String {
    let s = format!("{v:.3}");
    s.trim_end_matches('0').trim_end_matches('.').to_string()
}

impl Notice {
    /// The sentence, in the interface language.
    pub fn text(&self) -> String {
        match self {
            Notice::Override { audio, why: OverrideWhy::Off, track } => {
                if *audio {
                    tr_args("Muted by its track ({} is off): switch changes come back when the track is on", &[track])
                } else {
                    tr_args("Hidden by its track ({} is off): switch changes come back when the track is on", &[track])
                }
            }
            Notice::Override { why: OverrideWhy::Solo, track, .. } => {
                tr_args("Held off by a solo on another track ({} is not soloed): switch changes come back when the solo ends", &[track])
            }
            Notice::Rate { fps, seq } => {
                tr_args("This clip is {} fps in a {} fps sequence: motion may stutter. Smooth Motion smooths it.", &[&fps_text(*fps), &fps_text(*seq)])
            }
            Notice::Missing { why, .. } => why.clone(),
        }
    }

    /// Which bar of the clip carries the ⚠ for it.
    fn bar(&self) -> BarKind {
        match self {
            Notice::Override { audio: true, .. } | Notice::Missing { audio: true, .. } => BarKind::Audio,
            _ => BarKind::Video,
        }
    }
}

/// Every notice for clip `l` of `comp`.
pub fn notices(project: &Project, comp: &Comp, l: &Layer) -> Vec<Notice> {
    let mut out = vec![];
    if let Some(why) = l.source.item().and_then(|i| project.item(i)).and_then(effectcraft_engine::render::missing_item_problem) {
        out.push(Notice::Missing { why, audio: l.clip.as_ref().is_some_and(|m| m.video.is_none()) });
    }
    let Some(m) = l.clip.as_ref() else { return out };
    for audio in [false, true] {
        if let Some((why, track)) = edit_sequence::override_of(comp, l, audio) {
            out.push(Notice::Override { audio, why, track });
        }
    }
    // Blending already smooths a mismatched rate, so there is nothing to warn about then.
    if m.video.is_some()
        && l.switches.frame_blend == FrameBlend::Off
        && let Some(fps) = edit_sequence::footage_fps(project, l)
        && edit_sequence::rate_mismatch(fps, comp.frame_rate.as_f64())
    {
        out.push(Notice::Rate { fps, seq: comp.frame_rate.as_f64() });
    }
    out
}

/// The ⚠ tooltip for the `kind` bar of clip `l`, `None` when there is nothing to warn about.
pub fn bar_warning(project: &Project, comp: &Comp, l: &Layer, kind: BarKind) -> Option<String> {
    let texts: Vec<String> = notices(project, comp, l).iter().filter(|n| n.bar() == kind).map(Notice::text).collect();
    (!texts.is_empty()).then(|| texts.join("\n"))
}

// ---------------------------------------------------------------- pure helpers

/// A time the user typed: `2s` / `1.5s` seconds, otherwise a timecode (`0:00:02:00`, `200`) in
/// frames of `rate`.
pub fn parse_time(text: &str, rate: FrameRate) -> Option<Tick> {
    let text = text.trim();
    if let Some(num) = text.strip_suffix(['s', 'S']) {
        return num.trim().parse::<f64>().ok().filter(|v| v.is_finite()).map(Tick::from_seconds_f64);
    }
    parse_timecode(text, rate, false, 0).ok().map(|f| rate.tick_of(f))
}

/// The `clip.stretch` out-edge delta that gives a clip of length `len` and time-stretch `stretch`
/// (percent of length) the playback speed `speed` (percent).
pub fn speed_delta(len: Tick, stretch: f64, speed: f64) -> Tick {
    let target = 10_000.0 / speed.clamp(1.0, 10_000.0);
    let new_len = len.0 as f64 * target / stretch.abs().max(1e-6);
    Tick((new_len - len.0 as f64).round() as i64)
}

// ---------------------------------------------------------------- the clip as the inspector sees it

struct Snap {
    id: LayerId,
    rate: FrameRate,
    display_start: Tick,
    in_pt: Tick,
    out_pt: Tick,
    speed: f64,
    gain: Option<f64>,
    fade_in: Option<edit_sequence::Fade>,
    fade_out: Option<edit_sequence::Fade>,
    transition: bool,
    tracks: String,
    link: Option<u64>,
    joined: bool,
    selected: Vec<u64>,
    notices: Vec<Notice>,
    preserve_pitch: bool,
    /// The Audio Track popup's choices ("2: AAC Stereo [en] English"), empty when the file has one track, and the picked one.
    audio_tracks: Vec<String>,
    audio_track: u32,
    /// Hollistic: an adjustment clip: no footage, so no Speed (its length is its duration).
    adjustment: bool,
    /// Hollistic: Smooth Motion (an index of `clip_actions::SMOOTH`) for a clip with a picture.
    smooth: Option<usize>,
    /// Hollistic: how many masks a clip with a picture has and the last one's uid (the Mask row);
    /// None without a picture.
    masks: Option<(usize, u64)>,
    /// Hollistic: the uid of the layer's Masks group and whether the inspector's
    /// Masks section is open.
    mask_list: Option<(u64, bool)>,
    /// Hollistic (In / Out animations): the In and Out presets (id, seconds) of a clip with a
    /// picture; None without one.
    anims: Option<[Option<(String, f64)>; 2]>,
}

fn read(app: &EffectcraftApp) -> Option<Snap> {
    let comp = app.session.active_comp()?;
    let id = *app.session.state.selected_layers.first()?;
    let l = comp.layer(id)?;
    let m = l.clip.as_ref()?;
    let edit = comp.edit.as_ref()?;
    let name = |audio: bool| m.lane(audio).and_then(|i| edit.tracks(audio).get(i as usize)).map(|t| t.name.clone());
    let tracks = [name(false), name(true)].into_iter().flatten().collect::<Vec<_>>().join(" · ");
    Some(Snap {
        id,
        rate: comp.frame_rate,
        display_start: comp.display_start,
        in_pt: l.in_point,
        out_pt: l.out_point,
        speed: edit_sequence::speed_percent(l),
        gain: m.audio.and_then(|_| edit_sequence::level_db(l)),
        fade_in: m.fade_in,
        fade_out: m.fade_out,
        transition: m.transition_in.is_some(),
        tracks,
        link: m.link,
        joined: m.video.is_some() && m.audio.is_some(),
        selected: app.session.state.selected_layers.iter().map(|l| l.0).collect(),
        notices: notices(&app.session.project, comp, l),
        preserve_pitch: effectcraft_engine::project::audio_pitch::preserve_pitch(l),
        audio_tracks: effectcraft_engine::project::audio_tracks::layer_options(l).to_vec(),
        audio_track: effectcraft_engine::project::audio_tracks::layer_track(l),
        adjustment: edit_sequence::is_adjustment_clip(l),
        smooth: m.video.is_some().then(|| effectcraft_engine::commands::clip_actions::SMOOTH.iter().position(|s| s.2 == l.switches.frame_blend).unwrap_or(0)),
        masks: m.video.is_some().then(|| l.masks().map_or((0, 0), |g| (g.groups().count(), g.groups().last().map_or(0, |m| m.uid)))),
        mask_list: l.masks().map(|g| (g.uid, app.ui.inspector_open.contains(&g.uid))),
        anims: m.video.is_some().then(|| {
            let of = |a: &Option<edit_sequence::EdgeAnim>| a.as_ref().map(|a| (a.preset.clone(), a.len.seconds()));
            [of(&m.anim_in), of(&m.anim_out)]
        }),
    })
}

// ---------------------------------------------------------------- widgets

/// The text width a time field needs for `shown` (at least a full `00:00:00:00`), plus the
/// field's inner margins and the cursor.
pub fn timecode_width(ui: &egui::Ui, shown: &str) -> f32 {
    let measure = |s: &str| ui.painter().layout_no_wrap(s.to_string(), Tokens::mono(11.5), egui::Color32::WHITE).size().x;
    let margin = ui.spacing().button_padding.x.max(4.0) * 2.0 + 4.0;
    measure(shown).max(measure("00:00:00:00")) + margin
}

fn tc_id(field: &str, layer: LayerId) -> egui::Id {
    egui::Id::unique(("clipInspector.tc", field, layer.0))
}

/// A timecode text field showing `shown`; returns the text when the user commits it (Enter or
/// leaving the field), `None` otherwise or on Escape.
fn time_field(ui: &mut egui::Ui, auto: &mut Registry, field: &str, layer: LayerId, shown: &str) -> Option<String> {
    let ctx = ui.ctx().clone();
    let key = tc_id(field, layer);
    let mut text = ctx.data(|d| d.get_temp::<String>(key)).unwrap_or_else(|| shown.to_string());
    // Hollistic: wide enough for the whole timecode (78 px cut "0:00:22:14" to "0:00:22:1").
    let width = timecode_width(ui, shown);
    let r = ui.add(egui::TextEdit::singleline(&mut text).desired_width(width).font(Tokens::mono(11.5)));
    auto.add(&format!("clipInspector.{field}"), r.rect, field);
    let name = match field {
        "in" => "In",
        "out" => "Out",
        _ => "Duration",
    };
    crate::a11y::name(&r, tr(name));
    if r.gained_focus() {
        widgets::select_all(&ctx, r.id, &text);
    }
    let mut committed = None;
    if r.lost_focus() {
        if !ctx.input(|i| i.key_pressed(egui::Key::Escape)) && text.trim() != shown {
            committed = Some(text.clone());
        }
        if ctx.input(|i| i.key_pressed(egui::Key::Enter)) {
            crate::menus::enter_used(&ctx);
        }
        ctx.data_mut(|d| d.remove::<String>(key));
    } else if r.has_focus() {
        ctx.data_mut(|d| d.insert_temp(key, text));
    }
    committed
}

fn curve_combo(ui: &mut egui::Ui, auto: &mut Registry, field: &str, salt: (&str, u64), cur: FadeCurve, enabled: bool) -> Option<FadeCurve> {
    let mut picked = None;
    // Hollistic: as wide as the longest curve name plus the arrow (70 px wrapped "Smooth" to "Smo/h").
    let font = egui::TextStyle::Button.resolve(ui.style());
    let longest =
        FadeCurve::ALL.iter().map(|c| ui.painter().layout_no_wrap(tr(c.label()).to_string(), font.clone(), egui::Color32::WHITE).size().x).fold(0.0, f32::max);
    let width = longest + ui.spacing().icon_width + ui.spacing().button_padding.x * 2.0 + 6.0;
    ui.add_enabled_ui(enabled, |ui| {
        let r = craft_ui::ComboBox::from_id_salt(salt).selected_text(tr(cur.label())).width(width.max(70.0)).show_ui(ui, |ui| {
            for c in FadeCurve::ALL {
                if ui.selectable_label(c == cur, tr(c.label())).clicked() {
                    picked = Some(c);
                }
            }
        });
        auto.add(&format!("clipInspector.{field}"), r.response.rect, field);
        crate::a11y::name(&r.response, tr(if field.starts_with("fadeOut") { "Fade Out Curve" } else { "Fade In Curve" }));
    });
    picked
}

/// Hollistic (In / Out animations): the In (or Out) Animation at the end of the Fade In (Out) row: a
/// preset popup (`None` removes; its length at its top while one is set; its last row opens the
/// Animations panel). Ids
/// `clipInspector.animIn` / `animOut` (the popup; its rows `clipInspector.animIn.<preset>`),
/// `clipInspector.animInLength` / `animOutLength`, `clipInspector.animIn.more`.
#[allow(clippy::too_many_arguments)]
fn anim_row(
    ui: &mut egui::Ui,
    auto: &mut Registry,
    cmds: &mut Cmds,
    end_merge: &mut bool,
    layers: &Value,
    id: LayerId,
    edge: edit_sequence::Edge,
    cur: Option<&(String, f64)>,
    merge: &dyn Fn(&str) -> String,
) {
    use edit_sequence::anim;
    let (field, label) = if edge == edit_sequence::Edge::In { ("animIn", "In Animation") } else { ("animOut", "Out Animation") };
    // The popup shows the preset's short name and arrow ("Slide + Fade →"); its full name, the
    // length and every preset are in the popup.
    let preset = cur.and_then(|(p, _)| anim::preset(p)).filter(|p| p.id != anim::NONE);
    let shown = preset.map_or_else(
        // No animation: the popup reads as what it does.
        || "Animate".to_string(),
        |p| {
            let arrow = p.arrow(edge);
            if arrow.is_empty() { p.label.to_string() } else { format!("{} {arrow}", p.label) }
        },
    );
    // Hollistic: as wide as the shown name plus the arrow (a longer one wrapped).
    let font = egui::TextStyle::Button.resolve(ui.style());
    let text_w = ui.painter().layout_no_wrap(shown.clone(), font, egui::Color32::WHITE).size().x;
    let width = (text_w + ui.spacing().icon_width + ui.spacing().button_padding.x * 2.0 + 6.0).max(72.0);
    // As tall as every preset (the window caps it; it showed 6 of 23).
    let r = craft_ui::ComboBox::from_id_salt(("clipInspector.anim", field, id.0)).selected_text(shown).width(width).height(f32::INFINITY).show_ui(ui, |ui| {
        if let Some((preset, len)) = cur {
            ui.horizontal(|ui| {
                ui.label("Length");
                let mut v = *len;
                let r = ui.add(widgets::drag_value(egui::DragValue::new(&mut v).range(0.04..=600.0).speed(0.02).max_decimals(2).suffix(" s")));
                auto.add(&format!("clipInspector.{field}Length"), r.rect, &format!("{label} Length"));
                crate::a11y::name(&r, tr(&format!("{label} Length")));
                if r.changed() && v > 0.0 {
                    let key = format!("{field}Length");
                    cmds.push(("anim.applyInOut".into(), json!({"layers": layers, "preset": preset, "edge": edge.id(), "duration": v, "merge": merge(&key)})));
                }
                *end_merge |= r.drag_stopped() || r.lost_focus();
            });
            ui.separator();
        }
        for p in anim::PRESETS {
            let on = cur.map_or(p.id == anim::NONE, |(c, _)| c == p.id);
            let row = ui.selectable_label(on, p.name(edge)).on_hover_text(p.about);
            auto.add(&format!("clipInspector.{field}.{}", p.id), row.rect, p.name(edge));
            if row.clicked() && !on {
                // A new preset keeps the length already set (its own when there was none).
                let mut q = json!({"layers": layers, "preset": p.id, "edge": edge.id()});
                if let Some((_, len)) = cur.filter(|_| p.id != anim::NONE) {
                    q["duration"] = json!(len);
                }
                cmds.push(("anim.applyInOut".into(), q));
                *end_merge = true;
            }
        }
        ui.separator();
        let more = ui.selectable_label(false, "More in the Animations panel").on_hover_text("Every In and Out animation, with previews");
        auto.add(&format!("clipInspector.{field}.more"), more.rect, "More animations");
        if more.clicked() {
            cmds.push(("window.panel".into(), json!({"panel": "animations"})));
        }
    });
    auto.add(&format!("clipInspector.{field}"), r.response.rect, label);
    crate::a11y::name(&r.response, tr(label));
    let tip = match (preset, cur) {
        (Some(p), Some((_, len))) => format!("{label}: {}, {len:.2} s", p.name(edge)),
        _ => format!("{label}: none (In / Out animations: slide, zoom, pop, wipe...)"),
    };
    let _ = r.response.on_hover_text(tip);
}

/// The inspector's body. Fills `cmds` with the edits and `end_merge` when a drag ended.
fn body(ui: &mut egui::Ui, auto: &mut Registry, t: &Tokens, s: &Snap, cmds: &mut Cmds, end_merge: &mut bool, toggle: &mut Option<u64>) {
    let id = s.id;
    let layers = json!([id.0]);
    let fr = s.rate;
    let merge = |field: &str| format!("inspector.{field}.{}", id.0);
    ui.spacing_mut().item_spacing = vec2(6.0, 4.0);
    ui.spacing_mut().interact_size.y = 18.0;
    let dim = |text: String| egui::RichText::new(text).size(11.0).color(t.text_dim);
    let tc = |tk: Tick| format_timecode_ae(fr.frame_at(tk + s.display_start), fr, false);
    let frames = |tk: Tick| format_timecode_ae(fr.frame_at(tk), fr, false);

    // In / Out / Duration.
    ui.horizontal_wrapped(|ui| {
        ui.label(dim(tr("In").to_string()));
        if let Some(v) = time_field(ui, auto, "in", id, &tc(s.in_pt))
            && let Some(at) = parse_time(&v, fr)
        {
            let to = if v.trim().ends_with(['s', 'S']) { at } else { at - s.display_start };
            cmds.push(("clip.trim".into(), json!({"layers": layers, "edge": "in", "delta": (to - s.in_pt).seconds(), "resolve": true, "merge": null})));
            *end_merge = true;
        }
        ui.label(dim(tr("Out").to_string()));
        if let Some(v) = time_field(ui, auto, "out", id, &tc(s.out_pt))
            && let Some(at) = parse_time(&v, fr)
        {
            let to = if v.trim().ends_with(['s', 'S']) { at } else { at - s.display_start };
            cmds.push(("clip.trim".into(), json!({"layers": layers, "edge": "out", "delta": (to - s.out_pt).seconds(), "resolve": true, "merge": null})));
            *end_merge = true;
        }
        // The label goes to the next row with its field, not alone at the end of this one.
        if ui.available_size_before_wrap().x < 150.0 {
            ui.end_row();
        }
        ui.label(dim(tr("Duration").to_string()));
        if let Some(v) = time_field(ui, auto, "duration", id, &frames(s.out_pt - s.in_pt))
            && let Some(d) = parse_time(&v, fr).filter(|d| *d > Tick::ZERO)
        {
            cmds.push((
                "clip.trim".into(),
                json!({"layers": layers, "edge": "out", "delta": (s.in_pt + d - s.out_pt).seconds(), "resolve": true, "merge": null}),
            ));
            *end_merge = true;
        }
    });

    // Speed / Volume (an adjustment clip has neither: no footage, no sound).
    if !s.adjustment {
        ui.horizontal_wrapped(|ui| {
            ui.label(dim(tr("Speed").to_string()));
            let mut speed = s.speed;
            let r = ui.add(widgets::drag_value(egui::DragValue::new(&mut speed).range(1.0..=10_000.0).speed(0.5).max_decimals(1).suffix("%")));
            auto.add("clipInspector.speed", r.rect, "Speed");
            crate::a11y::name(&r, tr("Speed"));
            if r.changed() && (speed - s.speed).abs() > 1e-9 {
                // Hollistic: the speed itself (the engine works the length out from the source frames,
                // so repeated changes don't creep).
                cmds.push(("clip.stretch".into(), json!({"layers": layers, "edge": "out", "speed": speed, "merge": merge("speed")})));
            }
            // A typed time settles (`resolve`: the transitions whose overlap the edit
            // took away go, as at the end of a timeline drag); a speed change settles when it ends.
            let dirty = egui::Id::unique(("clipInspector.speedDirty", id.0));
            let ctx = ui.ctx().clone();
            if r.changed() {
                ctx.data_mut(|d| d.insert_temp(dirty, true));
            }
            if (r.drag_stopped() || r.lost_focus()) && ctx.data_mut(|d| d.remove_temp::<bool>(dirty)).unwrap_or(false) {
                cmds.push(("clip.stretch".into(), json!({"layers": layers, "edge": "out", "delta": 0, "resolve": true, "merge": merge("speed")})));
            }
            *end_merge |= r.drag_stopped() || r.lost_focus();
            // Hollistic: Smooth Motion (frame blending in plain words), for a clip with a picture.
            if let Some(cur) = s.smooth {
                ui.label(dim(tr("Smooth Motion").to_string()));
                let choices = effectcraft_engine::commands::clip_actions::SMOOTH;
                let name = choices.get(cur).map_or("Off", |c| c.0);
                let r = craft_ui::ComboBox::from_id_salt(("clipInspector.smooth", id.0)).selected_text(tr(name)).show_ui(ui, |ui| {
                    for (i, c) in choices.iter().enumerate() {
                        let row = ui.selectable_label(i == cur, tr(c.0));
                        auto.add(&format!("clipInspector.smooth.{}", c.1), row.rect, c.0);
                        if row.clicked() && i != cur {
                            cmds.push(("layer.frameBlending".into(), json!({"layers": layers, "mode": c.3})));
                        }
                    }
                });
                auto.add("clipInspector.smooth", r.response.rect, "Smooth Motion");
                crate::a11y::name(&r.response, tr("Smooth Motion"));
                r.response.on_hover_text(tr(
                    "Fills in frames so slow motion plays smoothly: Blend mixes frames, Optical Flow follows the motion, AI makes new frames",
                ));
            }
            // Preserve Pitch, for a clip with sound.
            if s.gain.is_some() {
                let mut on = s.preserve_pitch;
                let r = ui.checkbox(&mut on, tr("Preserve Pitch")).on_hover_text(tr("Keep the sound's pitch when the speed changes"));
                auto.add("clipInspector.preservePitch", r.rect, "Preserve Pitch");
                if r.changed() {
                    cmds.push(("layer.setPreservePitch".into(), json!({"layers": layers, "on": on})));
                }
            }
            if let Some(db) = s.gain {
                ui.label(dim(tr("Volume").to_string()));
                let mut v = db;
                let r = ui.add(widgets::drag_value(
                    egui::DragValue::new(&mut v).range(edit_sequence::SILENT_DB..=24.0).speed(0.2).fixed_decimals(1).suffix(tr(" dB")),
                ));
                auto.add("clipInspector.volume", r.rect, "Volume");
                if r.changed() {
                    cmds.push(("clip.gain".into(), json!({"layers": layers, "db": v, "merge": merge("volume")})));
                }
                *end_merge |= r.drag_stopped() || r.lost_focus();
            }
        });
    }

    // Audio Track, for a clip whose file has several audio tracks.
    if s.audio_tracks.len() >= 2 {
        ui.horizontal_wrapped(|ui| {
            ui.label(dim(tr("Audio Track").to_string()));
            // Never empty: an empty combo has no accessible name (its track names may still be loading).
            let shown = s
                .audio_tracks
                .get(s.audio_track as usize)
                .filter(|t| !t.trim().is_empty())
                .cloned()
                .unwrap_or_else(|| format!("{} {}", tr("Track"), s.audio_track.saturating_add(1)));
            let r = craft_ui::ComboBox::from_id_salt(("clipInspector.audioTrack", id.0)).selected_text(shown).width(220.0).show_ui(ui, |ui| {
                for (i, label) in s.audio_tracks.iter().enumerate() {
                    let label = if label.trim().is_empty() { format!("{} {}", tr("Track"), i + 1) } else { label.clone() };
                    if ui.selectable_label(i as u32 == s.audio_track, label).clicked() {
                        cmds.push(("audio.setTrack".into(), json!({"layers": layers, "track": i})));
                    }
                }
            });
            crate::a11y::name(&r.response, tr("Audio Track"));
            auto.add("clipInspector.audioTrack", r.response.rect, "Audio Track");
        });
    }

    // Fades: one row each (Hollistic: side by side the Fade Out curve was cut to "Smo…" in a
    // panel 1366 px screens give the inspector).
    for (out, f, field) in [(false, s.fade_in, "fadeIn"), (true, s.fade_out, "fadeOut")] {
        ui.horizontal_wrapped(|ui| {
            let edge = if out { "out" } else { "in" };
            ui.label(dim(tr(if out { "Fade Out" } else { "Fade In" }).to_string()));
            let in_transition = !out && s.transition;
            let mut len = f.map(|f| f.len.seconds()).unwrap_or(0.0);
            ui.add_enabled_ui(!in_transition, |ui| {
                let r = ui.add(widgets::drag_value(egui::DragValue::new(&mut len).range(0.0..=600.0).speed(0.02).max_decimals(2).suffix(" s")));
                let r = r.on_disabled_hover_text(tr("Remove the transition at this clip's in point first: a fade in there is refused."));
                auto.add(&format!("clipInspector.{field}"), r.rect, if out { "Fade Out" } else { "Fade In" });
                if r.changed() {
                    cmds.push(("clip.fade".into(), json!({"layers": layers, "edge": edge, "length": len, "merge": merge(field)})));
                }
                *end_merge |= r.drag_stopped() || r.lost_focus();
            });
            let cur = f.map(|f| f.curve).unwrap_or_default();
            if let Some(c) =
                curve_combo(ui, auto, &format!("{field}Curve"), ("clipInspector.curve", id.0 * 2 + out as u64), cur, f.is_some_and(|f| f.len > Tick::ZERO))
            {
                cmds.push(("clip.fade".into(), json!({"layers": layers, "edge": edge, "curve": c.id()})));
                *end_merge = true;
            }
            // Hollistic (In / Out animations): the edge's In or Out animation on the same row (no
            // taller inspector; it wraps in a narrow one).
            if let Some(cur) = s.anims.as_ref().and_then(|a| a.get(usize::from(out))) {
                let e = if out { edit_sequence::Edge::Out } else { edit_sequence::Edge::In };
                anim_row(ui, auto, cmds, end_merge, &layers, id, e, cur.as_ref(), &merge);
            }
        });
    }

    // Tracks and link.
    ui.horizontal_wrapped(|ui| {
        if !s.tracks.is_empty() {
            ui.label(dim(tr("Track").to_string()));
            let r = ui.label(egui::RichText::new(&s.tracks).size(11.0));
            auto.add("clipInspector.track", r.rect, "Track");
        }
        if s.link.is_some() {
            ui.label(dim(tr("Linked").to_string()));
            let b = ui.small_button(tr("Unlink"));
            auto.add("clipInspector.unlink", b.rect, "Unlink");
            if b.clicked() {
                cmds.push(("clip.ungroup".into(), json!({"layers": layers})));
            }
        }
        if s.joined {
            let b = ui.small_button(tr("Detach Audio"));
            auto.add("clipInspector.detach", b.rect, "Detach Audio");
            if b.clicked() {
                cmds.push(("clip.detachAudio".into(), json!({"layers": layers})));
            }
        }
        if s.selected.len() >= 2 {
            let b = ui.small_button(tr("Link"));
            auto.add("clipInspector.link", b.rect, "Link");
            if b.clicked() {
                cmds.push(("clip.relink".into(), json!({"layers": s.selected})));
            }
        }
        // Hollistic: Mask: a preset shape masks the clip; the Pen
        // and shape tools draw others, and the mask's own settings are in Effect Controls. On this
        // row so the inspector grows no taller.
        if let Some((n, last)) = s.masks {
            mask_controls(ui, auto, t, id, (n, last), s.mask_list, cmds, toggle);
        }
    });

    // Notices.
    for n in &s.notices {
        ui.add_space(2.0);
        let (key, tip) = match n {
            Notice::Override { audio, .. } => {
                (if *audio { "clipInspector.notice.audioOverride" } else { "clipInspector.notice.videoOverride" }, "Track override")
            }
            Notice::Rate { .. } => ("clipInspector.notice.fps", "Frame rate"),
            Notice::Missing { .. } => ("clipInspector.notice.missing", "Missing file"),
        };
        let r = ui.horizontal_wrapped(|ui| {
            ui.label(egui::RichText::new("⚠").color(t.warning));
            ui.add(egui::Label::new(egui::RichText::new(n.text()).size(11.0).color(t.warning)).wrap());
        });
        auto.add(key, r.response.rect, tip);
        if matches!(n, Notice::Rate { .. }) {
            let b = ui.small_button(tr("Turn on Smooth Motion"));
            auto.add("clipInspector.frameBlend", b.rect, "Turn on Smooth Motion");
            if b.clicked() {
                cmds.push(("layer.setSwitch".into(), json!({"layers": layers, "switch": "frameBlend", "value": true})));
            }
        }
    }
}

/// Hollistic: the mask presets the inspector's Mask row offers: (label, `layer.addMask` shape).
pub const MASK_PRESETS: [(&str, &str); 5] = [("Rectangle", "rect"), ("Rounded", "rounded"), ("Ellipse", "ellipse"), ("Polygon", "polygon"), ("Star", "star")];

/// Hollistic: the mask controls: "Add mask" with the preset shapes (a mask centred on the clip,
/// 60 % of its size), how many masks the clip has, and Remove for the last one.
/// Hollistic: the count opens or closes the inspector's Masks list (`list`: the
/// Masks group and whether its list is open), which edits each mask.
#[allow(clippy::too_many_arguments)]
fn mask_controls(
    ui: &mut egui::Ui,
    auto: &mut Registry,
    t: &Tokens,
    id: LayerId,
    (n, last): (usize, u64),
    list: Option<(u64, bool)>,
    cmds: &mut Cmds,
    toggle: &mut Option<u64>,
) {
    ui.label(egui::RichText::new(tr("Mask")).size(11.0).color(t.text_dim));
    let r = ui.menu_button(tr("Add mask"), |ui| {
        for (label, shape) in MASK_PRESETS {
            let b = ui.button(tr(label));
            auto.add(&format!("clipInspector.mask.{shape}"), b.rect, label);
            if b.clicked() {
                cmds.push(("layer.addMask".into(), json!({"layer": id.0, "shape": shape})));
                ui.close();
            }
        }
    });
    auto.add("clipInspector.mask.add", r.response.rect, "Add mask");
    r.response.on_hover_text(tr("Add a mask of a preset shape to the clip"));
    if n > 0 {
        let count = if n == 1 { tr("1 mask").to_string() } else { tr_args("{} masks", &[&n.to_string()]) };
        // The count opens the Masks list below (each mask's mode, feather, opacity…).
        let open = list.is_some_and(|(_, open)| open);
        let r = ui
            .add(egui::Button::new(egui::RichText::new(format!("{count} {}", if open { "▾" } else { "▸" })).size(11.0).color(t.text_dim)).frame(false))
            .on_hover_text(tr("Show each mask's settings"));
        auto.add("clipInspector.mask.count", r.rect, "Masks");
        if r.clicked() {
            *toggle = list.map(|(uid, _)| uid);
        }
        let b = ui.small_button(tr("Remove")).on_hover_text(tr("Remove the last mask"));
        auto.add("clipInspector.mask.remove", b.rect, "Remove mask");
        if b.clicked() {
            cmds.push(("mask.remove".into(), json!({"layer": id.0, "mask": last})));
        }
    }
}

/// Draw the inspector at the top of `rect` and move `rect`'s top below it, clipped to `ui`'s clip
/// (Effect Controls draws it at the top of its scrolled list). Returns whether it drew
/// (Edit view, a selected clip).
pub fn show(app: &mut EffectcraftApp, ui: &mut egui::Ui, rect: &mut Rect) -> bool {
    // Tell `custom_fx_ui` whether the shown layer is an audio bus (its "layers only" note).
    let shown = app.session.active_comp().and_then(|c| app.session.state.selected_layers.first().and_then(|id| c.layer(*id)));
    super::custom_fx_ui::set_panel_layer(shown);
    if !super::edit_timeline::edit_view(app) {
        return false;
    }
    let Some(s) = read(app) else { return false };
    let ctx = ui.ctx().clone();
    let t = app.tokens;
    let area = Rect::from_min_max(pos2(rect.min.x + 8.0, rect.min.y + 4.0), pos2(rect.max.x - 8.0, rect.max.y));
    if area.width() < 80.0 {
        return false;
    }
    let mut child = ui.new_child(egui::UiBuilder::new().max_rect(area).layout(egui::Layout::top_down(Align::Min)));
    child.set_clip_rect(rect.intersect(ui.clip_rect()));
    let (mut cmds, mut end_merge) = (Cmds::new(), false);
    let mut toggle = None;
    body(&mut child, &mut app.auto, &t, &s, &mut cmds, &mut end_merge, &mut toggle);
    if let Some(uid) = toggle
        && !app.ui.inspector_open.remove(&uid)
    {
        app.ui.inspector_open.insert(uid);
    }
    let height = (child.min_rect().height() + 10.0).min(rect.height());
    let whole = Rect::from_min_size(rect.min, vec2(rect.width(), height));
    app.auto.add("clipInspector", whole, "Clip Inspector");
    ui.painter().with_clip_rect(rect.intersect(ui.clip_rect())).line_segment([whole.left_bottom(), whole.right_bottom()], egui::Stroke::new(1.0, t.separator));
    rect.min.y += height;
    for (id, params) in cmds {
        if let Err(e) = crate::menus::invoke(app, &ctx, &id, params) {
            app.ui.status = e;
        }
    }
    if end_merge {
        app.session.history.merge_key = None;
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn typed_times_are_seconds_or_timecode() {
        let fr = FrameRate::FPS_30;
        assert_eq!(parse_time("2s", fr), Some(Tick::from_seconds_f64(2.0)));
        assert_eq!(parse_time(" 1.5 S ", fr), Some(Tick::from_seconds_f64(1.5)));
        assert_eq!(parse_time("0:00:02:00", fr), Some(fr.tick_of(60)));
        assert_eq!(parse_time("0:00:00:15", fr), Some(fr.tick_of(15)));
        assert_eq!(parse_time("two", fr), None);
        assert_eq!(parse_time("", fr), None);
        assert_eq!(parse_time("NaNs", fr), None);
    }

    #[test]
    fn a_speed_change_is_the_length_change_that_gives_it() {
        let ten = Tick::from_seconds_f64(10.0);
        // 50 % plays twice as long; 200 % half as long.
        assert_eq!(speed_delta(ten, 100.0, 50.0), ten);
        assert_eq!(speed_delta(ten, 100.0, 200.0), Tick::from_seconds_f64(-5.0));
        assert_eq!(speed_delta(ten, 100.0, 100.0), Tick::ZERO);
        // A clip already at 50 % (stretch 200) going back to 100 % halves.
        assert_eq!(speed_delta(Tick::from_seconds_f64(20.0), 200.0, 100.0), Tick::from_seconds_f64(-10.0));
        // A reversed clip (negative stretch) reads by magnitude.
        assert_eq!(speed_delta(ten, -100.0, 50.0), ten);
        // Out-of-range input clamps instead of dividing by zero.
        let _ = speed_delta(ten, 0.0, 0.0);
    }

    #[test]
    fn rates_print_without_trailing_zeros() {
        assert_eq!(fps_text(24.0), "24");
        assert_eq!(fps_text(23.976_023_976), "23.976");
        assert_eq!(fps_text(29.97), "29.97");
    }
}
