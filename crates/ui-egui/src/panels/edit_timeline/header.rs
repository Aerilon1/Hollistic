//! The track headers and the caption lane's delete dialog (split out of `panels/edit_timeline.rs`; a pure move).

use super::*;

/// The section stripes of the track headers.
const VIDEO_STRIPE: Color32 = Color32::from_rgb(92, 140, 220);
const AUDIO_STRIPE: Color32 = Color32::from_rgb(86, 178, 126);
pub(super) const FX_STRIPE: Color32 = Color32::from_rgb(170, 112, 214);

/// What a track header needs besides the track: how many clips lie on it and where
/// its own row ends (the edge that resizes it; overflow rows below it do not count).
#[derive(Clone, Copy, Debug)]
pub(super) struct HeaderInfo {
    pub(super) clips: usize,
    pub(super) own_bottom: f32,
    /// The audio track's bus (None: it has none yet).
    pub(super) bus: Option<super::audio_bus_ui::BusInfo>,
}

/// `text` cut to fit `max_w` with a trailing "…" (`width` measures a string).
pub(super) fn truncate_to(text: &str, max_w: f32, width: impl Fn(&str) -> f32) -> String {
    if width(text) <= max_w {
        return text.to_string();
    }
    let chars: Vec<char> = text.chars().collect();
    let with_dots = |n: usize| format!("{}…", chars[..n].iter().collect::<String>().trim_end());
    let (mut lo, mut hi) = (0, chars.len());
    while lo < hi {
        let mid = (lo + hi).div_ceil(2);
        if width(&with_dots(mid)) <= max_w {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    with_dots(lo)
}

/// The track height closest to `px` points, and its `tracks.set` name.
pub(super) fn nearest_height(px: f32) -> (edit_sequence::TrackHeight, &'static str) {
    use edit_sequence::TrackHeight::{Large, Normal, Small};
    [(Small, "small"), (Normal, "normal"), (Large, "large")]
        .into_iter()
        .min_by(|a, b| (a.0.px() - px).abs().total_cmp(&(b.0.px() - px).abs()))
        .unwrap_or((Normal, "normal"))
}

/// One track header: name, the eye / speaker, solo and lock toggles; right-click for the
/// track menu; double-click the name to rename.
#[allow(clippy::too_many_arguments)]
pub(super) fn track_header(
    app: &mut EffectcraftApp,
    ui: &mut egui::Ui,
    hp: &egui::Painter,
    t: &Tokens,
    hr: Rect,
    audio: bool,
    lane: u16,
    tr: &Track,
    info: HeaderInfo,
    st: &mut PanelState,
    actions: &mut Vec<(String, Value)>,
) {
    let kind = if audio { "a" } else { "v" };
    hp.rect_filled(hr.shrink2(vec2(0.0, 0.5)), 0.0, if audio { t.row_alt } else { t.row });
    hp.line_segment([pos2(hr.min.x, hr.max.y - 0.5), pos2(hr.max.x, hr.max.y - 0.5)], Stroke::new(1.0, t.separator));
    // The section's colour stripe on the left edge.
    hp.rect_filled(Rect::from_min_max(hr.min, pos2(hr.min.x + 3.0, hr.max.y - 0.5)), 0.0, if audio { AUDIO_STRIPE } else { VIDEO_STRIPE });
    super::captions::lane::header(app, hp, t, hr, audio, lane, tr); // The CC badge and the caption colour
    let cy = hr.min.y + (hr.height().min(30.0)) / 2.0;
    // The switches sit in fixed columns (lock, solo, mute / hide from the right) so they
    // line up across tracks; the name has the room left of the third column.
    let col = |k: f32| hr.max.x - 26.0 - 24.0 * k;
    // An audio track's FX button takes the fourth column, so its name has one less.
    let icons_x = col(if audio { 3.0 } else { 2.0 });
    let name_x = hr.min.x + 8.0 + super::captions::lane::name_shift(audio, tr); // Right of the CC badge
    let name_w = (icons_x - 4.0 - name_x).max(24.0);
    let name_r = Rect::from_min_size(pos2(name_x, cy - 10.0), vec2(name_w, 20.0));
    let renaming = st.rename.as_ref().is_some_and(|(a, l, _)| *a == audio && *l == lane);
    // Hollistic: before the header's own controls, so they lie over it (after them it took the volume
    // and pan fields' double-clicks).
    // While the name is edited the menu area stops left of the field (over it,
    // it took the field's presses: the field lost its focus and committed half a rename).
    let menu_x = if renaming { name_r.min.x } else { icons_x - 4.0 };
    let menu = ui.interact(Rect::from_min_max(hr.min, pos2(menu_x, hr.max.y)), egui::Id::unique(("edit-track-menu", audio, lane)), Sense::click());
    if renaming {
        if let Some((_, _, buf)) = st.rename.as_mut() {
            let mut child = ui.new_child(egui::UiBuilder::new().max_rect(name_r));
            let r = child.add(egui::TextEdit::singleline(buf).desired_width(name_w));
            let lost = r.lost_focus(); // Read before any request (a request this frame would hide it)
            if !lost {
                let text = buf.clone();
                widgets::keep_focus(ui.ctx(), &r, &text); // The app's inline-editor focus (select all, kept)
            }
            if lost {
                let name = buf.clone();
                if !ui.input(|i| i.key_pressed(egui::Key::Escape)) {
                    actions.push(("tracks.set".into(), json!({"audio": audio, "index": lane, "name": name})));
                }
                crate::menus::enter_used(ui.ctx());
                st.rename = None;
            }
        }
    } else {
        // A name that does not fit ends in "…" (the tooltip has all of it).
        let font = Tokens::semibold(11.5);
        let shown = truncate_to(&tr.name, name_w, |text| hp.layout_no_wrap(text.to_string(), font.clone(), t.text).size().x);
        hp.text(name_r.left_center(), Align2::LEFT_CENTER, &shown, font, if tr.off { t.text_faint } else { t.text });
        if shown != tr.name {
            ui.interact(name_r, egui::Id::unique(("edit-track-name-tip", audio, lane)), Sense::hover()).on_hover_text(tr.name.clone());
        }
    }
    app.auto.add(&format!("edit.track.{kind}.{lane}"), hr, &tr.name);
    app.auto.add(&format!("edit.track.{kind}.{lane}.name"), name_r, &tr.name);
    let buttons: Vec<(Icon, bool, &str, &str, f32)> = if audio {
        vec![
            (Icon::Lock, tr.locked, "locked", "Lock track", 0.0),
            (Icon::Solo, tr.solo, "solo", "Solo track", 1.0),
            (Icon::Speaker, !tr.off, "off", "Mute track", 2.0),
        ]
    } else {
        vec![(Icon::Lock, tr.locked, "locked", "Lock track", 0.0), (Icon::Eye, !tr.off, "off", "Hide track", 2.0)]
    };
    for (icon, on, field, tip, column) in buttons {
        let r = Rect::from_min_size(pos2(col(column), cy - 10.0), vec2(20.0, 20.0));
        let resp = widgets::icon_button(ui, r, icon, on, t, egui::Id::unique(("edit-track", audio, lane, field))).on_hover_text(crate::i18n::tr(tip));
        app.auto.add(&format!("edit.track.{kind}.{lane}.{field}"), r, tip);
        if resp.clicked() {
            let cur = match field {
                "locked" => tr.locked,
                "solo" => tr.solo,
                _ => tr.off,
            };
            actions.push(("tracks.set".into(), json!({"audio": audio, "index": lane, field: !cur})));
        }
    }
    // The audio track's FX button (its bus in Effect Controls), left of the switches.
    if audio {
        let r = Rect::from_min_size(pos2(col(3.0), cy - 10.0), vec2(20.0, 20.0));
        super::audio_bus_ui::fx_button(
            app,
            ui,
            t,
            r,
            lane,
            info.bus.is_some_and(|b| b.lit),
            info.bus.and_then(|b| b.duck),
            info.bus.map_or(0, |b| b.inert),
            actions,
        );
    }
    // Audio track volume (drag; double-click to type).
    if audio && hr.height() >= 40.0 {
        let gr = Rect::from_min_size(pos2(hr.min.x + 8.0, cy + 10.0), vec2(64.0, 17.0));
        let mut g = tr.gain_db;
        // A field as high as its slot (the theme's 22 px minimum spilled under the
        // row's separator at Normal height).
        let r = ui
            .scope_builder(egui::UiBuilder::new().max_rect(gr), |ui| {
                ui.spacing_mut().interact_size.y = gr.height();
                ui.spacing_mut().button_padding.y = 1.0;
                ui.add_sized(
                    gr.size(),
                    egui::DragValue::new(&mut g).range(edit_sequence::SILENT_DB..=12.0).speed(0.2).fixed_decimals(1).suffix(crate::i18n::tr(" dB")),
                )
            })
            .inner;
        app.auto.add(&format!("edit.track.a.{lane}.gain"), r.rect, "Track volume");
        if r.changed() {
            actions.push(("tracks.set".into(), json!({"audio": true, "index": lane, "gain": g, "merge": format!("edit-track-gain-{lane}")})));
        }
        if r.drag_stopped() || r.lost_focus() {
            actions.push(("__endMerge".into(), json!({})));
        }
        // The pan field beside the volume (the volume field keeps its rect).
        let pr = Rect::from_min_size(pos2(gr.max.x + 4.0, gr.min.y), vec2(super::audio_bus_ui::PAN_W, gr.height()));
        super::audio_bus_ui::pan_field(app, ui, pr, lane, tr.pan, actions);
    }
    // How many clips lie on the track (at Normal height and above), under the name or
    // beside the volume field (and the pan field).
    if hr.height() >= 40.0 {
        let text = if info.clips == 1 { crate::i18n::tr("1 clip").to_string() } else { crate::i18n::tr_args("{} clips", &[&info.clips]) };
        let x = if audio { hr.min.x + 8.0 + 64.0 + 4.0 + super::audio_bus_ui::PAN_W + 6.0 } else { hr.min.x + 8.0 };
        // Hollistic: cut at the header's edge, not drawn over the lanes.
        let room = Rect::from_min_size(pos2(x, cy + 12.0), vec2((hr.max.x - 4.0 - x).max(0.0), 13.0));
        hp.with_clip_rect(room.intersect(hp.clip_rect())).text(pos2(x, cy + 18.5), Align2::LEFT_CENTER, &text, Tokens::ui(10.0), t.text_faint);
        app.auto.add(&format!("edit.track.{kind}.{lane}.count"), Rect::from_min_size(room.min, vec2(room.width().min(56.0), 13.0)), &text);
    }
    let caption_lane = caption_lane_info(app, audio, tr);
    // The clips with sound on this audio lane (Caption This Track…).
    let lane_speech: Vec<u64> = match app.session.active_comp() {
        Some(c) if audio => c
            .layers
            .iter()
            .filter(|l| l.clip.as_ref().and_then(|m| m.audio) == Some(lane) && super::captions::layer_has_speech(&app.session.project, l))
            .map(|l| l.id.0)
            .collect(),
        _ => vec![],
    };
    // No clip to caption but a precomp with sound on this audio lane.
    let lane_precomp = lane_speech.is_empty()
        && audio
        && app.session.active_comp().is_some_and(|c| {
            c.layers.iter().any(|l| l.clip.as_ref().and_then(|m| m.audio) == Some(lane) && super::captions::precomp_has_sound(&app.session.project, l))
        });
    // A double-click on the menu area that lands on the name renames.
    if menu.double_clicked() && menu.interact_pointer_pos().is_some_and(|p| name_r.contains(p)) {
        st.rename = Some((audio, lane, tr.name.clone()));
    }
    menu.context_menu(|ui| {
        ui.set_min_width(200.0);
        // A caption lane has the caption rows, its Height and its one delete row.
        let captions = caption_lane.is_some();
        if captions {
            super::captions::lane::header_menu(ui, app, lane, tr, actions);
        }
        if !captions {
            let (above, below) = if audio { (lane, lane + 1) } else { (lane + 1, lane) };
            if ui.add(hinted(app, if audio { "Add Audio Track Above" } else { "Add Video Track Above" }, "tracks.add")).clicked() {
                actions.push(("tracks.add".into(), json!({"audio": audio, "at": above})));
                ui.close();
            }
            if ui.add(hinted(app, if audio { "Add Audio Track Below" } else { "Add Video Track Below" }, "tracks.add")).clicked() {
                actions.push(("tracks.add".into(), json!({"audio": audio, "at": below})));
                ui.close();
            }
            if ui.button(crate::i18n::tr("Rename")).clicked() {
                st.rename = Some((audio, lane, tr.name.clone()));
                ui.close();
            }
            // Name, height and (audio) volume in one form.
            if ui.button(crate::i18n::tr("Track Settings…")).clicked() {
                super::seq_settings_ui::open_track(ui.ctx(), audio, lane, tr);
                ui.close();
            }
            if ui.add(hinted(app, "Select All Clips on Track", "tracks.selectAll")).clicked() {
                actions.push(("tracks.selectAll".into(), json!({"audio": audio, "lane": lane})));
                ui.close();
            }
            // A2.
            if ui.button(crate::i18n::tr("Select Clips After Playhead")).clicked() {
                actions.push(("tracks.selectAll".into(), json!({"audio": audio, "lane": lane, "from": "playhead"})));
                ui.close();
            }
            if ui.add(hinted(app, "Close Gaps on Track", "clip.closeGaps")).clicked() {
                actions.push(("clip.closeGaps".into(), json!({"audio": audio, "lane": lane})));
                ui.close();
            }
            // Caption This Track…: every clip with sound on this audio lane.
            if audio {
                let r = ui.add_enabled(!lane_speech.is_empty(), egui::Button::new(crate::i18n::tr("Caption This Track…")));
                // A track of precomps with sound says why.
                let why = if lane_precomp {
                    crate::i18n::tr(effectcraft_engine::commands::captions::PRECOMP_SOUND)
                } else {
                    crate::i18n::tr("No clip with sound on this track")
                };
                if r.on_disabled_hover_text(why).clicked() {
                    actions.push(("captions.openPopover".into(), json!({"layers": lane_speech, "of": "track"})));
                    ui.close();
                }
                // The track's audio bus.
                super::audio_bus_ui::header_menu(ui, lane, info.bus.is_some(), info.bus.is_some_and(|b| b.inert > 0), actions);
                // Duck Under Track ▸ (the other audio tracks).
                let names: Vec<String> = app
                    .session
                    .active_comp()
                    .and_then(|c| c.edit.as_ref())
                    .map(|e| e.audio_tracks.iter().map(|t| t.name.clone()).collect())
                    .unwrap_or_default();
                super::audio_bus_ui::duck_menu(ui, lane, &names, actions);
            }
            ui.separator();
            // The header buttons' switches, as check rows.
            let mut switches = vec![(if audio { crate::i18n::tr("Mute Track") } else { crate::i18n::tr("Hide Track") }, "off", tr.off)];
            if audio {
                switches.push((crate::i18n::tr("Solo Track"), "solo", tr.solo));
            }
            switches.push((crate::i18n::tr("Lock Track"), "locked", tr.locked));
            for (label, field, on) in switches {
                let mut v = on;
                if ui.checkbox(&mut v, label).clicked() {
                    actions.push(("tracks.set".into(), json!({"audio": audio, "index": lane, field: v})));
                    ui.close();
                }
            }
            ui.separator();
        }
        ui.menu_button(crate::i18n::tr("Height"), |ui| {
            for (h, label) in [("small", crate::i18n::tr("Small")), ("normal", crate::i18n::tr("Normal")), ("large", crate::i18n::tr("Large"))] {
                if ui.button(label).clicked() {
                    actions.push(("tracks.set".into(), json!({"audio": audio, "index": lane, "height": h})));
                    ui.close();
                }
            }
        });
        ui.separator();
        // A caption lane has one row, which asks first and takes the caption
        // track with the lane (the sync would otherwise make the lane again).
        if let Some((name, count)) = &caption_lane {
            if ui.button(crate::i18n::tr("Delete Caption Track…")).clicked() {
                ui.ctx().data_mut(|d| d.insert_temp(caption_delete_id(), CaptionDelete { lane, name: name.clone(), count: *count }));
                ui.close();
            }
            return;
        }
        if ui.add(hinted(app, "Delete Track", "tracks.delete")).clicked() {
            actions.push(("tracks.delete".into(), json!({"audio": audio, "index": lane})));
            ui.close();
        }
        if ui.button(crate::i18n::tr("Delete Track and Its Clips")).clicked() {
            actions.push(("tracks.delete".into(), json!({"audio": audio, "index": lane, "clips": true})));
            ui.close();
        }
    });
    // Drag the bottom edge of the track's own row to resize it: Small, Normal or Large,
    // whichever is nearest the pointer (`tracks.set {height}`; one undo step per drag).
    let handle = Rect::from_min_max(pos2(hr.min.x, info.own_bottom - RESIZE_PX), pos2(hr.max.x, info.own_bottom));
    let grip = ui.interact(handle, egui::Id::unique(("edit-track-resize", audio, lane)), Sense::drag());
    app.auto.add(&format!("edit.track.{kind}.{lane}.resize"), handle, "Resize track");
    if grip.hovered() || grip.dragged() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeVertical);
    }
    if grip.drag_started()
        && let Some(pos) = ui.input(|i| i.pointer.press_origin()).or(grip.interact_pointer_pos())
    {
        st.resize = Some(TrackResize { audio, lane, y0: pos.y, h0: tr.height.px() });
    }
    if let Some(rs) = st.resize.clone().filter(|rs| rs.audio == audio && rs.lane == lane) {
        if grip.dragged()
            && let Some(pos) = ui.input(|i| i.pointer.interact_pos())
        {
            let (h, name) = nearest_height(rs.h0 + (pos.y - rs.y0));
            if h != tr.height {
                let key = format!("edit.trackHeight.{audio}.{lane}");
                actions.push(("tracks.set".into(), json!({"audio": audio, "index": lane, "height": name, "merge": key})));
            }
        }
        if grip.drag_stopped() {
            actions.push(("__endMerge".into(), json!({})));
            st.resize = None;
        }
    }
}

/// The caption lane's delete, waiting for its answer.
#[derive(Clone)]
struct CaptionDelete {
    lane: u16,
    name: String,
    count: usize,
}

fn caption_delete_id() -> egui::Id {
    egui::Id::unique("edit-caption-delete")
}

/// The caption track on video lane `lane` of the active sequence: (its name,
/// its number of captions).
fn caption_lane_info(app: &EffectcraftApp, audio: bool, tr: &Track) -> Option<(String, usize)> {
    let id = tr.captions.filter(|_| !audio)?;
    let comp = app.session.active_comp()?;
    let name = comp.captions.as_ref().and_then(|c| c.track(id)).map(|t| t.name.clone()).unwrap_or_else(|| tr.name.clone());
    Some((name, comp.layers.iter().filter(|l| l.caption.as_ref().is_some_and(|m| m.track == id)).count()))
}

/// "Delete “Captions 1” and its 142 captions?" (drawn while open).
pub(super) fn caption_delete_dialog(app: &mut EffectcraftApp, ctx: &egui::Context) {
    let Some(ask) = ctx.data(|d| d.get_temp::<CaptionDelete>(caption_delete_id())) else { return };
    let t = app.tokens;
    let mut done: Option<bool> = None;
    super::dialogs::modal(ctx, "Delete Caption Track", vec2(420.0, 140.0), &t, |ui| {
        ui.label(crate::i18n::tr_args("Delete “{}” and its {} captions?", &[&ask.name, &ask.count]));
        ui.add_space(10.0);
        ui.horizontal(|ui| {
            let go = ui.add(egui::Button::new(egui::RichText::new(crate::i18n::tr("Delete")).strong()).fill(t.accent).min_size(vec2(90.0, 28.0)));
            app.auto.add("edit.captionLane.delete", go.rect, "Delete");
            if go.clicked() {
                done = Some(true);
            }
            let cancel = ui.add(egui::Button::new(crate::i18n::tr("Cancel")).min_size(vec2(90.0, 28.0)));
            app.auto.add("edit.captionLane.cancel", cancel.rect, "Cancel");
            if cancel.clicked() || ui.input(|i| i.key_pressed(egui::Key::Escape)) {
                done = Some(false);
            }
        });
    });
    let Some(go) = done else { return };
    ctx.data_mut(|d| d.remove::<CaptionDelete>(caption_delete_id()));
    if go && let Err(e) = crate::menus::invoke(app, ctx, "tracks.delete", json!({"audio": false, "index": ask.lane, "clips": true})) {
        app.ui.status = e;
    }
}
