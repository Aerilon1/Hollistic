//! The clip and empty-lane context menus (split out of `panels/edit_timeline.rs`; a pure move).

use super::*;
use effectcraft_engine::commands::edit_tracks::adjustment; // Adjustment clips

/// The clip menu for a clip that is not under a timeline bar (the viewer's right-click
/// in Edit view): the body of its video bar, or of its sound bar when it has no picture, the FX
/// lane's for adjustment layers.
pub(crate) fn clip_menu_for(ui: &mut egui::Ui, app: &EffectcraftApp, comp: &Comp, layer: LayerId, actions: &mut Vec<(String, Value)>) {
    let Some(l) = comp.layer(layer) else { return };
    let kind = if edit_sequence::is_fx(l) {
        BarKind::Fx
    } else if l.clip.as_ref().is_some_and(|c| c.video.is_none() && c.audio.is_some()) {
        BarKind::Audio
    } else {
        BarKind::Video
    };
    clip_menu(ui, app, comp, layer, kind, Part::Body, actions);
}

/// A layer marker's tab on a clip bar: Colour ▸ the labels (names from Settings ▸ Labels),
/// `markers.set {layer, index, label}`, as the ruler's markers have.
pub(super) fn marker_colour_menu(ui: &mut egui::Ui, app: &EffectcraftApp, comp: &Comp, layer: LayerId, index: usize, actions: &mut Vec<(String, Value)>) {
    let current = comp.layer(layer).and_then(|l| l.markers.get(index)).map(|m| m.label);
    ui.menu_button(crate::i18n::tr("Color"), |ui| {
        for lab in effectcraft_color::Label::ALL {
            if crate::widgets::label_entry(ui, lab, &app.session.prefs.label_name(lab), current == Some(lab), &app.tokens).clicked() {
                actions.push(("markers.set".into(), json!({"layer": layer.0, "index": index, "label": lab.name()})));
                ui.close();
            }
        }
    });
}

/// The clip context menu.
#[allow(clippy::too_many_arguments)]
pub(super) fn clip_menu(ui: &mut egui::Ui, app: &EffectcraftApp, comp: &Comp, layer: LayerId, kind: BarKind, part: Part, actions: &mut Vec<(String, Value)>) {
    let Some(l) = comp.layer(layer) else { return };
    let m = l.clip.clone().unwrap_or_default();
    // As the Layer menu, the selection's unlocked clips (a track's lock locks its clips) and the clicked one.
    let sel: Vec<u64> =
        app.session.state.selected_layers.iter().filter(|s| **s == layer || comp.layer(**s).is_some_and(|x| !x.switches.locked)).map(|l| l.0).collect();
    let sel = if sel.contains(&layer.0) { sel } else { vec![layer.0] };
    // Adjustment clips — the rows an adjustment layer can't take are disabled, saying why.
    let adj = edit_sequence::is_adjustment_clip(l);
    let sel_ids: Vec<LayerId> = sel.iter().map(|i| LayerId(*i)).collect();
    let refused = |id: &str| adjustment::refusal(comp, id, &sel_ids);
    // With the key that runs the command (`key_hint`).
    let item = |ui: &mut egui::Ui, actions: &mut Vec<(String, Value)>, label: &str, id: &str, p: Value| {
        // Every label is a literal the catalog can hold.
        let why = refused(id); // Adjustment clips
        if ui.add_enabled(why.is_none(), hinted(app, label, id)).on_disabled_hover_text(crate::i18n::tr(why.unwrap_or_default())).clicked() {
            actions.push((id.into(), p));
            ui.close();
        }
    };
    // The caption rows first; a selection of only captions leaves out the rows that make no sense for them.
    let only_captions = super::captions::lane::clip_menu(ui, app, comp, &sel, actions);
    if !only_captions {
        item(ui, actions, "Split at Playhead", "clip.split", json!({"layers": sel}));
        item(ui, actions, "Delete", "clip.delete", json!({"layers": sel}));
        item(ui, actions, "Ripple Delete", "clip.rippleDelete", json!({"layers": sel}));
        ui.separator();
    }
    // Hollistic: the clip actions, near the top. Each needs the clip's own picture or sound, so an
    // adjustment clip leaves them all out.
    if !only_captions && !adj {
        clip_actions(ui, app, l, kind, &sel, actions);
    }
    // The clipboard, at the playhead on this clip's track.
    item(ui, actions, "Cut", "clip.cut", json!({"layers": sel}));
    item(ui, actions, "Copy", "clip.copy", json!({"layers": sel}));
    let has = !app.session.state.clipboard.is_empty() && !app.session.state.clip_is_keys;
    let audio = kind == BarKind::Audio;
    let mut at = json!({"audio": audio});
    if let Some(v) = m.lane(audio).or(m.lane(!audio)) {
        at["lane"] = json!(v);
    }
    if ui.add_enabled(has, hinted(app, "Paste at Playhead", "clip.paste")).clicked() {
        actions.push(("clip.paste".into(), at.clone()));
        ui.close();
    }
    if ui.add_enabled(has, hinted(app, "Paste Insert at Playhead", "clip.pasteInsert")).clicked() {
        actions.push(("clip.pasteInsert".into(), at));
        ui.close();
    }
    item(ui, actions, "Duplicate", "clip.duplicate", json!({"layers": sel}));
    // Rename opens the name field on the clicked clip's bar.
    if ui.button(crate::i18n::tr("Rename")).clicked() {
        actions.push(("layer.select".into(), json!({"layers": [layer.0]})));
        actions.push(("layer.rename".into(), json!({})));
        ui.close();
    }
    // The Project panel's selected item instead of the clip's source.
    let pick = app.session.state.project_selection.first().and_then(|i| app.session.project.item(*i)).filter(|i| !i.is_folder());
    let replaceable = matches!(l.source, LayerSource::Footage { .. } | LayerSource::Comp { .. } | LayerSource::Solid { .. });
    let tip = match pick {
        Some(i) => crate::i18n::tr_args("Show {} in this clip, keeping its place, fades and effects (or Alt-drop an item on a clip)", &[&i.name]),
        None => crate::i18n::tr("Select an item in the Project panel first (or Alt-drop an item on a clip)").to_string(),
    };
    if !only_captions
        && !adj // Adjustment clips: no footage to replace
        && ui
        .add_enabled(pick.is_some() && replaceable, egui::Button::new(crate::i18n::tr("Replace with Selected Project Item")))
        .on_hover_text(tip)
        .on_disabled_hover_text(crate::i18n::tr("Select an item in the Media panel first (media, grouped clips and color clips)"))
        .clicked()
    {
        actions.push(("clip.replace".into(), json!({"layers": sel})));
        ui.close();
    }
    ui.separator();
    let joined = m.video.is_some() && m.audio.is_some();
    if joined {
        item(ui, actions, "Detach Audio", "clip.detachAudio", json!({"layers": sel}));
    }
    if sel.len() >= 2 {
        item(ui, actions, "Re-link / Group", "clip.relink", json!({"layers": sel}));
    }
    if m.link.is_some() {
        item(ui, actions, "Ungroup", "clip.ungroup", json!({"layers": sel}));
    }
    if m.audio.is_some() {
        let on = m.own_audio.unwrap_or(l.switches.audio);
        item(ui, actions, if on { "Mute Audio" } else { "Unmute Audio" }, "clip.enable", json!({"layers": sel, "audio": true, "on": !on}));
        // Hollistic: the rest of the sound rows in an Audio submenu.
        ui.menu_button(crate::i18n::tr("Audio"), |ui| {
            // The dialog for the selected clips.
            if ui.button(crate::i18n::tr("Normalize Audio…")).clicked() {
                actions.push(("layer.select".into(), json!({"layers": sel})));
                actions.push(("audio.normalize".into(), json!({})));
                ui.close();
            }
            // Markers on the beats of the clip's own sound (`audio.detectBeats`).
            if matches!(l.source, LayerSource::Footage { .. }) {
                ui.menu_button(crate::i18n::tr("Detect Beats"), |ui| {
                    item(ui, actions, "Beats and Downbeats", "audio.detectBeats", json!({"layers": sel}));
                    item(ui, actions, "Every 2 Beats", "audio.detectBeats", json!({"layers": sel, "every": 2}));
                    item(ui, actions, "Downbeats Only", "audio.detectBeats", json!({"layers": sel, "kind": "downbeats"}));
                });
            }
            // "Audio Track ▸ 1: … / 2: …" for a file with several audio tracks (`audio.setTrack`).
            let tracks = effectcraft_engine::project::audio_tracks::layer_options(l);
            if tracks.len() >= 2 {
                let cur = effectcraft_engine::project::audio_tracks::layer_track(l) as usize;
                ui.menu_button(crate::i18n::tr("Audio Track"), |ui| {
                    for (i, label) in tracks.iter().enumerate() {
                        if ui.selectable_label(i == cur, label).clicked() {
                            actions.push(("audio.setTrack".into(), json!({"layers": sel, "track": i})));
                            ui.close();
                        }
                    }
                });
            }
        });
    }
    if m.video.is_some() {
        let on = m.own_video.unwrap_or(l.switches.video);
        item(ui, actions, if on { "Hide Video" } else { "Show Video" }, "clip.enable", json!({"layers": sel, "on": !on}));
    }
    // Auto Captions… for this clip and its linked sound.
    if super::captions::layer_has_speech(&app.session.project, l) {
        let of = if sel.len() == 1 { "clip" } else { "selection" };
        item(ui, actions, "Auto Captions…", "captions.openPopover", json!({"layers": super::captions::with_linked(comp, &sel), "of": of}));
    } else if super::captions::precomp_has_sound(&app.session.project, l) {
        // A precomp's sound: the row says why it can't caption it.
        ui.add_enabled(false, egui::Button::new(crate::i18n::tr("Auto Captions…")))
            .on_disabled_hover_text(crate::i18n::tr(effectcraft_engine::commands::captions::PRECOMP_SOUND));
    }
    ui.separator();
    for (edge, label) in [("in", crate::i18n::tr("Fade In")), ("out", crate::i18n::tr("Fade Out"))] {
        let cur = if edge == "in" { m.fade_in } else { m.fade_out };
        // From the sound bar, a new fade fades only the sound (as the corner handle does).
        let fade_audio = (kind == BarKind::Audio && cur.is_none()).then_some(true);
        // A fade in on a clip with a transition is refused: say so instead.
        let blocked = edge == "in" && sel.iter().filter_map(|id| comp.layer(LayerId(*id))).any(|x| x.clip.as_ref().is_some_and(|c| c.transition_in.is_some()));
        let r = ui.add_enabled_ui(!blocked, |ui| {
            ui.menu_button(label, |ui| {
                for len in [0.5, 1.0, 2.0] {
                    if ui.button(format!("{len} s")).clicked() {
                        let mut p = json!({"layers": sel, "edge": edge, "length": len});
                        if let Some(a) = fade_audio {
                            p["audio"] = json!(a);
                            p["video"] = json!(false);
                        }
                        actions.push(("clip.fade".into(), p));
                        ui.close();
                    }
                }
                ui.separator();
                for c in FadeCurve::ALL {
                    let on = cur.is_some_and(|f| f.curve == c);
                    if ui.selectable_label(on, c.label()).clicked() {
                        let len = cur.map(|f| f.len.seconds()).unwrap_or(1.0);
                        actions.push(("clip.fade".into(), json!({"layers": sel, "edge": edge, "length": len, "curve": c.id()})));
                        ui.close();
                    }
                }
                if cur.is_some() {
                    ui.separator();
                    if ui.button(crate::i18n::tr("Remove Fade")).clicked() {
                        actions.push(("clip.fade".into(), json!({"layers": sel, "edge": edge, "length": 0})));
                        ui.close();
                    }
                }
            })
        });
        r.response.on_disabled_hover_text(crate::i18n::tr("Remove the transition at this clip's in point first: a fade in there is refused."));
    }
    // Hollistic: one "Add transition": a dissolve into the next clip on the track,
    // else from the clip before it; the transition itself (right-click or drag it on the timeline)
    // sets its kind and length. adjustment clips take no transitions.
    add_transition_rows(ui, comp, layer, &m, part, actions);
    // The opacity line (the toolbar's Opacity Lines) and a precomp's room.
    if kind == BarKind::Video {
        let on = super::seq_extras::opacity_lines(ui.ctx());
        if ui.selectable_label(on, "Show Opacity Line").clicked() {
            super::seq_extras::toggle_opacity_lines(ui.ctx());
            ui.close();
        }
    }
    ui.separator();
    // Label colour and Mark Clip.
    ui.menu_button(crate::i18n::tr("Label"), |ui| {
        // The names from Settings ▸ Labels, as the Layer view's label menu shows them.
        for lab in effectcraft_color::Label::ALL {
            if crate::widgets::label_entry(ui, lab, &app.session.prefs.label_name(lab), l.label == lab, &app.tokens).clicked() {
                actions.push(("edit.label".into(), json!({"label": lab.name(), "layers": sel})));
                ui.close();
            }
        }
    });
    item(ui, actions, "Set Range to Clip (Mark Clip)", "clip.markClip", json!({"layers": sel}));
    // Match Colour to ▸ another clip (`color.match`).
    if picture_rows(l, kind) && !adj {
        crate::panels::color_match_menu::submenu(ui, &app.session.project, comp, &sel, actions);
        track_rows(ui, l, actions);
        follow_row(ui, app, l, actions); // Hollistic
    }
    ui.separator();
    layer_rows(ui, app, comp, l, sel.as_slice(), kind, actions);
    ui.separator();
    if !only_captions {
        item(ui, actions, "Speed / Duration...", "clip.speedDuration", json!({}));
        if picture_rows(l, kind) {
            item(ui, actions, "Freeze Frame", "clip.freezeFrame", json!({}));
        }
    }
    // The last picture held through the gap after the clip.
    // Disabled exactly when the command refuses (no room, a transition, locked), saying why.
    let ids: Vec<LayerId> = sel.iter().map(|i| LayerId(*i)).collect();
    let why = if let Some(no) = refused("clip.holdLastFrame") {
        Some(crate::i18n::tr(no).to_string()) // Adjustment clips
    } else if m.video.is_some() {
        effectcraft_engine::commands::edit_tracks::hold_refusal(&app.session.project, comp, &ids)
    } else {
        Some(crate::i18n::tr("Needs a video, picture or grouped clip").to_string())
    };
    if !only_captions
        && ui
            .add_enabled(why.is_none(), egui::Button::new(crate::i18n::tr("Hold Last Frame")))
            .on_hover_text(crate::i18n::tr("Holds the clip's last picture until the next clip (or 2 s at the end of the track)"))
            .on_disabled_hover_text(why.unwrap_or_default())
            .clicked()
    {
        actions.push(("clip.holdLastFrame".into(), json!({"layers": sel})));
        ui.close();
    }
    // A reversed clip plays its sound backwards too. Through `clip.reverse`
    // (History says "Reverse Clip"); the shortcut hint is the Edit Timeline scope's.
    let no_rev = refused("clip.reverse"); // Adjustment clips
    if !only_captions
        && ui
            .add_enabled(no_rev.is_none(), hinted(app, "Reverse", "clip.reverse"))
            .on_hover_text(crate::i18n::tr("Plays the clip backwards, sound too."))
            .on_disabled_hover_text(crate::i18n::tr(no_rev.unwrap_or_default()))
            .clicked()
    {
        actions.push(("clip.reverse".into(), json!({})));
        ui.close();
    }
    if !only_captions {
        item(ui, actions, "Enable Time Remapping", "clip.enableTimeRemap", json!({}));
        // Stretch to the playhead, a speed point, back to normal.
        item(ui, actions, "Stretch Clip to Playhead", "clip.retimeToTime", json!({}));
        item(ui, actions, "Add Speed Point", "clip.addSpeedPoint", json!({}));
        item(ui, actions, "Edit Speed Curve", "timeline.editSpeedCurve", json!({"layer": l.id.0})); // Opens Curves
        item(ui, actions, "Reset Clip Time", "clip.resetTime", json!({}));
    }
    ui.separator();
    if let LayerSource::Comp { item: c } = &l.source {
        item(ui, actions, "Open Group", "comp.open", json!({"comp": c.0}));
    }
    item(ui, actions, "Group into One Clip...", "clip.precompose", json!({}));
    if ui.add(hinted(app, "Match Frame", "clip.matchFrame")).clicked() {
        actions.push(("clip.matchFrame".into(), json!({})));
        ui.close();
    }
    item(ui, actions, "Show in Media", "clip.revealSource", json!({}));
    item(ui, actions, "Show in Inspector", "window.panel", json!({"panel": "EffectControls"}));
}

/// Hollistic: the clip menu's "Add transition" (a dissolve on the cut after the clip, else the one
/// before it, at the sequence's default length) and, when the clip has one at its start, "Remove
/// Transition". Disabled, saying why, when there is no cut or an adjustment clip refuses it.
/// Right-clicked on the transition itself (`part`), the menu edits it instead: its kind, Duration ▸,
/// Alignment ▸, curve and Remove Transition.
fn add_transition_rows(ui: &mut egui::Ui, comp: &Comp, layer: LayerId, m: &edit_sequence::ClipMeta, part: Part, actions: &mut Vec<(String, Value)>) {
    let tr = crate::i18n::tr;
    if let (Part::Transition, Some(cur)) = (part, m.transition_in) {
        let base = json!({"layer": layer.0});
        ui.menu_button(tr("Transition"), |ui| {
            super::transitions::transition_kind_rows(ui, Some(cur), &base, actions);
            ui.separator();
            ui.menu_button(tr("Duration"), |ui| super::transitions::duration_rows(ui, comp, Some(cur.kind), &base, actions));
            ui.menu_button(tr("Alignment"), |ui| super::transitions::align_rows(ui, &base, actions));
            ui.separator();
            for c in FadeCurve::ALL {
                if ui.selectable_label(cur.curve == c, c.label()).clicked() {
                    actions.push(("clip.transition".into(), json!({"layer": layer.0, "curve": c.id()})));
                    ui.close();
                }
            }
        });
    }
    let next = effectcraft_engine::commands::edit_tracks::next_on_track(comp, layer);
    let prev = comp.layers.iter().any(|o| o.id != layer && effectcraft_engine::commands::edit_tracks::next_on_track(comp, o.id) == Some(layer));
    let no_out = adjustment::transition_refused(comp, layer, true);
    let no_in = adjustment::transition_refused(comp, layer, false);
    let params = if next.is_some() && no_out.is_none() {
        Some(json!({"layer": layer.0, "edge": "out", "kind": "dissolve"}))
    } else if prev && no_in.is_none() && m.transition_in.is_none() {
        Some(json!({"layer": layer.0, "kind": "dissolve"}))
    } else {
        None
    };
    let why = no_out.or(no_in).map_or_else(|| tr("Needs a clip right before or after this one on its track").to_string(), |w| tr(w).to_string());
    let r = ui
        .add_enabled(params.is_some(), egui::Button::new(tr("Add transition")))
        .on_hover_text(tr("A dissolve on the cut after this clip (or before it). Right-click the transition on the timeline to change it"))
        .on_disabled_hover_text(why);
    reg(ui, "edit.clipMenu.addTransition", &r, "Add transition");
    if r.clicked()
        && let Some(p) = params
    {
        actions.push(("clip.transition".into(), p));
        ui.close();
    }
    if m.transition_in.is_some() {
        let r = ui.button(tr("Remove Transition"));
        reg(ui, "edit.clipMenu.removeTransition", &r, "Remove Transition");
        if r.clicked() {
            actions.push(("clip.transition".into(), json!({"layer": layer.0, "remove": true})));
            ui.close();
        }
    }
}

/// Hollistic: "Track motion" (a tracker on the clip, in the Tracker panel) and "Stabilize" (Warp
/// Stabilizer, which analyses the clip and smooths the shake), for a clip with a picture.
fn track_rows(ui: &mut egui::Ui, l: &Layer, actions: &mut Vec<(String, Value)>) {
    let tr = crate::i18n::tr;
    if !matches!(l.source, LayerSource::Footage { .. } | LayerSource::Comp { .. }) {
        return;
    }
    let r = ui.button(tr("Track motion")).on_hover_text(tr("Follow a moving spot in the clip, so a title or effect can stick to it"));
    reg(ui, "edit.clipMenu.trackMotion", &r, "Track motion");
    if r.clicked() {
        actions.push(("layer.select".into(), json!({"layers": [l.id.0]})));
        actions.push(("track.motion".into(), json!({"layer": l.id.0})));
        actions.push(("window.panel".into(), json!({"panel": "Tracker"})));
        ui.close();
    }
    let r = ui.button(tr("Stabilize")).on_hover_text(tr("Smooth out camera shake (Warp Stabilizer)"));
    reg(ui, "edit.clipMenu.stabilize", &r, "Stabilize");
    if r.clicked() {
        actions.push(("layer.select".into(), json!({"layers": [l.id.0]})));
        actions.push(("track.warpStabilizer".into(), json!({"layer": l.id.0})));
        actions.push(("window.panel".into(), json!({"panel": "EffectControls"})));
        ui.close();
    }
}

/// Hollistic: "Follow an Object..." for a title, sticker, image or shape clip: the viewer then
/// asks for a box around the object in the clip under it (`track.followObject`, `follow_pick`).
fn follow_row(ui: &mut egui::Ui, app: &EffectcraftApp, l: &Layer, actions: &mut Vec<(String, Value)>) {
    let tr = crate::i18n::tr;
    // The right-click selected this clip; the command's own check says why it can't follow. A
    // still image is a footage clip like a video: the row shows for it only when it can follow.
    let why = effectcraft_engine::commands::find("track.followObject").and_then(|c| (c.enabled)(&app.session).err());
    let follower = matches!(l.source, LayerSource::Text | LayerSource::Shape | LayerSource::Solid { .. } | LayerSource::Comp { .. });
    if why.is_some() && !follower {
        return;
    }
    let r = ui
        .add_enabled(why.is_none(), egui::Button::new(tr("Follow an Object...")))
        .on_hover_text(tr("Make this clip follow something moving in the clip under it: draw a box around it in the viewer"));
    let r = match &why {
        Some(w) => r.on_disabled_hover_text(w.clone()),
        None => r,
    };
    reg(ui, "edit.clipMenu.followObject", &r, "Follow an Object...");
    if r.clicked() {
        actions.push(("layer.select".into(), json!({"layers": [l.id.0]})));
        actions.push(("track.followObject".into(), json!({})));
        ui.close();
    }
}

/// The transition lengths the clip menu offers (seconds).
pub(super) const TRANSITION_SECS: [f64; 4] = [0.25, 0.5, 1.0, 2.0];

/// The empty-lane menu's New ▸ Title / Color clip / Shape Layer / Adjustment Layer, at
/// the pointer's time `tt` and track `lane` (the FX lane has no track number to give).
/// On an `empty` track the Solid spans the sequence's clips (`whole`).
pub(super) fn new_menu(ui: &mut egui::Ui, kind: BarKind, lane: u16, tt: f64, empty: bool, actions: &mut Vec<(String, Value)>) {
    let at = |mut p: Value| {
        p["time"] = json!(tt);
        if kind != BarKind::Fx {
            p["lane"] = json!(lane);
        }
        p
    };
    ui.menu_button(crate::i18n::tr("New"), |ui| {
        let mut row = |ui: &mut egui::Ui, label: &str, id: &str, p: Value| {
            let r = ui.button(crate::i18n::tr(label));
            if r.clicked() {
                actions.push((id.into(), at(p)));
                ui.close();
            }
            r
        };
        row(ui, "Title", "clip.addTitle", json!({}));
        row(ui, "Color clip", "clip.addLayer", if empty { json!({"kind": "solid", "whole": true}) } else { json!({"kind": "solid"}) });
        row(ui, "Shape Layer", "clip.addLayer", json!({"kind": "shape"}));
        row(ui, "Adjustment Layer", "clip.addLayer", json!({"kind": "adjustment"}));
        // A Helper (Null), Camera and Light, on the FX lane.
        for (label, kind, tip) in [
            ("Helper", "null", "An invisible clip to parent other clips to, so they move together"),
            ("Camera", "camera", "A 3D camera to move around the 3D clips"),
            ("Light", "light", "A light for the 3D clips"),
        ] {
            let r = row(ui, label, "clip.addLayer", json!({"kind": kind})).on_hover_text(crate::i18n::tr(tip));
            reg(ui, &format!("edit.newMenu.{kind}"), &r, label);
        }
        row(ui, "Voice-Over (Record)…", "audio.recordVoiceOver", json!({})); // Hollistic
        row(ui, "Screen Recording…", "record.screen", json!({})); // Hollistic
        row(ui, "Webcam Recording…", "record.webcam", json!({}));
    });
}

/// Hollistic: the clip menu only reads the app, so the automation ids of its clip-action rows wait
/// in the context's data until the Edit timeline adds them ([`flush_auto`]).
const AUTO_KEY: &str = "hollistic-clip-menu-auto";

type PendingAuto = Vec<(String, egui::Rect, String)>;

fn reg(ui: &egui::Ui, id: &str, r: &egui::Response, label: &str) {
    ui.ctx().data_mut(|d| d.get_temp_mut_or_default::<PendingAuto>(egui::Id::unique(AUTO_KEY)).push((id.to_string(), r.rect, label.to_string())));
}

/// Hollistic: register the clip-action rows the clip menu drew (this frame's, or the viewer's from
/// the frame before).
pub(super) fn flush_auto(app: &mut EffectcraftApp, ctx: &egui::Context) {
    let rows = ctx.data_mut(|d| d.remove_temp::<PendingAuto>(egui::Id::unique(AUTO_KEY))).unwrap_or_default();
    for (id, rect, label) in rows {
        app.auto.add(&id, rect, &label);
    }
}

/// Hollistic: the clip actions: Split Scenes,
/// Cut Out ▸, Smooth Motion ▸, Upscale, Restore / Enhance quality, Remove Object…, Blur
/// Faces, and for a clip with sound Clean Up Voice… and Dub to English…, for a title Read Text Aloud…, then a separator. The
/// caller leaves them out on adjustment clips and caption-only selections.
fn clip_actions(ui: &mut egui::Ui, app: &EffectcraftApp, l: &Layer, kind: BarKind, sel: &[u64], actions: &mut Vec<(String, Value)>) {
    use effectcraft_engine::commands::clip_actions as ca;
    let tr = crate::i18n::tr;
    let has_sound = l.clip.as_ref().is_some_and(|m| m.audio.is_some());
    let picture = picture_rows(l, kind);
    // Effect Controls opens on the clips an effect went on, for its settings and progress.
    let with_panel = |actions: &mut Vec<(String, Value)>, id: &str, p: Value| {
        actions.push(("layer.select".into(), json!({"layers": sel})));
        actions.push((id.into(), p));
        actions.push(("window.panel".into(), json!({"panel": "EffectControls"})));
    };
    if picture {
        if matches!(l.source, LayerSource::Footage { .. } | LayerSource::Comp { .. }) {
            let r = ui.add(hinted(app, "Split Scenes", "edit.splitScenes")).on_hover_text(tr("Cut the clip wherever the scene changes (one undo step)"));
            reg(ui, "edit.clipMenu.splitScenes", &r, "Split Scenes");
            if r.clicked() {
                actions.push(("edit.splitScenes".into(), json!({"layers": sel})));
                ui.close();
            }
        }
        let r = ui.menu_button(tr("Cut Out"), |ui| {
            for (i, group) in ca::CUT_OUT.iter().enumerate() {
                if i > 0 {
                    ui.separator();
                }
                for row in *group {
                    let r = ui.button(tr(row.label)).on_hover_text(tr(row.tip));
                    reg(ui, &format!("edit.clipMenu.cutOut.{}", row.kind), &r, row.label);
                    if !r.clicked() {
                        continue;
                    }
                    // The AI and the tool cut out of the clicked clip.
                    let ai = row.kind == "hand" || ca::ai_kind(row.kind).is_some();
                    let p = json!({"layers": if ai { json!([l.id.0]) } else { json!(sel) }, "kind": row.kind});
                    if matches!(row.kind, "black" | "white" | "hand") {
                        actions.push(("clip.removeBackground".into(), p));
                    } else {
                        with_panel(actions, "clip.removeBackground", p);
                    }
                    ui.close();
                }
            }
        });
        reg(ui, "edit.clipMenu.cutOut", &r.response, "Cut Out");
        let r = ui.menu_button(tr("Smooth Motion"), |ui| {
            for (label, smooth, fb, mode) in ca::SMOOTH {
                let r = ui.selectable_label(l.switches.frame_blend == fb, tr(label));
                reg(ui, &format!("edit.clipMenu.smoothMotion.{smooth}"), &r, label);
                if r.clicked() {
                    actions.push(("layer.frameBlending".into(), json!({"layers": sel, "mode": mode})));
                    ui.close();
                }
            }
        });
        reg(ui, "edit.clipMenu.smoothMotion", &r.response, "Smooth Motion");
        for (label, id, effect, tip) in [
            ("Upscale", "upscale", "ec.ai.upscale", "Sharper, more detailed pixels (AI Upscale)"),
            ("Restore / Enhance Quality", "restore", "ec.ai.restore", "Clean up noise, blur and compression (AI Restore)"),
        ] {
            let r = ui.button(tr(label)).on_hover_text(tr(tip));
            reg(ui, &format!("edit.clipMenu.{id}"), &r, label);
            if r.clicked() {
                with_panel(actions, "effect.apply", json!({"layers": sel, "effect": effect}));
                ui.close();
            }
        }
        let has_mask = l.masks().is_some_and(|m| m.groups().next().is_some());
        let r = ui
            .add_enabled(has_mask, egui::Button::new(tr("Remove Object…")))
            .on_hover_text(tr("Fill in what the clip's mask covers (Content-Aware Fill)"))
            .on_disabled_hover_text(tr(ca::NO_MASK));
        reg(ui, "edit.clipMenu.removeObject", &r, "Remove Object…");
        if r.clicked() {
            actions.push(("clip.removeObject".into(), json!({"layer": l.id.0})));
            ui.close();
        }
        // The Layer panel on this clip, where paint, clone and the roto brush work
        // and a mask for Remove Object can be drawn on the clip's own picture.
        let r = ui
            .add(hinted(app, "Open in Clip Viewer", "layer.openLayer"))
            .on_hover_text(tr("Paint, clone, roto brush or draw a mask on this clip's own picture"));
        reg(ui, "edit.clipMenu.openLayer", &r, "Open in Clip Viewer");
        if r.clicked() {
            actions.push(("layer.select".into(), json!({"layers": [l.id.0]})));
            actions.push(("layer.openLayer".into(), json!({"layer": l.id.0})));
            ui.close();
        }
        // Blur Faces — every face of the clip found, followed and blurred (`layer.autoFaceBlur`),
        // with Effect Controls open on it for the progress and the face list.
        let r = ui.add(hinted(app, "Blur Faces", "layer.autoFaceBlur"));
        reg(ui, "edit.clipMenu.blurFaces", &r, "Blur Faces");
        if r.clicked() {
            with_panel(actions, "layer.autoFaceBlur", json!({"layers": sel}));
            ui.close();
        }
    }
    if matches!(l.source, LayerSource::Text) {
        crate::panels::dub_ui::text_menu_row(ui, sel, actions); // Read Text Aloud
    }
    if has_sound {
        // Hollistic: loudness, noise, silences and the voice EQ in one dialog.
        let r = ui.button(tr("Clean Up Voice…"));
        reg(ui, "edit.clipMenu.cleanUpVoice", &r, "Clean Up Voice…");
        if r.clicked() {
            actions.push(("layer.select".into(), json!({"layers": sel})));
            actions.push(("audio.cleanUpVoiceDialog".into(), json!({})));
            ui.close();
        }
        crate::panels::dub_ui::clip_menu_row(ui, true, sel, actions); // Dub to English
    }
    if picture || has_sound {
        ui.separator();
    }
}

/// Whether the clip menu shows the rows about the picture (Masks, Transform, Blending
/// Mode, Smooth Motion, Motion Blur, 3D Layer, Freeze Frame): not on a sound bar or a sound-only clip.
pub(super) fn picture_rows(l: &Layer, kind: BarKind) -> bool {
    kind != BarKind::Audio && l.clip.as_ref().is_none_or(|m| m.video.is_some())
}

/// The Layer menu's rows that make sense on a clip, on the unlocked selection `sel`:
/// Layer Settings, Masks, Transform, Blending Mode, Frame Blending, the Motion Blur and 3D switches,
/// Move to Track Above / Below (in place of Arrange, which a sequence undoes at its next edit).
/// Not here: Markers (the ruler's), Effects (Effect Controls, the Effects
/// panel and a drop on the clip), Create Shapes / Masks (vector and text layers, not clips).
#[allow(clippy::too_many_arguments)]
fn layer_rows(ui: &mut egui::Ui, app: &EffectcraftApp, comp: &Comp, l: &Layer, sel: &[u64], kind: BarKind, actions: &mut Vec<(String, Value)>) {
    // With the key the command has (`bound`: the parameters its binding is keyed by).
    fn row(ui: &mut egui::Ui, app: &EffectcraftApp, actions: &mut Vec<(String, Value)>, label: &str, id: &str, bound: Value, p: Value) {
        // Every label is a literal the catalog can hold.
        if ui.add(hinted_with(app, label, id, &bound)).clicked() {
            actions.push((id.into(), p));
            ui.close();
        }
    }
    // A video, picture, title or nested timeline has no settings: greyed out, where it did nothing.
    if crate::panels::layer_menu::has_clip_settings(l) {
        row(ui, app, actions, "Clip Settings…", "layer.settings", Value::Null, json!({"layer": l.id.0}));
    } else {
        ui.add_enabled(false, hinted_with(app, "Clip Settings…", "layer.settings", &Value::Null))
            .on_disabled_hover_text(crate::i18n::tr("This kind of clip has no settings"));
    }
    // A sound-only clip, or the sound bar of a clip, has no picture rows (Masks … 3D Layer).
    let picture = picture_rows(l, kind);
    if picture {
        ui.menu_button(crate::i18n::tr("Masks"), |ui| row(ui, app, actions, "New Mask", "layer.addMask", Value::Null, json!({"layer": l.id.0})));
        ui.menu_button(crate::i18n::tr("Transform"), |ui| {
            // Reset keeps Opacity: a faded clip's keys are the bake's, a key put there would be hand-made.
            row(ui, app, actions, "Reset", "layer.transform", json!({"op": "reset"}), json!({"layers": sel, "op": "reset", "keepOpacity": true}));
            for (label, op) in [("Center In View", "center"), ("Fit to Frame", "fit"), ("Flip Horizontal", "flipH"), ("Flip Vertical", "flipV")] {
                row(ui, app, actions, label, "layer.transform", json!({"op": op}), json!({"layers": sel, "op": op}));
            }
        });
        ui.menu_button(crate::i18n::tr("Blending Mode"), |ui| {
            widgets::menu_scroll(ui, false, |ui| {
                for m in BlendMode::ALL {
                    if ui.selectable_label(l.blend_mode == m, m.label()).clicked() {
                        actions.push(("layer.setBlendMode".into(), json!({"layers": sel, "mode": m.label()})));
                        ui.close();
                    }
                    if m.ends_group() {
                        ui.separator();
                    }
                }
            })
        });
        // Hollistic: Frame Blending is the clip actions' Smooth Motion now ([`clip_actions`]).
        for (label, switch, on) in [("Motion Blur", "motionBlur", l.switches.motion_blur), ("3D Clip", "threeD", l.switches.three_d)] {
            let mut v = on;
            if ui.checkbox(&mut v, crate::i18n::tr(label)).clicked() {
                actions.push(("layer.setSwitch".into(), json!({"layers": sel, "switch": switch, "value": v})));
                ui.close();
            }
        }
    }
    // Up the screen is a higher video track and a lower audio track.
    let audio = kind == BarKind::Audio;
    for (label, up) in [("Move to Track Above", true), ("Move to Track Below", false)] {
        // And when the track there is locked or a locked clip is in the way.
        let why = if captions_stay(comp, sel, audio) {
            Some(crate::i18n::tr("Captions stay on their lane").to_string())
        } else if move_room(comp, sel, audio, up) {
            move_blocked(comp, sel, audio, up)
        } else {
            Some(crate::i18n::tr("There is no track in that direction").to_string())
        };
        let by = if up { 1 } else { -1 };
        let p = if audio { json!({"layers": sel, "lanes": 0, "audioLanes": -by}) } else { json!({"layers": sel, "lanes": by}) };
        if ui.add_enabled(why.is_none(), egui::Button::new(crate::i18n::tr(label))).on_disabled_hover_text(why.unwrap_or_default()).clicked() {
            actions.push(("clip.move".into(), p));
            ui.close();
        }
    }
}

/// A caption clip stays on its video lane (the sync puts it back), so
/// `clip.move` keeps a selection holding one on its video lanes.
fn captions_stay(comp: &Comp, sel: &[u64], audio: bool) -> bool {
    !audio && linked(comp, sel).into_iter().filter_map(|id| comp.layer(LayerId(id))).any(|l| !l.switches.locked && l.caption.is_some())
}

/// Whether Move to Track Above (`up`) / Below moves anything, the way
/// `clip.move` clamps it: one lane change for the unlocked clips of `sel` and the clips linked to
/// them, tracks 1-65, and from the picture bar their sound changes tracks by the same amount
/// (video lanes count up the screen, audio lanes down it). Only locked clips: the engine says why.
pub(super) fn move_room(comp: &Comp, sel: &[u64], audio: bool, up: bool) -> bool {
    if captions_stay(comp, sel, audio) {
        return false;
    }
    let free: Vec<&Layer> = linked(comp, sel).into_iter().filter_map(|id| comp.layer(LayerId(id))).filter(|l| !l.switches.locked).collect();
    if free.is_empty() {
        return true;
    }
    let d: i64 = if up != audio { 1 } else { -1 };
    let fits = |a: bool| free.iter().filter_map(|l| l.clip.as_ref()?.lane(a)).all(|v| (0..=64).contains(&(i64::from(v) + d)));
    free.iter().any(|l| l.clip.as_ref().is_some_and(|m| m.lane(audio).is_some())) && fits(audio) && (audio || fits(true))
}

/// Why Move to Track Above (`up`) / Below is refused although there is a
/// track ([`move_room`]): `clip.move` refuses a track change onto a locked track, or onto a locked
/// clip the clips didn't already overlap on a track they share with it.
pub(super) fn move_blocked(comp: &Comp, sel: &[u64], audio: bool, up: bool) -> Option<String> {
    let d: i64 = if up != audio { 1 } else { -1 };
    // From the picture bar its sound follows; from the sound bar only the sound moves.
    let (dv, da) = if audio { (0, d) } else { (d, d) };
    let lanes = |v: Option<u16>, a: Option<u16>| -> Vec<(bool, u16)> { v.map(|v| (false, v)).into_iter().chain(a.map(|a| (true, a))).collect() };
    let of = |l: &Layer| l.clip.as_ref().map(|m| lanes(m.video, m.audio)).unwrap_or_default();
    for l in linked(comp, sel).into_iter().filter_map(|id| comp.layer(LayerId(id))).filter(|l| !l.switches.locked) {
        let Some(m) = l.clip.as_ref() else { continue };
        let mv = |v: Option<u16>, d: i64| v.map(|v| (i64::from(v) + d).clamp(0, 64) as u16);
        let new = lanes(mv(m.video, dv), mv(m.audio, da));
        for &(a, lane) in &new {
            if let Some(t) = comp.edit.as_ref().and_then(|e| e.tracks(a).get(lane as usize)).filter(|t| t.locked) {
                let name = if t.name.is_empty() { format!("{}{}", if a { "A" } else { "V" }, u32::from(lane) + 1) } else { t.name.clone() };
                return Some(crate::i18n::tr_args("The track {} is locked", &[&name]));
            }
        }
        let old = of(l);
        for o in comp.layers.iter().filter(|o| o.switches.locked && o.in_point < l.out_point && l.in_point < o.out_point) {
            let on = of(o);
            if new.iter().any(|k| on.contains(k)) && !old.iter().any(|k| on.contains(k)) {
                return Some(crate::i18n::tr_args("The locked clip `{}` is in the way", &[&o.name]));
            }
        }
    }
    None
}
