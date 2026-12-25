//! Composition ▸ Sequence ▸ Cut to Active Speaker…: pair each speaker's picture
//! (a video track of the sequence) with their voice (an audio track, or a speaker Find Speakers found),
//! set the minimum shot and how long a reply must be to take a cut, pick an optional wide shot,
//! and Apply runs `edit.cutToSpeaker` (one undo step).
//!
//! Opening it measures the sequence's sound in the background (`edit.analyzeSilence`); the status
//! line counts the cuts from `edit.cutToSpeaker {preview: true}` whenever a setting changes.

use egui::vec2;
use serde_json::{Value, json};

use crate::EffectcraftApp;
use effectcraft_engine::project::{Comp, ItemId};

/// Where a row's voice is heard.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VoiceSel {
    /// Audio track `n` (0 = A1).
    Lane(u16),
    /// A speaker of the caption track.
    Speaker(u32),
}

/// One speaker: their picture (a video track: 2603, every clip on it, so a camera recorded
/// in several clips is one picture) and their voice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Row {
    pub lane: u16,
    pub voice: VoiceSel,
}

/// The open dialog.
#[derive(Clone, Debug)]
pub struct CutToSpeaker {
    pub comp: u64,
    pub rows: Vec<Row>,
    pub wide: Option<u16>,
    pub min_shot: f64,
    pub hold_short: f64,
    asked: Option<Value>,
    preview: Option<Value>,
    error: Option<String>,
}

fn state_id() -> egui::Id {
    egui::Id::unique("cut-to-speaker")
}

/// The sequence's picture tracks: (track, "V2 · its first clip's name (+ how many more)").
/// A track, not a clip: a camera's later clips stayed on over the cut.
fn pictures(c: &Comp) -> Vec<(u16, String)> {
    let mut v: Vec<(u16, i64, String)> = c.layers.iter().filter_map(|l| Some((l.clip.as_ref()?.video?, l.in_point.0, l.name.clone()))).collect();
    v.sort();
    let mut out: Vec<(u16, String)> = vec![];
    for (lane, _, name) in &v {
        if out.last().is_some_and(|x| x.0 == *lane) {
            continue;
        }
        let more = v.iter().filter(|x| x.0 == *lane).count().saturating_sub(1);
        let tail = if more > 0 { format!(" (+{more})") } else { String::new() };
        out.push((*lane, format!("V{} · {name}{tail}", u32::from(*lane) + 1)));
    }
    out
}

/// The audio tracks with clips (0 = A1), ascending.
fn voice_lanes(c: &Comp) -> Vec<u16> {
    let mut v: Vec<u16> = c.layers.iter().filter_map(|l| l.clip.as_ref()?.audio).collect();
    v.sort_unstable();
    v.dedup();
    v
}

/// The speakers of the first caption track with any: (id, name).
fn speakers(c: &Comp) -> Vec<(u32, String)> {
    let Some(t) = c.captions.as_ref().and_then(|x| x.tracks.iter().find(|t| !t.speaker_ids.is_empty())) else { return vec![] };
    let mut ids: Vec<u32> = t.speaker_ids.iter().flat_map(|x| x.words.iter().map(|w| w.2)).collect();
    ids.sort_unstable();
    ids.dedup();
    ids.into_iter().map(|id| (id, t.speaker_name(id))).collect()
}

fn voice_label(c: &Comp, v: VoiceSel) -> String {
    match v {
        VoiceSel::Lane(n) => format!("A{}", u32::from(n) + 1),
        VoiceSel::Speaker(id) => speakers(c).into_iter().find(|s| s.0 == id).map_or_else(|| format!("Speaker {id}"), |s| s.1),
    }
}

/// The dialog's first rows: each video track with clips, paired in order with the audio
/// tracks that have clips (else the speakers found).
pub fn default_rows(c: &Comp) -> Vec<Row> {
    let mut firsts: Vec<(u16, i64, u64)> = c.layers.iter().filter_map(|l| Some((l.clip.as_ref()?.video?, l.in_point.0, l.id.0))).collect();
    firsts.sort();
    firsts.dedup_by_key(|x| x.0);
    let lanes = voice_lanes(c);
    let spk = speakers(c);
    let voices: Vec<VoiceSel> = if lanes.len() >= 2 || spk.len() < 2 {
        lanes.into_iter().map(VoiceSel::Lane).collect()
    } else {
        spk.into_iter().map(|s| VoiceSel::Speaker(s.0)).collect()
    };
    firsts.iter().zip(voices).map(|(f, voice)| Row { lane: f.0, voice }).collect()
}

/// Open the dialog on the active sequence.
pub fn open(app: &mut EffectcraftApp, ctx: &egui::Context) -> Result<(), String> {
    let cid = app.session.active_comp_id().ok_or("no sequence is open")?;
    let comp = app.session.project.comp(cid).ok_or("no sequence is open")?;
    if comp.edit.is_none() {
        return Err("the active composition is not a sequence".into());
    }
    let rows = default_rows(comp);
    // Measure the sound the voices may use (Remove Silence's envelopes; cached per file).
    if !voice_lanes(comp).is_empty() {
        app.session.execute("edit.analyzeSilence", json!({"comp": cid.0, "scope": "all"})).map_err(|e| e.to_string())?;
    }
    let st = CutToSpeaker { comp: cid.0, rows, wide: None, min_shot: 1.5, hold_short: 1.0, asked: None, preview: None, error: None };
    ctx.data_mut(|d| d.insert_temp(state_id(), st));
    Ok(())
}

/// The open dialog's state (tests).
pub fn current(ctx: &egui::Context) -> Option<CutToSpeaker> {
    ctx.data(|d| d.get_temp::<CutToSpeaker>(state_id()))
}

/// `edit.cutToSpeaker`'s parameters for the dialog's settings.
pub fn params(st: &CutToSpeaker) -> Value {
    let pictures: Vec<Value> = st
        .rows
        .iter()
        .map(|r| match r.voice {
            VoiceSel::Lane(n) => json!({"pictureLane": r.lane, "voiceLane": n}),
            VoiceSel::Speaker(id) => json!({"pictureLane": r.lane, "speaker": id}),
        })
        .collect();
    let mut p = json!({"comp": st.comp, "pictures": pictures, "minShot": st.min_shot, "holdShort": st.hold_short});
    if let Some(w) = st.wide {
        p["wide"] = json!({"pictureLane": w});
    }
    p
}

/// Every frame: draw the dialog while it is open.
pub(super) fn dialog(app: &mut EffectcraftApp, ctx: &egui::Context) {
    let Some(mut st) = current(ctx) else { return };
    let Some(comp) = app.session.project.comp(ItemId(st.comp)).cloned() else {
        ctx.data_mut(|d| d.remove::<CutToSpeaker>(state_id()));
        return;
    };
    // A track emptied meanwhile leaves its row.
    let pics = pictures(&comp);
    st.rows.retain(|r| pics.iter().any(|x| x.0 == r.lane));
    if st.wide.is_some_and(|w| !pics.iter().any(|x| x.0 == w)) {
        st.wide = None;
    }
    let p = params(&st);
    // "measuring" only while a measure runs: a cancelled one left the dialog
    // on "Measuring the audio…" for ever with Apply off (Apply now measures, then cuts).
    let job = app.session.jobs().into_iter().find(|j| j.kind == "silence" && j.running).map(|j| j.fraction);
    let unmeasured = st.preview.as_ref().is_some_and(|v| v["analysed"] == false);
    if st.rows.len() >= 2 && (st.asked.as_ref() != Some(&p) || unmeasured) {
        let mut q = p.clone();
        q["preview"] = json!(true);
        match app.session.execute("edit.cutToSpeaker", q) {
            Ok(v) => {
                st.preview = Some(v);
                st.error = None;
            }
            Err(e) => {
                st.preview = None;
                st.error = Some(e.to_string());
            }
        }
        st.asked = Some(p.clone());
        if st.preview.as_ref().is_some_and(|v| v["analysed"] == false) && job.is_some() {
            ctx.request_repaint_after(std::time::Duration::from_millis(150));
        }
    }
    let lanes = voice_lanes(&comp);
    let spk = speakers(&comp);
    let name_of = |id: u16| pics.iter().find(|x| x.0 == id).map_or_else(|| "(none)".to_string(), |x| x.1.clone());
    let t = app.tokens;
    let mut open = true;
    let mut apply = false;
    let mut cancel = false;
    egui::Window::new("Cut to Active Speaker")
        .id(egui::Id::unique("cut-to-speaker-window"))
        .open(&mut open)
        .collapsible(false)
        .resizable(false)
        .default_width(420.0)
        .anchor(egui::Align2::RIGHT_TOP, vec2(-24.0, 64.0))
        .show(ctx, |ui| {
            ui.label(
                egui::RichText::new("Cuts the first picture's track to whoever is talking. Each speaker: a picture and the voice that says it is them.")
                    .color(t.text_dim),
            );
            ui.add_space(6.0);
            let mut remove: Option<usize> = None;
            egui::Grid::new("cut-to-speaker-rows").num_columns(3).spacing([8.0, 6.0]).show(ui, |ui| {
                for (k, row) in st.rows.iter_mut().enumerate() {
                    let r = craft_ui::ComboBox::from_id_salt(("cut-to-speaker-pic", k)).width(200.0).selected_text(name_of(row.lane)).show_ui(ui, |ui| {
                        for (id, label) in &pics {
                            ui.selectable_value(&mut row.lane, *id, label);
                        }
                    });
                    app.auto.add(&format!("speakercut.row.{k}.picture"), r.response.rect, &name_of(row.lane));
                    let voice = voice_label(&comp, row.voice);
                    let r = craft_ui::ComboBox::from_id_salt(("cut-to-speaker-voice", k)).width(120.0).selected_text(&voice).show_ui(ui, |ui| {
                        for n in &lanes {
                            ui.selectable_value(&mut row.voice, VoiceSel::Lane(*n), format!("A{}", u32::from(*n) + 1));
                        }
                        for (id, name) in &spk {
                            ui.selectable_value(&mut row.voice, VoiceSel::Speaker(*id), name);
                        }
                    });
                    app.auto.add(&format!("speakercut.row.{k}.voice"), r.response.rect, &voice);
                    let x = ui.small_button("✕");
                    app.auto.add(&format!("speakercut.row.{k}.remove"), x.rect, "Remove");
                    if x.clicked() {
                        remove = Some(k);
                    }
                    ui.end_row();
                }
            });
            if let Some(k) = remove
                && k < st.rows.len()
            {
                st.rows.remove(k);
            }
            let add = ui.add_enabled(!pics.is_empty() && st.rows.len() < 32, egui::Button::new("Add Speaker"));
            app.auto.add("speakercut.add", add.rect, "Add Speaker");
            if add.clicked()
                && let Some((id, _)) = pics.iter().find(|x| !st.rows.iter().any(|r| r.lane == x.0)).or(pics.first())
            {
                let voice = lanes
                    .get(st.rows.len())
                    .map(|n| VoiceSel::Lane(*n))
                    .or(spk.get(st.rows.len()).map(|s| VoiceSel::Speaker(s.0)))
                    .unwrap_or(VoiceSel::Lane(0));
                st.rows.push(Row { lane: *id, voice });
            }
            ui.add_space(6.0);
            egui::Grid::new("cut-to-speaker-grid").num_columns(2).spacing([10.0, 6.0]).show(ui, |ui| {
                ui.label("Wide shot");
                let wide = st.wide.map_or_else(|| "None".to_string(), name_of);
                let r = craft_ui::ComboBox::from_id_salt("cut-to-speaker-wide").width(200.0).selected_text(&wide).show_ui(ui, |ui| {
                    ui.selectable_value(&mut st.wide, None, "None");
                    for (id, label) in &pics {
                        ui.selectable_value(&mut st.wide, Some(*id), label);
                    }
                });
                app.auto.add("speakercut.wide", r.response.rect, &wide);
                ui.end_row();
                ui.label("Minimum shot");
                let r = ui.add(egui::Slider::new(&mut st.min_shot, 0.0..=10.0).suffix(" s").step_by(0.1));
                app.auto.add("speakercut.minShot", r.rect, "Minimum shot");
                ui.end_row();
                ui.label("Hold through replies under");
                let r = ui.add(egui::Slider::new(&mut st.hold_short, 0.0..=5.0).suffix(" s").step_by(0.1));
                app.auto.add("speakercut.holdShort", r.rect, "Hold through replies under");
                ui.end_row();
            });
            ui.add_space(6.0);
            let status = if st.rows.len() < 2 {
                "Give at least two speakers, each picture on its own track.".to_string()
            } else if let Some(e) = &st.error {
                e.clone()
            } else {
                match &st.preview {
                    Some(v) if v["analysed"] == false => match job {
                        Some(Some(f)) => format!("Measuring the audio… {:.0} %", f * 100.0),
                        Some(None) => "Measuring the audio…".to_string(),
                        None => "The audio isn't measured: Apply measures it, then cuts.".to_string(),
                    },
                    Some(v) => match v["cuts"].as_u64().unwrap_or(0) {
                        0 => "No speaker changes: nothing to cut.".to_string(),
                        1 => "1 cut".to_string(),
                        n => format!("{n} cuts"),
                    },
                    None => String::new(),
                }
            };
            let r = ui.label(egui::RichText::new(&status).color(t.text));
            app.auto.add("speakercut.status", r.rect, &status);
            ui.add_space(8.0);
            ui.horizontal(|ui| {
                let ready = st.rows.len() >= 2
                    && st.error.is_none()
                    && st
                        .preview
                        .as_ref()
                        .is_some_and(|v| (v["analysed"] == true && v["cuts"].as_u64().unwrap_or(0) > 0) || (v["analysed"] == false && job.is_none()));
                let b = ui.add_enabled(ready, egui::Button::new(egui::RichText::new("Apply").strong()).fill(t.accent).min_size(vec2(96.0, 26.0)));
                app.auto.add("speakercut.ok", b.rect, "Apply");
                if b.clicked() {
                    apply = true;
                }
                let c = ui.add(egui::Button::new("Cancel").min_size(vec2(80.0, 26.0)));
                app.auto.add("speakercut.cancel", c.rect, "Cancel");
                if c.clicked() {
                    cancel = true;
                }
            });
        });
    if apply {
        match crate::menus::invoke(app, ctx, "edit.cutToSpeaker", params(&st)) {
            Ok(v) if v["started"] == true => app.ui.status = "Measuring the audio, then cutting to the speakers…".into(),
            Ok(v) => app.ui.status = format!("Cut to the active speaker: {} cut(s)", v["cuts"].as_u64().unwrap_or(0)),
            Err(e) => app.ui.status = e,
        }
        ctx.data_mut(|d| d.remove::<CutToSpeaker>(state_id()));
        return;
    }
    if !open || cancel || ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
        ctx.data_mut(|d| d.remove::<CutToSpeaker>(state_id()));
        return;
    }
    ctx.data_mut(|d| d.insert_temp(state_id(), st));
}
