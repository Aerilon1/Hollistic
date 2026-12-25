//! Window ▸ Captions — the active comp's caption tracks.
//!
//! Three tabs under a header (the track picker with + New track and a Show captions
//! eye, and the progress of a running Auto Captions job): the Transcript (`captions/transcript.rs`),
//! the Style tab (`captions/style.rs`: the theme gallery and editor) and the Settings tab
//! (`captions/settings.rs`: length, segmentation, names and terms, files) (they
//! replace the interim rows 1000 kept here, and the "Edits apply to" switch left the panel:
//! `captions.setScope` stays for scripts and the Character panel). Everything runs a `captions.*`
//! command.

use egui::RichText;
use serde_json::{Value, json};

use super::captions::{Tab, transcript};
use crate::EffectcraftApp;
use crate::dock::PanelKind;
use effectcraft_engine::project::{ItemId, LayerId};

#[derive(Clone, Default)]
struct PanelState {
    /// `captions.info` for (comp, revision).
    key: (u64, u64),
    info: std::sync::Arc<Value>,
    /// Why `captions.info` failed for `key`, shown instead of the panel.
    info_err: Option<String>,
    track: Option<u64>,
    /// The tab shown, and the Transcript tab's own state.
    tab: Tab,
    transcript: transcript::State,
}

fn state_id() -> egui::Id {
    egui::Id::unique("captions-panel")
}

/// Let go of the panel's copy of `captions.info`, so the engine can move the
/// unchanged blocks of the value into the next one instead of copying them (the Edit view's caption
/// lane builds the next value before the panel looks again; the panel then asks for it afresh).
pub(crate) fn release_info(ctx: &egui::Context) {
    ctx.data_mut(|d| {
        if d.get_temp::<PanelState>(state_id()).is_some() {
            let st = d.get_temp_mut_or_default::<PanelState>(state_id());
            st.info = Default::default();
            st.key = (u64::MAX, u64::MAX);
        }
    });
}

pub(crate) fn run(app: &mut EffectcraftApp, ctx: &egui::Context, id: &str, p: Value) -> Option<Value> {
    match crate::menus::invoke(app, ctx, id, p) {
        Ok(v) => Some(v),
        Err(e) => {
            app.ui.status = e;
            None
        }
    }
}

pub(crate) fn clock(s: f64) -> String {
    let s = s.max(0.0);
    let m = (s / 60.0).floor();
    format!("{}:{:05.2}", m as u64, s - m * 60.0)
}

/// The caption a click / Enter at char `caret` of `text` splits before: the word index.
pub(crate) fn word_at(text: &str, caret: usize) -> usize {
    let before: String = text.chars().take(caret).collect();
    let n = before.split_whitespace().count();
    // In the middle of a word: split before it.
    if before.chars().last().is_some_and(|c| !c.is_whitespace()) { n.saturating_sub(1) } else { n }
}

/// What Ctrl+Enter / Backspace-merge in a caption editor sends before it: the
/// whitespace-normalised `text` when it differs from the stored `old` (and isn't empty), so the
/// correction typed so far is kept. The split index comes from the edited text, because
/// `captions.split` counts the words the caption holds after that edit.
pub(crate) fn pending_edit(text: &str, old: &str) -> Option<String> {
    let clean = text.split_whitespace().collect::<Vec<_>>().join(" ");
    let old = old.split_whitespace().collect::<Vec<_>>().join(" ");
    (clean != old && !clean.is_empty()).then_some(clean)
}

/// A file name for the active composition's captions: `<name>.srt`, with
/// the characters a file name can't hold replaced.
pub(crate) fn export_name(comp_name: &str) -> String {
    let clean: String = comp_name.chars().map(|c| if c.is_control() || "\\/:*?\"<>|".contains(c) { '_' } else { c }).collect();
    let clean = clean.trim().trim_end_matches('.').trim_end();
    format!("{}.srt", if clean.is_empty() { "captions" } else { clean })
}

/// The caption track the Captions panel shows for `comp`: the one picked in
/// its track list while it still exists, else the comp's first. `None` without caption tracks.
pub(crate) fn current_track(app: &EffectcraftApp, ctx: &egui::Context, comp: u64) -> Option<u64> {
    let tracks = &app.session.project.comp(effectcraft_engine::project::ItemId(comp))?.captions.as_ref()?.tracks;
    let picked = ctx.data(|d| d.get_temp::<PanelState>(state_id())).and_then(|st| st.track);
    picked.filter(|id| tracks.iter().any(|t| t.id == *id)).or_else(|| tracks.first().map(|t| t.id))
}

/// What Edit ▸ Captions ▸ Export works on: the active composition, the
/// panel's current track, and the file name to offer.
pub(crate) fn export_target(app: &EffectcraftApp, ctx: &egui::Context) -> (Option<u64>, Option<u64>, String) {
    let Some(cid) = app.session.active_comp_id() else { return (None, None, export_name("")) };
    let name = app.session.project.item(cid).map(|i| i.name.clone()).unwrap_or_default();
    (Some(cid.0), current_track(app, ctx, cid.0), export_name(&name))
}

/// "1:12" for `s` seconds.
fn mmss(s: f64) -> String {
    let s = s.max(0.0).round() as u64;
    format!("{}:{:02}", s / 60, s % 60)
}

/// "1:12 elapsed · about 0:40 left"; the estimate shows once a twentieth is
/// done (`elapsed × (1 − f) / f`).
pub(crate) fn time_line(elapsed: f64, fraction: Option<f64>) -> String {
    let mut s = format!("{} elapsed", mmss(elapsed));
    if let Some(f) = fraction.filter(|f| (0.05..1.0).contains(f)) {
        s.push_str(&format!(" · about {} left", mmss(elapsed * (1.0 - f) / f)));
    }
    s
}

/// The running Auto Captions job where you are looking: the bar and its
/// message, the time elapsed and left, and a Cancel button (`jobs.cancel`).
fn progress_row(app: &mut EffectcraftApp, ui: &mut egui::Ui, ctx: &egui::Context) {
    let Some(j) = app.session.jobs().into_iter().find(|j| j.kind == "captions" && j.running) else { return };
    let t = app.tokens;
    ui.add_space(6.0);
    ui.horizontal(|ui| {
        ui.vertical(|ui| {
            let f = j.fraction.unwrap_or(0.0) as f32;
            // Find Speakers is a captions job too.
            let idle = if j.label.starts_with("Find Speakers") {
                crate::i18n::tr("Finding speakers…").to_string()
            } else {
                crate::i18n::tr("Recognising speech…").to_string()
            };
            let text = if j.message.is_empty() { idle } else { j.message.clone() };
            ui.add(egui::ProgressBar::new(f).text(text).desired_width((ui.available_width() - 90.0).max(60.0)));
            if let Some(started) = j.started {
                ui.label(RichText::new(time_line(started, j.fraction)).size(11.0).color(t.text_dim));
            }
        });
        let b = ui.button(crate::i18n::tr("Cancel"));
        app.auto.add("captions.panel.cancel", b.rect, "Cancel");
        if b.clicked() {
            run(app, ctx, "jobs.cancel", json!({"job": j.id}));
        }
    });
    ctx.request_repaint_after(std::time::Duration::from_millis(200));
}

/// What the Captions panel remembers between frames about the jobs.
#[derive(Clone, Default)]
struct Watch {
    /// An Auto Captions job was running last frame.
    running: bool,
    /// The newest finished captions job handled.
    seen: Option<String>,
    /// The toast text that says "click to show", while it can still be clicked.
    armed: Option<String>,
}

/// The panel's Auto Captions… buttons open the popover under themselves, for the
/// selected clips (else every clip with sound).
fn open_popover(app: &EffectcraftApp, ctx: &egui::Context, anchor: egui::Rect) {
    let target = super::captions::target_from(app, &json!({}));
    super::captions::popover::open(ctx, Some(anchor), target);
}

/// The panel's "I have the script…" buttons: the popover with its script section
/// unfolded, for the selected clips (else every clip with sound).
fn script_button(app: &mut EffectcraftApp, ui: &mut egui::Ui, ctx: &egui::Context) {
    let b = ui.button(crate::i18n::tr("I have the script…"));
    app.auto.add("captions.panel.script", b.rect, "I have the script…");
    if b.clicked() {
        let target = super::captions::target_from(app, &json!({}));
        super::captions::popover::open_script(ctx, Some(b.rect), target);
    }
}

/// Every frame: the Captions panel comes up when Auto Captions starts
/// (no focus change); a finished job's toast ("142 captions on “Captions 1”") gets " — click to
/// show", and a click on it within its 4 s shows the panel.
pub fn frame(app: &mut EffectcraftApp, ctx: &egui::Context) {
    let id = egui::Id::unique("captions-watch");
    let mut w: Watch = ctx.data(|d| d.get_temp(id)).unwrap_or_default();
    let running = !app.session.tasks.is_empty() && app.session.jobs().iter().any(|j| j.kind == "captions" && j.running && j.label.starts_with("Auto Captions"));
    if running && !w.running {
        app.raise_panel(PanelKind::Captions);
    }
    w.running = running;
    // The app clock the toast's time is on (egui's frame time runs on its own).
    let now = app.now();
    if let Some(rec) = app.session.job_log.last()
        && rec.kind == "captions"
        && rec.status == "done"
        && rec.result.get("track").is_some()
        && w.seen.as_deref() != Some(rec.id.as_str())
        && let Some((m, at)) = app.toast.as_mut()
        && *m == rec.message
        && now - *at < 4.0
    {
        w.seen = Some(rec.id.clone());
        m.push_str(" — click to show");
        w.armed = Some(m.clone());
    }
    if let Some(a) = w.armed.clone() {
        match app.toast.as_ref() {
            // Cleared by a click on it (letting it expire leaves it set, hidden).
            None => {
                w.armed = None;
                app.show_panel(PanelKind::Captions);
            }
            Some((m, at)) if *m == a && now - *at < 4.0 => {}
            Some(_) => w.armed = None,
        }
    }
    ctx.data_mut(|d| d.insert_temp(id, w));
    super::captions::popover::frame(app, ctx);
}

pub fn show(app: &mut EffectcraftApp, ui: &mut egui::Ui, rect: egui::Rect) {
    let t = app.tokens;
    let ctx = ui.ctx().clone();
    let mut child = ui.new_child(egui::UiBuilder::new().max_rect(rect.shrink(8.0)).layout(egui::Layout::top_down(egui::Align::Min)));
    let ui = &mut child;
    let Some(cid) = app.session.active_comp_id() else {
        ui.label(RichText::new(crate::i18n::tr("Open a timeline to caption it.")).color(t.text_dim));
        return;
    };
    let mut st: PanelState = ctx.data(|d| d.get_temp(state_id())).unwrap_or_default();
    // A request to show a caption opens the Transcript tab on it.
    if let Some(layer) = transcript::take_reveal(&ctx) {
        st.tab = Tab::Transcript;
        st.transcript.reveal_layer = Some(layer);
        // On the track the caption is on, and in its editor when a double-click asked.
        st.transcript.edit_revealed = transcript::take_reveal_edit(&ctx);
        let track = app.session.active_comp().and_then(|c| c.layer(LayerId(layer))).and_then(|l| l.caption.as_ref()).map(|m| m.track);
        if let Some(track) = track.filter(|t| st.track != Some(*t)) {
            st.transcript.sel = None;
            st.track = Some(track);
        }
    }
    let key = (cid.0, app.session.revision);
    if st.key != key {
        // The engine's shared, incremental `captions.info`. This panel's
        // copies go first (the one in egui's data too: the state is put back at the end of the
        // frame), so the engine moves the unchanged blocks into the new value instead of copying.
        st.info = Default::default();
        ctx.data_mut(|d| d.remove::<PanelState>(state_id()));
        // A failed build is said, not shown as an empty track list.
        match effectcraft_engine::commands::captions::info_shared(&mut app.session, cid) {
            Ok(v) => (st.info, st.info_err) = (v, None),
            Err(e) => st.info_err = Some(e.to_string()),
        }
        st.key = key;
    }
    if let Some(e) = &st.info_err {
        ui.add_space(6.0);
        let text = crate::i18n::tr_args("Couldn't read the captions: {}", &[e]);
        let r = ui.label(RichText::new(&text).color(t.danger));
        app.auto.add("captions.panel.error", r.rect, &text);
        ctx.data_mut(|d| d.insert_temp(state_id(), st));
        return;
    }
    // (shared, not cloned: a long transcript is a big value and the panel runs every frame)
    let info = st.info.clone();
    let tracks: &[Value] = info["tracks"].as_array().map_or(&[], Vec::as_slice);
    // ---- no captions yet
    if tracks.is_empty() {
        ui.add_space(6.0);
        ui.label(RichText::new(crate::i18n::tr("No captions yet.")).color(t.text));
        ui.label(
            RichText::new(crate::i18n::tr(
                "Auto Captions recognises the speech of your clips on this computer and writes captions that follow the clips through every edit.",
            ))
            .color(t.text_dim)
            .size(11.5),
        );
        ui.add_space(8.0);
        ui.horizontal(|ui| {
            let b = ui.add(egui::Button::new(RichText::new(crate::i18n::tr("Auto Captions…")).strong()).fill(t.accent));
            app.auto.add("captions.panel.generate", b.rect, "Auto Captions…");
            if b.clicked() {
                open_popover(app, &ctx, b.rect);
            }
            let b = ui.button(crate::i18n::tr("Import SRT / VTT…"));
            app.auto.add("captions.panel.import", b.rect, "Import");
            // A .txt is a script (one caption per line, timed to the speech).
            if b.clicked()
                && let Some(path) = app.hooks.pick_files.as_ref().and_then(|f| f(&["srt", "vtt", "txt"]).into_iter().next())
            {
                run(app, &ctx, "captions.import", json!({"comp": cid.0, "path": path}));
            }
        });
        // On its own line; in the row it pushed the progress row's Cancel off its place
        script_button(app, ui, &ctx);
        progress_row(app, ui, &ctx);
        ctx.data_mut(|d| d.insert_temp(state_id(), st));
        return;
    }
    let tr: &Value = st.track.and_then(|id| tracks.iter().find(|x| x["id"].as_u64() == Some(id))).unwrap_or(&tracks[0]);
    let tid = tr["id"].as_u64().unwrap_or(0);
    st.track = Some(tid);
    let comp_name = app.session.project.item(cid).map(|i| i.name.clone()).unwrap_or_default();
    // ---- the header and the tabs
    header(app, ui, &ctx, &mut st, tracks, tr, cid, tid);
    match st.tab {
        Tab::Transcript => transcript::show(app, ui, &ctx, &mut st.transcript, tr, cid.0, app.session.revision),
        // The Style tab edits the Transcript's selected words, else the selected
        // captions, else the whole track.
        Tab::Style => {
            let target = super::captions::style_target(app, tr, st.transcript.sel);
            super::captions::style::show(app, ui, &ctx, cid.0, tr, target);
        }
        // With the speaker options it is taller than a short panel.
        Tab::Settings => {
            egui::ScrollArea::vertical()
                .id_salt("captions-settings-scroll")
                .auto_shrink([false, false])
                .show(ui, |ui| super::captions::settings::show(app, ui, &ctx, cid.0, tr, &info, &comp_name));
        }
    }
    ctx.data_mut(|d| d.insert_temp(state_id(), st));
}

/// The header every tab has: the track picker with + New track, the Show captions
/// eye and the progress of a running Auto Captions job, then the tab bar.
#[allow(clippy::too_many_arguments)]
fn header(app: &mut EffectcraftApp, ui: &mut egui::Ui, ctx: &egui::Context, st: &mut PanelState, tracks: &[Value], tr: &Value, cid: ItemId, tid: u64) {
    ui.horizontal_wrapped(|ui| {
        let combo = craft_ui::ComboBox::from_id_salt("captions-track").selected_text(tr["name"].as_str().unwrap_or("Captions")).show_ui(ui, |ui| {
            for (i, x) in tracks.iter().enumerate() {
                let r = ui.selectable_label(x["id"].as_u64() == Some(tid), x["name"].as_str().unwrap_or("Captions"));
                app.auto.add(&format!("captions.panel.track.{i}"), r.rect, x["name"].as_str().unwrap_or("Captions"));
                if r.clicked() {
                    // A word selection is by place in the track shown: it doesn't
                    // carry over to another track (the Style tab would edit other words).
                    if x["id"].as_u64() != st.track {
                        st.transcript.sel = None;
                    }
                    st.track = x["id"].as_u64();
                }
            }
        });
        app.auto.add("captions.panel.track", combo.response.rect, "Track");
        let b = ui.button(crate::i18n::tr("+ New track"));
        app.auto.add("captions.panel.newTrack", b.rect, "New track");
        if b.clicked()
            && let Some(v) = run(app, ctx, "captions.addTrack", json!({"comp": cid.0, "mode": tr["mode"]}))
        {
            st.track = v["track"].as_u64().or(st.track);
            st.transcript.sel = None;
        }
        script_button(app, ui, ctx);
        // The eye: the caption lane's visibility in a sequence, the captions' video switches in a
        // classic composition (the sync never writes either).
        if let Some((shown, _)) = eye(app, cid, tid, tr) {
            let r = ui.selectable_label(shown, crate::i18n::tr("Show captions")).on_hover_text(crate::i18n::tr("Show or hide this track's captions"));
            app.auto.add("captions.panel.show", r.rect, "Show captions");
            // The track remembers it, so captions made later follow.
            if r.clicked() {
                run(app, ctx, "captions.setVisible", json!({"comp": cid.0, "track": tid, "visible": !shown}));
            }
        }
    });
    progress_row(app, ui, ctx);
    ui.horizontal(|ui| {
        for tab in Tab::ALL {
            let r = ui.selectable_label(st.tab == tab, crate::i18n::tr(tab.label()));
            app.auto.add(&format!("captions.panel.tab.{}", tab.id()), r.rect, tab.label());
            if r.clicked() {
                st.tab = tab;
            }
        }
    });
    ui.add_space(2.0);
}

/// Whether the track's captions are shown, and how to toggle that: `Ok(video track
/// index)` in a sequence (its caption lane's `off`), `Err(caption layers)` in a classic composition
/// (their video switches; shown while any is on). None without captions to show.
fn eye(app: &EffectcraftApp, cid: ItemId, tid: u64, tr: &Value) -> Option<(bool, Result<usize, Vec<u64>>)> {
    let comp = app.session.project.comp(cid)?;
    if let Some(e) = comp.edit.as_ref() {
        let i = e.video_tracks.iter().position(|t| t.captions == Some(tid))?;
        return Some((!e.video_tracks.get(i)?.off, Ok(i)));
    }
    let layers: Vec<u64> = tr["blocks"].as_array()?.iter().filter_map(|b| b["layer"].as_u64()).collect();
    if layers.is_empty() {
        return None;
    }
    let shown = layers.iter().any(|id| comp.layer(LayerId(*id)).is_some_and(|l| l.switches.video));
    Some((shown, Err(layers)))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The elapsed time, and the estimate once a twentieth is done.
    #[test]
    fn the_time_line_estimates_from_five_percent() {
        assert_eq!(time_line(72.0, None), "1:12 elapsed");
        assert_eq!(time_line(10.0, Some(0.04)), "0:10 elapsed");
        // A fifth done after 72 s: 288 s left.
        assert_eq!(time_line(72.0, Some(0.2)), "1:12 elapsed · about 4:48 left");
        assert_eq!(time_line(30.0, Some(0.5)), "0:30 elapsed · about 0:30 left");
        assert_eq!(time_line(30.0, Some(1.0)), "0:30 elapsed");
    }

    /// `<comp name>.srt`, with characters a file name can't hold replaced.
    #[test]
    fn the_export_name_is_the_comp_name_made_safe() {
        assert_eq!(export_name("Interview"), "Interview.srt");
        assert_eq!(export_name("Cut 2: A/B?"), "Cut 2_ A_B_.srt");
        assert_eq!(export_name("  Take 1. "), "Take 1.srt");
        assert_eq!(export_name(""), "captions.srt");
        assert_eq!(export_name("..."), "captions.srt");
    }

    /// The panel state is read out of egui's data and put back every frame:
    /// its `captions.info` must be shared, not copied (a two-hour transcript is ten thousand
    /// captions; copying it three times a frame made scrolling the Transcript tab cost 114 ms).
    #[test]
    fn the_panel_state_shares_the_info_when_cloned() {
        let st = PanelState { info: std::sync::Arc::new(json!({"tracks": [{"blocks": [1, 2, 3]}]})), ..Default::default() };
        let again = st.clone();
        assert!(std::sync::Arc::ptr_eq(&st.info, &again.info));
    }
}
