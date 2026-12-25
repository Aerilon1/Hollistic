//! The Captions panel's Settings tab: the Length (`captions.resegment`),
//! the segmentation sliders (`captions.setRules`, one undo step per drag), Names and terms
//! (`captions.vocabulary`), Recognise again (`captions.generate {again: true}`), Export (SRT / VTT
//! / ASS / TXT) and Import (and its Align), Formatting (numbers, swearing,
//! punctuation), Clear and Restore hidden, with Auto Captions… and the track's counts.
//! Automation ids: `captions.settings.<field>`.

use egui::RichText;
use serde_json::{Value, json};

use crate::EffectcraftApp;
use crate::i18n::{tr, tr_args};
use crate::panels::captions_panel::{export_name, run};

/// The lengths: (parameter, label).
pub(crate) const LENGTHS: [(&str, &str); 3] = [("long", "Long"), ("short", "Short"), ("single", "Single word")];
/// The export formats: (extension, label).
pub(crate) const FORMATS: [(&str, &str); 4] = [("srt", "SRT"), ("vtt", "VTT"), ("ass", "ASS"), ("txt", "Text")]; // ASS
/// The Formatting choices (`captions.setFormat`): (value, label).
pub(crate) const NUMBERS: [(&str, &str); 2] = [("asSpoken", "As spoken"), ("digits", "Digits")];
pub(crate) const PROFANITY: [(&str, &str); 3] = [("show", "Show"), ("mask", "Mask"), ("bleep", "Bleep")];
pub(crate) const PUNCTUATION: [(&str, &str); 3] = [("on", "On"), ("off", "Off"), ("endOfSentence", "End of sentence")];
/// Whether captions name the speaker (`captions.setSpeakerOptions {label}`): (value, label).
pub(crate) const SPEAKER_LABELS: [(&str, &str); 2] = [("off", "Off"), ("prefix", "Name before")];

/// The tab's own state between frames.
#[derive(Clone, Debug, Default)]
struct State {
    /// The export format (an index into [`FORMATS`]).
    format: usize,
    /// Import aligns the cues to the audio.
    align: bool,
    /// Names and terms as typed, for the track's comp (comp, text).
    vocab: Option<(u64, String)>,
}

fn state_id() -> egui::Id {
    egui::Id::unique("captions-settings")
}

/// "Transcribe N s more": the clips not transcribed yet, on the track shown, at its length
/// (moved here from the interim tab; at the recognition
/// quality chosen, `quality` empty: automatic).
pub(crate) fn transcribe_more_params(cid: u64, tr: &Value, quality: &str) -> Value {
    let mut p = json!({"comp": cid, "scope": "all", "mode": tr["mode"], "track": tr["id"], "wait": false});
    if !quality.is_empty() {
        p["quality"] = json!(quality);
    }
    p
}

/// Recognise again: every clip of the track, recognised afresh, at its length (
/// with the recognition quality chosen, `quality` empty: automatic).
pub(crate) fn again_params(cid: u64, tr: &Value, quality: &str) -> Value {
    let mut p = json!({"comp": cid, "scope": "all", "mode": tr["mode"], "track": tr["id"], "again": true, "wait": false});
    if !quality.is_empty() {
        p["quality"] = json!(quality);
    }
    p
}

/// The `prefs.set` that remembers `quality` with the popover's other choices
/// (the whole object: a partial one would reset the rest).
pub(crate) fn quality_pref(prefs: &effectcraft_engine::prefs_captions::CaptionPrefs, quality: &str) -> Value {
    let mut v = serde_json::to_value(prefs).unwrap_or_else(|_| json!({}));
    v["quality"] = json!(quality);
    json!({"key": "captions", "value": v})
}

/// `<comp name>.<ext>` for an export in `ext`.
pub(crate) fn file_name(comp_name: &str, ext: &str) -> String {
    let srt = export_name(comp_name);
    format!("{}.{ext}", srt.strip_suffix(".srt").unwrap_or(&srt))
}

/// A number slider of `captions.setRules` (one undo step per drag).
#[allow(clippy::too_many_arguments)]
fn rule(
    app: &mut EffectcraftApp,
    ui: &mut egui::Ui,
    out: &mut Vec<Value>,
    stop: &mut bool,
    key: &str,
    v: f64,
    range: std::ops::RangeInclusive<f64>,
    speed: f64,
    suffix: &str,
    whole: bool,
) {
    let mut x = v;
    let mut d = egui::DragValue::new(&mut x).range(range).speed(speed).suffix(suffix);
    d = if whole { d.max_decimals(0) } else { d.max_decimals(2) };
    let r = ui.add(crate::widgets::drag_value(d));
    app.auto.add(&format!("captions.settings.{key}"), r.rect, key);
    if r.changed() {
        let mut p = json!({"merge": format!("captions.settings.{key}")});
        p[key] = json!(if whole { x.round() } else { x });
        out.push(p);
    }
    *stop |= r.drag_stopped() || r.lost_focus(); // Or a typed value
}

/// The Speakers strip is for a track that is recognised speech, not a translation.
pub(crate) fn strip_shown(tr_: &Value) -> bool {
    tr_["task"].as_str() != Some("translate")
}

/// Find Speakers, how many were found and the Names choice on the Transcript
/// tab (in Settings they sat below the fold of a short panel). Drawn at the end of the tab's
/// wrapping buttons row, not as a row of its own, so the captions keep their room in a short panel.
pub(crate) fn speakers_strip(app: &mut EffectcraftApp, ui: &mut egui::Ui, cid: u64, tr_: &Value, actions: &mut Vec<(String, Value)>) {
    if !strip_shown(tr_) {
        return;
    }
    let t = app.tokens;
    let dim = |s: &str| RichText::new(s.to_string()).size(11.0).color(t.text_dim);
    let with = |extra: Value| -> Value {
        let mut p = json!({"comp": cid, "track": tr_["id"]});
        if let (Some(o), Some(e)) = (p.as_object_mut(), extra.as_object()) {
            o.extend(e.clone());
        }
        p
    };
    let speakers = tr_["speakers"].as_array().map_or(0, Vec::len);
    let finding = app.session.jobs().iter().any(|j| j.kind == "captions" && j.running && j.label.starts_with("Find Speakers"));
    let b = ui.add_enabled(!finding, egui::Button::new(tr("Find Speakers"))).on_hover_text(tr(
        "Tell the voices in this track apart (up to 8): the transcript and the captions then know who is talking. Needs the Speaker finder add-on.",
    ));
    app.auto.add("captions.transcript.findSpeakers", b.rect, "Find Speakers");
    if b.clicked() {
        actions.push(("captions.findSpeakers".into(), with(json!({"wait": false}))));
    }
    if speakers > 0 {
        ui.label(dim(&tr_args("{} speakers", &[&speakers.to_string()])));
        let label = tr_["speakerOpts"]["label"].as_str().unwrap_or("off");
        ui.label(dim(tr("Names")));
        for (id, name) in SPEAKER_LABELS {
            let r = ui.selectable_label(label == id, tr(name)).on_hover_text(tr("Show the speaker's name before the first caption of each turn"));
            app.auto.add(&format!("captions.transcript.speakers.label.{id}"), r.rect, name);
            if r.clicked() && label != id {
                actions.push(("captions.setSpeakerOptions".into(), with(json!({"label": id}))));
            }
        }
    }
}

/// The Settings tab of `tr` (a `captions.info` track) in comp `cid`.
pub fn show(app: &mut EffectcraftApp, ui: &mut egui::Ui, ctx: &egui::Context, cid: u64, tr_: &Value, info: &Value, comp_name: &str) {
    let t = app.tokens;
    let tid = tr_["id"].as_u64().unwrap_or(0);
    let base = json!({"comp": cid, "track": tid});
    let with = |extra: Value| -> Value {
        let mut p = base.clone();
        if let (Some(o), Some(e)) = (p.as_object_mut(), extra.as_object()) {
            o.extend(e.clone());
        }
        p
    };
    let mut st: State = ctx.data(|d| d.get_temp(state_id())).unwrap_or_default();
    let mut actions: Vec<(String, Value)> = vec![];
    // Translate to English asked for (it opens AI Add-ons when needed).
    let mut translating: Option<u64> = None;
    let dim = |s: &str| RichText::new(s.to_string()).size(11.0).color(t.text_dim);
    // ---- Length
    ui.horizontal_wrapped(|ui| {
        ui.label(dim(tr("Length")));
        let mode = tr_["mode"].as_str().unwrap_or("long").to_string();
        for (id, label) in LENGTHS {
            let r = ui.selectable_label(mode == id, tr(label)).on_hover_text(tr(
                "Re-segments the captions; size, case and highlight follow the length. A caption whose words you changed stays one caption.",
            ));
            app.auto.add(&format!("captions.settings.length.{id}"), r.rect, label);
            if r.clicked() && mode != id {
                actions.push(("captions.resegment".into(), with(json!({"mode": id}))));
            }
        }
    });
    // ---- Formatting (how the words are shown; the stored words never change.
    ui.label(dim(tr("Formatting")));
    let format = &tr_["format"];
    for (key, label, list) in
        [("numbers", "Numbers", &NUMBERS[..]), ("profanity", "Swearing", &PROFANITY[..]), ("punctuation", "Punctuation", &PUNCTUATION[..])]
    {
        ui.horizontal_wrapped(|ui| {
            ui.label(dim(tr(label)));
            let now = format[key].as_str().unwrap_or(list[0].0);
            for (id, name) in list {
                let r = ui
                    .selectable_label(now == *id, tr(name))
                    .on_hover_text(tr("Display only: the stored words never change, so switching back restores them."));
                app.auto.add(&format!("captions.settings.format.{key}.{id}"), r.rect, name);
                if r.clicked() && now != *id {
                    actions.push(("captions.setFormat".into(), with(json!({key: id}))));
                }
            }
        });
    }
    // ---- the segmentation numbers
    let rules = &tr_["rules"];
    let num = |k: &str, d: f64| rules[k].as_f64().unwrap_or(d);
    let mut sliders: Vec<Value> = vec![];
    let mut stop = false;
    ui.horizontal_wrapped(|ui| {
        ui.label(dim(tr("Characters per line")));
        rule(app, ui, &mut sliders, &mut stop, "maxChars", num("maxChars", 42.0), 8.0..=80.0, 0.2, "", true);
        ui.label(dim(tr("Lines")));
        rule(app, ui, &mut sliders, &mut stop, "lines", num("lines", 2.0), 1.0..=4.0, 0.05, "", true);
        ui.label(dim(tr("Words per caption")));
        rule(app, ui, &mut sliders, &mut stop, "wordsMax", num("wordsMax", 24.0), 1.0..=40.0, 0.1, "", true);
    });
    ui.horizontal_wrapped(|ui| {
        ui.label(dim(tr("On screen")));
        rule(app, ui, &mut sliders, &mut stop, "pageMin", num("pageMin", 1.0), 0.1..=10.0, 0.02, " s", false);
        ui.label(dim(tr("to")));
        rule(app, ui, &mut sliders, &mut stop, "pageMax", num("pageMax", 7.0), 0.5..=20.0, 0.05, " s", false);
        ui.label(dim(tr("Linger")));
        rule(app, ui, &mut sliders, &mut stop, "linger", num("linger", 0.5), 0.0..=3.0, 0.01, " s", false);
        // Linger did nothing over a shorter pause than this, with nothing to say so.
        ui.label(dim(tr("Stay up through pauses under")));
        rule(app, ui, &mut sliders, &mut stop, "joinGap", num("joinGap", 2.0), 0.0..=10.0, 0.02, " s", false);
        ui.label(dim(tr("Reading speed warning")));
        rule(app, ui, &mut sliders, &mut stop, "cpsWarn", num("cpsWarn", 20.0), 0.0..=60.0, 0.1, " cps", false);
    });
    for p in sliders {
        actions.push(("captions.setRules".into(), with(p)));
    }
    // ---- Names and terms (E3: the same field as the popover's)
    let saved: Vec<String> = info["vocabulary"].as_array().map(|a| a.iter().filter_map(Value::as_str).map(str::to_string).collect()).unwrap_or_default();
    let mut text = match &st.vocab {
        Some((c, s)) if *c == cid => s.clone(),
        _ => saved.join("\n"),
    };
    ui.label(dim(tr("Names and terms")));
    let r = ui.add(
        egui::TextEdit::multiline(&mut text)
            .desired_rows(2)
            .desired_width(ui.available_width().min(360.0))
            .hint_text(tr("Names and terms, one per line or separated by commas")),
    );
    app.auto.add("captions.settings.vocabulary", r.rect, "Names and terms");
    // Kept as typed while it has the keyboard; saved when it loses it.
    if r.lost_focus() {
        let words = super::popover::parse_words(&text);
        if words != saved {
            actions.push(("captions.vocabulary".into(), json!({"comp": cid, "words": words})));
        }
        st.vocab = None;
    } else {
        st.vocab = r.has_focus().then(|| (cid, text.clone()));
    }
    // ---- recognition, files, the track
    // Fast / Accurate, remembered with the popover's choices.
    let mut quality = app.session.prefs.captions.quality.clone();
    ui.horizontal_wrapped(|ui| {
        ui.label(dim(tr("Recognition")));
        if super::popover::quality_chips(app, ui, "captions.settings.quality", &mut quality) {
            actions.push(("prefs.set".into(), quality_pref(&app.session.prefs.captions, &quality)));
        }
    });
    ui.horizontal_wrapped(|ui| {
        let b = ui.button(tr("Auto Captions…"));
        app.auto.add("captions.panel.generate", b.rect, "Auto Captions…");
        if b.clicked() {
            let target = super::target_from(app, &json!({}));
            super::popover::open(ctx, Some(b.rect), target);
        }
        // A translating track has none of the recognition buttons (Recognise
        // again, Find Speakers, Transcribe N s more refuse it: they belong to its source track);
        // its Translate to English… stays, disabled with "this track is already a translation".
        let translation = tr_["task"].as_str() == Some("translate");
        if !translation {
            let b = ui.button(tr("Recognise again")).on_hover_text(tr("Recognise the speech of this track's clips again (with the names and terms above)"));
            app.auto.add("captions.settings.again", b.rect, "Recognise again");
            if b.clicked() {
                actions.push(("captions.generate".into(), again_params(cid, tr_, &quality)));
            }
            // Tell the voices apart (a background job with the panel's progress row).
            let speakers = tr_["speakers"].as_array().map_or(0, Vec::len);
            let finding = app.session.jobs().iter().any(|j| j.kind == "captions" && j.running && j.label.starts_with("Find Speakers"));
            let b = ui.add_enabled(!finding, egui::Button::new(tr("Find Speakers"))).on_hover_text(tr(
                "Tell the voices in this track apart (up to 8): the transcript and the captions then know who is talking. Needs the Speaker finder add-on.",
            ));
            app.auto.add("captions.settings.findSpeakers", b.rect, "Find Speakers");
            if b.clicked() {
                actions.push(("captions.findSpeakers".into(), with(json!({"wait": false}))));
            }
            crate::panels::addons::mini(app, ui, "speakers", "captions.settings");
            if speakers > 0 {
                ui.label(dim(&tr_args("{} speakers", &[&speakers.to_string()])));
            }
        }
        // A second track with the English words, disabled with the reason.
        let blocked = tr_["translateBlocked"].as_str();
        let b = ui.add_enabled(blocked.is_none(), egui::Button::new(tr("Translate to English…"))).on_hover_text(tr(super::TRANSLATE_HINT));
        app.auto.add("captions.settings.translate", b.rect, "Translate to English…");
        if b.clicked() {
            translating = Some(tid);
        }
        crate::panels::addons::mini(app, ui, "translate", "captions.settings");
        if let Some(why) = blocked {
            ui.label(dim(tr(why)));
        }
        crate::panels::dub_ui::button(ui, app, "captions.settings.dub"); // Dub to English
        crate::panels::dub_ui::read_button(ui, app, "captions.settings.readAloud", Some(tid));
        let partial = tr_["untranscribed"].as_f64().unwrap_or(0.0);
        if partial > 0.5 && !translation {
            let b = ui.button(tr_args("Transcribe {} s more", &[&format!("{partial:.0}")]));
            app.auto.add("captions.settings.transcribeMore", b.rect, "Transcribe more");
            if b.clicked() {
                actions.push(("captions.generate".into(), transcribe_more_params(cid, tr_, &quality)));
            }
        }
    });
    // ---- Speakers (how the captions show who talks (Find Speakers is in the row above).
    if tr_["speakers"].as_array().is_some_and(|s| !s.is_empty()) {
        let opts = &tr_["speakerOpts"];
        let label = opts["label"].as_str().unwrap_or("off");
        ui.horizontal_wrapped(|ui| {
            ui.label(dim(tr("Names")));
            for (id, name) in SPEAKER_LABELS {
                let r = ui.selectable_label(label == id, tr(name)).on_hover_text(tr("Show the speaker's name before the first caption of each turn"));
                app.auto.add(&format!("captions.settings.speakers.label.{id}"), r.rect, name);
                if r.clicked() && label != id {
                    actions.push(("captions.setSpeakerOptions".into(), with(json!({"label": id}))));
                }
            }
        });
        let mut brk = opts["breakOnChange"].as_bool().unwrap_or(true);
        let r = ui.checkbox(&mut brk, tr("New caption when the speaker changes"));
        app.auto.add("captions.settings.speakers.break", r.rect, "New caption when the speaker changes");
        if r.changed() {
            actions.push(("captions.setSpeakerOptions".into(), with(json!({"breakOnChange": brk}))));
        }
        let mut dashes = opts["dashes"].as_bool().unwrap_or(false);
        let r = ui
            .add_enabled(!brk, egui::Checkbox::new(&mut dashes, tr("Dash before each speaker's line")))
            .on_hover_text(tr("When two speakers share a Long caption: a line each, starting with a dash. Needs the new caption option above off."));
        app.auto.add("captions.settings.speakers.dashes", r.rect, "Dash before each speaker's line");
        if r.changed() {
            actions.push(("captions.setSpeakerOptions".into(), with(json!({"dashes": dashes}))));
        }
    }
    ui.horizontal_wrapped(|ui| {
        for (i, (id, label)) in FORMATS.iter().enumerate() {
            let r = ui.selectable_label(st.format == i, super::label(label));
            app.auto.add(&format!("captions.settings.format.{id}"), r.rect, label);
            if r.clicked() {
                st.format = i;
            }
        }
        let ext = FORMATS.get(st.format).map_or("srt", |f| f.0);
        let b = ui.button(tr("Export…"));
        app.auto.add("captions.settings.export", b.rect, "Export");
        if b.clicked()
            && let Some(path) = app.hooks.pick_save_file.as_ref().and_then(|f| f(&file_name(comp_name, ext), ext))
            && let Some(v) = run(app, ctx, "captions.export", with(json!({"path": path, "format": ext})))
        {
            app.ui.status = tr_args("Exported {} captions to {}", &[&v["captions"], &v["path"].as_str().unwrap_or("")]);
        }
        // force-align each cue to the audio under it.
        let r = ui
            .checkbox(&mut st.align, tr("Align to the audio"))
            .on_hover_text(tr("Places the words of an imported file by the speech under each cue; cues that can't be aligned keep an even spread"));
        app.auto.add("captions.settings.importAlign", r.rect, "Align to the audio");
        let b = ui.button(tr("Import…"));
        app.auto.add("captions.settings.import", b.rect, "Import");
        if b.clicked()
            && let Some(path) = app.hooks.pick_files.as_ref().and_then(|f| f(&["srt", "vtt"]).into_iter().next())
        {
            actions.push(("captions.import".into(), json!({"comp": cid, "path": path, "align": st.align})));
        }
    });
    ui.horizontal_wrapped(|ui| {
        let hidden = tr_["hidden"].as_u64().unwrap_or(0);
        if hidden > 0 {
            let b = ui.button(tr_args("Restore {} hidden", &[&hidden.to_string()]));
            app.auto.add("captions.settings.restoreHidden", b.rect, "Restore hidden");
            if b.clicked() {
                actions.push(("captions.restoreHidden".into(), base.clone()));
            }
        }
        let b = ui.button(tr("Clear")).on_hover_text(tr("Remove this caption track and its captions"));
        app.auto.add("captions.settings.clear", b.rect, "Clear");
        if b.clicked() {
            actions.push(("captions.clear".into(), base.clone()));
        }
        let blocks = tr_["blocks"].as_array().map_or(&[][..], Vec::as_slice);
        let fast = blocks.iter().filter(|x| x["fast"] == true).count();
        let mut s = tr_args("{} captions", &[&blocks.len().to_string()]);
        if fast > 0 {
            s.push_str(" · ");
            s.push_str(&tr_args("{} read too fast", &[&fast.to_string()]));
        }
        ui.label(dim(&s));
    });
    // Titles standing on the captions, looked for once per change of the project (not while
    // something is being dragged).
    let key = (cid, app.session.revision);
    let id = egui::Id::unique("captions-title-clashes");
    let kept = ctx.data(|d| d.get_temp::<((u64, u64), usize)>(id));
    let clashes = match kept {
        Some((k, n)) if k == key || ctx.input(|i| i.pointer.any_down()) => n,
        _ => {
            let r = app.session.execute("captions.titleClashes", json!({"comp": cid})).ok();
            let n = r.and_then(|v| v["clashes"].as_array().map(Vec::len)).unwrap_or(0);
            ctx.data_mut(|d| d.insert_temp(id, (key, n)));
            n
        }
    };
    if clashes > 0 {
        ui.horizontal_wrapped(|ui| {
            ui.label(egui::RichText::new(tr_args("{} titles cover the captions", &[&clashes.to_string()])).color(ui.visuals().warn_fg_color));
            let b = ui.button(tr("Move titles clear")).on_hover_text(tr("Move each title that covers a caption just above or below it"));
            app.auto.add("captions.settings.clearTitles", b.rect, "Move titles clear");
            if b.clicked() {
                actions.push(("captions.clearTitles".into(), json!({"comp": cid})));
            }
        });
    }
    ctx.data_mut(|d| d.insert_temp(state_id(), st));
    for (cmd, p) in actions {
        run(app, ctx, &cmd, p);
    }
    if let Some(track) = translating {
        super::translate(app, ctx, cid, track);
    }
    if stop {
        app.session.history.merge_key = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// "Transcribe N s more" continues the track shown; Recognise again
    /// recognises it afresh.
    #[test]
    fn transcribe_more_and_again_name_the_track_shown() {
        let p = transcribe_more_params(4, &json!({"id": 9, "mode": "short"}), "");
        assert_eq!(p, json!({"comp": 4, "scope": "all", "mode": "short", "track": 9, "wait": false}));
        // At the quality chosen in the tab (it was always the default).
        assert_eq!(transcribe_more_params(4, &json!({"id": 9, "mode": "short"}), "fast")["quality"], "fast");
        let p = again_params(4, &json!({"id": 9, "mode": "single"}), "");
        assert_eq!((p["again"].as_bool(), p["track"].as_u64(), p["mode"].as_str()), (Some(true), Some(9), Some("single")));
        assert!(p.get("quality").is_none());
        // The quality chosen in the tab.
        assert_eq!(again_params(4, &json!({"id": 9}), "accurate")["quality"], "accurate");
    }

    /// The tab's quality is saved with the other remembered choices, which stay.
    #[test]
    fn the_quality_is_remembered_with_the_other_choices() {
        let mut s = effectcraft_engine::Session::default();
        s.prefs.captions.language = "ja".into();
        s.prefs.captions.verbatim = true;
        let p = quality_pref(&s.prefs.captions, "fast");
        s.execute("prefs.set", p).unwrap();
        let c = &s.prefs.captions;
        assert_eq!((c.quality.as_str(), c.language.as_str(), c.verbatim), ("fast", "ja", true));
    }

    /// The Transcript tab's Speakers strip is for recognised tracks, not translations.
    #[test]
    fn the_speakers_strip_skips_a_translation() {
        assert!(strip_shown(&json!({"id": 1, "task": "transcribe"})));
        assert!(strip_shown(&json!({"id": 1})));
        assert!(!strip_shown(&json!({"id": 2, "task": "translate"})));
    }

    #[test]
    fn the_export_file_takes_the_formats_extension() {
        assert_eq!(file_name("Cut 2: A/B?", "vtt"), "Cut 2_ A_B_.vtt");
        assert_eq!(file_name("", "txt"), "captions.txt");
    }
}
