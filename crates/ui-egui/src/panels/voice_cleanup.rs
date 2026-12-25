//! Hollistic: Clean Up Voice… (Layer ▸ Audio, Edit ▸ Clean Up, the Edit timeline's clip menu):
//! a floating dialog of checkboxes over `audio.cleanUpVoice`.
//!
//! Opening it measures the clips (`audio.cleanUpVoice.analyze`: their level envelope and their
//! loudness as they play now). Every change asks `audio.cleanUpVoice.preview` for the live numbers
//! (the noise floor, the suggested silence level, how many pauses and how much time the silence
//! step removes, shaded red on the Edit timeline like Remove Silence's). Clean Up runs the
//! command in the background with a progress bar and Cancel; afterwards "Hear the original"
//! (`audio.cleanUpVoice.compare`) switches the added effects off and on while it plays. The ticks
//! are remembered between sessions.
//!
//! Automation ids: `dialog.cleanUpVoice.<id>` (`recommended`, `studio`, `loudness`, `target.<n>`,
//! `targetValue`, `noise`, `noise.learn`, `noise.ai`, `strength`, `useSelection`, `findQuiet`,
//! `silence`, `threshold`, `thresholdAuto`, `minSilence`, `keep`, `rolloff`, `rolloffHz`, `bass`,
//! `bassDb`, `treble`, `trebleDb`, `status`, `ok`, `cancel`, `stop`, `original`, `play`, `close`).

use egui::{Color32, vec2};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::EffectcraftApp;

const CMD: &str = "audio.cleanUpVoice";

/// The ticks and amounts (remembered between sessions).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Ticks {
    pub loudness: bool,
    pub target: f64,
    pub noise: bool,
    pub ai: bool,
    pub strength: f64,
    pub silence: bool,
    /// `None`: chosen from the noise floor.
    pub threshold: Option<f64>,
    pub min_silence: f64,
    pub keep: f64,
    pub rolloff: bool,
    pub rolloff_hz: f64,
    pub bass: bool,
    pub bass_db: f64,
    pub treble: bool,
    pub treble_db: f64,
}

impl Ticks {
    /// The tester's whole recipe.
    pub fn recommended() -> Ticks {
        Ticks {
            loudness: true,
            target: -14.0,
            noise: true,
            ai: false,
            strength: 50.0,
            silence: true,
            threshold: None,
            min_silence: 0.6,
            keep: 0.3,
            rolloff: true,
            rolloff_hz: 80.0,
            bass: true,
            bass_db: 3.0,
            treble: true,
            treble_db: 3.0,
        }
    }

    /// "Studio voice": the three EQ boxes at their tasteful defaults.
    fn studio(&mut self) {
        let r = Ticks::recommended();
        (self.rolloff, self.rolloff_hz, self.bass, self.bass_db, self.treble, self.treble_db) = (true, r.rolloff_hz, true, r.bass_db, true, r.treble_db);
    }

    fn any(&self) -> bool {
        self.loudness || self.noise || self.silence || self.rolloff || self.bass || self.treble
    }
}

/// The open dialog.
#[derive(Clone, Debug)]
struct Dlg {
    comp: u64,
    layers: Vec<u64>,
    t: Ticks,
    /// The user's noise sample (comp seconds).
    sample: Option<(f64, f64)>,
    asked: Option<Value>,
    preview: Option<Value>,
    /// The running clean-up job (`task:<n>`).
    job: Option<String>,
    /// The result shown after it finished, or why it didn't.
    result: Option<Result<Value, String>>,
    /// "Hear the original" is on.
    original: bool,
    /// The last result before this run started (a new one means it finished).
    prev_last: Option<(u64, Value)>,
    /// The before/after preview being rendered (`task:<n>`).
    snip_job: Option<String>,
    /// The parameters the rendered preview was made with (a change makes it stale).
    snip_key: Option<Value>,
    /// The preview plays the original.
    snip_original: bool,
    /// Why the preview couldn't be made.
    snip_error: Option<String>,
    /// The preview's report before this one was asked for (a new one means it is ready).
    snip_prev: Value,
}

// ---------------------------------------------------------------- the preview's sound

/// The preview playing now: which buffer, where it started (seconds into the snippet) and when.
struct Playing {
    player: crate::player::Player,
    original: bool,
    from: f64,
    at: std::time::Instant,
    len: f64,
}

thread_local! {
    static PLAYING: std::cell::RefCell<Option<Playing>> = const { std::cell::RefCell::new(None) };
}

fn stop_preview() {
    PLAYING.with(|p| p.borrow_mut().take());
}

/// Seconds into the snippet the preview is at, while it plays.
fn preview_pos() -> Option<(f64, bool)> {
    PLAYING.with(|p| {
        let mut b = p.borrow_mut();
        let pl = b.as_mut()?;
        pl.player.pump();
        let pos = pl.from + pl.at.elapsed().as_secs_f64();
        if pl.player.finished() || pos >= pl.len {
            *b = None;
            return None;
        }
        Some((pos, pl.original))
    })
}

/// Play the rendered snippet (`original`: as it is now) from `from` seconds into it.
fn play_preview(app: &EffectcraftApp, original: bool, from: f64) -> Result<(), String> {
    stop_preview();
    let snip = effectcraft_engine::commands::voice_cleanup::snippet(&app.session).ok_or("no preview yet")?;
    let samples = if original { &snip.original } else { &snip.processed };
    let len = samples.len() as f64 / f64::from(snip.rate.max(1));
    let skip = ((from.clamp(0.0, len)) * f64::from(snip.rate)) as usize;
    let part = samples.get(skip..).unwrap_or(&[]);
    if part.is_empty() {
        return Ok(());
    }
    let out = crate::audio::AudioOutput::from_prefs(&app.session.prefs);
    let dev = app.hooks.audio_device.as_ref().and_then(|f| f(&out)).ok_or("no sound output (check Settings ▸ Audio)")?;
    let player = crate::player::Player::start(dev, part, snip.rate)?;
    PLAYING.with(|p| *p.borrow_mut() = Some(Playing { player, original, from: from.clamp(0.0, len), at: std::time::Instant::now(), len }));
    Ok(())
}

fn state_id() -> egui::Id {
    egui::Id::unique("hollistic-clean-up-voice")
}

fn ticks_id() -> egui::Id {
    egui::Id::unique("hollistic-clean-up-voice-ticks")
}

/// Open the dialog on the selected clips (the engine keeps those with sound and, in a sequence,
/// adds their linked parts).
pub fn open(app: &mut EffectcraftApp, ctx: &egui::Context) -> Result<(), String> {
    let cid = app.session.active_comp_id().ok_or("open a composition first")?;
    let mut layers: Vec<u64> = app.session.state.selected_layers.iter().map(|l| l.0).collect();
    if layers.is_empty() {
        // Nothing selected (the toolbar button): every clip with sound in the sequence.
        let comp = app.session.project.comp(cid).ok_or("open a composition first")?;
        layers = comp.layers.iter().filter(|l| effectcraft_engine::render::audio::audible(&app.session.project, l)).map(|l| l.id.0).collect();
    }
    if layers.is_empty() {
        return Err("Clean Up Voice works on clips with sound: there are none here yet (record or import one first)".into());
    }
    let t = ctx.data_mut(|d| d.get_persisted::<Ticks>(ticks_id())).unwrap_or_else(Ticks::recommended);
    app.session.execute("audio.cleanUpVoice.analyze", json!({"comp": cid.0, "layers": layers})).map_err(|e| e.to_string())?;
    let d = Dlg {
        comp: cid.0,
        layers,
        t,
        sample: None,
        asked: None,
        preview: None,
        job: None,
        result: None,
        original: false,
        prev_last: None,
        snip_job: None,
        snip_key: None,
        snip_original: false,
        snip_error: None,
        snip_prev: Value::Null,
    };
    stop_preview();
    ctx.data_mut(|m| m.insert_temp(state_id(), d));
    Ok(())
}

/// The command's parameters for the dialog's ticks.
fn params(d: &Dlg) -> Value {
    let t = &d.t;
    let mut p = json!({
        "comp": d.comp,
        "layers": d.layers,
        "loudness": t.loudness,
        "target": t.target,
        "noise": if !t.noise { "off" } else if t.ai { "ai" } else { "learn" },
        "strength": t.strength,
        "silence": t.silence,
        "minSilence": t.min_silence,
        "keep": t.keep,
        "rolloff": t.rolloff,
        "rolloffHz": t.rolloff_hz,
        "bass": t.bass,
        "bassDb": t.bass_db,
        "treble": t.treble,
        "trebleDb": t.treble_db,
    });
    if let Some(th) = t.threshold {
        p["threshold"] = json!(th);
    }
    if let Some((a, b)) = d.sample {
        p["noiseStart"] = json!(a);
        p["noiseEnd"] = json!(b);
    }
    p
}

fn clock(secs: f64) -> String {
    let s = secs.max(0.0);
    format!("{}:{:04.1}", (s / 60.0).floor() as u64, s % 60.0)
}

/// The red spans the Edit timeline shades for comp `comp` while the dialog is open (what the
/// silence step would cut).
pub fn preview_ranges(ctx: &egui::Context, comp: u64) -> Vec<(f64, f64)> {
    let Some(d) = ctx.data(|m| m.get_temp::<Dlg>(state_id())) else { return vec![] };
    if d.comp != comp || !d.t.silence || d.job.is_some() || d.result.is_some() {
        return vec![];
    }
    d.preview
        .as_ref()
        .and_then(|p| p["ranges"].as_array())
        .map(|a| a.iter().filter_map(|r| Some((r.get(0)?.as_f64()?, r.get(1)?.as_f64()?))).collect())
        .unwrap_or_default()
}

/// A short explanation under a checkbox.
fn hint(ui: &mut egui::Ui, t: &crate::theme::Tokens, text: &str) {
    ui.indent(text, |ui| {
        ui.label(egui::RichText::new(text).small().color(t.text_dim));
    });
}

/// Every frame: draw the dialog while it is open.
pub fn frame(app: &mut EffectcraftApp, ctx: &egui::Context) {
    let Some(mut d) = ctx.data(|m| m.get_temp::<Dlg>(state_id())) else { return };
    if app.session.project.comp(effectcraft_engine::project::ItemId(d.comp)).is_none() {
        // (its sound device goes with it)
        stop_preview();
        ctx.data_mut(|m| m.remove::<Dlg>(state_id()));
        return;
    }
    // The running job: finished when it left the job list.
    let running = d.job.as_ref().and_then(|id| app.session.jobs().into_iter().find(|j| &j.id == id && j.running));
    if d.job.is_some() && running.is_none() {
        d.job = None;
        let last = effectcraft_engine::commands::voice_cleanup::last(&app.session, d.comp);
        d.result = Some(match last {
            Some((rev, v)) if v.is_object() && d.prev_last.as_ref() != Some(&(rev, v.clone())) => {
                // The clips are the pieces it left now.
                let ids: Vec<u64> = v["layers"].as_array().into_iter().flatten().filter_map(Value::as_u64).collect();
                if !ids.is_empty() {
                    d.layers = ids;
                }
                Ok(v)
            }
            _ => Err("Clean Up Voice didn't finish (canceled, or see the Progress panel for why).".into()),
        });
        d.preview = None;
    }
    if d.job.is_some() {
        ctx.request_repaint_after(std::time::Duration::from_millis(200));
    }
    // The before/after preview: plays when its job is done.
    if let Some(id) = d.snip_job.clone() {
        if app.session.jobs().into_iter().any(|j| j.id == id && j.running) {
            ctx.request_repaint_after(std::time::Duration::from_millis(150));
        } else {
            d.snip_job = None;
            let fresh = effectcraft_engine::commands::voice_cleanup::snippet(&app.session).is_some_and(|s| s.report != d.snip_prev);
            match fresh.then(|| play_preview(app, d.snip_original, 0.0)) {
                Some(Ok(())) => d.snip_error = None,
                Some(Err(e)) => d.snip_error = Some(e),
                None => {
                    d.snip_key = None;
                    d.snip_error = Some("The preview couldn't be made (see the Progress panel for why).".into());
                }
            }
        }
    }
    if preview_pos().is_some() {
        ctx.request_repaint_after(std::time::Duration::from_millis(100));
    }
    // The live numbers, when a setting changed and while the audio is being measured.
    // An AI add-on installed or removed: ask the preview again (the AI option follows it).
    let generation = crate::panels::addons::generation(ctx);
    let key = egui::Id::unique("clean-up-voice-generation");
    let seen = ctx.data_mut(|m| m.get_temp::<u64>(key));
    ctx.data_mut(|m| m.insert_temp(key, generation));
    if seen.is_some_and(|g| g != generation) {
        d.asked = None;
    }
    if d.job.is_none() && d.result.is_none() {
        let p = params(&d);
        // Only while the measuring job runs: one that failed or was canceled brings nothing more.
        let measuring = d.preview.as_ref().is_none_or(|v| v["measuring"] == true);
        if d.asked.as_ref().map(|a| a.get("p")) != Some(Some(&p)) || measuring {
            match app.session.execute("audio.cleanUpVoice.preview", p.clone()) {
                Ok(v) => {
                    d.preview = Some(v);
                    d.asked = Some(json!({"p": p}));
                }
                Err(e) => app.ui.status = e.to_string(),
            }
            if measuring {
                ctx.request_repaint_after(std::time::Duration::from_millis(250));
            }
        }
    }
    let t = app.tokens;
    let mut regs: Vec<(String, egui::Rect, String)> = vec![];
    let mut reg = |id: &str, r: &egui::Response, label: &str| regs.push((format!("dialog.cleanUpVoice.{id}"), r.rect, label.to_string()));
    let (mut start, mut cancel, mut stop, mut close, mut play) = (false, false, false, false, false);
    let mut compare: Option<bool> = None;
    let (mut preview_go, mut preview_stop, mut preview_flip) = (false, false, false);
    // Enter runs Clean Up while no text field (here or elsewhere) has the keyboard.
    let ok_key = d.job.is_none() && d.result.is_none() && ctx.memory(|m| m.focused().is_none()) && ctx.input(|i| i.key_pressed(egui::Key::Enter));
    let mut open = true;
    let pv = d.preview.clone().unwrap_or(Value::Null);
    egui::Window::new("Clean Up Voice")
        .id(egui::Id::unique("hollistic-clean-up-voice-window"))
        .open(&mut open)
        .collapsible(false)
        .resizable(false)
        .default_width(420.0)
        .pivot(egui::Align2::RIGHT_TOP)
        .default_pos(ctx.content_rect().right_top() + vec2(-24.0, 64.0))
        .show(ctx, |ui| {
            // ------------------------------------------------ after it ran
            if let Some(res) = &d.result {
                match res {
                    Ok(v) => {
                        let r = ui.label(egui::RichText::new(v["toast"].as_str().unwrap_or("Done")).strong());
                        reg("status", &r, v["toast"].as_str().unwrap_or("Done"));
                        if let Some(after) = v["loudness"]["after"].as_f64() {
                            let before = v["before"]["integrated"].as_f64().or_else(|| v["loudness"]["measured"].as_f64());
                            let text = match before {
                                Some(b) => format!(
                                    "Loudness: {b:.1} → {after:.1} LUFS (peaks held under {:.1} dBTP)",
                                    v["loudness"]["ceiling"].as_f64().unwrap_or(-1.0)
                                ),
                                None => format!("Loudness: {after:.1} LUFS"),
                            };
                            ui.label(text);
                        }
                        for n in v["notes"].as_array().into_iter().flatten().filter_map(Value::as_str) {
                            ui.label(egui::RichText::new(format!("Note: {n}")).small().color(t.text_dim));
                        }
                        ui.add_space(6.0);
                        let mut orig = d.original;
                        let r = ui.checkbox(&mut orig, "Hear the original (switches the clean-up effects off while you listen)");
                        reg("original", &r, "Hear the original");
                        if r.changed() {
                            compare = Some(orig);
                        }
                        ui.label(
                            egui::RichText::new(
                                "Everything is undone with one Undo. The effects are on the clips (Effect Controls) and can be changed or switched off.",
                            )
                            .small()
                            .color(t.text_dim),
                        );
                    }
                    Err(e) => {
                        let r = ui.label(egui::RichText::new(e).color(Color32::from_rgb(230, 120, 90)));
                        reg("status", &r, e);
                    }
                }
                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    let b = ui.add(egui::Button::new("Play").min_size(vec2(80.0, 26.0)));
                    reg("play", &b, "Play");
                    play = b.clicked();
                    let c = ui.add(egui::Button::new(egui::RichText::new("Close").strong()).fill(t.accent).min_size(vec2(96.0, 26.0)));
                    reg("close", &c, "Close");
                    close = c.clicked();
                });
                return;
            }
            // ------------------------------------------------ while it runs
            if let Some(job) = &running {
                let msg = if job.message.is_empty() { "Cleaning up the voice…".to_string() } else { format!("{}…", job.message) };
                ui.label(&msg);
                ui.add(egui::ProgressBar::new(job.fraction.unwrap_or(0.0) as f32).show_percentage());
                let b = ui.add(egui::Button::new("Cancel").min_size(vec2(80.0, 26.0)));
                reg("stop", &b, "Cancel");
                // On the press, not the release: when a stage's message changed the window's
                // size between the two, the button had moved from under the pointer and the
                // click was lost (the job ran on).
                stop = b.clicked() || b.is_pointer_button_down_on();
                return;
            }
            // ------------------------------------------------ the settings
            let n = pv["clips"].as_u64().unwrap_or(d.layers.len() as u64);
            ui.label(egui::RichText::new(format!("{n} clip{} with sound. Tick what to fix:", if n == 1 { "" } else { "s" })).color(t.text_dim));
            ui.horizontal(|ui| {
                let r = ui.button("Recommended");
                reg("recommended", &r, "Recommended");
                if r.clicked() {
                    d.t = Ticks::recommended();
                    d.sample = None;
                }
                r.on_hover_text("Ticks the whole routine: loudness, noise, silences and the studio voice EQ.");
            });
            ui.separator();
            // The options scroll on a short screen; the buttons stay in view.
            let room = (ctx.content_rect().height() - 260.0).max(160.0);
            egui::ScrollArea::vertical().max_height(room).auto_shrink([false, true]).show(ui, |ui| {
                // 1. Loudness.
                let r = ui.checkbox(&mut d.t.loudness, egui::RichText::new("Match YouTube loudness").strong());
                reg("loudness", &r, "Match YouTube loudness");
                hint(ui, &t, "Makes the voice as loud as most YouTube videos, without clipping.");
                if d.t.loudness {
                    ui.indent("loud", |ui| {
                        ui.horizontal_wrapped(|ui| {
                            for (i, (v, name)) in [(-14.0, "YouTube"), (-16.0, "Podcast"), (-23.0, "Broadcast")].iter().enumerate() {
                                let text = format!("{name} ({v:.0} LUFS)");
                                let r = ui.selectable_label((d.t.target - v).abs() < 1e-9, &text);
                                reg(&format!("target.{i}"), &r, &text);
                                if r.clicked() {
                                    d.t.target = *v;
                                }
                            }
                            let r = ui.add(egui::DragValue::new(&mut d.t.target).range(-40.0..=-5.0).speed(0.1).max_decimals(1).suffix(" LUFS"));
                            reg("targetValue", &r, "Target");
                        });
                        let now = match pv["before"]["value"]["integrated"].as_f64() {
                            Some(x) => match d.t.target - x {
                                g if g > 1.0 => format!("Now: {x:.1} LUFS, {g:.0} dB quieter than the target"),
                                g if g < -1.0 => format!("Now: {x:.1} LUFS, {:.0} dB louder than the target", -g),
                                _ => format!("Now: {x:.1} LUFS, already about right"),
                            },
                            None if pv["before"].is_null() && pv["measuring"] == false => "Now: not measured".to_string(),
                            None if pv["before"].is_null() => "Now: measuring…".to_string(),
                            None => "Now: too quiet to measure".to_string(),
                        };
                        ui.label(egui::RichText::new(now).small());
                    });
                }
                ui.add_space(4.0);
                // 2. Noise.
                let r = ui.checkbox(&mut d.t.noise, egui::RichText::new("Reduce background noise").strong());
                reg("noise", &r, "Reduce background noise");
                hint(ui, &t, "Turns down hiss, hum and room noise between and under the words.");
                if d.t.noise {
                    ui.indent("noise", |ui| {
                        let r = ui.radio(!d.t.ai, "Learn the noise from a quiet part");
                        reg("noise.learn", &r, "Learn the noise from a quiet part");
                        if r.clicked() {
                            d.t.ai = false;
                        }
                        let ai_ok = pv["ai"] != false;
                        let r = ui.add_enabled(ai_ok, egui::RadioButton::new(d.t.ai, "AI voice isolation"));
                        reg("noise.ai", &r, "AI voice isolation");
                        if r.clicked() {
                            d.t.ai = true;
                        }
                        if !ai_ok {
                            d.t.ai = false;
                            // The Voice isolation add-on's download (with the AI libraries when missing).
                            if crate::panels::addons::feature(app, ui, "voice-isolation", "dialog.cleanUpVoice") {
                                ui.label(egui::RichText::new("AI voice isolation needs the Voice Isolation add-on.").small().color(t.text_dim));
                            }
                        }
                        let r = ui.add(egui::Slider::new(&mut d.t.strength, 0.0..=100.0).suffix(" %").text("Strength"));
                        reg("strength", &r, "Strength");
                        if !d.t.ai {
                            let sample = match (d.sample, pv["noiseSample"].as_array()) {
                                (Some((a, b)), _) => format!("Noise sample: {} – {} (your selection)", clock(a), clock(b)),
                                (None, Some(s)) => format!(
                                    "Noise sample: {} – {} (the quietest part)",
                                    clock(s.first().and_then(Value::as_f64).unwrap_or(0.0)),
                                    clock(s.get(1).and_then(Value::as_f64).unwrap_or(0.0))
                                ),
                                _ => "Noise sample: the quietest half second (found when it runs)".to_string(),
                            };
                            ui.label(egui::RichText::new(sample).small());
                            // The work area as the sample, when it is a short stretch inside the clips.
                            let wa = pv["workArea"].as_array().and_then(|a| Some((a.first()?.as_f64()?, a.get(1)?.as_f64()?)));
                            let span = pv["span"].as_array().and_then(|a| Some((a.first()?.as_f64()?, a.get(1)?.as_f64()?)));
                            let usable = match (wa, span) {
                                (Some((a, b)), Some((x, y))) => b - a >= 0.2 && a < y && b > x && (b - a) < (y - x) * 0.9,
                                _ => false,
                            };
                            ui.horizontal(|ui| {
                                let r = ui.add_enabled(usable, egui::Button::new("Use my selection as the noise sample"));
                                reg("useSelection", &r, "Use my selection as the noise sample");
                                let r = r.on_disabled_hover_text("Set the work area (B and N) around a stretch where nobody talks.");
                                if r.clicked() {
                                    d.sample = wa;
                                }
                                if d.sample.is_some() {
                                    let r = ui.button("Find a quiet part for me");
                                    reg("findQuiet", &r, "Find a quiet part for me");
                                    if r.clicked() {
                                        d.sample = None;
                                    }
                                }
                            });
                        }
                    });
                }
                ui.add_space(4.0);
                // 3. Silences.
                let files = pv["files"] != false;
                let r = ui.add_enabled(files, egui::Checkbox::new(&mut d.t.silence, egui::RichText::new("Remove silences").strong()));
                reg("silence", &r, "Remove silences");
                hint(ui, &t, "Shortens long pauses. Picture and sound are cut together; the cuts stay editable.");
                if d.t.silence && files {
                    ui.indent("silence", |ui| {
                        let suggested = pv["suggested"].as_f64().unwrap_or(-45.0);
                        let mut th = d.t.threshold.unwrap_or(suggested);
                        ui.horizontal(|ui| {
                            let r = ui.add(egui::Slider::new(&mut th, -70.0..=-20.0).suffix(" dB").step_by(1.0).text("Counts as silence below"));
                            reg("threshold", &r, "Counts as silence below");
                            if r.changed() {
                                d.t.threshold = Some(th);
                            }
                            let mut auto = d.t.threshold.is_none();
                            let r = ui.checkbox(&mut auto, "Auto");
                            reg("thresholdAuto", &r, "Auto");
                            if r.changed() {
                                d.t.threshold = if auto { None } else { Some(th) };
                            }
                        });
                        if let Some(f) = pv["floor"].as_f64() {
                            ui.label(
                                egui::RichText::new(format!("Background noise sits at {f:.0} dB; Auto puts the line a little above it."))
                                    .small()
                                    .color(t.text_dim),
                            );
                        }
                        let r = ui.add(egui::Slider::new(&mut d.t.min_silence, 0.2..=3.0).suffix(" s").step_by(0.05).text("Pauses longer than"));
                        reg("minSilence", &r, "Pauses longer than");
                        let r = ui.add(egui::Slider::new(&mut d.t.keep, 0.0..=1.0).suffix(" s").step_by(0.05).text("Leave this much of each pause"));
                        reg("keep", &r, "Leave this much of each pause");
                        d.t.min_silence = d.t.min_silence.max(d.t.keep + 0.05);
                        let text = if pv["analysed"] != true {
                            if pv["measuring"] == false { "The pauses weren't measured: open this window again to retry." } else { "Measuring the pauses…" }
                                .to_string()
                        } else {
                            let cuts = pv["cuts"].as_u64().unwrap_or(0);
                            if cuts == 0 {
                                "No pause is long and quiet enough at this level.".to_string()
                            } else {
                                format!(
                                    "Shortens {cuts} pause{}, removing {} of {} (shaded red on the timeline).",
                                    if cuts == 1 { "" } else { "s" },
                                    clock(pv["removed"].as_f64().unwrap_or(0.0)),
                                    clock(pv["length"].as_f64().unwrap_or(0.0))
                                )
                            }
                        };
                        let r = ui.label(egui::RichText::new(&text).small());
                        reg("silencePreview", &r, &text);
                    });
                }
                ui.add_space(4.0);
                // 4. EQ.
                ui.horizontal(|ui| {
                    ui.label(egui::RichText::new("Voice EQ").strong());
                    let r = ui.button("Studio voice");
                    reg("studio", &r, "Studio voice");
                    if r.clicked() {
                        d.t.studio();
                    }
                    r.on_hover_text("Ticks the low roll-off, bass boost and treble boost at tasteful amounts.");
                });
                let mut eq_row =
                    |ui: &mut egui::Ui, on: &mut bool, id: &str, label: &str, why: &str, value: &mut f64, range: std::ops::RangeInclusive<f64>, unit: &str| {
                        ui.horizontal(|ui| {
                            let r = ui.checkbox(on, label);
                            reg(id, &r, label);
                            if *on {
                                let r = ui.add(egui::Slider::new(value, range).suffix(unit).step_by(1.0));
                                reg(&format!("{id}{}", if unit == " Hz" { "Hz" } else { "Db" }), &r, label);
                            }
                        });
                        hint(ui, &t, why);
                    };
                eq_row(
                    ui,
                    &mut d.t.rolloff,
                    "rolloff",
                    "Low roll-off (removes rumble)",
                    "Cuts the deep rumble under the voice: traffic, air conditioning, desk bumps.",
                    &mut d.t.rolloff_hz,
                    50.0..=150.0,
                    " Hz",
                );
                eq_row(ui, &mut d.t.bass, "bass", "Bass boost", "A fuller, warmer voice.", &mut d.t.bass_db, 1.0..=8.0, " dB");
                eq_row(ui, &mut d.t.treble, "treble", "Treble boost", "A clearer, crisper voice.", &mut d.t.treble_db, 1.0..=8.0, " dB");
            });
            ui.separator();
            // The before / after preview: a few seconds around the playhead, nothing changed.
            let pos = preview_pos();
            let stale = d.snip_key.as_ref() != Some(&params(&d));
            ui.horizontal(|ui| {
                if pos.is_some() {
                    let b = ui.add(egui::Button::new("■ Stop").min_size(vec2(96.0, 26.0)));
                    reg("previewStop", &b, "Stop");
                    preview_stop = b.clicked();
                } else {
                    let busy = d.snip_job.is_some();
                    let label = if busy { "Preparing…" } else { "▶ Preview" };
                    let b = ui
                        .add_enabled(!busy && d.t.any(), egui::Button::new(label).min_size(vec2(96.0, 26.0)))
                        .on_hover_text("Hear 6 seconds around the playhead cleaned up, without changing anything yet");
                    reg("preview", &b, "Preview");
                    preview_go = b.clicked();
                }
                let r = ui.checkbox(&mut d.snip_original, "Hear the original");
                reg("previewOriginal", &r, "Hear the original");
                preview_flip = r.changed();
            });
            let line = match (pos, &d.snip_error, d.snip_job.is_some()) {
                (_, _, true) => "Preparing the preview…".to_string(),
                (Some((p, o)), _, _) => format!("Playing {:.1} s: {}", p, if o { "the original" } else { "cleaned up" }),
                (None, Some(e), _) => e.clone(),
                (None, None, _) if d.snip_key.is_some() && stale => "Settings changed: press Preview to hear them.".to_string(),
                _ => "Preview plays 6 seconds around the playhead (silences aren't cut in it).".to_string(),
            };
            let r = ui.label(egui::RichText::new(&line).small().color(t.text_dim));
            reg("previewStatus", &r, &line);
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                let b = ui.add_enabled(d.t.any(), egui::Button::new(egui::RichText::new("Clean Up").strong()).fill(t.accent).min_size(vec2(96.0, 26.0)));
                reg("ok", &b, "Clean Up");
                start = b.clicked() || (ok_key && d.t.any());
                let c = ui.add(egui::Button::new("Cancel").min_size(vec2(80.0, 26.0)));
                reg("cancel", &c, "Cancel");
                cancel = c.clicked();
            });
        });
    for (id, r, l) in regs {
        app.auto.add(&id, r, &l);
    }
    if stop && let Some(id) = d.job.clone() {
        let _ = app.session.execute("jobs.cancel", json!({"job": id}));
    }
    if preview_stop {
        stop_preview();
    }
    if preview_flip && let Some((pos, _)) = preview_pos() {
        // The other version from the same spot.
        if let Err(e) = play_preview(app, d.snip_original, pos) {
            d.snip_error = Some(e);
        }
    }
    if preview_go {
        let p = params(&d);
        let ready = d.snip_key.as_ref() == Some(&p) && effectcraft_engine::commands::voice_cleanup::snippet(&app.session).is_some();
        if ready {
            if let Err(e) = play_preview(app, d.snip_original, 0.0) {
                d.snip_error = Some(e);
            }
        } else {
            if app.playback.playing {
                let _ = crate::menus::invoke(app, ctx, "playback.toggle", json!({}));
            }
            d.snip_prev = effectcraft_engine::commands::voice_cleanup::snippet(&app.session).map(|s| s.report).unwrap_or(Value::Null);
            match app.session.execute("audio.cleanUpVoice.snippet", p.clone()) {
                Ok(v) => {
                    d.snip_job = v["job"].as_str().map(str::to_string);
                    d.snip_key = Some(p);
                    d.snip_error = None;
                }
                Err(e) => d.snip_error = Some(e.to_string()),
            }
        }
    }
    if let Some(orig) = compare {
        match app.session.execute("audio.cleanUpVoice.compare", json!({"comp": d.comp, "original": orig})) {
            Ok(_) => d.original = orig,
            Err(e) => app.ui.status = e.to_string(),
        }
    }
    if play {
        let at = d.result.as_ref().and_then(|r| r.as_ref().ok()).and_then(|v| {
            let comp = app.session.project.comp(effectcraft_engine::project::ItemId(d.comp))?;
            let ids: Vec<u64> = v["layers"].as_array()?.iter().filter_map(Value::as_u64).collect();
            comp.layers.iter().filter(|l| ids.contains(&l.id.0)).map(|l| l.in_point.seconds()).reduce(f64::min)
        });
        if let Some(at) = at {
            let _ = crate::menus::invoke(app, ctx, "time.set", json!({"time": at}));
        }
        if !app.playback.playing {
            let _ = crate::menus::invoke(app, ctx, "playback.toggle", json!({}));
        }
    }
    if start {
        stop_preview();
        ctx.data_mut(|m| m.insert_persisted(ticks_id(), d.t.clone()));
        d.prev_last = effectcraft_engine::commands::voice_cleanup::last(&app.session, d.comp);
        match crate::menus::invoke(app, ctx, CMD, params(&d)) {
            Ok(v) => match v["job"].as_str() {
                Some(j) => d.job = Some(j.to_string()),
                None => d.result = Some(Ok(v)),
            },
            Err(e) => d.result = Some(Err(e)),
        }
    }
    let close_now = close || cancel || !open || (d.job.is_none() && ctx.input(|i| i.key_pressed(egui::Key::Escape)));
    if close_now {
        stop_preview();
        ctx.data_mut(|m| m.remove::<Dlg>(state_id()));
        return;
    }
    if d.job.is_none() && d.result.is_none() {
        // Remember the ticks as they change (Recommended or not).
        ctx.data_mut(|m| m.insert_persisted(ticks_id(), d.t.clone()));
    }
    ctx.data_mut(|m| m.insert_temp(state_id(), d));
}
