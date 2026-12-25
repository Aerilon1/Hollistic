//! AI add-ons, the optional parts some AI features need (the AI libraries, Whisper, the
//! translation model...), as people see them: one reusable control that offers a download right
//! where a feature needs it, the first-launch guide and the AI Add-ons view (one dialog, two
//! modes), the small progress chip that stays while downloads run, and the Download button a
//! "needs a download first" message gets.
//!
//! Everything goes through the process's download manager (`effectcraft_components::Manager`,
//! installed by the desktop app; without one, nothing is drawn) and the `setup.*` commands, so a
//! click and an agent take the same path. [`present`] turns a component's state into what to
//! show (pure, unit-tested); [`addon`] / [`rect_button`] draw it.
//!
//! Automation ids: `<scope>.addons.<id>.download|cancel|retry|remove` (`scope` empty in the
//! dialog, so `addons.<id>.download`), `<scope>.addons.<id>.state`; the dialog's
//! `addons.dialog`, `addons.recommended`, `addons.recommended.confirm`, `addons.recommended.back`,
//! `addons.later`, `addons.skip`, `addons.done`, `addons.close`, `addons.folder`,
//! `addons.folder.change`, `addons.expert` (the Details for experts toggle), `addons.queued`; the
//! chip `addons.chip`; a message's button `toast.addons.<id>`.
//!
//! **Details for experts**, folded at the end of AI Add-ons (and of the message a
//! session without a download manager gets), is what the AI Engine panel had worth keeping
//! (`ai_panel::expert`): the AI helper's state, memory and jobs, every model file, the AI
//! defaults and the disk caches. Unfolded, the dialog takes the window's height.

use std::sync::Arc;

use effectcraft_components::{self as comp, State, Tier, View};
use egui::{Color32, Rect, RichText, Ui, vec2};
use serde_json::{Value, json};

use crate::theme::Tokens;
use crate::{Dialog, EffectcraftApp};

// ---------------------------------------------------------------------------------------------
// what to show (pure)
// ---------------------------------------------------------------------------------------------

/// What a button does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Act {
    Download,
    Cancel,
    Retry,
    Remove,
}

impl Act {
    fn key(self) -> &'static str {
        match self {
            Act::Download => "download",
            Act::Cancel => "cancel",
            Act::Retry => "retry",
            Act::Remove => "remove",
        }
    }
}

/// A button: what it does, its text, whether it can be pressed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Btn {
    pub act: Act,
    pub label: String,
    pub enabled: bool,
}

/// How a line reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tone {
    Plain,
    Dim,
    Good,
    Warn,
    Bad,
}

/// Where a component stands, in one word.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shown {
    /// Installed: nothing to do.
    Ready,
    /// Can be downloaded.
    Offer,
    /// Would be downloaded, but the drive is too full.
    NoRoom,
    /// Queued, downloading, checking or unpacking.
    Busy,
    Failed,
    /// Can't be had on this PC.
    Unavailable,
}

/// What the control shows for one component.
#[derive(Clone, Debug, PartialEq)]
pub struct Look {
    pub shown: Shown,
    /// The main button (Download, Retry).
    pub button: Option<Btn>,
    /// The small one beside it (Cancel, Remove).
    pub secondary: Option<Btn>,
    /// The progress (0..1) and its text.
    pub progress: Option<(f32, String)>,
    pub lines: Vec<(Tone, String)>,
}

/// Where the control is drawn: next to a feature (nothing when ready), a row of the setup guide
/// ("Included" when ready) or of the AI Add-ons view (with Remove).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Style {
    Feature,
    Guide,
    Manager,
}

fn busy(s: &State) -> bool {
    matches!(s, State::Queued | State::Downloading { .. } | State::Verifying { .. } | State::Extracting { .. })
}

fn percent(done: u64, total: u64) -> f32 {
    if total == 0 { 0.0 } else { (done as f64 / total as f64).clamp(0.0, 1.0) as f32 }
}

/// The progress of a busy state, with `who` before it when it is another component's.
fn progress_of(s: &State, who: Option<&str>) -> (f32, String) {
    let pre = who.map(|w| format!("{w}: ")).unwrap_or_default();
    match s {
        State::Downloading { done, total, .. } => {
            let f = percent(*done, *total);
            (f, format!("{pre}Downloading {:.0} % · {} of {}", f * 100.0, comp::size_text(*done), comp::size_text(*total)))
        }
        State::Verifying { done, total, .. } => {
            let f = percent(*done, *total);
            (f, format!("{pre}Checking the files {:.0} %", f * 100.0))
        }
        State::Extracting { file } => (1.0, format!("{pre}Unpacking {file}")),
        _ => (0.0, format!("{pre}Waiting to start…")),
    }
}

/// "drive D:" → "D:" for the short space line.
fn short_drive(drive: &str) -> &str {
    drive.strip_prefix("drive ").unwrap_or(drive)
}

/// The sentence when a download doesn't fit (the bytes it needs include the room kept free).
pub fn no_room_text(name: &str, v: &View) -> String {
    format!(
        "Not enough space: {name} {} {} free (the files plus room to spare), but {} has {} free. Free up space or choose another folder in AI Add-ons.",
        if name.ends_with("ies") { "need" } else { "needs" },
        comp::size_text(v.needed_bytes),
        v.drive.as_deref().unwrap_or("the drive"),
        comp::size_text(v.free_bytes.unwrap_or(0))
    )
}

/// What to show for `v`; `along`: the components it needs that come with it (not installed, not
/// unavailable).
pub fn present(v: &View, along: &[View], style: Style) -> Look {
    let mut look = Look { shown: Shown::Offer, button: None, secondary: None, progress: None, lines: vec![] };
    let licence = |look: &mut Look| {
        if let Some(l) = v.licence {
            look.lines.push((Tone::Dim, l.to_string()));
        }
    };
    match &v.state {
        State::Installed => {
            look.shown = Shown::Ready;
            // What came with Hollistic reads "Included" in AI Add-ons too, without Remove.
            let included = style == Style::Guide || v.from_bundle;
            look.lines.push((Tone::Good, if included { "✓ Included".into() } else { "✓ Installed".into() }));
            if style == Style::Manager && !v.from_bundle {
                look.secondary = Some(Btn { act: Act::Remove, label: "Remove".into(), enabled: true });
            }
            licence(&mut look);
        }
        s if busy(s) => {
            look.shown = Shown::Busy;
            // Waiting while what it needs downloads first: that one's progress.
            let other = if matches!(s, State::Queued) { along.iter().find(|a| busy(&a.state)) } else { None };
            look.progress = Some(match other {
                Some(a) if !matches!(a.state, State::Queued) => progress_of(&a.state, Some(a.name)),
                _ => progress_of(s, None),
            });
            look.secondary = Some(Btn { act: Act::Cancel, label: "Cancel".into(), enabled: true });
        }
        State::Failed { message } => {
            look.shown = Shown::Failed;
            look.lines.push((Tone::Bad, format!("Failed: {message}")));
            look.button = Some(Btn { act: Act::Retry, label: "Retry".into(), enabled: true });
            licence(&mut look);
        }
        State::Unavailable { reason } => {
            look.shown = Shown::Unavailable;
            // (The long "no NVIDIA card" sentence once, at the top of the guide: here the gist.)
            let reason = if reason.contains("NVIDIA graphics card") { "it needs an NVIDIA graphics card, and this PC has none." } else { reason.as_str() };
            look.lines.push((Tone::Dim, format!("Not available: {reason}")));
        }
        _ => {
            let extra: u64 = along.iter().map(|a| a.remaining_bytes).sum();
            let total = v.remaining_bytes.saturating_add(extra);
            let label = if total == 0 { "Set up (no download)".to_string() } else { format!("Download ({})", comp::size_text(total)) };
            let fits = v.fits && along.iter().all(|a| a.fits);
            look.button = Some(Btn { act: Act::Download, label, enabled: fits });
            if !along.is_empty() {
                let names: Vec<String> = along.iter().map(|a| format!("{} ({})", a.name, comp::size_text(a.remaining_bytes))).collect();
                look.lines.push((Tone::Dim, format!("Also gets {}, which it needs.", names.join(" and "))));
            }
            if fits {
                look.shown = Shown::Offer;
                if let (Some(free), Some(drive)) = (v.free_bytes, v.drive.as_deref())
                    && total > 0
                {
                    look.lines.push((Tone::Dim, format!("Needs {} · {} free on {}", comp::size_text(total), comp::size_text(free), short_drive(drive))));
                }
            } else {
                look.shown = Shown::NoRoom;
                let tight = std::iter::once(v).chain(along).find(|a| !a.fits).unwrap_or(v);
                look.lines.push((Tone::Bad, no_room_text(v.name, tight)));
            }
            licence(&mut look);
        }
    }
    look
}

/// The component a message is about: one that says "<name> needs a <size> download first.", a
/// missing file named by its id, or the AI libraries when the message says the AI runtime is
/// missing.
pub fn component_for_message(message: &str) -> Option<&'static str> {
    if let Some(c) = comp::component_in_message(message) {
        return Some(c.id);
    }
    let word = |id: &str| {
        message.match_indices(id).any(|(at, _)| {
            let before = message.get(..at).and_then(|s| s.chars().next_back());
            let after = message.get(at + id.len()..).and_then(|s| s.chars().next());
            let edge = |c: Option<char>| c.is_none_or(|c| !(c.is_alphanumeric() || c == '-' || c == '_' || c == '.'));
            edge(before) && edge(after)
        })
    };
    for c in comp::CATALOG {
        if c.all_files().iter().any(|f| f.registry != comp::catalog::Registry::Runtime && word(f.id)) {
            return Some(c.id);
        }
    }
    // A model named without its export's suffix ("compact is not installed").
    for c in comp::CATALOG {
        let model = |f: &comp::catalog::FileSpec| f.id.strip_suffix("-fp16").or_else(|| f.id.strip_suffix("-fp32")).map(str::to_string);
        if c.all_files().iter().filter_map(model).any(|m: String| word(m.as_str())) {
            return Some(c.id);
        }
    }
    let m = message.to_lowercase();
    if m.contains("ai runtime") && (m.contains("isn't set up") || m.contains("not set up") || m.contains("needs the ai runtime") || m.contains("missing")) {
        return Some(comp::RUNTIME_ID);
    }
    None
}

// ---------------------------------------------------------------------------------------------
// the manager's state, cached per window
// ---------------------------------------------------------------------------------------------

/// The process's download manager (the desktop app installs one).
pub fn manager() -> Option<comp::Manager> {
    effectcraft_engine::commands::setup_components::manager()
}

/// How often the cached states are read while nothing downloads, and while something does.
const IDLE_EVERY: f64 = 2.0;
const BUSY_EVERY: f64 = 0.25;

#[derive(Clone, Default)]
struct Cache {
    generation: u64,
    at: f64,
    busy: bool,
    views: Arc<Vec<View>>,
    /// Why the last download asked for a component was refused (component id, text).
    refused: Arc<Vec<(String, String)>>,
    /// The models folder and its drive's free space (bytes) and name.
    folder: Option<(String, Option<u64>, String)>,
    nvidia: Option<bool>,
}

fn cache_id() -> egui::Id {
    egui::Id::unique("addons-cache")
}

fn refresh(ctx: &egui::Context, m: &comp::Manager, mut c: Cache, now: f64) -> Cache {
    c.views = Arc::new(m.list());
    c.generation = m.generation();
    c.busy = m.status().busy;
    c.at = now;
    c.nvidia = m.machine().nvidia;
    c.folder = m.folders().models.map(|p| {
        let space = comp::space::system()(&p);
        (p.display().to_string(), space.map(|s| s.free), comp::space::drive_name(&p))
    });
    ctx.data_mut(|d| d.insert_temp(cache_id(), c.clone()));
    c
}

/// The cached states, read again when the manager's generation changed, after a short while, or
/// at once after a click (`force`).
fn cache(ctx: &egui::Context, force: bool) -> Option<Cache> {
    let m = manager()?;
    let now = ctx.input(|i| i.time);
    let c: Cache = ctx.data(|d| d.get_temp(cache_id())).unwrap_or_default();
    let stale = c.views.is_empty() || force || m.generation() != c.generation || now - c.at >= if c.busy { BUSY_EVERY } else { IDLE_EVERY } || now < c.at;
    let c = if stale { refresh(ctx, &m, c, now) } else { c };
    if c.busy {
        ctx.request_repaint_after(std::time::Duration::from_millis(250));
    }
    Some(c)
}

fn forget(ctx: &egui::Context) {
    ctx.data_mut(|d| d.get_temp_mut_or_default::<Cache>(cache_id()).at = f64::NEG_INFINITY);
}

/// The manager's generation as last read (0 without a manager): a feature that cached "missing"
/// compares it to notice an install or a removal.
pub fn generation(ctx: &egui::Context) -> u64 {
    cache(ctx, false).map_or(0, |c| c.generation)
}

/// Whether component `id` is installed (`None`: no manager, or no such component).
pub fn installed(ctx: &egui::Context, id: &str) -> Option<bool> {
    let c = cache(ctx, false)?;
    c.views.iter().find(|v| v.id == id).map(|v| v.state == State::Installed)
}

/// Whether this PC is known to have no NVIDIA graphics card.
pub fn no_nvidia(ctx: &egui::Context) -> bool {
    cache(ctx, false).is_some_and(|c| c.nvidia == Some(false))
}

/// Whether add-on `id` can't run on this PC.
pub fn unavailable(ctx: &egui::Context, id: &str) -> bool {
    cache(ctx, false).is_some_and(|c| c.views.iter().any(|v| v.id == id && matches!(v.state, State::Unavailable { .. })))
}

/// The add-ons of `tier` this PC can use, and those it can't.
fn by_tier(views: &[View], tier: Tier) -> (Vec<View>, Vec<View>) {
    views.iter().filter(|v| v.tier == tier).cloned().partition(|v| !matches!(v.state, State::Unavailable { .. }))
}

/// Whether add-on `id` and what it needs are installed, for code without a window at hand (a
/// header's height): read again after a change or every two seconds. `None`: no manager, or no
/// such add-on.
pub fn ready_now(id: &str) -> Option<bool> {
    type Quick = Option<(web_time::Instant, u64, Vec<(&'static str, bool, &'static [&'static str])>)>;
    static QUICK: std::sync::Mutex<Quick> = std::sync::Mutex::new(None);
    let m = manager()?;
    let generation = m.generation();
    let mut q = QUICK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let fresh = q.as_ref().is_some_and(|(at, g, _)| *g == generation && at.elapsed() < std::time::Duration::from_secs(2));
    if !fresh {
        let list = m.list().into_iter().map(|v| (v.id, v.state == State::Installed, v.needs)).collect();
        *q = Some((web_time::Instant::now(), generation, list));
    }
    let list = &q.as_ref()?.2;
    let have = |i: &str| list.iter().find(|(x, ..)| *x == i).map(|(_, ok, _)| *ok);
    let (_, ok, needs) = list.iter().find(|(x, ..)| *x == id)?;
    Some(*ok && needs.iter().all(|n| have(n) != Some(false)))
}

/// What to draw for `id`: the component, or the AI libraries (or another need) when it is
/// installed but they aren't; with what comes along and a heading naming why.
fn target(c: &Cache, id: &str) -> Option<(View, Vec<View>, Option<String>)> {
    target_in(c, id, true)
}

/// [`target`]; `redirect`: an installed component whose needs are missing shows them instead
/// (beside a feature; the AI Add-ons view lists every component on its own).
fn target_in(c: &Cache, id: &str, redirect: bool) -> Option<(View, Vec<View>, Option<String>)> {
    let find = |i: &str| c.views.iter().find(|v| v.id == i).cloned();
    let v = find(id)?;
    if !redirect && v.state == State::Installed {
        return Some((v, vec![], None));
    }
    let missing_needs = |v: &View| -> Vec<View> {
        v.needs.iter().filter_map(|n| find(n)).filter(|n| !matches!(n.state, State::Installed | State::Unavailable { .. })).collect()
    };
    if v.state == State::Installed {
        let needs = missing_needs(&v);
        if let Some(first) = needs.into_iter().next() {
            let along = missing_needs(&first);
            return Some((first.clone(), along, Some(format!("{} also needs {}:", v.name, first.name))));
        }
        return Some((v, vec![], None));
    }
    let along = missing_needs(&v);
    Some((v, along, None))
}

fn tone(t: &Tokens, tone: Tone) -> Color32 {
    match tone {
        Tone::Plain => t.text,
        Tone::Dim => t.text_dim,
        Tone::Good => Color32::from_rgb(92, 184, 92),
        Tone::Warn => t.warning,
        Tone::Bad => t.danger,
    }
}

fn auto_id(scope: &str, id: &str, what: &str) -> String {
    if scope.is_empty() { format!("addons.{id}.{what}") } else { format!("{scope}.addons.{id}.{what}") }
}

/// Run a button's command; a refusal (not enough space, not available) is kept to show.
fn perform(app: &mut EffectcraftApp, ctx: &egui::Context, act: Act, id: &str, along: &[String]) {
    let r = match act {
        Act::Download | Act::Retry => app.session.execute("setup.download", json!({"ids": [id], "withNeeds": true})),
        Act::Cancel => {
            let mut r = app.session.execute("setup.cancel", json!({"id": id}));
            for a in along {
                r = r.and(app.session.execute("setup.cancel", json!({"id": a})));
            }
            r
        }
        Act::Remove => app.session.execute("setup.remove", json!({"id": id})),
    };
    let err = r.err().map(|e| plain_error(&e.to_string()));
    ctx.data_mut(|d| {
        let c = d.get_temp_mut_or_default::<Cache>(cache_id());
        let mut refused: Vec<(String, String)> = c.refused.iter().filter(|(i, _)| i != id).cloned().collect();
        if let Some(e) = err {
            refused.push((id.to_string(), e));
        }
        c.refused = Arc::new(refused);
    });
    forget(ctx);
}

/// A command error without the command's name in front (`setup.download: ...`).
fn plain_error(e: &str) -> String {
    let e = e.trim();
    match e.split_once(": ") {
        Some((head, rest)) if head.starts_with("setup.") || head.contains("setup.") => rest.to_string(),
        _ => e.to_string(),
    }
}

/// The download control for component `id` beside a feature (`Style::Feature`: nothing once it
/// is installed), or as a guide / manager row. Returns whether it is ready (installed with what it
/// needs); `None` without a download manager or for an unknown id.
pub fn addon(app: &mut EffectcraftApp, ui: &mut Ui, id: &str, style: Style, scope: &str) -> Option<bool> {
    let c = cache(ui.ctx(), false)?;
    let (v, along, heading) = target_in(&c, id, style == Style::Feature)?;
    let look = present(&v, &along, style);
    let ready = look.shown == Shown::Ready && heading.is_none();
    if ready && style == Style::Feature {
        return Some(true);
    }
    let t = app.tokens;
    let along_ids: Vec<String> = along.iter().map(|a| a.id.to_string()).collect();
    let mut clicked: Option<Act> = None;
    ui.vertical(|ui| {
        // Beside a feature, say what the button gets.
        let heading = heading
            .clone()
            .or_else(|| (style == Style::Feature && matches!(look.shown, Shown::Offer | Shown::NoRoom)).then(|| format!("{} needs a download first:", v.name)));
        if let Some(h) = &heading {
            ui.label(RichText::new(h).size(11.5).color(t.text));
        }
        let state_text = look.lines.first().map(|l| l.1.clone()).unwrap_or_default();
        if let Some((f, text)) = &look.progress {
            ui.horizontal(|ui| {
                let w = (ui.available_width() - 70.0).clamp(80.0, 320.0);
                let r = ui.add(egui::ProgressBar::new(*f).desired_width(w).desired_height(16.0).text(RichText::new(text).size(10.5)));
                app.auto.add(&auto_id(scope, v.id, "state"), r.rect, text);
                if let Some(b) = &look.secondary {
                    let r = ui.small_button(&b.label);
                    app.auto.add(&auto_id(scope, v.id, b.act.key()), r.rect, &b.label);
                    if r.clicked() {
                        clicked = Some(b.act);
                    }
                }
            });
        }
        if look.button.is_some() || (look.secondary.is_some() && look.progress.is_none()) {
            ui.horizontal_wrapped(|ui| {
                if let Some(b) = &look.button {
                    let hover = match b.act {
                        Act::Download => format!("{}: {}", v.name, v.what_for),
                        _ => String::new(),
                    };
                    let mut button = egui::Button::new(RichText::new(&b.label).strong());
                    if b.enabled && b.act == Act::Download {
                        button = button.fill(t.accent);
                    }
                    let r = ui.add_enabled(b.enabled, button);
                    let r = if hover.is_empty() { r } else { r.on_hover_text(hover) };
                    app.auto.add(&auto_id(scope, v.id, b.act.key()), r.rect, &b.label);
                    if r.clicked() {
                        clicked = Some(b.act);
                    }
                }
                if look.progress.is_none()
                    && let Some(b) = &look.secondary
                {
                    let r = ui.small_button(&b.label).on_hover_text("Delete its files to free space (you can download it again)");
                    app.auto.add(&auto_id(scope, v.id, b.act.key()), r.rect, &b.label);
                    if r.clicked() {
                        clicked = Some(b.act);
                    }
                }
            });
        }
        for (i, (tn, text)) in look.lines.iter().enumerate() {
            let r = ui.add(egui::Label::new(RichText::new(text).size(11.0).color(tone(&t, *tn))).wrap());
            if i == 0 && look.progress.is_none() {
                app.auto.add(&auto_id(scope, v.id, "state"), r.rect, &state_text);
            }
        }
        if let Some((_, why)) = c.refused.iter().find(|(i, _)| i == v.id).filter(|_| look.shown != Shown::Busy && look.shown != Shown::Ready) {
            let r = ui.add(egui::Label::new(RichText::new(why).size(11.0).color(t.danger)).wrap());
            app.auto.add(&auto_id(scope, v.id, "refused"), r.rect, why);
        }
    });
    if let Some(act) = clicked {
        let ctx = ui.ctx().clone();
        perform(app, &ctx, act, v.id, &along_ids);
    }
    Some(ready)
}

/// [`addon`] beside a feature: nothing once ready. Returns whether the feature can run (`true`
/// without a manager: the feature says what is wrong itself).
pub fn feature(app: &mut EffectcraftApp, ui: &mut Ui, id: &str, scope: &str) -> bool {
    addon(app, ui, id, Style::Feature, scope).unwrap_or(true)
}

/// A one-button version for headers drawn at fixed places (Effect Controls): Download (size),
/// the progress as its text (pressing it cancels), Retry, or the plain reason it can't. Returns
/// whether the component is ready; draws nothing then (or without a manager).
pub fn rect_button(app: &mut EffectcraftApp, ui: &mut Ui, rect: Rect, id: &str, scope: &str) -> bool {
    one_button(app, ui, Some(rect), id, scope)
}

/// [`rect_button`] laid out in the row (a small button beside a feature's own button).
pub fn mini(app: &mut EffectcraftApp, ui: &mut Ui, id: &str, scope: &str) -> bool {
    one_button(app, ui, None, id, scope)
}

fn one_button(app: &mut EffectcraftApp, ui: &mut Ui, at: Option<Rect>, id: &str, scope: &str) -> bool {
    let Some(c) = cache(ui.ctx(), false) else { return true };
    let Some((v, along, heading)) = target(&c, id) else { return true };
    let look = present(&v, &along, Style::Feature);
    if look.shown == Shown::Ready && heading.is_none() {
        return true;
    }
    let t = app.tokens;
    let (label, act, enabled, hover) = match (&look.progress, &look.button) {
        (Some((f, text)), _) => (format!("{:.0} % · Cancel", f * 100.0), Some(Act::Cancel), true, text.clone()),
        (None, Some(b)) => {
            let size = b.label.strip_prefix("Download (").and_then(|s| s.strip_suffix(')'));
            let label = match size {
                Some(size) if heading.is_some() || at.is_none() => format!("Get {} ({size})", v.name),
                _ => b.label.clone(),
            };
            let hover = look.lines.iter().map(|l| l.1.clone()).collect::<Vec<_>>().join("\n");
            (label, Some(b.act), b.enabled, format!("{}: {}\n{hover}", v.name, v.what_for))
        }
        (None, None) => ("Not available".into(), None, false, look.lines.first().map(|l| l.1.clone()).unwrap_or_default()),
    };
    let key = act.map_or("state", Act::key);
    let mut button = egui::Button::new(RichText::new(&label).size(11.0));
    if enabled && act == Some(Act::Download) {
        button = button.fill(t.accent);
    }
    let r = match at {
        Some(rect) => {
            ui.scope_builder(egui::UiBuilder::new().max_rect(rect), |ui| {
                if !enabled {
                    ui.disable();
                }
                ui.add_sized(rect.size(), button)
            })
            .inner
        }
        None => ui.add_enabled(enabled, button),
    };
    let r = if enabled { r.on_hover_text(hover) } else { r.on_disabled_hover_text(hover) };
    app.auto.add(&auto_id(scope, v.id, key), r.rect, &label);
    if let Some(act) = act.filter(|_| enabled && r.clicked()) {
        let ids: Vec<String> = along.iter().map(|a| a.id.to_string()).collect();
        let ctx = ui.ctx().clone();
        perform(app, &ctx, act, v.id, &ids);
    }
    false
}

/// The add-on a command's settings form offers: Detect Objects' YOLOv9 S, else the one add-on the
/// catalog names for the command (none when several share it, as `effect.apply` does).
pub fn for_command(command: &str, params: &Value) -> Option<&'static str> {
    if command == "detect.run" {
        return matches!(params.get("model").and_then(Value::as_str), None | Some("yolov9-s")).then_some("objects");
    }
    let mut hits = comp::CATALOG.iter().filter(|c| c.commands.contains(&command));
    let first = hits.next()?;
    hits.next().is_none().then_some(first.id)
}

/// The add-on an upscaling model choice needs (`""`: none of the add-ons has it; it is in the
/// expert list).
pub fn upscale_component(model: &str) -> &'static str {
    if matches!(model, "" | "auto" | "compact") { "upscale" } else { "" }
}

/// The add-on an interpolation model choice needs (as [`upscale_component`]).
pub fn interpolation_component(model: &str) -> &'static str {
    if matches!(model, "" | "auto" | "rife4.25") { "interpolation" } else { "" }
}

/// [`addon`] for the component a failure message is about (nothing when it names none or the
/// component is installed). Returns whether something was drawn.
pub fn for_message(app: &mut EffectcraftApp, ui: &mut Ui, message: &str, scope: &str) -> bool {
    let Some(id) = component_for_message(message) else { return false };
    addon(app, ui, id, Style::Feature, scope) == Some(false)
}

// ---------------------------------------------------------------------------------------------
// the setup guide and the AI Add-ons view
// ---------------------------------------------------------------------------------------------

/// Which of the two the dialog is.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Mode {
    /// The first-launch guide (Help ▸ Set Up AI Features…).
    #[default]
    Guide,
    /// AI Add-ons: the same list with Remove, the folder and its free space.
    Manager,
}

/// The dialog's state (`DialogState::addons`).
#[derive(Clone, Debug, Default)]
pub struct Draft {
    pub mode: Mode,
    /// "You can add these later" unfolded.
    pub later_open: bool,
    /// Download recommended asked: the total and the free space are shown with Download / Back.
    pub confirm: bool,
    /// What Download recommended said went wrong.
    pub error: Option<String>,
    /// Details for experts unfolded.
    pub expert_open: bool,
    /// Scroll Details for experts into view on the next frame (just unfolded).
    pub expert_scroll: bool,
}

/// Open the dialog in `mode`.
pub fn open(app: &mut EffectcraftApp, mode: Mode) {
    // (The graphics card's memory picks a component's variant: `setup.components` hands it over.)
    let _ = app.session.execute("setup.components", json!({}));
    app.dialog_state.addons = Draft { mode, later_open: mode == Mode::Manager, ..Draft::default() };
    app.dialog = Some(Dialog::Addons);
}

/// AI Add-ons with Details for experts unfolded and in view (where Window ▸ AI Engine and
/// the "More models for experts" links lead now).
pub fn open_expert(app: &mut EffectcraftApp) {
    open(app, Mode::Manager);
    app.dialog_state.addons.expert_open = true;
    app.dialog_state.addons.expert_scroll = true;
}

/// Whether AI Add-ons is open with Details for experts unfolded.
pub fn expert_open(app: &EffectcraftApp) -> bool {
    app.dialog == Some(Dialog::Addons) && app.dialog_state.addons.expert_open
}

/// The dialog's size: unfolded, Details for experts takes the window's height (`modal_fit` keeps
/// it within the window).
fn dialog_size(d: &Draft) -> egui::Vec2 {
    if d.expert_open { vec2(760.0, 10_000.0) } else { vec2(640.0, 720.0) }
}

/// The Details for experts toggle (`addons.expert`) and, unfolded, the section; folded, the
/// section is laid out unseen and its ids sit on the toggle (`ai_panel::expert_folded`).
fn expert_section(app: &mut EffectcraftApp, ui: &mut Ui, t: &Tokens, d: &mut Draft) {
    ui.add_space(10.0);
    let arrow = if d.expert_open { "▾" } else { "▸" };
    let r = ui
        .add(egui::Button::new(RichText::new(format!("{arrow} Details for experts")).font(Tokens::semibold(13.5)).color(t.tab_text_active)).frame(false))
        .on_hover_text("What the AI runs on, its memory and jobs, every model file, the AI defaults and the disk caches");
    app.auto.add("addons.expert", r.rect, "Details for experts");
    if r.clicked() {
        d.expert_open = !d.expert_open;
        d.expert_scroll = d.expert_open;
    }
    if d.expert_scroll {
        ui.scroll_to_rect_animation(r.rect, Some(egui::Align::TOP), egui::style::ScrollAnimation::none());
        d.expert_scroll = false;
    }
    if d.expert_open {
        crate::panels::ai_panel::expert(app, ui);
    } else {
        crate::panels::ai_panel::expert_folded(app, ui, r.rect);
    }
}

/// The frontend commands `setup.guide` and `setup.addons`.
pub fn command(app: &mut EffectcraftApp, id: &str) -> Result<Value, String> {
    open(app, if id == "setup.guide" { Mode::Guide } else { Mode::Manager });
    Ok(json!({"dialog": id}))
}

/// At the first start: the guide, once (never for agents and tests driving the app: `agent`).
/// Returns whether it opened.
pub fn first_launch(app: &mut EffectcraftApp, agent: bool) -> bool {
    if agent || !app.session.prefs.setup.guide_due() || manager().is_none() || app.dialog.is_some() {
        return false;
    }
    open(app, Mode::Guide);
    // Shown is enough: however it closes (Escape, another window taking over, the app quitting),
    // it doesn't come back by itself.
    let _ = app.session.execute("setup.firstRun", json!({"done": true}));
    true
}

/// The components "Download recommended" queues: the AI libraries and the recommended ones that
/// aren't installed and can be had.
fn recommended(views: &[View]) -> Vec<&View> {
    views
        .iter()
        .filter(|v| matches!(v.tier, Tier::RequiredForAi | Tier::Recommended))
        .filter(|v| matches!(v.state, State::NotInstalled | State::Failed { .. }))
        .collect()
}

/// "Downloading 2 add-ons · 1.2 GB left" for what is queued (`None`: nothing).
pub fn queued_text(views: &[View]) -> Option<String> {
    let q: Vec<&View> = views.iter().filter(|v| busy(&v.state)).collect();
    if q.is_empty() {
        return None;
    }
    let left: u64 = q
        .iter()
        .map(|v| match &v.state {
            State::Downloading { done, total, .. } | State::Verifying { done, total, .. } => total.saturating_sub(*done),
            State::Extracting { .. } => 0,
            _ => v.remaining_bytes,
        })
        .sum();
    let what = match q.as_slice() {
        [one] => one.name.to_string(),
        _ => format!("{} add-ons", q.len()),
    };
    Some(if left > 0 { format!("Downloading {what} · {} left", comp::size_text(left)) } else { format!("Setting up {what}") })
}

/// Which AI features won't work on a PC without an NVIDIA card.
fn no_nvidia_text(views: &[View]) -> String {
    let names: Vec<&str> = views.iter().filter(|v| matches!(v.state, State::Unavailable { .. }) && v.tier != Tier::RequiredForAi).map(|v| v.name).collect();
    let list = if names.is_empty() { String::new() } else { format!(" ({})", names.join(", ")) };
    format!(
        "This PC has no NVIDIA graphics card, so most AI features won't work here{list}. Editing, effects and export work as usual, and face finding, removing backgrounds, voice isolation, the Roto Brush model and the English voice still can, only slower."
    )
}

/// An installed add-on in the guide: "Included" when it came with Hollistic (its
/// files are in the bundled folder), "Installed" when it was downloaded.
fn installed_label(v: &View) -> &'static str {
    if v.from_bundle { "Included" } else { "Installed" }
}

fn row(app: &mut EffectcraftApp, ui: &mut Ui, v: &View, mode: Mode) {
    let t = app.tokens;
    let style = if mode == Mode::Manager { Style::Manager } else { Style::Guide };
    // Installed in the guide: one ticked line, no nagging.
    if mode == Mode::Guide && v.state == State::Installed {
        ui.horizontal(|ui| {
            ui.label(RichText::new("✓").color(tone(&t, Tone::Good)));
            let r = ui.label(RichText::new(v.name).color(t.text));
            let label = installed_label(v);
            app.auto.add(&auto_id("", v.id, "state"), r.rect, label);
            ui.label(RichText::new(label).size(11.0).color(t.text_dim));
        });
        return;
    }
    egui::Frame::new().inner_margin(egui::Margin::symmetric(8, 6)).corner_radius(6.0).fill(t.row_alt).show(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.horizontal(|ui| {
            ui.label(RichText::new(v.name).strong().color(t.tab_text_active));
            if v.variant.is_some() {
                ui.label(RichText::new("(for your graphics card)").size(11.0).color(t.text_dim));
            }
        });
        ui.add(egui::Label::new(RichText::new(v.what_for).size(11.5).color(t.text_dim)).wrap());
        if !v.features.is_empty() && mode == Mode::Manager {
            ui.add(egui::Label::new(RichText::new(format!("Used by: {}", v.features.join(", "))).size(10.5).color(t.text_faint)).wrap());
        }
        ui.add_space(2.0);
        let _ = addon(app, ui, v.id, style, "");
    });
    ui.add_space(4.0);
}

fn section(app: &mut EffectcraftApp, ui: &mut Ui, title: &str, note: &str, views: &[View], mode: Mode) {
    let t = app.tokens;
    ui.add_space(6.0);
    ui.label(RichText::new(title).font(Tokens::semibold(13.5)).color(t.tab_text_active));
    if !note.is_empty() {
        ui.add(egui::Label::new(RichText::new(note).size(11.0).color(t.text_dim)).wrap());
    }
    ui.add_space(4.0);
    for v in views {
        row(app, ui, v, mode);
    }
}

/// The guide / AI Add-ons dialog.
pub fn show(app: &mut EffectcraftApp, ctx: &egui::Context, t: &Tokens) {
    let mut d = app.dialog_state.addons.clone();
    let Some(c) = cache(ctx, false) else {
        // No download manager (a test session, the web build): say so and let it close; Details
        // for experts still shows (it needs no downloads).
        let mut close = false;
        let mut dialog_rect = Rect::NOTHING;
        super::dialogs::modal_fit(ctx, "AI Add-ons", dialog_size(&d), t, |ui, height| {
            dialog_rect = ui.max_rect();
            let (mut body, body_h) = super::dialogs::above_footer(ui, height, |foot| {
                let r = foot.button("Close");
                app.auto.add("addons.close", r.rect, "Close");
                close = r.clicked();
            });
            body.vertical(|ui| {
                egui::ScrollArea::vertical().id_salt("addons-scroll").max_height(body_h).auto_shrink([false, false]).show(ui, |ui| {
                    ui.set_width(ui.available_width() - 12.0);
                    ui.label("AI downloads are available in the desktop app.");
                    expert_section(app, ui, t, &mut d);
                });
            });
        });
        app.auto.add("addons.dialog", dialog_rect, "AI Add-ons");
        app.dialog_state.addons = d;
        if close || ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
            app.dialog = None;
        }
        return;
    };
    let views: Vec<View> = c.views.as_ref().clone();
    let title = if d.mode == Mode::Guide { "Set Up AI Features" } else { "AI Add-ons" };
    let (mut close, mut finish) = (false, false);
    let mut queue: Option<Vec<String>> = None;
    let mut change_folder = false;
    let size = dialog_size(&d);
    let mut dialog_rect = Rect::NOTHING;
    super::dialogs::modal_fit(ctx, title, size, t, |ui, height| {
        dialog_rect = ui.max_rect();
        let (mut body, body_h) = super::dialogs::above_footer(ui, height, |foot| {
            foot.horizontal(|ui| {
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if d.mode == Mode::Guide {
                        let rec = recommended(&views);
                        let total: u64 = rec.iter().map(|v| v.remaining_bytes).sum();
                        let done_label = if rec.is_empty() { "Done" } else { "Skip for now" };
                        let r = ui.button(done_label).on_hover_text("You can edit right away; AI add-ons can be downloaded any time from Help ▸ AI Add-ons.");
                        app.auto.add(if rec.is_empty() { "addons.done" } else { "addons.skip" }, r.rect, done_label);
                        finish |= r.clicked();
                        if !rec.is_empty() && !d.confirm {
                            let label = format!("Download recommended ({})", comp::size_text(total));
                            let r = ui.add(egui::Button::new(RichText::new(&label).strong().color(Color32::WHITE)).fill(t.accent));
                            app.auto.add("addons.recommended", r.rect, &label);
                            if r.clicked() {
                                d.confirm = true;
                                d.error = None;
                            }
                        }
                    } else {
                        let r = ui.button("Close");
                        app.auto.add("addons.close", r.rect, "Close");
                        close |= r.clicked();
                    }
                    ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                        if let Some(q) = queued_text(&views) {
                            let r = ui.label(RichText::new(&q).size(11.5).color(t.text));
                            app.auto.add("addons.queued", r.rect, &q);
                        } else if d.mode == Mode::Guide {
                            ui.label(RichText::new("Downloads keep going if you close this.").size(11.0).color(t.text_faint));
                        }
                    });
                });
            });
            if let Some(e) = &d.error {
                foot.add(egui::Label::new(RichText::new(e).size(11.0).color(t.danger)).wrap());
            }
        });
        body.vertical(|ui| {
            let mut scroll = egui::ScrollArea::vertical().id_salt("addons-scroll").max_height(body_h).auto_shrink([false, false]);
            if d.confirm && d.mode == Mode::Guide {
                // (Kept at the top while Download recommended asks.)
                scroll = scroll.vertical_scroll_offset(0.0);
            }
            scroll.show(ui, |ui| {
                ui.set_width(ui.available_width() - 12.0);
                if d.confirm && d.mode == Mode::Guide {
                    confirm_panel(app, ui, t, &views, &mut d, &mut queue);
                    ui.add_space(8.0);
                }
                if d.mode == Mode::Guide {
                    ui.add(
                        egui::Label::new(
                            RichText::new(
                                "Hollistic is ready to edit now. Some AI features need extra files: get the recommended ones now, or the rest later when you first use the feature.",
                            )
                            .size(12.5)
                            .color(t.text),
                        )
                        .wrap(),
                    );
                } else {
                    folder_line(app, ui, t, &c, &mut change_folder);
                }
                if c.nvidia == Some(false) {
                    ui.add_space(6.0);
                    let text = no_nvidia_text(&views);
                    let r = ui.add(egui::Label::new(RichText::new(&text).size(11.5).color(t.warning)).wrap());
                    app.auto.add("addons.noNvidia", r.rect, &text);
                }
                let (required, mut cannot) = by_tier(&views, Tier::RequiredForAi);
                let (recommended, others) = by_tier(&views, Tier::Recommended);
                cannot.extend(others);
                if !required.is_empty() {
                    section(app, ui, "Needed for AI features", "Every AI feature runs on these. Plain editing doesn't need them.", &required, d.mode);
                }
                if !recommended.is_empty() {
                    section(app, ui, "Recommended", "Small or popular: worth getting now.", &recommended, d.mode);
                }
                if !cannot.is_empty() {
                    section(app, ui, "Not available on this PC", "", &cannot, d.mode);
                }
                ui.add_space(6.0);
                let later: Vec<View> = views.iter().filter(|v| v.tier == Tier::Later).cloned().collect();
                let n_missing = later.iter().filter(|v| v.state != State::Installed).count();
                let head = if d.mode == Mode::Guide && n_missing > 0 {
                    format!("You can add these later ({n_missing})")
                } else {
                    "You can add these later".to_string()
                };
                let arrow = if d.later_open { "▾" } else { "▸" };
                let r = ui.add(egui::Button::new(RichText::new(format!("{arrow} {head}")).font(Tokens::semibold(13.5)).color(t.tab_text_active)).frame(false));
                app.auto.add("addons.later", r.rect, &head);
                if r.clicked() {
                    d.later_open = !d.later_open;
                }
                if d.later_open {
                    ui.add(egui::Label::new(RichText::new("Large or for one feature: the feature offers the download when you first use it.").size(11.0).color(t.text_dim)).wrap());
                    ui.add_space(4.0);
                    for v in &later {
                        row(app, ui, v, d.mode);
                    }
                }
                if d.mode == Mode::Manager {
                    expert_section(app, ui, t, &mut d);
                }
            });
        });
    });
    app.auto.add("addons.dialog", dialog_rect, title);
    if let Some(ids) = queue {
        let r = app.session.execute("setup.download", json!({"ids": ids, "withNeeds": true}));
        match r {
            Ok(_) => {
                d.confirm = false;
                d.error = None;
            }
            Err(e) => d.error = Some(plain_error(&e.to_string())),
        }
        forget(ctx);
    }
    app.dialog_state.addons = d.clone();
    if change_folder {
        let r = crate::menus::invoke(app, ctx, "ai.chooseModelsFolder", json!({}));
        if let Err(e) = r
            && e != "cancelled"
        {
            app.ui.status = e;
        }
        sync_folders(app);
        forget(ctx);
    }
    if ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
        close = true;
    }
    if close || finish {
        if d.mode == Mode::Guide {
            let _ = app.session.execute("setup.firstRun", json!({"done": true}));
        }
        app.dialog = None;
    }
}

/// The confirmation under Download recommended: what it gets, the total and the free space.
fn confirm_panel(app: &mut EffectcraftApp, ui: &mut Ui, t: &Tokens, views: &[View], d: &mut Draft, queue: &mut Option<Vec<String>>) {
    let rec = recommended(views);
    let total: u64 = rec.iter().map(|v| v.remaining_bytes).sum();
    let names: Vec<&str> = rec.iter().map(|v| v.name).collect();
    let free = rec.iter().filter_map(|v| v.free_bytes.zip(v.drive.clone())).min_by_key(|(f, _)| *f);
    let fits = rec.iter().all(|v| v.fits) && free.as_ref().is_none_or(|(f, _)| *f >= total);
    egui::Frame::new().inner_margin(egui::Margin::same(8)).corner_radius(6.0).stroke(egui::Stroke::new(1.0, t.field_border)).show(ui, |ui| {
        ui.set_width(ui.available_width());
        {
            ui.add(egui::Label::new(RichText::new(format!("Downloads {}: {}.", comp::size_text(total), names.join(", "))).size(11.5).color(t.text)).wrap());
            let space = match &free {
                Some((f, drive)) if fits => format!("{} free on {}: enough room.", comp::size_text(*f), short_drive(drive)),
                Some((f, drive)) => format!(
                    "Not enough space: {} has {} free. Free up space, choose another folder in AI Add-ons, or get them one at a time.",
                    drive,
                    comp::size_text(*f)
                ),
                None => String::new(),
            };
            if !space.is_empty() {
                let r = ui.add(egui::Label::new(RichText::new(&space).size(11.0).color(if fits { t.text_dim } else { t.danger })).wrap());
                app.auto.add("addons.recommended.space", r.rect, &space);
            }
            ui.horizontal(|ui| {
                let mut button = egui::Button::new(RichText::new("Download").strong());
                if fits {
                    button = button.fill(t.accent);
                }
                let r = ui.add_enabled(fits, button);
                app.auto.add("addons.recommended.confirm", r.rect, "Download");
                if r.clicked() {
                    *queue = Some(rec.iter().map(|v| v.id.to_string()).collect());
                }
                let b = ui.button("Back");
                app.auto.add("addons.recommended.back", b.rect, "Back");
                if b.clicked() {
                    d.confirm = false;
                }
            });
        }
    });
}

/// The models folder, its free space and Change folder….
fn folder_line(app: &mut EffectcraftApp, ui: &mut Ui, t: &Tokens, c: &Cache, change: &mut bool) {
    let text = match &c.folder {
        Some((path, Some(free), drive)) => format!("Saved in {path} · {} free on {}", comp::size_text(*free), short_drive(drive)),
        Some((path, None, _)) => format!("Saved in {path}"),
        None => "No folder to save add-ons in yet: choose one.".to_string(),
    };
    ui.horizontal_wrapped(|ui| {
        let r = ui.add(egui::Label::new(RichText::new(&text).size(11.5).color(t.text_dim)).wrap());
        app.auto.add("addons.folder", r.rect, &text);
        let b = ui.small_button("Change folder…").on_hover_text("Keep the AI add-ons in another folder (for example on a drive with more room)");
        app.auto.add("addons.folder.change", b.rect, "Change folder…");
        *change = b.clicked();
    });
}

/// After the models folder changed: the manager looks in the new one.
fn sync_folders(app: &EffectcraftApp) {
    #[cfg(not(target_arch = "wasm32"))]
    {
        let Some(m) = manager() else { return };
        let cfg = app.session.config.as_ref().and_then(|c| c.dir());
        let rt = effectcraft_aibridge::runtime::Runtime::locate(cfg.as_deref());
        if rt.models_dir == m.folders().models {
            return;
        }
        let exe = std::env::current_exe().ok().and_then(|e| e.parent().map(std::path::Path::to_path_buf));
        let local = std::env::var_os("LOCALAPPDATA").filter(|v| !v.is_empty()).map(std::path::PathBuf::from);
        m.set_folders(effectcraft_aibridge::setup::components::folders_for(&rt, cfg.as_deref(), exe.as_deref(), local.as_deref()));
    }
    #[cfg(target_arch = "wasm32")]
    let _ = app;
}

// ---------------------------------------------------------------------------------------------
// the chip and the message's button
// ---------------------------------------------------------------------------------------------

/// Every frame, over the window: while downloads run, a small chip (bottom right) with their
/// progress that opens AI Add-ons; and a Download button beside a status message or toast that
/// says an add-on is missing.
pub fn overlay(app: &mut EffectcraftApp, ui: &mut Ui, full: Rect) {
    let Some(c) = cache(ui.ctx(), false) else { return };
    let t = app.tokens;
    if let Some(text) = queued_text(&c.views) {
        let f = c
            .views
            .iter()
            .find_map(|v| match &v.state {
                State::Downloading { done, total, .. } | State::Verifying { done, total, .. } => Some(percent(*done, *total)),
                _ => None,
            })
            .unwrap_or(0.0);
        let label = format!("⬇ {text}");
        let galley = ui.painter().layout_no_wrap(label.clone(), Tokens::ui(11.5), t.text);
        let size = galley.size() + vec2(20.0, 12.0);
        let r = Rect::from_min_size(egui::pos2(full.max.x - size.x - 16.0, full.max.y - size.y - 30.0), size);
        let p = ui.painter();
        p.rect_filled(r, 10.0, t.panel_bg);
        p.rect_filled(Rect::from_min_max(r.left_bottom() - vec2(0.0, 3.0), egui::pos2(r.min.x + r.width() * f, r.max.y)), 2.0, t.accent);
        p.rect_stroke(r, 10.0, egui::Stroke::new(1.0, t.field_border), egui::StrokeKind::Inside);
        p.galley(r.min + vec2(10.0, 6.0), galley, t.text);
        app.auto.add("addons.chip", r, &text);
        let resp = ui.interact(r, egui::Id::unique("addons-chip"), egui::Sense::click()).on_hover_text("Open AI Add-ons");
        if resp.clicked() {
            open(app, Mode::Manager);
        }
    }
    // The message's Download button, right of it.
    let Some(toast) = app.auto.elements.iter().find(|e| e.id == "toast").cloned() else { return };
    let Some(id) = component_for_message(&toast.label) else { return };
    let Some((v, along, _)) = target(&c, id) else { return };
    let look = present(&v, &along, Style::Feature);
    let Some(b) = look.button.filter(|b| b.enabled && look.shown != Shown::Ready) else { return };
    let label =
        if b.act == Act::Download { format!("Get {} ({})", v.name, b.label.trim_start_matches("Download (").trim_end_matches(')')) } else { b.label.clone() };
    let w = ui.painter().layout_no_wrap(label.clone(), Tokens::ui(12.0), t.text).size().x + 20.0;
    let rect = toast_button_rect(toast.rect, w, full);
    let r = ui.put(rect, egui::Button::new(RichText::new(&label).color(Color32::WHITE)).fill(t.accent));
    app.auto.add(&format!("toast.addons.{}", v.id), rect, &label);
    if r.clicked() {
        let ids: Vec<String> = along.iter().map(|a| a.id.to_string()).collect();
        let ctx = ui.ctx().clone();
        perform(app, &ctx, b.act, v.id, &ids);
        app.ui.status.clear();
        open(app, Mode::Manager);
    }
}

/// Where a message's Download button goes: right of the message when it fits on screen, else
/// under the message's right end (a long message centred on a narrow window), kept inside `full`.
fn toast_button_rect(toast: [f32; 4], w: f32, full: Rect) -> Rect {
    let [x, y, tw, th] = toast;
    let h = th.clamp(22.0, 30.0);
    let right = egui::pos2(x + tw + 6.0, y);
    let min = if right.x + w <= full.max.x - 8.0 { right } else { egui::pos2(x + tw - w, y + th + 4.0) };
    let min_x = min.x.min(full.max.x - 8.0 - w).max(full.min.x + 8.0);
    Rect::from_min_size(egui::pos2(min_x, min.y), vec2(w, if min == right { th } else { h }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_toast_download_button_stays_on_screen() {
        let full = Rect::from_min_size(egui::Pos2::ZERO, vec2(1366.0, 768.0));
        // A short message: the button sits right of it.
        let r = toast_button_rect([583.0, 60.0, 200.0, 28.0], 180.0, full);
        assert_eq!(r.min, egui::pos2(789.0, 60.0));
        // The longest message (744 wide, centred) on 1366 and on a 1000-wide window.
        for width in [1366.0_f32, 1000.0, 800.0] {
            let full = Rect::from_min_size(egui::Pos2::ZERO, vec2(width, 768.0));
            let tw = (width - 56.0).clamp(120.0, 720.0) + 24.0;
            let r = toast_button_rect([width / 2.0 - tw / 2.0, 60.0, tw, 44.0], 240.0, full);
            assert!(r.max.x <= width - 8.0 + 0.01 && r.min.x >= 8.0, "{width}: {r:?}");
        }
    }

    fn view(id: &'static str, state: State) -> View {
        View {
            id,
            name: if id == "runtime" { "AI libraries" } else { "Auto captions" },
            what_for: "Turns speech into captions.",
            features: &[],
            commands: &[],
            tier: Tier::Recommended,
            licence: None,
            needs: &[],
            state,
            download_bytes: 1_600_000_000,
            installed_bytes: 1_600_000_000,
            remaining_bytes: 1_600_000_000,
            needed_bytes: 2_100_000_000,
            free_bytes: Some(212_000_000_000),
            fits: true,
            drive: Some("drive D:".into()),
            from_bundle: false,
            partial: false,
            variant: None,
        }
    }

    #[test]
    fn an_offer_names_the_size_and_the_free_space() {
        let l = present(&view("captions", State::NotInstalled), &[], Style::Feature);
        assert_eq!(l.shown, Shown::Offer);
        assert_eq!(l.button, Some(Btn { act: Act::Download, label: "Download (1.6 GB)".into(), enabled: true }));
        assert_eq!(l.lines, vec![(Tone::Dim, "Needs 1.6 GB · 212.0 GB free on D:".into())]);
    }

    #[test]
    fn what_comes_along_is_named_and_added_to_the_size() {
        let mut rt = view("runtime", State::NotInstalled);
        rt.remaining_bytes = 1_900_000_000;
        let l = present(&view("captions", State::NotInstalled), &[rt], Style::Feature);
        assert_eq!(l.button.map(|b| b.label), Some("Download (3.5 GB)".into()));
        assert!(l.lines.iter().any(|(_, s)| s == "Also gets AI libraries (1.9 GB), which it needs."), "{:?}", l.lines);
    }

    #[test]
    fn no_room_disables_the_button_with_the_sentence() {
        let mut v = view("captions", State::NotInstalled);
        (v.fits, v.free_bytes) = (false, Some(900_000_000));
        let l = present(&v, &[], Style::Feature);
        assert_eq!(l.shown, Shown::NoRoom);
        assert!(!l.button.as_ref().is_some_and(|b| b.enabled));
        let (tone, text) = &l.lines[0];
        assert_eq!(*tone, Tone::Bad);
        assert_eq!(
            text,
            "Not enough space: Auto captions needs 2.1 GB free (the files plus room to spare), but drive D: has 900 MB free. Free up space or choose another folder in AI Add-ons."
        );
    }

    #[test]
    fn progress_shows_percent_sizes_step_and_cancel() {
        let l =
            present(&view("captions", State::Downloading { done: 720_000_000, total: 1_600_000_000, file: "model.safetensors".into() }), &[], Style::Feature);
        assert_eq!(l.shown, Shown::Busy);
        let (f, text) = l.progress.clone().unwrap();
        assert!((f - 0.45).abs() < 1e-3);
        assert_eq!(text, "Downloading 45 % · 720 MB of 1.6 GB");
        assert_eq!(l.secondary.map(|b| b.act), Some(Act::Cancel));
        assert!(present(&view("x", State::Verifying { done: 1, total: 2, file: "f".into() }), &[], Style::Feature).progress.unwrap().1.starts_with("Checking"));
        assert!(present(&view("x", State::Extracting { file: "enc.onnx".into() }), &[], Style::Feature).progress.unwrap().1.starts_with("Unpacking"));
        // Waiting while the AI libraries download: their progress, named.
        let rt = View { name: "AI libraries", ..view("runtime", State::Downloading { done: 1_000_000, total: 4_000_000, file: "a".into() }) };
        assert_eq!(present(&view("captions", State::Queued), &[rt], Style::Feature).progress.unwrap().1, "AI libraries: Downloading 25 % · 1.0 MB of 4.0 MB");
    }

    #[test]
    fn failures_retry_and_unavailable_has_no_button() {
        let l = present(&view("captions", State::Failed { message: "the download was cut off".into() }), &[], Style::Feature);
        assert_eq!((l.shown, l.button.map(|b| b.act)), (Shown::Failed, Some(Act::Retry)));
        assert_eq!(l.lines[0].1, "Failed: the download was cut off");
        let l = present(&view("captions", State::Unavailable { reason: "no NVIDIA card".into() }), &[], Style::Feature);
        assert_eq!((l.shown, l.button, l.secondary), (Shown::Unavailable, None, None));
        assert_eq!(l.lines[0].1, "Not available: no NVIDIA card");
    }

    #[test]
    fn installed_reads_by_place_and_only_the_manager_removes() {
        let mut v = view("upscale", State::Installed);
        v.licence = Some("Free for personal, non-commercial use only.");
        let g = present(&v, &[], Style::Guide);
        assert_eq!((g.shown, g.lines[0].1.as_str(), g.secondary), (Shown::Ready, "✓ Included", None));
        assert!(g.lines.iter().any(|(_, s)| s.contains("non-commercial")));
        let m = present(&v, &[], Style::Manager);
        assert_eq!(m.secondary.map(|b| b.act), Some(Act::Remove));
        assert_eq!(present(&v, &[], Style::Feature).lines[0].1, "✓ Installed");
        // What came with Hollistic reads Included in AI Add-ons, without Remove.
        v.from_bundle = true;
        let m = present(&v, &[], Style::Manager);
        assert_eq!((m.lines[0].1.as_str(), m.secondary), ("✓ Included", None));
    }

    /// regression: a downloaded add-on showed "Included" in the guide.
    #[test]
    fn the_guide_says_included_only_for_bundled_add_ons() {
        let mut v = view("translate", State::Installed);
        assert_eq!(installed_label(&v), "Installed");
        v.from_bundle = true;
        assert_eq!(installed_label(&v), "Included");
    }

    #[test]
    fn bundled_copies_say_no_download() {
        let mut v = view("faces", State::NotInstalled);
        (v.remaining_bytes, v.from_bundle) = (0, true);
        assert_eq!(present(&v, &[], Style::Feature).button.map(|b| b.label), Some("Set up (no download)".into()));
    }

    #[test]
    fn messages_lead_to_their_component() {
        let c = comp::component("captions").unwrap();
        assert_eq!(component_for_message(&format!("captions.generate: {}", comp::needs_download_text(c))), Some("captions"));
        assert_eq!(component_for_message("Voice isolation needs its models (DeepFilterNet3) (unknown model \"dfn3-enc\")"), Some("voice-isolation"));
        assert_eq!(component_for_message("AI Upscale: the AI runtime isn't set up"), Some("runtime"));
        assert_eq!(component_for_message("could not open the file"), None);
        assert_eq!(component_for_message("AI Upscale: compact not installed or not running (Help ▸ AI Add-ons)"), Some("upscale"));
        assert_eq!(component_for_message("Speaker finder needs a download first (Help ▸ AI Add-ons; ecapa-voxceleb)"), Some("speakers"));
        // A file id inside a longer word doesn't count.
        assert_eq!(component_for_message("mms-fa-extra"), None);
    }

    #[test]
    fn the_queue_line_sums_what_is_left() {
        let a = view("captions", State::Downloading { done: 600_000_000, total: 1_600_000_000, file: "m".into() });
        let mut b = view("runtime", State::Queued);
        b.remaining_bytes = 200_000_000;
        assert_eq!(queued_text(&[a.clone(), b]).as_deref(), Some("Downloading 2 add-ons · 1.2 GB left"));
        assert_eq!(queued_text(&[a]).as_deref(), Some("Downloading Auto captions · 1.0 GB left"));
        assert_eq!(queued_text(&[view("x", State::Installed)]), None);
    }

    #[test]
    fn errors_lose_the_command_name() {
        assert_eq!(plain_error("setup.download: Auto captions needs 2 GB"), "Auto captions needs 2 GB");
        assert_eq!(plain_error("disk: full"), "disk: full");
    }
}
