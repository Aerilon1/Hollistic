//! The second AI GPU: which card a long AI job runs on.
//!
//! The process-wide [`MlHost`] is the primary (CUDA device 0, the RTX 5060 Ti that also runs the
//! editor, previews, export and NVENC). With two NVIDIA cards ([`crate::cards`]) it owns a
//! [`Router`] and a second host whose worker sees only the other card (`CUDA_VISIBLE_DEVICES` =
//! its UUID). The primary forwards a request there when [`choose`] says so; everything else —
//! and every request of a host without a router (one card, tests) — runs where it ran before.
//!
//! - **What moves**: requests with a label ([`crate::sched::Sched`]) of the commands in
//!   [`kind_of`], never a `viewer`-class one. The frame steps (depth, upscale / restore, interp)
//!   stay: their render-cache keys hold the worker's identity, read before a request goes.
//! - **One feature, one host**: the choice is per label and holds while that label has requests in
//!   flight, a keep / pin under its name, or for [`LINGER`] after its last request ([`State`]), so
//!   one captions run or one cutout pass never split.
//! - **Back to the primary** ([`choose`]): no second card, Primary only, a missing second (no exe
//!   for it, a failed start, kernels on the CPU, [`MAX_CRASHES`] crashes), Generative Fill's lease,
//!   the label's out-of-memory in the last [`OOM_COOLDOWN`], a second busy with another label, or
//!   [`auto_second`] off for the kind under Auto (a named card overrides it).
//! - **Generative Fill** plans every card itself: one decision per fill ([`Router::fill_hold`]):
//!   an idle second is leased (its worker stopped, nothing routes there), a busy one is left out
//!   of the fill's plan by its device ordinal ([`Router::fill_skip`]).
//!
//! One lock ([`Router::state`]) covers the decision, the in-flight count and the lease.

use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use std::sync::{Arc, Mutex, MutexGuard, Weak};
use std::time::{Duration, Instant};

use crate::cards::Card;
use crate::worker::MlHost;

/// `primary` keeps every AI job on the primary card whatever the setting says (the regress GPU
/// tier's children set it: its references are the 5060 Ti's).
pub const ENV_JOBS_GPU: &str = "EFFECTCRAFT_AI_JOBS_GPU";
/// The least memory a card needs for Auto to send it jobs ("≥ 8 GB": an 8 GB card lists 8188 MiB
/// or so).
pub const MIN_SECOND_VRAM: u64 = 7_900 << 20;
/// How long a feature keeps its card after its last request.
pub const LINGER: Duration = Duration::from_secs(60);
/// How long a label's out-of-memory on the second keeps it on the primary.
pub const OOM_COOLDOWN: Duration = Duration::from_secs(5 * 60);
/// Crashes of the second worker in a session after which it counts as missing.
pub const MAX_CRASHES: u32 = 2;
/// Review: crashes reported this close together are one (a worker's death fails every request it
/// had in flight).
pub const CRASH_SAME: Duration = Duration::from_secs(5);
/// Job ids of host `n` in the merged queue view are `id + (n << OFFSET_SHIFT)` (the primary is 0,
/// the second 1).
pub const OFFSET_SHIFT: u32 = 48;
/// The second host's number ([`OFFSET_SHIFT`]).
pub const SECOND_HOST: u64 = 1;
/// The main worker build's kernel target (the sm75 build serves the other cards).
pub const MAIN_ARCH: &str = "sm_120a";

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// AI Engine ▸ AI jobs GPU.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Mode {
    Auto,
    Primary,
    /// The card with this PCI bus id and name (no match: Auto).
    Card {
        name: String,
        bus: String,
    },
}

impl Mode {
    /// From the settings' strings (`auto` / `primary` / `card`); `None` (no session applied its
    /// settings, e.g. a bench) and anything unknown: as noted.
    pub fn parse(s: Option<&effectcraft_render::ai::AiJobsGpu>) -> Mode {
        let Some(s) = s else { return Mode::Primary };
        match s.mode.trim() {
            "primary" => Mode::Primary,
            "card" if !s.bus.trim().is_empty() => Mode::Card { name: s.name.trim().to_string(), bus: s.bus.trim().to_ascii_lowercase() },
            _ => Mode::Auto,
        }
    }
}

/// What a routable command belongs to (the [`auto_second`] table).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Kind {
    /// recognise, align, transcribe.
    Captions,
    /// preload, similarity, speakerEmbed.
    Speech,
    /// cutoutPropagate.
    Cutout,
    /// enhance, separate.
    Enhance,
}

/// The kind of command `cmd` (its wire name), when it may run on the second card.
pub fn kind_of(cmd: &str) -> Option<Kind> {
    match cmd {
        "recognise" | "align" | "transcribe" => Some(Kind::Captions),
        "preload" | "similarity" | "speakerEmbed" => Some(Kind::Speech),
        "cutoutPropagate" => Some(Kind::Cutout),
        "enhance" | "separate" => Some(Kind::Enhance),
        _ => None,
    }
}

/// Under Auto, whether a kind goes to the second card (the plan's item 4 verdict; a named card
/// overrides it).
pub fn auto_second(kind: Kind) -> bool {
    match kind {
        Kind::Captions | Kind::Speech | Kind::Cutout | Kind::Enhance => true,
    }
}

/// Where a request runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)] // Ord, Hash
pub enum Target {
    Primary,
    Second,
}

/// The card the main worker will run on, before it has said: the first one `visible`
/// names (its `CUDA_VISIBLE_DEVICES` from `EFFECTCRAFT_ML_CUDA_VISIBLE_DEVICES`: a `GPU-…` UUID or
/// an index in bus order, the order the worker is started with), else the lowest bus. `None`: no
/// NVIDIA card listed (or `visible` names none of them).
pub fn expected_primary(cards: &[Card], visible: Option<&str>) -> Option<usize> {
    let first = visible.and_then(|v| v.split(',').map(str::trim).find(|s| !s.is_empty()));
    match first {
        Some(v) if v.to_ascii_uppercase().starts_with("GPU-") => cards.iter().position(|c| c.uuid.eq_ignore_ascii_case(v)),
        Some(v) => v.parse::<usize>().ok().filter(|i| *i < cards.len()),
        None => (!cards.is_empty()).then_some(0),
    }
}

/// The AI device the editor plans for until the worker's `hello` names its own:
/// [`expected_primary`]'s card, its memory as `EFFECTCRAFT_EMULATE` reports it; no NVIDIA card:
/// the processor (`cuda` false).
pub fn expected_device(cards: &[Card], visible: Option<&str>, e: &effectcraft_ml_protocol::emulate::Emulation) -> effectcraft_render::ai::AiDevice {
    match expected_primary(cards, visible).and_then(|i| cards.get(i)) {
        Some(c) => effectcraft_render::ai::AiDevice {
            gpu: Some(c.name.clone()),
            cuda: true,
            vram_total: Some(e.vram(effectcraft_ml_protocol::Vram { total: c.vram_total, free: c.vram_total }).total).filter(|v| *v > 0),
        },
        None => effectcraft_render::ai::AiDevice { gpu: None, cuda: false, vram_total: None },
    }
}

/// The cards the worker sees: `EFFECTCRAFT_ML_CUDA_VISIBLE_DEVICES`, else an inherited
/// `CUDA_VISIBLE_DEVICES`.
fn worker_visible() -> Option<String> {
    crate::runtime::worker_visible_devices(std::env::var_os(crate::runtime::WORKER_DEVICES_VAR))
        .or_else(|| std::env::var_os("CUDA_VISIBLE_DEVICES").filter(|v| !v.is_empty()))
        .and_then(|v| v.into_string().ok())
}

/// Until the worker says, the editor plans for the card it will run on (variants,
/// models and budgets chosen before it starts follow that card, not the editor's).
/// `primary` (the main worker's host) will start on the CPU (its CUDA DLLs are
/// missing): the editor plans for the processor, not the card.
fn plan_for(cards: &[Card], primary: &Weak<MlHost>) {
    if effectcraft_render::ai::ai_device().is_none() {
        let cpu = primary.upgrade().and_then(|h| h.cpu_reason());
        let d = match &cpu {
            Some(_) => effectcraft_render::ai::AiDevice { gpu: None, cuda: false, vram_total: None },
            None => expected_device(cards, worker_visible().as_deref(), &effectcraft_ml_protocol::emulate::Emulation::active()),
        };
        let on = match (&cpu, d.gpu.as_deref()) {
            (Some(why), _) => format!("the processor ({why})"),
            (None, Some(g)) => g.to_string(),
            (None, None) => "the processor (no NVIDIA card)".into(),
        };
        log::info!("AI jobs GPU: planning for {on} until the AI helper starts");
        effectcraft_render::ai::set_ai_device(Some(d));
    }
}

/// List the cards on a thread of its own and [`plan_for`] them (routing off).
pub fn predict_device_in_background(primary: Weak<MlHost>) {
    let spawned = std::thread::Builder::new().name("ai-gpu-plan".into()).spawn(move || plan_for(&crate::cards::list().0, &primary));
    if let Err(e) = spawned {
        log::warn!("AI jobs GPU: could not list the cards: {e}");
    }
}

/// The primary card in `cards` (sorted by bus): the one whose UUID the main worker reported, else
/// the lowest bus (CUDA device 0 under `CUDA_DEVICE_ORDER=PCI_BUS_ID`).
pub fn primary_index(cards: &[Card], primary_uuid: Option<&str>) -> Option<usize> {
    if let Some(u) = primary_uuid
        && let Some(i) = cards.iter().position(|c| c.uuid.eq_ignore_ascii_case(u))
    {
        return Some(i);
    }
    (!cards.is_empty()).then_some(0)
}

/// The card long jobs go to under `mode`: a named card when it is there (its bus id and name both
/// match) and isn't the primary; else (Auto, or a stale name) the largest other card with at least
/// [`MIN_SECOND_VRAM`]. `None`: one card, Primary only, or no other card big enough.
/// And `None` when the main worker runs its models on the CPU (`primary_cpu`: its
/// CUDA DLLs are missing or its kernels failed): the second worker would be a CPU worker under
/// the card's name.
pub fn second_index(mode: &Mode, cards: &[Card], primary: Option<usize>, primary_cpu: bool) -> Option<usize> {
    if *mode == Mode::Primary || cards.len() < 2 || primary_cpu {
        return None;
    }
    if let Mode::Card { name, bus } = mode
        && let Some(i) = cards.iter().position(|c| c.bus.eq_ignore_ascii_case(bus) && c.name.trim() == name)
    {
        return (Some(i) != primary).then_some(i);
    }
    cards
        .iter()
        .enumerate()
        .filter(|(i, c)| Some(*i) != primary && c.vram_total >= MIN_SECOND_VRAM)
        .max_by(|(ia, a), (ib, b)| a.vram_total.cmp(&b.vram_total).then(ib.cmp(ia)))
        .map(|(i, _)| i)
}

/// Whether `mode` names `cards[second]` itself (then [`auto_second`] doesn't apply).
pub fn named(mode: &Mode, cards: &[Card], second: usize) -> bool {
    matches!(mode, Mode::Card { name, bus } if cards.get(second).is_some_and(|c| c.bus.eq_ignore_ascii_case(bus) && c.name.trim() == name))
}

/// Generative Fill's decision for a fill.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fill {
    /// The fill may use the second card: its worker is stopped and nothing routes there.
    Lease,
    /// The second card is busy: the fill's plan leaves out this device ordinal (the main worker's
    /// PCI order).
    Skip(u32),
}

/// What went wrong on the second ([`Router::failed`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Failure {
    Oom,
    /// The worker died with the request.
    Crash,
    /// Silence past the request's timeout.
    Timeout,
    /// It couldn't start, or it can't run its kernels on the card.
    Missing(String),
}

/// The router's mutable state (all under one lock).
#[derive(Debug, Default)]
pub struct State {
    /// Requests in flight per label, and where they run.
    /// Counted per (label, card): a split's label runs on both.
    pub in_flight: BTreeMap<(String, Target), usize>,
    /// The card a label chose and when it last used it.
    pub affinity: HashMap<String, (Target, Instant)>,
    /// A label's last out-of-memory on the second.
    pub oom: HashMap<String, Instant>,
    pub crashes: u32,
    /// When the last crash counted ([`CRASH_SAME`]).
    pub last_crash: Option<Instant>,
    /// Why the second can't be used this session.
    pub missing: Option<String>,
    /// Generative Fill's decision and how many holds share it.
    pub fill: Option<Fill>,
    pub fill_holds: usize,
    /// The setting the choices in `affinity` were made under ([`State::settle`]).
    pub setting: Option<Mode>,
    /// The label of the job split across both cards now ([`crate::split`]): it
    /// claims the second for as long as it runs, with or without a request in flight.
    pub lease: Option<String>,
}

impl State {
    /// A changed AI jobs GPU setting ends each feature's held choice (a keep
    /// or [`LINGER`]): Speech Studio, whose keep lasts while it is open, stayed on the primary
    /// after the 2080 Ti was chosen by name. A request in flight finishes where it runs; its
    /// feature's choice ends once none is left.
    fn settle(&mut self, mode: &Mode) {
        if self.setting.as_ref() == Some(mode) {
            return;
        }
        let in_flight = &self.in_flight;
        // In flight is counted per (label, card).
        self.affinity.retain(|l, _| in_flight.iter().any(|((k, _), n)| k == l && *n > 0));
        if self.affinity.is_empty() {
            self.setting = Some(mode.clone());
        }
    }

    /// Whether `label`'s choice still holds ([`LINGER`]).
    fn live(&self, label: &str, held: bool, now: Instant) -> Option<Target> {
        let (t, at) = self.affinity.get(label)?;
        let busy = self.busy(label);
        (busy || held || now.saturating_duration_since(*at) < LINGER).then_some(*t)
    }

    /// Whether `label` has a request in flight on either card.
    pub(crate) fn busy(&self, label: &str) -> bool {
        self.in_flight.iter().any(|((l, _), n)| l == label && *n > 0)
    }

    /// Whether a label other than `label` has requests on the second.
    /// Or holds the split lease.
    pub(crate) fn second_busy_with_other(&self, label: &str) -> bool {
        self.in_flight.iter().any(|((l, t), n)| l != label && *t == Target::Second && *n > 0) || self.lease.as_deref().is_some_and(|l| l != label)
    }

    /// Whether any label holds the second (in flight or within its choice).
    /// A split lease holds it for its whole life.
    pub(crate) fn second_claimed(&self, now: Instant, held: &dyn Fn(&str) -> bool) -> bool {
        self.lease.is_some() || self.affinity.keys().any(|l| self.live(l, held(l), now) == Some(Target::Second))
    }

    /// The labels running on the second (in flight there, or the split's).
    pub(crate) fn on_second(&self) -> Vec<String> {
        let mut v: Vec<String> = self.in_flight.iter().filter(|((_, t), n)| *t == Target::Second && **n > 0).map(|((l, _), _)| l.clone()).collect();
        if let Some(l) = &self.lease
            && !v.contains(l)
        {
            v.push(l.clone());
        }
        v
    }
}

/// The second card as the decision sees it.
#[derive(Clone, Copy, Debug)]
pub struct Facts<'a> {
    pub second: Option<&'a Card>,
    /// The setting names that card ([`named`]).
    pub named: bool,
    /// A worker build that runs on it is there.
    pub exe_ok: bool,
}

/// Where a request of command `cmd` under `label` runs (see the module docs). `held`: a keep or
/// pin under `label` is held.
pub fn choose(st: &State, f: &Facts<'_>, cmd: &str, label: &str, viewer: bool, held: bool, now: Instant) -> Target {
    let Some(kind) = kind_of(cmd) else { return Target::Primary };
    if viewer || label.is_empty() || f.second.is_none() || !f.exe_ok || st.missing.is_some() || st.fill == Some(Fill::Lease) {
        return Target::Primary;
    }
    if let Some(t) = st.live(label, held, now) {
        return t;
    }
    if st.oom.get(label).is_some_and(|at| now.saturating_duration_since(*at) < OOM_COOLDOWN) {
        return Target::Primary;
    }
    if !f.named && !auto_second(kind) {
        return Target::Primary;
    }
    if st.second_busy_with_other(label) {
        return Target::Primary;
    }
    Target::Second
}

/// Whether a worker build runs on a card of compute capability `cc`: the main build (sm_120a) on
/// its own cards, else the sm75 build when it is there; unknown: the host's own choice decides.
pub fn exe_fits(cc: Option<(u32, u32)>, sm75_there: bool) -> bool {
    match cc {
        Some(cc) if effectcraft_ml_protocol::kernels::kernel_arch_fits(cc, MAIN_ARCH) => true,
        Some(cc) => sm75_there && effectcraft_ml_protocol::kernels::kernel_arch_fits(cc, crate::worker_pick::SM75_ARCH),
        None => true,
    }
}

/// Why routing is off in this process (`None`: it may route): an explicit worker or card pin, a
/// `CUDA_VISIBLE_DEVICES` the app inherited (its device ordinals then differ from the listed
/// cards'), or [`ENV_JOBS_GPU`]` = primary`.
pub fn disabled_by(var: &dyn Fn(&str) -> Option<std::ffi::OsString>) -> Option<&'static str> {
    let set = |k: &str| var(k).is_some_and(|v| !v.is_empty());
    if var(ENV_JOBS_GPU).is_some_and(|v| v.to_string_lossy().trim().eq_ignore_ascii_case("primary")) {
        Some(ENV_JOBS_GPU)
    } else if set("EFFECTCRAFT_ML_WORKER") {
        Some("EFFECTCRAFT_ML_WORKER")
    } else if set(crate::runtime::WORKER_DEVICES_VAR) {
        Some(crate::runtime::WORKER_DEVICES_VAR)
    } else if set("CUDA_VISIBLE_DEVICES") {
        Some("CUDA_VISIBLE_DEVICES")
    } else {
        None
    }
}

/// The card list: not read yet, or read.
#[derive(Clone, Debug, Default)]
struct Listing {
    cards: Option<Vec<Card>>,
}

/// A request's place in the router: registered in flight until dropped.
pub struct Ticket {
    pub(crate) router: Arc<Router>,
    pub(crate) label: String,
    pub(crate) target: Target,
    /// Sent on a split's lane ([`crate::split`]): its failure goes back to the
    /// split, not to an inline re-run, and the label's affinity stays.
    pub(crate) lane: bool,
}

impl Ticket {
    pub fn target(&self) -> Target {
        self.target
    }

    /// The request runs again on the primary (after [`Router::failed`]): it counts there now.
    pub fn to_primary(&mut self) {
        if self.target == Target::Primary {
            return;
        }
        let mut st = lock(&self.router.state);
        dec(&mut st, &self.label, self.target);
        inc(&mut st, &self.label, Target::Primary);
        st.affinity.insert(self.label.clone(), (Target::Primary, Instant::now()));
        self.target = Target::Primary;
    }
}

/// Per (label, card) (an earlier version kept one card per label and moved its whole count).
pub(crate) fn inc(st: &mut State, label: &str, t: Target) {
    *st.in_flight.entry((label.to_string(), t)).or_insert(0) += 1;
}

pub(crate) fn dec(st: &mut State, label: &str, t: Target) {
    let key = (label.to_string(), t);
    if let Some(n) = st.in_flight.get_mut(&key) {
        *n = n.saturating_sub(1);
        if *n == 0 {
            st.in_flight.remove(&key);
        }
    }
}

impl Drop for Ticket {
    fn drop(&mut self) {
        let mut st = lock(&self.router.state);
        dec(&mut st, &self.label, self.target);
        if let Some(a) = st.affinity.get_mut(&self.label) {
            a.1 = Instant::now();
        }
    }
}

/// Generative Fill's hold on its decision ([`Router::fill_hold`]).
pub struct FillHold {
    router: Arc<Router>,
}

impl Drop for FillHold {
    fn drop(&mut self) {
        let mut st = lock(&self.router.state);
        st.fill_holds = st.fill_holds.saturating_sub(1);
        if st.fill_holds == 0 {
            st.fill = None;
        }
    }
}

/// The primary's router (see the module docs).
pub struct Router {
    /// The decision's state; one lock for the choice, the in-flight counts and the lease.
    pub(crate) state: Mutex<State>,
    listing: Mutex<Listing>,
    /// The host whose worker runs on the second card.
    pub(crate) second: Arc<MlHost>,
    /// The located main worker exe (the sm75 build sits beside it).
    exe: Option<PathBuf>,
    /// The primary host (its worker's card, its keeps and pins).
    primary: Weak<MlHost>,
    /// Tests set the setting here instead of the process-wide one.
    #[cfg(test)]
    pub(crate) mode: Mutex<Option<Mode>>,
}

impl Router {
    /// A router for `primary` with `second` as the second card's host and `exe` as the main worker.
    /// The cards are listed later ([`Router::set_cards`], or [`Router::list_in_background`]).
    pub fn new(primary: &Arc<MlHost>, second: Arc<MlHost>, exe: Option<PathBuf>) -> Arc<Router> {
        Arc::new(Router {
            state: Mutex::default(),
            listing: Mutex::default(),
            second,
            exe,
            primary: Arc::downgrade(primary),
            #[cfg(test)]
            mode: Mutex::new(None),
        })
    }

    /// Read the cards on a thread of its own ([`crate::cards::list`]).
    pub fn list_in_background(self: &Arc<Self>) {
        let me = Arc::downgrade(self);
        let spawned = std::thread::Builder::new().name("ai-gpu-list".into()).spawn(move || {
            let (cards, took) = crate::cards::list();
            let names: Vec<String> = cards.iter().map(|c| format!("{} ({}, {} GB)", c.name, c.bus, c.vram_total >> 30)).collect();
            log::info!("AI jobs GPU: {} card(s) in {} ms: {}", cards.len(), took.as_millis(), names.join("; "));
            plan_for(&cards, &me.upgrade().map_or_else(Weak::new, |r| r.primary.clone()));
            if let Some(r) = me.upgrade() {
                r.set_cards(cards);
            }
        });
        if let Err(e) = spawned {
            log::warn!("AI jobs GPU: could not list the cards: {e}");
        }
    }

    /// The listed cards (the listing thread, tests).
    pub fn set_cards(&self, cards: Vec<Card>) {
        lock(&self.listing).cards = Some(cards);
    }

    fn cards(&self) -> Option<Vec<Card>> {
        lock(&self.listing).cards.clone()
    }

    pub(crate) fn mode(&self) -> Mode {
        #[cfg(test)]
        if let Some(m) = lock(&self.mode).clone() {
            return m;
        }
        Mode::parse(effectcraft_render::ai::ai_jobs_gpu().as_ref())
    }

    /// The main worker's card UUID, when its worker said.
    fn primary_uuid(&self) -> Option<String> {
        self.primary.upgrade().and_then(|p| p.card_uuid())
    }

    /// The cards, the primary's index and the second's (with whether it is named), now.
    pub(crate) fn resolve(&self) -> Option<(Vec<Card>, Option<usize>, Option<(usize, bool)>)> {
        let cards = self.cards()?;
        let mode = self.mode();
        // Before the worker says, the card it is pinned to.
        let expected = expected_primary(&cards, worker_visible().as_deref()).and_then(|i| cards.get(i)).map(|c| c.uuid.clone());
        let p = primary_index(&cards, self.primary_uuid().or(expected).as_deref());
        let cpu = self.primary.upgrade().is_some_and(|h| h.on_cpu());
        let s = second_index(&mode, &cards, p, cpu).map(|i| (i, named(&mode, &cards, i)));
        Some((cards, p, s))
    }

    /// The primary card as listed (`None`: not listed yet, or no NVIDIA card).
    pub fn primary_card(&self) -> Option<Card> {
        let (cards, p, _) = self.resolve()?;
        p.and_then(|i| cards.get(i).cloned())
    }

    /// The second card now (`None`: none).
    pub fn second_card(&self) -> Option<Card> {
        let (cards, _, s) = self.resolve()?;
        s.and_then(|(i, _)| cards.get(i).cloned())
    }

    pub(crate) fn sm75_there(&self) -> bool {
        self.exe.as_deref().and_then(crate::worker_pick::sm75_beside).is_some()
    }

    /// Whether a keep or pin of the primary is held under `label`.
    pub(crate) fn held(&self, label: &str) -> bool {
        self.primary.upgrade().is_some_and(|p| p.holds(label))
    }

    /// Decide where a request of `cmd` under `label` runs and register it in flight there (one
    /// lock). `None`: not a routable request (it runs on the primary, as before).
    /// Review: before the cards are listed it runs on the primary and still registers there, so a
    /// run begun then (the session's first AI job starts the listing) stays there.
    pub fn begin(self: &Arc<Self>, cmd: &str, label: &str, viewer: bool) -> Option<Ticket> {
        kind_of(cmd)?;
        if label.is_empty() {
            return None;
        }
        let (cards, _, s) = self.resolve().unwrap_or_default();
        let card = s.and_then(|(i, n)| cards.get(i).map(|c| (c.clone(), n)));
        let held = self.held(label);
        let mode = self.mode();
        let mut st = lock(&self.state);
        st.settle(&mode);
        let exe_ok = card.as_ref().is_some_and(|(c, _)| exe_fits(c.compute_cap, self.sm75_there()));
        let facts = Facts { second: card.as_ref().map(|(c, _)| c), named: card.as_ref().is_some_and(|(_, n)| *n), exe_ok };
        let target = choose(&st, &facts, cmd, label, viewer, held, Instant::now());
        inc(&mut st, label, target);
        st.affinity.insert(label.to_string(), (target, Instant::now()));
        drop(st);
        if target == Target::Second
            && let Some((c, _)) = card
        {
            self.second.set_card(c);
        }
        Some(Ticket { router: self.clone(), label: label.to_string(), target, lane: false })
    }

    /// Where a request under `label` of `cmd` would run now, without registering it.
    pub fn predict(&self, cmd: &str, label: &str) -> Target {
        let Some((cards, _, s)) = self.resolve() else { return Target::Primary };
        let card = s.and_then(|(i, n)| cards.get(i).map(|c| (c.clone(), n)));
        let held = self.held(label);
        let mode = self.mode();
        let mut st = lock(&self.state);
        st.settle(&mode);
        let exe_ok = card.as_ref().is_some_and(|(c, _)| exe_fits(c.compute_cap, self.sm75_there()));
        let facts = Facts { second: card.as_ref().map(|(c, _)| c), named: card.as_ref().is_some_and(|(_, n)| *n), exe_ok };
        choose(&st, &facts, cmd, label, false, held, Instant::now())
    }

    /// A request under `t` failed on the second with `f` (the caller runs it again on the primary
    /// unless the user cancelled it).
    pub fn failed(&self, t: &Ticket, f: &Failure) {
        let mut st = lock(&self.state);
        match f {
            Failure::Oom => {
                st.oom.insert(t.label.clone(), Instant::now());
            }
            // Review: the requests one death failed report it together ([`CRASH_SAME`]).
            Failure::Crash if st.last_crash.is_some_and(|at| at.elapsed() < CRASH_SAME) => {}
            Failure::Crash => {
                st.last_crash = Some(Instant::now());
                st.crashes += 1;
                if st.crashes >= MAX_CRASHES && st.missing.is_none() {
                    st.missing = Some(format!("the second AI worker crashed {} times this session", st.crashes));
                }
            }
            Failure::Timeout => {}
            Failure::Missing(why) => {
                if st.missing.is_none() {
                    st.missing = Some(why.clone());
                }
            }
        }
        log::warn!("AI jobs GPU: {} on the second card: {f:?}; it runs on the primary card", t.label);
        // A split's share: the split decides where it runs again.
        if !t.lane {
            st.affinity.insert(t.label.clone(), (Target::Primary, Instant::now()));
        }
    }

    /// The second can't be used this session (its kernels fell back to the CPU, say).
    pub fn mark_missing(&self, why: String) {
        let mut st = lock(&self.state);
        if st.missing.is_none() {
            log::warn!("AI jobs GPU: {why}; every AI job runs on the primary card");
            st.missing = Some(why);
        }
    }

    /// Generative Fill's decision for a whole fill, held until the guard drops: an idle second is
    /// leased (and its worker stopped after the lock), a claimed one skipped. `None`: no second
    /// card (the fill plans as before).
    /// Review: before the cards are listed the fill is leased (nothing runs on another card yet;
    /// the list may name one the fill plans on), with nothing to leave out of its plan.
    pub fn fill_hold(self: &Arc<Self>) -> Option<FillHold> {
        let ordinal = match self.resolve() {
            Some((_, _, s)) => Some(u32::try_from(s?.0).ok()?),
            None => None,
        };
        let held = |l: &str| self.held(l);
        let mode = self.mode();
        let mut st = lock(&self.state);
        st.settle(&mode);
        let stop = if st.fill_holds == 0 {
            let fill = match ordinal {
                Some(o) if st.second_claimed(Instant::now(), &held) => Fill::Skip(o),
                _ => Fill::Lease,
            };
            st.fill = Some(fill);
            fill == Fill::Lease && ordinal.is_some()
        } else {
            false
        };
        st.fill_holds += 1;
        drop(st);
        if stop {
            log::info!("AI jobs GPU: Generative Fill takes the second card; its worker stops until the fill ends");
            self.second.stop();
        }
        Some(FillHold { router: self.clone() })
    }

    /// The device ordinals the fill running now leaves out of its plan.
    pub fn fill_skip(&self) -> Vec<u32> {
        match lock(&self.state).fill {
            Some(Fill::Skip(o)) => vec![o],
            _ => vec![],
        }
    }

    /// The view for `ai.gpus` and the AI Engine panel. Never waits.
    pub fn view(&self) -> effectcraft_render::ai::GpusView {
        use effectcraft_render::ai::{GpuCard, GpusView};
        let Some((cards, p, s)) = self.resolve() else { return GpusView { state: "listing the cards…".into(), ..GpusView::default() } };
        let card = |i: usize, c: &Card| GpuCard {
            name: c.name.clone(),
            bus: c.bus.clone(),
            uuid: c.uuid.clone(),
            vram_total: c.vram_total,
            compute_cap: c.compute_cap.map(|(a, b)| format!("{a}.{b}")),
            primary: Some(i) == p,
        };
        let st = lock(&self.state);
        let second = s.and_then(|(i, _)| cards.get(i).map(|c| card(i, c)));
        let running = st.on_second(); // And the split's label
        let exe_ok = s.and_then(|(i, _)| cards.get(i)).is_none_or(|c| exe_fits(c.compute_cap, self.sm75_there()));
        let state = if self.mode() == Mode::Primary {
            "Primary only: every AI job runs on the primary card".to_string()
        } else if cards.len() < 2 {
            "one card: every AI job runs on it".to_string()
        } else if second.is_none() {
            "no other card with 8 GB or more: every AI job runs on the primary card".to_string()
        } else if !exe_ok {
            "the sm_75 worker build is missing: every AI job runs on the primary card".to_string()
        } else if let Some(m) = &st.missing {
            format!("{m}: every AI job runs on the primary card")
        } else if st.fill == Some(Fill::Lease) {
            "Generative Fill is using it".to_string()
        } else {
            self.second.status().summary()
        };
        let splits = crate::split::splitting_kinds();
        GpusView { listed: true, cards: cards.iter().enumerate().map(|(i, c)| card(i, c)).collect(), second, state, running, splits }
    }
}

#[cfg(test)]
#[path = "route_tests.rs"]
mod tests;
