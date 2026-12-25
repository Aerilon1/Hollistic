//! The second AI GPU's decision: card lists, the setting, the routing rules, the
//! lease, and the router's one lock.

use std::ffi::OsString;
use std::time::{Duration, Instant};

use super::*;
use crate::cards::{Card, parse};

const GB: u64 = 1 << 30;

fn card(index: u32, name: &str, bus: &str, gb: u64, cc: (u32, u32)) -> Card {
    Card { index, uuid: format!("GPU-{index:08x}-0000-0000-0000-000000000000"), name: name.into(), bus: bus.into(), vram_total: gb * GB, compute_cap: Some(cc) }
}

fn two() -> Vec<Card> {
    vec![card(0, "NVIDIA GeForce RTX 5060 Ti", "00000000:01:00.0", 16, (12, 0)), card(1, "NVIDIA GeForce RTX 2080 Ti", "00000000:05:00.0", 22, (7, 5))]
}

fn facts(c: &Card) -> Facts<'_> {
    Facts { second: Some(c), named: false, exe_ok: true }
}

/// regression: before the worker's `hello` the editor knew no AI card (or the
/// editor's own), so a 6 GB setup downloaded large-v3 and the small-card variants were never
/// picked. The expected card is the one the worker will be pinned to, its memory as emulated;
/// with no NVIDIA card, the processor.
#[test]
fn the_ai_card_is_known_before_the_worker_starts() {
    use effectcraft_ml_protocol::emulate::Emulation;
    let none = Emulation::default();
    // One 6 GB card.
    let small = vec![card(0, "NVIDIA GeForce GTX 1660", "00000000:01:00.0", 6, (7, 5))];
    let d = expected_device(&small, None, &none);
    assert_eq!((d.gpu.as_deref(), d.cuda, d.vram_total), (Some("NVIDIA GeForce GTX 1660"), true, Some(6 * GB)));
    // 16 GB + 22 GB: unpinned the first by bus; pinned by UUID or by index, that one.
    let cards = two();
    assert_eq!(expected_device(&cards, None, &none).vram_total, Some(16 * GB));
    assert_eq!(expected_device(&cards, Some(&cards[1].uuid), &none).gpu.as_deref(), Some("NVIDIA GeForce RTX 2080 Ti"));
    assert_eq!(expected_device(&cards, Some(&cards[0].uuid.to_lowercase()), &none).vram_total, Some(16 * GB));
    assert_eq!(expected_device(&cards, Some("1"), &none).vram_total, Some(22 * GB));
    // The emulation's memory, as the worker will report it.
    let six = Emulation::parse("vram=6").unwrap();
    assert_eq!(expected_device(&cards, Some(&cards[1].uuid), &six).vram_total, Some(6 * GB));
    // No NVIDIA card (or a pin to none of them): the processor, said plainly.
    for d in [expected_device(&[], None, &none), expected_device(&cards, Some("GPU-nope"), &none), expected_device(&cards, Some("7"), &none)] {
        assert_eq!((d.gpu, d.cuda, d.vram_total), (None, false, None));
    }
}

/// The nvidia-smi CSV (with and without `compute_cap`), `[N/A]`, a name with a comma, junk rows,
/// sorted by bus.
#[test]
fn the_card_list_parses_nvidia_smi() {
    let csv =
        "1, GPU-bbbb, NVIDIA GeForce RTX 2080 Ti, 00000000:05:00.0, 22528, 7.5\r\n0, GPU-aaaa, NVIDIA GeForce RTX 5060 Ti, 00000000:01:00.0, 16311, 12.0\r\n";
    let cards = parse(csv, true);
    assert_eq!(cards.len(), 2);
    assert_eq!((cards[0].uuid.as_str(), cards[0].compute_cap, cards[0].vram_total), ("GPU-aaaa", Some((12, 0)), 16311 << 20));
    assert_eq!((cards[1].name.as_str(), cards[1].bus.as_str()), ("NVIDIA GeForce RTX 2080 Ti", "00000000:05:00.0"));
    assert_eq!(cards[1].short_name(), "RTX 2080 Ti");
    let odd = parse("0, GPU-cccc, Tesla, a comma, 00000000:02:00.0, [N/A], [N/A]\nnot a row\n, GPU-x, a, b, 1, 2\n3, nope, a, b, 1, 2.0\n", true);
    assert_eq!(odd.len(), 1);
    assert_eq!((odd[0].name.as_str(), odd[0].vram_total, odd[0].compute_cap), ("Tesla, a comma", 0, None));
    let old = parse("0, GPU-aaaa, NVIDIA GeForce GTX 1660, 00000000:01:00.0, 6144\n", false);
    assert_eq!((old.len(), old[0].compute_cap, old[0].vram_total), (1, None, 6 * GB));
    assert!(parse("", true).is_empty());
}

/// The setting: unset (no session) and `primary` keep every job on the primary; `card` needs a bus.
#[test]
fn the_setting_parses() {
    use effectcraft_render::ai::AiJobsGpu;
    let s = |mode: &str, name: &str, bus: &str| Mode::parse(Some(&AiJobsGpu { mode: mode.into(), name: name.into(), bus: bus.into() }));
    assert_eq!(Mode::parse(None), Mode::Primary);
    assert_eq!(s("auto", "", ""), Mode::Auto);
    assert_eq!(s("primary", "", ""), Mode::Primary);
    assert_eq!(
        s("card", "NVIDIA GeForce RTX 2080 Ti", "00000000:05:00.0"),
        Mode::Card { name: "NVIDIA GeForce RTX 2080 Ti".into(), bus: "00000000:05:00.0".into() }
    );
    assert_eq!(s("card", "x", " "), Mode::Auto, "a card without a bus id is Auto");
    assert_eq!(s("something", "", ""), Mode::Auto);
}

/// One card, two cards, Primary only, a card under 8 GB, the primary by UUID, a named card, and a
/// stored card that no longer matches (moved to another slot, another card) → Auto.
#[test]
fn the_second_card_follows_the_setting() {
    let cards = two();
    let p = primary_index(&cards, None);
    assert_eq!(p, Some(0), "the lowest bus without a UUID");
    assert_eq!(primary_index(&cards, Some("gpu-00000001-0000-0000-0000-000000000000")), Some(1), "the main worker's UUID wins");
    assert_eq!(second_index(&Mode::Auto, &cards, p, false), Some(1));
    assert_eq!(second_index(&Mode::Auto, &cards, p, true), None, "the main worker runs on the CPU");
    assert_eq!(second_index(&Mode::Primary, &cards, p, false), None);
    assert_eq!(second_index(&Mode::Auto, &cards[..1], Some(0), false), None, "one card");
    assert_eq!(second_index(&Mode::Auto, &[], None, false), None);
    let small = vec![cards[0].clone(), card(1, "NVIDIA GeForce GTX 1660", "00000000:05:00.0", 6, (7, 5))];
    assert_eq!(second_index(&Mode::Auto, &small, Some(0), false), None, "Auto needs 8 GB");
    let gtx = Mode::Card { name: "NVIDIA GeForce GTX 1660".into(), bus: "00000000:05:00.0".into() };
    assert_eq!(second_index(&gtx, &small, Some(0), false), Some(1), "a named card is the user's choice");
    assert!(named(&gtx, &small, 1));
    let moved = Mode::Card { name: "NVIDIA GeForce RTX 2080 Ti".into(), bus: "00000000:09:00.0".into() };
    assert_eq!(second_index(&moved, &cards, p, false), Some(1), "a stale bus id falls back to Auto");
    assert!(!named(&moved, &cards, 1));
    let other = Mode::Card { name: "NVIDIA GeForce RTX 3090".into(), bus: "00000000:05:00.0".into() };
    assert_eq!(second_index(&other, &cards, p, false), Some(1), "another card in the slot: Auto");
    assert!(!named(&other, &cards, 1));
    let primary_named = Mode::Card { name: "NVIDIA GeForce RTX 5060 Ti".into(), bus: "00000000:01:00.0".into() };
    assert_eq!(second_index(&primary_named, &cards, p, false), None, "naming the primary is Primary only");
    let three = vec![cards[0].clone(), card(1, "A", "00000000:03:00.0", 12, (8, 6)), card(2, "B", "00000000:05:00.0", 24, (8, 6))];
    assert_eq!(second_index(&Mode::Auto, &three, Some(0), false), Some(2), "Auto takes the largest");
}

/// What moves: the long jobs' commands with a label, never a viewer request, never the frame steps
/// or Generative Fill.
#[test]
fn only_long_labelled_jobs_move() {
    let cards = two();
    let st = State::default();
    let now = Instant::now();
    let f = facts(&cards[1]);
    for cmd in ["recognise", "align", "transcribe", "preload", "similarity", "speakerEmbed", "cutoutPropagate", "enhance", "separate"] {
        assert_eq!(choose(&st, &f, cmd, "Feature", false, false, now), Target::Second, "{cmd}");
        assert_eq!(choose(&st, &f, cmd, "Feature", true, false, now), Target::Primary, "{cmd} as a viewer request");
        assert_eq!(choose(&st, &f, cmd, "", false, false, now), Target::Primary, "{cmd} without a label");
    }
    for cmd in ["interp", "upscale", "restore", "depth", "inpaint", "cutoutEmbed", "cutoutDecode", "matteRefine", "hello", "unload", "flow", "segment"] {
        assert_eq!(choose(&st, &f, cmd, "Feature", false, false, now), Target::Primary, "{cmd}");
    }
}

/// Primary when there is no second card, no worker build for it, it is missing, or leased.
#[test]
fn a_missing_or_leased_second_runs_on_the_primary() {
    let cards = two();
    let now = Instant::now();
    let none = Facts { second: None, named: false, exe_ok: true };
    assert_eq!(choose(&State::default(), &none, "recognise", "Auto Captions", false, false, now), Target::Primary);
    let no_exe = Facts { exe_ok: false, ..facts(&cards[1]) };
    assert_eq!(choose(&State::default(), &no_exe, "recognise", "Auto Captions", false, false, now), Target::Primary);
    let missing = State { missing: Some("crashed".into()), ..State::default() };
    assert_eq!(choose(&missing, &facts(&cards[1]), "recognise", "Auto Captions", false, false, now), Target::Primary);
    let leased = State { fill: Some(Fill::Lease), fill_holds: 1, ..State::default() };
    assert_eq!(choose(&leased, &facts(&cards[1]), "recognise", "Auto Captions", false, false, now), Target::Primary);
    let skipped = State { fill: Some(Fill::Skip(1)), fill_holds: 1, ..State::default() };
    assert_eq!(choose(&skipped, &facts(&cards[1]), "recognise", "Auto Captions", false, false, now), Target::Second, "a fill that left the card out");
    // The worker builds: sm_120a on its cards, sm75 for the rest when it is there.
    assert!(exe_fits(Some((12, 0)), false));
    assert!(!exe_fits(Some((7, 5)), false));
    assert!(exe_fits(Some((7, 5)), true));
    assert!(!exe_fits(Some((6, 1)), true), "below Turing nothing runs");
    assert!(exe_fits(None, false));
}

/// Busy with another feature → the primary; the same feature queues on the second; a feature keeps
/// its card while it has requests in flight, a keep / pin, or for LINGER after its last request.
#[test]
fn one_feature_keeps_one_card() {
    let cards = two();
    let f = facts(&cards[1]);
    let now = Instant::now();
    let mut st = State::default();
    st.in_flight.insert(("Auto Captions".into(), Target::Second), 1);
    st.affinity.insert("Auto Captions".into(), (Target::Second, now));
    assert_eq!(choose(&st, &f, "enhance", "Voice Isolation", false, false, now), Target::Primary, "busy with another feature");
    assert_eq!(choose(&st, &f, "align", "Auto Captions", false, false, now), Target::Second, "the same feature queues there");
    // Voice Isolation chose the primary (the second was busy): its enhance and separate stay there,
    // also after the captions ended.
    st.affinity.insert("Voice Isolation".into(), (Target::Primary, now));
    st.in_flight.clear();
    assert_eq!(choose(&st, &f, "separate", "Voice Isolation", false, false, now), Target::Primary, "within LINGER");
    let later = now + LINGER + Duration::from_secs(1);
    assert_eq!(choose(&st, &f, "separate", "Voice Isolation", false, true, later), Target::Primary, "held by a pin");
    assert_eq!(choose(&st, &f, "separate", "Voice Isolation", false, false, later), Target::Second, "free to choose again");
    st.in_flight.insert(("Voice Isolation".into(), Target::Primary), 1);
    assert_eq!(choose(&st, &f, "separate", "Voice Isolation", false, false, later), Target::Primary, "in flight");
}

/// An out-of-memory keeps the label on the primary for OOM_COOLDOWN; Auto's table doesn't apply to
/// a named card.
#[test]
fn an_oom_cools_down_and_a_named_card_overrides_auto() {
    let cards = two();
    let now = Instant::now();
    let mut st = State::default();
    st.oom.insert("Remove Background".into(), now);
    assert_eq!(choose(&st, &facts(&cards[1]), "cutoutPropagate", "Remove Background", false, false, now + LINGER * 2), Target::Primary);
    assert_eq!(
        choose(&st, &facts(&cards[1]), "cutoutPropagate", "Remove Background", false, false, now + OOM_COOLDOWN + Duration::from_secs(1)),
        Target::Second
    );
    assert_eq!(choose(&st, &facts(&cards[1]), "enhance", "Voice Isolation", false, false, now), Target::Second, "another label");
    for k in [Kind::Captions, Kind::Speech, Kind::Cutout, Kind::Enhance] {
        assert!(auto_second(k), "{k:?}: on until the GPU turn's verdict");
    }
}

/// An explicit pin or `EFFECTCRAFT_AI_JOBS_GPU=primary` turns routing off in the process.
#[test]
fn pins_and_the_override_turn_routing_off() {
    let env = |pairs: &'static [(&'static str, &'static str)]| move |k: &str| pairs.iter().find(|(n, _)| *n == k).map(|(_, v)| OsString::from(*v));
    assert_eq!(disabled_by(&env(&[])), None);
    assert_eq!(disabled_by(&env(&[("EFFECTCRAFT_AI_JOBS_GPU", "primary")])), Some(ENV_JOBS_GPU));
    assert_eq!(disabled_by(&env(&[("EFFECTCRAFT_AI_JOBS_GPU", "auto")])), None);
    assert_eq!(disabled_by(&env(&[("EFFECTCRAFT_ML_WORKER", "C:/w.exe")])), Some("EFFECTCRAFT_ML_WORKER"));
    assert_eq!(disabled_by(&env(&[("EFFECTCRAFT_ML_CUDA_VISIBLE_DEVICES", "GPU-a")])), Some("EFFECTCRAFT_ML_CUDA_VISIBLE_DEVICES"));
    assert_eq!(disabled_by(&env(&[("CUDA_VISIBLE_DEVICES", "1")])), Some("CUDA_VISIBLE_DEVICES"));
    assert_eq!(disabled_by(&env(&[("CUDA_VISIBLE_DEVICES", "")])), None, "empty is unset");
}

/// A router over two hosts that never start (no exe), with `cards` listed and `mode` set.
fn router(cards: Vec<Card>, mode: Mode) -> (Arc<MlHost>, Arc<Router>) {
    let rt = crate::runtime::Runtime::default();
    let primary = MlHost::shared(MlHost::new(rt.clone(), Err("no worker in this test".into())));
    let second = MlHost::shared(MlHost::new_second(rt, Err("no worker in this test".into())));
    // The worker builds beside each other (the sm75 one serves the 2080 Ti).
    let dir = std::env::temp_dir().join(format!("ec-route-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    let main = dir.join(crate::worker::exe_file_name());
    let _ = std::fs::write(&main, b"x");
    let _ = std::fs::write(dir.join(crate::worker_pick::sm75_file_name()), b"x");
    let r = Router::new(&primary, second, Some(main));
    r.set_cards(cards);
    *lock(&r.mode) = Some(mode);
    (primary, r)
}

/// The router: nothing routes before the cards are listed; a ticket counts in flight until it
/// drops; a failure sends the label to the primary; two crashes make the second missing.
#[test]
fn the_router_registers_and_fails_over() {
    let (_p, r) = router(two(), Mode::Auto);
    assert!(r.begin("interp", "AI frames", false).is_none(), "not routable");
    let mut t = r.begin("recognise", "Auto Captions", false).unwrap();
    assert_eq!(t.target(), Target::Second);
    assert_eq!(r.second.pinned_card().map(|c| c.bus), Some("00000000:05:00.0".to_string()), "the second host is pinned to the card");
    assert_eq!(r.begin("enhance", "Voice Enhance", false).unwrap().target(), Target::Primary, "busy with captions");
    assert_eq!(r.view().running, vec!["Auto Captions".to_string()]);
    r.failed(&t, &Failure::Crash);
    t.to_primary();
    assert_eq!(lock(&r.state).in_flight.get(&("Auto Captions".to_string(), Target::Primary)), Some(&1));
    drop(t);
    assert!(lock(&r.state).in_flight.is_empty());
    assert_eq!(r.predict("recognise", "Auto Captions"), Target::Primary, "the label stays where it re-ran");
    let t2 = r.begin("enhance", "Voice Isolation", false).unwrap();
    assert_eq!(t2.target(), Target::Second);
    lock(&r.state).last_crash = Some(Instant::now() - CRASH_SAME - Duration::from_secs(1)); // another death
    r.failed(&t2, &Failure::Crash);
    drop(t2);
    assert!(lock(&r.state).missing.as_deref().is_some_and(|m| m.contains("crashed 2 times")));
    assert_eq!(r.begin("cutoutPropagate", "Remove Background", false).unwrap().target(), Target::Primary, "missing for the session");
    let (_p, r) = router(two(), Mode::Primary);
    assert_eq!(r.begin("recognise", "Auto Captions", false).unwrap().target(), Target::Primary);
    assert!(r.view().state.contains("Primary only"));
    let (_p, r) = router(two()[..1].to_vec(), Mode::Auto);
    assert_eq!(r.begin("recognise", "Auto Captions", false).unwrap().target(), Target::Primary, "one card");
}

/// Review: before the card list is read (the first AI job of a session starts the listing), a
/// request runs on the primary and still registers there, and a fill still takes its lease: once the
/// list arrives, the run that began goes on where it started and nothing starts on the second card
/// while that fill may plan on it.
#[test]
fn before_the_card_list_requests_and_fills_still_register() {
    let (_p, r) = router(two(), Mode::Auto);
    *lock(&r.listing) = Listing::default();
    let t = r.begin("recognise", "Auto Captions", false).unwrap();
    assert_eq!(t.target(), Target::Primary, "no list yet: the primary, as before");
    let fill = r.fill_hold().unwrap();
    assert!(r.fill_skip().is_empty(), "nothing to leave out of the plan");
    r.set_cards(two());
    assert_eq!(r.begin("align", "Auto Captions", false).unwrap().target(), Target::Primary, "the captions run stays where it started");
    assert_eq!(r.begin("enhance", "Voice Isolation", false).unwrap().target(), Target::Primary, "the fill begun before the list holds the card");
    drop((fill, t));
    assert_eq!(r.begin("cutoutPropagate", "Remove Background", false).unwrap().target(), Target::Second, "free again after the fill");
    // A machine with one card: the fill's hold changes nothing it sends.
    let (_p, one) = router(two()[..1].to_vec(), Mode::Auto);
    *lock(&one.listing) = Listing::default();
    let h = one.fill_hold();
    assert!(one.fill_skip().is_empty());
    drop(h);
}

/// Review: one worker death fails every request in flight there (a captions pre-warm beside its
/// recognise): it is one crash, not one per request; a later one counts.
#[test]
fn one_crash_with_two_requests_in_flight_counts_once() {
    let (_p, r) = router(two(), Mode::Auto);
    let a = r.begin("preload", "Auto Captions", false).unwrap();
    let b = r.begin("recognise", "Auto Captions", false).unwrap();
    assert_eq!((a.target(), b.target()), (Target::Second, Target::Second));
    r.failed(&a, &Failure::Crash);
    r.failed(&b, &Failure::Crash);
    let st = lock(&r.state);
    assert_eq!((st.crashes, st.missing.is_none()), (1, true), "the same death");
    drop(st);
    lock(&r.state).last_crash = Some(Instant::now() - CRASH_SAME - Duration::from_secs(1));
    r.failed(&b, &Failure::Crash);
    assert!(lock(&r.state).missing.is_some(), "a second death");
}

/// Generative Fill: an idle second is leased for the whole fill (nothing routes there meanwhile);
/// a claimed one is skipped by its ordinal; the decision is made once per fill and ends with the
/// last hold.
#[test]
fn generative_fill_owns_the_second_card_only_when_it_is_idle() {
    let (_p, r) = router(two(), Mode::Auto);
    let hold = r.fill_hold().unwrap();
    assert_eq!(lock(&r.state).fill, Some(Fill::Lease));
    assert!(r.fill_skip().is_empty());
    assert_eq!(r.begin("recognise", "Auto Captions", false).unwrap().target(), Target::Primary, "leased");
    let inner = r.fill_hold().unwrap();
    drop(hold);
    assert_eq!(lock(&r.state).fill, Some(Fill::Lease), "a second hold shares the decision");
    drop(inner);
    assert_eq!(lock(&r.state).fill, None);
    assert_eq!(r.begin("align", "Auto Captions", false).unwrap().target(), Target::Primary, "the run stays where it started");
    // A cutout pass on the second (in flight, or within its LINGER): the fill leaves it out.
    let t = r.begin("cutoutPropagate", "Remove Background", false).unwrap();
    assert_eq!(t.target(), Target::Second);
    drop(t);
    let hold = r.fill_hold().unwrap();
    assert_eq!(r.fill_skip(), vec![1], "claimed within LINGER: skipped by its ordinal");
    assert_eq!(r.begin("cutoutPropagate", "Remove Background", false).unwrap().target(), Target::Second, "the pass goes on there");
    drop(hold);
    let (_p, one) = router(two()[..1].to_vec(), Mode::Auto);
    assert!(one.fill_hold().is_none(), "one card: the fill plans as before");
}

/// One lock covers the choice, the in-flight count and the lease: from many threads at once (every
/// ticket held until all have begun), a lease never coexists with a request registered on the
/// second, and two features never both take an idle second.
#[test]
fn the_choice_the_count_and_the_lease_share_one_lock() {
    for _ in 0..50 {
        let (_p, r) = router(two(), Mode::Auto);
        let labels = ["A", "B", "C", "D"];
        let gate = std::sync::Barrier::new(labels.len() + 1);
        let picks: Vec<(Target, bool)> = std::thread::scope(|s| {
            let mut hs = Vec::new();
            for l in labels {
                let (r, gate) = (r.clone(), &gate);
                hs.push(s.spawn(move || {
                    let t = r.begin("recognise", l, false).unwrap();
                    gate.wait();
                    let leased = lock(&r.state).fill == Some(Fill::Lease);
                    (t.target(), leased && t.target() == Target::Second)
                }));
            }
            let (r2, gate) = (r.clone(), &gate);
            hs.push(s.spawn(move || {
                let h = r2.fill_hold();
                gate.wait();
                drop(h);
                (Target::Primary, false)
            }));
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        assert!(picks.iter().filter(|(t, _)| *t == Target::Second).count() <= 1, "{picks:?}");
        assert!(!picks.iter().any(|(_, bad)| *bad), "a request on a leased second: {picks:?}");
    }
}

/// A Turing second card without the sm75 build beside the main exe stays unused (the main build
/// would run its models on the CPU there); the view says why.
#[test]
fn a_turing_second_needs_the_sm75_build() {
    let rt = crate::runtime::Runtime::default();
    let primary = MlHost::shared(MlHost::new(rt.clone(), Err("no worker in this test".into())));
    let second = MlHost::shared(MlHost::new_second(rt, Err("no worker in this test".into())));
    let r = Router::new(&primary, second, None);
    r.set_cards(two());
    *lock(&r.mode) = Some(Mode::Auto);
    assert_eq!(r.begin("recognise", "Auto Captions", false).unwrap().target(), Target::Primary);
    assert!(r.view().state.contains("sm_75 worker build is missing"), "{}", r.view().state);
    assert!(r.second.pinned_card().is_none(), "never pinned");
}

// ---------------------------------------------------------------- forwarding over fake workers

/// A primary and a second host over the proc tests' fake children (`second_env` for the second's),
/// routed by a router with the two cards listed and the 2080 Ti chosen by name.
fn pair(name: &'static str, mode: &'static str, second_env: Vec<(&'static str, String)>) -> (Arc<MlHost>, Arc<Router>, std::path::PathBuf) {
    let d = crate::worker::tests::scratch(name);
    let primary = MlHost::shared(crate::worker::tests::fake_host_env(mode, name, &d, vec![]));
    let second = MlHost::shared(crate::worker::tests::fake_host_env(mode, name, &d, second_env));
    let main = d.join(crate::worker::exe_file_name());
    let _ = std::fs::write(&main, b"x");
    let _ = std::fs::write(d.join(crate::worker_pick::sm75_file_name()), b"x");
    let r = Router::new(&primary, second, Some(main));
    r.set_cards(two());
    *lock(&r.mode) = Some(Mode::Card { name: "NVIDIA GeForce RTX 2080 Ti".into(), bus: "00000000:05:00.0".into() });
    primary.attach_router(&r);
    (primary, r, d)
}

fn enhance() -> effectcraft_ml_protocol::Command {
    effectcraft_ml_protocol::Command::Enhance(effectcraft_ml_protocol::EnhanceParams {
        input: "in.wav".into(),
        output: "out.wav".into(),
        engine: None,
        denoise: None,
        restore: None,
        chunks: None,
        chunk: None,
    })
}

fn pid_of(d: &effectcraft_ml_protocol::Done) -> u64 {
    d.result.get("pid").and_then(serde_json::Value::as_u64).unwrap_or(0)
}

const T: Duration = Duration::from_secs(30);

/// A labelled long job runs on the second card's worker; a viewer request and an unlabelled one on
/// the primary's; a merged queue id reaches the second.
#[test]
fn a_long_job_runs_on_the_second_worker() {
    let (primary, r, d) = pair("route-forward", "route", vec![]);
    let user = crate::sched::Sched::user("Voice Enhance");
    let a = primary.call_sched(&enhance(), &user, &mut |_| true, T).unwrap();
    let second_pid = u64::from(r.second.running_pid().unwrap());
    assert_eq!(pid_of(&a), second_pid, "on the second");
    assert!(primary.running_pid().is_none(), "the primary's worker never started");
    let viewer = crate::sched::Sched { class: crate::sched::Class::Viewer, rank: 0, label: "Voice Enhance".into() };
    let b = primary.call_sched(&enhance(), &viewer, &mut |_| true, T).unwrap();
    assert_eq!(pid_of(&b), u64::from(primary.running_pid().unwrap()), "a viewer request on the primary");
    let c = primary.call(&enhance(), &mut |_| true, T).unwrap();
    assert_eq!(pid_of(&c), u64::from(primary.running_pid().unwrap()), "no label: the primary");
    assert!(lock(&r.state).in_flight.is_empty(), "every ticket ended");
    // Cancel by a merged id: the second's ids are offset.
    assert!(primary.cancel_job((SECOND_HOST << OFFSET_SHIFT) + 7));
    assert!(!primary.cancel_job((5 << OFFSET_SHIFT) + 7), "no host 5");
    r.second.stop();
    // Review: a second-card id never reaches the primary's worker (it runs; the second doesn't).
    assert!(!primary.cancel_job((SECOND_HOST << OFFSET_SHIFT) + 7), "the second's id goes to the second only");
    assert!(primary.cancel_job(7), "a primary id reaches the primary");
    primary.stop();
    let _ = std::fs::remove_dir_all(&d);
}

/// Out of memory or a crash on the second: the call runs again on the primary; two crashes make the
/// second missing for the session.
#[test]
fn a_failed_call_on_the_second_runs_again_on_the_primary() {
    for case in ["oom", "die"] {
        let (primary, r, d) = pair(if case == "oom" { "route-oom" } else { "route-die" }, "route", vec![("EC_PROC_FAKE_ROUTE", case.to_string())]);
        let user = crate::sched::Sched::user("Voice Enhance");
        let a = primary.call_sched(&enhance(), &user, &mut |_| true, T).unwrap();
        assert_eq!(pid_of(&a), u64::from(primary.running_pid().unwrap()), "{case}: re-ran on the primary");
        let st = lock(&r.state);
        assert_eq!(st.affinity.get("Voice Enhance").map(|a| a.0), Some(Target::Primary), "{case}");
        if case == "oom" {
            assert!(st.oom.contains_key("Voice Enhance"));
        } else {
            assert_eq!(st.crashes, 1);
        }
        drop(st);
        if case == "die" {
            // Another feature: a second crash (a later death), then the second is missing.
            lock(&r.state).last_crash = Some(Instant::now() - CRASH_SAME - Duration::from_secs(1));
            let v = crate::sched::Sched::user("Voice Isolation");
            let _ = primary.call_sched(&enhance(), &v, &mut |_| true, T);
            assert!(lock(&r.state).missing.is_some(), "two crashes");
        }
        r.second.stop();
        primary.stop();
        let _ = std::fs::remove_dir_all(&d);
    }
}

/// A cancel is not a failure: nothing runs again on the primary, also when the second's worker
/// dies before it answers the cancel (review: `deaf-die`).
#[test]
fn a_cancelled_call_on_the_second_is_not_run_again() {
    for case in ["slow-die", "deaf-die"] {
        let (primary, r, d) =
            pair(if case == "slow-die" { "route-cancel" } else { "route-cancel-deaf" }, "route", vec![("EC_PROC_FAKE_ROUTE", case.to_string())]);
        let user = crate::sched::Sched::user("Voice Enhance");
        let e = primary.call_sched(&enhance(), &user, &mut |_| false, T);
        if case == "slow-die" {
            assert!(matches!(e, Err(crate::worker::MlError::Cancelled)), "{e:?}");
        }
        assert!(primary.running_pid().is_none(), "{case}: not run again on the primary ({e:?})");
        assert_eq!(lock(&r.state).crashes, 0, "{case}: a cancelled request's death isn't counted");
        r.second.stop();
        let _ = std::fs::remove_dir_all(&d);
    }
}

/// A submitted job that runs out of memory on the second is sent again to
/// the primary and finishes there; its ticket ends with it.
#[test]
fn a_submitted_job_that_fails_on_the_second_goes_on_on_the_primary() {
    let (primary, r, d) = pair("route-submit", "route", vec![("EC_PROC_FAKE_ROUTE", "oom".to_string())]);
    let mut job = primary.submit_sched(&enhance(), &crate::sched::Sched::user("Voice Enhance")).unwrap();
    let deadline = std::time::Instant::now() + T;
    let mut events = vec![];
    while !events.iter().any(effectcraft_ml_protocol::Event::is_final) && std::time::Instant::now() < deadline {
        events.extend(job.poll());
        std::thread::sleep(Duration::from_millis(10));
    }
    let done = events.iter().find_map(|e| match e {
        effectcraft_ml_protocol::Event::Done(d) => Some(pid_of(d)),
        _ => None,
    });
    assert_eq!(done, primary.running_pid().map(u64::from), "{events:?}");
    assert!(!events.iter().any(|e| matches!(e, effectcraft_ml_protocol::Event::Error(_))), "the second's error is not the job's: {events:?}");
    drop(job);
    assert!(lock(&r.state).in_flight.is_empty());
    r.second.stop();
    primary.stop();
    let _ = std::fs::remove_dir_all(&d);
}

/// Keeps and pins reach the second card's host too.
#[test]
fn keeps_and_pins_are_mirrored() {
    let (primary, r, d) = pair("route-mirror", "route", vec![]);
    let k = primary.keep_guard("Voice Enhance");
    let p = primary.pin_guard(["sidon-fe"], "Voice Enhance");
    assert_eq!(r.second.keepers(), vec!["Voice Enhance".to_string()]);
    assert_eq!(r.second.pins(), vec![("sidon-fe".to_string(), vec!["Voice Enhance".to_string()])]);
    assert!(primary.holds("Voice Enhance") && !primary.holds("Auto Captions"));
    drop((k, p));
    assert!(r.second.keepers().is_empty() && r.second.pins().is_empty());
    let _ = std::fs::remove_dir_all(&d);
}

/// The merged queue: the second's rows carry the card and offset ids; its running row runs beside
/// the primary's.
#[test]
fn the_queue_names_the_card_of_the_seconds_rows() {
    use effectcraft_render::ai::{QueueRow, QueueView};
    let row = |id: u64, label: &str| QueueRow { id, label: label.into(), command: "enhance".into(), class: "user".into(), ..QueueRow::default() };
    let p = QueueView { running: Some(row(3, "AI frames")), interp_waiting: 2, ..QueueView::default() };
    let s = QueueView { running: Some(row(4, "Auto Captions")), waiting: vec![row(5, "Voice Enhance")], interp_waiting: 2, ..QueueView::default() };
    let m = crate::queue::merge_second(p, s.clone(), "RTX 2080 Ti");
    assert_eq!(m.running.as_ref().map(|r| r.id), Some(3));
    let ids: Vec<(u64, String)> = m.waiting.iter().map(|r| (r.id, r.label.clone())).collect();
    let o = SECOND_HOST << OFFSET_SHIFT;
    assert_eq!(ids, vec![(o + 4, "Auto Captions · RTX 2080 Ti".to_string()), (o + 5, "Voice Enhance · RTX 2080 Ti".to_string())]);
    assert_eq!(m.interp_waiting, 2, "one count for both");
    let idle = crate::queue::merge_second(QueueView::default(), s, "RTX 2080 Ti");
    assert_eq!(idle.running.map(|r| r.id), Some(o + 4), "the second's running row when the primary runs nothing");
}

/// The second card's worker: pinned by UUID, its own logs and cost table (`-` stays off, a set
/// file gets a sibling, the default a `-2` file); its allowance a per-mille of its own card with
/// no editor share, RAM and CPU threads halved; Automatic `{}` untouched.
#[test]
fn the_second_workers_spawn_spec_and_allowance() {
    use effectcraft_ml_protocol::Allowance;
    let c = two()[1].clone();
    let logs = std::path::Path::new("C:/rt/logs");
    let base = || crate::proc::Spec::new("the ML worker", "w.exe", logs.join("ml-worker.stderr.log"));
    let get = |s: &crate::proc::Spec, k: &str| s.env.iter().find(|(n, _)| n.eq_ignore_ascii_case(k)).map(|(_, v)| v.to_string_lossy().into_owned());
    let s = crate::worker::second_spec(base(), logs, &c, None, Some(OsString::from("C:/Local")), false);
    assert_eq!(get(&s, "CUDA_VISIBLE_DEVICES").as_deref(), Some(c.uuid.as_str()));
    assert_eq!(s.log, logs.join("ml-worker-2.stderr.log"));
    assert_eq!(get(&s, "EFFECTCRAFT_ML_LOG").map(std::path::PathBuf::from), Some(logs.join("ml-worker-2.log")));
    assert_eq!(get(&s, "EFFECTCRAFT_ML_COSTS").map(std::path::PathBuf::from), Some(std::path::Path::new("C:/Local").join("Hollistic").join("ml-costs-2.json")));
    let e = crate::worker::second_spec(base(), logs, &c, None, Some(OsString::from("C:/Local")), true);
    assert!(get(&e, "EFFECTCRAFT_ML_COSTS").is_some_and(|v| v.ends_with("ml-costs-emulated-2.json")));
    let off = crate::worker::second_spec(base(), logs, &c, Some(OsString::from("-")), None, false);
    assert_eq!(get(&off, "EFFECTCRAFT_ML_COSTS").as_deref(), Some("-"));
    let set = crate::worker::second_spec(base(), logs, &c, Some(OsString::from("D:/scratch/costs.json")), None, false);
    assert_eq!(get(&set, "EFFECTCRAFT_ML_COSTS").map(std::path::PathBuf::from), Some(std::path::PathBuf::from("D:/scratch/costs-2.json")));
    assert_eq!(get(&crate::worker::second_spec(base(), logs, &c, None, None, false), "EFFECTCRAFT_ML_COSTS").as_deref(), Some("-"), "no table to clobber");
    // The allowance.
    assert_eq!(crate::worker::second_allowance(&Allowance::default(), Some(16 << 30)), Allowance::default(), "Automatic stays {{}}");
    let a =
        Allowance { vram: Some(8 << 30), editor_vram: Some(2 << 30), ram: Some(10 << 30), gpu_percent: Some(50), cpu_threads: Some(7), vram_permille: None };
    let s = crate::worker::second_allowance(&a, Some(16 << 30));
    assert_eq!((s.vram, s.vram_permille, s.editor_vram, s.ram, s.gpu_percent, s.cpu_threads), (None, Some(500), None, Some(5 << 30), Some(50), Some(4)));
    let p = crate::worker::split_allowance(&a);
    assert_eq!((p.vram, p.editor_vram, p.ram, p.cpu_threads), (a.vram, a.editor_vram, Some(5 << 30), Some(4)));
    assert_eq!(crate::worker::split_allowance(&Allowance { cpu_threads: Some(1), ..a }).cpu_threads, Some(1));
    let preset = Allowance { vram_permille: Some(700), ..Allowance::default() };
    assert_eq!(crate::worker::second_allowance(&preset, None).vram_permille, Some(700), "a per-mille stays one");
}

/// The transcript-precision guess is the card's the
/// recognise job would run on, before any worker said hello: the 2080 Ti's sm75 build (f16 Whisper)
/// under Auto, the 5060 Ti's (bf16: no tag) under Primary only.
#[test]
fn the_precision_guess_follows_the_card_the_job_goes_to() {
    let d = crate::worker::tests::scratch("route-precision");
    let main = d.join(crate::worker::exe_file_name());
    std::fs::write(&main, b"x").unwrap();
    std::fs::write(d.join(crate::worker_pick::sm75_file_name()), b"x").unwrap();
    let rt = crate::runtime::Runtime::default();
    let primary = MlHost::shared(MlHost::new(rt.clone(), Ok(main.clone())));
    let second = MlHost::shared(MlHost::new_second(rt, Ok(main.clone())));
    let r = Router::new(&primary, second, Some(main));
    r.set_cards(two());
    primary.attach_router(&r);
    *lock(&r.mode) = Some(Mode::Auto);
    assert_eq!(primary.whisper_precision_guess(crate::speech::RECOGNISE_LABEL), "f16", "Auto Captions goes to the 2080 Ti");
    *lock(&r.mode) = Some(Mode::Primary);
    assert_eq!(primary.whisper_precision_guess(crate::speech::RECOGNISE_LABEL), "", "Primary only: the 5060 Ti's bf16");
    let _ = std::fs::remove_dir_all(&d);
}
