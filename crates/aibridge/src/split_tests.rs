//! The split planner, the lease and the coordinator.

use std::sync::atomic::AtomicUsize;

use super::*;
use crate::cards::Card;
use crate::route::{Failure, State};
use crate::worker::MlHost;

const GB: u64 = 1 << 30;

fn card(index: u32, name: &str, bus: &str, gb: u64, cc: (u32, u32)) -> Card {
    Card { index, uuid: format!("GPU-{index:08x}-3454-0000-0000-000000000000"), name: name.into(), bus: bus.into(), vram_total: gb * GB, compute_cap: Some(cc) }
}

fn two() -> Vec<Card> {
    vec![card(0, "NVIDIA GeForce RTX 5060 Ti", "00000000:01:00.0", 16, (12, 0)), card(1, "NVIDIA GeForce RTX 2080 Ti", "00000000:05:00.0", 22, (7, 5))]
}

fn router(cards: Vec<Card>, mode: Mode) -> (Arc<MlHost>, Arc<Router>) {
    let rt = crate::runtime::Runtime::default();
    let primary = MlHost::shared(MlHost::new(rt.clone(), Err("no worker in this test".into())));
    let second = MlHost::shared(MlHost::new_second(rt, Err("no worker in this test".into())));
    let dir = std::env::temp_dir().join(format!("ec-split-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    let main = dir.join(crate::worker::exe_file_name());
    let _ = std::fs::write(&main, b"x");
    let _ = std::fs::write(dir.join(crate::worker_pick::sm75_file_name()), b"x");
    let r = Router::new(&primary, second, Some(main));
    r.set_cards(cards);
    *lock(&r.mode) = Some(mode);
    (primary, r)
}

fn lane(t: Target, spu: f64, cold: f64) -> LaneSpeed {
    LaneSpeed { target: t, secs_per_unit: spu, cold }
}

fn all_cuts(n: usize) -> Vec<usize> {
    (1..n).collect()
}

/// Equal speeds → half / half; the 2080 Ti 1.1× slower → its share smaller; one unit, no
/// weight, or no allowed cut → one share on its own choice.
#[test]
fn shares_follow_the_speeds() {
    let w = vec![1.0; 100];
    let p = lane(Target::Primary, 1.0, 0.0);
    let s = plan(&w, &all_cuts(100), p, lane(Target::Second, 1.0, 0.0), Target::Second);
    assert_eq!(s, vec![Share { target: Target::Primary, range: 0..50 }, Share { target: Target::Second, range: 50..100 }]);
    let slower = plan(&w, &all_cuts(100), p, lane(Target::Second, 1.1, 0.0), Target::Second);
    let second = slower.iter().find(|x| x.target == Target::Second).map(|x| x.range.len()).unwrap();
    assert!((45..50).contains(&second), "{slower:?}");
    let whole = |t| vec![Share { target: t, range: 0..1 }];
    assert_eq!(plan(&[1.0], &[], p, lane(Target::Second, 1.0, 0.0), Target::Second), whole(Target::Second));
    assert_eq!(plan(&w, &[], p, lane(Target::Second, 1.0, 0.0), Target::Primary).len(), 1, "no cut allowed");
    assert_eq!(plan(&[0.0, 0.0], &[1], p, p, Target::Primary), vec![Share { target: Target::Primary, range: 0..2 }], "nothing to do");
}

/// Only allowed cuts; weights, not counts, decide.
#[test]
fn cuts_are_respected_and_weights_count() {
    let w = vec![1.0; 10];
    let s = plan(&w, &[3, 8], lane(Target::Primary, 1.0, 0.0), lane(Target::Second, 1.0, 0.0), Target::Primary);
    assert!(matches!(s.as_slice(), [a, b] if a.range == (0..3) || a.range == (0..8)) && s[0].range.end == s[1].range.start, "{s:?}");
    let heavy = vec![9.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
    let s = plan(&heavy, &all_cuts(10), lane(Target::Primary, 1.0, 0.0), lane(Target::Second, 1.0, 0.0), Target::Primary);
    assert_eq!(s[0].range, 0..1, "the heavy first unit is a share alone: {s:?}");
}

/// A short job or a cold second card doesn't split: the split must beat the single card (here
/// the second, as Auto sends it there) by MIN_GAIN, cold starts included on both sides.
#[test]
fn a_short_job_or_a_cold_start_stays_on_one_card() {
    let w = vec![1.0; 10];
    let warm = lane(Target::Second, 1.0, 0.0);
    assert_eq!(plan(&w, &all_cuts(10), lane(Target::Primary, 1.0, 0.0), lane(Target::Second, 1.0, 9.0), Target::Primary).len(), 1, "cold second");
    assert_eq!(plan(&w, &all_cuts(10), lane(Target::Primary, 1.0, 9.0), warm, Target::Second).len(), 1, "the primary's own reload");
    assert_eq!(plan(&w, &all_cuts(10), lane(Target::Primary, 1.0, 8.3), warm, Target::Second).len(), 1, "saves 7 % only");
    assert_eq!(plan(&w, &all_cuts(10), lane(Target::Primary, 1.0, 4.0), warm, Target::Second).len(), 2, "saves 30 %");
    assert_eq!(plan(&vec![1.0; 100], &all_cuts(100), lane(Target::Primary, 1.0, 4.0), warm, Target::Second).len(), 2, "long enough");
    // Against the single card the router chose, not the faster one: a fast primary and a slow second
    // under Auto (single = second) splits even when the primary alone would beat the split.
    let s = plan(&w, &all_cuts(10), lane(Target::Primary, 0.5, 0.0), lane(Target::Second, 2.0, 0.0), Target::Second);
    assert_eq!(s.len(), 2, "{s:?}");
}

/// A share's measured speed replaces the prior in the next plan; junk measurements are ignored.
#[test]
fn a_learned_speed_beats_the_prior() {
    let uuid = "GPU-learn-3454";
    assert_eq!(learned(SplitKind::Align, uuid), None);
    record(SplitKind::Align, uuid, 0.0, 1.0);
    record(SplitKind::Align, uuid, 10.0, f64::NAN);
    assert_eq!(learned(SplitKind::Align, uuid), None);
    record(SplitKind::Align, uuid, 10.0, 5.0);
    assert_eq!(learned(SplitKind::Align, &uuid.to_ascii_uppercase()), Some(0.5));
    record(SplitKind::Align, uuid, 10.0, 15.0);
    assert_eq!(learned(SplitKind::Align, uuid), Some(1.0), "half the new one");
}

fn ok_facts() -> SplitFacts {
    SplitFacts { mode_auto: true, second_ok: true, frames: 0, forced: Some(true) }
}

/// The lease's rules: Auto only, a usable second, no frame requests in flight,
/// nothing missing, no fill, no other lease, no recent OOM, the second not busy with
/// another label, and the kind switched on.
#[test]
fn a_lease_needs_both_cards_free() {
    let now = Instant::now();
    let st = State::default();
    let k = SplitKind::Captions;
    assert!(may_split(&st, &ok_facts(), k, "Auto Captions", now));
    assert!(may_split(&st, &SplitFacts { forced: None, ..ok_facts() }, k, "Auto Captions", now), "Auto's table: on since the GPU turn");
    assert!(!may_split(&st, &SplitFacts { forced: None, ..ok_facts() }, SplitKind::Cutout, "Remove Background", now), "Auto's table: cutout unmeasured");
    assert!(!may_split(&st, &SplitFacts { forced: Some(false), ..ok_facts() }, k, "Auto Captions", now));
    assert!(!may_split(&st, &SplitFacts { mode_auto: false, ..ok_facts() }, k, "Auto Captions", now), "Primary only / a named card");
    assert!(!may_split(&st, &SplitFacts { second_ok: false, ..ok_facts() }, k, "Auto Captions", now));
    assert!(!may_split(&st, &SplitFacts { frames: 1, ..ok_facts() }, k, "Auto Captions", now), "a viewer / export request");
    assert!(!may_split(&st, &ok_facts(), k, "", now));
    let with = |f: &dyn Fn(&mut State)| {
        let mut s = State::default();
        f(&mut s);
        may_split(&s, &ok_facts(), k, "Auto Captions", now)
    };
    assert!(!with(&|s| s.missing = Some("gone".into())));
    assert!(!with(&|s| s.fill = Some(crate::route::Fill::Skip(1))));
    assert!(!with(&|s| s.lease = Some("Voice Isolation".into())));
    assert!(!with(&|s| {
        s.oom.insert("Auto Captions".into(), now);
    }));
    assert!(!with(&|s| {
        s.in_flight.insert(("Voice Isolation".into(), Target::Second), 1);
    }));
    assert!(with(&|s| {
        s.in_flight.insert(("Voice Isolation".into(), Target::Primary), 1);
    }));
    assert!(
        with(&|s| {
            s.in_flight.insert(("Auto Captions".into(), Target::Second), 1);
        }),
        "its own requests"
    );
}

/// While a lease is held the second card stays claimed with nothing in flight: Generative Fill
/// skips it (never stops its worker), other labels stay on the primary, `ai.gpus` names the
/// split; a lane request counts per (label, card); dropping the lease frees the card.
#[test]
fn the_lease_holds_the_second_card() {
    let (_p, r) = router(two(), Mode::Auto);
    lock(&r.state).lease = Some("Auto Captions".into());
    assert!(r.begin_lane("recognise", "Voice Isolation", 1).is_none(), "only the lease's label");
    assert!(r.begin_lane("interp", "Auto Captions", 1).is_none(), "not routable");
    let a = r.begin_lane("recognise", "Auto Captions", 1).unwrap();
    let b = r.begin_lane("recognise", "Auto Captions", 0).unwrap();
    {
        let st = lock(&r.state);
        assert_eq!(st.in_flight.get(&("Auto Captions".to_string(), Target::Second)), Some(&1));
        assert_eq!(st.in_flight.get(&("Auto Captions".to_string(), Target::Primary)), Some(&1));
    }
    r.failed(&a, &Failure::Oom);
    assert!(!lock(&r.state).affinity.contains_key("Auto Captions"), "a lane's failure leaves the label's card to the split");
    drop((a, b));
    assert!(lock(&r.state).in_flight.is_empty());
    assert_eq!(r.begin("enhance", "Voice Isolation", false).unwrap().target(), Target::Primary, "the split holds the second");
    assert_eq!(r.view().running, vec!["Auto Captions".to_string()]);
    let fill = r.fill_hold().unwrap();
    assert_eq!(r.fill_skip(), vec![1], "the fill leaves the card out instead of stopping its worker");
    drop(fill);
    lock(&r.state).lease = None;
    let fill = r.fill_hold().unwrap();
    assert!(r.fill_skip().is_empty(), "free again: the fill may lease it");
    drop(fill);
}

/// `Router::split` gives a lease once (with the single target), never under Primary only or a
/// named card; dropping it frees the label.
#[test]
fn split_takes_and_frees_the_lease() {
    let (_p, r) = router(two(), Mode::Primary);
    assert!(r.split(SplitKind::Captions, "Auto Captions").is_none(), "Primary only");
    let named = Mode::Card { name: "NVIDIA GeForce RTX 2080 Ti".into(), bus: "00000000:05:00.0".into() };
    let (_p, r) = router(two(), named);
    assert!(r.split(SplitKind::Captions, "Auto Captions").is_none(), "a named card runs the job alone");
    let (_p, r) = router(vec![two().remove(0)], Mode::Auto);
    assert!(r.split(SplitKind::Captions, "Auto Captions").is_none(), "one card");
    let (_p, r) = router(two(), Mode::Auto);
    // Review: Auto Captions splits since the GPU turn (`auto_split`; this branch was stale and passed
    // only while another test's viewer request refused the lease). Such a request in flight is
    // process-wide, so the lease is taken once none is.
    let take = |kind: SplitKind, label: &str| {
        for _ in 0..500 {
            while crate::worker::frames_in_flight() > 0 {
                std::thread::sleep(Duration::from_millis(5));
            }
            if let Some(l) = r.split(kind, label) {
                return Some(l);
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        None
    };
    if kind_on(SplitKind::Captions, forced_now()) {
        let l = take(SplitKind::Captions, "Auto Captions").expect("Auto: a lease");
        assert_eq!(l.single, Target::Second);
        assert!(r.split(SplitKind::Captions, "Auto Captions").is_none(), "one lease at a time");
        assert!(r.split(SplitKind::Sidon, "Voice Isolation").is_none(), "another label waits");
        drop(l);
        assert!(lock(&r.state).lease.is_none());
    } else {
        assert!(r.split(SplitKind::Captions, "Auto Captions").is_none(), "switched off");
    }
    if !kind_on(SplitKind::Cutout, forced_now()) {
        assert!(r.split(SplitKind::Cutout, "Remove Background").is_none(), "cutout stays off (not measured)");
    }
}

fn lease_for(r: &Arc<Router>) -> Lease {
    lock(&r.state).lease = Some("Test Split".into());
    Lease {
        router: r.clone(),
        label: "Test Split".into(),
        kind: SplitKind::Sidon,
        single: Target::Second,
        primary_uuid: "GPU-p-run".into(),
        second_uuid: "GPU-s-run".into(),
        second_running: true,
    }
}

/// The second share runs on its own thread under lane 1, the primary's on the caller's under
/// lane 0; results in share order.
#[test]
fn shares_run_on_their_lanes() {
    let (_p, r) = router(two(), Mode::Auto);
    let lease = lease_for(&r);
    let w = vec![1.0; 4];
    let shares = vec![Share { target: Target::Primary, range: 0..2 }, Share { target: Target::Second, range: 2..4 }];
    let out = run_shares(&lease, &w, &shares, &|_| true, &|t, range, _| Ok((t, range, effectcraft_render::ai::lane()))).unwrap();
    assert_eq!(out, vec![(Target::Primary, 0..2, Some(0)), (Target::Second, 2..4, Some(1))]);
    assert_eq!(effectcraft_render::ai::lane(), None, "the caller's lane is back");
    drop(lease);
    assert!(lock(&r.state).lease.is_none(), "dropping the lease frees the card");
}

/// GPU-turn fix: Auto Captions' alignment under the recognition's lease plans with the aligner's
/// speeds (seconds of speech) and learns them as its own, never as the recognition's (mel frames:
/// with those, a 20-minute alignment looked like 0.4 s and never split).
#[test]
fn a_step_of_another_kind_plans_and_learns_as_its_own() {
    let (_p, r) = router(two(), Mode::Auto);
    let mut lease = lease_for(&r);
    (lease.kind, lease.primary_uuid, lease.second_uuid) = (SplitKind::Captions, "GPU-p-align".into(), "GPU-s-align".into());
    let (p, _) = lease.lanes_of(SplitKind::Align, 0.0);
    assert_eq!(p.secs_per_unit, learned(SplitKind::Align, &lease.primary_uuid).unwrap_or(prior(SplitKind::Align).primary));
    let captions = learned(SplitKind::Captions, &lease.second_uuid);
    let shares = vec![Share { target: Target::Primary, range: 0..1 }, Share { target: Target::Second, range: 1..2 }];
    run_shares_of(SplitKind::Align, &lease, &[600.0, 600.0], &shares, &|_| true, &|_, _, _| {
        std::thread::sleep(Duration::from_millis(20));
        Ok(())
    })
    .unwrap();
    assert!(learned(SplitKind::Align, &lease.second_uuid).is_some());
    assert_eq!(learned(SplitKind::Captions, &lease.second_uuid), captions, "the recognition's speed is untouched");
}

/// GPU-turn fix: a card that ran a share of the kind this session pays no model load again (a
/// running second worker); a card that didn't, and a second worker not running, still do.
#[test]
fn a_warm_card_pays_no_load() {
    let (_p, r) = router(two(), Mode::Auto);
    let mut lease = lease_for(&r);
    (lease.kind, lease.primary_uuid, lease.second_uuid) = (SplitKind::Cutout, "GPU-p-warm".into(), "GPU-s-warm".into());
    let pr = prior(SplitKind::Cutout);
    let (p, s) = lease.lanes(2.0);
    assert_eq!((p.cold, s.cold), (2.0, pr.load), "cold: the primary's extra, the second's load");
    record(SplitKind::Cutout, "GPU-p-warm", 10.0, 1.0);
    record(SplitKind::Cutout, "GPU-s-warm", 10.0, 1.2);
    let (p, s) = lease.lanes(2.0);
    assert_eq!((p.cold, s.cold), (0.0, 0.0));
    lease.second_running = false;
    assert_eq!(lease.lanes(2.0).1.cold, pr.start + pr.load, "a stopped worker starts and loads again");
}

/// A second share that fails runs again on the primary after the primary's own share; a
/// cancelled job isn't run again; the progress never goes back.
#[test]
fn a_failed_second_share_runs_again_on_the_primary() {
    let (_p, r) = router(two(), Mode::Auto);
    let lease = lease_for(&r);
    let w = vec![1.0; 4];
    let shares = vec![Share { target: Target::Primary, range: 0..2 }, Share { target: Target::Second, range: 2..4 }];
    let order = Mutex::new(Vec::new());
    let seen = Mutex::new(Vec::<f64>::new());
    let out = run_shares(
        &lease,
        &w,
        &shares,
        &|f| {
            lock(&seen).push(f);
            true
        },
        &|t, range, progress| {
            progress(0.5);
            if t == Target::Second {
                std::thread::sleep(Duration::from_millis(150));
                lock(&order).push((t, range.start));
                return Err("out of memory".into());
            }
            lock(&order).push((t, range.start));
            Ok(range.start)
        },
    )
    .unwrap();
    assert_eq!(out, vec![0, 2]);
    assert_eq!(*lock(&order), vec![(Target::Primary, 0), (Target::Second, 2), (Target::Primary, 2)], "after the primary's own");
    let seen = lock(&seen).clone();
    assert!(seen.windows(2).all(|p| p[0] <= p[1]), "monotone: {seen:?}");
    assert_eq!(seen.last().copied(), Some(1.0));
    // A cancel reaches both and nothing runs again.
    let runs = AtomicUsize::new(0);
    let r2 = run_shares(&lease, &w, &shares, &|_| false, &|_, _, progress| {
        runs.fetch_add(1, Ordering::SeqCst);
        for _ in 0..50 {
            if !progress(0.1) {
                return Err(CANCELLED.to_string());
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        Ok(0)
    });
    assert_eq!(r2, Err(CANCELLED.to_string()));
    assert_eq!(runs.load(Ordering::SeqCst), 2, "no re-run after a cancel");
}

/// ENV_SPLIT parses on / off; anything else is Auto's table.
#[test]
fn the_switch_parses() {
    let v = |s: &'static str| move |k: &str| (k == ENV_SPLIT).then(|| std::ffi::OsString::from(s));
    assert_eq!(forced(&v("on")), Some(true));
    assert_eq!(forced(&v(" OFF ")), Some(false));
    assert_eq!(forced(&v("maybe")), None);
    assert_eq!(forced(&|_| None), None);
    assert!(kind_on(SplitKind::Cutout, Some(true)));
    assert!(!kind_on(SplitKind::Cutout, None), "unmeasured");
    assert!(kind_on(SplitKind::Captions, None) && kind_on(SplitKind::Align, None) && kind_on(SplitKind::Sidon, None), "the GPU turn's winners");
    assert!(!kind_on(SplitKind::Sidon, Some(false)));
}

// -- the GPU turn (live) -------------------------------------------------------------------------

/// Tests: [`ENV_SPLIT`] for this process (`None`: the environment's).
pub(crate) static FORCE: Mutex<Option<bool>> = Mutex::new(None);
/// Tests: the jobs [`run_shares`] ran across both cards.
pub(crate) static SPLITS: AtomicUsize = AtomicUsize::new(0);
/// Tests: each share [`run_shares`] ran (kind, card, units, weight, seconds, ok).
pub(crate) static SHARE_LOG: Mutex<Vec<(SplitKind, Target, usize, f64, f64, bool)>> = Mutex::new(Vec::new());

/// Live: the shares run since the last call, one line each.
pub(crate) fn live_shares() -> String {
    let mut log = lock(&SHARE_LOG);
    let out = log
        .iter()
        .map(|(k, t, n, w, s, ok)| format!("{} {t:?} {n} units {w:.0} in {s:.2} s{}", k.name(), if *ok { "" } else { " FAILED" }))
        .collect::<Vec<_>>()
        .join("; ");
    log.clear();
    out
}

/// Live (the GPU turn): a host on this machine's runtime (`EFFECTCRAFT_CONFIG_DIR`'s
/// `runtime.json`, else `%APPDATA%\Hollistic`'s, read only) routing through the router over
/// its cards once they are listed; `None` (skips) without models or a second card. The worker is
/// `EFFECTCRAFT_SPLIT_WORKER` (a CUDA build with `effectcraft-ml-worker-sm75.exe` beside it, picked
/// per card as the app does: leave `EFFECTCRAFT_ML_WORKER` unset), else the test build's.
pub(crate) fn live_two_cards() -> Option<(Arc<MlHost>, Arc<Router>)> {
    let config = std::env::var_os("EFFECTCRAFT_CONFIG_DIR")
        .map(std::path::PathBuf::from)
        .or_else(|| std::env::var_os("APPDATA").map(|a| std::path::PathBuf::from(a).join("Hollistic")))?;
    let rt = crate::runtime::Runtime::locate(Some(&config));
    rt.models_dir.as_ref()?;
    let exe = std::env::var_os("EFFECTCRAFT_SPLIT_WORKER").map(std::path::PathBuf::from).unwrap_or_else(crate::worker::tests::worker_exe);
    let host = MlHost::shared(MlHost::new(rt, Ok(exe)).choosing());
    crate::worker::install_router(&host);
    if let Err(e) = host.hello(Duration::from_secs(120)) {
        eprintln!("skipping: {e:?}");
        return None;
    }
    let r = host.router()?;
    // Automatic (the app's default; a test process has no setting, which reads as Primary only).
    live_set(&r, None, false);
    let t0 = Instant::now();
    while !r.view().listed && t0.elapsed() < Duration::from_secs(60) {
        std::thread::sleep(Duration::from_millis(200));
    }
    let v = r.view();
    if v.second.is_none() {
        eprintln!("skipping: no second card ({})", v.state);
        return None;
    }
    eprintln!("cards: {:?}; long jobs to {:?}", v.cards.iter().map(|c| c.name.as_str()).collect::<Vec<_>>(), v.second.map(|c| c.name));
    Some((host, r))
}

/// Live: where a run goes — `Some(Mode::Primary)` the 5060 Ti alone, `None` with `split` false
/// the Auto (the 2080 Ti alone), with `split` true both cards.
pub(crate) fn live_set(r: &Router, mode: Option<Mode>, split: bool) {
    *lock(&r.mode) = Some(mode.unwrap_or(Mode::Auto));
    *lock(&FORCE) = Some(split);
    // Each configuration starts from its own choice, not the last one's lingering card.
    let mut st = lock(&r.state);
    st.affinity.clear();
    st.oom.clear();
}

/// The median of `xs` (seconds).
pub(crate) fn median(mut xs: Vec<f64>) -> f64 {
    xs.sort_by(f64::total_cmp);
    xs.get(xs.len() / 2).copied().unwrap_or(f64::NAN)
}

/// Runs per configuration for the GPU turn's medians (`EFFECTCRAFT_SPLIT_RUNS`, default 1; one
/// warm-up run before them is not counted).
pub(crate) fn live_runs() -> usize {
    std::env::var("EFFECTCRAFT_SPLIT_RUNS").ok().and_then(|v| v.parse().ok()).filter(|n| *n > 0).unwrap_or(1)
}

/// The word error rate of `got` against `want` (words compared by their letters, lower case).
pub(crate) fn wer(want: &[String], got: &[String]) -> f64 {
    let key = |w: &String| w.to_lowercase().chars().filter(|c| c.is_alphanumeric() || *c == '\'').collect::<String>();
    let (a, b): (Vec<String>, Vec<String>) = (want.iter().map(key).collect(), got.iter().map(key).collect());
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for (i, x) in a.iter().enumerate() {
        let mut prev = row[0];
        row[0] = i + 1;
        for (j, y) in b.iter().enumerate() {
            let cur = row[j + 1];
            row[j + 1] = if x == y { prev } else { 1 + prev.min(row[j]).min(row[j + 1]) };
            prev = cur;
        }
    }
    row[b.len()] as f64 / a.len().max(1) as f64
}

#[test]
fn the_word_error_rate_counts_edits() {
    let w = |s: &str| s.split(' ').map(String::from).collect::<Vec<_>>();
    assert_eq!(wer(&w("a b c d"), &w("a b c d")), 0.0);
    assert_eq!(wer(&w("a b c d"), &w("A, b d")), 0.25);
    assert_eq!(wer(&w("a b c d"), &w("a x c d e")), 0.5);
}
