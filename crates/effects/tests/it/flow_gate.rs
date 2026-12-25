//! `flow_lib::get_or_compute` never waits for a gate its own thread holds.
//!
//! The per-pair gate is held across `compute`, which runs rayon work; a worker waiting there runs
//! other queued renders, and one asking for the same pair (or, with two workers, each for the
//! other's pair) locked a gate its own stack held. Every test runs the request on a watchdog
//! thread, so a regression fails instead of hanging the gate.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Barrier};
use std::time::{Duration, Instant};

use effectcraft_effects::flow_lib::{Backend, FlowReq, PairFlow, PairId, Quality, get_or_compute};
use effectcraft_flow::FlowField;

fn req() -> FlowReq {
    FlowReq::new(Quality::Good, Some((640, 360)))
}

fn flow() -> Option<(PairFlow, Backend)> {
    Some((PairFlow { field: FlowField::zero(8, 6), dissimilarity: 0.0 }, Backend::Cpu))
}

/// Run `f` on its own thread; fail (leaving it behind) when it doesn't finish in 20 s.
fn within_20s<T: Send + 'static>(what: &str, f: impl FnOnce() -> T + Send + 'static) -> T {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx.send(f());
    });
    rx.recv_timeout(Duration::from_secs(20)).unwrap_or_else(|_| panic!("{what}: deadlocked"))
}

/// A rayon worker waiting inside `compute` of pair A runs a queued job (another frame's render)
/// that asks for pair A again: it returns (computing the pair itself) instead of locking the gate
/// its own stack holds. Built as in `vapor_fluid_frames`: the job is queued on the worker that
/// holds the gate while the other worker is busy, so the waiting worker runs it itself.
#[test]
fn a_queued_job_asking_for_the_pair_its_worker_is_computing_returns() {
    let pair = PairId { source: 0x3274_0001, a: 1, b: 2, disk: false };
    let nested_done = Arc::new(AtomicBool::new(false));
    let n = nested_done.clone();
    within_20s("the same pair twice on one worker", move || {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap();
        let other_started = AtomicBool::new(false);
        pool.scope(|sc| {
            sc.spawn(|sc| {
                get_or_compute(&pair, &req(), Backend::Cpu, || {
                    rayon::join(
                        || {
                            // Wait until the other half runs on the other worker, then queue the
                            // nested request here: this worker runs it while it waits for that half.
                            let t0 = Instant::now();
                            while !other_started.load(Ordering::SeqCst) && t0.elapsed() < Duration::from_secs(10) {
                                std::thread::sleep(Duration::from_millis(1));
                            }
                            sc.spawn(|_| {
                                let got = get_or_compute(&pair, &req(), Backend::Cpu, flow);
                                assert!(got.is_some());
                                n.store(true, Ordering::SeqCst);
                            });
                        },
                        || {
                            other_started.store(true, Ordering::SeqCst);
                            std::thread::sleep(Duration::from_millis(300));
                        },
                    );
                    flow()
                })
                .expect("pair A");
            });
        });
    });
    assert!(nested_done.load(Ordering::SeqCst), "the nested request finished");
}

/// The rayon-free form: `compute` of pair A, on the thread holding its gate, asks for pair A.
#[test]
fn a_request_for_a_pair_from_inside_its_own_compute_returns() {
    let pair = PairId { source: 0x3274_0002, a: 1, b: 2, disk: false };
    let computed = Arc::new(AtomicUsize::new(0));
    let c = computed.clone();
    let inner_ok = within_20s("the same pair from inside its compute", move || {
        let inner_ok = Arc::new(AtomicBool::new(false));
        let i = inner_ok.clone();
        let outer = get_or_compute(&pair, &req(), Backend::Cpu, || {
            c.fetch_add(1, Ordering::SeqCst);
            let inner = get_or_compute(&pair, &req(), Backend::Cpu, || {
                c.fetch_add(1, Ordering::SeqCst);
                flow()
            });
            i.store(inner.is_some(), Ordering::SeqCst);
            flow()
        });
        outer.is_some() && inner_ok.load(Ordering::SeqCst)
    });
    assert!(inner_ok);
    assert!(computed.load(Ordering::SeqCst) >= 1);
}

/// Two threads each compute their own pair and, inside, ask for the other's: neither waits for
/// the gate the other holds.
#[test]
fn two_threads_asking_for_each_others_pair_do_not_deadlock() {
    let pair_a = PairId { source: 0x3274_0003, a: 1, b: 2, disk: false };
    let pair_b = PairId { source: 0x3274_0003, a: 3, b: 4, disk: false };
    let both_inside = Arc::new(Barrier::new(2));
    let run = |mine: PairId, other: PairId, both: Arc<Barrier>| {
        std::thread::spawn(move || {
            get_or_compute(&mine, &req(), Backend::Cpu, || {
                both.wait(); // each holds its own gate now
                let theirs = get_or_compute(&other, &req(), Backend::Cpu, flow);
                assert!(theirs.is_some());
                flow()
            })
            .is_some()
        })
    };
    let (ta, tb) = (run(pair_a, pair_b, both_inside.clone()), run(pair_b, pair_a, both_inside));
    let ok = within_20s("A inside B and B inside A", move || ta.join().unwrap() && tb.join().unwrap());
    assert!(ok);
}

/// The duplicate computation a held gate allows never leaves one key
/// serving two flows: the nested request (no gate) stores first, and the outer computation, which
/// finishes second with a different flow (a GPU fallback or a neural model can differ between two
/// runs), serves the stored one, as does every later lookup.
#[test]
fn a_duplicate_computation_finishing_second_serves_the_first_flow() {
    use effectcraft_effects::flow_lib::{lookup, pair_key};
    let pair = PairId { source: 0x3274_0004, a: 1, b: 2, disk: false };
    let flow_of = |d: f32| Some((PairFlow { field: FlowField::zero(8, 6), dissimilarity: d }, Backend::Cpu));
    let (outer, inner) = within_20s("the same pair from inside its compute", move || {
        let mut inner = None;
        let outer = get_or_compute(&pair, &req(), Backend::Cpu, || {
            inner = get_or_compute(&pair, &req(), Backend::Cpu, || flow_of(1.0)).map(|f| f.dissimilarity);
            flow_of(2.0)
        });
        (outer.map(|f| f.dissimilarity), inner)
    });
    assert_eq!(inner, Some(1.0));
    assert_eq!(outer, Some(1.0), "the outer request serves the flow stored first");
    let key = pair_key(pair.source, pair.a, pair.b, &req(), Backend::Cpu);
    assert_eq!(lookup(key, false).map(|f| f.dissimilarity), Some(1.0));
}

/// A rayon worker that took a part of the gate holder's own work (the
/// precomp frame its flow reads) and, inside it, asks for the same pair (another frame's render it
/// ran while waiting) holds no gate itself: it waits a bounded time, then computes the pair
/// without the gate, instead of waiting on a holder that waits for the part on its own stack (an
/// export froze with its CPU idle).
#[test]
fn a_worker_running_part_of_the_holders_work_does_not_wait_for_its_gate() {
    let pair = PairId { source: 0x2a2e_0001, a: 1, b: 2, disk: false };
    let ok = within_20s("a part of the holder's work asking for its pair", move || {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap();
        let stolen = AtomicBool::new(false);
        pool.install(|| {
            let mut part = None;
            let outer = get_or_compute(&pair, &req(), Backend::Cpu, || {
                rayon::join(
                    || {
                        // Let the other worker take the second half (the holder's part).
                        let t0 = Instant::now();
                        while !stolen.load(Ordering::SeqCst) && t0.elapsed() < Duration::from_secs(10) {
                            std::thread::sleep(Duration::from_millis(1));
                        }
                    },
                    || {
                        stolen.store(rayon::current_thread_index().is_some(), Ordering::SeqCst);
                        part = get_or_compute(&pair, &req(), Backend::Cpu, flow).map(|_| ());
                    },
                );
                flow()
            });
            outer.is_some() && part.is_some() && stolen.load(Ordering::SeqCst)
        })
    });
    assert!(ok);
}
