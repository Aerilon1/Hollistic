//! `TaskCtl::post`: applies a running task posts run on the session (in order,
//! before the final apply), also when the task waits or is cancelled; a posted error fails it.

use std::sync::mpsc;
use std::sync::{Arc, Mutex};

use serde_json::{Value, json};

use effectcraft_engine::Session;
use effectcraft_engine::jobs::Apply;

type Log = Arc<Mutex<Vec<String>>>;

/// An apply that writes `what` to `log` (and returns `value`).
fn note(log: &Log, what: &str, value: Value) -> Apply {
    let (log, what) = (log.clone(), what.to_string());
    Box::new(move |_: &mut Session| {
        log.lock().unwrap().push(what);
        Ok(value)
    })
}

fn logged(log: &Log) -> Vec<String> {
    log.lock().unwrap().clone()
}

#[test]
fn posted_applies_run_in_order_before_the_final_one() {
    let mut s = Session::default();
    let log: Log = Arc::default();
    let (posted_tx, posted_rx) = mpsc::channel::<()>();
    let (go_tx, go_rx) = mpsc::channel::<()>();
    let l = log.clone();
    s.spawn_task("test", "Posting", false, move |ctl| {
        ctl.post(note(&l, "a", Value::Null));
        ctl.post(note(&l, "b", Value::Null));
        let _ = posted_tx.send(());
        let _ = go_rx.recv();
        ctl.post(note(&l, "c", Value::Null));
        Ok(note(&l, "final", json!({"done": true})))
    })
    .unwrap();
    posted_rx.recv().unwrap();
    // Running: the posted applies run, the final one waits for the task.
    assert!(s.poll_jobs());
    assert_eq!(logged(&log), ["a", "b"]);
    assert!(!s.poll_jobs(), "nothing new posted");
    assert_eq!(s.tasks.len(), 1);
    go_tx.send(()).unwrap();
    s.wait_jobs();
    assert_eq!(logged(&log), ["a", "b", "c", "final"]);
    let rec = s.job_log.last().unwrap();
    assert_eq!(rec.status, "done");
    assert_eq!(rec.result["done"], true);
}

#[test]
fn wait_true_runs_posted_applies() {
    let mut s = Session::default();
    let log: Log = Arc::default();
    let l = log.clone();
    let r = s
        .spawn_task("test", "Waiting", true, move |ctl| {
            ctl.post(note(&l, "a", Value::Null));
            ctl.post(note(&l, "b", Value::Null));
            Ok(note(&l, "final", json!({"value": 7})))
        })
        .unwrap();
    assert_eq!(r["value"], 7, "the result is the final apply's");
    assert_eq!(logged(&log), ["a", "b", "final"]);
}

#[test]
fn a_posted_error_fails_the_task() {
    let mut s = Session::default();
    let log: Log = Arc::default();
    let l = log.clone();
    let r = s.spawn_task("test", "Failing", true, move |ctl| {
        ctl.post(Box::new(|_: &mut Session| Err(effectcraft_engine::EngineError::Other("the track is locked".into()))));
        ctl.post(note(&l, "after", Value::Null));
        Ok(note(&l, "final", json!({"toast": "all good"})))
    });
    let e = r.unwrap_err().to_string();
    assert!(e.contains("the track is locked"), "{e}");
    // The work keeps its own result: the later posted apply and the final one still ran.
    assert_eq!(logged(&log), ["after", "final"]);
    let rec = s.job_log.last().unwrap();
    assert_eq!(rec.status, "failed");
    assert!(rec.message.contains("the track is locked"), "{}", rec.message);
}

#[test]
fn cancel_skips_the_final_apply_but_keeps_posted_ones() {
    let mut s = Session::default();
    let log: Log = Arc::default();
    let (posted_tx, posted_rx) = mpsc::channel::<()>();
    let l = log.clone();
    let job = s
        .spawn_task("test", "Cancelling", false, move |ctl| {
            ctl.post(note(&l, "a", Value::Null));
            let _ = posted_tx.send(());
            let t0 = std::time::Instant::now();
            while !ctl.cancelled() && t0.elapsed() < std::time::Duration::from_secs(30) {
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
            // What was done so far, told in the toast.
            ctl.post(note(&l, "kept", json!({"toast": "Cancelling cancelled: kept 1 of 3"})));
            Ok(note(&l, "final", Value::Null))
        })
        .unwrap();
    posted_rx.recv().unwrap();
    assert!(s.cancel_job(job["job"].as_str().unwrap()));
    s.wait_jobs();
    assert_eq!(logged(&log), ["a", "kept"]);
    let rec = s.job_log.last().unwrap();
    assert_eq!((rec.status.as_str(), rec.message.as_str()), ("cancelled", "Cancelling cancelled: kept 1 of 3"));
}

#[test]
fn a_posted_apply_can_stop_its_task() {
    let mut s = Session::default();
    let log: Log = Arc::default();
    let (posted_tx, posted_rx) = mpsc::channel::<()>();
    let l = log.clone();
    s.spawn_task("test", "Stopping", false, move |ctl| {
        let stop = ctl.stopper();
        let l2 = l.clone();
        ctl.post(Box::new(move |_: &mut Session| {
            l2.lock().unwrap().push("stop".into());
            stop.stop();
            Ok(json!({"toast": "Stopping stopped: nothing left to do"}))
        }));
        let _ = posted_tx.send(());
        let t0 = std::time::Instant::now();
        while !ctl.cancelled() && t0.elapsed() < std::time::Duration::from_secs(30) {
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        Ok(note(&l, "final", Value::Null))
    })
    .unwrap();
    posted_rx.recv().unwrap();
    s.poll_jobs();
    s.wait_jobs();
    assert_eq!(logged(&log), ["stop"]);
    let rec = s.job_log.last().unwrap();
    assert_eq!((rec.status.as_str(), rec.message.as_str()), ("cancelled", "Stopping stopped: nothing left to do"));
}
