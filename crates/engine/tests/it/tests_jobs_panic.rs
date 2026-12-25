//! A background task whose work panics finishes as `failed` with a message the user
//! can read (a toast and a job-log row), instead of a Progress row that stays running for ever;
//! with `wait: true` the panic is the command's error, not an unwind through the caller.

use std::time::{Duration, Instant};

use serde_json::json;

use effectcraft_engine::{Event, Session};

fn ok_task(s: &mut Session, wait: bool) -> effectcraft_engine::Result<serde_json::Value> {
    s.spawn_task("test", "Fine", wait, |_| Ok(Box::new(|_: &mut Session| Ok(json!({"value": 7})))))
}

/// The panicking tasks' kind: an internal id the user never sees (the label names the task).
const KIND: &str = "panicKind";

/// The last job-log row, which must be the panicked task's.
fn assert_failed(s: &Session) {
    let rec = s.job_log.last().expect("a job-log row");
    assert_eq!(rec.label, "Panicking");
    assert_eq!(rec.status, "failed", "{rec:?}");
    assert!(rec.message.contains("internal error") && rec.message.contains("boom 2676"), "{}", rec.message);
    // The toast already names the task by its label; no kind id.
    assert!(!rec.message.contains(KIND), "no internal kind id: {}", rec.message);
    let toast = s.events.iter().rev().find_map(|e| match e {
        Event::Toast { message, error } => Some((message.clone(), *error)),
        _ => None,
    });
    let (message, error) = toast.expect("a toast");
    assert!(error, "an error toast: {message}");
    assert!(message.starts_with("Panicking failed: ") && message.contains("boom 2676"), "{message}");
    assert!(!message.contains(KIND), "no internal kind id in the toast: {message}");
}

#[test]
fn a_task_that_panics_finishes_as_failed_after_wait_jobs() {
    let mut s = Session::default();
    s.spawn_task(KIND, "Panicking", false, |_| panic!("boom 2676")).unwrap();
    s.wait_jobs();
    assert!(s.tasks.is_empty(), "the panicked task is gone from the list");
    assert!(s.jobs().iter().all(|j| !j.running), "no running row is left");
    assert_failed(&s);
    // A second task still runs.
    ok_task(&mut s, false).unwrap();
    s.wait_jobs();
    let rec = s.job_log.last().unwrap();
    assert_eq!((rec.label.as_str(), rec.status.as_str()), ("Fine", "done"));
    assert_eq!(rec.result["value"], 7);
}

#[test]
fn a_task_that_panics_finishes_as_failed_after_poll_jobs() {
    let mut s = Session::default();
    s.spawn_task(KIND, "Panicking", false, |_| panic!("{}", String::from("boom 2676"))).unwrap();
    let t0 = Instant::now();
    while !s.tasks.is_empty() && t0.elapsed() < Duration::from_secs(10) {
        s.poll_jobs();
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(s.tasks.is_empty(), "poll_jobs finished the panicked task");
    assert_failed(&s);
}

#[test]
fn a_waited_task_that_panics_is_an_error() {
    let mut s = Session::default();
    let r = s.spawn_task(KIND, "Panicking", true, |_| panic!("boom 2676"));
    let e = r.expect_err("the panic is the call's error").to_string();
    assert!(e.contains("internal error") && e.contains("boom 2676"), "{e}");
    assert!(s.tasks.is_empty());
    assert_failed(&s);
    assert_eq!(ok_task(&mut s, true).unwrap()["value"], 7, "a second task still runs");
}

// A panic in a task's final or posted apply (run on the UI thread) fails the task
// instead of unwinding out of `poll_jobs`; edits work on a clone, so the project is unchanged.

fn assert_apply_failed(s: &Session, before: usize) {
    assert!(s.tasks.is_empty(), "the task is gone from the list");
    assert!(std::sync::Arc::as_ptr(&s.project) as usize == before, "the project is unchanged");
    assert_failed(s);
}

#[test]
fn a_final_apply_that_panics_fails_the_task() {
    let mut s = Session::default();
    let before = std::sync::Arc::as_ptr(&s.project) as usize;
    s.spawn_task(KIND, "Panicking", false, |_| {
        Ok(Box::new(|s: &mut Session| {
            s.edit("Broken", None, |p, _| {
                p.next_id += 1;
                panic!("boom 2676")
            })?;
            Ok(json!({}))
        }))
    })
    .unwrap();
    s.wait_jobs();
    assert_apply_failed(&s, before);
    ok_task(&mut s, false).unwrap();
    s.wait_jobs();
    assert_eq!(s.job_log.last().unwrap().status, "done", "a second task still runs and applies");
}

// An apply that writes the project directly (not through `edit`) and
// panics half-way leaves the project, its revision and the undo history as they were.
#[test]
fn a_direct_write_apply_that_panics_is_rolled_back() {
    let mut s = Session::default();
    let (before, next_id, revision, undo) = (std::sync::Arc::as_ptr(&s.project) as usize, s.project.next_id, s.revision, s.history.undo.len());
    s.spawn_task(KIND, "Panicking", false, |_| {
        Ok(Box::new(|s: &mut Session| {
            std::sync::Arc::make_mut(&mut s.project).next_id += 1;
            panic!("boom 2676")
        }))
    })
    .unwrap();
    s.wait_jobs();
    assert_apply_failed(&s, before);
    assert_eq!((s.project.next_id, s.revision, s.history.undo.len()), (next_id, revision, undo), "nothing half-applied");
    // An edit that finished before the panic keeps its undo step (the panic is after it).
    s.spawn_task(KIND, "Panicking", false, |_| {
        Ok(Box::new(|s: &mut Session| {
            s.edit("Kept", None, |p, _| {
                p.next_id += 1;
                Ok(())
            })?;
            panic!("boom 2676")
        }))
    })
    .unwrap();
    s.wait_jobs();
    assert_failed(&s);
    assert_eq!((s.project.next_id, s.history.undo.len()), (next_id + 1, undo + 1), "the finished edit stands, undoably");
}

#[test]
fn a_posted_apply_that_panics_fails_the_task() {
    let mut s = Session::default();
    let before = std::sync::Arc::as_ptr(&s.project) as usize;
    let ran = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let flag = ran.clone();
    s.spawn_task(KIND, "Panicking", false, move |ctl| {
        ctl.post(Box::new(|_: &mut Session| panic!("boom 2676")));
        Ok(Box::new(move |_: &mut Session| {
            flag.store(true, std::sync::atomic::Ordering::SeqCst);
            Ok(json!({}))
        }))
    })
    .unwrap();
    s.wait_jobs();
    assert_apply_failed(&s, before);
    assert!(ran.load(std::sync::atomic::Ordering::SeqCst), "the final apply still runs, as after a posted error");
    ok_task(&mut s, false).unwrap();
    s.wait_jobs();
    assert_eq!(s.job_log.last().unwrap().status, "done");
}
