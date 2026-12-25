//! The worker's request loop.
//!
//! After [`crate::device::init`] (main thread, before any read), [`serve`] sends `ready` and
//! starts a reader thread on the input. The reader parses each line, registers the job (so a
//! `cancel` that follows at once finds it), answers [`Lane::Control`] commands itself, starts a
//! thread per [`Lane::Io`] command, and queues [`Lane::Gpu`] commands for the calling (main)
//! thread, which runs them one at a time and unloads idle models between them. Every event goes
//! through the engine's one [`crate::engine::Sink`]. `quit` or the end of the input (the host
//! exited or closed the pipe) cancels everything and returns.
//!
//! Queued model jobs stand in the engine's line ([`crate::sched`]): a ticker
//! thread sends them heartbeats while they wait, and a `cancel` ends one at once.
//!
//! That line is a priority queue ([`crate::sched::Queue`]): the main thread runs
//! the job [`crate::sched::pick`] chooses (a request's `sched`), not the oldest.
//!
//! [`serve`] attaches the engine to its jobs, so a long job's checkpoints run
//! queued jobs of a higher class nested inside it ([`crate::engine::Job::checkpoint`]).

use std::io::BufRead;
use std::sync::mpsc::channel;
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use effectcraft_ml_protocol::{Command, ErrorKind, Event, Message, PROTOCOL, Ready, Sched};

use crate::engine::{Engine, Job, Lane, Runner, lane};
use crate::sched::Next;

/// How long shutdown waits for transfer threads to notice the cancel.
const SHUTDOWN_WAIT: Duration = Duration::from_secs(10);
/// How often the main thread looks for idle models.
const TICK: Duration = Duration::from_secs(1);

type IoThreads = Arc<Mutex<Vec<JoinHandle<()>>>>;

/// Serve requests from `input` until `quit` or its end. Returns after cancelling and waiting
/// for the jobs still running (bounded).
pub fn serve(engine: Arc<Engine>, input: Box<dyn BufRead + Send>) -> Result<(), String> {
    serve_with(engine, input, None)
}

/// [`serve`], model jobs run by `runner` (tests stand in a job of their own;
/// Nested jobs too) instead of [`Engine::run`].
fn serve_with(engine: Arc<Engine>, input: Box<dyn BufRead + Send>, runner: Option<Runner>) -> Result<(), String> {
    // The jobs reach the engine at their checkpoints.
    engine.attach();
    if let Some(r) = runner {
        engine.set_runner(r);
    }
    // With the kernel facts: the host picks the worker exe from them.
    engine.sink().send(&Event::Ready(Ready { pid: std::process::id(), protocol: PROTOCOL, kernels: engine.device.kernels.clone() }));
    // Heartbeats for queued model jobs, until this returns (`_beating` dropped).
    let (_beating, beat_stop) = channel::<()>();
    if let Err(e) = engine.sched.spawn_ticker(engine.sink().clone(), beat_stop) {
        log::warn!("could not start the heartbeat thread: {e}");
    }
    let io: IoThreads = Arc::new(Mutex::new(Vec::new()));
    {
        let (engine, io) = (engine.clone(), io.clone());
        std::thread::Builder::new()
            .name("ml-stdin".into())
            .spawn(move || {
                // However the reader ends, the queue closes (the main thread stops).
                let _close = Close(&engine);
                read(&engine, input, &io);
            })
            .map_err(|e| format!("could not start the reader: {e}"))?;
    }
    run_queue(&engine);
    shutdown(&engine, &io);
    Ok(())
}

/// Closes the model queue when dropped; a job still in it ends with `cancelled`.
struct Close<'a>(&'a Engine);

impl Drop for Close<'_> {
    fn drop(&mut self) {
        for job in self.0.sched.close() {
            self.0.answer_cancelled(&job);
        }
    }
}

fn read(engine: &Arc<Engine>, mut input: Box<dyn BufRead + Send>, io: &IoThreads) {
    let mut buf = Vec::new();
    loop {
        buf.clear();
        match input.read_until(b'\n', &mut buf) {
            Ok(0) => {
                log::info!("input closed");
                break;
            }
            Ok(_) => {}
            Err(e) => {
                log::warn!("reading the input failed: {e}");
                break;
            }
        }
        let text = String::from_utf8_lossy(&buf);
        let line = text.trim();
        if line.is_empty() {
            continue;
        }
        match Message::parse(line) {
            Ok(Message::Quit) => {
                log::info!("quit");
                break;
            }
            Ok(Message::Cancel { job }) => engine.cancel(job),
            Ok(Message::Request(r)) => {
                let job = match engine.register(r.id) {
                    Ok(j) => j,
                    Err(e) => {
                        // Not under that id: the running job's own final event
                        // is still to come, and the host would take this one for it.
                        engine.sink().send(&Event::error(None, ErrorKind::BadRequest, format!("request {}: {e}", r.id)));
                        continue;
                    }
                };
                log::debug!("job {} {}", r.id, r.command.name());
                dispatch(engine, job, r.command, r.sched, io);
            }
            Err(e) => {
                log::warn!("bad request line: {e}");
                // A malformed line carrying a running job's id doesn't end that job.
                match e.id {
                    Some(id) if engine.is_running(id) => engine.sink().send(&Event::error(None, ErrorKind::BadRequest, format!("request {id}: {}", e.message))),
                    id => engine.sink().send(&Event::error(id, ErrorKind::BadRequest, e.message)),
                }
            }
        }
    }
    // Queued and running jobs stop at their next checkpoint instead of finishing first.
    // The queued ones end with `cancelled` here; the caller's `Close` closes the queue.
    engine.cancel_all();
}

fn dispatch(engine: &Arc<Engine>, job: Arc<Job>, cmd: Command, sched: Option<Sched>, io: &IoThreads) {
    // Hollistic: a model request says whether the editor yields to it (`sched.editorCap`).
    if let Some(s) = sched {
        engine.note_editor_cap(s.editor_cap, Instant::now());
    }
    match lane(&cmd) {
        Lane::Control => engine.run(&job, cmd),
        Lane::Gpu => {
            // In line (heartbeats, cancel at once). ordered by `sched`.
            if let Err(job) = engine.sched.push(job, cmd, sched, Instant::now()) {
                engine.fail_unstarted(job.id, "the worker is shutting down");
            }
        }
        Lane::Io => {
            let id = job.id;
            let e = engine.clone();
            let spawned = std::thread::Builder::new().name(format!("ml-io-{id}")).spawn(move || e.run(&job, cmd));
            let mut threads = io.lock().unwrap_or_else(PoisonError::into_inner);
            threads.retain(|t| !t.is_finished());
            match spawned {
                Ok(t) => threads.push(t),
                Err(err) => engine.fail_unstarted(id, format!("could not start a thread: {err}")),
            }
        }
    }
}

/// Model jobs, one at a time, on the calling thread; idle unloading between them.
/// The next job is the queue's pick; a job cancelled while queued left it already.
fn run_queue(engine: &Engine) {
    loop {
        match engine.sched.next(TICK) {
            Next::Job(job, cmd) => {
                let started = Instant::now();
                engine.run_job(&job, cmd);
                engine.sched.finish();
                // The hardware allowance's GPU %: rest before the next model job.
                engine.rest_after(started.elapsed(), &mut std::thread::sleep);
            }
            Next::Stopped => return,
            Next::Idle => {
                engine.idle_tick(Instant::now());
            }
        }
    }
}

fn shutdown(engine: &Engine, io: &IoThreads) {
    engine.cancel_all();
    // Queued model jobs never started: say so (the host may still be listening after `quit`).
    // `cancel_all` answered the ones in line already. and the
    // queue is closed: none is left (this answers any all the same, once).
    for job in engine.sched.close() {
        engine.answer_cancelled(&job);
    }
    // The measured costs reach the file first: the host kills a worker that is
    // still waiting for a transfer 2 s after `quit`.
    engine.save_costs(true);
    let deadline = Instant::now() + SHUTDOWN_WAIT;
    let threads: Vec<JoinHandle<()>> = std::mem::take(&mut *io.lock().unwrap_or_else(PoisonError::into_inner));
    for t in threads {
        while !t.is_finished() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(20));
        }
        if t.is_finished() {
            let _ = t.join();
        } else {
            log::warn!("a transfer did not stop in time");
        }
    }
    engine.unload(None);
    log::info!("worker exits");
}

#[cfg(test)]
mod tests;
