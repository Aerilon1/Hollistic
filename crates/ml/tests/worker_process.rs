//! The real `effectcraft-ml-worker` exe (CPU build) over its stdin/stdout: `hello`,
//! `check`, `keep`, `unload`, and `download` from a local HTTP server on 127.0.0.1 (a good file,
//! a bad checksum, a cancelled slow transfer), then a clean exit when stdin closes.
//!
//! The exe is built on demand (`cargo build -p effectcraft-ml-worker`, a no-op when fresh), or
//! taken from `EFFECTCRAFT_ML_WORKER`.

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::Arc;
use std::sync::mpsc::{Receiver, channel};
use std::time::{Duration, Instant};

use effectcraft_ml_protocol::{
    CheckParams, CheckReply, Command as Cmd, DownloadParams, DownloadReply, ErrorKind, Event, HelloParams, HelloReply, KeepParams, KeepReply, Message,
    PROTOCOL, Request, UnloadParams, UnloadReply,
};
use sha2::Digest;

fn worker_exe() -> PathBuf {
    static EXE: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();
    EXE.get_or_init(build_worker).clone()
}

fn build_worker() -> PathBuf {
    if let Some(p) = std::env::var_os("EFFECTCRAFT_ML_WORKER") {
        return PathBuf::from(p);
    }
    // <target>/<profile>/deps/<this test>.exe → <target>/<profile>/effectcraft-ml-worker.exe
    let me = std::env::current_exe().unwrap();
    let profile_dir = me.parent().and_then(Path::parent).unwrap().to_path_buf();
    let mut cmd = Command::new(env!("CARGO"));
    cmd.args(["build", "-p", "effectcraft-ml-worker"]);
    // In this test's profile (release, the regress gate's `gate`…).
    if let Some(profile) = profile_dir.file_name().and_then(|n| n.to_str()).filter(|n| *n != "debug") {
        cmd.args(["--profile", profile]);
    }
    let status = cmd.current_dir(env!("CARGO_MANIFEST_DIR")).status().unwrap();
    assert!(status.success(), "building the worker failed");
    let exe = profile_dir.join(format!("effectcraft-ml-worker{}", std::env::consts::EXE_SUFFIX));
    assert!(exe.is_file(), "{} missing", exe.display());
    exe
}

fn sha(b: &[u8]) -> String {
    sha2::Sha256::digest(b).iter().map(|x| format!("{x:02x}")).collect()
}

/// Deterministic bytes.
fn bytes(n: usize, seed: u32) -> Vec<u8> {
    let mut x = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            (x >> 24) as u8
        })
        .collect()
}

// -- a tiny HTTP/1.1 server on 127.0.0.1 ------------------------------------------------------

struct Served {
    body: Vec<u8>,
    /// Pause between 16 KiB chunks.
    pause: Duration,
}

fn serve_http(files: HashMap<String, Served>) -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let files = Arc::new(files);
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(stream) = stream else { continue };
            let files = files.clone();
            std::thread::spawn(move || answer(stream, &files));
        }
    });
    port
}

fn answer(mut s: TcpStream, files: &HashMap<String, Served>) {
    let mut reader = BufReader::new(s.try_clone().unwrap());
    let mut request = String::new();
    if reader.read_line(&mut request).is_err() {
        return;
    }
    loop {
        let mut h = String::new();
        if reader.read_line(&mut h).unwrap_or(0) == 0 || h == "\r\n" {
            break;
        }
    }
    let path = request.split_whitespace().nth(1).unwrap_or("/").trim_start_matches('/').to_string();
    let Some(f) = files.get(&path) else {
        let _ = s.write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
        return;
    };
    let head = format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\nContent-Type: application/octet-stream\r\nConnection: close\r\n\r\n", f.body.len());
    if s.write_all(head.as_bytes()).is_err() {
        return;
    }
    for chunk in f.body.chunks(16 * 1024) {
        if s.write_all(chunk).is_err() {
            return;
        }
        if !f.pause.is_zero() {
            std::thread::sleep(f.pause);
        }
    }
    let _ = s.flush();
}

// -- the worker process ---------------------------------------------------------------------

struct Worker {
    child: Child,
    stdin: Option<ChildStdin>,
    rx: Receiver<Event>,
    next: u64,
}

impl Worker {
    fn start(args: &[&std::ffi::OsStr]) -> Worker {
        let mut cmd = Command::new(worker_exe());
        cmd.args(args).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::null());
        for k in ["HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy"] {
            cmd.env_remove(k);
        }
        cmd.env("NO_PROXY", "127.0.0.1").env_remove("EFFECTCRAFT_MODELS_DIR").env_remove("EFFECTCRAFT_ORT_DIR");
        let mut child = cmd.spawn().unwrap();
        let stdout = child.stdout.take().unwrap();
        let stdin = child.stdin.take();
        let (tx, rx) = channel();
        std::thread::spawn(move || {
            for line in BufReader::new(stdout).lines() {
                let Ok(line) = line else { break };
                if tx.send(Event::parse(&line)).is_err() {
                    break;
                }
            }
        });
        let mut w = Worker { child, stdin, rx, next: 1 };
        match w.next_event(Duration::from_secs(60)) {
            Event::Ready(r) => assert_eq!(r.protocol, PROTOCOL),
            other => panic!("expected ready, got {other:?}"),
        }
        w
    }

    fn next_event(&mut self, timeout: Duration) -> Event {
        self.rx.recv_timeout(timeout).unwrap_or_else(|e| panic!("no event within {timeout:?}: {e}"))
    }

    fn send(&mut self, m: &Message) {
        let stdin = self.stdin.as_mut().unwrap();
        writeln!(stdin, "{}", m.to_line().unwrap()).unwrap();
        stdin.flush().unwrap();
    }

    fn submit(&mut self, command: Cmd) -> u64 {
        let id = self.next;
        self.next += 1;
        self.send(&Message::Request(Request::new(id, command)));
        id
    }

    /// Run `command`; returns the progress events and the final one.
    fn call(&mut self, command: Cmd) -> (Vec<Event>, Event) {
        let id = self.submit(command);
        self.finish(id, |_| {})
    }

    fn finish(&mut self, id: u64, mut on_progress: impl FnMut(&Event)) -> (Vec<Event>, Event) {
        let deadline = Instant::now() + Duration::from_secs(60);
        let mut progress = Vec::new();
        loop {
            let e = self.next_event(deadline.saturating_duration_since(Instant::now()));
            if e.id() != Some(id) {
                continue;
            }
            if e.is_final() {
                return (progress, e);
            }
            on_progress(&e);
            progress.push(e);
        }
    }

    fn done<T: serde::de::DeserializeOwned>(&mut self, command: Cmd) -> T {
        match self.call(command) {
            (_, Event::Done(d)) => d.decode().unwrap(),
            (_, other) => panic!("expected done, got {other:?}"),
        }
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        self.stdin = None;
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[test]
fn cpu_worker_serves_the_p1_commands() {
    let dir = std::env::temp_dir().join(format!("ec-ml-worker-it-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let models = dir.join("models");
    std::fs::create_dir_all(&models).unwrap();

    let good = bytes(300_000, 1);
    let bad_expected = bytes(70_000, 2);
    let bad_served = bytes(70_000, 3);
    let slow = bytes(4_000_000, 4);
    let port = serve_http(HashMap::from([
        ("w/good.bin".to_string(), Served { body: good.clone(), pause: Duration::ZERO }),
        ("w/bad.bin".to_string(), Served { body: bad_served, pause: Duration::ZERO }),
        ("w/slow.bin".to_string(), Served { body: slow.clone(), pause: Duration::from_millis(40) }),
    ]));
    let entry = |id: &str, file: &str, body: &[u8], source: Option<&str>| serde_json::json!({"id": id, "file": file, "sha256": sha(body), "size": body.len(), "licence": "MIT", "kind": "onnx", "source": source});
    let registry = dir.join("registry.json");
    std::fs::write(
        &registry,
        serde_json::json!([
            entry("test-good", "t/good.bin", &good, Some("w/good.bin")),
            entry("test-bad", "t/bad.bin", &bad_expected, Some("w/bad.bin")),
            entry("test-slow", "t/slow.bin", &slow, Some("w/slow.bin")),
            entry("test-local", "t/local.bin", b"local", None),
            entry("test-404", "t/404.bin", b"gone", Some("w/missing.bin")),
        ])
        .to_string(),
    )
    .unwrap();
    let log = dir.join("logs").join("ml-worker.log");
    let mirror = format!("http://127.0.0.1:{port}/");
    let args: Vec<std::ffi::OsString> = vec![
        "--models-dir".into(),
        models.clone().into(),
        "--registry".into(),
        registry.into(),
        "--weights-mirror".into(),
        mirror.into(),
        "--log".into(),
        log.clone().into(),
        "--idle-secs".into(),
        "0".into(),
    ];
    let args: Vec<&std::ffi::OsStr> = args.iter().map(|a| a.as_os_str()).collect();
    let mut w = Worker::start(&args);

    // hello
    let h: HelloReply = w.done(Cmd::Hello(HelloParams::default()));
    assert_eq!(h.protocol, PROTOCOL);
    assert_eq!(h.device, "cpu");
    assert!(!h.cuda_build);
    assert_eq!(h.pid, w.child.id());
    assert!(!h.ort.available && h.ort.error.as_deref().is_some_and(|e| e.contains("ort unavailable")), "{:?}", h.ort);
    assert_eq!(h.models_dir.as_deref(), Some(models.display().to_string().as_str()));
    assert_eq!(h.idle_secs, 0);

    // check: nothing downloaded yet.
    let c: CheckReply = w.done(Cmd::Check(CheckParams::default()));
    assert!(c.mirror);
    assert_eq!(c.models.len(), 5 + effectcraft_ml::models::BUILTIN.len());
    let by = |c: &CheckReply, id: &str| c.models.iter().find(|m| m.id == id).unwrap().clone();
    assert!(!by(&c, "test-good").present && by(&c, "test-good").downloadable);
    assert!(!by(&c, "test-local").downloadable);

    // keep / unload
    let k: KeepReply = w.done(Cmd::Keep(KeepParams { keep: true }));
    assert!(k.keep);
    assert!(w.done::<HelloReply>(Cmd::Hello(HelloParams::default())).keep);
    let k: KeepReply = w.done(Cmd::Keep(KeepParams { keep: false }));
    assert!(!k.keep);
    let u: UnloadReply = w.done(Cmd::Unload(UnloadParams::default()));
    assert!(u.unloaded.is_empty());

    // download: progress, then the verified file in place and no part file.
    let (progress, end) = w.call(Cmd::Download(DownloadParams { model: "test-good".into(), mirror: None }));
    let Event::Done(d) = end else { panic!("download failed: {end:?}") };
    let r: DownloadReply = d.decode().unwrap();
    assert!(!r.already);
    assert_eq!(r.sha256, sha(&good));
    assert_eq!(std::fs::read(models.join("t").join("good.bin")).unwrap(), good);
    assert!(!models.join("t").join("good.bin.part").exists());
    assert!(!progress.is_empty());
    assert!(progress.iter().all(|p| matches!(p, Event::Progress(p) if p.total == Some(good.len() as u64))), "{progress:?}");

    // Again: already there.
    let r: DownloadReply = w.done(Cmd::Download(DownloadParams { model: "test-good".into(), mirror: None }));
    assert!(r.already);
    let c: CheckReply = w.done(Cmd::Check(CheckParams { models: Some(vec!["test-good".into()]), verify: true }));
    assert!(c.models[0].present);
    assert_eq!(c.models[0].verified, Some(true));

    // A bad checksum: an error, nothing left behind.
    let (_, end) = w.call(Cmd::Download(DownloadParams { model: "test-bad".into(), mirror: None }));
    let Event::Error(f) = end else { panic!("{end:?}") };
    assert_eq!(f.kind, ErrorKind::Internal);
    assert!(f.error.contains("checksum"), "{}", f.error);
    assert!(!models.join("t").join("bad.bin").exists());
    assert!(!models.join("t").join("bad.bin.part").exists());

    // A file the server doesn't have (HTTP 404).
    let (_, end) = w.call(Cmd::Download(DownloadParams { model: "test-404".into(), mirror: None }));
    assert!(matches!(&end, Event::Error(f) if f.kind == ErrorKind::Internal && f.error.contains("download failed")), "{end:?}");
    assert!(!models.join("t").join("404.bin.part").exists());

    // Cancel a slow transfer once bytes arrive; meanwhile `hello` still answers.
    let id = w.submit(Cmd::Download(DownloadParams { model: "test-slow".into(), mirror: None }));
    let mut cancelled_at = None;
    let mut hello_id = None;
    let deadline = Instant::now() + Duration::from_secs(60);
    let end = loop {
        let e = w.next_event(deadline.saturating_duration_since(Instant::now()));
        if let Event::Progress(p) = &e
            && p.id == id
            && p.bytes.unwrap_or(0) > 0
            && cancelled_at.is_none()
        {
            hello_id = Some(w.submit(Cmd::Hello(HelloParams::default())));
            w.send(&Message::Cancel { job: id });
            cancelled_at = Some(Instant::now());
        }
        if hello_id.is_some() && e.id() == hello_id {
            assert!(matches!(e, Event::Done(_)), "{e:?}");
        }
        if e.id() == Some(id) && e.is_final() {
            break e;
        }
    };
    assert!(matches!(end, Event::Cancelled(_)), "{end:?}");
    assert!(cancelled_at.is_some_and(|t| t.elapsed() < Duration::from_secs(5)));
    assert!(!models.join("t").join("slow.bin").exists());
    assert!(!models.join("t").join("slow.bin.part").exists());

    // A bad line and an unknown model keep the worker serving.
    writeln!(w.stdin.as_mut().unwrap(), "garbage").unwrap();
    w.stdin.as_mut().unwrap().flush().unwrap();
    assert!(matches!(w.next_event(Duration::from_secs(10)), Event::Error(f) if f.id.is_none() && f.kind == ErrorKind::BadRequest));
    let (_, end) = w.call(Cmd::Download(DownloadParams { model: "no-such-model".into(), mirror: None }));
    assert!(matches!(&end, Event::Error(f) if f.kind == ErrorKind::BadRequest), "{end:?}");

    // stdin closes → a clean exit.
    w.stdin = None;
    let deadline = Instant::now() + Duration::from_secs(20);
    let status = loop {
        if let Some(s) = w.child.try_wait().unwrap() {
            break s;
        }
        assert!(Instant::now() < deadline, "the worker did not exit when stdin closed");
        std::thread::sleep(Duration::from_millis(50));
    };
    assert!(status.success(), "{status:?}");
    let mut text = String::new();
    std::fs::File::open(&log).unwrap().read_to_string(&mut text).unwrap();
    assert!(text.contains("worker exits"), "{text}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn bad_arguments_exit_with_2() {
    let out = Command::new(worker_exe()).arg("--frobnicate").stdin(Stdio::null()).output().unwrap();
    assert_eq!(out.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&out.stderr).contains("unknown argument"));
    let out = Command::new(worker_exe()).arg("--version").output().unwrap();
    assert!(String::from_utf8_lossy(&out.stdout).contains(&format!("protocol {PROTOCOL}")));
}
