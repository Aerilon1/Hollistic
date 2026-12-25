//! `effectcraft-regress control --port N [--wait S] <method> [params-json]`: the
//! one-request client of the app's control channel (`effectcraft --control N`, a localhost
//! JSON-lines server: `docs/control-protocol.md`), so a usability walk can drive and photograph
//! the real window without a hand-made socket. No protocol of its own: one request line out, one
//! reply line back (`{"id", "ok", "result" | "error"}`).
//!
//! - one request: prints the reply's `result` (pretty JSON); an error reply prints the message to
//!   stderr and exits 1;
//! - `--wait S`: retries the connection for S seconds while the app starts;
//! - `--script steps.jsonl`: one request per line (`{"method": …, "params": …}`; blank lines and
//!   `#` lines are skipped), each reply printed as one line, and it stops at the first error;
//! - `--timeout S`: how long one reply may take. The server answers an
//!   ordinary request within 60 s (its own `timeout` reply), so the default is
//!   [`REPLY_TIMEOUT`]; a request the server holds until its job ends (`engine.execute` with
//!   `wait: true`, or `renderQueue.render`: the server's own `waits_for_job`) gets
//!   [`JOB_TIMEOUT`], so a wedged app stops a walk in minutes, not hours.

use std::io::{BufRead, BufReader, Write};
use std::net::TcpStream;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::{Duration, Instant};

use serde_json::{Value, json};

pub const USAGE: &str = "usage: effectcraft-regress control --port N [--wait SECONDS] [--timeout SECONDS] (<method> [params-json] | --script steps.jsonl)";

/// The default wait for an ordinary reply: the server's 60 s plus slack.
pub const REPLY_TIMEOUT: Duration = Duration::from_secs(90);
/// The default wait for a reply the server holds until a job ends (a render,
/// captions, a depth map): the walks' exports are at most a minute of 1080p.
pub const JOB_TIMEOUT: Duration = Duration::from_secs(30 * 60);

/// What one `control` run sends.
#[derive(Clone, Debug, PartialEq)]
pub enum Job {
    One { method: String, params: Value },
    Script(PathBuf),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Args {
    pub port: u16,
    /// Seconds to keep retrying the connection (0 = one try).
    pub wait: f64,
    /// `--timeout`: every reply's wait (`None` = [`reply_timeout`]'s defaults).
    pub timeout: Option<Duration>,
    pub job: Job,
}

pub fn parse(args: &[String]) -> Result<Args, String> {
    let (mut port, mut wait, mut script, mut timeout) = (None, 0.0, None, None);
    let mut positional: Vec<&str> = vec![];
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut value = |name: &str| it.next().cloned().ok_or(format!("{name} needs a value\n{USAGE}"));
        match a.as_str() {
            "--port" => {
                let v = value("--port")?;
                port = Some(v.parse::<u16>().ok().filter(|p| *p != 0).ok_or(format!("--port: a number from 1 to 65535, not `{v}`"))?);
            }
            "--wait" => {
                let v = value("--wait")?;
                wait = v.parse::<f64>().ok().filter(|s| s.is_finite() && *s >= 0.0).ok_or(format!("--wait: seconds (0 or more), not `{v}`"))?;
            }
            "--timeout" => {
                let v = value("--timeout")?;
                let t = v.parse::<f64>().ok().filter(|s| *s > 0.0).and_then(|s| Duration::try_from_secs_f64(s).ok());
                timeout = Some(t.ok_or(format!("--timeout: seconds (more than 0), not `{v}`"))?);
            }
            "--script" => script = Some(PathBuf::from(value("--script")?)),
            x if x.starts_with("--") => return Err(format!("unknown option {x}\n{USAGE}")),
            x => positional.push(x),
        }
    }
    let port = port.ok_or(format!("control needs --port\n{USAGE}"))?;
    let job = match (script, positional.as_slice()) {
        (Some(_), [_, ..]) => return Err(format!("--script takes no method\n{USAGE}")),
        (Some(path), []) => Job::Script(path),
        (None, []) => return Err(format!("control needs a method or --script\n{USAGE}")),
        (None, [method]) => Job::One { method: (*method).to_string(), params: json!({}) },
        (None, [method, params]) => {
            let params: Value = serde_json::from_str(params).map_err(|e| format!("params-json: {e}"))?;
            if !params.is_object() {
                return Err("params-json: a JSON object".into());
            }
            Job::One { method: (*method).to_string(), params }
        }
        (None, _) => return Err(format!("too many arguments (quote the params JSON)\n{USAGE}")),
    };
    Ok(Args { port, wait, timeout, job })
}

/// How long the reply to `method` / `params` may take: `fixed` (`--timeout`)
/// when given, else [`JOB_TIMEOUT`] for a request the server holds until its job ends (the
/// server's own test, so the two never disagree) and [`REPLY_TIMEOUT`] for any other.
pub fn reply_timeout(method: &str, params: &Value, fixed: Option<Duration>) -> Duration {
    fixed.unwrap_or_else(|| if effectcraft_ui_egui::control::waits_for_job(method, params) { JOB_TIMEOUT } else { REPLY_TIMEOUT })
}

/// A connection to the app's control server.
pub struct Conn {
    reader: BufReader<TcpStream>,
    writer: TcpStream,
    next_id: u64,
    /// `--timeout`.
    pub timeout: Option<Duration>,
}

/// Connects to `127.0.0.1:port`, retrying for `wait` seconds.
pub fn connect(port: u16, wait: f64) -> Result<Conn, String> {
    let start = Instant::now();
    loop {
        match TcpStream::connect(("127.0.0.1", port)) {
            Ok(stream) => {
                // The read timeout is set per request (`Conn::raw`).
                let writer = stream.try_clone().map_err(|e| e.to_string())?;
                return Ok(Conn { reader: BufReader::new(stream), writer, next_id: 1, timeout: None });
            }
            Err(e) => {
                if start.elapsed().as_secs_f64() >= wait {
                    return Err(format!("can't reach 127.0.0.1:{port}: {e} (is the app running with `--control {port}`? `--wait S` retries)"));
                }
                std::thread::sleep(Duration::from_millis(100));
            }
        }
    }
}

impl Conn {
    /// Sends one request and returns the whole reply object (`ok` or not).
    pub fn raw(&mut self, method: &str, params: &Value) -> Result<Value, String> {
        let id = self.next_id;
        self.next_id += 1;
        let line = json!({"id": id, "method": method, "params": params});
        let limit = reply_timeout(method, params, self.timeout);
        self.reader.get_ref().set_read_timeout(Some(limit)).map_err(|e| e.to_string())?;
        writeln!(self.writer, "{line}").and_then(|()| self.writer.flush()).map_err(|e| format!("send: {e}"))?;
        let mut reply = String::new();
        let n = self.reader.read_line(&mut reply).map_err(|e| match e.kind() {
            std::io::ErrorKind::TimedOut | std::io::ErrorKind::WouldBlock => format!(
                "no reply in {} s (the app may be hung; a job it started keeps running: `jobs.list` / `jobs.cancel`; `--timeout S` waits longer)",
                limit.as_secs_f64()
            ),
            _ => format!("receive: {e}"),
        })?;
        if n == 0 {
            return Err("the app closed the connection".into());
        }
        serde_json::from_str(reply.trim()).map_err(|e| format!("not a control reply ({e}): {}", reply.trim()))
    }

    /// Sends one request and returns its `result`; an `ok: false` reply is the error text.
    pub fn call(&mut self, method: &str, params: &Value) -> Result<Value, String> {
        let reply = self.raw(method, params)?;
        reply_result(&reply)
    }
}

fn reply_result(reply: &Value) -> Result<Value, String> {
    if reply.get("ok").and_then(Value::as_bool) == Some(true) {
        return Ok(reply.get("result").cloned().unwrap_or(Value::Null));
    }
    Err(reply.get("error").map_or_else(|| format!("error reply: {reply}"), |e| e.as_str().map_or_else(|| e.to_string(), str::to_string)))
}

/// Sends each line of `text` as a request, writing every reply as one line to `out`; stops at
/// the first error reply (`step N: method: message`).
pub fn run_script(conn: &mut Conn, text: &str, out: &mut impl Write) -> Result<usize, String> {
    let mut sent = 0;
    for (n, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let step = n + 1;
        let req: Value = serde_json::from_str(line).map_err(|e| format!("line {step}: {e}"))?;
        let method = req.get("method").and_then(Value::as_str).ok_or(format!("line {step}: needs a string `method`"))?;
        let params = req.get("params").filter(|p| !p.is_null()).cloned().unwrap_or_else(|| json!({}));
        let reply = conn.raw(method, &params).map_err(|e| format!("line {step}: {method}: {e}"))?;
        writeln!(out, "{reply}").map_err(|e| e.to_string())?;
        sent += 1;
        reply_result(&reply).map_err(|e| format!("line {step}: {method}: {e}"))?;
    }
    Ok(sent)
}

pub fn control_cmd(args: &[String]) -> ExitCode {
    match run(args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}

fn run(args: &[String]) -> Result<(), String> {
    let a = parse(args)?;
    // A script file is read before connecting, so a typo doesn't wait for the app.
    let script = match &a.job {
        Job::Script(path) => Some(std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?),
        Job::One { .. } => None,
    };
    let mut conn = connect(a.port, a.wait)?;
    conn.timeout = a.timeout;
    match (&a.job, script) {
        (Job::One { method, params }, _) => {
            let result = conn.call(method, params)?;
            let text = serde_json::to_string_pretty(&result).map_err(|e| e.to_string())?;
            // A closed pipe (`| head`) is not an error worth a panic.
            let _ = writeln!(std::io::stdout(), "{text}");
        }
        (Job::Script(_), Some(text)) => {
            run_script(&mut conn, &text, &mut std::io::stdout())?;
        }
        (Job::Script(_), None) => {}
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;
    use std::sync::{Arc, Mutex};

    fn strs(a: &[&str]) -> Vec<String> {
        a.iter().map(|s| (*s).to_string()).collect()
    }

    /// A fake control server on a free port: answers each request line with `reply(method)`, and
    /// records the request lines it saw. `delay` holds the listener back (the app still starting).
    fn fake(delay_ms: u64, reply: impl Fn(&str, &Value) -> Value + Send + 'static) -> (u16, Arc<Mutex<Vec<Value>>>, std::thread::JoinHandle<()>) {
        let port = {
            let l = TcpListener::bind(("127.0.0.1", 0)).unwrap();
            l.local_addr().unwrap().port()
        };
        let seen = Arc::new(Mutex::new(vec![]));
        let seen2 = Arc::clone(&seen);
        let h = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(delay_ms));
            let Ok(l) = TcpListener::bind(("127.0.0.1", port)) else { return };
            let Ok((s, _)) = l.accept() else { return };
            let mut w = s.try_clone().unwrap();
            for line in BufReader::new(s).lines() {
                let Ok(line) = line else { return };
                let req: Value = serde_json::from_str(&line).unwrap();
                let mut r = reply(req["method"].as_str().unwrap(), &req["params"]);
                r["id"] = req["id"].clone();
                seen2.lock().unwrap().push(req);
                writeln!(w, "{r}").unwrap();
            }
        });
        (port, seen, h)
    }

    #[test]
    fn arguments_parse() {
        let a = parse(&strs(&["--port", "9877", "ui.click", r#"{"id":"x"}"#])).unwrap();
        assert_eq!(a, Args { port: 9877, wait: 0.0, timeout: None, job: Job::One { method: "ui.click".into(), params: json!({"id": "x"}) } });
        // `--timeout`.
        assert_eq!(parse(&strs(&["--port", "1", "--timeout", "2.5", "a"])).unwrap().timeout, Some(Duration::from_millis(2500)));
        for bad in ["0", "-1", "x", "1e300", "NaN"] {
            assert!(parse(&strs(&["--port", "1", "--timeout", bad, "a"])).is_err(), "--timeout {bad} must be refused");
        }
        let a = parse(&strs(&["--wait", "2.5", "--port", "1", "ui.menu.list"])).unwrap();
        assert_eq!((a.wait, a.job), (2.5, Job::One { method: "ui.menu.list".into(), params: json!({}) }));
        assert_eq!(parse(&strs(&["--port", "5", "--script", "s.jsonl"])).unwrap().job, Job::Script("s.jsonl".into()));
        for bad in [
            vec!["ui.click"],
            vec!["--port", "0", "a"],
            vec!["--port", "70000", "a"],
            vec!["--port", "9", "--wait", "-1", "a"],
            vec!["--port", "9"],
            vec!["--port", "9", "a", "[1]"],
            vec!["--port", "9", "a", "{bad"],
            vec!["--port", "9", "--script", "s", "a"],
            vec!["--port", "9", "--nope", "a"],
            vec!["--port", "9", "a", "{}", "extra"],
        ] {
            assert!(parse(&strs(&bad)).is_err(), "{bad:?} must be refused");
        }
    }

    #[test]
    fn one_request_prints_its_result_and_an_error_reply_is_an_error() {
        let (port, seen, h) =
            fake(0, |m, p| if m == "ui.bad" { json!({"ok": false, "error": "no such thing"}) } else { json!({"ok": true, "result": {"echo": p}}) });
        let mut c = connect(port, 5.0).unwrap();
        assert_eq!(c.call("ui.elements", &json!({"prefix": "menu"})).unwrap(), json!({"echo": {"prefix": "menu"}}));
        assert_eq!(c.call("ui.bad", &json!({})).unwrap_err(), "no such thing");
        drop(c);
        h.join().unwrap();
        let seen = seen.lock().unwrap();
        assert_eq!(seen.len(), 2);
        assert_eq!((seen[0]["id"].as_u64(), seen[1]["id"].as_u64()), (Some(1), Some(2)));
        assert_eq!(seen[0]["method"], json!("ui.elements"));
    }

    #[test]
    fn wait_retries_until_the_port_opens() {
        let (port, _, h) = fake(500, |_, _| json!({"ok": true, "result": 7}));
        let start = Instant::now();
        let mut c = connect(port, 10.0).unwrap();
        assert!(start.elapsed() >= Duration::from_millis(300), "it connected before the listener opened?");
        assert_eq!(c.call("x", &json!({})).unwrap(), json!(7));
        drop(c);
        h.join().unwrap();
        // Without --wait, a closed port is an error that says how to retry.
        let free = TcpListener::bind(("127.0.0.1", 0)).unwrap().local_addr().unwrap().port();
        let e = connect(free, 0.0).err().unwrap();
        assert!(e.contains("--wait") && e.contains(&free.to_string()), "{e}");
    }

    #[test]
    fn a_script_stops_at_its_first_error() {
        let (port, seen, h) = fake(0, |m, _| if m == "ui.fail" { json!({"ok": false, "error": "boom"}) } else { json!({"ok": true, "result": m}) });
        let mut c = connect(port, 5.0).unwrap();
        let script = "# a comment\n{\"method\":\"a\"}\n\n{\"method\":\"b\",\"params\":{\"k\":1}}\n{\"method\":\"ui.fail\"}\n{\"method\":\"never\"}\n";
        let mut out = vec![];
        let e = run_script(&mut c, script, &mut out).unwrap_err();
        assert_eq!(e, "line 5: ui.fail: boom");
        let printed = String::from_utf8(out).unwrap();
        assert_eq!(printed.lines().count(), 3, "{printed}");
        drop(c);
        h.join().unwrap();
        let methods: Vec<String> = seen.lock().unwrap().iter().map(|r| r["method"].as_str().unwrap().to_string()).collect();
        assert_eq!(methods, ["a", "b", "ui.fail"], "`never` must not be sent");
    }

    /// A reply that never comes is an error after the request's timeout (not
    /// the old one hour), and a request the server holds for its job gets the long default.
    #[test]
    fn a_silent_app_times_out_and_job_requests_wait_longer() {
        assert_eq!(reply_timeout("ui.click", &json!({}), None), REPLY_TIMEOUT);
        assert_eq!(reply_timeout("engine.execute", &json!({"command": "comp.new", "params": {}}), None), REPLY_TIMEOUT);
        assert_eq!(reply_timeout("engine.execute", &json!({"command": "renderQueue.render"}), None), JOB_TIMEOUT);
        assert_eq!(reply_timeout("engine.execute", &json!({"command": "captions.generate", "params": {"wait": true}}), None), JOB_TIMEOUT);
        assert_eq!(reply_timeout("engine.execute", &json!({"command": "renderQueue.render", "params": {"wait": false}}), None), REPLY_TIMEOUT);
        let s = Duration::from_secs(3);
        assert_eq!(reply_timeout("engine.execute", &json!({"command": "renderQueue.render"}), Some(s)), s);
        assert!(REPLY_TIMEOUT > Duration::from_secs(60), "the server's own timeout reply must arrive first");
        // A server that reads the request and never answers.
        let l = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let port = l.local_addr().unwrap().port();
        let h = std::thread::spawn(move || {
            let Ok((s, _)) = l.accept() else { return };
            let mut line = String::new();
            let _ = BufReader::new(&s).read_line(&mut line);
            std::thread::sleep(Duration::from_millis(1500));
        });
        let mut c = connect(port, 5.0).unwrap();
        c.timeout = Some(Duration::from_millis(300));
        let start = Instant::now();
        let e = c.call("ui.inspect", &json!({})).unwrap_err();
        assert!(start.elapsed() < Duration::from_secs(1), "it waited {:?}", start.elapsed());
        assert!(e.contains("no reply in") && e.contains("--timeout"), "{e}");
        drop(c);
        h.join().unwrap();
    }

    /// Junk from the peer and a closed connection are errors, not panics.
    #[test]
    fn junk_replies_and_a_closed_connection_are_errors() {
        let l = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let port = l.local_addr().unwrap().port();
        let h = std::thread::spawn(move || {
            for reply in ["not json\n", "[1,2]\n", ""] {
                let Ok((mut s, _)) = l.accept() else { return };
                let mut line = String::new();
                let _ = BufReader::new(&s).read_line(&mut line);
                let _ = s.write_all(reply.as_bytes());
            }
        });
        let e = connect(port, 5.0).unwrap().call("a", &json!({})).unwrap_err();
        assert!(e.starts_with("not a control reply"), "{e}");
        let e = connect(port, 5.0).unwrap().call("a", &json!({})).unwrap_err();
        assert!(e.starts_with("error reply"), "{e}");
        let e = connect(port, 5.0).unwrap().call("a", &json!({})).unwrap_err();
        assert_eq!(e, "the app closed the connection");
        h.join().unwrap();
    }

    #[test]
    fn a_bad_script_line_is_named_before_anything_after_it_runs() {
        let (port, seen, h) = fake(0, |_, _| json!({"ok": true, "result": null}));
        let mut c = connect(port, 5.0).unwrap();
        let e = run_script(&mut c, "{\"method\":\"a\"}\nnot json\n{\"method\":\"b\"}\n", &mut Vec::new()).unwrap_err();
        assert!(e.starts_with("line 2:"), "{e}");
        let e = run_script(&mut c, "{\"params\":{}}\n", &mut Vec::new()).unwrap_err();
        assert_eq!(e, "line 1: needs a string `method`");
        drop(c);
        h.join().unwrap();
        assert_eq!(seen.lock().unwrap().len(), 1);
    }
}
