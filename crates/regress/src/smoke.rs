//! `effectcraft-regress smoke --cli <effectcraft-cli.exe>`: the post-install smoke
//! test. It makes a scratch config under
//! `regression\out\<run-id>-smoke\` holding only a copy of `runtime.json`, runs the installed
//! CLI's `ai-check --json` with `EFFECTCRAFT_CONFIG_DIR` (and the app data and temp folders)
//! pointing there, and passes when the report says `ok`. The installed CLI finds its own worker
//! (next to it): an inherited `EFFECTCRAFT_ML_WORKER` is removed.

use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};

use serde_json::Value;

use crate::gpu::{self, Scratch};
use crate::refs::Store;
use crate::report;

pub const USAGE: &str = "usage: effectcraft-regress smoke --cli <path to the installed effectcraft-cli.exe>";

pub fn parse_args(args: &[String]) -> Result<PathBuf, String> {
    match args {
        [flag, path] if flag == "--cli" => Ok(PathBuf::from(path)),
        _ => Err(USAGE.into()),
    }
}

/// `ai-check --json`'s verdict from its output: PASS when its JSON report (the last JSON line)
/// says `ok`; the line to print either way.
pub fn verdict(stdout: &str, code: Option<i32>) -> (bool, String) {
    let report = stdout.lines().rev().find_map(|l| serde_json::from_str::<Value>(l.trim()).ok().filter(|v| v.get("ok").is_some()));
    match report {
        Some(v) if v.get("ok").and_then(Value::as_bool) == Some(true) => {
            let device = v.pointer("/hello/device").and_then(Value::as_str).unwrap_or("unknown device");
            (true, format!("PASS: ai-check ok ({device}; {})", v.get("summary").and_then(Value::as_str).unwrap_or_default()))
        }
        Some(v) => (false, format!("FAIL: {}", v.get("problem").and_then(Value::as_str).unwrap_or("ai-check says not ok"))),
        None => (false, format!("FAIL: ai-check printed no JSON report (exit {code:?})")),
    }
}

fn smoke_run(cli: &Path) -> Result<bool, String> {
    if !cli.is_file() {
        return Err(format!("{}: no such file", cli.display()));
    }
    let store = Store::locate()?;
    store.ensure()?;
    let dir = store.out().join(format!("{}-smoke", report::run_id()));
    report::claim_run(&dir);
    let scratch = Scratch::new(&dir.join("scratch"));
    scratch.create()?;
    let (ok, line) = if gpu::copy_runtime(effectcraft_host::config_dir().as_deref(), &scratch)? {
        let mut c = Command::new(cli);
        c.args(["ai-check", "--json"]).stdin(Stdio::null());
        for (k, v) in scratch.env(None, None, None) {
            match v {
                Some(v) => c.env(k, v),
                None => c.env_remove(k),
            };
        }
        let out = c.output().map_err(|e| format!("{}: {e}", cli.display()))?;
        let stderr = String::from_utf8_lossy(&out.stderr);
        if !stderr.trim().is_empty() {
            eprintln!("{}", stderr.trim_end());
        }
        verdict(&String::from_utf8_lossy(&out.stdout), out.status.code())
    } else {
        (false, format!("FAIL: {}", gpu::NO_RUNTIME))
    };
    println!("smoke {}: {line}", cli.display());
    report::write_summary(&dir, &format!("{}\nsmoke {}: {line}\n", report::header("smoke"), cli.display()));
    report::prune(&store.out(), report::KEEP_RUNS);
    Ok(ok)
}

/// `effectcraft-regress smoke --cli <path>`.
pub fn smoke_cmd(args: &[String]) -> ExitCode {
    let cli = match parse_args(args) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::from(2);
        }
    };
    match smoke_run(&cli) {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(e) => {
            eprintln!("smoke: {e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_verdict_reads_the_json_report() {
        let ok = r#"{"ok":true,"problem":null,"summary":"runtime ready","report":[],"hello":{"device":"cuda:RTX"}}"#;
        assert_eq!(verdict(&format!("noise\n{ok}\n"), Some(0)), (true, "PASS: ai-check ok (cuda:RTX; runtime ready)".to_string()));
        let bad = r#"{"ok":false,"problem":"the CUDA worker runs on the CPU: no driver"}"#;
        assert_eq!(verdict(bad, Some(1)), (false, "FAIL: the CUDA worker runs on the CPU: no driver".to_string()));
        assert!(!verdict("error: cannot start", Some(1)).0);
        assert_eq!(parse_args(&["--cli".into(), "x.exe".into()]).unwrap(), PathBuf::from("x.exe"));
        assert!(parse_args(&[]).is_err());
    }
}
