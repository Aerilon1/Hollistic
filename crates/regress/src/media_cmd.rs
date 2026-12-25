//! `effectcraft-regress media <generator> [--params JSON] [--out DIR]`: writes any
//! media generator's output outside a workflow run (`media::generate` otherwise runs only from
//! workflow steps) and prints its `media.json`. The default `--out` is the shared
//! `regression\media\` cache, so a second call with the same parameters reuses the folder.

use std::io::Write;
use std::path::PathBuf;
use std::process::ExitCode;

use serde_json::{Value, json};

pub const USAGE: &str = "usage: effectcraft-regress media <generator> [--params JSON] [--out DIR]   (generators: animation_twos, bars_clip, export_plate, synth_voice, mouth_strip, beat_bed, character_parts)";

#[derive(Debug, PartialEq)]
pub struct Args {
    pub generator: String,
    pub params: Value,
    pub out: Option<PathBuf>,
}

pub fn parse(args: &[String]) -> Result<Args, String> {
    let (mut generator, mut params, mut out) = (None, json!({}), None);
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--params" => {
                let v = it.next().ok_or(format!("--params needs a JSON object\n{USAGE}"))?;
                params = serde_json::from_str(v).map_err(|e| format!("--params: {e}"))?;
                if !params.is_object() {
                    return Err("--params: a JSON object".into());
                }
            }
            "--out" => out = Some(PathBuf::from(it.next().ok_or(format!("--out needs a folder\n{USAGE}"))?)),
            x if x.starts_with("--") => return Err(format!("unknown option {x}\n{USAGE}")),
            x if generator.is_none() => generator = Some(x.to_string()),
            x => return Err(format!("unexpected argument `{x}`\n{USAGE}")),
        }
    }
    Ok(Args { generator: generator.ok_or(format!("media needs a generator\n{USAGE}"))?, params, out })
}

/// Generates and returns the `media.json` (with `dir`, `first` and `wav` as full paths).
pub fn run(a: &Args) -> Result<Value, String> {
    let root = match &a.out {
        Some(d) => {
            // Never into the blessed references (a cache entry there would
            // sit in the store's git tree).
            if let Ok(store) = crate::refs::Store::locate() {
                refuse_refs(d, &store.root)?;
            }
            d.clone()
        }
        None => crate::refs::Store::locate()?.media(),
    };
    let m = crate::media::generate(&a.generator, &a.params, &root)?;
    Ok(m.info)
}

/// `out` must not be the store's `refs\` or inside it.
pub fn refuse_refs(out: &std::path::Path, store_root: &std::path::Path) -> Result<(), String> {
    let abs = |p: &std::path::Path| std::path::absolute(p).unwrap_or_else(|_| p.to_path_buf());
    let lower = |p: PathBuf| PathBuf::from(p.to_string_lossy().to_lowercase());
    if lower(abs(out)).starts_with(lower(abs(&store_root.join("refs")))) {
        return Err(format!("--out {}: inside the regression store's refs\\ (blessed references); pick another folder", out.display()));
    }
    Ok(())
}

pub fn media_cmd(args: &[String]) -> ExitCode {
    let result = parse(args).and_then(|a| run(&a)).and_then(|info| serde_json::to_string_pretty(&info).map_err(|e| e.to_string()));
    match result {
        Ok(text) => {
            let _ = writeln!(std::io::stdout(), "{text}");
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_subcommand_writes_a_generators_media_and_reports_it() {
        let out = crate::refs::test_root().join(format!("media-cmd-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&out);
        let args: Vec<String> = ["bars_clip", "--params", r#"{"n":1,"seconds":0.5,"fps":10}"#, "--out"]
            .iter()
            .map(|s| s.to_string())
            .chain([out.to_string_lossy().into_owned()])
            .collect();
        let a = parse(&args).unwrap();
        let info = run(&a).unwrap();
        assert_eq!(info["frames"], json!(5));
        assert!(std::path::Path::new(info["first"].as_str().unwrap()).is_file());
        assert!(std::path::Path::new(info["wav"].as_str().unwrap()).is_file());
        assert!(std::path::Path::new(info["dir"].as_str().unwrap()).starts_with(&out));
        assert!(run(&Args { generator: "nope".into(), params: json!({}), out: Some(out.clone()) }).is_err());
        assert!(parse(&[]).is_err() && parse(&["a".into(), "b".into()]).is_err() && parse(&["a".into(), "--params".into(), "[1]".into()]).is_err());
        let _ = std::fs::remove_dir_all(&out);
    }

    /// `--out` never points into the blessed references.
    #[test]
    fn out_is_never_inside_the_refs() {
        let store = std::path::Path::new(r"C:\x\regression");
        for bad in [r"C:\x\regression\refs", r"C:\x\regression\refs\cpu\w", r"c:\X\Regression\REFS\cpu"] {
            assert!(refuse_refs(std::path::Path::new(bad), store).is_err(), "{bad}");
        }
        for ok in [r"C:\x\regression\media", r"C:\x\regression\refs-old", r"C:\x\plans\media"] {
            assert!(refuse_refs(std::path::Path::new(ok), store).is_ok(), "{ok}");
        }
    }
}
