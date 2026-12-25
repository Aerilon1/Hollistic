//! Open a file or folder with the system (the default program for the file's type,
//! or the file browser for a folder). `egui::Context::open_url("file:///…")` hands the path to
//! the web browser, which shows a `.log` file as a web page.

use std::path::Path;

/// The program and arguments that open `path` on this platform.
pub fn open_command(path: &Path) -> (&'static str, Vec<std::ffi::OsString>) {
    let arg = path.as_os_str().to_owned();
    if cfg!(target_os = "windows") {
        // `explorer <file>` runs the file's default program; `explorer <folder>` opens the folder.
        ("explorer.exe", vec![arg])
    } else if cfg!(target_os = "macos") {
        ("open", vec![arg])
    } else {
        ("xdg-open", vec![arg])
    }
}

/// The command-line argument Explorer is given for `path`: always in double
/// quotes, and made absolute. Rust quotes only a path with a space, and Explorer reads an unquoted
/// `C:\a,b` as a list and opens Documents; Rust's quoting of `C:\a b\` doubles the trailing
/// backslash and Explorer opens Documents then too (inside plain quotes it is fine). A path that
/// starts with `/` would be taken for a switch. `None` for a path with a `"` in it (not a Windows
/// file name), which keeps the default quoting.
pub fn explorer_arg(path: &Path) -> Option<std::ffi::OsString> {
    let abs = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
    if abs.as_os_str().to_string_lossy().contains('"') {
        return None;
    }
    let mut arg = std::ffi::OsString::from("\"");
    arg.push(abs.as_os_str());
    arg.push("\"");
    Some(arg)
}

/// Open `path` with the system. Returns false when the program could not start.
#[cfg(not(target_arch = "wasm32"))]
pub fn open_path(path: &Path) -> bool {
    let (program, args) = open_command(path);
    let mut cmd = std::process::Command::new(program);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        match explorer_arg(path) {
            Some(raw) => cmd.raw_arg(raw),
            None => cmd.args(args),
        };
    }
    #[cfg(not(windows))]
    cmd.args(args);
    // Explorer exits with 1 even when it opened the file, so only a failed start counts.
    cmd.spawn().is_ok()
}

#[cfg(target_arch = "wasm32")]
pub fn open_path(_: &Path) -> bool {
    false
}

/// The name of an open dialog's file filter for `exts`: "Captions" when
/// every extension is a caption file (Import Captions), else "Media". Windows adds the patterns.
pub fn pick_filter_label(exts: &[&str]) -> &'static str {
    let caption = |e: &&str| ["srt", "vtt", "ass", "txt"].iter().any(|c| e.eq_ignore_ascii_case(c));
    if !exts.is_empty() && exts.iter().all(caption) { "Captions" } else { "Media" }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_path_is_opened_by_the_system_not_the_web_browser() {
        let p = Path::new(if cfg!(target_os = "windows") { r"C:\logs\worker.log" } else { "/logs/worker.log" });
        let (program, args) = open_command(p);
        assert!(["explorer.exe", "open", "xdg-open"].contains(&program));
        assert_eq!(args, vec![p.as_os_str().to_owned()]);
        assert!(args.iter().all(|a| !a.to_string_lossy().starts_with("file:")), "no file: URL");
    }

    /// Explorer opened Documents for `C:\a,b` (a comma, no space: Rust doesn't quote it) and for
    /// Rust's quoting of `C:\a b\` (a doubled trailing backslash).
    #[test]
    fn explorer_gets_the_path_quoted_whole() {
        let arg = |p: &str| explorer_arg(Path::new(p)).map(|a| a.to_string_lossy().into_owned());
        if cfg!(windows) {
            assert_eq!(arg(r"C:\Users\a,b\x.log").as_deref(), Some(r#""C:\Users\a,b\x.log""#));
            assert_eq!(arg(r"C:\Users\a b\").as_deref(), Some(r#""C:\Users\a b\""#), "the trailing backslash stays single");
            assert_eq!(arg(r"C:\a&b").as_deref(), Some(r#""C:\a&b""#));
            let rooted = arg(r"\root,C:\x").unwrap_or_default();
            // The drive is the working directory's (this checkout may sit on any drive).
            let drive = rooted.as_bytes().get(1).copied().unwrap_or(0);
            assert!(rooted.starts_with('"') && drive.is_ascii_alphabetic() && rooted.get(2..4) == Some(":\\"), "a rooted path becomes absolute: {rooted}");
        }
        assert_eq!(arg("a\"b"), None);
    }

    #[test]
    fn the_ai_panels_open_logs_through_the_system_helper() {
        for (name, src) in [("ai_panel", include_str!("panels/ai_panel.rs")), ("ai_runtime", include_str!("panels/ai_runtime.rs"))] {
            assert!(!src.contains("file:///"), "{name} opens a path as a file: URL (the web browser)");
            assert!(src.contains("open_path::open_path"), "{name}");
        }
    }
}
