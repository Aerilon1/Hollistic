//! Help menu: the user guide (the frontend opens `Event::OpenUrl` in the web browser).

use serde_json::{Value, json};

use super::{CommandSpec, always, str_p};
use crate::home::guide;
use crate::{Event, Result, Session, cmd};

/// Help ▸ Hollistic Help / Effect Reference: a page of the user guide (`page`: `help` for the
/// first page, `effects` for the effect list, or any page name in `docs/user`). The guide is built
/// into the program, so it is written out fresh each time and can't be missing from the folder
/// the program runs from (a portable folder, a bare program file, or `cargo run`).
fn docs(s: &mut Session, p: &Value) -> Result<Value> {
    let page = match str_p(p, "page").unwrap_or("help") {
        "help" | "" => "index",
        other => other,
    };
    if !guide::exists(page) {
        return Err(crate::EngineError::Other(format!("There is no help page called \"{page}\"")));
    }
    let dir = guide::folder();
    guide::write_all(&dir).map_err(|e| crate::EngineError::Other(format!("The help pages could not be written to {}: {e}", dir.display())))?;
    let file = dir.join(format!("{page}.html"));
    let url = super::layer_menu::file_url(&file.to_string_lossy());
    s.events.push(Event::OpenUrl(url.clone()));
    Ok(json!({"url": url, "path": file.to_string_lossy()}))
}

pub fn specs() -> Vec<CommandSpec> {
    vec![
        cmd!("help.docs", "Hollistic Help...", [], Some("F1"), "{page?: help|effects|<a page of docs/user>} → {url, path}", always, docs),
        // The Edit view's help page, shown in the app (the page isn't in upstream's repository).
        cmd!("help.editView", "Edit View Help...", ["Help"], None, "{} → the in-app Edit View help window", always, |s, p| super::frontend(
            s,
            "help.editView",
            p
        )),
        cmd!("help.inAppTutorials", "In-App Tutorials...", ["Help"], None, "{} → the Home screen's Learn tab", always, |s, p| super::frontend(
            s,
            "help.inAppTutorials",
            p
        )),
    ]
}
